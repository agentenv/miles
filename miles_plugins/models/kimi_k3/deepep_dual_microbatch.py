"""DeepEP hierarchical dispatcher and PP=1 dual-microbatch overlap scheduler.

This module provides:
1. PRMDeepEPHierarchicalDispatcher: EP token dispatcher with three backends sharing one contract:
   - "deep_ep": the real DeepEP Buffer (get_dispatch_layout -> dispatch -> combine) on CUDA, with
     Buffer.set_num_sms(num_sms) SM limiting, FP8 dispatch and BF16 combine.
   - "all_to_all": torch.distributed.all_to_all_single over the EP group when deep_ep is unavailable,
     with the same per-(token, rank) dedup, an FP8 dispatch wire and a BF16 combine wire.
   - "local": single-rank pass-through (every expert is local) through the same FP8 wire round trip.
2. DualMicrobatchOverlapScheduler: PP=1 dual-microbatch interleaved scheduler interleaving
   Forward(MB_{k+1}) and Backward(MB_k) across separate compute and communication streams,
   releasing layer l's saved activations in MB_k immediately upon completing B_l(MB_k) before
   advancing F_l(MB_{k+1}), maintaining peak live activation memory <= 1.05x serial single-microbatch
   execution with mathematically equivalent accumulated trainable gradients.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from miles_plugins.kernels.mxfp4_transpose_mxfp8 import dequantize_from_mxfp8, quantize_to_mxfp8

logger = logging.getLogger(__name__)

DEFAULT_PRM_DEEPEP_NUM_SMS: int = 24
DEFAULT_EP_SIZE: int = 32
MXFP8_WIRE_GROUP_SIZE: int = 32
# DeepEP's FP8 dispatch wire: float8_e4m3fn payload with one float32 scale per 128 hidden elements.
DEEPEP_FP8_BLOCK: int = 128
FP8_E4M3_MAX: float = 448.0

BACKEND_DEEP_EP = "deep_ep"
BACKEND_ALL_TO_ALL = "all_to_all"
BACKEND_LOCAL = "local"

try:
    import deep_ep
except ImportError:
    deep_ep = None


def cast_to_deepep_fp8(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cast [num_tokens, hidden] to DeepEP's FP8 dispatch pair (float8_e4m3fn data, float32 scales)."""
    num_tokens, hidden = tokens.shape
    blocks = tokens.float().view(num_tokens, hidden // DEEPEP_FP8_BLOCK, DEEPEP_FP8_BLOCK)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    fp8 = (blocks * (FP8_E4M3_MAX / amax).unsqueeze(-1)).to(torch.float8_e4m3fn).view(num_tokens, hidden)
    return fp8, (amax / FP8_E4M3_MAX).contiguous()


def cast_from_deepep_fp8(fp8: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Inverse of :func:`cast_to_deepep_fp8`."""
    num_tokens, hidden = fp8.shape
    blocks = fp8.float().view(num_tokens, hidden // DEEPEP_FP8_BLOCK, DEEPEP_FP8_BLOCK)
    return (blocks * scales.view(num_tokens, -1, 1)).view(num_tokens, hidden).to(dtype)


def plan_rank_dispatch(
    topk_idx: torch.Tensor,
    num_experts: int,
    num_ranks: int,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Plan a deduplicated token -> rank dispatch (one copy of a token per rank that hosts any of its experts).

    Experts are laid out contiguously: rank r hosts experts [r * E, (r + 1) * E), E = num_experts // num_ranks.
    Negative entries of ``topk_idx`` are unused routes.

    Returns (send_token, send_rank, send_counts): the source token row and destination rank of each
    sent copy, ordered by destination rank then token, and the number of copies per rank.
    """
    if num_experts % num_ranks != 0:
        raise ValueError(f"num_experts ({num_experts}) must be divisible by the EP group size ({num_ranks})")
    if topk_idx.numel() > 0 and int(topk_idx.max()) >= num_experts:
        raise ValueError(f"topk_idx holds expert {int(topk_idx.max())} >= num_experts ({num_experts})")
    experts_per_rank = num_experts // num_ranks
    valid = topk_idx >= 0
    dest_rank = torch.div(topk_idx.clamp_min(0), experts_per_rank, rounding_mode="floor")
    is_token_in_rank = torch.zeros((topk_idx.shape[0], num_ranks + 1), dtype=torch.bool, device=topk_idx.device)
    # invalid routes land in the extra column, which is dropped
    is_token_in_rank.scatter_(1, torch.where(valid, dest_rank, torch.full_like(dest_rank, num_ranks)), True)
    is_token_in_rank = is_token_in_rank[:, :num_ranks]
    rank_token = is_token_in_rank.t().nonzero(as_tuple=False)  # row-major: sorted by rank, then token
    return rank_token[:, 1], rank_token[:, 0], is_token_in_rank.sum(dim=0).tolist()


class PRMDeepEPHierarchicalDispatcher:
    """Hierarchical EP dispatcher (default EP=32) with FP8 dispatch and BF16 combine.

    Contract, identical on every backend:
        ``dispatch(tokens, topk_idx, topk_weights)`` returns ``(recv_tokens, meta)`` where
        ``recv_tokens`` [num_recv, hidden] are the tokens this rank's experts must process, each token
        delivered once per rank (dedup), with ``meta["recv_topk_idx"]`` [num_recv, K] holding the
        rank-local expert index of each route (-1 for routes served by another rank) and
        ``meta["recv_topk_weights"]`` the matching weights. The caller reduces each received token over
        its local experts and passes the [num_recv, hidden] result to ``combine``, which returns the
        per-token sum over ranks in the original token shape.

    Backends (``self.backend``):
        - "deep_ep": deep_ep importable, CUDA device and an EP ``group``; real DeepEP Buffer.
        - "all_to_all": an EP ``group`` of more than one rank without deep_ep.
        - "local": no group (or a single-rank group); every expert is local.

    The distributed backends move data outside autograd (the FP8 wire is not differentiable): call
    them under ``torch.no_grad()`` or with detached tokens; a grad-tracking input raises.
    """

    def __init__(
        self,
        ep_size: int = DEFAULT_EP_SIZE,
        num_sms: int = DEFAULT_PRM_DEEPEP_NUM_SMS,
        group: Any | None = None,
        device: torch.device | None = None,
        num_experts: int | None = None,
    ):
        self.ep_size = ep_size
        self.num_sms = num_sms
        self.group = group
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.num_experts = num_experts
        self.buffer = None
        self._all_to_all = dist.all_to_all_single

        self.backend = self._resolve_backend()
        if self.backend != BACKEND_LOCAL:
            if num_experts is None:
                raise ValueError("num_experts is required to dispatch over an EP group")
            if group.size() != ep_size:
                raise ValueError(f"EP group has {group.size()} ranks but ep_size is {ep_size}")
            if num_experts % ep_size != 0:
                raise ValueError(f"num_experts ({num_experts}) must be divisible by ep_size ({ep_size})")
        if self.backend == BACKEND_DEEP_EP:
            self._apply_num_sms()

    def _resolve_backend(self) -> str:
        if self.group is None:
            return BACKEND_LOCAL
        if deep_ep is not None and self.device.type == "cuda":
            return BACKEND_DEEP_EP
        return BACKEND_ALL_TO_ALL if self.group.size() > 1 else BACKEND_LOCAL

    def _apply_num_sms(self) -> None:
        if hasattr(
            deep_ep.Buffer, "set_num_sms"
        ):  # config-access-exempt: DeepEP buffer version varies across optional native builds
            deep_ep.Buffer.set_num_sms(self.num_sms)

    def set_num_sms(self, num_sms: int) -> None:
        """Dynamically set the number of SMs dedicated to communication."""
        self.num_sms = num_sms
        if self.backend == BACKEND_DEEP_EP:
            self._apply_num_sms()

    def get_num_sms(self) -> int:
        """Return the number of SMs configured for communication."""
        return self.num_sms

    def _deepep_buffer(self, hidden_bytes: int) -> Any:
        """Return the DeepEP Buffer, (re)allocated when the hidden width outgrows it."""
        num_ranks = self.group.size()
        num_nvl_bytes, num_rdma_bytes = 0, 0
        for config in (deep_ep.Buffer.get_dispatch_config(num_ranks), deep_ep.Buffer.get_combine_config(num_ranks)):
            num_nvl_bytes = max(config.get_nvl_buffer_size_hint(hidden_bytes, num_ranks), num_nvl_bytes)
            if num_ranks > torch.cuda.device_count():  # the group spans nodes: internode RDMA buffers too
                num_rdma_bytes = max(config.get_rdma_buffer_size_hint(hidden_bytes, num_ranks), num_rdma_bytes)
        if (
            self.buffer is None
            or self.buffer.num_nvl_bytes < num_nvl_bytes
            or self.buffer.num_rdma_bytes < num_rdma_bytes
        ):
            self.buffer = deep_ep.Buffer(self.group, num_nvl_bytes, num_rdma_bytes)
        return self.buffer

    def _check_distributed_input(self, tensor: torch.Tensor) -> None:
        if tensor.requires_grad and torch.is_grad_enabled():
            raise RuntimeError(
                f"The '{self.backend}' dispatch backend runs outside autograd; detach the input or use torch.no_grad()"
            )

    def dispatch(
        self,
        tokens: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Dispatch tokens to the ranks hosting their selected experts over an FP8 wire."""
        orig_shape = tokens.shape
        hidden_dim = orig_shape[-1]
        tokens_2d = tokens.reshape(-1, hidden_dim)
        topk_idx_2d = topk_idx.reshape(tokens_2d.shape[0], -1)
        topk_weights_2d = None if topk_weights is None else topk_weights.reshape(tokens_2d.shape[0], -1)

        if self.backend == BACKEND_DEEP_EP:
            recv_tokens, backend_meta = self._dispatch_deep_ep(tokens_2d, topk_idx_2d, topk_weights_2d)
        elif self.backend == BACKEND_ALL_TO_ALL:
            recv_tokens, backend_meta = self._dispatch_all_to_all(tokens_2d, topk_idx_2d, topk_weights_2d)
        else:
            recv_tokens, backend_meta = self._dispatch_local(tokens_2d, topk_idx_2d, topk_weights_2d)
            recv_tokens = recv_tokens.view(orig_shape)

        meta = {
            "backend": self.backend,
            "orig_shape": orig_shape,
            "topk_idx": topk_idx,
            "topk_weights": topk_weights,
            "num_tokens": tokens_2d.shape[0],
            "hidden_dim": hidden_dim,
            **backend_meta,
        }
        return recv_tokens, meta

    def combine(
        self,
        expert_outputs: torch.Tensor,
        meta: dict[str, Any],
    ) -> torch.Tensor:
        """Return expert outputs to their source ranks over a BF16 wire and sum them per token."""
        orig_shape = meta["orig_shape"]
        if meta["backend"] == BACKEND_DEEP_EP:
            out = self._combine_deep_ep(expert_outputs, meta)
        elif meta["backend"] == BACKEND_ALL_TO_ALL:
            out = self._combine_all_to_all(expert_outputs, meta)
        else:
            out = expert_outputs
        out = out.view(*orig_shape)

        topk_weights = meta.get("topk_weights")
        if topk_weights is not None and topk_weights.dim() == 2 and topk_weights.shape[-1] == 1:
            out = out * topk_weights.to(out.dtype)

        return out

    # ---- local backend -------------------------------------------------------------------------

    def _dispatch_local(
        self,
        tokens_2d: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        fp8_tokens, scale = quantize_to_mxfp8(tokens_2d, group_size=MXFP8_WIRE_GROUP_SIZE)
        recv = dequantize_from_mxfp8(fp8_tokens, scale, group_size=MXFP8_WIRE_GROUP_SIZE, dtype=tokens_2d.dtype)
        return recv, {"recv_topk_idx": topk_idx, "recv_topk_weights": topk_weights}

    # ---- torch.distributed all-to-all backend --------------------------------------------------

    def _exchange(self, payload: torch.Tensor, send_counts: list[int], recv_counts: list[int]) -> torch.Tensor:
        """Row-wise all-to-all: send ``send_counts[r]`` rows to rank r, receive ``recv_counts[r]`` from it."""
        output = payload.new_empty((sum(recv_counts), *payload.shape[1:]))
        self._all_to_all(
            output,
            payload.contiguous(),
            output_split_sizes=recv_counts,
            input_split_sizes=send_counts,
            group=self.group,
        )
        return output

    def _dispatch_all_to_all(
        self,
        tokens_2d: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self._check_distributed_input(tokens_2d)
        num_ranks = self.group.size()
        experts_per_rank = self.num_experts // num_ranks
        hidden_dim = tokens_2d.shape[-1]
        send_token, send_rank, send_counts = plan_rank_dispatch(topk_idx, self.num_experts, num_ranks)

        counts = torch.tensor(send_counts, dtype=torch.long, device=tokens_2d.device)
        recv_counts = self._exchange(counts, [1] * num_ranks, [1] * num_ranks).tolist()

        # FP8 wire as raw bytes (E4M3 payload || block exponents): every c10d backend moves uint8
        fp8, scale_exp = quantize_to_mxfp8(tokens_2d.detach()[send_token], group_size=MXFP8_WIRE_GROUP_SIZE)
        wire = torch.cat((fp8.contiguous().view(torch.uint8), scale_exp), dim=-1)
        recv_wire = self._exchange(wire, send_counts, recv_counts)
        recv_tokens = dequantize_from_mxfp8(
            recv_wire[:, :hidden_dim].contiguous().view(torch.float8_e4m3fn),
            recv_wire[:, hidden_dim:],
            group_size=MXFP8_WIRE_GROUP_SIZE,
            dtype=tokens_2d.dtype,
        )

        # routes: rank-local expert index, -1 where the route is served by another rank
        sent_idx = topk_idx[send_token]
        on_dest = (sent_idx >= 0) & (
            torch.div(sent_idx.clamp_min(0), experts_per_rank, rounding_mode="floor") == send_rank.unsqueeze(-1)
        )
        local_idx = torch.where(
            on_dest, sent_idx - send_rank.unsqueeze(-1) * experts_per_rank, torch.full_like(sent_idx, -1)
        )
        recv_topk_idx = self._exchange(local_idx.long(), send_counts, recv_counts)
        recv_topk_weights = None
        if topk_weights is not None:
            sent_weights = torch.where(on_dest, topk_weights[send_token].float(), 0.0)
            recv_topk_weights = self._exchange(sent_weights, send_counts, recv_counts)

        return recv_tokens, {
            "recv_topk_idx": recv_topk_idx,
            "recv_topk_weights": recv_topk_weights,
            "send_token": send_token,
            "send_counts": send_counts,
            "recv_counts": recv_counts,
            "token_dtype": tokens_2d.dtype,
        }

    def _combine_all_to_all(self, expert_outputs: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
        self._check_distributed_input(expert_outputs)
        # BF16 wire as raw int16 bits, back along the reverse of the dispatch routes
        wire = (
            expert_outputs.detach().reshape(-1, meta["hidden_dim"]).to(torch.bfloat16).contiguous().view(torch.int16)
        )
        returned = self._exchange(wire, meta["recv_counts"], meta["send_counts"]).view(torch.bfloat16)
        combined = returned.new_zeros((meta["num_tokens"], meta["hidden_dim"]))
        combined.index_add_(0, meta["send_token"], returned)
        return combined.to(meta["token_dtype"])

    # ---- DeepEP backend ------------------------------------------------------------------------

    def _dispatch_deep_ep(
        self,
        tokens_2d: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self._check_distributed_input(tokens_2d)
        tokens_bf16 = tokens_2d.detach().to(torch.bfloat16).contiguous()
        buffer = self._deepep_buffer(hidden_bytes=tokens_bf16.size(1) * tokens_bf16.element_size())
        topk_idx = topk_idx.long().contiguous()
        num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, _ = (
            buffer.get_dispatch_layout(topk_idx, self.num_experts)
        )

        # FP8 dispatch needs whole 128-wide scale blocks; other widths go out as BF16
        use_fp8 = tokens_bf16.size(1) % DEEPEP_FP8_BLOCK == 0
        wire = cast_to_deepep_fp8(tokens_bf16) if use_fp8 else tokens_bf16
        recv_wire, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert, handle, _ = buffer.dispatch(
            wire,
            topk_idx=topk_idx,
            topk_weights=None if topk_weights is None else topk_weights.float().contiguous(),
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
        )
        if use_fp8:
            recv_tokens = cast_from_deepep_fp8(recv_wire[0], recv_wire[1], dtype=tokens_2d.dtype)
        else:
            recv_tokens = recv_wire.to(tokens_2d.dtype)
        return recv_tokens, {
            "recv_topk_idx": recv_topk_idx,
            "recv_topk_weights": recv_topk_weights,
            "num_recv_tokens_per_expert": num_recv_tokens_per_expert,
            "handle": handle,
            "fp8_dispatch": use_fp8,
            "token_dtype": tokens_2d.dtype,
        }

    def _combine_deep_ep(self, expert_outputs: torch.Tensor, meta: dict[str, Any]) -> torch.Tensor:
        self._check_distributed_input(expert_outputs)
        outputs_bf16 = expert_outputs.detach().reshape(-1, meta["hidden_dim"]).to(torch.bfloat16).contiguous()
        buffer = self._deepep_buffer(hidden_bytes=outputs_bf16.size(1) * outputs_bf16.element_size())
        combined, _, _ = buffer.combine(outputs_bf16, meta["handle"])
        return combined.to(meta["token_dtype"])


def _enter_stream(stream: Any) -> contextlib.AbstractContextManager:
    """Make ``stream`` the current CUDA stream for the enclosed block."""
    return torch.cuda.stream(stream)


class _StreamLane:
    """One execution lane: a CUDA stream plus the event marking the end of the work queued on it.

    With ``stream`` None (CPU) a lane runs its work inline, in program order.
    """

    def __init__(self, stream: Any | None) -> None:
        self.stream = stream
        self.done_event: Any | None = None

    @contextlib.contextmanager
    def run(self, *after: Any):
        """Queue the enclosed work on this lane once the given events (None entries are skipped) have fired."""
        if self.stream is None:
            yield
            return
        for event in after:
            if event is not None:
                self.stream.wait_event(event)
        with _enter_stream(self.stream):
            yield
        self.done_event = self.stream.record_event()


class DualMicrobatchOverlapScheduler:
    """Interleaves Forward(MB_{k+1}) and Backward(MB_k) for PP=1.

    Guarantees:
    1. Layer l activations for MB_k are released immediately upon completion of
       B_l(MB_k) before advancing F_l(MB_{k+1}).
    2. Peak live activation memory stays <= 1.05x serial single-microbatch execution.
    3. Accumulated trainable parameter gradients match serial single-microbatch
       accumulation within floating-point tolerance.

    On CUDA the two chains run on two real ``torch.cuda.Stream``s so their kernels overlap:
    ``compute_stream`` carries Forward(MB_k) and every backward chain (the only writer of ``.grad``);
    ``comm_stream`` carries the overlapped Forward(MB_{k+1}), i.e. the chain whose MoE layers issue
    the DeepEP dispatch / combine traffic. Cross-stream hand-offs are ordered with
    ``torch.cuda.Event``s (record on the producer, ``wait_event`` on the consumer), never with a
    blocking synchronize. Streams are created on first CUDA use unless passed in. On CPU the same
    code runs inline in the same order.
    """

    def __init__(
        self,
        layers: Sequence[nn.Module],
        compute_stream: torch.Stream | None = None,
        comm_stream: torch.Stream | None = None,
    ):
        self.layers = list(layers)
        self.num_layers = len(self.layers)
        self.compute_stream = compute_stream
        self.comm_stream = comm_stream
        self.live_activations_peak: int = 0

    def _open_lanes(self, device: torch.device) -> tuple[_StreamLane, _StreamLane, Any | None]:
        """Return (compute lane, comm lane, caller stream) for a run on ``device``."""
        if device.type != "cuda":
            return _StreamLane(None), _StreamLane(None), None
        if self.compute_stream is None:
            self.compute_stream = torch.cuda.Stream(device=device)
        if self.comm_stream is None:
            self.comm_stream = torch.cuda.Stream(device=device)
        return _StreamLane(self.compute_stream), _StreamLane(self.comm_stream), torch.cuda.current_stream(device)

    def run_serial(
        self,
        mb0_input: torch.Tensor,
        mb1_input: torch.Tensor,
        loss_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: x.sum(),
    ) -> tuple[torch.Tensor, int]:
        """Run standard serial single-microbatch execution.

        Forward(MB0) -> Backward(MB0) -> Forward(MB1) -> Backward(MB1).
        Returns total loss and peak live activation count.
        """
        # Zero existing gradients
        for p in self.get_trainable_parameters():
            p.grad = None

        # MB0 forward
        act0 = []
        x0 = mb0_input
        for layer in self.layers:
            act0.append(x0)
            x0 = layer(x0)
        peak_serial = len(act0)

        # MB0 backward
        loss0 = loss_fn(x0)
        loss0.backward()
        act0.clear()

        # MB1 forward
        act1 = []
        x1 = mb1_input
        for layer in self.layers:
            act1.append(x1)
            x1 = layer(x1)

        # MB1 backward (accumulates into existing p.grad)
        loss1 = loss_fn(x1)
        loss1.backward()
        act1.clear()

        return loss0 + loss1, peak_serial

    def _backward_layer(
        self,
        layer: nn.Module,
        saved_input: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> torch.Tensor:
        """B_l: accumulate the layer's parameter gradients and return the gradient of its input."""
        input_leaf = saved_input.detach().requires_grad_(True)
        output = layer(input_leaf)
        params = [p for p in layer.parameters() if p.requires_grad]
        grads = torch.autograd.grad(output, [input_leaf] + params, grad_outputs=grad_output, allow_unused=True)
        for p, g in zip(params, grads[1:], strict=True):
            if g is not None:
                p.grad = g if p.grad is None else p.grad + g
        return grads[0]

    def run_dual_microbatch(
        self,
        mb0_input: torch.Tensor,
        mb1_input: torch.Tensor,
        loss_fn: Callable[[torch.Tensor], torch.Tensor] = lambda x: x.sum(),
    ) -> tuple[torch.Tensor, int]:
        """Interleave Forward(MB1) and Backward(MB0).

        1. Forward(MB0) through all layers: act0[0..L-1] saved.
        2. At each layer l from L-1 down to 0:
           - Backward_l(MB0): consumes and deletes act0[l].
           - Forward_l(MB1): allocates act1[l] to replace freed memory.
        3. Backward(MB1) through all layers: act1[0..L-1] consumed and freed.

        Peak live activation layers at any moment is <= num_layers + 1.

        On CUDA, step 2's Backward(MB0) chain (compute stream) and Forward(MB1) chain (comm stream)
        share no tensors, so they overlap; step 3 waits for the Forward(MB1) event before it starts.
        """
        for p in self.get_trainable_parameters():
            p.grad = None

        compute, comm, caller_stream = self._open_lanes(mb0_input.device)
        # inputs were produced on the caller's stream: both lanes start after it
        inputs_ready = None if caller_stream is None else caller_stream.record_event()

        act0: list[torch.Tensor | None] = [None] * self.num_layers
        act1: list[torch.Tensor | None] = [None] * self.num_layers
        current_live = 0
        peak_live = 0

        # Step 1: Forward MB0
        with compute.run(inputs_ready):
            x0 = mb0_input
            for l_idx, layer in enumerate(self.layers):
                act0[l_idx] = x0
                current_live += 1
                peak_live = max(peak_live, current_live)
                x0 = layer(x0)

            loss0 = loss_fn(x0)
            loss0_val = loss0.detach()
            grad_x0 = torch.autograd.grad(loss0, x0, retain_graph=False)[0]
            del loss0, x0

        # Step 2: Interleaved layer-by-layer Backward(MB0) and Forward(MB1)
        x1 = mb1_input
        forward_ready = inputs_ready
        for l_idx in reversed(range(self.num_layers)):
            saved_inp0 = act0[l_idx]
            assert saved_inp0 is not None

            # Backward step on layer l for MB0
            with compute.run():
                grad_x0 = self._backward_layer(self.layers[l_idx], saved_inp0, grad_x0)

            # IMMEDIATELY release layer l's saved activations for MB0!
            del saved_inp0
            act0[l_idx] = None
            current_live -= 1

            # Advance Forward on layer (num_layers - 1 - l_idx) for MB1
            fwd_l_idx = self.num_layers - 1 - l_idx
            act1[fwd_l_idx] = x1
            current_live += 1
            peak_live = max(peak_live, current_live)
            with comm.run(forward_ready):
                x1 = self.layers[fwd_l_idx](x1)
            forward_ready = None  # later forward steps are ordered by the comm stream itself

        # Step 3: Backward MB1, once the comm stream has produced Forward(MB1)
        with compute.run(comm.done_event):
            loss1 = loss_fn(x1)
            loss1_val = loss1.detach()
            grad_x1 = torch.autograd.grad(loss1, x1, retain_graph=False)[0]
            del loss1, x1

            for l_idx in reversed(range(self.num_layers)):
                saved_inp1 = act1[l_idx]
                assert saved_inp1 is not None
                grad_x1 = self._backward_layer(self.layers[l_idx], saved_inp1, grad_x1)

                # Immediately release MB1 layer activations
                del saved_inp1
                act1[l_idx] = None
                current_live -= 1

            total_loss = loss0_val + loss1_val

        # hand the results (and every buffer both lanes touched) back to the caller's stream
        if caller_stream is not None:
            caller_stream.wait_event(compute.done_event)
            caller_stream.wait_event(comm.done_event)

        self.live_activations_peak = peak_live
        return total_loss, peak_live

    def get_trainable_parameters(self) -> list[nn.Parameter]:
        """Return all trainable parameters in the scheduled layers."""
        params = []
        for layer in self.layers:
            for p in layer.parameters():
                if p.requires_grad:
                    params.append(p)
        return params
