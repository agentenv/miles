"""The frozen Kimi-K3.1 prefix the Stage-1 router reads: the token embedding and layers ``0..router_layer_idx``.

The offline router fit (``miles.backends.megatron_utils.prm_fit_router``) needs the output of layer
``DEFAULT_PRM_ROUTER_LAYER_IDX = 2`` for every corpus turn, and nothing deeper. This module rebuilds exactly those
layers in plain torch from the HF safetensors checkpoint (the full 93-layer release, or a 16 / 4-layer cut), reading
only the embedding and the prefix layers' tensors, so the fit runs on one GPU or a CPU host without Megatron, TE or
the training cluster.

Each piece follows the training path it stands in for, the Megatron Kimi-K3.1 the trainer routes in:

* ``KimiK3TransformerLayer._forward_layer``: the attention-residual prefix sum and snapshot bank
  (``attn_res_aggregate`` from ``kimi_k3.ops``, the training implementation itself), TE RMSNorm input / pre-MLP norms.
* ``KimiDeltaAttention`` (``miles_plugins.models.linear_attn``): q / k / v projections with one causal SiLU short
  conv each, the low-rank forget gate ``f_b(f_a(x))`` bounded as ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))``
  (fla ``safe_gate``), ``sigmoid(b)`` beta, L2-normalised q / k, the chunked delta rule, and the sigmoid-gated RMSNorm
  before ``o_proj``. With ``kda_backend="fla"`` (CUDA and flash-linear-attention installed) the recurrence is fla's
  ``chunk_kda`` with the trainer's exact arguments; ``"torch"`` is a port of fla's chunked reference.
* Megatron ``MoELayer`` with latent experts: fp32 sigmoid router, ``e_score_correction_bias`` for selection only,
  top-k probabilities renormalised and scaled; ``fc1_latent_proj`` before the experts, probabilities applied after
  the SiTU activation (``TEGroupedMLP``), ``routed_expert_norm`` and ``fc2_latent_proj`` after the combine, shared
  experts on the full hidden states. MXFP4 experts are dequantised with ``miles.utils.mxfp4`` (bit-exact).
* Layer 0's dense SiTU MLP.

Documents are isolated as in a packed ``cu_seqlens`` microbatch: the short convs and the KDA state restart at every
document start; everything else is per token. Only KDA prefix layers are supported (K3.1's layers 0..2 are KDA; the
first MLA layer is 3): a router layer past the first MLA layer is rejected.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4_lut, quantize_mxfp4
from miles_plugins.models.kimi_k3.kda_layout import kimi_k3_kda_layers
from miles_plugins.models.kimi_k3.ops import KimiRMSNorm, attn_res_aggregate, situ_and_mul

logger = logging.getLogger(__name__)

HF_TEXT_PREFIXES = ("language_model.model.", "model.")
KDA_BACKENDS = ("auto", "fla", "torch")
KDA_CHUNK_SIZE = 64
L2NORM_EPS = 1e-6  # fla l2norm_fwd


# --------------------------------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class KimiK31PrefixConfig:
    """The text-config fields the prefix layers need, read from the checkpoint's ``config.json``."""

    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    rms_norm_eps: float
    kda_layer_numbers: tuple[int, ...]  # 1-based, as Megatron's ``config.kimi_kda_layers``
    first_k_dense_replace: int
    moe_layer_freq: int
    intermediate_size: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_token: int
    num_shared_experts: int
    routed_expert_hidden_size: int
    latent_moe_use_norm: bool
    routed_scaling_factor: float
    kda_num_heads: int
    kda_head_dim: int
    short_conv_kernel_size: int
    gate_lower_bound: float
    attn_res_block_size: int
    situ_beta: float
    situ_linear_beta: float

    @classmethod
    def from_hf_config(cls, config: Mapping[str, Any]) -> KimiK31PrefixConfig:
        """From a ``config.json`` dict: the K3.1 multimodal wrapper (``text_config``) or a bare text config."""
        text = config.get("text_config", config)
        linear = text["linear_attn_config"]
        if text.get("moe_router_activation_func", "sigmoid") != "sigmoid":
            raise ValueError(f"only the sigmoid MoE router is supported, got {text['moe_router_activation_func']!r}")
        if text.get("num_expert_group", 1) not in (None, 1):
            raise ValueError(
                f"group-limited MoE routing is not supported (num_expert_group={text['num_expert_group']})"
            )
        if linear["num_heads"] * linear["head_dim"] <= 0:
            raise ValueError(f"bad linear_attn_config {linear}")
        num_layers = int(text["num_hidden_layers"])
        return cls(
            hidden_size=int(text["hidden_size"]),
            vocab_size=int(text["vocab_size"]),
            num_hidden_layers=num_layers,
            rms_norm_eps=float(text["rms_norm_eps"]),
            # the same table the Megatron bridge builds the KDA / MLA layout from
            kda_layer_numbers=kimi_k3_kda_layers(SimpleNamespace(linear_attn_config=linear), num_layers),
            first_k_dense_replace=int(text["first_k_dense_replace"]),
            moe_layer_freq=int(text.get("moe_layer_freq", 1)),
            intermediate_size=int(text["intermediate_size"]),
            moe_intermediate_size=int(text["moe_intermediate_size"]),
            num_experts=int(text["num_experts"]),
            num_experts_per_token=int(text["num_experts_per_token"]),
            num_shared_experts=int(text.get("num_shared_experts", 0)),
            routed_expert_hidden_size=int(text["routed_expert_hidden_size"]),
            latent_moe_use_norm=bool(text.get("latent_moe_use_norm", True)),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 1.0)),
            kda_num_heads=int(linear["num_heads"]),
            kda_head_dim=int(linear["head_dim"]),
            short_conv_kernel_size=int(linear["short_conv_kernel_size"]),
            gate_lower_bound=float(linear["gate_lower_bound"]),
            attn_res_block_size=int(text["attn_res_block_size"]),
            situ_beta=float(text.get("activation_situ_beta", 4.0)),
            situ_linear_beta=float(text.get("activation_situ_linear_beta", 25.0)),
        )

    def is_kda_layer(self, layer_idx: int) -> bool:
        return layer_idx + 1 in self.kda_layer_numbers

    def is_moe_layer(self, layer_idx: int) -> bool:
        """The Megatron bridge's ``moe_layer_freq`` rule: dense before ``first_k_dense_replace``."""
        return layer_idx >= self.first_k_dense_replace and layer_idx % self.moe_layer_freq == 0

    def layer_kind(self, layer_idx: int) -> str:
        return (
            f"{'kda' if self.is_kda_layer(layer_idx) else 'mla'}+{'moe' if self.is_moe_layer(layer_idx) else 'dense'}"
        )


# --------------------------------------------------------------------------------------------------------------------
# Tensor sources
# --------------------------------------------------------------------------------------------------------------------


class SafetensorsCheckpoint:
    """Lazy reader of an HF safetensors checkpoint directory. Opens a shard only when one of its tensors is read and
    records every tensor name read (``read_names``), so callers can prove which layers were touched."""

    def __init__(self, checkpoint_dir: str):
        from safetensors import safe_open  # deferred: only the real-checkpoint path needs it

        self._safe_open = safe_open
        self.checkpoint_dir = checkpoint_dir
        index_path = os.path.join(checkpoint_dir, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as f:
                self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(checkpoint_dir, "model.safetensors")
            if not os.path.isfile(single):
                raise FileNotFoundError(
                    f"{checkpoint_dir} has neither model.safetensors.index.json nor model.safetensors"
                )
            with self._safe_open(single, framework="pt", device="cpu") as handle:
                self.weight_map = {name: "model.safetensors" for name in handle.keys()}
        self._handles: dict[str, Any] = {}
        self.read_names: set[str] = set()

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        handle = self._handles.get(shard)
        if handle is None:
            handle = self._handles[shard] = self._safe_open(
                os.path.join(self.checkpoint_dir, shard), framework="pt", device="cpu"
            )
        self.read_names.add(name)
        return handle.get_tensor(name)

    def shards_read(self) -> list[str]:
        return sorted({self.weight_map[name] for name in self.read_names})


class DictTensorSource:
    """In-memory tensors under their HF names (the synthetic smoke checkpoint), with the same ``read_names`` record."""

    def __init__(self, tensors: Mapping[str, torch.Tensor]):
        self.tensors = dict(tensors)
        self.read_names: set[str] = set()

    def has(self, name: str) -> bool:
        return name in self.tensors

    def get(self, name: str) -> torch.Tensor:
        self.read_names.add(name)
        return self.tensors[name]


class _OnDevice:
    """A tensor source whose tensors land on ``device`` as they are read (never all on the host at once)."""

    def __init__(self, source: SafetensorsCheckpoint | DictTensorSource, device: torch.device):
        self.source, self.device = source, device

    def has(self, name: str) -> bool:
        return self.source.has(name)

    def get(self, name: str) -> torch.Tensor:
        return self.source.get(name).to(self.device)


def load_hf_config(checkpoint_dir: str) -> dict[str, Any]:
    with open(os.path.join(checkpoint_dir, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def _text_prefix(source: SafetensorsCheckpoint | DictTensorSource) -> str:
    for prefix in HF_TEXT_PREFIXES:
        if source.has(f"{prefix}embed_tokens.weight"):
            return prefix
    raise KeyError(f"no embed_tokens.weight under any of {HF_TEXT_PREFIXES}")


# --------------------------------------------------------------------------------------------------------------------
# Numerics
# --------------------------------------------------------------------------------------------------------------------


class TERMSNorm(nn.Module):
    """Transformer Engine's RMSNorm (the layer's ``input_layernorm`` / ``pre_mlp_layernorm`` / ``routed_expert_norm``):
    normalised and scaled in fp32, cast back to the input dtype."""

    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normalized = x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


def _segments(cu_seqlens: Sequence[int]) -> list[tuple[int, int]]:
    return [(int(s), int(e)) for s, e in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True) if int(e) > int(s)]


def _positions_in_document(seq_len: int, cu_seqlens: Sequence[int], device: torch.device) -> torch.Tensor:
    """``[T]`` offset of every token from the start of its document."""
    positions = torch.arange(seq_len, device=device)
    starts = torch.zeros(seq_len, dtype=torch.long, device=device)
    for start, end in _segments(cu_seqlens):
        starts[start:end] = start
    return positions - starts


def causal_short_conv_silu(x: torch.Tensor, weight: torch.Tensor, cu_seqlens: Sequence[int]) -> torch.Tensor:
    """Depthwise causal conv + SiLU of ``x`` ``[T, C]`` with ``weight`` ``[C, K]``, restarting at every document start
    (fla ``causal_conv1d`` with ``cu_seqlens``): ``y[t] = silu(sum_j w[:, j] * x[t - K + 1 + j])`` over the tokens of
    ``t``'s own document. Computed in fp32 as K shifted products, returned in ``x``'s dtype."""
    kernel = weight.shape[-1]
    x_f, w = x.float(), weight.float()
    positions = _positions_in_document(x.shape[0], cu_seqlens, x.device)
    y = x_f * w[:, kernel - 1]
    for shift in range(1, kernel):
        shifted = F.pad(x_f[:-shift], (0, 0, shift, 0)) if shift < x.shape[0] else torch.zeros_like(x_f)
        y = y + shifted * (positions >= shift).unsqueeze(-1) * w[:, kernel - 1 - shift]
    return F.silu(y).to(x.dtype)


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + L2NORM_EPS)


def kda_lower_bound_gate(
    g: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor, lower_bound: float
) -> torch.Tensor:
    """fla's bounded KDA gate: ``lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`` in fp32, ``g`` ``[..., H, K]``."""
    num_heads = g.shape[-2]
    inner = g.float() + dt_bias.float().view(num_heads, -1)
    return lower_bound * torch.sigmoid(A_log.float().view(num_heads, 1).exp() * inner)


def kda_recurrent_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """fla ``naive_recurrent_kda`` for one sequence (step by step; for tests): q / k already L2-normalised,
    ``g`` the bounded log-decay ``[T, H, K]``, ``beta`` ``[T, H]`` -> ``[T, H, V]`` fp32."""
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    num_heads, head_k = q.shape[1], q.shape[2]
    q = q * head_k**-0.5
    state = q.new_zeros(num_heads, head_k, v.shape[-1])
    out = torch.zeros_like(v)
    for t in range(q.shape[0]):
        state = state * g[t].exp()[..., None]
        delta = v[t] - (k[t][..., None] * state).sum(-2)
        state = state + torch.einsum("hk,hv->hkv", beta[t][..., None] * k[t], delta)
        out[t] = torch.einsum("hk,hkv->hv", q[t], state)
    return out


def kda_chunk_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: Sequence[int] | None = None,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """fla ``naive_chunk_kda`` over packed documents: inputs as :func:`kda_recurrent_reference` (``[T, H, ...]``),
    the state restarting at every ``cu_seqlens`` document start; ``[T, H, V]`` fp32.

    Each document is zero-padded to whole chunks (a zero key / value / log-decay changes no earlier output), so the
    chunks of all documents share the intra-chunk work and only the inter-chunk state update runs chunk by chunk.
    The chunk size changes only the order of the exact computation; by default it is fla's 64, shrunk to the next
    power of two of the longest document when all are shorter (short documents then pad less)."""
    seq_len, num_heads, head_k = q.shape
    segments = _segments([0, seq_len] if cu_seqlens is None else cu_seqlens)
    if chunk_size is None:
        longest = max((end - start for start, end in segments), default=1)
        chunk_size = min(KDA_CHUNK_SIZE, 1 << max(0, longest - 1).bit_length())
    pieces = {name: [] for name in ("q", "k", "v", "g", "beta")}
    starts_doc, keep = [], []
    for start, end in segments:
        pad = -(end - start) % chunk_size
        for name, t in zip(pieces, (q, k, v, g, beta), strict=True):
            piece = t[start:end].float()
            pieces[name].append(F.pad(piece, (0, 0) * (t.dim() - 1) + (0, pad)) if pad else piece)
        n_chunks = (end - start + pad) // chunk_size
        starts_doc.extend([True] + [False] * (n_chunks - 1))
        keep.append((start, end, end - start + pad))
    num_chunks = len(starts_doc)

    def chunks(name: str) -> torch.Tensor:  # [T', H, ...] -> [H, N, C, ...]
        t = torch.cat(pieces[name])
        return t.reshape(num_chunks, chunk_size, num_heads, *t.shape[2:]).movedim(2, 0)

    q_c, k_c, v_c, g_c, beta_c = chunks("q") * head_k**-0.5, chunks("k"), chunks("v"), chunks("g"), chunks("beta")
    g_c = g_c.cumsum(-2)
    eye = torch.eye(chunk_size, dtype=torch.float32, device=q.device)

    # intra-chunk WY representation; entries with c <= i overflow in exp and are masked to 0 right after
    lower = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    a_kk = torch.zeros(*g_c.shape[:-1], chunk_size, dtype=torch.float32, device=q.device)
    for i in range(chunk_size):
        a_kk[..., i] = torch.einsum("...cd,...d->...c", k_c * (g_c - g_c[..., i : i + 1, :]).exp(), k_c[..., i, :])
    a_kk = -(a_kk * beta_c[..., None]).masked_fill(lower, 0)
    for i in range(1, chunk_size):
        a_kk[..., i, :i] = a_kk[..., i, :i].clone() + (a_kk[..., i, :, None].clone() * a_kk[..., :, :i].clone()).sum(
            -2
        )
    a_kk = (a_kk + eye) * beta_c[..., None, :]
    w = a_kk @ (g_c.exp() * k_c)
    u = a_kk @ v_c

    # intra-chunk query-key scores; entries with j > c overflow and are masked
    strict_upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    a_qk = torch.zeros_like(a_kk)
    for j in range(chunk_size):
        a_qk[..., j] = torch.einsum("...cd,...d->...c", q_c * (g_c - g_c[..., j : j + 1, :]).exp(), k_c[..., j, :])
    a_qk = a_qk.masked_fill(strict_upper, 0)

    state = q.new_zeros(num_heads, head_k, v.shape[-1], dtype=torch.float32)
    out = torch.zeros_like(v_c)
    for n in range(num_chunks):
        if starts_doc[n]:
            state = torch.zeros_like(state)
        g_n, k_n = g_c[:, n], k_c[:, n]
        v_n = u[:, n] - w[:, n] @ state
        out[:, n] = (q_c[:, n] * g_n.exp()) @ state + a_qk[:, n] @ v_n
        state = state * g_n[:, -1].exp()[..., None]
        state = state + ((g_n[:, -1:] - g_n).exp() * k_n).transpose(-1, -2) @ v_n
    flat = out.movedim(0, 2).reshape(num_chunks * chunk_size, num_heads, -1)
    result = torch.empty(seq_len, num_heads, v.shape[-1], dtype=torch.float32, device=q.device)
    offset = 0
    for start, end, padded in keep:
        result[start:end] = flat[offset : offset + end - start]
        offset += padded
    return result


def resolve_kda_backend(requested: str, device: torch.device) -> str:
    """``auto``: fla's ``chunk_kda`` (the trainer's kernel) on CUDA when importable, else the torch port."""
    if requested not in KDA_BACKENDS:
        raise ValueError(f"kda_backend must be one of {KDA_BACKENDS}, got {requested!r}")
    if requested == "torch":
        return "torch"
    try:
        from fla.ops.kda import chunk_kda  # noqa: F401  (deferred: optional CUDA dependency)

        available = device.type == "cuda"
    except ImportError:
        available = False
    if requested == "fla" and not available:
        raise RuntimeError("kda_backend='fla' needs CUDA and flash-linear-attention (fla.ops.kda)")
    return "fla" if available else "torch"


# --------------------------------------------------------------------------------------------------------------------
# Layers
# --------------------------------------------------------------------------------------------------------------------


def _frozen(tensor: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(tensor, requires_grad=False)


class KDAAttention(nn.Module):
    """One KDA ``self_attn`` in the Kimi-K3 HF layout (``KimiDeltaAttention`` + its ``LinearAttentionLayer``)."""

    PROJECTIONS = ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj", "f_b_proj", "o_proj")

    def __init__(self, config: KimiK31PrefixConfig, get: Callable[[str], torch.Tensor], dtype, backend: str):
        super().__init__()
        self.num_heads, self.head_dim = config.kda_num_heads, config.kda_head_dim
        self.lower_bound, self.eps, self.backend = config.gate_lower_bound, config.rms_norm_eps, backend
        for name in self.PROJECTIONS:
            setattr(self, name, _frozen(get(f"{name}.weight").to(dtype)))
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            weight = get(f"{name}.weight").float()
            setattr(self, name, _frozen(weight.reshape(weight.shape[0], -1)))  # HF [C, 1, K] -> [C, K]
        A_log = get("A_log").float().reshape(-1)
        self.A_log = _frozen(A_log[: self.num_heads])  # the bridge keeps the first num_heads entries
        self.dt_bias = _frozen(get("dt_bias").float().reshape(-1))
        self.o_norm = _frozen(get("o_norm.weight").to(dtype))

    def forward(self, x: torch.Tensor, cu_seqlens: Sequence[int]) -> torch.Tensor:
        seq_len, heads, dim = x.shape[0], self.num_heads, self.head_dim
        q = causal_short_conv_silu(F.linear(x, self.q_proj), self.q_conv1d, cu_seqlens)
        k = causal_short_conv_silu(F.linear(x, self.k_proj), self.k_conv1d, cu_seqlens)
        v = causal_short_conv_silu(F.linear(x, self.v_proj), self.v_conv1d, cu_seqlens)
        decay = F.linear(F.linear(x, self.f_a_proj), self.f_b_proj)
        beta = F.linear(x, self.b_proj).float().sigmoid()
        shape = (seq_len, heads, dim)
        core = self._recurrence(q.view(shape), k.view(shape), v.view(shape), decay.view(shape), beta, cu_seqlens)
        gate = F.linear(x, self.g_proj)
        core = self._gated_rms_norm(core.reshape(-1, dim), gate.reshape(-1, dim))
        return F.linear(core.reshape(seq_len, -1), self.o_proj)

    def _recurrence(self, q, k, v, decay, beta, cu_seqlens) -> torch.Tensor:
        if self.backend == "fla":
            from fla.ops.kda import chunk_kda  # deferred: optional CUDA dependency

            out, _ = chunk_kda(
                q=q.unsqueeze(0),
                k=k.unsqueeze(0),
                v=v.unsqueeze(0),
                g=decay.unsqueeze(0),
                beta=beta.unsqueeze(0),
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                safe_gate=True,
                lower_bound=self.lower_bound,
                transpose_state_layout=True,
                cu_seqlens=torch.tensor(list(cu_seqlens), dtype=torch.int32, device=q.device),
            )
            return out[0]
        g = kda_lower_bound_gate(decay, self.A_log, self.dt_bias, self.lower_bound)
        out = kda_chunk_torch(_l2norm(q.float()), _l2norm(k.float()), v, g, beta, cu_seqlens=cu_seqlens)
        return out.to(v.dtype)

    def _gated_rms_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """fla ``rms_norm_gated`` with the sigmoid activation: normalise, scale, then gate, in fp32."""
        x_f = x.float()
        y = x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps) * self.o_norm.float()
        return (y * torch.sigmoid(gate.float())).to(x.dtype)


class GatedSiTUMLP(nn.Module):
    """``fc2(situ_and_mul(fc1(x)))`` with ``fc1 = [gate; up]``: layer 0's dense MLP and the shared experts."""

    def __init__(self, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, betas: tuple[float, float], dtype):
        super().__init__()
        self.fc1 = _frozen(torch.cat([gate, up], dim=0).to(dtype))
        self.fc2 = _frozen(down.to(dtype))
        self.betas = betas

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(situ_and_mul(F.linear(x, self.fc1), *self.betas), self.fc2)


class RoutedExperts(nn.Module):
    """The routed experts of one MoE layer, ``fc1 = [w1; w3]`` ``[2F, L]`` and ``fc2 = w2`` ``[L, F]`` per expert, kept
    as the checkpoint's MXFP4 codes + E8M0 scales (dequantised per forward, exactly) or as BF16."""

    def __init__(
        self, num_experts: int, get: Callable[[str], torch.Tensor], has: Callable[[str], bool], dtype, keep_bf16
    ):
        super().__init__()
        self.mxfp4 = has("experts.0.w1.weight_packed")
        self.keep_bf16 = keep_bf16 or not self.mxfp4
        self.dtype = dtype
        # one preallocated [E, ...] tensor per piece, filled expert by expert: no second copy of a layer's experts
        stacked: dict[str, torch.Tensor] = {}
        for expert in range(num_experts):
            for name, tensor in self._expert_tensors(expert, get).items():
                if name not in stacked:
                    stacked[name] = torch.empty(num_experts, *tensor.shape, dtype=tensor.dtype, device=tensor.device)
                stacked[name][expert].copy_(tensor)
        for name, tensor in stacked.items():
            if self.keep_bf16:
                setattr(self, name, _frozen(tensor))
            else:
                self.register_buffer(name, tensor)

    def _expert_tensors(self, expert: int, get: Callable[[str], torch.Tensor]) -> dict[str, torch.Tensor]:
        """One expert's pieces: ``fc1`` / ``fc2`` in BF16, or their MXFP4 codes and scales (``fc1`` rows: w1, w3)."""
        e = f"experts.{expert}."
        if not self.mxfp4:
            fc1 = torch.cat([get(f"{e}w1.weight"), get(f"{e}w3.weight")], dim=0).to(self.dtype)
            return {"fc1": fc1, "fc2": get(f"{e}w2.weight").to(self.dtype)}
        pieces = {
            "fc1_packed": torch.cat([get(f"{e}w1.weight_packed"), get(f"{e}w3.weight_packed")], dim=0),
            "fc1_scale": torch.cat([get(f"{e}w1.weight_scale"), get(f"{e}w3.weight_scale")], dim=0),
            "fc2_packed": get(f"{e}w2.weight_packed"),
            "fc2_scale": get(f"{e}w2.weight_scale"),
        }
        if not self.keep_bf16:
            return pieces
        return {
            "fc1": dequantize_mxfp4_lut(pieces["fc1_packed"], pieces["fc1_scale"], MXFP4_GROUP_SIZE).to(self.dtype),
            "fc2": dequantize_mxfp4_lut(pieces["fc2_packed"], pieces["fc2_scale"], MXFP4_GROUP_SIZE).to(self.dtype),
        }

    def weights(self, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keep_bf16:
            return self.fc1[expert], self.fc2[expert]
        fc1 = dequantize_mxfp4_lut(self.fc1_packed[expert], self.fc1_scale[expert], MXFP4_GROUP_SIZE).to(self.dtype)
        fc2 = dequantize_mxfp4_lut(self.fc2_packed[expert], self.fc2_scale[expert], MXFP4_GROUP_SIZE).to(self.dtype)
        return fc1, fc2


class LatentMoE(nn.Module):
    """Megatron's latent ``MoELayer`` as Kimi-K3.1 configures it (see the module docstring)."""

    def __init__(self, config: KimiK31PrefixConfig, get, has, dtype, keep_experts_bf16: bool):
        super().__init__()
        self.top_k, self.scaling = config.num_experts_per_token, config.routed_scaling_factor
        self.betas = (config.situ_beta, config.situ_linear_beta)
        self.router = _frozen(get("gate.weight").to(dtype))
        self.expert_bias = _frozen(get("gate.e_score_correction_bias").float())
        self.fc1_latent = _frozen(get("routed_expert_down_proj.weight").to(dtype))
        self.fc2_latent = _frozen(get("routed_expert_up_proj.weight").to(dtype))
        self.latent_norm = (
            TERMSNorm(get("routed_expert_norm.weight").to(dtype), config.rms_norm_eps)
            if config.latent_moe_use_norm
            else nn.Identity()
        )
        self.shared = (
            GatedSiTUMLP(
                get("shared_experts.gate_proj.weight"),
                get("shared_experts.up_proj.weight"),
                get("shared_experts.down_proj.weight"),
                self.betas,
                dtype,
            )
            if config.num_shared_experts > 0
            else None
        )
        self.experts = RoutedExperts(config.num_experts, get, has, dtype, keep_experts_bf16)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(probs [T, k] fp32, experts [T, k])``: Megatron ``topk_routing_with_score_function`` (sigmoid)."""
        scores = torch.sigmoid(F.linear(x.float(), self.router.float()))
        _, top = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1)
        probs = torch.gather(scores, dim=1, index=top)
        if self.top_k > 1:
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20)
        return probs * self.scaling, top

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs, top = self.route(x)
        latent = F.linear(x, self.fc1_latent)
        combined = torch.zeros(latent.shape, dtype=torch.float32, device=latent.device)
        flat_expert = top.reshape(-1)
        flat_token = torch.arange(x.shape[0], device=x.device).repeat_interleave(self.top_k)
        flat_prob = probs.reshape(-1)
        for expert in torch.unique(flat_expert).tolist():
            hit = flat_expert == expert
            tokens = flat_token[hit]
            fc1, fc2 = self.experts.weights(expert)
            act = situ_and_mul(F.linear(latent[tokens], fc1), *self.betas)
            act = (act * flat_prob[hit].unsqueeze(-1)).to(latent.dtype)  # TEGroupedMLP: probs after the activation
            combined.index_add_(0, tokens, F.linear(act, fc2).float())
        out = F.linear(self.latent_norm(combined.to(latent.dtype)), self.fc2_latent)
        return out if self.shared is None else out + self.shared(x)


class PrefixLayer(nn.Module):
    """One ``KimiK3TransformerLayer`` (KDA attention) without PRM: attention-residual bank and prefix sum."""

    def __init__(self, layer_idx: int, config: KimiK31PrefixConfig, source, prefix: str, dtype, backend, keep_bf16):
        super().__init__()
        if not config.is_kda_layer(layer_idx):
            raise NotImplementedError(
                f"layer {layer_idx} is {config.layer_kind(layer_idx)}: the router-fit prefix runs KDA layers only "
                "(Kimi-K3.1's layers 0..2); route on an earlier layer"
            )
        self.layer_idx = layer_idx
        self.is_block_write = layer_idx % config.attn_res_block_size == 0
        base = f"{prefix}layers.{layer_idx}."

        def get(name: str) -> torch.Tensor:
            return source.get(base + name)

        eps = config.rms_norm_eps
        self.input_layernorm = TERMSNorm(get("input_layernorm.weight").to(dtype), eps)
        self.pre_mlp_layernorm = TERMSNorm(get("post_attention_layernorm.weight").to(dtype), eps)
        self.self_attention_res_norm, self.self_attention_res_proj = self._res_score(get, "self_attention", eps, dtype)
        self.mlp_res_norm, self.mlp_res_proj = self._res_score(get, "mlp", eps, dtype)
        self.attention = KDAAttention(config, lambda name: get(f"self_attn.{name}"), dtype, backend)
        if config.is_moe_layer(layer_idx):
            self.mlp = LatentMoE(
                config,
                lambda name: get(f"block_sparse_moe.{name}"),
                lambda name: source.has(f"{base}block_sparse_moe.{name}"),
                dtype,
                keep_bf16,
            )
        else:
            self.mlp = GatedSiTUMLP(
                get("mlp.gate_proj.weight"),
                get("mlp.up_proj.weight"),
                get("mlp.down_proj.weight"),
                (config.situ_beta, config.situ_linear_beta),
                dtype,
            )

    @staticmethod
    def _res_score(get, name: str, eps: float, dtype) -> tuple[KimiRMSNorm, nn.Linear]:
        norm_weight, proj_weight = get(f"{name}_res_norm.weight"), get(f"{name}_res_proj.weight")
        norm = KimiRMSNorm(norm_weight.shape[0], eps, dtype=dtype)
        proj = nn.Linear(proj_weight.shape[1], 1, bias=False, dtype=dtype)
        norm.weight, proj.weight = _frozen(norm_weight.to(dtype)), _frozen(proj_weight.to(dtype))
        return norm, proj

    def forward(
        self, prefix_sum: torch.Tensor, block_residual: torch.Tensor, cu_seqlens: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if block_residual.shape[-2] > 0:
            attention_input = attn_res_aggregate(
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.input_layernorm,
                chunk=0,
                fused=False,
            )
        else:
            attention_input = self.input_layernorm(prefix_sum)
        if self.is_block_write:
            block_residual = torch.cat((block_residual, prefix_sum.unsqueeze(-2)), dim=-2)
        attention_output = self.attention(attention_input, cu_seqlens)
        prefix_sum = attention_output if self.is_block_write else prefix_sum + attention_output
        mlp_input = attn_res_aggregate(
            prefix_sum,
            block_residual,
            self.mlp_res_proj,
            self.mlp_res_norm,
            self.pre_mlp_layernorm,
            chunk=0,
            fused=False,
        )
        return prefix_sum + self.mlp(mlp_input), block_residual


class KimiK31FrozenPrefix(nn.Module):
    """Embedding + layers ``0..router_layer_idx`` of a frozen Kimi-K3.1; ``forward`` returns the router layer's output
    ``[T, hidden]``, the tensor ``PRMMicrobatchContext.maybe_route`` hands the Stage-1 router."""

    def __init__(
        self,
        config: KimiK31PrefixConfig,
        source: SafetensorsCheckpoint | DictTensorSource,
        router_layer_idx: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        kda_backend: str = "torch",
        keep_experts_bf16: bool = False,
    ):
        super().__init__()
        if not 0 <= router_layer_idx < config.num_hidden_layers:
            raise ValueError(f"router layer {router_layer_idx} is outside the {config.num_hidden_layers}-layer model")
        self.config, self.router_layer_idx, self.dtype = config, router_layer_idx, dtype
        prefix = _text_prefix(source)
        source = _OnDevice(source, torch.device(device))
        self.embed_tokens = _frozen(source.get(f"{prefix}embed_tokens.weight").to(dtype))
        self.layers = nn.ModuleList(
            PrefixLayer(idx, config, source, prefix, dtype, kda_backend, keep_experts_bf16)
            for idx in range(router_layer_idx + 1)
        )

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, cu_seqlens: Sequence[int] | None = None) -> torch.Tensor:
        """``input_ids`` ``[T]``, documents ``cu_seqlens`` ``[0, n0, n0 + n1, ..., T]`` (default: one document)."""
        cu = [0, int(input_ids.shape[0])] if cu_seqlens is None else [int(c) for c in cu_seqlens]
        if cu[0] != 0 or cu[-1] != input_ids.shape[0] or sorted(cu) != cu:
            raise ValueError(f"cu_seqlens {cu} do not tile the {input_ids.shape[0]} tokens")
        prefix_sum = F.embedding(input_ids.to(self.embed_tokens.device), self.embed_tokens)
        block_residual = prefix_sum.new_empty(prefix_sum.shape[0], 0, prefix_sum.shape[-1])
        for layer in self.layers:
            prefix_sum, block_residual = layer(prefix_sum, block_residual, cu)
        return prefix_sum


def load_kimi_k31_prefix(
    checkpoint_dir: str,
    router_layer_idx: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    kda_backend: str = "auto",
    keep_experts_bf16: bool = False,
) -> tuple[KimiK31FrozenPrefix, SafetensorsCheckpoint]:
    """The prefix of the HF checkpoint at ``checkpoint_dir``, on ``device``, with the reader that loaded it."""
    device = torch.device(device)
    config = KimiK31PrefixConfig.from_hf_config(load_hf_config(checkpoint_dir))
    source = SafetensorsCheckpoint(checkpoint_dir)
    backend = resolve_kda_backend(kda_backend, device)
    model = KimiK31FrozenPrefix(
        config,
        source,
        router_layer_idx,
        device=device,
        dtype=dtype,
        kda_backend=backend,
        keep_experts_bf16=keep_experts_bf16,
    )
    logger.info(
        "Loaded the Kimi-K3.1 prefix L0..L%d (%s) from %d shard(s) of %s; KDA backend %s",
        router_layer_idx,
        ", ".join(config.layer_kind(i) for i in range(router_layer_idx + 1)),
        len(source.shards_read()),
        checkpoint_dir,
        backend,
    )
    return model, source


# --------------------------------------------------------------------------------------------------------------------
# Synthetic smoke checkpoint
# --------------------------------------------------------------------------------------------------------------------


def synthetic_hf_config(num_layers: int = 4, vocab_size: int = 512) -> dict[str, Any]:
    """A tiny K3.1-shaped text config: layer 0 dense KDA, MoE KDA after it, MLA every fourth layer."""
    return {
        "architectures": ["KimiK31ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 64,
            "vocab_size": vocab_size,
            "num_hidden_layers": num_layers,
            "rms_norm_eps": 1e-5,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_experts": 8,
            "num_experts_per_token": 2,
            "num_shared_experts": 1,
            "routed_expert_hidden_size": 32,
            "latent_moe_use_norm": True,
            "routed_scaling_factor": 1.0,
            "moe_router_activation_func": "sigmoid",
            "num_expert_group": 1,
            "attn_res_block_size": 12,
            "activation_situ_beta": 4.0,
            "activation_situ_linear_beta": 25.0,
            "linear_attn_config": {
                "num_heads": 4,
                "head_dim": 16,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
                "kda_layers": [n for n in range(1, num_layers + 1) if n % 4 != 0],
                "full_attn_layers": [n for n in range(1, num_layers + 1) if n % 4 == 0],
            },
        },
    }


def synthetic_hf_tensors(hf_config: Mapping[str, Any], seed: int = 0) -> dict[str, torch.Tensor]:
    """Random HF-named tensors for ``hf_config`` (MXFP4 routed experts, as K3.1 ships them). An MLA layer gets
    placeholder MLA tensors: the prefix must never read them."""
    config = KimiK31PrefixConfig.from_hf_config(hf_config)
    gen = torch.Generator().manual_seed(seed)
    hidden, heads, dim = config.hidden_size, config.kda_num_heads, config.kda_head_dim

    def rand(*shape: int, scale: float = 0.08) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16)

    p = "language_model.model."
    tensors = {f"{p}embed_tokens.weight": rand(config.vocab_size, hidden, scale=1.0)}
    for layer in range(config.num_hidden_layers):
        b = f"{p}layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"):
            tensors[f"{b}{name}.weight"] = (1.0 + torch.randn(hidden, generator=gen) * 0.05).to(torch.bfloat16)
        tensors[f"{b}self_attention_res_proj.weight"] = rand(1, hidden, scale=0.5)
        tensors[f"{b}mlp_res_proj.weight"] = rand(1, hidden, scale=0.5)
        if not config.is_kda_layer(layer):
            tensors[f"{b}self_attn.q_a_proj.weight"] = rand(16, hidden)  # MLA placeholder, never read
            continue
        a = f"{b}self_attn."
        for name in ("q_proj", "k_proj", "v_proj", "g_proj"):
            tensors[f"{a}{name}.weight"] = rand(heads * dim, hidden)
        tensors[f"{a}b_proj.weight"] = rand(heads, hidden)
        tensors[f"{a}f_a_proj.weight"] = rand(dim, hidden)
        tensors[f"{a}f_b_proj.weight"] = rand(heads * dim, dim)
        tensors[f"{a}o_proj.weight"] = rand(hidden, heads * dim)
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            tensors[f"{a}{name}.weight"] = (
                torch.randn(heads * dim, 1, config.short_conv_kernel_size, generator=gen) * 0.3
            )
        tensors[f"{a}A_log"] = torch.empty(heads).uniform_(0.0, 1.5, generator=gen)
        tensors[f"{a}dt_bias"] = torch.randn(heads * dim, generator=gen) * 0.5
        tensors[f"{a}o_norm.weight"] = (1.0 + torch.randn(dim, generator=gen) * 0.05).to(torch.bfloat16)
        if config.is_moe_layer(layer):
            tensors.update(_synthetic_moe_tensors(f"{b}block_sparse_moe.", config, rand, gen))
        else:
            for name, shape in (
                ("gate_proj", (config.intermediate_size, hidden)),
                ("up_proj", (config.intermediate_size, hidden)),
                ("down_proj", (hidden, config.intermediate_size)),
            ):
                tensors[f"{b}mlp.{name}.weight"] = rand(*shape)
    return tensors


def _synthetic_moe_tensors(base: str, config: KimiK31PrefixConfig, rand, gen) -> dict[str, torch.Tensor]:
    hidden, latent, ffn = config.hidden_size, config.routed_expert_hidden_size, config.moe_intermediate_size
    shared = config.moe_intermediate_size * config.num_shared_experts
    tensors = {
        f"{base}gate.weight": rand(config.num_experts, hidden, scale=0.3),
        f"{base}gate.e_score_correction_bias": torch.randn(config.num_experts, generator=gen) * 0.01,
        f"{base}routed_expert_down_proj.weight": rand(latent, hidden),
        f"{base}routed_expert_up_proj.weight": rand(hidden, latent),
        f"{base}routed_expert_norm.weight": (1.0 + torch.randn(latent, generator=gen) * 0.05).to(torch.bfloat16),
        f"{base}shared_experts.gate_proj.weight": rand(shared, hidden),
        f"{base}shared_experts.up_proj.weight": rand(shared, hidden),
        f"{base}shared_experts.down_proj.weight": rand(hidden, shared),
    }
    for e in range(config.num_experts):
        for w, shape in (("w1", (ffn, latent)), ("w3", (ffn, latent)), ("w2", (latent, ffn))):
            packed, scale = quantize_mxfp4(torch.randn(*shape, generator=gen) * 0.2, MXFP4_GROUP_SIZE)
            tensors[f"{base}experts.{e}.{w}.weight_packed"] = packed
            tensors[f"{base}experts.{e}.{w}.weight_scale"] = scale
    return tensors


__all__ = [
    "KDA_BACKENDS",
    "DictTensorSource",
    "KimiK31FrozenPrefix",
    "KimiK31PrefixConfig",
    "SafetensorsCheckpoint",
    "kda_chunk_torch",
    "kda_recurrent_reference",
    "load_hf_config",
    "load_kimi_k31_prefix",
    "resolve_kda_backend",
    "synthetic_hf_config",
    "synthetic_hf_tensors",
]
