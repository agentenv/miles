# miles/backends/megatron_utils/prm_whitebox_opd.py
"""White-box On-Policy Distillation (OPD) with pointer-swap teacher and chunked KL divergence."""

import base64
import contextlib
import dataclasses
import datetime
import json
import logging
import os
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from miles.data.jsonl_cpt_stream import resolve_jsonl_sources
from miles.utils.replay_base import routing_replay_manager

logger = logging.getLogger(__name__)

DEFAULT_MOUNTED_LAYERS = [27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87]


def _is_non_empty_routed_experts(moe_routed_experts: Any) -> bool:
    """Return True when ``moe_routed_experts`` carries expert ids that must be replayed."""
    if moe_routed_experts is None:
        return False
    if isinstance(moe_routed_experts, torch.Tensor):
        return moe_routed_experts.numel() > 0
    return len(moe_routed_experts) > 0


def _has_moe_r3_replay_toggle(model: nn.Module) -> bool:
    """Return True when ``model`` exposes an explicit R3 replay toggle method or attribute."""
    return callable(
        getattr(model, "set_moe_r3_replay_enabled", None)  # config-access-exempt: R3 replay toggle hook check
    ) or hasattr(model, "moe_r3_replay_enabled")  # config-access-exempt: R3 replay toggle attribute check


def _set_moe_r3_replay_enabled(model: nn.Module, enabled: bool, *, required: bool) -> None:
    """Toggle MoE R3 routing replay on ``model``, failing closed when R3 replay is required or active."""
    setter = getattr(
        model, "set_moe_r3_replay_enabled", None
    )  # config-access-exempt: R3 replay toggle differs across MoE model wrappers
    if callable(setter):
        setter(enabled)
        return
    if hasattr(
        model, "moe_r3_replay_enabled"
    ):  # config-access-exempt: R3 replay toggle differs across MoE model wrappers
        model.moe_r3_replay_enabled = enabled
        return
    if required or routing_replay_manager.enabled:
        raise NotImplementedError(
            f"MoE R3 replay toggle is required (enabled={enabled}), but model {type(model).__name__} "
            "implements neither set_moe_r3_replay_enabled() nor moe_r3_replay_enabled. "
            "Refusing to silently skip R3 replay toggling."
        )


def _set_moe_r3_replay(model: nn.Module, moe_routed_experts: torch.Tensor | None, *, required: bool) -> None:
    """Install or clear MoE R3 routed experts on ``model``, failing closed when R3 replay is required."""
    setter = getattr(
        model, "set_moe_r3_replay", None
    )  # config-access-exempt: R3 replay hook differs across MoE model wrappers
    if callable(setter):
        setter(moe_routed_experts)
        return
    if required:
        raise NotImplementedError(
            f"MoE R3 routing replay was requested, but model {type(model).__name__} "
            "does not implement set_moe_r3_replay(). Refusing to silently skip R3 replay."
        )


class PointerSwapWhiteBoxTeacher:
    """Zero-weight-copy exact Teacher via 16-layer pre_attn parameter pointer swapping.

    Snapshots ONLY the 16 mounted layers' original pre_attn parameters (~7.43 GB BF16
    across 16 layers, < 1.1 GiB/GPU at TP=8). Swaps parameter data pointers to the snapshot
    and disables PRM bypass during Teacher forward, then restores Student pointers.
    """

    def __init__(
        self,
        model: nn.Module,
        mounted_layers: list[int] | None = None,
        *,
        require_moe_r3_replay: bool = False,
    ):
        self.model = model
        self.mounted_layers = mounted_layers or DEFAULT_MOUNTED_LAYERS
        self.require_moe_r3_replay = bool(require_moe_r3_replay)
        self.teacher_snapshots: dict[str, torch.Tensor] = {}
        self.student_ptrs: dict[str, torch.Tensor] = {}

        if (self.require_moe_r3_replay or routing_replay_manager.enabled) and not _has_moe_r3_replay_toggle(
            self.model
        ):
            raise NotImplementedError(
                f"MoE R3 replay toggle is required, but model {type(self.model).__name__} "
                "implements neither set_moe_r3_replay_enabled() nor moe_r3_replay_enabled. "
                "Refusing to silently skip R3 replay toggling."
            )

        self._snapshot_pre_attn_params()

    def _get_pre_attn_params(self) -> dict[str, torch.nn.Parameter]:
        """Find pre_attn parameters in the mounted layers of the model."""
        params: dict[str, torch.nn.Parameter] = {}
        for name, param in self.model.named_parameters():
            for l_idx in self.mounted_layers:
                layer_tag = f"layers.{l_idx}."
                if layer_tag in name and (
                    "pre_attn" in name or "self_attention." in name or "input_layernorm." in name
                ):
                    params[name] = param
                    break
        return params

    def _snapshot_pre_attn_params(self) -> None:
        """Create initial detached snapshot of original pre_attn parameters."""
        pre_attn_params = self._get_pre_attn_params()
        for name, param in pre_attn_params.items():
            self.teacher_snapshots[name] = param.detach().clone().to(param.device)

    def update_snapshot(self, name: str, tensor: torch.Tensor) -> None:
        """Manually update or inject a snapshot tensor."""
        self.teacher_snapshots[name] = tensor.detach().clone()

    def swap_to_teacher(self, *, require_moe_r3_replay: bool | None = None) -> None:
        """Swap 16 layers' pre_attn parameter pointers to Teacher snapshots."""
        required = self.require_moe_r3_replay if require_moe_r3_replay is None else bool(require_moe_r3_replay)
        if (required or routing_replay_manager.enabled) and not _has_moe_r3_replay_toggle(self.model):
            _set_moe_r3_replay_enabled(self.model, False, required=True)

        pre_attn_params = self._get_pre_attn_params()
        self.student_ptrs.clear()
        for name, param in pre_attn_params.items():
            if name in self.teacher_snapshots:
                self.student_ptrs[name] = param.data
                param.data = self.teacher_snapshots[name]

        if hasattr(
            self.model, "set_prm_enabled"
        ):  # config-access-exempt: supports both Megatron GPTModel wrappers and standalone PRM-V6 test models
            self.model.set_prm_enabled(False)
        elif hasattr(
            self.model, "prm_enabled"
        ):  # config-access-exempt: supports both Megatron GPTModel wrappers and standalone PRM-V6 test models
            self.model.prm_enabled = False

        _set_moe_r3_replay_enabled(self.model, False, required=required)

    def restore_to_student(self, *, require_moe_r3_replay: bool | None = None) -> None:
        """Restore parameter pointers back to Student weights and re-enable student features."""
        required = self.require_moe_r3_replay if require_moe_r3_replay is None else bool(require_moe_r3_replay)
        pre_attn_params = self._get_pre_attn_params()
        for name, param in pre_attn_params.items():
            if name in self.student_ptrs:
                param.data = self.student_ptrs[name]
        self.student_ptrs.clear()

        if hasattr(
            self.model, "set_prm_enabled"
        ):  # config-access-exempt: supports both Megatron GPTModel wrappers and standalone PRM-V6 test models
            self.model.set_prm_enabled(True)
        elif hasattr(
            self.model, "prm_enabled"
        ):  # config-access-exempt: supports both Megatron GPTModel wrappers and standalone PRM-V6 test models
            self.model.prm_enabled = True

        _set_moe_r3_replay_enabled(self.model, True, required=required)

    @contextlib.contextmanager
    def teacher_context(self, *, require_moe_r3_replay: bool | None = None):
        """Context manager executing code with Teacher parameter pointers swapped."""
        self.swap_to_teacher(require_moe_r3_replay=require_moe_r3_replay)
        try:
            yield
        finally:
            self.restore_to_student(require_moe_r3_replay=require_moe_r3_replay)


def apply_freeze_mem_dense_opd(
    model: nn.Module,
    sparse_optimizer: Any | None = None,
    reset_optimizer_moments: bool = True,
    is_wave1: bool = True,
    mounted_layers: list[int] | None = None,
) -> None:
    """Enforce OPD freeze rules: lock dense Reader weights and EMA, reset sparse optimizer.

    In Wave 1: pre_attn is trainable, dense readers are frozen.
    In Waves 2-4: pre_attn is frozen, dense readers are frozen.
    """
    mounted = mounted_layers or DEFAULT_MOUNTED_LAYERS

    reader_keywords = ("q_proj", "q_ln", "k1", "k2", "gamma")

    # Freeze reader weights
    for name, param in model.named_parameters():
        is_reader = any(kw in name for kw in reader_keywords)
        if is_reader:
            param.requires_grad = False

        is_pre_attn = any(
            f"layers.{l_idx}." in name
            and ("pre_attn" in name or "self_attention." in name or "input_layernorm." in name)
            for l_idx in mounted
        )
        if is_pre_attn:
            param.requires_grad = is_wave1

    # Freeze CausalMeanCenterer EMA buffers
    for module in model.modules():
        if module.__class__.__name__ == "CausalMeanCenterer" or hasattr(
            module, "freeze_ema"
        ):  # config-access-exempt: generic nn.Module walk locates centerer hooks
            freeze_fn = getattr(
                module, "freeze_ema", None
            )  # config-access-exempt: generic nn.Module walk supports method or boolean freeze_ema
            if callable(freeze_fn):
                freeze_fn()
            else:
                module.freeze_ema = True
            if hasattr(
                module, "ema_frozen"
            ):  # config-access-exempt: CausalMeanCenterer variants expose optional ema_frozen flag
                module.ema_frozen = True

    # Zero optimizer moments on CPT -> OPD transition
    if sparse_optimizer is not None and reset_optimizer_moments:
        if hasattr(
            sparse_optimizer, "zero_moments"
        ):  # config-access-exempt: custom HostSparseAdamW method absent on standard torch.optim.Optimizer
            sparse_optimizer.zero_moments(reset_steps=True)


def compute_replayed_gate_weights(
    gate_logits: torch.Tensor,
    replayed_indices: torch.Tensor,
) -> torch.Tensor:
    """Compute differentiable normalized gate weights using replayed discrete indices.

    gate_logits: [num_tokens, num_experts]
    replayed_indices: [num_tokens, top_k]
    Returns: normalized weights [num_tokens, top_k] preserving backprop into gate_logits.
    """
    probs = torch.softmax(gate_logits, dim=-1)
    gathered = torch.gather(probs, dim=-1, index=replayed_indices)
    denom = gathered.sum(dim=-1, keepdim=True) + 1e-12
    return gathered / denom


def validate_and_prepare_opd_replay(
    sample: dict[str, Any],
    current_wave_banks: set[int] | list[int],
) -> dict[str, Any]:
    """Validate sample PRM metadata and verify all active bank IDs belong to current wave."""
    wave_banks_set = set(current_wave_banks)

    active_banks: list[int] = []
    if "prm_stage1_bank_ids" in sample:
        banks = sample["prm_stage1_bank_ids"]
        mask = sample.get("prm_active_mask")
        if isinstance(banks, torch.Tensor):
            if isinstance(mask, torch.Tensor) and banks.dim() == 2 and mask.shape == banks.shape[:1]:
                # inactive tokens carry a filler row (the replay contract writes [0, 0, 0, 0]); PRM never reads it
                banks = banks[mask.bool().to(banks.device)]
            active_banks = torch.unique(banks).tolist()
        else:
            active_banks = list(banks)
    elif "prm_routing" in sample and "stage1_banks" in sample["prm_routing"]:
        active_banks = list(sample["prm_routing"]["stage1_banks"])
    else:
        raise ValueError("Missing required PRM routing metadata in OPD sample")

    # Reject out-of-wave active bank IDs
    for b in active_banks:
        if b not in wave_banks_set:
            raise ValueError(
                f"Active bank ID {b} is outside current wave trainable banks ({sorted(list(wave_banks_set))})"
            )

    return sample


class _VocabParallelDivergenceFn(torch.autograd.Function):
    """Exact vocab-parallel KL / JSD across TP vocabulary shards with closed-form backward."""

    @staticmethod
    def forward(
        ctx,
        logits_s: torch.Tensor,
        logits_t: torch.Tensor,
        mode: str,
        temperature: float,
        tp_group: Any | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import torch.distributed as dist

        z_s = logits_s.float() / temperature
        z_t = logits_t.detach().float() / temperature

        max_s = z_s.max(dim=-1, keepdim=True).values
        max_t = z_t.max(dim=-1, keepdim=True).values
        if tp_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(max_s, op=dist.ReduceOp.MAX, group=tp_group)
            dist.all_reduce(max_t, op=dist.ReduceOp.MAX, group=tp_group)

        exp_s = torch.exp(z_s - max_s)
        exp_t = torch.exp(z_t - max_t)
        sum_exp = torch.cat(
            [exp_s.sum(dim=-1, keepdim=True), exp_t.sum(dim=-1, keepdim=True)],
            dim=-1,
        )
        if tp_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=tp_group)

        log_q = (z_s - max_s) - torch.log(torch.clamp(sum_exp[:, 0:1], min=1e-20))
        log_p = (z_t - max_t) - torch.log(torch.clamp(sum_exp[:, 1:2], min=1e-20))
        q = torch.exp(log_q)
        p = torch.exp(log_p)

        rev_local = (q * (log_q - log_p)).sum(dim=-1, keepdim=True)
        fwd_local = (p * (log_p - log_q)).sum(dim=-1, keepdim=True)
        m = 0.5 * (p + q)
        log_m = torch.log(torch.clamp(m, min=1e-20))
        q_kl_m_local = (q * (log_q - log_m)).sum(dim=-1, keepdim=True)
        p_kl_m_local = (p * (log_p - log_m)).sum(dim=-1, keepdim=True)

        stats = torch.cat([rev_local, fwd_local, q_kl_m_local, p_kl_m_local], dim=-1)
        if tp_group is not None and dist.is_available() and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=tp_group)

        rev_kl = stats[:, 0]
        fwd_kl = stats[:, 1]
        q_kl_m = stats[:, 2]
        p_kl_m = stats[:, 3]

        if mode == "reverse_kl":
            div = rev_kl
            grad_z_s = q * ((log_q - log_p) - rev_kl.unsqueeze(-1))
        elif mode == "forward_kl":
            div = fwd_kl
            grad_z_s = q - p
        elif mode == "jsd":
            div = 0.5 * (p_kl_m + q_kl_m)
            grad_z_s = 0.5 * q * ((log_q - log_m) - q_kl_m.unsqueeze(-1))
        else:
            raise ValueError(f"Unknown mode {mode}")

        # Scale by T^2; since z_s = logits_s / T, d(T^2 * div)/d(logits_s) = T * d(div)/d(z_s).
        ctx.save_for_backward((temperature * grad_z_s).to(logits_s.dtype))
        loss_scaled = (temperature**2) * div
        return loss_scaled, rev_kl.detach(), fwd_kl.detach()

    @staticmethod
    def backward(ctx, grad_loss_scaled: torch.Tensor, _grad_rev: Any, _grad_fwd: Any):
        (scaled_grad_logits_s,) = ctx.saved_tensors
        grad_out = grad_loss_scaled.to(scaled_grad_logits_s.dtype).unsqueeze(-1) * scaled_grad_logits_s
        return grad_out, None, None, None, None


class ChunkedVocabParallelKL(nn.Module):
    """512-token chunked vocab-parallel divergence across TP shards.

    Computes divergence chunk-by-chunk and immediately frees chunk logits,
    supporting reverse_kl (default), forward_kl, and jsd divergence modes.
    Supports both distributed tp_group and simulated multi-shard tp_lm_heads.
    """

    def __init__(
        self,
        lm_head: Callable[[torch.Tensor], torch.Tensor] | None = None,
        chunk_size: int = 512,
        mode: str = "reverse_kl",
        temperature: float = 1.0,
        tp_group: Any | None = None,
        tp_lm_heads: list[Callable[[torch.Tensor], torch.Tensor]] | None = None,
        reduce_hidden_grad_across_tp: bool = False,
    ):
        super().__init__()
        valid_modes = {"reverse_kl", "forward_kl", "jsd"}
        if mode not in valid_modes:
            raise ValueError(f"Invalid OPD divergence mode '{mode}', must be one of {valid_modes}")

        self.lm_head = lm_head
        self.tp_lm_heads = tp_lm_heads
        self.chunk_size = chunk_size
        self.mode = mode
        self.temperature = temperature
        self.tp_group = tp_group
        self.reduce_hidden_grad_across_tp = reduce_hidden_grad_across_tp

    def _compute_simulated_tp_chunk(
        self,
        h_s_chunk: torch.Tensor,
        h_t_chunk: torch.Tensor,
        tp_heads: list[Callable[[torch.Tensor], torch.Tensor]],
        mode: str,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact multi-shard vocab-parallel reduction across simulated TP shards."""
        logits_s_shards = [head(h_s_chunk) for head in tp_heads]
        with torch.no_grad():
            logits_t_shards = [head(h_t_chunk) for head in tp_heads]

        z_s_shards = [ls.float() / temperature for ls in logits_s_shards]
        z_t_shards = [lt.float() / temperature for lt in logits_t_shards]

        max_s = torch.stack([z.max(dim=-1, keepdim=True).values for z in z_s_shards], dim=0).max(dim=0).values
        max_t = torch.stack([z.max(dim=-1, keepdim=True).values for z in z_t_shards], dim=0).max(dim=0).values

        sum_exp_s = sum(torch.exp(z - max_s).sum(dim=-1, keepdim=True) for z in z_s_shards)
        sum_exp_t = sum(torch.exp(z - max_t).sum(dim=-1, keepdim=True) for z in z_t_shards)

        log_z_s = torch.log(torch.clamp(sum_exp_s, min=1e-20))
        log_z_t = torch.log(torch.clamp(sum_exp_t, min=1e-20))

        rev_kl = torch.zeros(h_s_chunk.size(0), dtype=torch.float32, device=h_s_chunk.device)
        fwd_kl = torch.zeros(h_s_chunk.size(0), dtype=torch.float32, device=h_s_chunk.device)
        q_kl_m = torch.zeros(h_s_chunk.size(0), dtype=torch.float32, device=h_s_chunk.device)
        p_kl_m = torch.zeros(h_s_chunk.size(0), dtype=torch.float32, device=h_s_chunk.device)

        shard_terms = []
        for z_s, z_t in zip(z_s_shards, z_t_shards, strict=True):
            lq = (z_s - max_s) - log_z_s
            lp = (z_t - max_t) - log_z_t
            q = torch.exp(lq)
            p = torch.exp(lp)
            m = 0.5 * (p + q)
            lm = torch.log(torch.clamp(m, min=1e-20))
            rev_kl = rev_kl + (q * (lq - lp)).sum(dim=-1)
            fwd_kl = fwd_kl + (p * (lp - lq)).sum(dim=-1)
            q_kl_m = q_kl_m + (q * (lq - lm)).sum(dim=-1)
            p_kl_m = p_kl_m + (p * (lp - lm)).sum(dim=-1)
            shard_terms.append((q, p, lq, lp, lm))

        if mode == "reverse_kl":
            div = rev_kl
        elif mode == "forward_kl":
            div = fwd_kl
        elif mode == "jsd":
            div = 0.5 * (p_kl_m + q_kl_m)
        else:
            raise ValueError(f"Unknown mode {mode}")

        surrogate = torch.tensor(0.0, dtype=torch.float32, device=h_s_chunk.device)
        for ls, (q, p, lq, lp, lm) in zip(logits_s_shards, shard_terms, strict=True):
            if mode == "reverse_kl":
                g = temperature * q * ((lq - lp) - rev_kl.detach().unsqueeze(-1))
            elif mode == "forward_kl":
                g = temperature * (q - p)
            else:
                g = 0.5 * temperature * q * ((lq - lm) - q_kl_m.detach().unsqueeze(-1))
            surrogate = surrogate + (ls.float() * g.detach()).sum(dim=-1)

        loss_scaled = ((temperature**2) * div).detach() + (surrogate - surrogate.detach())
        return loss_scaled, rev_kl.detach(), fwd_kl.detach()

    def _compute_chunk_divergence(
        self,
        logits_s: torch.Tensor,
        logits_t: torch.Tensor,
        mode: str,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute vocab-parallel divergence for a token chunk across tp_group."""
        return _VocabParallelDivergenceFn.apply(logits_s, logits_t, mode, float(temperature), self.tp_group)

    def forward(
        self,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        lm_head: Callable[[torch.Tensor], torch.Tensor] | None = None,
        mode: str | None = None,
        temperature: float | None = None,
        sample_modes: list[str] | None = None,
        active_bank_ids: list[int] | torch.Tensor | None = None,
        tp_lm_heads: list[Callable[[torch.Tensor], torch.Tensor]] | None = None,
        return_token_kl: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run chunked vocab divergence and return scalar loss and p95 metrics.

        ``return_token_kl`` adds the per-token ``token_div`` (the trained mode, before the T^2 scaling),
        ``token_reverse_kl`` and ``token_forward_kl`` CPU vectors to the metrics, for per-bank reports.
        """
        import torch.distributed as dist

        tp_heads = tp_lm_heads or self.tp_lm_heads
        head = lm_head or self.lm_head
        if tp_heads is None and head is None:
            raise ValueError("lm_head (or tp_lm_heads) must be provided either in __init__ or in forward()")

        target_mode = mode or self.mode
        temp = float(temperature if temperature is not None else self.temperature)

        total_tokens = student_hidden.size(0)
        grad_h_s = torch.zeros_like(student_hidden) if student_hidden.requires_grad else None

        all_rev_kl: list[torch.Tensor] = []
        all_fwd_kl: list[torch.Tensor] = []
        all_div: list[torch.Tensor] = []
        total_loss = torch.tensor(0.0, device=student_hidden.device)

        for start_idx in range(0, total_tokens, self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, total_tokens)
            h_s_chunk = student_hidden[start_idx:end_idx].detach().requires_grad_(student_hidden.requires_grad)
            h_t_chunk = teacher_hidden[start_idx:end_idx].detach()

            if tp_heads is not None:
                chunk_div, rev_kl, fwd_kl = self._compute_simulated_tp_chunk(
                    h_s_chunk, h_t_chunk, tp_heads=tp_heads, mode=target_mode, temperature=temp
                )
            else:
                with torch.no_grad():
                    logits_t = head(h_t_chunk)
                logits_s = head(h_s_chunk)
                chunk_div, rev_kl, fwd_kl = self._compute_chunk_divergence(
                    logits_s, logits_t, mode=target_mode, temperature=temp
                )
                del logits_s, logits_t

            chunk_loss = chunk_div.sum() / total_tokens
            total_loss = total_loss + chunk_loss.detach()

            all_rev_kl.append(rev_kl)
            all_fwd_kl.append(fwd_kl)
            all_div.append(chunk_div.detach().float() / (temp**2))

            if student_hidden.requires_grad:
                sub_grad = torch.autograd.grad(chunk_loss, h_s_chunk, retain_graph=False)[0]
                if (
                    self.reduce_hidden_grad_across_tp
                    and self.tp_group is not None
                    and dist.is_available()
                    and dist.is_initialized()
                ):
                    dist.all_reduce(sub_grad, op=dist.ReduceOp.SUM, group=self.tp_group)
                grad_h_s[start_idx:end_idx] = sub_grad

            del chunk_div

        if student_hidden.requires_grad:
            student_hidden.backward(grad_h_s)

        cat_rev = torch.cat(all_rev_kl)
        cat_fwd = torch.cat(all_fwd_kl)

        rev_p95 = float(torch.quantile(cat_rev.float(), 0.95).item()) if cat_rev.numel() > 0 else 0.0
        fwd_p95 = float(torch.quantile(cat_fwd.float(), 0.95).item()) if cat_fwd.numel() > 0 else 0.0

        metrics: dict[str, Any] = {
            "global_reverse_kl_p95": rev_p95,
            "global_forward_kl_p95": fwd_p95,
            "mode": target_mode,
            "temperature": temp,
        }
        if return_token_kl:
            metrics["token_div"] = torch.cat(all_div).float().cpu() if all_div else torch.empty(0)
            metrics["token_reverse_kl"] = cat_rev.float().cpu()
            metrics["token_forward_kl"] = cat_fwd.float().cpu()

        if sample_modes is not None and len(sample_modes) == total_tokens:
            mode_metrics = {}
            for sm in set(sample_modes):
                mask = torch.tensor([m == sm for m in sample_modes], device=cat_rev.device)
                if mask.any():
                    mode_metrics[f"{sm}_reverse_kl_p95"] = float(torch.quantile(cat_rev[mask].float(), 0.95).item())
                    mode_metrics[f"{sm}_forward_kl_p95"] = float(torch.quantile(cat_fwd[mask].float(), 0.95).item())
            metrics["sample_mode_metrics"] = mode_metrics

        if active_bank_ids is not None:
            bank_metrics = {}
            if (
                isinstance(active_bank_ids, torch.Tensor)
                and active_bank_ids.dim() == 2
                and active_bank_ids.size(0) == total_tokens
            ):
                unique_banks = [int(b) for b in torch.unique(active_bank_ids).tolist()]
                for b_id in unique_banks:
                    mask = (active_bank_ids == b_id).any(dim=-1)
                    if mask.any():
                        bank_metrics[f"bank_{b_id}_reverse_kl_p95"] = float(
                            torch.quantile(cat_rev[mask].float(), 0.95).item()
                        )
                        bank_metrics[f"bank_{b_id}_forward_kl_p95"] = float(
                            torch.quantile(cat_fwd[mask].float(), 0.95).item()
                        )
            else:
                bank_list = (
                    active_bank_ids.flatten().tolist()
                    if isinstance(active_bank_ids, torch.Tensor)
                    else list(active_bank_ids)
                )
                for b_id in set(int(b) for b in bank_list):
                    bank_metrics[f"bank_{b_id}_reverse_kl_p95"] = rev_p95
                    bank_metrics[f"bank_{b_id}_forward_kl_p95"] = fwd_p95
            metrics["bank_metrics"] = bank_metrics

        return total_loss, metrics


class DualLevelOPDReplayContext:
    """Context manager controlling student and teacher dual-level routing replay."""

    def __init__(
        self,
        model: nn.Module,
        prm_stage1_bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
        moe_routed_experts: torch.Tensor | None = None,
        *,
        require_moe_r3_replay: bool = False,
    ):
        self.model = model
        self.prm_stage1_bank_ids = prm_stage1_bank_ids
        self.prm_active_mask = prm_active_mask
        self.moe_routed_experts = moe_routed_experts
        self.require_moe_r3_replay = (
            bool(require_moe_r3_replay)
            or _is_non_empty_routed_experts(moe_routed_experts)
            or bool(routing_replay_manager.enabled)
        )

    def enter_student_replay(self) -> None:
        """Configure model to replay discrete PRM banks and MoE R3 experts."""
        prm_setter = getattr(
            self.model, "set_prm_replay", None
        )  # config-access-exempt: optional replay hook across Megatron and standalone PRM models
        if callable(prm_setter):
            prm_setter(self.prm_stage1_bank_ids, self.prm_active_mask)
        _set_moe_r3_replay(self.model, self.moe_routed_experts, required=self.require_moe_r3_replay)

    def enter_teacher_autonomous(self) -> None:
        """Configure model for Teacher pass: autonomous MoE routing and PRM disabled."""
        prm_setter = getattr(
            self.model, "set_prm_replay", None
        )  # config-access-exempt: optional replay hook across Megatron and standalone PRM models
        if callable(prm_setter):
            prm_setter(None, None)
        _set_moe_r3_replay(self.model, None, required=self.require_moe_r3_replay)

    @contextlib.contextmanager
    def student_replay_context(self):
        """Enter student replay for the block and restore autonomous routing on exit."""
        self.enter_student_replay()
        try:
            yield self
        finally:
            self.enter_teacher_autonomous()


# ----------------------------------------------------------------------------------------------------
# OPD replay JSONL (written by yeto/sglang_prm_v6/opd_rollout_runner.py) -> OPD training samples
# ----------------------------------------------------------------------------------------------------

# The replay contract: one JSON object per line with exactly these keys. No float hidden states are stored;
# the trainer recomputes them from ``token_ids`` through the frozen early layers.
OPD_REPLAY_FIELDS: tuple[str, ...] = (
    "sample_id",
    "prompt_token_ids",
    "output_token_ids",
    "token_ids",
    "prm_stage1_bank_ids",
    "prm_active_mask",
    "turn_spans",
    "routed_experts",
    "primary_bank_id",
    "mode",
)
OPD_REPLAY_STATE_VERSION = 1
_TRUNCATION_WARNINGS = 10  # per counter and dataset; the counters keep the full tally


class OPDReplayRecordError(ValueError):
    """A replay record violates the OPD replay JSONL contract."""


class OPDReplayOverlongResponse(OPDReplayRecordError):
    """A replay sequence is longer than ``max_seq_len`` and its on-policy response cannot be kept whole (it is
    itself longer, or empty). The record is skipped: OPD never trains on a prompt whose response was cut off."""


def decode_routed_experts(field: Any) -> torch.Tensor | None:
    """A record's ``routed_experts`` as a long ``[R, num_moe_layers, topk]`` tensor: a nested list, the
    ``{"encoding": "b64_le_int32", "shape", "data"}`` object, or ``None`` when the engine returned none."""
    if field is None:
        return None
    if isinstance(field, Mapping):
        if field.get("encoding") != "b64_le_int32":
            raise OPDReplayRecordError(f"unknown routed_experts encoding {field.get('encoding')!r}")
        shape = tuple(int(dim) for dim in field["shape"])
        flat = np.frombuffer(base64.b64decode(field["data"]), dtype="<i4")
        if len(shape) != 3 or flat.size != int(np.prod(shape)):
            raise OPDReplayRecordError(f"routed_experts payload of {flat.size} ints does not fill shape {shape}")
        return torch.from_numpy(flat.astype(np.int64).reshape(shape))
    experts = torch.as_tensor(field, dtype=torch.long)
    if experts.dim() != 3:
        raise OPDReplayRecordError(f"routed_experts must be [R, L, K], got shape {tuple(experts.shape)}")
    return experts


@dataclasses.dataclass
class OPDReplaySample:
    """One replayed sequence. ``prm_stage1_bank_ids`` rows of inactive tokens are filler."""

    sample_id: str
    token_ids: torch.Tensor  # long [T]
    prm_stage1_bank_ids: torch.Tensor  # long [T, top_m]
    prm_active_mask: torch.Tensor  # bool [T]
    turn_spans: list[tuple[int, int]]
    routed_experts: torch.Tensor | None  # long [T - 1 or T, num_moe_layers, topk]
    primary_bank_id: int
    mode: str
    prompt_len: int  # the on-policy response is token_ids[prompt_len:]
    left_truncated: int = 0  # leading prompt tokens dropped to fit max_seq_len

    @property
    def response_start(self) -> int:
        return self.prompt_len

    def response_mask(self) -> torch.Tensor:
        """bool ``[T]``: True on the on-policy generated tokens."""
        mask = torch.zeros(self.token_ids.numel(), dtype=torch.bool)
        mask[self.prompt_len :] = True
        return mask

    def to_dict(self) -> dict[str, Any]:
        return {
            # config-access-exempt: attribute selected at runtime from dataclass field name
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
        }


def left_truncate_opd_sample(sample: OPDReplaySample, max_seq_len: int) -> OPDReplaySample:
    """``sample`` cut to its last ``max_seq_len`` tokens: the whole on-policy response and the end of the prompt.

    Every per-token field (bank ids, PRM mask, routed experts) drops the same leading tokens, and ``turn_spans``
    and ``prompt_len`` move with them. Raises :class:`OPDReplayOverlongResponse` when the response is empty or
    longer than ``max_seq_len``: cutting it, or keeping only prompt, would train OPD on nothing on-policy.
    """
    num_tokens = int(sample.token_ids.numel())
    if num_tokens <= max_seq_len:
        return sample
    response_len = num_tokens - sample.prompt_len
    if response_len <= 0 or response_len > max_seq_len:
        raise OPDReplayOverlongResponse(
            f"sample {sample.sample_id}: {num_tokens} tokens exceed max_seq_len={max_seq_len} and the response of "
            f"{response_len} tokens cannot be kept whole"
        )
    shift = num_tokens - max_seq_len
    turn_spans = [(max(start, shift) - shift, end - shift) for start, end in sample.turn_spans if end > shift]
    return dataclasses.replace(
        sample,
        token_ids=sample.token_ids[shift:],
        prm_stage1_bank_ids=sample.prm_stage1_bank_ids[shift:],
        prm_active_mask=sample.prm_active_mask[shift:],
        turn_spans=turn_spans,
        # row i routes token i, whether the engine returned T or T - 1 rows
        routed_experts=None if sample.routed_experts is None else sample.routed_experts[shift:],
        prompt_len=sample.prompt_len - shift,
        left_truncated=sample.left_truncated + shift,
    )


def parse_opd_replay_record(
    record: Mapping[str, Any],
    wave_banks: Sequence[int] | None = None,
    max_seq_len: int | None = None,
) -> OPDReplaySample:
    """Validate one replay record against the contract and tensorize it.

    Active tokens must address banks of ``wave_banks`` (when given). A sequence longer than ``max_seq_len`` is cut
    from the left by :func:`left_truncate_opd_sample`, which keeps the whole response or raises
    :class:`OPDReplayOverlongResponse`.
    """
    missing = [key for key in OPD_REPLAY_FIELDS if key not in record]
    if missing:
        raise OPDReplayRecordError(f"OPD replay record is missing fields {missing}")
    token_ids = torch.as_tensor(record["token_ids"], dtype=torch.long)
    prompt_len = len(record["prompt_token_ids"])
    num_tokens = token_ids.numel()
    if token_ids.dim() != 1 or num_tokens == 0 or prompt_len + len(record["output_token_ids"]) != num_tokens:
        raise OPDReplayRecordError("token_ids must be the non-empty prompt_token_ids + output_token_ids")
    mask_list = record["prm_active_mask"]
    if len(mask_list) != num_tokens or not all(isinstance(flag, bool) for flag in mask_list):
        raise OPDReplayRecordError("prm_active_mask must be a list[bool] of length len(token_ids)")
    mask = torch.tensor(mask_list, dtype=torch.bool)
    bank_ids = torch.as_tensor(record["prm_stage1_bank_ids"], dtype=torch.long)
    if bank_ids.dim() != 2 or bank_ids.shape[0] != num_tokens:
        raise OPDReplayRecordError(f"prm_stage1_bank_ids shape {tuple(bank_ids.shape)} is not [{num_tokens}, top_m]")
    if wave_banks is not None:
        outside = sorted(set(torch.unique(bank_ids[mask]).tolist()) - {int(bank) for bank in wave_banks})
        if outside:
            raise OPDReplayRecordError(f"active tokens address banks {outside} outside the wave being trained")
    routed_experts = decode_routed_experts(record["routed_experts"])
    if routed_experts is not None and routed_experts.shape[0] not in (num_tokens - 1, num_tokens):
        raise OPDReplayRecordError(
            f"routed_experts has {routed_experts.shape[0]} rows, expected {num_tokens - 1} or {num_tokens}"
        )
    turn_spans = [(int(start), int(end)) for start, end in record["turn_spans"]]
    if any(not 0 <= start <= end <= num_tokens for start, end in turn_spans):
        raise OPDReplayRecordError(f"turn_spans {turn_spans} leave [0, {num_tokens}]")
    if not isinstance(record["mode"], str) or not record["mode"]:
        raise OPDReplayRecordError("mode must be a non-empty string")

    sample = OPDReplaySample(
        sample_id=str(record["sample_id"]),
        token_ids=token_ids,
        prm_stage1_bank_ids=bank_ids,
        prm_active_mask=mask,
        turn_spans=turn_spans,
        routed_experts=routed_experts,
        primary_bank_id=int(record["primary_bank_id"]),
        mode=record["mode"],
        prompt_len=prompt_len,
    )
    return sample if max_seq_len is None else left_truncate_opd_sample(sample, max_seq_len)


class OPDReplayJSONLDataset:
    """Streams :class:`OPDReplaySample` from OPD replay JSONL files (a file, directory, glob or manifest).

    Record ``i`` (counted over all files in order) belongs to DP rank ``i % dp_world_size``; lines of other ranks
    are skipped unparsed. Iteration is stateful like ``JSONLCPTStreamDataset``: ``state_dict()`` taken between two
    samples resumes exactly after the last yielded one. With ``loop`` the files are replayed when exhausted, so a
    fixed number of OPD steps never runs out of samples.

    A sequence longer than ``max_seq_len`` loses the start of its prompt and keeps its whole response
    (``opd_left_truncated`` counts them); one whose response does not fit is skipped with a warning
    (``opd_truncated_skipped``). Both counters are in :meth:`stats` and the cursor state.
    """

    def __init__(
        self,
        sources: str | os.PathLike | Sequence[str | os.PathLike],
        *,
        wave_banks: Sequence[int] | None = None,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        max_seq_len: int | None = None,
        loop: bool = False,
    ) -> None:
        if dp_world_size < 1 or not 0 <= dp_rank < dp_world_size:
            raise ValueError(f"Invalid dp_rank={dp_rank} / dp_world_size={dp_world_size}")
        self.files = resolve_jsonl_sources(sources)
        self.wave_banks = None if wave_banks is None else sorted(int(bank) for bank in wave_banks)
        self.dp_rank = dp_rank
        self.dp_world_size = dp_world_size
        self.max_seq_len = max_seq_len
        self.loop = loop
        self.file_idx = 0
        self.byte_offset = 0
        self.record_idx = 0
        self.samples_yielded = 0
        self.consumed_tokens = 0
        self.epoch = 0
        self.opd_truncated_skipped = 0
        self.opd_left_truncated = 0

    def _count_truncation(self, where: str, sample: OPDReplaySample | None, reason: str) -> None:
        """Count a left-truncated (``sample``) or skipped (``None``) record; the first few of each are logged."""
        counter = "opd_left_truncated" if sample is not None else "opd_truncated_skipped"
        count = getattr(self, counter) + 1  # config-access-exempt: counter selected by name
        setattr(self, counter, count)
        if count <= _TRUNCATION_WARNINGS:
            logger.warning("OPD replay %s: %s (%s=%d, max_seq_len=%s)", where, reason, counter, count, self.max_seq_len)

    def _next_record(self) -> OPDReplaySample | None:
        while self.file_idx < len(self.files):
            path = self.files[self.file_idx]
            with open(path, "rb") as handle:
                handle.seek(self.byte_offset)
                while line := handle.readline():
                    self.byte_offset = handle.tell()
                    if not line.strip():
                        continue
                    record_idx, self.record_idx = self.record_idx, self.record_idx + 1
                    if record_idx % self.dp_world_size != self.dp_rank:
                        continue
                    where = f"{path} record {record_idx}"
                    try:
                        sample = parse_opd_replay_record(json.loads(line), self.wave_banks, self.max_seq_len)
                    except OPDReplayOverlongResponse as err:
                        self._count_truncation(where, None, f"skipped, {err}")
                        continue
                    except (json.JSONDecodeError, OPDReplayRecordError) as err:
                        raise OPDReplayRecordError(f"{where}: {err}") from err
                    if sample.left_truncated:
                        self._count_truncation(
                            where, sample, f"dropped the first {sample.left_truncated} prompt tokens, response kept"
                        )
                    return sample
            self.file_idx, self.byte_offset = self.file_idx + 1, 0
        return None

    def __iter__(self) -> Iterator[OPDReplaySample]:
        while True:
            sample = self._next_record()
            if sample is None:
                if not self.loop:
                    return
                if self.samples_yielded == 0:
                    raise OPDReplayRecordError(
                        f"OPD replay {self.files} holds no usable record for DP rank {self.dp_rank} of "
                        f"{self.dp_world_size} (opd_truncated_skipped={self.opd_truncated_skipped})"
                    )
                self.file_idx, self.byte_offset, self.record_idx, self.epoch = 0, 0, 0, self.epoch + 1
                continue
            self.samples_yielded += 1
            self.consumed_tokens += int(sample.token_ids.numel())
            yield sample

    def _config(self) -> dict[str, Any]:
        return {
            "files": list(self.files),
            "dp_rank": self.dp_rank,
            "dp_world_size": self.dp_world_size,
            "max_seq_len": self.max_seq_len,
            "wave_banks": self.wave_banks,
        }

    _CURSOR = ("file_idx", "byte_offset", "record_idx", "samples_yielded", "consumed_tokens", "epoch")
    _TRUNCATION_COUNTERS = ("opd_truncated_skipped", "opd_left_truncated")

    def stats(self) -> dict[str, int]:
        """Cumulative counters (over every epoch of a looping stream), for the trainer's metrics."""
        return {
            # config-access-exempt: selected by counter name
            key: int(getattr(self, key))
            for key in ("samples_yielded", "consumed_tokens", *self._TRUNCATION_COUNTERS)
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": OPD_REPLAY_STATE_VERSION,
            "config": self._config(),
            # config-access-exempt: selected by cursor / counter name
            **{key: getattr(self, key) for key in (*self._CURSOR, *self._TRUNCATION_COUNTERS)},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != OPD_REPLAY_STATE_VERSION:
            raise ValueError(f"Unsupported OPD replay state version {state.get('version')}")
        if state["config"] != self._config():
            raise ValueError(f"OPD replay state config mismatch: saved {state['config']}, current {self._config()}")
        for key in self._CURSOR:
            setattr(self, key, int(state[key]))
        for key in self._TRUNCATION_COUNTERS:  # absent from cursors saved before the counters existed
            setattr(self, key, int(state.get(key, 0)))


# ----------------------------------------------------------------------------------------------------
# Per-bank p95 D_KL acceptance report
# ----------------------------------------------------------------------------------------------------

OPD_KL_REPORT_SCHEMA = "miles.prm_v6.opd_kl_report/v1"
DEFAULT_KL_ACCEPTANCE_THRESHOLD = 0.030


DEFAULT_MAX_SAMPLES_PER_BANK = 65536
_RESERVOIR_SEED = 20261213
_DIV, _REV, _FWD = 0, 1, 2  # reservoir columns: trained divergence, reverse KL, forward KL


def _p95(values: np.ndarray) -> float:
    return float(np.quantile(values.astype(np.float64), 0.95)) if values.size else 0.0


def _reservoir_rng(key: str, salt: int = 0) -> np.random.Generator:
    """A generator fixed by the reservoir's key, so a rerun keeps the same sample."""
    return np.random.default_rng([_RESERVOIR_SEED, zlib.crc32(key.encode()), salt])


class _Reservoir:
    """Uniform sample of at most ``capacity`` rows of a stream (Vitter's Algorithm R); every row while the stream
    is no longer than ``capacity``."""

    def __init__(self, key: str, capacity: int, width: int = 3) -> None:
        self.key = key
        self.capacity = capacity
        self.count = 0
        self.rows = np.empty((0, width), dtype=np.float32)
        self._rng = _reservoir_rng(key)

    def add(self, rows: np.ndarray) -> None:
        room = self.capacity - self.rows.shape[0]
        if room > 0:
            head, rows = rows[:room], rows[room:]
            self.rows = np.concatenate([self.rows, head.astype(np.float32)])
            self.count += head.shape[0]
        if rows.shape[0] == 0:
            return
        # row number t (0-based, of the whole stream) replaces a uniform slot with probability capacity / (t + 1)
        seen = self.count + np.arange(rows.shape[0], dtype=np.int64)
        slots = self._rng.integers(0, seen + 1)
        for row_idx in np.nonzero(slots < self.capacity)[0]:  # in stream order: a later row may overwrite
            self.rows[slots[row_idx]] = rows[row_idx]
        self.count += rows.shape[0]

    def merge(self, count: int, rows: np.ndarray) -> None:
        """Fold in another stream's reservoir. Exact while the union fits; otherwise each stream contributes
        in proportion to its length (a hypergeometric split), which keeps the union's sample uniform."""
        if count == 0:
            return
        total = self.count + count
        if total <= self.capacity:
            self.rows = np.concatenate([self.rows, rows.astype(np.float32)])
        else:
            rng = _reservoir_rng(self.key, salt=total)
            mine = int(rng.hypergeometric(self.count, count, self.capacity)) if self.count else 0
            mine = min(max(mine, self.capacity - rows.shape[0]), self.rows.shape[0])
            keep = rng.choice(self.rows.shape[0], size=mine, replace=False)
            take = rng.choice(rows.shape[0], size=self.capacity - mine, replace=False)
            self.rows = np.concatenate([self.rows[keep], rows[take].astype(np.float32)])
        self.count = total

    def stats(self) -> dict[str, Any]:
        return {
            "p95_kl": _p95(self.rows[:, _DIV]),
            "reverse_kl_p95": _p95(self.rows[:, _REV]),
            "forward_kl_p95": _p95(self.rows[:, _FWD]),
            "tokens": int(self.count),
            "sampled": bool(self.count > self.rows.shape[0]),
        }


def _reservoir_rows(rows: torch.Tensor | np.ndarray) -> np.ndarray:
    """Saved reservoir rows as a float32 array: tensors from ``PerBankKLAccumulator.state()``, numpy arrays from
    states written before it returned tensors."""
    if isinstance(rows, torch.Tensor):
        rows = rows.detach().cpu().numpy()
    return np.asarray(rows, dtype=np.float32)


class PerBankKLAccumulator:
    """Collects OPD token divergences per bank for the per-bank p95 report, in bounded memory.

    A token counts for each distinct bank of its Stage-1 row, and only when PRM was active on it. Each bank (and
    each sample mode, the active tokens and all tokens) keeps a reservoir of at most ``max_samples_per_bank``
    tokens: the p95 is exact up to that many tokens and a uniform-sample estimate beyond, with the token counts
    always exact. At the default 65,536 a 256-bank run holds under 256 MB. ``state()`` of several data-parallel
    ranks merge with :meth:`merge`.
    """

    def __init__(self, max_samples_per_bank: int = DEFAULT_MAX_SAMPLES_PER_BANK) -> None:
        if max_samples_per_bank < 1:
            raise ValueError(f"max_samples_per_bank must be positive, got {max_samples_per_bank}")
        self.max_samples_per_bank = max_samples_per_bank
        self._reservoirs: dict[str, _Reservoir] = {}
        self.steps = 0

    def _reservoir(self, key: str) -> _Reservoir:
        if key not in self._reservoirs:
            self._reservoirs[key] = _Reservoir(key, self.max_samples_per_bank)
        return self._reservoirs[key]

    def update(
        self,
        token_div: torch.Tensor,
        token_reverse_kl: torch.Tensor,
        token_forward_kl: torch.Tensor,
        bank_ids: torch.Tensor,
        prm_active_mask: torch.Tensor,
        sample_mode: str = "",
    ) -> None:
        """``bank_ids`` is ``[T, top_m]``, or a flat list of banks every token addressed."""
        num_tokens = token_div.numel()
        banks = bank_ids.detach().cpu().long()
        if banks.dim() != 2 or banks.shape[0] != num_tokens:
            banks = torch.unique(banks).unsqueeze(0).expand(num_tokens, -1)
        if prm_active_mask.numel() != num_tokens:
            raise ValueError(f"prm_active_mask covers {prm_active_mask.numel()} tokens, the KL {num_tokens}")
        rows = np.stack(
            [t.detach().float().cpu().numpy().reshape(-1) for t in (token_div, token_reverse_kl, token_forward_kl)],
            axis=1,
        )
        active = prm_active_mask.detach().cpu().numpy().astype(bool).reshape(-1)
        banks = banks.numpy()
        self._reservoir("all").add(rows)
        self._reservoir("active").add(rows[active])
        if sample_mode:
            self._reservoir(f"mode:{sample_mode}").add(rows[active])
        for bank_id in np.unique(banks[active]) if active.any() else []:
            self._reservoir(f"bank:{int(bank_id)}").add(rows[active & (banks == bank_id).any(axis=1)])
        self.steps += 1

    def state(self) -> dict[str, Any]:
        """The reservoirs as plain tensors: a checkpoint holding this loads under ``torch.load``'s
        ``weights_only=True`` (the default from PyTorch 2.6), which refuses pickled numpy arrays."""
        return {
            "max_samples_per_bank": self.max_samples_per_bank,
            "steps": self.steps,
            "reservoirs": {
                key: (int(r.count), torch.from_numpy(r.rows.copy())) for key, r in self._reservoirs.items()
            },
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Replace this accumulator's content with a saved ``state()`` (a mid-OPD resume). Reads the reservoir
        rows as tensors and, from checkpoints written before they were tensors, as numpy arrays."""
        self._reservoirs = {}
        for key in sorted(state["reservoirs"]):
            count, rows = state["reservoirs"][key]
            reservoir = self._reservoir(key)
            reservoir.rows = _reservoir_rows(rows)[: self.max_samples_per_bank].copy()
            reservoir.count = int(count)
        self.steps = int(state["steps"])

    def merge(self, states: Sequence[Mapping[str, Any] | None]) -> None:
        for state in states:
            if not state:
                continue
            for key in sorted(state["reservoirs"]):
                count, rows = state["reservoirs"][key]
                self._reservoir(key).merge(int(count), _reservoir_rows(rows))
            self.steps += int(state["steps"])

    def report(
        self,
        *,
        wave_id: int,
        wave_banks: Sequence[int],
        mode: str,
        temperature: float,
        threshold: float = DEFAULT_KL_ACCEPTANCE_THRESHOLD,
    ) -> dict[str, Any]:
        """The wave's acceptance report. ``per_bank_p95_kl`` and ``p95_kl`` (the acceptance value: the largest
        per-bank p95, or the global p95 when no token was PRM-active) are what ``yeto/prm_v6/wave_orchestrator``
        reads (``read_opd_kl`` / ``load_per_bank_kl_report``)."""
        empty = _Reservoir("empty", 1)
        all_tokens = self._reservoirs.get("all", empty)
        active = self._reservoirs.get("active", empty)
        per_bank: dict[str, dict[str, Any]] = {}
        for bank_id in sorted(int(key[5:]) for key in self._reservoirs if key.startswith("bank:")):
            entry = self._reservoirs[f"bank:{bank_id}"].stats()
            entry["pass"] = entry["p95_kl"] <= threshold
            per_bank[str(bank_id)] = entry
        per_bank_p95 = {bank: entry["p95_kl"] for bank, entry in per_bank.items()}
        global_stats = (active if active.count else all_tokens).stats()
        global_stats["active_tokens"] = int(active.count)
        global_stats["all_tokens"] = int(all_tokens.count)
        max_bank = max(per_bank_p95.values()) if per_bank_p95 else None
        return {
            "schema": OPD_KL_REPORT_SCHEMA,
            "wave_id": int(wave_id),
            "mode": mode,
            "temperature": float(temperature),
            "threshold": float(threshold),
            "p95_kl": global_stats["p95_kl"] if max_bank is None else max_bank,
            "global_p95_kl": global_stats["p95_kl"],
            "max_bank_p95_kl": max_bank,
            "per_bank_p95_kl": per_bank_p95,
            "per_bank": per_bank,
            "global": global_stats,
            "per_mode": {
                key[5:]: self._reservoirs[key].stats() for key in sorted(self._reservoirs) if key.startswith("mode:")
            },
            "failing_banks": sorted(int(bank) for bank, entry in per_bank.items() if not entry["pass"]),
            "banks_without_tokens": sorted(int(bank) for bank in wave_banks if str(int(bank)) not in per_bank),
            "max_samples_per_bank": self.max_samples_per_bank,
            "opd_steps": int(self.steps),
            "created_at_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        }


def write_opd_kl_report(path: str, report: Mapping[str, Any]) -> None:
    """Write the report atomically, so the orchestrator never reads a half-written acceptance file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)
