# miles/backends/megatron_utils/prm_whitebox_opd.py
"""White-box On-Policy Distillation (OPD) with pointer-swap teacher and chunked KL divergence."""

import contextlib
import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DEFAULT_MOUNTED_LAYERS = [27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87]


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
    ):
        self.model = model
        self.mounted_layers = mounted_layers or DEFAULT_MOUNTED_LAYERS
        self.teacher_snapshots: dict[str, torch.Tensor] = {}
        self.student_ptrs: dict[str, torch.Tensor] = {}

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

    def swap_to_teacher(self) -> None:
        """Swap 16 layers' pre_attn parameter pointers to Teacher snapshots."""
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

        if hasattr(
            self.model, "set_moe_r3_replay_enabled"
        ):  # config-access-exempt: R3 replay toggle differs across MoE model wrappers
            self.model.set_moe_r3_replay_enabled(False)
        elif hasattr(
            self.model, "moe_r3_replay_enabled"
        ):  # config-access-exempt: R3 replay toggle differs across MoE model wrappers
            self.model.moe_r3_replay_enabled = False

    def restore_to_student(self) -> None:
        """Restore parameter pointers back to Student weights and re-enable student features."""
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

        if hasattr(
            self.model, "set_moe_r3_replay_enabled"
        ):  # config-access-exempt: R3 replay toggle differs across MoE model wrappers
            self.model.set_moe_r3_replay_enabled(True)
        elif hasattr(
            self.model, "moe_r3_replay_enabled"
        ):  # config-access-exempt: R3 replay toggle differs across MoE model wrappers
            self.model.moe_r3_replay_enabled = True

    @contextlib.contextmanager
    def teacher_context(self):
        """Context manager executing code with Teacher parameter pointers swapped."""
        self.swap_to_teacher()
        try:
            yield
        finally:
            self.restore_to_student()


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
        if isinstance(banks, torch.Tensor):
            active_banks = banks.flatten().tolist()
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
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run chunked vocab divergence and return scalar loss and p95 metrics."""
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
        moe_routed_experts: torch.Tensor,
    ):
        self.model = model
        self.prm_stage1_bank_ids = prm_stage1_bank_ids
        self.prm_active_mask = prm_active_mask
        self.moe_routed_experts = moe_routed_experts

    def enter_student_replay(self) -> None:
        """Configure model to replay discrete PRM banks and MoE R3 experts."""
        if hasattr(
            self.model, "set_prm_replay"
        ):  # config-access-exempt: optional replay hook across Megatron and standalone PRM models
            self.model.set_prm_replay(self.prm_stage1_bank_ids, self.prm_active_mask)
        if hasattr(
            self.model, "set_moe_r3_replay"
        ):  # config-access-exempt: optional R3 replay hook across MoE model wrappers
            self.model.set_moe_r3_replay(self.moe_routed_experts)

    def enter_teacher_autonomous(self) -> None:
        """Configure model for Teacher pass: autonomous MoE routing and PRM disabled."""
        if hasattr(
            self.model, "set_prm_replay"
        ):  # config-access-exempt: optional replay hook across Megatron and standalone PRM models
            self.model.set_prm_replay(None, None)
        if hasattr(
            self.model, "set_moe_r3_replay"
        ):  # config-access-exempt: optional R3 replay hook across MoE model wrappers
            self.model.set_moe_r3_replay(None)
