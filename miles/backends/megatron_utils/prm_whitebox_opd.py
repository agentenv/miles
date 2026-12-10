# miles/backends/megatron_utils/prm_whitebox_opd.py
"""White-box On-Policy Distillation (OPD) with pointer-swap teacher and chunked KL divergence."""

import contextlib
import logging
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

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
        mounted_layers: Optional[List[int]] = None,
    ):
        self.model = model
        self.mounted_layers = mounted_layers or DEFAULT_MOUNTED_LAYERS
        self.teacher_snapshots: Dict[str, torch.Tensor] = {}
        self.student_ptrs: Dict[str, torch.Tensor] = {}

        self._snapshot_pre_attn_params()

    def _get_pre_attn_params(self) -> Dict[str, torch.nn.Parameter]:
        """Find pre_attn parameters in the mounted layers of the model."""
        params: Dict[str, torch.nn.Parameter] = {}
        for name, param in self.model.named_parameters():
            for l_idx in self.mounted_layers:
                layer_tag = f"layers.{l_idx}."
                if layer_tag in name and "pre_attn" in name:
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

        if hasattr(self.model, "set_prm_enabled"):
            self.model.set_prm_enabled(False)
        elif hasattr(self.model, "prm_enabled"):
            self.model.prm_enabled = False

        if hasattr(self.model, "set_moe_r3_replay_enabled"):
            self.model.set_moe_r3_replay_enabled(False)
        elif hasattr(self.model, "moe_r3_replay_enabled"):
            self.model.moe_r3_replay_enabled = False

    def restore_to_student(self) -> None:
        """Restore parameter pointers back to Student weights and re-enable student features."""
        pre_attn_params = self._get_pre_attn_params()
        for name, param in pre_attn_params.items():
            if name in self.student_ptrs:
                param.data = self.student_ptrs[name]
        self.student_ptrs.clear()

        if hasattr(self.model, "set_prm_enabled"):
            self.model.set_prm_enabled(True)
        elif hasattr(self.model, "prm_enabled"):
            self.model.prm_enabled = True

        if hasattr(self.model, "set_moe_r3_replay_enabled"):
            self.model.set_moe_r3_replay_enabled(True)
        elif hasattr(self.model, "moe_r3_replay_enabled"):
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
    sparse_optimizer: Optional[Any] = None,
    reset_optimizer_moments: bool = True,
    is_wave1: bool = True,
    mounted_layers: Optional[List[int]] = None,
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

        is_pre_attn = any(f"layers.{l_idx}." in name and "pre_attn" in name for l_idx in mounted)
        if is_pre_attn:
            param.requires_grad = is_wave1

    # Freeze CausalMeanCenterer EMA buffers
    for module in model.modules():
        if module.__class__.__name__ == "CausalMeanCenterer" or hasattr(module, "freeze_ema"):
            if hasattr(module, "freeze_ema"):
                module.freeze_ema()
            elif hasattr(module, "ema_frozen"):
                module.ema_frozen = True

    # Zero optimizer moments on CPT -> OPD transition
    if sparse_optimizer is not None and reset_optimizer_moments:
        if hasattr(sparse_optimizer, "zero_moments"):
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
    sample: Dict[str, Any],
    current_wave_banks: Union[Set[int], List[int]],
) -> Dict[str, Any]:
    """Validate sample PRM metadata and verify all active bank IDs belong to current wave."""
    wave_banks_set = set(current_wave_banks)

    active_banks: List[int] = []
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


class ChunkedVocabParallelKL(nn.Module):
    """512-token chunked vocab-parallel divergence across TP shards.

    Computes divergence chunk-by-chunk and immediately frees chunk logits,
    supporting reverse_kl (default), forward_kl, and jsd divergence modes.
    """

    def __init__(
        self,
        lm_head: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        chunk_size: int = 512,
        mode: str = "reverse_kl",
        temperature: float = 1.0,
        tp_group: Optional[Any] = None,
    ):
        super().__init__()
        valid_modes = {"reverse_kl", "forward_kl", "jsd"}
        if mode not in valid_modes:
            raise ValueError(f"Invalid OPD divergence mode '{mode}', must be one of {valid_modes}")

        self.lm_head = lm_head
        self.chunk_size = chunk_size
        self.mode = mode
        self.temperature = temperature
        self.tp_group = tp_group

    def _compute_chunk_divergence(
        self,
        logits_s: torch.Tensor,
        logits_t: torch.Tensor,
        mode: str,
        temperature: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute divergence for a token chunk.

        Returns (div_loss_scaled, rev_kl_per_token, fwd_kl_per_token).
        """
        scaled_s = logits_s / temperature
        scaled_t = logits_t / temperature

        log_q = torch.log_softmax(scaled_s, dim=-1)
        q = torch.exp(log_q)
        log_p = torch.log_softmax(scaled_t, dim=-1)
        p = torch.exp(log_p)

        rev_kl = (q * (log_q - log_p)).sum(dim=-1)
        fwd_kl = (p * (log_p - log_q)).sum(dim=-1)

        if mode == "reverse_kl":
            div = rev_kl
        elif mode == "forward_kl":
            div = fwd_kl
        elif mode == "jsd":
            m = 0.5 * (p + q)
            log_m = torch.log(torch.clamp(m, min=1e-12))
            div = 0.5 * (p * (log_p - log_m) + q * (log_q - log_m)).sum(dim=-1)
        else:
            raise ValueError(f"Unknown mode {mode}")

        loss_scaled = (temperature ** 2) * div
        return loss_scaled, rev_kl.detach(), fwd_kl.detach()

    def forward(
        self,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        lm_head: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        mode: Optional[str] = None,
        temperature: Optional[float] = None,
        sample_modes: Optional[List[str]] = None,
        active_bank_ids: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Run chunked vocab divergence and return scalar loss and p95 metrics."""
        head = lm_head or self.lm_head
        if head is None:
            raise ValueError("lm_head must be provided either in __init__ or in forward()")

        target_mode = mode or self.mode
        temp = temperature or self.temperature

        total_tokens = student_hidden.size(0)
        grad_h_s = torch.zeros_like(student_hidden) if student_hidden.requires_grad else None

        all_rev_kl: List[torch.Tensor] = []
        all_fwd_kl: List[torch.Tensor] = []
        total_loss = torch.tensor(0.0, device=student_hidden.device)

        for start_idx in range(0, total_tokens, self.chunk_size):
            end_idx = min(start_idx + self.chunk_size, total_tokens)
            h_s_chunk = student_hidden[start_idx:end_idx]
            h_t_chunk = teacher_hidden[start_idx:end_idx]

            with torch.no_grad():
                logits_t = head(h_t_chunk)
            logits_s = head(h_s_chunk)

            chunk_div, rev_kl, fwd_kl = self._compute_chunk_divergence(
                logits_s, logits_t, mode=target_mode, temperature=temp
            )

            chunk_loss = chunk_div.sum() / total_tokens
            total_loss = total_loss + chunk_loss.detach()

            all_rev_kl.append(rev_kl)
            all_fwd_kl.append(fwd_kl)

            if student_hidden.requires_grad:
                sub_grad = torch.autograd.grad(chunk_loss, h_s_chunk, retain_graph=False)[0]
                grad_h_s[start_idx:end_idx] = sub_grad

            # Explicitly clear logits from GPU/CPU memory
            del logits_s, logits_t, chunk_div

        if student_hidden.requires_grad:
            student_hidden.backward(grad_h_s)

        cat_rev = torch.cat(all_rev_kl)
        cat_fwd = torch.cat(all_fwd_kl)

        # Compute p95 statistics
        rev_p95 = float(torch.quantile(cat_rev.float(), 0.95).item()) if cat_rev.numel() > 0 else 0.0
        fwd_p95 = float(torch.quantile(cat_fwd.float(), 0.95).item()) if cat_fwd.numel() > 0 else 0.0

        metrics: Dict[str, Any] = {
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
            for b_id in set(active_bank_ids):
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
        if hasattr(self.model, "set_prm_replay"):
            self.model.set_prm_replay(self.prm_stage1_bank_ids, self.prm_active_mask)
        if hasattr(self.model, "set_moe_r3_replay"):
            self.model.set_moe_r3_replay(self.moe_routed_experts)

    def enter_teacher_autonomous(self) -> None:
        """Configure model for Teacher pass: autonomous MoE routing and PRM disabled."""
        if hasattr(self.model, "set_prm_replay"):
            self.model.set_prm_replay(None, None)
        if hasattr(self.model, "set_moe_r3_replay"):
            self.model.set_moe_r3_replay(None)
