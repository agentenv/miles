"""Post-step unbiased MXFP4 stochastic rounding for routed experts (``--mxfp4-rounding sr``).

Reads trainable routed-expert FP32 master weights directly from the Megatron optimizer after each
successful ``optimizer.step()`` and applies deterministic per-step unbiased E2M1 stochastic rounding
with BF16-amax E8M0 scale hysteresis and ``-0.0 -> +0.0`` canonicalization.

* In ``qat_and_export`` scope (default), the dequantized on-grid BF16 weight is copied into
  ``param.data`` once per optimizer step. Subsequent QAT forwards (both release-codec and Triton
  ``MILES_MXFP4_QAT_TRITON=1``) and raw HF exports observe the exact same on-grid weights
  (zero QAT-vs-export gap, no microbatch-to-microbatch re-sampling).
* In ``export_only`` scope, ``param.data`` is left untouched for RTN QAT while the packed SR
  ``(weight_packed, weight_scale)`` pair is cached on CPU for the next raw HF export.

Works for both ``EDP == 1`` (zero collectives) and ``EDP > 1`` distributed optimizers by gathering
each owned FP32 master shard across the expert-data-parallel group before deterministic SR.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from typing import Any

import torch
import torch.distributed as dist

from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, MXFP4_ROUNDING_MODES, quantize_mxfp4_sr_with_dequant

logger = logging.getLogger(__name__)

MXFP4_ROUNDING_RTN = "rtn"
MXFP4_ROUNDING_SR = "sr"
MXFP4_SR_SCOPE_QAT_AND_EXPORT = "qat_and_export"
MXFP4_SR_SCOPE_EXPORT_ONLY = "export_only"
MXFP4_SR_SCOPES = (MXFP4_SR_SCOPE_QAT_AND_EXPORT, MXFP4_SR_SCOPE_EXPORT_ONLY)

_EXPERT_PARAM_RE = re.compile(r"decoder\.layers\.(\d+)\.mlp\.experts\.(?:trainable\.)?(linear_fc[12])\.weight(\d+)$")
_EXPORT_ONLY_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_FALLBACK_STEP_COUNTER: int = 0


def get_mxfp4_sr_export_cache() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Cached CPU ``(weight_packed, weight_scale)`` tensors for ``--mxfp4-sr-scope export_only``."""
    return _EXPORT_ONLY_CACHE


def clear_mxfp4_sr_export_cache() -> None:
    """Clear any cached ``export_only`` SR export tensors."""
    _EXPORT_ONLY_CACHE.clear()


def _optimizer_wrappers(optimizer: Any) -> list[Any]:
    chained = getattr(optimizer, "chained_optimizers", None)  # config-access-exempt: Megatron ChainedOptimizer
    return list(chained) if chained else [optimizer]


def _collect_fp32_masters(optimizer: Any) -> dict[int, tuple[torch.Tensor | None, torch.Tensor]]:
    """Map ``id(model_param) -> (model_shard_view, fp32_master_tensor)``.

    Handles ``DistributedOptimizer``, ``HybridDeviceOptimizer`` CPU offload (``param_to_inner_param``),
    ``main_param`` attachments, and ``Float16OptimizerWithFloat16Params``.
    """
    masters: dict[int, tuple[torch.Tensor | None, torch.Tensor]] = {}
    for wrapper in _optimizer_wrappers(optimizer):
        m_groups = getattr(wrapper, "model_float16_groups", None)  # config-access-exempt: Megatron optimizer
        s_fp32 = getattr(wrapper, "shard_fp32_from_float16_groups", None)  # config-access-exempt: Megatron optimizer
        s_fp16 = getattr(wrapper, "shard_float16_groups", None)  # config-access-exempt: Megatron optimizer
        inner = getattr(getattr(wrapper, "optimizer", None), "param_to_inner_param", None)  # config-access-exempt: HDO

        if m_groups and s_fp32:
            for g_idx, (mg, sg) in enumerate(zip(m_groups, s_fp32, strict=False)):
                vg = s_fp16[g_idx] if (s_fp16 and g_idx < len(s_fp16)) else None
                for p_idx, (mp, sp) in enumerate(zip(mg, sg, strict=False)):
                    if sp is not None and sp.dtype == torch.float32:
                        view = vg[p_idx] if (vg is not None and p_idx < len(vg)) else None
                        masters[id(mp)] = (view, sp)

        if m_groups and s_fp16:
            for mg, sg in zip(m_groups, s_fp16, strict=False):
                for mp, shard in zip(mg, sg, strict=False):
                    if id(mp) in masters:
                        continue
                    main_p = getattr(mp, "main_param", None)  # config-access-exempt: Megatron param metadata
                    if main_p is not None and main_p.dtype == torch.float32:
                        masters[id(mp)] = (shard, main_p)
                        continue
                    if inner is not None and shard is not None:
                        fp32 = inner.get(shard)
                        if fp32 is not None and fp32.dtype == torch.float32:
                            masters[id(mp)] = (shard, fp32)

        f16_g = getattr(wrapper, "float16_groups", None)  # config-access-exempt: Megatron Float16Optimizer
        fp32_g = getattr(wrapper, "fp32_from_float16_groups", None)  # config-access-exempt: Megatron Float16Optimizer
        if f16_g and fp32_g:
            for mg, sg in zip(f16_g, fp32_g, strict=False):
                for mp, sp in zip(mg, sg, strict=False):
                    if id(mp) not in masters and sp is not None and sp.dtype == torch.float32:
                        masters[id(mp)] = (None, sp)

    return masters


def _ep_rank() -> int:
    try:
        from miles.backends.training_utils.parallel import get_parallel_state

        return int(get_parallel_state().ep.rank)
    except Exception:
        return 0


def _edp_group_and_size() -> tuple[Any, int]:
    try:
        from miles.backends.training_utils.parallel import get_parallel_state

        if dist.is_available() and dist.is_initialized():
            edp = get_parallel_state().edp
            if edp is not None and int(edp.size) > 1 and edp.group is not None:
                return edp.group, int(edp.size)
    except Exception:
        pass
    return None, 1


def _resolve_step(model: Any, rollout_id: int, step_id: int) -> int:
    global _FALLBACK_STEP_COUNTER
    try:
        from miles.backends.training_utils.model_companion import ModelCompanionWeightVersionUtils

        chunks = list(model) if isinstance(model, (list, tuple)) else [model]
        return int(ModelCompanionWeightVersionUtils.weight_version(chunks))
    except Exception:
        _FALLBACK_STEP_COUNTER += 1
        return max(_FALLBACK_STEP_COUNTER, int(rollout_id) * 1024 + int(step_id) + 1)


def _iter_trainable_experts(model: Any) -> Iterator[tuple[int, str, int, torch.nn.Parameter]]:
    """Yield ``(layer_idx, projection, hf_expert_id, param)`` for local trainable routed experts."""
    chunks = list(model) if isinstance(model, (list, tuple)) else [model]
    layout = None
    hf_expert_id_fn = None
    try:
        from miles_plugins.models.kimi_k3.partial_experts import hf_expert_id_for_export
        from miles_plugins.models.kimi_k3.permute import get_active_slot_layout

        layout = get_active_slot_layout()
        hf_expert_id_fn = hf_expert_id_for_export
    except Exception:
        pass

    ep_r = _ep_rank()
    for chunk in chunks:
        for name, param in chunk.named_parameters():
            if not param.requires_grad or param.dtype not in (torch.bfloat16, torch.float16):
                continue
            match = _EXPERT_PARAM_RE.search(name)
            if match is None:
                continue
            layer_idx = int(match.group(1))
            projection = match.group(2)
            local_or_global_idx = int(match.group(3))
            if layout is not None and hf_expert_id_fn is not None:
                n_local = layout.num_experts // layout.ep_size
                k_local = layout.num_trainable // layout.ep_size
                if local_or_global_idx < k_local:
                    global_slot = ep_r * n_local + local_or_global_idx
                else:
                    global_slot = local_or_global_idx
                hf_eid = int(hf_expert_id_fn(layout, layer_idx, global_slot))
            else:
                hf_eid = local_or_global_idx
            yield layer_idx, projection, hf_eid, param


def _hf_slices(
    layer_idx: int, projection: str, hf_eid: int, tensor_2d: torch.Tensor
) -> list[tuple[str, torch.Tensor]]:
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts.{hf_eid}"
    if projection == "linear_fc1":
        gate, up = tensor_2d.chunk(2, dim=0)
        return [
            (f"{prefix}.w1.weight", gate.contiguous()),
            (f"{prefix}.w3.weight", up.contiguous()),
        ]
    return [(f"{prefix}.w2.weight", tensor_2d.contiguous())]


def _full_fp32_master_2d(
    param: torch.nn.Parameter,
    entry: tuple[torch.Tensor | None, torch.Tensor] | None,
    edp_group: Any,
    edp_size: int,
) -> torch.Tensor:
    """Reconstruct the full FP32 master tensor for ``param`` (zero collectives when ``EDP == 1``)."""
    if entry is not None:
        view, fp32_shard = entry
        if fp32_shard.numel() == param.numel():
            return fp32_shard.detach().reshape(param.shape)
    else:
        view, fp32_shard = None, None

    if edp_group is None or edp_size <= 1:
        raise RuntimeError(
            f"MXFP4 SR requires full FP32 master weights for trainable expert parameter of shape {tuple(param.shape)}; "
            f"got shard numel={None if fp32_shard is None else fp32_shard.numel()}"
        )

    buf = torch.zeros(param.numel(), dtype=torch.float32, device=param.device)
    if fp32_shard is not None and fp32_shard.numel() > 0:
        if view is None:
            raise RuntimeError("MXFP4 SR distributed gather requires shard view to locate parameter offset")
        start = int(view.storage_offset()) - int(param.storage_offset())
        end = start + int(fp32_shard.numel())
        if start < 0 or end > param.numel():
            raise RuntimeError(f"MXFP4 SR shard offset [{start}:{end}] out of range for numel={param.numel()}")
        buf[start:end].copy_(fp32_shard.detach().to(device=param.device, dtype=torch.float32, non_blocking=False))
    dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=edp_group)
    return buf.reshape(param.shape)


def _resolve_base_seed(args: Any) -> int:
    backend = getattr(args, "backend", None)  # config-access-exempt: TrainerConfig nests seed under args.backend
    if backend is not None:
        seed = getattr(backend, "seed", None)  # config-access-exempt: backend slice may be mocked in unit tests
        if seed is not None:
            return int(seed)
    seed = getattr(args, "seed", None)  # config-access-exempt: standalone Namespace callers in unit tests
    return int(seed) if seed is not None else 42


@torch.no_grad()
def apply_mxfp4_sr_after_step(
    args: Any,
    model: Any,
    optimizer: Any,
    *,
    rollout_id: int = 0,
    step_id: int = 0,
) -> int:
    """Apply deterministic post-step MXFP4 SR to all local trainable routed experts.

    Returns the number of trainable routed-expert parameters processed.
    """
    rounding = args.mxfp4_rounding
    if rounding != MXFP4_ROUNDING_SR:
        return 0
    scope = args.mxfp4_sr_scope
    if scope not in MXFP4_SR_SCOPES:
        raise ValueError(f"--mxfp4-sr-scope must be one of {MXFP4_SR_SCOPES}, got {scope!r}")

    base_seed = _resolve_base_seed(args)
    step = _resolve_step(model, rollout_id, step_id)
    ep_r = _ep_rank()
    edp_group, edp_size = _edp_group_and_size()
    masters = _collect_fp32_masters(optimizer)

    if scope == MXFP4_SR_SCOPE_QAT_AND_EXPORT:
        clear_mxfp4_sr_export_cache()
    else:
        new_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    processed = 0
    for layer_idx, projection, hf_eid, param in _iter_trainable_experts(model):
        fp32_2d = _full_fp32_master_2d(param, masters.get(id(param)), edp_group, edp_size)
        slices = _hf_slices(layer_idx, projection, hf_eid, fp32_2d)

        if scope == MXFP4_SR_SCOPE_QAT_AND_EXPORT:
            deq_parts: list[torch.Tensor] = []
            for hf_name, sl_fp32 in slices:
                _, _, deq_bf16 = quantize_mxfp4_sr_with_dequant(
                    sl_fp32,
                    MXFP4_GROUP_SIZE,
                    base_seed=base_seed,
                    step=step,
                    tensor_name=hf_name,
                    rank=ep_r,
                    device=param.device,
                    bf16_amax_hysteresis=True,
                )
                deq_parts.append(deq_bf16)
            combined = torch.cat(deq_parts, dim=0) if len(deq_parts) > 1 else deq_parts[0]
            param.data.copy_(combined.to(dtype=param.dtype))
        else:
            for hf_name, sl_fp32 in slices:
                packed, scale, _ = quantize_mxfp4_sr_with_dequant(
                    sl_fp32,
                    MXFP4_GROUP_SIZE,
                    base_seed=base_seed,
                    step=step,
                    tensor_name=hf_name,
                    rank=ep_r,
                    device=param.device,
                    bf16_amax_hysteresis=True,
                )
                new_cache[hf_name] = (packed.cpu(), scale.cpu())
        processed += 1

    if scope == MXFP4_SR_SCOPE_EXPORT_ONLY:
        _EXPORT_ONLY_CACHE.clear()
        _EXPORT_ONLY_CACHE.update(new_cache)

    return processed


__all__ = [
    "MXFP4_ROUNDING_MODES",
    "MXFP4_ROUNDING_RTN",
    "MXFP4_ROUNDING_SR",
    "MXFP4_SR_SCOPE_EXPORT_ONLY",
    "MXFP4_SR_SCOPE_QAT_AND_EXPORT",
    "MXFP4_SR_SCOPES",
    "apply_mxfp4_sr_after_step",
    "clear_mxfp4_sr_export_cache",
    "get_mxfp4_sr_export_cache",
]
