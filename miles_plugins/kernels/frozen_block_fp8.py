"""Load-time one-shot offline Block-FP8 (E4M3) linear layer and backbone quantizer.

CUDA-only on its native paths; CPU keeps a numerically equivalent reference path for unit tests.

This module provides:
1. FrozenBlockFP8Linear / FrozenBlockFP8MegatronLinear: memory-efficient frozen linear layers holding
   offline Block-FP8 E4M3 weights, with dynamic FP8 activation / grad-output scaling.
2. FrozenBlockFP8LinearFunction: autograd function computing forward and backward dX with strictly zero
   wgrad. On CUDA it dispatches to real NVIDIA FP8 Tensor Core GEMMs, in priority order:
     a. DeepGEMM (``fp8_gemm_nt`` / legacy ``gemm_fp8_fp8_bf16_nt``): 1x128 activations x 128x128 weights;
     b. ``torch._scaled_mm`` (cuBLASLt FP8): rowwise scales on SM90+, per-tensor scales on SM89;
     c. the dequantize-and-matmul reference path, which is a Fake-QAT fallback: allowed on CPU and on
        CUDA only while ``require_native_blackwell_accel`` is off (it raises otherwise).
   A backend counts as usable only after a one-time numerical self-test on the device passed.
3. quantize_frozen_backbone_to_block_fp8: opt-in conversion of frozen KDA, non-mounted MLA, shared-expert
   and Latent MoE projections, strictly keeping ShardedShortConv (FP32), chunk_kda recurrence state,
   RMSNorm, embeddings / lm_head, AttnRes projections, the trainable pre_attn of PRM-mounted layers,
   routed experts and every PRM-V6 module in their original dtype.
4. get_block_fp8_backend_info / check_blackwell_accel_status: startup self-check reports.
"""

from __future__ import annotations

import functools
import importlib.util
import inspect
import logging
from collections.abc import Callable, Sequence

import torch
import torch.nn as nn

# the strict switch (set_require_native_blackwell_accel / MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL) has one owner
from miles_plugins.kernels.mxfp4_transpose_mxfp8 import (
    REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV,
    get_mxfp4_kernel_backend_info,
    require_native_blackwell_accel_enabled,
    run_mxfp4_startup_self_tests,
)

logger = logging.getLogger(__name__)

# Optional NVIDIA SM90 / SM100 kernel library, imported on the first probe of an SM90 / SM100 device and
# never at module import: ``import deep_gemm`` runs its own environment checks (it asserts on a missing
# CUDA_HOME), which must not break ``import miles_plugins`` on hosts that never use it.
_DEEP_GEMM_NOT_LOADED = object()
deep_gemm = _DEEP_GEMM_NOT_LOADED


def _load_deep_gemm():
    """The ``deep_gemm`` module, or None when it cannot be imported for any reason."""
    global deep_gemm
    if deep_gemm is _DEEP_GEMM_NOT_LOADED:
        try:
            import deep_gemm as module  # deferred optional dependency, see above
        except Exception as error:  # ImportError, OSError, AssertionError (CUDA_HOME), CUDA init errors...
            logger.info("deep_gemm is unavailable (%s: %s)", type(error).__name__, error)
            module = None
        deep_gemm = module
    return deep_gemm


FP8_E4M3_MAX: float = 448.0
BLOCK_FP8_AMAX_FLOOR: float = 1e-12
DEFAULT_BLOCK_SIZE: int = 128

# Weight scale layouts. ROW: one scale per (row, K-block), shape [N, K // block]; a single K-block is the
# cuBLASLt rowwise layout. BLOCK128_UE8M0: DeepGEMM 128x128 blocks with power-of-two scales, shape
# [N // 128, K // 128]; it transposes exactly, so dX needs no requantization.
LAYOUT_ROW: str = "row"
LAYOUT_BLOCK128_UE8M0: str = "block128_ue8m0"

BACKEND_DEEP_GEMM: str = "deep_gemm"
BACKEND_SCALED_MM: str = "scaled_mm"
BACKEND_REFERENCE: str = "reference"
NATIVE_BACKENDS: frozenset[str] = frozenset({BACKEND_DEEP_GEMM, BACKEND_SCALED_MM})

SCALED_MM_ALIGNMENT: int = 16  # cuBLASLt FP8 GEMM needs K and N divisible by 16; M is padded up to it
# 1x128 activation scales x 128x128 weight scales. SM100 DeepGEMM defaults to (1, 1, 128), so it is explicit.
DEEP_GEMM_RECIPE: tuple[int, int, int] = (1, DEFAULT_BLOCK_SIZE, DEFAULT_BLOCK_SIZE)
SCALED_MM_ROWWISE: str = "rowwise"
SCALED_MM_PER_TENSOR: str = "per_tensor"
_PROBE_COSINE_THRESHOLD: float = 0.999
_SELF_TEST_ROWS: int = 37  # deliberately not a multiple of 16: the self-test covers the row-padding path


# ----------------------------------------------------------------------------------------------------
# Quantization
# ----------------------------------------------------------------------------------------------------


def _to_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """Round scales up to powers of two (UE8M0-representable), as SM100 DeepGEMM requires."""
    return torch.exp2(torch.ceil(torch.log2(scale)))


def quantize_to_block_fp8(
    tensor: torch.Tensor,
    block_size: int = DEFAULT_BLOCK_SIZE,
    pow2_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor along the last dimension into blocks of size block_size in FP8 E4M3.

    Args:
        tensor: Tensor of shape [..., K].
        block_size: Block size along the last dimension (default: 128).
        pow2_scale: Round each scale up to a power of two (UE8M0).

    Returns:
        tuple (fp8_data, scale):
            fp8_data: Tensor of shape [..., K] with dtype torch.float8_e4m3fn.
            scale: float32 tensor of shape [..., K // eff_block_size].
    """
    orig_shape = tensor.shape
    last_dim = orig_shape[-1]
    eff_block_size = min(block_size, last_dim)
    if last_dim % eff_block_size != 0:
        raise ValueError(f"Last dimension {last_dim} must be divisible by effective block size {eff_block_size}")

    flat = tensor.reshape(-1, eff_block_size).float()
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp_min(BLOCK_FP8_AMAX_FLOOR)
    scale = amax / FP8_E4M3_MAX
    if pow2_scale:
        scale = _to_ue8m0(scale)

    scaled = (flat / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    fp8_data = scaled.to(torch.float8_e4m3fn).view(orig_shape)
    scale_out = scale.view(*orig_shape[:-1], last_dim // eff_block_size)
    return fp8_data, scale_out


def dequantize_from_block_fp8(
    fp8_data: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = DEFAULT_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize Block-FP8 tensor back to target floating-point dtype."""
    orig_shape = fp8_data.shape
    last_dim = orig_shape[-1]
    eff_block_size = min(block_size, last_dim)
    flat_data = fp8_data.reshape(-1, eff_block_size).float()
    flat_scale = scale.reshape(-1, 1).float()
    dequant = flat_data * flat_scale
    return dequant.view(orig_shape).to(dtype)


def quantize_weight_to_block128_ue8m0(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] weight into DeepGEMM 128x128 blocks with power-of-two scales [N // 128, K // 128]."""
    out_features, in_features = weight.shape
    block = DEFAULT_BLOCK_SIZE
    if out_features % block != 0 or in_features % block != 0:
        raise ValueError(f"128x128 Block-FP8 needs both dims divisible by {block}, got {tuple(weight.shape)}")
    blocks = weight.float().view(out_features // block, block, in_features // block, block)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(BLOCK_FP8_AMAX_FLOOR)
    scale = _to_ue8m0(amax / FP8_E4M3_MAX)
    fp8_data = (blocks / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return fp8_data.view(out_features, in_features), scale.view(out_features // block, in_features // block)


def _quantize_weight(weight: torch.Tensor, layout: str, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if layout == LAYOUT_BLOCK128_UE8M0:
        return quantize_weight_to_block128_ue8m0(weight)
    return quantize_to_block_fp8(weight, block_size=block_size)


def _weight_scale_shape(out_features: int, in_features: int, layout: str, block_size: int) -> tuple[int, int]:
    num_k_blocks = in_features // min(block_size, in_features)
    if layout == LAYOUT_BLOCK128_UE8M0:
        return out_features // DEFAULT_BLOCK_SIZE, num_k_blocks
    return out_features, num_k_blocks


def _dequantize_weight(
    weight_fp8: torch.Tensor, weight_scale: torch.Tensor, layout: str, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantized [N, K] weight; reference path, probes and the ``weight`` compatibility view only."""
    in_features = weight_fp8.shape[1]
    k_block = in_features // weight_scale.shape[1]
    if layout == LAYOUT_ROW:
        return dequantize_from_block_fp8(weight_fp8, weight_scale, block_size=k_block, dtype=dtype)
    full_scale = weight_scale.float().repeat_interleave(DEFAULT_BLOCK_SIZE, dim=0).repeat_interleave(k_block, dim=1)
    return (weight_fp8.float() * full_scale).to(dtype)


# ----------------------------------------------------------------------------------------------------
# Native FP8 Tensor Core GEMMs
# ----------------------------------------------------------------------------------------------------


def _scaled_mm(
    lhs_fp8: torch.Tensor,
    rhs_fp8_col_major: torch.Tensor,
    lhs_scale: torch.Tensor,
    rhs_scale: torch.Tensor,
    out_dtype: torch.dtype,
    mode: str,
) -> torch.Tensor:
    """cuBLASLt FP8 GEMM: row-major lhs [M, K] (scale [M, 1]) x column-major rhs [K, N] (scale [1, N]).

    M need not be 16-aligned: the lhs is zero-padded to the next multiple of 16 (unit scales on the padding
    rows) and the padding rows are cut from the result."""
    rows = lhs_fp8.shape[0]
    padding = -rows % SCALED_MM_ALIGNMENT
    if padding:
        lhs_fp8 = torch.cat([lhs_fp8, lhs_fp8.new_zeros(padding, lhs_fp8.shape[1])])
    if mode == SCALED_MM_ROWWISE:
        if padding:
            lhs_scale = torch.cat([lhs_scale, lhs_scale.new_ones(padding, 1)])
        out = torch._scaled_mm(
            lhs_fp8,
            rhs_fp8_col_major,
            scale_a=lhs_scale.contiguous(),
            scale_b=rhs_scale.contiguous(),
            out_dtype=out_dtype,
        )
        return out[:rows]
    # per-tensor (SM89): unit scales inside the FP8 GEMM, the separable row / column scales applied after
    unit = lhs_scale.new_ones(())
    raw = torch._scaled_mm(lhs_fp8, rhs_fp8_col_major, scale_a=unit, scale_b=unit, out_dtype=out_dtype)
    return (raw[:rows].float() * (lhs_scale * rhs_scale)).to(out_dtype)


def _scaled_mm_forward(x_2d: torch.Tensor, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, mode: str):
    """Y = X @ W^T with rowwise weight scales [N, 1]; ``weight_fp8.t()`` is already column-major."""
    out_features, in_features = weight_fp8.shape
    x_fp8, x_scale = quantize_to_block_fp8(x_2d, block_size=in_features)
    return _scaled_mm(x_fp8, weight_fp8.t(), x_scale, weight_scale.reshape(1, out_features), x_2d.dtype, mode)


def _scaled_mm_backward_dx(dy_2d: torch.Tensor, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, mode: str):
    """dX = dY @ W. The weight scale runs along the contraction dim N, so it is folded into dY before dY is
    quantized; the FP8 codes of W are then used as they are (unit column scales)."""
    out_features, in_features = weight_fp8.shape
    folded = dy_2d.float() * weight_scale.reshape(1, out_features)
    dy_fp8, dy_scale = quantize_to_block_fp8(folded, block_size=out_features)
    del folded
    # ephemeral transposed copy so that W [N, K] is column-major; freed on return (+0 resident bytes)
    rhs = weight_fp8.t().contiguous().t()
    return _scaled_mm(dy_fp8, rhs, dy_scale, weight_scale.new_ones(1, in_features), dy_2d.dtype, mode)


def _deep_gemm_installed() -> bool:
    """Whether deep_gemm is present, without importing it on hosts that have not probed it yet."""
    if deep_gemm is _DEEP_GEMM_NOT_LOADED:
        return importlib.util.find_spec("deep_gemm") is not None
    return deep_gemm is not None


def _deep_gemm_api() -> str | None:
    module = _load_deep_gemm()
    if module is None:
        return None
    for name in ("fp8_gemm_nt", "gemm_fp8_fp8_bf16_nt"):
        if name in vars(module):
            return name
    return None


def _accepts_recipe(gemm: Callable) -> bool:
    """Whether this ``fp8_gemm_nt`` takes ``recipe``. pybind11 functions expose no introspectable signature,
    only a docstring that spells it out."""
    try:
        return "recipe" in inspect.signature(gemm).parameters
    except (TypeError, ValueError):
        return "recipe" in (gemm.__doc__ or "")


def _deep_gemm_nt(lhs: tuple, rhs: tuple, out: torch.Tensor, sm_major: int) -> None:
    """out = lhs @ rhs^T on DeepGEMM; lhs scales 1x128 [M, K // 128], rhs scales 128x128 [N // 128, K // 128]."""
    module = _load_deep_gemm()
    if _deep_gemm_api() == "fp8_gemm_nt":
        # SM100 packs the power-of-two float scales into UE8M0 itself; SM90 consumes FP32 scales
        kwargs = {"disable_ue8m0_cast": sm_major < 10}
        if _accepts_recipe(module.fp8_gemm_nt):
            kwargs["recipe"] = DEEP_GEMM_RECIPE
        module.fp8_gemm_nt(lhs, rhs, out, **kwargs)
        return
    lhs_data, lhs_scale = lhs
    module.gemm_fp8_fp8_bf16_nt((lhs_data, module.get_col_major_tma_aligned_tensor(lhs_scale)), rhs, out)


def _deep_gemm_forward(x_2d: torch.Tensor, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, sm_major: int):
    x_fp8, x_scale = quantize_to_block_fp8(x_2d, block_size=DEFAULT_BLOCK_SIZE, pow2_scale=True)
    out = torch.empty(x_2d.shape[0], weight_fp8.shape[0], dtype=torch.bfloat16, device=x_2d.device)
    _deep_gemm_nt((x_fp8, x_scale), (weight_fp8, weight_scale), out, sm_major)
    return out.to(x_2d.dtype)


def _deep_gemm_backward_dx(dy_2d: torch.Tensor, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, sm_major: int):
    """dX = dY @ (W^T)^T. A 128x128 block scale transposes exactly, so W^T needs no requantization."""
    dy_fp8, dy_scale = quantize_to_block_fp8(dy_2d, block_size=DEFAULT_BLOCK_SIZE, pow2_scale=True)
    weight_t = weight_fp8.t()  # SM100 reads this MN-major view in place
    if sm_major < 10 or _deep_gemm_api() != "fp8_gemm_nt":
        weight_t = weight_t.contiguous()  # SM90 is K-major only: ephemeral copy, freed on return
    out = torch.empty(dy_2d.shape[0], weight_fp8.shape[1], dtype=torch.bfloat16, device=dy_2d.device)
    _deep_gemm_nt((dy_fp8, dy_scale), (weight_t, weight_scale.t().contiguous()), out, sm_major)
    return out.to(dy_2d.dtype)


def _reference_forward(
    x_2d: torch.Tensor, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, layout: str, block_size: int
):
    """Dequantize-and-matmul (Fake QAT). CPU unit tests and non-strict CUDA fallback only."""
    x_fp8, x_scale = quantize_to_block_fp8(x_2d, block_size=block_size)
    x_sim = dequantize_from_block_fp8(x_fp8, x_scale, block_size=block_size, dtype=x_2d.dtype)
    return torch.matmul(x_sim, _dequantize_weight(weight_fp8, weight_scale, layout, x_2d.dtype).t())


def _reference_backward_dx(
    dy_2d: torch.Tensor, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, layout: str, block_size: int
):
    out_features = dy_2d.shape[1]
    if out_features % min(block_size, out_features) != 0:
        block_size = out_features  # e.g. a rowwise K-block that does not divide N: one block per row
    dy_fp8, dy_scale = quantize_to_block_fp8(dy_2d, block_size=block_size)
    dy_sim = dequantize_from_block_fp8(dy_fp8, dy_scale, block_size=block_size, dtype=dy_2d.dtype)
    return torch.matmul(dy_sim, _dequantize_weight(weight_fp8, weight_scale, layout, dy_2d.dtype))


# ----------------------------------------------------------------------------------------------------
# Backend capability, self-test and selection
# ----------------------------------------------------------------------------------------------------


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _cuda_capability(device: torch.device) -> tuple[int, int] | None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return tuple(torch.cuda.get_device_capability(device))


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _self_test(
    device: torch.device,
    layout: str,
    forward: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    backward_dx: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
) -> None:
    """Run one small forward and dX GEMM on the device and compare with the float reference; raises on a
    kernel error or on a numerical mismatch, so a backend is never reported usable on import alone."""
    generator = torch.Generator().manual_seed(0)
    out_features, in_features, rows = 256, 384, _SELF_TEST_ROWS
    weight = torch.randn(out_features, in_features, generator=generator).to(device)
    x = torch.randn(rows, in_features, generator=generator).to(device=device, dtype=torch.bfloat16)
    dy = torch.randn(rows, out_features, generator=generator).to(device=device, dtype=torch.bfloat16)
    weight_fp8, weight_scale = _quantize_weight(weight, layout, block_size=in_features)
    weight_ref = _dequantize_weight(weight_fp8, weight_scale, layout, torch.float32)
    checks = {
        "forward": (forward(x, weight_fp8, weight_scale), x.float() @ weight_ref.t()),
        "backward dX": (backward_dx(dy, weight_fp8, weight_scale), dy.float() @ weight_ref),
    }
    for name, (actual, expected) in checks.items():
        cosine = _cosine(actual, expected)
        if not cosine >= _PROBE_COSINE_THRESHOLD:
            raise RuntimeError(f"{name} self-test cosine {cosine:.6f} < {_PROBE_COSINE_THRESHOLD}")


@functools.cache
def _probe_deep_gemm(device_str: str) -> tuple[bool, str]:
    """(usable, detail) for DeepGEMM on this device; self-tested once per device."""
    device = torch.device(device_str)
    capability = _cuda_capability(device)
    if capability is None or capability[0] not in (9, 10):  # checked first: other hosts never import deep_gemm
        return False, f"deep_gemm needs an SM90 / SM100 GPU, got {capability}"
    api = _deep_gemm_api()
    if api is None:
        return False, "deep_gemm is not installed, failed to import or exposes no FP8 GEMM"
    sm_major = capability[0]
    try:
        _self_test(
            device,
            LAYOUT_BLOCK128_UE8M0,
            forward=lambda x, w, s: _deep_gemm_forward(x, w, s, sm_major),
            backward_dx=lambda dy, w, s: _deep_gemm_backward_dx(dy, w, s, sm_major),
        )
    except Exception as error:  # a kernel that cannot run or is wrong is reported, never used
        detail = f"deep_gemm.{api} self-test failed: {type(error).__name__}: {error}"
        logger.warning(
            "Block-FP8 on %s (SM%d%d): %s. DeepGEMM is disabled on this device; falling back to "
            "torch._scaled_mm or the reference path.",
            device_str,
            *capability,
            detail,
        )
        return False, detail
    return True, f"deep_gemm.{api} 1x128 x 128x128 Block-FP8, self-test passed"


@functools.cache
def _probe_scaled_mm(device_str: str) -> tuple[str | None, str]:
    """(mode, detail) for ``torch._scaled_mm`` on this device: rowwise first, then per-tensor."""
    device = torch.device(device_str)
    capability = _cuda_capability(device)
    if "_scaled_mm" not in dir(torch):
        return None, "this PyTorch build has no torch._scaled_mm"
    if capability is None or capability < (8, 9):
        return None, f"FP8 Tensor Cores need SM89+, got {capability}"
    failures = []
    for mode in (SCALED_MM_ROWWISE, SCALED_MM_PER_TENSOR):
        try:
            _self_test(
                device,
                LAYOUT_ROW,
                forward=lambda x, w, s, mode=mode: _scaled_mm_forward(x, w, s, mode),
                backward_dx=lambda dy, w, s, mode=mode: _scaled_mm_backward_dx(dy, w, s, mode),
            )
        except Exception as error:  # a kernel that cannot run or is wrong is reported, never used
            failures.append(f"{mode}: {type(error).__name__}: {error}")
            continue
        return mode, f"torch._scaled_mm {mode} FP8 E4M3, self-test passed"
    detail = "torch._scaled_mm self-test failed (" + "; ".join(failures) + ")"
    logger.warning(
        "Block-FP8 on %s (SM%d%d): %s. torch._scaled_mm is disabled on this device.", device_str, *capability, detail
    )
    return None, detail


def plan_block_fp8_weight(
    device: torch.device | str | None,
    out_features: int,
    in_features: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[str, str, int]:
    """(backend, layout, block_size) a weight of this shape gets on this device. The layout is chosen for the
    best usable native kernel; ``torch._scaled_mm`` has no 1x128 mode, so it takes one K-block per row."""
    device = _resolve_device(device)
    if device.type == "cuda":
        block = DEFAULT_BLOCK_SIZE
        if block_size == block and out_features % block == 0 and in_features % block == 0:
            if _probe_deep_gemm(str(device))[0]:
                return BACKEND_DEEP_GEMM, LAYOUT_BLOCK128_UE8M0, block
        if out_features % SCALED_MM_ALIGNMENT == 0 and in_features % SCALED_MM_ALIGNMENT == 0:
            if _probe_scaled_mm(str(device))[0] is not None:
                return BACKEND_SCALED_MM, LAYOUT_ROW, in_features
    return BACKEND_REFERENCE, LAYOUT_ROW, block_size


@functools.cache
def _warn_reference_fallback(device_str: str, reason: str) -> None:
    logger.warning(
        "Block-FP8 on %s falls back to the dequantize-and-matmul reference path (Fake QAT, no FP8 Tensor "
        "Core): %s. Set %s=1 to make this an error.",
        device_str,
        reason,
        REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV,
    )


def select_block_fp8_backend(device: torch.device, layout: str, weight_shape: tuple, num_scale_cols: int) -> str:
    """Backend that executes a quantized weight of this layout on this device. On CUDA, raises instead of
    returning the reference path while ``require_native_blackwell_accel`` is on."""
    if device.type != "cuda":
        return BACKEND_REFERENCE
    out_features, in_features = weight_shape
    if layout == LAYOUT_BLOCK128_UE8M0:
        usable, reason = _probe_deep_gemm(str(device))
        if usable:
            return BACKEND_DEEP_GEMM
    elif num_scale_cols != 1:
        reason = f"row layout with {num_scale_cols} K-blocks has no single-GEMM cuBLASLt form (needs rowwise)"
    elif out_features % SCALED_MM_ALIGNMENT or in_features % SCALED_MM_ALIGNMENT:
        reason = f"weight shape {tuple(weight_shape)} is not {SCALED_MM_ALIGNMENT}-aligned for cuBLASLt FP8"
    else:
        mode, reason = _probe_scaled_mm(str(device))
        if mode is not None:
            return BACKEND_SCALED_MM
    if require_native_blackwell_accel_enabled():
        raise RuntimeError(
            f"require_native_blackwell_accel is on, but the Block-FP8 GEMM on {device} has no native FP8 "
            f"Tensor Core path ({reason}); refusing the silent Fake-QAT BF16 fallback."
        )
    _warn_reference_fallback(str(device), reason)
    return BACKEND_REFERENCE


def get_block_fp8_backend_info(device: torch.device | str | None = None) -> dict:
    """Block-FP8 hardware backend report for a device (default: current CUDA device, else CPU)."""
    device = _resolve_device(device)
    capability = _cuda_capability(device)
    deep_gemm_usable, deep_gemm_detail = _probe_deep_gemm(str(device))
    scaled_mm_mode, scaled_mm_detail = _probe_scaled_mm(str(device))
    if deep_gemm_usable:
        backend = BACKEND_DEEP_GEMM
    elif scaled_mm_mode is not None:
        backend = BACKEND_SCALED_MM
    else:
        backend = BACKEND_REFERENCE
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if capability is not None else "cpu",
        "capability": capability,
        "sm": f"SM{capability[0]}{capability[1]}" if capability is not None else None,
        "is_sm100": capability is not None and capability[0] == 10,
        "fp8_tensor_core": capability is not None and capability >= (8, 9),
        "deep_gemm": {
            "installed": _deep_gemm_installed(),
            "api": _deep_gemm_api() if deep_gemm_usable else None,
            "usable": deep_gemm_usable,
            "detail": deep_gemm_detail,
        },
        "scaled_mm": {
            "present": "_scaled_mm" in dir(torch),
            "mode": scaled_mm_mode,
            "usable": scaled_mm_mode is not None,
            "detail": scaled_mm_detail,
        },
        "backend": backend,
        "native": backend in NATIVE_BACKENDS,
        "require_native": require_native_blackwell_accel_enabled(),
    }


# ----------------------------------------------------------------------------------------------------
# Autograd function and modules
# ----------------------------------------------------------------------------------------------------


class FrozenBlockFP8LinearFunction(torch.autograd.Function):
    """Autograd function executing Block-FP8 forward and backward dX with strictly zero wgrad."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        layout: str = LAYOUT_ROW,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        backend = select_block_fp8_backend(x.device, layout, tuple(weight_fp8.shape), weight_scale.shape[1])

        if backend == BACKEND_DEEP_GEMM:
            out_2d = _deep_gemm_forward(x_2d, weight_fp8, weight_scale, _cuda_capability(x.device)[0])
        elif backend == BACKEND_SCALED_MM:
            out_2d = _scaled_mm_forward(x_2d, weight_fp8, weight_scale, _probe_scaled_mm(str(x.device))[0])
        else:
            out_2d = _reference_forward(x_2d, weight_fp8, weight_scale, layout, block_size)
        if bias is not None:
            out_2d = out_2d + bias

        # Save ONLY weights for backward dX; strictly do NOT save activations
        ctx.save_for_backward(weight_fp8, weight_scale)
        ctx.layout = layout
        ctx.block_size = block_size
        ctx.backend = backend
        ctx.orig_in_features = orig_shape[-1]
        return out_2d.view(*orig_shape[:-1], weight_fp8.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_fp8, weight_scale = ctx.saved_tensors
        orig_shape = grad_output.shape
        dy_2d = grad_output.reshape(-1, orig_shape[-1])

        # dX = dY @ W, on the same backend the forward ran on
        if ctx.backend == BACKEND_DEEP_GEMM:
            dx_2d = _deep_gemm_backward_dx(dy_2d, weight_fp8, weight_scale, _cuda_capability(dy_2d.device)[0])
        elif ctx.backend == BACKEND_SCALED_MM:
            mode = _probe_scaled_mm(str(dy_2d.device))[0]
            dx_2d = _scaled_mm_backward_dx(dy_2d, weight_fp8, weight_scale, mode)
        else:
            dx_2d = _reference_backward_dx(dy_2d, weight_fp8, weight_scale, ctx.layout, ctx.block_size)

        dx = dx_2d.view(*orig_shape[:-1], ctx.orig_in_features)
        # dX for input x; None for weight_fp8 and every other input (zero wgrad)
        return (dx, *([None] * (len(ctx.needs_input_grad) - 1)))


class FrozenBlockFP8Linear(nn.Module):
    """Linear layer holding offline Block-FP8 E4M3 weights with zero wgrad.

    Memory consumption is ~1 byte per parameter (FP8 weight + block scale),
    yielding ~2x resident weight memory savings compared to BF16.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        block_size: int = DEFAULT_BLOCK_SIZE,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        layout: str = LAYOUT_ROW,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.layout = layout

        # Register frozen parameters (requires_grad = False)
        self.weight_fp8 = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty(
                _weight_scale_shape(out_features, in_features, layout, block_size), dtype=torch.float32, device=device
            ),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, dtype=dtype, device=device),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        **kwargs,
    ) -> FrozenBlockFP8Linear:
        """One-shot offline quantization of a [N, K] weight into the layout its device's best kernel reads."""
        out_features, in_features = weight.shape
        _, layout, block_size = plan_block_fp8_weight(weight.device, out_features, in_features, block_size)
        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            block_size=block_size,
            device=weight.device,
            dtype=weight.dtype,
            layout=layout,
            **kwargs,
        )
        with torch.no_grad():
            w_fp8, w_scale = _quantize_weight(weight.detach(), layout, block_size)
            layer.weight_fp8.copy_(w_fp8)
            layer.weight_scale.copy_(w_scale)
            if bias is not None:
                layer.bias.copy_(bias.detach())
        return layer

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> FrozenBlockFP8Linear:
        """Create a FrozenBlockFP8Linear from an existing nn.Linear via offline one-shot quantization."""
        layer = cls.from_weight(linear.weight, linear.bias, block_size=block_size)

        # Preserve custom attributes like _mark_sharded or model parallel metadata
        for attr in ("_sharded_params", "_is_sharded", "_tp_group"):
            if hasattr(
                linear, attr
            ):  # config-access-exempt: Megatron tensor-parallel attributes are dynamically stamped on Linear modules
                setattr(
                    layer, attr, getattr(linear, attr)
                )  # config-access-exempt: Megatron tensor-parallel attributes are dynamically stamped on Linear modules

        return layer

    @property
    def weight(self) -> torch.Tensor:
        """Dequantized weight view for inspection or TP operations. Not a compute path: a caller that feeds it
        to ``F.linear`` runs a BF16 GEMM, so such projections must stay unquantized instead."""
        return _dequantize_weight(self.weight_fp8, self.weight_scale, self.layout, torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return FrozenBlockFP8LinearFunction.apply(
            x, self.weight_fp8, self.weight_scale, self.bias, self.block_size, self.layout
        )

    def _apply(self, fn, recurse: bool = True):
        """Module-wide casts (``.bfloat16()`` / ``.half()`` / ``.float()`` / ``.to(dtype)``, Megatron's
        Float16Module) must not touch the quantized weight: the FP8 codes and their scales keep their dtype
        and only follow device moves. ``bias`` takes ``fn`` as usual."""
        pinned = (self.weight_fp8, self.weight_scale)

        def dtype_pinned(tensor: torch.Tensor) -> torch.Tensor:
            if not any(tensor is parameter for parameter in pinned):
                return fn(tensor)
            # what fn does is read off an empty tensor, so the weight is never cast, not even transiently
            target = fn(tensor.new_empty(0))
            if target.dtype != tensor.dtype:
                return tensor.to(target.device)
            return fn(tensor)

        return super()._apply(dtype_pinned, recurse)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, block_size={self.block_size}, layout={self.layout}, frozen=True"
        )


class _AllReduceInputGrad(torch.autograd.Function):
    """Identity forward, TP all-reduce of dX backward: te.Linear ``parallel_mode="column"``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad = grad_output.clone()
        torch.distributed.all_reduce(grad, group=ctx.group)
        return grad, None


class _AllReduceOutput(torch.autograd.Function):
    """TP all-reduce of the output forward, identity backward: te.Linear ``parallel_mode="row"``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:
        out = x.clone()
        torch.distributed.all_reduce(out, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def _attr(module: nn.Module, name: str, default=None):
    return getattr(module, name, default)  # config-access-exempt: te.Linear / Megatron linear attrs vary by version


class FrozenBlockFP8MegatronLinear(FrozenBlockFP8Linear):
    """FrozenBlockFP8Linear under the Megatron / Transformer Engine linear contract: returns
    ``(output, bias)`` and keeps the tensor-parallel collectives of te.Linear's column / row modes."""

    def __init__(self, *args, parallel_mode: str | None = None, tp_group=None, return_bias: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.parallel_mode = parallel_mode
        self.tp_group = tp_group
        self.return_bias = return_bias

    @staticmethod
    def unsupported_reason(module: nn.Module) -> str | None:
        """Why this te.Linear-style module cannot be replaced, or None when it can."""
        if _attr(module, "sequence_parallel", False):
            return "te.Linear owns the sequence-parallel gather / reduce-scatter of this projection"
        if _attr(module, "parallel_mode") not in (None, "column", "row"):
            return f"unknown parallel_mode {_attr(module, 'parallel_mode')!r}"
        if _attr(module, "tp_size", 1) > 1 and _attr(module, "tp_group") is None:
            return "tensor-parallel te.Linear without a tp_group"
        return None

    @classmethod
    def from_megatron_linear(cls, module: nn.Module, block_size: int = DEFAULT_BLOCK_SIZE):
        """Quantize a frozen te.Linear-style projection (TELinear / TEColumnParallelLinear / ...)."""
        bias = module._parameters.get("bias")
        if bias is not None and bias.numel() == 0:  # te.Linear keeps an empty tensor when bias is off
            bias = None
        tp_active = _attr(module, "tp_size", 1) > 1
        return cls.from_weight(
            module.weight,
            bias,
            block_size=block_size,
            parallel_mode=_attr(module, "parallel_mode") if tp_active else None,
            tp_group=_attr(module, "tp_group") if tp_active else None,
            return_bias=bool(_attr(module, "te_return_bias", False)),
        )

    def forward(self, x: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor | None]:
        del kwargs  # te-only arguments such as is_first_microbatch
        if self.parallel_mode == "column":
            x = _AllReduceInputGrad.apply(x, self.tp_group)
        out = FrozenBlockFP8LinearFunction.apply(
            x, self.weight_fp8, self.weight_scale, None, self.block_size, self.layout
        )
        if self.parallel_mode == "row":
            out = _AllReduceOutput.apply(out, self.tp_group)
        if self.bias is None or self.return_bias:
            return out, self.bias
        return out + self.bias, None


# ----------------------------------------------------------------------------------------------------
# Frozen backbone conversion
# ----------------------------------------------------------------------------------------------------

# Matched as substrings of each dotted-path component, lower-cased.
PROTECTED_SUBMODULE_NAMES: set[str] = {
    "conv",  # ShardedShortConv q/k/v_conv1d (FP32)
    "short_conv",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
    "recurrence",  # fla / chunk_kda recurrence core and state
    "chunk_kda",
    "norm",  # RMSNorm / layernorm, incl. q_a_layernorm and routed_expert_norm
    "a_log",
    "dt_bias",
    "prm",  # prm_module and every PRM-V6 submodule
    "peer",
    "pre_attn",
    "embed",  # embedding
    "lm_head",
    "attn_res",  # AttnRes scoring projections
    "res_proj",  # self_attention_res_proj / mlp_res_proj / output_attn_res_proj
    "router",
    # KimiDeltaAttention feeds f_a_proj.weight to F.linear directly, so quantizing it would only add a
    # per-step BF16 dequantize in front of a BF16 GEMM
    "f_a_proj",
    # likewise LinearAttentionLayer hands out_proj.weight to linear_reduce_scatter_chunked and the
    # relayout-overlap op, and sharded_state_dict addresses "out_proj.weight" by name
    "out_proj",
}

# Matched against a whole path component: the LM head and the routed (MXFP4 / W4A8) experts.
PROTECTED_EXACT_NAMES: frozenset[str] = frozenset({"output_layer", "experts", "local_experts"})

# The trainable pre_attn of a PRM-mounted transformer layer.
_MOUNTED_PRE_ATTN_NAME = "self_attention"
_PRM_MODULE_NAME = "prm_module"


def is_protected_module(name: str, module: nn.Module) -> bool:
    """Check if a module must be protected from FP8 quantization. ``name`` may be a dotted path.

    Protected components:
    - ShardedShortConv / convolutions (must stay FP32)
    - fla / chunk_kda recurrence core and recurrence states (must stay BF16 / FP32)
    - RMSNorm / LayerNorm (must stay BF16 / FP32)
    - embeddings / lm_head, AttnRes projections, MoE router and routed experts
    - Trainable 16 pre_attn layers
    - PRM-V6 sparse memory modules
    """
    # Any module with trainable parameters is never converted
    has_trainable_param = any(p.requires_grad for p in module.parameters(recurse=False))
    return has_trainable_param or _is_protected_by_name_or_type(name, module)


def _is_protected_by_name_or_type(name: str, module: nn.Module) -> bool:
    for component in name.lower().split("."):
        if component in PROTECTED_EXACT_NAMES:
            return True
        if any(protected_keyword in component for protected_keyword in PROTECTED_SUBMODULE_NAMES):
            return True

    # Convolutional layers are strictly FP32
    if isinstance(module, nn.modules.conv._ConvNd):
        return True

    # Normalization layers are strictly BF16/FP32
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)) or "norm" in type(module).__name__.lower():
        return True

    return False


def _is_megatron_linear(module: nn.Module) -> bool:
    """te.Linear-style frozen projection: a 2D ``weight`` parameter plus te.Linear's ``parallel_mode``."""
    weight = module._parameters.get("weight")
    return (
        weight is not None
        and weight.dim() == 2
        and "Linear" in type(module).__name__
        and "parallel_mode" in vars(module)
    )


def _transformer_layer_index(parent_name: str, child_name: str, child: nn.Module) -> int | None:
    """Global layer index of a transformer layer: Megatron's 1-based ``layer_number``, else its position in a
    ``layers`` list."""
    layer_number = _attr(child, "layer_number")
    if isinstance(layer_number, int):
        return layer_number - 1
    if parent_name.split(".")[-1] == "layers" and child_name.isdigit():
        return int(child_name)
    return None


def _convert_frozen_linear(module: nn.Module, block_size: int) -> tuple[nn.Module | None, str]:
    """(replacement, reason). The replacement is None when the projection stays in its original dtype."""
    if isinstance(module, nn.Linear):
        builder = FrozenBlockFP8Linear.from_linear
    else:
        reason = FrozenBlockFP8MegatronLinear.unsupported_reason(module)
        if reason is not None:
            return None, reason
        builder = FrozenBlockFP8MegatronLinear.from_megatron_linear
    weight = module.weight
    out_features, in_features = weight.shape
    backend, _, eff_block_size = plan_block_fp8_weight(weight.device, out_features, in_features, block_size)
    if weight.device.type == "cuda" and backend == BACKEND_REFERENCE:
        # no native FP8 kernel for this shape: a real BF16 GEMM beats a Fake-QAT FP8 one
        return None, f"shape {tuple(weight.shape)} has no native FP8 kernel on {weight.device}; stays BF16"
    if in_features % min(eff_block_size, in_features) != 0:
        return None, f"in_features {in_features} is not divisible by block size {eff_block_size}"
    return builder(module, block_size=block_size), backend


def _convert_children(
    parent: nn.Module, parent_name: str, block_size: int, exclude_set: set[int], report: dict[str, dict[str, str]]
) -> None:
    mounted = parent._modules.get(_PRM_MODULE_NAME) is not None
    for child_name, child in list(parent.named_children()):
        path = f"{parent_name}.{child_name}" if parent_name else child_name
        if _transformer_layer_index(parent_name, child_name, child) in exclude_set:
            report["protected"][path] = "excluded layer index"
            continue
        if mounted and child_name == _MOUNTED_PRE_ATTN_NAME:
            report["protected"][path] = "trainable pre_attn of a PRM-mounted layer"
            continue
        if _is_protected_by_name_or_type(path, child):
            if next(child.parameters(), None) is not None:
                report["protected"][path] = "protected by name or type"
            continue
        if isinstance(child, FrozenBlockFP8Linear):
            continue
        if not (isinstance(child, nn.Linear) or _is_megatron_linear(child)):
            _convert_children(child, path, block_size, exclude_set, report)
            continue
        if is_protected_module(path, child):
            report["protected"][path] = "trainable projection"
            continue
        replacement, detail = _convert_frozen_linear(child, block_size)
        if replacement is None:
            report["skipped"][path] = detail
            continue
        setattr(parent, child_name, replacement)
        report["converted"][path] = detail


def quantize_frozen_backbone_to_block_fp8(
    model: nn.Module,
    block_size: int = DEFAULT_BLOCK_SIZE,
    exclude_layer_indices: Sequence[int] | set[int] | None = None,
    report: dict[str, dict[str, str]] | None = None,
) -> nn.Module:
    """Recursively convert frozen linear projections in model to FrozenBlockFP8Linear.

    Call it after the checkpoint is loaded and the trainable set is frozen / unfrozen: a projection is
    converted only when none of its parameters requires grad.

    Target projections (``nn.Linear`` and te.Linear-style Megatron projections):
    - Frozen KDA linear projections (q/k/v/g/b/f_b; f_a_proj and out_proj are consumed through ``.weight``
      and stay in their original dtype)
    - Frozen MLA projections of layers without a PRM mount
    - Shared experts (linear_fc1, linear_fc2)
    - Latent MoE latent up/down projections

    Strictly protects:
    - ShardedShortConv (FP32)
    - fla chunk_kda recurrence core and states (BF16 / FP32)
    - RMSNorm / LayerNorm
    - embeddings / lm_head (output_layer), AttnRes ``*_res_proj``, MoE router, routed experts
    - ``self_attention`` (trainable pre_attn) of every layer carrying a ``prm_module``
    - PRM-V6 modules
    - every layer whose global index is in ``exclude_layer_indices``

    Args:
        report: Optional dict filled with ``converted`` / ``skipped`` / ``protected`` path -> detail maps.
    """
    exclude_set = set(exclude_layer_indices) if exclude_layer_indices else set()
    result: dict[str, dict[str, str]] = {"converted": {}, "skipped": {}, "protected": {}}
    _convert_children(model, "", block_size, exclude_set, result)
    logger.info(
        "Block-FP8 frozen backbone: %d projections converted, %d left in original dtype, %d protected",
        len(result["converted"]),
        len(result["skipped"]),
        len(result["protected"]),
    )
    for path, reason in result["skipped"].items():
        logger.info("Block-FP8 skipped %s: %s", path, reason)
    if report is not None:
        report.update(result)
    return model


# ----------------------------------------------------------------------------------------------------
# Startup self-check
# ----------------------------------------------------------------------------------------------------


def _w4a8_mxfp8_backend_info(device: torch.device, run_self_tests: bool = False) -> dict:
    """Backend report of the frozen routed-expert W4A8 forward / transposed MXFP8 dX kernels.

    ``run_self_tests`` first runs, on a CUDA device, the startup self-tests its first expert GEMMs would run, so
    the report already names the backend those GEMMs will really use."""
    if run_self_tests:
        run_mxfp4_startup_self_tests(device)
    info = dict(get_mxfp4_kernel_backend_info(device))
    info["native"] = not info["fake_qat"]
    failures = "; ".join(
        f"{name} failed its startup self-test ({info['self_test'][name]['reason']})"
        for name in info["self_test_failed"]
    )
    info["detail"] = (
        f"backend {info['backend']} (triton_dot_scaled={info['triton_dot_scaled']}, "
        f"torch_scaled_mm={info['torch_scaled_mm']})" + (f"; {failures}" if failures else "")
    )
    return info


def check_blackwell_accel_status(device: torch.device | str | None = None, require_native: bool = False) -> dict:
    """Startup self-check of the low-precision kernels: Block-FP8 (frozen KDA / MLA / shared experts / latent
    projections) and W4A8 / MXFP8 (frozen routed experts).

    On a CUDA device the W4A8 startup self-tests run here, not at the first expert GEMM: a trainer that calls
    this before loading the model learns about a broken kernel before it spent the load.

    Raises RuntimeError when ``require_native`` (or the process-wide strict mode) is on and any of them does
    not reach a native hardware path on ``device``, or a W4A8 backend failed its self-test there (the strict
    check then refuses every expert GEMM on the device, whatever backend is next in line).
    """
    device = _resolve_device(device)
    block_fp8 = get_block_fp8_backend_info(device)
    w4a8 = _w4a8_mxfp8_backend_info(device, run_self_tests=True)
    components = {"block_fp8": block_fp8, "w4a8_mxfp8": w4a8}
    require = require_native or require_native_blackwell_accel_enabled()
    fake_qat = [name for name, info in components.items() if not info["native"]]
    refused = list(fake_qat)
    if w4a8["self_test_failed"] and "w4a8_mxfp8" not in refused:
        refused.append("w4a8_mxfp8")
    status = {
        "device": block_fp8["device"],
        "device_name": block_fp8["device_name"],
        "capability": block_fp8["capability"],
        "sm": block_fp8["sm"],
        "is_sm100": block_fp8["is_sm100"],
        **components,
        "native": not fake_qat,
        "fake_qat_fallback": fake_qat,
        "require_native": require,
    }
    logger.info(
        "Blackwell accel self-check on %s (%s, %s): block_fp8=%s, w4a8_mxfp8=%s, fake_qat_fallback=%s",
        status["device"],
        status["device_name"],
        status["sm"],
        block_fp8["backend"],
        w4a8["backend"],
        fake_qat or "none",
    )
    if require and refused:
        block_fp8["detail"] = (
            f"deep_gemm[{block_fp8['deep_gemm']['detail']}], scaled_mm[{block_fp8['scaled_mm']['detail']}]"
        )
        details = "; ".join(f"{name}: {components[name]['detail']}" for name in refused)
        what = "would run as Fake QAT" if fake_qat else "failed a startup self-test"
        raise RuntimeError(
            f"require_native_blackwell_accel: {', '.join(refused)} {what} on "
            f"{status['device']} ({status['sm']}): {details}"
        )
    return status
