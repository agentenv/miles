"""Blackwell SM100 frozen MXFP4 expert on-the-fly transpose to MXFP8 kernel.

This module provides:
1. Dynamic MXFP8 (E4M3 + 1x32 UE8M0 block scaling) quantization and dequantization.
2. Fused 32x32 tile MXFP4 -> Transpose -> MXFP8 kernel (Triton GPU kernel when CUDA is
   available, alongside a bit-accurate vectorized PyTorch implementation for CPU/fallback).
3. W4A8 / MXFP8 forward Grouped GEMM and on-the-fly transposed MXFP8 dgrad kernel with
   zero persistent weight memory overhead (+0 bytes resident HBM) and zero wgrad.
4. Per-layer BF16 dX fallback whitelist parser and L27 dX cosine gate helper.

GEMM backends, picked per device by ``get_mxfp4_kernel_backend_info``:

- ``triton_dot_scaled`` (SM100, Triton with ``tl.dot_scaled``): the forward multiplies the E4M3 activations by the
  checkpoint's packed E2M1 codes, the dgrad the E4M3 gradients by the transposed E4M3 weight, each operand with its
  1x32 UE8M0 scales. No full-size BF16 weight is materialized.
- ``torch_scaled_mm`` (SM89+ without ``tl.dot_scaled``): ``torch._scaled_mm`` on E4M3 operands requantized with
  one power-of-two scale per row (per tensor on SM89).
- ``reference`` (CPU): quantize, dequantize, BF16 ``torch.matmul``. This is Fake QAT; on a CUDA device it raises
  when ``set_require_native_blackwell_accel(True)`` (or ``MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL=1``) is on.

The first GEMM a native backend runs on a CUDA device is preceded by a numeric self-test (``_startup_self_test``):
a 37-row forward and dX against the float32 GEMM on the dequantized weight. A backend that fails it is not used on
that device again: the GEMM raises under the strict check and runs the next backend otherwise.
``get_mxfp4_kernel_backend_info`` reports the results.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

from miles.utils.mxfp4 import (
    MXFP4_GROUP_SIZE,
    dequantize_mxfp4_lut,
    mxfp4_row_width_inverse,
    pack_mxfp4_rows,
    quantize_mxfp4,
    split_mxfp4_rows,
)

_triton_import_error: str | None = None
try:
    import triton
    import triton.language as tl
except Exception as error:  # noqa: BLE001 - optional: a Triton that is absent or broken (no compiler, a mismatched
    # torch or CUDA) must not break importing the BF16 expert path; the GEMMs then pick another backend
    triton = None
    tl = None
    _triton_import_error = f"{type(error).__name__}: {error}"

FP8_E4M3_MAX: float = 448.0
MXFP8_AMAX_FLOOR: float = FP8_E4M3_MAX * (2.0**-126)
MXFP8_GROUP_SIZE: int = 32

REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV = "MILES_REQUIRE_NATIVE_BLACKWELL_ACCEL"
BACKEND_TRITON_DOT_SCALED = "triton_dot_scaled"
BACKEND_TORCH_SCALED_MM = "torch_scaled_mm"
BACKEND_REFERENCE = "reference"
# dot_scaled tiles: output rows/columns per program, and contracted elements per step (a multiple of 32)
DOT_SCALED_BLOCK_OUT: int = 64
DOT_SCALED_BLOCK_INNER: int = 128
SCALED_MM_ROW_MULTIPLE: int = 16
# startup self-test: rows not a multiple of 16 (the _scaled_mm padding) nor of the dot_scaled tiles (their masks)
SELF_TEST_ROWS: int = 37
SELF_TEST_IN_FEATURES: int = 64
SELF_TEST_OUT_FEATURES: int = 96
SELF_TEST_MIN_COSINE: float = 0.995

logger = logging.getLogger(__name__)
_require_native_blackwell_accel = False
_reference_logged: set[str] = set()
# (device, backend) -> the result of that backend's startup self-test on that device, for the process lifetime
_self_test_results: dict[tuple[str, str], dict] = {}


def triton_mxfp8_available(device: torch.device | str) -> bool:
    """Return whether Triton and CUDA are ready for MXFP8 kernel execution."""
    if triton is None:
        return False
    dev = torch.device(device)
    return dev.type == "cuda" and torch.cuda.is_available()


def quantize_to_mxfp8(
    tensor: torch.Tensor,
    group_size: int = MXFP8_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to OCP MXFP8 (E4M3 with 1x32 UE8M0 block scaling along the last dim).

    Args:
        tensor: Tensor of shape [..., K] where K is divisible by group_size.
        group_size: Number of elements per microscaling block (default: 32).

    Returns:
        tuple (fp8_data, scale_exp):
            fp8_data: Tensor of shape [..., K] with dtype torch.float8_e4m3fn.
            scale_exp: Tensor of shape [..., K // group_size] with dtype torch.uint8 (biased exponent).
    """
    orig_shape = tensor.shape
    last_dim = orig_shape[-1]
    if last_dim % group_size != 0:
        raise ValueError(f"Last dimension {last_dim} must be divisible by group_size {group_size}")

    flat = tensor.reshape(-1, group_size).float()
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp_min(MXFP8_AMAX_FLOOR)
    ratio = (amax * (1.0 / FP8_E4M3_MAX)).contiguous()
    bits = ratio.view(torch.int32)
    biased_exp_i32 = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    biased_exp = biased_exp_i32.clamp(0, 255).to(torch.uint8)

    scale = torch.exp2(biased_exp.float() - 127.0)
    scaled = (flat / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    fp8_data = scaled.to(torch.float8_e4m3fn).view(orig_shape)
    scale_exp = biased_exp.view(*orig_shape[:-1], last_dim // group_size)
    return fp8_data, scale_exp


def dequantize_from_mxfp8(
    fp8_data: torch.Tensor,
    scale_exp: torch.Tensor,
    group_size: int = MXFP8_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize MXFP8 tensor back to floating-point values.

    Args:
        fp8_data: Tensor of shape [..., K] in torch.float8_e4m3fn.
        scale_exp: Biased scale exponents of shape [..., K // group_size] in uint8.
        group_size: Block size (default: 32).
        dtype: Output floating-point dtype (default: torch.bfloat16).
    """
    orig_shape = fp8_data.shape
    flat_data = fp8_data.reshape(-1, group_size).float()
    flat_exp = scale_exp.reshape(-1, 1).float()
    scale = torch.exp2(flat_exp - 127.0)
    dequant = flat_data * scale
    return dequant.view(orig_shape).to(dtype)


if triton is not None:

    @triton.jit
    def _decode_e2m1_nibble(nibble):
        sign = tl.where((nibble & 8) != 0, -1.0, 1.0)
        mag_code = nibble & 7
        mag_f = mag_code.to(tl.float32)
        mag = tl.where(
            mag_code <= 3,
            0.5 * mag_f,
            tl.where(mag_code <= 6, mag_f - 2.0, 6.0),
        )
        return sign * mag

    @triton.jit
    def _mxfp4_transpose_mxfp8_tile_kernel(
        packed_ptr,
        scale_ptr,
        out_fp8_ptr,
        out_scale_ptr,
        n_elements,
        k_elements,
        stride_packed_n,
        stride_packed_k,
        stride_scale_n,
        stride_scale_k,
        stride_out_fp8_k,
        stride_out_fp8_n,
        stride_out_scale_k,
        stride_out_scale_n,
        AMAX_FLOOR: tl.constexpr,
        TILE_SIZE: tl.constexpr = 32,
    ):
        """Fused 32x32 tile MXFP4 dequantize -> SRAM transpose -> MXFP8 quantize kernel."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)

        offs_n = pid_n * TILE_SIZE + tl.arange(0, TILE_SIZE)
        offs_k = pid_k * TILE_SIZE + tl.arange(0, TILE_SIZE)
        mask_n = offs_n < n_elements
        mask_k = offs_k < k_elements

        # Load 1 E8M0 scale byte per row in the 32x32 tile
        scale_ptrs = scale_ptr + offs_n * stride_scale_n + pid_k * stride_scale_k
        scales_u8 = tl.load(scale_ptrs, mask=mask_n, other=127).to(tl.float32)
        in_scale = tl.exp2(scales_u8 - 127.0)  # [32]

        # Read 16 packed uint8 bytes per row (2 E2M1 nibbles per byte)
        packed_k_offs = pid_k * (TILE_SIZE // 2) + tl.arange(0, TILE_SIZE // 2)
        mask_pk = mask_n[:, None] & (packed_k_offs[None, :] < (k_elements // 2))
        packed_ptrs = packed_ptr + offs_n[:, None] * stride_packed_n + packed_k_offs[None, :] * stride_packed_k
        packed = tl.load(packed_ptrs, mask=mask_pk, other=0).to(tl.int32)  # [32, 16]

        val_lo = _decode_e2m1_nibble(packed & 0x0F)
        val_hi = _decode_e2m1_nibble((packed >> 4) & 0x0F)

        # Interleave even/odd columns -> [32 (N), 32 (K)], scale, and transpose in SRAM -> [32 (K), 32 (N)]
        tile_nk = tl.reshape(tl.join(val_lo, val_hi), (TILE_SIZE, TILE_SIZE)) * in_scale[:, None]
        tile_kn = tl.trans(tile_nk)

        # Dynamic 1x32 MXFP8 quantization along N (axis=1 of transposed [32, 32] tile)
        amax = tl.maximum(tl.max(tl.abs(tile_kn), axis=1), AMAX_FLOOR)
        ratio = amax * (1.0 / 448.0)
        bits = ratio.to(tl.int32, bitcast=True)
        biased_exp = ((bits >> 23) & 0xFF) + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        biased_exp = tl.minimum(tl.maximum(biased_exp, 0), 255)

        out_scale = tl.exp2(biased_exp.to(tl.float32) - 127.0)
        scaled = tl.minimum(tl.maximum(tile_kn / out_scale[:, None], -448.0), 448.0)

        out_fp8_ptrs = out_fp8_ptr + offs_k[:, None] * stride_out_fp8_k + offs_n[None, :] * stride_out_fp8_n
        mask_out = mask_k[:, None] & mask_n[None, :]
        tl.store(out_fp8_ptrs, scaled.to(out_fp8_ptr.dtype.element_ty), mask=mask_out)

        out_scale_ptrs = out_scale_ptr + offs_k * stride_out_scale_k + pid_n * stride_out_scale_n
        tl.store(out_scale_ptrs, biased_exp.to(tl.uint8), mask=mask_k)


def _mxfp4_transpose_mxfp8_triton(
    packed_rows: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused 32x32 Triton GPU kernel for MXFP4 -> Transpose -> MXFP8."""
    assert group_size == 32, f"Triton MXFP4->MXFP8 tile kernel requires group_size=32, got {group_size}"
    assert packed_rows.dim() == 2, f"Expected 2D packed tensor, got {packed_rows.shape}"
    packed_codes, packed_scales = split_mxfp4_rows(packed_rows, group_size)
    n_elements = packed_codes.shape[0]
    k_elements = packed_codes.shape[1] * 2
    assert n_elements % 32 == 0 and k_elements % 32 == 0, (n_elements, k_elements)

    out_fp8 = torch.empty((k_elements, n_elements), dtype=torch.float8_e4m3fn, device=packed_rows.device)
    out_scale = torch.empty((k_elements, n_elements // 32), dtype=torch.uint8, device=packed_rows.device)

    grid = (n_elements // 32, k_elements // 32)
    _mxfp4_transpose_mxfp8_tile_kernel[grid](
        packed_codes,
        packed_scales,
        out_fp8,
        out_scale,
        n_elements,
        k_elements,
        packed_codes.stride(0),
        packed_codes.stride(1),
        packed_scales.stride(0),
        packed_scales.stride(1),
        out_fp8.stride(0),
        out_fp8.stride(1),
        out_scale.stride(0),
        out_scale.stride(1),
        AMAX_FLOOR=MXFP8_AMAX_FLOOR,
        TILE_SIZE=32,
    )
    return out_fp8, out_scale


def _mxfp4_transpose_mxfp8_torch(
    packed_rows: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure PyTorch vectorized implementation of fused 32x32 tile transpose.

    Converts [N, row_width] MXFP4 (scales along K) to [K, N] MXFP8 (scales along N).
    """
    assert packed_rows.dim() == 2, f"Expected 2D packed tensor, got {packed_rows.shape}"
    packed_codes, packed_scales = split_mxfp4_rows(packed_rows, group_size)
    # W shape is [N, K]
    w_bf16 = dequantize_mxfp4_lut(packed_codes, packed_scales, group_size)

    # Transpose to [K, N]
    w_t = w_bf16.t().contiguous()

    # Dynamic 1x32 MXFP8 quantization along N (last dimension of W_T)
    w_t_fp8, w_t_scale = quantize_to_mxfp8(w_t, group_size=group_size)
    return w_t_fp8, w_t_scale


def mxfp4_transpose_to_mxfp8(
    packed_rows: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """On-the-fly transpose MXFP4 expert weight to MXFP8 [K, N].

    Dispatches to the fused 32x32 Triton GPU kernel on SM89+ CUDA GPUs when dimensions
    are multiples of 32, and falls back to the bit-identical vectorized PyTorch path on CPU.
    """
    if (
        group_size == 32
        and triton_mxfp8_available(packed_rows.device)
        and torch.cuda.get_device_capability(packed_rows.device)[0] >= 8
    ):
        n_el = packed_rows.shape[0]
        width = packed_rows.shape[1]
        k_el = width * 2 * group_size // (group_size + 2)
        if n_el % 32 == 0 and k_el % 32 == 0 and (torch.cuda.get_device_capability(packed_rows.device) >= (8, 9)):
            return _mxfp4_transpose_mxfp8_triton(packed_rows, group_size=group_size)
    return _mxfp4_transpose_mxfp8_torch(packed_rows, group_size=group_size)


def set_require_native_blackwell_accel(enabled: bool) -> None:
    """Turn the strict check on or off: a CUDA GEMM that would run the Fake-QAT reference raises instead."""
    global _require_native_blackwell_accel
    _require_native_blackwell_accel = bool(enabled)


def require_native_blackwell_accel_enabled() -> bool:
    """Whether the strict check is on (``set_require_native_blackwell_accel`` or the environment switch)."""
    return _require_native_blackwell_accel or os.environ.get(REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV, "0") == "1"


def _triton_dot_scaled_available() -> bool:
    return triton is not None and hasattr(tl, "dot_scaled")  # config-access-exempt: added in a later Triton release


def _torch_scaled_mm_available() -> bool:
    return hasattr(torch, "_scaled_mm")  # config-access-exempt: private torch entry point, absent in old builds


def _pick_backend(capability: tuple[int, int] | None, failed: frozenset[str] = frozenset()) -> str:
    """The GEMM backend of a device: ``capability`` is its CUDA compute capability, None off CUDA; ``failed`` the
    backends whose startup self-test failed there."""
    if capability is None:
        return BACKEND_REFERENCE
    if capability[0] >= 10 and _triton_dot_scaled_available() and BACKEND_TRITON_DOT_SCALED not in failed:
        return BACKEND_TRITON_DOT_SCALED
    if tuple(capability) >= (8, 9) and _torch_scaled_mm_available() and BACKEND_TORCH_SCALED_MM not in failed:
        return BACKEND_TORCH_SCALED_MM
    return BACKEND_REFERENCE


def _device_self_tests(device: str) -> dict[str, dict]:
    """The startup self-tests run on ``device`` so far, by backend."""
    return {backend: dict(result) for (dev, backend), result in _self_test_results.items() if dev == device}


def reset_backend_self_tests() -> None:
    """Forget every startup self-test result: the next native GEMM on each device runs its self-test again."""
    _self_test_results.clear()


def get_mxfp4_kernel_backend_info(device: torch.device | str | None = None) -> dict:
    """Which kernels the frozen MXFP4 expert GEMMs run on ``device`` (default: CUDA when there is one).

    ``backend`` is ``triton_dot_scaled`` (SM100 and a Triton with ``tl.dot_scaled``: the forward multiplies E4M3
    activations by the packed E2M1 weights, the dgrad E4M3 gradients by the transposed E4M3 weights, both with their
    1x32 UE8M0 scales), ``torch_scaled_mm`` (SM89+ otherwise: FP8 ``torch._scaled_mm`` on requantized operands) or
    ``reference`` (quantize, dequantize, BF16 ``torch.matmul``: Fake QAT, for CPU tests). ``fake_qat`` is True for
    the last one only.

    ``self_test`` holds the startup self-tests the device's native backends have run so far (``ok``, ``reason``,
    ``forward_cosine``, ``dx_cosine``, ``rows``), by backend; one runs before a backend's first GEMM on a CUDA
    device (or in ``run_mxfp4_startup_self_tests``), not here: the report changes once they ran, so read it again
    rather than keep a copy from startup. A backend that failed is skipped: ``backend`` is the next one, ``self_test_failed`` names it.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    on_cuda = dev.type == "cuda" and torch.cuda.is_available()
    capability = tuple(torch.cuda.get_device_capability(dev)) if on_cuda else None
    self_test = _device_self_tests(str(dev))
    failed = frozenset(name for name, result in self_test.items() if not result["ok"])
    backend = _pick_backend(capability, failed)
    return {
        "device": str(dev),
        "device_type": dev.type,
        "capability": capability,
        "is_sm100": capability is not None and capability[0] >= 10,
        "triton_version": getattr(triton, "__version__", None),  # config-access-exempt: optional dependency
        "triton_import_error": _triton_import_error,
        "triton_dot_scaled": _triton_dot_scaled_available(),
        "torch_scaled_mm": _torch_scaled_mm_available(),
        "backend": backend,
        "fake_qat": backend == BACKEND_REFERENCE,
        "require_native": require_native_blackwell_accel_enabled(),
        "self_test": self_test,
        "self_test_failed": sorted(failed),
    }


def _native_candidates(info: dict, tile_shapes_ok: bool) -> list[str]:
    """The native backends one GEMM may run on, best first: ``info["backend"]``, with ``dot_scaled`` dropped when
    the GEMM's dimensions do not fit its 32-element tiles, then ``torch._scaled_mm`` under it."""
    candidates = []
    if info["backend"] == BACKEND_TRITON_DOT_SCALED and tile_shapes_ok:
        candidates.append(BACKEND_TRITON_DOT_SCALED)
    if info["backend"] != BACKEND_REFERENCE and info["torch_scaled_mm"]:
        if BACKEND_TORCH_SCALED_MM not in info.get("self_test_failed", ()):
            candidates.append(BACKEND_TORCH_SCALED_MM)
    return candidates


def _resolve_backend(device: torch.device, tile_shapes_ok: bool, what: str) -> str:
    """The backend for one GEMM; raises under the strict check when a CUDA GEMM would run the reference.

    On a CUDA device a native backend is returned only once its startup self-test passed there. One that fails is
    skipped from then on; under the strict check this and every later GEMM on the device raise instead of moving
    to another backend.
    """
    info = get_mxfp4_kernel_backend_info(device)
    on_cuda = info["device_type"] == "cuda"
    failures = {name: result for name, result in info.get("self_test", {}).items() if not result["ok"]}
    # strict check: a backend that failed here earlier keeps every GEMM raising, it is not quietly replaced
    tripped = on_cuda and info["require_native"] and bool(failures)
    for backend in () if tripped else _native_candidates(info, tile_shapes_ok):
        if not on_cuda:
            return backend
        result = _startup_self_test(info["device"], backend, device)
        if result["ok"]:
            return backend
        failures[backend] = result
        if info["require_native"]:
            break

    if failures:
        reason = "; ".join(f"{name} failed its startup self-test ({r['reason']})" for name, r in failures.items())
    elif info["backend"] == BACKEND_TRITON_DOT_SCALED and not tile_shapes_ok:
        reason = "dimensions are not multiples of the 32-element scale group"
    else:
        reason = "no native low-precision backend"
    if on_cuda and info["require_native"]:
        raise RuntimeError(
            f"{what}: {reason} on {info['device']} (capability {info['capability']}, triton "
            f"{info['triton_version']}, dot_scaled={info['triton_dot_scaled']}, "
            f"_scaled_mm={info['torch_scaled_mm']}); it would run the Fake-QAT BF16 reference and "
            "require_native_blackwell_accel is on"
        )
    if info["device_type"] not in _reference_logged:
        _reference_logged.add(info["device_type"])
        logger.warning(
            "%s on %s runs the Fake-QAT reference (quantize, dequantize, BF16 matmul): %s",
            what,
            info["device"],
            reason,
        )
    return BACKEND_REFERENCE


if triton is not None:

    @triton.jit
    def _mxfp4_w4a8_gemm_kernel(
        a_ptr,
        a_scale_ptr,
        w_ptr,
        w_scale_ptr,
        c_ptr,
        m_elements,
        n_elements,
        k_elements,
        stride_a_m,
        stride_a_k,
        stride_a_scale_m,
        stride_a_scale_k,
        stride_w_n,
        stride_w_k,
        stride_w_scale_n,
        stride_w_scale_k,
        stride_c_m,
        stride_c_n,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """C[M, N] = A[M, K] @ W[N, K]^T: A is E4M3 bytes, W the packed E2M1 codes [N, K/2]; scales along K."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < m_elements
        mask_n = offs_n < n_elements

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kb in range(0, tl.cdiv(k_elements, BLOCK_K)):
            offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K)
            offs_kp = kb * (BLOCK_K // 2) + tl.arange(0, BLOCK_K // 2)
            offs_ks = kb * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
            mask_k = offs_k < k_elements
            mask_kp = offs_kp < (k_elements // 2)
            mask_ks = offs_ks < (k_elements // 32)

            # lhs [BLOCK_M, BLOCK_K] E4M3 with scales [BLOCK_M, BLOCK_K / 32]
            a = tl.load(
                a_ptr + offs_m[:, None] * stride_a_m + offs_k[None, :] * stride_a_k,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0,
            )
            a_scale = tl.load(
                a_scale_ptr + offs_m[:, None] * stride_a_scale_m + offs_ks[None, :] * stride_a_scale_k,
                mask=mask_m[:, None] & mask_ks[None, :],
                other=127,
            )
            # rhs [BLOCK_K / 2, BLOCK_N]: W^T, two E2M1 codes per byte along K (low nibble = even k), read from
            # the row-major [N, K/2] codes; its scales are [BLOCK_N, BLOCK_K / 32], W's own layout
            w = tl.load(
                w_ptr + offs_kp[:, None] * stride_w_k + offs_n[None, :] * stride_w_n,
                mask=mask_kp[:, None] & mask_n[None, :],
                other=0,
            )
            w_scale = tl.load(
                w_scale_ptr + offs_n[:, None] * stride_w_scale_n + offs_ks[None, :] * stride_w_scale_k,
                mask=mask_n[:, None] & mask_ks[None, :],
                other=127,
            )
            acc = tl.dot_scaled(a, a_scale, "e4m3", w, w_scale, "e2m1", acc=acc)

        c_ptrs = c_ptr + offs_m[:, None] * stride_c_m + offs_n[None, :] * stride_c_n
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _mxfp8_dgrad_gemm_kernel(
        g_ptr,
        g_scale_ptr,
        wt_ptr,
        wt_scale_ptr,
        d_ptr,
        m_elements,
        n_elements,
        k_elements,
        stride_g_m,
        stride_g_n,
        stride_g_scale_m,
        stride_g_scale_n,
        stride_wt_k,
        stride_wt_n,
        stride_wt_scale_k,
        stride_wt_scale_n,
        stride_d_m,
        stride_d_k,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """dX[M, K] = dY[M, N] @ W[N, K], W given as its transpose WT[K, N]: both E4M3 bytes, scales along N."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_m = offs_m < m_elements
        mask_k = offs_k < k_elements

        acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
        for nb in range(0, tl.cdiv(n_elements, BLOCK_N)):
            offs_n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_ns = nb * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
            mask_n = offs_n < n_elements
            mask_ns = offs_ns < (n_elements // 32)

            # lhs [BLOCK_M, BLOCK_N] E4M3 with scales [BLOCK_M, BLOCK_N / 32]
            g = tl.load(
                g_ptr + offs_m[:, None] * stride_g_m + offs_n[None, :] * stride_g_n,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0,
            )
            g_scale = tl.load(
                g_scale_ptr + offs_m[:, None] * stride_g_scale_m + offs_ns[None, :] * stride_g_scale_n,
                mask=mask_m[:, None] & mask_ns[None, :],
                other=127,
            )
            # rhs [BLOCK_N, BLOCK_K]: W, read from the row-major WT[K, N]; its scales are [BLOCK_K, BLOCK_N / 32],
            # WT's own layout
            wt = tl.load(
                wt_ptr + offs_n[:, None] * stride_wt_n + offs_k[None, :] * stride_wt_k,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            )
            wt_scale = tl.load(
                wt_scale_ptr + offs_k[:, None] * stride_wt_scale_k + offs_ns[None, :] * stride_wt_scale_n,
                mask=mask_k[:, None] & mask_ns[None, :],
                other=127,
            )
            acc = tl.dot_scaled(g, g_scale, "e4m3", wt, wt_scale, "e4m3", acc=acc)

        d_ptrs = d_ptr + offs_m[:, None] * stride_d_m + offs_k[None, :] * stride_d_k
        tl.store(d_ptrs, acc.to(d_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_k[None, :])


def _mxfp4_w4a8_gemm_triton(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    packed_rows: torch.Tensor,
    group_size: int = MXFP4_GROUP_SIZE,
) -> torch.Tensor:
    """W4A8 forward on ``tl.dot_scaled``: MXFP8 activations [M, K] x packed MXFP4 weight [N, K] -> BF16 [M, N]."""
    assert group_size == 32, f"dot_scaled reads 1x32 UE8M0 scales, got group_size={group_size}"
    codes, scales = split_mxfp4_rows(packed_rows, group_size)
    m_elements, k_elements = x_fp8.shape
    n_elements = codes.shape[0]
    assert codes.shape[1] * 2 == k_elements and k_elements % 32 == 0, (codes.shape, x_fp8.shape)

    x_bytes = x_fp8.view(torch.uint8)  # dot_scaled takes the E4M3 bytes and the format name
    out = torch.empty((m_elements, n_elements), dtype=torch.bfloat16, device=x_fp8.device)
    grid = (triton.cdiv(m_elements, DOT_SCALED_BLOCK_OUT), triton.cdiv(n_elements, DOT_SCALED_BLOCK_OUT))
    _mxfp4_w4a8_gemm_kernel[grid](
        x_bytes,
        x_scale,
        codes,
        scales,
        out,
        m_elements,
        n_elements,
        k_elements,
        x_bytes.stride(0),
        x_bytes.stride(1),
        x_scale.stride(0),
        x_scale.stride(1),
        codes.stride(0),
        codes.stride(1),
        scales.stride(0),
        scales.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=DOT_SCALED_BLOCK_OUT,
        BLOCK_N=DOT_SCALED_BLOCK_OUT,
        BLOCK_K=DOT_SCALED_BLOCK_INNER,
    )
    return out


def _mxfp8_dgrad_gemm_triton(
    dy_fp8: torch.Tensor,
    dy_scale: torch.Tensor,
    w_t_fp8: torch.Tensor,
    w_t_scale: torch.Tensor,
) -> torch.Tensor:
    """dgrad on ``tl.dot_scaled``: MXFP8 dY [M, N] x transposed MXFP8 weight WT [K, N] -> BF16 dX [M, K]."""
    m_elements, n_elements = dy_fp8.shape
    k_elements = w_t_fp8.shape[0]
    assert w_t_fp8.shape[1] == n_elements and n_elements % 32 == 0, (w_t_fp8.shape, dy_fp8.shape)

    dy_bytes = dy_fp8.view(torch.uint8)
    w_t_bytes = w_t_fp8.view(torch.uint8)
    out = torch.empty((m_elements, k_elements), dtype=torch.bfloat16, device=dy_fp8.device)
    grid = (triton.cdiv(m_elements, DOT_SCALED_BLOCK_OUT), triton.cdiv(k_elements, DOT_SCALED_BLOCK_OUT))
    _mxfp8_dgrad_gemm_kernel[grid](
        dy_bytes,
        dy_scale,
        w_t_bytes,
        w_t_scale,
        out,
        m_elements,
        n_elements,
        k_elements,
        dy_bytes.stride(0),
        dy_bytes.stride(1),
        dy_scale.stride(0),
        dy_scale.stride(1),
        w_t_bytes.stride(0),
        w_t_bytes.stride(1),
        w_t_scale.stride(0),
        w_t_scale.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=DOT_SCALED_BLOCK_OUT,
        BLOCK_K=DOT_SCALED_BLOCK_OUT,
        BLOCK_N=DOT_SCALED_BLOCK_INNER,
    )
    return out


def _quantize_fp8_pow2(tensor: torch.Tensor, rowwise: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 with one power-of-two scale per row ([R, 1]) or for the whole tensor (0-dim): ``value = fp8 * scale``.

    A power of two, so requantizing MXFP4 or MXFP8 values only drops what falls below the row's E4M3 range.
    """
    values = tensor.float()
    amax = values.abs().amax(dim=-1, keepdim=True) if rowwise else values.abs().amax()
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(MXFP8_AMAX_FLOOR) * (1.0 / FP8_E4M3_MAX))))
    fp8 = (values / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return fp8, scale


def _scaled_mm(a_fp8: torch.Tensor, b_fp8: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor) -> torch.Tensor:
    """``(a_fp8 * scale_a) @ (b_fp8 * scale_b)`` in BF16 on the FP8 tensor cores (cuBLASLt)."""
    return torch._scaled_mm(a_fp8, b_fp8, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)


def _scaled_mm_gemm_nt(a: torch.Tensor, b_t: torch.Tensor, rowwise: bool) -> torch.Tensor:
    """C[M, O] = A[M, C] @ BT[O, C]^T through ``torch._scaled_mm``; ``a`` and ``b_t`` are float values.

    Both operands are requantized to E4M3 with one scale per row (SM90+) or per tensor (SM89, which has no
    row-wise scaling). cuBLASLt wants the FP8 row count in multiples of 16: A is zero-padded.
    """
    rows = a.shape[0]
    pad = -rows % SCALED_MM_ROW_MULTIPLE
    if pad:
        a = F.pad(a, (0, 0, 0, pad))
    a_fp8, a_scale = _quantize_fp8_pow2(a, rowwise)
    b_fp8, b_scale = _quantize_fp8_pow2(b_t, rowwise)
    # mat2 must be column-major: the transpose view of the row-major BT; its row scales become column scales
    out = _scaled_mm(a_fp8, b_fp8.t(), a_scale, b_scale.t() if rowwise else b_scale)
    return out[:rows] if pad else out


def _scaled_mm_rowwise(device: torch.device) -> bool:
    return tuple(torch.cuda.get_device_capability(device)) >= (9, 0)


def _reference_w4a8_forward(x_2d: torch.Tensor, packed_rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """Fake QAT: MXFP8-quantized activations, dequantized, times the dequantized weight in a BF16 matmul."""
    x_fp8, x_scale = quantize_to_mxfp8(x_2d, group_size=group_size)
    x_sim = dequantize_from_mxfp8(x_fp8, x_scale, group_size=group_size, dtype=x_2d.dtype)
    w_bf16 = dequantize_mxfp4_lut(*split_mxfp4_rows(packed_rows, group_size), group_size)
    return torch.matmul(x_sim, w_bf16.t())


def _reference_mxfp8_dx(dy_2d: torch.Tensor, packed_rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """Fake QAT: MXFP8-quantized dY and transposed MXFP8 weight, both dequantized, in a BF16 matmul."""
    w_t_fp8, w_t_scale = mxfp4_transpose_to_mxfp8(packed_rows, group_size=group_size)
    dy_fp8, dy_scale = quantize_to_mxfp8(dy_2d, group_size=group_size)
    dy_sim = dequantize_from_mxfp8(dy_fp8, dy_scale, group_size=group_size, dtype=dy_2d.dtype)
    w_t_sim = dequantize_from_mxfp8(w_t_fp8, w_t_scale, group_size=group_size, dtype=dy_2d.dtype)
    del w_t_fp8, w_t_scale
    return torch.matmul(dy_sim, w_t_sim.t())


def _packed_shape(packed_rows: torch.Tensor, group_size: int) -> tuple[int, int]:
    """(out_features N, in_features K) of a packed row tensor."""
    assert packed_rows.dim() == 2, f"Expected 2D packed tensor, got {packed_rows.shape}"
    return packed_rows.shape[0], mxfp4_row_width_inverse(packed_rows.shape[1], group_size)


def _w4a8_forward_on(backend: str, x_2d: torch.Tensor, packed_rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """Y[M, N] = X[M, K] @ W[N, K]^T for one expert on ``backend``."""
    if backend == BACKEND_TRITON_DOT_SCALED:
        x_fp8, x_scale = quantize_to_mxfp8(x_2d, group_size=group_size)
        return _mxfp4_w4a8_gemm_triton(x_fp8, x_scale, packed_rows, group_size=group_size)
    if backend == BACKEND_TORCH_SCALED_MM:
        # the FP8 tensor cores take no E2M1 operand: the weight is re-encoded to E4M3 for this GEMM only
        w = dequantize_mxfp4_lut(*split_mxfp4_rows(packed_rows, group_size), group_size)
        return _scaled_mm_gemm_nt(x_2d, w, _scaled_mm_rowwise(x_2d.device))
    return _reference_w4a8_forward(x_2d, packed_rows, group_size)


def _mxfp8_dx_on(backend: str, dy_2d: torch.Tensor, packed_rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """dX[M, K] = dY[M, N] @ W[N, K] for one expert on ``backend``."""
    if backend == BACKEND_REFERENCE:
        return _reference_mxfp8_dx(dy_2d, packed_rows, group_size)
    # transposed MXFP8 weight [K, N], scales along N: lives for this dgrad only (+0 B resident)
    w_t_fp8, w_t_scale = mxfp4_transpose_to_mxfp8(packed_rows, group_size=group_size)
    if backend == BACKEND_TRITON_DOT_SCALED:
        dy_fp8, dy_scale = quantize_to_mxfp8(dy_2d, group_size=group_size)
        return _mxfp8_dgrad_gemm_triton(dy_fp8, dy_scale, w_t_fp8, w_t_scale)
    w_t = dequantize_from_mxfp8(w_t_fp8, w_t_scale, group_size=group_size, dtype=torch.float32)
    del w_t_fp8, w_t_scale
    return _scaled_mm_gemm_nt(dy_2d, w_t, _scaled_mm_rowwise(dy_2d.device))


def _run_backend_self_test(backend: str, device: torch.device) -> dict:
    """One small forward and dX of ``backend`` on ``device`` against the float32 GEMM on the dequantized weight."""
    result = {"ok": False, "reason": None, "forward_cosine": None, "dx_cosine": None, "rows": SELF_TEST_ROWS}
    generator = torch.Generator().manual_seed(20261214)

    def randn(*shape) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).to(torch.bfloat16)

    codes, scales = quantize_mxfp4(randn(SELF_TEST_OUT_FEATURES, SELF_TEST_IN_FEATURES), group_size=MXFP4_GROUP_SIZE)
    weight = dequantize_mxfp4_lut(codes, scales, MXFP4_GROUP_SIZE).float().to(device)
    packed = pack_mxfp4_rows(codes, scales, MXFP4_GROUP_SIZE).to(device)
    x = randn(SELF_TEST_ROWS, SELF_TEST_IN_FEATURES).to(device)
    dy = randn(SELF_TEST_ROWS, SELF_TEST_OUT_FEATURES).to(device)
    try:
        with torch.no_grad():
            y = _w4a8_forward_on(backend, x, packed, MXFP4_GROUP_SIZE)
            dx = _mxfp8_dx_on(backend, dy, packed, MXFP4_GROUP_SIZE)
    except Exception as error:  # noqa: BLE001 - whatever the kernel raises (compile, cuBLASLt) fails the self-test
        result["reason"] = f"{type(error).__name__}: {error}"
        return result

    problems = []
    for name, got, expected in (("forward", y, x.float() @ weight.t()), ("dx", dx, dy.float() @ weight)):
        if tuple(got.shape) != tuple(expected.shape):
            problems.append(f"{name} shape {tuple(got.shape)}, expected {tuple(expected.shape)}")
            continue
        if not bool(torch.isfinite(got.float()).all()):
            problems.append(f"{name} has NaN/Inf")
            continue
        cosine = compute_cosine_similarity(got, expected)
        result[f"{name}_cosine"] = cosine
        if not cosine >= SELF_TEST_MIN_COSINE:
            problems.append(f"{name} cosine {cosine:.6f} < {SELF_TEST_MIN_COSINE}")
    result["ok"] = not problems
    result["reason"] = "; ".join(problems) or None
    return result


def _startup_self_test(device_name: str, backend: str, device: torch.device) -> dict:
    """The result of ``backend``'s startup self-test on ``device_name``, run on ``device`` at the first call."""
    key = (device_name, backend)
    result = _self_test_results.get(key)
    if result is None:
        result = _self_test_results[key] = _run_backend_self_test(backend, device)
        if result["ok"]:
            logger.info(
                "frozen MXFP4 expert backend %s passed its startup self-test on %s (%d rows: forward cosine %.6f, "
                "dX cosine %.6f)",
                backend,
                device_name,
                result["rows"],
                result["forward_cosine"],
                result["dx_cosine"],
            )
        else:
            logger.error(
                "frozen MXFP4 expert backend %s failed its startup self-test on %s and is disabled there: %s",
                backend,
                device_name,
                result["reason"],
            )
    return result


def run_mxfp4_startup_self_tests(device: torch.device | str | None = None) -> dict:
    """Run now the startup self-tests the first frozen-expert GEMMs on ``device`` would run, and return the
    backend info that reports them (``get_mxfp4_kernel_backend_info``).

    A startup check calls this before the model is loaded: a native backend whose self-test fails is then known
    (and, under the strict check, refused) minutes earlier than at the first expert GEMM of the first training
    step. Follows the order of a GEMM whose dimensions fit the 32-element tiles: the device's backend first, then
    ``torch._scaled_mm`` only if that one failed. Off CUDA nothing runs. A self-test already run is not repeated.
    """
    info = get_mxfp4_kernel_backend_info(device)
    if info["device_type"] != "cuda":
        return info
    tensor_device = torch.device(info["device"] if device is None else device)
    for backend in _native_candidates(info, tile_shapes_ok=True):
        if _startup_self_test(info["device"], backend, tensor_device)["ok"] or info["require_native"]:
            break  # the backend the GEMMs will use, or a failure the strict check does not look past
    return get_mxfp4_kernel_backend_info(device)


def _w4a8_forward_2d(x_2d: torch.Tensor, packed_rows: torch.Tensor, group_size: int) -> torch.Tensor:
    """Y[M, N] = X[M, K] @ W[N, K]^T for one expert, on the device's backend."""
    n_features, k_features = _packed_shape(packed_rows, group_size)
    if x_2d.shape[0] == 0:
        return x_2d.new_zeros((0, n_features))
    tiles_ok = group_size == 32 and k_features % 32 == 0
    backend = _resolve_backend(x_2d.device, tiles_ok, "frozen MXFP4 expert W4A8 forward")
    return _w4a8_forward_on(backend, x_2d, packed_rows, group_size).to(x_2d.dtype)


def _mxfp8_dx_2d(
    dy_2d: torch.Tensor,
    packed_rows: torch.Tensor,
    layer_idx: int,
    bf16_dx_layers: set[int] | None,
    group_size: int,
) -> torch.Tensor:
    """dX[M, K] = dY[M, N] @ W[N, K] for one expert, on the device's backend; no wgrad anywhere."""
    n_features, k_features = _packed_shape(packed_rows, group_size)
    if dy_2d.shape[0] == 0:
        return dy_2d.new_zeros((0, k_features))

    # the one sanctioned BF16 dX: this layer is on the whitelist
    if bf16_dx_layers is not None and layer_idx in bf16_dx_layers:
        w_bf16 = dequantize_mxfp4_lut(*split_mxfp4_rows(packed_rows, group_size), group_size)
        return torch.matmul(dy_2d, w_bf16.to(dy_2d.dtype))

    tiles_ok = group_size == 32 and k_features % 32 == 0 and n_features % 32 == 0
    backend = _resolve_backend(dy_2d.device, tiles_ok, "frozen MXFP4 expert MXFP8 dgrad")
    return _mxfp8_dx_on(backend, dy_2d, packed_rows, group_size).to(dy_2d.dtype)


def _grouped_apply(
    tensor: torch.Tensor,
    packed_weights: torch.Tensor | Sequence[torch.Tensor],
    m_splits: Sequence[int] | torch.Tensor | None,
    gemm_2d: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Run ``gemm_2d(rows, weight)`` per expert and assemble the result in the layout of ``tensor``.

    With ``m_splits`` (the Megatron/TE grouped-linear contract) ``tensor`` is ``[sum(m_splits), C]``: expert ``i``
    takes the next ``m_splits[i]`` rows and the outputs are concatenated in the same order. Without it, one weight
    takes every row, and several weights need ``[E, M, C]``, one leading slice per expert.
    """
    weights = list(packed_weights) if isinstance(packed_weights, (list, tuple)) else [packed_weights]
    lead = tensor.shape[:-1]
    rows = tensor.reshape(-1, tensor.shape[-1])

    if m_splits is not None:
        splits = [int(s) for s in (m_splits.tolist() if isinstance(m_splits, torch.Tensor) else m_splits)]
        if len(splits) != len(weights):
            raise ValueError(f"m_splits has {len(splits)} entries for {len(weights)} expert weights")
        if sum(splits) != rows.shape[0]:
            raise ValueError(f"m_splits sums to {sum(splits)} but the input has {rows.shape[0]} rows")
        outputs = [
            gemm_2d(chunk, weight)
            for chunk, weight, size in zip(rows.split(splits), weights, splits, strict=True)
            if size > 0
        ]
        out = torch.cat(outputs) if outputs else gemm_2d(rows, weights[0])
        return out.view(*lead, out.shape[-1])

    if len(weights) == 1:
        out = gemm_2d(rows, weights[0])
        return out.view(*lead, out.shape[-1])
    if tensor.dim() == 3 and tensor.shape[0] == len(weights):
        return torch.stack([gemm_2d(tensor[i], weight) for i, weight in enumerate(weights)], dim=0)
    raise ValueError(
        f"{len(weights)} expert weights need m_splits or an [E, M, C] input, got shape {tuple(tensor.shape)}"
    )


def mxfp8_grouped_gemm_forward(
    x: torch.Tensor,
    packed_weights: torch.Tensor | Sequence[torch.Tensor],
    group_size: int = MXFP4_GROUP_SIZE,
    m_splits: Sequence[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward grouped GEMM ``Y = X @ W^T``: W4A8, MXFP8 activations times the packed MXFP4 weights.

    Args:
        x: Activations ``[sum(m_splits), K]`` with ``m_splits``, else ``[..., K]`` (one weight) or ``[E, M, K]``.
        packed_weights: Packed MXFP4 rows ``[N, row_width]`` of one expert, or one per local expert in index order.
        group_size: Microscaling block size (default: 32).
        m_splits: Rows per expert, in expert order; zeros allowed.

    Returns:
        Y in the dtype of ``x``, ``[..., N]``.
    """
    return _grouped_apply(x, packed_weights, m_splits, lambda rows, w: _w4a8_forward_2d(rows, w, group_size))


def mxfp8_grouped_gemm_backward_dx(
    dy: torch.Tensor,
    packed_weights: torch.Tensor | Sequence[torch.Tensor],
    layer_idx: int = 0,
    bf16_dx_layers: set[int] | None = None,
    group_size: int = MXFP4_GROUP_SIZE,
    m_splits: Sequence[int] | torch.Tensor | None = None,
) -> torch.Tensor:
    """Backward dgrad GEMM ``dX = dY @ W`` on the on-the-fly transposed MXFP8 weight.

    No wgrad GEMM and no wgrad buffer. The transposed weight is built per expert and freed right after its dgrad
    (+0 bytes resident).

    Args:
        dy: Output gradients, laid out like the forward's output.
        packed_weights: Packed MXFP4 rows, as in the forward.
        layer_idx: This layer's index, looked up in ``bf16_dx_layers``.
        bf16_dx_layers: Layers whose dX is a plain BF16 GEMM on the dequantized weight.
        group_size: Microscaling block size (default: 32).
        m_splits: Rows per expert, as in the forward.

    Returns:
        dX in the dtype of ``dy``, ``[..., K]``.
    """
    return _grouped_apply(
        dy, packed_weights, m_splits, lambda rows, w: _mxfp8_dx_2d(rows, w, layer_idx, bf16_dx_layers, group_size)
    )


def parse_bf16_dx_layers(layers_arg: str | Sequence[int] | set[int] | None) -> set[int]:
    """Parse layer indices for the --prm-bf16-dx-layers whitelist."""
    if layers_arg is None:
        return set()
    if isinstance(layers_arg, (set, frozenset)):
        return set(layers_arg)
    if isinstance(layers_arg, (list, tuple)):
        return {int(x) for x in layers_arg}
    if isinstance(layers_arg, str):
        cleaned = layers_arg.strip()
        if not cleaned:
            return set()
        res = set()
        for part in cleaned.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_s, end_s = part.split("-", 1)
                res.update(range(int(start_s.strip()), int(end_s.strip()) + 1))
            else:
                res.add(int(part))
        return res
    raise TypeError(f"Unsupported type for bf16_dx_layers: {type(layers_arg)}")


def check_l27_dx_cosine(cosine: float | torch.Tensor, threshold: float = 0.999) -> bool:
    """Automatic L27 dX cosine gate helper.

    Validates that the cumulative cosine similarity at L27 is >= threshold.
    Raises ValueError on failure to trigger automatic alarm/fallback.
    """
    val = float(cosine.item() if isinstance(cosine, torch.Tensor) else cosine)
    if val < threshold:
        raise ValueError(f"L27 dX cosine similarity gate failed: got {val:.6f}, required >= {threshold:.4f}")
    return True


def compute_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute 1D cosine similarity between two tensors across all elements."""
    cos = F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1), dim=1)
    return float(cos.item())
