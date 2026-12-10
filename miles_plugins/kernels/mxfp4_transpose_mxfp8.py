"""Blackwell SM100 frozen MXFP4 expert on-the-fly transpose to MXFP8 kernel.

This module provides:
1. Dynamic MXFP8 (E4M3 + 1x32 UE8M0 block scaling) quantization and dequantization.
2. Fused 32x32 tile MXFP4 -> Transpose -> MXFP8 kernel (Triton GPU kernel when CUDA is
   available, alongside a bit-accurate vectorized PyTorch implementation for CPU/fallback).
3. W4A8 / MXFP8 forward Grouped GEMM and on-the-fly transposed MXFP8 dgrad kernel with
   zero persistent weight memory overhead (+0 bytes resident HBM) and zero wgrad.
4. Per-layer BF16 dX fallback whitelist parser and L27 dX cosine gate helper.
"""

from __future__ import annotations

import os
from typing import Sequence

import torch
import torch.nn.functional as F

from miles.utils.mxfp4 import (
    MXFP4_GROUP_SIZE,
    dequantize_mxfp4_lut,
    dequantize_mxfp4_rows,
    pack_mxfp4_rows,
    split_mxfp4_rows,
)

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

FP8_E4M3_MAX: float = 448.0
MXFP8_AMAX_FLOOR: float = FP8_E4M3_MAX * (2.0**-126)
MXFP8_GROUP_SIZE: int = 32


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
        raise ValueError(
            f"Last dimension {last_dim} must be divisible by group_size {group_size}"
        )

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
    last_dim = orig_shape[-1]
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
        packed_ptrs = (
            packed_ptr
            + offs_n[:, None] * stride_packed_n
            + packed_k_offs[None, :] * stride_packed_k
        )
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

        out_fp8_ptrs = (
            out_fp8_ptr
            + offs_k[:, None] * stride_out_fp8_k
            + offs_n[None, :] * stride_out_fp8_n
        )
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
        if n_el % 32 == 0 and k_el % 32 == 0 and (
            torch.cuda.get_device_capability(packed_rows.device) >= (8, 9)
        ):
            return _mxfp4_transpose_mxfp8_triton(packed_rows, group_size=group_size)
    return _mxfp4_transpose_mxfp8_torch(packed_rows, group_size=group_size)


def mxfp8_grouped_gemm_forward(
    x: torch.Tensor,
    packed_weights: torch.Tensor | Sequence[torch.Tensor],
    group_size: int = MXFP4_GROUP_SIZE,
) -> torch.Tensor:
    """Forward Grouped GEMM: Y = X @ W^T with dynamic MXFP8 activation scaling.

    Args:
        x: Activation tensor of shape [..., K] in BF16.
        packed_weights: Packed MXFP4 expert weights. If list of tensors, evaluates each.
        group_size: Microscaling block size (default: 32).

    Returns:
        Y in BF16.
    """
    if isinstance(packed_weights, (list, tuple)):
        # Multi-expert grouped path
        outputs = []
        for i, pw in enumerate(packed_weights):
            out_i = mxfp8_grouped_gemm_forward(x[i] if x.dim() == 3 else x, pw, group_size)
            outputs.append(out_i)
        return torch.stack(outputs, dim=0) if x.dim() == 3 else outputs[0]

    # Single weight matrix: W is [N, K], X is [..., K]
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])

    # Dynamic activation MXFP8 quantization along K
    x_fp8, x_scale = quantize_to_mxfp8(x_2d, group_size=group_size)
    x_sim = dequantize_from_mxfp8(x_fp8, x_scale, group_size=group_size, dtype=x.dtype)

    # Dequantize weight to BF16/FP32
    codes, scales = split_mxfp4_rows(packed_weights, group_size)
    w_bf16 = dequantize_mxfp4_lut(codes, scales, group_size)

    y_2d = torch.matmul(x_sim, w_bf16.t())
    return y_2d.view(*orig_shape[:-1], packed_weights.shape[0])


def mxfp8_grouped_gemm_backward_dx(
    dy: torch.Tensor,
    packed_weights: torch.Tensor | Sequence[torch.Tensor],
    layer_idx: int = 0,
    bf16_dx_layers: set[int] | None = None,
    group_size: int = MXFP4_GROUP_SIZE,
) -> torch.Tensor:
    """Backward dgrad GEMM: dX = dY @ W with on-the-fly transposed MXFP8 weight.

    Strictly zero wgrad GEMM or allocation. Ephemeral transposed weight buffer is
    immediately freed after dgrad (+0 bytes persistent HBM overhead).

    Args:
        dy: Gradient output of shape [..., N] in BF16.
        packed_weights: Packed MXFP4 expert weights of shape [N, row_width].
        layer_idx: Layer index for whitelist check.
        bf16_dx_layers: Optional set of layer indices that fall back to full BF16 dX.
        group_size: Microscaling block size (default: 32).

    Returns:
        dX in BF16.
    """
    if isinstance(packed_weights, (list, tuple)):
        outputs = []
        for i, pw in enumerate(packed_weights):
            dx_i = mxfp8_grouped_gemm_backward_dx(
                dy[i] if dy.dim() == 3 else dy, pw, layer_idx, bf16_dx_layers, group_size
            )
            outputs.append(dx_i)
        return torch.stack(outputs, dim=0) if dy.dim() == 3 else outputs[0]

    orig_shape = dy.shape
    dy_2d = dy.reshape(-1, orig_shape[-1])

    # Check if this layer is whitelisted for pure BF16 dX fallback
    if bf16_dx_layers is not None and layer_idx in bf16_dx_layers:
        codes, scales = split_mxfp4_rows(packed_weights, group_size)
        w_bf16 = dequantize_mxfp4_lut(codes, scales, group_size)
        dx_2d = torch.matmul(dy_2d, w_bf16)
        return dx_2d.view(*orig_shape[:-1], w_bf16.shape[1])

    # Ephemeral transposed MXFP8 weight [K, N]
    w_t_fp8, w_t_scale = mxfp4_transpose_to_mxfp8(packed_weights, group_size=group_size)

    # Dynamic activation gradient MXFP8 quantization along N
    dy_fp8, dy_scale = quantize_to_mxfp8(dy_2d, group_size=group_size)
    dy_sim = dequantize_from_mxfp8(dy_fp8, dy_scale, group_size=group_size, dtype=dy.dtype)

    w_t_sim = dequantize_from_mxfp8(w_t_fp8, w_t_scale, group_size=group_size, dtype=dy.dtype)

    # dX = dY @ W = dY @ (W_T)^T
    dx_2d = torch.matmul(dy_sim, w_t_sim.t())
    out_dim = w_t_fp8.shape[0]

    # Explicitly delete ephemeral buffers to enforce +0 persistent HBM overhead
    del w_t_fp8, w_t_scale, dy_fp8, dy_scale, dy_sim, w_t_sim

    return dx_2d.view(*orig_shape[:-1], out_dim)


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
        raise ValueError(
            f"L27 dX cosine similarity gate failed: got {val:.6f}, required >= {threshold:.4f}"
        )
    return True


def compute_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Compute 1D cosine similarity between two tensors across all elements."""
    cos = F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1), dim=1)
    return float(cos.item())
