"""Blackwell SM100 high-performance and emulation kernels for PRM-V6 training."""

from miles_plugins.kernels.frozen_block_fp8 import (
    DEFAULT_BLOCK_SIZE,
    FrozenBlockFP8Linear,
    FrozenBlockFP8LinearFunction,
    dequantize_from_block_fp8,
    is_protected_module,
    quantize_frozen_backbone_to_block_fp8,
    quantize_to_block_fp8,
)
from miles_plugins.kernels.mxfp4_transpose_mxfp8 import (
    check_l27_dx_cosine,
    compute_cosine_similarity,
    dequantize_from_mxfp8,
    mxfp4_transpose_to_mxfp8,
    mxfp8_grouped_gemm_backward_dx,
    mxfp8_grouped_gemm_forward,
    parse_bf16_dx_layers,
    quantize_to_mxfp8,
    triton_mxfp8_available,
)

__all__ = [
    "DEFAULT_BLOCK_SIZE",
    "FrozenBlockFP8Linear",
    "FrozenBlockFP8LinearFunction",
    "check_l27_dx_cosine",
    "compute_cosine_similarity",
    "dequantize_from_block_fp8",
    "dequantize_from_mxfp8",
    "is_protected_module",
    "mxfp4_transpose_to_mxfp8",
    "mxfp8_grouped_gemm_backward_dx",
    "mxfp8_grouped_gemm_forward",
    "parse_bf16_dx_layers",
    "quantize_frozen_backbone_to_block_fp8",
    "quantize_to_block_fp8",
    "quantize_to_mxfp8",
    "triton_mxfp8_available",
]
