"""Load-time one-shot offline Block-FP8 (E4M3) linear layer and backbone quantizer.

This module provides:
1. FrozenBlockFP8Linear: A memory-efficient linear layer with offline 1x128 (or 128x128)
   Block-FP8 E4M3 weight quantization and dynamic 1x128 activation/grad-output scaling.
2. FrozenBlockFP8LinearFunction: Autograd function computing forward and backward dX with
   strictly zero wgrad.
3. quantize_frozen_backbone_to_block_fp8: Opt-in model conversion utility converting frozen
   KDA, MLA, shared experts, and Latent MoE projections to FrozenBlockFP8Linear, while
   strictly locking ShardedShortConv (FP32), fla/chunk_kda recurrence core/states (BF16/FP32),
   RMSNorm, trainable 16 pre_attn layers, and PRM-V6 modules in BF16/FP32.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

FP8_E4M3_MAX: float = 448.0
BLOCK_FP8_AMAX_FLOOR: float = 1e-12
DEFAULT_BLOCK_SIZE: int = 128


def quantize_to_block_fp8(
    tensor: torch.Tensor,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor along the last dimension into blocks of size block_size in FP8 E4M3.

    Args:
        tensor: Tensor of shape [..., K].
        block_size: Block size along the last dimension (default: 128).

    Returns:
        tuple (fp8_data, scale):
            fp8_data: Tensor of shape [..., K] with dtype torch.float8_e4m3fn.
            scale: Tensor of shape [..., K // eff_block_size] with dtype matching tensor or float32.
    """
    orig_shape = tensor.shape
    last_dim = orig_shape[-1]
    eff_block_size = min(block_size, last_dim)
    if last_dim % eff_block_size != 0:
        raise ValueError(f"Last dimension {last_dim} must be divisible by effective block size {eff_block_size}")

    flat = tensor.reshape(-1, eff_block_size).float()
    amax = flat.abs().amax(dim=-1, keepdim=True).clamp_min(BLOCK_FP8_AMAX_FLOOR)
    scale = amax / FP8_E4M3_MAX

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
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])

        # Dynamic activation 1x128 FP8 quantization
        x_fp8, x_scale = quantize_to_block_fp8(x_2d, block_size=block_size)
        x_sim = dequantize_from_block_fp8(x_fp8, x_scale, block_size=block_size, dtype=orig_dtype)
        w_sim = dequantize_from_block_fp8(weight_fp8, weight_scale, block_size=block_size, dtype=orig_dtype)

        out_2d = torch.matmul(x_sim, w_sim.t())
        if bias is not None:
            out_2d = out_2d + bias

        # Save ONLY weights for backward dX; strictly do NOT save activations
        ctx.save_for_backward(weight_fp8, weight_scale)
        ctx.block_size = block_size
        ctx.orig_dtype = orig_dtype
        ctx.orig_in_features = orig_shape[-1]

        return out_2d.view(*orig_shape[:-1], weight_fp8.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_fp8, weight_scale = ctx.saved_tensors
        orig_dtype = ctx.orig_dtype
        block_size = ctx.block_size

        orig_shape = grad_output.shape
        dy_2d = grad_output.reshape(-1, orig_shape[-1])

        # Dynamic grad-output 1x128 FP8 quantization
        dy_fp8, dy_scale = quantize_to_block_fp8(dy_2d, block_size=block_size)
        dy_sim = dequantize_from_block_fp8(dy_fp8, dy_scale, block_size=block_size, dtype=orig_dtype)
        w_sim = dequantize_from_block_fp8(weight_fp8, weight_scale, block_size=block_size, dtype=orig_dtype)

        # dX = dY @ W
        dx_2d = torch.matmul(dy_sim, w_sim)

        # Explicitly release ephemeral simulation tensors
        del dy_fp8, dy_scale, dy_sim, w_sim

        dx = dx_2d.view(*orig_shape[:-1], ctx.orig_in_features)
        # Return dX for input x, and None for weight_fp8, weight_scale, bias, block_size
        return dx, None, None, None, None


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
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size

        eff_block_size = min(block_size, in_features)
        num_blocks = in_features // eff_block_size

        # Register frozen parameters (requires_grad = False)
        self.weight_fp8 = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn, device=device),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, num_blocks, dtype=torch.float32, device=device),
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
    def from_linear(
        cls,
        linear: nn.Linear,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ) -> FrozenBlockFP8Linear:
        """Create a FrozenBlockFP8Linear from an existing nn.Linear via offline one-shot quantization."""
        out_features, in_features = linear.weight.shape
        has_bias = linear.bias is not None

        layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=has_bias,
            block_size=block_size,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
        )

        with torch.no_grad():
            w_fp8, w_scale = quantize_to_block_fp8(linear.weight.data, block_size=block_size)
            layer.weight_fp8.copy_(w_fp8)
            layer.weight_scale.copy_(w_scale)
            if has_bias and layer.bias is not None:
                layer.bias.copy_(linear.bias.data)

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
        """Dequantized weight view for compatibility with inspection or TP operations."""
        return dequantize_from_block_fp8(self.weight_fp8, self.weight_scale, self.block_size, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return FrozenBlockFP8LinearFunction.apply(x, self.weight_fp8, self.weight_scale, self.bias, self.block_size)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, block_size={self.block_size}, frozen=True"
        )


PROTECTED_SUBMODULE_NAMES: set[str] = {
    "conv",
    "short_conv",
    "q_conv1d",
    "k_conv1d",
    "v_conv1d",
    "recurrence",
    "norm",
    "A_log",
    "dt_bias",
    "prm",
    "peer",
    "pre_attn",
}


def is_protected_module(name: str, module: nn.Module) -> bool:
    """Check if a module must be protected from FP8 quantization.

    Protected components:
    - ShardedShortConv / convolutions (must stay FP32)
    - fla / chunk_kda recurrence core and recurrence states (must stay BF16 / FP32)
    - RMSNorm / LayerNorm (must stay BF16 / FP32)
    - Trainable 16 pre_attn layers
    - PRM-V6 sparse memory modules
    """
    # Any module with trainable parameters is never converted
    has_trainable_param = any(p.requires_grad for p in module.parameters(recurse=False))
    if has_trainable_param:
        return True

    lower_name = name.lower()
    for protected_keyword in PROTECTED_SUBMODULE_NAMES:
        if protected_keyword in lower_name:
            return True

    # Convolutional layers are strictly FP32
    if isinstance(module, (nn.Conv1d, nn.Conv2d)):
        return True

    # Normalization layers are strictly BF16/FP32
    if isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
        return True

    return False


def quantize_frozen_backbone_to_block_fp8(
    model: nn.Module,
    block_size: int = DEFAULT_BLOCK_SIZE,
    exclude_layer_indices: Sequence[int] | set[int] | None = None,
) -> nn.Module:
    """Recursively convert frozen linear projections in model to FrozenBlockFP8Linear.

    Target projections:
    - Frozen KDA linear projections (in_proj, out_proj, gate/beta linear projections)
    - Frozen non-PRM MLA projections
    - Shared experts (linear_fc1, linear_fc2)
    - Latent MoE latent up/down projections

    Strictly protects:
    - ShardedShortConv (FP32)
    - fla chunk_kda recurrence core and states (BF16 / FP32)
    - RMSNorm / LayerNorm
    - Trainable pre_attn layers
    - PRM-V6 modules
    """
    exclude_set = set(exclude_layer_indices) if exclude_layer_indices else set()

    for child_name, child_module in list(model.named_children()):
        # Check layer index if present in name, e.g. "layers.27"
        skip_child = False
        for ex_idx in exclude_set:
            if f".{ex_idx}." in f".{child_name}." or child_name == str(ex_idx):
                skip_child = True
                break
        if skip_child:
            continue

        if isinstance(child_module, nn.Linear):
            # Check if this linear projection is eligible and not protected
            if not is_protected_module(child_name, child_module):
                # Replace with FrozenBlockFP8Linear
                frozen_linear = FrozenBlockFP8Linear.from_linear(child_module, block_size=block_size)
                setattr(model, child_name, frozen_linear)
        else:
            # Recurse into submodules
            quantize_frozen_backbone_to_block_fp8(
                child_module, block_size=block_size, exclude_layer_indices=exclude_set
            )

    return model
