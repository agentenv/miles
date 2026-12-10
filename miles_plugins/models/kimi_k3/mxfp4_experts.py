"""Frozen routed experts kept as the checkpoint's MXFP4 bytes and dequantized for each GEMM.

TE's GroupedLinear registers one BF16 parameter per local expert and reads them back through
`_get_weight_tensors()` in forward and backward. These subclasses register each `weight{i}` as one uint8
tensor instead: the HF `weight_packed` bytes (two E2M1 codes per byte) followed by the `weight_scale` bytes
(one E8M0 exponent per 32 elements) along the last dim, 0.53125 B per parameter. `_get_weight_tensors()`
dequantizes them, exactly, into BF16 weights that live only until the layer's backward under full recompute,
so the resident experts cost a quarter of BF16 while the GEMMs stay BF16. The experts never train: there is
no wgrad, and nothing on the trainer ever quantizes. ``MILES_K31_MXFP4_REDEQUANT_BACKWARD=1``
(``mxfp4_redequant``) keeps the packed bytes instead of the BF16 copies for the backward, so a layer that is not
recomputed does not hold its dequantized experts until its backward either.

Under `--enable-prm-v6`:
Frozen routed experts run forward via dynamic MXFP8 activation scaling + MXFP4/MXFP8 GEMM, and backward
dgrad via on-the-fly fused 32x32 tile transposed MXFP8 weight, freeing ephemeral buffers immediately (+0 bytes
persistent HBM overhead) with strictly zero wgrad.
"""

from __future__ import annotations

import contextlib
import os
import re
from collections.abc import Sequence

import torch

try:
    from megatron.core.extensions.transformer_engine import TEColumnParallelGroupedLinear, TERowParallelGroupedLinear

    if TEColumnParallelGroupedLinear is None:

        class TEColumnParallelGroupedLinear(torch.nn.Module):
            pass

    if TERowParallelGroupedLinear is None:

        class TERowParallelGroupedLinear(torch.nn.Module):
            pass

except ImportError:

    class TEColumnParallelGroupedLinear(torch.nn.Module):
        pass

    class TERowParallelGroupedLinear(torch.nn.Module):
        pass


from miles.backends.megatron_utils.megatron_config import has_hf_checkpoint
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, mxfp4_row_width
from miles_plugins.kernels.mxfp4_transpose_mxfp8 import (
    mxfp8_grouped_gemm_backward_dx,
    mxfp8_grouped_gemm_forward,
    parse_bf16_dx_layers,
)
from miles_plugins.models.kimi_k3.mxfp4_redequant import RedequantFrozenExperts

MXFP4_PACKED_FORMAT = "mxfp4-pack-quantized"
_EXPERT_WEIGHT = re.compile(r"weight\d+")

ENABLE_PRM_V6_ENV = "MILES_ENABLE_PRM_V6"
PRM_BF16_DX_LAYERS_ENV = "MILES_PRM_BF16_DX_LAYERS"
_prm_v6_global_enabled = False
_prm_v6_bf16_dx_layers: set[int] = set()


def prm_v6_experts_enabled() -> bool:
    """Return whether PRM-V6 W4A8/MXFP8 frozen expert mode is active."""
    return _prm_v6_global_enabled or os.environ.get(ENABLE_PRM_V6_ENV, "0") == "1"


def prm_v6_bf16_dx_layers() -> set[int]:
    """Return the set of layer indices configured for pure BF16 dX fallback."""
    if _prm_v6_bf16_dx_layers:
        return _prm_v6_bf16_dx_layers
    env_val = os.environ.get(PRM_BF16_DX_LAYERS_ENV, "")
    return parse_bf16_dx_layers(env_val)


def set_prm_v6_expert_mode(
    enabled: bool = True,
    bf16_dx_layers: set[int] | Sequence[int] | str | None = None,
) -> None:
    """Configure global PRM-V6 expert execution mode."""
    global _prm_v6_global_enabled, _prm_v6_bf16_dx_layers
    _prm_v6_global_enabled = enabled
    _prm_v6_bf16_dx_layers = parse_bf16_dx_layers(bf16_dx_layers)


class PRMMXFP4GroupedLinearFunction(torch.autograd.Function):
    """Autograd Function for PRM-V6 frozen MXFP4 routed experts.

    Forward: Dynamic MXFP8 activation scaling + MXFP4/MXFP8 GEMM.
    Backward: On-the-fly transposed MXFP8 dX with strictly zero wgrad.
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        packed_weights: Sequence[torch.Tensor] | torch.Tensor,
        layer_idx: int = 0,
        bf16_dx_layers: set[int] | None = None,
        group_size: int = MXFP4_GROUP_SIZE,
    ) -> torch.Tensor:
        if isinstance(packed_weights, (list, tuple)):
            weights_list = list(packed_weights)
        else:
            weights_list = [packed_weights]

        ctx.layer_idx = layer_idx
        ctx.bf16_dx_layers = bf16_dx_layers or set()
        ctx.group_size = group_size
        ctx.num_weights = len(weights_list)

        # Save ONLY the packed uint8 weights; activations are NEVER saved (zero wgrad)
        ctx.save_for_backward(*weights_list)

        if len(weights_list) == 1:
            out = mxfp8_grouped_gemm_forward(inp, weights_list[0], group_size=group_size)
        else:
            out = mxfp8_grouped_gemm_forward(inp, weights_list, group_size=group_size)

        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved_weights = list(ctx.saved_tensors[: ctx.num_weights])
        weights_arg = saved_weights[0] if len(saved_weights) == 1 else saved_weights

        # Backward dX with on-the-fly transposed MXFP8 weight
        dx = mxfp8_grouped_gemm_backward_dx(
            grad_output,
            weights_arg,
            layer_idx=ctx.layer_idx,
            bf16_dx_layers=ctx.bf16_dx_layers,
            group_size=ctx.group_size,
        )

        # Return dX for inp, and None for packed_weights, layer_idx, bf16_dx_layers, group_size
        return dx, None, None, None, None


def hf_checkpoint_has_mxfp4_experts(path: str | None) -> bool:
    """Whether ``path`` is an HF checkpoint whose experts are compressed-tensors MXFP4 (`weight_packed`)."""
    if not has_hf_checkpoint(path):
        return False
    hf_config = load_hf_config(path)
    quantization = (
        getattr(  # config-access-exempt: HF configs may wrap text_config; unquantized ones lack quantization_config
            getattr(hf_config, "text_config", hf_config), "quantization_config", None
        )
    )
    if not quantization or quantization.get("format") != MXFP4_PACKED_FORMAT:
        return False
    group_size = quantization["config_groups"]["group_0"]["weights"]["group_size"]
    assert group_size == MXFP4_GROUP_SIZE, f"{path}: MXFP4 group size {group_size}, expected {MXFP4_GROUP_SIZE}"
    return True


def _keep_loaded_bytes(_tensor: torch.Tensor) -> None:
    """TE's init hook for the packed bytes: the checkpoint load fills them."""


class _MXFP4FrozenExperts(RedequantFrozenExperts):
    """Swap each BF16 expert weight for its packed bytes at registration; dequantize on every weight fetch
    (``RedequantFrozenExperts._get_weight_tensors``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.enable_prm_v6: bool = False
        self.layer_idx: int = 0
        self.bf16_dx_layers: set[int] = set()

    def set_prm_v6_mode(
        self,
        enabled: bool = True,
        layer_idx: int = 0,
        bf16_dx_layers: set[int] | Sequence[int] | str | None = None,
    ) -> None:
        """Opt into PRM-V6 W4A8/MXFP8 execution on this module instance."""
        self.enable_prm_v6 = enabled
        self.layer_idx = layer_idx
        self.bf16_dx_layers = parse_bf16_dx_layers(bf16_dx_layers)

    def register_parameter(self, name, param, **kwargs):
        if param is not None and _EXPERT_WEIGHT.fullmatch(name) and param.dtype != torch.uint8:
            out_features, in_features = param.shape
            param = torch.nn.Parameter(
                torch.empty(
                    out_features,
                    mxfp4_row_width(in_features, MXFP4_GROUP_SIZE),
                    dtype=torch.uint8,
                    device=param.device,
                ),
                requires_grad=False,
            )
            kwargs = {**kwargs, "init_fn": _keep_loaded_bytes, "get_rng_state_tracker": None, "fp8_meta_index": None}
        super().register_parameter(name, param, **kwargs)

    @contextlib.contextmanager
    def _packed_weights_hidden(self):
        """TE treats every parameter as a compute tensor of the activation dtype; the packed bytes are not one."""
        packed = [
            (name, self._parameters.pop(name)) for name in list(self._parameters) if _EXPERT_WEIGHT.fullmatch(name)
        ]
        try:
            yield
        finally:
            for name, param in packed:
                self._parameters[name] = param

    def reset_parameters(self, defer_init=False):
        # initializes each parameter and re-wraps it in a fresh nn.Parameter, which requires grad
        with self._packed_weights_hidden():
            super().reset_parameters(defer_init=defer_init)

    def set_activation_dtype(self, inp: torch.Tensor) -> None:
        # checks every parameter's dtype against the input's
        with self._packed_weights_hidden():
            super().set_activation_dtype(inp)

    def forward(self, inp: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """Route to PRMMXFP4GroupedLinearFunction when PRM-V6 mode is enabled."""
        if (
            getattr(self, "enable_prm_v6", False) or prm_v6_experts_enabled()
        ):  # config-access-exempt: TE grouped linear base class skips PRM-V6 attributes unless configured
            packed_weights = [
                self._parameters[name]
                for name in sorted(self._parameters.keys())
                if _EXPERT_WEIGHT.fullmatch(name) and self._parameters[name] is not None
            ]
            layer_idx = getattr(
                self, "layer_idx", 0
            )  # config-access-exempt: TE grouped linear base class carries optional layer index annotation
            bf16_dx_layers = getattr(
                self, "bf16_dx_layers", prm_v6_bf16_dx_layers()
            )  # config-access-exempt: TE grouped linear base class carries optional BF16 dX fallback set
            return PRMMXFP4GroupedLinearFunction.apply(
                inp, packed_weights, layer_idx, bf16_dx_layers, MXFP4_GROUP_SIZE
            )
        return super().forward(inp, *args, **kwargs)


class MXFP4ColumnParallelGroupedLinear(_MXFP4FrozenExperts, TEColumnParallelGroupedLinear):
    """Expert fc1 whose frozen weights stay MXFP4."""


class MXFP4RowParallelGroupedLinear(_MXFP4FrozenExperts, TERowParallelGroupedLinear):
    """Expert fc2 whose frozen weights stay MXFP4."""
