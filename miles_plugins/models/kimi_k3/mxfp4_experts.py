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

except Exception:  # noqa: BLE001 - optional here: Megatron or a TE that is absent or fails to load (no CUDA
    # libraries) must not break importing this module; CPU tests run on these stand-ins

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

    Forward: W4A8, dynamically MXFP8-quantized activations times the packed MXFP4 weights.
    Backward: dX on the on-the-fly transposed MXFP8 weights; no wgrad.

    ``apply(inp, packed_weights, layer_idx=0, bf16_dx_layers=None, group_size=32, m_splits=None)``. With
    ``m_splits`` (Megatron's ``tokens_per_expert``) ``inp`` is ``[sum(m_splits), K]`` and expert ``i`` takes the
    next ``m_splits[i]`` rows of it; without, one weight takes every row and several weights need ``[E, M, K]``.
    """

    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        packed_weights: Sequence[torch.Tensor] | torch.Tensor,
        *options,
    ) -> torch.Tensor:
        layer_idx, bf16_dx_layers, group_size, m_splits = PRMMXFP4GroupedLinearFunction._options(options)
        weights_list = list(packed_weights) if isinstance(packed_weights, (list, tuple)) else [packed_weights]

        ctx.layer_idx = layer_idx
        ctx.bf16_dx_layers = bf16_dx_layers or set()
        ctx.group_size = group_size
        ctx.m_splits = m_splits.tolist() if isinstance(m_splits, torch.Tensor) else m_splits
        ctx.num_weights = len(weights_list)
        ctx.num_options = len(options)

        # Save ONLY the packed uint8 weights; activations are NEVER saved (zero wgrad)
        ctx.save_for_backward(*weights_list)

        return mxfp8_grouped_gemm_forward(inp, weights_list, group_size=group_size, m_splits=ctx.m_splits)

    @staticmethod
    def _options(options: tuple) -> tuple:
        assert len(options) <= 4, f"at most layer_idx, bf16_dx_layers, group_size, m_splits; got {len(options)}"
        defaults = (0, None, MXFP4_GROUP_SIZE, None)
        return (*options, *defaults[len(options) :])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        dx = mxfp8_grouped_gemm_backward_dx(
            grad_output,
            list(ctx.saved_tensors[: ctx.num_weights]),
            layer_idx=ctx.layer_idx,
            bf16_dx_layers=ctx.bf16_dx_layers,
            group_size=ctx.group_size,
            m_splits=ctx.m_splits,
        )
        # dX for inp; nothing for packed_weights and the options
        return (dx, None, *([None] * ctx.num_options))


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

    def _prm_v6_active(self) -> bool:
        """Whether this module runs the PRM-V6 W4A8 kernels: its own mode or the process-wide one."""
        return (
            getattr(self, "enable_prm_v6", False) or prm_v6_experts_enabled()
        )  # config-access-exempt: TE's __init__ registers parameters before ours sets the attribute

    def _forward_fetches_bf16_weights(self) -> bool:
        # the W4A8 forward and the MXFP8 dgrad read the packed bytes: a moe_a2a_overlap prefetch would pin one
        # BF16 copy of every local expert per layer that no fetch ever takes
        return not self._prm_v6_active()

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

    def forward(self, inp: torch.Tensor, m_splits=None, *args, **kwargs):
        """Megatron's grouped-linear forward, ``(output, bias)``; on the PRM-V6 kernels when the mode is on.

        Megatron's ``TEGroupedLinear.forward(x, m_splits)`` always returns two values and ``TEGroupedMLP`` unpacks
        them; the frozen experts carry no bias, so the PRM-V6 path returns ``(output, None)``. With the mode off the
        call goes to the parent unchanged.
        """
        if not self._prm_v6_active():
            return super().forward(inp, m_splits, *args, **kwargs)
        # no BF16 expert copy outlives a mode switch: one prefetched before the mode came on is dropped here
        self._prefetched = None
        if getattr(self, "use_bias", False):  # config-access-exempt: TE attribute, absent on the CPU stand-in
            raise NotImplementedError("PRM-V6 frozen MXFP4 experts have no bias path")
        names = [
            name for name, param in self._parameters.items() if _EXPERT_WEIGHT.fullmatch(name) and param is not None
        ]
        # numeric order: weight2 before weight10, the order m_splits addresses the local experts in
        packed_weights = [self._parameters[name] for name in sorted(names, key=lambda name: int(name[6:]))]
        layer_idx = getattr(
            self, "layer_idx", 0
        )  # config-access-exempt: TE grouped linear base class carries optional layer index annotation
        bf16_dx_layers = prm_v6_bf16_dx_layers() | getattr(
            self, "bf16_dx_layers", set()
        )  # config-access-exempt: TE grouped linear base class carries optional BF16 dX fallback set
        output = PRMMXFP4GroupedLinearFunction.apply(
            inp, packed_weights, layer_idx, bf16_dx_layers, MXFP4_GROUP_SIZE, m_splits
        )
        return output, None


class MXFP4ColumnParallelGroupedLinear(_MXFP4FrozenExperts, TEColumnParallelGroupedLinear):
    """Expert fc1 whose frozen weights stay MXFP4."""


class MXFP4RowParallelGroupedLinear(_MXFP4FrozenExperts, TERowParallelGroupedLinear):
    """Expert fc2 whose frozen weights stay MXFP4."""
