"""Frozen MXFP4 routed experts under PRM-V6: grouped ``m_splits`` dispatch, W4A8 forward / MXFP8 dX accuracy,
the BF16 dX whitelist, the native-backend strict check and startup self-test, the pass-through with the mode off,
the ``moe_a2a_overlap`` prefetch (none under PRM-V6) and the model-config guards.

TE and CUDA are absent on CPU CI: the grouped linear is a stand-in with Megatron's ``forward(x, m_splits) ->
(output, bias)`` contract under the production ``_MXFP4FrozenExperts`` mixin, and the GEMMs run the reference
backend. The Triton ``tl.dot_scaled`` kernels need an SM100 GPU and are not exercised here; the
``torch._scaled_mm`` backend runs against a CPU emulation of ``_scaled_mm`` to check its operand layout.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from miles.utils.mxfp4 import MXFP4_GROUP_SIZE, dequantize_mxfp4_lut, pack_mxfp4_rows, quantize_mxfp4
from miles_plugins.kernels import mxfp4_transpose_mxfp8 as kernels
from miles_plugins.kernels.mxfp4_transpose_mxfp8 import (
    compute_cosine_similarity,
    get_mxfp4_kernel_backend_info,
    mxfp8_grouped_gemm_backward_dx,
    mxfp8_grouped_gemm_forward,
    require_native_blackwell_accel_enabled,
    set_require_native_blackwell_accel,
)
from miles_plugins.models.kimi_k3 import mxfp4_experts, mxfp4_redequant
from miles_plugins.models.kimi_k3.mxfp4_experts import PRMMXFP4GroupedLinearFunction, _MXFP4FrozenExperts

NUM_EXPERTS = 12
IN_FEATURES = 64
OUT_FEATURES = 96
M_SPLITS = [3, 0, 5, 1, 0, 7, 2, 4, 0, 6, 1, 3]


@pytest.fixture(autouse=True)
def _clean_switches(monkeypatch):
    monkeypatch.delenv(mxfp4_experts.ENABLE_PRM_V6_ENV, raising=False)
    monkeypatch.delenv(mxfp4_experts.PRM_BF16_DX_LAYERS_ENV, raising=False)
    monkeypatch.delenv(kernels.REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV, raising=False)
    mxfp4_experts.set_prm_v6_expert_mode(False)
    set_require_native_blackwell_accel(False)
    kernels.reset_backend_self_tests()
    yield
    mxfp4_experts.set_prm_v6_expert_mode(False)
    set_require_native_blackwell_accel(False)
    kernels.reset_backend_self_tests()


class _FakeTEGroupedLinear(torch.nn.Module):
    """Megatron ``TEGroupedLinear`` on CPU: BF16 ``weight{i}`` registered in index order, ``forward(x, m_splits)``
    returning ``(output, None)`` from ``_get_weight_tensors()``."""

    def __init__(self, num_gemms: int, in_features: int, out_features: int):
        super().__init__()
        self.num_gemms = num_gemms
        self.parent_calls: list[tuple] = []
        for i in range(num_gemms):
            self.register_parameter(
                f"weight{i}", torch.nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16))
            )

    def register_parameter(self, name, param, **te_kwargs):
        super().register_parameter(name, param)

    def forward(self, x, m_splits):
        self.parent_calls.append((x, m_splits))
        weights = self._get_weight_tensors()
        rows = torch.split(x, list(m_splits))
        return torch.cat([r @ w.t() for r, w in zip(rows, weights, strict=True)]), None


class _Experts(_MXFP4FrozenExperts, _FakeTEGroupedLinear):
    pass


def _packed_weight(seed: int, out_features: int = OUT_FEATURES, in_features: int = IN_FEATURES):
    """(packed rows, exact BF16 dequantization) of one random expert."""
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(out_features, in_features, generator=generator).to(torch.bfloat16)
    codes, scales = quantize_mxfp4(weight, group_size=MXFP4_GROUP_SIZE)
    return pack_mxfp4_rows(codes, scales, MXFP4_GROUP_SIZE), dequantize_mxfp4_lut(codes, scales, MXFP4_GROUP_SIZE)


def _build_experts(num_experts: int = NUM_EXPERTS):
    module = _Experts(num_experts, IN_FEATURES, OUT_FEATURES)
    packed, reference = zip(*[_packed_weight(1000 + i) for i in range(num_experts)], strict=True)
    for i, rows in enumerate(packed):
        param = module._parameters[f"weight{i}"]
        assert param.dtype == torch.uint8 and not param.requires_grad
        param.data.copy_(rows)
    return module, list(packed), list(reference)


def _randn(*shape, seed: int, requires_grad: bool = False) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator).to(torch.bfloat16).requires_grad_(requires_grad)


# ----------------------------------------------------------------------------------------------------------------
# 1) grouped m_splits dispatch over 12 local experts
# ----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("splits_as_tensor", [False, True])
def test_grouped_2d_m_splits_matches_per_expert_reference(splits_as_tensor):
    module, packed, reference = _build_experts()
    module.set_prm_v6_mode(True, layer_idx=40)
    # the parameters sort lexicographically as weight0, weight1, weight10, weight11, weight2, ...
    assert sorted(module._parameters)[2] == "weight10"

    total = sum(M_SPLITS)
    x = _randn(total, IN_FEATURES, seed=1, requires_grad=True)
    dy = _randn(total, OUT_FEATURES, seed=2)
    m_splits = torch.tensor(M_SPLITS) if splits_as_tensor else M_SPLITS

    output, bias = module(x, m_splits)
    assert bias is None
    assert output.shape == (total, OUT_FEATURES) and output.dtype == x.dtype
    assert module.parent_calls == []

    (output * dy).sum().backward()
    assert x.grad.shape == x.shape

    x_rows = torch.split(x.detach(), M_SPLITS)
    out_rows = torch.split(output.detach(), M_SPLITS)
    dy_rows = torch.split(dy, M_SPLITS)
    dx_rows = torch.split(x.grad, M_SPLITS)
    for i, size in enumerate(M_SPLITS):
        if size == 0:
            continue
        # expert i alone, on its own weight{i}
        assert torch.equal(out_rows[i], mxfp8_grouped_gemm_forward(x_rows[i], packed[i])), f"forward, expert {i}"
        assert torch.equal(
            dx_rows[i], mxfp8_grouped_gemm_backward_dx(dy_rows[i], packed[i], layer_idx=40)
        ), f"dX, expert {i}"
        assert compute_cosine_similarity(out_rows[i], x_rows[i] @ reference[i].t()) >= 0.999
        assert compute_cosine_similarity(dx_rows[i], dy_rows[i] @ reference[i]) >= 0.999

    for i in range(NUM_EXPERTS):
        weight = module._parameters[f"weight{i}"]
        assert weight.grad is None and not weight.requires_grad


def test_grouped_all_empty_and_bad_m_splits():
    module, packed, _ = _build_experts(3)
    module.set_prm_v6_mode(True)
    output, _ = module(torch.zeros(0, IN_FEATURES, dtype=torch.bfloat16), [0, 0, 0])
    assert output.shape == (0, OUT_FEATURES)

    x = _randn(6, IN_FEATURES, seed=3)
    with pytest.raises(ValueError, match="m_splits sums to 5"):
        mxfp8_grouped_gemm_forward(x, packed, m_splits=[2, 2, 1])
    with pytest.raises(ValueError, match="2 entries for 3 expert weights"):
        mxfp8_grouped_gemm_forward(x, packed, m_splits=[3, 3])
    # several experts, 2D rows and no m_splits: there is no way to tell whose rows they are
    with pytest.raises(ValueError, match="need m_splits"):
        mxfp8_grouped_gemm_forward(x, packed)


def test_3d_and_single_expert_inputs():
    _, packed, _ = _build_experts(3)

    x3 = _randn(3, 4, IN_FEATURES, seed=4, requires_grad=True)
    y3 = PRMMXFP4GroupedLinearFunction.apply(x3, packed, 0, set(), MXFP4_GROUP_SIZE)
    assert y3.shape == (3, 4, OUT_FEATURES)
    y3.sum().backward()
    for i in range(3):
        assert torch.equal(y3[i].detach(), mxfp8_grouped_gemm_forward(x3[i].detach(), packed[i]))
        ones = torch.ones(4, OUT_FEATURES, dtype=torch.bfloat16)
        assert torch.equal(x3.grad[i], mxfp8_grouped_gemm_backward_dx(ones, packed[i]))

    x2 = _randn(5, IN_FEATURES, seed=5, requires_grad=True)
    y2 = PRMMXFP4GroupedLinearFunction.apply(x2, packed[0])
    assert y2.shape == (5, OUT_FEATURES)
    y2.sum().backward()
    assert x2.grad.shape == x2.shape


# ----------------------------------------------------------------------------------------------------------------
# 2) accuracy against BF16
# ----------------------------------------------------------------------------------------------------------------


def test_w4a8_forward_and_transposed_mxfp8_dx_cosine():
    packed, reference = _packed_weight(7, out_features=128, in_features=128)
    x = _randn(16, 128, seed=8, requires_grad=True)
    dy = _randn(16, 128, seed=9)

    y = PRMMXFP4GroupedLinearFunction.apply(x, packed, 27, set(), MXFP4_GROUP_SIZE)
    (y * dy).sum().backward()

    assert compute_cosine_similarity(y.detach(), x.detach() @ reference.t()) >= 0.999
    assert compute_cosine_similarity(x.grad, dy @ reference) >= 0.999
    assert not hasattr(packed, "grad") or packed.grad is None


@pytest.mark.parametrize("rowwise", [True, False])
def test_scaled_mm_backend_operand_layout(monkeypatch, rowwise):
    """The ``torch._scaled_mm`` backend against a CPU emulation of the call: scales, transposes, row padding."""
    calls = []

    def emulated_scaled_mm(a_fp8, b_fp8, scale_a, scale_b):
        assert a_fp8.dtype == b_fp8.dtype == torch.float8_e4m3fn
        assert a_fp8.shape[0] % kernels.SCALED_MM_ROW_MULTIPLE == 0
        assert a_fp8.is_contiguous() and b_fp8.t().is_contiguous()  # row-major mat1, column-major mat2
        if rowwise:
            assert scale_a.shape == (a_fp8.shape[0], 1) and scale_b.shape == (1, b_fp8.shape[1])
        else:
            assert scale_a.dim() == 0 and scale_b.dim() == 0
        calls.append(a_fp8.shape)
        return ((a_fp8.float() * scale_a) @ (b_fp8.float() * scale_b)).to(torch.bfloat16)

    fake_info = {**get_mxfp4_kernel_backend_info("cpu"), "backend": kernels.BACKEND_TORCH_SCALED_MM}
    monkeypatch.setattr(kernels, "get_mxfp4_kernel_backend_info", lambda device=None: fake_info)
    monkeypatch.setattr(kernels, "_scaled_mm", emulated_scaled_mm)
    monkeypatch.setattr(kernels, "_scaled_mm_rowwise", lambda device: rowwise)

    packed, reference = _packed_weight(11, out_features=96, in_features=64)
    x = _randn(5, 64, seed=12)  # 5 rows: padded to 16
    dy = _randn(5, 96, seed=13)

    y = mxfp8_grouped_gemm_forward(x, packed)
    dx = mxfp8_grouped_gemm_backward_dx(dy, packed)
    assert y.shape == (5, 96) and dx.shape == (5, 64)
    assert calls == [(16, 64), (16, 96)]
    assert compute_cosine_similarity(y, x @ reference.t()) >= 0.999
    assert compute_cosine_similarity(dx, dy @ reference) >= 0.999


# ----------------------------------------------------------------------------------------------------------------
# 3) per-layer BF16 dX whitelist
# ----------------------------------------------------------------------------------------------------------------


def test_bf16_dx_layer_whitelist_from_env(monkeypatch):
    monkeypatch.setenv(mxfp4_experts.PRM_BF16_DX_LAYERS_ENV, "27,30-31")
    module, _, reference = _build_experts(3)
    splits = [4, 0, 6]
    dy = _randn(10, OUT_FEATURES, seed=21)
    dx_bf16 = torch.cat([g @ w for g, w in zip(torch.split(dy, splits), reference, strict=True)])

    def run(layer_idx):
        module.set_prm_v6_mode(True, layer_idx=layer_idx)
        x = _randn(10, IN_FEATURES, seed=20, requires_grad=True)
        output, _ = module(x, splits)
        (output * dy).sum().backward()
        return x.grad

    # whitelisted layers: exactly the BF16 dgrad on the dequantized weights
    assert torch.equal(run(27), dx_bf16)
    assert torch.equal(run(31), dx_bf16)
    # any other layer: the transposed MXFP8 dgrad, close to BF16 but not it
    dx_mxfp8 = run(28)
    assert not torch.equal(dx_mxfp8, dx_bf16)
    assert compute_cosine_similarity(dx_mxfp8, dx_bf16) >= 0.999


# ----------------------------------------------------------------------------------------------------------------
# 4) strict check: no silent Fake QAT on CUDA
# ----------------------------------------------------------------------------------------------------------------


def test_backend_selection(monkeypatch):
    monkeypatch.setattr(kernels, "_triton_dot_scaled_available", lambda: True)
    assert kernels._pick_backend(None) == kernels.BACKEND_REFERENCE
    assert kernels._pick_backend((10, 0)) == kernels.BACKEND_TRITON_DOT_SCALED
    assert kernels._pick_backend((9, 0)) == kernels.BACKEND_TORCH_SCALED_MM  # dot_scaled only on SM100
    assert kernels._pick_backend((8, 9)) == kernels.BACKEND_TORCH_SCALED_MM
    assert kernels._pick_backend((8, 0)) == kernels.BACKEND_REFERENCE

    monkeypatch.setattr(kernels, "_triton_dot_scaled_available", lambda: False)
    assert kernels._pick_backend((10, 0)) == kernels.BACKEND_TORCH_SCALED_MM

    info = get_mxfp4_kernel_backend_info("cpu")
    assert info["backend"] == kernels.BACKEND_REFERENCE and info["fake_qat"] is True
    assert info["capability"] is None and info["require_native"] is False


def test_require_native_raises_on_cuda_without_backend(monkeypatch):
    """A CUDA device with no native low-precision backend (SM75 here): strict mode raises, default mode runs."""
    packed, reference = _packed_weight(31)
    x = _randn(4, IN_FEATURES, seed=32)
    dy = _randn(4, OUT_FEATURES, seed=33)

    real_info = get_mxfp4_kernel_backend_info
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (7, 5))
    monkeypatch.setattr(kernels, "get_mxfp4_kernel_backend_info", lambda device=None: real_info("cuda:0"))

    # default: the reference runs
    assert mxfp8_grouped_gemm_forward(x, packed).shape == (4, OUT_FEATURES)

    set_require_native_blackwell_accel(True)
    assert require_native_blackwell_accel_enabled()
    with pytest.raises(RuntimeError, match="Fake-QAT BF16 reference"):
        mxfp8_grouped_gemm_forward(x, packed)
    with pytest.raises(RuntimeError, match="Fake-QAT BF16 reference"):
        mxfp8_grouped_gemm_backward_dx(dy, packed, layer_idx=3)
    # the whitelist is the sanctioned BF16 dX, strict or not
    dx = mxfp8_grouped_gemm_backward_dx(dy, packed, layer_idx=3, bf16_dx_layers={3})
    assert torch.equal(dx, dy @ reference)

    set_require_native_blackwell_accel(False)
    monkeypatch.setenv(kernels.REQUIRE_NATIVE_BLACKWELL_ACCEL_ENV, "1")
    with pytest.raises(RuntimeError, match="require_native_blackwell_accel"):
        mxfp8_grouped_gemm_forward(x, packed)


def test_require_native_on_cpu_runs_reference():
    packed, _ = _packed_weight(41)
    set_require_native_blackwell_accel(True)
    assert get_mxfp4_kernel_backend_info("cpu")["require_native"] is True
    assert mxfp8_grouped_gemm_forward(_randn(4, IN_FEATURES, seed=42), packed).shape == (4, OUT_FEATURES)


# ----------------------------------------------------------------------------------------------------------------
# 5) mode off: the parent's forward, untouched
# ----------------------------------------------------------------------------------------------------------------


def test_prm_v6_off_passes_through_to_parent():
    module, _, reference = _build_experts()
    assert module.enable_prm_v6 is False and not mxfp4_experts.prm_v6_experts_enabled()

    x = _randn(sum(M_SPLITS), IN_FEATURES, seed=51, requires_grad=True)
    result = module(x, M_SPLITS)

    assert len(module.parent_calls) == 1
    assert module.parent_calls[0][0] is x and module.parent_calls[0][1] is M_SPLITS
    output, bias = result
    assert bias is None
    # the parent's own BF16 GEMMs on the dequantized weights: no activation quantization
    expected = torch.cat([r @ w.t() for r, w in zip(torch.split(x.detach(), M_SPLITS), reference, strict=True)])
    assert torch.equal(output.detach(), expected)

    output.sum().backward()
    ones = torch.ones(sum(M_SPLITS), OUT_FEATURES, dtype=torch.bfloat16)
    expected_dx = torch.cat([g @ w for g, w in zip(torch.split(ones, M_SPLITS), reference, strict=True)])
    assert torch.equal(x.grad, expected_dx)


# ----------------------------------------------------------------------------------------------------------------
# 6) moe_a2a_overlap prefetch: no BF16 expert copy under PRM-V6, the usual one with the mode off
# ----------------------------------------------------------------------------------------------------------------


@pytest.fixture
def dequant_calls(monkeypatch):
    """Every ``dequantize_expert_rows`` call of the frozen-expert mixin: the number of experts it dequantized."""
    calls = []
    real = mxfp4_redequant.dequantize_expert_rows

    def counting(rows, group_size=MXFP4_GROUP_SIZE):
        calls.append(len(rows))
        return real(rows, group_size)

    monkeypatch.setattr(mxfp4_redequant, "dequantize_expert_rows", counting)
    return calls


@pytest.mark.parametrize("switch", ["module", "global", "env"])
def test_prm_v6_prefetch_keeps_no_bf16_copy(monkeypatch, dequant_calls, switch):
    module, _, _ = _build_experts()
    if switch == "module":
        module.set_prm_v6_mode(True, layer_idx=40)
    elif switch == "global":
        mxfp4_experts.set_prm_v6_expert_mode(True)
    else:
        monkeypatch.setenv(mxfp4_experts.ENABLE_PRM_V6_ENV, "1")

    # what moe_a2a_overlap calls during the dispatch all-to-all, once per forward
    for _ in range(3):
        module.prefetch_weights()
        assert module._prefetched is None
        x = _randn(sum(M_SPLITS), IN_FEATURES, seed=61, requires_grad=True)
        output, _ = module(x, M_SPLITS)
        output.sum().backward()
        assert module._prefetched is None
        assert module.take_saved_group() is None

    # not one BF16 dequantization, and the parent's BF16 forward never ran
    assert dequant_calls == []
    assert module.parent_calls == []


def test_prm_v6_prefetch_through_a2a_overlap_entry_point(dequant_calls):
    overlap = pytest.importorskip("miles_plugins.models.kimi_k3.moe_a2a_overlap")
    fc1, _, _ = _build_experts(3)
    fc2, _, _ = _build_experts(3)
    experts = SimpleNamespace(linear_fc1=fc1, linear_fc2=fc2)

    fc1.set_prm_v6_mode(True)
    fc2.set_prm_v6_mode(True)
    overlap.prefetch_frozen_expert_weights(experts, ("linear_fc1", "linear_fc2"))
    assert fc1._prefetched is None and fc2._prefetched is None
    assert dequant_calls == []

    fc1.set_prm_v6_mode(False)
    fc2.set_prm_v6_mode(False)
    overlap.prefetch_frozen_expert_weights(experts, ("linear_fc1", "linear_fc2"))
    assert fc1._prefetched is not None and fc2._prefetched is not None
    assert dequant_calls == [3, 3]


def test_prm_v6_forward_drops_a_prefetch_made_before_the_mode_came_on(dequant_calls):
    module, _, _ = _build_experts(3)
    module.prefetch_weights()
    assert module._prefetched is not None and dequant_calls == [3]

    module.set_prm_v6_mode(True)
    output, _ = module(_randn(6, IN_FEATURES, seed=62), [1, 2, 3])
    assert output.shape == (6, OUT_FEATURES)
    assert module._prefetched is None
    assert dequant_calls == [3]


def test_prm_v6_off_prefetch_is_taken_by_the_next_forward(dequant_calls):
    module, _, reference = _build_experts(3)
    splits = [2, 0, 4]
    x = _randn(6, IN_FEATURES, seed=63)
    expected = torch.cat([r @ w.t() for r, w in zip(torch.split(x, splits), reference, strict=True)])

    module.prefetch_weights()
    weights, rows, versions, mode = module._prefetched
    assert [w.dtype for w in weights] == [torch.bfloat16] * 3
    assert all(torch.equal(w, ref) for w, ref in zip(weights, reference, strict=True))
    assert all(row is module._parameters[f"weight{i}"] for i, row in enumerate(rows))
    assert mode == mxfp4_redequant.dequant_mode() and len(versions) == 3

    output, _ = module(x, splits)
    # the forward took the prefetched weights: no second dequantization, nothing left behind
    assert dequant_calls == [3]
    assert module._prefetched is None
    assert len(module.parent_calls) == 1
    assert torch.equal(output, expected)

    # no prefetch: the fetch dequantizes itself
    module(x, splits)
    assert dequant_calls == [3, 3]


# ----------------------------------------------------------------------------------------------------------------
# 7) startup self-test of the native backends
# ----------------------------------------------------------------------------------------------------------------


def _fake_cuda(monkeypatch, capability: tuple[int, int], dot_scaled: bool = False) -> None:
    """CPU tensors behind a backend info that says ``cuda:0`` of ``capability``: the GEMMs take the CUDA branches."""
    real_info = get_mxfp4_kernel_backend_info
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(kernels, "_triton_dot_scaled_available", lambda: dot_scaled)
    monkeypatch.setattr(kernels, "_torch_scaled_mm_available", lambda: True)
    monkeypatch.setattr(kernels, "get_mxfp4_kernel_backend_info", lambda device=None: real_info("cuda:0"))


def _emulate_scaled_mm(monkeypatch, corrupt=None) -> list[tuple]:
    """``torch._scaled_mm`` on CPU; ``corrupt(out)`` stands for a kernel bug. Returns the mat1 shapes it saw."""
    shapes = []

    def emulated(a_fp8, b_fp8, scale_a, scale_b):
        assert a_fp8.shape[0] % kernels.SCALED_MM_ROW_MULTIPLE == 0
        shapes.append(tuple(a_fp8.shape))
        out = ((a_fp8.float() * scale_a) @ (b_fp8.float() * scale_b)).to(torch.bfloat16)
        return out if corrupt is None else corrupt(out)

    monkeypatch.setattr(kernels, "_scaled_mm", emulated)
    return shapes


def _emulate_dot_scaled(monkeypatch, corrupt_dx=None) -> list[tuple]:
    """The two ``tl.dot_scaled`` launchers on CPU; ``corrupt_dx(out)`` stands for a dgrad kernel bug."""
    shapes = []

    def forward(x_fp8, x_scale, packed_rows, group_size=MXFP4_GROUP_SIZE):
        shapes.append(("forward", *x_fp8.shape))
        x = kernels.dequantize_from_mxfp8(x_fp8, x_scale, dtype=torch.float32)
        weight = dequantize_mxfp4_lut(*kernels.split_mxfp4_rows(packed_rows, group_size), group_size)
        return (x @ weight.float().t()).to(torch.bfloat16)

    def dgrad(dy_fp8, dy_scale, w_t_fp8, w_t_scale):
        shapes.append(("dx", *dy_fp8.shape))
        dy = kernels.dequantize_from_mxfp8(dy_fp8, dy_scale, dtype=torch.float32)
        w_t = kernels.dequantize_from_mxfp8(w_t_fp8, w_t_scale, dtype=torch.float32)
        out = (dy @ w_t.t()).to(torch.bfloat16)
        return out if corrupt_dx is None else corrupt_dx(out)

    monkeypatch.setattr(kernels, "_mxfp4_w4a8_gemm_triton", forward)
    monkeypatch.setattr(kernels, "_mxfp8_dgrad_gemm_triton", dgrad)
    return shapes


def _garbage_past_the_last_full_16_rows(out: torch.Tensor) -> torch.Tensor:
    """A padding bug: rows of the last, partial 16-row block come back wrong. Invisible at 16 or 32 rows."""
    rows = out.shape[0]
    if rows > 32:
        out = out.clone()
        out[32:] = out[32:].flip(-1) * -3.0
    return out


def test_self_test_rows_are_not_a_multiple_of_16():
    assert kernels.SELF_TEST_ROWS == 37
    assert kernels.SELF_TEST_ROWS % kernels.SCALED_MM_ROW_MULTIPLE != 0
    assert kernels.SELF_TEST_ROWS % kernels.DOT_SCALED_BLOCK_OUT != 0


def test_scaled_mm_self_test_passes_once_per_device(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    shapes = _emulate_scaled_mm(monkeypatch)
    packed, reference = _packed_weight(71)
    x = _randn(16, IN_FEATURES, seed=72)
    dy = _randn(16, OUT_FEATURES, seed=73)

    assert get_mxfp4_kernel_backend_info("cuda:0")["self_test"] == {}  # reading the info runs nothing
    y = mxfp8_grouped_gemm_forward(x, packed)
    # the self-test came first: 37 rows padded to 48, forward then dX; then the caller's own 16-row GEMM
    assert shapes == [(48, kernels.SELF_TEST_IN_FEATURES), (48, kernels.SELF_TEST_OUT_FEATURES), (16, IN_FEATURES)]
    dx = mxfp8_grouped_gemm_backward_dx(dy, packed)
    mxfp8_grouped_gemm_forward(x, packed)
    assert len(shapes) == 5  # no second self-test
    assert compute_cosine_similarity(y, x @ reference.t()) >= 0.999
    assert compute_cosine_similarity(dx, dy @ reference) >= 0.999

    info = get_mxfp4_kernel_backend_info("cuda:0")
    result = info["self_test"][kernels.BACKEND_TORCH_SCALED_MM]
    assert info["backend"] == kernels.BACKEND_TORCH_SCALED_MM and info["self_test_failed"] == []
    assert result["ok"] is True and result["reason"] is None and result["rows"] == 37
    assert result["forward_cosine"] >= 0.995 and result["dx_cosine"] >= 0.995


def test_scaled_mm_self_test_catches_a_padding_bug_and_falls_back(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    shapes = _emulate_scaled_mm(monkeypatch, corrupt=_garbage_past_the_last_full_16_rows)
    packed, _ = _packed_weight(74)
    x = _randn(32, IN_FEATURES, seed=75)  # 32 rows: this caller alone would never see the bug
    dy = _randn(32, OUT_FEATURES, seed=76)

    y = mxfp8_grouped_gemm_forward(x, packed)
    dx = mxfp8_grouped_gemm_backward_dx(dy, packed)
    # the backend is off: both GEMMs ran the reference, and the kernel was not called again after the self-test
    assert torch.equal(y, kernels._reference_w4a8_forward(x, packed, MXFP4_GROUP_SIZE))
    assert torch.equal(dx, kernels._reference_mxfp8_dx(dy, packed, MXFP4_GROUP_SIZE))
    assert shapes == [(48, kernels.SELF_TEST_IN_FEATURES), (48, kernels.SELF_TEST_OUT_FEATURES)]

    info = get_mxfp4_kernel_backend_info("cuda:0")
    result = info["self_test"][kernels.BACKEND_TORCH_SCALED_MM]
    assert result["ok"] is False and "cosine" in result["reason"]
    assert info["backend"] == kernels.BACKEND_REFERENCE and info["fake_qat"] is True
    assert info["self_test_failed"] == [kernels.BACKEND_TORCH_SCALED_MM]
    assert info["torch_scaled_mm"] is True  # the entry point exists; it is the self-test that turned it off


@pytest.mark.parametrize(
    "corrupt, reason",
    [
        (_garbage_past_the_last_full_16_rows, "cosine"),
        (lambda out: torch.full_like(out, float("nan")), "NaN/Inf"),
        (lambda out: out[:, :-1], "shape"),
    ],
)
def test_scaled_mm_self_test_failure_raises_under_strict_check(monkeypatch, corrupt, reason):
    _fake_cuda(monkeypatch, (9, 0))
    shapes = _emulate_scaled_mm(monkeypatch, corrupt=corrupt)
    set_require_native_blackwell_accel(True)
    packed, reference = _packed_weight(77)
    x = _randn(16, IN_FEATURES, seed=78)
    dy = _randn(16, OUT_FEATURES, seed=79)

    with pytest.raises(RuntimeError, match=r"torch_scaled_mm failed its startup self-test \(.*" + reason):
        mxfp8_grouped_gemm_forward(x, packed)
    # the failure sticks: every later GEMM raises too, without running the kernel again
    with pytest.raises(RuntimeError, match="torch_scaled_mm failed its startup self-test"):
        mxfp8_grouped_gemm_backward_dx(dy, packed, layer_idx=3)
    with pytest.raises(RuntimeError, match="require_native_blackwell_accel"):
        mxfp8_grouped_gemm_forward(x, packed)
    assert len(shapes) == 2
    # the whitelist is the sanctioned BF16 dX, strict or not
    assert torch.equal(mxfp8_grouped_gemm_backward_dx(dy, packed, layer_idx=3, bf16_dx_layers={3}), dy @ reference)


def test_self_test_kernel_exception_is_a_failure(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))

    def raising(a_fp8, b_fp8, scale_a, scale_b):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(kernels, "_scaled_mm", raising)
    packed, _ = _packed_weight(80)
    x = _randn(4, IN_FEATURES, seed=81)

    assert torch.equal(mxfp8_grouped_gemm_forward(x, packed), kernels._reference_w4a8_forward(x, packed, 32))
    result = get_mxfp4_kernel_backend_info("cuda:0")["self_test"][kernels.BACKEND_TORCH_SCALED_MM]
    assert result["ok"] is False and result["reason"] == "RuntimeError: CUBLAS_STATUS_NOT_SUPPORTED"

    set_require_native_blackwell_accel(True)
    with pytest.raises(RuntimeError, match="CUBLAS_STATUS_NOT_SUPPORTED"):
        mxfp8_grouped_gemm_forward(x, packed)


def test_dot_scaled_self_test_passes(monkeypatch):
    _fake_cuda(monkeypatch, (10, 0), dot_scaled=True)
    shapes = _emulate_dot_scaled(monkeypatch)
    set_require_native_blackwell_accel(True)
    packed, reference = _packed_weight(82)
    x = _randn(5, IN_FEATURES, seed=83)
    dy = _randn(5, OUT_FEATURES, seed=84)

    y = mxfp8_grouped_gemm_forward(x, packed)
    dx = mxfp8_grouped_gemm_backward_dx(dy, packed)
    assert shapes == [
        ("forward", 37, kernels.SELF_TEST_IN_FEATURES),
        ("dx", 37, kernels.SELF_TEST_OUT_FEATURES),
        ("forward", 5, IN_FEATURES),
        ("dx", 5, OUT_FEATURES),
    ]
    assert compute_cosine_similarity(y, x @ reference.t()) >= 0.999
    assert compute_cosine_similarity(dx, dy @ reference) >= 0.999
    info = get_mxfp4_kernel_backend_info("cuda:0")
    assert info["backend"] == kernels.BACKEND_TRITON_DOT_SCALED
    assert info["self_test"][kernels.BACKEND_TRITON_DOT_SCALED]["ok"] is True
    assert kernels.BACKEND_TORCH_SCALED_MM not in info["self_test"]  # never needed, never tested


def test_dot_scaled_self_test_failure_falls_back_to_scaled_mm(monkeypatch):
    """A wrong dgrad kernel (rows past the first 32 zeroed: a mask bug) with a right forward one."""
    _fake_cuda(monkeypatch, (10, 0), dot_scaled=True)

    def zero_tail(out):
        out = out.clone()
        out[32:] = 0
        return out

    dot_shapes = _emulate_dot_scaled(monkeypatch, corrupt_dx=zero_tail)
    mm_shapes = _emulate_scaled_mm(monkeypatch)
    packed, reference = _packed_weight(85)
    x = _randn(5, IN_FEATURES, seed=86)
    dy = _randn(5, OUT_FEATURES, seed=87)

    y = mxfp8_grouped_gemm_forward(x, packed)
    dx = mxfp8_grouped_gemm_backward_dx(dy, packed)
    # dot_scaled ran its self-test only; torch._scaled_mm passed its own and ran both of the caller's GEMMs
    assert dot_shapes == [("forward", 37, kernels.SELF_TEST_IN_FEATURES), ("dx", 37, kernels.SELF_TEST_OUT_FEATURES)]
    assert mm_shapes[:2] == [(48, kernels.SELF_TEST_IN_FEATURES), (48, kernels.SELF_TEST_OUT_FEATURES)]
    assert mm_shapes[2:] == [(16, IN_FEATURES), (16, OUT_FEATURES)]
    assert compute_cosine_similarity(y, x @ reference.t()) >= 0.999
    assert compute_cosine_similarity(dx, dy @ reference) >= 0.999

    info = get_mxfp4_kernel_backend_info("cuda:0")
    failed = info["self_test"][kernels.BACKEND_TRITON_DOT_SCALED]
    assert failed["ok"] is False and failed["reason"].startswith("dx cosine")
    assert failed["forward_cosine"] >= 0.995  # the forward kernel was fine
    assert info["self_test"][kernels.BACKEND_TORCH_SCALED_MM]["ok"] is True
    assert info["backend"] == kernels.BACKEND_TORCH_SCALED_MM and info["fake_qat"] is False
    assert info["self_test_failed"] == [kernels.BACKEND_TRITON_DOT_SCALED]
    assert info["triton_dot_scaled"] is True


def test_dot_scaled_self_test_failure_raises_under_strict_check(monkeypatch):
    _fake_cuda(monkeypatch, (10, 0), dot_scaled=True)
    _emulate_dot_scaled(monkeypatch, corrupt_dx=lambda out: torch.full_like(out, float("inf")))
    mm_shapes = _emulate_scaled_mm(monkeypatch)
    set_require_native_blackwell_accel(True)
    packed, _ = _packed_weight(88)

    with pytest.raises(RuntimeError, match=r"triton_dot_scaled failed its startup self-test \(dx has NaN/Inf\)"):
        mxfp8_grouped_gemm_forward(_randn(5, IN_FEATURES, seed=89), packed)
    with pytest.raises(RuntimeError, match="triton_dot_scaled failed its startup self-test"):
        mxfp8_grouped_gemm_backward_dx(_randn(5, OUT_FEATURES, seed=90), packed)
    # the strict check trips at the failure: no quiet move to the other backend
    assert mm_shapes == []


def test_self_test_does_not_run_off_cuda(monkeypatch):
    shapes = _emulate_scaled_mm(monkeypatch, corrupt=lambda out: torch.full_like(out, float("nan")))
    packed, _ = _packed_weight(91)
    mxfp8_grouped_gemm_forward(_randn(4, IN_FEATURES, seed=92), packed)
    assert shapes == [] and get_mxfp4_kernel_backend_info("cpu")["self_test"] == {}


# ----------------------------------------------------------------------------------------------------------------
# 7b) the startup check runs the self-tests itself, before any expert GEMM (and before the model is loaded)
# ----------------------------------------------------------------------------------------------------------------


def _fake_cuda_for_accel_check(monkeypatch, capability: tuple[int, int], dot_scaled: bool = False) -> None:
    """``_fake_cuda``, also for ``check_blackwell_accel_status``: its W4A8 report reads the same ``cuda:0`` info, and
    the Block-FP8 family (not under test here) reports a native backend."""
    from miles_plugins.kernels import frozen_block_fp8

    block_fp8 = dict(frozen_block_fp8.get_block_fp8_backend_info("cpu"), backend="deep_gemm", native=True)
    _fake_cuda(monkeypatch, capability, dot_scaled=dot_scaled)
    monkeypatch.setattr(frozen_block_fp8, "get_block_fp8_backend_info", lambda device=None: block_fp8)
    monkeypatch.setattr(frozen_block_fp8, "get_mxfp4_kernel_backend_info", kernels.get_mxfp4_kernel_backend_info)


def test_startup_self_tests_run_on_request_and_only_once(monkeypatch):
    _fake_cuda(monkeypatch, (9, 0))
    shapes = _emulate_scaled_mm(monkeypatch)
    self_test = [(48, kernels.SELF_TEST_IN_FEATURES), (48, kernels.SELF_TEST_OUT_FEATURES)]

    info = kernels.run_mxfp4_startup_self_tests("cpu")
    assert shapes == self_test  # no GEMM was needed to trigger it
    assert info["backend"] == kernels.BACKEND_TORCH_SCALED_MM
    assert info["self_test"][kernels.BACKEND_TORCH_SCALED_MM]["ok"] is True
    kernels.run_mxfp4_startup_self_tests("cpu")
    packed, _ = _packed_weight(93)
    mxfp8_grouped_gemm_forward(_randn(16, IN_FEATURES, seed=94), packed)
    assert shapes == [*self_test, (16, IN_FEATURES)]  # neither the second request nor the first GEMM repeats it


def test_startup_self_tests_do_not_run_off_cuda(monkeypatch):
    shapes = _emulate_scaled_mm(monkeypatch, corrupt=lambda out: torch.full_like(out, float("nan")))
    info = kernels.run_mxfp4_startup_self_tests("cpu")
    assert shapes == [] and info["self_test"] == {} and info["backend"] == kernels.BACKEND_REFERENCE


def test_accel_check_runs_the_w4a8_self_test_before_any_gemm(monkeypatch):
    from miles_plugins.kernels.frozen_block_fp8 import check_blackwell_accel_status

    _fake_cuda_for_accel_check(monkeypatch, (9, 0))
    shapes = _emulate_scaled_mm(monkeypatch)
    assert get_mxfp4_kernel_backend_info("cuda:0")["self_test"] == {}

    status = check_blackwell_accel_status("cpu", require_native=True)
    assert shapes == [(48, kernels.SELF_TEST_IN_FEATURES), (48, kernels.SELF_TEST_OUT_FEATURES)]
    assert status["native"] is True and status["fake_qat_fallback"] == []
    assert status["w4a8_mxfp8"]["backend"] == kernels.BACKEND_TORCH_SCALED_MM
    assert status["w4a8_mxfp8"]["self_test"][kernels.BACKEND_TORCH_SCALED_MM]["ok"] is True


def test_accel_check_trips_the_strict_mode_on_a_failed_self_test_before_the_model_is_loaded(monkeypatch):
    """Without the early self-test the status said ``torch_scaled_mm`` (native), the model was loaded, and the
    first expert GEMM of the first step raised."""
    from miles_plugins.kernels.frozen_block_fp8 import check_blackwell_accel_status

    _fake_cuda_for_accel_check(monkeypatch, (9, 0))
    shapes = _emulate_scaled_mm(monkeypatch, corrupt=_garbage_past_the_last_full_16_rows)

    with pytest.raises(RuntimeError, match=r"require_native_blackwell_accel: w4a8_mxfp8 .*torch_scaled_mm failed"):
        check_blackwell_accel_status("cpu", require_native=True)
    assert len(shapes) == 2  # the self-test, and nothing else, ran

    # not strict: the report names the backend the GEMMs really fall back to
    status = check_blackwell_accel_status("cpu")
    assert status["w4a8_mxfp8"]["backend"] == kernels.BACKEND_REFERENCE and status["native"] is False
    assert status["fake_qat_fallback"] == ["w4a8_mxfp8"]
    assert "torch_scaled_mm failed its startup self-test" in status["w4a8_mxfp8"]["detail"]
    assert len(shapes) == 2


def test_accel_check_under_strict_mode_refuses_a_failed_backend_even_with_another_one_left(monkeypatch):
    """SM100: ``dot_scaled`` fails, ``torch._scaled_mm`` would pass. Every expert GEMM raises under the strict
    check (no quiet move to the other backend), so the startup check must raise too."""
    from miles_plugins.kernels.frozen_block_fp8 import check_blackwell_accel_status

    _fake_cuda_for_accel_check(monkeypatch, (10, 0), dot_scaled=True)
    _emulate_dot_scaled(monkeypatch, corrupt_dx=lambda out: torch.full_like(out, float("inf")))
    mm_shapes = _emulate_scaled_mm(monkeypatch)
    set_require_native_blackwell_accel(True)

    with pytest.raises(RuntimeError, match=r"w4a8_mxfp8 failed a startup self-test .*triton_dot_scaled failed"):
        check_blackwell_accel_status("cpu")
    assert mm_shapes == []
    with pytest.raises(RuntimeError, match="triton_dot_scaled failed its startup self-test"):
        mxfp8_grouped_gemm_forward(_randn(5, IN_FEATURES, seed=95), _packed_weight(96)[0])

    # without the strict check the next backend takes over, and the status says which
    set_require_native_blackwell_accel(False)
    status = check_blackwell_accel_status("cpu")
    assert status["w4a8_mxfp8"]["backend"] == kernels.BACKEND_TORCH_SCALED_MM and status["native"] is True
    assert status["w4a8_mxfp8"]["self_test_failed"] == [kernels.BACKEND_TRITON_DOT_SCALED]
    assert mm_shapes == [(48, kernels.SELF_TEST_IN_FEATURES), (48, kernels.SELF_TEST_OUT_FEATURES)]


# ----------------------------------------------------------------------------------------------------------------
# 8) model-config guards: TE op fuser off, PRM-V6 on one pipeline stage
# ----------------------------------------------------------------------------------------------------------------


@pytest.fixture
def kimi_model():
    return pytest.importorskip("miles_plugins.models.kimi_k3.model")  # needs Megatron


def test_frozen_expert_config_guards(kimi_model):
    check = kimi_model.check_frozen_expert_config
    fused = SimpleNamespace(use_transformer_engine_op_fuser=True, pipeline_model_parallel_size=1)
    plain = SimpleNamespace(use_transformer_engine_op_fuser=False, pipeline_model_parallel_size=1)
    two_stages = SimpleNamespace(use_transformer_engine_op_fuser=False, pipeline_model_parallel_size=2)

    with pytest.raises(AssertionError, match="op fuser"):
        check(fused, mxfp4_experts=True, enable_prm_v6=False)
    with pytest.raises(AssertionError, match="op fuser"):
        check(fused, mxfp4_experts=False, enable_prm_v6=True)
    with pytest.raises(AssertionError, match="pipeline_model_parallel_size == 1, got 2"):
        check(two_stages, mxfp4_experts=True, enable_prm_v6=True)

    check(plain, mxfp4_experts=True, enable_prm_v6=True)
    check(SimpleNamespace(), mxfp4_experts=True, enable_prm_v6=True)  # a Megatron without either field
    # neither feature on: BF16 experts may use the op fuser and pipeline stages
    check(fused, mxfp4_experts=False, enable_prm_v6=False)
    check(two_stages, mxfp4_experts=False, enable_prm_v6=False)
    check(two_stages, mxfp4_experts=True, enable_prm_v6=False)  # LoRA / partial experts on MXFP4 keep PP


@pytest.mark.parametrize(
    "mxfp4, enable_prm_v6, config_fields, message",
    [
        (True, False, {"use_transformer_engine_op_fuser": True}, "op fuser"),
        (False, True, {"use_transformer_engine_op_fuser": True}, "op fuser"),
        (True, True, {"pipeline_model_parallel_size": 4}, "pipeline_model_parallel_size == 1, got 4"),
    ],
)
def test_get_kimi_k3_spec_rejects_op_fuser_and_prm_pipeline_stages(
    monkeypatch, kimi_model, mxfp4, enable_prm_v6, config_fields, message
):
    built = []
    monkeypatch.setattr(kimi_model, "configure_kimi_k3", lambda config, kda_layers: None)
    monkeypatch.setattr(kimi_model, "kimi_k3_kda_layers", lambda text_config, num_layers: ())
    monkeypatch.setattr(kimi_model, "frozen_experts_are_mxfp4", lambda args: mxfp4)
    monkeypatch.setattr(kimi_model, "build_kimi_k3_spec", lambda config, **kwargs: built.append(config))
    args = SimpleNamespace(
        context_parallel_size=1, allgather_cp=False, partial_experts_selection=None, enable_prm_v6=enable_prm_v6
    )
    defaults = {"num_layers": 4, "use_transformer_engine_op_fuser": False, "pipeline_model_parallel_size": 1}
    config = SimpleNamespace(**{**defaults, **config_fields})

    with pytest.raises(AssertionError, match=message):
        kimi_model.get_kimi_k3_spec(args, config, None, text_config=object())
    assert built == []  # rejected before any module spec is built
