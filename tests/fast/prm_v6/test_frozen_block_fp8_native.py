"""Native-path unit tests for the frozen-backbone Block-FP8 kernels (OpenSpec task 1.3, Block-FP8 half).

Covers:
- FrozenBlockFP8Linear forward / backward dX accuracy (cosine >= 0.999) and strictly zero wgrad, for both
  weight layouts.
- The operand conventions of the two native FP8 GEMM backends, exercised on CPU: ``torch._scaled_mm``
  (rowwise and per-tensor) directly, DeepGEMM through a stand-in that computes what ``fp8_gemm_nt`` documents.
- Backend selection and the ``require_native_blackwell_accel`` circuit breaker.
- ``quantize_frozen_backbone_to_block_fp8`` on a module tree that uses the real Megatron
  ``KimiK3TransformerLayer`` names, including te.Linear-style projections and their TP collectives.
- ``check_blackwell_accel_status`` report and strict-mode failure.
- Task 1.4 review fixes: dtype pinning under module-wide casts, ``out_proj`` protection, row padding to the
  cuBLASLt alignment, the explicit DeepGEMM recipe, lazy ``deep_gemm`` import, and no construction-time
  conversion in ``linear_attn``.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import types

import pytest
import torch
import torch.nn as nn

from miles_plugins.kernels import frozen_block_fp8 as fb
from miles_plugins.kernels import mxfp4_transpose_mxfp8
from miles_plugins.kernels.frozen_block_fp8 import (
    BACKEND_DEEP_GEMM,
    BACKEND_REFERENCE,
    BACKEND_SCALED_MM,
    LAYOUT_BLOCK128_UE8M0,
    LAYOUT_ROW,
    FrozenBlockFP8Linear,
    FrozenBlockFP8MegatronLinear,
    check_blackwell_accel_status,
    get_block_fp8_backend_info,
    quantize_frozen_backbone_to_block_fp8,
    quantize_to_block_fp8,
    quantize_weight_to_block128_ue8m0,
    select_block_fp8_backend,
)

COSINE_GATE = 0.999
FAKE_CUDA = torch.device("cuda:0")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@pytest.fixture
def strict_mode():
    """Turn the process-wide strict switch on for one test."""
    mxfp4_transpose_mxfp8.set_require_native_blackwell_accel(True)
    yield
    mxfp4_transpose_mxfp8.set_require_native_blackwell_accel(False)


def _block128_layer(linear: nn.Linear) -> FrozenBlockFP8Linear:
    """The layer DeepGEMM devices get: 128x128 power-of-two block scales."""
    layer = FrozenBlockFP8Linear(
        linear.in_features, linear.out_features, dtype=linear.weight.dtype, layout=LAYOUT_BLOCK128_UE8M0
    )
    with torch.no_grad():
        weight_fp8, weight_scale = quantize_weight_to_block128_ue8m0(linear.weight)
        layer.weight_fp8.copy_(weight_fp8)
        layer.weight_scale.copy_(weight_scale)
    return layer


# ----------------------------------------------------------------------------------------------------
# 1. Forward / backward accuracy and zero wgrad
# ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", [LAYOUT_ROW, LAYOUT_BLOCK128_UE8M0])
def test_frozen_block_fp8_linear_forward_backward_cosine_and_zero_wgrad(layout):
    torch.manual_seed(1303)
    in_features, out_features = 256, 384
    ref_linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    fp8_linear = FrozenBlockFP8Linear.from_linear(ref_linear) if layout == LAYOUT_ROW else _block128_layer(ref_linear)
    assert fp8_linear.layout == layout
    assert fp8_linear.weight_fp8.dtype == torch.float8_e4m3fn
    assert fp8_linear.weight_scale.dtype == torch.float32

    x = torch.randn(3, 40, in_features, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(3, 40, out_features, dtype=torch.bfloat16)

    y_ref = ref_linear(x)
    (dx_ref,) = torch.autograd.grad(y_ref, x, dy)
    y_fp8 = fp8_linear(x)
    (dx_fp8,) = torch.autograd.grad(y_fp8, x, dy)

    assert y_fp8.dtype == x.dtype and dx_fp8.dtype == x.dtype
    assert torch.isfinite(y_fp8).all() and torch.isfinite(dx_fp8).all()
    assert _cosine(y_fp8, y_ref) >= COSINE_GATE
    assert _cosine(dx_fp8, dx_ref) >= COSINE_GATE

    # strictly zero wgrad: nothing frozen requires grad, and a full backward leaves no .grad behind
    fp8_linear(x).sum().backward()
    for parameter in fp8_linear.parameters():
        assert not parameter.requires_grad
        assert parameter.grad is None


def test_block128_ue8m0_scales_are_powers_of_two_and_transpose_exactly():
    torch.manual_seed(7)
    weight = torch.randn(256, 384)
    weight_fp8, weight_scale = quantize_weight_to_block128_ue8m0(weight)
    assert weight_scale.shape == (2, 3)
    assert torch.equal(torch.frexp(weight_scale).mantissa, torch.full_like(weight_scale, 0.5))
    # W^T quantized on its own gives the transposed codes and scales: dX needs no requantization
    weight_t_fp8, weight_t_scale = quantize_weight_to_block128_ue8m0(weight.t().contiguous())
    assert torch.equal(weight_t_fp8.float(), weight_fp8.float().t())
    assert torch.equal(weight_t_scale, weight_scale.t())


# ----------------------------------------------------------------------------------------------------
# 2. Native GEMM operand conventions, on CPU
# ----------------------------------------------------------------------------------------------------


def _cpu_scaled_mm_modes() -> list[str]:
    """The ``torch._scaled_mm`` scale modes this CPU build can run."""
    lhs = torch.ones(2, 16).to(torch.float8_e4m3fn)
    rhs = torch.ones(16, 16).to(torch.float8_e4m3fn).t()
    modes = []
    for mode, scale_a, scale_b in (
        (fb.SCALED_MM_PER_TENSOR, torch.ones(()), torch.ones(())),
        (fb.SCALED_MM_ROWWISE, torch.ones(2, 1), torch.ones(1, 16)),
    ):
        try:
            torch._scaled_mm(lhs, rhs, scale_a=scale_a, scale_b=scale_b, out_dtype=torch.bfloat16)
        except (RuntimeError, NotImplementedError, AttributeError):
            continue
        modes.append(mode)
    return modes


@pytest.mark.parametrize("mode", [fb.SCALED_MM_ROWWISE, fb.SCALED_MM_PER_TENSOR])
def test_scaled_mm_forward_and_backward_dx_match_float_reference(mode):
    if mode not in _cpu_scaled_mm_modes():
        pytest.skip(f"torch._scaled_mm {mode} is not available on CPU in this PyTorch build")
    torch.manual_seed(11)
    out_features, in_features, rows = 96, 160, 37  # K, N multiples of 16; M free
    weight = torch.randn(out_features, in_features) * torch.rand(out_features, 1)  # uneven row magnitudes
    weight_fp8, weight_scale = quantize_to_block_fp8(weight, block_size=in_features)
    assert weight_scale.shape == (out_features, 1)
    weight_ref = fb._dequantize_weight(weight_fp8, weight_scale, LAYOUT_ROW, torch.float32)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    dy = torch.randn(rows, out_features, dtype=torch.bfloat16)

    y = fb._scaled_mm_forward(x, weight_fp8, weight_scale, mode)
    dx = fb._scaled_mm_backward_dx(dy, weight_fp8, weight_scale, mode)

    assert y.dtype == torch.bfloat16 and y.shape == (rows, out_features)
    assert dx.dtype == torch.bfloat16 and dx.shape == (rows, in_features)
    assert _cosine(y, x.float() @ weight_ref.t()) >= 0.9995
    assert _cosine(dx, dy.float() @ weight_ref) >= 0.9995


def _fake_deep_gemm(calls: list) -> types.SimpleNamespace:
    """Stand-in computing what ``deep_gemm.fp8_gemm_nt`` documents: out = A @ B^T with 1x128 lhs scales
    [M, K // 128] and 128x128 rhs scales [N // 128, K // 128], all powers of two."""

    def fp8_gemm_nt(lhs, rhs, out, c=None, recipe=None, compiled_dims="nk", disable_ue8m0_cast=False):
        (a, a_scale), (b, b_scale) = lhs, rhs
        m, k = a.shape
        n = b.shape[0]
        assert a.dtype == torch.float8_e4m3fn and b.dtype == torch.float8_e4m3fn
        assert a_scale.shape == (m, k // 128) and b_scale.shape == (n // 128, k // 128)
        assert a_scale.dtype == torch.float32 and b_scale.is_contiguous()
        for scale in (a_scale, b_scale):
            assert torch.equal(torch.frexp(scale).mantissa, torch.full_like(scale, 0.5))
        calls.append(
            {"b_contiguous": b.is_contiguous(), "disable_ue8m0_cast": disable_ue8m0_cast, "recipe": recipe, "rows": m}
        )
        a_full = a.float() * a_scale.repeat_interleave(128, dim=1)
        b_full = b.float() * b_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        out.copy_((a_full @ b_full.t()).to(out.dtype))

    return types.SimpleNamespace(fp8_gemm_nt=fp8_gemm_nt)


@pytest.mark.parametrize("sm_major", [9, 10])
def test_deep_gemm_forward_and_backward_dx_operand_layout(monkeypatch, sm_major):
    calls: list = []
    monkeypatch.setattr(fb, "deep_gemm", _fake_deep_gemm(calls))
    torch.manual_seed(17)
    out_features, in_features, rows = 256, 384, 19
    weight = torch.randn(out_features, in_features)
    weight_fp8, weight_scale = quantize_weight_to_block128_ue8m0(weight)
    weight_ref = fb._dequantize_weight(weight_fp8, weight_scale, LAYOUT_BLOCK128_UE8M0, torch.float32)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    dy = torch.randn(rows, out_features, dtype=torch.bfloat16)

    y = fb._deep_gemm_forward(x, weight_fp8, weight_scale, sm_major)
    dx = fb._deep_gemm_backward_dx(dy, weight_fp8, weight_scale, sm_major)

    assert y.shape == (rows, out_features) and dx.shape == (rows, in_features)
    assert _cosine(y, x.float() @ weight_ref.t()) >= 0.9995
    assert _cosine(dx, dy.float() @ weight_ref) >= 0.9995
    forward_call, backward_call = calls
    assert forward_call["b_contiguous"]
    # SM100 reads W^T in place (MN-major view); SM90 is K-major only and gets an ephemeral copy
    assert backward_call["b_contiguous"] == (sm_major == 9)
    assert forward_call["disable_ue8m0_cast"] == (sm_major == 9)
    # 1x128 activation scales x 128x128 weight scales, never the SM100 default (1, 1, 128)
    assert forward_call["recipe"] == (1, 128, 128) and backward_call["recipe"] == (1, 128, 128)


def test_deep_gemm_without_recipe_parameter_is_called_without_it(monkeypatch):
    received: list = []

    def fp8_gemm_nt(lhs, rhs, out, disable_ue8m0_cast=False):  # an API revision that predates ``recipe``
        received.append(disable_ue8m0_cast)
        out.zero_()

    monkeypatch.setattr(fb, "deep_gemm", types.SimpleNamespace(fp8_gemm_nt=fp8_gemm_nt))
    weight_fp8, weight_scale = quantize_weight_to_block128_ue8m0(torch.randn(128, 128))
    fb._deep_gemm_forward(torch.randn(5, 128, dtype=torch.bfloat16), weight_fp8, weight_scale, 10)
    assert received == [False]


def test_recipe_support_is_read_from_the_docstring_of_a_pybind_function():
    """pybind11 functions have no introspectable signature; their docstring spells it out."""

    class PybindFunction:
        __signature__ = "not a signature"  # makes inspect.signature raise, as it does for pybind11

        def __init__(self, doc):
            self.__doc__ = doc

        def __call__(self, *args, **kwargs):
            raise AssertionError("never called")

    assert fb._accepts_recipe(PybindFunction("fp8_gemm_nt(a, b, d, c=None, recipe=None, compiled_dims='nk')"))
    assert not fb._accepts_recipe(PybindFunction("fp8_gemm_nt(a, b, d)"))
    assert not fb._accepts_recipe(PybindFunction(None))


def _aligned_only_scaled_mm(calls: list):
    """``torch._scaled_mm`` stand-in with cuBLASLt's shape contract: every dimension a multiple of 16."""

    def scaled_mm(lhs, rhs, scale_a, scale_b, out_dtype=None):
        assert lhs.dtype == torch.float8_e4m3fn and rhs.dtype == torch.float8_e4m3fn
        for size in (*lhs.shape, *rhs.shape):
            assert size % fb.SCALED_MM_ALIGNMENT == 0, f"unaligned FP8 GEMM operand {tuple(lhs.shape)}"
        if scale_a.dim():
            assert scale_a.shape == (lhs.shape[0], 1) and scale_b.shape == (1, rhs.shape[1])
        calls.append(tuple(lhs.shape))
        return ((lhs.float() * scale_a) @ (rhs.float() * scale_b)).to(out_dtype)

    return scaled_mm


@pytest.mark.parametrize("mode", [fb.SCALED_MM_ROWWISE, fb.SCALED_MM_PER_TENSOR])
def test_scaled_mm_pads_rows_to_the_alignment_and_cuts_them_back(monkeypatch, mode):
    calls: list = []
    monkeypatch.setattr(torch, "_scaled_mm", _aligned_only_scaled_mm(calls))
    torch.manual_seed(37)
    out_features, in_features, rows = 96, 160, 37
    weight = torch.randn(out_features, in_features) * torch.rand(out_features, 1)
    weight_fp8, weight_scale = quantize_to_block_fp8(weight, block_size=in_features)
    weight_ref = fb._dequantize_weight(weight_fp8, weight_scale, LAYOUT_ROW, torch.float32)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16)
    dy = torch.randn(rows, out_features, dtype=torch.bfloat16)

    y = fb._scaled_mm_forward(x, weight_fp8, weight_scale, mode)
    dx = fb._scaled_mm_backward_dx(dy, weight_fp8, weight_scale, mode)

    assert calls == [(48, in_features), (48, out_features)]
    assert y.shape == (rows, out_features) and dx.shape == (rows, in_features)
    assert _cosine(y, x.float() @ weight_ref.t()) >= 0.9995
    assert _cosine(dx, dy.float() @ weight_ref) >= 0.9995

    # an aligned row count is passed through untouched
    calls.clear()
    assert fb._scaled_mm_forward(x[:32], weight_fp8, weight_scale, mode).shape == (32, out_features)
    assert calls == [(32, in_features)]


@pytest.mark.parametrize("mode", [fb.SCALED_MM_ROWWISE, fb.SCALED_MM_PER_TENSOR])
def test_self_test_runs_an_unaligned_row_count_through_scaled_mm(monkeypatch, mode):
    assert fb._SELF_TEST_ROWS == 37 and fb._SELF_TEST_ROWS % fb.SCALED_MM_ALIGNMENT != 0
    calls: list = []
    monkeypatch.setattr(torch, "_scaled_mm", _aligned_only_scaled_mm(calls))
    fb._self_test(
        torch.device("cpu"),
        LAYOUT_ROW,
        forward=lambda x, w, s: fb._scaled_mm_forward(x, w, s, mode),
        backward_dx=lambda dy, w, s: fb._scaled_mm_backward_dx(dy, w, s, mode),
    )
    assert [shape[0] for shape in calls] == [48, 48]  # 37 rows, padded


def test_self_test_runs_an_unaligned_row_count_through_deep_gemm(monkeypatch):
    calls: list = []
    monkeypatch.setattr(fb, "deep_gemm", _fake_deep_gemm(calls))
    fb._self_test(
        torch.device("cpu"),
        LAYOUT_BLOCK128_UE8M0,
        forward=lambda x, w, s: fb._deep_gemm_forward(x, w, s, 10),
        backward_dx=lambda dy, w, s: fb._deep_gemm_backward_dx(dy, w, s, 10),
    )
    assert [call["rows"] for call in calls] == [37, 37]
    assert all(call["recipe"] == (1, 128, 128) for call in calls)


def test_self_test_rejects_a_numerically_wrong_kernel():
    with pytest.raises(RuntimeError, match="forward self-test cosine"):
        fb._self_test(
            torch.device("cpu"),
            LAYOUT_ROW,
            forward=lambda x, w, s: torch.ones(x.shape[0], w.shape[0]),
            backward_dx=lambda dy, w, s: torch.ones(dy.shape[0], w.shape[1]),
        )


# ----------------------------------------------------------------------------------------------------
# 3. Backend selection and the strict circuit breaker
# ----------------------------------------------------------------------------------------------------


def _stub_probes(monkeypatch, deep_gemm_usable: bool, scaled_mm_mode: str | None) -> None:
    monkeypatch.setattr(fb, "_probe_deep_gemm", lambda device_str: (deep_gemm_usable, "stub deep_gemm"))
    monkeypatch.setattr(fb, "_probe_scaled_mm", lambda device_str: (scaled_mm_mode, "stub scaled_mm"))


def test_backend_priority_and_weight_layout_plan(monkeypatch):
    _stub_probes(monkeypatch, deep_gemm_usable=True, scaled_mm_mode=fb.SCALED_MM_ROWWISE)
    # 1) DeepGEMM first, when both dims are 128-aligned
    assert fb.plan_block_fp8_weight(FAKE_CUDA, 7168, 7168) == (BACKEND_DEEP_GEMM, LAYOUT_BLOCK128_UE8M0, 128)
    # 2) torch._scaled_mm for 16-aligned shapes DeepGEMM cannot take: one K-block per row (rowwise)
    assert fb.plan_block_fp8_weight(FAKE_CUDA, 80, 7168) == (BACKEND_SCALED_MM, LAYOUT_ROW, 7168)
    # 3) no native kernel for shapes that are not 16-aligned
    assert fb.plan_block_fp8_weight(FAKE_CUDA, 8, 7168)[0] == BACKEND_REFERENCE
    # CPU always plans the reference path with the caller's block size
    assert fb.plan_block_fp8_weight("cpu", 7168, 7168) == (BACKEND_REFERENCE, LAYOUT_ROW, 128)

    assert select_block_fp8_backend(FAKE_CUDA, LAYOUT_BLOCK128_UE8M0, (256, 384), 3) == BACKEND_DEEP_GEMM
    assert select_block_fp8_backend(FAKE_CUDA, LAYOUT_ROW, (96, 160), 1) == BACKEND_SCALED_MM

    _stub_probes(monkeypatch, deep_gemm_usable=False, scaled_mm_mode=fb.SCALED_MM_PER_TENSOR)
    assert fb.plan_block_fp8_weight(FAKE_CUDA, 7168, 7168) == (BACKEND_SCALED_MM, LAYOUT_ROW, 7168)


def test_cpu_always_uses_reference_even_in_strict_mode(strict_mode):
    assert select_block_fp8_backend(torch.device("cpu"), LAYOUT_ROW, (128, 128), 1) == BACKEND_REFERENCE
    linear = nn.Linear(128, 128, bias=False, dtype=torch.bfloat16)
    y = FrozenBlockFP8Linear.from_linear(linear)(torch.randn(4, 128, dtype=torch.bfloat16))
    assert torch.isfinite(y).all()


def test_cuda_without_native_path_falls_back_only_when_not_strict(monkeypatch):
    _stub_probes(monkeypatch, deep_gemm_usable=False, scaled_mm_mode=None)
    assert select_block_fp8_backend(FAKE_CUDA, LAYOUT_ROW, (128, 128), 1) == BACKEND_REFERENCE
    assert select_block_fp8_backend(FAKE_CUDA, LAYOUT_BLOCK128_UE8M0, (128, 128), 1) == BACKEND_REFERENCE


@pytest.mark.parametrize(
    "layout,shape,num_scale_cols,deep_gemm_usable,scaled_mm_mode",
    [
        (LAYOUT_ROW, (128, 128), 1, False, None),  # no usable kernel at all
        (LAYOUT_BLOCK128_UE8M0, (128, 128), 1, False, fb.SCALED_MM_ROWWISE),  # layout needs DeepGEMM
        (LAYOUT_ROW, (128, 256), 2, True, fb.SCALED_MM_ROWWISE),  # 1x128 rows: no single cuBLASLt GEMM
        (LAYOUT_ROW, (8, 128), 1, True, fb.SCALED_MM_ROWWISE),  # not 16-aligned
    ],
)
def test_strict_mode_raises_on_cuda_instead_of_fake_qat(
    monkeypatch, strict_mode, layout, shape, num_scale_cols, deep_gemm_usable, scaled_mm_mode
):
    _stub_probes(monkeypatch, deep_gemm_usable, scaled_mm_mode)
    with pytest.raises(RuntimeError, match="require_native_blackwell_accel"):
        select_block_fp8_backend(FAKE_CUDA, layout, shape, num_scale_cols)


def test_failed_deep_gemm_self_test_is_reported_as_a_warning(monkeypatch, caplog):
    """An SM100 device whose DeepGEMM kernel fails its self-test: reported unusable, with the reason logged."""

    def broken_fp8_gemm_nt(lhs, rhs, out, recipe=None, disable_ue8m0_cast=False):
        raise RuntimeError("Unsupported recipe for this scale layout")

    monkeypatch.setattr(fb, "deep_gemm", types.SimpleNamespace(fp8_gemm_nt=broken_fp8_gemm_nt))
    monkeypatch.setattr(fb, "_cuda_capability", lambda device: (10, 0))
    probe = fb._probe_deep_gemm.__wrapped__
    with caplog.at_level(logging.WARNING, logger=fb.logger.name):
        usable, detail = probe("cpu")  # the probe tensors live on CPU; the capability is the stubbed SM100
    assert not usable
    assert "self-test failed: RuntimeError: Unsupported recipe" in detail
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "SM100" in message and "Unsupported recipe" in message


def test_deep_gemm_is_imported_lazily_and_any_import_error_is_contained(monkeypatch):
    class ExplodingFinder:
        attempts = 0

        def find_spec(self, name, path=None, target=None):
            if name == "deep_gemm":
                ExplodingFinder.attempts += 1
                raise AssertionError("CUDA_HOME is required to find CUDA")  # what ``import deep_gemm`` raises
            return None

    monkeypatch.delitem(sys.modules, "deep_gemm", raising=False)
    monkeypatch.setattr(fb, "deep_gemm", fb._DEEP_GEMM_NOT_LOADED)
    monkeypatch.setattr(sys, "meta_path", [ExplodingFinder(), *sys.meta_path])

    # a host without an SM90 / SM100 device never attempts the import
    assert fb._probe_deep_gemm.__wrapped__("cpu")[0] is False
    assert ExplodingFinder.attempts == 0 and fb.deep_gemm is fb._DEEP_GEMM_NOT_LOADED

    # the first real probe does, survives the AssertionError and remembers the outcome
    assert fb._deep_gemm_api() is None
    assert ExplodingFinder.attempts == 1 and fb.deep_gemm is None
    assert fb._deep_gemm_api() is None and ExplodingFinder.attempts == 1
    assert fb._deep_gemm_installed() is False


def test_probes_report_unusable_without_a_cuda_device():
    if torch.cuda.is_available():
        pytest.skip("covers hosts without CUDA")
    usable, _ = fb._probe_deep_gemm("cuda:0")
    mode, detail = fb._probe_scaled_mm("cuda:0")
    assert not usable and mode is None
    assert "SM89" in detail


# ----------------------------------------------------------------------------------------------------
# 4. Real Megatron Kimi-K3.1 naming tree
# ----------------------------------------------------------------------------------------------------

HIDDEN = 64
DTYPE = torch.bfloat16


class ShardedShortConv(nn.Conv1d):
    """FP32 depthwise short conv, as ``miles_plugins.models.linear_attn.ShardedShortConv``."""

    def __init__(self, channels: int):
        super().__init__(channels, channels, 4, groups=channels, bias=False, dtype=torch.float32)


class KimiRMSNorm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=DTYPE))


class TELinear(nn.Module):
    """te.Linear stand-in: 2D ``weight``, ``parallel_mode`` / ``tp_size`` / ``tp_group`` attributes, and
    Megatron's ``(output, bias)`` return contract."""

    def __init__(self, in_features: int, out_features: int, parallel_mode: str | None = None, tp_size: int = 1):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=DTYPE) * 0.05)
        self.bias = torch.Tensor()  # te.Linear without bias
        self.parallel_mode = parallel_mode
        self.tp_size = tp_size
        self.tp_group = object() if tp_size > 1 else None
        self.sequence_parallel = False
        self.te_return_bias = False

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


class TEColumnParallelLinear(TELinear):
    def __init__(self, in_features: int, out_features: int, tp_size: int = 1):
        super().__init__(in_features, out_features, parallel_mode="column", tp_size=tp_size)


class TERowParallelLinear(TELinear):
    def __init__(self, in_features: int, out_features: int, tp_size: int = 1):
        super().__init__(in_features, out_features, parallel_mode="row", tp_size=tp_size)


class KimiDeltaAttention(nn.Module):
    """KDA core: the names of ``miles_plugins.models.linear_attn.KimiDeltaAttention``."""

    def __init__(self):
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "g_proj", "f_b_proj", "out_proj"):
            setattr(self, name, nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE))
        self.b_proj = nn.Linear(HIDDEN, 16, bias=False, dtype=DTYPE)
        self.f_a_proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE)  # consumed through .weight
        self.q_conv1d = ShardedShortConv(HIDDEN)
        self.k_conv1d = ShardedShortConv(HIDDEN)
        self.v_conv1d = ShardedShortConv(HIDDEN)
        self.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32))  # chunk_kda recurrence state
        self.dt_bias = nn.Parameter(torch.ones(4, dtype=DTYPE))
        self.norm = KimiRMSNorm(HIDDEN)


class KimiK3KDAAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.Identity()
        self.linear_attn = KimiDeltaAttention()


class KimiK3Attention(nn.Module):
    """MLA: the names of ``miles_plugins.models.kimi_k3.layers.KimiK3Attention``."""

    def __init__(self):
        super().__init__()
        self.q_a_proj = TELinear(HIDDEN, 32)
        self.q_a_layernorm = KimiRMSNorm(32)
        self.q_b_proj = TEColumnParallelLinear(32, HIDDEN)
        self.kv_a_proj_with_mqa = TELinear(HIDDEN, 48)
        self.kv_a_layernorm = KimiRMSNorm(32)
        self.kv_b_proj = TEColumnParallelLinear(32, HIDDEN)
        self.g_proj = TEColumnParallelLinear(HIDDEN, HIDDEN)
        self.o_proj = TERowParallelLinear(HIDDEN, HIDDEN)


class TEGroupedMLP(nn.Module):
    """Routed MXFP4 experts: grouped weights, owned by the W4A8 / MXFP8 path."""

    def __init__(self):
        super().__init__()
        self.linear_fc1 = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE)
        self.linear_fc2 = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE)


class SharedExpertMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_fc1 = TEColumnParallelLinear(HIDDEN, 2 * HIDDEN)
        self.linear_fc2 = TERowParallelLinear(2 * HIDDEN, HIDDEN)


class TopKRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, HIDDEN, dtype=DTYPE))
        self.proj = nn.Linear(HIDDEN, 8, bias=False, dtype=DTYPE)


class MoELayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = TopKRouter()
        self.experts = TEGroupedMLP()
        self.shared_experts = SharedExpertMLP()
        self.fc1_latent_proj = TELinear(HIDDEN, 32)
        self.fc2_latent_proj = TELinear(32, HIDDEN)
        self.up_proj = nn.Linear(32, HIDDEN, bias=False, dtype=DTYPE)
        self.down_proj = nn.Linear(HIDDEN, 32, bias=False, dtype=DTYPE)
        self.routed_expert_norm = KimiRMSNorm(32)


class PRMV6Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.reader_proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE)
        self.gate = nn.Linear(HIDDEN, 16, bias=False, dtype=DTYPE)


class KimiK3TransformerLayer(nn.Module):
    """The attribute names of the real ``KimiK3TransformerLayer``."""

    def __init__(self, layer_number: int, is_kda: bool, mounted: bool):
        super().__init__()
        self.layer_number = layer_number
        self.input_layernorm = KimiRMSNorm(HIDDEN)
        self.self_attention = KimiK3KDAAttention() if is_kda else KimiK3Attention()
        self.pre_mlp_layernorm = KimiRMSNorm(HIDDEN)
        self.mlp = MoELayer()
        self.self_attention_res_norm = KimiRMSNorm(HIDDEN)
        self.self_attention_res_proj = nn.Linear(HIDDEN, 1, bias=False, dtype=DTYPE)
        self.mlp_res_norm = KimiRMSNorm(HIDDEN)
        self.mlp_res_proj = nn.Linear(HIDDEN, 1, bias=False, dtype=DTYPE)
        self.prm_module = PRMV6Layer() if mounted else None


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        # 0: frozen KDA, 1: frozen MLA without a mount, 2: mounted MLA (trainable pre_attn), 3: mounted KDA whose
        # pre_attn happens to be frozen, 4: frozen KDA excluded by index
        self.layers = nn.ModuleList(
            [
                KimiK3TransformerLayer(1, is_kda=True, mounted=False),
                KimiK3TransformerLayer(2, is_kda=False, mounted=False),
                KimiK3TransformerLayer(3, is_kda=False, mounted=True),
                KimiK3TransformerLayer(4, is_kda=True, mounted=True),
                KimiK3TransformerLayer(5, is_kda=True, mounted=False),
            ]
        )
        self.final_layernorm = KimiRMSNorm(HIDDEN)


class LanguageModelEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = nn.Embedding(32, HIDDEN, dtype=DTYPE)
        self.embed_proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE)


class KimiK3Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = LanguageModelEmbedding()
        self.decoder = Decoder()
        self.output_layer = nn.Linear(HIDDEN, 32, bias=False, dtype=DTYPE)  # Megatron's LM head
        self.lm_head = nn.Linear(HIDDEN, 32, bias=False, dtype=DTYPE)


def _frozen_k31_model() -> KimiK3Model:
    torch.manual_seed(31)
    model = KimiK3Model()
    model.requires_grad_(False)
    # PRM-V6 trainable set: the PRM modules and the pre_attn of mounted layer 2 (layer 3's stays frozen)
    model.decoder.layers[2].self_attention.requires_grad_(True)
    for layer in model.decoder.layers:
        if layer.prm_module is not None:
            layer.prm_module.requires_grad_(True)
    return model


def _is_quantized(model: nn.Module, path: str) -> bool:
    return isinstance(model.get_submodule(path), FrozenBlockFP8Linear)


def test_quantize_frozen_backbone_on_real_megatron_naming_tree():
    model = _frozen_k31_model()
    before = {name: (p.dtype, p.requires_grad) for name, p in model.named_parameters()}
    report: dict = {}
    assert quantize_frozen_backbone_to_block_fp8(model, exclude_layer_indices={4}, report=report) is model

    # --- quantized: frozen KDA projections, non-mounted MLA, shared experts, Latent MoE projections ---
    kda = "decoder.layers.0.self_attention.linear_attn"
    for name in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_b_proj"):
        assert _is_quantized(model, f"{kda}.{name}"), name
    for name in ("f_a_proj", "out_proj"):  # consumed through ``.weight``: never quantized
        assert type(model.get_submodule(f"{kda}.{name}")) is nn.Linear, name
        assert report["protected"][f"{kda}.{name}"] == "protected by name or type"
    mla = "decoder.layers.1.self_attention"
    for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "o_proj"):
        module = model.get_submodule(f"{mla}.{name}")
        assert isinstance(module, FrozenBlockFP8MegatronLinear), name
    for index in (0, 1, 2, 3):  # shared experts and latent projections are frozen in mounted layers too
        mlp = f"decoder.layers.{index}.mlp"
        for name in ("shared_experts.linear_fc1", "shared_experts.linear_fc2", "fc1_latent_proj", "fc2_latent_proj"):
            assert isinstance(model.get_submodule(f"{mlp}.{name}"), FrozenBlockFP8MegatronLinear), (index, name)
        for name in ("up_proj", "down_proj"):
            assert _is_quantized(model, f"{mlp}.{name}"), (index, name)
    for path in report["converted"]:
        module = model.get_submodule(path)
        assert module.weight_fp8.dtype == torch.float8_e4m3fn
        assert not module.weight_fp8.requires_grad and not module.weight_scale.requires_grad

    # --- nothing else was touched: every surviving parameter keeps its dtype and requires_grad ---
    after = dict(model.named_parameters())
    converted_weights = {f"{path}.weight" for path in report["converted"]}
    assert set(before) - set(after) == converted_weights
    for name, parameter in after.items():
        if name.endswith((".weight_fp8", ".weight_scale")):
            continue
        assert (parameter.dtype, parameter.requires_grad) == before[name], name

    # --- protected modules, by the names the task spells out ---
    protected_markers = (
        "conv1d",  # ShardedShortConv
        "layernorm",
        "_norm",
        ".norm",
        "res_proj",
        "prm_module",
        "embedding",
        "output_layer",
        "lm_head",
        ".router",
        ".experts.",
        "f_a_proj",
        "out_proj",
        "decoder.layers.2.self_attention",  # trainable pre_attn of a mounted layer
        "decoder.layers.3.self_attention",  # mounted layer: protected even though it is frozen
        "decoder.layers.4.",  # excluded by index
    )
    for path in report["converted"]:
        assert not any(marker in f"{path}." for marker in protected_markers), path
    for name, module in model.named_modules():
        if isinstance(module, ShardedShortConv):
            assert module.weight.dtype == torch.float32
        if isinstance(module, (KimiRMSNorm, PRMV6Layer, TopKRouter, TEGroupedMLP, LanguageModelEmbedding)):
            assert not any(isinstance(m, FrozenBlockFP8Linear) for m in module.modules()), name
    for layer in model.decoder.layers:
        assert layer.input_layernorm.weight.dtype == DTYPE
        assert type(layer.self_attention_res_proj) is nn.Linear and type(layer.mlp_res_proj) is nn.Linear
    for index in (2, 3, 4):
        attention = model.decoder.layers[index].self_attention
        assert not any(isinstance(m, FrozenBlockFP8Linear) for m in attention.modules()), index
    assert all(p.requires_grad for p in model.decoder.layers[2].self_attention.parameters())
    for index in (2, 3):
        prm = model.decoder.layers[index].prm_module
        assert type(prm.reader_proj) is nn.Linear and prm.reader_proj.weight.dtype == DTYPE
        assert all(p.requires_grad for p in prm.parameters())
    assert type(model.lm_head) is nn.Linear and model.lm_head.weight.dtype == DTYPE
    assert type(model.output_layer) is nn.Linear and model.output_layer.weight.dtype == DTYPE
    assert model.decoder.layers[0].self_attention.linear_attn.A_log.dtype == torch.float32

    # idempotent: a second pass converts nothing more
    second: dict = {}
    quantize_frozen_backbone_to_block_fp8(model, exclude_layer_indices={4}, report=second)
    assert second["converted"] == {}


def test_out_proj_is_strictly_protected_and_keeps_its_weight_parameter():
    """``LinearAttentionLayer`` reads ``out_proj.weight`` for ``linear_reduce_scatter_chunked``; a quantized
    out_proj would dequantize the whole weight to BF16 on every step (hidden Fake QAT)."""
    assert fb.is_protected_module("decoder.layers.0.self_attention.linear_attn.out_proj", nn.Identity())
    model = _frozen_k31_model()
    originals = {
        index: model.decoder.layers[index].self_attention.linear_attn.out_proj.weight.clone() for index in (0, 3, 4)
    }
    quantize_frozen_backbone_to_block_fp8(model)
    for index, original in originals.items():
        out_proj = model.decoder.layers[index].self_attention.linear_attn.out_proj
        assert type(out_proj) is nn.Linear
        assert isinstance(out_proj.weight, nn.Parameter) and out_proj.weight.dtype == DTYPE
        assert torch.equal(out_proj.weight, original)
    # a bare frozen out_proj under any parent is protected as well, its siblings are not
    holder = nn.Module()
    holder.out_proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE).requires_grad_(False)
    holder.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=DTYPE).requires_grad_(False)
    report: dict = {}
    quantize_frozen_backbone_to_block_fp8(holder, report=report)
    assert type(holder.out_proj) is nn.Linear and "out_proj" in report["protected"]
    assert list(report["converted"]) == ["q_proj"]


@pytest.mark.parametrize("layout", [LAYOUT_ROW, LAYOUT_BLOCK128_UE8M0])
@pytest.mark.parametrize(
    "cast",
    [
        lambda m: m.bfloat16(),
        lambda m: m.half(),
        lambda m: m.float(),
        lambda m: m.double(),
        lambda m: m.to(torch.bfloat16),
        lambda m: m.to("cpu", torch.float16),
    ],
    ids=["bfloat16", "half", "float", "double", "to_dtype", "to_device_dtype"],
)
def test_module_wide_casts_keep_fp8_weight_and_scale_dtypes(layout, cast):
    torch.manual_seed(8)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            linear = nn.Linear(256, 128, bias=True, dtype=torch.float32).requires_grad_(False)
            if layout == LAYOUT_ROW:
                self.frozen = FrozenBlockFP8Linear.from_linear(linear)
            else:
                self.frozen = _block128_layer(linear)
                self.frozen.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
            self.megatron = FrozenBlockFP8MegatronLinear.from_megatron_linear(TELinear(128, 96).requires_grad_(False))
            self.trainable = nn.Linear(128, 128, bias=False, dtype=torch.float32)

    model = Model()
    quantized = (model.frozen, model.megatron)
    before = [(m.weight_fp8.float().clone(), m.weight_scale.clone()) for m in quantized]
    assert cast(model) is model

    target = model.trainable.weight.dtype
    assert model.frozen.bias.dtype == target  # bias takes the cast as usual
    for module, (codes, scale) in zip(quantized, before, strict=True):
        assert module.weight_fp8.dtype == torch.float8_e4m3fn
        assert module.weight_scale.dtype == torch.float32
        assert isinstance(module.weight_fp8, nn.Parameter) and isinstance(module.weight_scale, nn.Parameter)
        assert not module.weight_fp8.requires_grad and not module.weight_scale.requires_grad
        assert torch.equal(module.weight_fp8.float(), codes)
        assert torch.equal(module.weight_scale, scale)  # bit-exact: no round trip through a narrower dtype
    assert set(dict(model.named_parameters())) >= {"frozen.weight_fp8", "frozen.weight_scale", "frozen.bias"}

    # still runs after the cast
    x = torch.randn(4, 256, dtype=target, requires_grad=True)
    y = model.frozen(x)
    assert y.dtype == target and torch.isfinite(y).all()
    (dx,) = torch.autograd.grad(y.sum(), x)
    assert torch.isfinite(dx).all()


def test_model_bfloat16_keeps_quantized_backbone_dtypes():
    """The Float16Module path: ``model.bfloat16()`` after the backbone was quantized."""
    model = _frozen_k31_model()
    report: dict = {}
    quantize_frozen_backbone_to_block_fp8(model, report=report)
    assert report["converted"]
    scales = {path: model.get_submodule(path).weight_scale.clone() for path in report["converted"]}
    model.bfloat16()
    for path, scale in scales.items():
        module = model.get_submodule(path)
        assert module.weight_fp8.dtype == torch.float8_e4m3fn, path
        assert module.weight_scale.dtype == torch.float32 and torch.equal(module.weight_scale, scale), path
    # the FP32 short conv follows the cast like any plain module; only the quantized layers are pinned
    assert model.decoder.layers[0].self_attention.linear_attn.q_conv1d.weight.dtype == torch.bfloat16


def test_apply_keeps_a_non_float_scale_dtype_and_passes_other_functions_through():
    layer = FrozenBlockFP8Linear.from_linear(nn.Linear(128, 64, bias=False, dtype=DTYPE))
    layer.weight_scale = nn.Parameter(torch.full((64, 1), 3, dtype=torch.uint8), requires_grad=False)  # UE8M0 codes
    layer.bfloat16().float()
    assert layer.weight_scale.dtype == torch.uint8 and layer.weight_fp8.dtype == torch.float8_e4m3fn
    # a dtype-preserving fn still reaches the pinned parameters (device moves, share_memory, ...)
    seen: list = []
    layer._apply(lambda tensor: (seen.append(tensor.dtype), tensor)[1])
    assert seen.count(torch.float8_e4m3fn) >= 1 and seen.count(torch.uint8) >= 1


def test_megatron_linear_keeps_tuple_contract_and_accuracy():
    torch.manual_seed(5)
    te_linear = TELinear(128, 96)
    te_linear.requires_grad_(False)
    fp8_linear = FrozenBlockFP8MegatronLinear.from_megatron_linear(te_linear)
    x = torch.randn(6, 128, dtype=DTYPE, requires_grad=True)
    dy = torch.randn(6, 96, dtype=DTYPE)

    y_ref, _ = te_linear(x)
    y_fp8, bias = fp8_linear(x)
    assert bias is None
    assert _cosine(y_fp8, y_ref) >= COSINE_GATE
    (dx_ref,) = torch.autograd.grad(y_ref, x, dy)
    (dx_fp8,) = torch.autograd.grad(y_fp8, x, dy)
    assert _cosine(dx_fp8, dx_ref) >= COSINE_GATE


def test_megatron_linear_keeps_tensor_parallel_collectives(monkeypatch):
    """Column mode all-reduces dX in backward, row mode all-reduces the output in forward (te.Linear)."""
    reduced: list = []

    def fake_all_reduce(tensor, group=None):
        reduced.append(group)
        tensor.mul_(2)  # two identical TP ranks

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    torch.manual_seed(9)
    x = torch.randn(4, 64, dtype=DTYPE, requires_grad=True)
    dy = torch.randn(4, 64, dtype=DTYPE)

    column = TEColumnParallelLinear(64, 64, tp_size=2).requires_grad_(False)
    plain = FrozenBlockFP8MegatronLinear.from_megatron_linear(TELinear(64, 64).requires_grad_(False))
    plain.weight_fp8.copy_(FrozenBlockFP8MegatronLinear.from_megatron_linear(column).weight_fp8)
    plain.weight_scale.copy_(FrozenBlockFP8MegatronLinear.from_megatron_linear(column).weight_scale)
    y_plain, _ = plain(x)
    (dx_plain,) = torch.autograd.grad(y_plain, x, dy)

    fp8_column = FrozenBlockFP8MegatronLinear.from_megatron_linear(column)
    y_column, _ = fp8_column(x)
    assert torch.equal(y_column, y_plain) and reduced == []
    (dx_column,) = torch.autograd.grad(y_column, x, dy)
    assert torch.equal(dx_column, 2 * dx_plain) and reduced == [column.tp_group]

    reduced.clear()
    row = TERowParallelLinear(64, 64, tp_size=2).requires_grad_(False)
    row.weight.copy_(column.weight)
    fp8_row = FrozenBlockFP8MegatronLinear.from_megatron_linear(row)
    y_row, _ = fp8_row(x)
    assert torch.equal(y_row, 2 * y_plain) and reduced == [row.tp_group]
    (dx_row,) = torch.autograd.grad(y_row, x, dy)
    assert torch.equal(dx_row, dx_plain) and reduced == [row.tp_group]


def test_sequence_parallel_te_linear_is_left_alone():
    holder = nn.Module()
    holder.q_b_proj = TEColumnParallelLinear(64, 64, tp_size=2).requires_grad_(False)
    holder.q_b_proj.sequence_parallel = True
    report: dict = {}
    quantize_frozen_backbone_to_block_fp8(holder, report=report)
    assert type(holder.q_b_proj) is TEColumnParallelLinear
    assert "sequence-parallel" in report["skipped"]["q_b_proj"]


# ----------------------------------------------------------------------------------------------------
# 5. Startup self-check
# ----------------------------------------------------------------------------------------------------


def test_get_block_fp8_backend_info_on_cpu():
    info = get_block_fp8_backend_info("cpu")
    assert info["device"] == "cpu" and info["capability"] is None and info["sm"] is None
    assert info["backend"] == BACKEND_REFERENCE and info["native"] is False
    assert info["is_sm100"] is False and info["fp8_tensor_core"] is False
    assert info["deep_gemm"]["usable"] is False and info["scaled_mm"]["usable"] is False
    assert info["require_native"] is False


def test_check_blackwell_accel_status_reports_both_kernel_families():
    status = check_blackwell_accel_status("cpu")
    assert status["device"] == "cpu" and status["is_sm100"] is False
    assert status["block_fp8"]["backend"] == BACKEND_REFERENCE
    assert status["w4a8_mxfp8"]["backend"] == mxfp4_transpose_mxfp8.BACKEND_REFERENCE
    assert status["native"] is False
    assert status["fake_qat_fallback"] == ["block_fp8", "w4a8_mxfp8"]
    assert status["require_native"] is False


def test_check_blackwell_accel_status_native_when_both_hit_hardware(monkeypatch):
    block_fp8 = dict(get_block_fp8_backend_info("cpu"), backend=BACKEND_DEEP_GEMM, native=True)
    monkeypatch.setattr(fb, "get_block_fp8_backend_info", lambda device=None: block_fp8)
    w4a8 = dict(mxfp4_transpose_mxfp8.get_mxfp4_kernel_backend_info("cpu"), backend="triton_dot_scaled")
    w4a8["fake_qat"] = False
    monkeypatch.setattr(fb, "get_mxfp4_kernel_backend_info", lambda device=None: w4a8)
    status = check_blackwell_accel_status("cpu", require_native=True)
    assert status["native"] is True and status["fake_qat_fallback"] == []

    # one family on Fake QAT is enough to trip the breaker
    w4a8["fake_qat"] = True
    with pytest.raises(RuntimeError, match="w4a8_mxfp8"):
        check_blackwell_accel_status("cpu", require_native=True)


def test_check_blackwell_accel_status_require_native_trips():
    with pytest.raises(RuntimeError, match="require_native_blackwell_accel.*block_fp8"):
        check_blackwell_accel_status("cpu", require_native=True)


def test_check_blackwell_accel_status_follows_the_process_wide_switch(strict_mode):
    with pytest.raises(RuntimeError, match="Fake QAT"):
        check_blackwell_accel_status("cpu")


# ----------------------------------------------------------------------------------------------------
# 6. linear_attn: no construction-time conversion
# ----------------------------------------------------------------------------------------------------


class _GatedNormStandIn(nn.Module):
    """fla's FusedRMSNormGated (not installed on CPU CI hosts): the parameters only."""

    def __init__(self, size, eps=1e-5, activation="silu", device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, device=device, dtype=dtype))
        self.register_parameter("bias", None)


def _build_kda(monkeypatch):
    linear_attn = pytest.importorskip("miles_plugins.models.linear_attn")
    from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import LinearAttnHeads

    class RngTracker:
        @contextlib.contextmanager
        def fork(self):
            yield

    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(linear_attn, "get_cuda_rng_tracker", RngTracker)
    monkeypatch.setattr(linear_attn, "FusedRMSNormGated", _GatedNormStandIn, raising=False)

    def init(weight):
        return nn.init.normal_(weight, std=0.02)

    config = types.SimpleNamespace(
        params_dtype=DTYPE, hidden_size=128, init_method=init, output_layer_init_method=init, enable_block_fp8=True
    )
    torch.manual_seed(20)
    return linear_attn.KimiDeltaAttention(
        config,
        LinearAttnHeads(num_k_heads=4, num_v_heads=4, head_k_dim=32, head_v_dim=32),
        conv_kernel_size=4,
        norm_eps=1e-5,
        tp_group=types.SimpleNamespace(size=lambda: 1),
        gate_lower_bound=0.0,
    )


def test_kda_construction_never_converts_projections_under_the_legacy_env(monkeypatch, caplog):
    """MILES_K31_KDA_BLOCK_FP8=1 used to quantize the randomly initialized projections in ``__init__``, before
    the checkpoint load, and made ``sharded_state_dict`` raise KeyError on the vanished ``*.weight`` names."""
    monkeypatch.delenv("MILES_K31_KDA_BLOCK_FP8", raising=False)
    baseline = _build_kda(monkeypatch)
    expected = {name: (parameter.dtype, parameter.clone()) for name, parameter in baseline.named_parameters()}

    monkeypatch.setenv("MILES_K31_KDA_BLOCK_FP8", "1")
    sys.modules["miles_plugins.models.linear_attn"]._warn_construction_time_block_fp8_ignored.cache_clear()
    with caplog.at_level(logging.WARNING, logger="miles_plugins.models.linear_attn"):
        kda = _build_kda(monkeypatch)
        _build_kda(monkeypatch)  # a second layer: the warning is emitted once per process

    parameters = dict(kda.named_parameters())
    assert set(parameters) == set(expected)
    for name in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj", "f_b_proj", "out_proj"):
        assert type(kda.get_submodule(name)) is nn.Linear, name
        assert f"{name}.weight" in parameters
    assert not any(isinstance(module, FrozenBlockFP8Linear) for module in kda.modules())
    assert not any(name.endswith(("weight_fp8", "weight_scale")) for name in parameters)
    for name, (dtype, value) in expected.items():  # same seed: bit-identical to a build without the switch
        assert parameters[name].dtype == dtype, name
        assert torch.equal(parameters[name], value), name
    # every name sharded_state_dict looks up is still a parameter
    assert set(kda._sharded_params) <= set(parameters)
    assert {"q_proj.weight", "f_b_proj.weight", "out_proj.weight"} <= set(kda._sharded_params)

    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "MILES_K31_KDA_BLOCK_FP8=1 is ignored" in warnings[0]
    assert "quantize_frozen_backbone_to_block_fp8" in warnings[0]


def test_kda_construction_is_silent_without_the_legacy_env(monkeypatch, caplog):
    monkeypatch.delenv("MILES_K31_KDA_BLOCK_FP8", raising=False)
    with caplog.at_level(logging.WARNING, logger="miles_plugins.models.linear_attn"):
        kda = _build_kda(monkeypatch)
    assert type(kda.out_proj) is nn.Linear
    assert not [record for record in caplog.records if "MILES_K31_KDA_BLOCK_FP8" in record.getMessage()]
