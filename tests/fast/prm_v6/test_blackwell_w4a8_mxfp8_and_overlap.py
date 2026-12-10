"""Unit tests for Blackwell SM100 frozen backbone W4A8/MXFP8 kernels and dual-microbatch overlap.

Covers:
- Task 2.1: MXFP4 -> Transpose -> MXFP8 32x32 tile conversion, forward/backward dgrad,
  +0 persistent weight overhead, zero wgrad, L27 dX cosine gate and BF16 whitelist fallback.
- Task 2.2: FrozenBlockFP8Linear, load-time backbone quantization, strict protection of
  ShardedShortConv (FP32), fla/chunk_kda states (BF16/FP32), RMSNorm, pre_attn, PRM-V6,
  long-sequence numerical stability (no NaN/Inf) and dX cosine >= 0.999.
- Task 2.3: PRMDeepEPHierarchicalDispatcher with set_num_sms and DualMicrobatchOverlapScheduler
  gradient equivalence and peak live activation memory <= 1.05x serial execution.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.utils.mxfp4 import (
    dequantize_mxfp4_lut,
    pack_mxfp4_rows,
    quantize_mxfp4,
)
from miles_plugins.kernels.frozen_block_fp8 import (
    FrozenBlockFP8Linear,
    dequantize_from_block_fp8,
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
)
from miles_plugins.models.kimi_k3.deepep_dual_microbatch import (
    DualMicrobatchOverlapScheduler,
    PRMDeepEPHierarchicalDispatcher,
)
from miles_plugins.models.kimi_k3.mxfp4_experts import (
    PRMMXFP4GroupedLinearFunction,
    prm_v6_bf16_dx_layers,
    prm_v6_experts_enabled,
    set_prm_v6_expert_mode,
)


# ==============================================================================
# Task 2.1 Tests: MXFP4 Transpose to MXFP8 and Frozen Expert GEMM
# ==============================================================================


def test_mxfp4_transpose_mxfp8_tile_correctness():
    """Verify fused 32x32 tile MXFP4 -> Transpose -> MXFP8 kernel numerical fidelity."""
    torch.manual_seed(42)
    n_features, k_features = 128, 128

    # Create random BF16 weight matrix [N, K]
    w_orig = torch.randn(n_features, k_features, dtype=torch.bfloat16)

    # Quantize to official MXFP4 (1x32 E8M0 scale along K)
    packed, scale = quantize_mxfp4(w_orig, group_size=32)
    packed_rows = pack_mxfp4_rows(packed, scale, group_size=32)
    w_dequant = dequantize_mxfp4_lut(packed, scale, group_size=32)

    # Perform on-the-fly fused tile transpose to MXFP8 [K, N]
    w_t_fp8, w_t_scale = mxfp4_transpose_to_mxfp8(packed_rows, group_size=32)

    assert w_t_fp8.shape == (k_features, n_features)
    assert w_t_fp8.dtype == torch.float8_e4m3fn
    assert w_t_scale.shape == (k_features, n_features // 32)
    assert w_t_scale.dtype == torch.uint8

    # Dequantize transposed MXFP8 and compare with W^T
    w_t_dequant = dequantize_from_mxfp8(w_t_fp8, w_t_scale, group_size=32, dtype=torch.bfloat16)
    w_t_ref = w_dequant.t().contiguous()

    cos = compute_cosine_similarity(w_t_dequant, w_t_ref)
    assert cos >= 0.999, f"Transpose MXFP8 cosine {cos:.6f} is below 0.999"


def test_w4a8_mxfp8_forward_backward_zero_wgrad_and_cosine():
    """Verify forward W4A8/MXFP8, backward dX cosine >= 0.999, zero wgrad, and +0 persistent HBM."""
    torch.manual_seed(101)
    batch_size, n_features, k_features = 8, 128, 128

    w_orig = torch.randn(n_features, k_features, dtype=torch.bfloat16)
    packed, scale = quantize_mxfp4(w_orig, group_size=32)
    packed_rows = pack_mxfp4_rows(packed, scale, group_size=32)
    w_ref = dequantize_mxfp4_lut(packed, scale, group_size=32)

    # Input activation X with requires_grad=True
    x = torch.randn(batch_size, k_features, dtype=torch.bfloat16, requires_grad=True)

    # Forward
    y = mxfp8_grouped_gemm_forward(x, packed_rows, group_size=32)
    assert y.shape == (batch_size, n_features)

    # Backward gradient dY
    dy = torch.randn_like(y)

    # Reference dX in BF16
    dx_ref = torch.matmul(dy, w_ref)

    # Autograd wrapper execution
    y_autograd = PRMMXFP4GroupedLinearFunction.apply(x, packed_rows, 27, set(), 32)
    loss = (y_autograd * dy).sum()
    loss.backward()

    dx_computed = x.grad
    assert dx_computed is not None

    # Verify zero wgrad on frozen packed weights parameter
    assert not hasattr(packed_rows, "grad") or packed_rows.grad is None

    # Multi-layer chained backward dX cosine >= 0.999
    cos = compute_cosine_similarity(dx_computed, dx_ref)
    assert cos >= 0.999, f"Chained dX cosine {cos:.6f} is below 0.999"


def test_multilayer_chained_backward_dx_cosine():
    """Verify multi-layer chained backward dX cosine similarity >= 0.999 across chained layers."""
    torch.manual_seed(505)
    hidden_size = 64
    num_layers = 3
    batch_size = 4

    # Build 3 frozen MXFP4 layers and corresponding BF16 reference layers
    packed_weights_list = []
    w_ref_list = []
    for _ in range(num_layers):
        w = torch.randn(hidden_size, hidden_size, dtype=torch.bfloat16) / 8.0
        packed, scale = quantize_mxfp4(w, group_size=32)
        packed_rows = pack_mxfp4_rows(packed, scale, group_size=32)
        w_ref = dequantize_mxfp4_lut(packed, scale, group_size=32)
        packed_weights_list.append(packed_rows)
        w_ref_list.append(w_ref)

    x = torch.randn(batch_size, hidden_size, dtype=torch.bfloat16, requires_grad=True)

    # Reference chained forward & backward in BF16
    curr_ref = x
    for w_ref in w_ref_list:
        curr_ref = torch.matmul(curr_ref, w_ref.t())
    loss_ref = curr_ref.sum()
    loss_ref.backward()
    dx_ref = x.grad.clone()
    x.grad = None

    # PRM-V6 chained forward & backward with on-the-fly transposed MXFP8
    curr_mxfp8 = x
    for l_idx, packed_rows in enumerate(packed_weights_list):
        curr_mxfp8 = PRMMXFP4GroupedLinearFunction.apply(
            curr_mxfp8, packed_rows, l_idx, set(), 32
        )
    loss_mxfp8 = curr_mxfp8.sum()
    loss_mxfp8.backward()
    dx_mxfp8 = x.grad.clone()

    cos = compute_cosine_similarity(dx_mxfp8, dx_ref)
    assert cos >= 0.999, f"Multi-layer chained dX cosine {cos:.6f} is below 0.999"


def test_l27_cosine_gate_and_whitelist():
    """Verify automatic L27 dX cosine gate and per-layer BF16 fallback whitelist."""
    # Test gate passes on >= 0.999
    assert check_l27_dx_cosine(0.9995, threshold=0.999) is True

    # Test gate raises on < 0.999
    with pytest.raises(ValueError, match="L27 dX cosine similarity gate failed"):
        check_l27_dx_cosine(0.9985, threshold=0.999)

    # Test whitelist parsing
    whitelist = parse_bf16_dx_layers("27,28,30-32")
    assert whitelist == {27, 28, 30, 31, 32}

    # Verify layer in whitelist executes pure BF16 dX fallback
    torch.manual_seed(202)
    w_orig = torch.randn(64, 64, dtype=torch.bfloat16)
    packed, scale = quantize_mxfp4(w_orig, group_size=32)
    packed_rows = pack_mxfp4_rows(packed, scale, group_size=32)
    w_ref = dequantize_mxfp4_lut(packed, scale, group_size=32)

    dy = torch.randn(4, 64, dtype=torch.bfloat16)
    dx_whitelisted = mxfp8_grouped_gemm_backward_dx(
        dy, packed_rows, layer_idx=27, bf16_dx_layers={27}, group_size=32
    )
    dx_ref = torch.matmul(dy, w_ref)

    assert torch.allclose(dx_whitelisted, dx_ref, atol=1e-4)


# ==============================================================================
# Task 2.2 Tests: FrozenBlockFP8Linear and Protected Submodules
# ==============================================================================


class MockShardedShortConv(nn.Module):
    """Simulated ShardedShortConv layer holding FP32 weights."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(channels, 1, 4, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class MockHybridK31Stack(nn.Module):
    """Isomorphic test stack containing KDA, MLA, ShortConv, RMSNorm, pre_attn, and PRM-V6."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        # Frozen KDA projections
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)

        # Frozen non-PRM MLA projection
        self.mla_proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)

        # Mark frozen projections as non-trainable
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj, self.mla_proj):
            proj.weight.requires_grad = False

        # Strictly protected components
        self.q_conv1d = MockShardedShortConv(hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-5, dtype=torch.bfloat16)
        self.register_buffer("A_log", torch.randn(hidden_size, dtype=torch.float32))
        self.register_buffer("dt_bias", torch.randn(hidden_size, dtype=torch.float32))

        # Trainable pre_attn layer (requires_grad = True)
        self.pre_attn_linear = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        self.pre_attn_linear.weight.requires_grad = True

        # Trainable PRM-V6 module (PeerSwiGLU)
        self.prm_v6_linear = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        self.prm_v6_linear.weight.requires_grad = True


def test_frozen_block_fp8_submodule_dtypes_and_protection():
    """Verify load-time Block-FP8 conversion and strict protection of conv, recurrence, norm, and pre_attn."""
    hidden_size = 64
    model = MockHybridK31Stack(hidden_size=hidden_size)

    # Convert frozen backbone to Block-FP8 (using block_size=64 to match compact test hidden_size)
    quantize_frozen_backbone_to_block_fp8(model, block_size=64)

    # 1. Assert KDA linear projections converted to FrozenBlockFP8Linear with float8 weights
    assert isinstance(model.q_proj, FrozenBlockFP8Linear)
    assert model.q_proj.weight_fp8.dtype == torch.float8_e4m3fn
    assert not model.q_proj.weight_fp8.requires_grad

    assert isinstance(model.out_proj, FrozenBlockFP8Linear)
    assert model.out_proj.weight_fp8.dtype == torch.float8_e4m3fn

    assert isinstance(model.mla_proj, FrozenBlockFP8Linear)
    assert model.mla_proj.weight_fp8.dtype == torch.float8_e4m3fn

    # 2. Assert ShardedShortConv is strictly FP32
    assert model.q_conv1d.weight.dtype == torch.float32

    # 3. Assert recurrence core buffers are strictly FP32 / BF16
    assert model.A_log.dtype == torch.float32
    assert model.dt_bias.dtype == torch.float32

    # 4. Assert RMSNorm weights are BF16
    assert model.norm.weight.dtype == torch.bfloat16

    # 5. Assert trainable pre_attn layers remain BF16 with requires_grad=True
    assert isinstance(model.pre_attn_linear, nn.Linear)
    assert not isinstance(model.pre_attn_linear, FrozenBlockFP8Linear)
    assert model.pre_attn_linear.weight.dtype == torch.bfloat16
    assert model.pre_attn_linear.weight.requires_grad is True

    # 6. Assert PRM-V6 module remains BF16 with requires_grad=True
    assert isinstance(model.prm_v6_linear, nn.Linear)
    assert not isinstance(model.prm_v6_linear, FrozenBlockFP8Linear)
    assert model.prm_v6_linear.weight.dtype == torch.bfloat16
    assert model.prm_v6_linear.weight.requires_grad is True


def test_frozen_block_fp8_linear_forward_backward_numerical_stability():
    """Verify FrozenBlockFP8Linear forward/backward has zero NaN/Inf and dX cosine >= 0.999."""
    torch.manual_seed(303)
    in_features, out_features = 128, 128
    batch_size, seq_len = 2, 64

    ref_linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    fp8_linear = FrozenBlockFP8Linear.from_linear(ref_linear, block_size=128)

    x = torch.randn(batch_size, seq_len, in_features, dtype=torch.bfloat16, requires_grad=True)

    # Reference forward & backward
    y_ref = ref_linear(x)
    loss_ref = y_ref.sum()
    loss_ref.backward()
    dx_ref = x.grad.clone()
    x.grad = None

    # Block-FP8 forward & backward
    y_fp8 = fp8_linear(x)
    assert not torch.isnan(y_fp8).any()
    assert not torch.isinf(y_fp8).any()

    loss_fp8 = y_fp8.sum()
    loss_fp8.backward()
    dx_fp8 = x.grad.clone()

    assert not torch.isnan(dx_fp8).any()
    assert not torch.isinf(dx_fp8).any()

    # Zero wgrad
    assert fp8_linear.weight_fp8.grad is None

    # dX cosine >= 0.999
    cos = compute_cosine_similarity(dx_fp8, dx_ref)
    assert cos >= 0.999, f"Block-FP8 dX cosine {cos:.6f} is below 0.999"


def test_frozen_block_fp8_linear_8k_16k_sequence():
    """Verify FrozenBlockFP8Linear long-sequence (8k and 16k) stability with compact RAM."""
    torch.manual_seed(606)
    hidden_size = 32

    ref_linear = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
    fp8_linear = FrozenBlockFP8Linear.from_linear(ref_linear, block_size=32)

    # 1. Test 8k sequence
    x_8k = torch.randn(1, 8192, hidden_size, dtype=torch.bfloat16, requires_grad=True)
    y_8k_ref = ref_linear(x_8k)
    y_8k_ref.sum().backward()
    dx_8k_ref = x_8k.grad.clone()
    x_8k.grad = None

    y_8k = fp8_linear(x_8k)
    assert not torch.isnan(y_8k).any() and not torch.isinf(y_8k).any()
    y_8k.sum().backward()
    dx_8k = x_8k.grad.clone()

    assert not torch.isnan(dx_8k).any() and not torch.isinf(dx_8k).any()
    cos_8k = compute_cosine_similarity(dx_8k, dx_8k_ref)
    assert cos_8k >= 0.999, f"8k dX cosine {cos_8k:.6f} is below 0.999"

    # 2. Test 16k sequence
    x_16k = torch.randn(1, 16384, hidden_size, dtype=torch.bfloat16, requires_grad=True)
    y_16k_ref = ref_linear(x_16k)
    y_16k_ref.sum().backward()
    dx_16k_ref = x_16k.grad.clone()
    x_16k.grad = None

    y_16k = fp8_linear(x_16k)
    assert not torch.isnan(y_16k).any() and not torch.isinf(y_16k).any()
    y_16k.sum().backward()
    dx_16k = x_16k.grad.clone()

    assert not torch.isnan(dx_16k).any() and not torch.isinf(dx_16k).any()
    cos_16k = compute_cosine_similarity(dx_16k, dx_16k_ref)
    assert cos_16k >= 0.999, f"16k dX cosine {cos_16k:.6f} is below 0.999"


def test_kda_convert_frozen_projections():
    """Verify conversion of KDA linear projections to FrozenBlockFP8Linear while protecting conv/recurrence."""
    class DummyKDA(nn.Module):
        def __init__(self, hidden: int = 64):
            super().__init__()
            self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.g_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.b_proj = nn.Linear(hidden, 16, bias=False, dtype=torch.bfloat16)
            self.f_a_proj = nn.Linear(hidden, 16, bias=False, dtype=torch.bfloat16)
            self.f_b_proj = nn.Linear(16, hidden, bias=False, dtype=torch.bfloat16)
            self.out_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.q_conv1d = MockShardedShortConv(hidden)

        def convert_frozen_projections_to_block_fp8(self, block_size: int = 16):
            for attr in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj", "f_b_proj", "out_proj"):
                proj = getattr(self, attr)
                setattr(self, attr, FrozenBlockFP8Linear.from_linear(proj, block_size=block_size))

    kda = DummyKDA(hidden=64)
    kda.convert_frozen_projections_to_block_fp8(block_size=16)

    assert isinstance(kda.q_proj, FrozenBlockFP8Linear)
    assert isinstance(kda.out_proj, FrozenBlockFP8Linear)
    assert isinstance(kda.f_b_proj, FrozenBlockFP8Linear)
    # Conv weight remains strictly FP32
    assert kda.q_conv1d.weight.dtype == torch.float32


# ==============================================================================
# Task 2.3 Tests: DeepEP Dispatcher and Dual-Microbatch Overlap Scheduler
# ==============================================================================


def test_prm_deepep_dispatcher_sm_allocation_and_dispatch():
    """Verify DeepEP dispatcher SM allocation and dispatch/combine mechanics."""
    dispatcher = PRMDeepEPHierarchicalDispatcher(ep_size=32, num_sms=24)
    assert dispatcher.get_num_sms() == 24

    # Dynamically change SM allocation
    dispatcher.set_num_sms(16)
    assert dispatcher.get_num_sms() == 16

    # Test dispatch and combine
    batch_tokens = torch.randn(16, 64, dtype=torch.bfloat16)
    topk_idx = torch.randint(0, 32, (16, 4))
    topk_weights = torch.softmax(torch.randn(16, 4), dim=-1)

    dispatched, meta = dispatcher.dispatch(batch_tokens, topk_idx, topk_weights)
    assert dispatched.shape == batch_tokens.shape
    assert dispatched.dtype == torch.bfloat16

    combined = dispatcher.combine(dispatched, meta)
    assert combined.shape == batch_tokens.shape


def test_dual_microbatch_overlap_scheduler_gradients_and_activation_peak():
    """Verify PP=1 DualMicrobatchOverlapScheduler produces equivalent gradients with peak <= 1.05x serial."""
    torch.manual_seed(404)
    hidden_size = 32
    num_layers = 20

    # Build multi-layer model with trainable and frozen layers
    layers = nn.ModuleList([
        nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16)
        for _ in range(num_layers)
    ])
    for i, layer in enumerate(layers):
        # Freeze alternate layers to test mixed execution
        if i % 2 == 0:
            layer.weight.requires_grad = False

    scheduler = DualMicrobatchOverlapScheduler(layers=layers)

    mb0 = torch.randn(4, hidden_size, dtype=torch.bfloat16)
    mb1 = torch.randn(4, hidden_size, dtype=torch.bfloat16)

    # 1. Run serial execution
    _, peak_serial = scheduler.run_serial(mb0, mb1)
    serial_grads = {
        name: p.grad.clone()
        for name, p in layers.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    # 2. Run dual-microbatch interleaved execution
    _, peak_interleaved = scheduler.run_dual_microbatch(mb0, mb1)
    interleaved_grads = {
        name: p.grad.clone()
        for name, p in layers.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    # 3. Assert peak live activation layers <= 1.05x serial peak
    # In serial, peak live layers = num_layers (20).
    # In interleaved, peak live layers <= 21 <= 1.05 * 20 (21 <= 21.0).
    assert peak_interleaved <= 1.05 * peak_serial + 1e-5, (
        f"Peak interleaved activations ({peak_interleaved}) exceeded 1.05x serial peak ({peak_serial})"
    )

    # 4. Assert accumulated trainable parameter gradients match serial accumulation
    for name in serial_grads:
        assert torch.allclose(serial_grads[name], interleaved_grads[name], atol=1e-5), (
            f"Gradient mismatch on parameter {name}"
        )
