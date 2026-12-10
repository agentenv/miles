"""CPU unit tests for unbiased MXFP4 stochastic rounding (``--mxfp4-rounding sr``)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from miles.utils.mxfp4 import (
    MXFP4_GROUP_SIZE,
    dequantize_mxfp4,
    dequantize_mxfp4_lut,
    mxfp4_step_seed,
    quantize_mxfp4,
    quantize_mxfp4_sr_with_dequant,
)
from miles.utils.mxfp4_fake_qat import mxfp4_round_trip
from miles.utils.mxfp4_sr import apply_mxfp4_sr_after_step, clear_mxfp4_sr_export_cache, get_mxfp4_sr_export_cache


def _load_quantizer_compressed_tensors():
    try:
        from miles.backends.megatron_utils.megatron_to_hf.processors.quantizer_compressed_tensors import (
            quantize_params_compressed_tensors,
        )

        return quantize_params_compressed_tensors
    except ModuleNotFoundError:
        path = (
            Path(__file__).resolve().parents[3]
            / "miles/backends/megatron_utils/megatron_to_hf/processors/quantizer_compressed_tensors.py"
        )
        spec = importlib.util.spec_from_file_location("_qct_standalone", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.quantize_params_compressed_tensors


def _unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.uint8, device=packed.device)
    out[..., 0::2] = packed & 0x0F
    out[..., 1::2] = (packed >> 4) & 0x0F
    return out


def test_rtn_default_unchanged_and_rejects_invalid_mode():
    torch.manual_seed(0)
    w = torch.randn(8, 64, dtype=torch.bfloat16)
    p0, s0 = quantize_mxfp4(w, MXFP4_GROUP_SIZE)
    p1, s1 = quantize_mxfp4(w, MXFP4_GROUP_SIZE, rounding="rtn")
    assert torch.equal(p0, p1)
    assert torch.equal(s0, s1)
    with pytest.raises(ValueError, match="MXFP4 rounding"):
        quantize_mxfp4(w, MXFP4_GROUP_SIZE, rounding="bad")


def test_sr_deterministic_seed_step_independence_and_zero_canonicalization():
    torch.manual_seed(1)
    # Include tiny negative values near 0 that round to 0 under E2M1.
    w = torch.randn(16, 64, dtype=torch.float32) * 0.05
    w[:, :8] = -1e-7

    p1, s1, d1 = quantize_mxfp4_sr_with_dequant(w, base_seed=42, step=1, tensor_name="layer.1.w1.weight", rank=0)
    p2, s2, d2 = quantize_mxfp4_sr_with_dequant(w, base_seed=42, step=1, tensor_name="layer.1.w1.weight", rank=0)
    p3, s3, _ = quantize_mxfp4_sr_with_dequant(w, base_seed=42, step=2, tensor_name="layer.1.w1.weight", rank=0)

    assert torch.equal(p1, p2)
    assert torch.equal(s1, s2)
    assert torch.equal(d1, d2)
    assert not torch.equal(p1, p3)
    assert mxfp4_step_seed(base_seed=42, step=1, tensor_name="a", rank=0) != mxfp4_step_seed(
        base_seed=42, step=2, tensor_name="a", rank=0
    )

    nibbles = _unpack_nibbles(p1)
    assert int((nibbles == 0x8).sum().item()) == 0, "SR must canonicalize -0.0 (0x8) to +0.0 (0x0)"


def test_sr_unbiased_expectation():
    # Single block with known scale = 1.0 (amax = 6.0) and interior values between E2M1 levels.
    base = torch.tensor([6.0] + [1.25] * 15 + [-2.75] * 16, dtype=torch.float32)
    n_trials = 4096
    batch = base.unsqueeze(0).expand(n_trials, -1).contiguous()
    gen = torch.Generator(device="cpu").manual_seed(12345)
    packed, scale = quantize_mxfp4(batch, MXFP4_GROUP_SIZE, rounding="sr", generator=gen, bf16_amax_hysteresis=False)
    deq = dequantize_mxfp4(packed, scale, MXFP4_GROUP_SIZE).float()
    mean_err = (deq.mean(dim=0) - base).abs().max().item()
    assert mean_err < 0.04, f"expected unbiased SR mean error < 0.04, got {mean_err}"


def test_sr_bf16_amax_hysteresis_prevents_scale_doubling():
    # Block max sits right on 6.0 * 1.0; adding 1e-6 in FP32 should NOT double the E8M0 scale under BF16 hysteresis.
    base = torch.full((4, 32), 1.0, dtype=torch.float32)
    base[:, 0] = 6.0
    perturbed = base.clone()
    perturbed[:, 0] = 6.0 + 1e-6

    _, s_base = quantize_mxfp4(base, MXFP4_GROUP_SIZE, rounding="rtn")
    _, s_no_hyst = quantize_mxfp4(perturbed, MXFP4_GROUP_SIZE, rounding="sr", bf16_amax_hysteresis=False)
    _, s_hyst = quantize_mxfp4(perturbed, MXFP4_GROUP_SIZE, rounding="sr", bf16_amax_hysteresis=True)

    assert (s_no_hyst > s_base).all(), "without hysteresis 6.0 + 1e-6 doubles the E8M0 scale"
    assert torch.equal(s_hyst, s_base), "with BF16-amax hysteresis 6.0 + 1e-6 preserves the E8M0 scale"


def test_sr_dequant_is_exact_on_grid_for_qat_and_export():
    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.float32)
    packed_sr, scale_sr, deq_bf16 = quantize_mxfp4_sr_with_dequant(
        w, base_seed=42, step=3, tensor_name="layer.1.w2.weight", rank=0
    )
    # QAT round-trip must be bit-for-bit idempotent on deq_bf16.
    rt = mxfp4_round_trip(deq_bf16)
    assert torch.equal(rt, deq_bf16)
    # Raw export with canonicalize_neg_zero=True must reconstruct identical BF16 values (zero QAT-vs-export L2 gap).
    packed_exp, scale_exp = quantize_mxfp4(deq_bf16, MXFP4_GROUP_SIZE, canonicalize_neg_zero=True)
    deq_exp = dequantize_mxfp4_lut(packed_exp, scale_exp, MXFP4_GROUP_SIZE)
    assert torch.equal(deq_exp, deq_bf16)
    assert int((_unpack_nibbles(packed_exp) == 0x8).sum().item()) == 0
    # When scales did not shrink (typical case), packed codes also match.
    same_scale = scale_exp == scale_sr
    if same_scale.any():
        assert torch.equal(dequantize_mxfp4(packed_sr, scale_sr, MXFP4_GROUP_SIZE), deq_exp)


class _DummyExpertModule(torch.nn.Module):
    def __init__(self, w1_init: torch.Tensor, w2_init: torch.Tensor):
        super().__init__()
        # Register under decoder.layers.1.mlp.experts.trainable.linear_fc{1,2}.weight0
        self.decoder = torch.nn.Module()
        layer = torch.nn.Module()
        mlp = torch.nn.Module()
        experts = torch.nn.Module()
        trainable = torch.nn.Module()
        fc1 = torch.nn.Module()
        fc2 = torch.nn.Module()
        fc1.register_parameter("weight0", torch.nn.Parameter(w1_init.clone()))
        fc2.register_parameter("weight0", torch.nn.Parameter(w2_init.clone()))
        trainable.linear_fc1 = fc1
        trainable.linear_fc2 = fc2
        experts.trainable = trainable
        mlp.experts = experts
        layer.mlp = mlp
        self.decoder.layers = torch.nn.ModuleList([torch.nn.Module(), layer])


def test_apply_mxfp4_sr_after_step_unfreezes_low_lr_qat_and_export():
    torch.manual_seed(11)
    # Start exactly on the MXFP4 grid, then apply a tiny lr=1e-5 FP32 update (0% changed under RTN).
    w1_grid = mxfp4_round_trip(torch.randn(128, 256, dtype=torch.bfloat16))
    w2_grid = mxfp4_round_trip(torch.randn(64, 256, dtype=torch.bfloat16))
    model = _DummyExpertModule(w1_grid, w2_grid)
    params = [
        model.decoder.layers[1].mlp.experts.trainable.linear_fc1.weight0,
        model.decoder.layers[1].mlp.experts.trainable.linear_fc2.weight0,
    ]
    # Perturb FP32 masters by 1e-4 (below BF16 ULP for |w| >= 0.02 and below MXFP4 half-step).
    delta = 1e-5
    fp32_masters = [p.detach().float() + delta * torch.sign(torch.randn_like(p, dtype=torch.float32)) for p in params]
    # Verify RTN on BF16-casted tiny update stays 100% frozen (values unchanged).
    p_rtn0, s_rtn0 = quantize_mxfp4(w1_grid, MXFP4_GROUP_SIZE)
    p_rtn1, s_rtn1 = quantize_mxfp4(fp32_masters[0].to(torch.bfloat16), MXFP4_GROUP_SIZE)
    assert torch.equal(
        dequantize_mxfp4(p_rtn0, s_rtn0, MXFP4_GROUP_SIZE), dequantize_mxfp4(p_rtn1, s_rtn1, MXFP4_GROUP_SIZE)
    )

    opt = SimpleNamespace(
        model_float16_groups=[params],
        shard_fp32_from_float16_groups=[fp32_masters],
    )
    args = SimpleNamespace(
        mxfp4_rounding="sr",
        mxfp4_sr_scope="qat_and_export",
        backend=SimpleNamespace(seed=42),
    )
    processed = apply_mxfp4_sr_after_step(args, [model], opt, rollout_id=0, step_id=0)
    assert processed == 2
    assert get_mxfp4_sr_export_cache() == {}
    # Parameters updated onto exact MXFP4 grid and moved away from frozen initial grid.
    assert not torch.equal(params[0].data, w1_grid)
    assert torch.equal(mxfp4_round_trip(params[0].data), params[0].data)
    assert torch.equal(mxfp4_round_trip(params[1].data), params[1].data)


def test_apply_mxfp4_sr_after_step_export_only_uses_cache():
    clear_mxfp4_sr_export_cache()
    torch.manual_seed(19)
    w1_grid = mxfp4_round_trip(torch.randn(16, 64, dtype=torch.bfloat16))
    w2_grid = mxfp4_round_trip(torch.randn(8, 64, dtype=torch.bfloat16))
    model = _DummyExpertModule(w1_grid, w2_grid)
    params = [
        model.decoder.layers[1].mlp.experts.trainable.linear_fc1.weight0,
        model.decoder.layers[1].mlp.experts.trainable.linear_fc2.weight0,
    ]
    fp32_masters = [p.detach().float() + 5e-4 for p in params]
    opt = SimpleNamespace(
        model_float16_groups=[params],
        shard_fp32_from_float16_groups=[fp32_masters],
    )
    args = SimpleNamespace(
        mxfp4_rounding="sr",
        mxfp4_sr_scope="export_only",
        backend=SimpleNamespace(seed=42),
    )
    processed = apply_mxfp4_sr_after_step(args, [model], opt, rollout_id=0, step_id=1)
    assert processed == 2
    # Model BF16 params remain untouched in export_only mode.
    assert torch.equal(params[0].data, w1_grid)
    cache = get_mxfp4_sr_export_cache()
    w1_name = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight"
    w3_name = "language_model.model.layers.1.block_sparse_moe.experts.0.w3.weight"
    w2_name = "language_model.model.layers.1.block_sparse_moe.experts.0.w2.weight"
    assert set(cache.keys()) == {w1_name, w3_name, w2_name}

    qcfg = {
        "format": "mxfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "weights": {
                    "group_size": 32,
                    "symmetric": True,
                    "type": "float",
                    "num_bits": 4,
                    "scale_dtype": "torch.uint8",
                }
            }
        },
    }
    quantize_params_compressed_tensors = _load_quantizer_compressed_tensors()
    exported = dict(
        quantize_params_compressed_tensors(
            [(w2_name, params[1].data)],
            qcfg,
            {w2_name.removesuffix(".weight")},
            mxfp4_rounding="sr",
            mxfp4_sr_scope="export_only",
        )
    )
    assert torch.equal(exported[w2_name.replace(".weight", ".weight_packed")], cache[w2_name][0])
    assert torch.equal(exported[w2_name.replace(".weight", ".weight_scale")], cache[w2_name][1])
    clear_mxfp4_sr_export_cache()


def test_validate_mxfp4_rounding_args():
    from miles.utils.arguments import validate_mxfp4_rounding_args

    base = dict(
        mxfp4_rounding="sr",
        mxfp4_sr_scope="qat_and_export",
        train_backend="megatron",
        megatron_to_hf_mode="raw",
        bf16=True,
        fp16=False,
        use_precision_aware_optimizer=False,
        main_params_dtype="fp32",
        fp8_param_gather=False,
        lora_rank=0,
        lora_adapter_path=None,
        routed_expert_qat="mxfp4",
    )
    validate_mxfp4_rounding_args(SimpleNamespace(**base))
    validate_mxfp4_rounding_args(SimpleNamespace(**{**base, "mxfp4_rounding": "rtn", "routed_expert_qat": None}))
    validate_mxfp4_rounding_args(
        SimpleNamespace(**{**base, "mxfp4_sr_scope": "export_only", "routed_expert_qat": None})
    )
    with pytest.raises(ValueError, match="requires --routed-expert-qat mxfp4"):
        validate_mxfp4_rounding_args(SimpleNamespace(**{**base, "routed_expert_qat": None}))
    with pytest.raises(ValueError, match="LoRA"):
        validate_mxfp4_rounding_args(SimpleNamespace(**{**base, "lora_rank": 16}))
    with pytest.raises(ValueError, match="raw"):
        validate_mxfp4_rounding_args(SimpleNamespace(**{**base, "megatron_to_hf_mode": "bridge"}))
