from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from miles_plugins.models.deepseek_v4_1 import deepseek_v4_1 as model
from miles_plugins.models.deepseek_v4_1.ops import indexer


def _config():
    return SimpleNamespace(
        num_layers=8,
        csa_compress_ratios=(0, 2, 2, 2, 1, 1, 1, 1),
        v41_kv_source_layer_ids=(1, 4),
        v41_index_source_layer_ids=(1, 3, 4, 6),
        v41_candidate_source_layer_id=4,
        v41_candidate_block_size=2,
        v41_engram_layer_ids=(1, 3),
        v41_image_token_id=None,
        num_residual_streams=4,
        sequence_parallel=True,
        tensor_model_parallel_size=2,
        kv_lora_rank=6,
        dsa_indexer_head_dim=4,
        dsa_indexer_topk=3,
    )


def _packed(boundaries):
    return SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor(boundaries, dtype=torch.int32),
        cu_seqlens_host=boundaries,
        max_seqlen_q=max(b - a for a, b in zip(boundaries, boundaries[1:], strict=False)),
    )


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("layout", ["bshd", "thd", "replay"])
def test_host_header_checkpoint_parity(monkeypatch, compact, verify, layout):
    config = _config()
    monkeypatch.setenv("MILES_DSV41_VERIFY_CARRY_HEADER", str(int(verify)))
    monkeypatch.setattr(indexer, "COMPACT_CANDIDATES", compact)
    monkeypatch.setattr(
        indexer, "indexer_replay_manager", SimpleNamespace(enabled=layout == "replay", stage="replay_backward")
    )
    # CP rank 1 owns [20,40). The first segment is wider than either local segment.
    # THD drops both odd tails. Replay selects the sample and padding as one stream.
    if layout == "thd":
        params, b, groups, width = _packed((0, 19, 30, 40)), 1, 19, 11
    elif layout == "replay":
        params, b, groups, width = _packed((0, 37, 40)), 1, 19, 40
    else:
        params, b, groups, width = None, 2, 20, 40
    s = 10
    rng = torch.Generator().manual_seed(125)
    rt = model.V41Runtime()

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.bfloat16)

    def forbidden(*args, **kwargs):
        pytest.fail("synchronous host read in carry processing")

    def roundtrip(layer):
        plan = model.V41IdsOnlyPlan if layer == -1 else model.V41CarryPlan(config, layer)
        base = rand(s, b, 8)
        pre = rand(s, b, 4).float()
        latent = rand(b, groups if layer < 4 else 40, 6)
        ids = torch.arange(b * 20).reshape(b, 20) + 80000
        topk = torch.randint(-1, 19, (b, 20, 3), generator=rng)
        keys = rand(b, latent.size(1), 4)
        blocks = torch.rand(b, 20, (width + 1) // 2, generator=rng) > 0.5
        candidates = indexer._pack_block_mask(blocks) if compact else blocks.repeat_interleave(2, dim=-1)[..., :width]
        seen = []

        def run(use_checkpoint):
            h, p, z = [t.clone().requires_grad_() for t in (base, pre, latent)]
            rt.reset()
            rt.pre = p if layer >= 0 else None
            rt.input_ids, rt.topk, rt.candidates = ids, topk, candidates
            rt.latent = {k: z for k in plan.latent_keys}
            rt.index_k = {k: keys for k in plan.index_k_keys}
            packed = model.v41_pack_carry(h, rt, plan)

            def decode(x):
                header = model.v41_carry_header(
                    config, plan, *x.shape[:2], cp_rank=1, cp_size=2, packed_seq_params=params
                )
                restored = model.v41_unpack_carry(x, rt, 8, header)
                assert torch.equal(restored, base)
                if plan.input_ids:
                    assert torch.equal(rt.input_ids, ids)
                if plan.topk:
                    assert torch.equal(rt.topk, topk)
                if plan.candidates:
                    assert torch.equal(rt.candidates, candidates)
                for k in plan.index_k_keys:
                    assert torch.equal(rt.index_k[k], keys)
                value = restored.float().square().sum()
                if layer >= 0:
                    assert torch.equal(rt.pre, pre)
                    value = value + rt.pre.square().sum()
                for k in plan.latent_keys:
                    assert torch.equal(rt.latent[k], latent)
                    value = value + rt.latent[k].float().square().sum()
                seen.append(torch.is_grad_enabled())
                return value

            out = checkpoint(decode, packed, use_reentrant=True) if use_checkpoint else decode(packed)
            return out, [h, p, z]

        expected, ref_leaves = run(False)
        actual, leaves = run(True)
        return actual, leaves, expected, ref_leaves, seen

    monkeypatch.setattr(torch.Tensor, "tolist", forbidden)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    if not verify:
        monkeypatch.setattr(torch.Tensor, "cpu", forbidden)
    # Delay backward until every layer has overwritten the shared runtime.
    results = [roundtrip(layer) for layer in range(-1, 7)]
    for actual, leaves, expected, ref_leaves, seen in reversed(results):
        expected.backward()
        actual.backward()
        assert seen == [True, False, True]
        assert torch.equal(actual, expected)
        for leaf, ref in zip(leaves, ref_leaves, strict=True):
            if ref.grad is None:
                assert leaf.grad is None
            else:
                assert torch.equal(leaf.grad, ref.grad)


def test_carry_verification_detects_corruption(monkeypatch):
    monkeypatch.setenv("MILES_DSV41_VERIFY_CARRY_HEADER", "1")
    config = _config()
    rt = model.V41Runtime()
    rt.input_ids = torch.arange(4).reshape(1, 4)
    hidden = torch.ones(2, 1, 8, dtype=torch.bfloat16)
    plan = model.V41IdsOnlyPlan
    packed = model.v41_pack_carry(hidden, rt, plan)
    header = model.v41_carry_header(config, plan, 2, 1, cp_size=1, cp_rank=0, packed_seq_params=None)
    packed[0, 0, 8] = 0
    with pytest.raises(AssertionError, match="carry header mismatch"):
        model.v41_unpack_carry(packed, rt, 8, header)
