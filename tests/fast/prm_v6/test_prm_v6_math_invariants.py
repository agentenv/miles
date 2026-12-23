"""PRM-V6 math and communication invariants.

Covers:
1. Stage freeze / pre_attn SHA-256 on real Megatron parameter paths (decoder.layers.{l}.*) and on the
   isomorphic test paths (layers.{l}.*), custom mount layouts, per-wave banks, OPD EMA freeze.
2. Hyb1+3 router on packed sequences: zero leakage across document boundaries.
3. CausalMeanCenterer EMA freeze, h_{l-2} zero gradient, soft caps finite on empty masks / zero inputs.
4. Multi-wave int4_sym_g32 archive merge with missing / truncated / tampered shard detection.
5. EP dispatcher backends (local, simulated multi-rank all-to-all, DeepEP call protocol against a fake
   Buffer) and the dual-stream overlap scheduler (CPU equivalence, stream/event ordering against fake
   streams). Real DeepEP and real CUDA streams need a GPU node and are not exercised here.
"""

import contextlib
import hashlib
import json
import os
import threading

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import miles_plugins.models.kimi_k3.deepep_dual_microbatch as dispatch_mod
from miles_plugins.kernels.mxfp4_transpose_mxfp8 import dequantize_from_mxfp8, quantize_to_mxfp8
from miles_plugins.models.kimi_k3.deepep_dual_microbatch import (
    BACKEND_ALL_TO_ALL,
    BACKEND_DEEP_EP,
    BACKEND_LOCAL,
    DualMicrobatchOverlapScheduler,
    PRMDeepEPHierarchicalDispatcher,
    cast_from_deepep_fp8,
    cast_to_deepep_fp8,
    plan_rank_dispatch,
)
from miles_plugins.models.kimi_k3.prm_v6.freeze_and_cutoff import (
    IsomorphicKimiK31BlockAttnResModel,
    IsomorphicLayer,
    apply_prm_stage_freeze,
    compute_param_sha256,
    compute_pre_attn_sha256,
    configure_prm_v6_trainable_stage,
)
from miles_plugins.models.kimi_k3.prm_v6.peer_swiglu import (
    BlockAttnResCumulativeCap,
    CausalMeanCenterer,
    PeerSwiGLUMemoryTable,
    PRMV6Layer,
    apply_single_layer_softcap,
)
from miles_plugins.models.kimi_k3.prm_v6.pkm_lookahead import PKMLookaheadReader, unit_rms
from miles_plugins.models.kimi_k3.prm_v6.quant_int4_g32 import (
    dequantize_int4_sym_g32,
    export_prm_manifest_and_archive,
    merge_wave_int4_archives,
    normalize_pre_attn_sha256,
    quantize_int4_sym_g32,
)
from miles_plugins.models.kimi_k3.prm_v6.router_hyb13 import Hyb13Router

HIDDEN = 16
GRID = 2
BANKS = 4


# ==============================================================================
# 1. Stage freeze and pre_attn SHA-256 on real Megatron parameter paths
# ==============================================================================


class _MegatronShapedModel(nn.Module):
    """Parameter paths of a Megatron GPTModel: decoder.layers.{l}.{self_attention,input_layernorm,prm_module}."""

    def __init__(self, num_layers: int, mount_layers: tuple[int, ...], first_layer_number: int | None = None) -> None:
        super().__init__()
        table = PeerSwiGLUMemoryTable(total_banks=BANKS, slots_per_bank=GRID * GRID, hidden_size=HIDDEN)
        cap = BlockAttnResCumulativeCap(hidden_size=HIDDEN, block_size=2)
        self.embedding = nn.Embedding(8, HIDDEN)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList()
        for local_idx in range(num_layers):
            layer_idx = local_idx if first_layer_number is None else first_layer_number - 1 + local_idx
            layer = IsomorphicLayer(
                layer_idx=layer_idx,
                hidden_size=HIDDEN,
                is_prm_mounted=layer_idx in mount_layers,
                total_banks=BANKS,
                pkm_heads=2,
                pkm_grid_size=GRID,
                shared_memory_table=table,
                shared_block_cap=cap,
            )
            if first_layer_number is not None:
                layer.layer_number = layer_idx + 1  # Megatron's 1-based global layer number
            self.decoder.layers.append(layer)
        self.output_layer = nn.Linear(HIDDEN, 8, bias=False)


def _trainable(model: nn.Module) -> set[str]:
    return {name for name, param in model.named_parameters() if param.requires_grad}


def _centerers(model: nn.Module) -> list[CausalMeanCenterer]:
    return [module for module in model.modules() if isinstance(module, CausalMeanCenterer)]


def test_freeze_megatron_paths_unfreeze_pre_attn_only_on_mounted_layers():
    # layers 1 and 11 share a "1" prefix: only an exact layer match keeps 10 / 11 frozen
    model = _MegatronShapedModel(num_layers=12, mount_layers=(1, 7))
    apply_prm_stage_freeze(model, "wave1_polish", active_banks=[0, 2])
    trainable = _trainable(model)

    pre_attn = {name for name in trainable if ".self_attention." in name or ".input_layernorm." in name}
    assert pre_attn == {
        "decoder.layers.1.self_attention.weight",
        "decoder.layers.1.input_layernorm.weight",
        "decoder.layers.7.self_attention.weight",
        "decoder.layers.7.input_layernorm.weight",
    }
    # BlockAttnRes projections, MLP, embedding and head stay frozen everywhere
    assert not any("self_attention_res" in name or ".mlp" in name for name in trainable)
    assert "embedding.weight" not in trainable and "output_layer.weight" not in trainable
    # reader and exactly the active banks train (the shared table registers under the first mounted layer)
    assert "decoder.layers.1.prm_module.reader.q_proj.weight" in trainable
    assert "decoder.layers.7.prm_module.reader.k1" in trainable
    bank_names = {name for name in trainable if ".memory_table.banks." in name}
    assert bank_names == {f"decoder.layers.1.prm_module.memory_table.banks.{b}.{p}" for b in (0, 2) for p in "uv"}


def test_freeze_stage_matrix_on_megatron_and_isomorphic_paths():
    megatron = _MegatronShapedModel(num_layers=4, mount_layers=(2, 3))
    isomorphic = IsomorphicKimiK31BlockAttnResModel(
        hidden_size=HIDDEN, num_layers=4, prm_mount_layers=(2, 3), total_banks=BANKS, pkm_grid_size=GRID
    )
    for model, prefix in ((megatron, "decoder.layers"), (isomorphic, "layers")):
        for stage, pre_attn_trainable in (
            ("fill", False),
            ("wave1_polish", True),
            ("wave2_4_cpt", False),
            ("wave1_opd", True),
            ("wave2_4_opd", False),
        ):
            apply_prm_stage_freeze(model, stage, active_banks=torch.tensor([1]))
            trainable = _trainable(model)
            for layer_idx in (2, 3):
                assert (f"{prefix}.{layer_idx}.self_attention.weight" in trainable) == pre_attn_trainable, stage
                assert (f"{prefix}.{layer_idx}.input_layernorm.weight" in trainable) == pre_attn_trainable, stage
            assert f"{prefix}.0.self_attention.weight" not in trainable
            # scheme A: the dense Reader trains in Wave 1 Fill / Polish only; OPD and Waves 2-4 run on the seal
            reader_trainable = stage in ("fill", "wave1_polish")
            assert (f"{prefix}.2.prm_module.reader.gamma" in trainable) == reader_trainable, stage
            assert all(c.freeze_ema == (not reader_trainable) for c in _centerers(model)), stage
            assert {name.split("banks.")[1][0] for name in trainable if "banks." in name} == {"1"}, stage


def test_freeze_custom_mount_layers_and_validation():
    model = _MegatronShapedModel(num_layers=6, mount_layers=(2, 3, 5))
    # a wave that polishes a subset of the mounted layers
    apply_prm_stage_freeze(model, "wave1_polish", mount_layers=[3, 5])
    trainable = _trainable(model)
    assert "decoder.layers.3.self_attention.weight" in trainable
    assert "decoder.layers.5.self_attention.weight" in trainable
    assert "decoder.layers.2.self_attention.weight" not in trainable
    # active_banks None trains every bank
    assert len({name for name in trainable if "banks." in name}) == 2 * BANKS

    with pytest.raises(ValueError, match="no prm_module"):
        apply_prm_stage_freeze(model, "wave1_polish", mount_layers=[1, 3])
    with pytest.raises(ValueError, match="exist in the model"):
        apply_prm_stage_freeze(model, "wave1_polish", mount_layers=[40])
    with pytest.raises(ValueError, match="out of range"):
        apply_prm_stage_freeze(model, "fill", active_banks=[BANKS])
    with pytest.raises(ValueError, match="Unknown PRM-V6 training stage"):
        apply_prm_stage_freeze(model, "wave9")


@pytest.mark.parametrize(
    ("num_layers", "mount_layers"),
    [
        (93, (27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87)),
        (16, (4, 6, 8, 10, 12, 14)),
        (4, (2, 3)),
    ],
)
def test_freeze_mount_layouts_93l_16l_4l(num_layers, mount_layers):
    model = _MegatronShapedModel(num_layers=num_layers, mount_layers=mount_layers)
    for explicit in (None, mount_layers):
        configure_prm_v6_trainable_stage(model, "wave1_polish", active_bank_ids=[0], mount_layers=explicit)
        unfrozen = {int(name.split(".")[2]) for name in _trainable(model) if name.endswith(".self_attention.weight")}
        assert unfrozen == set(mount_layers)
        assert set(compute_pre_attn_sha256(model, explicit)) == {
            f"decoder.layers.{layer_idx}.{child}.weight"
            for layer_idx in mount_layers
            for child in ("self_attention", "input_layernorm")
        }


def test_freeze_uses_global_layer_number_not_local_position():
    # a PP stage holding global layers 2..5 at local positions 0..3
    model = _MegatronShapedModel(num_layers=4, mount_layers=(3, 5), first_layer_number=3)
    apply_prm_stage_freeze(model, "wave1_polish", mount_layers=[3, 5])
    unfrozen = {name for name in _trainable(model) if name.endswith(".self_attention.weight")}
    assert unfrozen == {"decoder.layers.1.self_attention.weight", "decoder.layers.3.self_attention.weight"}


def test_opd_and_wave2_4_stages_freeze_every_centerer_ema_and_the_reader():
    model = _MegatronShapedModel(num_layers=4, mount_layers=(2, 3))
    assert len(_centerers(model)) == 2

    for stage in ("fill", "wave1_polish"):
        apply_prm_stage_freeze(model, stage, active_banks=[0])
        assert not any(centerer.freeze_ema for centerer in _centerers(model))
        assert "decoder.layers.2.prm_module.reader.q_proj.weight" in _trainable(model)

    # scheme A: the Reader and the EMA are part of the Wave-1 seal; freeze_mem_dense_opd no longer decides it
    for stage in ("wave1_opd", "wave2_4_opd", "wave2_4_cpt"):
        for freeze_mem_dense_opd in (True, False):
            for centerer in _centerers(model):
                centerer.freeze_ema = False
            apply_prm_stage_freeze(model, stage, active_banks=[0], freeze_mem_dense_opd=freeze_mem_dense_opd)
            assert all(centerer.freeze_ema for centerer in _centerers(model)), stage
            assert not any(".reader." in name for name in _trainable(model)), stage

    # the frozen EMA does not move on a post-forward step
    before = [centerer.ema_mean.clone() for centerer in _centerers(model)]
    for centerer in _centerers(model):
        centerer.step_ema(torch.randn(5, HIDDEN), torch.ones(5, dtype=torch.bool))
    assert all(torch.equal(b, c.ema_mean) for b, c in zip(before, _centerers(model), strict=True))


def test_pre_attn_sha256_detects_tampering_and_handles_bf16():
    model = _MegatronShapedModel(num_layers=4, mount_layers=(2, 3)).to(torch.bfloat16)
    sealed = compute_pre_attn_sha256(model)
    assert set(sealed) == {
        f"decoder.layers.{layer_idx}.{child}.weight"
        for layer_idx in (2, 3)
        for child in ("self_attention", "input_layernorm")
    }
    assert compute_pre_attn_sha256(model) == sealed

    with torch.no_grad():
        model.decoder.layers[3].self_attention.weight[0, 0] += 0.5
        model.decoder.layers[0].self_attention.weight[0, 0] += 0.5  # not mounted: outside the seal
        model.decoder.layers[2].self_attention_res_proj.weight[0, 0] += 0.5  # BlockAttnRes: outside the seal
    current = compute_pre_attn_sha256(model)
    changed = {name for name in sealed if sealed[name] != current[name]}
    assert changed == {"decoder.layers.3.self_attention.weight"}


class _Wrapper(nn.Module):
    """Holds the wrapped model as ``.module``, like DistributedDataParallel and Megatron's Float16Module."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module


def test_freeze_and_seal_see_through_ddp_plus_float16_double_wrapping():
    model = _MegatronShapedModel(num_layers=12, mount_layers=(1, 7))
    single = _Wrapper(model)
    double = _Wrapper(single)  # DDP(Float16Module(GPTModel)): "module.module.decoder.layers.N"
    assert any(name.startswith("module.module.decoder.layers.") for name, _ in double.named_parameters())

    for explicit in (None, [1, 7]):
        for param in double.parameters():
            param.requires_grad = False
        apply_prm_stage_freeze(double, "wave1_polish", mount_layers=explicit, active_banks=[0, 2])
        trainable = _trainable(double)
        assert {name for name in trainable if ".self_attention." in name or ".input_layernorm." in name} == {
            f"module.module.decoder.layers.{layer_idx}.{child}.weight"
            for layer_idx in (1, 7)
            for child in ("self_attention", "input_layernorm")
        }
        assert {name for name in trainable if ".memory_table.banks." in name} == {
            f"module.module.decoder.layers.1.prm_module.memory_table.banks.{b}.{p}" for b in (0, 2) for p in "uv"
        }
        # the same parameter objects are unfrozen whichever wrapper level is frozen
        assert _trainable(model) == {name.removeprefix("module.module.") for name in trainable}

        # the seal of one underlying model is identical bare, DDP-wrapped and double-wrapped
        sealed = compute_pre_attn_sha256(model, explicit)
        assert set(sealed) == {
            f"decoder.layers.{layer_idx}.{child}.weight"
            for layer_idx in (1, 7)
            for child in ("self_attention", "input_layernorm")
        }
        assert compute_pre_attn_sha256(single, explicit) == sealed
        assert compute_pre_attn_sha256(double, explicit) == sealed

    # tampering under the double wrapper is still caught, under the canonical name
    with torch.no_grad():
        double.module.module.decoder.layers[7].input_layernorm.weight[0] += 0.25
    current = compute_pre_attn_sha256(double)
    assert {name for name in sealed if sealed[name] != current[name]} == {"decoder.layers.7.input_layernorm.weight"}


def test_freeze_and_seal_refuse_a_model_without_mounted_layers():
    unmounted = _MegatronShapedModel(num_layers=4, mount_layers=())

    class _UnknownLayout(nn.Module):  # mounted layers exist, but under a path the layer pattern does not know
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _MegatronShapedModel(num_layers=4, mount_layers=(2, 3))

    for model in (unmounted, _Wrapper(_Wrapper(unmounted)), _UnknownLayout()):
        before = _trainable(model)
        assert before  # everything trainable: a raise must leave requires_grad untouched
        with pytest.raises(ValueError, match="No PRM-mounted transformer layer"):
            compute_pre_attn_sha256(model)
        for stage in ("fill", "wave1_polish", "wave2_4_cpt", "wave1_opd", "wave2_4_opd"):
            with pytest.raises(ValueError, match="No PRM-mounted transformer layer"):
                apply_prm_stage_freeze(model, stage)
        with pytest.raises(ValueError, match="No PRM-mounted transformer layer"):
            configure_prm_v6_trainable_stage(model, "wave1_polish")
        assert _trainable(model) == before


def test_param_sha256_is_the_raw_byte_digest():
    param = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert compute_param_sha256(param) == hashlib.sha256(param.numpy().tobytes()).hexdigest()
    assert len(compute_param_sha256(torch.tensor(1.5, dtype=torch.bfloat16))) == 64


# ==============================================================================
# 2. Router: packed documents never leak across cu_seqlens
# ==============================================================================


def _router(turn_window: int = 2048) -> Hyb13Router:
    torch.manual_seed(7)
    router = Hyb13Router(hidden_size=HIDDEN, total_banks=32, top_m=4, turn_window=turn_window)
    router.centroids.copy_(F.normalize(torch.randn(32, HIDDEN), dim=-1))
    router.softwhite_mean.copy_(0.1 * torch.randn(HIDDEN))
    return router


def _packed_docs(doc_lens: list[int], prefix_lens: list[int], turn_len: int):
    """Random documents with (start, end, anchor_end) turns; returns per-document and packed views."""
    docs = []
    offset = 0
    for doc_len, prefix_len in zip(doc_lens, prefix_lens, strict=True):
        hidden = torch.randn(doc_len, HIDDEN)
        turns = [(0, prefix_len)] if prefix_len else []
        start = prefix_len
        while start < doc_len:
            end = min(doc_len, start + turn_len)
            turns.append((start, end, start + max(1, (end - start) // 2)))
            start = end
        docs.append({"hidden": hidden, "turns": turns, "prefix": prefix_len, "offset": offset, "len": doc_len})
        offset += doc_len
    packed_hidden = torch.cat([doc["hidden"] for doc in docs])
    packed_turns = [tuple(position + doc["offset"] for position in turn) for doc in docs for turn in doc["turns"]]
    cu_seqlens = [0] + [doc["offset"] + doc["len"] for doc in docs]
    return docs, packed_hidden, packed_turns, cu_seqlens


@pytest.mark.parametrize("packed_len", [8192, 16384])
def test_router_packed_matches_per_document_routing(packed_len):
    torch.manual_seed(packed_len)
    router = _router()
    doc_lens = [packed_len // 2, packed_len // 8, packed_len - packed_len // 2 - packed_len // 8]
    prefix_lens = [300, 0, 700]
    docs, packed_hidden, packed_turns, cu_seqlens = _packed_docs(doc_lens, prefix_lens, turn_len=3000)

    turn_banks, token_banks, mask = router.route_turns(
        packed_hidden, packed_turns, system_prefix_len=prefix_lens, cu_seqlens=cu_seqlens
    )

    turn_cursor = 0
    for doc in docs:
        solo_turn_banks, solo_token_banks, solo_mask = router.route_turns(
            doc["hidden"], doc["turns"], system_prefix_len=doc["prefix"]
        )
        span = slice(doc["offset"], doc["offset"] + doc["len"])
        assert torch.equal(turn_banks[turn_cursor : turn_cursor + len(doc["turns"])], solo_turn_banks)
        assert torch.equal(token_banks[span], solo_token_banks)
        assert torch.equal(mask[span], solo_mask)
        # every document's own [System + Tools] prefix is PRM-off; of each turn only the tokens after its anchor
        # are on (its banks are pooled from the anchor, so an active token never reads itself or a later token)
        assert not mask[doc["offset"] : doc["offset"] + doc["prefix"]].any()
        expected = torch.zeros(doc["len"], dtype=torch.bool)
        for turn in doc["turns"]:
            if len(turn) == 3:
                expected[turn[2] : turn[1]] = True
        assert torch.equal(mask[span], expected)
        turn_cursor += len(doc["turns"])

    # the same layout given as doc_boundaries / a tensor cu_seqlens / one shared prefix length
    boundaries = list(zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True))
    by_boundaries = router.route_turns(
        packed_hidden, packed_turns, system_prefix_len=torch.tensor(prefix_lens), doc_boundaries=boundaries
    )
    assert torch.equal(by_boundaries[0], turn_banks) and torch.equal(by_boundaries[2], mask)


def test_router_anchor_turns_are_strictly_causal_and_legacy_turns_unchanged():
    torch.manual_seed(13)
    router = _router(turn_window=2048)
    _, hidden, turns, cu_seqlens = _packed_docs([1200, 900], [100, 0], turn_len=300)
    prefix_lens = [100, 0]
    base = router.route_turns(hidden, turns, system_prefix_len=prefix_lens, cu_seqlens=cu_seqlens)
    causal = [turn for turn in turns if len(turn) == 3]
    assert causal
    for turn_start, turn_end, anchor_end in causal:
        # an active token's banks come from tokens before it: rewriting the turn from its anchor on changes nothing
        future = hidden.clone()
        future[anchor_end:turn_end] = 50.0 * torch.randn(turn_end - anchor_end, HIDDEN)
        out = router.route_turns(future, turns, system_prefix_len=prefix_lens, cu_seqlens=cu_seqlens)
        for got, expected in zip(out, base, strict=True):
            assert torch.equal(got, expected)
        assert not base[2][turn_start:anchor_end].any() and base[2][anchor_end:turn_end].all()
        # the anchor itself is what the turn is routed from
        anchor = hidden.clone()
        anchor[turn_start:anchor_end] = 50.0 * torch.randn(anchor_end - turn_start, HIDDEN)
        rerouted = router.route_turns(anchor, turns, system_prefix_len=prefix_lens, cu_seqlens=cu_seqlens)
        assert not torch.equal(rerouted[1][anchor_end:turn_end], base[1][anchor_end:turn_end])

    # a legacy 2-tuple turn keeps pooling and activating its whole content
    legacy = [turn[:2] for turn in turns]
    legacy_out = router.route_turns(hidden, legacy, system_prefix_len=prefix_lens, cu_seqlens=cu_seqlens)
    assert legacy_out[2][100:1200].all() and legacy_out[2][1200:].all() and not legacy_out[2][:100].any()
    # an anchor at turn_end pools the whole turn and therefore activates none of it
    whole = [(*turn[:2], turn[1]) for turn in turns]
    assert not router.route_turns(hidden, whole, system_prefix_len=prefix_lens, cu_seqlens=cu_seqlens)[2].any()


def test_router_perturbing_one_document_never_changes_another():
    torch.manual_seed(11)
    router = _router(turn_window=2048)
    docs, packed_hidden, packed_turns, cu_seqlens = _packed_docs([4096, 4096], [128, 256], turn_len=1500)
    base = router.route_turns(packed_hidden, packed_turns, system_prefix_len=[128, 256], cu_seqlens=cu_seqlens)

    num_turns_doc0 = len(docs[0]["turns"])
    for changed_doc, kept_tokens, kept_turns in (
        (0, slice(4096, 8192), slice(num_turns_doc0, None)),
        (1, slice(0, 4096), slice(0, num_turns_doc0)),
    ):
        perturbed = packed_hidden.clone()
        changed = slice(cu_seqlens[changed_doc], cu_seqlens[changed_doc + 1])
        perturbed[changed] = 50.0 * torch.randn(4096, HIDDEN)
        out = router.route_turns(perturbed, packed_turns, system_prefix_len=[128, 256], cu_seqlens=cu_seqlens)
        assert torch.equal(out[0][kept_turns], base[0][kept_turns])
        assert torch.equal(out[1][kept_tokens], base[1][kept_tokens])
        assert torch.equal(out[2], base[2])
        assert not torch.equal(out[0], base[0])  # the perturbation is large enough to re-route its own document


def test_router_pooling_window_stops_at_the_turn_content_start():
    router = _router(turn_window=2048)
    torch.manual_seed(3)
    # document 1 starts at 3000; its single turn has only 500 content tokens after a 100-token prefix
    hidden = torch.randn(3600, HIDDEN)
    turns = [(0, 3000), (3100, 3600)]
    kwargs = dict(system_prefix_len=[0, 100], cu_seqlens=[0, 3000, 3600])
    base = router.route_turns(hidden, turns, **kwargs)

    # the 2048-token window reaches 1548 tokens before the content start: none of them may be read
    outside = hidden.clone()
    outside[:3100] = 50.0 * torch.randn(3100, HIDDEN)
    assert torch.equal(router.route_turns(outside, turns, **kwargs)[0][1], base[0][1])

    # tokens older than the window inside a long turn are not pooled either
    long_turn = [(0, 3000)]
    base_long = router.route_turns(hidden, long_turn, cu_seqlens=[0, 3000, 3600])
    older = hidden.clone()
    older[: 3000 - 2048] = 50.0 * torch.randn(3000 - 2048, HIDDEN)
    assert torch.equal(router.route_turns(older, long_turn, cu_seqlens=[0, 3000, 3600])[0], base_long[0])
    inside = hidden.clone()
    inside[3000 - 2048 : 3000] = 50.0 * torch.randn(2048, HIDDEN)
    assert not torch.equal(router.route_turns(inside, long_turn, cu_seqlens=[0, 3000, 3600])[0], base_long[0])


def test_router_idf_pooling_reads_only_its_document_tokens():
    router = _router()
    router.idf_weights = torch.rand(100) + 0.5
    torch.manual_seed(5)
    hidden = torch.randn(600, HIDDEN)
    token_ids = torch.randint(0, 100, (600,))
    turns = [(0, 300), (300, 600)]
    base = router.route_turns(hidden, turns, token_ids=token_ids, cu_seqlens=[0, 300, 600])
    other_ids = token_ids.clone()
    other_ids[:300] = torch.randint(0, 100, (300,))
    out = router.route_turns(hidden, turns, token_ids=other_ids, cu_seqlens=[0, 300, 600])
    assert torch.equal(out[0][1], base[0][1])


def test_router_rejects_turns_crossing_document_boundaries_and_bad_layouts():
    router = _router()
    hidden = torch.randn(100, HIDDEN)
    with pytest.raises(ValueError, match="single packed document"):
        router.route_turns(hidden, [(30, 70)], cu_seqlens=[0, 50, 100])
    with pytest.raises(ValueError, match="single packed document"):
        router.route_turns(hidden, [(90, 100)], cu_seqlens=[0, 50, 80])  # turn in the packing pad
    with pytest.raises(ValueError, match="anchor_end"):
        router.route_turns(hidden, [(10, 40, 60)], cu_seqlens=[0, 50, 100])
    with pytest.raises(ValueError, match="not both"):
        router.route_turns(hidden, [(0, 50)], cu_seqlens=[0, 50], doc_boundaries=[(0, 50)])
    with pytest.raises(ValueError, match="cu_seqlens must be"):
        router.route_turns(hidden, [(0, 50)], cu_seqlens=[10, 50])
    with pytest.raises(ValueError, match="ordered, non-overlapping"):
        router.route_turns(hidden, [(0, 50)], doc_boundaries=[(0, 60), (50, 100)])
    with pytest.raises(ValueError, match="ordered, non-overlapping"):
        router.route_turns(hidden, [(0, 50)], cu_seqlens=[0, 50, 120])
    with pytest.raises(ValueError, match="2 system prefix lengths for 1 documents"):
        router.route_turns(hidden, [(0, 50)], system_prefix_len=[5, 5], cu_seqlens=[0, 50])
    with pytest.raises(ValueError, match="needs doc_boundaries or cu_seqlens"):
        router.route_turns(hidden, [(0, 50)], system_prefix_len=[5, 5])


def test_router_packing_pad_and_oversized_prefix_stay_inactive():
    router = _router()
    hidden = torch.randn(100, HIDDEN)
    # document 1 is all prefix (prefix longer than the document); tokens 80..99 are packing pad
    turn_banks, token_banks, mask = router.route_turns(
        hidden, [(0, 50), (50, 80)], system_prefix_len=[10, 500], cu_seqlens=[0, 50, 80]
    )
    assert mask[10:50].all() and not mask[:10].any() and not mask[50:].any()
    assert (token_banks[50:] == 0).all()
    assert torch.equal(turn_banks[1], torch.arange(4))  # fully-prefix turn keeps the dummy bank ids


def _wave_router(total_banks: int = 256) -> Hyb13Router:
    torch.manual_seed(11)
    router = Hyb13Router(hidden_size=HIDDEN, total_banks=total_banks, top_m=4, turn_window=2048)
    router.centroids.copy_(F.normalize(torch.randn(total_banks, HIDDEN), dim=-1))
    router.log_priors.copy_(0.1 * torch.randn(total_banks))
    return router


def test_router_allowed_bank_ids_confines_every_bank_to_the_wave():
    router = _wave_router()
    torch.manual_seed(12)
    docs, packed_hidden, packed_turns, cu_seqlens = _packed_docs([900, 400, 1100], [120, 0, 300], turn_len=64)
    kwargs = dict(system_prefix_len=[120, 0, 300], cu_seqlens=cu_seqlens)

    free_turn_banks, _, free_mask = router.route_turns(packed_hidden, packed_turns, **kwargs)
    # the unrestricted router does leave the wave on this data, so the mask below is what confines it
    assert ((free_turn_banks < 64) | (free_turn_banks > 127)).any()

    for allowed in (range(64, 128), torch.arange(64, 128), list(range(127, 63, -1)) + [64]):
        turn_banks, token_banks, mask = router.route_turns(
            packed_hidden, packed_turns, allowed_bank_ids=allowed, **kwargs
        )
        assert turn_banks.shape == (len(packed_turns), 4) and token_banks.shape == (packed_hidden.shape[0], 4)
        # every bank: content turns, prefix-only turns, active tokens and PRM-off tokens alike
        assert int(turn_banks.min()) >= 64 and int(turn_banks.max()) <= 127
        assert int(token_banks.min()) >= 64 and int(token_banks.max()) <= 127
        assert torch.equal(mask, free_mask)  # the wave mask changes banks, never which tokens are active
        assert (turn_banks[:, 1:] > turn_banks[:, :-1]).all()  # top_m distinct banks, sorted ascending

    # each content turn gets exactly the top-m of the wave's own scores
    hs = packed_hidden.float()
    checked = 0
    for turn_idx, turn in enumerate(packed_turns):
        if len(turn) == 2:  # a [System + Tools] prefix turn: placeholder banks, checked by the range above
            continue
        start, _, anchor_end = turn
        pooled = hs[max(start, anchor_end - router.turn_window) : anchor_end].mean(dim=0)
        # SoftWhite, then L2 normalization onto the unit sphere: the scores are cosines plus the balance bias
        whitened = F.normalize(router.softwhite_proj @ (pooled - router.softwhite_mean), p=2, dim=-1)
        scores = router.centroids @ whitened + router.balance_bias
        expected = torch.sort(torch.topk(scores[64:128], k=4).indices + 64).values
        assert torch.equal(turn_banks[turn_idx], expected)
        checked += 1
    assert checked > 20

    # a wave that already contains the unrestricted choice changes nothing
    all_banks = router.route_turns(packed_hidden, packed_turns, allowed_bank_ids=range(256), **kwargs)
    assert torch.equal(all_banks[0], free_turn_banks)

    # each wave of the 4 x 64 schedule stays in its own quarter
    for wave in range(4):
        wave_banks = range(wave * 64, (wave + 1) * 64)
        turn_banks, token_banks, _ = router.route_turns(
            packed_hidden, packed_turns, allowed_bank_ids=wave_banks, **kwargs
        )
        for banks in (turn_banks, token_banks):
            assert int(banks.min()) >= wave_banks.start and int(banks.max()) < wave_banks.stop


def test_router_allowed_bank_ids_validation_and_fit_length_check():
    router = _wave_router()
    hidden = torch.randn(64, HIDDEN)
    turns = [(0, 64)]
    with pytest.raises(ValueError, match="top_m=4"):
        router.route_turns(hidden, turns, allowed_bank_ids=[64, 65, 66])
    with pytest.raises(ValueError, match="top_m=4"):
        router.route_turns(hidden, turns, allowed_bank_ids=[64, 64, 65, 65, 66])  # 3 distinct banks
    with pytest.raises(ValueError, match="top_m=4"):
        router.route_turns(hidden, turns, allowed_bank_ids=[])
    with pytest.raises(ValueError, match=r"outside \[0, 256\)"):
        router.route_turns(hidden, turns, allowed_bank_ids=[64, 65, 66, 256])
    with pytest.raises(ValueError, match=r"outside \[0, 256\)"):
        router.route_turns(hidden, turns, allowed_bank_ids=[-1, 64, 65, 66])
    exact = router.route_turns(hidden, turns, allowed_bank_ids=[70, 3, 200, 131])[0]
    assert exact.tolist() == [[3, 70, 131, 200]]

    # fit no longer truncates silently when the two per-sequence lists disagree in length
    fit_router = Hyb13Router(hidden_size=HIDDEN, total_banks=4, top_m=2)
    with pytest.raises(ValueError, match="zip"):
        fit_router.fit([torch.randn(64, HIDDEN), torch.randn(64, HIDDEN)], [[(0, 32), (32, 64)]])


def test_router_fit_on_packed_sequences_equals_fit_on_separate_documents():
    torch.manual_seed(21)
    docs, packed_hidden, packed_turns, cu_seqlens = _packed_docs([400, 300, 500], [40, 0, 60], turn_len=50)
    separate = Hyb13Router(hidden_size=HIDDEN, total_banks=4, top_m=2, turn_window=32)
    separate.fit(
        [doc["hidden"] for doc in docs],
        [doc["turns"] for doc in docs],
        system_prefix_lens=[doc["prefix"] for doc in docs],
        num_iters=5,
    )
    packed = Hyb13Router(hidden_size=HIDDEN, total_banks=4, top_m=2, turn_window=32)
    packed.fit(
        [packed_hidden], [packed_turns], system_prefix_lens=[[40, 0, 60]], num_iters=5, cu_seqlens_list=[cu_seqlens]
    )
    assert torch.allclose(packed.centroids, separate.centroids, atol=1e-6)
    assert torch.allclose(packed.softwhite_proj, separate.softwhite_proj, atol=1e-6)

    # without the layout, the later documents' prefixes are pooled as content: a different fit
    leaky = Hyb13Router(hidden_size=HIDDEN, total_banks=4, top_m=2, turn_window=32)
    leaky.fit([packed_hidden], [packed_turns], system_prefix_lens=[40], num_iters=5)
    assert not torch.allclose(leaky.softwhite_mean, separate.softwhite_mean, atol=1e-6)


# ==============================================================================
# 3. EMA freeze, h_{l-2} zero gradient, soft caps on empty masks / zero inputs
# ==============================================================================


def test_centerer_frozen_ema_never_moves():
    centerer = CausalMeanCenterer(hidden_size=HIDDEN, decay=0.9)
    raw = torch.randn(6, HIDDEN)
    mask = torch.ones(6, dtype=torch.bool)
    centerer.step_ema(raw, mask)
    snapshot = centerer.ema_mean.clone()
    assert snapshot.abs().sum() > 0

    centerer.freeze_ema = True
    for training in (True, False):
        centerer.train(training)
        centerer.step_ema(raw + 3.0, mask)
        centerer(raw, mask)
        assert torch.equal(centerer.ema_mean, snapshot)


def test_centerer_forward_never_updates_ema_and_empty_mask_step_is_a_no_op():
    centerer = CausalMeanCenterer(hidden_size=HIDDEN, decay=0.9)
    raw = torch.randn(6, HIDDEN)
    for training in (True, False):
        centerer.train(training)
        out = centerer(raw, torch.ones(6, dtype=torch.bool))
        assert torch.equal(centerer.ema_mean, torch.zeros(HIDDEN))
        assert torch.equal(out, raw)
    centerer.train()
    centerer.step_ema(raw, torch.zeros(6, dtype=torch.bool))
    assert torch.equal(centerer.ema_mean, torch.zeros(HIDDEN))
    assert torch.isfinite(centerer.ema_mean).all()


def test_centerer_eval_mode_step_does_not_move_ema():
    centerer = CausalMeanCenterer(hidden_size=HIDDEN, decay=0.9)
    centerer.eval()
    centerer.step_ema(torch.ones(6, HIDDEN), torch.ones(6, dtype=torch.bool))
    assert torch.equal(centerer.ema_mean, torch.zeros(HIDDEN))
    # the same step in train mode does move it, so the eval check above is not vacuous
    centerer.train()
    centerer.step_ema(torch.ones(6, HIDDEN), torch.ones(6, dtype=torch.bool))
    assert torch.allclose(centerer.ema_mean, torch.full((HIDDEN,), 0.1))


def _prm_layer() -> PRMV6Layer:
    torch.manual_seed(13)
    layer = PRMV6Layer(hidden_size=HIDDEN, total_banks=BANKS, pkm_heads=2, pkm_grid_size=4, block_size=12)
    with torch.no_grad():
        for bank in layer.memory_table.banks:
            bank.v.normal_(0.0, 0.5)  # leave the zero-init so the PRM path carries gradient
    return layer


def test_h_prev2_receives_exactly_zero_gradient():
    layer = _prm_layer()
    tokens = 9
    mlp_input = torch.randn(tokens, HIDDEN, requires_grad=True)
    y_mlp = torch.randn(tokens, HIDDEN, requires_grad=True)
    upstream = torch.randn(tokens, HIDDEN, requires_grad=True)
    h_prev2 = upstream * 2.0  # a non-leaf state produced by earlier layers
    h_prev2.retain_grad()
    bank_ids = torch.randint(0, BANKS, (tokens, 2))

    delta = layer(mlp_input, h_prev2, y_mlp, bank_ids, torch.ones(tokens, dtype=torch.bool), layer_idx=27)
    delta.square().sum().backward()

    assert h_prev2.grad is None and upstream.grad is None
    # the addressing itself still trains: reader and the residual-stream input do get gradient
    assert layer.reader.q_proj.weight.grad.abs().sum() > 0
    assert layer.reader.k1.grad.abs().sum() > 0
    assert mlp_input.grad.abs().sum() > 0

    reader = PKMLookaheadReader(hidden_size=HIDDEN, pkm_heads=2, pkm_grid_size=4)
    h = torch.randn(tokens, HIDDEN, requires_grad=True)
    _, weights, _, _ = reader(h, bank_ids)
    assert torch.autograd.grad(weights.square().sum(), h, allow_unused=True)[0] is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("case", ["empty_mask", "all_zero", "zero_y_mlp", "zero_tokens"])
def test_soft_caps_finite_on_empty_mask_and_zero_inputs(dtype, case):
    layer = _prm_layer().to(dtype)
    tokens = 0 if case == "zero_tokens" else 7
    mlp_input = torch.randn(tokens, HIDDEN, dtype=dtype)
    h_prev2 = torch.randn(tokens, HIDDEN, dtype=dtype)
    y_mlp = torch.randn(tokens, HIDDEN, dtype=dtype)
    mask = torch.ones(tokens, dtype=torch.bool)
    if case == "empty_mask":
        mask = torch.zeros(tokens, dtype=torch.bool)
    elif case == "all_zero":
        mlp_input, h_prev2, y_mlp = (torch.zeros_like(t) for t in (mlp_input, h_prev2, y_mlp))
    elif case == "zero_y_mlp":
        y_mlp = torch.zeros_like(y_mlp)
    mlp_input.requires_grad_(True)
    y_mlp.requires_grad_(True)
    bank_ids = torch.randint(0, BANKS, (tokens, 2))

    total = torch.zeros((), dtype=dtype)
    # one full 12-layer BlockAttnRes block (layers 24..35) plus the first layer of the next block
    for layer_idx in range(24, 37):
        delta = layer(mlp_input, h_prev2, y_mlp, bank_ids, mask, layer_idx=layer_idx)
        assert torch.isfinite(delta).all(), (case, layer_idx)
        if case == "empty_mask":
            assert (delta == 0).all()
        assert torch.isfinite(layer.block_cap.cum_prm).all()
        total = total + delta.float().square().sum().to(dtype)
    total.backward()

    grads = [mlp_input.grad, y_mlp.grad, layer.reader.gamma.grad, layer.reader.q_proj.weight.grad]
    grads += [bank.v.grad for bank in layer.memory_table.banks] + [bank.u.grad for bank in layer.memory_table.banks]
    assert all(torch.isfinite(grad).all() for grad in grads if grad is not None)
    assert torch.isfinite(unit_rms(h_prev2)).all()


def test_soft_caps_bound_single_layer_and_cumulative_block_rms():
    torch.manual_seed(17)
    eps = 1e-6
    tokens = 32
    mask = torch.ones(tokens, dtype=torch.bool)
    y_mlp = 0.05 * torch.randn(tokens, HIDDEN)
    centered = 40.0 * torch.randn(tokens, HIDDEN)  # far over budget

    def true_rms(x):
        return torch.sqrt(torch.mean(x * x, dim=-1))

    def cap_rms(x):  # the eps-smoothed RMS the caps budget against
        return torch.sqrt(torch.mean(x * x, dim=-1) + eps)

    capped = apply_single_layer_softcap(centered, torch.tensor(1.0), y_mlp, mask)
    assert (true_rms(capped) <= 0.50 * cap_rms(y_mlp) + 1e-7).all()
    assert (true_rms(capped) >= 0.45 * cap_rms(y_mlp)).all()  # saturated, not crushed to zero

    cap = BlockAttnResCumulativeCap(hidden_size=HIDDEN, block_size=12)
    for layer_idx in range(24, 36):
        backbone = 0.05 * torch.randn(tokens, HIDDEN)
        delta = cap.apply(40.0 * torch.randn(tokens, HIDDEN), backbone, layer_idx, mask)
        assert torch.isfinite(delta).all()
        assert (true_rms(cap.cum_prm) <= 0.50 * cap_rms(cap.cum_backbone) + 1e-7).all()
    # the next block starts a fresh budget
    cap.apply(torch.zeros(tokens, HIDDEN), torch.zeros(tokens, HIDDEN), 36, mask)
    assert (cap.cum_prm == 0).all() and (cap.cum_backbone == 0).all()


# ==============================================================================
# 4. Multi-wave int4_sym_g32 archive merge
# ==============================================================================

MOUNT_LAYERS = [27, 31]
SLOTS = 4
# the Wave-1 pre_attn seal the test waves are exported against, unless a test says otherwise
WAVE_SEAL = "5e" * 32


def _export_wave(
    root,
    wave_id: int,
    bank_ids: list[int],
    total_banks: int = 8,
    mount_layers=MOUNT_LAYERS,
    pre_attn_sha256=WAVE_SEAL,
):
    torch.manual_seed(100 + wave_id)
    weights = {
        (layer_idx, bank_id): torch.randn(SLOTS, 2 * HIDDEN) for layer_idx in mount_layers for bank_id in bank_ids
    }
    wave_dir = str(root / f"wave{wave_id}")
    export_prm_manifest_and_archive(
        output_dir=wave_dir,
        wave_id=wave_id,
        hidden_size=HIDDEN,
        bank_weights=weights,
        active_bank_ids=bank_ids,
        mount_layers=list(mount_layers),
        pkm_grid_size=2,
        pkm_heads=2,
        total_banks=total_banks,
        pre_attn_sha256=pre_attn_sha256,
        # four Gaussian slots per bank are too few for a stable SQNR (one group of 32 per half); the gate has its
        # own tests, these exports only feed the merge
        verify_sqnr=False,
    )
    return wave_dir, weights


def _rewrite_manifest(wave_dir: str, edit) -> None:
    path = os.path.join(wave_dir, "prm_manifest.json")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    edit(manifest)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f)


def _first_shard_path(wave_dir: str) -> str:
    with open(os.path.join(wave_dir, "prm_manifest.json"), encoding="utf-8") as f:
        return os.path.join(wave_dir, json.load(f)["shards"][0]["file"])


def test_merge_two_waves_reads_real_bytes_and_writes_global_manifest(tmp_path):
    sealed = {"decoder.layers.27.self_attention.weight": "ab" * 32}
    wave1, weights1 = _export_wave(tmp_path, 1, [0, 1, 2, 3], pre_attn_sha256=sealed)
    wave2, weights2 = _export_wave(tmp_path, 2, [4, 5], pre_attn_sha256=sealed)
    out_dir = str(tmp_path / "merged")

    manifest_path, merged = merge_wave_int4_archives([wave2, wave1], out_dir, pre_attn_sha256=sealed)

    assert manifest_path == os.path.join(out_dir, "prm_manifest.json")
    with open(manifest_path, encoding="utf-8") as f:
        assert json.load(f) == merged
    assert merged["format"] == "prm_v6_int4_sym_g32"
    assert merged["wave_ids"] == [1, 2]
    assert merged["active_bank_ids"] == [0, 1, 2, 3, 4, 5]
    assert merged["num_banks_covered"] == 6 and merged["covers_all_banks"] is False
    assert merged["mount_layers"] == MOUNT_LAYERS and merged["total_banks"] == 8
    assert merged["pre_attn_sha256"] == sealed
    assert [entry["wave_id"] for entry in merged["merged_from"]] == [1, 2]
    assert len(merged["shards"]) == len(MOUNT_LAYERS) * 6
    assert [(s["layer_idx"], s["bank_id"]) for s in merged["shards"]] == sorted(
        (layer_idx, bank_id) for layer_idx in MOUNT_LAYERS for bank_id in range(6)
    )
    assert sorted(os.listdir(out_dir)) == sorted([s["file"] for s in merged["shards"]] + ["prm_manifest.json"])

    all_weights = {**weights1, **weights2}
    total_bytes = 0
    for shard in merged["shards"]:
        with open(os.path.join(out_dir, shard["file"]), "rb") as f:
            data = f.read()
        total_bytes += len(data)
        assert len(data) == shard["byte_size"] == SLOTS * merged["slot_stride_bytes"]
        source = all_weights[(shard["layer_idx"], shard["bank_id"])]
        expected_packed, _, _ = quantize_int4_sym_g32(source)
        assert data == expected_packed.numpy().tobytes()
        packed = torch.frombuffer(bytearray(data), dtype=torch.uint8).view(SLOTS, merged["slot_stride_bytes"])
        assert torch.equal(dequantize_int4_sym_g32(packed, HIDDEN), dequantize_int4_sym_g32(expected_packed, HIDDEN))
        assert shard["wave_id"] == (1 if shard["bank_id"] < 4 else 2)
    assert merged["total_bytes"] == total_bytes


def _read_manifest(wave_dir: str) -> dict:
    with open(os.path.join(wave_dir, "prm_manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def test_export_records_pre_attn_seal_and_merge_enforces_it(tmp_path):
    model = _MegatronShapedModel(num_layers=4, mount_layers=(2, 3))
    sealed = compute_pre_attn_sha256(_Wrapper(_Wrapper(model)))
    assert len(sealed) == 4

    wave1, _ = _export_wave(tmp_path, 1, [0, 1, 2, 3], pre_attn_sha256=sealed)
    wave2, _ = _export_wave(tmp_path, 2, [4, 5], pre_attn_sha256=sealed)
    assert _read_manifest(wave1)["pre_attn_sha256"] == sealed  # written to disk, not only returned
    assert _read_manifest(wave2)["pre_attn_sha256"] == sealed

    _, merged = merge_wave_int4_archives([wave1, wave2], str(tmp_path / "merged"), pre_attn_sha256=sealed)
    assert merged["pre_attn_sha256"] == sealed and merged["active_bank_ids"] == [0, 1, 2, 3, 4, 5]

    # the seal recomputed from the live model matches; after pre_attn drift it no longer does
    assert compute_pre_attn_sha256(model) == sealed
    with torch.no_grad():
        model.decoder.layers[3].self_attention.weight[0, 0] += 0.5
    drifted = compute_pre_attn_sha256(model)
    with pytest.raises(ValueError, match="different sealed pre_attn"):
        merge_wave_int4_archives([wave1, wave2], str(tmp_path / "drifted"), pre_attn_sha256=drifted)
    assert not os.path.exists(str(tmp_path / "drifted"))

    # a wave exported against the drifted model is rejected by the exported field alone
    wave3, _ = _export_wave(tmp_path, 3, [6, 7], pre_attn_sha256=drifted)
    with pytest.raises(ValueError, match="different sealed pre_attn"):
        merge_wave_int4_archives([wave1, wave2, wave3], str(tmp_path / "mixed"), pre_attn_sha256=sealed)

    # a single-digest seal works the same way; an export without a seal records an explicit null
    wave_digest, _ = _export_wave(tmp_path / "digest", 1, [0, 1], pre_attn_sha256="ab" * 32)
    assert _read_manifest(wave_digest)["pre_attn_sha256"] == "ab" * 32
    with pytest.raises(ValueError, match="different sealed pre_attn"):
        merge_wave_int4_archives([wave_digest], str(tmp_path / "digest_out"), pre_attn_sha256="cd" * 32)
    wave_unsealed, _ = _export_wave(tmp_path / "unsealed", 1, [0, 1], pre_attn_sha256=None)
    assert _read_manifest(wave_unsealed)["pre_attn_sha256"] is None


def test_merge_requires_one_consistent_pre_attn_seal_on_every_wave(tmp_path):
    sealed_map = {"decoder.layers.2.self_attention.weight": "AB" * 32, "decoder.layers.3.input_layernorm": "cd" * 32}
    canonical = normalize_pre_attn_sha256(sealed_map)
    assert len(canonical) == 64
    assert canonical == normalize_pre_attn_sha256({name: digest.lower() for name, digest in sealed_map.items()})
    assert canonical == normalize_pre_attn_sha256(dict(reversed(sealed_map.items())))  # key order does not matter
    assert normalize_pre_attn_sha256(canonical.upper()) == canonical  # a digest string and its map are one seal
    assert normalize_pre_attn_sha256(None) is None and normalize_pre_attn_sha256("") is None
    assert normalize_pre_attn_sha256({}) is None
    for malformed in ("not-a-digest", "ab" * 31, {"w": "zz" * 32}, {"w": 5}, 17):
        with pytest.raises(ValueError):
            normalize_pre_attn_sha256(malformed)

    # str vs dict: a wave recording the map and one recording its canonical digest merge, under either seal form
    wave_map, _ = _export_wave(tmp_path, 1, [0, 1], pre_attn_sha256=sealed_map)
    wave_digest, _ = _export_wave(tmp_path, 2, [2, 3], pre_attn_sha256=canonical)
    _, merged = merge_wave_int4_archives([wave_map, wave_digest], str(tmp_path / "by_map"), pre_attn_sha256=sealed_map)
    assert merged["pre_attn_sha256"] == sealed_map
    _, merged = merge_wave_int4_archives(
        [wave_map, wave_digest], str(tmp_path / "by_digest"), pre_attn_sha256=canonical
    )
    assert merged["pre_attn_sha256"] == canonical
    # no seal given: the waves must still agree with each other, and the merged manifest records their seal
    _, merged = merge_wave_int4_archives([wave_map, wave_digest], str(tmp_path / "implied"))
    assert merged["pre_attn_sha256"] == sealed_map

    # waves sealed against different pre_attn states never merge, given seal or not
    wave_other, _ = _export_wave(tmp_path, 3, [4, 5], pre_attn_sha256="ef" * 32)
    for seal in (None, sealed_map):
        with pytest.raises(ValueError, match="different sealed pre_attn"):
            merge_wave_int4_archives([wave_map, wave_other], str(tmp_path / "mismatch"), pre_attn_sha256=seal)
    with pytest.raises(ValueError, match="different sealed pre_attn"):
        merge_wave_int4_archives(
            [wave_map, wave_other], str(tmp_path / "mismatch"), require_pre_attn_seal=False
        )  # opting out of the requirement never lets two different seals through

    # a wave without a seal: rejected by default and whenever a seal is given
    wave_unsealed, _ = _export_wave(tmp_path, 4, [6, 7], pre_attn_sha256=None)
    with pytest.raises(ValueError, match="records no sealed pre_attn"):
        merge_wave_int4_archives([wave_map, wave_unsealed], str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="records no sealed pre_attn"):
        merge_wave_int4_archives(
            [wave_map, wave_unsealed],
            str(tmp_path / "missing"),
            pre_attn_sha256=sealed_map,
            require_pre_attn_seal=False,
        )
    _rewrite_manifest(wave_digest, lambda manifest: manifest.update(pre_attn_sha256={}))  # an empty map is no seal
    with pytest.raises(ValueError, match="records no sealed pre_attn"):
        merge_wave_int4_archives([wave_map, wave_digest], str(tmp_path / "empty"))
    assert not any(os.path.exists(str(tmp_path / name)) for name in ("mismatch", "missing", "empty"))

    # opted out explicitly with no seal given: unsealed waves merge, and the sealed one still names the seal
    _, merged = merge_wave_int4_archives(
        [wave_map, wave_unsealed], str(tmp_path / "opt_out"), require_pre_attn_seal=False
    )
    assert merged["pre_attn_sha256"] == sealed_map and merged["active_bank_ids"] == [0, 1, 6, 7]


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))],
)
def test_int4_quant_round_trip_stays_on_the_input_device(device):
    torch.manual_seed(5)
    weights = torch.randn(SLOTS, 2 * HIDDEN)
    cpu_packed, raw_bytes, stride_bytes = quantize_int4_sym_g32(weights)

    packed, device_raw_bytes, device_stride_bytes = quantize_int4_sym_g32(weights.to(device))
    assert packed.device.type == device and (device_raw_bytes, device_stride_bytes) == (raw_bytes, stride_bytes)
    assert torch.equal(packed.cpu(), cpu_packed)  # the on-disk bytes do not depend on the device

    restored = dequantize_int4_sym_g32(packed, HIDDEN)
    assert restored.device.type == device and restored.dtype == torch.float32
    assert torch.equal(restored.cpu(), dequantize_int4_sym_g32(cpu_packed, HIDDEN))


def test_merge_covers_all_256_banks(tmp_path):
    wave_dirs = [
        _export_wave(
            tmp_path, wave_id, list(range((wave_id - 1) * 64, wave_id * 64)), total_banks=256, mount_layers=[27]
        )[0]
        for wave_id in (1, 2, 3, 4)
    ]
    _, merged = merge_wave_int4_archives(wave_dirs, str(tmp_path / "merged"))
    assert merged["active_bank_ids"] == list(range(256))
    assert merged["covers_all_banks"] is True and merged["num_banks_covered"] == 256
    assert len(merged["shards"]) == 256 and merged["pre_attn_sha256"] == WAVE_SEAL  # the waves' common seal

    # a subset of the waves is a valid partial archive covering the sum of those waves
    _, partial = merge_wave_int4_archives(wave_dirs[1:3], str(tmp_path / "partial"))
    assert partial["active_bank_ids"] == list(range(64, 192)) and partial["covers_all_banks"] is False


def _tamper_flip_byte(path: str) -> None:
    with open(path, "r+b") as f:
        f.seek(5)
        byte = f.read(1)
        f.seek(5)
        f.write(bytes([byte[0] ^ 0x01]))


def _tamper_truncate(path: str) -> None:
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - 1)


def _tamper_append(path: str) -> None:
    with open(path, "ab") as f:
        f.write(b"\x00")


@pytest.mark.parametrize(
    ("tamper", "error", "match"),
    [
        (os.remove, FileNotFoundError, "Shard file missing"),
        (_tamper_flip_byte, ValueError, "SHA-256 mismatch"),
        (_tamper_truncate, ValueError, "bytes, manifest says"),
        (_tamper_append, ValueError, "bytes, manifest says"),
    ],
)
def test_merge_rejects_missing_or_tampered_shard_bytes(tmp_path, tamper, error, match):
    wave1, _ = _export_wave(tmp_path, 1, [0, 1])
    wave2, _ = _export_wave(tmp_path, 2, [2, 3])
    tamper(_first_shard_path(wave2))
    out_dir = str(tmp_path / "merged")
    with pytest.raises(error, match=match):
        merge_wave_int4_archives([wave1, wave2], out_dir)
    # a failed merge never leaves a manifest (or a half-copied shard) behind
    leftovers = os.listdir(out_dir) if os.path.isdir(out_dir) else []
    assert "prm_manifest.json" not in leftovers
    assert not any(name.endswith(".partial") for name in leftovers)


def _set_sha(manifest):
    manifest["shards"][0]["sha256"] = "0" * 64


def _set_size(manifest):
    manifest["shards"][0]["byte_size"] += 64
    manifest["shards"][0]["num_slots"] += 1


def _set_size_only(manifest):
    manifest["shards"][0]["byte_size"] += 1


def _set_traversal(manifest):
    manifest["shards"][0]["file"] = "../wave1/" + manifest["shards"][0]["file"]


def _drop_shard(manifest):
    manifest["shards"].pop()


def _foreign_bank(manifest):
    manifest["shards"][0]["bank_id"] = 7


def _set_format(manifest):
    manifest["format"] = "prm_v5"


def _drop_field(manifest):
    del manifest["slot_stride_bytes"]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (_set_sha, "SHA-256 mismatch"),
        (_set_size, "bytes, manifest says"),
        (_set_size_only, "slots of"),
        (_set_traversal, "plain shard file name"),
        (_drop_shard, "has no shard for"),
        (_foreign_bank, "outside the wave's active_bank_ids"),
        (_set_format, "has format"),
        (_drop_field, "lacks manifest fields"),
    ],
)
def test_merge_rejects_tampered_wave_manifest(tmp_path, edit, match):
    wave1, _ = _export_wave(tmp_path, 1, [0, 1])
    wave2, _ = _export_wave(tmp_path, 2, [2, 3])
    _rewrite_manifest(wave2, edit)
    out_dir = str(tmp_path / "merged")
    with pytest.raises(ValueError, match=match):
        merge_wave_int4_archives([wave1, wave2], out_dir)
    assert not os.path.exists(os.path.join(out_dir, "prm_manifest.json"))


def test_merge_rejects_inconsistent_wave_sets(tmp_path):
    wave1, _ = _export_wave(tmp_path, 1, [0, 1])
    wave2, _ = _export_wave(tmp_path, 2, [2, 3])
    out_dir = str(tmp_path / "merged")

    with pytest.raises(ValueError, match="at least one wave"):
        merge_wave_int4_archives([], out_dir)
    with pytest.raises(FileNotFoundError, match="Wave manifest not found"):
        merge_wave_int4_archives([wave1, str(tmp_path / "wave9")], out_dir)
    with pytest.raises(ValueError, match="must differ from every wave directory"):
        merge_wave_int4_archives([wave1, wave2], wave2)
    with pytest.raises(ValueError, match="Duplicate wave_id"):
        merge_wave_int4_archives([wave1, wave1], out_dir)

    overlap, _ = _export_wave(tmp_path, 3, [1, 4])
    with pytest.raises(ValueError, match="Bank 1 is claimed by wave 1 and wave 3"):
        merge_wave_int4_archives([wave1, overlap], out_dir)

    other_layers, _ = _export_wave(tmp_path, 4, [5], mount_layers=[27])
    with pytest.raises(ValueError, match="disagree on 'mount_layers'"):
        merge_wave_int4_archives([wave1, other_layers], out_dir)
    other_total, _ = _export_wave(tmp_path, 5, [5], total_banks=256)
    with pytest.raises(ValueError, match="disagree on 'total_banks'"):
        merge_wave_int4_archives([wave1, other_total], out_dir)

    _rewrite_manifest(wave2, lambda manifest: manifest.update(pre_attn_sha256="a" * 64))
    for seal in (None, "a" * 64, "b" * 64):
        with pytest.raises(ValueError, match="different sealed pre_attn"):
            merge_wave_int4_archives([wave1, wave2], out_dir, pre_attn_sha256=seal)
    assert not os.path.exists(os.path.join(out_dir, "prm_manifest.json"))
    _rewrite_manifest(wave1, lambda manifest: manifest.update(pre_attn_sha256="A" * 64))  # same digest, upper case
    _, merged = merge_wave_int4_archives([wave1, wave2], out_dir, pre_attn_sha256="a" * 64)
    assert merged["pre_attn_sha256"] == "a" * 64


# ==============================================================================
# 5a. EP dispatcher backends
# ==============================================================================


def _fp8_wire_round_trip(tokens: torch.Tensor) -> torch.Tensor:
    fp8, scale = quantize_to_mxfp8(tokens, group_size=32)
    return dequantize_from_mxfp8(fp8, scale, group_size=32, dtype=tokens.dtype)


def test_dispatcher_local_backend_is_an_fp8_wire_pass_through():
    dispatcher = PRMDeepEPHierarchicalDispatcher(ep_size=32, num_sms=24)
    assert dispatcher.backend == BACKEND_LOCAL
    tokens = torch.randn(3, 5, 64, dtype=torch.bfloat16)
    topk_idx = torch.randint(0, 32, (3, 5, 4))
    weights = torch.rand(3, 5, 4)

    recv, meta = dispatcher.dispatch(tokens, topk_idx, weights)
    assert recv.shape == tokens.shape and recv.dtype == torch.bfloat16
    assert torch.equal(recv.view(-1, 64), _fp8_wire_round_trip(tokens.view(-1, 64)))
    assert torch.equal(meta["recv_topk_idx"], topk_idx.view(15, 4))
    assert torch.equal(dispatcher.combine(recv, meta), recv)


class _FakeGroup:
    def __init__(self, num_ranks: int) -> None:
        self.num_ranks = num_ranks

    def size(self) -> int:
        return self.num_ranks


def test_dispatcher_backend_selection_and_validation(monkeypatch):
    monkeypatch.setattr(dispatch_mod, "deep_ep", None)
    cpu = torch.device("cpu")
    assert (
        PRMDeepEPHierarchicalDispatcher(ep_size=1, group=_FakeGroup(1), num_experts=4, device=cpu).backend
        == BACKEND_LOCAL
    )
    assert (
        PRMDeepEPHierarchicalDispatcher(ep_size=4, group=_FakeGroup(4), num_experts=8, device=cpu).backend
        == BACKEND_ALL_TO_ALL
    )
    # without deep_ep a CUDA device still falls back to all_to_all
    cuda = torch.device("cuda")
    assert (
        PRMDeepEPHierarchicalDispatcher(ep_size=4, group=_FakeGroup(4), num_experts=8, device=cuda).backend
        == BACKEND_ALL_TO_ALL
    )

    with pytest.raises(ValueError, match="num_experts is required"):
        PRMDeepEPHierarchicalDispatcher(ep_size=4, group=_FakeGroup(4), device=cpu)
    with pytest.raises(ValueError, match="EP group has 4 ranks but ep_size is 32"):
        PRMDeepEPHierarchicalDispatcher(group=_FakeGroup(4), num_experts=8, device=cpu)
    with pytest.raises(ValueError, match="divisible by ep_size"):
        PRMDeepEPHierarchicalDispatcher(ep_size=4, group=_FakeGroup(4), num_experts=10, device=cpu)


def test_plan_rank_dispatch_dedups_per_rank_and_skips_unused_routes():
    # 8 experts on 4 ranks: experts {0,1}->rank 0, {2,3}->1, {4,5}->2, {6,7}->3
    topk_idx = torch.tensor([[0, 1, 6], [2, -1, -1], [-1, -1, -1], [7, 4, 5]])
    send_token, send_rank, send_counts = plan_rank_dispatch(topk_idx, num_experts=8, num_ranks=4)
    assert list(zip(send_rank.tolist(), send_token.tolist(), strict=True)) == [(0, 0), (1, 1), (2, 3), (3, 0), (3, 3)]
    assert send_counts == [1, 1, 1, 2]
    with pytest.raises(ValueError, match="divisible"):
        plan_rank_dispatch(topk_idx, num_experts=9, num_ranks=4)
    with pytest.raises(ValueError, match=">= num_experts"):
        plan_rank_dispatch(torch.tensor([[8]]), num_experts=8, num_ranks=4)


class _InProcessAllToAll:
    """torch.distributed.all_to_all_single across threads standing in for ranks (the c10d call contract)."""

    def __init__(self, num_ranks: int) -> None:
        self.num_ranks = num_ranks
        self.barrier = threading.Barrier(num_ranks, timeout=30)
        self.outbox: dict[tuple[int, int], torch.Tensor] = {}
        self.calls = 0

    def bind(self, rank: int):
        def all_to_all_single(output, input, output_split_sizes=None, input_split_sizes=None, group=None):
            assert group.size() == self.num_ranks
            assert input.is_contiguous() and sum(input_split_sizes) == input.shape[0]
            assert input.dtype in (torch.uint8, torch.int16, torch.int64, torch.float32)  # plain c10d dtypes
            for dest, chunk in enumerate(torch.split(input, input_split_sizes)):
                self.outbox[(rank, dest)] = chunk.clone()
            self.barrier.wait()  # every rank has posted
            received = [self.outbox[(src, rank)] for src in range(self.num_ranks)]
            assert [chunk.shape[0] for chunk in received] == list(output_split_sizes)
            output.copy_(torch.cat(received))
            self.calls += 1
            self.barrier.wait()  # every rank has collected before the next exchange posts

        return all_to_all_single


def _run_ranks(num_ranks: int, fn) -> list:
    results: list = [None] * num_ranks
    errors: list = []

    def work(rank: int) -> None:
        try:
            results[rank] = fn(rank)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the main thread below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(rank,)) for rank in range(num_ranks)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    if errors:
        raise errors[0]
    return results


def test_dispatcher_all_to_all_backend_routes_dedups_and_combines_across_four_ranks(monkeypatch):
    monkeypatch.setattr(dispatch_mod, "deep_ep", None)
    num_ranks, num_experts, hidden, topk = 4, 8, 64, 3
    experts_per_rank = num_experts // num_ranks
    wire = _InProcessAllToAll(num_ranks)
    group = _FakeGroup(num_ranks)

    torch.manual_seed(31)
    tokens = [torch.randn(5 + rank, hidden, dtype=torch.bfloat16) for rank in range(num_ranks)]
    topk_idx = [
        torch.stack([torch.randperm(num_experts)[:topk] for _ in range(5 + rank)]) for rank in range(num_ranks)
    ]
    topk_idx[0][0, 2] = -1  # an unused route
    weights = [torch.rand(5 + rank, topk) for rank in range(num_ranks)]

    def expert(local_idx: torch.Tensor, rank: int) -> torch.Tensor:
        return (experts_per_rank * rank + local_idx + 1).float()  # expert e scales its input by (e + 1)

    def rank_step(rank: int):
        dispatcher = PRMDeepEPHierarchicalDispatcher(
            ep_size=num_ranks, group=group, num_experts=num_experts, device=torch.device("cpu")
        )
        dispatcher._all_to_all = wire.bind(rank)
        recv, meta = dispatcher.dispatch(tokens[rank], topk_idx[rank], weights[rank])
        local_idx, local_weights = meta["recv_topk_idx"], meta["recv_topk_weights"]
        assert ((local_idx >= -1) & (local_idx < experts_per_rank)).all()
        assert (local_idx >= 0).any(dim=-1).all()  # every received token has a route on this rank
        assert (local_weights[local_idx < 0] == 0).all()
        # reduce each received token over its local experts, as the expert side does
        gain = (torch.where(local_idx >= 0, expert(local_idx, rank), 0.0) * local_weights).sum(dim=-1, keepdim=True)
        combined = dispatcher.combine((recv.float() * gain).to(recv.dtype), meta)
        return recv, meta, combined

    results = _run_ranks(num_ranks, rank_step)
    assert wire.calls == num_ranks * 5  # counts, FP8 tokens, routes, weights, BF16 combine

    for rank, (_, meta, combined) in enumerate(results):
        # reference: the same math with every expert local
        wire_tokens = _fp8_wire_round_trip(tokens[rank])
        expected = torch.zeros(tokens[rank].shape, dtype=torch.bfloat16)
        for dest in range(num_ranks):
            idx = topk_idx[rank]
            on_dest = (idx >= 0) & (idx // experts_per_rank == dest)
            gain = (torch.where(on_dest, (idx + 1).float(), 0.0) * weights[rank]).sum(dim=-1, keepdim=True)
            expected += (wire_tokens.float() * gain).to(torch.bfloat16)
        assert combined.shape == tokens[rank].shape and combined.dtype == torch.bfloat16
        assert torch.allclose(combined.float(), expected.float(), rtol=2e-2, atol=1e-2)
        # dedup: one copy per (token, destination rank)
        distinct_ranks = sum(len({int(e) // experts_per_rank for e in row if e >= 0}) for row in topk_idx[rank])
        assert sum(meta["send_counts"]) == distinct_ranks

    # every rank received exactly the FP8-wire image of the tokens routed to it, grouped by source rank
    for rank, (recv, _, _) in enumerate(results):
        expected_rows = []
        for src in range(num_ranks):
            hits = ((topk_idx[src] >= 0) & (topk_idx[src] // experts_per_rank == rank)).any(dim=-1)
            expected_rows.append(_fp8_wire_round_trip(tokens[src])[hits])
        assert torch.equal(recv, torch.cat(expected_rows))


def test_dispatcher_distributed_backends_refuse_grad_tracking_inputs(monkeypatch):
    monkeypatch.setattr(dispatch_mod, "deep_ep", None)
    dispatcher = PRMDeepEPHierarchicalDispatcher(
        ep_size=2, group=_FakeGroup(2), num_experts=4, device=torch.device("cpu")
    )
    tokens = torch.randn(3, 32, requires_grad=True)
    with pytest.raises(RuntimeError, match="runs outside autograd"):
        dispatcher.dispatch(tokens, torch.zeros(3, 1, dtype=torch.long))


class _FakeDeepEPConfig:
    def get_nvl_buffer_size_hint(self, hidden_bytes: int, num_ranks: int) -> int:
        return hidden_bytes * num_ranks * 10

    def get_rdma_buffer_size_hint(self, hidden_bytes: int, num_ranks: int) -> int:
        return hidden_bytes * num_ranks * 20


class _FakeDeepEPBuffer:
    """Single-rank stand-in recording how the dispatcher drives the deep_ep.Buffer interface."""

    num_sms = None
    instances: list = []

    def __init__(self, group, num_nvl_bytes, num_rdma_bytes):
        self.group, self.num_nvl_bytes, self.num_rdma_bytes = group, num_nvl_bytes, num_rdma_bytes
        self.calls: list = []
        type(self).instances.append(self)

    @staticmethod
    def set_num_sms(num_sms: int) -> None:
        _FakeDeepEPBuffer.num_sms = num_sms

    @staticmethod
    def get_dispatch_config(num_ranks: int) -> _FakeDeepEPConfig:
        return _FakeDeepEPConfig()

    @staticmethod
    def get_combine_config(num_ranks: int) -> _FakeDeepEPConfig:
        return _FakeDeepEPConfig()

    def get_dispatch_layout(self, topk_idx, num_experts):
        self.calls.append(("layout", topk_idx.dtype, num_experts))
        return "per_rank", "per_rdma_rank", "per_expert", "in_rank", None

    def dispatch(self, x, **kwargs):
        self.calls.append(("dispatch", x, kwargs))
        return x, kwargs["topk_idx"], kwargs["topk_weights"], [1, 2], "handle-0", None

    def combine(self, x, handle):
        self.calls.append(("combine", x, handle))
        return x, None, None


@pytest.mark.parametrize(("hidden", "fp8"), [(256, True), (96, False)])
def test_dispatcher_deep_ep_backend_drives_the_buffer_interface(monkeypatch, hidden, fp8):
    fake_module = type("deep_ep", (), {"Buffer": _FakeDeepEPBuffer})
    monkeypatch.setattr(dispatch_mod, "deep_ep", fake_module)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    _FakeDeepEPBuffer.instances.clear()
    group = _FakeGroup(32)

    dispatcher = PRMDeepEPHierarchicalDispatcher(
        ep_size=32, num_sms=24, group=group, device=torch.device("cuda"), num_experts=64
    )
    assert dispatcher.backend == BACKEND_DEEP_EP
    assert _FakeDeepEPBuffer.num_sms == 24
    dispatcher.set_num_sms(12)
    assert _FakeDeepEPBuffer.num_sms == 12 and dispatcher.get_num_sms() == 12

    tokens = torch.randn(6, hidden, dtype=torch.bfloat16)
    topk_idx = torch.randint(0, 64, (6, 4), dtype=torch.int32)
    weights = torch.rand(6, 4, dtype=torch.float64)
    recv, meta = dispatcher.dispatch(tokens, topk_idx, weights)

    (buffer,) = _FakeDeepEPBuffer.instances
    assert buffer.group is group
    # 32 ranks over 8 local GPUs span nodes: both NVLink and RDMA buffers are sized from the hidden bytes
    assert buffer.num_nvl_bytes == hidden * 2 * 32 * 10 and buffer.num_rdma_bytes == hidden * 2 * 32 * 20
    assert buffer.calls[0] == ("layout", torch.int64, 64)
    _, wire, kwargs = buffer.calls[1]
    assert kwargs["num_tokens_per_rank"] == "per_rank" and kwargs["is_token_in_rank"] == "in_rank"
    assert kwargs["num_tokens_per_rdma_rank"] == "per_rdma_rank" and kwargs["num_tokens_per_expert"] == "per_expert"
    assert kwargs["topk_weights"].dtype == torch.float32
    assert meta["fp8_dispatch"] is fp8 and meta["handle"] == "handle-0"
    if fp8:
        fp8_data, scales = wire
        assert fp8_data.dtype == torch.float8_e4m3fn and fp8_data.shape == (6, hidden)
        assert scales.dtype == torch.float32 and scales.shape == (6, hidden // 128)
        assert torch.allclose(recv.float(), tokens.float(), rtol=0.07, atol=1e-3)
    else:
        assert wire.dtype == torch.bfloat16
        assert torch.equal(recv, tokens)
    assert recv.dtype == torch.bfloat16

    combined = dispatcher.combine(recv.float(), meta)  # expert outputs in FP32 go back as BF16
    _, combine_wire, handle = buffer.calls[2]
    assert combine_wire.dtype == torch.bfloat16 and handle == "handle-0"
    assert combined.shape == tokens.shape and combined.dtype == torch.bfloat16
    assert len(_FakeDeepEPBuffer.instances) == 1  # the buffer is reused while it is large enough


def test_deepep_fp8_cast_round_trip():
    torch.manual_seed(41)
    tokens = torch.randn(5, 256, dtype=torch.bfloat16) * torch.tensor([1e-3, 1.0, 30.0, 1e3, 0.0]).view(5, 1)
    fp8, scales = cast_to_deepep_fp8(tokens)
    restored = cast_from_deepep_fp8(fp8, scales, torch.bfloat16)
    assert torch.isfinite(restored).all()
    assert (restored[4] == 0).all()
    assert torch.allclose(
        restored.float(), tokens.float(), rtol=0.07, atol=1e-6 + 0.07 * tokens.float().abs().amax() / 448
    )


# ==============================================================================
# 5b. Dual-stream overlap scheduler
# ==============================================================================


class _Block(nn.Module):
    def __init__(self, hidden: int, trainable: bool) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden, hidden, dtype=torch.float64)
        self.norm = nn.LayerNorm(hidden, dtype=torch.float64)
        for param in self.parameters():
            param.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.tanh(self.norm(self.linear(x)))


def _blocks(num_layers: int = 6) -> nn.ModuleList:
    torch.manual_seed(51)
    return nn.ModuleList([_Block(8, trainable=layer_idx % 3 != 0) for layer_idx in range(num_layers)])


def _grads(layers: nn.Module) -> dict[str, torch.Tensor]:
    return {name: param.grad.clone() for name, param in layers.named_parameters() if param.grad is not None}


def test_scheduler_cpu_matches_serial_gradients_loss_and_activation_peak():
    layers = _blocks()
    scheduler = DualMicrobatchOverlapScheduler(layers)
    mb0 = torch.randn(3, 8, dtype=torch.float64)
    mb1 = torch.randn(3, 8, dtype=torch.float64)

    def loss_fn(x):
        return x.square().mean()

    loss_serial, peak_serial = scheduler.run_serial(mb0, mb1, loss_fn)
    serial = _grads(layers)
    loss_dual, peak_dual = scheduler.run_dual_microbatch(mb0, mb1, loss_fn)
    dual = _grads(layers)

    assert scheduler.compute_stream is None and scheduler.comm_stream is None  # CPU opens no streams
    assert torch.allclose(loss_dual, loss_serial.detach(), rtol=1e-12)
    assert serial.keys() == dual.keys() and len(serial) == 4 * 4
    for name, grad in serial.items():
        assert torch.allclose(dual[name], grad, rtol=1e-10, atol=1e-12), name
    assert peak_serial == len(layers) and peak_dual <= len(layers) + 1
    assert scheduler.live_activations_peak == peak_dual


class _FakeEvent:
    def __init__(self, stream: "_FakeStream", serial: int) -> None:
        self.stream, self.serial = stream, serial


class _FakeStream:
    """Records the torch.cuda.Stream calls (wait_event / record_event) and the work entered on it."""

    def __init__(self, name: str, log: list) -> None:
        self.name, self.log, self.events = name, log, 0

    def wait_event(self, event: _FakeEvent) -> None:
        self.log.append(("wait", self.name, event.stream.name, event.serial))

    def record_event(self) -> _FakeEvent:
        self.events += 1
        self.log.append(("record", self.name, self.events))
        return _FakeEvent(self, self.events)


def test_scheduler_orders_two_streams_with_events(monkeypatch):
    log: list = []
    compute, comm, caller = (_FakeStream(name, log) for name in ("compute", "comm", "caller"))

    @contextlib.contextmanager
    def enter(stream):
        log.append(("enter", stream.name))
        yield
        log.append(("exit", stream.name))

    monkeypatch.setattr(dispatch_mod, "_enter_stream", enter)
    layers = _blocks(num_layers=4)
    scheduler = DualMicrobatchOverlapScheduler(layers, compute_stream=compute, comm_stream=comm)
    monkeypatch.setattr(
        scheduler,
        "_open_lanes",
        lambda device: (dispatch_mod._StreamLane(compute), dispatch_mod._StreamLane(comm), caller),
    )
    mb0 = torch.randn(3, 8, dtype=torch.float64)
    mb1 = torch.randn(3, 8, dtype=torch.float64)

    scheduler.run_serial(mb0, mb1)
    serial = _grads(layers)
    scheduler.run_dual_microbatch(mb0, mb1)
    dual = _grads(layers)
    for name, grad in serial.items():
        assert torch.allclose(dual[name], grad, rtol=1e-10, atol=1e-12), name

    num_layers = len(layers)
    entered = [name for kind, name, *_ in log if kind == "enter"]
    # Forward(MB0), then Backward_l(MB0) / Forward(MB1) alternating per layer, then Backward(MB1)
    assert entered == ["compute"] + ["compute", "comm"] * num_layers + ["compute"]
    assert not any(name == "caller" for kind, name, *_ in log if kind == "enter")

    # the caller's inputs gate both streams
    assert log[0] == ("record", "caller", 1)
    assert log[1] == ("wait", "compute", "caller", 1)
    assert ("wait", "comm", "caller", 1) in log
    # step 2 never makes one stream wait for the other: the two chains overlap
    last_forward = max(i for i, entry in enumerate(log) if entry == ("exit", "comm"))
    cross_waits = [e for e in log[:last_forward] if e[0] == "wait" and {e[1], e[2]} == {"compute", "comm"}]
    assert cross_waits == []
    # Backward(MB1) starts only after the last Forward(MB1) event
    assert log[last_forward + 1] == ("record", "comm", num_layers)
    assert log[last_forward + 2] == ("wait", "compute", "comm", num_layers)
    # the caller's stream finally waits for both streams' last events
    assert log[-2:] == [("wait", "caller", "compute", compute.events), ("wait", "caller", "comm", num_layers)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="real torch.cuda.Stream / Event overlap needs a CUDA device")
def test_scheduler_real_cuda_streams_match_serial():
    layers = _blocks().cuda()
    scheduler = DualMicrobatchOverlapScheduler(layers)
    mb0 = torch.randn(3, 8, dtype=torch.float64, device="cuda")
    mb1 = torch.randn(3, 8, dtype=torch.float64, device="cuda")
    scheduler.run_serial(mb0, mb1)
    serial = _grads(layers)
    scheduler.run_dual_microbatch(mb0, mb1)
    torch.cuda.synchronize()
    assert isinstance(scheduler.compute_stream, torch.cuda.Stream)
    assert isinstance(scheduler.comm_stream, torch.cuda.Stream)
    assert scheduler.compute_stream != scheduler.comm_stream
    for name, grad in _grads(layers).items():
        assert torch.allclose(grad, serial[name], rtol=1e-10, atol=1e-12), name
