# tests/fast/prm_v6/test_prm_fit_router.py
"""Stage-1 router offline fit: streaming pooling, the 16 x M turn floor, the unit-sphere SoftWhite / k-means++ /
balance-bias / wave-order math of the fit, the per-document turn cap, source weights and document-level IDF, the
held-out quality gate (active banks overall and per wave, load) with its PC-1 and source-purity diagnostics, a router
file the trainer loads, and the frozen K3.1 prefix that reads layers 0..2 only. CPU only, no Megatron."""

from __future__ import annotations

import hashlib
import json
import random
import re
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from miles.backends.megatron_utils import prm_fit_router
from miles.backends.megatron_utils.prm_cpt_trainer import _build_stage1_router, load_stage1_router_state
from miles.data.jsonl_cpt_stream import JSONLCPTStreamDataset
from miles_plugins.models.kimi_k3.prm_v6.frozen_prefix import (
    DictTensorSource,
    KimiK31FrozenPrefix,
    KimiK31PrefixConfig,
    kda_chunk_torch,
    kda_recurrent_reference,
    load_kimi_k31_prefix,
    synthetic_hf_config,
    synthetic_hf_tensors,
)
from miles_plugins.models.kimi_k3.prm_v6.router_hyb13 import (
    BALANCE_BIAS_CLAMP,
    ROUTER_SCHEMA_VERSION,
    Hyb13Router,
    InsufficientRouterTurnsError,
    content_turn_windows,
)
from miles_plugins.models.kimi_k3.prm_v6.runtime_context import PRMMicrobatchContext, packed_sample_documents

VOCAB = 512
HIDDEN = 64
WORD_POOL = [
    "".join(random.Random(i).choice("abcdefghijklmnopqrstuvwxyz") for _ in range(2 + i % 6)) for i in range(2000)
]


def word_tokenizer(text: str) -> list[int]:
    """One id per word or punctuation mark, all below the synthetic vocabulary's EOS / pad ids."""
    return [zlib.crc32(piece.encode()) % (VOCAB - 2) for piece in re.findall(r"\w+|[^\w\s]", text)]


def write_text_corpus(
    path: Path, num_docs: int, seed: int = 0, shared_prefix_words: int = 0, words: list[str] | None = None
) -> str:
    """Plain-text CPT documents (one turn each), drawn from ``words`` (default: the whole pool).
    ``shared_prefix_words`` makes every document open with the same words, longer than any causal anchor: every turn
    then pools from the same few hidden states (degenerate)."""
    rng = random.Random(seed)
    pool = words or WORD_POOL
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(num_docs):
            doc = ["same"] * shared_prefix_words + [rng.choice(pool) for _ in range(rng.randint(24, 64))]
            f.write(json.dumps({"text": " ".join(doc)}) + "\n")
    return str(path)


def append_long_trace(path: str, num_messages: int = 500, seed: int = 99) -> None:
    """One chat document of ``num_messages`` user / assistant messages appended to a JSONL corpus."""
    rng = random.Random(seed)
    messages = [{"role": "system", "content": "long trace " + " ".join(rng.sample(WORD_POOL, 3))}]
    for i in range(num_messages):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append({"role": role, "content": " ".join(rng.sample(WORD_POOL, rng.randint(4, 9)))})
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"messages": messages}) + "\n")


def write_chat_corpus(path: Path, num_docs: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for i in range(num_docs):
            messages = [{"role": "system", "content": f"agent {i} " + " ".join(rng.sample(WORD_POOL, 3))}]
            for _ in range(3):
                messages.append({"role": "user", "content": " ".join(rng.sample(WORD_POOL, rng.randint(3, 9)))})
                messages.append({"role": "assistant", "content": " ".join(rng.sample(WORD_POOL, rng.randint(3, 9)))})
            f.write(json.dumps({"messages": messages}) + "\n")
    return str(path)


def write_synthetic_checkpoint(path: Path, num_layers: int = 4, seed: int = 0) -> tuple[Path, dict]:
    """A tiny K3.1-shaped HF checkpoint: shard 1 holds the embedding and layers 0..2, shard 2 the MLA layer 3."""
    hf_config = synthetic_hf_config(num_layers=num_layers, vocab_size=VOCAB)
    tensors = synthetic_hf_tensors(hf_config, seed=seed)
    path.mkdir(parents=True, exist_ok=True)
    early = {name: t for name, t in tensors.items() if not re.search(r"\.layers\.([3-9]|\d\d)\.", name)}
    late = {name: t for name, t in tensors.items() if name not in early}
    save_file({n: t.contiguous() for n, t in early.items()}, str(path / "model-00001-of-00002.safetensors"))
    save_file({n: t.contiguous() for n, t in late.items()}, str(path / "model-00002-of-00002.safetensors"))
    weight_map = {n: "model-00001-of-00002.safetensors" for n in early}
    weight_map.update({n: "model-00002-of-00002.safetensors" for n in late})
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (path / "config.json").write_text(json.dumps(hf_config))
    return path, tensors


def cli_args(tmp_path: Path, corpus: str | list[str], *extra: str, checkpoint: Path | None = None) -> list[str]:
    model = ["--hf-checkpoint", str(checkpoint)] if checkpoint is not None else ["--synthetic-smoke"]
    return [
        *model,
        "--jsonl-data",
        *([corpus] if isinstance(corpus, str) else corpus),
        "--output",
        str(tmp_path / "router_hyb13.pt"),
        "--report-out",
        str(tmp_path / "router_report.json"),
        "--seq-len",
        "512",
        "--holdout-fraction",
        "0.3",
        "--device",
        "cpu",
        "--kda-backend",
        "torch",
        *extra,
    ]


# --------------------------------------------------------------------------------------------------------------------
# Streaming pooling + pooled fit == legacy fit
# --------------------------------------------------------------------------------------------------------------------


def _random_sequences(num_seqs: int, seed: int = 3):
    gen = torch.Generator().manual_seed(seed)
    sequences = []
    for i in range(num_seqs):
        seq_len = 48 + 7 * (i % 5)
        hidden = torch.randn(seq_len, 32, generator=gen).to(torch.bfloat16)
        token_ids = torch.randint(0, 97, (seq_len,), generator=gen)
        sys_len = 5 + i % 3
        cut = sys_len + 6 + i % 9
        if i % 3 == 0:  # causal (start, end, anchor) spans
            turns = [(0, sys_len, sys_len), (sys_len, cut, sys_len + 3), (cut, seq_len, cut + 2)]
        else:  # legacy 2-tuples, one entirely inside the prefix
            turns = [(0, sys_len - 1), (sys_len - 2, cut), (cut, seq_len)]
        sequences.append((hidden, turns, token_ids, sys_len))
    return sequences


def test_streaming_pool_and_pooled_fit_equal_legacy_fit_elementwise():
    sequences = _random_sequences(60)
    hidden_list, turn_list, token_list, sys_lens = (list(column) for column in zip(*sequences, strict=True))
    legacy = Hyb13Router(hidden_size=32, total_banks=8, top_m=2, turn_window=16)
    legacy.fit(hidden_list, turn_list, token_ids_list=token_list, vocab_size=97, system_prefix_lens=sys_lens, seed=5)

    streamed = Hyb13Router(hidden_size=32, total_banks=8, top_m=2, turn_window=16)
    assert streamed.fit_idf((ids for ids in token_list), vocab_size=97) == len(token_list)
    pooled = []
    for hidden, turns, token_ids, sys_len in sequences:
        result = streamed.pool_sequence_turns(hidden, turns, token_ids=token_ids, system_prefix_len=sys_len)
        assert result.vectors.dtype == torch.float32 and result.vectors.shape[0] == len(
            content_turn_windows(turns, sys_len)
        )
        pooled.append(result.vectors)
        del hidden  # only the [turns, hidden] vectors outlive the sequence
    streamed.fit_from_pooled_turns(torch.cat(pooled), seed=5, min_turns_per_bank=0)

    for name, tensor in legacy.state_dict().items():
        assert torch.equal(tensor, streamed.state_dict()[name]), name

    # routing pooled vectors is route_turns, bank for bank
    for hidden, turns, token_ids, sys_len in sequences:
        turn_banks, _, _ = streamed.route_turns(hidden, turns, token_ids=token_ids, system_prefix_len=sys_len)
        vectors = streamed.pool_sequence_turns(hidden, turns, token_ids=token_ids, system_prefix_len=sys_len).vectors
        valid = [i for i, span in enumerate(turns) if content_turn_windows([span], sys_len)]
        assert torch.equal(streamed.route_pooled_turns(vectors), turn_banks[valid])


def test_pooled_fit_refuses_fewer_than_16_turns_per_bank():
    router = Hyb13Router(hidden_size=16, total_banks=256, top_m=4)
    gen = torch.Generator().manual_seed(0)
    with pytest.raises(InsufficientRouterTurnsError, match="16 x 256 = 4096"):
        router.fit_from_pooled_turns(torch.randn(16 * 256 - 1, 16, generator=gen))
    assert torch.equal(router.centroids, torch.zeros_like(router.centroids))  # nothing was fitted
    router.fit_from_pooled_turns(torch.randn(16 * 256, 16, generator=gen), num_iters=2)
    assert router.centroids.norm(dim=-1).allclose(torch.ones(256))


# --------------------------------------------------------------------------------------------------------------------
# Fit math: truncated power SoftWhite on the unit sphere, k-means++ by seed, balance bias, wave order
# --------------------------------------------------------------------------------------------------------------------


def _clustered_turns(num_turns: int = 2048, hidden: int = 48, seed: int = 0) -> torch.Tensor:
    """Pooled turns around 24 centres with a steep per-dimension noise spectrum, far from the origin and large:
    raw dot products of these run into the thousands."""
    gen = torch.Generator().manual_seed(seed)
    centers = 4.0 * torch.randn(24, hidden, generator=gen)
    noise = torch.randn(num_turns, hidden, generator=gen) * torch.linspace(3.0, 0.05, hidden)
    return 1e3 * (centers[torch.randint(0, 24, (num_turns,), generator=gen)] + noise) + 5e4


def _fit_router(turns: torch.Tensor, seed: int = 42, total_banks: int = 32, **kwargs) -> Hyb13Router:
    router = Hyb13Router(hidden_size=turns.shape[1], total_banks=total_banks, top_m=4, **kwargs)
    router.fit_from_pooled_turns(turns, seed=seed, num_iters=5)
    return router


def test_fit_projects_to_the_unit_sphere_and_keeps_every_score_finite():
    turns = _clustered_turns()
    router = _fit_router(turns, whitening_dim=16, softwhite_alpha=0.5)

    state = router.state_dict()
    assert list(state) == [
        "router_schema_version",
        "softwhite_mean",
        "softwhite_proj",
        "centroids",
        "balance_bias",
        "idf_weights",
    ]
    assert int(state["router_schema_version"]) == ROUTER_SCHEMA_VERSION == 2
    assert state["softwhite_proj"].shape == (16, 48) and state["centroids"].shape == (32, 16)
    assert state["balance_bias"].shape == (32,) and state["idf_weights"].numel() == 0
    assert router.log_priors is router.balance_bias  # the old name reads the one buffer

    # unit centroids and unit whitened turns: every similarity is a cosine, so exp(sim / tau) cannot underflow
    assert all(bool(torch.isfinite(tensor).all()) for tensor in state.values())
    assert torch.allclose(router.centroids.norm(dim=-1), torch.ones(32), atol=1e-5)
    whitened = torch.nn.functional.normalize((turns - router.softwhite_mean) @ router.softwhite_proj.t(), dim=-1)
    cosines = whitened @ router.centroids.t()
    assert float(cosines.abs().max()) <= 1.0 + 1e-5
    assert float(torch.exp(cosines / 0.1).min()) > 0.0  # float32, the fit's tau
    assert float(router.balance_bias.abs().max()) <= BALANCE_BIAS_CLAMP
    assert abs(float(router.balance_bias.mean())) < 0.1  # hot banks below zero, cold banks above

    # no dead bank column: the fit turns spread over the banks
    load = torch.bincount(router.route_pooled_turns(turns).reshape(-1), minlength=32)
    assert int((load > 0).sum()) >= 24
    stats = router.fit_stats
    assert 0.0 < stats["pc1_variance_ratio"] <= stats["retained_variance_ratio"] <= 1.0 + 1e-6
    assert stats["eff_dim"] == 16

    # a hidden size below whitening_dim keeps every direction (eff_dim = hidden)
    small = Hyb13Router(hidden_size=48, total_banks=8)
    assert small.softwhite_proj.shape == (48, 48) and small.centroids.shape == (8, 48)
    assert torch.equal(small.softwhite_proj, torch.eye(48))

    # a state dict of the previous schema is refused as a whole
    old_schema = {name: tensor for name, tensor in state.items() if name != "router_schema_version"}
    with pytest.raises(RuntimeError, match="router_schema_version"):
        Hyb13Router(hidden_size=48, total_banks=32, top_m=4, whitening_dim=16).load_state_dict(old_schema)


def test_fit_is_driven_by_its_seed_and_leaves_the_global_rng_alone():
    turns = _clustered_turns()
    torch.manual_seed(123)
    expected_next = torch.rand(4)

    torch.manual_seed(123)
    first = _fit_router(turns, seed=7)
    assert torch.equal(torch.rand(4), expected_next)  # the fit neither seeded nor drew from the global RNG

    torch.manual_seed(999)  # whatever the global RNG holds, the same seed gives the same router
    second = _fit_router(turns, seed=7)
    for name, tensor in first.state_dict().items():
        assert torch.equal(tensor, second.state_dict()[name]), name

    other = _fit_router(turns, seed=8)
    assert not torch.equal(first.centroids, other.centroids)  # the seed, not corpus order, picks the seeding
    assert torch.equal(first.softwhite_proj, other.softwhite_proj)  # the whitening does not depend on it


def test_fit_orders_banks_in_four_semantic_waves():
    router = _fit_router(_clustered_turns(), total_banks=32)
    cosines = router.centroids @ router.centroids.t()
    wave = torch.arange(32) // 8
    same_wave = (wave[:, None] == wave[None, :]) & ~torch.eye(32, dtype=torch.bool)
    cross_wave = wave[:, None] != wave[None, :]
    assert float(cosines[same_wave].mean()) > float(cosines[cross_wave].mean())  # neighbours share a wave

    assert prm_fit_router.wave_bank_ranges(256) == [(0, 64), (64, 128), (128, 192), (192, 256)]
    assert prm_fit_router.wave_bank_ranges(32) == [(0, 8), (8, 16), (16, 24), (24, 32)]
    assert prm_fit_router.wave_bank_ranges(6) == [(0, 6)]
    unordered = _fit_router(_clustered_turns(num_turns=512), total_banks=6)  # not a multiple of four: one run
    assert torch.allclose(unordered.centroids.norm(dim=-1), torch.ones(6), atol=1e-5)


# --------------------------------------------------------------------------------------------------------------------
# Held-out gate: active banks overall and per wave, source purity
# --------------------------------------------------------------------------------------------------------------------


def _one_hot_router(total_banks: int = 256, top_m: int = 1) -> Hyb13Router:
    """Bank ``k`` is the ``k``-th axis: a turn routes to the banks of its largest coordinates."""
    router = Hyb13Router(hidden_size=total_banks, total_banks=total_banks, top_m=top_m)
    router.centroids.copy_(torch.eye(total_banks))
    return router


def _judge(router: Hyb13Router, banks: list[int], **kwargs) -> dict:
    vectors = torch.eye(router.total_banks)[banks].repeat(3, 1)
    return prm_fit_router.holdout_quality(router, vectors, torch.ones(vectors.shape[0], dtype=torch.int64), **kwargs)


def test_holdout_gate_rejects_weakly_active_routers_and_thin_waves():
    router = _one_hot_router()

    weak = _judge(router, list(range(120)))  # 120 of 256 banks active: the old floor of 64 let this through
    assert not weak["passed"] and weak["active_banks"] == 120
    assert "active banks 120 < 200" in weak["failures"]
    assert weak["load_max_over_mean"] <= 2.5  # the load gate is not what rejects it
    assert weak["thresholds"]["min_active_banks"] == 200
    assert weak["thresholds"]["min_wave_active_banks"] == [50, 50, 50, 50]

    thin = _judge(router, list(range(192)) + list(range(192, 210)))  # 210 active, but wave 3 holds 18
    assert thin["active_banks"] == 210 and [wave["active_banks"] for wave in thin["waves"]] == [64, 64, 64, 18]
    assert thin["failures"] == ["wave 3 (banks 192..255) active banks 18 < 50"] and not thin["passed"]

    full = _judge(router, list(range(256)))
    assert full["passed"] and full["failures"] == [] and full["active_banks"] == 256
    assert full["source_purity"] is None and "pc1_variance_ratio" in full

    relaxed = _judge(router, list(range(120)), min_active_banks=100, min_wave_active_banks=0)
    assert relaxed["passed"]

    # a small router is held to at most all of its banks, overall and per wave
    small = _judge(_one_hot_router(total_banks=8), list(range(8)))
    assert small["passed"] and small["thresholds"]["min_active_banks"] == 8
    assert small["thresholds"]["min_wave_active_banks"] == [2, 2, 2, 2]
    assert not _judge(_one_hot_router(total_banks=8), list(range(7)))["passed"]


def test_source_purity_compares_same_source_and_cross_source_bank_overlap():
    router = _one_hot_router(total_banks=16)
    gen = torch.Generator().manual_seed(0)
    # source 0 routes to banks 0..3, source 1 to banks 2..5: they share banks 2 and 3 only
    banks = torch.cat([torch.randint(0, 4, (400,), generator=gen), torch.randint(2, 6, (400,), generator=gen)])
    sources = torch.cat([torch.zeros(400, dtype=torch.int64), torch.ones(400, dtype=torch.int64)])
    vectors = torch.eye(16)[banks]
    active = torch.ones(800, dtype=torch.int64)

    report = prm_fit_router.holdout_quality(
        router, vectors, active, sources=sources, source_files=["a.jsonl", "b.jsonl"], seed=3
    )
    purity = report["source_purity"]
    assert purity["sources"] == ["a.jsonl", "b.jsonl"]
    assert purity["same_source_pairs"] > 1000 and purity["cross_source_pairs"] > 1000
    assert 0.15 < purity["same_source_jaccard"] < 0.35  # two turns of one source share a bank 1 time in 4
    assert 0.05 < purity["cross_source_jaccard"] < 0.20  # across sources 1 time in 8
    assert purity["purity_ratio"] == pytest.approx(purity["same_source_jaccard"] / purity["cross_source_jaccard"])
    assert purity["purity_ratio"] > 1.3
    again = prm_fit_router.holdout_quality(
        router, vectors, active, sources=sources, source_files=["a.jsonl", "b.jsonl"], seed=3
    )
    assert again["source_purity"] == purity  # the pairs come from the seed

    single = prm_fit_router.holdout_quality(router, vectors, active, sources=torch.zeros(800, dtype=torch.int64))
    assert single["source_purity"] is None


# --------------------------------------------------------------------------------------------------------------------
# Corpus selection: per-document turn cap, source weights, document-level IDF
# --------------------------------------------------------------------------------------------------------------------


def _fit_settings(tmp_path: Path, corpus: str | list[str], *extra: str) -> prm_fit_router.FitSettings:
    args = prm_fit_router.build_arg_parser().parse_args(cli_args(tmp_path, corpus, *extra))
    return prm_fit_router._settings_from_args(args)


def _tracked_dataset_factory(corpus: str | list[str], seq_len: int = 512):
    files = [corpus] if isinstance(corpus, str) else corpus

    def make_dataset():
        return prm_fit_router.SourceTrackedCPTDataset(
            files, tokenizer=word_tokenizer, seq_len=seq_len, vocab_size=VOCAB, strict_schema=True
        )

    return make_dataset


def _scan(tmp_path: Path, corpus: str | list[str], *extra: str, make_dataset=None):
    settings = _fit_settings(tmp_path, corpus, *extra)
    router = Hyb13Router(hidden_size=HIDDEN, total_banks=8, top_m=2)
    make_dataset = make_dataset or _tracked_dataset_factory(corpus)
    return settings, router, prm_fit_router.scan_corpus(make_dataset, settings, router, VOCAB)


def test_capped_turn_ordinals_are_even_keyed_and_within_the_document():
    picked = prm_fit_router.capped_turn_ordinals(doc_hash=1234, seed=42, num_turns=500, max_turns=8)
    assert len(picked) == 8 and min(picked) >= 0 and max(picked) < 500
    ordered = sorted(picked)
    assert all(55 <= b - a <= 70 for a, b in zip(ordered[:-1], ordered[1:], strict=True))  # one per stretch of 62.5
    assert picked == prm_fit_router.capped_turn_ordinals(doc_hash=1234, seed=42, num_turns=500, max_turns=8)
    assert picked != prm_fit_router.capped_turn_ordinals(doc_hash=1234, seed=43, num_turns=500, max_turns=8)
    assert picked != prm_fit_router.capped_turn_ordinals(doc_hash=1235, seed=42, num_turns=500, max_turns=8)
    assert prm_fit_router.capped_turn_ordinals(doc_hash=5, seed=0, num_turns=9, max_turns=8) <= frozenset(range(9))
    assert len(prm_fit_router.capped_turn_ordinals(doc_hash=5, seed=0, num_turns=9, max_turns=8)) == 8


def test_max_turns_per_doc_keeps_one_long_trace_from_owning_the_fit(tmp_path):
    corpus = write_text_corpus(tmp_path / "mixed.jsonl", num_docs=60)
    append_long_trace(corpus, num_messages=500)

    _, _, unlimited = _scan(tmp_path, corpus, "--max-turns-per-doc", "0")
    settings, router, capped = _scan(tmp_path, corpus, "--max-turns-per-doc", "8")
    assert settings.max_turns_per_doc == 8 and unlimited.capped_doc_turns == {} and unlimited.capped_turns == 0

    # only the trace is over the cap; it keeps 8 of its turns, on whichever side of the split it fell
    assert len(capped.capped_doc_turns) == 1
    ((trace_hash, trace_turns),) = capped.capped_doc_turns.items()
    assert trace_turns > 100
    unlimited_turns = unlimited.fit_turns + unlimited.holdout_turns
    capped_turns = capped.fit_turns + capped.holdout_turns
    assert capped.capped_turns == trace_turns - 8 and capped_turns == unlimited_turns - (trace_turns - 8)
    assert unlimited_turns > 2 * capped_turns  # uncapped, the trace alone outweighs the 60 other documents
    assert sum(capped.source_turns.values()) == capped_turns

    # pass 2 pools exactly the turns pass 1 counted, the trace's from the same keyed draw
    hf_config = synthetic_hf_config(num_layers=4, vocab_size=VOCAB)
    prefix = KimiK31FrozenPrefix(
        KimiK31PrefixConfig.from_hf_config(hf_config), DictTensorSource(synthetic_hf_tensors(hf_config, seed=0)), 2
    )
    make_dataset = _tracked_dataset_factory(corpus)
    pooled = prm_fit_router.pool_corpus(
        make_dataset, settings, capped.num_samples, prefix, router, capped_doc_turns=capped.capped_doc_turns
    )
    assert pooled.fit_vectors.shape == (capped.fit_turns, HIDDEN)
    assert pooled.holdout_vectors.shape == (capped.holdout_turns, HIDDEN)
    assert pooled.holdout_sources.shape == (capped.holdout_turns,) and pooled.source_files == capped.source_files
    again = prm_fit_router.pool_corpus(
        make_dataset, settings, capped.num_samples, prefix, router, capped_doc_turns=capped.capped_doc_turns
    )
    assert torch.equal(again.fit_vectors, pooled.fit_vectors)
    assert trace_hash in capped.fit_doc_hashes | capped.holdout_doc_hashes


def test_idf_counts_a_document_once_however_many_packed_pieces_it_spans(tmp_path):
    corpus = write_text_corpus(tmp_path / "mixed.jsonl", num_docs=60)
    append_long_trace(corpus, num_messages=500)
    _, router, scan = _scan(tmp_path, corpus, "--holdout-fraction", "0.01")

    fit_documents = len(scan.fit_doc_hashes)
    assert scan.fit_segments > fit_documents  # sample boundaries cut documents (the trace into many pieces)
    assert scan.idf_documents == fit_documents  # yet each is one IDF document
    assert router.idf_weights.shape == (VOCAB,)
    # idf = log((docs + 1) / (doc_freq + 1)) + 1 with doc_freq <= docs: never below 1, as a per-piece count of a
    # token every piece of the trace holds could push it
    assert float(router.idf_weights.min()) >= 1.0 - 1e-6

    pieces = [(7, torch.tensor([1, 2, 3])), (7, torch.tensor([3, 4])), (9, torch.tensor([4, 4, 5]))]
    merged = [tokens.tolist() for tokens in prm_fit_router._merge_document_pieces(pieces)]
    assert merged == [[1, 2, 3, 4], [4, 5]]
    counted = Hyb13Router(hidden_size=8, total_banks=4, top_m=2)
    assert counted.fit_idf(prm_fit_router._merge_document_pieces(pieces), vocab_size=6) == 2
    expected = torch.log(torch.tensor(3.0) / torch.tensor([1.0, 2.0, 2.0, 2.0, 3.0, 2.0])) + 1.0
    assert torch.allclose(counted.idf_weights, expected)  # token 3 sits in both pieces of document 7: counted once


def test_source_weights_keep_a_keyed_share_of_each_input_file(tmp_path):
    heavy = write_text_corpus(tmp_path / "heavy.jsonl", num_docs=200, seed=1)
    light = write_text_corpus(tmp_path / "light.jsonl", num_docs=200, seed=2)
    corpus = [heavy, light]

    settings, _, scan = _scan(tmp_path, corpus, "--source-weights", "light.jsonl=0.25")
    assert settings.source_weights == (("light.jsonl", 0.25),)
    by_file = {Path(path).name: index for index, path in enumerate(scan.source_files)}
    heavy_idx, light_idx = by_file["heavy.jsonl"], by_file["light.jsonl"]
    assert scan.source_documents[heavy_idx] == 200 and scan.source_skipped_documents[heavy_idx] == 0
    kept = scan.source_documents[light_idx]
    assert 20 <= kept <= 90 and scan.source_skipped_documents[light_idx] == 200 - kept
    assert len(scan.fit_doc_hashes | scan.holdout_doc_hashes) == 200 + kept

    _, _, again = _scan(tmp_path, corpus, "--source-weights", json.dumps({"light.jsonl": 0.25}))
    assert again.source_documents == scan.source_documents and again.fit_doc_hashes == scan.fit_doc_hashes
    _, _, everything = _scan(tmp_path, corpus)
    assert everything.source_documents[light_idx] == 200

    # weights are relative: the heaviest file is read in full, the last matching pattern wins
    keep = prm_fit_router.source_keep_probabilities
    assert keep(["/x/a.jsonl", "/x/b.jsonl"], (("a.jsonl", 2.0), ("*/b.jsonl", 1.0))) == [1.0, 0.5]
    assert keep(["/x/a.jsonl", "/x/b.jsonl"], ()) == [1.0, 1.0]
    with pytest.raises(ValueError, match="match no input file"):
        keep(["/x/a.jsonl"], (("missing.jsonl", 1.0),))
    with pytest.raises(ValueError, match="pattern=weight"):
        prm_fit_router.parse_source_weights(["light.jsonl"])
    with pytest.raises(ValueError, match="finite and >= 0"):
        prm_fit_router.parse_source_weights(["light.jsonl=-1"])

    # a dataset that does not name its sources cannot be weighted by source
    def plain_dataset():
        return JSONLCPTStreamDataset(
            corpus, tokenizer=word_tokenizer, seq_len=512, vocab_size=VOCAB, strict_schema=True
        )

    with pytest.raises(ValueError, match="SourceTrackedCPTDataset"):
        _scan(tmp_path, corpus, "--source-weights", "light.jsonl=0.25", make_dataset=plain_dataset)


# --------------------------------------------------------------------------------------------------------------------
# CLI gates
# --------------------------------------------------------------------------------------------------------------------


def test_cli_new_arguments_reach_the_settings_and_the_report(tmp_path):
    defaults = _fit_settings(tmp_path, "corpus.jsonl")
    assert (defaults.max_turns_per_doc, defaults.whitening_dim, defaults.softwhite_alpha) == (8, 256, 0.5)
    assert (defaults.min_holdout_active_banks, defaults.min_wave_active_banks) == (200, 50)
    assert defaults.source_weights == ()
    for bad in (["--whitening-dim", "0"], ["--softwhite-alpha", "1.5"], ["--source-weights", "no-weight"]):
        with pytest.raises(SystemExit):
            _fit_settings(tmp_path, "corpus.jsonl", *bad)

    # two sources with disjoint vocabularies, a small router: every new knob set, every new report field written
    first = write_text_corpus(tmp_path / "first.jsonl", num_docs=300, seed=1, words=WORD_POOL[:1000])
    second = write_text_corpus(tmp_path / "second.jsonl", num_docs=300, seed=2, words=WORD_POOL[1000:])
    argv = cli_args(
        tmp_path,
        [first, second],
        *["--prm-total-banks", "8", "--prm-top-m", "2", "--whitening-dim", "16", "--softwhite-alpha", "0.75"],
        *["--max-turns-per-doc", "4", "--source-weights", "second.jsonl=0.8"],
        *["--min-holdout-active-banks", "4", "--min-wave-active-banks", "0"],
    )
    status = prm_fit_router.main(argv, tokenizer=word_tokenizer)
    report = json.loads((tmp_path / "router_report.json").read_text())

    assert status in (prm_fit_router.EXIT_OK, prm_fit_router.EXIT_QUALITY_REJECTED)
    assert report["schema"] == prm_fit_router.REPORT_SCHEMA and report["status"] in ("accepted", "rejected")
    settings = report["settings"]
    assert (settings["max_turns_per_doc"], settings["whitening_dim"], settings["softwhite_alpha"]) == (4, 16, 0.75)
    assert settings["source_weights"] == [["second.jsonl", 0.8]]
    assert (settings["min_holdout_active_banks"], settings["min_wave_active_banks"]) == (4, 0)

    scan = report["corpus_scan"]
    assert [Path(source["path"]).name for source in scan["sources"]] == ["first.jsonl", "second.jsonl"]
    assert scan["sources"][0]["documents"] == 300 and scan["sources"][0]["skipped_documents"] == 0
    assert scan["sources"][1]["documents"] + scan["sources"][1]["skipped_documents"] == 300
    assert scan["sources"][1]["skipped_documents"] > 0
    assert scan["idf_documents"] == scan["fit_documents"] and scan["fit_turns"] >= 16 * 8

    holdout = report["holdout"]
    assert holdout["thresholds"]["min_active_banks"] == 4
    assert holdout["thresholds"]["min_wave_active_banks"] == [0, 0, 0, 0]
    assert len(holdout["waves"]) == 4 and [wave["banks"] for wave in holdout["waves"]][0] == [0, 2]
    assert 0.0 < holdout["pc1_variance_ratio"] <= 1.0
    assert holdout["pc1_healthy"] == (holdout["pc1_variance_ratio"] < 0.40)
    purity = holdout["source_purity"]
    assert [Path(path).name for path in purity["sources"]] == ["first.jsonl", "second.jsonl"]
    assert purity["same_source_pairs"] > 0 and purity["cross_source_pairs"] > 0
    assert 0.0 <= purity["cross_source_jaccard"] <= 1.0 and 0.0 <= purity["same_source_jaccard"] <= 1.0
    if status == prm_fit_router.EXIT_OK:
        saved = torch.load(tmp_path / "router_hyb13.pt")
        assert saved["softwhite_proj"].shape == (16, HIDDEN) and saved["centroids"].shape == (8, 16)
        assert int(saved["router_schema_version"]) == ROUTER_SCHEMA_VERSION


def test_cli_refuses_fewer_than_16x256_content_turns_before_any_forward(tmp_path, monkeypatch):
    corpus = write_text_corpus(tmp_path / "small.jsonl", num_docs=600)

    def no_forward(*args, **kwargs):
        raise AssertionError("the prefix must not run when the turn floor is not met")

    monkeypatch.setattr(prm_fit_router, "pool_corpus", no_forward)
    status = prm_fit_router.main(cli_args(tmp_path, corpus), tokenizer=word_tokenizer)

    assert status == prm_fit_router.EXIT_INSUFFICIENT_TURNS
    assert not (tmp_path / "router_hyb13.pt").exists()
    report = json.loads((tmp_path / "router_report.json").read_text())
    assert report["status"] == "insufficient_turns" and report["output"] is None
    assert report["min_fit_turns"] == 16 * 256 and "4096" in report["error"]


def test_cli_rejects_a_degenerate_router_and_leaves_no_router_file(tmp_path):
    corpus = write_text_corpus(tmp_path / "degenerate.jsonl", num_docs=7000, shared_prefix_words=12)
    stale = tmp_path / "router_hyb13.pt"
    stale.write_bytes(b"older router")
    status = prm_fit_router.main(cli_args(tmp_path, corpus, "--overwrite"), tokenizer=word_tokenizer)

    assert status == prm_fit_router.EXIT_QUALITY_REJECTED
    assert not stale.exists()  # a rejected fit leaves nothing a trainer could load
    report = json.loads((tmp_path / "router_report.json").read_text())
    assert report["status"] == "rejected" and report["output"] is None
    holdout = report["holdout"]
    assert not holdout["passed"] and holdout["active_banks"] < 200
    assert any("active banks" in failure for failure in holdout["failures"])
    assert report["corpus_scan"]["fit_turns"] >= 16 * 256


def test_cli_accepts_a_router_the_trainer_loads_and_routes_identically(tmp_path):
    checkpoint, _ = write_synthetic_checkpoint(tmp_path / "ckpt")
    corpus = write_text_corpus(tmp_path / "corpus.jsonl", num_docs=7000)
    status = prm_fit_router.main(cli_args(tmp_path, corpus, checkpoint=checkpoint), tokenizer=word_tokenizer)
    assert status == prm_fit_router.EXIT_OK

    router_path = tmp_path / "router_hyb13.pt"
    report = json.loads((tmp_path / "router_report.json").read_text())
    assert report["status"] == "accepted"
    assert report["output"]["sha256"] == hashlib.sha256(router_path.read_bytes()).hexdigest()
    assert report["router_layer_idx"] == 2 and report["seed"] == 42
    assert report["model"]["layers_run"] == ["L0:kda+dense", "L1:kda+moe", "L2:kda+moe"]
    assert report["model"]["shards_read"] == ["model-00001-of-00002.safetensors"]
    assert report["holdout"]["active_banks"] >= 200 and report["holdout"]["load_max_over_mean"] <= 2.5
    assert [wave["banks"] for wave in report["holdout"]["waves"]] == [[0, 64], [64, 128], [128, 192], [192, 256]]
    assert all(wave["active_banks"] >= 50 for wave in report["holdout"]["waves"])
    assert 0.0 < report["holdout"]["pc1_variance_ratio"] <= 1.0
    assert report["holdout"]["source_purity"] is None  # one input file: nothing to compare
    assert report["corpus_scan"]["fit_turns"] >= 4096 and report["corpus"]["files"][0]["bytes"] > 0

    # the trainer's own loaders
    loaded = Hyb13Router(hidden_size=HIDDEN, total_banks=256, top_m=4, turn_window=2048)
    load_stage1_router_state(loaded, str(router_path))
    trainer_args = SimpleNamespace(
        prm_router_path=str(router_path),
        random_init_for_smoke=False,
        fill_steps=1,
        polish_steps=0,
        stage2_benchmark_steps=0,
    )
    model_config = SimpleNamespace(hidden_size=HIDDEN, prm_total_banks=256, prm_top_m=4, prm_turn_window=2048)
    trainer_router = _build_stage1_router(trainer_args, model_config, torch.device("cpu"))
    assert loaded.idf_weights.shape == (VOCAB,)
    assert loaded.softwhite_proj.shape == (HIDDEN, HIDDEN) and loaded.centroids.shape == (256, HIDDEN)
    assert torch.allclose(loaded.centroids.norm(dim=-1), torch.ones(256), atol=1e-5)

    # the fit entry is deterministic: refitting in-process gives the saved router bit for bit
    args = prm_fit_router.build_arg_parser().parse_args(cli_args(tmp_path, corpus, checkpoint=checkpoint))
    settings = prm_fit_router._settings_from_args(args)
    prefix, _ = load_kimi_k31_prefix(str(checkpoint), 2, kda_backend="torch")

    def make_dataset():
        return JSONLCPTStreamDataset(
            [corpus], tokenizer=word_tokenizer, seq_len=512, vocab_size=VOCAB, strict_schema=True
        )

    refit = prm_fit_router.fit_stage1_router(
        settings, make_dataset=make_dataset, prefix=prefix, device=torch.device("cpu")
    )
    for name, tensor in refit.router.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name]) and torch.equal(
            tensor, trainer_router.state_dict()[name]
        )

    # same input, same banks: the trainer's PRMMicrobatchContext routing at layer 2 vs the offline router
    sample = next(iter(make_dataset()))
    offsets, spans, sys_lens = packed_sample_documents(sample)
    hidden = prefix(sample.input_ids, offsets)  # the padding is one more document, as in the trainer's microbatch
    config = SimpleNamespace(
        prm_mount_layers={3}, prm_router_layer_idx=2, prm_cutoff_layer_idx=3, prm_active_banks=None
    )
    ctx = PRMMicrobatchContext.from_packed_sample(config, sample, stage1_router=trainer_router)
    ctx.maybe_route(2, hidden.unsqueeze(1))
    checked = 0
    for doc_idx in range(len(sample.doc_hashes)):
        start, end = offsets[doc_idx], offsets[doc_idx + 1]
        tokens = sample.input_ids[start:end]
        offline_turns, offline_tokens, offline_mask = refit.router.route_turns(
            hidden[start:end], spans[doc_idx], token_ids=tokens, system_prefix_len=sys_lens[doc_idx]
        )
        assert torch.equal(ctx.active_bank_ids[start:end, 0], offline_tokens)
        assert torch.equal(ctx.prm_active_mask[start:end, 0], offline_mask)
        pooled = refit.router.pool_sequence_turns(
            hidden[start:end], spans[doc_idx], token_ids=tokens, system_prefix_len=sys_lens[doc_idx]
        )
        assert torch.equal(refit.router.route_pooled_turns(pooled.vectors), offline_turns)
        checked += pooled.vectors.shape[0]
    assert checked > 0


def test_cli_turn_spans_follow_the_trainer_on_chat_documents(tmp_path):
    """Chat documents: the fit pools exactly the turns the trainer routes (system prefix off, causal anchors)."""
    corpus = write_chat_corpus(tmp_path / "chat.jsonl", num_docs=40)
    dataset = JSONLCPTStreamDataset(
        [corpus], tokenizer=word_tokenizer, seq_len=256, vocab_size=VOCAB, strict_schema=True
    )
    settings = prm_fit_router._settings_from_args(
        prm_fit_router.build_arg_parser().parse_args(cli_args(tmp_path, corpus))
    )
    for sample in dataset:
        offsets, spans, sys_lens = packed_sample_documents(sample)
        segments = list(prm_fit_router._sample_segments(sample, settings))
        assert len(segments) == len(sample.doc_hashes)
        for doc_idx, segment in enumerate(segments):
            assert segment.spans == spans[doc_idx] and segment.sys_len == sys_lens[doc_idx]
            for start, end in segment.pool_windows():
                assert start >= segment.sys_len and end <= offsets[doc_idx + 1] - offsets[doc_idx]
            assert segment.holdout == prm_fit_router.is_holdout_document(segment.doc_hash, 42, 0.3)


# --------------------------------------------------------------------------------------------------------------------
# Frozen K3.1 prefix
# --------------------------------------------------------------------------------------------------------------------


def test_prefix_builds_and_reads_only_layers_0_to_2(tmp_path):
    checkpoint, tensors = write_synthetic_checkpoint(tmp_path / "ckpt", num_layers=6)
    prefix, source = load_kimi_k31_prefix(str(checkpoint), 2, kda_backend="torch")

    assert len(prefix.layers) == 3
    touched = {int(m.group(1)) for name in source.read_names if (m := re.search(r"\.layers\.(\d+)\.", name))}
    assert touched == {0, 1, 2}
    assert source.shards_read() == ["model-00001-of-00002.safetensors"]  # the deeper shard is never opened
    assert all(".layers." in name or name.endswith("embed_tokens.weight") for name in source.read_names)

    # the MLA layer 3 is out of reach of the KDA-only prefix
    config = KimiK31PrefixConfig.from_hf_config(json.loads((checkpoint / "config.json").read_text()))
    assert [config.layer_kind(i) for i in range(4)] == ["kda+dense", "kda+moe", "kda+moe", "mla+moe"]
    with pytest.raises(NotImplementedError, match="KDA layers only"):
        KimiK31FrozenPrefix(config, DictTensorSource(tensors), 3)

    # the safetensors and in-memory sources build the same prefix; documents are isolated; forward is causal
    reference = KimiK31FrozenPrefix(config, DictTensorSource(tensors), 2)
    ids = torch.randint(0, VOCAB - 2, (160,), generator=torch.Generator().manual_seed(1))
    out = prefix(ids, [0, 60, 160])
    assert out.shape == (160, HIDDEN) and out.dtype == torch.bfloat16
    assert torch.equal(out, reference(ids, [0, 60, 160]))
    assert torch.equal(out[60:], prefix(ids[60:]))
    assert torch.allclose(prefix(ids[60:100]).float(), out[60:100].float(), atol=2e-2, rtol=2e-2)


def test_kda_chunked_torch_port_matches_the_recurrence_per_document():
    gen = torch.Generator().manual_seed(0)
    seq_len, heads, dim = 150, 3, 16
    q = torch.nn.functional.normalize(torch.randn(seq_len, heads, dim, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(seq_len, heads, dim, generator=gen), dim=-1)
    v = torch.randn(seq_len, heads, dim, generator=gen)
    g = -5.0 * torch.sigmoid(torch.randn(seq_len, heads, dim, generator=gen))
    beta = torch.rand(seq_len, heads, generator=gen)
    cu = [0, 70, 71, 150]
    chunked = kda_chunk_torch(q, k, v, g, beta, cu_seqlens=cu, chunk_size=32)
    recurrent = torch.cat(
        [
            kda_recurrent_reference(q[s:e], k[s:e], v[s:e], g[s:e], beta[s:e])
            for s, e in zip(cu[:-1], cu[1:], strict=True)
        ]
    )
    assert torch.allclose(chunked, recurrent, atol=1e-5, rtol=1e-4)
