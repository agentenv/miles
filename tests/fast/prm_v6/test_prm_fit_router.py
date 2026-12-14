# tests/fast/prm_v6/test_prm_fit_router.py
"""Stage-1 router offline fit: streaming pooling, the 16 x M turn floor, the held-out quality gate, a router file the
trainer loads, and the frozen K3.1 prefix that reads layers 0..2 only. CPU only, no Megatron."""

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


def write_text_corpus(path: Path, num_docs: int, seed: int = 0, shared_prefix_words: int = 0) -> str:
    """Plain-text CPT documents (one turn each). ``shared_prefix_words`` makes every document open with the same
    words, longer than any causal anchor: every turn then pools from the same few hidden states (degenerate)."""
    rng = random.Random(seed)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(num_docs):
            words = ["same"] * shared_prefix_words + [rng.choice(WORD_POOL) for _ in range(rng.randint(24, 64))]
            f.write(json.dumps({"text": " ".join(words)}) + "\n")
    return str(path)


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


def cli_args(tmp_path: Path, corpus: str, *extra: str, checkpoint: Path | None = None) -> list[str]:
    model = ["--hf-checkpoint", str(checkpoint)] if checkpoint is not None else ["--synthetic-smoke"]
    return [
        *model,
        "--jsonl-data",
        corpus,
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
# CLI gates
# --------------------------------------------------------------------------------------------------------------------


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
    assert not holdout["passed"] and holdout["active_banks"] < 64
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
    assert report["holdout"]["active_banks"] >= 64 and report["holdout"]["load_max_over_mean"] <= 2.5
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
