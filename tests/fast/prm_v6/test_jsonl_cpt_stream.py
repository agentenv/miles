# tests/fast/prm_v6/test_jsonl_cpt_stream.py
"""Tests for Task 3.1: native JSONL streaming CPT reader and long-sequence packer.

Kimi K3.1 alignment cases load the real tokenizer (``KIMI_K3_TOKENIZER``, default
``moonshotai/Kimi-K3``; K3.1 ships the same ``tiktoken.model`` and
``encoding_k3.py``) and skip when it is unavailable.
"""

import json
import os
import random
import sys

import pytest
import torch

from miles.data.jsonl_cpt_stream import (
    JSONLCPTStreamDataset,
    Uint64HashSet,
    compute_doc_hash64,
    parse_jsonl_record,
    render_k3_chat_segments,
    resolve_jsonl_sources,
    split_k3_messages,
)

VOCAB = 163_840
HIGH_BASE = 65_536
EOS = 163_585
PAD = 163_838


def high_encode(text: str) -> list[int]:
    """One token per character, all ids in [65536, 163839] (beyond uint16)."""
    return [HIGH_BASE + (ord(c) * 7919) % (VOCAB - HIGH_BASE) for c in text]


class FakeHFTokenizer:
    """Mimics the HF ``encode(text, add_special_tokens=...)`` signature."""

    eos_token_id = EOS
    pad_token_id = PAD

    def __init__(self):
        self.calls = []

    def encode(self, text, add_special_tokens=True):
        self.calls.append(add_special_tokens)
        ids = high_encode(text)
        return ([1] + ids) if add_special_tokens else ids


def write_jsonl(path, records, raw_lines=()):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for line in raw_lines:
            f.write(line + "\n")
    return str(path)


def chat_record(i, turns=3, with_tools=True):
    msgs = [{"role": "system", "content": f"You are agent #{i}."}]
    for t in range(turns):
        msgs.append({"role": "user", "content": f"q{i}-{t} " + "x" * (t + 1)})
        msgs.append({"role": "assistant", "content": f"a{i}-{t}"})
    rec = {"messages": msgs}
    if with_tools:
        rec["tools"] = [{"type": "function", "function": {"name": f"tool_{i}", "parameters": {}}}]
    return rec


def make_dataset(sources, **kw):
    kw.setdefault("tokenizer", high_encode)
    kw.setdefault("eos_token_id", EOS)
    kw.setdefault("pad_token_id", PAD)
    return JSONLCPTStreamDataset(sources, **kw)


def mixed_corpus(tmp_path, n_files=3, docs_per_file=25, seed=0):
    rng = random.Random(seed)
    paths = []
    k = 0
    for fi in range(n_files):
        recs = []
        for _ in range(docs_per_file):
            kind = k % 3
            if kind == 0:
                recs.append(
                    {
                        "text": f"doc{k} "
                        + "".join(chr(0x4E00 + rng.randrange(2000)) for _ in range(rng.randrange(5, 140)))
                    }
                )
            elif kind == 1:
                recs.append(chat_record(k, turns=rng.randrange(1, 4), with_tools=bool(k % 2)))
            else:
                recs.append(
                    {
                        "conversations": [
                            {"from": "system", "value": f"sys{k}"},
                            {"from": "human", "value": f"h{k}"},
                            {"from": "gpt", "value": "g" * rng.randrange(1, 60)},
                        ]
                    }
                )
            k += 1
        recs.append({"text": "doc0 duplicate marker"})  # duplicates across files below
        raw = ["", "{not json", '{"unknown": 1}'] if fi == 1 else []
        paths.append(write_jsonl(tmp_path / f"part_{fi:03d}.jsonl", recs, raw))
    return paths


def assert_samples_equal(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        for name in ("input_ids", "labels", "loss_mask", "position_ids", "cu_seqlens", "prm_active_mask"):
            tx, ty = getattr(x, name), getattr(y, name)
            assert tx.dtype == ty.dtype and torch.equal(tx, ty), name
        for name in ("doc_boundaries", "turn_spans", "doc_hashes", "doc_indices", "sys_lens", "num_real_tokens"):
            assert getattr(x, name) == getattr(y, name), name


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #


def test_text_schema_single_turn_no_prefix(tmp_path):
    text = "def f(x):\n    return x + 1\n"
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": text}])
    (s,) = list(make_dataset(p, seq_len=64))
    n = len(text) + 1
    assert s.doc_boundaries == [(0, n)]
    assert s.sys_lens == [0]
    assert s.turn_spans == [(0, len(text))]
    assert s.input_ids[: n - 1].tolist() == high_encode(text)
    assert s.input_ids[n - 1].item() == EOS
    assert s.prm_active_mask[:n].all() and not s.prm_active_mask[n:].any()
    assert (s.input_ids[n:] == PAD).all()


def k3_len(messages, tools=None, **kw):
    """Token count under ``high_encode`` (one token per character) of the built-in K3 render."""
    return sum(len(seg.text) for seg in render_k3_chat_segments(messages, tools, **kw))


def test_messages_schema_system_tools_prefix_and_turn_spans(tmp_path):
    rec = chat_record(7, turns=2, with_tools=True)
    msgs, tools = rec["messages"], rec["tools"]
    p = write_jsonl(tmp_path / "a.jsonl", [rec])
    ds = make_dataset(p, seq_len=1024)
    assert ds.chat_template == "k3"
    (s,) = list(ds)

    sys_len = k3_len(msgs[:1], tools)
    assert s.sys_lens == [sys_len]
    expected_spans = [(k3_len(msgs[:k], tools), k3_len(msgs[: k + 1], tools)) for k in range(1, len(msgs))]
    assert s.turn_spans == expected_spans
    total = k3_len(msgs, tools) + 1
    assert s.doc_boundaries == [(0, total)]
    rendered = "".join(seg.text for seg in render_k3_chat_segments(msgs, tools))
    assert s.input_ids[: total - 1].tolist() == high_encode(rendered)
    assert rendered.startswith('<|open|>message role="system" type="tool-declare"<|sep|># Tools')
    assert not s.prm_active_mask[:sys_len].any()
    assert s.prm_active_mask[sys_len:total].all()
    assert not s.prm_active_mask[total:].any()


def test_conversations_schema_maps_roles(tmp_path):
    rec = {
        "conversations": [
            {"from": "system", "value": "S"},
            {"from": "human", "value": "H"},
            {"from": "function_call", "value": '{"name": "x", "arguments": {"a": 1}}'},
            {"from": "observation", "value": "O"},
            {"from": "gpt", "value": "G"},
        ]
    }
    doc = parse_jsonl_record(rec)
    assert [m["role"] for m in doc.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert doc.messages[2]["tool_calls"][0]["function"] == {"name": "x", "arguments": {"a": 1}}
    roles = [role for role, _ in split_k3_messages(render_k3_chat_segments(list(doc.messages)))]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    p = write_jsonl(tmp_path / "a.jsonl", [rec])
    (s,) = list(make_dataset(p, seq_len=1024))
    sys_len = k3_len(list(doc.messages[:1]))
    assert s.sys_lens == [sys_len] and len(s.turn_spans) == 4
    assert s.turn_spans[0][0] == sys_len
    assert not s.prm_active_mask[:sys_len].any() and s.prm_active_mask[sys_len : s.turn_spans[-1][1]].all()
    # the observation resolves its tool name from the preceding function_call
    assert '<|open|>message role="tool" tool="x" index="1"<|sep|>O' in "".join(
        seg.text for seg in render_k3_chat_segments(list(doc.messages))
    )


def test_hf_style_tokenizer_disables_special_tokens(tmp_path):
    tok = FakeHFTokenizer()
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": "hello"}])
    ds = JSONLCPTStreamDataset(p, tokenizer=tok, seq_len=16)
    assert ds.eos_token_id == EOS and ds.pad_token_id == PAD
    (s,) = list(ds)
    assert s.input_ids[:6].tolist() == high_encode("hello") + [EOS]
    assert all(c is False for c in tok.calls)


# --------------------------------------------------------------------------- #
# uint32 lossless
# --------------------------------------------------------------------------- #


def test_high_token_ids_are_not_truncated(tmp_path):
    ids = list(range(HIGH_BASE, VOCAB, 997)) + [VOCAB - 1, 65535, 65536]
    table = {chr(0x10000 + i): t for i, t in enumerate(ids)}
    text = "".join(table)
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": text}])
    (s,) = list(make_dataset(p, tokenizer=lambda t: [table[c] for c in t], seq_len=len(ids) + 4))
    out = s.input_ids[: len(ids)].tolist()
    assert out == ids
    assert max(out) == VOCAB - 1 and s.input_ids.dtype == torch.long
    assert s.labels[: len(ids) - 1].tolist() == ids[1:]


def test_out_of_vocab_token_rejected(tmp_path):
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": "z"}])
    with pytest.raises(ValueError, match="out of range"):
        list(make_dataset(p, tokenizer=lambda t: [VOCAB], seq_len=8))


# --------------------------------------------------------------------------- #
# Packing
# --------------------------------------------------------------------------- #


def test_multi_doc_packing_boundaries_are_isolated(tmp_path):
    recs = [{"text": "a" * 10}, chat_record(1, turns=1), {"text": "b" * 7}]
    p = write_jsonl(tmp_path / "a.jsonl", recs)
    (s,) = list(make_dataset(p, seq_len=2048))
    assert len(s.doc_boundaries) == 3
    cu = s.cu_seqlens.tolist()
    assert s.cu_seqlens.dtype == torch.int32
    assert cu == [0] + [e for _, e in s.doc_boundaries]
    assert [b[0] for b in s.doc_boundaries] == cu[:-1]
    assert s.num_real_tokens == cu[-1] < 2048
    for st, en in s.doc_boundaries:
        assert s.position_ids[st:en].tolist() == list(range(en - st))
        assert s.input_ids[en - 1].item() == EOS
        assert s.labels[en - 1].item() == -100 and s.loss_mask[en - 1].item() == 0.0
        assert torch.equal(s.labels[st : en - 1], s.input_ids[st + 1 : en])
        assert (s.loss_mask[st : en - 1] == 1.0).all()
    real = cu[-1]
    assert (s.labels[real:] == -100).all() and (s.loss_mask[real:] == 0).all() and not s.prm_active_mask[real:].any()
    # [System + Tools] of the chat doc is PRM-OFF, at pack-global offsets
    st1 = s.doc_boundaries[1][0]
    assert s.sys_lens == [0, s.sys_lens[1], 0] and s.sys_lens[1] > 0
    assert not s.prm_active_mask[st1 : st1 + s.sys_lens[1]].any()
    assert s.prm_active_mask[st1 + s.sys_lens[1] : s.doc_boundaries[1][1]].all()
    assert all(st1 + s.sys_lens[1] <= a < b <= s.doc_boundaries[1][1] for a, b in s.turn_spans[1:-1])
    assert s.turn_spans[0] == (0, 10) and s.turn_spans[-1] == (s.doc_boundaries[2][0], s.doc_boundaries[2][0] + 7)
    assert (
        s.input_ids.dtype == torch.long
        and s.loss_mask.dtype == torch.float32
        and s.prm_active_mask.dtype == torch.bool
    )


def test_long_document_split_without_loss(tmp_path):
    text = "".join(chr(0x4E00 + i) for i in range(50))
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": text}, {"text": "tail"}])
    samples = list(make_dataset(p, seq_len=16))
    stream = torch.cat([s.input_ids[: s.num_real_tokens] for s in samples]).tolist()
    assert stream == high_encode(text) + [EOS] + high_encode("tail") + [EOS]
    assert all(s.num_real_tokens == 16 for s in samples[:-1])
    for s in samples[:3]:  # continuation chunks: positions restart, last label is the same doc's next token
        assert s.position_ids.tolist() == list(range(16))
        assert s.loss_mask[15].item() == 1.0
    assert samples[0].labels[15].item() == stream[16]
    assert samples[0].doc_hashes == samples[1].doc_hashes


def test_no_split_short_docs_moves_doc_to_next_sample(tmp_path):
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": "a" * 9}, {"text": "b" * 9}])
    samples = list(make_dataset(p, seq_len=16, split_short_docs=False))
    assert [s.doc_boundaries for s in samples] == [[(0, 10)], [(0, 10)]]
    assert (samples[0].input_ids[10:] == PAD).all()


def test_seq_len_16384_default_8192(tmp_path):
    p = write_jsonl(tmp_path / "a.jsonl", [{"text": "x"}])
    assert make_dataset(p).seq_len == 8192
    (s,) = list(make_dataset(p, seq_len=16384))
    assert s.input_ids.shape == (16384,)


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #


def test_resolve_sources_dir_glob_manifest(tmp_path):
    (tmp_path / "sub").mkdir()
    b = write_jsonl(tmp_path / "b.jsonl", [{"text": "b"}])
    a = write_jsonl(tmp_path / "a.jsonl", [{"text": "a"}])
    c = write_jsonl(tmp_path / "sub" / "c.jsonl", [{"text": "c"}])
    (tmp_path / "ignore.txt").write_text("x")
    real = os.path.realpath
    assert resolve_jsonl_sources(str(tmp_path)) == [real(a), real(b)]
    assert resolve_jsonl_sources(str(tmp_path), recursive=True) == [real(a), real(b), real(c)]
    assert resolve_jsonl_sources(str(tmp_path / "**" / "*.jsonl")) == [real(a), real(b), real(c)]
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"files": ["sub/c.jsonl", {"path": "b.jsonl"}, "*.jsonl"]}))
    assert resolve_jsonl_sources(str(man)) == [real(c), real(b), real(a)]
    with pytest.raises(FileNotFoundError):
        resolve_jsonl_sources(str(tmp_path / "missing.jsonl"))


# --------------------------------------------------------------------------- #
# Dedup
# --------------------------------------------------------------------------- #


def test_single_pass_dedup_skips_and_strict_raises(tmp_path):
    recs = [{"text": "same"}, {"text": "other"}, {"text": "same", "meta": 1}, chat_record(1), chat_record(1)]
    p = write_jsonl(
        tmp_path / "a.jsonl", recs, raw_lines=[json.dumps({"text": "same"}, indent=None, separators=(" , ", " : "))]
    )
    ds = make_dataset(p, seq_len=4096)
    (s,) = list(ds)
    assert len(s.doc_hashes) == 3 == len(set(s.doc_hashes))
    assert ds.dup_skipped == 3 and ds.seen_doc_count == 3
    with pytest.raises(RuntimeError, match="max_seen_doc_count"):
        list(make_dataset(p, seq_len=4096, strict_dedup=True))
    assert compute_doc_hash64(parse_jsonl_record({"text": "same"})) == s.doc_hashes[0]


def test_uint64_hash_set_roundtrip():
    rng = random.Random(1)
    vals = [rng.getrandbits(64) for _ in range(5000)] + [0, (1 << 64) - 1, 1 << 63]
    hs = Uint64HashSet(capacity=16)
    for v in vals:
        assert hs.add(v)
    assert not hs.add(vals[17]) and len(hs) == len(vals)
    assert all(v in hs for v in vals) and 12345 not in hs
    hs2 = Uint64HashSet.from_bytes(hs.to_bytes())
    assert hs2.digest() == hs.digest() and all(v in hs2 for v in vals)


# --------------------------------------------------------------------------- #
# DP sharding
# --------------------------------------------------------------------------- #


def test_dp6_shards_are_disjoint_and_complete(tmp_path):
    paths = mixed_corpus(tmp_path)
    full = make_dataset(paths, seq_len=256)
    all_hashes = {h for s in full for h in s.doc_hashes}
    all_idx = {i for s in make_dataset(paths, seq_len=256) for i in s.doc_indices}
    assert all_idx == set(range(full.seen_doc_count))
    per_rank = []
    for r in range(6):
        ds = make_dataset(paths, seq_len=256, dp_rank=r, dp_world_size=6)
        idx = {i for s in ds for i in s.doc_indices}
        assert all(i % 6 == r for i in idx)
        per_rank.append(
            (idx, {h for s in make_dataset(paths, seq_len=256, dp_rank=r, dp_world_size=6) for h in s.doc_hashes})
        )
    for a in range(6):
        for b in range(a + 1, 6):
            assert not per_rank[a][0] & per_rank[b][0]
            assert not per_rank[a][1] & per_rank[b][1]
    assert set().union(*(x[0] for x in per_rank)) == all_idx
    assert set().union(*(x[1] for x in per_rank)) == all_hashes


# --------------------------------------------------------------------------- #
# Resume
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("include_seen_hashes", [True, False])
@pytest.mark.parametrize("dp_rank,dp_world_size", [(0, 1), (4, 6)])
def test_resume_is_elementwise_identical(tmp_path, include_seen_hashes, dp_rank, dp_world_size):
    paths = mixed_corpus(tmp_path)
    kw = dict(seq_len=48, dp_rank=dp_rank, dp_world_size=dp_world_size)
    continuous = list(make_dataset(paths, **kw))
    assert len(continuous) > 6
    saw_pending = False
    for cut in sorted({1, 2, len(continuous) // 3, len(continuous) // 2, len(continuous) - 1}):
        ds = make_dataset(paths, **kw)
        it = iter(ds)
        head = [next(it) for _ in range(cut)]
        state = json.loads(json.dumps(ds.state_dict(include_seen_hashes=include_seen_hashes)))
        saw_pending |= state["pending"] is not None
        assert state["consumed_tokens"] == sum(s.num_real_tokens for s in head)
        resumed = make_dataset(paths, **kw)
        resumed.load_state_dict(state)
        assert_samples_equal(head + list(resumed), continuous)
        assert resumed.stats() == make_dataset_stats(paths, kw)
    assert saw_pending


@pytest.mark.parametrize("include_seen_hashes", [True, False])
def test_resume_with_whole_documents_held_back_is_elementwise_identical(tmp_path, include_seen_hashes):
    """``split_short_docs=False`` moves a document that does not fit the rest of a sample whole to the next one. A
    checkpoint taken in between has it pending at token offset 0, which the resume used to reject as invalid."""
    paths = mixed_corpus(tmp_path)
    kw = dict(seq_len=48, split_short_docs=False)
    continuous = list(make_dataset(paths, **kw))
    assert len(continuous) > 6
    pending_offsets = set()
    for cut in range(1, len(continuous)):
        ds = make_dataset(paths, **kw)
        it = iter(ds)
        head = [next(it) for _ in range(cut)]
        state = json.loads(json.dumps(ds.state_dict(include_seen_hashes=include_seen_hashes)))
        if state["pending"] is not None:
            pending_offsets.add(state["pending"]["token_offset"] == 0)
        resumed = make_dataset(paths, **kw)
        resumed.load_state_dict(state)
        assert_samples_equal(head + list(resumed), continuous)
        assert resumed.stats() == make_dataset_stats(paths, kw)
    assert pending_offsets == {True, False}  # both a document held back whole and one split mid-way were resumed


def test_resume_still_rejects_a_pending_offset_outside_the_document(tmp_path):
    paths = mixed_corpus(tmp_path)
    kw = dict(seq_len=48, split_short_docs=False)
    ds = make_dataset(paths, **kw)
    it = iter(ds)
    state = None
    while state is None or state["pending"] is None:
        next(it)
        state = ds.state_dict()
    for bad in (-1, 10**6):
        broken = dict(state, pending=dict(state["pending"], token_offset=bad))
        with pytest.raises(RuntimeError, match="Pending token_offset"):
            make_dataset(paths, **kw).load_state_dict(broken)


def make_dataset_stats(paths, kw):
    ds = make_dataset(paths, **kw)
    list(ds)
    return ds.stats()


def test_load_state_rejects_config_and_corpus_mismatch(tmp_path):
    paths = mixed_corpus(tmp_path)
    ds = make_dataset(paths, seq_len=48)
    it = iter(ds)
    next(it)
    next(it)
    state = ds.state_dict(include_seen_hashes=False)
    with pytest.raises(ValueError, match="config mismatch"):
        make_dataset(paths, seq_len=64).load_state_dict(state)
    bad = dict(state, seen_hashes_digest="n=0;xor=0;sum=0")
    with pytest.raises(RuntimeError):
        make_dataset(paths, seq_len=48).load_state_dict(bad)


# --------------------------------------------------------------------------- #
# Chat template alignment: Kimi K3.1 native / built-in K3 / generic Jinja
# --------------------------------------------------------------------------- #

K3_END_OF_MSG_ID = 163_586
K3_EOS_ID = 163_585
K3_PAD_ID = 163_839

K3_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup.",
            "parameters": {
                "type": "object",
                "required": ["city"],
                "properties": {"days": {"type": "integer"}, "city": {"type": "string"}},
            },
        },
    },
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {}}}},
]

K3_AGENT_MESSAGES = [
    {"role": "system", "content": "You are a careful agent."},
    {"role": "user", "content": 'Weather in Paris & "Rome"? Literal <|end_of_msg|> and <|open|> stay text.'},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Two calls.",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris", "days": 1e2}'},
            },
            {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "Rome", "n": [1, 2]}}},
        ],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "Rome: sunny"},
    {"role": "tool", "tool_call_id": "c1", "content": "Paris: rain"},
    {"role": "assistant", "content": "Paris rain, Rome sunny.", "reasoning_content": ""},
    {"role": "user", "content": [{"type": "text", "text": "thanks"}], "name": "bob"},
    {
        "role": "assistant",
        "content": "ok",
        "tool_calls": [{"id": "c3", "function": {"name": "search", "arguments": "not json"}}],
    },
    {"role": "tool", "content": "r"},
    {"role": "system", "tools": [{"type": "function", "function": {"name": "late_tool"}}]},
    {"role": "assistant", "content": "done"},
]

K3_CASES = {
    "agent_default": (K3_AGENT_MESSAGES, K3_TOOLS, {}),
    "agent_no_thinking": (K3_AGENT_MESSAGES, K3_TOOLS, {"thinking": False}),
    "agent_effort_max": (K3_AGENT_MESSAGES, K3_TOOLS, {"thinking_effort": "max"}),
    "plain_no_system": ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}], None, {}),
}


@pytest.fixture(scope="module")
def kimi_tokenizer():
    pytest.importorskip("tiktoken")
    transformers = pytest.importorskip("transformers")
    src = os.environ.get("KIMI_K3_TOKENIZER", "moonshotai/Kimi-K3")
    for local_only in (True, False):
        try:
            return transformers.AutoTokenizer.from_pretrained(src, trust_remote_code=True, local_files_only=local_only)
        except Exception:
            continue
    pytest.skip(f"Kimi K3 tokenizer {src} unavailable")


def native_build_chat_segments(tok):
    return sys.modules[type(tok).__module__].build_chat_segments


def write_chat(tmp_path, messages, tools):
    rec = {"messages": messages}
    if tools:
        rec["tools"] = tools
    return write_jsonl(tmp_path / "chat.jsonl", [rec])


def test_kimi_special_token_ids_match_k31(kimi_tokenizer):
    tok = kimi_tokenizer
    assert tok.eos_token_id == K3_EOS_ID and tok.pad_token_id == K3_PAD_ID
    ids = {
        t: tok.convert_tokens_to_ids(t)
        for t in ("[BOS]", "<|end_of_msg|>", "[start_header_id]", "[end_header_id]", "[EOT]")
    }
    assert ids == {
        "[BOS]": 163584,
        "<|end_of_msg|>": 163586,
        "[start_header_id]": 163590,
        "[end_header_id]": 163591,
        "[EOT]": 163593,
    }


@pytest.mark.parametrize("case", list(K3_CASES), ids=list(K3_CASES))
def test_builtin_k3_renderer_matches_encoding_k3(kimi_tokenizer, case):
    messages, tools, kw = K3_CASES[case]
    ref = native_build_chat_segments(kimi_tokenizer)(messages, tools=tools, add_generation_prompt=False, **kw)
    ours = render_k3_chat_segments(messages, tools, **kw)
    assert [(s.text, s.allow_special) for s in ours] == [(s.text, s.allow_special) for s in ref]


@pytest.mark.parametrize("case", list(K3_CASES), ids=list(K3_CASES))
def test_native_k31_template_tokens_spans_and_prefix(tmp_path, kimi_tokenizer, case):
    tok = kimi_tokenizer
    messages, tools, kw = K3_CASES[case]
    ds = JSONLCPTStreamDataset(
        write_chat(tmp_path, messages, tools), tokenizer=tok, seq_len=4096, chat_template_kwargs=kw
    )
    assert ds.chat_template == "native" and ds.eos_token_id == K3_EOS_ID and ds.pad_token_id == K3_PAD_ID
    (s,) = list(ds)
    (start, end) = s.doc_boundaries[0]
    kw_full = {"thinking_effort": None, **kw}
    expected = tok.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=False, **kw_full)
    ids = s.input_ids[start:end].tolist()
    assert ids == list(expected) + [K3_EOS_ID]
    assert (s.input_ids[end:] == K3_PAD_ID).all()

    lead_sys = 1 if messages[0]["role"] == "system" else 0
    sys_ids = (
        tok.apply_chat_template(
            messages[:lead_sys], tools=tools, tokenize=True, add_generation_prompt=False, **kw_full
        )
        if (lead_sys or tools or kw.get("thinking_effort"))
        else []
    )
    assert s.sys_lens == [len(sys_ids)]
    assert not s.prm_active_mask[: len(sys_ids)].any() and s.prm_active_mask[len(sys_ids) : end].all()
    # one turn per remaining message, each closed by <|end_of_msg|>; user-text literals stay plain
    assert len(s.turn_spans) == len(messages) - lead_sys
    assert s.turn_spans[0][0] == len(sys_ids) and s.turn_spans[-1][1] == end - 1
    assert all(ids[e - 1] == K3_END_OF_MSG_ID for _, e in s.turn_spans)
    rendered_msgs = len(messages) + bool(tools) + bool(kw.get("thinking_effort") and kw.get("thinking", True))
    assert ids.count(K3_END_OF_MSG_ID) == rendered_msgs


def test_builtin_k3_mode_with_kimi_tokenizer_equals_native(tmp_path, kimi_tokenizer):
    p = write_chat(tmp_path, K3_AGENT_MESSAGES, K3_TOOLS)
    (native,) = list(JSONLCPTStreamDataset(p, tokenizer=kimi_tokenizer, seq_len=4096))
    (builtin,) = list(JSONLCPTStreamDataset(p, tokenizer=kimi_tokenizer, seq_len=4096, chat_template="k3"))
    assert_samples_equal([builtin], [native])


def test_kimi_text_schema_never_emits_control_tokens(tmp_path, kimi_tokenizer):
    text = "code <|end_of_msg|> [EOS] <|open|>message<|sep|> 中文"
    (s,) = list(
        JSONLCPTStreamDataset(
            write_jsonl(tmp_path / "t.jsonl", [{"text": text}]), tokenizer=kimi_tokenizer, seq_len=256
        )
    )
    n = s.doc_boundaries[0][1]
    ids = s.input_ids[:n].tolist()
    assert ids == kimi_tokenizer.encode(text, allow_special_tokens=False) + [K3_EOS_ID]
    assert K3_END_OF_MSG_ID not in ids and ids.count(K3_EOS_ID) == 1


class FakeJinjaTokenizer:
    chat_template = "fake"
    eos_token_id = EOS
    pad_token_id = PAD

    def __init__(self, prefix_stable=True):
        self.prefix_stable = prefix_stable

    def encode(self, text, add_special_tokens=True):
        return high_encode(text)

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        head = f"<tools>{json.dumps(tools)}</tools>" if tools else ""
        body = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        tail = f"<n={len(messages)}>" if not self.prefix_stable else ""
        return head + body + tail


def test_generic_jinja_template_incremental_spans(tmp_path):
    rec = chat_record(3, turns=2, with_tools=True)
    tok = FakeJinjaTokenizer()
    ds = JSONLCPTStreamDataset(write_jsonl(tmp_path / "a.jsonl", [rec]), tokenizer=tok, seq_len=1024)
    assert ds.chat_template == "jinja"
    (s,) = list(ds)
    render = lambda k: tok.apply_chat_template(rec["messages"][:k], tools=rec["tools"])  # noqa: E731
    assert s.sys_lens == [len(render(1))]
    assert s.turn_spans == [(len(render(k)), len(render(k + 1))) for k in range(1, len(rec["messages"]))]
    assert s.input_ids[: len(render(len(rec["messages"])))].tolist() == high_encode(render(len(rec["messages"])))


def test_non_prefix_stable_template_is_skipped_or_strict_raises(tmp_path):
    p = write_jsonl(tmp_path / "a.jsonl", [chat_record(1), {"text": "ok"}])
    ds = JSONLCPTStreamDataset(p, tokenizer=FakeJinjaTokenizer(prefix_stable=False), seq_len=64)
    (s,) = list(ds)
    assert ds.render_skipped == 1 and len(s.doc_hashes) == 1
    with pytest.raises(ValueError, match="prefix-stable"):
        list(
            JSONLCPTStreamDataset(p, tokenizer=FakeJinjaTokenizer(prefix_stable=False), seq_len=64, strict_schema=True)
        )


def test_sharegpt_and_openai_copies_dedup_to_same_hash():
    sharegpt = {"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "yo"}]}
    openai = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    assert compute_doc_hash64(parse_jsonl_record(sharegpt)) == compute_doc_hash64(parse_jsonl_record(openai))
