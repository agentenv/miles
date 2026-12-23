# miles/data/jsonl_cpt_stream.py
"""Native JSONL streaming CPT reader and long-sequence packer for PRM-V6.

Reads raw JSONL corpora (single file, directory, glob or JSON manifest) line by
line from byte offsets, parses the ``text`` / ``messages`` / ``conversations``
schemas, tokenizes losslessly into ``uint32`` ids (vocab up to 163,840), and
greedily packs documents into fixed ``seq_len`` samples with strict per-document
isolation (``cu_seqlens``, ``position_ids`` reset, cross-document ``loss_mask``).

Chat rendering (``chat_template``):

* ``"native"`` -- the tokenizer module ships ``build_chat_segments`` (Kimi K3 /
  K3.1 ``encoding_k3.py``). Segments are encoded exactly like the tokenizer's
  ``apply_chat_template(tokenize=True, add_generation_prompt=False)``: control
  markers as special tokens, user / tool text as plain text.
* ``"jinja"`` -- any HF tokenizer with a chat template; each message is the
  text delta of an incremental ``apply_chat_template`` render (the template
  must be prefix-stable).
* ``"k3"`` -- built-in renderer reproducing ``encoding_k3.build_chat_segments``
  (``add_generation_prompt=False``) for tokenizers without a native renderer
  or plain ``encode(str)`` callables.
* ``"auto"`` (default) picks native, then jinja, then k3.

Rendered messages are split at their boundaries; the leading run of system
messages (K3 tool declaration, optional thinking-effort message, system prompts)
is the ``[System + Tool Schemas]`` prefix (``sys_len``, ``prm_active_mask=False``).
The following messages are grouped into causal turns: every assistant message
and the user / tool messages since the previous assistant message (or since the
prefix) are one ``turn_spans`` entry ``(turn_start, assistant_end)``. Only the
assistant tokens are supervised (``loss_mask = 1``); the user / tool prompt of a
turn has ``loss_mask = 0`` / ``labels = -100``, so
``runtime_context.causal_anchor_end`` ends the Stage-1 anchor exactly at the
first assistant token: the banks are pooled from the prompt and the whole
response is PRM-active, as at inference. An assistant message that directly
follows another one extends that turn. Trailing user / tool messages without a
response are unsupervised and belong to no turn.

Plain-text anchors (both off by default):

* ``prepend_doc_metadata_header`` puts one line built from the record's
  ``title`` / ``repo`` / ``path`` / ``source`` (top level, or under ``metadata``
  / ``meta``) in front of a ``text`` document. It is ordinary supervised
  content; the dedup hash ignores it.
* ``carry_prev_anchor_tokens = N`` starts the continuation of a document cut by
  ``seq_len`` with the last ``min(N, tokens already emitted)`` tokens of the
  previous piece as unsupervised context (``loss_mask = 0``, ``labels = -100``,
  ``prm_active_mask = False``, listed in ``carry_lens``). The anchor of the
  continued turn then ends at its first new token, so the new tokens are
  routed from tokens that precede them and are all PRM-active.

Determinism contract (identical on every DP rank):

* Every rank scans every line in the same order, parses it and computes the
  content hash ``doc_hash64`` (SHA-256 of the canonical normalized document,
  first 8 bytes little-endian). Duplicates are dropped globally
  (``max_seen_doc_count = 1``) before any index is assigned.
* Each unique, non-empty document receives a global ``doc_idx``; rank ``r`` owns
  documents with ``doc_idx % dp_world_size == r``. Only owned documents are
  tokenized, so ranks are mutually exclusive and their union is complete.
* ``state_dict()`` captures the read cursor (``file_idx``, ``byte_offset``), the
  global ``doc_idx``, the dedup set (or just its digest) and the packing residue
  (location + token offset of a partially emitted document). Restoring re-seeks
  and re-tokenizes, so the continuation is element-wise identical to an
  uninterrupted run.

Packing semantics:

* ``eos_token_id`` (if any) is appended to every document.
* A document that does not fit the remaining space is split; its continuation
  starts the next sample as a new segment with ``position_ids`` reset to 0.
  With ``split_short_docs=False`` documents no longer than ``seq_len`` are moved
  whole to the next sample instead (the current one is padded).
* ``labels[i] = input_ids[i + 1]`` inside a segment. The last position of a
  segment is labelled with the next token of the same document when the
  document continues in the next sample, otherwise ``-100`` (never the first
  token of another document). Padding, the prompt tokens of a chat document
  and carried context are ``-100`` / ``loss_mask = 0``.
* ``cu_seqlens`` covers the real (non-padding) segments: ``[0, e_1, ..., e_k]``.
"""

from __future__ import annotations

import base64
import glob
import hashlib
import inspect
import json
import logging
import os
import struct
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

STATE_VERSION = 2
DEFAULT_VOCAB_SIZE = 163_840
_U64 = 1 << 64
_I64_SIGN = 1 << 63
_UNSUPPORTED_SUFFIXES = (".gz", ".zst", ".bz2", ".xz", ".lz4")
CHAT_TEMPLATE_MODES = ("auto", "native", "jinja", "k3")

_MESSAGE_ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "tool": "tool",
    "function": "tool",
    "ipython": "tool",
}
_CONVERSATION_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "function_call": "assistant",
    "observation": "tool",
    "tool": "tool",
    "function": "tool",
}


class _RenderError(ValueError):
    """A record that parses as JSON but cannot be rendered by the chat template."""


# --------------------------------------------------------------------------- #
# Source resolution
# --------------------------------------------------------------------------- #


def _check_supported(path: str) -> None:
    if path.endswith(_UNSUPPORTED_SUFFIXES):
        raise ValueError(f"Compressed JSONL is not seekable by byte offset; decompress first: {path}")


def _list_dir(path: str, recursive: bool) -> list[str]:
    if recursive:
        found = []
        for root, dirs, files in os.walk(path):
            dirs.sort()
            found.extend(os.path.join(root, f) for f in files if f.endswith(".jsonl"))
        return sorted(found, key=lambda p: os.path.relpath(p, path))
    return sorted(
        os.path.join(path, f)
        for f in os.listdir(path)
        if f.endswith(".jsonl") and os.path.isfile(os.path.join(path, f))
    )


def _load_manifest(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("files", "shards", "sources", "paths"):
            if key in data:
                data = data[key]
                break
        else:
            raise ValueError(f"Manifest {path} must be a list or contain one of files/shards/sources/paths")
    if not isinstance(data, list):
        raise ValueError(f"Manifest {path} entries must be a list")
    base = os.path.dirname(os.path.abspath(path))
    entries = []
    for entry in data:
        if isinstance(entry, dict):
            entry = entry.get("path")
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"Invalid manifest entry in {path}: {entry!r}")
        entries.append(entry if os.path.isabs(entry) else os.path.join(base, entry))
    return entries


def resolve_jsonl_sources(
    sources: str | os.PathLike | Sequence[str | os.PathLike], recursive: bool = False
) -> list[str]:
    """Expand files / directories / globs / JSON manifests into an ordered list of JSONL files.

    Directories and globs are sorted lexicographically; manifests keep their
    order (relative entries resolve against the manifest directory). Duplicate
    paths keep their first occurrence.
    """
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    out: list[str] = []
    seen: set[str] = set()
    visiting: set[str] = set()

    def add(path: str) -> None:
        real = os.path.realpath(path)
        if real not in seen:
            _check_supported(real)
            seen.add(real)
            out.append(real)

    def expand(src: str) -> None:
        src = os.path.expanduser(os.fspath(src))
        if glob.has_magic(src):
            for match in sorted(glob.glob(src, recursive=True)):
                if os.path.isdir(match):
                    expand(match)
                elif match.endswith(".jsonl"):
                    add(match)
            return
        if os.path.isdir(src):
            for p in _list_dir(src, recursive):
                add(p)
            return
        if not os.path.isfile(src):
            raise FileNotFoundError(f"JSONL source not found: {src}")
        if src.endswith(".json"):
            real = os.path.realpath(src)
            if real in visiting:
                raise ValueError(f"Manifest cycle detected at {src}")
            visiting.add(real)
            for entry in _load_manifest(src):
                expand(entry)
            visiting.discard(real)
            return
        add(src)

    for s in sources:
        expand(s)
    if not out:
        raise ValueError(f"No JSONL files resolved from sources={list(map(os.fspath, sources))}")
    return out


# --------------------------------------------------------------------------- #
# Schema parsing
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NormalizedDoc:
    """Schema-independent document: raw text, or OpenAI-style messages + tools."""

    kind: str  # "text" | "chat"
    text: str = ""
    messages: tuple[dict[str, Any], ...] = ()
    tools: Any = None
    meta_header: str = ""  # optional one-line header of a text document; not part of the dedup hash

    def is_empty(self) -> bool:
        return not self.text if self.kind == "text" else not self.messages

    def canonical_bytes(self) -> bytes:
        payload = {"kind": self.kind, "text": self.text, "messages": list(self.messages), "tools": self.tools}
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _check_content(content: Any) -> None:
    if content is not None and not isinstance(content, (str, list)):
        raise ValueError(f"Message content must be a string, a list of parts or null, got {type(content).__name__}")


def _parse_tools(tools: Any) -> Any:
    if tools is None or tools == "" or tools == []:
        return None
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except json.JSONDecodeError as e:
            raise ValueError(f"'tools' string is not valid JSON: {e}") from e
    if not isinstance(tools, list):
        raise ValueError("'tools' must be a list of tool schemas")
    return tools or None


def _function_call_to_tool_calls(value: Any) -> list[dict[str, Any]] | None:
    """ShareGPT ``function_call`` value (``{"name", "arguments"}`` JSON or a list of them) -> ``tool_calls``."""
    try:
        obj = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return None
    calls = obj if isinstance(obj, list) else [obj]
    if not calls or not all(isinstance(c, dict) and isinstance(c.get("name"), str) for c in calls):
        return None
    return [
        {"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments", c.get("parameters"))}}
        for c in calls
    ]


def _parse_messages(msgs: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(msgs, list):
        raise ValueError("'messages' must be a list")
    out = []
    for m in msgs:
        if not isinstance(m, dict) or "role" not in m:
            raise ValueError(f"Invalid message entry: {m!r}")
        role = _MESSAGE_ROLE_MAP.get(str(m["role"]).lower())
        if role is None:
            raise ValueError(f"Unknown message role {m['role']!r}")
        _check_content(m.get("content"))
        out.append({**m, "role": role})
    return tuple(out)


def _parse_conversations(convs: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(convs, list):
        raise ValueError("'conversations' must be a list")
    out = []
    for c in convs:
        if not isinstance(c, dict) or "from" not in c:
            raise ValueError(f"Invalid conversation entry: {c!r}")
        src = str(c["from"]).lower()
        role = _CONVERSATION_ROLE_MAP.get(src)
        if role is None:
            raise ValueError(f"Unknown conversation role {c['from']!r}")
        value = c.get("value")
        _check_content(value)
        tool_calls = _function_call_to_tool_calls(value) if src == "function_call" else None
        msg: dict[str, Any] = {"role": role, "content": "" if tool_calls else value}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        if role == "tool" and c.get("name"):
            msg["name"] = c["name"]
        out.append(msg)
    return tuple(out)


_METADATA_HEADER_KEYS = ("title", "repo", "path", "source")
_METADATA_HEADER_MAX_CHARS = 200


def build_doc_metadata_header(obj: dict[str, Any]) -> str:
    """One ``"title: ... | repo: ... | path: ... | source: ..."`` line (newline-terminated) from a record's
    metadata, read at the top level and then under ``metadata`` / ``meta``; ``""`` when it has none."""
    nested = next((obj[key] for key in ("metadata", "meta") if isinstance(obj.get(key), dict)), {})
    parts = []
    for key in _METADATA_HEADER_KEYS:
        value = obj.get(key, nested.get(key))
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            continue
        value = " ".join(str(value).split())[:_METADATA_HEADER_MAX_CHARS]
        if value:
            parts.append(f"{key}: {value}")
    return " | ".join(parts) + "\n" if parts else ""


def parse_jsonl_record(obj: Any, metadata_header: bool = False) -> NormalizedDoc:
    """Normalize one JSON object of schema ``messages`` / ``conversations`` / ``text``. With ``metadata_header``
    a ``text`` document also carries :func:`build_doc_metadata_header`."""
    if not isinstance(obj, dict):
        raise ValueError(f"JSONL record must be an object, got {type(obj).__name__}")
    if "messages" in obj:
        return NormalizedDoc(
            kind="chat", messages=_parse_messages(obj["messages"]), tools=_parse_tools(obj.get("tools"))
        )
    if "conversations" in obj:
        return NormalizedDoc(
            kind="chat", messages=_parse_conversations(obj["conversations"]), tools=_parse_tools(obj.get("tools"))
        )
    if "text" in obj:
        if not isinstance(obj["text"], str):
            raise ValueError("'text' must be a string")
        header = build_doc_metadata_header(obj) if metadata_header else ""
        return NormalizedDoc(kind="text", text=obj["text"], meta_header=header)
    raise ValueError(f"Unrecognized JSONL schema; keys={sorted(obj)[:8]}")


def compute_doc_hash64(doc: NormalizedDoc) -> int:
    """SHA-256 of the canonical normalized document truncated to uint64 (little-endian)."""
    return struct.unpack("<Q", hashlib.sha256(doc.canonical_bytes()).digest()[:8])[0]


# --------------------------------------------------------------------------- #
# Built-in Kimi K3 / K3.1 XTML renderer (mirrors encoding_k3.build_chat_segments,
# add_generation_prompt=False, no image prompts / tool_choice / response_format)
# --------------------------------------------------------------------------- #

K3_OPEN, K3_CLOSE, K3_SEP, K3_END_OF_MSG = "<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"
_K3_IMAGE_PLACEHOLDER = "<|kimi_image_placeholder|>"
_K3_THINKING_EFFORTS = ("low", "high", "max")


class ChatSegment(NamedTuple):
    text: str
    allow_special: bool = False


def _k3_seg(out: list[ChatSegment], text: Any, special: bool = False) -> None:
    text = str(text)
    if text:
        out.append(ChatSegment(text, special))


def _k3_open(out: list[ChatSegment], tag: str, attrs: Sequence[tuple[str, Any]] = ()) -> None:
    _k3_seg(out, K3_OPEN, True)
    _k3_seg(out, tag)
    for key, value in attrs:
        for piece in (f" {key}", '="', str(value).replace("&", "&amp;").replace('"', "&quot;"), '"'):
            _k3_seg(out, piece)
    _k3_seg(out, K3_SEP, True)


def _k3_close(out: list[ChatSegment], tag: str, end_of_msg: bool = False) -> None:
    _k3_seg(out, K3_CLOSE, True)
    _k3_seg(out, tag)
    _k3_seg(out, K3_SEP, True)
    if end_of_msg:
        _k3_seg(out, K3_END_OF_MSG, True)


def _k3_content(out: list[ChatSegment], content: Any) -> None:
    if isinstance(content, str):
        _k3_seg(out, content)
    elif content is not None:
        for part in content:
            if part["type"] in ("image", "image_url"):
                _k3_seg(out, _K3_IMAGE_PLACEHOLDER, True)
            else:
                _k3_seg(out, part["text"])


def _deep_sort(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _deep_sort(v) for k, v in sorted(obj.items())}
    if isinstance(obj, list):
        return [_deep_sort(v) for v in obj]
    return obj


def _xtml_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    return "object" if isinstance(value, dict) else "array"


def _parse_arguments_object(s: str) -> list[tuple[str, str, str]]:
    """One-level JSON object parse keeping the original literal text of non-string values."""
    ws = " \t\n\r"
    decoder = json.JSONDecoder(strict=False)
    i = 0

    def skip() -> None:
        nonlocal i
        while i < len(s) and s[i] in ws:
            i += 1

    def decode(at: int) -> tuple[Any, int]:
        try:
            return decoder.raw_decode(s, idx=at)
        except json.JSONDecodeError as e:
            raise ValueError(str(e)) from e

    skip()
    if i >= len(s) or s[i] != "{":
        raise ValueError("JSON arguments must be an object")
    i += 1
    skip()
    if i >= len(s):
        raise ValueError("Unexpected end of JSON object")
    parsed: list[tuple[str, str, str]] = []
    if s[i] == "}":
        return parsed
    while True:
        key, i = decode(i)
        if not isinstance(key, str):
            raise ValueError(f"JSON object key must be a string, got {key!r}")
        skip()
        if i >= len(s) or s[i] != ":":
            raise ValueError(f"Expects ':' after {key}")
        i += 1
        skip()
        start = i
        value, i = decode(i)
        parsed.append((key, _xtml_type(value), value if isinstance(value, str) else s[start:i]))
        skip()
        c = s[i] if i < len(s) else None
        i += 1
        skip()
        if c == "}":
            return parsed
        if c != ",":
            raise ValueError(f"Expect '}}' or ',', got {c!r}")


def _normalize_tool_arguments(arguments: Any) -> tuple[list[tuple[str, str, str]], str | None]:
    if arguments is None or arguments == "":
        return [], None
    if isinstance(arguments, dict):
        return [
            (str(k), _xtml_type(v), v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            for k, v in arguments.items()
        ], None
    if isinstance(arguments, str):
        try:
            return _parse_arguments_object(arguments), None
        except ValueError:
            return [], arguments
    raise _RenderError("Kimi K3 tool call arguments must be a dict or a JSON object string.")


def _k3_reorder_tool_results(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort each run of tool messages into the preceding assistant ``tool_calls`` id order."""
    out: list[dict[str, Any]] = []
    index: dict[str, tuple[int, Any]] = {}
    i = 0
    while i < len(messages):
        m = messages[i]
        if m.get("role") == "assistant":
            index = {}
            calls = m.get("tool_calls")
            for pos, tc in enumerate(calls if isinstance(calls, list) else [], start=1):
                if isinstance(tc, dict) and tc.get("id") is not None and str(tc["id"]) not in index:
                    fn = tc.get("function")
                    index[str(tc["id"])] = (pos, fn.get("name") if isinstance(fn, dict) else tc.get("name"))
        if m.get("role") != "tool":
            out.append(m)
            i += 1
            continue
        run = []
        while i < len(messages) and messages[i].get("role") == "tool":
            t = messages[i]
            call_id = t.get("tool_call_id", t.get("id"))
            run.append((index.get(str(call_id)) if call_id is not None else None, len(run), t))
            i += 1
        if any(match is None for match, _, _ in run):
            out.extend(t for _, _, t in run)
            continue
        for (_, name), _, t in sorted(run, key=lambda r: (r[0][0], r[1])):
            if name is not None:
                t = {**t, "tool": name, **({"name": name} if "name" in t else {})}
            out.append(t)
    return out


def _k3_tool_declare(out: list[ChatSegment], tools: Any, dynamic: bool = False) -> None:
    payload = json.dumps(_deep_sort(tools), ensure_ascii=False, separators=(",", ":"))
    if dynamic:
        body = (
            "## New Tools Available\nThe system dynamically extends the toolset via lazy-loading.\n"
            "You have access to all existing and extended tools.\nHere are the specs for the extended tools.\n\n"
            f"```json\n{payload}\n```"
        )
    else:
        body = f"# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n{payload}\n```"
    _k3_open(out, "message", [("role", "system"), ("type", "tool-declare")])
    _k3_seg(out, body)
    _k3_close(out, "message", end_of_msg=True)


def _k3_assistant(out: list[ChatSegment], m: dict[str, Any], thinking: bool) -> None:
    if thinking:
        reasoning = m.get("reasoning_content") or m.get("reasoning")
        _k3_open(out, "think")
        if reasoning is not None and str(reasoning) != "":
            _k3_seg(out, reasoning)
        _k3_close(out, "think")
    _k3_open(out, "response")
    _k3_content(out, m.get("content"))
    _k3_close(out, "response")
    if m.get("tool_calls"):
        _k3_open(out, "tools")
        for idx, tc in enumerate(m["tool_calls"], start=1):
            fn = tc.get("function", tc)
            _k3_open(out, "call", [("tool", fn["name"]), ("index", idx)])
            args, json_block = _normalize_tool_arguments(fn.get("arguments"))
            if json_block is not None:
                _k3_open(out, "json", [("type", "object")])
                _k3_seg(out, json_block)
                _k3_close(out, "json")
            for key, arg_type, text in args:
                _k3_open(out, "argument", [("key", key), ("type", arg_type)])
                _k3_seg(out, text)
                _k3_close(out, "argument")
            _k3_close(out, "call")
        _k3_close(out, "tools")


def render_k3_chat_segments(
    messages: Sequence[dict[str, Any]],
    tools: Any = None,
    *,
    thinking: bool = True,
    thinking_effort: str | None = None,
) -> list[ChatSegment]:
    """Kimi K3 / K3.1 XTML rendering identical to ``encoding_k3.build_chat_segments(add_generation_prompt=False)``."""
    out: list[ChatSegment] = []
    if tools:
        _k3_tool_declare(out, tools)
    if thinking and thinking_effort is not None:
        if thinking_effort not in _K3_THINKING_EFFORTS:
            raise ValueError(f"Unsupported thinking_effort={thinking_effort!r}")
        _k3_open(out, "message", [("role", "system"), ("type", "thinking-effort")])
        _k3_seg(
            out,
            "`thinking_effort` guides on how much to think in your thinking channel (not including the response "
            "channel), supported values include `low`, `medium`, `high`, and `max`.\n"
            f"Now the system is invoked with `thinking_effort={thinking_effort}`.",
        )
        _k3_close(out, "message", end_of_msg=True)
    tool_calls, tool_index = None, 0
    for m in _k3_reorder_tool_results(messages):
        role = m.get("role")
        name_attr = [("name", m["name"])] if m.get("name") else []
        if role == "system" and m.get("tools"):
            _k3_tool_declare(out, m["tools"], dynamic=True)
            continue
        if role in ("user", "system"):
            _k3_open(out, "message", [("role", role), *name_attr])
            _k3_content(out, m.get("content"))
        elif role == "tool":
            tool_index += 1
            tool_name = m.get("tool", m.get("name"))
            if tool_name is None and tool_calls is not None and tool_index <= len(tool_calls):
                tool_name = tool_calls[tool_index - 1].get("function", tool_calls[tool_index - 1])["name"]
            if tool_name is None:
                raise _RenderError("Kimi K3 tool messages need a resolvable tool name")
            _k3_open(out, "message", [("role", "tool"), ("tool", tool_name), ("index", tool_index)])
            _k3_content(out, m.get("content"))
        elif role == "assistant":
            tool_calls, tool_index = m.get("tool_calls"), 0
            _k3_open(out, "message", [("role", "assistant"), *name_attr])
            _k3_assistant(out, m, thinking)
        else:
            raise _RenderError(f"Unknown message role {role!r}")
        _k3_close(out, "message", end_of_msg=True)
    return out


def split_k3_messages(segments: Sequence[Any]) -> list[tuple[str, list[Any]]]:
    """Split XTML segments after each ``<|end_of_msg|>`` into ``(role, segments)`` messages."""
    chunks: list[tuple[str, list[Any]]] = []
    cur: list[Any] = []
    for seg in segments:
        cur.append(seg)
        if seg.allow_special and seg.text == K3_END_OF_MSG:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    out = []
    for chunk in chunks:
        role = "unknown"
        for j, seg in enumerate(chunk[:-2]):
            if not seg.allow_special and seg.text == " role" and chunk[j + 1].text == '="':
                role = chunk[j + 2].text
                break
        out.append((role, chunk))
    return out


# --------------------------------------------------------------------------- #
# Compact uint64 hash set (open addressing, ~16 bytes / entry)
# --------------------------------------------------------------------------- #


def _to_i64(h: int) -> int:
    return h - _U64 if h >= _I64_SIGN else h


def _bulk_insert(table: np.ndarray, keys: np.ndarray, mask: int) -> None:
    """Vectorized linear-probing insert of unique non-zero int64 keys."""
    slots = keys.view(np.uint64) & np.uint64(mask)
    pending = keys
    while pending.size:
        free = np.nonzero(table[slots.astype(np.int64)] == 0)[0]
        placed = np.zeros(pending.size, dtype=bool)
        if free.size:
            _, first = np.unique(slots[free], return_index=True)
            win = free[first]
            table[slots[win].astype(np.int64)] = pending[win]
            placed[win] = True
        pending = pending[~placed]
        slots = (slots[~placed] + np.uint64(1)) & np.uint64(mask)


class Uint64HashSet:
    """Memory-compact set of uint64 hashes with an order-independent digest."""

    def __init__(self, capacity: int = 1 << 16):
        cap = 1 << max(4, int(capacity - 1).bit_length())
        self._table = np.zeros(cap, dtype=np.int64)
        self._mask = cap - 1
        self._size = 0
        self._has_zero = False
        self._xor = 0
        self._sum = 0

    def __len__(self) -> int:
        return self._size

    def __contains__(self, h: int) -> bool:
        if h == 0:
            return self._has_zero
        key = _to_i64(h)
        table, mask = self._table, self._mask
        i = h & mask
        while True:
            v = int(table[i])
            if v == 0:
                return False
            if v == key:
                return True
            i = (i + 1) & mask

    def add(self, h: int) -> bool:
        """Insert ``h``; returns False if it was already present."""
        if h == 0:
            if self._has_zero:
                return False
            self._has_zero = True
        else:
            key = _to_i64(h)
            table, mask = self._table, self._mask
            i = h & mask
            while True:
                v = int(table[i])
                if v == 0:
                    table[i] = key
                    break
                if v == key:
                    return False
                i = (i + 1) & mask
        self._size += 1
        self._xor ^= h
        self._sum = (self._sum + h) % _U64
        if self._size * 2 > len(self._table):
            self._grow()
        return True

    def _grow(self) -> None:
        old = self._table
        keys = old[old != 0]
        self._table = np.zeros(len(old) * 2, dtype=np.int64)
        self._mask = len(self._table) - 1
        _bulk_insert(self._table, keys, self._mask)

    def digest(self) -> str:
        return f"n={self._size};xor={self._xor:016x};sum={self._sum:016x}"

    def to_bytes(self) -> bytes:
        keys = np.sort(self._table[self._table != 0].view(np.uint64))
        if self._has_zero:
            keys = np.concatenate([np.zeros(1, dtype=np.uint64), keys])
        return keys.astype("<u8").tobytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> Uint64HashSet:
        keys = np.frombuffer(data, dtype="<u8").astype(np.uint64)
        s = cls(capacity=max(16, 2 * len(keys) + 2))
        nz = keys[keys != 0]
        if nz.size != np.unique(nz).size:
            raise ValueError("Duplicate keys in serialized hash set")
        _bulk_insert(s._table, nz.view(np.int64).copy(), s._mask)
        s._has_zero = bool(keys.size - nz.size)
        s._size = int(keys.size)
        s._xor = int(np.bitwise_xor.reduce(keys)) if keys.size else 0
        s._sum = int(keys.sum(dtype=np.uint64)) if keys.size else 0  # wraps mod 2**64
        return s


# --------------------------------------------------------------------------- #
# Tokenizer adapter
# --------------------------------------------------------------------------- #


def _signature_params(fn: Any) -> tuple[set[str], bool]:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return set(), True
    return {p.name for p in params}, any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


class _TokenizerAdapter:
    """Uniform ``encode(text, allow_special)`` over Kimi tiktoken / HF tokenizers / plain callables.

    * Kimi ``TikTokenTokenizer``: ``encode(text, allow_special_tokens=...)`` -- control markers become
      special tokens only where the renderer allows it; user text never does.
    * HF tokenizers: ``encode(text, add_special_tokens=False)`` (no BOS / EOS injection).
    * Plain callables: ``fn(text)``; ``allow_special`` is ignored.
    """

    def __init__(self, tokenizer: Any):
        if isinstance(tokenizer, (str, os.PathLike)):
            from miles.utils.processing_utils import load_tokenizer  # deferred: optional heavy dependency

            tokenizer = load_tokenizer(os.fspath(tokenizer), trust_remote_code=True)
        self.tokenizer = tokenizer
        encode = getattr(tokenizer, "encode", None)  # config-access-exempt: tokenizer backends differ
        if callable(encode):
            names, var_kw = _signature_params(encode)
            if "allow_special_tokens" in names:
                self.kind = "kimi"
            elif "add_special_tokens" in names or var_kw:
                self.kind = "hf"
            else:
                self.kind = "callable"
            self._fn = encode
        elif callable(tokenizer):
            self.kind, self._fn = "callable", tokenizer
        else:
            raise TypeError("tokenizer must be an HF tokenizer, a model path, or a callable encode(str) -> list[int]")
        module = sys.modules.get(type(tokenizer).__module__) if self.kind != "callable" else None
        native = getattr(module, "build_chat_segments", None)  # config-access-exempt: Kimi-only renderer
        self.native_segments_fn = native if callable(native) else None
        self.has_jinja = callable(getattr(tokenizer, "apply_chat_template", None)) and bool(
            # config-access-exempt: Jinja chat templates exist only on HF tokenizers that define one
            getattr(tokenizer, "chat_template", None)
        )
        self.eos_token_id = (
            # config-access-exempt: special-token ids are optional across tokenizer implementations
            getattr(tokenizer, "eos_token_id", None)
            if self.kind != "callable"
            else None
        )
        self.pad_token_id = (
            # config-access-exempt: special-token ids are optional across tokenizer implementations
            getattr(tokenizer, "pad_token_id", None)
            if self.kind != "callable"
            else None
        )

    def encode(self, text: str, allow_special: bool) -> Any:
        if not text:
            return []
        if self.kind == "kimi":
            return self._fn(text, allow_special_tokens=allow_special)
        if self.kind == "hf":
            return self._fn(text, add_special_tokens=False)
        return self._fn(text)

    def resolve_mode(self, requested: str) -> str:
        if requested not in CHAT_TEMPLATE_MODES:
            raise ValueError(f"chat_template must be one of {CHAT_TEMPLATE_MODES}, got {requested!r}")
        if requested == "auto":
            return "native" if self.native_segments_fn else ("jinja" if self.has_jinja else "k3")
        if requested == "native" and self.native_segments_fn is None:
            raise ValueError("chat_template='native' needs a tokenizer whose module defines build_chat_segments")
        if requested == "jinja" and not self.has_jinja:
            raise ValueError("chat_template='jinja' needs a tokenizer with apply_chat_template and a chat_template")
        return requested


def _render_jinja_messages(
    tokenizer: Any, messages: Sequence[dict[str, Any]], tools: Any, kwargs: dict[str, Any]
) -> list[tuple[str, str]]:
    """Per-message text deltas of an incremental ``apply_chat_template`` render."""

    def render(msgs: Sequence[dict[str, Any]]) -> str:
        return tokenizer.apply_chat_template(
            list(msgs), tools=tools, tokenize=False, add_generation_prompt=False, **kwargs
        )

    try:
        prev = render([])
    except Exception as e:
        if tools:
            raise _RenderError(f"chat template cannot render the tool header: {e}") from e
        prev = ""
    chunks = [("system", prev)] if prev else []
    for k in range(1, len(messages) + 1):
        try:
            cur = render(messages[:k])
        except Exception as e:
            raise _RenderError(f"chat template failed at message {k - 1}: {e}") from e
        if not cur.startswith(prev):
            raise _RenderError(f"chat template is not prefix-stable at message {k - 1}; use chat_template='k3'")
        chunks.append((messages[k - 1]["role"], cur[len(prev) :]))
        prev = cur
    return chunks


def group_causal_chat_turns(
    messages: Sequence[tuple[str, int]], start: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """``(turn spans, response spans)`` of the ``(role, token count)`` messages laid out from ``start``.

    A turn is one assistant message with the non-assistant messages before it, back to the previous turn:
    ``(turn_start, assistant_end)``; its response span is the assistant part. An assistant message with nothing
    between it and the previous one extends that turn. Messages after the last assistant message form no turn.
    """
    turns: list[tuple[int, int]] = []
    responses: list[tuple[int, int]] = []
    turn_start = pos = start
    for role, length in messages:
        end = pos + length
        if role == "assistant" and length:
            if responses and responses[-1][1] == pos:
                turns[-1] = (turns[-1][0], end)
                responses[-1] = (responses[-1][0], end)
            else:
                turns.append((turn_start, end))
                responses.append((pos, end))
            turn_start = end
        pos = end
    return turns, responses


@dataclass
class _TokenizedDoc:
    file_idx: int
    line_offset: int
    doc_idx: int
    doc_hash: int
    tokens: np.ndarray  # uint32 [L]
    active: np.ndarray  # bool [L]
    sys_len: int
    turn_spans: list[tuple[int, int]]  # doc-local
    trainable: np.ndarray  # bool [L]: the position is supervised (text content, assistant responses)
    kind: str  # "text" | "chat"
    offset: int = 0  # tokens already emitted


# --------------------------------------------------------------------------- #
# Packed sample
# --------------------------------------------------------------------------- #


@dataclass
class PackedCPTSample:
    input_ids: torch.Tensor  # long [seq_len]
    labels: torch.Tensor  # long [seq_len], -100 for pad / cross-document / end-of-doc
    loss_mask: torch.Tensor  # float32 [seq_len]
    position_ids: torch.Tensor  # long [seq_len], reset to 0 at each segment start
    cu_seqlens: torch.Tensor  # int32 [num_segments + 1]
    doc_boundaries: list[tuple[int, int]]
    prm_active_mask: torch.Tensor  # bool [seq_len], False for [System + Tools] and padding
    turn_spans: list[tuple[int, int]]  # pack-global offsets
    doc_hashes: list[int]
    doc_indices: list[int] = field(default_factory=list)
    sys_lens: list[int] = field(default_factory=list)  # masked prefix tokens per segment
    num_real_tokens: int = 0
    # leading tokens per segment re-fed from the previous sample as unsupervised context (carry_prev_anchor_tokens)
    carry_lens: list[int] = field(default_factory=list)
    doc_kinds: list[str] = field(default_factory=list)  # "text" | "chat" per segment

    def to_dict(self) -> dict[str, Any]:
        return {
            # config-access-exempt: attribute selected at runtime from dataclass field name
            k: getattr(self, k)
            for k in self.__dataclass_fields__
        }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class JSONLCPTStreamDataset:
    """Streaming JSONL CPT dataset yielding :class:`PackedCPTSample`.

    Iteration is stateful: ``__iter__`` continues from the current cursor and
    ``state_dict()`` taken between two yielded samples resumes exactly after
    the last yielded one.
    """

    def __init__(
        self,
        sources: str | os.PathLike | Sequence[str | os.PathLike],
        tokenizer: Any,
        seq_len: int = 8192,
        *,
        dp_rank: int = 0,
        dp_world_size: int = 1,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        recursive: bool = False,
        strict_dedup: bool = False,
        max_seen_doc_count: int = 1,
        strict_schema: bool = False,
        split_short_docs: bool = True,
        drop_last_partial: bool = False,
        chat_template: str = "auto",
        chat_template_kwargs: dict[str, Any] | None = None,
        prepend_doc_metadata_header: bool = False,
        carry_prev_anchor_tokens: int = 0,
    ):
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        if not 0 <= carry_prev_anchor_tokens < seq_len:
            raise ValueError(
                f"carry_prev_anchor_tokens must be in [0, seq_len={seq_len}), got {carry_prev_anchor_tokens}: a "
                "continued sample needs room for at least one new token"
            )
        if dp_world_size < 1 or not 0 <= dp_rank < dp_world_size:
            raise ValueError(f"Invalid dp_rank={dp_rank} / dp_world_size={dp_world_size}")
        if max_seen_doc_count != 1:
            raise ValueError("PRM-V6 CPT enforces max_seen_doc_count == 1")
        if vocab_size < 1 or vocab_size > (1 << 32):
            raise ValueError(f"vocab_size must fit uint32, got {vocab_size}")

        self.files = resolve_jsonl_sources(sources, recursive=recursive)
        self._tok = _TokenizerAdapter(tokenizer)
        self.chat_template = self._tok.resolve_mode(chat_template)
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        if self.chat_template == "k3" and set(self.chat_template_kwargs) - {"thinking", "thinking_effort"}:
            raise ValueError("chat_template='k3' only supports chat_template_kwargs thinking / thinking_effort")
        if self.chat_template in ("k3", "native"):
            effort = self.chat_template_kwargs.get("thinking_effort")
            if effort is not None and effort not in _K3_THINKING_EFFORTS:
                raise ValueError(f"Unsupported thinking_effort={effort!r}; expected one of {_K3_THINKING_EFFORTS}")
        if eos_token_id is None:
            eos_token_id = self._tok.eos_token_id
        if pad_token_id is None:
            pad_token_id = self._tok.pad_token_id
            if pad_token_id is None:
                pad_token_id = eos_token_id if eos_token_id is not None else 0
        for name, tid in (("eos_token_id", eos_token_id), ("pad_token_id", pad_token_id)):
            if tid is not None and not 0 <= int(tid) < vocab_size:
                raise ValueError(f"{name}={tid} outside vocab_size={vocab_size}")

        self.seq_len = int(seq_len)
        self.dp_rank = int(dp_rank)
        self.dp_world_size = int(dp_world_size)
        self.eos_token_id = None if eos_token_id is None else int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.vocab_size = int(vocab_size)
        self.strict_dedup = strict_dedup
        self.max_seen_doc_count = max_seen_doc_count
        self.strict_schema = strict_schema
        self.split_short_docs = split_short_docs
        self.drop_last_partial = drop_last_partial
        self.prepend_doc_metadata_header = bool(prepend_doc_metadata_header)
        self.carry_prev_anchor_tokens = int(carry_prev_anchor_tokens)
        self._fh = None
        self._reset_cursor()

    # ------------------------------------------------------------------ cursor
    def _reset_cursor(self) -> None:
        self._close()
        self.file_idx = 0
        self.byte_offset = 0
        self.doc_idx = 0
        self.consumed_tokens = 0
        self.consumed_docs = 0
        self.samples_yielded = 0
        self.dup_skipped = 0
        self.malformed_skipped = 0
        self.empty_skipped = 0
        self.render_skipped = 0
        self.exhausted = False
        self._seen = Uint64HashSet()
        self._pending: _TokenizedDoc | None = None

    def _close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def close(self) -> None:
        self._close()

    def __del__(self):
        try:
            self._close()
        except Exception:
            pass

    @property
    def seen_doc_count(self) -> int:
        return len(self._seen)

    # ------------------------------------------------------------- line scan
    def _parse_line(self, line: bytes, where: str, replay: bool) -> NormalizedDoc | None:
        try:
            return parse_jsonl_record(json.loads(line), metadata_header=self.prepend_doc_metadata_header)
        except (ValueError, UnicodeDecodeError) as e:
            if replay:
                return None
            if self.strict_schema:
                raise ValueError(f"Malformed JSONL record at {where}: {e}") from e
            self.malformed_skipped += 1
            if self.malformed_skipped <= 10:
                logger.warning("Skipping malformed JSONL record at %s: %s", where, e)
            return None

    def _scan(
        self, stop: tuple[int, int] | None = None, replay: bool = False
    ) -> tuple[NormalizedDoc, int, int, int, int] | None:
        """Advance the cursor to the next owned unique document.

        Returns ``(doc, doc_hash, file_idx, line_offset, doc_idx)`` or ``None``
        at the end of the stream (or the replay ``stop`` position). In
        ``replay`` mode only the dedup set / ``doc_idx`` are rebuilt.
        """
        while self.file_idx < len(self.files):
            if stop is not None and (self.file_idx, self.byte_offset) >= stop:
                return None
            if self._fh is None:
                self._fh = open(self.files[self.file_idx], "rb")
                self._fh.seek(self.byte_offset)
            line_offset = self.byte_offset
            line = self._fh.readline()
            if not line:
                self._close()
                self.file_idx += 1
                self.byte_offset = 0
                continue
            self.byte_offset += len(line)
            if not line.strip():
                continue
            where = f"{self.files[self.file_idx]}@{line_offset}"
            doc = self._parse_line(line, where, replay)
            if doc is None:
                continue
            if doc.is_empty():
                self.empty_skipped += 0 if replay else 1
                continue
            h = compute_doc_hash64(doc)
            if h in self._seen:
                if replay:
                    continue
                if self.strict_dedup:
                    raise RuntimeError(
                        f"Duplicate document hash {h:016x} at {where}; max_seen_doc_count={self.max_seen_doc_count} violated"
                    )
                self.dup_skipped += 1
                continue
            self._seen.add(h)
            idx = self.doc_idx
            self.doc_idx += 1
            if replay or idx % self.dp_world_size != self.dp_rank:
                continue
            return doc, h, self.file_idx, line_offset, idx
        self._close()
        return None

    # ------------------------------------------------------------ tokenizing
    def _encode_checked(self, text: str, allow_special: bool) -> np.ndarray:
        ids = self._tok.encode(text, allow_special)
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        arr = np.asarray(ids, dtype=np.int64).reshape(-1)
        if arr.size and (arr.min() < 0 or arr.max() >= self.vocab_size):
            raise ValueError(f"Token id out of range [0, {self.vocab_size}): min={arr.min()} max={arr.max()}")
        return arr.astype(np.uint32)

    def _render_chat(self, doc: NormalizedDoc) -> list[tuple[str, np.ndarray]]:
        """Render a chat document into ``(role, token_ids)`` per rendered message."""
        messages, tools, kwargs = list(doc.messages), doc.tools, self.chat_template_kwargs
        try:
            if self.chat_template == "jinja":
                texts = _render_jinja_messages(self._tok.tokenizer, messages, tools, kwargs)
            elif self.chat_template == "native":
                segments = self._tok.native_segments_fn(messages, tools=tools, add_generation_prompt=False, **kwargs)
            else:
                segments = render_k3_chat_segments(messages, tools, **kwargs)
        except _RenderError:
            raise
        except (KeyError, TypeError, AssertionError, ValueError) as e:
            raise _RenderError(f"chat template failed: {e!r}") from e
        if self.chat_template == "jinja":
            return [(role, self._encode_checked(text, True)) for role, text in texts]
        out = []
        for role, segs in split_k3_messages(segments):
            ids = [self._encode_checked(s.text, s.allow_special) for s in segs]
            out.append((role, np.concatenate(ids) if ids else np.zeros(0, dtype=np.uint32)))
        return out

    def _tokenize(
        self, doc: NormalizedDoc, *, file_idx: int, line_offset: int, doc_idx: int, doc_hash: int
    ) -> _TokenizedDoc:
        if doc.kind == "text":
            body = self._encode_checked(doc.text, False)
            # the header is encoded on its own, so the document's tokens are the same with and without it
            header = self._encode_checked(doc.meta_header, False) if doc.meta_header and len(body) else body[:0]
            pieces = [header, body]
            sys_len = 0
            content_len = len(header) + len(body)
            turn_spans = [(0, content_len)] if content_len else []
            responses = None  # every content token is supervised
        else:
            chunks = self._render_chat(doc)
            n_prefix = 0
            while n_prefix < len(chunks) and chunks[n_prefix][0] == "system":
                n_prefix += 1
            pieces = [ids for _, ids in chunks]
            sys_len = sum(len(ids) for ids in pieces[:n_prefix])
            turn_spans, responses = group_causal_chat_turns(
                [(role, len(ids)) for role, ids in chunks[n_prefix:]], start=sys_len
            )
        if self.eos_token_id is not None:
            pieces.append(np.array([self.eos_token_id], dtype=np.uint32))
        tokens = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint32)
        active = np.ones(len(tokens), dtype=bool)
        active[:sys_len] = False
        trainable = np.ones(len(tokens), dtype=bool)
        if responses is not None:
            trainable[:] = False
            for response_start, response_end in responses:
                trainable[response_start:response_end] = True
        return _TokenizedDoc(
            file_idx, line_offset, doc_idx, doc_hash, tokens, active, sys_len, turn_spans, trainable, doc.kind
        )

    def _next_owned_doc(self) -> _TokenizedDoc | None:
        while True:
            found = self._scan()
            if found is None:
                self.exhausted = True
                return None
            doc, h, file_idx, line_offset, idx = found
            try:
                tdoc = self._tokenize(doc, file_idx=file_idx, line_offset=line_offset, doc_idx=idx, doc_hash=h)
            except _RenderError as e:
                if self.strict_schema:
                    raise
                self.render_skipped += 1
                if self.render_skipped <= 10:
                    logger.warning("Skipping unrenderable document %s@%d: %s", self.files[file_idx], line_offset, e)
                continue
            if len(tdoc.tokens):
                return tdoc

    # ---------------------------------------------------------------- packing
    def _take_segments(self) -> tuple[list[tuple[_TokenizedDoc, int, int, int]], int, int]:
        """Greedily pull ``(doc, start_in_doc, length, carry)`` pieces until ``seq_len`` is filled. The first
        ``carry`` tokens of a piece were already emitted by the previous sample and are context only."""
        L = self.seq_len
        segs: list[tuple[_TokenizedDoc, int, int, int]] = []
        fill = finished = 0
        while fill < L:
            doc = self._pending or self._next_owned_doc()
            if doc is None:
                break
            remaining = len(doc.tokens) - doc.offset
            space = L - fill
            if remaining > space and fill > 0 and not self.split_short_docs and remaining <= L:
                self._pending = doc
                break
            # a document continues only at the start of a sample: the piece before it filled the previous one
            carry = max(0, min(self.carry_prev_anchor_tokens, doc.offset, space - 1))
            take = min(remaining, space - carry)
            segs.append((doc, doc.offset - carry, carry + take, carry))
            doc.offset += take
            fill += carry + take
            if doc.offset < len(doc.tokens):
                self._pending = doc
            else:
                self._pending = None
                finished += 1
        return segs, fill, finished

    @staticmethod
    def _segment_supervision(doc: _TokenizedDoc, start: int, n: int, carry: int) -> tuple[np.ndarray, np.ndarray]:
        """``(labels [n], supervised [n])`` of the piece ``doc.tokens[start : start + n]``: the next token of the
        same document where the position is trainable and is not carried context, ``-100`` elsewhere."""
        end = start + n
        labels = np.full(n, -100, dtype=np.int64)
        has_label = np.zeros(n, dtype=bool)
        labels[: n - 1] = doc.tokens[start + 1 : end]
        has_label[: n - 1] = True
        if end < len(doc.tokens):  # same document continues: predict its own next token
            labels[n - 1] = int(doc.tokens[end])
            has_label[n - 1] = True
        supervised = has_label & doc.trainable[start:end]
        supervised[:carry] = False  # the previous sample already trained these positions
        labels[~supervised] = -100
        return labels, supervised

    def _build_sample(self) -> PackedCPTSample | None:
        L = self.seq_len
        segs, fill, finished = self._take_segments()
        if not segs or (self.drop_last_partial and fill < L and self.exhausted):
            return None
        input_ids = np.full(L, self.pad_token_id, dtype=np.int64)
        labels = np.full(L, -100, dtype=np.int64)
        loss_mask = np.zeros(L, dtype=np.float32)
        position_ids = np.zeros(L, dtype=np.int64)
        prm_active = np.zeros(L, dtype=bool)
        cu = [0]
        boundaries, turn_spans, hashes, indices, sys_lens, carry_lens, kinds = [], [], [], [], [], [], []
        pos = 0
        for doc, start, n, carry in segs:
            end = start + n
            input_ids[pos : pos + n] = doc.tokens[start:end]
            position_ids[pos : pos + n] = np.arange(n)
            prm_active[pos : pos + n] = doc.active[start:end]
            prm_active[pos : pos + carry] = False
            labels[pos : pos + n], supervised = self._segment_supervision(doc, start, n, carry)
            loss_mask[pos : pos + n] = supervised
            for s, e in doc.turn_spans:
                cs, ce = max(s, start), min(e, end)
                if cs < ce:
                    turn_spans.append((cs - start + pos, ce - start + pos))
            sys_lens.append(max(0, min(doc.sys_len, end) - start))
            boundaries.append((pos, pos + n))
            hashes.append(doc.doc_hash)
            indices.append(doc.doc_idx)
            carry_lens.append(carry)
            kinds.append(doc.kind)
            pos += n
            cu.append(pos)
        self.consumed_tokens += fill - sum(carry_lens)  # carried context was consumed by the previous sample
        self.consumed_docs += finished
        self.samples_yielded += 1
        return PackedCPTSample(
            input_ids=torch.from_numpy(input_ids),
            labels=torch.from_numpy(labels),
            loss_mask=torch.from_numpy(loss_mask),
            position_ids=torch.from_numpy(position_ids),
            cu_seqlens=torch.tensor(cu, dtype=torch.int32),
            doc_boundaries=boundaries,
            prm_active_mask=torch.from_numpy(prm_active),
            turn_spans=turn_spans,
            doc_hashes=hashes,
            doc_indices=indices,
            sys_lens=sys_lens,
            num_real_tokens=fill,
            carry_lens=carry_lens,
            doc_kinds=kinds,
        )

    def __iter__(self) -> Iterator[PackedCPTSample]:
        while True:
            sample = self._build_sample()
            if sample is None:
                return
            yield sample

    # ------------------------------------------------------------ checkpoint
    _COUNTERS = (
        "consumed_tokens",
        "consumed_docs",
        "samples_yielded",
        "dup_skipped",
        "malformed_skipped",
        "empty_skipped",
        "render_skipped",
    )

    def _config(self) -> dict[str, Any]:
        config = {
            "files": list(self.files),
            "seq_len": self.seq_len,
            "dp_rank": self.dp_rank,
            "dp_world_size": self.dp_world_size,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "vocab_size": self.vocab_size,
            "split_short_docs": self.split_short_docs,
            "chat_template": self.chat_template,
            "chat_template_kwargs": json.loads(json.dumps(self.chat_template_kwargs, sort_keys=True)),
        }
        # listed only when set, so a cursor saved before these options existed still loads with them off
        if self.prepend_doc_metadata_header:
            config["prepend_doc_metadata_header"] = True
        if self.carry_prev_anchor_tokens:
            config["carry_prev_anchor_tokens"] = self.carry_prev_anchor_tokens
        return config

    def state_dict(self, include_seen_hashes: bool = True) -> dict[str, Any]:
        """JSON-serializable resume cursor.

        With ``include_seen_hashes=False`` only the dedup digest is stored and
        ``load_state_dict`` rebuilds the set by a hash-only replay up to the
        cursor (no tokenization), then verifies the digest.
        """
        pending = None
        if self._pending is not None:
            p = self._pending
            pending = {
                "file_idx": p.file_idx,
                "byte_offset": p.line_offset,
                "doc_idx": p.doc_idx,
                "doc_hash": f"{p.doc_hash:016x}",
                "token_offset": p.offset,
            }
        state = {
            "version": STATE_VERSION,
            "config": self._config(),
            "file_idx": self.file_idx,
            "byte_offset": self.byte_offset,
            "doc_idx": self.doc_idx,
            "seen_doc_count": self.seen_doc_count,
            "seen_hashes_digest": self._seen.digest(),
            "exhausted": self.exhausted,
            "pending": pending,
            **{k: getattr(self, k) for k in self._COUNTERS},  # config-access-exempt: selected by counter name
        }
        if include_seen_hashes:
            state["seen_hashes"] = base64.b64encode(self._seen.to_bytes()).decode("ascii")
        return state

    def _restore_seen(self, state: dict[str, Any]) -> None:
        target = (int(state["file_idx"]), int(state["byte_offset"]))
        if state.get("seen_hashes") is not None:
            self._seen = Uint64HashSet.from_bytes(base64.b64decode(state["seen_hashes"]))
            self.doc_idx = int(state["doc_idx"])
        else:
            self._scan(stop=target, replay=True)
            reached = (self.file_idx, self.byte_offset)
            self._close()
            if reached != target and not (target[0] >= len(self.files) and reached[0] >= len(self.files)):
                raise RuntimeError(f"Replay could not reach cursor {target}; corpus changed?")
            if self.doc_idx != int(state["doc_idx"]):
                raise RuntimeError(f"Replay doc_idx {self.doc_idx} != saved {state['doc_idx']}; corpus changed?")
        self.file_idx, self.byte_offset = target
        if self._seen.digest() != state["seen_hashes_digest"] or len(self._seen) != int(state["seen_doc_count"]):
            raise RuntimeError(f"Dedup digest mismatch: {self._seen.digest()} != {state['seen_hashes_digest']}")

    def _restore_pending(self, p: dict[str, Any]) -> None:
        fidx, off = int(p["file_idx"]), int(p["byte_offset"])
        with open(self.files[fidx], "rb") as f:
            f.seek(off)
            line = f.readline()
        doc = parse_jsonl_record(json.loads(line), metadata_header=self.prepend_doc_metadata_header)
        h = compute_doc_hash64(doc)
        if f"{h:016x}" != p["doc_hash"]:
            raise RuntimeError(
                f"Pending document at {self.files[fidx]}@{off} changed (hash {h:016x} != {p['doc_hash']})"
            )
        tdoc = self._tokenize(doc, file_idx=fidx, line_offset=off, doc_idx=int(p["doc_idx"]), doc_hash=h)
        tdoc.offset = int(p["token_offset"])
        # 0 is a document held back whole: with split_short_docs=False one that does not fit the rest of a
        # sample is moved, untouched, to the next sample, and a checkpoint taken in between has it pending
        if not 0 <= tdoc.offset < len(tdoc.tokens):
            raise RuntimeError(f"Pending token_offset {tdoc.offset} invalid for doc of {len(tdoc.tokens)} tokens")
        self._pending = tdoc

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("version") != STATE_VERSION:
            raise ValueError(f"Unsupported JSONL CPT state version {state.get('version')}")
        cfg, mine = state["config"], self._config()
        diff = {k: (cfg.get(k), mine.get(k)) for k in {*cfg, *mine} if cfg.get(k) != mine.get(k)}
        if diff:
            raise ValueError(f"JSONL CPT state config mismatch (saved, current): {diff}")
        self._reset_cursor()
        self._restore_seen(state)
        for key in self._COUNTERS:
            setattr(self, key, int(state[key]))
        self.exhausted = bool(state["exhausted"])
        if state.get("pending") is not None:
            self._restore_pending(state["pending"])

    def stats(self) -> dict[str, int]:
        return {
            "doc_idx": self.doc_idx,
            "seen_doc_count": self.seen_doc_count,
            **{k: getattr(self, k) for k in self._COUNTERS},  # config-access-exempt: selected by counter name
        }


__all__ = [
    "CHAT_TEMPLATE_MODES",
    "DEFAULT_VOCAB_SIZE",
    "ChatSegment",
    "JSONLCPTStreamDataset",
    "NormalizedDoc",
    "PackedCPTSample",
    "Uint64HashSet",
    "build_doc_metadata_header",
    "compute_doc_hash64",
    "group_causal_chat_turns",
    "parse_jsonl_record",
    "render_k3_chat_segments",
    "resolve_jsonl_sources",
    "split_k3_messages",
]
