# miles/data/crawl_delivered_to_cpt_jsonl.py
"""Reproducible converter from externally delivered crawl batches to PRM-V6 CPT JSONL.

Supported delivered batch layouts (either an extracted directory or a ``.zip`` archive):

* ``<batch>/_SUCCESS`` -- required completion sentinel.
* ``<batch>/SHA256SUMS.txt`` -- required SHA-256 manifest verified before any conversion.
* ``<batch>.zip.sha256`` -- outer archive checksum verified when present (or required).
* ``<batch>/data/records-*.jsonl.zst`` -- zstd-compressed JSONL records.
* Optional batch-relative companion assets (e.g. ``text/*.md`` / ``files/*.epub`` for
  books, ``diffs/*.diff`` for GitHub PRs, ``attachments/...`` for Chromium / Project Zero).

Verification is fail-closed by default: every discovered batch must pass ``_SUCCESS``
and full SHA-256 verification before any output shard is written. Unparseable, empty,
too-short, or superseded duplicate records are written to ``rejected.jsonl`` with
explicit reasons and source locations rather than silently dropped.

P0 corpus cleaning (implemented in ``miles.data.crawl_delivered_books`` and
``miles.data.crawl_delivered_cleaners``) is enabled by default and can be toggled with
``--disable-cleaning``. Native ``messages`` / ``conversations`` CPT records pass through
unmodified.

CLI entry point::

    python -m miles.data.crawl_delivered_to_cpt_jsonl --input /raw --output /cpt_jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from miles.data.crawl_delivered_books import BookDedupIndex, book_record_priority_key, extract_book_records
from miles.data.crawl_delivered_cleaners import (
    DEFAULT_BOOK_CHUNK_MAX_CHARS,
    DEFAULT_BOOK_CHUNK_MIN_CHARS,
    DEFAULT_BOOK_CHUNK_TARGET_CHARS,
    DEFAULT_MAX_ATTACHMENT_BYTES,
    DEFAULT_MAX_DIFF_FILE_BYTES,
    DEFAULT_MAX_DIFF_LINE_CHARS,
    DEFAULT_MAX_DIFF_PR_BYTES,
    DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES,
    CleaningPolicy,
    CleaningStats,
    extract_chromium_like_record,
    extract_github_record,
)
from miles.data.crawl_delivered_io import (
    BatchReader,
    BatchSpec,
    BatchVerificationError,
    BatchVerificationResult,
    ShardedJSONLWriter,
    ShardInfo,
    discover_batches,
    dumps_jsonl_line,
    iter_record_lines,
    parse_outer_sha256_file,
    parse_sha256sums,
    sha256_file,
    verify_batch,
)
from miles.data.jsonl_cpt_stream import compute_doc_hash64, parse_jsonl_record

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = "1.1"
DEFAULT_MIN_CHARS = 32
DEFAULT_MAX_SHARD_BYTES = 256 * 1024 * 1024  # 256 MiB per output JSONL shard
DEFAULT_CHARS_PER_TOKEN = 4.0
_LOG_LEVELS: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}


@dataclass(frozen=True)
class ConversionConfig:
    """Immutable knobs governing verification, cleaning, extraction, filtering, and sharding."""

    min_chars: int = DEFAULT_MIN_CHARS
    max_attachment_bytes: int = DEFAULT_MAX_ATTACHMENT_BYTES
    max_issue_attachments_bytes: int = DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES
    max_diff_file_bytes: int = DEFAULT_MAX_DIFF_FILE_BYTES
    max_diff_pr_bytes: int = DEFAULT_MAX_DIFF_PR_BYTES
    max_diff_line_chars: int = DEFAULT_MAX_DIFF_LINE_CHARS
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN
    dedup_by_key: bool = True
    dedup_by_content: bool = True
    allow_partial_batches: bool = False
    require_outer_sha256: bool = False
    include_attachments: bool = True
    include_diffs: bool = True
    enable_cleaning: bool = True
    chunk_books: bool = True
    book_chunk_target_chars: int = DEFAULT_BOOK_CHUNK_TARGET_CHARS
    book_chunk_max_chars: int = DEFAULT_BOOK_CHUNK_MAX_CHARS
    book_chunk_min_chars: int = DEFAULT_BOOK_CHUNK_MIN_CHARS
    book_override_dir: Path | None = None
    sources_filter: tuple[str, ...] = ()

    def cleaning_policy(self) -> CleaningPolicy:
        return CleaningPolicy(
            enable_cleaning=self.enable_cleaning,
            include_attachments=self.include_attachments,
            include_diffs=self.include_diffs,
            max_attachment_bytes=self.max_attachment_bytes,
            max_issue_attachments_bytes=self.max_issue_attachments_bytes,
            max_diff_file_bytes=self.max_diff_file_bytes,
            max_diff_pr_bytes=self.max_diff_pr_bytes,
            max_diff_line_chars=self.max_diff_line_chars,
            chunk_books=self.chunk_books,
            book_chunk_target_chars=self.book_chunk_target_chars,
            book_chunk_max_chars=self.book_chunk_max_chars,
            book_chunk_min_chars=self.book_chunk_min_chars,
        )


@dataclass
class _BatchRunStats:
    verification: BatchVerificationResult
    raw_bytes: int = 0
    records_total: int = 0
    records_written: int = 0
    records_rejected: int = 0
    chars_written: int = 0
    estimated_tokens: int = 0
    estimated_tokens_cjk_aware: int = 0
    rejected_by_reason: Counter[str] = field(default_factory=Counter)
    cleaning_stats: CleaningStats = field(default_factory=CleaningStats)


def estimate_tokens(text: str, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> tuple[int, int]:
    """Return ``(fixed_ratio_tokens, cjk_aware_tokens)`` for a text string."""
    if not text:
        return 0, 0
    total = len(text)
    fixed = max(1, round(total / chars_per_token))
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿" or "㐀" <= ch <= "䶿")
    non_cjk = total - cjk
    cjk_aware = max(1, round(cjk / 1.5 + non_cjk / chars_per_token))
    return fixed, cjk_aware


def _estimate_record_tokens(record: dict[str, Any], chars_per_token: float) -> tuple[int, int, int]:
    """Return ``(char_count, fixed_tokens, cjk_aware_tokens)`` for a CPT JSONL record."""
    if "text" in record and isinstance(record["text"], str):
        text = record["text"]
    elif "messages" in record and isinstance(record["messages"], list):
        parts = [m["content"] for m in record["messages"] if isinstance(m, dict) and isinstance(m.get("content"), str)]
        text = "\n".join(parts)
    elif "conversations" in record and isinstance(record["conversations"], list):
        parts = [
            c["value"] for c in record["conversations"] if isinstance(c, dict) and isinstance(c.get("value"), str)
        ]
        text = "\n".join(parts)
    else:
        text = ""
    fixed, cjk_aware = estimate_tokens(text, chars_per_token=chars_per_token)
    return len(text), fixed, cjk_aware


def _logical_dedup_key(obj: dict[str, Any], source_name: str) -> str | None:
    """Compute a source-scoped logical primary key for cross-batch deduplication."""
    if "isbn13" in obj and obj.get("isbn13"):
        return f"book:{str(obj['isbn13']).strip()}"
    if "issue_id" in obj and obj.get("issue_id") is not None:
        tracker = str(obj.get("tracker_source") or source_name).strip().lower()
        return f"issue:{tracker}:{obj['issue_id']}"
    if "repo_full_name" in obj and "item_type" in obj:
        html_url = obj.get("html_url")
        if isinstance(html_url, str) and html_url.strip():
            return f"gh:{html_url.strip().lower().rstrip('/')}"
        if obj.get("key"):
            return f"gh:{str(obj['key']).strip().lower()}"
    return None


def _validate_cpt_record(rec: dict[str, Any], cfg: ConversionConfig) -> tuple[bool, str | None, str | None]:
    try:
        doc = parse_jsonl_record(rec)
    except ValueError as e:
        return False, "cpt_validation_failed", str(e)
    if doc.is_empty():
        return False, "empty_after_conversion", "empty text"
    char_len, _, _ = _estimate_record_tokens(rec, cfg.chars_per_token)
    if char_len < cfg.min_chars:
        return False, "too_short", f"chars={char_len} < min_chars={cfg.min_chars}"
    return True, None, None


def _is_book_record(obj: Any) -> bool:
    return isinstance(obj, dict) and ("markdown_path" in obj or ("isbn13" in obj and "raw_path" in obj))


def _make_book_sort_key(
    priority_fn: Any,
    reader: BatchReader,
    book_override_dir: Path | None,
) -> Any:
    params = inspect.signature(priority_fn).parameters
    accepts_reader = "reader" in params
    accepts_override = "book_override_dir" in params

    def _key(item: tuple[str, int, Any]) -> Any:
        obj = item[2]
        if not isinstance(obj, dict):
            return (1,)
        kwargs: dict[str, Any] = {}
        if accepts_reader:
            kwargs["reader"] = reader
        if accepts_override:
            kwargs["book_override_dir"] = book_override_dir
        return (0, priority_fn(obj, **kwargs))

    return _key


def convert_record_many(
    obj: Any,
    *,
    reader: BatchReader,
    cfg: ConversionConfig,
    stats: CleaningStats | None = None,
    book_dedup: BookDedupIndex | None = None,
    book_override_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Convert one parsed JSON record into one or more validated PRM-V6 CPT JSONL dicts."""
    if not isinstance(obj, dict):
        return [], "non_object_record", f"type={type(obj).__name__}"

    active_stats = stats if stats is not None else CleaningStats()
    policy = cfg.cleaning_policy()
    effective_override = book_override_dir if book_override_dir is not None else cfg.book_override_dir

    # 1. Native CPT schemas (text / messages / conversations) pass through unmodified.
    if "messages" in obj or "conversations" in obj or "text" in obj:
        try:
            doc = parse_jsonl_record(obj)
        except ValueError as e:
            return [], "invalid_cpt_schema", str(e)
        if doc.is_empty():
            return [], "empty_record", "native CPT record is empty"
        out: dict[str, Any] = {}
        if "messages" in obj:
            out["messages"] = obj["messages"]
            if obj.get("tools"):
                out["tools"] = obj["tools"]
        elif "conversations" in obj:
            out["conversations"] = obj["conversations"]
            if obj.get("tools"):
                out["tools"] = obj["tools"]
        else:
            out["text"] = obj["text"]
        if isinstance(obj.get("meta"), dict):
            out["meta"] = obj["meta"]
        char_len, _, _ = _estimate_record_tokens(out, cfg.chars_per_token)
        if char_len < cfg.min_chars:
            return [], "too_short", f"chars={char_len} < min_chars={cfg.min_chars}"
        active_stats.chars_before += char_len
        active_stats.chars_after += char_len
        return [out], None, None

    # 2. Delivered crawl batch schemas.
    if _is_book_record(obj):
        if effective_override is not None:
            recs, reason, detail = extract_book_records(
                obj,
                reader,
                policy,
                active_stats,
                book_dedup=book_dedup,
                book_override_dir=effective_override,
            )
        else:
            recs, reason, detail = extract_book_records(obj, reader, policy, active_stats, book_dedup=book_dedup)
    elif "tracker_source" in obj or ("issue_id" in obj and ("description" in obj or "comments" in obj)):
        rec, reason, detail = extract_chromium_like_record(obj, reader, policy, active_stats)
        recs = [rec] if rec is not None else []
    elif "repo_full_name" in obj and "item_type" in obj:
        rec, reason, detail = extract_github_record(obj, reader, policy, active_stats)
        recs = [rec] if rec is not None else []
    else:
        return [], "unrecognized_schema", f"keys={sorted(obj.keys())[:10]}"

    if not recs:
        return [], reason, detail

    validated: list[dict[str, Any]] = []
    last_reason: str | None = None
    last_detail: str | None = None
    for rec in recs:
        ok, v_reason, v_detail = _validate_cpt_record(rec, cfg)
        if ok:
            validated.append(rec)
        else:
            last_reason, last_detail = v_reason, v_detail

    if not validated:
        return [], last_reason, last_detail
    return validated, None, None


def convert_record(
    obj: Any,
    *,
    reader: BatchReader,
    cfg: ConversionConfig,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Convert one parsed JSON record into a single validated PRM-V6 CPT JSONL dict."""
    recs, reason, detail = convert_record_many(obj, reader=reader, cfg=cfg)
    return (recs[0], None, None) if recs else (None, reason, detail)


def _record_id_preview(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    for key in ("key", "isbn13", "issue_id", "html_url", "issue_url", "title"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            return str(val)[:160]
    return ""


def _process_verified_batch(
    spec: BatchSpec,
    verification: BatchVerificationResult,
    *,
    writer: ShardedJSONLWriter,
    rejected_fh: Any,
    rejected_hasher: Any,
    seen_keys: set[str],
    seen_doc_hashes: set[int],
    book_dedup: BookDedupIndex,
    cfg: ConversionConfig,
) -> _BatchRunStats:
    stats = _BatchRunStats(
        verification=verification,
        raw_bytes=spec.path.stat().st_size if spec.is_zip else verification.bytes_verified,
    )

    def _emit_reject(member: str, line_no: int, record_id: str, reason: str, detail: str) -> None:
        stats.records_rejected += 1
        stats.rejected_by_reason[reason] += 1
        entry = {
            "source": spec.source_name,
            "batch": spec.batch_id,
            "member": member,
            "line": line_no,
            "record_id": record_id,
            "reason": reason,
            "detail": detail[:500],
        }
        raw_bytes = dumps_jsonl_line(entry)
        rejected_fh.write(raw_bytes)
        rejected_hasher.update(raw_bytes)

    with BatchReader(spec) as reader:

        def _handle_record(member: str, line_no: int, obj: Any) -> None:
            rec_id = _record_id_preview(obj)
            if cfg.dedup_by_key and isinstance(obj, dict):
                lkey = _logical_dedup_key(obj, spec.source_name)
                if lkey is not None:
                    if lkey in seen_keys:
                        _emit_reject(member, line_no, rec_id, "duplicate_key", lkey)
                        return
                    seen_keys.add(lkey)

            cpt_recs, reason, detail = convert_record_many(
                obj,
                reader=reader,
                cfg=cfg,
                stats=stats.cleaning_stats,
                book_dedup=book_dedup if cfg.dedup_by_key else None,
            )
            if not cpt_recs:
                _emit_reject(member, line_no, rec_id, reason or "conversion_failed", detail or "")
                return

            for cpt_rec in cpt_recs:
                if cfg.dedup_by_content:
                    doc_hash = compute_doc_hash64(parse_jsonl_record(cpt_rec))
                    if doc_hash in seen_doc_hashes:
                        _emit_reject(member, line_no, rec_id, "duplicate_content", f"doc_hash64={doc_hash:016x}")
                        continue
                    seen_doc_hashes.add(doc_hash)

                meta = cpt_rec.get("meta")
                if isinstance(meta, dict):
                    meta.setdefault("source", spec.source_name)
                    meta.setdefault("batch", spec.batch_id)
                elif "meta" not in cpt_rec:
                    cpt_rec["meta"] = {"source": spec.source_name, "batch": spec.batch_id, "record_id": rec_id}

                chars, est_toks, est_toks_cjk = _estimate_record_tokens(cpt_rec, cfg.chars_per_token)
                writer.write(cpt_rec, chars=chars, est_tokens=est_toks, est_tokens_cjk=est_toks_cjk)
                stats.records_written += 1
                stats.chars_written += chars
                stats.estimated_tokens += est_toks
                stats.estimated_tokens_cjk_aware += est_toks_cjk

        buffered_books: list[tuple[str, int, Any]] = []
        prioritize_books = book_record_priority_key is not None and spec.source_name.lower() == "books"
        checked_first_obj = prioritize_books

        for member in reader.list_record_shards():
            for line_no, raw_line in iter_record_lines(reader, member):
                stats.records_total += 1
                try:
                    line_str = raw_line.decode("utf-8")
                except UnicodeDecodeError as e:
                    _emit_reject(member, line_no, "", "invalid_utf8", str(e))
                    continue
                try:
                    obj = json.loads(line_str)
                except json.JSONDecodeError as e:
                    _emit_reject(member, line_no, "", "invalid_json", str(e))
                    continue

                if not checked_first_obj:
                    checked_first_obj = True
                    if book_record_priority_key is not None and _is_book_record(obj):
                        prioritize_books = True

                if prioritize_books:
                    buffered_books.append((member, line_no, obj))
                else:
                    _handle_record(member, line_no, obj)

        if buffered_books:
            if book_record_priority_key is not None:
                buffered_books.sort(key=_make_book_sort_key(book_record_priority_key, reader, cfg.book_override_dir))
            for member, line_no, obj in buffered_books:
                _handle_record(member, line_no, obj)

    return stats


def _summarize_sources(
    batch_stats: Sequence[_BatchRunStats],
    all_shards: Sequence[ShardInfo],
) -> tuple[dict[str, dict[str, Any]], CleaningStats]:
    by_source: dict[str, dict[str, Any]] = {}
    clean_by_source: dict[str, CleaningStats] = {}
    global_clean = CleaningStats()

    for st in batch_stats:
        src = st.verification.source_name
        entry = by_source.setdefault(
            src,
            {
                "batches": [],
                "batch_count": 0,
                "verified_files": 0,
                "raw_bytes": 0,
                "records_total": 0,
                "records_written": 0,
                "records_rejected": 0,
                "rejected_by_reason": Counter(),
                "output_files": 0,
                "output_bytes": 0,
                "total_chars": 0,
                "estimated_tokens": 0,
                "estimated_tokens_cjk_aware": 0,
            },
        )
        entry["batches"].append(st.verification.batch_id)
        entry["batch_count"] += 1
        entry["verified_files"] += st.verification.files_verified
        entry["raw_bytes"] += st.raw_bytes
        entry["records_total"] += st.records_total
        entry["records_written"] += st.records_written
        entry["records_rejected"] += st.records_rejected
        entry["rejected_by_reason"].update(st.rejected_by_reason)
        entry["total_chars"] += st.chars_written
        entry["estimated_tokens"] += st.estimated_tokens
        entry["estimated_tokens_cjk_aware"] += st.estimated_tokens_cjk_aware

        src_clean = clean_by_source.setdefault(src, CleaningStats())
        src_clean.merge(st.cleaning_stats)
        global_clean.merge(st.cleaning_stats)

    for sh in all_shards:
        src_entry = by_source[sh.source]
        src_entry["output_files"] += 1
        src_entry["output_bytes"] += sh.bytes_written

    summarized = {
        src: {
            **vals,
            "rejected_by_reason": dict(sorted(vals["rejected_by_reason"].items())),
            "cleaning_stats": clean_by_source[src].to_dict(),
        }
        for src, vals in sorted(by_source.items())
    }
    return summarized, global_clean


def _build_manifest(
    *,
    input_path: Path,
    cfg: ConversionConfig,
    all_shards: Sequence[ShardInfo],
    batch_stats: Sequence[_BatchRunStats],
    failed_batches: Sequence[dict[str, str]],
    rejected_rel: str,
    rejected_sha256: str,
    rejected_bytes: int,
) -> dict[str, Any]:
    sources_summary, global_clean = _summarize_sources(batch_stats, all_shards)
    files_list = [
        {
            "path": sh.rel_path,
            "source": sh.source,
            "sha256": sh.sha256,
            "bytes": sh.bytes_written,
            "records": sh.records,
            "chars": sh.chars,
            "estimated_tokens": sh.estimated_tokens,
            "estimated_tokens_cjk_aware": sh.estimated_tokens_cjk_aware,
        }
        for sh in all_shards
    ]
    batches_list = [
        {
            "source": st.verification.source_name,
            "batch_id": st.verification.batch_id,
            "path": st.verification.path,
            "is_zip": st.verification.is_zip,
            "outer_sha256": st.verification.outer_sha256,
            "outer_sha256_verified": st.verification.outer_sha256_verified,
            "success_marker": st.verification.success_marker,
            "files_verified": st.verification.files_verified,
            "bytes_verified": st.verification.bytes_verified,
            "raw_bytes": st.raw_bytes,
            "records_total": st.records_total,
            "records_written": st.records_written,
            "records_rejected": st.records_rejected,
            "rejected_by_reason": dict(sorted(st.rejected_by_reason.items())),
            "chars_written": st.chars_written,
            "estimated_tokens": st.estimated_tokens,
            "estimated_tokens_cjk_aware": st.estimated_tokens_cjk_aware,
            "cleaning_stats": st.cleaning_stats.to_dict(),
        }
        for st in batch_stats
    ]
    totals = {
        "sources": len(sources_summary),
        "batches_verified": len(batch_stats),
        "batches_failed": len(failed_batches),
        "verified_files": sum(s["verified_files"] for s in sources_summary.values()),
        "raw_bytes": sum(s["raw_bytes"] for s in sources_summary.values()),
        "records_total": sum(s["records_total"] for s in sources_summary.values()),
        "records_written": sum(s["records_written"] for s in sources_summary.values()),
        "records_rejected": sum(s["records_rejected"] for s in sources_summary.values()),
        "output_files": len(files_list),
        "output_bytes": sum(sh.bytes_written for sh in all_shards),
        "total_chars": sum(s["total_chars"] for s in sources_summary.values()),
        "estimated_tokens": sum(s["estimated_tokens"] for s in sources_summary.values()),
        "estimated_tokens_cjk_aware": sum(s["estimated_tokens_cjk_aware"] for s in sources_summary.values()),
    }
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "input_root": str(input_path),
        "config": {
            "min_chars": cfg.min_chars,
            "max_attachment_bytes": cfg.max_attachment_bytes,
            "max_issue_attachments_bytes": cfg.max_issue_attachments_bytes,
            "max_diff_file_bytes": cfg.max_diff_file_bytes,
            "max_diff_pr_bytes": cfg.max_diff_pr_bytes,
            "max_diff_line_chars": cfg.max_diff_line_chars,
            "max_shard_bytes": cfg.max_shard_bytes,
            "chars_per_token": cfg.chars_per_token,
            "dedup_by_key": cfg.dedup_by_key,
            "dedup_by_content": cfg.dedup_by_content,
            "include_attachments": cfg.include_attachments,
            "include_diffs": cfg.include_diffs,
            "enable_cleaning": cfg.enable_cleaning,
            "chunk_books": cfg.chunk_books,
            "book_chunk_target_chars": cfg.book_chunk_target_chars,
            "book_chunk_max_chars": cfg.book_chunk_max_chars,
            "book_override_dir": str(cfg.book_override_dir) if cfg.book_override_dir is not None else None,
            "allow_partial_batches": cfg.allow_partial_batches,
        },
        "token_estimation_method": {
            "estimated_tokens": f"round(chars / {cfg.chars_per_token})",
            "estimated_tokens_cjk_aware": f"round(cjk_chars / 1.5 + non_cjk_chars / {cfg.chars_per_token})",
        },
        "cleaning_stats": global_clean.to_dict(),
        "files": files_list,
        "sources": sources_summary,
        "batches": batches_list,
        "failed_batches": list(failed_batches),
        "rejected": {
            "path": rejected_rel,
            "records": totals["records_rejected"],
            "bytes": rejected_bytes,
            "sha256": rejected_sha256,
        },
        "totals": totals,
    }


def _verify_all_batches(
    specs: Sequence[BatchSpec],
    cfg: ConversionConfig,
) -> tuple[list[tuple[BatchSpec, BatchVerificationResult]], list[dict[str, str]]]:
    verified: list[tuple[BatchSpec, BatchVerificationResult]] = []
    failed_batches: list[dict[str, str]] = []
    for spec in specs:
        try:
            vres = verify_batch(spec, require_outer_sha256=cfg.require_outer_sha256)
            verified.append((spec, vres))
            logger.info(
                "Verified %s/%s: %d files (%d bytes)",
                spec.source_name,
                spec.batch_id,
                vres.files_verified,
                vres.bytes_verified,
            )
        except BatchVerificationError as exc:
            if not cfg.allow_partial_batches:
                raise
            logger.error("Skipping failed batch %s/%s: %s", spec.source_name, spec.batch_id, exc)
            failed_batches.append(
                {
                    "source": spec.source_name,
                    "batch_id": spec.batch_id,
                    "path": str(spec.path),
                    "error": str(exc),
                }
            )
    if not verified:
        raise BatchVerificationError("All discovered batches failed verification; no output produced.")
    return verified, failed_batches


def convert_delivered_batches(
    input_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    cfg: ConversionConfig | None = None,
    source_name_override: str | None = None,
    book_override_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Verify and convert all delivered batches under ``input_path`` into ``output_dir``."""
    cfg = cfg or ConversionConfig()
    if book_override_dir is not None:
        cfg = replace(cfg, book_override_dir=Path(book_override_dir).expanduser().resolve())
    elif cfg.book_override_dir is not None:
        cfg = replace(cfg, book_override_dir=Path(cfg.book_override_dir).expanduser().resolve())
    in_root = Path(input_path).expanduser().resolve()
    out_root = Path(output_dir).expanduser().resolve()
    specs = discover_batches(in_root, sources_filter=cfg.sources_filter, source_name_override=source_name_override)
    verified, failed_batches = _verify_all_batches(specs, cfg)

    out_root.mkdir(parents=True, exist_ok=True)
    rejected_path = out_root / "rejected.jsonl"
    rejected_hasher = hashlib.sha256()

    grouped: dict[str, list[tuple[BatchSpec, BatchVerificationResult]]] = {}
    for spec, vres in verified:
        grouped.setdefault(spec.source_name, []).append((spec, vres))

    all_shards: list[ShardInfo] = []
    all_batch_stats: list[_BatchRunStats] = []
    with rejected_path.open("wb") as rejected_fh:
        for source_name, items in sorted(grouped.items()):
            writer = ShardedJSONLWriter(out_root, source_name, cfg.max_shard_bytes)
            seen_keys: set[str] = set()
            seen_doc_hashes: set[int] = set()
            book_dedup = BookDedupIndex()
            try:
                for spec, vres in items:
                    st = _process_verified_batch(
                        spec,
                        vres,
                        writer=writer,
                        rejected_fh=rejected_fh,
                        rejected_hasher=rejected_hasher,
                        seen_keys=seen_keys,
                        seen_doc_hashes=seen_doc_hashes,
                        book_dedup=book_dedup,
                        cfg=cfg,
                    )
                    all_batch_stats.append(st)
                    logger.info(
                        "Converted %s/%s: written=%d rejected=%d est_tokens=%d",
                        spec.source_name,
                        spec.batch_id,
                        st.records_written,
                        st.records_rejected,
                        st.estimated_tokens,
                    )
            finally:
                all_shards.extend(writer.close())

    manifest = _build_manifest(
        input_path=in_root,
        cfg=cfg,
        all_shards=all_shards,
        batch_stats=all_batch_stats,
        failed_batches=failed_batches,
        rejected_rel="rejected.jsonl",
        rejected_sha256=rejected_hasher.hexdigest(),
        rejected_bytes=rejected_path.stat().st_size,
    )
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (out_root / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m miles.data.crawl_delivered_to_cpt_jsonl",
        description="Verify, clean, and convert delivered crawl batches into PRM-V6 CPT JSONL shards.",
    )
    parser.add_argument("--input", required=True, help="Root delivered dir, source dir, batch dir, or .zip file.")
    parser.add_argument("--output", required=True, help="Output dir for <source>/part-*.jsonl and manifest.json.")
    parser.add_argument("--sources", default="", help="Optional comma-separated subset of source directories.")
    parser.add_argument("--source-name", default=None, help="Explicit source name for single-batch/zip input.")
    parser.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS, help="Minimum document characters.")
    parser.add_argument(
        "--max-attachment-bytes",
        type=int,
        default=DEFAULT_MAX_ATTACHMENT_BYTES,
        help="Maximum bytes per text_poc attachment (default 64 KiB).",
    )
    parser.add_argument(
        "--max-diff-file-bytes",
        type=int,
        default=DEFAULT_MAX_DIFF_FILE_BYTES,
        help="Maximum bytes per source file in a GitHub PR diff (default 32 KiB).",
    )
    parser.add_argument(
        "--max-diff-pr-bytes",
        type=int,
        default=DEFAULT_MAX_DIFF_PR_BYTES,
        help="Maximum total diff bytes per GitHub PR (default 96 KiB).",
    )
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=DEFAULT_MAX_SHARD_BYTES,
        help="Maximum bytes per output JSONL shard.",
    )
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=DEFAULT_CHARS_PER_TOKEN,
        help="Characters-per-token divisor for manifest token estimation.",
    )
    parser.add_argument("--book-chunk-target-chars", type=int, default=DEFAULT_BOOK_CHUNK_TARGET_CHARS)
    parser.add_argument("--book-chunk-max-chars", type=int, default=DEFAULT_BOOK_CHUNK_MAX_CHARS)
    parser.add_argument(
        "--book-override-dir",
        type=Path,
        default=None,
        help="Optional directory of cleaned book Markdown overrides passed to extract_book_records.",
    )
    parser.add_argument("--disable-cleaning", action="store_true", help="Disable P0 corpus cleaning rules.")
    parser.add_argument("--no-chunk-books", action="store_true", help="Keep books as whole documents.")
    parser.add_argument("--no-dedup-by-key", action="store_true", help="Disable primary-key deduplication.")
    parser.add_argument("--no-dedup-by-content", action="store_true", help="Disable content-hash deduplication.")
    parser.add_argument("--no-attachments", action="store_true", help="Exclude issue attachments.")
    parser.add_argument("--no-diffs", action="store_true", help="Exclude GitHub PR diff files.")
    parser.add_argument("--allow-partial-batches", action="store_true", help="Skip batches failing verification.")
    parser.add_argument("--require-outer-sha256", action="store_true", help="Require .zip.sha256 for .zip batches.")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=_LOG_LEVELS[args.log_level], format="%(asctime)s %(levelname)s %(message)s")

    sources_filter = tuple(s.strip() for s in args.sources.split(",") if s.strip())
    cfg = ConversionConfig(
        min_chars=args.min_chars,
        max_attachment_bytes=args.max_attachment_bytes,
        max_diff_file_bytes=args.max_diff_file_bytes,
        max_diff_pr_bytes=args.max_diff_pr_bytes,
        max_shard_bytes=args.max_shard_bytes,
        chars_per_token=args.chars_per_token,
        dedup_by_key=not args.no_dedup_by_key,
        dedup_by_content=not args.no_dedup_by_content,
        allow_partial_batches=args.allow_partial_batches,
        require_outer_sha256=args.require_outer_sha256,
        include_attachments=not args.no_attachments,
        include_diffs=not args.no_diffs,
        enable_cleaning=not args.disable_cleaning,
        chunk_books=not args.no_chunk_books,
        book_chunk_target_chars=args.book_chunk_target_chars,
        book_chunk_max_chars=args.book_chunk_max_chars,
        book_override_dir=args.book_override_dir,
        sources_filter=sources_filter,
    )
    try:
        manifest = convert_delivered_batches(
            args.input,
            args.output,
            cfg=cfg,
            source_name_override=args.source_name,
            book_override_dir=args.book_override_dir,
        )
    except (BatchVerificationError, FileNotFoundError, ValueError) as exc:
        logger.error("Conversion aborted: %s", exc)
        return 1

    print(json.dumps(manifest["totals"], ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "BatchSpec",
    "BatchVerificationError",
    "BatchVerificationResult",
    "ConversionConfig",
    "MANIFEST_SCHEMA_VERSION",
    "convert_delivered_batches",
    "convert_record",
    "convert_record_many",
    "discover_batches",
    "estimate_tokens",
    "main",
    "parse_outer_sha256_file",
    "parse_sha256sums",
    "sha256_file",
    "verify_batch",
]


if __name__ == "__main__":
    sys.exit(main())
