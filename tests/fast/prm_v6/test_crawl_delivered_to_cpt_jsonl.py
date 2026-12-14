# tests/fast/prm_v6/test_crawl_delivered_to_cpt_jsonl.py
"""Tests for Task 7.13: delivered crawl batch verification and conversion to PRM-V6 CPT JSONL."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
import zstandard as zstd

from miles.data.crawl_delivered_to_cpt_jsonl import (
    BatchVerificationError,
    ConversionConfig,
    convert_delivered_batches,
    main,
    sha256_file,
)
from miles.data.jsonl_cpt_stream import JSONLCPTStreamDataset, resolve_jsonl_sources

VOCAB = 163_840
HIGH_BASE = 65_536
EOS = 163_585
PAD = 163_838


def _simple_encode(text: str) -> list[int]:
    return [HIGH_BASE + (ord(ch) * 7919) % (VOCAB - HIGH_BASE) for ch in text]


def _zst_compress_lines(lines: list[str]) -> bytes:
    payload = "".join(line + "\n" for line in lines).encode("utf-8")
    return zstd.ZstdCompressor(level=3).compress(payload)


def _make_minimal_epub(body_html: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("OEBPS/chap01.xhtml", f"<html><body>{body_html}</body></html>")
    return buf.getvalue()


def _write_delivered_dir(
    batch_dir: Path,
    *,
    files: dict[str, bytes],
    include_success: bool = True,
    include_sums: bool = True,
    tamper_after_sums: dict[str, bytes] | None = None,
    extra_sum_lines: list[str] | None = None,
) -> Path:
    batch_dir.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []
    for rel, content in sorted(files.items()):
        target = batch_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        sums.append(f"{digest}  {rel}")
    if extra_sum_lines:
        sums.extend(extra_sum_lines)
    if include_sums:
        (batch_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    if include_success:
        (batch_dir / "_SUCCESS").write_text("2026-12-14T00:00:00Z\n", encoding="utf-8")
    if tamper_after_sums:
        for rel, bad_content in tamper_after_sums.items():
            (batch_dir / rel).write_bytes(bad_content)
    return batch_dir


def _pack_dir_to_zip(batch_dir: Path, zip_path: Path, *, write_outer_sha: bool = True) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    top = batch_dir.name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(batch_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"{top}/{p.relative_to(batch_dir).as_posix()}")
    if write_outer_sha:
        digest, _ = sha256_file(zip_path)
        zip_path.with_name(zip_path.name + ".sha256").write_text(
            f"{digest}  {zip_path.name}\n",
            encoding="utf-8",
        )
    return zip_path


def _sample_book_batch_files() -> dict[str, bytes]:
    rec_md = {
        "schema_version": "0.1.0",
        "key": "isbn:9780262015066",
        "isbn13": "9780262015066",
        "title": "Quantum Algorithms Primer",
        "authors": ["Alice", "Bob"],
        "publisher": "MIT Press",
        "published_year": 2021,
        "language": "en",
        "subject_group": "math",
        "subjects": ["quantum", "algebra"],
        "format": "epub",
        "raw_path": "files/9780262015066.epub",
        "markdown_path": "text/9780262015066.md",
    }
    rec_epub_only = {
        "schema_version": "0.1.0",
        "key": "isbn:9780000000002",
        "isbn13": "9780000000002",
        "title": "Fallback EPUB Systems Handbook",
        "authors": ["Carol"],
        "publisher": "Test Press",
        "published_year": 2024,
        "language": "en",
        "format": "epub",
        "raw_path": "files/9780000000002.epub",
        "markdown_path": "text/missing.md",
    }
    rec_missing = {
        "schema_version": "0.1.0",
        "key": "isbn:9780000000003",
        "isbn13": "9780000000003",
        "title": "Broken Book Entry",
        "format": "pdf",
        "raw_path": "files/nonexistent.pdf",
        "markdown_path": "text/nonexistent.md",
    }
    lines = [
        json.dumps(rec_md, ensure_ascii=False),
        json.dumps(rec_epub_only, ensure_ascii=False),
        json.dumps(rec_missing, ensure_ascii=False),
        "{not valid json",
    ]
    return {
        "README.md": b"# batch-books-test\n",
        "data/records-00001.jsonl.zst": _zst_compress_lines(lines),
        "text/9780262015066.md": (
            "Chapter 1: Linear algebra foundations for quantum computation and spectral decomposition.\n"
        ).encode("utf-8"),
        "files/9780000000002.epub": _make_minimal_epub(
            "<h1>Systems</h1><p>Kernel scheduling, memory allocators, and lock-free ring buffers in depth.</p>"
        ),
    }


def _sample_chromium_batch_files(*, include_u2028: bool = True) -> dict[str, bytes]:
    sep = " " if include_u2028 else " "
    rec_ok = {
        "tracker_source": "chromium",
        "issue_id": 40050163,
        "issue_url": "https://issues.chromium.org/issues/40050163",
        "title": "Heap UAF in Blink SVG use element",
        "component_path": "Blink>SVG",
        "issue_type": "Vulnerability",
        "status": "Fixed",
        "severity": "S1",
        "security_impact": "High",
        "cve_ids": ["CVE-2026-0001"],
        "os_platforms": ["Linux"],
        "labels": ["Security"],
        "created_at": "2026-10-01T00:00:00Z",
        "updated_at": "2026-10-02T00:00:00Z",
        "description": f"Repro triggers use-after-free{sep}during nested SVG layout traversal.",
        "comments": [
            {
                "comment_index": 1,
                "created_at": "2026-10-01T12:00:00Z",
                "body": "Confirmed on ASan build; patch out for review.",
                "is_bot": False,
            }
        ],
        "linked_commits": [
            {
                "repo_name": "chromium/src",
                "commit_hash": "abcdef1234567890",
                "commit_subject": "Guard SVGUseElement lifetime during traversal",
                "commit_url": "https://chromium-review.googlesource.com/c/1",
            }
        ],
        "attachments": [
            {
                "filename": "repro.html",
                "kind": "text_poc",
                "inline_text_content": "<svg><use href='#x'/></svg>",
            },
            {
                "filename": "extra.patch",
                "kind": "text_poc",
                "local_relative_path": "attachments/40050163/extra.patch",
            },
            {
                "filename": "crash.bin",
                "kind": "text_poc",
                "local_relative_path": "attachments/40050163/crash.bin",
            },
        ],
    }
    rec_empty = {
        "tracker_source": "chromium",
        "issue_id": 99999999,
        "title": "",
        "description": "",
        "comments": [],
    }
    return {
        "README.md": b"# batch-chromium-full\n",
        "data/records-00001.jsonl.zst": _zst_compress_lines(
            [json.dumps(rec_ok, ensure_ascii=False), json.dumps(rec_empty, ensure_ascii=False)]
        ),
        "attachments/40050163/extra.patch": b"diff --git a/svg.cc b/svg.cc\n+if (!node) return;\n",
        "attachments/40050163/crash.bin": b"\x00\x01\x02binarypayload",
    }


def _sample_github_batch_files() -> dict[str, bytes]:
    rec_pr = {
        "key": "org/repo#42",
        "repo_full_name": "org/repo",
        "item_type": "pull_request",
        "number": 42,
        "html_url": "https://github.com/org/repo/pull/42",
        "title": "Fix SSRF redirect bypass in feed fetcher",
        "body": "Validates every redirect hop against private CIDR ranges.",
        "state": "merged",
        "comments": [{"author_login": "dev1", "created_at": "2026-11-01T00:00:00Z", "body": "LGTM after test."}],
        "reviews": [{"author_login": "sec1", "state": "APPROVED", "body": "Verified IPv6 mapped addresses too."}],
        "review_comments": [
            {
                "author_login": "sec1",
                "path": "net/fetch.go",
                "diff_hunk": "@@ -10,2 +10,3 @@\n+checkCIDR(ip)",
                "body": "Good catch.",
            }
        ],
        "diff_path": "diffs/org__repo__42.diff",
        "diff_status": "ok",
    }
    rec_short_text = {"text": "too short"}
    rec_native_chat = {
        "messages": [
            {"role": "system", "content": "You are a security triage assistant."},
            {"role": "user", "content": "Analyze this heap overflow crash report in detail."},
            {"role": "assistant", "content": "The crash occurs due to a missing bounds check before memcpy."},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
    }
    return {
        "README.md": b"# batch-github-full\n",
        "data/records-00001.jsonl.zst": _zst_compress_lines(
            [
                json.dumps(rec_pr, ensure_ascii=False),
                json.dumps(rec_short_text, ensure_ascii=False),
                json.dumps(rec_native_chat, ensure_ascii=False),
            ]
        ),
        "diffs/org__repo__42.diff": ("diff --git a/net/fetch.go b/net/fetch.go\n" + "+x" * 600 + "\n").encode("utf-8"),
    }


def test_missing_success_fails_closed_without_partial_output(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    out_root = tmp_path / "out"
    _write_delivered_dir(in_root / "books" / "batch-books-1", files=_sample_book_batch_files(), include_success=True)
    _write_delivered_dir(
        in_root / "github" / "batch-gh-1",
        files=_sample_github_batch_files(),
        include_success=False,
    )

    with pytest.raises(BatchVerificationError, match="missing _SUCCESS"):
        convert_delivered_batches(in_root, out_root)

    assert not out_root.exists()


def test_tampered_sha256_fails_closed_for_dir_and_outer_zip(tmp_path: Path) -> None:
    in_dir = tmp_path / "delivered_dir"
    _write_delivered_dir(
        in_dir / "chromium" / "batch-full-1",
        files=_sample_chromium_batch_files(),
        tamper_after_sums={"README.md": b"# TAMPERED\n"},
    )
    out_dir = tmp_path / "out_dir"
    with pytest.raises(BatchVerificationError, match="SHA-256 mismatch"):
        convert_delivered_batches(in_dir, out_dir)
    assert not out_dir.exists()

    # Outer .zip.sha256 tamper
    stage = tmp_path / "stage" / "batch-books-zip"
    _write_delivered_dir(stage, files=_sample_book_batch_files())
    zip_dir = tmp_path / "delivered_zip" / "books"
    zp = _pack_dir_to_zip(stage, zip_dir / "batch-books-zip.zip", write_outer_sha=True)
    zp.with_name(zp.name + ".sha256").write_text("0" * 64 + f"  {zp.name}\n", encoding="utf-8")

    out_zip = tmp_path / "out_zip"
    with pytest.raises(BatchVerificationError, match="outer zip SHA-256 mismatch"):
        convert_delivered_batches(tmp_path / "delivered_zip", out_zip)
    assert not out_zip.exists()


def test_path_traversal_in_sha256sums_rejected(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    _write_delivered_dir(
        in_root / "books" / "batch-evil",
        files=_sample_book_batch_files(),
        extra_sum_lines=["a" * 64 + "  ../escape.txt"],
    )
    with pytest.raises(BatchVerificationError, match="Path traversal"):
        convert_delivered_batches(in_root, tmp_path / "out")


def test_allow_partial_batches_skips_bad_and_converts_good(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    _write_delivered_dir(in_root / "books" / "batch-good", files=_sample_book_batch_files())
    _write_delivered_dir(in_root / "github" / "batch-bad", files=_sample_github_batch_files(), include_success=False)

    out_root = tmp_path / "out"
    manifest = convert_delivered_batches(in_root, out_root, cfg=ConversionConfig(allow_partial_batches=True))

    assert manifest["totals"]["batches_verified"] == 1
    assert manifest["totals"]["batches_failed"] == 1
    assert manifest["failed_batches"][0]["batch_id"] == "batch-bad"
    assert "books" in manifest["sources"]
    assert "github" not in manifest["sources"]


def test_end_to_end_zip_and_dir_conversion_and_cpt_stream_consumption(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"

    # 1. books as verified .zip + .zip.sha256
    books_stage = tmp_path / "staging" / "batch-books-20261210"
    _write_delivered_dir(books_stage, files=_sample_book_batch_files())
    _pack_dir_to_zip(books_stage, in_root / "books" / "batch-books-20261210.zip", write_outer_sha=True)

    # 2. chromium: both full zip and older pilot zip (with 1 overlapping issue_id + 1 unique pilot issue_id)
    cr_full_stage = tmp_path / "staging" / "batch-full-20261209"
    _write_delivered_dir(cr_full_stage, files=_sample_chromium_batch_files(include_u2028=True))
    _pack_dir_to_zip(cr_full_stage, in_root / "chromium" / "batch-full-20261209.zip", write_outer_sha=True)

    pilot_dup = {
        "tracker_source": "chromium",
        "issue_id": 40050163,
        "title": "Older pilot copy of 40050163",
        "description": "This older pilot entry should be deduplicated in favor of full.",
    }
    pilot_unique = {
        "tracker_source": "chromium",
        "issue_id": 77777777,
        "title": "Pilot-only V8 bounds check regression",
        "description": "Unique issue only present in the pilot delivery batch.",
    }
    cr_pilot_stage = tmp_path / "staging" / "batch-pilot-20261207"
    _write_delivered_dir(
        cr_pilot_stage,
        files={
            "README.md": b"# batch-pilot\n",
            "data/records-00001.jsonl.zst": _zst_compress_lines(
                [json.dumps(pilot_dup), json.dumps(pilot_unique)]
            ),
        },
    )
    _pack_dir_to_zip(cr_pilot_stage, in_root / "chromium" / "batch-pilot-20261207.zip", write_outer_sha=True)

    # 3. github as extracted directory (also tests truncation of diff and native messages passthrough)
    _write_delivered_dir(in_root / "github" / "batch-full-20261210-diff", files=_sample_github_batch_files())

    out_root = tmp_path / "cpt_out"
    cfg = ConversionConfig(
        min_chars=32,
        max_attachment_bytes=256,
        max_diff_pr_bytes=256,
        require_outer_sha256=False,
    )
    manifest = convert_delivered_batches(in_root, out_root, cfg=cfg)

    # Check source counts
    assert manifest["sources"]["books"]["records_written"] == 2  # md + epub fallback
    assert manifest["sources"]["books"]["records_rejected"] == 2  # missing pdf + invalid json
    assert manifest["sources"]["chromium"]["records_written"] == 2  # full ok + pilot unique
    assert manifest["sources"]["chromium"]["records_rejected"] == 2  # empty issue + pilot dup key
    assert manifest["sources"]["github"]["records_written"] == 2  # PR + native chat
    assert manifest["sources"]["github"]["records_rejected"] == 1  # too short

    # Verify every output file SHA-256 recorded in manifest matches disk
    for fentry in manifest["files"]:
        fpath = out_root / fentry["path"]
        assert fpath.is_file()
        actual_sha, actual_bytes = sha256_file(fpath)
        assert actual_sha == fentry["sha256"]
        assert actual_bytes == fentry["bytes"]

    # Verify diff truncation and binary NUL attachment filtering
    gh_lines = (out_root / "github" / "part-00001.jsonl").read_text(encoding="utf-8").splitlines()
    pr_doc = json.loads(gh_lines[0])
    assert "truncated" in pr_doc["text"]
    assert "checkCIDR(ip)" in pr_doc["text"]

    cr_lines = (out_root / "chromium" / "part-00001.jsonl").read_text(encoding="utf-8").splitlines()
    cr_doc0 = json.loads(cr_lines[0])
    assert "if (!node) return;" in cr_doc0["text"]
    assert "binarypayload" not in cr_doc0["text"]

    # Verify rejected.jsonl has every rejected record with reasons and is excluded from manifest files
    rejected_lines = [
        json.loads(line) for line in (out_root / "rejected.jsonl").read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(rejected_lines) == 5
    reasons = {r["reason"] for r in rejected_lines}
    assert {"missing_book_text", "invalid_json", "empty_issue_content", "duplicate_key", "too_short"} <= reasons

    manifest_path = out_root / "manifest.json"
    resolved = resolve_jsonl_sources(manifest_path)
    assert len(resolved) == 3
    assert all(not p.endswith("rejected.jsonl") for p in resolved)

    # Consume directly with JSONLCPTStreamDataset (strict_schema=True!)
    ds = JSONLCPTStreamDataset(
        manifest_path,
        tokenizer=_simple_encode,
        seq_len=256,
        eos_token_id=EOS,
        pad_token_id=PAD,
        strict_schema=True,
        strict_dedup=True,
    )
    samples = list(ds)
    assert len(samples) >= 1
    assert ds.malformed_skipped == 0
    assert ds.empty_skipped == 0
    assert ds.render_skipped == 0
    assert ds.consumed_docs == 6

    # Native chat record under github keeps [System + Tools] PRM-OFF masking and turn spans
    gh_ds = JSONLCPTStreamDataset(
        out_root / "github",
        tokenizer=_simple_encode,
        seq_len=512,
        eos_token_id=EOS,
        pad_token_id=PAD,
        strict_schema=True,
    )
    gh_samples = list(gh_ds)
    assert gh_ds.consumed_docs == 2
    # At least one segment has sys_len > 0 (from the chat+tools record)
    assert any(sl > 0 for s in gh_samples for sl in s.sys_lens)
    assert any(bool((~s.prm_active_mask[: s.num_real_tokens]).any()) for s in gh_samples)


def test_shard_rotation_and_zip_dir_coexistence_and_project_zero(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"

    # Coexistence of extracted dir and zip with the same batch_id must not double-count
    pz_rec1 = {
        "tracker_source": "project_zero",
        "issue_id": 563848175,
        "title": "libgav1 integer overflow in super-resolution row offset",
        "description": "Detailed analysis of signed integer overflow leading to heap out-of-bounds write.",
    }
    pz_rec2 = {
        "tracker_source": "project_zero",
        "issue_id": 528328342,
        "title": "Linux BPF task storage UAF on fork failure path",
        "description": "Error unwinding path frees uninitialized BPF local storage map pointers.",
    }
    pz_dir = _write_delivered_dir(
        in_root / "project-zero" / "batch-pz-20261213",
        files={
            "README.md": b"# batch-pz\n",
            "data/records-00001.jsonl.zst": _zst_compress_lines(
                [json.dumps(pz_rec1, ensure_ascii=False), json.dumps(pz_rec2, ensure_ascii=False)]
            ),
        },
    )
    _pack_dir_to_zip(pz_dir, in_root / "project-zero" / "batch-pz-20261213.zip", write_outer_sha=True)

    out_root = tmp_path / "out_sharded"
    # Force shard rotation after every record (max_shard_bytes=120)
    manifest = convert_delivered_batches(in_root, out_root, cfg=ConversionConfig(max_shard_bytes=120))

    assert manifest["totals"]["batches_verified"] == 1
    assert manifest["sources"]["project-zero"]["records_written"] == 2
    assert manifest["sources"]["project-zero"]["output_files"] == 2
    assert [f["path"] for f in manifest["files"]] == [
        "project-zero/part-00001.jsonl",
        "project-zero/part-00002.jsonl",
    ]
    for fentry in manifest["files"]:
        actual_sha, actual_bytes = sha256_file(out_root / fentry["path"])
        assert actual_sha == fentry["sha256"]
        assert actual_bytes == fentry["bytes"]

    ds = JSONLCPTStreamDataset(
        out_root / "project-zero",
        tokenizer=_simple_encode,
        seq_len=512,
        eos_token_id=EOS,
        pad_token_id=PAD,
        strict_schema=True,
    )
    assert len(list(ds)) >= 1
    assert ds.consumed_docs == 2


def test_cli_exit_codes(tmp_path: Path) -> None:
    in_root = tmp_path / "in"
    _write_delivered_dir(in_root / "books" / "batch-ok", files=_sample_book_batch_files())
    out_ok = tmp_path / "out_ok"

    rc = main(["--input", str(in_root), "--output", str(out_ok)])
    assert rc == 0
    assert (out_ok / "manifest.json").is_file()

    bad_root = tmp_path / "bad_in"
    _write_delivered_dir(bad_root / "books" / "batch-bad", files=_sample_book_batch_files(), include_success=False)
    out_bad = tmp_path / "out_bad"
    rc_bad = main(["--input", str(bad_root), "--output", str(out_bad)])
    assert rc_bad == 1
    assert not out_bad.exists()


def test_books_cleaning_redline1_latex_restore_pdf_cleanup_chunking_and_isbn_dedup(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    copyright_block = (
        "# Copyright\n\n"
        "ISBN 978-0-13-805095-5\n"
        "All rights reserved. No part of this publication may be reproduced.\n"
        "Library of Congress Cataloging-in-Publication Data.\n"
        "Printed in the United States of America.\n"
    )
    toc_block = "# Table of Contents\n\n" + "\n".join(f"Chapter {i} Topic ...... {i * 15}" for i in range(1, 14))
    chap1 = (
        "# Chapter 1: Statistical Mechanics\n\n"
        "Published online by Cambridge University Press\n"
        "We derive ![$$N \\sim 10^{23}$$](../images/ch1_TeX_IEq1.png) and "
        "![$$a[i] = \\sum_{k=1}^n b_k$$](../images/ch1_TeX_IEq2.png) with "
        "![$E = mc^2$](../images/inline.png) see [[20](#br0100)].\n"
        "![Cover Diagram](../images/cover.png)\n\n"
        "Let \x02 be a signature\x0cwith     padded     alignment     spaces and an algo-\nrithm description.\n\n"
        "```python\ndef keep_indent():\n    x =    1\n    return x\n```\n\n"
        + ("Statistical thermodynamics connects microscopic states to macroscopic observables. " * 14)
    )
    chap2 = "# Chapter 2: Quantum Partition Functions\n\n" + (
        "Eigenvalues of Hermitian operators govern equilibrium ensembles and entropy bounds. " * 18
    )
    full_book = "\n\n".join([copyright_block, toc_block, chap1, chap2])
    dup_book = "\n\n".join([chap1, chap2])

    rec_a = {
        "key": "isbn:9780138050955",
        "isbn13": "9780138050955",
        "title": "Learn Enough Python to Be Dangerous",
        "subject_group": "systems",
        "markdown_path": "text/9780138050955.md",
    }
    rec_b = {
        "key": "isbn:9780138051143",
        "isbn13": "9780138051143",
        "title": "Learn Enough Python to Be Dangerous",
        "subject_group": "systems",
        "markdown_path": "text/9780138051143.md",
    }
    _write_delivered_dir(
        in_root / "books" / "batch-books-clean",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines(
                [json.dumps(rec_a, ensure_ascii=False), json.dumps(rec_b, ensure_ascii=False)]
            ),
            "text/9780138050955.md": full_book.encode("utf-8"),
            "text/9780138051143.md": dup_book.encode("utf-8"),
        },
    )

    out_root = tmp_path / "out_books"
    cfg = ConversionConfig(
        book_chunk_target_chars=1200,
        book_chunk_max_chars=1600,
        book_chunk_min_chars=100,
    )
    manifest = convert_delivered_batches(in_root, out_root, cfg=cfg)

    books_jsonl = (out_root / "books" / "part-00001.jsonl").read_text(encoding="utf-8")
    docs = [json.loads(ln) for ln in books_jsonl.splitlines()]
    assert len(docs) >= 2
    combined = "\n".join(d["text"] for d in docs)

    # Red Line 1: all LaTeX formulas restored, dead image paths removed, anchors simplified
    assert "$$N \\sim 10^{23}$$" in combined
    assert "$$a[i] = \\sum_{k=1}^n b_k$$" in combined
    assert "$E = mc^2$" in combined
    assert "../images/" not in combined
    assert "[20]" in combined and "#br0100" not in combined

    # PDF cleanup checks (preserving fenced code indentation)
    assert "\x02" not in combined and "\x0c" not in combined
    assert "Published online by Cambridge University Press" not in combined
    assert "padded alignment spaces" in combined
    assert "algorithm description" in combined
    assert "    x =    1" in combined

    # Boilerplate copyright/TOC chunks skipped & duplicate ISBN book rejected
    assert "Library of Congress Cataloging-in-Publication" not in combined
    assert "Chapter 5 Topic ...... 75" not in combined
    for d in docs:
        assert d["meta"]["chunk_total"] == len(docs)
        assert len(d["text"]) <= 1800

    hits = manifest["sources"]["books"]["cleaning_stats"]["rule_hits"]
    assert hits["books_epub_latex_restored"] >= 3
    assert hits["books_duplicate_isbn_dropped"] == 1
    assert hits["books_boilerplate_chunks_skipped"] >= 1
    assert manifest["sources"]["books"]["rejected_by_reason"]["duplicate_book_isbn"] == 1


def test_chromium_cleaning_redlines2_3_dedup_bots_and_text_poc_gate(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    desc = "Heap UAF triggered via <script>alert(1)</script> in Blink layout."
    commit_bot_body = (
        "The following revision refers to this bug:\n"
        "  https://chromium.googlesource.com/chromium/src/+/abcdef123456\n\n"
        "commit abcdef1234567890abcdef1234567890abcdef12\n"
        "Author: Dev <[REDACTED_EMAIL]>\n"
        "Date: Tue Dec 01 00:00:00 2026\n\n"
        "[wasm] Fix use-after-free in WasmFullDecoder's zone\n\n"
        "We should only reset the Zone after the Decoder's destructor is invoked.\n\n"
        "Bug: 40050163\n"
        "Change-Id: I1234567890abcdef\n"
        "Reviewed-on: https://chromium-review.googlesource.com/c/chromium/src/+/999\n"
        "Cr-Commit-Position: refs/heads/main@{#123456}\n"
        "[modify] https://crrev.com/abcdef123456/src/wasm/function-body-decoder-impl.h\n"
    )
    rec_main = {
        "tracker_source": "chromium",
        "issue_id": 1001,
        "title": "Blink layout UAF with commit bot and attachments",
        "security_impact": "High",
        "description": desc,
        "comments": [
            {"comment_index": 0, "body": "  " + desc + "\n", "is_bot": False},
            {"comment_index": 1, "body": "[Empty comment from Monorail migration]\n\n", "is_bot": False},
            {
                "comment_index": 2,
                "body": "[Empty comment from Monorail migration]\nFollow-up crash note\u0085kept.",
                "is_bot": False,
            },
            {"comment_index": 3, "body": "This issue was migrated from crbug.com/chromium/1001", "is_bot": False},
            {"comment_index": 4, "body": "Merge review required: M130 branch merge.", "is_bot": False},
            {
                "comment_index": 5,
                "body": "ClusterFuzz testcase 12345 is verified as fixed in range 1:2.",
                "is_bot": False,
            },
            {"comment_index": 6, "body": commit_bot_body, "is_bot": False},
        ],
        "attachments": [
            {"filename": "good_poc.html", "kind": "text_poc", "local_relative_path": "attachments/good_poc.html"},
            {"filename": "huge.log", "kind": "text_poc", "local_relative_path": "attachments/huge.log"},
            {"filename": "nul.txt", "kind": "text_poc", "local_relative_path": "attachments/nul.txt"},
            {"filename": "bad_utf8.txt", "kind": "text_poc", "local_relative_path": "attachments/bad_utf8.txt"},
            {"filename": "screen.png", "kind": "image", "local_relative_path": "attachments/screen.png"},
        ],
    }
    # Red Line 3: Informational security_impact must NEVER be filtered out
    rec_info = {
        "tracker_source": "chromium",
        "issue_id": 1002,
        "title": "Security: Postpwnium: Full exploit chain for ChromeOS",
        "security_impact": "Informational",
        "description": "Full sandbox escape chain combining IPC race and kernel driver bug.",
        "comments": [],
    }
    _write_delivered_dir(
        in_root / "chromium" / "batch-full-20261209",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines([json.dumps(rec_main), json.dumps(rec_info)]),
            "attachments/good_poc.html": b"<svg><script>trigger()</script></svg>\n",
            "attachments/huge.log": (b"A" * 70_000),
            "attachments/nul.txt": b"header\x00binary",
            "attachments/bad_utf8.txt": b"\xff\xfe\xfdnot_utf8",
            "attachments/screen.png": b"\x89PNG\r\n\x1a\n",
        },
    )

    out_root = tmp_path / "out_cr"
    manifest = convert_delivered_batches(in_root, out_root)
    docs = [
        json.loads(ln) for ln in (out_root / "chromium" / "part-00001.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(docs) == 2

    txt0 = docs[0]["text"]
    # Duplicate comments[0] not repeated
    assert txt0.count("Heap UAF triggered via <script>alert(1)</script>") == 1
    assert "[Empty comment from Monorail migration]" not in txt0
    assert "This issue was migrated from crbug.com" not in txt0
    assert "Merge review required:" not in txt0
    assert "ClusterFuzz testcase 12345 is verified as fixed" not in txt0
    # Red Line 2: Gerrit boilerplate stripped, engineer root-cause preserved
    assert "The following revision refers to this bug:" not in txt0
    assert "Reviewed-on:" not in txt0
    assert "Change-Id:" not in txt0
    assert "We should only reset the Zone after the Decoder's destructor is invoked." in txt0
    assert "[modify] src/wasm/function-body-decoder-impl.h" in txt0
    # Attachment gate & Red Line 5 HTML PoC preserved
    assert "### Attachment: good_poc.html (text_poc)" in txt0
    assert "<svg><script>trigger()</script></svg>" in txt0
    assert "huge.log" not in txt0
    assert "nul.txt" not in txt0
    assert "bad_utf8.txt" not in txt0
    assert "screen.png" not in txt0

    # Red Line 3: Informational issue preserved
    assert "Postpwnium: Full exploit chain for ChromeOS" in docs[1]["text"]

    hits = manifest["sources"]["chromium"]["cleaning_stats"]["rule_hits"]
    assert hits["chromium_dup_first_comment_removed"] == 1
    assert hits["chromium_empty_migration_comments_removed"] == 2
    assert "Follow-up crash note" in txt0
    assert "\u0085" not in (out_root / "chromium" / "part-00001.jsonl").read_text(encoding="utf-8")
    assert hits["chromium_migration_notice_comments_removed"] == 1
    assert hits["chromium_commit_bot_stripped"] == 1
    assert hits["chromium_bot_comments_removed"] == 2
    assert hits["attachments_included"] == 1
    assert hits["attachments_oversized_skipped"] == 1
    assert hits["attachments_binary_or_invalid_skipped"] == 2
    assert hits["attachments_non_text_poc_skipped"] == 1


def test_github_cleaning_redline5_case_dedup_unescape_bots_and_diff_filter(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    diff_content = "\n".join(
        [
            "diff --git a/package-lock.json b/package-lock.json",
            "--- a/package-lock.json",
            "+++ b/package-lock.json",
            "+  \"version\": \"1.0.0\"",
            "diff --git a/static/app.min.js b/static/app.min.js",
            "--- a/static/app.min.js",
            "+++ b/static/app.min.js",
            "+var a=1;var b=2;",
            "diff --git a/vendor/lib/foo.go b/vendor/lib/foo.go",
            "--- a/vendor/lib/foo.go",
            "+++ b/vendor/lib/foo.go",
            "+package lib",
            "diff --git a/src/compressed.js b/src/compressed.js",
            "--- a/src/compressed.js",
            "+++ b/src/compressed.js",
            "+" + ("x" * 2100),
            "diff --git a/src/fix_a.c b/src/fix_a.c",
            "--- a/src/fix_a.c",
            "+++ b/src/fix_a.c",
            *[f"+int check_a_{i} = {i}; // bounds check line padding for size test" for i in range(40)],
            "diff --git a/src/fix_b.c b/src/fix_b.c",
            "--- a/src/fix_b.c",
            "+++ b/src/fix_b.c",
            *[f"+int check_b_{i} = {i}; // second file bounds check line padding" for i in range(40)],
            "diff --git a/src/fix_c.c b/src/fix_c.c",
            "--- a/src/fix_c.c",
            "+++ b/src/fix_c.c",
            *[f"+int check_c_{i} = {i}; // third file omitted by PR budget cap" for i in range(40)],
        ]
    )

    rec_full = {
        "key": "WAVM/WAVM#96",
        "repo_full_name": "WAVM/WAVM",
        "item_type": "pull_request",
        "number": 96,
        "html_url": "https://github.com/WAVM/WAVM/pull/96",
        "title": "Fix bounds check in gf_node_get_name",
        "body": (
            "In `keep\\_in_code`, function t2\\_encode\\_packet and gf\\_node\\_get\\_name "
            "and \\_\\_init\\_\\_ take Node\\* ptr. Repro: <script>alert(1)</script>."
        ),
        "raw": {"huge_unused_snapshot": "SHOULD_NEVER_APPEAR"},
        "comments": [
            {"author_login": "codecov[bot]", "is_bot": True, "body": "## Codecov Report 99%"},
            {"author_login": "github-actions", "is_bot": False, "body": "CI status check passed"},
            {"author_login": "researcher", "is_bot": False, "body": "中文分析：触发点在 base\\_scenegraph.c"},
        ],
        "diff_path": "diffs/wavm__96.diff",
    }
    rec_pilot_dup = {
        "key": "wavm/wavm#96",
        "repo_full_name": "wavm/wavm",
        "item_type": "pull_request",
        "number": 96,
        "html_url": "https://github.com/wavm/wavm/pull/96/",
        "title": "Lowercase duplicate in pilot",
        "body": "Duplicate pilot record with lowercase repo URL.",
    }
    rec_pilot_unique = {
        "key": "org/unique#7",
        "repo_full_name": "org/unique",
        "item_type": "issue",
        "number": 7,
        "html_url": "https://github.com/org/unique/issues/7",
        "title": "Pilot-only heap OOB read in parser",
        "body": "Unique issue present only in pilot batch.",
    }

    _write_delivered_dir(
        in_root / "github" / "batch-full-20261210-diff",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines([json.dumps(rec_full, ensure_ascii=False)]),
            "diffs/wavm__96.diff": diff_content.encode("utf-8"),
        },
    )
    _write_delivered_dir(
        in_root / "github" / "batch-pilot-20261207",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines(
                [json.dumps(rec_pilot_dup, ensure_ascii=False), json.dumps(rec_pilot_unique, ensure_ascii=False)]
            ),
        },
    )

    out_root = tmp_path / "out_gh"
    cfg = ConversionConfig(max_diff_file_bytes=1200, max_diff_pr_bytes=2200)
    manifest = convert_delivered_batches(in_root, out_root, cfg=cfg)

    gh_jsonl = (out_root / "github" / "part-00001.jsonl").read_text(encoding="utf-8")
    docs = [json.loads(ln) for ln in gh_jsonl.splitlines()]
    assert len(docs) == 2
    assert manifest["sources"]["github"]["rejected_by_reason"]["duplicate_key"] == 1

    txt0 = docs[0]["text"]
    # Red Line 5: unescaped outside code spans, preserved inside code spans, HTML PoC kept
    assert "t2_encode_packet" in txt0
    assert "gf_node_get_name" in txt0
    assert "__init__" in txt0
    assert "Node* ptr" in txt0
    assert "base_scenegraph.c" in txt0
    assert "`keep\\_in_code`" in txt0
    assert "<script>alert(1)</script>" in txt0
    # raw ignored, bot comments removed, CJK analysis kept
    assert "SHOULD_NEVER_APPEAR" not in txt0
    assert "Codecov Report" not in txt0
    assert "CI status check passed" not in txt0
    assert "中文分析" in txt0
    # Garbage diff files filtered; source diffs bounded cleanly on line/file boundaries
    assert "package-lock.json" not in txt0
    assert "app.min.js" not in txt0
    assert "vendor/lib/foo.go" not in txt0
    assert "compressed.js" not in txt0
    assert "src/fix_a.c" in txt0
    assert "file diff truncated" in txt0
    assert "PR diff truncated: omitted" in txt0
    assert "src/fix_c.c" not in txt0

    hits = manifest["sources"]["github"]["cleaning_stats"]["rule_hits"]
    assert hits["github_raw_field_ignored"] == 1
    assert hits["github_bot_comments_removed"] == 2
    assert hits["markdown_escaped_underscores_fixed"] >= 6
    assert hits["github_diff_lockfile_skipped"] == 1
    assert hits["github_diff_minified_skipped"] == 1
    assert hits["github_diff_vendor_or_generated_skipped"] == 1
    assert hits["github_diff_long_line_skipped"] == 1
    assert hits["github_diff_files_truncated"] >= 1
    assert hits["github_diff_prs_truncated"] == 1


def test_project_zero_cleaning_redline4_bin_text_poc_and_placeholder(tmp_path: Path) -> None:
    in_root = tmp_path / "delivered"
    rec_pz = {
        "tracker_source": "project_zero",
        "issue_id": 1741,
        "title": "Windows GDI double fetch out-of-bounds read",
        "component_path": "源站无字段",
        "cve_ids": ["CVE-2026-9999"],
        "description": "Double fetch in win32k!NtGdiPolyDraw with Node\\* ptr and gdi\\_ctx.",
        "comments": [
            {
                "comment_index": 1,
                "body": (
                    "This issue was migrated from crbug.com/project-zero/1741"
                    "?no_tracker_redirect=1\n\n[Auto-CCs applied]"
                ),
            },
            {"comment_index": 2, "body": "Confirmed fixed in March Patch Tuesday update."},
        ],
        "attachments": [
            {
                "filename": "double_fetch_oob_read.cpp",
                "kind": "text_poc",
                "local_relative_path": "attachments/objects/ab/deadbeef01.bin",
            },
            {
                "filename": "raw_dump.bin",
                "kind": "text_poc",
                "local_relative_path": "attachments/objects/cd/deadbeef02.bin",
            },
        ],
    }
    _write_delivered_dir(
        in_root / "project-zero" / "batch-pz-20261213",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines([json.dumps(rec_pz, ensure_ascii=False)]),
            "attachments/objects/ab/deadbeef01.bin": b"#include <windows.h>\nint main() { return 0; }\n",
            "attachments/objects/cd/deadbeef02.bin": b"\x7fELF\x00\x01\x02binary",
        },
    )

    out_root = tmp_path / "out_pz"
    manifest = convert_delivered_batches(in_root, out_root)
    docs = [
        json.loads(ln)
        for ln in (out_root / "project-zero" / "part-00001.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(docs) == 1
    txt = docs[0]["text"]

    assert "源站无字段" not in txt
    assert "This issue was migrated from crbug.com" not in txt
    assert "Confirmed fixed in March Patch Tuesday update." in txt
    assert "Node* ptr" in txt and "gdi_ctx" in txt
    # Red Line 4: .bin text_poc preserved with original metadata filename; binary .bin rejected
    assert "### Attachment: double_fetch_oob_read.cpp (text_poc)" in txt
    assert "```cpp\n#include <windows.h>" in txt
    assert "deadbeef01.bin" not in txt
    assert "raw_dump.bin" not in txt

    hits = manifest["sources"]["project-zero"]["cleaning_stats"]["rule_hits"]
    assert hits["pz_migration_comments_removed"] == 1
    assert hits["pz_placeholder_fields_skipped"] == 1
    assert hits["pz_bin_text_poc_recovered"] == 1
    assert hits["attachments_binary_or_invalid_skipped"] == 1


def test_disable_cleaning_cli_flag_and_manifest_cleaning_stats(tmp_path: Path) -> None:
    in_root = tmp_path / "in"
    rec = {
        "tracker_source": "chromium",
        "issue_id": 555,
        "title": "Test disable cleaning toggle",
        "description": "Original issue body for cleaning toggle test.",
        "comments": [
            {"comment_index": 0, "body": "Original issue body for cleaning toggle test."},
            {"comment_index": 1, "body": "[Empty comment from Monorail migration]"},
        ],
    }
    _write_delivered_dir(
        in_root / "chromium" / "batch-toggle",
        files={"data/records-00001.jsonl.zst": _zst_compress_lines([json.dumps(rec)])},
    )

    out_raw = tmp_path / "out_raw"
    rc = main(["--input", str(in_root), "--output", str(out_raw), "--disable-cleaning"])
    assert rc == 0
    raw_manifest = json.loads((out_raw / "manifest.json").read_text(encoding="utf-8"))
    assert raw_manifest["config"]["enable_cleaning"] is False
    raw_doc = json.loads((out_raw / "chromium" / "part-00001.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "[Empty comment from Monorail migration]" in raw_doc["text"]
    assert raw_doc["text"].count("Original issue body for cleaning toggle test.") == 2

    out_clean = tmp_path / "out_clean"
    rc2 = main(["--input", str(in_root), "--output", str(out_clean)])
    assert rc2 == 0
    clean_manifest = json.loads((out_clean / "manifest.json").read_text(encoding="utf-8"))
    assert clean_manifest["config"]["enable_cleaning"] is True
    assert clean_manifest["cleaning_stats"]["rule_hits"]["chromium_dup_first_comment_removed"] == 1
    assert clean_manifest["cleaning_stats"]["rule_hits"]["chromium_empty_migration_comments_removed"] == 1


def test_native_messages_and_conversations_passthrough_unmodified_by_cleaning(tmp_path: Path) -> None:
    in_root = tmp_path / "in_native"
    rec_messages = {
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Explain gf\\_node\\_get\\_name and <script>alert(1)</script>."},
            {
                "role": "assistant",
                "content": (
                    "Keeping exact literal text: "
                    "[Empty comment from Monorail migration] and ![$$x$$](img.png)."
                ),
            },
        ],
        "tools": [{"type": "function", "function": {"name": "search_code", "parameters": {"type": "object"}}}],
        "meta": {"custom_id": "chat-1"},
    }
    rec_conversations = {
        "conversations": [
            {"from": "system", "value": "Security research copilot."},
            {"from": "human", "value": "Check t2\\_encode\\_packet and 源站无字段 literal string."},
            {"from": "gpt", "value": "Verified literal preservation across multi-turn ShareGPT format."},
        ],
        "tools": [{"type": "function", "function": {"name": "inspect_diff", "parameters": {"type": "object"}}}],
    }
    _write_delivered_dir(
        in_root / "chat" / "batch-native-1",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines(
                [json.dumps(rec_messages, ensure_ascii=False), json.dumps(rec_conversations, ensure_ascii=False)]
            )
        },
    )

    out_root = tmp_path / "out_native"
    manifest = convert_delivered_batches(in_root, out_root, cfg=ConversionConfig(enable_cleaning=True))
    assert manifest["sources"]["chat"]["records_written"] == 2

    lines = (out_root / "chat" / "part-00001.jsonl").read_text(encoding="utf-8").splitlines()
    out_msg = json.loads(lines[0])
    out_conv = json.loads(lines[1])

    # Exact unmodified passthrough of messages, conversations, and tools
    assert out_msg["messages"] == rec_messages["messages"]
    assert out_msg["tools"] == rec_messages["tools"]
    assert out_conv["conversations"] == rec_conversations["conversations"]
    assert out_conv["tools"] == rec_conversations["tools"]

    # Directly consumable by JSONLCPTStreamDataset with strict_schema=True
    ds = JSONLCPTStreamDataset(
        out_root / "manifest.json",
        tokenizer=_simple_encode,
        seq_len=512,
        eos_token_id=EOS,
        pad_token_id=PAD,
        strict_schema=True,
        strict_dedup=True,
    )
    samples = list(ds)
    assert ds.consumed_docs == 2
    assert ds.malformed_skipped == 0
    assert any(sl > 0 for s in samples for sl in s.sys_lens)
    assert any(len(s.turn_spans) >= 2 for s in samples)


