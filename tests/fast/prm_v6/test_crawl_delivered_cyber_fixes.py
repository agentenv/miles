# tests/fast/prm_v6/test_crawl_delivered_cyber_fixes.py
"""Regression tests for P0/P1 cyber corpus cleaning fixes and books override/priority wiring."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import zstandard as zstd

from miles.data import crawl_delivered_to_cpt_jsonl as converter
from miles.data.crawl_delivered_cleaners import (
    CleaningPolicy,
    CleaningStats,
    _classify_diff_path,
    _clean_github_diff_stream,
    _is_whitespace_only_diff,
    diff_file_priority_tier,
    extract_chromium_like_record,
    extract_github_record,
    render_fenced_code,
    unescape_markdown_identifiers,
)
from miles.data.crawl_delivered_to_cpt_jsonl import ConversionConfig, convert_delivered_batches, main


class _MemoryBatchReader:
    """Lightweight in-memory reader implementing BatchReaderProtocol for unit tests."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self._files = dict(files)

    def exists(self, rel_path: str) -> bool:
        return rel_path in self._files

    def file_size(self, rel_path: str) -> int:
        return len(self._files[rel_path])

    def open_binary(self, rel_path: str) -> io.BytesIO:
        return io.BytesIO(self._files[rel_path])

    def read_bytes(self, rel_path: str, max_bytes: int | None = None) -> tuple[bytes, bool]:
        data = self._files[rel_path]
        if max_bytes is None or len(data) <= max_bytes:
            return data, False
        return data[:max_bytes], True


def _zst_compress_lines(lines: list[str]) -> bytes:
    payload = "".join(line + "\n" for line in lines).encode("utf-8")
    return zstd.ZstdCompressor(level=3).compress(payload)


def _write_delivered_dir(batch_dir: Path, *, files: dict[str, bytes]) -> Path:
    batch_dir.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []
    for rel, content in sorted(files.items()):
        target = batch_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        sums.append(f"{digest}  {rel}")
    (batch_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (batch_dir / "_SUCCESS").write_text("2026-12-14T00:00:00Z\n", encoding="utf-8")
    return batch_dir


def test_p0_1_chromium_auto_assign_regression_preserved_and_cleaned() -> None:
    regression_comment = (
        "Automatically assigning owner based on suspected regression changelist "
        "https://chromium.googlesource.com/v8/v8/+/abcdef0123456789abcdef0123456789abcdef01 "
        "([turbofan] Optimize bounds check elimination).\n\n"
        "Commit message root cause: eliminated range check on negative index during loop peeling.\n\n"
        "Bug: chromium:1234567\n"
        "Change-Id: I1234567890abcdef1234567890abcdef\n"
        "Reviewed-on: https://chromium-review.googlesource.com/c/v8/v8/+/555555\n"
        "Reviewed-by: Reviewer <reviewer@chromium.org>\n"
        "Commit-Queue: Author <author@chromium.org>\n"
        "Cr-Commit-Position: refs/heads/main@{#91234}\n"
        "[modify] https://crrev.com/abcdef0123/src/compiler/simplified-lowering.cc\n"
    )
    obj = {
        "tracker_source": "chromium",
        "issue_id": 40100001,
        "title": "V8 TurboFan OOB access in simplified lowering",
        "description": "Triggers OOB write when compiling nested loop.",
        "comments": [
            {"comment_index": 1, "body": regression_comment, "is_bot": True},
            {"comment_index": 2, "body": "The Sheriff Bot has triaged this issue.", "is_bot": True},
        ],
    }
    stats = CleaningStats()
    rec, err, _ = extract_chromium_like_record(obj, _MemoryBatchReader({}), CleaningPolicy(), stats)
    assert err is None and rec is not None
    txt = rec["text"]

    assert "https://chromium.googlesource.com/v8/v8/+/abcdef0123456789abcdef0123456789abcdef01" in txt
    assert "eliminated range check on negative index during loop peeling" in txt
    assert "[modify] src/compiler/simplified-lowering.cc" in txt
    assert "Change-Id:" not in txt
    assert "Reviewed-on:" not in txt
    assert "Reviewed-by:" not in txt
    assert "Commit-Queue:" not in txt
    assert "Cr-Commit-Position:" not in txt
    assert "The Sheriff Bot" not in txt
    assert stats.rule_hits["chromium_regression_assign_cleaned"] == 1
    assert stats.rule_hits["chromium_bot_comments_removed"] == 1


def test_p0_2_other_kind_plaintext_pocs_recovered_and_media_still_excluded() -> None:
    files = {
        "att/kerb.ps1": b"$ticket = New-Object System.Security.Principal.WindowsIdentity\nWrite-Host $ticket\n",
        "att/uaf.xsl": b"<xsl:stylesheet version='1.0' xmlns:xsl='http://www.w3.org/1999/XSL/Transform'/>\n",
        "att/flash.as": b"package { public class Exploit { public function run():void {} } }\n",
        "att/PasskeyPoc.java": b"public class PasskeyPoc { public static void main(String[] a) {} }\n",
        "att/proxy.pac": b"function FindProxyForURL(url, host) { return 'PROXY 127.0.0.1:8080'; }\n",
        "att/mod.wasm.wat": b'(module (func (export "boom") unreachable))\n',
        "att/shot.png": b"\x89PNG\r\n\x1a\n",
        "att/demo.mp4": b"not-a-text-video",
        "att/pkg.zip": b"PK\x03\x04archive",
        "att/dropper.exe": b"MZ\x90\x00binary",
    }
    obj = {
        "tracker_source": "project_zero",
        "issue_id": 2401,
        "title": "Multi-format PoC recovery check",
        "description": "Issue containing non-text_poc kind plaintext PoCs.",
        "attachments": [
            {"filename": "kerb.ps1", "kind": "other", "local_relative_path": "att/kerb.ps1"},
            {"filename": "uaf.xsl", "kind": "other", "local_relative_path": "att/uaf.xsl"},
            {"filename": "flash.as", "kind": "", "local_relative_path": "att/flash.as"},
            {"filename": "PasskeyPoc.java", "kind": None, "local_relative_path": "att/PasskeyPoc.java"},
            {"filename": "proxy.pac", "kind": "other", "local_relative_path": "att/proxy.pac"},
            {"filename": "mod.wasm.wat", "kind": "other", "local_relative_path": "att/mod.wasm.wat"},
            {"filename": "shot.png", "kind": "image", "local_relative_path": "att/shot.png"},
            {"filename": "demo.mp4", "kind": "video", "local_relative_path": "att/demo.mp4"},
            {"filename": "pkg.zip", "kind": "archive", "local_relative_path": "att/pkg.zip"},
            {"filename": "dropper.exe", "kind": "other", "local_relative_path": "att/dropper.exe"},
        ],
    }
    stats = CleaningStats()
    rec, err, _ = extract_chromium_like_record(obj, _MemoryBatchReader(files), CleaningPolicy(), stats)
    assert err is None and rec is not None
    txt = rec["text"]

    for expected in ("kerb.ps1", "uaf.xsl", "flash.as", "PasskeyPoc.java", "proxy.pac", "mod.wasm.wat"):
        assert f"### Attachment: {expected}" in txt
    assert "WindowsIdentity" in txt
    assert "xsl:stylesheet" in txt
    assert "public class Exploit" in txt
    assert "PasskeyPoc" in txt
    assert "FindProxyForURL" in txt
    assert "(module (func" in txt

    for excluded in ("shot.png", "demo.mp4", "pkg.zip", "dropper.exe"):
        assert excluded not in txt
    assert stats.rule_hits["attachments_included"] == 6
    assert stats.rule_hits["attachments_other_text_recovered"] == 6
    assert stats.rule_hits["attachments_non_text_poc_skipped"] == 4


def test_p0_3_oversized_attachment_64k_to_512k_truncated_and_huge_asan_head_tail() -> None:
    c_lines = [
        f"int npuselect_line_{i:04d}(int x) {{ return x + {i}; }} // padding for 72KB test\n" for i in range(1100)
    ]
    c_payload = "".join(c_lines).encode("utf-8")
    assert 65_536 < len(c_payload) < 524_288

    huge_non_asan = ("// regular source line padding\n" * 20_000).encode("utf-8")
    assert len(huge_non_asan) > 524_288

    asan_head = "==9999==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x602000000010\n"
    asan_mid = "    #0 0x555555 in frame_helper src/parser.cc:42\n" * 14_000
    asan_tail = "SUMMARY: AddressSanitizer: heap-buffer-overflow src/parser.cc:42 in parse_pkt\n"
    huge_asan = (asan_head + asan_mid + asan_tail).encode("utf-8")
    assert len(huge_asan) > 524_288

    files = {
        "att/npuselect.c": c_payload,
        "att/huge_src.c": huge_non_asan,
        "att/huge_asan.log": huge_asan,
    }
    obj = {
        "tracker_source": "chromium",
        "issue_id": 40100003,
        "title": "Oversized PoC and ASAN truncation",
        "description": "Checks truncation of >64KB attachments and >512KB ASAN logs.",
        "attachments": [
            {"filename": "npuselect.c", "kind": "text_poc", "local_relative_path": "att/npuselect.c"},
            {"filename": "huge_src.c", "kind": "text_poc", "local_relative_path": "att/huge_src.c"},
            {"filename": "huge_asan.log", "kind": "other", "local_relative_path": "att/huge_asan.log"},
        ],
    }
    stats = CleaningStats()
    rec, err, _ = extract_chromium_like_record(obj, _MemoryBatchReader(files), CleaningPolicy(), stats)
    assert err is None and rec is not None
    txt = rec["text"]

    assert "### Attachment: npuselect.c (text_poc)" in txt
    assert "npuselect_line_0000" in txt
    assert "...[attachment truncated]" in txt
    assert "huge_src.c" not in txt
    assert "### Attachment: huge_asan.log (other)" in txt
    assert "ERROR: AddressSanitizer: heap-buffer-overflow" in txt
    assert "...[middle omitted]..." in txt
    assert "SUMMARY: AddressSanitizer: heap-buffer-overflow" in txt
    assert stats.rule_hits["attachments_truncated"] == 2
    assert stats.rule_hits["attachments_oversized_skipped"] == 1


def test_p0_3_ansi_asan_report_stripped_and_included() -> None:
    # Dense ANSI escapes (> 15% escape bytes before stripping) would fail a naive 2% control-char gate.
    ansi_lines = [
        "\x1b[1m\x1b[31m==4242==ERROR: AddressSanitizer: heap-use-after-free\x1b[0m",
        "\x1b[1m\x1b[34mREAD of size 8 at 0x604000000050 thread T0\x1b[0m",
        "\x1b[33m    #0 0x7f1234 in blink::Node::RemoveChild\x1b[0m",
        "\x1b[32mSUMMARY: AddressSanitizer: heap-use-after-free\x1b[0m",
    ]
    files = {"att/asan_color.log": ("\n".join(ansi_lines) + "\n").encode("utf-8")}
    obj = {
        "tracker_source": "chromium",
        "issue_id": 40100004,
        "title": "ANSI colored ASAN log",
        "description": "ASAN log containing terminal color codes.",
        "attachments": [
            {"filename": "asan_color.log", "kind": "text_poc", "local_relative_path": "att/asan_color.log"},
        ],
    }
    stats = CleaningStats()
    rec, err, _ = extract_chromium_like_record(obj, _MemoryBatchReader(files), CleaningPolicy(), stats)
    assert err is None and rec is not None
    txt = rec["text"]

    assert "### Attachment: asan_color.log (text_poc)" in txt
    assert "==4242==ERROR: AddressSanitizer: heap-use-after-free" in txt
    assert "blink::Node::RemoveChild" in txt
    assert "\x1b" not in txt
    assert stats.rule_hits["attachments_ansi_stripped"] == 1
    assert stats.rule_hits["attachments_included"] == 1


def test_p0_3_multiline_long_line_poc_truncated_per_line_not_dropped() -> None:
    poc_cc = "\n".join(
        [
            "#include <cstdio>",
            "#include <cstdlib>",
            "#include <mach/mach.h>",
            'static const char* kPayload = "' + ("A" * 7_000) + '";',
            "int trigger_bug() {",
            '  printf("len=%zu\\n", strlen(kPayload));',
            "  return 0;",
            "}",
            "int main() {",
            "  return trigger_bug();",
            "}",
        ]
    )
    minified_js = "var a='" + ("x" * 6_000) + "';"
    mostly_long = "\n".join(["L" * 5_000, "M" * 5_000, "short1", "short2", "short3", "short4"])

    files = {
        "att/poc.cc": poc_cc.encode("utf-8"),
        "att/min.js": minified_js.encode("utf-8"),
        "att/mostly_long.txt": mostly_long.encode("utf-8"),
    }
    obj = {
        "tracker_source": "project_zero",
        "issue_id": 2405,
        "title": "macOS Mach IPC PoC with embedded payload string",
        "description": "Multiline C++ PoC with one 7,000-char payload line.",
        "attachments": [
            {"filename": "poc.cc", "kind": "text_poc", "local_relative_path": "att/poc.cc"},
            {"filename": "min.js", "kind": "text_poc", "local_relative_path": "att/min.js"},
            {"filename": "mostly_long.txt", "kind": "text_poc", "local_relative_path": "att/mostly_long.txt"},
        ],
    }
    stats = CleaningStats()
    rec, err, _ = extract_chromium_like_record(obj, _MemoryBatchReader(files), CleaningPolicy(), stats)
    assert err is None and rec is not None
    txt = rec["text"]

    assert "### Attachment: poc.cc (text_poc)" in txt
    assert "int trigger_bug()" in txt
    assert "...[long line truncated]" in txt
    assert ("A" * 1_500) not in txt
    assert "min.js" not in txt
    assert "mostly_long.txt" not in txt
    assert stats.rule_hits["attachments_long_lines_truncated"] == 1
    assert stats.rule_hits["attachments_included"] == 1
    assert stats.rule_hits["attachments_binary_or_invalid_skipped"] == 2


def test_p0_4_github_pr_diff_3tier_priority_keeps_core_security_fixes() -> None:
    def _file_diff(path: str, line_prefix: str, count: int) -> str:
        body = "\n".join(f"+{line_prefix}_{i:03d} = validate_input(ctx, {i});" for i in range(count))
        return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,2 +1,{count} @@\n{body}"

    # Alphabetically, catalog/, docs/, Localization/ appear first and would exhaust the budget.
    diff_text = "\n".join(
        [
            _file_diff("catalog/src/generated/resources/org/apache/camel/jms.json", "catalog_entry", 40),
            _file_diff("docs/security/upgrade-notes.md", "doc_paragraph", 40),
            _file_diff("Localization/Resources/zh-CN.json", "l10n_string", 40),
            _file_diff("src/test/java/org/apache/camel/JmsBindingTest.java", "test_case", 12),
            _file_diff("src/Identity/Core/IdentityUserManager.cs", "identity_fix", 15),
            _file_diff("src/main/java/org/apache/camel/component/jms/JmsBinding.java", "jms_fix", 15),
            _file_diff("src/main/java/com/example/ServerCertificateTrust.java", "cert_fix", 15),
        ]
    )
    reader = _MemoryBatchReader({"diffs/pr.diff": diff_text.encode("utf-8")})
    policy = CleaningPolicy(max_diff_file_bytes=32_768, max_diff_pr_bytes=3_200)
    stats = CleaningStats()
    cleaned = _clean_github_diff_stream(reader, "diffs/pr.diff", policy, stats)
    assert cleaned is not None

    # All 3 Tier 0 security source fixes survive and preserve their relative order.
    pos_id = cleaned.index("IdentityUserManager.cs")
    pos_jms = cleaned.index("JmsBinding.java")
    pos_cert = cleaned.index("ServerCertificateTrust.java")
    assert pos_id < pos_jms < pos_cert

    # Tier 2 bulk files are omitted rather than evicting core source fixes.
    assert "catalog/src/generated/resources" not in cleaned
    assert "docs/security/upgrade-notes.md" not in cleaned
    assert "Localization/Resources/zh-CN.json" not in cleaned
    assert "PR diff truncated: omitted" in cleaned


def test_p0_4_diff_file_priority_tier_classification() -> None:
    assert diff_file_priority_tier("src/Identity/IdentityUserManager.cs") == 0
    assert diff_file_priority_tier("packages/angular/build/src/execute-build.ts") == 0
    assert diff_file_priority_tier("net/tls/ServerCertificateTrust.java") == 0

    assert diff_file_priority_tier("tests/auth_test.py") == 1
    assert diff_file_priority_tier("src/JmsBindingTest.java") == 1
    assert diff_file_priority_tier("src/auth.spec.ts") == 1
    assert diff_file_priority_tier(".github/workflows/ci.yml") == 1
    assert diff_file_priority_tier("pom.xml") == 1

    assert diff_file_priority_tier("docs/security.md") == 2
    assert diff_file_priority_tier("README.rst") == 2
    assert diff_file_priority_tier("Localization/Resources/en.json") == 2
    assert diff_file_priority_tier("i18n/fr/messages.json") == 2
    assert diff_file_priority_tier("catalog/src/generated/resources/jms.json") == 2
    assert diff_file_priority_tier("examples/demo.py") == 2
    assert diff_file_priority_tier("benchmarks/bench_parse.c") == 2


def test_p0_5_build_source_paths_not_dropped_while_artifacts_filtered() -> None:
    # Real source code under build/src/ or non-artifact build/*.rs must be kept.
    assert _classify_diff_path("packages/angular/build/src/builders/application/execute-build.ts") is None
    assert _classify_diff_path("packages/angular/build/src/utils/server-rendering.js") is None
    assert _classify_diff_path("crates/crypto/build/codegen.rs") is None
    assert _classify_diff_path("build/src/internal_tool.ts") is None

    # Top-level build/ outputs and bundled artifacts under /build/ must still be filtered.
    assert _classify_diff_path("build/app.js") == "github_diff_vendor_or_generated_skipped"
    assert _classify_diff_path("build/assets/index.html") == "github_diff_vendor_or_generated_skipped"
    assert _classify_diff_path("web/frontend/build/main.js") == "github_diff_vendor_or_generated_skipped"
    assert _classify_diff_path("web/frontend/build/styles.css") == "github_diff_vendor_or_generated_skipped"
    assert _classify_diff_path("web/frontend/build/app.bundle.js") == "github_diff_minified_skipped"


def test_p0_5_do_not_edit_comment_does_not_drop_security_utils() -> None:
    diff_text = "\n".join(
        [
            "diff --git a/src/SecurityUtils.java b/src/SecurityUtils.java",
            "--- a/src/SecurityUtils.java",
            "+++ b/src/SecurityUtils.java",
            "@@ -120,4 +120,6 @@",
            " // do not edit this list without security review",
            '+private static final Set<String> BLOCKED_SCHEMES = Set.of("file", "gopher");',
            "diff --git a/src/SensitiveUtils.java b/src/SensitiveUtils.java",
            "--- a/src/SensitiveUtils.java",
            "+++ b/src/SensitiveUtils.java",
            "@@ -1,4 +1,5 @@",
            " // Please do not edit this header lightly",
            "+public boolean redactToken(String token) { return token != null; }",
            "diff --git a/src/DocMention.java b/src/DocMention.java",
            "--- a/src/DocMention.java",
            "+++ b/src/DocMention.java",
            "@@ -200,3 +200,4 @@",
            " // Note: compares against code generated by upstream compiler",
            "+verifySignature(payload);",
            "diff --git a/api/types.go b/api/types.go",
            "--- /dev/null",
            "+++ b/api/types.go",
            "@@ -0,0 +1,4 @@",
            "+// Code generated by protoc-gen-go. DO NOT EDIT.",
            "+package api",
            "diff --git a/gen/model.ts b/gen/model.ts",
            "--- a/gen/model.ts",
            "+++ b/gen/model.ts",
            "@@ -1,3 +1,4 @@",
            " /* eslint-disable */",
            " // @generated",
            "+export interface User { id: string; }",
        ]
    )
    stats = CleaningStats()
    cleaned = _clean_github_diff_stream(
        _MemoryBatchReader({"d.diff": diff_text.encode("utf-8")}), "d.diff", CleaningPolicy(), stats
    )
    assert cleaned is not None

    assert "src/SecurityUtils.java" in cleaned
    assert "BLOCKED_SCHEMES" in cleaned
    assert "src/SensitiveUtils.java" in cleaned
    assert "redactToken" in cleaned
    assert "src/DocMention.java" in cleaned
    assert "verifySignature" in cleaned

    assert "api/types.go" not in cleaned
    assert "gen/model.ts" not in cleaned
    assert stats.rule_hits["github_diff_vendor_or_generated_skipped"] == 2


def test_p1_1_human_git_show_preserved_and_commit_bot_keeps_short_hash() -> None:
    human_git_show = (
        "Here is the offending commit from git show:\n\n"
        "commit 11223344556677889900aabbccddeeff00112233\n"
        "Author: Researcher <res@example.com>\n"
        "Date: Mon Dec 01 10:00:00 2026 +0000\n\n"
        "    Introduce unchecked memcpy in parser\n"
    )
    real_commit_bot = (
        "The following revision refers to this bug:\n"
        "  https://chromium.googlesource.com/chromium/src/+/fedcba9876543210fedcba9876543210fedcba98\n\n"
        "commit fedcba9876543210fedcba9876543210fedcba98\n"
        "Author: Fixer <fixer@chromium.org>\n"
        "Date: Tue Dec 02 10:00:00 2026\n\n"
        "Validate buffer length before memcpy\n\n"
        "Change-Id: Ideadbeef1234\n"
        "Reviewed-on: https://chromium-review.googlesource.com/c/123\n"
    )
    bot_flagged_git_log = (
        "commit 99887766554433221100ffeeddccbbaa99887766\n"
        "Author: Bot <bot@chromium.org>\n"
        "Date: Wed Dec 03 10:00:00 2026\n\n"
        "Follow-up null check in decoder\n"
    )
    obj = {
        "tracker_source": "chromium",
        "issue_id": 40100011,
        "title": "Human git show vs commit bot",
        "description": "Issue description.",
        "comments": [
            {"comment_index": 1, "body": human_git_show, "is_bot": False},
            {"comment_index": 2, "body": real_commit_bot, "is_bot": False},
            {"comment_index": 3, "body": bot_flagged_git_log, "is_bot": True},
        ],
    }
    stats = CleaningStats()
    rec, err, _ = extract_chromium_like_record(obj, _MemoryBatchReader({}), CleaningPolicy(), stats)
    assert err is None and rec is not None
    txt = rec["text"]

    # Human git show must remain untouched (commit hash + Author preserved)
    assert "commit 11223344556677889900aabbccddeeff00112233" in txt
    assert "Author: Researcher <res@example.com>" in txt

    # Real commit bots are stripped of Gerrit boilerplate yet retain Commit: <12-hex>
    assert "Commit: fedcba987654" in txt
    assert "Validate buffer length before memcpy" in txt
    assert "Commit: 998877665544" in txt
    assert "Follow-up null check in decoder" in txt
    assert "The following revision refers to this bug:" not in txt
    assert "Reviewed-on:" not in txt
    assert stats.rule_hits["chromium_commit_bot_stripped"] == 2


def test_p1_2_unescape_paired_emphasis_without_half_broken_stars() -> None:
    stats = CleaningStats()
    raw = (
        "The server \\*attempts\\* to validate and \\*does not\\* allow "
        "Node\\* ptr or int\\* buf inside `keep \\*attempts\\* literal`."
    )
    fixed = unescape_markdown_identifiers(raw, stats)
    assert "*attempts*" in fixed
    assert "*does not*" in fixed
    assert "\\*attempts*" not in fixed
    assert "\\*does not*" not in fixed
    assert "Node* ptr" in fixed
    assert "int* buf" in fixed
    assert "`keep \\*attempts\\* literal`" in fixed
    assert stats.rule_hits["markdown_escaped_emphasis_fixed"] == 2
    assert stats.rule_hits["markdown_escaped_pointers_fixed"] == 2


def test_p1_3_dynamic_fenced_code_length_prevents_unclosed_blocks() -> None:
    assert render_fenced_code("plain text", "txt") == "```txt\nplain text\n```"
    assert render_fenced_code("before\n```js\nalert(1)\n```\nafter", "md") == (
        "````md\nbefore\n```js\nalert(1)\n```\nafter\n````"
    )
    assert render_fenced_code("````nested````", "") == "`````\n````nested````\n`````"

    # End-to-end attachment & GitHub diff containing triple backticks
    md_poc = "Reproduction:\n```html\n<img src=x onerror=alert(1)>\n```\n"
    cr_obj = {
        "tracker_source": "chromium",
        "issue_id": 40100013,
        "title": "Markdown PoC with triple backticks",
        "description": "Tests dynamic code fence width on attachment.",
        "attachments": [{"filename": "repro.md", "kind": "text_poc", "inline_text_content": md_poc}],
    }
    cr_rec, err, _ = extract_chromium_like_record(cr_obj, _MemoryBatchReader({}), CleaningPolicy(), CleaningStats())
    assert err is None and cr_rec is not None
    assert "````markdown\nReproduction:\n```html" in cr_rec["text"]
    assert cr_rec["text"].endswith("\n````")

    diff_with_ticks = (
        "diff --git a/src/render.py b/src/render.py\n"
        "--- a/src/render.py\n"
        "+++ b/src/render.py\n"
        "@@ -1,2 +1,3 @@\n"
        "+FENCE = '```'\n"
    )
    gh_obj = {
        "key": "org/repo#13",
        "repo_full_name": "org/repo",
        "item_type": "pull_request",
        "number": 13,
        "title": "Escape fenced code blocks in markdown sanitizer",
        "body": "Handles triple backticks safely.",
        "diff_path": "diffs/13.diff",
    }
    gh_rec, err2, _ = extract_github_record(
        gh_obj,
        _MemoryBatchReader({"diffs/13.diff": diff_with_ticks.encode("utf-8")}),
        CleaningPolicy(),
        CleaningStats(),
    )
    assert err2 is None and gh_rec is not None
    assert "````diff\ndiff --git a/src/render.py" in gh_rec["text"]
    assert gh_rec["text"].endswith("\n````")


def test_p1_4_whitespace_only_diff_protects_indent_sensitive_languages() -> None:
    py_indent_fix = [
        "diff --git a/auth/check.py b/auth/check.py",
        "--- a/auth/check.py",
        "+++ b/auth/check.py",
        "@@ -10,4 +10,4 @@",
        " if is_admin(user):",
        "-    grant_access()",
        "-deny_access()",
        "+    grant_access()",
        "+    return",
    ]
    py_pure_reindent = [
        "@@ -10,2 +10,2 @@",
        "-    return allow()",
        "+        return allow()",
    ]
    yaml_indent_fix = [
        "@@ -1,2 +1,2 @@",
        "-  privileged: true",
        "+    privileged: true",
    ]
    makefile_tab_fix = [
        "@@ -1,2 +1,2 @@",
        "-    rm -rf build",
        "+\trm -rf build",
    ]
    c_move_across_hunks = [
        "@@ -10,2 +10,1 @@",
        "-check_bounds(len);",
        "@@ -40,1 +39,2 @@",
        "+check_bounds(len);",
    ]
    c_real_ws_only = [
        "@@ -10,2 +10,2 @@",
        "-if(x>0){return 1;}",
        "+if (x > 0) { return 1; }",
    ]

    assert _is_whitespace_only_diff(py_indent_fix, path="auth/check.py") is False
    assert _is_whitespace_only_diff(py_pure_reindent, path="auth/check.py") is False
    assert _is_whitespace_only_diff(py_pure_reindent, path="auth/check.pyi") is False
    assert _is_whitespace_only_diff(yaml_indent_fix, path="k8s/deploy.yaml") is False
    assert _is_whitespace_only_diff(yaml_indent_fix, path="k8s/deploy.yml") is False
    assert _is_whitespace_only_diff(makefile_tab_fix, path="Makefile") is False
    assert _is_whitespace_only_diff(makefile_tab_fix, path=".Makefile") is False
    assert _is_whitespace_only_diff(c_move_across_hunks, path="src/net.c") is False
    assert _is_whitespace_only_diff(c_real_ws_only, path="src/net.c") is True


def test_book_override_dir_passthrough_and_priority_sorting(tmp_path: Path, monkeypatch: Any) -> None:
    in_root = tmp_path / "delivered"
    override_dir = tmp_path / "book_overrides"
    override_dir.mkdir()

    rec_low = {
        "key": "isbn:9780000000101",
        "isbn13": "9780000000101",
        "title": "Network Security Essentials",
        "format": "pdf",
        "raw_path": "files/101.pdf",
        "markdown_path": "text/101.md",
    }
    rec_high = {
        "key": "isbn:9780000000102",
        "isbn13": "9780000000102",
        "title": "Network Security Essentials",
        "format": "epub",
        "raw_path": "files/102.epub",
        "markdown_path": "text/102.md",
    }
    _write_delivered_dir(
        in_root / "books" / "batch-books-prio",
        files={
            "data/records-00001.jsonl.zst": _zst_compress_lines(
                [json.dumps(rec_low, ensure_ascii=False), json.dumps(rec_high, ensure_ascii=False)]
            ),
            "text/101.md": b"PDF extracted text for Network Security Essentials chapter one content.\n",
            "text/102.md": b"Clean EPUB extracted text for Network Security Essentials chapter one content.\n",
        },
    )

    seen_order: list[str] = []
    seen_overrides: list[Any] = []

    def _fake_priority_key(obj: dict[str, Any]) -> tuple[int, str]:
        # Prefer epub (0) over pdf (1)
        return (0 if obj.get("format") == "epub" else 1, str(obj.get("isbn13") or ""))

    def _fake_extract_book_records(
        obj: dict[str, Any],
        reader: Any,
        policy: Any,
        stats: Any,
        book_dedup: Any = None,
        **kwargs: Any,
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        seen_order.append(str(obj.get("isbn13")))
        seen_overrides.append(kwargs.get("book_override_dir"))
        return (
            [
                {
                    "text": f"# {obj['title']} ({obj['isbn13']})\n\nSufficiently long book body text for validation.",
                    "meta": {"record_id": obj["key"], "schema_kind": "book"},
                }
            ],
            None,
            None,
        )

    monkeypatch.setattr(converter, "book_record_priority_key", _fake_priority_key)
    monkeypatch.setattr(converter, "extract_book_records", _fake_extract_book_records)

    # 1. With CLI --book-override-dir: epub sorted first and override_dir forwarded
    out_with = tmp_path / "out_with"
    rc = main(["--input", str(in_root), "--output", str(out_with), "--book-override-dir", str(override_dir)])
    assert rc == 0
    assert seen_order == ["9780000000102", "9780000000101"]
    assert seen_overrides == [override_dir.resolve(), override_dir.resolve()]
    manifest_with = json.loads((out_with / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_with["config"]["book_override_dir"] == str(override_dir.resolve())

    # 2. Without book_override_dir: keyword is NOT passed (backward compatible)
    seen_order.clear()
    seen_overrides.clear()
    received_kwarg_names: list[set[str]] = []

    def _strict_extract_book_records(
        obj: dict[str, Any],
        reader: Any,
        policy: Any,
        stats: Any,
        book_dedup: Any = None,
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        received_kwarg_names.append(set())
        seen_order.append(str(obj.get("isbn13")))
        return (
            [
                {
                    "text": f"# {obj['title']} ({obj['isbn13']})\n\nSufficiently long book body text without override.",
                    "meta": {"record_id": obj["key"], "schema_kind": "book"},
                }
            ],
            None,
            None,
        )

    monkeypatch.setattr(converter, "extract_book_records", _strict_extract_book_records)
    out_without = tmp_path / "out_without"
    convert_delivered_batches(in_root, out_without, cfg=ConversionConfig())
    assert seen_order == ["9780000000102", "9780000000101"]
    assert len(received_kwarg_names) == 2
