# miles/data/crawl_delivered_cleaners.py
"""Shared cleaning policy/metrics and Chromium, Project Zero, and GitHub P0 cleaners.

Red-line safeguards enforced here:

* Red Line 2: Chromium ``commit_revision_bot`` comments strip Gerrit boilerplate headers/footers
  while preserving the engineer-written root-cause commit description.
* Red Line 3: Chromium ``security_impact == "Informational"`` issues are never filtered out.
* Red Line 4: Project Zero attachments are never filtered by ``.bin`` disk extension;
  ``kind == "text_poc"`` files are gated strictly by content (no NUL, valid UTF-8, low control
  ratio, size cap) and rendered with their original metadata ``filename``.
* Red Line 5: GitHub/Project Zero over-escaped identifier underscores (``\\_``) are unescaped
  outside code spans/blocks while HTML/script PoCs are preserved intact.
"""

from __future__ import annotations

import posixpath
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_MAX_ATTACHMENT_BYTES = 65_536  # 64 KiB per text_poc attachment
DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES = 131_072  # 128 KiB total attachments per issue
DEFAULT_MAX_DIFF_FILE_BYTES = 32_768  # 32 KiB per source file in a GitHub PR diff
DEFAULT_MAX_DIFF_PR_BYTES = 98_304  # 96 KiB total diff per GitHub PR
DEFAULT_MAX_DIFF_LINE_CHARS = 2_000  # Drop minified/generated diff files with longer lines
DEFAULT_MAX_ATTACHMENT_LINE_CHARS = 4_000
DEFAULT_BOOK_CHUNK_TARGET_CHARS = 24_000  # ~6K tokens
DEFAULT_BOOK_CHUNK_MAX_CHARS = 32_000  # ~8K tokens hard cap
DEFAULT_BOOK_CHUNK_MIN_CHARS = 400
_PLACEHOLDER_FIELD = "源站无字段"

_TEXT_ATTACHMENT_KINDS_LEGACY = frozenset({"text_poc", "text", "patch", "log", "code"})
_TEXT_ATTACHMENT_EXTS_LEGACY = frozenset(
    {
        ".txt",
        ".md",
        ".patch",
        ".diff",
        ".log",
        ".py",
        ".js",
        ".mjs",
        ".ts",
        ".html",
        ".htm",
        ".xml",
        ".svg",
        ".css",
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".h",
        ".hpp",
        ".rs",
        ".go",
        ".java",
        ".sh",
        ".bash",
        ".gn",
        ".gni",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".sql",
        ".wat",
        ".wgsl",
        ".glsl",
        ".as",
    }
)
_EXT_TO_FENCE_LANG: dict[str, str] = {
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".html": "html",
    ".htm": "html",
    ".xml": "xml",
    ".css": "css",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".sh": "bash",
    ".bash": "bash",
    ".diff": "diff",
    ".patch": "diff",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sql": "sql",
    ".wat": "wat",
    ".s": "asm",
    ".asm": "asm",
}

_RE_CTRL_ANY = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]+")
_RE_MULTI_BLANK = re.compile(r"\n{3,}")
_RE_WS_NORM = re.compile(r"\s+")

# Chromium / Project Zero regexes
_RE_EMPTY_MONORAIL_LINE = re.compile(r"(?i)[ \t]*\[Empty comment from Monorail migration\][ \t]*")
_RE_MIGRATION_LINE = re.compile(
    r"(?im)^[ \t]*(?:This issue was migrated from [^\n]+|\[Auto-CCs applied\]|"
    r"Migrated from crbug\.com/\S+[^\n]*)[ \t]*$"
)
_RE_COMMIT_BOT_DETECT = re.compile(
    r"(?:^The following revision refers to this bug:|^commit [0-9a-f]{7,40}\nAuthor:)",
    re.M,
)
_RE_COMMIT_BOT_HEADER = re.compile(
    r"(?m)^(?:"
    r"The following revision refers to this bug:\s*|"
    r"\s*https?://(?:chromium|pdfium|skia|webrtc|dawn|angle|v8)\.googlesource\.com/\S+\s*|"
    r"commit [0-9a-f]{7,40}\s*|"
    r"Author:.*|"
    r"Date:.*"
    r")$"
)
_RE_COMMIT_BOT_FOOTER = re.compile(
    r"(?m)^(?:"
    r"Change-Id:|Reviewed-on:|Reviewed-by:|Commit-Queue:|"
    r"Cr-Commit-Position:|Cr-Original-Commit-Position:|Cr-Branched-From:|"
    r"Auto-Submit:|Owners-Override:|Bot-Commit:|No-Presubmit:|"
    r"No-Tree-Checks:|No-Try:|GitOrigin-RevId:|Cq-Include-Trybots:|"
    r"Cq-Depend:|TBR:|NOPRESUBMIT:|NOTREECHECKS:|NOTRY:|Bug:|Fixed:"
    r").*$"
)
_RE_CRREV_FILE_LINE = re.compile(r"(?m)^\[(modify|add|delete|rename|copy)\]\s+https?://crrev\.com/[0-9a-f]+/(.+)$")
_RE_CHROMIUM_NOISE_BOT = re.compile(
    r"(?is)^(?:"
    r"Merge review required:|"
    r"Your change meets the bar and is auto-approved for M\d+|"
    r"This merge request has been approved|"
    r"Please mark your bugs as fixed as soon as|"
    r"This bug has been closed for more than \d+ weeks|"
    r"Automatically assigning owner based on suspected regression|"
    r"The Sheriff Bot|"
    r"We are unable to find a valid owner|"
    r"Setting Pri-\d+ to match security severity|"
    r"Congratulations!\s+The Chrome VRP Panel|"
    r"Thank you for your report!.*Chrome VRP|"
    r"Closing this issue due to inactivity|"
    r"ClusterFuzz testcase \d+ is verified as fixed|"
    r"ClusterFuzz has detected this issue as fixed|"
    r"ClusterFuzz is analyzing your testcase|"
    r"ClusterFuzz testcase \d+ appears to be flaky|"
    r"ClusterFuzz testcase \d+ is still reproducing|"
    r"ClusterFuzz testcase \d+ is closed as invalid|"
    r"ClusterFuzz has detected this issue as fixed in range|"
    r"Automatically applying components based on crash stacktrace"
    r")"
)
_RE_CLUSTERFUZZ_REPORT = re.compile(r"(?m)^Detailed Report:\s*https?://clusterfuzz\.com/")

# GitHub markdown unescape & bot/diff filters
_RE_CODE_OR_INLINE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_RE_ESCAPED_UNDERSCORE_INNER = re.compile(r"(?<=[A-Za-z0-9_])\\_(?=[A-Za-z0-9_])")
_RE_ESCAPED_UNDERSCORE_EDGE_L = re.compile(r"(?<=[\s(\[\{/:.,=])\\_(?=[A-Za-z0-9_])")
_RE_ESCAPED_UNDERSCORE_EDGE_R = re.compile(r"(?<=[A-Za-z0-9_])\\_(?=[\s)\]\},.;:(\n]|$)")
_RE_ESCAPED_PTR_STAR = re.compile(r"(?<=[A-Za-z0-9_])\\\*(?=\s+[A-Za-z_])")

_GITHUB_BOT_LOGINS = frozenset(
    {
        "github-actions",
        "github-actions[bot]",
        "codecov",
        "codecov[bot]",
        "codecov-commenter",
        "mergify",
        "mergify[bot]",
        "k8s-ci-robot",
        "changeset-bot",
        "vercel",
        "vercel[bot]",
        "netlify",
        "netlify[bot]",
        "stale",
        "stale[bot]",
        "dependabot",
        "dependabot[bot]",
        "renovate",
        "renovate[bot]",
        "sonarcloud",
        "sonarcloud[bot]",
        "coveralls",
        "claassistant",
        "google-cla",
        "linux-foundation-easycla",
        "allcontributors",
        "allcontributors[bot]",
        "codacy-bot",
        "deepsource-autofix",
        "snyk-bot",
        "size-limit-action",
        "pre-commit-ci",
        "pre-commit-ci[bot]",
        "github-advanced-security",
        "github-advanced-security[bot]",
        "bors",
        "bors[bot]",
        "codecov-io",
    }
)
_RE_GITHUB_BOT_BODY = re.compile(
    r"(?is)^(?:"
    r"#+\s*Codecov Report|"
    r"\[!\[codecov\]|"
    r"This (?:issue|pull request) has been automatically marked as stale|"
    r"Deploy Preview for [^\n]+ ready|"
    r"<!--\s*Generated by (?:changeset|vercel|codecov|size-limit)|"
    r"Thanks for your pull request\. It looks like this may be your first contribution to a Google open source|"
    r"All contributors have signed the CLA"
    r")"
)
_LOCKFILE_NAMES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "cargo.lock",
        "go.sum",
        "poetry.lock",
        "composer.lock",
        "gemfile.lock",
        "pipfile.lock",
        "uv.lock",
        "flake.lock",
        "bun.lockb",
        "bun.lock",
        "mix.lock",
        "podfile.lock",
        "packages.lock.json",
        "npm-shrinkwrap.json",
    }
)
_MINIFIED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".min.mjs",
    ".bundle.js",
    ".chunk.js",
    ".js.map",
    ".css.map",
    ".map",
)
_VENDOR_DIR_SEGMENTS = frozenset(
    {
        "vendor",
        "third_party",
        "third-party",
        "node_modules",
        "bower_components",
        "dist",
        "build",
        "__snapshots__",
        ".yarn",
    }
)
_GENERATED_SUFFIXES = (
    ".pb.go",
    "_pb2.py",
    "_pb2_grpc.py",
    ".pb.cc",
    ".pb.h",
    ".generated.go",
    ".generated.ts",
    ".g.dart",
    ".snap",
    ".svg",
    ".po",
    ".pot",
    ".mo",
    ".wasm",
)
_GENERATED_BASENAMES = frozenset({"changelog.md", "changes.md", "history.md"})
_GENERATED_HEADER_MARKERS = (
    "@generated",
    "do not edit",
    "code generated by",
    "automatically generated",
    "auto-generated by",
)
_RE_DIFF_HEADER_PATH = re.compile(r"^diff --git a/(.+?) b/(.+)$")


class BatchReaderProtocol(Protocol):
    """Minimal reader interface required by cleaners to fetch companion files."""

    def exists(self, rel_path: str) -> bool: ...
    def file_size(self, rel_path: str) -> int: ...
    def open_binary(self, rel_path: str) -> Any: ...
    def read_bytes(self, rel_path: str, max_bytes: int | None = None) -> tuple[bytes, bool]: ...


@dataclass(frozen=True)
class CleaningPolicy:
    """Knobs controlling P0 cleaning, chunking, and asset/diff budgets."""

    enable_cleaning: bool = True
    include_attachments: bool = True
    include_diffs: bool = True
    max_attachment_bytes: int = DEFAULT_MAX_ATTACHMENT_BYTES
    max_issue_attachments_bytes: int = DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES
    max_diff_file_bytes: int = DEFAULT_MAX_DIFF_FILE_BYTES
    max_diff_pr_bytes: int = DEFAULT_MAX_DIFF_PR_BYTES
    max_diff_line_chars: int = DEFAULT_MAX_DIFF_LINE_CHARS
    chunk_books: bool = True
    book_chunk_target_chars: int = DEFAULT_BOOK_CHUNK_TARGET_CHARS
    book_chunk_max_chars: int = DEFAULT_BOOK_CHUNK_MAX_CHARS
    book_chunk_min_chars: int = DEFAULT_BOOK_CHUNK_MIN_CHARS


@dataclass
class CleaningStats:
    """Per-batch or aggregated rule hit counters and before/after char totals."""

    chars_before: int = 0
    chars_after: int = 0
    rule_hits: Counter[str] = field(default_factory=Counter)

    def bump(self, key: str, count: int = 1) -> None:
        if count > 0:
            self.rule_hits[key] += count

    def merge(self, other: CleaningStats) -> None:
        self.chars_before += other.chars_before
        self.chars_after += other.chars_after
        self.rule_hits.update(other.rule_hits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chars_before": self.chars_before,
            "chars_after": self.chars_after,
            "rule_hits": dict(sorted(self.rule_hits.items())),
        }


def format_meta_lines(pairs: Sequence[tuple[str, Any]], stats: CleaningStats | None = None) -> list[str]:
    lines: list[str] = []
    for label, value in pairs:
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, list):
            rendered = ", ".join(
                str(v).strip()
                for v in value
                if v is not None and str(v).strip() and str(v).strip() != _PLACEHOLDER_FIELD
            )
            if not rendered:
                continue
        else:
            rendered = str(value).strip()
            if not rendered:
                continue
            if rendered == _PLACEHOLDER_FIELD:
                if stats is not None:
                    stats.bump("pz_placeholder_fields_skipped")
                continue
        lines.append(f"- {label}: {rendered}")
    return lines


def _safe_decode_legacy(data: bytes, *, was_truncated: bool) -> str | None:
    if not data or b"\x00" in data:
        return None
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    return text.rstrip() + "\n...[truncated]" if was_truncated else text


def _truncate_text_legacy(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    cut = encoded[:max_bytes].decode("utf-8", errors="ignore").rstrip()
    return cut + "\n...[truncated]"


def _validate_clean_text_poc(data: bytes, *, max_line_chars: int = DEFAULT_MAX_ATTACHMENT_LINE_CHARS) -> str | None:
    """Strict content gate for text PoC attachments: no NUL, valid UTF-8, low control chars."""
    if not data or b"\x00" in data:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    ctrl_count = sum(len(m.group(0)) for m in _RE_CTRL_ANY.finditer(stripped))
    if ctrl_count / len(stripped) >= 0.02:
        return None
    for line in stripped.splitlines():
        if len(line) > max_line_chars:
            return None
    return stripped


def unescape_markdown_identifiers(text: str, stats: CleaningStats) -> str:
    """Restore over-escaped ``\\_`` (and pointer ``\\*``) outside code spans/fenced blocks.

    Red Line 5: never strips HTML tags or ``<script>`` PoC blocks.
    """
    if "\\_" not in text and "\\*" not in text:
        return text
    parts = _RE_CODE_OR_INLINE.split(text)
    out: list[str] = []
    total_u = 0
    total_p = 0
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        seg = part
        for _ in range(2):
            seg, n1 = _RE_ESCAPED_UNDERSCORE_INNER.subn("_", seg)
            seg, n2 = _RE_ESCAPED_UNDERSCORE_EDGE_L.subn("_", seg)
            seg, n3 = _RE_ESCAPED_UNDERSCORE_EDGE_R.subn("_", seg)
            total_u += n1 + n2 + n3
            if (n1 + n2 + n3) == 0:
                break
        seg, np = _RE_ESCAPED_PTR_STAR.subn("*", seg)
        total_p += np
        out.append(seg)
    stats.bump("markdown_escaped_underscores_fixed", total_u)
    stats.bump("markdown_escaped_pointers_fixed", total_p)
    return "".join(out)


# --------------------------------------------------------------------------- #
# Chromium & Project Zero cleaning (Red Lines 2, 3, 4)
# --------------------------------------------------------------------------- #


def _norm_ws(text: str) -> str:
    return _RE_WS_NORM.sub(" ", text).strip()


def _clean_commit_revision_comment(body: str) -> str:
    """Red Line 2: strip Gerrit header/footer boilerplate but keep engineer commit message."""
    cleaned = _RE_COMMIT_BOT_HEADER.sub("", body)
    cleaned = _RE_COMMIT_BOT_FOOTER.sub("", cleaned)
    cleaned = _RE_CRREV_FILE_LINE.sub(r"[\1] \2", cleaned)
    return _RE_MULTI_BLANK.sub("\n\n", cleaned).strip()


def _clean_issue_comment(
    cbody: str,
    *,
    is_first: bool,
    desc_norm: str,
    is_pz: bool,
    seen_clusterfuzz: bool,
    stats: CleaningStats,
) -> tuple[str | None, bool]:
    """Clean one Chromium or Project Zero comment; returns ``(cleaned_or_none, seen_cf)``."""
    if is_first and desc_norm and _norm_ws(cbody) == desc_norm:
        stats.bump("chromium_dup_first_comment_removed")
        return None, seen_clusterfuzz

    without_empty, n_empty = _RE_EMPTY_MONORAIL_LINE.subn("", cbody)
    if n_empty > 0:
        stats.bump("pz_migration_comments_removed" if is_pz else "chromium_empty_migration_comments_removed", n_empty)
        cbody = without_empty.strip()
        if not cbody:
            return None, seen_clusterfuzz

    without_mig, n_mig = _RE_MIGRATION_LINE.subn("", cbody)
    if n_mig > 0:
        without_mig = without_mig.strip()
        if not without_mig:
            stats.bump("pz_migration_comments_removed" if is_pz else "chromium_migration_notice_comments_removed")
            return None, seen_clusterfuzz
        cbody = without_mig

    if not is_pz:
        if _RE_COMMIT_BOT_DETECT.search(cbody):
            stripped = _clean_commit_revision_comment(cbody)
            stats.bump("chromium_commit_bot_stripped")
            return (stripped if stripped else None), seen_clusterfuzz

        if _RE_CLUSTERFUZZ_REPORT.search(cbody):
            if seen_clusterfuzz:
                stats.bump("chromium_bot_comments_removed")
                return None, True
            return cbody, True

        if _RE_CHROMIUM_NOISE_BOT.match(cbody):
            stats.bump("chromium_bot_comments_removed")
            return None, seen_clusterfuzz

    return cbody, seen_clusterfuzz


def _render_issue_attachments(
    attachments: Any,
    *,
    reader: BatchReaderProtocol,
    policy: CleaningPolicy,
    is_pz: bool,
    stats: CleaningStats,
) -> list[str]:
    """Harvest text PoC attachments; Red Line 4 forbids filtering PZ by ``.bin`` extension."""
    if not isinstance(attachments, list):
        return []
    out: list[str] = []
    budget_used = 0

    for att in attachments:
        if not isinstance(att, dict):
            continue
        filename = str(att.get("filename") or "attachment").strip() or "attachment"
        kind = str(att.get("kind") or "").strip().lower()
        inline = att.get("inline_text_content")
        rel = att.get("local_relative_path") or att.get("local_path")

        if not policy.enable_cleaning:
            att_text: str | None = None
            if isinstance(inline, str) and inline.strip():
                att_text = _truncate_text_legacy(inline.strip(), policy.max_attachment_bytes)
            else:
                ext = posixpath.splitext(filename.lower())[1]
                is_cand = (
                    kind in _TEXT_ATTACHMENT_KINDS_LEGACY
                    or bool(att.get("is_text_poc"))
                    or ext in _TEXT_ATTACHMENT_EXTS_LEGACY
                )
                if is_cand and isinstance(rel, str) and rel.strip() and reader.exists(rel):
                    raw, truncated = reader.read_bytes(rel, max_bytes=policy.max_attachment_bytes)
                    att_text = _safe_decode_legacy(raw, was_truncated=truncated)
            if att_text:
                out.append(f"### Attachment: {filename} ({kind or 'text'})\n\n```\n{att_text}\n```")
            continue

        if kind != "text_poc":
            stats.bump("attachments_non_text_poc_skipped")
            continue

        if budget_used >= policy.max_issue_attachments_bytes:
            stats.bump("attachments_budget_skipped")
            continue

        att_text = None
        if isinstance(inline, str) and inline.strip():
            raw_inline = inline.encode("utf-8")
            stats.chars_before += len(inline)
            if len(raw_inline) > policy.max_attachment_bytes:
                stats.bump("attachments_oversized_skipped")
                continue
            att_text = _validate_clean_text_poc(raw_inline)
            if att_text is None:
                stats.bump("attachments_binary_or_invalid_skipped")
                continue
        elif isinstance(rel, str) and rel.strip() and reader.exists(rel):
            fsize = reader.file_size(rel)
            stats.chars_before += fsize
            if fsize <= 0 or fsize > policy.max_attachment_bytes:
                stats.bump("attachments_oversized_skipped")
                continue
            raw, _ = reader.read_bytes(rel, max_bytes=policy.max_attachment_bytes)
            att_text = _validate_clean_text_poc(raw)
            if att_text is None:
                stats.bump("attachments_binary_or_invalid_skipped")
                continue
            if is_pz and rel.lower().endswith(".bin"):
                stats.bump("pz_bin_text_poc_recovered")
        else:
            continue

        att_bytes = len(att_text.encode("utf-8"))
        if budget_used + att_bytes > policy.max_issue_attachments_bytes:
            stats.bump("attachments_budget_skipped")
            continue

        budget_used += att_bytes
        stats.bump("attachments_included")
        ext = posixpath.splitext(filename.lower())[1]
        lang = _EXT_TO_FENCE_LANG.get(ext, "")
        out.append(f"### Attachment: {filename} (text_poc)\n\n```{lang}\n{att_text}\n```")

    return out


def extract_chromium_like_record(
    obj: dict[str, Any],
    reader: BatchReaderProtocol,
    policy: CleaningPolicy,
    stats: CleaningStats,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Convert one Chromium or Project Zero record into CPT JSONL."""
    tracker = str(obj.get("tracker_source") or "chromium")
    is_pz = tracker.lower() in {"project_zero", "project-zero"}
    issue_id = obj.get("issue_id")
    title = str(obj.get("title") or "").strip()
    sections: list[str] = []

    heading = f"# [{tracker}#{issue_id}] {title}" if title else f"# [{tracker}#{issue_id}]"
    meta_lines = format_meta_lines(
        [
            ("Tracker", tracker),
            ("Issue ID", issue_id),
            ("URL", obj.get("issue_url")),
            ("Component", obj.get("component_path")),
            ("Type", obj.get("issue_type")),
            ("Status", obj.get("status")),
            ("Severity", obj.get("severity")),
            ("Security Impact", obj.get("security_impact")),
            ("Priority", obj.get("priority")),
            ("CVE", obj.get("cve_ids")),
            ("Platforms", obj.get("os_platforms")),
            ("Labels", obj.get("labels")),
            ("Created", obj.get("created_at")),
            ("Updated", obj.get("updated_at")),
        ],
        stats=stats,
    )
    sections.append(heading + ("\n\n" + "\n".join(meta_lines) if meta_lines else ""))

    content_blocks = 0
    raw_desc = (obj.get("description") or "").strip()
    stats.chars_before += len(raw_desc)
    desc_norm = _norm_ws(raw_desc)
    description = raw_desc
    if policy.enable_cleaning and description:
        description, n_desc_empty = _RE_EMPTY_MONORAIL_LINE.subn("", description)
        if n_desc_empty:
            stats.bump(
                "pz_migration_comments_removed" if is_pz else "chromium_empty_migration_comments_removed",
                n_desc_empty,
            )
            description = description.strip()
        if is_pz and description:
            description = unescape_markdown_identifiers(description, stats)
    if description:
        sections.append("## Description\n\n" + description)
        content_blocks += 1

    comments = obj.get("comments") or []
    comment_parts: list[str] = []
    seen_cf = bool(_RE_CLUSTERFUZZ_REPORT.search(raw_desc))
    if isinstance(comments, list):
        for pos, c in enumerate(comments):
            if not isinstance(c, dict):
                continue
            raw_cbody = (c.get("body") or "").strip()
            if not raw_cbody:
                continue
            stats.chars_before += len(raw_cbody)
            cbody: str | None = raw_cbody
            if policy.enable_cleaning:
                cbody, seen_cf = _clean_issue_comment(
                    raw_cbody,
                    is_first=(pos == 0 or c.get("comment_index") == 0),
                    desc_norm=desc_norm,
                    is_pz=is_pz,
                    seen_clusterfuzz=seen_cf,
                    stats=stats,
                )
                if not cbody:
                    continue
                if is_pz:
                    cbody = unescape_markdown_identifiers(cbody, stats)
            idx = c.get("comment_index", "")
            created = c.get("created_at") or ""
            bot_tag = " [bot]" if (not policy.enable_cleaning and c.get("is_bot")) else ""
            comment_parts.append(f"### Comment {idx} ({created}){bot_tag}\n\n{cbody}")
    if comment_parts:
        sections.append("## Comments\n\n" + "\n\n".join(comment_parts))
        content_blocks += 1

    commits = obj.get("linked_commits") or []
    commit_lines: list[str] = []
    if isinstance(commits, list):
        for cm in commits:
            if not isinstance(cm, dict):
                continue
            subj = (cm.get("commit_subject") or "").strip()
            chash = (cm.get("commit_hash") or "").strip()
            repo = (cm.get("repo_name") or "").strip()
            url = (cm.get("commit_url") or cm.get("gerrit_cl_url") or "").strip()
            parts = [p for p in (chash[:12] if chash else "", repo, subj, url) if p]
            if parts:
                commit_lines.append("- " + " | ".join(parts))
    if commit_lines:
        sections.append("## Linked Commits\n\n" + "\n".join(commit_lines))
        content_blocks += 1

    if policy.include_attachments:
        att_parts = _render_issue_attachments(
            obj.get("attachments"),
            reader=reader,
            policy=policy,
            is_pz=is_pz,
            stats=stats,
        )
        if att_parts:
            sections.append("## Attachments\n\n" + "\n\n".join(att_parts))
            content_blocks += 1

    if content_blocks == 0 and not title:
        return None, "empty_issue_content", f"issue_id={issue_id}"

    text = "\n\n".join(sections).strip()
    stats.chars_after += len(text)
    return (
        {
            "text": text,
            "meta": {
                "record_id": f"{tracker}:{issue_id}",
                "schema_kind": tracker,
                "issue_id": issue_id,
                "security_impact": obj.get("security_impact"),
            },
        },
        None,
        None,
    )


# --------------------------------------------------------------------------- #
# GitHub cleaning & streaming diff filter (Red Line 5)
# --------------------------------------------------------------------------- #


def _classify_diff_path(path: str) -> str | None:
    """Return a skip reason if ``path`` is a lockfile, minified, or vendor/generated file."""
    norm = path.strip().replace("\\", "/").lstrip("/")
    lower = norm.lower()
    base = posixpath.basename(lower)

    if base in _LOCKFILE_NAMES:
        return "github_diff_lockfile_skipped"
    if any(lower.endswith(sfx) for sfx in _MINIFIED_SUFFIXES):
        return "github_diff_minified_skipped"
    parts = [p for p in lower.split("/") if p]
    if any(seg in _VENDOR_DIR_SEGMENTS for seg in parts[:-1]):
        return "github_diff_vendor_or_generated_skipped"
    if base in _GENERATED_BASENAMES or any(lower.endswith(sfx) for sfx in _GENERATED_SUFFIXES):
        return "github_diff_vendor_or_generated_skipped"
    return None


def _is_whitespace_only_diff(lines: Sequence[str]) -> bool:
    added: list[str] = []
    removed: list[str] = []
    for ln in lines:
        if ln.startswith(("+++", "---")):
            continue
        if ln.startswith("+"):
            s = _RE_WS_NORM.sub("", ln[1:])
            if s:
                added.append(s)
        elif ln.startswith("-"):
            s = _RE_WS_NORM.sub("", ln[1:])
            if s:
                removed.append(s)
    return bool(added or removed) and added == removed


def _extract_diff_target_path(header_line: str) -> str:
    m = _RE_DIFF_HEADER_PATH.match(header_line)
    return m.group(2).strip('"') if m else header_line


def _fmt_byte_cap(n_bytes: int) -> str:
    return f"{n_bytes // 1024}KB" if n_bytes >= 1024 else f"{n_bytes}B"


def _clean_github_diff_stream(
    reader: BatchReaderProtocol,
    diff_path: str,
    policy: CleaningPolicy,
    stats: CleaningStats,
) -> str | None:
    """Stream-filter a GitHub ``.diff`` by file with per-file (32KB) and per-PR (96KB) caps."""
    kept_blocks: list[tuple[str, int]] = []
    cur_lines: list[str] = []
    cur_bytes = 0
    cur_drop_reason: str | None = None
    cur_truncated = False
    cur_seen_lines = 0
    cur_has_header = False

    max_file_bytes = max(1, policy.max_diff_file_bytes)
    max_pr_bytes = max(1, policy.max_diff_pr_bytes)
    max_line_chars = max(1, policy.max_diff_line_chars)

    def _finalize_current() -> None:
        if not cur_has_header:
            return
        if cur_drop_reason is not None:
            stats.bump(cur_drop_reason)
            return
        if not cur_lines:
            return
        if not cur_truncated and _is_whitespace_only_diff(cur_lines):
            stats.bump("github_diff_whitespace_only_skipped")
            return
        block = "\n".join(cur_lines)
        if cur_truncated:
            block = f"{block}\n# ...[file diff truncated at {_fmt_byte_cap(max_file_bytes)}]"
            stats.bump("github_diff_files_truncated")
        kept_blocks.append((block, len(block.encode("utf-8"))))

    with reader.open_binary(diff_path) as fh:
        for raw_line in fh:
            stats.bump("github_diff_bytes_before", len(raw_line))
            stats.chars_before += len(raw_line)
            if b"\x00" in raw_line:
                if cur_has_header and cur_drop_reason is None:
                    cur_drop_reason = "github_diff_binary_skipped"
                continue
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")

            if line.startswith("diff --git "):
                _finalize_current()
                cur_lines, cur_bytes, cur_truncated, cur_seen_lines, cur_has_header = [], 0, False, 0, True
                cur_drop_reason = _classify_diff_path(_extract_diff_target_path(line))
                if cur_drop_reason is None:
                    cur_lines.append(line)
                    cur_bytes = len(line.encode("utf-8")) + 1
                continue

            if not cur_has_header:
                cur_has_header = True
                cur_drop_reason = None

            if cur_drop_reason is not None:
                continue

            cur_seen_lines += 1
            if line.startswith(("Binary files ", "GIT binary patch")):
                cur_drop_reason = "github_diff_binary_skipped"
                cur_lines.clear()
                continue
            if len(line) > max_line_chars:
                cur_drop_reason = "github_diff_long_line_skipped"
                cur_lines.clear()
                continue
            if cur_seen_lines <= 12 and any(m in line.lower() for m in _GENERATED_HEADER_MARKERS):
                cur_drop_reason = "github_diff_vendor_or_generated_skipped"
                cur_lines.clear()
                continue

            if cur_truncated:
                continue
            line_bytes = len(line.encode("utf-8")) + 1
            if cur_bytes + line_bytes > max_file_bytes:
                cur_truncated = True
                continue
            cur_lines.append(line)
            cur_bytes += line_bytes

    _finalize_current()
    if not kept_blocks:
        return None

    selected: list[str] = []
    used_bytes = 0
    omitted_files = 0
    for block, bsize in kept_blocks:
        sep = 1 if selected else 0
        if selected and used_bytes + sep + bsize > max_pr_bytes:
            omitted_files += 1
            continue
        if not selected and bsize > max_pr_bytes:
            trunc_lines: list[str] = []
            acc = 0
            for ln in block.splitlines():
                nb = len(ln.encode("utf-8")) + 1
                if trunc_lines and acc + nb > max_pr_bytes:
                    break
                trunc_lines.append(ln)
                acc += nb
            selected.append("\n".join(trunc_lines) + f"\n# ...[PR diff truncated at {_fmt_byte_cap(max_pr_bytes)}]")
            used_bytes = len(selected[-1].encode("utf-8"))
            stats.bump("github_diff_prs_truncated")
            continue
        selected.append(block)
        used_bytes += sep + bsize

    stats.bump("github_diff_files_kept", len(selected))
    result = "\n".join(selected)
    if omitted_files > 0:
        result = (
            f"{result}\n# ...[PR diff truncated: omitted {omitted_files} more file(s), "
            f"budget={_fmt_byte_cap(max_pr_bytes)}]"
        )
        stats.bump("github_diff_prs_truncated")
    stats.bump("github_diff_bytes_after", len(result.encode("utf-8")))
    return result


def _is_github_bot_comment(comment: dict[str, Any], body: str) -> bool:
    if comment.get("is_bot") is True:
        return True
    author = str(comment.get("author_login") or "").strip().lower()
    if author.endswith("[bot]") or author in _GITHUB_BOT_LOGINS:
        return True
    return bool(_RE_GITHUB_BOT_BODY.match(body))


def _render_github_comments(comments: Any, *, policy: CleaningPolicy, stats: CleaningStats) -> list[str]:
    if not isinstance(comments, list):
        return []
    out: list[str] = []
    for c in comments:
        if not isinstance(c, dict):
            continue
        raw_cbody = (c.get("body") or "").strip()
        if not raw_cbody:
            continue
        stats.chars_before += len(raw_cbody)
        if policy.enable_cleaning and _is_github_bot_comment(c, raw_cbody):
            stats.bump("github_bot_comments_removed")
            continue
        cbody = unescape_markdown_identifiers(raw_cbody, stats) if policy.enable_cleaning else raw_cbody
        author = c.get("author_login") or "anonymous"
        created = c.get("created_at") or ""
        out.append(f"### Comment by {author} ({created})\n\n{cbody}")
    return out


def _render_github_reviews(
    reviews: Any,
    review_comments: Any,
    *,
    policy: CleaningPolicy,
    stats: CleaningStats,
) -> list[str]:
    out: list[str] = []
    if isinstance(reviews, list):
        for r in reviews:
            if not isinstance(r, dict):
                continue
            rbody = (r.get("body") or "").strip()
            if not rbody:
                continue
            stats.chars_before += len(rbody)
            if policy.enable_cleaning and _is_github_bot_comment(r, rbody):
                stats.bump("github_bot_comments_removed")
                continue
            if policy.enable_cleaning:
                rbody = unescape_markdown_identifiers(rbody, stats)
            out.append(f"### Review by {r.get('author_login') or 'reviewer'} [{r.get('state') or ''}]\n\n{rbody}")
    if isinstance(review_comments, list):
        for rc in review_comments:
            if not isinstance(rc, dict):
                continue
            rcbody = (rc.get("body") or "").strip()
            if not rcbody:
                continue
            stats.chars_before += len(rcbody)
            if policy.enable_cleaning and _is_github_bot_comment(rc, rcbody):
                stats.bump("github_bot_comments_removed")
                continue
            if policy.enable_cleaning:
                rcbody = unescape_markdown_identifiers(rcbody, stats)
            path = rc.get("path") or ""
            hunk = (rc.get("diff_hunk") or "").strip()
            author = rc.get("author_login") or "reviewer"
            block = f"### Inline Review on `{path}` by {author}\n\n"
            if hunk:
                block += f"```diff\n{hunk}\n```\n\n"
            out.append(block + rcbody)
    return out


def extract_github_record(
    obj: dict[str, Any],
    reader: BatchReaderProtocol,
    policy: CleaningPolicy,
    stats: CleaningStats,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Convert one GitHub issue / PR / GHSA advisory into CPT JSONL (never serializing ``raw``)."""
    if "raw" in obj and obj["raw"] is not None:
        stats.bump("github_raw_field_ignored")

    repo = str(obj.get("repo_full_name") or "").strip()
    item_type = str(obj.get("item_type") or "issue").strip()
    number = obj.get("number")
    ghsa_id = obj.get("ghsa_id")
    ref = f"#{number}" if number is not None else (str(ghsa_id) if ghsa_id else "")
    title = str(obj.get("title") or "").strip()

    sections: list[str] = []
    heading = f"# [{repo} {item_type} {ref}] {title}".strip()
    meta_lines = format_meta_lines(
        [
            ("Repository", repo),
            ("Type", item_type),
            ("Issue Kind", obj.get("issue_kind")),
            ("GHSA", ghsa_id),
            ("URL", obj.get("html_url")),
            ("State", obj.get("state")),
            ("Severity", obj.get("severity")),
            ("CVSS", obj.get("cvss_score")),
            ("CVE", obj.get("cve_ids")),
            ("CWE", obj.get("cwe_ids")),
            ("Labels", obj.get("labels")),
            ("Created", obj.get("created_at")),
            ("Updated", obj.get("updated_at")),
        ],
        stats=stats,
    )
    sections.append(heading + ("\n\n" + "\n".join(meta_lines) if meta_lines else ""))

    content_blocks = 0
    raw_body = (obj.get("body") or "").strip()
    if raw_body:
        stats.chars_before += len(raw_body)
        body = unescape_markdown_identifiers(raw_body, stats) if policy.enable_cleaning else raw_body
        sections.append("## Body\n\n" + body)
        content_blocks += 1

    comment_parts = _render_github_comments(obj.get("comments"), policy=policy, stats=stats)
    if comment_parts:
        sections.append("## Comments\n\n" + "\n\n".join(comment_parts))
        content_blocks += 1

    review_parts = _render_github_reviews(
        obj.get("reviews"),
        obj.get("review_comments"),
        policy=policy,
        stats=stats,
    )
    if review_parts:
        sections.append("## Code Reviews\n\n" + "\n\n".join(review_parts))
        content_blocks += 1

    if policy.include_diffs:
        diff_path = obj.get("diff_path")
        if isinstance(diff_path, str) and diff_path.strip() and reader.exists(diff_path):
            if policy.enable_cleaning:
                diff_text = _clean_github_diff_stream(reader, diff_path, policy, stats)
            else:
                raw, truncated = reader.read_bytes(diff_path, max_bytes=policy.max_attachment_bytes)
                diff_text = _safe_decode_legacy(raw, was_truncated=truncated)
            if diff_text:
                sections.append(f"## Diff\n\n```diff\n{diff_text}\n```")
                content_blocks += 1

    if content_blocks == 0 and not title:
        return None, "empty_github_content", str(obj.get("key") or "")

    text = "\n\n".join(sections).strip()
    stats.chars_after += len(text)
    record_id = str(obj.get("key") or obj.get("html_url") or f"{repo}:{item_type}:{ref}")
    return (
        {
            "text": text,
            "meta": {
                "record_id": record_id,
                "schema_kind": f"github_{item_type}",
                "repo": repo,
                "item_type": item_type,
            },
        },
        None,
        None,
    )


__all__ = [
    "BatchReaderProtocol",
    "CleaningPolicy",
    "CleaningStats",
    "DEFAULT_BOOK_CHUNK_MAX_CHARS",
    "DEFAULT_BOOK_CHUNK_MIN_CHARS",
    "DEFAULT_BOOK_CHUNK_TARGET_CHARS",
    "DEFAULT_MAX_ATTACHMENT_BYTES",
    "DEFAULT_MAX_DIFF_FILE_BYTES",
    "DEFAULT_MAX_DIFF_LINE_CHARS",
    "DEFAULT_MAX_DIFF_PR_BYTES",
    "DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES",
    "extract_chromium_like_record",
    "extract_github_record",
    "format_meta_lines",
    "unescape_markdown_identifiers",
]
