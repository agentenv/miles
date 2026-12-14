# miles/data/crawl_delivered_cleaners.py
"""Shared cleaning policy/metrics and Chromium, Project Zero, and GitHub P0 cleaners.

Red-line safeguards enforced here:

* Red Line 2: Chromium ``commit_revision_bot`` comments strip Gerrit boilerplate headers/footers
  while preserving the engineer-written root-cause commit description and short commit hash.
* Red Line 3: Chromium ``security_impact == "Informational"`` issues are never filtered out.
* Red Line 4: Project Zero attachments are never filtered by ``.bin`` disk extension;
  text PoC attachments are gated strictly by content (no NUL, valid UTF-8, low control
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

from miles.data.crawl_delivered_diff import (
    _GENERATED_BASENAMES,
    _GENERATED_HEADER_MARKERS,
    _GENERATED_SUFFIXES,
    _LOCKFILE_NAMES,
    _MINIFIED_SUFFIXES,
    _RE_DIFF_HEADER_PATH,
    _VENDOR_DIR_SEGMENTS,
    DEFAULT_MAX_DIFF_FILE_BYTES,
    DEFAULT_MAX_DIFF_LINE_CHARS,
    DEFAULT_MAX_DIFF_PR_BYTES,
    _classify_diff_path,
    _clean_github_diff_stream,
    _extract_diff_target_path,
    _fmt_byte_cap,
    _is_whitespace_only_diff,
    diff_file_priority_tier,
    render_fenced_code,
)

DEFAULT_MAX_ATTACHMENT_BYTES = 65_536  # 64 KiB per text attachment
DEFAULT_MAX_ATTACHMENT_READ_BYTES = 524_288  # 512 KiB upper bound for truncating text attachments
DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES = 131_072  # 128 KiB total attachments per issue
DEFAULT_MAX_ATTACHMENT_LINE_CHARS = 4_000
DEFAULT_BOOK_CHUNK_TARGET_CHARS = 24_000  # ~6K tokens
DEFAULT_BOOK_CHUNK_MAX_CHARS = 32_000  # ~8K tokens hard cap
DEFAULT_BOOK_CHUNK_MIN_CHARS = 400
_PLACEHOLDER_FIELD = "源站无字段"
_ATTACHMENT_TRUNC_SUFFIX = "\n...[attachment truncated]"
_LONG_LINE_KEEP_CHARS = 1_000
_LONG_LINE_TRUNC_SUFFIX = " ...[long line truncated]"
_ASAN_HEAD_TAIL_BYTES = 4_096

_EXCLUDED_ATTACHMENT_KINDS = frozenset({"image", "video", "archive"})
_TEXT_ATTACHMENT_KINDS_LEGACY = frozenset({"text_poc", "text", "patch", "log", "code"})
_TEXT_ATTACHMENT_EXTS = frozenset(
    ".ps1 .java .xsl .xml .as .pbtxt .cmd .bat .pac .eml .pem .gradle .gn .gni "
    ".sh .bash .py .js .mjs .cjs .ts .html .htm .css .c .cc .cpp .cxx .h .hpp "
    ".rs .go .rb .php .pl .lua .sql .json .yaml .yml .toml .ini .cfg .conf "
    ".txt .log .md .diff .patch .svg .wat .wgsl .glsl .s .asm".split()
)
_TEXT_ATTACHMENT_EXTS_LEGACY = _TEXT_ATTACHMENT_EXTS
_ASAN_LOG_EXTS = frozenset({".log", ".txt"})

_EXT_TO_FENCE_LANG: dict[str, str] = {
    ext: lang
    for entry in (
        "c:.c cpp:.cc,.cpp,.cxx,.h,.hpp python:.py javascript:.js,.mjs,.cjs,.pac typescript:.ts "
        "html:.html,.htm xml:.xml,.xsl,.svg css:.css rust:.rs go:.go java:.java bash:.sh,.bash "
        "powershell:.ps1 bat:.cmd,.bat ruby:.rb php:.php perl:.pl lua:.lua actionscript:.as "
        "groovy:.gradle gn:.gn,.gni diff:.diff,.patch json:.json yaml:.yaml,.yml toml:.toml "
        "ini:.ini sql:.sql markdown:.md wat:.wat asm:.s,.asm"
    ).split()
    for lang, exts in [entry.split(":")]
    for ext in exts.split(",")
}

_RE_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_RE_CTRL_ANY = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]+")
_RE_MULTI_BLANK = re.compile(r"\n{3,}")
_RE_WS_NORM = re.compile(r"\s+")
_RE_ASAN_MARKER = re.compile(r"(?:Sanitizer|SUMMARY:)")

# Chromium / Project Zero regexes
_RE_EMPTY_MONORAIL_LINE = re.compile(r"(?i)[ \t]*\[Empty comment from Monorail migration\][ \t]*")
_RE_MIGRATION_LINE = re.compile(
    r"(?im)^[ \t]*(?:This issue was migrated from [^\n]+|\[Auto-CCs applied\]|"
    r"Migrated from crbug\.com/\S+[^\n]*)[ \t]*$"
)
_RE_AUTO_ASSIGN_REGRESSION = re.compile(r"(?i)^Automatically assigning owner based on suspected regression\b")
_RE_COMMIT_BOT_PREFIX = re.compile(r"^\s*The following revision refers to this bug:")
_RE_COMMIT_BOT_DETECT = re.compile(
    r"(?:^The following revision refers to this bug:|^commit [0-9a-f]{7,40}\nAuthor:)",
    re.M,
)
_RE_FULL_COMMIT_HASH = re.compile(r"(?m)^commit\s+([0-9a-f]{40})\b")
_RE_GOOGLESOURCE_COMMIT_HASH = re.compile(
    r"https?://(?:chromium|pdfium|skia|webrtc|dawn|angle|v8)\.googlesource\.com/\S+/\+/([0-9a-f]{40})\b"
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

# GitHub markdown unescape & bot filters
_RE_CODE_OR_INLINE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_RE_ESCAPED_UNDERSCORE_INNER = re.compile(r"(?<=[A-Za-z0-9_])\\_(?=[A-Za-z0-9_])")
_RE_ESCAPED_UNDERSCORE_EDGE_L = re.compile(r"(?<=[\s(\[\{/:.,=])\\_(?=[A-Za-z0-9_])")
_RE_ESCAPED_UNDERSCORE_EDGE_R = re.compile(r"(?<=[A-Za-z0-9_])\\_(?=[\s)\]\},.;:(\n]|$)")
_RE_ESCAPED_EMPHASIS_PAIR = re.compile(r"(?<![A-Za-z0-9_\\])\\\*(\S(?:[^\n*]*?\S)?)\\\*(?![A-Za-z0-9_])")
_RE_ESCAPED_PTR_STAR = re.compile(r"(?<=[A-Za-z0-9_])\\\*(?=\s+[A-Za-z_])")

_GITHUB_BOT_LOGINS = frozenset(
    "github-actions github-actions[bot] codecov codecov[bot] codecov-commenter "
    "mergify mergify[bot] k8s-ci-robot changeset-bot vercel vercel[bot] "
    "netlify netlify[bot] stale stale[bot] dependabot dependabot[bot] "
    "renovate renovate[bot] sonarcloud sonarcloud[bot] coveralls claassistant "
    "google-cla linux-foundation-easycla allcontributors allcontributors[bot] "
    "codacy-bot deepsource-autofix snyk-bot size-limit-action pre-commit-ci "
    "pre-commit-ci[bot] github-advanced-security github-advanced-security[bot] "
    "bors bors[bot] codecov-io".split()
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


def _decode_utf8_prefix(data: bytes, max_bytes: int) -> str | None:
    """Decode up to ``max_bytes`` of UTF-8, trimming an incomplete trailing multi-byte char."""
    prefix = data[:max_bytes]
    for trim in range(4):
        end = len(prefix) - trim
        if end <= 0:
            break
        try:
            return prefix[:end].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return None


def _decode_utf8_suffix(data: bytes) -> str | None:
    """Decode a tail slice of UTF-8 bytes, skipping up to 3 leading continuation bytes."""
    for skip in range(min(4, len(data))):
        try:
            return data[skip:].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return None


def _validate_clean_text_poc_detail(
    data: bytes,
    *,
    max_line_chars: int = DEFAULT_MAX_ATTACHMENT_LINE_CHARS,
) -> tuple[str | None, bool, int]:
    """Validate and sanitize a text PoC payload.

    Returns ``(cleaned_text_or_none, ansi_was_stripped, long_lines_truncated_count)``.
    ANSI SGR/CSI escapes are stripped before measuring control-character ratio.
    For multi-line files (>= 5 lines) where < 25% of lines exceed ``max_line_chars``,
    only those long lines are truncated rather than dropping the entire file.
    """
    if not data or b"\x00" in data:
        return None, False, 0
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, False, 0

    return _sanitize_decoded_text_poc(text, max_line_chars=max_line_chars)


def _sanitize_decoded_text_poc(
    text: str,
    *,
    max_line_chars: int = DEFAULT_MAX_ATTACHMENT_LINE_CHARS,
) -> tuple[str | None, bool, int]:
    cleaned, n_ansi = _RE_ANSI_ESCAPE.subn("", text)
    stripped = cleaned.strip()
    if not stripped:
        return None, n_ansi > 0, 0
    ctrl_count = sum(len(m.group(0)) for m in _RE_CTRL_ANY.finditer(stripped))
    if ctrl_count / len(stripped) >= 0.02:
        return None, n_ansi > 0, 0

    lines = stripped.splitlines()
    long_indices = [i for i, ln in enumerate(lines) if len(ln) > max_line_chars]
    if long_indices:
        if len(lines) >= 5 and (len(long_indices) / len(lines)) < 0.25:
            for idx in long_indices:
                lines[idx] = lines[idx][:_LONG_LINE_KEEP_CHARS] + _LONG_LINE_TRUNC_SUFFIX
            return "\n".join(lines), n_ansi > 0, len(long_indices)
        return None, n_ansi > 0, 0

    return stripped, n_ansi > 0, 0


def _validate_clean_text_poc(data: bytes, *, max_line_chars: int = DEFAULT_MAX_ATTACHMENT_LINE_CHARS) -> str | None:
    """Strict content gate for text PoC attachments: no NUL, valid UTF-8, low control chars."""
    text, _, _ = _validate_clean_text_poc_detail(data, max_line_chars=max_line_chars)
    return text


def unescape_markdown_identifiers(text: str, stats: CleaningStats) -> str:
    """Restore over-escaped ``\\_``, paired ``\\*word\\*``, and pointer ``\\*`` outside code blocks.

    Red Line 5: never strips HTML tags or ``<script>`` PoC blocks.
    """
    if "\\_" not in text and "\\*" not in text:
        return text
    parts = _RE_CODE_OR_INLINE.split(text)
    out: list[str] = []
    total_u = 0
    total_e = 0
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
        seg, ne = _RE_ESCAPED_EMPHASIS_PAIR.subn(r"*\1*", seg)
        total_e += ne
        seg, np = _RE_ESCAPED_PTR_STAR.subn("*", seg)
        total_p += np
        out.append(seg)
    stats.bump("markdown_escaped_underscores_fixed", total_u)
    stats.bump("markdown_escaped_emphasis_fixed", total_e)
    stats.bump("markdown_escaped_pointers_fixed", total_p)
    return "".join(out)


# --------------------------------------------------------------------------- #
# Chromium & Project Zero cleaning (Red Lines 2, 3, 4)
# --------------------------------------------------------------------------- #


def _norm_ws(text: str) -> str:
    return _RE_WS_NORM.sub(" ", text).strip()


def _clean_commit_revision_comment(body: str) -> str:
    """Red Line 2: strip Gerrit header/footer boilerplate but keep commit hash and description."""
    m_hash = _RE_FULL_COMMIT_HASH.search(body) or _RE_GOOGLESOURCE_COMMIT_HASH.search(body)
    short_hash = m_hash.group(1)[:12] if m_hash else None
    cleaned = _RE_COMMIT_BOT_HEADER.sub("", body)
    cleaned = _RE_COMMIT_BOT_FOOTER.sub("", cleaned)
    cleaned = _RE_CRREV_FILE_LINE.sub(r"[\1] \2", cleaned)
    cleaned = _RE_MULTI_BLANK.sub("\n\n", cleaned).strip()
    if short_hash:
        return f"Commit: {short_hash}\n\n{cleaned}" if cleaned else f"Commit: {short_hash}"
    return cleaned


def _clean_auto_assign_regression_comment(body: str) -> str:
    """Lightly clean suspected-regression owner assignment while keeping CL URL & commit message."""
    cleaned = _RE_COMMIT_BOT_FOOTER.sub("", body)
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
    is_bot: bool = False,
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
        if _RE_AUTO_ASSIGN_REGRESSION.match(cbody):
            cleaned = _clean_auto_assign_regression_comment(cbody)
            stats.bump("chromium_regression_assign_cleaned")
            return (cleaned if cleaned else None), seen_clusterfuzz

        is_commit_bot = bool(_RE_COMMIT_BOT_PREFIX.match(cbody)) or (
            is_bot and bool(_RE_COMMIT_BOT_DETECT.search(cbody))
        )
        if is_commit_bot:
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


def _is_text_attachment_candidate(kind: str, filename: str) -> bool:
    """Return True if metadata marks an attachment as ``text_poc`` or a whitelisted plain-text file."""
    if kind in _EXCLUDED_ATTACHMENT_KINDS:
        return False
    if kind == "text_poc":
        return True
    if kind in {"other", ""}:
        lower = filename.lower()
        if lower.endswith(".wasm.wat"):
            return True
        ext = posixpath.splitext(lower)[1]
        return ext in _TEXT_ATTACHMENT_EXTS
    return False


def _read_head_tail_bytes(
    reader: BatchReaderProtocol,
    rel_path: str,
    fsize: int,
    *,
    chunk_bytes: int = _ASAN_HEAD_TAIL_BYTES,
) -> tuple[bytes, bytes]:
    with reader.open_binary(rel_path) as fh:
        head = fh.read(chunk_bytes)
        if fsize <= chunk_bytes * 2:
            return head, fh.read()
        if fh.seekable():
            try:
                fh.seek(max(0, fsize - chunk_bytes))
                return head, fh.read(chunk_bytes)
            except (OSError, ValueError):
                pass
        tail_buf = bytearray()
        while True:
            chunk = fh.read(65_536)
            if not chunk:
                break
            if len(chunk) >= chunk_bytes:
                tail_buf = bytearray(chunk[-chunk_bytes:])
            else:
                tail_buf.extend(chunk)
                if len(tail_buf) > chunk_bytes:
                    del tail_buf[: len(tail_buf) - chunk_bytes]
        return head, bytes(tail_buf)


def _record_sanitize_stats(stats: CleaningStats, *, ansi_stripped: bool, long_trunc: int) -> None:
    if ansi_stripped:
        stats.bump("attachments_ansi_stripped")
    if long_trunc:
        stats.bump("attachments_long_lines_truncated", long_trunc)


def _finalize_truncated_poc(text: str, *, stats: CleaningStats) -> str | None:
    cleaned, ansi_stripped, long_trunc = _sanitize_decoded_text_poc(text)
    if cleaned is None:
        return None
    _record_sanitize_stats(stats, ansi_stripped=ansi_stripped, long_trunc=long_trunc)
    stats.bump("attachments_truncated")
    return cleaned + _ATTACHMENT_TRUNC_SUFFIX


def _extract_oversized_asan_log(head: bytes, tail: bytes, *, stats: CleaningStats) -> str | None:
    if b"\x00" in head or b"\x00" in tail:
        return None
    head_text = _decode_utf8_prefix(head, len(head))
    tail_text = _decode_utf8_suffix(tail)
    if head_text is None or tail_text is None:
        return None
    if not (_RE_ASAN_MARKER.search(head_text) or _RE_ASAN_MARKER.search(tail_text)):
        return None
    return _finalize_truncated_poc(head_text.rstrip() + "\n...[middle omitted]...\n" + tail_text.lstrip(), stats=stats)


def _extract_truncated_attachment_bytes(raw: bytes, *, max_attachment_bytes: int, stats: CleaningStats) -> str | None:
    if not raw or b"\x00" in raw:
        return None
    payload_budget = max(1, max_attachment_bytes - len(_ATTACHMENT_TRUNC_SUFFIX.encode("utf-8")))
    decoded = _decode_utf8_prefix(raw, payload_budget)
    if decoded is None:
        return None
    last_nl = decoded.rfind("\n")
    if last_nl > 0:
        decoded = decoded[:last_nl]
    return _finalize_truncated_poc(decoded, stats=stats)


def _clean_within_limit_bytes(raw: bytes, *, stats: CleaningStats) -> str | None:
    att_text, ansi_stripped, long_trunc = _validate_clean_text_poc_detail(raw)
    if att_text is None:
        stats.bump("attachments_binary_or_invalid_skipped")
        return None
    _record_sanitize_stats(stats, ansi_stripped=ansi_stripped, long_trunc=long_trunc)
    return att_text


def _load_clean_attachment_text(
    *,
    inline: Any,
    rel: Any,
    filename: str,
    reader: BatchReaderProtocol,
    policy: CleaningPolicy,
    is_pz: bool,
    stats: CleaningStats,
) -> str | None:
    max_bytes = max(1, policy.max_attachment_bytes)
    read_cap = max(DEFAULT_MAX_ATTACHMENT_READ_BYTES, max_bytes)
    ext = posixpath.splitext(filename.lower())[1]

    if isinstance(inline, str) and inline.strip():
        raw_inline = inline.encode("utf-8")
        stats.chars_before += len(inline)
        if len(raw_inline) <= max_bytes:
            return _clean_within_limit_bytes(raw_inline, stats=stats)
        if len(raw_inline) <= read_cap:
            att_text = _extract_truncated_attachment_bytes(raw_inline, max_attachment_bytes=max_bytes, stats=stats)
        elif ext in _ASAN_LOG_EXTS:
            att_text = _extract_oversized_asan_log(
                raw_inline[:_ASAN_HEAD_TAIL_BYTES],
                raw_inline[-_ASAN_HEAD_TAIL_BYTES:],
                stats=stats,
            )
        else:
            att_text = None
        if att_text is None:
            stats.bump("attachments_oversized_skipped")
        return att_text

    if not (isinstance(rel, str) and rel.strip() and reader.exists(rel)):
        return None

    fsize = reader.file_size(rel)
    stats.chars_before += fsize
    if fsize <= 0:
        stats.bump("attachments_oversized_skipped")
        return None

    if fsize <= max_bytes:
        raw, _ = reader.read_bytes(rel, max_bytes=max_bytes)
        att_text = _clean_within_limit_bytes(raw, stats=stats)
        if att_text is None:
            return None
    elif fsize <= read_cap:
        raw, _ = reader.read_bytes(rel, max_bytes=read_cap)
        att_text = _extract_truncated_attachment_bytes(raw, max_attachment_bytes=max_bytes, stats=stats)
        if att_text is None:
            stats.bump("attachments_oversized_skipped")
            return None
    else:
        att_text = None
        if ext in _ASAN_LOG_EXTS:
            head, tail = _read_head_tail_bytes(reader, rel, fsize)
            att_text = _extract_oversized_asan_log(head, tail, stats=stats)
        if att_text is None:
            stats.bump("attachments_oversized_skipped")
            return None

    if is_pz and rel.lower().endswith(".bin"):
        stats.bump("pz_bin_text_poc_recovered")
    return att_text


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
                out.append(f"### Attachment: {filename} ({kind or 'text'})\n\n{render_fenced_code(att_text)}")
            continue

        if not _is_text_attachment_candidate(kind, filename):
            stats.bump("attachments_non_text_poc_skipped")
            continue

        if budget_used >= policy.max_issue_attachments_bytes:
            stats.bump("attachments_budget_skipped")
            continue

        att_text = _load_clean_attachment_text(
            inline=inline,
            rel=rel,
            filename=filename,
            reader=reader,
            policy=policy,
            is_pz=is_pz,
            stats=stats,
        )
        if att_text is None:
            continue

        att_bytes = len(att_text.encode("utf-8"))
        if budget_used + att_bytes > policy.max_issue_attachments_bytes:
            stats.bump("attachments_budget_skipped")
            continue

        budget_used += att_bytes
        stats.bump("attachments_included")
        if kind != "text_poc":
            stats.bump("attachments_other_text_recovered")
        ext = posixpath.splitext(filename.lower())[1]
        lang = _EXT_TO_FENCE_LANG.get(ext, "")
        kind_label = "text_poc" if kind == "text_poc" else (kind or "text")
        out.append(f"### Attachment: {filename} ({kind_label})\n\n{render_fenced_code(att_text, lang)}")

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
                    is_bot=bool(c.get("is_bot")),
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
# GitHub cleaning (Red Line 5; diff stream logic lives in crawl_delivered_diff)
# --------------------------------------------------------------------------- #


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
                block += f"{render_fenced_code(hunk, 'diff')}\n\n"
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
                sections.append(f"## Diff\n\n{render_fenced_code(diff_text, 'diff')}")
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
    "DEFAULT_MAX_ATTACHMENT_READ_BYTES",
    "DEFAULT_MAX_DIFF_FILE_BYTES",
    "DEFAULT_MAX_DIFF_LINE_CHARS",
    "DEFAULT_MAX_DIFF_PR_BYTES",
    "DEFAULT_MAX_ISSUE_ATTACHMENTS_BYTES",
    "_GENERATED_BASENAMES",
    "_GENERATED_HEADER_MARKERS",
    "_GENERATED_SUFFIXES",
    "_LOCKFILE_NAMES",
    "_MINIFIED_SUFFIXES",
    "_RE_DIFF_HEADER_PATH",
    "_VENDOR_DIR_SEGMENTS",
    "_classify_diff_path",
    "_clean_github_diff_stream",
    "_extract_diff_target_path",
    "_fmt_byte_cap",
    "_is_whitespace_only_diff",
    "diff_file_priority_tier",
    "extract_chromium_like_record",
    "extract_github_record",
    "format_meta_lines",
    "render_fenced_code",
    "unescape_markdown_identifiers",
]
