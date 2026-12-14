# miles/data/crawl_delivered_books.py
"""Books P0 cleaning, EPUB LaTeX restoration (Red Line 1), chunking, and ISBN deduplication.

Layout-preserving rules (audited against real delivered books):

* PDF indentation is normalized by block-level dedent (common left margin per blank-line block),
  never by zeroing deep indents, so code keeps its relative indentation; inline space runs are
  collapsed only in prose blocks, never in code-like or column-aligned table blocks.
* Line-break hyphens are resolved with a per-book vocabulary: compounds (``well-known``,
  ``man-in-the-middle``) keep the hyphen, word-stem breaks (``algo-rithm``) are joined.
* Chunking splits on atomic blocks (fenced code / display math never break on inner blank lines)
  and strips front/back boilerplate paragraphs instead of discarding whole mixed chunks.
"""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, NamedTuple

from miles.data.crawl_delivered_cleaners import (
    DEFAULT_BOOK_CHUNK_MAX_CHARS,
    DEFAULT_BOOK_CHUNK_MIN_CHARS,
    DEFAULT_BOOK_CHUNK_TARGET_CHARS,
    BatchReaderProtocol,
    CleaningPolicy,
    CleaningStats,
    format_meta_lines,
)

_RE_FENCED_BLOCK = re.compile(r"(^```[^\n]*\n[\s\S]*?^```[ \t]*$)", re.MULTILINE)
_RE_LATEX_HINT = re.compile(r"\\[A-Za-z]+|\^\{|_\{")
# Bare figure ids / file names (``Figure 1.2``, ``ufig1_1``, ``pg178_1``) carry no meaning as captions.
_RE_FIGURE_ID = re.compile(r"(?:fig(?:ure)?|image|img|graphic)\.?\s*[\w.\-]{0,12}|[\w\-./]+", re.I)
_RE_EPUB_ANCHOR = re.compile(r"\[([^\[\]\n]{1,120})\]\(#[^)\s]+\)")
_RE_ZERO_WIDTH = re.compile(r"[​‌‍﻿]")
_RE_FORMFEED = re.compile(r"[ \t]*\n?[ \t]*\x0c(?:[ \t\n]*\x0c)*[ \t]*\n?")
_RE_CTRL_BETWEEN_WORD = re.compile(r"(?<=\w)[\x00-\x08\x0b\x0e-\x1f\x7f]+(?=\w)")
_RE_CTRL_ANY = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]+")
_RE_PROSE_MULTI_SPACE = re.compile(r"(?<=\S) {2,}(?=\S)")
_RE_TABLE_GAP = re.compile(r"\S {3,}\S")
# Code evidence needs syntax, not just a keyword, so wrapped prose ("for the ...", "if we ...") is not code.
_RE_CODE_LINE = re.compile(
    r"^\s*(?:def|class)\s+\w+\s*[(:]|^\s*(?:import|from\s+[\w.]+\s+import)\s+[\w.]+|"
    r"^\s*(?:for|if|elif|while|with|except)\b[^\n]*:\s*$|^\s*(?:else|try|finally)\s*:|"
    r"^\s*return\b(?:\s+[^\s]+)?\s*;?\s*$|^\s*#\s*(?:include|define)\b|"
    r"[{};]\s*$|:=|\b0x[0-9A-Fa-f]+|^\s*[A-Za-z_][\w.\[\]]*\s*(?:[-+*/%|&^]|<<|>>)?=\s*[^\s=]"
)
_RE_TRAILING_SPACE = re.compile(r"(?m)[ \t]+$")
_RE_HYPHEN_BREAK = re.compile(r"(?<![A-Za-z])([A-Za-z]{2,})-\n[ \t]*([a-z]{2,})")
_RE_HYPHEN_FRAGMENT = re.compile(r"[A-Za-z][A-Za-z-]*-\n[ \t]*[a-z]+")
_RE_VOCAB_TOKEN = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")
_RE_MULTI_BLANK = re.compile(r"\n{3,}")
_RE_PUBLISHER_WATERMARK = re.compile(
    r"(?im)^[ \t]*(?:"
    r"(?:https?://doi\.org/\S+\s+)?Published online by Cambridge University Press[^\n]*|"
    r"Cambridge Books Online\s*©\s*Cambridge University Press[^\n]*|"
    r"Downloaded from https?://(?:www\.)?(?:cambridge\.org|link\.springer\.com|"
    r"onlinelibrary\.wiley\.com|academic\.oup\.com|sciencedirect\.com)[^\n]*|"
    r"©\s*(?:Cambridge University Press|Springer|Elsevier|Wiley|Oxford University Press)[^\n]{0,120}"
    r")[ \t]*$"
)
_RE_BOOK_HEADING = re.compile(r"^(?:#{1,4}\s+\S|(?:CHAPTER|Chapter|PART|Part)\s+(?:[IVXLCDM]+|\d+)\b)")
_RE_FENCE_OPEN = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_RE_FENCE_CLOSE = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*$")
# TOC lines need dot leaders or a numbered chapter/section structure; bare trailing numbers
# (matrix rows, tables, equation numbers) are deliberately NOT TOC evidence.
_RE_TOC_LINE = re.compile(
    r"(?:\.\s?){2,}\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$|"
    r"^(?:(?:chapter|section|part|appendix)\s+[\dIVXLC]{1,6}\b[.:]?|\d{1,2}(?:\.\d{1,2})*\.?)\s+"
    r"[A-Za-z][^\n]{0,120}?\s{2,}\d{1,4}\s*$|"
    r"^\d{1,2}\.\d{1,2}(?:\.\d{1,2})*\s+[A-Za-z][^\n]{0,120}?[A-Za-z)]\s+\d{1,4}\s*$",
    re.I,
)
_RE_INDEX_LINE = re.compile(
    r"^[^,\n]{2,80},\s*(?:\d{1,4}|[ivxlc]+)(?:\s*[-–—]\s*\d{1,4})?(?:,\s*\d{1,4})*\s*$",
    re.I,
)
_RE_FRONT_HEADING = re.compile(
    r"^(?:#{1,4}\s*)?(?:table of contents|(?:brief )?contents|copyright(?: page)?)\s*$", re.I
)
_RE_BACK_HEADING = re.compile(r"^(?:#{1,4}\s*)?(?:subject |author )?index\s*$", re.I)
_RE_FORMAL_BODY = re.compile(
    r"\$\$|\\begin\{|\b(?:Theorem|Lemma|Definition|Proof|Corollary|Proposition)\b|\bExample\s+\d"
)
_RE_SAFE_ISBN = re.compile(r"[0-9]{9,13}[0-9Xx]?")
_RE_FINAL_TITLE = re.compile(r"\bfinal\b", re.I)
_RE_WORD_TOKEN = re.compile(r"[a-z0-9]+")

_SENTENCE_END_CHARS = frozenset(".!?:;\"')")
_PROTECTED_PROSE_CHARS = 1_500
_FIGURE_ALT_MIN_CHARS = 40

_COPYRIGHT_MARKERS = (
    "all rights reserved",
    "library of congress",
    "cataloging-in-publication",
    "cataloguing-in-publication",
    "no part of this publication may be reproduced",
    "british library cataloguing",
    "printed in the united states",
    "printed in the united kingdom",
    "isbn",
    "editorial board",
    "issn",
    "permission in writing from the publisher",
    "springer nature",
    "cambridge university press",
)

# Left halves that overwhelmingly form hyphenated compounds; a line-break hyphen after one of these
# keeps the hyphen unless the book itself attests the closed (joined) spelling.
_COMPOUND_PREFIXES = frozenset(
    "well self real non multi two three one four high low open closed cross zero read write side user "
    "kernel end so long short time third first second built run compile object command client server "
    "point bit byte word half full single double dual left right top bottom front back in out off on up "
    "down co re pre post anti auto inter intra sub super over under meta semi quasi pseudo cyber crypto".split()
)


def normalize_book_title(title: str) -> tuple[str, str]:
    """Return ``(full_normalized_title, main_title_before_subtitle)``."""
    raw = title.strip().lower()
    main_raw = re.split(r"[:\-–—]", raw, maxsplit=1)[0]
    full_norm = " ".join(_RE_WORD_TOKEN.findall(raw))
    main_norm = " ".join(_RE_WORD_TOKEN.findall(main_raw))
    return full_norm, main_norm


def book_content_shingles(text: str, *, sample_chars: int = 30_000, max_shingles: int = 4_000) -> frozenset[int]:
    """Build deterministic 5-gram (or 3-gram for short texts) content hashes from the middle of a book."""
    if len(text) > sample_chars:
        start = (len(text) - sample_chars) // 2
        window = text[start : start + sample_chars]
    else:
        window = text
    words = _RE_WORD_TOKEN.findall(window.lower())
    n = 5 if len(words) >= 10 else 3
    if len(words) < n:
        return frozenset()
    shingles: set[int] = set()
    limit = min(len(words) - n + 1, max_shingles)
    for i in range(limit):
        gram = " ".join(words[i : i + n]).encode("utf-8")
        digest = hashlib.blake2b(gram, digest_size=8).digest()
        shingles.add(int.from_bytes(digest, "little"))
    return frozenset(shingles)


def _jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 0.0 if inter == 0 else inter / len(a | b)


class BookDedupIndex:
    """Detects duplicate books published under different ISBNs via normalized title + shingles.

    First registration wins, so callers should feed books in :func:`book_record_priority_key` order.
    """

    def __init__(self) -> None:
        self._by_full_title: dict[str, list[tuple[str, frozenset[int]]]] = {}
        self._by_main_title: dict[str, list[tuple[str, frozenset[int]]]] = {}

    def check_and_register(self, record_id: str, title: str, cleaned_body: str) -> str | None:
        """Return the prior ``record_id`` if this book duplicates an already-seen book, else None."""
        full_norm, main_norm = normalize_book_title(title)
        shingles = book_content_shingles(cleaned_body)

        if len(full_norm) >= 8:
            for prev_id, prev_shingles in self._by_full_title.get(full_norm, ()):
                if _jaccard(shingles, prev_shingles) >= 0.08 or (
                    shingles and prev_shingles and len(shingles & prev_shingles) >= 30
                ):
                    return prev_id

        if len(main_norm) >= 12:
            for prev_id, prev_shingles in self._by_main_title.get(main_norm, ()):
                if _jaccard(shingles, prev_shingles) >= 0.15:
                    return prev_id

        if len(full_norm) >= 8:
            self._by_full_title.setdefault(full_norm, []).append((record_id, shingles))
        if len(main_norm) >= 12:
            self._by_main_title.setdefault(main_norm, []).append((record_id, shingles))
        return None


def book_record_priority_key(obj: dict[str, Any]) -> tuple[int, int, int, str]:
    """Sort key (ascending = preferred) so the best edition of a duplicated book is registered first.

    Order: EPUB before other formats before PDF; ``Final`` titles before plain titles before
    ``in development`` drafts; longer ``quality.char_count`` first; ``isbn13`` ascending as tiebreak.
    """
    fmt = str(obj.get("format") or "").strip().lower()
    if not fmt:
        raw_path = str(obj.get("raw_path") or "").lower()
        fmt = raw_path.rsplit(".", 1)[-1] if "." in raw_path else ""
    format_rank = 0 if fmt == "epub" else 2 if fmt == "pdf" else 1

    title = str(obj.get("title") or "").lower()
    title_rank = 2 if "in development" in title else 0 if _RE_FINAL_TITLE.search(title) else 1

    char_count = 0
    quality = obj.get("quality")
    if isinstance(quality, dict):
        try:
            char_count = int(quality.get("char_count") or 0)
        except (TypeError, ValueError):
            char_count = 0
    return format_rank, title_rank, -char_count, str(obj.get("isbn13") or "")


class _HTMLTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-text extractor used for EPUB fallback."""

    _SKIP_TAGS = frozenset({"script", "style", "head"})
    _BLOCK_TAGS = frozenset({"p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        lines = [line.strip() for line in "".join(self._parts).splitlines()]
        return "\n".join(line for line in lines if line)


def _extract_epub_bytes_to_text(epub_bytes: bytes) -> str:
    chunks: list[str] = []
    with zipfile.ZipFile(io.BytesIO(epub_bytes), "r") as zf:
        html_names = sorted(
            n
            for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm")) and not n.startswith("__MACOSX")
        )
        for name in html_names:
            parser = _HTMLTextExtractor()
            parser.feed(zf.read(name).decode("utf-8", errors="replace"))
            txt = parser.get_text()
            if txt:
                chunks.append(txt)
    return "\n\n".join(chunks)


def _extract_pdf_bytes_to_text(pdf_bytes: bytes) -> str | None:
    try:
        from pypdf import PdfReader  # deferred: optional dependency
    except ImportError:
        PdfReader = None
    if PdfReader is not None:
        pdf = PdfReader(io.BytesIO(pdf_bytes))
        pages = [(page.extract_text() or "").strip() for page in pdf.pages]
        return "\n\n".join(p for p in pages if p)
    try:
        import fitz  # deferred: optional dependency
    except ImportError:
        return None
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        pages = [page.get_text("text").strip() for page in doc]
        return "\n\n".join(p for p in pages if p)
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# EPUB image tags: nested-bracket scanner, formula restoration, accessible figure alt-text
# ---------------------------------------------------------------------------


def _scan_markdown_image(text: str, start: int) -> tuple[int, str] | None:
    """Parse ``![alt](target)`` at ``start`` allowing nested/escaped brackets in alt; return ``(end, alt)``."""
    n = len(text)
    i, depth = start + 2, 1
    limit = min(n, start + 8_000)
    while i < limit:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0 or i >= limit or i + 1 >= n or text[i + 1] != "(":
        return None
    j, pdepth = i + 2, 1
    while j < min(n, i + 2_002):
        ch = text[j]
        if ch == "\n":
            return None
        if ch == "(":
            pdepth += 1
        elif ch == ")":
            pdepth -= 1
            if pdepth == 0:
                return j + 1, text[start + 2 : i]
        j += 1
    return None


def _render_image_alt(alt: str) -> tuple[str, str]:
    """Return ``(replacement, kind)`` with kind in ``{"formula", "figure", "drop"}``."""
    a = alt.strip()
    if (len(a) >= 2 and a.startswith("$") and a.endswith("$")) or a.startswith(("\\[", "\\(")):
        return a, "formula"
    if _RE_LATEX_HINT.search(a):
        return a, "formula"
    desc = " ".join(a.split())
    words = re.findall(r"[A-Za-z]{2,}", desc)
    if len(desc) >= _FIGURE_ALT_MIN_CHARS and len(words) >= 5 and not _RE_FIGURE_ID.fullmatch(desc):
        return f"[Figure: {desc}]", "figure"
    return "", "drop"


def _rewrite_epub_images(segment: str, stats: CleaningStats) -> str:
    """Red Line 1: restore LaTeX from image alt-text, keep meaningful alt as a caption, drop dead image links."""
    out: list[str] = []
    pos = 0
    counts: Counter[str] = Counter()
    while True:
        k = segment.find("![", pos)
        if k < 0:
            break
        parsed = _scan_markdown_image(segment, k)
        if parsed is None:
            out.append(segment[pos : k + 2])
            pos = k + 2
            continue
        end, alt = parsed
        out.append(segment[pos:k])
        replacement, kind = _render_image_alt(alt)
        if kind == "formula":
            if k > 0 and segment[k - 1].isalnum():
                replacement = " " + replacement
            if end < len(segment) and segment[end].isalnum():
                replacement += " "
        counts[kind] += 1
        out.append(replacement)
        pos = end
    out.append(segment[pos:])
    stats.bump("books_epub_latex_restored", counts["formula"])
    stats.bump("books_epub_figure_alt_kept", counts["figure"])
    stats.bump("books_epub_image_tags_stripped", counts["drop"])
    return "".join(out)


def _replace_formfeeds(segment: str, stats: CleaningStats) -> str:
    """Page breaks inside a running sentence become a single newline instead of a fake paragraph break."""
    joined = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal joined
        text = m.string
        prev_window = text[max(0, m.start() - 200) : m.start()]
        next_window = text[m.end() : m.end() + 200]
        prev = prev_window.rstrip()[-1:]
        nxt = next_window.lstrip()[:1]
        blank_around = prev_window.endswith("\n") or next_window.startswith("\n")
        if prev and prev not in _SENTENCE_END_CHARS and nxt.islower() and not blank_around:
            joined += 1
            return "\n"
        return "\n\n"

    segment, n_ff = _RE_FORMFEED.subn(_repl, segment)
    stats.bump("books_formfeed_removed", n_ff)
    stats.bump("books_formfeed_sentence_joined", joined)
    return segment


# ---------------------------------------------------------------------------
# PDF layout: block-level dedent, prose-only space collapsing
# ---------------------------------------------------------------------------


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _layout_kind(lines: list[str], *, prev_kind: str) -> str:
    n = len(lines)
    code = sum(1 for ln in lines if _RE_CODE_LINE.search(ln))
    if (code >= 3 and code * 10 >= n * 3) or (code >= 2 and code * 10 >= n * 6):
        return "code"
    if code >= 1 and n <= 2 and prev_kind == "code":
        return "code"
    gaps = sum(1 for ln in lines if _RE_TABLE_GAP.search(ln.strip()))
    if gaps >= 2 and gaps * 4 >= n:
        return "table"
    return "prose"


def _layout_blocks(lines: list[str]) -> list[tuple[int, int]]:
    blocks: list[tuple[int, int]] = []
    start = None
    for i, line in enumerate(lines):
        if line.strip():
            if start is None:
                start = i
        elif start is not None:
            blocks.append((start, i))
            start = None
    if start is not None:
        blocks.append((start, len(lines)))
    return blocks


def _normalize_layout(segment: str, stats: CleaningStats) -> str:
    """Dedent each blank-line block by its common left margin; collapse inline runs only in prose blocks."""
    lines = segment.split("\n")
    blocks = _layout_blocks(lines)
    kinds: list[str] = []
    for s, e in blocks:
        kinds.append(_layout_kind(lines[s:e], prev_kind=kinds[-1] if kinds else "prose"))
    margins = [min(_indent_of(ln) for ln in lines[s:e] if ln.strip()) for s, e in blocks]

    # Consecutive code blocks (split by blank lines) share one margin so nested bodies keep their depth.
    bases = list(margins)
    i = 0
    while i < len(blocks):
        j = i
        while kinds[i] == "code" and j + 1 < len(blocks) and kinds[j + 1] == "code":
            j += 1
        run_base = min(margins[i : j + 1])
        for k in range(i, j + 1):
            bases[k] = run_base
        i = j + 1

    n_dedent = n_collapsed = n_preserved = 0
    for (s, e), kind, base in zip(blocks, kinds, bases, strict=True):
        if kind != "prose":
            n_preserved += 1
        multi_line = e - s > 1
        for li in range(s, e):
            line = lines[li]
            if not line.strip():
                lines[li] = ""
                continue
            if base >= 4:
                line = line[base:]
                n_dedent += 1
            if kind == "prose":
                if multi_line and _indent_of(line) >= 12:
                    line = line.lstrip(" ")
                line, n = _RE_PROSE_MULTI_SPACE.subn(" ", line)
                n_collapsed += n
            lines[li] = line
    stats.bump("books_pdf_lines_dedented", n_dedent)
    stats.bump("books_excess_spaces_collapsed", n_collapsed)
    stats.bump("books_layout_blocks_preserved", n_preserved)
    return "\n".join(lines)


def _clean_non_code_book_segment(segment: str, stats: CleaningStats, *, normalize_layout: bool = True) -> str:
    segment = _rewrite_epub_images(segment, stats)
    segment, n_anc = _RE_EPUB_ANCHOR.subn(r"\1", segment)
    stats.bump("books_epub_anchors_simplified", n_anc)
    segment = _RE_ZERO_WIDTH.sub("", segment)

    segment = _replace_formfeeds(segment, stats)
    segment, n_c1 = _RE_CTRL_BETWEEN_WORD.subn(" ", segment)
    segment, n_c2 = _RE_CTRL_ANY.subn("", segment)
    stats.bump("books_control_chars_removed", n_c1 + n_c2)

    segment, n_wm = _RE_PUBLISHER_WATERMARK.subn("", segment)
    stats.bump("books_publisher_watermarks_removed", n_wm)

    if normalize_layout:
        segment = _normalize_layout(segment, stats)
    segment = _RE_TRAILING_SPACE.sub("", segment)
    return _RE_MULTI_BLANK.sub("\n\n", segment)


# ---------------------------------------------------------------------------
# Line-break hyphens resolved against a per-book vocabulary
# ---------------------------------------------------------------------------


def _book_vocabulary(segments: list[str]) -> tuple[Counter[str], Counter[str]]:
    """Return ``(plain_words, hyphen_words)`` frequencies, excluding words broken across lines."""
    plain: Counter[str] = Counter()
    hyphen: Counter[str] = Counter()
    for seg in segments:
        for tok in _RE_VOCAB_TOKEN.findall(_RE_HYPHEN_FRAGMENT.sub(" ", seg)):
            (hyphen if "-" in tok else plain)[tok.lower()] += 1
    return plain, hyphen


def _keep_compound_hyphen(left: str, right: str, plain: Counter[str], hyphen: Counter[str]) -> bool:
    lo, ro = left.lower(), right.lower()
    joined_n = plain[lo + ro]
    hyphen_n = hyphen[f"{lo}-{ro}"]
    if hyphen_n and hyphen_n >= joined_n:
        return True
    if joined_n:
        return False
    if lo in _COMPOUND_PREFIXES:
        return True
    # Two independent frequent words whose closed form never occurs: conservatively a compound.
    return plain[lo] >= 2 and plain[ro] >= 2


def _fix_hyphen_breaks(segment: str, plain: Counter[str], hyphen: Counter[str], stats: CleaningStats) -> str:
    counts: Counter[str] = Counter()

    def _repl(m: re.Match[str]) -> str:
        left, right = m.group(1), m.group(2)
        text = m.string
        chained = (m.start() > 0 and text[m.start() - 1] == "-") or text[m.end() : m.end() + 1] == "-"
        if chained or _keep_compound_hyphen(left, right, plain, hyphen):
            counts["kept"] += 1
            return f"{left}-{right}"
        counts["joined"] += 1
        return left + right

    segment = _RE_HYPHEN_BREAK.sub(_repl, segment)
    stats.bump("books_hyphen_breaks_fixed", counts["joined"])
    stats.bump("books_hyphen_compounds_kept", counts["kept"])
    return segment


def clean_book_text(text: str, stats: CleaningStats, *, normalize_layout: bool = True) -> str:
    """Clean EPUB/PDF book markdown while preserving LaTeX formulas and code indentation.

    ``normalize_layout=False`` skips PDF block dedent / space collapsing (for already-structured
    sources such as MinerU overrides).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = _RE_FENCED_BLOCK.split(text)
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            part, n_ctrl = _RE_CTRL_ANY.subn("", part.replace("\x0c", "\n"))
            stats.bump("books_control_chars_removed", n_ctrl)
            parts[idx] = part
        else:
            parts[idx] = _clean_non_code_book_segment(part, stats, normalize_layout=normalize_layout)
    plain, hyphen = _book_vocabulary(parts[0::2])
    for idx in range(0, len(parts), 2):
        parts[idx] = _fix_hyphen_breaks(parts[idx], plain, hyphen, stats)
    return _RE_MULTI_BLANK.sub("\n\n", "".join(parts)).strip()


# ---------------------------------------------------------------------------
# Atomic block splitting (fenced code / display math never split on inner blank lines)
# ---------------------------------------------------------------------------


class _Region(NamedTuple):
    start: int
    end: int  # inclusive line index of the closing fence / ``$$``
    open_line: str
    close_line: str


def _protected_regions(lines: list[str]) -> list[_Region]:
    """Find closed fenced-code and multi-line ``$$`` regions; unmatched openers are plain text."""
    regions: list[_Region] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        m = _RE_FENCE_OPEN.match(line)
        if m:
            marker = m.group(1)
            for j in range(i + 1, min(n, i + 20_000)):
                c = _RE_FENCE_CLOSE.match(lines[j])
                if c and c.group(1)[0] == marker[0] and len(c.group(1)) >= len(marker):
                    regions.append(_Region(i, j, line.rstrip(), lines[j].strip()))
                    i = j
                    break
        elif line.count("$$") % 2 == 1:
            for j in range(i + 1, min(n, i + 400)):
                if lines[j].count("$$") % 2 == 1:
                    regions.append(_Region(i, j, "$$", "$$"))
                    i = j
                    break
        i += 1
    return regions


def _region_index(lines: list[str]) -> list[_Region | None]:
    by_line: list[_Region | None] = [None] * len(lines)
    for reg in _protected_regions(lines):
        for k in range(reg.start, reg.end + 1):
            by_line[k] = reg
    return by_line


def _split_oversized_paragraph(para: str, max_chars: int) -> list[str]:
    """Line-split an oversized block; a cut inside a fence/math region closes it and reopens it next piece."""
    if len(para) <= max_chars:
        return [para]
    piece_chars = max(1, max_chars // 2)
    raw_lines = para.split("\n")
    by_line_raw = _region_index(raw_lines)
    lines: list[str] = []
    by_line: list[_Region | None] = []
    needs_close: list[bool] = []  # cutting after this line must emit the region's closing marker
    for raw_idx, (line, reg) in enumerate(zip(raw_lines, by_line_raw, strict=True)):
        for pos in range(0, max(len(line), 1), piece_chars):
            lines.append(line[pos : pos + piece_chars])
            by_line.append(reg)
            needs_close.append(reg is not None and raw_idx < reg.end)

    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for i, line in enumerate(lines):
        reg = by_line[i]
        reserve = len(reg.close_line) + 1 if reg is not None and needs_close[i] else 0
        add = len(line) + (1 if cur else 0)
        if cur and cur_len + add + reserve > max_chars:
            continuing = reg is not None and by_line[i - 1] is reg
            if continuing:
                cur.append(reg.close_line)
            out.append("\n".join(cur))
            cur, cur_len = ([reg.open_line], len(reg.open_line)) if continuing else ([], 0)
            add = len(line) + (1 if cur else 0)
        cur.append(line)
        cur_len += add
    if cur:
        out.append("\n".join(cur))
    return out


def _split_atomic_blocks(body: str, max_chars: int) -> list[str]:
    """Split on blank lines outside protected regions, then size-split blocks above ``max_chars``."""
    lines = body.split("\n")
    by_line = _region_index(lines)
    blocks: list[str] = []
    cur: list[str] = []
    for line, reg in zip(lines, by_line, strict=True):
        if reg is None and not line.strip():
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            continue
        cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    out: list[str] = []
    for block in blocks:
        block = block.strip("\n").rstrip()
        if block.strip():
            out.extend(_split_oversized_paragraph(block, max_chars))
    return out


# ---------------------------------------------------------------------------
# Boilerplate: paragraph-level front/back stripping with hard body exemptions
# ---------------------------------------------------------------------------


def _nonblank_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def _has_protected_body(lines: list[str]) -> bool:
    """Formulas, theorem-style environments, or >=1.5K chars of real prose must never be dropped wholesale."""
    prose_chars = 0
    for ln in lines:
        if _RE_TOC_LINE.search(ln) or _RE_INDEX_LINE.match(ln):
            continue
        if _RE_FORMAL_BODY.search(ln):
            return True
        if len(ln) >= 60 and len(ln.split()) >= 8 and (". " in ln or ln.endswith((".", "?", "!", ":"))):
            prose_chars += len(ln)
    return prose_chars >= _PROTECTED_PROSE_CHARS


def _is_copyright_text(text: str, lines: list[str]) -> bool:
    lower = text.lower()
    if sum(1 for m in _COPYRIGHT_MARKERS if m in lower) < 2 or "$$" in text or "\\begin{" in text:
        return False
    return sum(1 for ln in lines if len(ln) >= 90 and ln.endswith(".")) <= 6


def _toc_ratio(lines: list[str]) -> float:
    return sum(1 for ln in lines if _RE_TOC_LINE.search(ln)) / len(lines)


def _index_ratio(lines: list[str]) -> float:
    return sum(1 for ln in lines if _RE_INDEX_LINE.match(ln)) / len(lines)


def _is_front_boilerplate_paragraph(para: str) -> bool:
    lines = _nonblank_lines(para)
    if not lines:
        return True
    if len(lines) == 1 and _RE_FRONT_HEADING.match(lines[0]):
        return True
    if len(para) < 14_000 and _is_copyright_text(para, lines):
        return True
    if _has_protected_body(lines):
        return False
    has_toc_head = bool(_RE_FRONT_HEADING.match(lines[0]))
    return len(lines) >= 2 and (_toc_ratio(lines) >= 0.5 or (has_toc_head and _toc_ratio(lines) >= 0.25))


def _is_back_boilerplate_paragraph(para: str) -> bool:
    lines = _nonblank_lines(para)
    if not lines:
        return True
    if len(lines) == 1 and _RE_BACK_HEADING.match(lines[0]):
        return True
    if _has_protected_body(lines):
        return False
    return len(lines) >= 3 and _index_ratio(lines) >= 0.5


def _strip_boilerplate_paragraphs(paras: list[str], *, edge_chars: int, stats: CleaningStats | None) -> list[str]:
    """Drop pure TOC/copyright paragraphs near the front and pure index paragraphs near the back."""
    total = sum(len(p) + 2 for p in paras)
    early_limit = max(int(total * 0.15), edge_chars)
    late_start = min(int(total * 0.85), total - edge_chars)
    kept: list[str] = []
    runs = stripped = 0
    prev_dropped = False
    offset = 0
    for para in paras:
        start = offset
        offset += len(para) + 2
        drop = (start < early_limit and _is_front_boilerplate_paragraph(para)) or (
            start >= late_start and _is_back_boilerplate_paragraph(para)
        )
        if drop:
            stripped += 1
            runs += 0 if prev_dropped else 1
        else:
            kept.append(para)
        prev_dropped = drop
    if stats is not None:
        stats.bump("books_boilerplate_paragraphs_stripped", stripped)
        # Each contiguous stripped run counts as one skipped boilerplate unit.
        stats.bump("books_boilerplate_chunks_skipped", runs)
    return kept if kept else paras


def _is_book_boilerplate_chunk(chunk: str, *, is_early: bool, is_late: bool) -> bool:
    """Whole-chunk skip for leftover pure copyright/TOC (front only) or index (back only) chunks."""
    lines = _nonblank_lines(chunk)
    if not lines:
        return True
    if _has_protected_body(lines):
        return False
    if is_early and len(chunk) < 14_000 and _is_copyright_text(chunk, lines):
        return True
    if is_early and len(lines) >= 8:
        has_toc_head = "table of contents" in chunk[:400].lower() or bool(_RE_FRONT_HEADING.match(lines[0]))
        ratio = _toc_ratio(lines)
        if ratio >= 0.45 or (has_toc_head and ratio >= 0.25):
            return True
    return is_late and len(lines) >= 10 and _index_ratio(lines) >= 0.40


def _pack_paragraphs(paras: list[str], *, target_chars: int, max_chars: int) -> list[str]:
    raw_chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for para in paras:
        is_heading = bool(_RE_BOOK_HEADING.match(para))
        add_len = len(para) + (2 if buf else 0)
        should_break_heading = is_heading and buf and buf_len >= int(target_chars * 0.45)
        should_break_size = buf and (
            buf_len + add_len > max_chars or (buf_len >= target_chars and buf_len + add_len > target_chars)
        )
        if should_break_heading or should_break_size:
            raw_chunks.append("\n\n".join(buf))
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += add_len
    if buf:
        raw_chunks.append("\n\n".join(buf))
    return raw_chunks


def chunk_book_text(
    body: str,
    *,
    target_chars: int = DEFAULT_BOOK_CHUNK_TARGET_CHARS,
    max_chars: int = DEFAULT_BOOK_CHUNK_MAX_CHARS,
    min_chars: int = DEFAULT_BOOK_CHUNK_MIN_CHARS,
    stats: CleaningStats | None = None,
) -> list[str]:
    """Split a cleaned book into section/paragraph-aligned chunks and drop boilerplate shells."""
    paras = _split_atomic_blocks(body, max_chars)
    if not paras:
        return []
    paras = _strip_boilerplate_paragraphs(paras, edge_chars=2 * target_chars, stats=stats)
    raw_chunks = _pack_paragraphs(paras, target_chars=target_chars, max_chars=max_chars)

    total = len(raw_chunks)
    kept: list[str] = []
    for idx, chunk in enumerate(raw_chunks):
        is_early = idx < max(2, int(total * 0.15))
        is_late = total >= 4 and idx >= int(total * 0.85)
        if total > 1 and _is_book_boilerplate_chunk(chunk, is_early=is_early, is_late=is_late):
            if stats is not None:
                stats.bump("books_boilerplate_chunks_skipped")
            continue
        if kept and len(chunk) < min_chars and len(kept[-1]) + 2 + len(chunk) <= max_chars:
            kept[-1] = kept[-1] + "\n\n" + chunk
        else:
            kept.append(chunk)

    return kept if kept else raw_chunks[:1]


# ---------------------------------------------------------------------------
# Record extraction
# ---------------------------------------------------------------------------


def _read_book_override(obj: dict[str, Any], book_override_dir: Path | None) -> str | None:
    """Return the non-empty ``<book_override_dir>/<isbn13>.md`` text (e.g. MinerU output), if any."""
    if book_override_dir is None:
        return None
    isbn = re.sub(r"[\s\-]", "", str(obj.get("isbn13") or ""))
    if not _RE_SAFE_ISBN.fullmatch(isbn):
        return None
    path = Path(book_override_dir) / f"{isbn}.md"
    if not path.is_file() or path.stat().st_size == 0:
        return None
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    return text or None


def _load_book_body(
    obj: dict[str, Any], reader: BatchReaderProtocol, book_override_dir: Path | None
) -> tuple[str | None, str, tuple[str, str] | None]:
    """Return ``(body, body_origin, error)`` where ``error`` is ``(reason, detail)`` on failure."""
    override = _read_book_override(obj, book_override_dir)
    if override:
        return override, "mineru_override", None

    md_path = obj.get("markdown_path")
    if isinstance(md_path, str) and md_path.strip() and reader.exists(md_path):
        data, _ = reader.read_bytes(md_path)
        body = data.decode("utf-8", errors="replace").strip()
        if body:
            return body, "markdown", None

    raw_path = obj.get("raw_path")
    if isinstance(raw_path, str) and raw_path.strip() and reader.exists(raw_path):
        lower = raw_path.lower()
        raw_bytes, _ = reader.read_bytes(raw_path)
        if lower.endswith(".epub"):
            try:
                return _extract_epub_bytes_to_text(raw_bytes).strip(), "epub_fallback", None
            except (zipfile.BadZipFile, OSError) as e:
                return None, "epub_fallback", ("epub_extract_error", str(e))
        if lower.endswith(".pdf"):
            try:
                extracted = _extract_pdf_bytes_to_text(raw_bytes)
            except Exception as e:  # pragma: no cover
                return None, "pdf_fallback", ("pdf_extract_error", str(e))
            if extracted is None:
                detail = f"markdown missing and no PDF extractor for {raw_path}"
                return None, "pdf_fallback", ("missing_pdf_extractor", detail)
            return extracted.strip(), "pdf_fallback", None
    return None, "markdown", None


_RE_MINERU_TEX_SPACING_LOOP = re.compile(r"((?:\s*\\(?:quad|qquad|hline)))\1{5,}")
_RE_MINERU_VLM_TOKEN_LOOP = re.compile(r"((?![^<\n]*</?t[drh]\b)[^\n]{2,40}?)\1{11,}")
_RE_ASCII_ALPHA = re.compile(r"[A-Za-z]")


def _strip_mineru_vlm_loops(text: str, stats: CleaningStats) -> str:
    """Remove runaway VLM repetition loops from MinerU OCR Markdown while preserving tables/math."""
    tex_hits = 0

    def _collapse_tex(match: re.Match[str]) -> str:
        nonlocal tex_hits
        tex_hits += 1
        return match.group(1) * 2

    text = _RE_MINERU_TEX_SPACING_LOOP.sub(_collapse_tex, text)
    if tex_hits:
        stats.bump("books_mineru_tex_loops_collapsed", tex_hits)

    tok_hits = 0
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        spans: list[tuple[int, int]] = []
        for m in _RE_MINERU_VLM_TOKEN_LOOP.finditer(line):
            unit = m.group(1)
            if not _RE_ASCII_ALPHA.search(unit):
                continue
            unit_lower = unit.lower()
            if "<td" in unit_lower or "</td>" in unit_lower or "<tr" in unit_lower or "</tr>" in unit_lower:
                continue
            spans.append((m.start(), m.end()))
        if not spans:
            out_lines.append(line)
            continue
        tok_hits += len(spans)
        loop_len = sum(end - start for start, end in spans)
        if loop_len >= 0.45 * max(len(line.strip()), 1):
            continue
        pieces: list[str] = []
        pos = 0
        for start, end in spans:
            pieces.append(line[pos:start])
            pos = end
        pieces.append(line[pos:])
        out_lines.append("".join(pieces))
    if tok_hits:
        stats.bump("books_mineru_vlm_loops_stripped", tok_hits)
    return "".join(out_lines)


def extract_book_records(
    obj: dict[str, Any],
    reader: BatchReaderProtocol,
    policy: CleaningPolicy,
    stats: CleaningStats,
    book_dedup: BookDedupIndex | None = None,
    book_override_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Convert one delivered book into one or more CPT JSONL records.

    When ``book_override_dir`` holds a non-empty ``<isbn13>.md`` it replaces the delivered text
    (``body_origin="mineru_override"``) and skips aggressive PDF layout normalization.
    """
    body, body_origin, error = _load_book_body(obj, reader, book_override_dir)
    if error is not None:
        return [], error[0], error[1]
    if not body:
        return [], "missing_book_text", f"markdown_path={obj.get('markdown_path')!r} raw_path={obj.get('raw_path')!r}"

    stats.chars_before += len(body)
    title = str(obj.get("title") or obj.get("isbn13") or "Untitled Book").strip()
    record_id = str(obj.get("key") or obj.get("isbn13") or title)

    if policy.enable_cleaning:
        if body_origin == "mineru_override":
            body = _strip_mineru_vlm_loops(body, stats)
        body = clean_book_text(body, stats, normalize_layout=body_origin != "mineru_override")
        if not body:
            return [], "empty_after_cleaning", record_id
        if book_dedup is not None:
            dup_of = book_dedup.check_and_register(record_id, title, body)
            if dup_of is not None:
                stats.bump("books_duplicate_isbn_dropped")
                return [], "duplicate_book_isbn", f"duplicate of {dup_of}"

    meta_lines = format_meta_lines(
        [
            ("ISBN-13", obj.get("isbn13")),
            ("Authors", obj.get("authors")),
            ("Publisher", obj.get("publisher")),
            ("Published Year", obj.get("published_year")),
            ("Language", obj.get("language")),
            ("Subject Group", obj.get("subject_group")),
            ("Subjects", obj.get("subjects")),
        ],
        stats=stats,
    )
    subject = str(obj.get("subject_group") or "").strip()

    if policy.enable_cleaning and policy.chunk_books and len(body) > policy.book_chunk_max_chars:
        chunks = chunk_book_text(
            body,
            target_chars=policy.book_chunk_target_chars,
            max_chars=policy.book_chunk_max_chars,
            min_chars=policy.book_chunk_min_chars,
            stats=stats,
        )
    else:
        chunks = [body]

    out_records: list[dict[str, Any]] = []
    n_chunks = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        if n_chunks == 1:
            header = f"# {title}\n\n" + ("\n".join(meta_lines) + "\n\n" if meta_lines else "")
            chunk_rec_id = record_id
        else:
            subj_tag = f" [{subject}]" if subject else ""
            header = f"# {title}{subj_tag} (Part {idx}/{n_chunks})\n\n"
            chunk_rec_id = f"{record_id}#chunk{idx:04d}"
        full_text = header + chunk
        stats.chars_after += len(full_text)
        out_records.append(
            {
                "text": full_text,
                "meta": {
                    "record_id": chunk_rec_id,
                    "book_record_id": record_id,
                    "schema_kind": "book",
                    "body_origin": body_origin,
                    "isbn13": obj.get("isbn13"),
                    "subject_group": obj.get("subject_group"),
                    "chunk_index": idx,
                    "chunk_total": n_chunks,
                },
            }
        )
    stats.bump("books_chunks_emitted", n_chunks)
    return out_records, None, None


__all__ = [
    "BookDedupIndex",
    "book_content_shingles",
    "book_record_priority_key",
    "chunk_book_text",
    "clean_book_text",
    "extract_book_records",
    "normalize_book_title",
]
