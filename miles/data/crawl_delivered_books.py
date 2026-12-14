# miles/data/crawl_delivered_books.py
"""Books P0 cleaning, EPUB LaTeX restoration (Red Line 1), chunking, and ISBN deduplication."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from html.parser import HTMLParser
from typing import Any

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
_RE_EPUB_LATEX_DISPLAY = re.compile(r"!\[(\$\$[\s\S]*?\$\$)\]\([^)\n]+\)")
_RE_EPUB_LATEX_INLINE = re.compile(r"!\[(\$[^$\n]{1,2000}?\$)\]\([^)\n]+\)")
_RE_EPUB_LATEX_CMD = re.compile(r"!\[([^\]]*(?:\\[A-Za-z]+|\^\{|_\{)[^\]]*)\]\([^)\n]+\)")
_RE_EPUB_IMG_TAG = re.compile(
    r"!\[([^\]]*)\]\([^)\n]+\.(?:png|jpe?g|gif|svg|webp|bmp|tiff?)(?:[?#][^)\n]*)?\)",
    re.I,
)
_RE_EPUB_ANCHOR = re.compile(r"\[([^\[\]\n]{1,120})\]\(#[^)\s]+\)")
_RE_ZERO_WIDTH = re.compile(r"[​‌‍﻿]")
_RE_CTRL_BETWEEN_WORD = re.compile(r"(?<=\w)[\x00-\x08\x0b\x0e-\x1f\x7f]+(?=\w)")
_RE_CTRL_ANY = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]+")
_RE_INLINE_MULTI_SPACE = re.compile(r"(?<=\S) {3,}(?=\S)")
_RE_DEEP_LEADING_SPACE = re.compile(r"(?m)^ {6,}")
_RE_TRAILING_SPACE = re.compile(r"(?m)[ \t]+$")
_RE_HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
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
_RE_TOC_LINE = re.compile(r"(?:\.{3,}\s*\d{1,4}|[ \t]+\d{1,4}|^[ivxlcdm]+)\s*$", re.I)
_RE_INDEX_LINE = re.compile(
    r"^[^,\n]{2,80},\s*(?:\d{1,4}|[ivxlc]+)(?:\s*[-–—]\s*\d{1,4})?(?:,\s*\d{1,4})*\s*$",
    re.I,
)
_RE_WORD_TOKEN = re.compile(r"[a-z0-9]+")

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
    """Detects duplicate books published under different ISBNs via normalized title + shingles."""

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


def _clean_non_code_book_segment(segment: str, stats: CleaningStats) -> str:
    # Red Line 1: extract LaTeX formulas from EPUB image alt-text BEFORE touching dead image links.
    segment, n_disp = _RE_EPUB_LATEX_DISPLAY.subn(r"\1", segment)
    segment, n_inl = _RE_EPUB_LATEX_INLINE.subn(r"\1", segment)
    segment, n_cmd = _RE_EPUB_LATEX_CMD.subn(r"\1", segment)
    stats.bump("books_epub_latex_restored", n_disp + n_inl + n_cmd)

    segment, n_img = _RE_EPUB_IMG_TAG.subn("", segment)
    stats.bump("books_epub_image_tags_stripped", n_img)

    segment, n_anc = _RE_EPUB_ANCHOR.subn(r"\1", segment)
    stats.bump("books_epub_anchors_simplified", n_anc)
    segment = _RE_ZERO_WIDTH.sub("", segment)

    n_ff = segment.count("\x0c")
    if n_ff:
        segment = segment.replace("\x0c", "\n\n")
        stats.bump("books_formfeed_removed", n_ff)
    segment, n_c1 = _RE_CTRL_BETWEEN_WORD.subn(" ", segment)
    segment, n_c2 = _RE_CTRL_ANY.subn("", segment)
    stats.bump("books_control_chars_removed", n_c1 + n_c2)

    segment, n_wm = _RE_PUBLISHER_WATERMARK.subn("", segment)
    stats.bump("books_publisher_watermarks_removed", n_wm)

    segment, n_sp1 = _RE_INLINE_MULTI_SPACE.subn(" ", segment)
    segment, n_sp2 = _RE_DEEP_LEADING_SPACE.subn("", segment)
    segment = _RE_TRAILING_SPACE.sub("", segment)
    stats.bump("books_excess_spaces_collapsed", n_sp1 + n_sp2)

    segment, n_hy = _RE_HYPHEN_BREAK.subn(r"\1\2", segment)
    stats.bump("books_hyphen_breaks_fixed", n_hy)

    return _RE_MULTI_BLANK.sub("\n\n", segment)


def clean_book_text(text: str, stats: CleaningStats) -> str:
    """Clean EPUB/PDF book markdown while preserving LaTeX formulas and fenced code indentation."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    parts = _RE_FENCED_BLOCK.split(text)
    cleaned_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            part, n_ctrl = _RE_CTRL_ANY.subn("", part.replace("\x0c", "\n"))
            stats.bump("books_control_chars_removed", n_ctrl)
            cleaned_parts.append(part)
        else:
            cleaned_parts.append(_clean_non_code_book_segment(part, stats))
    return _RE_MULTI_BLANK.sub("\n\n", "".join(cleaned_parts)).strip()


def _is_book_boilerplate_chunk(chunk: str, *, is_early: bool, is_late: bool) -> bool:
    """Detect pure copyright/ISBN frontmatter, pure TOC, or trailing page-number index chunks."""
    lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
    if not lines:
        return True
    lower = chunk.lower()

    if is_early and len(chunk) < 14_000:
        marker_hits = sum(1 for m in _COPYRIGHT_MARKERS if m in lower)
        if marker_hits >= 2 and "$$" not in chunk:
            prose_lines = sum(1 for ln in lines if len(ln) >= 90 and ln.endswith("."))
            if prose_lines <= 6:
                return True

    if len(lines) >= 8:
        toc_hits = sum(1 for ln in lines if _RE_TOC_LINE.search(ln))
        toc_ratio = toc_hits / len(lines)
        has_toc_head = "table of contents" in lower[:400] or "\ncontents\n" in f"\n{lower[:400]}\n"
        if toc_ratio >= 0.45 or (has_toc_head and toc_ratio >= 0.25):
            return True

    if is_late and len(lines) >= 10:
        idx_hits = sum(1 for ln in lines if _RE_INDEX_LINE.match(ln))
        if idx_hits / len(lines) >= 0.40:
            return True

    return False


def _split_oversized_paragraph(para: str, max_chars: int) -> list[str]:
    if len(para) <= max_chars:
        return [para]
    out: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0
    for line in para.splitlines():
        if len(line) > max_chars:
            if cur_lines:
                out.append("\n".join(cur_lines))
                cur_lines, cur_len = [], 0
            for pos in range(0, len(line), max_chars):
                out.append(line[pos : pos + max_chars])
            continue
        add_len = len(line) + (1 if cur_lines else 0)
        if cur_lines and cur_len + add_len > max_chars:
            out.append("\n".join(cur_lines))
            cur_lines = [line]
            cur_len = len(line)
        else:
            cur_lines.append(line)
            cur_len += add_len
    if cur_lines:
        out.append("\n".join(cur_lines))
    return out


def chunk_book_text(
    body: str,
    *,
    target_chars: int = DEFAULT_BOOK_CHUNK_TARGET_CHARS,
    max_chars: int = DEFAULT_BOOK_CHUNK_MAX_CHARS,
    min_chars: int = DEFAULT_BOOK_CHUNK_MIN_CHARS,
    stats: CleaningStats | None = None,
) -> list[str]:
    """Split a cleaned book into section/paragraph-aligned chunks and drop boilerplate shells."""
    raw_paras = [p.strip() for p in body.split("\n\n") if p.strip()]
    paras: list[str] = []
    for p in raw_paras:
        paras.extend(_split_oversized_paragraph(p, max_chars))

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

    if not raw_chunks:
        return []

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


def extract_book_records(
    obj: dict[str, Any],
    reader: BatchReaderProtocol,
    policy: CleaningPolicy,
    stats: CleaningStats,
    book_dedup: BookDedupIndex | None = None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Convert one delivered book into one or more CPT JSONL records."""
    body: str | None = None
    body_origin = "markdown"

    md_path = obj.get("markdown_path")
    if isinstance(md_path, str) and md_path.strip() and reader.exists(md_path):
        data, _ = reader.read_bytes(md_path)
        body = data.decode("utf-8", errors="replace").strip()

    if not body:
        raw_path = obj.get("raw_path")
        if isinstance(raw_path, str) and raw_path.strip() and reader.exists(raw_path):
            lower = raw_path.lower()
            raw_bytes, _ = reader.read_bytes(raw_path)
            if lower.endswith(".epub"):
                try:
                    body = _extract_epub_bytes_to_text(raw_bytes).strip()
                    body_origin = "epub_fallback"
                except (zipfile.BadZipFile, OSError) as e:
                    return [], "epub_extract_error", str(e)
            elif lower.endswith(".pdf"):
                try:
                    extracted = _extract_pdf_bytes_to_text(raw_bytes)
                except Exception as e:  # pragma: no cover
                    return [], "pdf_extract_error", str(e)
                if extracted is None:
                    return [], "missing_pdf_extractor", f"markdown missing and no PDF extractor for {raw_path}"
                body = extracted.strip()
                body_origin = "pdf_fallback"

    if not body:
        return [], "missing_book_text", f"markdown_path={md_path!r} raw_path={obj.get('raw_path')!r}"

    stats.chars_before += len(body)
    title = str(obj.get("title") or obj.get("isbn13") or "Untitled Book").strip()
    record_id = str(obj.get("key") or obj.get("isbn13") or title)

    if policy.enable_cleaning:
        body = clean_book_text(body, stats)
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
    "chunk_book_text",
    "clean_book_text",
    "extract_book_records",
    "normalize_book_title",
]
