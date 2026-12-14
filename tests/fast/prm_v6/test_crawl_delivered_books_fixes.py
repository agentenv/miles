# tests/fast/prm_v6/test_crawl_delivered_books_fixes.py
"""Regression tests for the books cleaning fixes surfaced by the real-data audit.

Covers PDF block dedent (no indent inversion), prose-only space collapsing, vocabulary-aware
line-break hyphens, atomic fenced-code chunking, form-feed continuation, positional boilerplate
stripping with body exemptions, EPUB image/formula restoration, MinerU overrides, and the
edition priority key used before ISBN deduplication.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from miles.data.crawl_delivered_books import (
    book_record_priority_key,
    chunk_book_text,
    clean_book_text,
    extract_book_records,
)
from miles.data.crawl_delivered_cleaners import CleaningPolicy, CleaningStats

PROSE = (
    "Spectral methods relate the eigenvalues of an operator to the long run behaviour of the system. "
    "We keep this sentence long enough to count as real body prose for the exemption gate. "
)


class _DictReader:
    """In-memory ``BatchReaderProtocol`` implementation."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self._files = files

    def exists(self, rel_path: str) -> bool:
        return rel_path in self._files

    def file_size(self, rel_path: str) -> int:
        return len(self._files[rel_path])

    def open_binary(self, rel_path: str) -> Any:
        raise NotImplementedError

    def read_bytes(self, rel_path: str, max_bytes: int | None = None) -> tuple[bytes, bool]:
        data = self._files[rel_path]
        return (data if max_bytes is None else data[:max_bytes]), False


def _clean(text: str) -> str:
    return clean_book_text(text, CleaningStats())


def _assert_balanced_fences(chunks: list[str]) -> None:
    for chunk in chunks:
        assert chunk.count("```") % 2 == 0, chunk


# ---------------------------------------------------------------------------
# P0-1: PDF indentation and column alignment
# ---------------------------------------------------------------------------


def test_pdf_python_four_space_nesting_is_dedented_not_inverted() -> None:
    pdf = "\n".join(
        [
            "Listing 3.1 shows the helper.",
            "",
            "        def walk(tree):",
            "            for node in tree:",
            "                if node.leaf:",
            "                    return node",
            "            return None",
        ]
    )
    out = _clean(pdf)
    code = out.split("\n\n")[1]
    assert code.splitlines() == [
        "def walk(tree):",
        "    for node in tree:",
        "        if node.leaf:",
        "            return node",
        "    return None",
    ]
    ast.parse(code)


def test_pdf_three_space_nesting_across_blank_lines_shares_one_margin() -> None:
    pdf = "\n".join(
        [
            "      class Cache:",
            "         def get(self, k):",
            "            return self.d[k]",
            "",
            "         def put(self, k, v):",
            "            self.d[k] = v",
        ]
    )
    out = _clean(pdf)
    assert "   def put(self, k, v):\n      self.d[k] = v" in out
    assert out.startswith("class Cache:\n   def get(self, k):\n      return self.d[k]")
    ast.parse(out)


def test_c_code_and_aligned_table_keep_spacing_while_wide_margin_prose_is_normalized() -> None:
    stats = CleaningStats()
    pdf = "\n".join(
        [
            "            int main(void) {",
            "                int x = 0;",
            "                for (int i = 0; i < 4; i++) {",
            "                    x += i;",
            "                }",
            "                return x;",
            "            }",
            "",
            "Algorithm      Time        Space",
            "Quicksort      O(n log n)  O(log n)",
            "Mergesort      O(n log n)  O(n)",
            "",
            "                    This paragraph was typeset with a wide left margin by the",
            "                    PDF extractor and   should   read as normal \x02 prose text.",
        ]
    )
    out = clean_book_text(pdf, stats)
    assert "int main(void) {\n    int x = 0;\n    for (int i = 0; i < 4; i++) {\n        x += i;\n    }" in out
    assert "Quicksort      O(n log n)  O(log n)" in out
    assert "Mergesort      O(n log n)  O(n)" in out
    assert "\nThis paragraph was typeset with a wide left margin by the\n" in out
    assert out.endswith("PDF extractor and should read as normal prose text.")
    assert stats.rule_hits["books_excess_spaces_collapsed"] >= 3
    assert stats.rule_hits["books_layout_blocks_preserved"] >= 2


# ---------------------------------------------------------------------------
# P0-2: line-break hyphens
# ---------------------------------------------------------------------------


def test_compound_hyphens_survive_line_breaks_and_stem_breaks_join() -> None:
    text = (
        "The well-\nknown side-\nchannel attack is a man-in-the-\nmiddle and end-to-\n"
        "end problem; the algo-\nrithm and the compu-\ntation are new."
    )
    out = _clean(text)
    assert "well-known" in out and "wellknown" not in out
    assert "side-channel" in out and "sidechannel" not in out
    assert "man-in-the-middle" in out and "man-in-themiddle" not in out
    assert "end-to-end" in out
    assert "algorithm" in out and "computation" in out


def test_hyphen_resolution_uses_book_vocabulary() -> None:
    text = (
        "We store rows in a database and query the database often. The data-\nbase grows.\n\n"
        "Graph theory matters. More graph theory follows. The graph-\ntheory link is strong.\n\n"
        "A state-of-the-art tool. Yet another state-of-the-\nart tool."
    )
    out = _clean(text)
    assert "The database grows." in out
    assert "The graph-theory link" in out
    assert out.count("state-of-the-art") == 2


# ---------------------------------------------------------------------------
# P0-4: atomic chunk boundaries and form feeds
# ---------------------------------------------------------------------------


def test_fenced_code_with_blank_lines_is_one_atomic_block() -> None:
    code = "```python\ndef a():\n    return 1\n\n\ndef b():\n    return 2\n```"
    body = "\n\n".join([PROSE, code, PROSE, PROSE])
    chunks = chunk_book_text(body, target_chars=200, max_chars=400, min_chars=10)
    _assert_balanced_fences(chunks)
    holder = [c for c in chunks if "def a():" in c]
    assert len(holder) == 1 and "def b():\n    return 2\n```" in holder[0]


def test_oversized_fenced_block_is_closed_and_reopened_across_chunks() -> None:
    code_lines = [f"x_{i} = {i} * {i}" for i in range(80)]
    body = "Intro paragraph.\n\n```python\n" + "\n".join(code_lines) + "\n```\n\nOutro paragraph."
    chunks = chunk_book_text(body, target_chars=250, max_chars=300, min_chars=10)
    assert len(chunks) >= 4
    _assert_balanced_fences(chunks)
    for chunk in chunks:
        assert len(chunk) <= 300
    code_chunks = [c for c in chunks if "x_" in c]
    assert all("```python" in c for c in code_chunks)
    seen = [ln for c in chunks for ln in c.splitlines() if ln.startswith("x_")]
    assert seen == code_lines


def test_formfeed_inside_sentence_is_a_line_break_not_a_paragraph() -> None:
    out = _clean("the proof continues on the next\x0cpage and ends here.\x0cA new page starts.")
    assert "next\npage and ends here." in out
    assert "here.\n\nA new page starts." in out
    assert "\x0c" not in out


# ---------------------------------------------------------------------------
# P0-3: boilerplate stripping with body exemptions
# ---------------------------------------------------------------------------


def _chapter(n: int, extra: str = "") -> str:
    return f"# Chapter {n}: Topic {n}\n\n" + PROSE * 3 + (f"\n\n{extra}" if extra else "")


def test_mid_book_matrix_and_appendix_formula_table_are_not_toc() -> None:
    matrix = "\n".join(
        ["1 0 0 0 4", "0 1 0 0 7", "0 0 1 0 12", "0 0 0 1 15", "2 3 5 7 11", "4 6 8 10 12", "9 8 7 6 5", "3 1 4 1 5"]
    )
    appendix = "# Appendix D: Formula Table\n\n" + "\n".join(
        ["$$E = m c^2$$", "Energy relation 12", "Momentum relation 14", "Wave relation 15", "Planck relation 17"]
        + [f"Identity number {i} holds {i}" for i in range(1, 6)]
    )
    body = "\n\n".join([_chapter(1), _chapter(2), _chapter(3, matrix), _chapter(4), _chapter(5), appendix])
    stats = CleaningStats()
    chunks = chunk_book_text(body, target_chars=600, max_chars=900, min_chars=10, stats=stats)
    combined = "\n\n".join(chunks)
    assert matrix in combined
    assert "Energy relation 12" in combined and "Identity number 5 holds 5" in combined
    assert stats.rule_hits["books_boilerplate_chunks_skipped"] == 0


def test_mixed_chunks_keep_body_and_strip_only_toc_and_index() -> None:
    toc = "\n".join(f"{i}.1 Section about topic {i} ........ {i * 10}" for i in range(1, 10))
    index = "\n".join(
        ["algorithm, 12", "binary tree, 45-47", "cache, 3, 9", "dynamic programming, 101", "eviction, 77"]
    )
    body = "\n\n".join(
        [
            "Contents",
            toc,
            "# Chapter 1: Introduction",
            PROSE,
            PROSE + "Closing remark of the book body.",
            "Index",
            index,
        ]
    )
    stats = CleaningStats()
    chunks = chunk_book_text(body, target_chars=4000, max_chars=6000, min_chars=10, stats=stats)
    combined = "\n\n".join(chunks)
    assert "# Chapter 1: Introduction" in combined
    assert "Closing remark of the book body." in combined
    assert "........ 30" not in combined and "Contents" not in combined
    assert "binary tree, 45-47" not in combined and "\nIndex" not in combined
    assert stats.rule_hits["books_boilerplate_paragraphs_stripped"] == 4


# ---------------------------------------------------------------------------
# P0-5: EPUB images and formulas
# ---------------------------------------------------------------------------


def test_epub_multiline_display_formula_and_adjacent_spacing() -> None:
    stats = CleaningStats()
    text = (
        "Velocity\n\n![\n$$v_s^f = \\frac{a}{b}$$\n](../images/eq2.png)\n\n"
        "The speed![$v_s^f$](../images/x.png)is bounded by![$c$](../images/c.png)."
    )
    out = clean_book_text(text, stats)
    assert "$$v_s^f = \\frac{a}{b}$$" in out
    assert "The speed $v_s^f$ is bounded by $c$." in out
    assert "../images/" not in out and "](" not in out
    assert stats.rule_hits["books_epub_latex_restored"] == 3


def test_epub_nested_bracket_alt_leaves_no_link_fragments_and_keeps_long_captions() -> None:
    stats = CleaningStats()
    text = (
        "Formula ![\\[ \\mathrm{age}[0] + 1 \\]](../images/eq.png) holds.\n\n"
        "![the value of age[0] is plotted against time for each cohort](../images/a.png)\n\n"
        "![Figure 1.2](../images/f2.png)![ufig1_1](../images/ufig1_1.png)![](../images/pg178_1.png)Done."
    )
    out = clean_book_text(text, stats)
    assert "\\[ \\mathrm{age}[0] + 1 \\]" in out
    assert "[Figure: the value of age[0] is plotted against time for each cohort]" in out
    assert "../images" not in out and "](" not in out
    assert "Figure 1.2" not in out and "ufig1_1" not in out
    assert out.endswith("Done.")
    assert stats.rule_hits["books_epub_figure_alt_kept"] == 1
    assert stats.rule_hits["books_epub_image_tags_stripped"] == 3


# ---------------------------------------------------------------------------
# MinerU override and edition priority
# ---------------------------------------------------------------------------


def test_book_override_dir_takes_precedence_and_skips_layout_collapse(tmp_path: Path) -> None:
    isbn = "9780000000123"
    obj = {"key": f"isbn:{isbn}", "isbn13": isbn, "title": "Override Book", "markdown_path": "text/a.md"}
    reader = _DictReader({"text/a.md": b"Delivered markdown body text."})
    policy = CleaningPolicy(chunk_books=False)

    override_dir = tmp_path / "mineru"
    override_dir.mkdir()
    (override_dir / f"{isbn}.md").write_text("MinerU   aligned   text.\n", encoding="utf-8")
    recs, reason, _ = extract_book_records(obj, reader, policy, CleaningStats(), book_override_dir=override_dir)
    assert reason is None and len(recs) == 1
    assert recs[0]["meta"]["body_origin"] == "mineru_override"
    assert "MinerU   aligned   text." in recs[0]["text"]
    assert "Delivered markdown" not in recs[0]["text"]

    (override_dir / f"{isbn}.md").write_text("", encoding="utf-8")
    recs, _, _ = extract_book_records(obj, reader, policy, CleaningStats(), book_override_dir=override_dir)
    assert recs[0]["meta"]["body_origin"] == "markdown"
    recs, _, _ = extract_book_records(obj, reader, policy, CleaningStats())
    assert recs[0]["meta"]["body_origin"] == "markdown"


def test_book_record_priority_key_prefers_epub_final_and_longer_editions() -> None:
    records = [
        {"isbn13": "1", "format": "pdf", "title": "Systems", "quality": {"char_count": 900_000}},
        {"isbn13": "2", "format": "epub", "title": "Systems (in development)", "quality": {"char_count": 800_000}},
        {"isbn13": "3", "format": "epub", "title": "Systems", "quality": {"char_count": 100_000}},
        {"isbn13": "4", "raw_path": "files/4.epub", "title": "Systems", "quality": {"char_count": 500_000}},
        {"isbn13": "5", "format": "epub", "title": "Systems Final Edition", "quality": {"char_count": 50_000}},
        {"isbn13": "0", "format": "epub", "title": "Systems", "quality": {"char_count": 100_000}},
        {"isbn13": "6", "format": "epub", "title": "Systems", "quality": None},
    ]
    ordered = [r["isbn13"] for r in sorted(records, key=book_record_priority_key)]
    assert ordered == ["5", "4", "0", "3", "6", "2", "1"]


def test_mineru_override_strips_vlm_repetition_loops_without_touching_tables(tmp_path: Path) -> None:
    isbn = "9780443215155"
    obj = {"key": f"isbn:{isbn}", "isbn13": isbn, "title": "Process Algebra", "markdown_path": "text/a.md"}
    reader = _DictReader({"text/a.md": b"Corrupted pdftotext."})
    override_dir = tmp_path / "mineru"
    override_dir.mkdir()
    mineru_md = (
        "Definition 2.1. Let $\\Sigma$ be a signature.\n\n"
        + (" SEC" * 40)
        + "\n\n"
        + "a"
        + (" \\qquad" * 15)
        + " b\n\n"
        + "<table><tr>"
        + ("<td>1</td>" * 14)
        + "</tr></table>\n"
        + "| --- " * 14
        + "|\n"
    )
    (override_dir / f"{isbn}.md").write_text(mineru_md, encoding="utf-8")
    stats = CleaningStats()
    recs, reason, _ = extract_book_records(
        obj, reader, CleaningPolicy(chunk_books=False), stats, book_override_dir=override_dir
    )
    assert reason is None and len(recs) == 1
    out = recs[0]["text"]
    assert r"$\Sigma$" in out
    assert " SEC SEC SEC SEC" not in out
    assert out.count(r"\qquad") == 2
    assert out.count("<td>1</td>") == 14
    assert "| --- | --- |" in out
    assert stats.rule_hits["books_mineru_vlm_loops_stripped"] == 1
    assert stats.rule_hits["books_mineru_tex_loops_collapsed"] == 1
