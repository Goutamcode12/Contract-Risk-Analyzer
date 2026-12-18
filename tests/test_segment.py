"""Tests for Stage 5b clause segmentation (src/segment.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.ingest import IngestedDocument, TextBlock
from src.segment import Segmenter

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def _segment_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)["segment"]


def _doc_from_text(full_text: str) -> IngestedDocument:
    """Build a single-page IngestedDocument whose one block is ``full_text``."""
    block = TextBlock(
        page=1,
        text=full_text,
        start_char=0,
        end_char=len(full_text),
        possibly_scanned=False,
    )
    return IngestedDocument(
        source_path="mem",
        full_text=full_text,
        blocks=[block],
        num_pages=1,
        scanned_pages=[],
    )


@pytest.fixture()
def segmenter() -> Segmenter:
    return Segmenter(_segment_cfg())


@pytest.mark.parametrize(
    "line",
    [
        "1. General provisions",
        "1.1 Sub clause text",
        "12.3 Another numbered clause",
        "(a) a lettered item",
        "(iv) a roman item",
        "Section 4 Term and Termination",
        "ARTICLE V MISCELLANEOUS",
        "DEFINITIONS",
        "WEB SITE HOSTING AGREEMENT",
    ],
)
def test_headings_detected(segmenter: Segmenter, line: str) -> None:
    assert segmenter.is_heading(line)


@pytest.mark.parametrize(
    "line",
    [
        "This is an ordinary sentence of the contract.",
        "2019 was the year the parties met.",
        "the term shall mean a computer system",
        "",
        "   ",
    ],
)
def test_non_headings_rejected(segmenter: Segmenter, line: str) -> None:
    assert not segmenter.is_heading(line)


def test_sections_split_on_headings(segmenter: Segmenter) -> None:
    text = (
        "PREAMBLE text before any heading.\n"
        "1. Definitions\n"
        "The term Foo means bar and baz for this agreement.\n"
        "2. Term\n"
        "This agreement lasts two years from the effective date."
    )
    clauses = segmenter.segment(_doc_from_text(text))
    headings = [c.section_heading for c in clauses]
    assert "1. Definitions" in headings
    assert "2. Term" in headings
    # Preamble (text before first heading) has no heading.
    assert clauses[0].section_heading is None


def test_offsets_match_text(segmenter: Segmenter) -> None:
    """Each clause's offsets must slice full_text back to its (stripped) text."""
    text = (
        "1. Definitions\n"
        "The term Foo means bar.\n"
        "2. Payment\n"
        "The buyer shall pay within thirty days."
    )
    doc = _doc_from_text(text)
    for clause in segmenter.segment(doc):
        assert doc.full_text[clause.start_char:clause.end_char] == clause.text


def test_long_section_is_sentence_split(segmenter: Segmenter) -> None:
    """A section longer than max_section_chars is split into several clauses."""
    cfg = _segment_cfg()
    sentence = "The buyer shall pay the seller the agreed amount promptly. "
    repeats = (cfg["max_section_chars"] // len(sentence)) + 5
    text = "1. Payment Terms\n" + (sentence * repeats)
    clauses = segmenter.segment(_doc_from_text(text))
    assert len(clauses) > 1
    # All resulting clauses keep the same section heading.
    assert all(c.section_heading == "1. Payment Terms" for c in clauses)


def test_long_numbered_heading_is_shortened(segmenter: Segmenter) -> None:
    long_clause = (
        "6.2 The Licensor or its independent auditor may, upon fifteen (15) days "
        "prior written notice and not more than once in any calendar year, "
        "inspect and audit the books and records of the Distributor."
    )
    assert segmenter.heading_label(long_clause) == "6.2"
    assert segmenter.heading_label("7. INTELLECTUAL PROPERTY") == "7. INTELLECTUAL PROPERTY"
    assert segmenter.heading_label("DEFINITIONS") == "DEFINITIONS"


def test_heading_fragment_not_merged_into_previous_clause(segmenter: Segmenter) -> None:
    """A short heading line must not be pulled into the previous clause's text."""
    text = (
        "6. RECORDS AND AUDIT\n"
        "6.1 The Distributor shall keep complete records for three years here.\n"
        "7. INTELLECTUAL PROPERTY\n"
        "7.1 The Licensor retains all right, title and interest in the Software."
    )
    clauses = segmenter.segment(_doc_from_text(text))
    records_clause = next(c for c in clauses if "keep complete records" in c.text)
    assert "INTELLECTUAL PROPERTY" not in records_clause.text


def test_ids_are_sequential(segmenter: Segmenter) -> None:
    text = "1. A\nFirst clause body that is clearly long enough.\n2. B\nSecond clause body here."
    clauses = segmenter.segment(_doc_from_text(text))
    assert [c.id for c in clauses] == [f"c{i:04d}" for i in range(1, len(clauses) + 1)]
