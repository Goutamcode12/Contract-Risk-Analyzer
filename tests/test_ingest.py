"""Tests for Stage 5a PDF ingestion (src/ingest.py)."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest

from src.ingest import ingest_pdf
from tests._pdf_utils import make_pdf


def test_offsets_are_consistent_and_pages_increment(tmp_path: Path) -> None:
    """Block offsets must slice full_text exactly and pages must advance."""
    pdf = make_pdf(
        ["First page heading\nFirst page body text.", "Second page body text."],
        tmp_path / "doc.pdf",
    )
    doc = ingest_pdf(pdf, min_page_chars=50, emit_warnings=False)

    assert doc.num_pages == 2
    assert doc.blocks, "expected at least one text block"
    # Every block's offsets slice back to its own text.
    for block in doc.blocks:
        assert doc.full_text[block.start_char:block.end_char] == block.text
    # Offsets are strictly ordered and non-overlapping.
    for prev, nxt in zip(doc.blocks, doc.blocks[1:]):
        assert prev.end_char <= nxt.start_char
    # Both pages are represented.
    pages = {b.page for b in doc.blocks}
    assert pages == {1, 2}


def test_scanned_page_is_flagged_and_warns(tmp_path: Path) -> None:
    """A text-free page must be flagged 'possibly scanned' and raise a warning."""
    pdf = make_pdf(
        ["This page has plenty of real contract text on it for ingestion.", ""],
        tmp_path / "scanned.pdf",
    )
    with pytest.warns(UserWarning, match="possibly scanned"):
        doc = ingest_pdf(pdf, min_page_chars=50, emit_warnings=True)

    assert doc.scanned_pages == [2]
    assert all(not b.possibly_scanned for b in doc.blocks if b.page == 1)


def test_page_for_offset_maps_back_to_source_page(tmp_path: Path) -> None:
    """page_for_offset should return the page a given offset belongs to."""
    pdf = make_pdf(["Alpha page text here.", "Bravo page text here."], tmp_path / "d.pdf")
    doc = ingest_pdf(pdf, min_page_chars=10, emit_warnings=False)
    first = doc.blocks[0]
    last = doc.blocks[-1]
    assert doc.page_for_offset(first.start_char) == 1
    assert doc.page_for_offset(last.start_char) == last.page


def test_missing_file_raises(tmp_path: Path) -> None:
    """Ingesting a non-existent path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        ingest_pdf(tmp_path / "nope.pdf")
