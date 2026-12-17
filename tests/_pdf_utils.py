"""Test helper: build small deterministic PDFs in-memory with PyMuPDF.

Kept out of the ``test_*`` namespace so pytest does not collect it as a test.
"""

from __future__ import annotations

from pathlib import Path

import fitz


def make_pdf(pages: list[str], out_path: Path) -> Path:
    """Write a PDF with one page per string in ``pages``.

    Lines within a page string (split on ``\\n``) are laid out top-to-bottom.
    An empty string produces a blank (text-free) page, useful for exercising
    the "possibly scanned" detection.
    """
    doc = fitz.open()
    font = fitz.Font("helv")
    for page_text in pages:
        page = doc.new_page(width=612, height=792)
        if page_text.strip():
            writer = fitz.TextWriter(page.rect)
            y = 72.0
            for line in page_text.split("\n"):
                if line.strip():
                    writer.append((72.0, y), line, font=font, fontsize=11)
                y += 15.0
            writer.write_text(page)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    doc.close()
    return out_path
