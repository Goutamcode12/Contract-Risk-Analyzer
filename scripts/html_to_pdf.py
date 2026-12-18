"""Convert saved SEC EDGAR exhibit pages (.htm) into text-layer PDFs.

EDGAR exhibits are HTML. "Print to PDF" in some browsers rasterizes the page
(no text layer), which the pipeline cannot read without OCR. Instead, save the
exhibit with Ctrl+S ("Webpage, HTML only") and run this script: it extracts the
text with the standard library, keeps paragraph/row breaks so headings still
segment correctly, and renders a PDF with a real text layer.

Run:
    python scripts/html_to_pdf.py path/to/exhibit.htm [more.htm ...] --out-dir data/ood/raw
"""

from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_cuad_test_pdfs import render_text_to_pdf  # noqa: E402

# Tags that end a line of text; <td>/<th> only add a space so numbered
# paragraphs laid out as table cells stay on one line.
_BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "center", "blockquote", "pre", "hr", "title",
}
_CELL_TAGS = {"td", "th"}
_SKIP_TAGS = {"script", "style", "head"}


class _TextExtractor(HTMLParser):
    """Collect visible text, inserting newlines at block boundaries."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")
        elif tag in _CELL_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def html_to_text(html: str) -> str:
    """Extract readable text from exhibit HTML, one paragraph per line."""
    extractor = _TextExtractor()
    extractor.feed(html)
    raw = extractor.text().replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def main() -> None:
    """Convert each given .htm file to <out-dir>/<stem>.pdf."""
    default_out = Path(__file__).resolve().parent.parent / "data/ood/raw"
    parser = argparse.ArgumentParser(description="Convert EDGAR .htm exhibits to PDF.")
    parser.add_argument("html_files", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, default=default_out)
    args = parser.parse_args()

    for html_path in args.html_files:
        raw = html_path.read_bytes().decode("utf-8", errors="replace")
        text = html_to_text(raw)
        if len(text) < 500:
            print(f"  SKIP {html_path.name}: only {len(text)} chars of text (empty or failed save?)")
            continue
        out = args.out_dir / f"{html_path.stem}.pdf"
        pages = render_text_to_pdf(text, out)
        print(f"  wrote {out.name}: {pages} pages, {len(text)} chars")


if __name__ == "__main__":
    main()
