"""Stage 5a: PDF ingestion for ContractGuard.

Uses PyMuPDF to extract text blocks from a contract PDF while preserving the
page number and character offsets of every block. Pages that yield almost no
text are flagged as "possibly scanned" (image-only, no text layer) and surfaced
as warnings; OCR is intentionally out of scope for now.

The assembled ``full_text`` and per-block character offsets let the downstream
segmenter (``src.segment``) map each clause back to its originating page.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import yaml


@dataclass
class TextBlock:
    """A single text block extracted from one PDF page.

    Attributes:
        page: 1-indexed page number the block came from.
        text: The block's text as placed into the document ``full_text``.
        start_char: Inclusive character offset of the block in ``full_text``.
        end_char: Exclusive character offset of the block in ``full_text``.
        possibly_scanned: True if the block's page had too little text and is
            likely an image-only (scanned) page.
    """

    page: int
    text: str
    start_char: int
    end_char: int
    possibly_scanned: bool


@dataclass
class IngestedDocument:
    """The result of ingesting one PDF.

    Attributes:
        source_path: Path to the source PDF.
        full_text: All blocks concatenated with the configured separator.
        blocks: Ordered list of extracted text blocks with char offsets.
        num_pages: Total number of pages in the PDF.
        scanned_pages: 1-indexed page numbers flagged as possibly scanned.
    """

    source_path: str
    full_text: str
    blocks: list[TextBlock] = field(default_factory=list)
    num_pages: int = 0
    scanned_pages: list[int] = field(default_factory=list)

    def page_for_offset(self, offset: int) -> int:
        """Return the 1-indexed page containing the given ``full_text`` offset.

        Falls back to the nearest preceding block's page if the offset lands in
        a separator gap, and to page 1 if the document has no blocks.
        """
        page = 1
        for block in self.blocks:
            if block.start_char <= offset < block.end_char:
                return block.page
            if block.start_char <= offset:
                page = block.page
        return page


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths.

    Mirrors ``src.data_prep.load_config`` so every stage shares one config.
    """
    resolved_config = config_path.resolve()
    with resolved_config.open("r", encoding="utf-8") as handle:
        cfg: dict[str, Any] = yaml.safe_load(handle)

    project_root = resolved_config.parent
    cfg["project_root"] = str(project_root)

    resolved_paths: dict[str, str] = {}
    for key, value in cfg["paths"].items():
        path_obj = Path(value)
        if not path_obj.is_absolute() and not str(value).startswith("/content/"):
            path_obj = project_root / path_obj
        resolved_paths[key] = str(path_obj)
    cfg["resolved_paths"] = resolved_paths
    return cfg


def ingest_pdf(
    pdf_path: Path,
    min_page_chars: int = 50,
    block_separator: str = "\n",
    emit_warnings: bool = True,
) -> IngestedDocument:
    """Extract text blocks from a PDF, preserving page numbers and offsets.

    Args:
        pdf_path: Path to the PDF file.
        min_page_chars: Pages whose extracted text has fewer characters than
            this are flagged ``possibly_scanned`` and reported in
            ``scanned_pages``.
        block_separator: String inserted between consecutive blocks in
            ``full_text``. Should be a single character so offsets map cleanly.
        emit_warnings: If True, raise a ``UserWarning`` for each scanned page.

    Returns:
        An :class:`IngestedDocument` with ``full_text`` and per-block offsets.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    blocks: list[TextBlock] = []
    scanned_pages: list[int] = []
    parts: list[str] = []
    cursor = 0

    with fitz.open(pdf_path) as doc:
        num_pages = doc.page_count
        for page_index in range(num_pages):
            page = doc[page_index]
            page_number = page_index + 1

            # (x0, y0, x1, y1, text, block_no, block_type); block_type 0 = text.
            raw_blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            raw_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

            page_block_texts: list[tuple[str, ...]] = []
            page_char_count = 0
            for raw in raw_blocks:
                text = raw[4].strip()
                if not text:
                    continue
                page_char_count += len(text)
                page_block_texts.append((text,))

            possibly_scanned = page_char_count < min_page_chars
            if possibly_scanned:
                scanned_pages.append(page_number)
                if emit_warnings:
                    warnings.warn(
                        f"Page {page_number} of {pdf_path.name} has only "
                        f"{page_char_count} characters of text and is possibly "
                        f"scanned (image-only). No OCR is applied.",
                        UserWarning,
                        stacklevel=2,
                    )

            for (text,) in page_block_texts:
                if parts:
                    parts.append(block_separator)
                    cursor += len(block_separator)
                start = cursor
                parts.append(text)
                cursor += len(text)
                blocks.append(
                    TextBlock(
                        page=page_number,
                        text=text,
                        start_char=start,
                        end_char=cursor,
                        possibly_scanned=possibly_scanned,
                    )
                )

    return IngestedDocument(
        source_path=str(pdf_path),
        full_text="".join(parts),
        blocks=blocks,
        num_pages=num_pages,
        scanned_pages=scanned_pages,
    )


def main() -> None:
    """CLI entrypoint: ingest a PDF and print a per-page summary."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Ingest a contract PDF.")
    parser.add_argument("pdf", type=Path, help="Path to a PDF file")
    parser.add_argument("--config", type=Path, default=default_config)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ingest_cfg = cfg["ingest"]
    doc = ingest_pdf(
        args.pdf,
        min_page_chars=int(ingest_cfg["min_page_chars"]),
        block_separator=str(ingest_cfg["block_separator"]),
    )

    print(f"=== Ingested {Path(doc.source_path).name} ===")
    print(f"Pages: {doc.num_pages} | Blocks: {len(doc.blocks)} | "
          f"Chars: {len(doc.full_text)}")
    if doc.scanned_pages:
        print(f"Possibly scanned pages (no text layer): {doc.scanned_pages}")
    else:
        print("No scanned/empty pages detected.")
    print("\nFirst 3 blocks:")
    for block in doc.blocks[:3]:
        preview = block.text[:90].replace("\n", " ")
        print(f"  p{block.page} [{block.start_char}:{block.end_char}] {preview!r}")


if __name__ == "__main__":
    main()
