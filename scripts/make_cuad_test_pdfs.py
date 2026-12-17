"""Generate real CUAD contract PDFs for Stage 5 ingestion/segmentation tests.

The CUAD-QA dataset stores each contract's full text in its ``context`` field.
The original CUAD PDF archive is ~500 MB, so instead of downloading it we render
a handful of *authentic* CUAD contract texts to PDF with PyMuPDF, preserving the
contract's existing line/paragraph structure (which carries its headings).

The PDF layout is generated, but every character of content is the real CUAD
contract text. Output is written to ``data/raw/cuad_pdfs`` (gitignored).

IMPORTANT — no train/test leakage: the chosen contracts MUST belong to the
held-out ``cuad_test.parquet`` split (which ``data_prep`` builds by splitting
*by contract*). The classifier never trained on them, so the end-to-end pipeline
demo reflects real unseen-contract performance. This script asserts membership
in the test split and fails loudly if a title is not held out.

Run:
    python scripts/make_cuad_test_pdfs.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
from datasets import load_dataset

# Three held-out contracts of varied size/type from the by-contract TEST split.
DEFAULT_TITLES = [
    "GRIDIRONBIONUTRIENTS,INC_02_05_2020-EX-10.3-SUPPLY AGREEMENT",
    "SYKESHEALTHPLANSERVICESINC_04_24_1998-EX-10.14-OUTSOURCING AGREEMENT",
    "JINGWEIINTERNATIONALLTD_10_04_2007-EX-10.7-INTELLECTUAL PROPERTY AGREEMENT",
]

# Short, filesystem-safe output names.
OUTPUT_NAMES = {
    DEFAULT_TITLES[0]: "gridiron_supply_agreement.pdf",
    DEFAULT_TITLES[1]: "sykes_outsourcing_agreement.pdf",
    DEFAULT_TITLES[2]: "jingwei_ip_agreement.pdf",
}

# Built by data_prep; used to prove the chosen contracts are held out.
TEST_PARQUET = Path(__file__).resolve().parent.parent / "data/processed/cuad_test.parquet"

FONT_NAME = "helv"
FONT_SIZE = 10.0
LEADING = 13.0
MARGIN = 54.0  # 0.75 inch


def _wrap(text: str, font: fitz.Font, max_width: float, size: float) -> list[str]:
    """Wrap one paragraph to lines that fit within ``max_width`` points."""
    lines: list[str] = []
    for hard_line in text.split("\n"):
        words = hard_line.split(" ")
        current = ""
        for word in words:
            trial = (current + " " + word).strip()
            if not trial:
                continue
            if font.text_length(trial, size) <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines or [""]


def render_text_to_pdf(text: str, out_path: Path) -> int:
    """Render ``text`` to a paginated PDF. Returns the page count."""
    page_w, page_h = fitz.paper_size("letter")
    max_width = page_w - 2 * MARGIN
    usable_height = page_h - 2 * MARGIN
    lines_per_page = int(usable_height // LEADING)

    font = fitz.Font(FONT_NAME)
    # Collapse runs of blank lines but keep single blank-line paragraph breaks.
    normalized = re.sub(r"\n{2,}", "\n\n", text.strip())
    wrapped = _wrap(normalized, font, max_width, FONT_SIZE)

    doc = fitz.open()
    for i in range(0, len(wrapped), lines_per_page):
        chunk = wrapped[i : i + lines_per_page]
        page = doc.new_page(width=page_w, height=page_h)
        writer = fitz.TextWriter(page.rect)
        y = MARGIN + LEADING
        for line in chunk:
            if line:
                writer.append((MARGIN, y), line, font=font, fontsize=FONT_SIZE)
            y += LEADING
        writer.write_text(page)
    page_count = doc.page_count
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    doc.close()
    return page_count


def main() -> None:
    """Load CUAD-QA, pick the configured contracts, and render each to PDF."""
    parser = argparse.ArgumentParser(description="Render CUAD contracts to PDF.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data/raw/cuad_pdfs",
    )
    parser.add_argument("--dataset", default="theatticusproject/cuad-qa")
    args = parser.parse_args()

    # Guard against leakage: every chosen contract must be in the held-out split.
    if not TEST_PARQUET.exists():
        raise FileNotFoundError(
            f"{TEST_PARQUET} not found. Run `python -m src.data_prep` first."
        )
    held_out = set(pd.read_parquet(TEST_PARQUET)["contract_id"].astype(str))
    leaked = [t for t in DEFAULT_TITLES if t not in held_out]
    if leaked:
        raise ValueError(
            "These contracts are NOT in the held-out test split (would leak into "
            f"the demo): {leaked}"
        )

    # Contexts live across all CUAD-QA splits; load them all and look up by title.
    print(f"Loading {args.dataset} (all splits) ...")
    ds = load_dataset(args.dataset, trust_remote_code=True)
    contexts: dict[str, str] = {}
    for split_name in ds:
        for row in ds[split_name]:
            contexts.setdefault(row["title"], row["context"])

    for title in DEFAULT_TITLES:
        if title not in contexts:
            raise KeyError(f"Contract title not found in dataset: {title!r}")
        out_path = args.out_dir / OUTPUT_NAMES[title]
        pages = render_text_to_pdf(contexts[title], out_path)
        print(f"  wrote {out_path.name}: {pages} pages, "
              f"{len(contexts[title])} source chars")


if __name__ == "__main__":
    main()
