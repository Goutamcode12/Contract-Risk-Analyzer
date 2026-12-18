"""Tests for scripts/html_to_pdf.py (EDGAR exhibit HTML -> text)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "html_to_pdf.py"
_spec = importlib.util.spec_from_file_location("html_to_pdf", _SCRIPT)
html_to_pdf = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(html_to_pdf)


def test_paragraphs_become_lines_and_scripts_are_dropped() -> None:
    html = (
        "<html><head><style>p{}</style></head><body>"
        "<p>1. <b>DEFINITIONS</b></p><p>The&nbsp;term   Foo means bar.</p>"
        "<script>alert(1)</script></body></html>"
    )
    assert html_to_pdf.html_to_text(html) == "1. DEFINITIONS\n\nThe term Foo means bar."


def test_table_cells_stay_on_one_line() -> None:
    html = "<table><tr><td>2.1</td><td>The Buyer shall pay.</td></tr></table>"
    assert html_to_pdf.html_to_text(html) == "2.1 The Buyer shall pay."
