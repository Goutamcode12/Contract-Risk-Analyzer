"""Tests for OOD evaluation helpers (src/ood.py). All offline."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.ood import (
    LabelingError,
    gold_labels_for_segments,
    load_labeled_contract,
    multilabel_metrics,
    parse_label_cell,
)
from src.segment import Clause

LABELS = ["Governing Law", "Insurance", "Non-Compete", "Rofr/Rofo/Rofn"]
SEPS = [";", "|"]


def _clause(cid: str, start: int, end: int) -> Clause:
    return Clause(id=cid, text="x", page=1, section_heading=None, start_char=start, end_char=end)


# --- gold mapping -----------------------------------------------------------

def test_long_span_overlap_assigns_label() -> None:
    clauses = [_clause("c1", 0, 100), _clause("c2", 100, 200)]
    spans = [("Governing Law", 10, 90)]
    assert gold_labels_for_segments(clauses, spans, 20) == [{"Governing Law"}, set()]


def test_tiny_overlap_of_long_span_is_ignored() -> None:
    clauses = [_clause("c1", 0, 100), _clause("c2", 100, 200)]
    spans = [("Insurance", 95, 180)]  # only 5 chars inside c1
    assert gold_labels_for_segments(clauses, spans, 20) == [set(), {"Insurance"}]


def test_short_span_fully_contained_is_assigned() -> None:
    clauses = [_clause("c1", 0, 100)]
    spans = [("Governing Law", 40, 52)]  # 12-char span, shorter than 20
    assert gold_labels_for_segments(clauses, spans, 20) == [{"Governing Law"}]


# --- label parsing (the honesty guards) --------------------------------------

def test_blank_cell_is_rejected() -> None:
    with pytest.raises(LabelingError, match="blank"):
        parse_label_cell("  ", LABELS, "None", SEPS, "row")


def test_none_marker_gives_empty_set() -> None:
    assert parse_label_cell("none", LABELS, "None", SEPS, "row") == set()


def test_none_cannot_mix_with_labels() -> None:
    with pytest.raises(LabelingError):
        parse_label_cell("None; Insurance", LABELS, "None", SEPS, "row")


def test_multiple_labels_case_insensitive() -> None:
    out = parse_label_cell("governing law ; INSURANCE | rofr/rofo/rofn", LABELS, "None", SEPS, "row")
    assert out == {"Governing Law", "Insurance", "Rofr/Rofo/Rofn"}


def test_unknown_label_suggests_closest() -> None:
    with pytest.raises(LabelingError, match="Did you mean 'Non-Compete'"):
        parse_label_cell("Non Compete", LABELS, "None", SEPS, "row")


# --- sheet loading -----------------------------------------------------------

def _write_contract(tmp_path: Path, label_cells: list[str]) -> tuple[Path, Path]:
    clause_file = tmp_path / "k.clauses.jsonl"
    sheet = tmp_path / "k.labels.csv"
    clauses = [
        {"id": f"c{i:04d}", "text": f"clause {i}", "page": 1, "section_heading": None,
         "start_char": 0, "end_char": 1}
        for i in range(1, len(label_cells) + 1)
    ]
    clause_file.write_text("\n".join(json.dumps(c) for c in clauses), encoding="utf-8")
    with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["clause_id", "page", "section_heading", "text", "labels"])
        for c, cell in zip(clauses, label_cells):
            writer.writerow([c["id"], 1, "", "EDITED IN EXCEL", cell])
    return sheet, clause_file


def test_load_uses_jsonl_text_not_sheet_text(tmp_path: Path) -> None:
    sheet, clause_file = _write_contract(tmp_path, ["Insurance", "None"])
    texts, gold = load_labeled_contract(sheet, clause_file, LABELS, "None", SEPS)
    assert texts == ["clause 1", "clause 2"]
    assert gold == [{"Insurance"}, set()]


def test_load_rejects_unlabeled_row(tmp_path: Path) -> None:
    sheet, clause_file = _write_contract(tmp_path, ["Insurance", ""])
    with pytest.raises(LabelingError, match="blank"):
        load_labeled_contract(sheet, clause_file, LABELS, "None", SEPS)


# --- metrics -----------------------------------------------------------------

def test_perfect_predictions_score_one() -> None:
    gold = [{"Insurance"}, set(), {"Governing Law", "Non-Compete"}]
    m = multilabel_metrics(gold, gold, LABELS)
    assert m["micro_f1"] == 1.0
    assert m["macro_f1_present_labels"] == 1.0
    assert m["num_present_labels"] == 3


def test_false_positive_lowers_precision_only() -> None:
    gold = [{"Insurance"}, set()]
    pred = [{"Insurance"}, {"Governing Law"}]
    m = multilabel_metrics(gold, pred, LABELS)
    assert m["micro_recall"] == 1.0
    assert m["micro_precision"] == 0.5
