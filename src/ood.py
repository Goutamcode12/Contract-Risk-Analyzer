"""Out-of-distribution (OOD) evaluation for ContractGuard.

Measures how well the clause classifier transfers to contracts unlike CUAD,
without fabricating anything:

Phase 1 - ``cuad-baseline``
    Score the model on the held-out CUAD *test* contracts at **clause level**
    (the same granularity the real pipeline uses). Gold labels come
    automatically from CUAD's expert answer spans: a segmented clause gets a
    label if it overlaps a gold span for that label. This is the fair
    in-distribution reference point - the 0.885 span-level test F1 is NOT
    directly comparable to clause-level OOD numbers.

Phase 2 - ``guide`` / ``prepare`` / ``evaluate``
    Real non-CUAD contract PDFs are segmented by the pipeline and exported to a
    labeling sheet. A human labels every clause *blind* (no model predictions in
    the sheet) using CUAD's official category definitions. Blank cells are
    rejected, so an unlabeled clause can never silently count as "None".
    ``evaluate`` then scores the model on those human labels and reports the
    gap against Phase 1.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.baseline import load_label_list
from src.data_prep import extract_clause_type
from src.ingest import IngestedDocument, TextBlock, ingest_pdf, load_config
from src.segment import Clause, Segmenter

SHEET_COLUMNS = ["clause_id", "page", "section_heading", "text", "labels"]
_DETAILS_RE = re.compile(r"Details:\s*(.*)$", re.DOTALL)


class LabelingError(ValueError):
    """Raised when a labeling sheet is incomplete or contains invalid labels."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def document_from_text(text: str, source: str = "text") -> IngestedDocument:
    """Wrap raw text as a single-page document so it can be segmented."""
    block = TextBlock(
        page=1, text=text, start_char=0, end_char=len(text), possibly_scanned=False
    )
    return IngestedDocument(
        source_path=source, full_text=text, blocks=[block], num_pages=1, scanned_pages=[]
    )


def gold_labels_for_segments(
    clauses: Sequence[Clause],
    spans: Sequence[tuple[str, int, int]],
    min_overlap_chars: int,
) -> list[set[str]]:
    """Assign CUAD gold labels to segmented clauses by character overlap.

    A clause receives label L if some gold span for L overlaps it by at least
    ``min_overlap_chars`` characters, or - for spans shorter than that (e.g. a
    date) - if the clause contains the whole span.
    """
    assigned: list[set[str]] = []
    for clause in clauses:
        labels: set[str] = set()
        for label, start, end in spans:
            if end <= start:
                continue
            overlap = min(clause.end_char, end) - max(clause.start_char, start)
            if overlap <= 0:
                continue
            if overlap >= min(min_overlap_chars, end - start):
                labels.add(label)
        assigned.append(labels)
    return assigned


def multilabel_metrics(
    gold: Sequence[set[str]],
    pred: Sequence[set[str]],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Micro / macro precision-recall-F1 over clause types (None excluded).

    ``macro_f1_present_labels`` averages only labels that occur in the gold
    data, so labels absent from a small OOD set do not drag the mean to zero.
    """
    if len(gold) != len(pred):
        raise ValueError(f"gold ({len(gold)}) and pred ({len(pred)}) length mismatch")
    index = {label: j for j, label in enumerate(labels)}
    y_true = np.zeros((len(gold), len(labels)), dtype=np.int64)
    y_pred = np.zeros((len(pred), len(labels)), dtype=np.int64)
    for i, (g_set, p_set) in enumerate(zip(gold, pred)):
        for label in g_set:
            y_true[i, index[label]] = 1
        for label in p_set:
            if label in index:
                y_pred[i, index[label]] = 1

    micro_p, micro_r, micro_f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    present = [j for j in range(len(labels)) if support[j] > 0]
    per_label = {
        labels[j]: {
            "precision": round(float(p[j]), 6),
            "recall": round(float(r[j]), 6),
            "f1": round(float(f[j]), 6),
            "support": int(support[j]),
            "predicted": int(y_pred[:, j].sum()),
        }
        for j in range(len(labels))
    }
    return {
        "num_clauses": int(len(gold)),
        "num_clauses_with_gold_label": int((y_true.sum(axis=1) > 0).sum()),
        "num_gold_labels": int(y_true.sum()),
        "num_predicted_labels": int(y_pred.sum()),
        "micro_precision": round(float(micro_p), 6),
        "micro_recall": round(float(micro_r), 6),
        "micro_f1": round(float(micro_f), 6),
        "macro_f1_present_labels": round(float(np.mean(f[present])), 6) if present else 0.0,
        "num_present_labels": len(present),
        "per_label": per_label,
    }


def _clause_types(cfg: dict[str, Any]) -> list[str]:
    """The 41 CUAD clause types (label list minus the None class)."""
    none_label = cfg["data_prep"]["none_label"]
    labels = load_label_list(Path(cfg["resolved_paths"]["cuad_label_map_json"]))
    return [label for label in labels if label != none_label]


def _predicted_sets(classifier: Any, texts: list[str], none_label: str) -> list[set[str]]:
    """Run the classifier and return predicted clause-type sets (None dropped)."""
    if not texts:
        return []
    return [
        {label for label, _ in pred.labels if label != none_label}
        for pred in classifier.predict(texts)
    ]


# ---------------------------------------------------------------------------
# Phase 1: CUAD test contracts at clause level
# ---------------------------------------------------------------------------

def load_cuad_test_spans(cfg: dict[str, Any]) -> dict[tuple[str, str], list[tuple[str, int, int]]]:
    """Return {(contract_title, context): [(label, start, end), ...]} for test contracts.

    Only contracts in the by-contract ``cuad_test.parquet`` split are included,
    so none of them were seen in training.
    """
    from datasets import load_dataset

    prep = cfg["data_prep"]
    test_ids = set(
        pd.read_parquet(cfg["resolved_paths"]["cuad_test_parquet"])["contract_id"].astype(str)
    )
    dataset = load_dataset(prep["cuad_dataset_name"], trust_remote_code=bool(prep["cuad_trust_remote_code"]))

    spans: dict[tuple[str, str], set[tuple[str, int, int]]] = defaultdict(set)
    for split_name in dataset:
        for row in dataset[split_name]:
            title = str(row["title"]).strip()
            if title not in test_ids:
                continue
            context = row.get("context") or ""
            key = (title, context)
            spans.setdefault(key, set())
            label = extract_clause_type(str(row["question"]), prep["question_label_patterns"])
            answers = row.get("answers") or {}
            for text, start in zip(answers.get("text") or [], answers.get("answer_start") or []):
                start = int(start)
                if start >= 0 and str(text).strip():
                    spans[key].add((label, start, start + len(str(text))))
    return {key: sorted(value) for key, value in spans.items()}


def run_cuad_segment_baseline(
    cfg: dict[str, Any],
    classifier: Any,
    segmenter: Segmenter,
    max_contracts: int | None = None,
) -> dict[str, Any]:
    """Phase 1: clause-level metrics on held-out CUAD test contracts."""
    min_overlap = int(cfg["ood"]["gold_min_overlap_chars"])
    none_label = cfg["data_prep"]["none_label"]
    labels = _clause_types(cfg)

    items = sorted(load_cuad_test_spans(cfg).items())
    if max_contracts is not None:
        items = items[:max_contracts]

    all_gold: list[set[str]] = []
    all_pred: list[set[str]] = []
    spans_total = 0
    spans_unmapped = 0
    for (title, context), spans in items:
        clauses = segmenter.segment(document_from_text(context, title))
        gold = gold_labels_for_segments(clauses, spans, min_overlap)
        pred = _predicted_sets(classifier, [c.text for c in clauses], none_label)
        all_gold.extend(gold)
        all_pred.extend(pred)
        # Diagnostic: gold spans that no clause picked up (segmentation loss).
        for label, start, end in spans:
            spans_total += 1
            hit = any(
                label in g
                and min(c.end_char, end) - max(c.start_char, start) > 0
                for c, g in zip(clauses, gold)
            )
            spans_unmapped += 0 if hit else 1

    metrics = multilabel_metrics(all_gold, all_pred, labels)
    metrics.update(
        {
            "phase": "cuad_test_clause_level",
            "num_contracts": len({title for (title, _), _ in items}),
            "gold_spans_total": spans_total,
            "gold_spans_not_mapped_to_any_clause": spans_unmapped,
            "gold_min_overlap_chars": min_overlap,
            "model": cfg["training"]["active_model"],
        }
    )
    return metrics


# ---------------------------------------------------------------------------
# Phase 2: human-labeled OOD contracts
# ---------------------------------------------------------------------------

def write_labeling_guide(cfg: dict[str, Any], out_path: Path) -> Path:
    """Write a labeling guide with CUAD's official definition of each clause type."""
    from datasets import load_dataset

    prep = cfg["data_prep"]
    dataset = load_dataset(prep["cuad_dataset_name"], split="test", trust_remote_code=bool(prep["cuad_trust_remote_code"]))
    definitions: dict[str, str] = {}
    for question in set(dataset["question"]):
        label = extract_clause_type(question, prep["question_label_patterns"])
        match = _DETAILS_RE.search(question)
        definitions[label] = " ".join(match.group(1).split()) if match else ""

    none_marker = cfg["ood"]["none_marker"]
    lines = [
        "# OOD labeling guide",
        "",
        "Label every row of each `*.labels.csv` sheet in `data/ood/labels/`.",
        "",
        "## Rules (these keep the result honest)",
        "",
        "1. **Label blind.** Do not run ContractGuard on a contract before you have",
        "   finished labeling it. The sheet deliberately contains no model output.",
        "2. In the `labels` column write **every** clause type that applies, using the",
        "   exact names below, separated by `;` (e.g. `Governing Law; Insurance`).",
        f"3. If a clause is none of these types, write `{none_marker}`. **Never leave a",
        "   cell blank** - blank rows are rejected, not counted as correct.",
        "4. Do not edit the `clause_id` or `text` columns and do not delete rows.",
        "5. Follow the CUAD definition: a clause gets a type if it contains text a",
        "   lawyer would highlight for that category, even if only part of the clause.",
        "",
        "## The 41 clause types (official CUAD definitions)",
        "",
        "| Clause type | Definition |",
        "|---|---|",
    ]
    for label in _clause_types(cfg):
        lines.append(f"| {label} | {definitions.get(label, '').replace('|', '/')} |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def prepare_for_labeling(cfg: dict[str, Any], segmenter: Segmenter) -> list[Path]:
    """Segment each OOD PDF and write a blank labeling sheet + clause text file.

    Never overwrites an existing sheet, so labeling work cannot be lost.
    """
    raw_dir = Path(cfg["resolved_paths"]["ood_raw_dir"])
    labels_dir = Path(cfg["resolved_paths"]["ood_labels_dir"])
    labels_dir.mkdir(parents=True, exist_ok=True)
    ingest_cfg = cfg["ingest"]
    written: list[Path] = []

    for pdf in sorted(raw_dir.glob("*.pdf")):
        sheet = labels_dir / f"{pdf.stem}.labels.csv"
        clause_file = labels_dir / f"{pdf.stem}.clauses.jsonl"
        if sheet.exists():
            print(f"  skip {sheet.name}: already exists (not overwriting your labels)")
            continue
        doc = ingest_pdf(
            pdf,
            min_page_chars=int(ingest_cfg["min_page_chars"]),
            block_separator=str(ingest_cfg["block_separator"]),
            emit_warnings=False,
        )
        clauses = segmenter.segment(doc)
        with clause_file.open("w", encoding="utf-8") as handle:
            for clause in clauses:
                handle.write(json.dumps(asdict(clause), ensure_ascii=False) + "\n")
        with sheet.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
            writer.writeheader()
            for clause in clauses:
                writer.writerow(
                    {
                        "clause_id": clause.id,
                        "page": clause.page,
                        "section_heading": clause.section_heading or "",
                        "text": clause.text,
                        "labels": "",
                    }
                )
        print(f"  wrote {sheet.name}: {len(clauses)} clauses to label")
        written.append(sheet)
    return written


def _read_sheet_rows(sheet: Path) -> list[dict[str, str]]:
    """Read a labeling sheet, tolerating Excel re-saves (encoding/delimiter)."""
    raw = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            raw = sheet.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if raw is None:
        raise LabelingError(f"{sheet.name}: could not decode file")
    header = raw.splitlines()[0] if raw else ""
    delimiter = ";" if header.count(";") > header.count(",") else ","
    return list(csv.DictReader(raw.splitlines(), delimiter=delimiter))


def parse_label_cell(
    cell: str,
    valid_labels: Sequence[str],
    none_marker: str,
    separators: Sequence[str],
    where: str,
) -> set[str]:
    """Parse one `labels` cell into a set of canonical clause types.

    Raises:
        LabelingError: if the cell is blank, mixes None with types, or contains
            an unknown label (with a closest-match suggestion).
    """
    text = (cell or "").strip()
    if not text:
        raise LabelingError(
            f"{where}: label cell is blank. Write '{none_marker}' if the clause is none of the types."
        )
    pattern = "|".join(re.escape(sep) for sep in separators)
    parts = [p.strip() for p in re.split(pattern, text) if p.strip()]
    canonical = {label.lower(): label for label in valid_labels}

    if any(p.lower() == none_marker.lower() for p in parts):
        if len(parts) > 1:
            raise LabelingError(f"{where}: '{none_marker}' cannot be combined with other labels: {text!r}")
        return set()

    labels: set[str] = set()
    for part in parts:
        match = canonical.get(part.lower())
        if match is None:
            close = difflib.get_close_matches(part, valid_labels, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise LabelingError(f"{where}: unknown label {part!r}.{hint}")
        labels.add(match)
    return labels


def load_labeled_contract(
    sheet: Path,
    clause_file: Path,
    valid_labels: Sequence[str],
    none_marker: str,
    separators: Sequence[str],
) -> tuple[list[str], list[set[str]]]:
    """Load (texts, gold label sets) for one labeled contract.

    Clause text is read from the generated ``.clauses.jsonl`` (not the sheet),
    so an Excel re-save cannot alter what the model is scored on.
    """
    clauses = [json.loads(line) for line in clause_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    text_by_id = {c["id"]: c["text"] for c in clauses}
    rows = _read_sheet_rows(sheet)
    gold_by_id: dict[str, set[str]] = {}
    for row in rows:
        cid = (row.get("clause_id") or "").strip()
        if cid not in text_by_id:
            raise LabelingError(f"{sheet.name}: unknown clause_id {cid!r}")
        gold_by_id[cid] = parse_label_cell(
            row.get("labels", ""), valid_labels, none_marker, separators, f"{sheet.name} {cid}"
        )
    missing = [cid for cid in text_by_id if cid not in gold_by_id]
    if missing:
        raise LabelingError(f"{sheet.name}: rows missing for clauses {missing[:5]} (do not delete rows)")
    ordered = [c["id"] for c in clauses]
    return [text_by_id[cid] for cid in ordered], [gold_by_id[cid] for cid in ordered]


def run_ood_evaluation(cfg: dict[str, Any], classifier: Any) -> dict[str, Any]:
    """Phase 2: score the model on every fully labeled OOD contract."""
    labels_dir = Path(cfg["resolved_paths"]["ood_labels_dir"])
    ood_cfg = cfg["ood"]
    none_label = cfg["data_prep"]["none_label"]
    valid = _clause_types(cfg)

    sheets = sorted(labels_dir.glob("*.labels.csv"))
    if not sheets:
        raise FileNotFoundError(f"No labeling sheets in {labels_dir}. Run `prepare` first.")

    all_gold: list[set[str]] = []
    all_pred: list[set[str]] = []
    per_contract: list[dict[str, Any]] = []
    for sheet in sheets:
        stem = sheet.name[: -len(".labels.csv")]
        texts, gold = load_labeled_contract(
            sheet,
            labels_dir / f"{stem}.clauses.jsonl",
            valid,
            ood_cfg["none_marker"],
            ood_cfg["label_separators"],
        )
        pred = _predicted_sets(classifier, texts, none_label)
        contract_metrics = multilabel_metrics(gold, pred, valid)
        per_contract.append(
            {
                "contract": stem,
                "num_clauses": contract_metrics["num_clauses"],
                "num_gold_labels": contract_metrics["num_gold_labels"],
                "micro_f1": contract_metrics["micro_f1"],
                "micro_precision": contract_metrics["micro_precision"],
                "micro_recall": contract_metrics["micro_recall"],
            }
        )
        all_gold.extend(gold)
        all_pred.extend(pred)

    metrics = multilabel_metrics(all_gold, all_pred, valid)
    metrics.update(
        {
            "phase": "ood_clause_level",
            "num_contracts": len(sheets),
            "per_contract": per_contract,
            "model": cfg["training"]["active_model"],
        }
    )
    baseline_path = Path(cfg["resolved_paths"]["cuad_segment_metrics_json"])
    if baseline_path.exists():
        base = json.loads(baseline_path.read_text(encoding="utf-8"))
        metrics["comparison_vs_cuad_clause_level"] = {
            key: {
                "cuad_test": base[key],
                "ood": metrics[key],
                "delta": round(metrics[key] - base[key], 6),
            }
            for key in ("micro_f1", "micro_precision", "micro_recall", "macro_f1_present_labels")
        }
    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _print_summary(title: str, metrics: dict[str, Any]) -> None:
    print(f"=== {title} ===")
    print(f"contracts: {metrics.get('num_contracts')} | clauses: {metrics['num_clauses']} "
          f"| gold labels: {metrics['num_gold_labels']}")
    print(f"micro P/R/F1: {metrics['micro_precision']:.3f} / {metrics['micro_recall']:.3f} "
          f"/ {metrics['micro_f1']:.3f}")
    print(f"macro F1 (present labels, n={metrics['num_present_labels']}): "
          f"{metrics['macro_f1_present_labels']:.3f}")


def main() -> None:
    """CLI: cuad-baseline | guide | prepare | evaluate."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="OOD evaluation for ContractGuard.")
    parser.add_argument("command", choices=["cuad-baseline", "guide", "prepare", "evaluate"])
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--max-contracts", type=int, default=None,
                        help="cuad-baseline only: limit contracts (quick check; not for reporting)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["resolved_paths"]
    segmenter = Segmenter(cfg["segment"])

    if args.command == "guide":
        out = write_labeling_guide(cfg, Path(paths["ood_labeling_guide_md"]))
        print(f"wrote {out}")
        return
    if args.command == "prepare":
        written = prepare_for_labeling(cfg, segmenter)
        print(f"{len(written)} new sheet(s) in {paths['ood_labels_dir']}")
        return

    from src.predict import ClauseClassifier

    classifier = ClauseClassifier.from_config(args.config)
    if args.command == "cuad-baseline":
        metrics = run_cuad_segment_baseline(cfg, classifier, segmenter, args.max_contracts)
        out = Path(paths["cuad_segment_metrics_json"])
        if args.max_contracts is not None:
            out = out.with_name(out.stem + f"_first{args.max_contracts}.json")
        _print_summary("CUAD test, clause level", metrics)
        print(f"gold spans not mapped to any clause: "
              f"{metrics['gold_spans_not_mapped_to_any_clause']}/{metrics['gold_spans_total']}")
    else:
        metrics = run_ood_evaluation(cfg, classifier)
        out = Path(paths["ood_metrics_json"])
        _print_summary("OOD contracts, clause level", metrics)
        for key, row in metrics.get("comparison_vs_cuad_clause_level", {}).items():
            print(f"  {key:26} CUAD {row['cuad_test']:.3f} -> OOD {row['ood']:.3f} (delta {row['delta']:+.3f})")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
