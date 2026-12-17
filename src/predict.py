"""Clause classifier inference wrapper for ContractGuard.

Loads a fine-tuned transformer checkpoint (Legal-BERT or DeBERTa) plus its tuned
per-label thresholds and classifies arbitrary clause text. Reuses the exact
sliding-window + max-pool inference used during Stage 4 evaluation, so a clause
scored here matches how the model was measured.

Example:
    clf = ClauseClassifier.from_config(Path("config.yaml"))
    for pred in clf.predict(["The Employee shall not compete for 24 months."]):
        print(pred.labels)  # [('Non-Compete', 0.91), ...]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.baseline import apply_thresholds, load_label_list
from src.ingest import load_config
from src.train import (
    SlidingWindowDataset,
    build_sliding_windows,
    collate_window_batch,
    predict_clause_probabilities,
)


@dataclass
class ClausePrediction:
    """Classifier output for one clause.

    Attributes:
        labels: (label, probability) pairs that cleared their tuned threshold,
            sorted by probability descending. Empty if nothing fired.
        probabilities: Full {label: probability} map for every clause type.
    """

    labels: list[tuple[str, float]] = field(default_factory=list)
    probabilities: dict[str, float] = field(default_factory=dict)

    @property
    def top_label(self) -> str | None:
        """The highest-probability label that cleared threshold, or None."""
        return self.labels[0][0] if self.labels else None


class ClauseClassifier:
    """Fine-tuned multi-label clause classifier with per-label thresholds."""

    def __init__(
        self,
        ckpt_dir: Path,
        label_list: list[str],
        max_length: int,
        stride: int,
        batch_size: int,
        device: torch.device | None = None,
    ) -> None:
        """Load tokenizer, model and thresholds from a checkpoint directory."""
        ckpt_dir = Path(ckpt_dir)
        thresholds_file = ckpt_dir / "thresholds.json"
        if not thresholds_file.exists():
            raise FileNotFoundError(
                f"Missing thresholds.json in checkpoint directory: {ckpt_dir}"
            )
        with thresholds_file.open("r", encoding="utf-8") as handle:
            self.thresholds: dict[str, float] = json.load(handle)["thresholds"]

        self.label_list = list(label_list)
        self.max_length = int(max_length)
        self.stride = int(stride)
        self.batch_size = int(batch_size)
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
        self.model.to(self.device)
        self.model.eval()

        pad_id = self.tokenizer.pad_token_id
        self._collate = partial(
            collate_window_batch, pad_token_id=pad_id if pad_id is not None else 0
        )

    @classmethod
    def from_config(
        cls, config_path: Path, model_key: str | None = None
    ) -> "ClauseClassifier":
        """Build a classifier from config.yaml.

        Args:
            config_path: Path to config.yaml.
            model_key: "legal_bert" or "deberta". Defaults to
                ``training.active_model`` in the config.
        """
        cfg = load_config(config_path)
        key = model_key or cfg["training"]["active_model"]
        paths = cfg["resolved_paths"]
        label_list = load_label_list(Path(paths["cuad_label_map_json"]))
        return cls(
            ckpt_dir=Path(paths[f"{key}_dir"]),
            label_list=label_list,
            max_length=int(cfg["training"]["max_length"]),
            stride=int(cfg["training"]["stride"]),
            batch_size=int(cfg["training"]["eval_batch_size"]),
        )

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return a [len(texts), num_labels] probability matrix."""
        if not texts:
            return np.zeros((0, len(self.label_list)), dtype=np.float64)
        windows = build_sliding_windows(
            texts, self.tokenizer, max_length=self.max_length, stride=self.stride
        )
        loader = DataLoader(
            SlidingWindowDataset(windows),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self._collate,
        )
        return predict_clause_probabilities(
            model=self.model,
            loader=loader,
            num_examples=len(texts),
            device=self.device,
            use_fp16=False,
        )

    def predict(self, texts: list[str]) -> list[ClausePrediction]:
        """Classify texts into :class:`ClausePrediction` objects."""
        probs = self.predict_proba(texts)
        preds = apply_thresholds(probs, self.thresholds, self.label_list)
        results: list[ClausePrediction] = []
        for row_probs, row_preds in zip(probs, preds):
            prob_map = {
                label: round(float(p), 6)
                for label, p in zip(self.label_list, row_probs)
            }
            fired = sorted(
                (
                    (label, prob_map[label])
                    for label, hit in zip(self.label_list, row_preds)
                    if hit
                ),
                key=lambda pair: pair[1],
                reverse=True,
            )
            results.append(
                ClausePrediction(labels=fired, probabilities=prob_map)
            )
        return results


def main() -> None:
    """CLI: classify a clause typed on the command line, or clauses from a PDF."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Classify contract clauses.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="A single clause to classify")
    group.add_argument("--pdf", type=Path, help="Classify every clause in a PDF")
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--model", default=None, help="legal_bert | deberta")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()

    clf = ClauseClassifier.from_config(args.config, model_key=args.model)

    if args.text:
        pred = clf.predict([args.text])[0]
        print(f"Clause: {args.text[:100]!r}")
        if pred.labels:
            for label, prob in pred.labels:
                print(f"  {label:<36} {prob:.3f}")
        else:
            top = sorted(pred.probabilities.items(), key=lambda x: x[1], reverse=True)[:3]
            print("  (no label cleared its threshold; top raw probabilities:)")
            for label, prob in top:
                print(f"  {label:<36} {prob:.3f}")
        return

    # PDF mode.
    from src.segment import segment_pdf

    clauses = segment_pdf(args.pdf, args.config)
    preds = clf.predict([c.text for c in clauses])
    print(f"=== {Path(args.pdf).name}: {len(clauses)} clauses ===")
    shown = 0
    for clause, pred in zip(clauses, preds):
        if not pred.labels:
            continue
        labels = ", ".join(f"{lab} ({p:.2f})" for lab, p in pred.labels[:3])
        print(f"[{clause.id}] p{clause.page}: {labels}")
        shown += 1
        if shown >= args.limit:
            break


if __name__ == "__main__":
    main()
