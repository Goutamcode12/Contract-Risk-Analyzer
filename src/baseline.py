"""Stage 2: TF-IDF + One-vs-Rest Logistic Regression baseline for ContractGuard.

Trains a word 1-2 gram TF-IDF + class-balanced One-vs-Rest Logistic Regression
classifier on CUAD multi-label clauses, tunes per-label F1 thresholds on the
validation split, and evaluates macro-F1, micro-F1, and per-label F1 on test.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from src.data_prep import load_config, set_seed


def load_split_dataframe(parquet_path: Path) -> tuple[list[str], np.ndarray]:
    """Load texts and binary multi-hot label matrix from a prepared parquet split."""
    df = pd.read_parquet(parquet_path)
    texts = df["text"].astype(str).tolist()
    y_matrix = np.vstack(
        [np.asarray(vec, dtype=np.int64) for vec in df["multi_hot"].tolist()]
    )
    return texts, y_matrix


def load_label_list(label_map_path: Path) -> list[str]:
    """Load ordered label names from cuad_label_map.json."""
    with label_map_path.open("r", encoding="utf-8") as handle:
        label_map: dict[str, Any] = json.load(handle)
    return list(label_map["labels"])


def build_baseline_pipeline(baseline_cfg: Mapping[str, Any], seed: int) -> Pipeline:
    """Build TF-IDF (word 1-2 grams) + One-vs-Rest Logistic Regression pipeline."""
    ngram_range_raw = baseline_cfg["ngram_range"]
    vectorizer = TfidfVectorizer(
        analyzer=str(baseline_cfg["analyzer"]),
        ngram_range=(int(ngram_range_raw[0]), int(ngram_range_raw[1])),
        max_features=int(baseline_cfg["max_features"]),
        min_df=int(baseline_cfg["min_df"]),
        sublinear_tf=bool(baseline_cfg["sublinear_tf"]),
    )
    base_estimator = LogisticRegression(
        class_weight=str(baseline_cfg["class_weight"]),
        max_iter=int(baseline_cfg["max_iter"]),
        C=float(baseline_cfg["c_value"]),
        solver=str(baseline_cfg["solver"]),
        random_state=seed,
    )
    classifier = OneVsRestClassifier(
        base_estimator,
        n_jobs=int(baseline_cfg["n_jobs"]),
    )
    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("clf", classifier),
        ]
    )


def tune_per_label_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    label_list: Sequence[str],
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
    default_threshold: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Tune one probability threshold per label on validation data to maximize F1."""
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"Shape mismatch: y_true={y_true.shape}, y_prob={y_prob.shape}."
        )
    if y_true.shape[1] != len(label_list):
        raise ValueError(
            f"Label count mismatch: {y_true.shape[1]} columns vs {len(label_list)} labels."
        )

    candidates = np.round(
        np.arange(threshold_min, threshold_max + threshold_step * 0.5, threshold_step),
        4,
    )
    best_thresholds: dict[str, float] = {}
    best_val_f1s: dict[str, float] = {}

    for col_idx, label in enumerate(label_list):
        target = y_true[:, col_idx]
        probs = y_prob[:, col_idx]

        if int(target.sum()) == 0:
            best_thresholds[label] = float(default_threshold)
            best_val_f1s[label] = 0.0
            continue

        # Vectorized evaluation across all candidate thresholds for this label.
        preds = probs[:, None] >= candidates[None, :]
        tp = np.sum(preds & (target[:, None] == 1), axis=0)
        fp = np.sum(preds & (target[:, None] == 0), axis=0)
        fn = np.sum((~preds) & (target[:, None] == 1), axis=0)
        denom = 2 * tp + fp + fn
        f1_scores = np.where(denom > 0, (2.0 * tp) / denom, 0.0)

        max_f1 = float(np.max(f1_scores))
        tied_indices = np.where(np.isclose(f1_scores, max_f1, atol=1e-12))[0]
        # Break exact ties by preferring the threshold closest to default_threshold.
        closest_idx = int(
            tied_indices[
                np.argmin(np.abs(candidates[tied_indices] - default_threshold))
            ]
        )
        best_thresholds[label] = float(candidates[closest_idx])
        best_val_f1s[label] = round(max_f1, 6)

    return best_thresholds, best_val_f1s


def apply_thresholds(
    y_prob: np.ndarray,
    thresholds: Mapping[str, float],
    label_list: Sequence[str],
) -> np.ndarray:
    """Convert probability matrix into binary predictions using per-label thresholds."""
    threshold_vec = np.asarray(
        [float(thresholds[label]) for label in label_list], dtype=np.float64
    )
    return (y_prob >= threshold_vec[None, :]).astype(np.int64)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Mapping[str, float],
    label_list: Sequence[str],
    val_f1s: Mapping[str, float] | None = None,
    val_supports: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute micro-F1, macro-F1, and per-label metrics with zero_division=0."""
    y_pred = apply_thresholds(y_prob, thresholds, label_list)

    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    per_label_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_label_prec = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_label_rec = recall_score(y_true, y_pred, average=None, zero_division=0)
    supports = np.sum(y_true, axis=0)

    present_mask = supports > 0
    macro_f1_present = (
        float(np.mean(per_label_f1[present_mask])) if np.any(present_mask) else 0.0
    )
    zero_support_labels = [
        label_list[idx] for idx, sup in enumerate(supports) if int(sup) == 0
    ]

    per_label: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(label_list):
        entry: dict[str, Any] = {
            "f1": round(float(per_label_f1[idx]), 6),
            "precision": round(float(per_label_prec[idx]), 6),
            "recall": round(float(per_label_rec[idx]), 6),
            "support": int(supports[idx]),
            "threshold": round(float(thresholds[label]), 4),
        }
        if val_f1s is not None:
            entry["val_f1"] = round(float(val_f1s.get(label, 0.0)), 6)
        if val_supports is not None:
            entry["val_support"] = int(val_supports.get(label, 0))
        per_label[label] = entry

    return {
        "micro_f1": round(micro_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "macro_f1_present_labels": round(macro_f1_present, 6),
        "num_labels": len(label_list),
        "num_present_test_labels": int(np.sum(present_mask)),
        "zero_support_test_labels": zero_support_labels,
        "thresholds": {k: round(float(v), 4) for k, v in thresholds.items()},
        "per_label": per_label,
    }


def run_baseline(config_path: Path) -> dict[str, Any]:
    """Train TF-IDF + Logistic Regression baseline, tune thresholds, and save metrics."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    paths = cfg["resolved_paths"]
    baseline_cfg = cfg["baseline"]

    label_list = load_label_list(Path(paths["cuad_label_map_json"]))
    x_train, y_train = load_split_dataframe(Path(paths["cuad_train_parquet"]))
    x_val, y_val = load_split_dataframe(Path(paths["cuad_val_parquet"]))
    x_test, y_test = load_split_dataframe(Path(paths["cuad_test_parquet"]))

    pipeline = build_baseline_pipeline(baseline_cfg, seed=seed)
    pipeline.fit(x_train, y_train)

    val_probs = np.asarray(pipeline.predict_proba(x_val), dtype=np.float64)
    test_probs = np.asarray(pipeline.predict_proba(x_test), dtype=np.float64)

    thresholds, val_f1s = tune_per_label_thresholds(
        y_true=y_val,
        y_prob=val_probs,
        label_list=label_list,
        threshold_min=float(baseline_cfg["threshold_min"]),
        threshold_max=float(baseline_cfg["threshold_max"]),
        threshold_step=float(baseline_cfg["threshold_step"]),
        default_threshold=float(baseline_cfg["default_threshold"]),
    )

    val_supports = {
        label: int(np.sum(y_val[:, idx])) for idx, label in enumerate(label_list)
    }

    metrics = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs,
        thresholds=thresholds,
        label_list=label_list,
        val_f1s=val_f1s,
        val_supports=val_supports,
    )
    metrics["model_name"] = "tfidf_logreg_ovr_balanced"
    metrics["seed"] = seed
    metrics["split_sizes"] = {
        "train": len(x_train),
        "val": len(x_val),
        "test": len(x_test),
    }

    metrics_path = Path(paths["baseline_metrics_json"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    model_path = Path(paths["baseline_model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "thresholds": thresholds,
            "label_list": label_list,
        },
        model_path,
    )

    print("=== Stage 2 Baseline Test Results (TF-IDF + OvR Logistic Regression) ===")
    print(f"Micro-F1: {metrics['micro_f1']:.4f}")
    print(f"Macro-F1 (all {metrics['num_labels']} labels, zero_division=0): {metrics['macro_f1']:.4f}")
    print(
        f"Macro-F1 (present {metrics['num_present_test_labels']} test labels): "
        f"{metrics['macro_f1_present_labels']:.4f}"
    )
    print(f"Zero-support test labels: {metrics['zero_support_test_labels']}")
    print("\nPer-label Test F1 (support | tuned threshold):")
    for label in label_list:
        info = metrics["per_label"][label]
        print(
            f"  {label}: F1={info['f1']:.4f} "
            f"(P={info['precision']:.4f}, R={info['recall']:.4f}, "
            f"support={info['support']}, thr={info['threshold']:.2f})"
        )

    return metrics


def main() -> None:
    """CLI entrypoint for Stage 2 baseline training and evaluation."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Train and evaluate TF-IDF baseline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    run_baseline(args.config)


if __name__ == "__main__":
    main()
