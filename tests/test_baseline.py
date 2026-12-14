"""Unit tests for Stage 2 TF-IDF + Logistic Regression baseline (src/baseline.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.baseline import (
    build_baseline_pipeline,
    evaluate_predictions,
    tune_per_label_thresholds,
)
from src.data_prep import load_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _sample_baseline_cfg() -> dict[str, Any]:
    """Load baseline config section from config.yaml with single-process n_jobs for unit tests."""
    cfg = dict(load_config(CONFIG_PATH)["baseline"])
    cfg["min_df"] = 1
    cfg["n_jobs"] = 1
    return cfg


def test_tune_per_label_thresholds_maximizes_f1_and_handles_zero_val_support() -> None:
    """Threshold tuner maximizes F1 per label and uses default on zero-support val classes."""
    labels = ["Governing Law", "Rare Clause"]
    y_val = np.array(
        [
            [1, 0],
            [1, 0],
            [0, 0],
            [0, 0],
        ],
        dtype=np.int64,
    )
    y_prob = np.array(
        [
            [0.85, 0.20],
            [0.72, 0.30],
            [0.60, 0.10],
            [0.15, 0.05],
        ],
        dtype=np.float64,
    )

    thresholds, val_f1s = tune_per_label_thresholds(
        y_true=y_val,
        y_prob=y_prob,
        label_list=labels,
        threshold_min=0.05,
        threshold_max=0.95,
        threshold_step=0.05,
        default_threshold=0.50,
    )

    # At 0.65 or 0.70, Governing Law has TP=2, FP=0, FN=0 -> F1=1.0 (at 0.50 FP=1 -> F1=0.8).
    assert 0.65 <= thresholds["Governing Law"] <= 0.70
    assert val_f1s["Governing Law"] == pytest.approx(1.0)
    # Zero validation positives for Rare Clause -> defaults to 0.50 and val_f1=0.0.
    assert thresholds["Rare Clause"] == pytest.approx(0.50)
    assert val_f1s["Rare Clause"] == pytest.approx(0.0)


def test_evaluate_predictions_handles_zero_support_classes_cleanly() -> None:
    """Zero-support test classes yield F1=0.0 without NaNs and accurate macro/micro F1."""
    labels = ["Class A", "Class B", "Zero Support Class"]
    y_test = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=np.int64,
    )
    y_prob = np.array(
        [
            [0.90, 0.10, 0.10],
            [0.20, 0.80, 0.10],
            [0.85, 0.75, 0.10],
            [0.10, 0.10, 0.10],
        ],
        dtype=np.float64,
    )
    thresholds = {
        "Class A": 0.50,
        "Class B": 0.50,
        "Zero Support Class": 0.50,
    }

    metrics = evaluate_predictions(y_test, y_prob, thresholds, labels)

    assert metrics["micro_f1"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert metrics["macro_f1_present_labels"] == pytest.approx(1.0)
    assert metrics["zero_support_test_labels"] == ["Zero Support Class"]
    assert metrics["per_label"]["Zero Support Class"]["f1"] == 0.0
    assert metrics["per_label"]["Zero Support Class"]["support"] == 0


def test_baseline_pipeline_fit_predict_and_reproducibility() -> None:
    """TF-IDF + OvR Logistic Regression fits, predicts probabilities, and is deterministic."""
    cfg = _sample_baseline_cfg()
    labels = ["Governing Law", "Cap On Liability", "None"]
    texts = [
        "This agreement shall be governed by the laws of New York.",
        "Governing law is the State of Delaware without conflict rules.",
        "Total liability shall not exceed fees paid in the prior twelve months.",
        "Liability cap is strictly limited to one hundred thousand dollars.",
        "All written notices must be delivered by certified mail.",
        "Section headings are for convenience of reference only.",
    ]
    y = np.array(
        [
            [1, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, 1],
        ],
        dtype=np.int64,
    )

    pipe_1 = build_baseline_pipeline(cfg, seed=42)
    pipe_2 = build_baseline_pipeline(cfg, seed=42)

    pipe_1.fit(texts, y)
    pipe_2.fit(texts, y)

    probs_1 = pipe_1.predict_proba(texts)
    probs_2 = pipe_2.predict_proba(texts)

    assert probs_1.shape == (len(texts), len(labels))
    assert np.allclose(probs_1, probs_2)
