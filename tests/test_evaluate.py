"""Unit tests for Stage 4 evaluation and error analysis (src/evaluate.py)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.baseline import build_baseline_pipeline
from src.data_prep import load_config
from src.evaluate import (
    build_rare_labels_table,
    collect_error_samples,
    compute_top_confusions,
    run_evaluation,
)
from tests.test_train import _create_tiny_bert_and_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def test_compute_top_confusions_counts_and_ranks() -> None:
    """Confusion analyzer counts missed-true vs false-positive pairs in rank order."""
    labels = ["Effective Date", "Agreement Date", "Governing Law"]
    y_true = np.array(
        [
            [1, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.int64,
    )
    y_pred = np.array(
        [
            [0, 1, 0],  # Effective Date -> Agreement Date (1)
            [0, 1, 0],  # Effective Date -> Agreement Date (2)
            [1, 0, 0],  # Agreement Date -> Effective Date (1)
            [0, 0, 1],  # exact match
        ],
        dtype=np.int64,
    )

    top = compute_top_confusions(y_true, y_pred, labels, top_k=10)
    assert len(top) == 2
    assert top[0] == {
        "rank": 1,
        "true_label": "Effective Date",
        "predicted_label": "Agreement Date",
        "count": 2,
    }
    assert top[1] == {
        "rank": 2,
        "true_label": "Agreement Date",
        "predicted_label": "Effective Date",
        "count": 1,
    }


def test_collect_error_samples_returns_requested_count_and_fields() -> None:
    """Error sampler picks misclassified examples up to num_samples with full metadata."""
    labels = ["Governing Law", "Cap On Liability", "None"]
    rows = []
    y_true_list = []
    y_pred_list = []
    y_prob_list = []
    for idx in range(10):
        rows.append({"contract_id": f"C_{idx}", "text": f"Sample clause {idx}."})
        y_true_list.append([1, 0, 0])
        # Make first 6 wrong, last 4 right.
        if idx < 6:
            y_pred_list.append([0, 1, 0])
            y_prob_list.append([0.30, 0.80, 0.10])
        else:
            y_pred_list.append([1, 0, 0])
            y_prob_list.append([0.90, 0.10, 0.05])

    samples = collect_error_samples(
        df_test=pd.DataFrame(rows),
        y_true=np.asarray(y_true_list, dtype=np.int64),
        y_prob=np.asarray(y_prob_list, dtype=np.float64),
        y_pred=np.asarray(y_pred_list, dtype=np.int64),
        label_list=labels,
        num_samples=4,
        seed=42,
    )

    assert len(samples) == 4
    for item in samples:
        assert item["true_labels"] == ["Governing Law"]
        assert item["predicted_labels"] == ["Cap On Liability"]
        assert item["error_type"] == "label_confusion"
        assert set(item["top_probabilities"].keys()) == set(labels)


def test_build_rare_labels_table_filters_below_threshold() -> None:
    """Rare-labels table includes only labels with train_support < rare_threshold."""
    labels = ["Common", "Rare A", "Rare B"]
    evaluated = {
        "baseline": {
            "metrics": {
                "per_label": {
                    "Common": {"f1": 0.90, "precision": 0.90, "recall": 0.90},
                    "Rare A": {"f1": 0.40, "precision": 0.50, "recall": 0.33},
                    "Rare B": {"f1": 0.00, "precision": 0.00, "recall": 0.00},
                }
            }
        }
    }
    rare_df = build_rare_labels_table(
        evaluated_models=evaluated,
        train_counts={"Common": 150, "Rare A": 22, "Rare B": 18},
        test_counts={"Common": 30, "Rare A": 4, "Rare B": 0},
        label_list=labels,
        rare_threshold=30,
    )
    assert rare_df["label"].tolist() == ["Rare A", "Rare B"]
    assert rare_df["baseline_f1"].tolist() == [0.40, 0.00]


def test_run_evaluation_end_to_end_with_baseline_and_tiny_transformer(
    tmp_path: Path,
) -> None:
    """run_evaluation compares baseline + transformer, saves CSVs, JSONs, and PNG charts."""
    labels = ["Governing Law", "Rare Clause", "None"]
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    train_rows = [
        {
            "contract_id": "C1",
            "text": "governed law delaware agreement",
            "labels": ["Governing Law"],
            "label_ids": [0],
            "multi_hot": [1, 0, 0],
            "is_negative": False,
            "char_start": 0,
        },
        {
            "contract_id": "C2",
            "text": "cap liability fees paid",
            "labels": ["Rare Clause"],
            "label_ids": [1],
            "multi_hot": [0, 1, 0],
            "is_negative": False,
            "char_start": 0,
        },
        {
            "contract_id": "C3",
            "text": "notice clause contract agreement",
            "labels": ["None"],
            "label_ids": [2],
            "multi_hot": [0, 0, 1],
            "is_negative": True,
            "char_start": 0,
        },
    ]
    # Intentionally repeat/invert text on test so wrong predictions exist for error_analysis.
    test_rows = [
        {
            "contract_id": "T1",
            "text": "governed law delaware agreement",
            "labels": ["Governing Law"],
            "label_ids": [0],
            "multi_hot": [1, 0, 0],
            "is_negative": False,
            "char_start": 0,
        },
        {
            "contract_id": "T2",
            "text": "governed law delaware notice",
            "labels": ["Rare Clause"],
            "label_ids": [1],
            "multi_hot": [0, 1, 0],
            "is_negative": False,
            "char_start": 0,
        },
        {
            "contract_id": "T3",
            "text": "notice clause contract agreement",
            "labels": ["None"],
            "label_ids": [2],
            "multi_hot": [0, 0, 1],
            "is_negative": True,
            "char_start": 0,
        },
    ]

    train_pq = data_dir / "cuad_train.parquet"
    test_pq = data_dir / "cuad_test.parquet"
    pd.DataFrame(train_rows).to_parquet(train_pq, index=False)
    pd.DataFrame(test_rows).to_parquet(test_pq, index=False)

    label_map_path = data_dir / "cuad_label_map.json"
    label_map_path.write_text(
        json.dumps(
            {
                "id2label": {str(i): lbl for i, lbl in enumerate(labels)},
                "label2id": {lbl: i for i, lbl in enumerate(labels)},
                "labels": labels,
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(CONFIG_PATH)
    baseline_cfg = dict(cfg["baseline"])
    baseline_cfg["min_df"] = 1
    baseline_cfg["n_jobs"] = 1
    pipe = build_baseline_pipeline(baseline_cfg, seed=42)
    pipe.fit(
        [r["text"] for r in train_rows],
        np.asarray([r["multi_hot"] for r in train_rows], dtype=np.int64),
    )

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = ckpt_dir / "baseline_model.joblib"
    joblib.dump(
        {
            "pipeline": pipe,
            "thresholds": {lbl: 0.5 for lbl in labels},
            "label_list": labels,
        },
        baseline_path,
    )

    legal_bert_dir = ckpt_dir / "legal_bert"
    _create_tiny_bert_and_tokenizer(legal_bert_dir, num_labels=len(labels))
    (legal_bert_dir / "thresholds.json").write_text(
        json.dumps({"labels": labels, "thresholds": {lbl: 0.5 for lbl in labels}}),
        encoding="utf-8",
    )

    reports_dir = tmp_path / "reports"
    cfg["paths"]["cuad_train_parquet"] = str(train_pq)
    cfg["paths"]["cuad_test_parquet"] = str(test_pq)
    cfg["paths"]["cuad_label_map_json"] = str(label_map_path)
    cfg["paths"]["baseline_model_path"] = str(baseline_path)
    cfg["paths"]["legal_bert_dir"] = str(legal_bert_dir)
    cfg["paths"]["deberta_dir"] = str(ckpt_dir / "deberta_missing")
    cfg["paths"]["reports_dir"] = str(reports_dir)
    cfg["paths"]["comparison_csv"] = str(reports_dir / "model_comparison.csv")
    cfg["paths"]["comparison_json"] = str(reports_dir / "model_comparison.json")
    cfg["paths"]["per_label_comparison_csv"] = str(
        reports_dir / "per_label_f1_comparison.csv"
    )
    cfg["paths"]["rare_labels_csv"] = str(reports_dir / "rare_labels_comparison.csv")
    cfg["paths"]["confusion_top10_csv"] = str(reports_dir / "confusion_top10.csv")
    cfg["paths"]["error_analysis_csv"] = str(reports_dir / "error_analysis_30.csv")
    cfg["paths"]["error_analysis_json"] = str(reports_dir / "error_analysis_30.json")
    cfg["training"]["max_length"] = 12
    cfg["training"]["stride"] = 4
    cfg["training"]["eval_batch_size"] = 2
    cfg["evaluation"]["latency_warmup_clauses"] = 1
    cfg["evaluation"]["latency_num_clauses"] = 2
    cfg["evaluation"]["num_error_samples"] = 5

    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    summary = run_evaluation(tmp_cfg, require_all=False)

    assert summary["evaluated_models"] == ["baseline", "legal_bert"]
    assert summary["missing_models"] == ["deberta"]
    assert (reports_dir / "model_comparison.csv").exists()
    assert (reports_dir / "per_label_f1_comparison.csv").exists()
    assert (reports_dir / "rare_labels_comparison.csv").exists()
    assert (reports_dir / "confusion_top10.csv").exists()
    assert (reports_dir / "error_analysis_30.csv").exists()
    assert (reports_dir / "error_analysis_30.json").exists()
    assert (reports_dir / "model_comparison.png").exists()
    assert (reports_dir / "rare_labels_f1.png").exists()
    assert (reports_dir / "per_label_f1.png").exists()
