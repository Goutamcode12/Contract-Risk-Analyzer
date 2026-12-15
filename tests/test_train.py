"""Unit tests for Stage 3 transformer fine-tuning (src/train.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from src.data_prep import load_config
from src.train import (
    aggregate_window_probabilities,
    build_sliding_windows,
    compute_pos_weights,
    resolve_model_selection,
    train_transformer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _create_tiny_bert_and_tokenizer(model_dir: Path, num_labels: int) -> BertTokenizer:
    """Create an offline tiny BERT model and WordPiece tokenizer for unit tests."""
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "law",
        "delaware",
        "liability",
        "cap",
        "notice",
        "clause",
        "contract",
        "governed",
        "fees",
        "paid",
        "agreement",
    ]
    model_dir.mkdir(parents=True, exist_ok=True)
    vocab_file = model_dir / "vocab.txt"
    vocab_file.write_text("\n".join(vocab_tokens) + "\n", encoding="utf-8")

    tokenizer = BertTokenizer(vocab_file=str(vocab_file))
    tokenizer.save_pretrained(model_dir)

    config = BertConfig(
        vocab_size=len(vocab_tokens),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=num_labels,
        problem_type="multi_label_classification",
    )
    model = BertForSequenceClassification(config)
    model.save_pretrained(model_dir)
    return tokenizer


def test_compute_pos_weights_clamps_imbalance() -> None:
    """Positive class weights compute neg/pos and clamp to [1.0, max_pos_weight]."""
    y_train = np.array(
        [
            [1, 0, 1],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        dtype=np.int64,
    )
    weights = compute_pos_weights(y_train, max_pos_weight=5.0)
    # Col 0: 6/4 = 1.5; Col 1: 9/1 = 9.0 -> clamped to 5.0; Col 2: 9/1 = 9.0 -> 5.0
    assert torch.allclose(weights, torch.tensor([1.5, 5.0, 5.0]))


def test_sliding_window_overlap_and_max_probability_aggregation(tmp_path: Path) -> None:
    """Long clauses split with configured stride and aggregate via max probability."""
    tokenizer = _create_tiny_bert_and_tokenizer(tmp_path / "tok", num_labels=2)
    short_text = "law delaware agreement"
    long_text = " ".join(["liability"] * 18)

    windows = build_sliding_windows(
        texts=[short_text, long_text],
        tokenizer=tokenizer,
        max_length=10,
        stride=3,
    )

    short_windows = [w for w in windows if w["example_idx"] == 0]
    long_windows = [w for w in windows if w["example_idx"] == 1]

    assert len(short_windows) == 1
    assert len(long_windows) > 1
    assert all(len(w["input_ids"]) <= 10 for w in windows)

    # Verify exact stride overlap of 3 content tokens between consecutive windows.
    first_content = long_windows[0]["input_ids"][1:-1]
    second_content = long_windows[1]["input_ids"][1:-1]
    assert first_content[-3:] == second_content[:3]

    # Verify max pooling across windows per example.
    dummy_probs = np.array(
        [
            [0.20, 0.75],  # short_text window 0
            [0.10, 0.30],  # long_text window 0
            [0.92, 0.40],  # long_text window 1
            [0.50, 0.85],  # long_text window 2
        ],
        dtype=np.float64,
    )
    agg = aggregate_window_probabilities(
        window_probs=dummy_probs,
        example_indices=[0, 1, 1, 1],
        num_examples=2,
    )
    assert np.allclose(agg[0], [0.20, 0.75])
    assert np.allclose(agg[1], [0.92, 0.85])


def test_resolve_model_selection_from_config() -> None:
    """Config resolves both legal_bert and deberta model IDs and rejects unknown keys."""
    cfg = load_config(CONFIG_PATH)

    key_a, name_a, _, _ = resolve_model_selection(cfg, "legal_bert")
    key_b, name_b, _, _ = resolve_model_selection(cfg, "deberta")
    assert key_a == "legal_bert"
    assert name_a == "nlpaueb/legal-bert-base-uncased"
    assert key_b == "deberta"
    assert name_b == "microsoft/deberta-v3-base"

    with pytest.raises(ValueError):
        resolve_model_selection(cfg, "unknown_model")


def test_train_transformer_end_to_end_tiny_offline_model(tmp_path: Path) -> None:
    """Full Stage 3 training pipeline runs offline, saves best model, thresholds, and Drive copy."""
    labels = ["Governing Law", "Cap On Liability", "None"]
    tiny_model_dir = tmp_path / "tiny_bert"
    _create_tiny_bert_and_tokenizer(tiny_model_dir, num_labels=len(labels))

    def _make_split(path: Path) -> None:
        rows = [
            {
                "contract_id": "C1",
                "text": "agreement governed law delaware",
                "labels": ["Governing Law"],
                "label_ids": [0],
                "multi_hot": [1, 0, 0],
                "is_negative": False,
                "char_start": 0,
            },
            {
                "contract_id": "C2",
                "text": "liability cap fees paid",
                "labels": ["Cap On Liability"],
                "label_ids": [1],
                "multi_hot": [0, 1, 0],
                "is_negative": False,
                "char_start": 0,
            },
            {
                "contract_id": "C3",
                "text": "notice clause contract agreement " * 4,
                "labels": ["None"],
                "label_ids": [2],
                "multi_hot": [0, 0, 1],
                "is_negative": True,
                "char_start": 0,
            },
        ]
        pd.DataFrame(rows).to_parquet(path, index=False)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_pq = data_dir / "train.parquet"
    val_pq = data_dir / "val.parquet"
    test_pq = data_dir / "test.parquet"
    _make_split(train_pq)
    _make_split(val_pq)
    _make_split(test_pq)

    label_map_path = data_dir / "label_map.json"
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
    cfg["paths"]["cuad_train_parquet"] = str(train_pq)
    cfg["paths"]["cuad_val_parquet"] = str(val_pq)
    cfg["paths"]["cuad_test_parquet"] = str(test_pq)
    cfg["paths"]["cuad_label_map_json"] = str(label_map_path)
    cfg["paths"]["reports_dir"] = str(tmp_path / "reports")
    cfg["paths"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    cfg["paths"]["legal_bert_dir"] = str(tmp_path / "checkpoints" / "legal_bert")
    cfg["paths"]["legal_bert_metrics_json"] = str(
        tmp_path / "reports" / "legal_bert_metrics.json"
    )
    cfg["models"]["legal_bert"] = str(tiny_model_dir)
    cfg["training"]["max_length"] = 12
    cfg["training"]["stride"] = 4
    cfg["training"]["batch_size"] = 2
    cfg["training"]["eval_batch_size"] = 2
    cfg["training"]["gradient_accumulation_steps"] = 1
    cfg["training"]["num_epochs"] = 2
    cfg["training"]["early_stopping_patience"] = 2
    cfg["training"]["fp16"] = False
    cfg["training"]["num_workers"] = 0

    tmp_cfg_path = tmp_path / "config.yaml"
    tmp_cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    drive_dir = tmp_path / "drive_backup"
    metrics = train_transformer(
        config_path=tmp_cfg_path,
        model_key="legal_bert",
        drive_dir=drive_dir,
    )

    ckpt_dir = tmp_path / "checkpoints" / "legal_bert"
    assert (ckpt_dir / "config.json").exists()
    assert (ckpt_dir / "thresholds.json").exists()
    assert (ckpt_dir / "test_metrics.json").exists()
    assert (tmp_path / "reports" / "legal_bert_metrics.json").exists()
    assert (drive_dir / "thresholds.json").exists()
    assert (drive_dir / "config.json").exists()
    assert 0.0 <= metrics["micro_f1"] <= 1.0
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert set(metrics["thresholds"].keys()) == set(labels)
