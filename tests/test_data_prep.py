"""Unit tests for Stage 1 data preparation (src/data_prep.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data_prep import (
    build_cuad_examples,
    build_label_list,
    encode_multilabel_dataframe,
    extract_clause_type,
    load_config,
    split_by_contract,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _sample_prep_cfg() -> dict[str, Any]:
    """Load data_prep configuration directly from config.yaml."""
    return load_config(CONFIG_PATH)["data_prep"]


def test_extract_clause_type_handles_cuad_prompt_formats() -> None:
    """Clause extraction parses both double- and single-quoted CUAD prompts."""
    patterns = _sample_prep_cfg()["question_label_patterns"]
    q_double = (
        'Highlight the parts (if any) of this contract related to "Governing Law" '
        "that should be reviewed by a lawyer."
    )
    q_single = (
        "Highlight the parts (if any) of this contract related to 'Cap On Liability' "
        "that should be reviewed by a lawyer."
    )
    assert extract_clause_type(q_double, patterns) == "Governing Law"
    assert extract_clause_type(q_single, patterns) == "Cap On Liability"

    with pytest.raises(ValueError):
        extract_clause_type("Unrelated prompt without label", patterns)


def test_merge_identical_spans_and_negative_sampling() -> None:
    """Identical spans within one contract merge into multi-label without negative overlap."""
    prep_cfg = _sample_prep_cfg()
    clause_a = "Total liability under this Agreement shall not exceed the fees paid."
    neg_1 = "All notices shall be delivered in writing to the registered office address."
    neg_2 = "The section headings in this Agreement are inserted for convenience only."
    context = f"{clause_a} {neg_1} {neg_2}"
    span_start = context.index(clause_a)

    records = [
        {
            "id": "c1_q1",
            "title": "Contract_Alpha",
            "context": context,
            "question": 'Highlight the parts (if any) of this contract related to "Cap On Liability" that should be reviewed.',
            "answers": {"text": [clause_a], "answer_start": [span_start]},
        },
        {
            "id": "c1_q2",
            "title": "Contract_Alpha",
            "context": context,
            "question": 'Highlight the parts (if any) of this contract related to "Uncapped Liability" that should be reviewed.',
            "answers": {"text": [clause_a], "answer_start": [span_start]},
        },
        {
            "id": "c2_q1",
            "title": "Contract_Beta",
            "context": context,
            "question": 'Highlight the parts (if any) of this contract related to "Cap On Liability" that should be reviewed.',
            "answers": {"text": [clause_a], "answer_start": [span_start]},
        },
    ]

    examples = build_cuad_examples(records, prep_cfg, seed=42)
    alpha_pos = [
        ex for ex in examples if ex["contract_id"] == "Contract_Alpha" and not ex["is_negative"]
    ]
    beta_pos = [
        ex for ex in examples if ex["contract_id"] == "Contract_Beta" and not ex["is_negative"]
    ]
    alpha_neg = [
        ex for ex in examples if ex["contract_id"] == "Contract_Alpha" and ex["is_negative"]
    ]

    # Identical spans within Contract_Alpha merge into one multi-label example.
    assert len(alpha_pos) == 1
    assert alpha_pos[0]["labels"] == ["Cap On Liability", "Uncapped Liability"]

    # Identical text in Contract_Beta remains separate to preserve contract-level splitting.
    assert len(beta_pos) == 1
    assert beta_pos[0]["labels"] == ["Cap On Liability"]

    # Sampled negative sentences never equal or overlap the labeled span.
    assert len(alpha_neg) >= 1
    for neg in alpha_neg:
        assert neg["labels"] == [prep_cfg["none_label"]]
        assert clause_a not in neg["text"]
        assert neg["text"] not in clause_a


def test_split_by_contract_has_no_overlap() -> None:
    """Train, val, and test splits have strictly disjoint contract_id sets."""
    examples: list[dict[str, Any]] = []
    for contract_idx in range(20):
        cid = f"Contract_{contract_idx:02d}"
        for clause_idx in range(3):
            examples.append(
                {
                    "contract_id": cid,
                    "text": f"Clause {clause_idx} text for {cid}.",
                    "labels": ["Governing Law"] if clause_idx < 2 else ["None"],
                    "is_negative": clause_idx == 2,
                    "char_start": clause_idx * 50,
                }
            )

    train_ex, val_ex, test_ex = split_by_contract(
        examples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    train_contracts = {ex["contract_id"] for ex in train_ex}
    val_contracts = {ex["contract_id"] for ex in val_ex}
    test_contracts = {ex["contract_id"] for ex in test_ex}

    assert train_contracts.isdisjoint(val_contracts)
    assert train_contracts.isdisjoint(test_contracts)
    assert val_contracts.isdisjoint(test_contracts)
    assert len(train_contracts) == 14
    assert len(val_contracts) == 3
    assert len(test_contracts) == 3
    assert len(train_ex) + len(val_ex) + len(test_ex) == len(examples)


def test_reproducibility_and_parquet_encoding(tmp_path: Path) -> None:
    """Same seed yields identical splits and valid multi-hot parquet serialization."""
    prep_cfg = _sample_prep_cfg()
    records = []
    for idx in range(6):
        clause = f"This Agreement {idx} is governed by the laws of Delaware."
        filler_1 = f"Notice {idx} must be sent in writing to headquarters."
        filler_2 = f"Counterparts {idx} may be executed electronically by parties."
        context = f"{clause} {filler_1} {filler_2}"
        records.append(
            {
                "id": f"id_{idx}",
                "title": f"Contract_{idx}",
                "context": context,
                "question": 'Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed.',
                "answers": {"text": [clause], "answer_start": [0]},
            }
        )

    ex_run_1 = build_cuad_examples(records, prep_cfg, seed=42)
    ex_run_2 = build_cuad_examples(records, prep_cfg, seed=42)
    assert ex_run_1 == ex_run_2

    label_list = build_label_list(ex_run_1, none_label=prep_cfg["none_label"])
    assert label_list == ["Governing Law", "None"]

    df = encode_multilabel_dataframe(ex_run_1, label_list)
    parquet_path = tmp_path / "sample.parquet"
    df.to_parquet(parquet_path, index=False)
    loaded = pd.read_parquet(parquet_path)

    assert len(loaded) == len(df)
    for row in loaded.itertuples():
        assert sum(row.multi_hot) == len(row.label_ids)
        assert len(row.multi_hot) == len(label_list)
