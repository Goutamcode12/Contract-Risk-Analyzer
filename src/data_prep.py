"""Stage 1: Data preparation for ContractGuard.

Converts the CUAD extractive QA dataset into a multi-label clause classification
dataset with sampled negative ("None") sentences, splits strictly by contract to
prevent data leakage, saves train/val/test parquet files, and loads LexGLUE
unfair_tos for later fairness modeling.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import DatasetDict, load_dataset


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration and resolve project-relative paths."""
    resolved_config = config_path.resolve()
    with resolved_config.open("r", encoding="utf-8") as handle:
        cfg: dict[str, Any] = yaml.safe_load(handle)

    project_root = resolved_config.parent
    cfg["project_root"] = str(project_root)

    resolved_paths: dict[str, str] = {}
    for key, value in cfg["paths"].items():
        path_obj = Path(value)
        if not path_obj.is_absolute() and not str(value).startswith("/content/"):
            path_obj = project_root / path_obj
        resolved_paths[key] = str(path_obj)
    cfg["resolved_paths"] = resolved_paths
    return cfg


def normalize_text(text: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing whitespace."""
    return " ".join(text.split())


def extract_clause_type(question: str, patterns: Sequence[str]) -> str:
    """Extract the CUAD clause category name from a QA question prompt."""
    for pattern in patterns:
        match = re.search(pattern, question)
        if match:
            return match.group(1).strip()
    raise ValueError(f"Could not extract clause type from question: {question!r}")


def _intervals_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Return True if two half-open character intervals [start, end) overlap."""
    return start_a < end_b and start_b < end_a


def _split_sentences_with_offsets(
    text: str,
    split_regex: str,
) -> list[tuple[str, int, int]]:
    """Split text into sentences while preserving (text, start_char, end_char)."""
    if not text:
        return []

    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for match in re.finditer(split_regex, text):
        end = match.start()
        segment = text[cursor:end]
        if segment.strip():
            leading = len(segment) - len(segment.lstrip())
            trailing = len(segment) - len(segment.rstrip())
            spans.append(
                (segment.strip(), cursor + leading, end - trailing)
            )
        cursor = match.end()

    if cursor < len(text):
        tail = text[cursor:]
        if tail.strip():
            leading = len(tail) - len(tail.lstrip())
            trailing = len(tail) - len(tail.rstrip())
            spans.append(
                (tail.strip(), cursor + leading, len(text) - trailing)
            )
    return spans


def build_cuad_examples(
    records: Iterable[Mapping[str, Any]],
    prep_cfg: Mapping[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """Convert CUAD-QA rows into multi-label positive and sampled 'None' examples.

    Identical answer spans within the same contract are merged into a single
    multi-label example. Non-labeled sentences from the same contracts are sampled
    as the negative class without overlapping any labeled span.
    """
    patterns: Sequence[str] = prep_cfg["question_label_patterns"]
    none_label: str = prep_cfg["none_label"]
    split_regex: str = prep_cfg["sentence_split_regex"]
    min_neg_chars: int = int(prep_cfg["min_negative_sentence_chars"])
    max_neg_chars: int = int(prep_cfg["max_negative_sentence_chars"])
    neg_to_pos_ratio: float = float(prep_cfg["negative_to_positive_ratio"])
    max_neg_per_contract: int = int(prep_cfg["max_negatives_per_contract"])

    contract_contexts: dict[str, list[str]] = defaultdict(list)
    contract_context_seen: dict[str, set[int]] = defaultdict(set)
    context_offsets: dict[tuple[str, int], list[tuple[int, int]]] = defaultdict(list)
    contract_norm_texts: dict[str, set[str]] = defaultdict(set)
    merged_positives: dict[tuple[str, str], dict[str, Any]] = {}

    for row in records:
        contract_id = str(row["title"]).strip()
        if not contract_id:
            raise ValueError(f"Encountered CUAD row with empty title: {row.get('id')!r}")

        context = row.get("context") or ""
        context_key = hash(context)
        if context and context_key not in contract_context_seen[contract_id]:
            contract_context_seen[contract_id].add(context_key)
            contract_contexts[contract_id].append(context)

        clause_type = extract_clause_type(str(row["question"]), patterns)
        answers = row.get("answers") or {}
        answer_texts: Sequence[str] = answers.get("text") or []
        answer_starts: Sequence[int] = answers.get("answer_start") or []

        for idx, raw_span in enumerate(answer_texts):
            norm_span = normalize_text(str(raw_span))
            if not norm_span:
                continue

            start_char = int(answer_starts[idx]) if idx < len(answer_starts) else -1
            if start_char >= 0:
                context_offsets[(contract_id, context_key)].append(
                    (start_char, start_char + len(str(raw_span)))
                )
            contract_norm_texts[contract_id].add(norm_span)

            key = (contract_id, norm_span)
            if key not in merged_positives:
                merged_positives[key] = {
                    "contract_id": contract_id,
                    "text": norm_span,
                    "labels": {clause_type},
                    "is_negative": False,
                    "char_start": start_char,
                }
            else:
                merged_positives[key]["labels"].add(clause_type)
                existing_start = merged_positives[key]["char_start"]
                if existing_start < 0 <= start_char or (
                    0 <= start_char < existing_start
                ):
                    merged_positives[key]["char_start"] = start_char

    positives_by_contract: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in merged_positives.values():
        item["labels"] = sorted(item["labels"])
        positives_by_contract[item["contract_id"]].append(item)

    rng = random.Random(seed)
    all_examples: list[dict[str, Any]] = []

    for contract_id in sorted(contract_contexts):
        contract_pos = sorted(
            positives_by_contract.get(contract_id, []),
            key=lambda ex: (ex["char_start"], ex["text"]),
        )
        all_examples.extend(contract_pos)

        labeled_norms = contract_norm_texts.get(contract_id, set())

        candidates: list[tuple[str, int]] = []
        seen_candidate_norms: set[str] = set()
        for context in contract_contexts[contract_id]:
            labeled_offsets = context_offsets.get((contract_id, hash(context)), [])
            for sent_text, sent_start, sent_end in _split_sentences_with_offsets(
                context, split_regex
            ):
                norm_sent = normalize_text(sent_text)
                if not (min_neg_chars <= len(norm_sent) <= max_neg_chars):
                    continue
                if norm_sent in seen_candidate_norms:
                    continue
                if any(
                    _intervals_overlap(sent_start, sent_end, ans_start, ans_end)
                    for ans_start, ans_end in labeled_offsets
                ):
                    continue
                if any(
                    norm_sent == lab or norm_sent in lab or lab in norm_sent
                    for lab in labeled_norms
                ):
                    continue
                seen_candidate_norms.add(norm_sent)
                candidates.append((norm_sent, sent_start))

        if not candidates or max_neg_per_contract <= 0:
            continue

        if contract_pos:
            desired_neg = round(len(contract_pos) * neg_to_pos_ratio)
        else:
            desired_neg = 1
        target_neg = min(max_neg_per_contract, max(1, desired_neg), len(candidates))

        for neg_text, neg_start in rng.sample(candidates, target_neg):
            all_examples.append(
                {
                    "contract_id": contract_id,
                    "text": neg_text,
                    "labels": [none_label],
                    "is_negative": True,
                    "char_start": neg_start,
                }
            )

    return all_examples


def split_by_contract(
    examples: list[dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split examples into train/val/test by contract_id with zero contract overlap."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.6f} "
            f"({train_ratio}, {val_ratio}, {test_ratio})."
        )

    contract_ids = sorted({str(ex["contract_id"]) for ex in examples})
    n_contracts = len(contract_ids)
    if n_contracts < 3:
        raise ValueError(
            f"Need at least 3 distinct contracts for train/val/test split, got {n_contracts}."
        )

    rng = random.Random(seed)
    rng.shuffle(contract_ids)

    n_train = max(1, int(round(n_contracts * train_ratio)))
    n_val = max(1, int(round(n_contracts * val_ratio)))
    if n_train + n_val >= n_contracts:
        n_train = max(1, n_contracts - 2)
        n_val = 1

    train_contracts = set(contract_ids[:n_train])
    val_contracts = set(contract_ids[n_train : n_train + n_val])
    test_contracts = set(contract_ids[n_train + n_val :])

    if not (
        train_contracts.isdisjoint(val_contracts)
        and train_contracts.isdisjoint(test_contracts)
        and val_contracts.isdisjoint(test_contracts)
    ):
        raise AssertionError("Contract leakage detected across splits.")

    train_examples = [ex for ex in examples if ex["contract_id"] in train_contracts]
    val_examples = [ex for ex in examples if ex["contract_id"] in val_contracts]
    test_examples = [ex for ex in examples if ex["contract_id"] in test_contracts]

    return train_examples, val_examples, test_examples


def build_label_list(
    examples: Iterable[Mapping[str, Any]],
    none_label: str,
) -> list[str]:
    """Return sorted clause labels with none_label placed at the end if present."""
    all_labels = {label for ex in examples for label in ex["labels"]}
    clause_labels = sorted(label for label in all_labels if label != none_label)
    if none_label in all_labels:
        clause_labels.append(none_label)
    return clause_labels


def encode_multilabel_dataframe(
    examples: list[dict[str, Any]],
    label_list: list[str],
) -> pd.DataFrame:
    """Encode examples into a pandas DataFrame with integer IDs and multi-hot vectors."""
    label2id = {label: idx for idx, label in enumerate(label_list)}
    n_labels = len(label_list)

    rows: list[dict[str, Any]] = []
    for ex in examples:
        label_ids = sorted(label2id[label] for label in ex["labels"])
        multi_hot = [0] * n_labels
        for idx in label_ids:
            multi_hot[idx] = 1
        rows.append(
            {
                "contract_id": ex["contract_id"],
                "text": ex["text"],
                "labels": list(ex["labels"]),
                "label_ids": label_ids,
                "multi_hot": multi_hot,
                "is_negative": bool(ex["is_negative"]),
                "char_start": int(ex["char_start"]),
            }
        )

    return pd.DataFrame(rows)


def compute_label_counts(df: pd.DataFrame, label_list: list[str]) -> dict[str, int]:
    """Count occurrences of every label across a multi-label DataFrame."""
    counts: Counter[str] = Counter()
    for labels in df["labels"]:
        for label in labels:
            counts[label] += 1
    return {label: int(counts.get(label, 0)) for label in label_list}


def load_and_summarize_unfair_tos(
    dataset_name: str,
    config_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Load LexGLUE unfair_tos, save parquet splits, and return label statistics."""
    dataset: DatasetDict = load_dataset(dataset_name, config_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_features = dataset["train"].features
    label_names: list[str] = list(train_features["labels"].feature.names)

    split_sizes: dict[str, int] = {}
    total_counts: Counter[str] = Counter()
    per_split_counts: dict[str, dict[str, int]] = {}

    for split_name, split_ds in dataset.items():
        split_df = split_ds.to_pandas()
        split_df["label_names"] = split_df["labels"].apply(
            lambda ids: [label_names[int(i)] for i in ids]
        )
        split_df.to_parquet(output_dir / f"{split_name}.parquet", index=False)

        split_sizes[split_name] = len(split_df)
        split_counter: Counter[str] = Counter()
        for label_ids in split_df["labels"]:
            for idx in label_ids:
                name = label_names[int(idx)]
                split_counter[name] += 1
                total_counts[name] += 1
        per_split_counts[split_name] = {
            name: int(split_counter.get(name, 0)) for name in label_names
        }

    return {
        "label_names": label_names,
        "split_sizes": split_sizes,
        "total_label_counts": {
            name: int(total_counts.get(name, 0)) for name in label_names
        },
        "per_split_counts": per_split_counts,
    }


def run_data_prep(config_path: Path) -> dict[str, Any]:
    """Execute Stage 1 end-to-end data preparation and print summary statistics."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    prep_cfg = cfg["data_prep"]
    paths = cfg["resolved_paths"]

    processed_dir = Path(paths["data_processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    Path(paths["data_raw_dir"]).mkdir(parents=True, exist_ok=True)

    cuad_dataset: DatasetDict = load_dataset(
        prep_cfg["cuad_dataset_name"],
        trust_remote_code=bool(prep_cfg["cuad_trust_remote_code"]),
    )

    combined_records: list[Mapping[str, Any]] = []
    for split_name in cuad_dataset:
        combined_records.extend(cuad_dataset[split_name])

    examples = build_cuad_examples(combined_records, prep_cfg, seed=seed)
    label_list = build_label_list(examples, none_label=prep_cfg["none_label"])

    train_ex, val_ex, test_ex = split_by_contract(
        examples,
        train_ratio=float(prep_cfg["train_ratio"]),
        val_ratio=float(prep_cfg["val_ratio"]),
        test_ratio=float(prep_cfg["test_ratio"]),
        seed=seed,
    )

    train_df = encode_multilabel_dataframe(train_ex, label_list)
    val_df = encode_multilabel_dataframe(val_ex, label_list)
    test_df = encode_multilabel_dataframe(test_ex, label_list)

    train_df.to_parquet(paths["cuad_train_parquet"], index=False)
    val_df.to_parquet(paths["cuad_val_parquet"], index=False)
    test_df.to_parquet(paths["cuad_test_parquet"], index=False)

    label_map = {
        "id2label": {str(idx): label for idx, label in enumerate(label_list)},
        "label2id": {label: idx for idx, label in enumerate(label_list)},
        "labels": label_list,
    }
    with Path(paths["cuad_label_map_json"]).open("w", encoding="utf-8") as handle:
        json.dump(label_map, handle, indent=2)

    train_counts = compute_label_counts(train_df, label_list)
    val_counts = compute_label_counts(val_df, label_list)
    test_counts = compute_label_counts(test_df, label_list)
    total_counts = {
        label: train_counts[label] + val_counts[label] + test_counts[label]
        for label in label_list
    }

    rare_threshold = int(prep_cfg["rare_label_threshold"])
    rare_total = [
        label for label, count in total_counts.items() if count < rare_threshold
    ]
    rare_train = [
        label for label, count in train_counts.items() if count < rare_threshold
    ]

    print("=== CUAD Multi-Label Dataset Summary ===")
    print(
        f"Examples per split -> "
        f"train: {len(train_df)} ({train_df['contract_id'].nunique()} contracts), "
        f"val: {len(val_df)} ({val_df['contract_id'].nunique()} contracts), "
        f"test: {len(test_df)} ({test_df['contract_id'].nunique()} contracts)"
    )
    print("\nExamples per label (total | train / val / test):")
    for label in label_list:
        print(
            f"  {label}: {total_counts[label]} "
            f"({train_counts[label]} / {val_counts[label]} / {test_counts[label]})"
        )

    print(f"\nLabels with fewer than {rare_threshold} total examples ({len(rare_total)}):")
    for label in rare_total:
        print(f"  - {label}: {total_counts[label]}")

    print(f"\nLabels with fewer than {rare_threshold} train examples ({len(rare_train)}):")
    for label in rare_train:
        print(f"  - {label}: {train_counts[label]}")

    unfair_summary = load_and_summarize_unfair_tos(
        dataset_name=prep_cfg["unfair_tos_dataset_name"],
        config_name=prep_cfg["unfair_tos_config_name"],
        output_dir=Path(paths["unfair_tos_dir"]),
    )

    print("\n=== LexGLUE unfair_tos Summary ===")
    print(f"Examples per split -> {unfair_summary['split_sizes']}")
    print("Examples per label (total):")
    for label, count in unfair_summary["total_label_counts"].items():
        print(f"  {label}: {count}")

    return {
        "cuad_splits": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "cuad_total_counts": total_counts,
        "cuad_train_counts": train_counts,
        "rare_total_labels": rare_total,
        "rare_train_labels": rare_train,
        "unfair_tos": unfair_summary,
    }


def main() -> None:
    """CLI entrypoint for Stage 1 data preparation."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(description="Prepare ContractGuard datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    run_data_prep(args.config)


if __name__ == "__main__":
    main()
