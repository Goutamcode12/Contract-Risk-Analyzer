"""Stage 4: Model evaluation, comparison, confusion & error analysis for ContractGuard.

Evaluates available trained models (TF-IDF baseline, Legal-BERT, DeBERTa-v3-base)
on the CUAD test set, builds overall and rare-label (<30 train examples)
comparison tables, measures model size (MB) and CPU per-clause latency (ms),
extracts top 10 confused label pairs, samples 30 wrong predictions for manual
error analysis, and saves all tables and matplotlib charts under reports/.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.baseline import apply_thresholds, evaluate_predictions, load_label_list
from src.data_prep import load_config, set_seed
from src.train import (
    SlidingWindowDataset,
    build_sliding_windows,
    collate_window_batch,
    predict_clause_probabilities,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "baseline": "TF-IDF + LogReg",
    "legal_bert": "Legal-BERT",
    "deberta": "DeBERTa-v3-base",
}

TRANSFORMER_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    ".safetensors",
    ".bin",
    ".pt",
    ".model",
    ".json",
    ".txt",
)


def compute_artifact_size_mb(path: Path) -> float:
    """Compute model artifact size in megabytes for a file or checkpoint directory."""
    if path.is_file():
        total_bytes = path.stat().st_size
    elif path.is_dir():
        total_bytes = sum(
            item.stat().st_size
            for item in path.iterdir()
            if item.is_file()
            and item.name != "test_metrics.json"
            and item.suffix.lower() in TRANSFORMER_ARTIFACT_SUFFIXES
        )
    else:
        raise FileNotFoundError(f"Model artifact path not found: {path}")
    return round(total_bytes / (1024.0 * 1024.0), 3)


def measure_cpu_latency_ms(
    predict_single_fn: Any,
    sample_texts: Sequence[str],
    warmup_count: int,
    measure_count: int,
) -> float:
    """Measure average CPU inference latency in milliseconds per clause."""
    if not sample_texts:
        raise ValueError("sample_texts cannot be empty when measuring latency.")

    n_warmup = min(warmup_count, len(sample_texts))
    for idx in range(n_warmup):
        predict_single_fn(sample_texts[idx])

    n_measure = min(measure_count, len(sample_texts))
    start = time.perf_counter()
    for idx in range(n_measure):
        predict_single_fn(sample_texts[idx])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / n_measure, 3)


def compute_top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_list: Sequence[str],
    top_k: int,
) -> list[dict[str, Any]]:
    """Compute top-k most frequent (true_label -> predicted_label) confusion pairs.

    For each test example, false-negative true labels are paired with
    false-positive predicted labels to capture direct multi-label confusions.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}.")

    pair_counts: Counter[tuple[str, str]] = Counter()
    for row_idx in range(y_true.shape[0]):
        true_indices = set(np.where(y_true[row_idx] == 1)[0].tolist())
        pred_indices = set(np.where(y_pred[row_idx] == 1)[0].tolist())
        missed_true = true_indices - pred_indices
        false_pred = pred_indices - true_indices
        for t_idx in missed_true:
            for p_idx in false_pred:
                if t_idx != p_idx:
                    pair_counts[(label_list[t_idx], label_list[p_idx])] += 1

    sorted_pairs = sorted(
        pair_counts.items(),
        key=lambda item: (-item[1], item[0][0], item[0][1]),
    )[:top_k]

    return [
        {
            "rank": rank,
            "true_label": pair[0],
            "predicted_label": pair[1],
            "count": int(count),
        }
        for rank, (pair, count) in enumerate(sorted_pairs, start=1)
    ]


def collect_error_samples(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    label_list: Sequence[str],
    num_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample wrong predictions with text, true labels, predicted labels, and top probs."""
    wrong_indices = [
        idx
        for idx in range(len(df_test))
        if not np.array_equal(y_true[idx], y_pred[idx])
    ]
    if not wrong_indices:
        return []

    rng = random.Random(seed)
    chosen_indices = (
        rng.sample(wrong_indices, num_samples)
        if len(wrong_indices) > num_samples
        else list(wrong_indices)
    )
    chosen_indices.sort()

    samples: list[dict[str, Any]] = []
    for idx in chosen_indices:
        true_lbls = [
            label_list[j] for j in np.where(y_true[idx] == 1)[0].tolist()
        ]
        pred_lbls = [
            label_list[j] for j in np.where(y_pred[idx] == 1)[0].tolist()
        ]
        if true_lbls and pred_lbls:
            error_type = "label_confusion"
        elif not pred_lbls:
            error_type = "false_negative"
        else:
            error_type = "false_positive"

        top_prob_indices = np.argsort(-y_prob[idx])[:3].tolist()
        top_probs = {
            label_list[j]: round(float(y_prob[idx, j]), 4)
            for j in top_prob_indices
        }

        row = df_test.iloc[idx]
        samples.append(
            {
                "example_idx": int(idx),
                "contract_id": str(row["contract_id"]),
                "text": str(row["text"]),
                "true_labels": true_lbls,
                "predicted_labels": pred_lbls,
                "error_type": error_type,
                "top_probabilities": top_probs,
            }
        )
    return samples


def build_rare_labels_table(
    evaluated_models: Mapping[str, Mapping[str, Any]],
    train_counts: Mapping[str, int],
    test_counts: Mapping[str, int],
    label_list: Sequence[str],
    rare_threshold: int,
) -> pd.DataFrame:
    """Build comparison table for labels with fewer than rare_threshold train examples."""
    rare_labels = [
        label for label in label_list if train_counts.get(label, 0) < rare_threshold
    ]
    rows: list[dict[str, Any]] = []
    for label in rare_labels:
        row: dict[str, Any] = {
            "label": label,
            "train_support": int(train_counts.get(label, 0)),
            "test_support": int(test_counts.get(label, 0)),
        }
        for model_key, model_res in evaluated_models.items():
            per_label = model_res["metrics"]["per_label"][label]
            row[f"{model_key}_f1"] = per_label["f1"]
            row[f"{model_key}_precision"] = per_label["precision"]
            row[f"{model_key}_recall"] = per_label["recall"]
        rows.append(row)
    return pd.DataFrame(rows)


def build_per_label_comparison_table(
    evaluated_models: Mapping[str, Mapping[str, Any]],
    train_counts: Mapping[str, int],
    test_counts: Mapping[str, int],
    label_list: Sequence[str],
) -> pd.DataFrame:
    """Build per-label F1 comparison DataFrame across all evaluated models."""
    rows: list[dict[str, Any]] = []
    for label in label_list:
        row: dict[str, Any] = {
            "label": label,
            "train_support": int(train_counts.get(label, 0)),
            "test_support": int(test_counts.get(label, 0)),
        }
        for model_key, model_res in evaluated_models.items():
            row[f"{model_key}_f1"] = model_res["metrics"]["per_label"][label]["f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def _evaluate_baseline_model(
    model_path: Path,
    x_test: Sequence[str],
    y_test: np.ndarray,
    label_list: Sequence[str],
    warmup_count: int,
    measure_count: int,
) -> dict[str, Any]:
    """Load saved TF-IDF baseline bundle, evaluate test predictions, and time CPU latency."""
    bundle = joblib.load(model_path)
    pipeline = bundle["pipeline"]
    thresholds: dict[str, float] = bundle["thresholds"]

    test_probs = np.asarray(pipeline.predict_proba(list(x_test)), dtype=np.float64)
    y_pred = apply_thresholds(test_probs, thresholds, label_list)
    metrics = evaluate_predictions(y_test, test_probs, thresholds, label_list)

    size_mb = compute_artifact_size_mb(model_path)
    cpu_ms = measure_cpu_latency_ms(
        predict_single_fn=lambda text: pipeline.predict_proba([text]),
        sample_texts=x_test,
        warmup_count=warmup_count,
        measure_count=measure_count,
    )

    return {
        "model_key": "baseline",
        "display_name": MODEL_DISPLAY_NAMES["baseline"],
        "metrics": metrics,
        "y_prob": test_probs,
        "y_pred": y_pred,
        "model_size_mb": size_mb,
        "cpu_latency_ms_per_clause": cpu_ms,
    }


def _evaluate_transformer_model(
    model_key: str,
    ckpt_dir: Path,
    x_test: Sequence[str],
    y_test: np.ndarray,
    label_list: Sequence[str],
    max_length: int,
    stride: int,
    eval_batch_size: int,
    warmup_count: int,
    measure_count: int,
) -> dict[str, Any]:
    """Load saved transformer checkpoint + thresholds, evaluate on test, and time CPU."""
    thresholds_file = ckpt_dir / "thresholds.json"
    if not thresholds_file.exists():
        raise FileNotFoundError(
            f"Missing thresholds.json in transformer checkpoint directory: {ckpt_dir}"
        )
    with thresholds_file.open("r", encoding="utf-8") as handle:
        thresholds_payload = json.load(handle)
    thresholds: dict[str, float] = thresholds_payload["thresholds"]

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    cpu_device = torch.device("cpu")
    model.to(cpu_device)
    model.eval()

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = partial(collate_window_batch, pad_token_id=pad_token_id)

    test_windows = build_sliding_windows(
        x_test, tokenizer, max_length=max_length, stride=stride
    )
    test_loader = DataLoader(
        SlidingWindowDataset(test_windows),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(eval_device)
    test_probs = predict_clause_probabilities(
        model=model,
        loader=test_loader,
        num_examples=len(x_test),
        device=eval_device,
        use_fp16=False,
    )
    y_pred = apply_thresholds(test_probs, thresholds, label_list)
    metrics = evaluate_predictions(y_test, test_probs, thresholds, label_list)

    # Measure CPU latency explicitly on CPU device.
    model.to(cpu_device)

    def _predict_single_cpu(text: str) -> np.ndarray:
        windows = build_sliding_windows(
            [text], tokenizer, max_length=max_length, stride=stride
        )
        batch = collate_fn(windows)
        with torch.no_grad():
            outputs = model(
                input_ids=batch["input_ids"].to(cpu_device),
                attention_mask=batch["attention_mask"].to(cpu_device),
            )
            probs = torch.sigmoid(outputs.logits).cpu().numpy()
        return np.max(probs, axis=0)

    size_mb = compute_artifact_size_mb(ckpt_dir)
    cpu_ms = measure_cpu_latency_ms(
        predict_single_fn=_predict_single_cpu,
        sample_texts=x_test,
        warmup_count=warmup_count,
        measure_count=measure_count,
    )

    return {
        "model_key": model_key,
        "display_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
        "metrics": metrics,
        "y_prob": test_probs,
        "y_pred": y_pred,
        "model_size_mb": size_mb,
        "cpu_latency_ms_per_clause": cpu_ms,
    }


def generate_evaluation_charts(
    comparison_df: pd.DataFrame,
    rare_df: pd.DataFrame,
    confusions: Sequence[Mapping[str, Any]],
    per_label_df: pd.DataFrame,
    evaluated_keys: Sequence[str],
    reports_dir: Path,
    chart_dpi: int,
) -> list[Path]:
    """Create matplotlib comparison, rare-label, confusion, and per-label charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Model comparison chart (Micro-F1, Macro-F1, Macro-F1 present)
    present_df = comparison_df[comparison_df["status"] == "evaluated"]
    if not present_df.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(present_df))
        width = 0.25
        ax.bar(x - width, present_df["micro_f1"], width, label="Micro-F1")
        ax.bar(x, present_df["macro_f1"], width, label="Macro-F1 (all 42)")
        ax.bar(
            x + width,
            present_df["macro_f1_present_labels"],
            width,
            label="Macro-F1 (present 41)",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(present_df["display_name"], rotation=15, ha="right")
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("F1 Score")
        ax.set_title("ContractGuard Model Comparison (Test Set)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        out_path = reports_dir / "model_comparison.png"
        fig.savefig(out_path, dpi=chart_dpi)
        plt.close(fig)
        created.append(out_path)

    # 2. Rare labels F1 chart (<30 train examples)
    if not rare_df.empty and evaluated_keys:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(rare_df))
        n_models = len(evaluated_keys)
        width = min(0.35, 0.75 / max(1, n_models))
        for idx, model_key in enumerate(evaluated_keys):
            offset = (idx - (n_models - 1) / 2.0) * width
            ax.bar(
                x + offset,
                rare_df[f"{model_key}_f1"],
                width,
                label=MODEL_DISPLAY_NAMES.get(model_key, model_key),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [
                f"{row.label}\n(train={row.train_support}, test={row.test_support})"
                for row in rare_df.itertuples()
            ],
            rotation=15,
            ha="right",
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Test F1 Score")
        ax.set_title("Rare Labels (<30 Train Examples) F1 Comparison")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        out_path = reports_dir / "rare_labels_f1.png"
        fig.savefig(out_path, dpi=chart_dpi)
        plt.close(fig)
        created.append(out_path)

    # 3. Top 10 most confused label pairs
    if confusions:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        pair_labels = [
            f"{item['true_label']} -> {item['predicted_label']}"
            for item in reversed(confusions)
        ]
        pair_counts = [item["count"] for item in reversed(confusions)]
        ax.barh(pair_labels, pair_counts, color="#d95f02")
        ax.set_xlabel("Confusion Count (Test Set)")
        ax.set_title("Top Confused Label Pairs (True -> Predicted)")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        out_path = reports_dir / "top_confusions.png"
        fig.savefig(out_path, dpi=chart_dpi)
        plt.close(fig)
        created.append(out_path)

    # 4. Per-label F1 across all 42 labels (sorted by primary evaluated model)
    if not per_label_df.empty and evaluated_keys:
        primary_col = f"{evaluated_keys[-1]}_f1"
        sorted_df = per_label_df.sort_values(primary_col, ascending=True)
        fig, ax = plt.subplots(figsize=(10, 12))
        y_pos = np.arange(len(sorted_df))
        height = min(0.35, 0.75 / max(1, len(evaluated_keys)))
        for idx, model_key in enumerate(evaluated_keys):
            offset = (idx - (len(evaluated_keys) - 1) / 2.0) * height
            ax.barh(
                y_pos + offset,
                sorted_df[f"{model_key}_f1"],
                height,
                label=MODEL_DISPLAY_NAMES.get(model_key, model_key),
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_df["label"], fontsize=8)
        ax.set_xlim(0.0, 1.05)
        ax.set_xlabel("Test F1 Score")
        ax.set_title("Per-Label Test F1 Across All CUAD Labels")
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        out_path = reports_dir / "per_label_f1.png"
        fig.savefig(out_path, dpi=chart_dpi)
        plt.close(fig)
        created.append(out_path)

    return created


def run_evaluation(
    config_path: Path,
    require_all: bool = False,
    error_model_key: str | None = None,
) -> dict[str, Any]:
    """Run Stage 4 evaluation across available models and write all reports."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    paths = cfg["resolved_paths"]
    prep_cfg = cfg["data_prep"]
    train_cfg = cfg["training"]
    eval_cfg = cfg["evaluation"]

    reports_dir = Path(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    label_list = load_label_list(Path(paths["cuad_label_map_json"]))
    df_train = pd.read_parquet(paths["cuad_train_parquet"])
    df_test = pd.read_parquet(paths["cuad_test_parquet"])

    x_test = df_test["text"].astype(str).tolist()
    y_test = np.vstack(
        [np.asarray(vec, dtype=np.int64) for vec in df_test["multi_hot"].tolist()]
    )

    train_counts: Counter[str] = Counter()
    for labels in df_train["labels"]:
        for lbl in labels:
            train_counts[str(lbl)] += 1

    test_counts: Counter[str] = Counter()
    for labels in df_test["labels"]:
        for lbl in labels:
            test_counts[str(lbl)] += 1

    warmup_count = int(eval_cfg["latency_warmup_clauses"])
    measure_count = int(eval_cfg["latency_num_clauses"])
    top_k_confusions = int(eval_cfg["top_confusion_pairs"])
    num_error_samples = int(eval_cfg["num_error_samples"])
    chart_dpi = int(eval_cfg["chart_dpi"])
    rare_threshold = int(prep_cfg["rare_label_threshold"])

    evaluated_models: dict[str, dict[str, Any]] = {}
    missing_models: list[str] = []

    baseline_path = Path(paths["baseline_model_path"])
    if baseline_path.exists():
        evaluated_models["baseline"] = _evaluate_baseline_model(
            model_path=baseline_path,
            x_test=x_test,
            y_test=y_test,
            label_list=label_list,
            warmup_count=warmup_count,
            measure_count=measure_count,
        )
    else:
        missing_models.append("baseline")

    for model_key in ("legal_bert", "deberta"):
        ckpt_dir = Path(paths[f"{model_key}_dir"])
        if ckpt_dir.exists() and (ckpt_dir / "thresholds.json").exists():
            evaluated_models[model_key] = _evaluate_transformer_model(
                model_key=model_key,
                ckpt_dir=ckpt_dir,
                x_test=x_test,
                y_test=y_test,
                label_list=label_list,
                max_length=int(train_cfg["max_length"]),
                stride=int(train_cfg["stride"]),
                eval_batch_size=int(train_cfg["eval_batch_size"]),
                warmup_count=warmup_count,
                measure_count=measure_count,
            )
        else:
            missing_models.append(model_key)

    if require_all and missing_models:
        raise FileNotFoundError(
            f"Missing trained model checkpoints required for full comparison: {missing_models}"
        )
    if not evaluated_models:
        raise FileNotFoundError(
            "No trained models found to evaluate. Run Stage 2 (src.baseline) "
            "and/or Stage 3 (src.train) first."
        )

    comparison_rows: list[dict[str, Any]] = []
    for key in ("baseline", "legal_bert", "deberta"):
        if key in evaluated_models:
            res = evaluated_models[key]
            m = res["metrics"]
            comparison_rows.append(
                {
                    "model_key": key,
                    "display_name": res["display_name"],
                    "status": "evaluated",
                    "micro_f1": m["micro_f1"],
                    "macro_f1": m["macro_f1"],
                    "macro_f1_present_labels": m["macro_f1_present_labels"],
                    "model_size_mb": res["model_size_mb"],
                    "cpu_latency_ms_per_clause": res["cpu_latency_ms_per_clause"],
                }
            )
        else:
            comparison_rows.append(
                {
                    "model_key": key,
                    "display_name": MODEL_DISPLAY_NAMES[key],
                    "status": "missing_checkpoint",
                    "micro_f1": None,
                    "macro_f1": None,
                    "macro_f1_present_labels": None,
                    "model_size_mb": None,
                    "cpu_latency_ms_per_clause": None,
                }
            )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(paths["comparison_csv"], index=False)

    per_label_df = build_per_label_comparison_table(
        evaluated_models=evaluated_models,
        train_counts=train_counts,
        test_counts=test_counts,
        label_list=label_list,
    )
    per_label_df.to_csv(paths["per_label_comparison_csv"], index=False)

    rare_df = build_rare_labels_table(
        evaluated_models=evaluated_models,
        train_counts=train_counts,
        test_counts=test_counts,
        label_list=label_list,
        rare_threshold=rare_threshold,
    )
    rare_df.to_csv(paths["rare_labels_csv"], index=False)

    # Select primary model for confusion & 30 wrong-prediction error analysis.
    if error_model_key is not None:
        if error_model_key not in evaluated_models:
            raise ValueError(
                f"Requested error_model_key {error_model_key!r} is not among "
                f"evaluated models: {list(evaluated_models.keys())}"
            )
        primary_key = error_model_key
    else:
        preferred_order: Sequence[str] = eval_cfg["preferred_error_model_order"]
        primary_key = next(
            k for k in preferred_order if k in evaluated_models
        )

    primary_res = evaluated_models[primary_key]
    confusions = compute_top_confusions(
        y_true=y_test,
        y_pred=primary_res["y_pred"],
        label_list=label_list,
        top_k=top_k_confusions,
    )
    pd.DataFrame(confusions).to_csv(paths["confusion_top10_csv"], index=False)

    error_samples = collect_error_samples(
        df_test=df_test,
        y_true=y_test,
        y_prob=primary_res["y_prob"],
        y_pred=primary_res["y_pred"],
        label_list=label_list,
        num_samples=num_error_samples,
        seed=seed,
    )
    error_df = pd.DataFrame(error_samples)
    error_df.to_csv(paths["error_analysis_csv"], index=False)
    with Path(paths["error_analysis_json"]).open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "analyzed_model": primary_key,
                "num_samples": len(error_samples),
                "samples": error_samples,
            },
            handle,
            indent=2,
        )

    chart_paths = generate_evaluation_charts(
        comparison_df=comparison_df,
        rare_df=rare_df,
        confusions=confusions,
        per_label_df=per_label_df,
        evaluated_keys=list(evaluated_models.keys()),
        reports_dir=reports_dir,
        chart_dpi=chart_dpi,
    )

    summary_payload = {
        "evaluated_models": list(evaluated_models.keys()),
        "missing_models": missing_models,
        "error_analysis_model": primary_key,
        "comparison": comparison_rows,
        "rare_labels": rare_df.to_dict(orient="records"),
        "top_confusions": confusions,
        "charts": [str(p) for p in chart_paths],
    }
    with Path(paths["comparison_json"]).open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print("=== Stage 4 Model Comparison ===")
    print(comparison_df.to_string(index=False))
    print(f"\n=== Rare Labels (<{rare_threshold} Train Examples) ===")
    print(rare_df.to_string(index=False))
    print(f"\n=== Top {len(confusions)} Most Confused Label Pairs ({primary_key}) ===")
    for item in confusions:
        print(
            f"  {item['rank']:2d}. {item['true_label']} -> {item['predicted_label']}: "
            f"{item['count']}"
        )
    print(
        f"\nSaved {len(error_samples)} wrong predictions ({primary_key}) to "
        f"{paths['error_analysis_csv']} and {len(chart_paths)} charts to {reports_dir}."
    )

    return summary_payload


def main() -> None:
    """CLI entrypoint for Stage 4 model evaluation and error analysis."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(
        description="Compare baseline and transformer models and run error analysis."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Fail if baseline, legal_bert, or deberta checkpoints are missing.",
    )
    parser.add_argument(
        "--error-model",
        type=str,
        default=None,
        help="Optional model key (baseline, legal_bert, deberta) for confusion & 30-sample error analysis.",
    )
    args = parser.parse_args()
    run_evaluation(
        config_path=args.config,
        require_all=args.require_all,
        error_model_key=args.error_model,
    )


if __name__ == "__main__":
    main()
