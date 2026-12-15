"""Stage 3: Transformer fine-tuning for ContractGuard.

Fine-tunes multi-label transformer classifiers (nlpaueb/legal-bert-base-uncased
or microsoft/deberta-v3-base, selected via config.yaml) using BCEWithLogitsLoss
with clamped pos_weight, sliding-window chunking (max_length=512, stride=128)
with max-probability aggregation across windows, mixed precision (fp16), early
stopping on validation macro-F1, and validation per-label threshold tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from src.baseline import (
    evaluate_predictions,
    load_label_list,
    load_split_dataframe,
    tune_per_label_thresholds,
)
from src.data_prep import load_config, set_seed


def compute_pos_weights(
    y_train: np.ndarray,
    max_pos_weight: float,
) -> torch.Tensor:
    """Compute clamped per-class positive weights (neg / pos) for BCEWithLogitsLoss."""
    if y_train.ndim != 2:
        raise ValueError(f"Expected 2D multi-hot label array, got shape {y_train.shape}.")

    num_samples = float(y_train.shape[0])
    pos_counts = np.sum(y_train, axis=0).astype(np.float64)
    neg_counts = num_samples - pos_counts
    raw_weights = neg_counts / np.maximum(pos_counts, 1.0)
    clamped = np.clip(raw_weights, 1.0, float(max_pos_weight))
    return torch.tensor(clamped, dtype=torch.float32)


def build_sliding_windows(
    texts: Sequence[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    stride: int,
    labels: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Tokenize texts into overlapping sliding windows up to max_length.

    For texts exceeding the model's content capacity, chunks overlap by `stride`
    tokens and retain `example_idx` so window probabilities can be max-pooled
    back to each clause.
    """
    if labels is not None and len(labels) != len(texts):
        raise ValueError(
            f"texts ({len(texts)}) and labels ({len(labels)}) length mismatch."
        )

    num_special = tokenizer.num_special_tokens_to_add(pair=False)
    content_max = max_length - num_special
    if content_max <= 0:
        raise ValueError(
            f"max_length ({max_length}) must exceed special token count ({num_special})."
        )
    if not (0 <= stride < content_max):
        raise ValueError(
            f"stride ({stride}) must satisfy 0 <= stride < content_max ({content_max})."
        )

    step = content_max - stride
    windows: list[dict[str, Any]] = []

    for example_idx, text in enumerate(texts):
        encoded = tokenizer(
            str(text),
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )
        token_ids: list[int] = list(encoded["input_ids"])

        if len(token_ids) <= content_max:
            chunk_starts = [0]
        else:
            chunk_starts = []
            start = 0
            while start < len(token_ids):
                chunk_starts.append(start)
                if start + content_max >= len(token_ids):
                    break
                start += step

        for start in chunk_starts:
            chunk_ids = token_ids[start : start + content_max]
            input_ids = tokenizer.build_inputs_with_special_tokens(chunk_ids)
            item: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "example_idx": example_idx,
            }
            if labels is not None:
                item["labels"] = labels[example_idx].astype(np.float32)
            windows.append(item)

    return windows


class SlidingWindowDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset wrapping pre-tokenized sliding-window clause chunks."""

    def __init__(self, windows: Sequence[dict[str, Any]]) -> None:
        self.windows = list(windows)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.windows[index]


def collate_window_batch(
    batch: Sequence[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Pad variable-length sliding windows dynamically within a batch."""
    max_len = max(len(item["input_ids"]) for item in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    example_idx = torch.zeros(batch_size, dtype=torch.long)

    has_labels = "labels" in batch[0]
    labels_list: list[np.ndarray] = []

    for row_idx, item in enumerate(batch):
        seq_len = len(item["input_ids"])
        input_ids[row_idx, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[row_idx, :seq_len] = torch.tensor(
            item["attention_mask"], dtype=torch.long
        )
        example_idx[row_idx] = int(item["example_idx"])
        if has_labels:
            labels_list.append(np.asarray(item["labels"], dtype=np.float32))

    result: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "example_idx": example_idx,
    }
    if has_labels:
        result["labels"] = torch.tensor(np.vstack(labels_list), dtype=torch.float32)
    return result


def aggregate_window_probabilities(
    window_probs: np.ndarray,
    example_indices: Sequence[int],
    num_examples: int,
) -> np.ndarray:
    """Take element-wise max probability across sliding windows for each clause."""
    if len(window_probs) != len(example_indices):
        raise ValueError(
            f"window_probs ({len(window_probs)}) and example_indices "
            f"({len(example_indices)}) must have matching lengths."
        )
    if num_examples <= 0:
        raise ValueError(f"num_examples must be positive, got {num_examples}.")

    num_labels = window_probs.shape[1]
    aggregated = np.full((num_examples, num_labels), -1.0, dtype=np.float64)
    idx_arr = np.asarray(example_indices, dtype=np.int64)
    np.maximum.at(aggregated, idx_arr, window_probs.astype(np.float64))

    if np.any(aggregated < 0.0):
        missing = np.where(np.any(aggregated < 0.0, axis=1))[0].tolist()
        raise ValueError(f"Missing window predictions for example indices: {missing[:5]}")
    return aggregated


@torch.no_grad()
def predict_clause_probabilities(
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    num_examples: int,
    device: torch.device,
    use_fp16: bool,
) -> np.ndarray:
    """Run forward pass across windows, apply sigmoid, and max-pool per clause."""
    model.eval()
    all_probs: list[np.ndarray] = []
    all_indices: list[int] = []
    amp_enabled = bool(use_fp16 and device.type == "cuda")

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.amp.autocast(device.type, enabled=amp_enabled):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            probs = torch.sigmoid(logits)

        all_probs.append(probs.detach().cpu().numpy())
        all_indices.extend(batch["example_idx"].tolist())

    stacked_probs = np.vstack(all_probs)
    return aggregate_window_probabilities(
        window_probs=stacked_probs,
        example_indices=all_indices,
        num_examples=num_examples,
    )


def compute_macro_micro_f1(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Compute macro-F1 and micro-F1 at a scalar threshold with zero_division=0."""
    preds = (probs >= threshold).astype(np.int64)
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, preds, average="micro", zero_division=0))
    return macro_f1, micro_f1


def resolve_model_selection(
    cfg: Mapping[str, Any],
    model_key: str | None = None,
) -> tuple[str, str, Path, Path]:
    """Resolve model_key, Hugging Face model ID, checkpoint dir, and metrics path."""
    selected_key = model_key or str(cfg["training"]["active_model"])
    models_map: Mapping[str, str] = cfg["models"]
    if selected_key not in models_map:
        valid = ", ".join(sorted(models_map.keys()))
        raise ValueError(f"Unknown model_key {selected_key!r}. Choose one of: {valid}")

    hf_model_name = str(models_map[selected_key])
    resolved_paths: Mapping[str, str] = cfg["resolved_paths"]

    dir_key = f"{selected_key}_dir"
    if dir_key in resolved_paths:
        checkpoint_dir = Path(resolved_paths[dir_key])
    else:
        checkpoint_dir = Path(resolved_paths["checkpoints_dir"]) / selected_key

    metrics_key = f"{selected_key}_metrics_json"
    if metrics_key in resolved_paths:
        metrics_path = Path(resolved_paths[metrics_key])
    else:
        metrics_path = Path(resolved_paths["reports_dir"]) / f"{selected_key}_metrics.json"

    return selected_key, hf_model_name, checkpoint_dir, metrics_path


def _sync_artifacts_to_drive(source_dir: Path, drive_dir: Path) -> None:
    """Copy best checkpoint and metadata files to Google Drive when specified."""
    drive_dir.mkdir(parents=True, exist_ok=True)
    for item in source_dir.iterdir():
        target = drive_dir / item.name
        if item.is_file():
            shutil.copy2(item, target)


def train_transformer(
    config_path: Path,
    model_key: str | None = None,
    output_dir: Path | None = None,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune a multi-label transformer, early-stop on val macro-F1, and evaluate."""
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_seed(seed)

    selected_key, hf_model_name, default_ckpt_dir, metrics_path = resolve_model_selection(
        cfg, model_key
    )
    save_dir = output_dir.resolve() if output_dir is not None else default_ckpt_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    paths = cfg["resolved_paths"]
    train_cfg = cfg["training"]
    baseline_cfg = cfg["baseline"]

    max_length = int(train_cfg["max_length"])
    stride = int(train_cfg["stride"])
    batch_size = int(train_cfg["batch_size"])
    eval_batch_size = int(train_cfg["eval_batch_size"])
    grad_accum_steps = int(train_cfg["gradient_accumulation_steps"])
    learning_rate = float(train_cfg["learning_rate"])
    weight_decay = float(train_cfg["weight_decay"])
    warmup_ratio = float(train_cfg["warmup_ratio"])
    max_grad_norm = float(train_cfg["max_grad_norm"])
    num_epochs = int(train_cfg["num_epochs"])
    patience = int(train_cfg["early_stopping_patience"])
    use_fp16_cfg = bool(train_cfg["fp16"])
    pos_weight_max = float(train_cfg["pos_weight_max"])
    default_threshold = float(train_cfg["default_threshold"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_fp16_cfg and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    num_workers = int(train_cfg["num_workers"]) if device.type == "cuda" else 0

    label_list = load_label_list(Path(paths["cuad_label_map_json"]))
    x_train, y_train = load_split_dataframe(Path(paths["cuad_train_parquet"]))
    x_val, y_val = load_split_dataframe(Path(paths["cuad_val_parquet"]))
    x_test, y_test = load_split_dataframe(Path(paths["cuad_test_parquet"]))

    tokenizer = AutoTokenizer.from_pretrained(hf_model_name)
    pad_token_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    )

    train_windows = build_sliding_windows(
        x_train, tokenizer, max_length=max_length, stride=stride, labels=y_train
    )
    val_windows = build_sliding_windows(
        x_val, tokenizer, max_length=max_length, stride=stride
    )
    test_windows = build_sliding_windows(
        x_test, tokenizer, max_length=max_length, stride=stride
    )

    collate_fn = partial(collate_window_batch, pad_token_id=pad_token_id)
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        SlidingWindowDataset(train_windows),
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        SlidingWindowDataset(val_windows),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        SlidingWindowDataset(test_windows),
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    id2label = {idx: label for idx, label in enumerate(label_list)}
    label2id = {label: idx for idx, label in enumerate(label_list)}

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_model_name,
        num_labels=len(label_list),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)

    pos_weights = compute_pos_weights(y_train, max_pos_weight=pos_weight_max).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_params, lr=learning_rate)

    updates_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
    total_steps = updates_per_epoch * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_val_macro_f1 = -1.0
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, Any]] = []

    print(
        f"=== Stage 3 Training: {selected_key} ({hf_model_name}) on {device} "
        f"(fp16={amp_enabled}) ==="
    )
    print(
        f"Windows -> train: {len(train_windows)}, val: {len(val_windows)}, "
        f"test: {len(test_windows)}"
    )

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad()

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["labels"].to(device)

            with torch.amp.autocast(device.type, enabled=amp_enabled):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, targets)
                scaled_loss = loss / grad_accum_steps

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())

            if step_idx % grad_accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        avg_train_loss = running_loss / max(1, len(train_loader))
        val_probs = predict_clause_probabilities(
            model, val_loader, num_examples=len(x_val), device=device, use_fp16=amp_enabled
        )
        val_macro_f1, val_micro_f1 = compute_macro_micro_f1(
            y_val, val_probs, threshold=default_threshold
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 6),
            "val_macro_f1_at_default": round(val_macro_f1, 6),
            "val_micro_f1_at_default": round(val_micro_f1, 6),
        }
        history.append(epoch_record)
        print(
            f"Epoch {epoch}/{num_epochs} | train_loss={avg_train_loss:.4f} | "
            f"val_macro_f1={val_macro_f1:.4f} | val_micro_f1={val_micro_f1:.4f}"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch
            patience_counter = 0
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(best epoch={best_epoch}, val_macro_f1={best_val_macro_f1:.4f})."
                )
                break

    # Reload best checkpoint for validation threshold tuning and test evaluation.
    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir)
    best_model.to(device)

    best_val_probs = predict_clause_probabilities(
        best_model, val_loader, num_examples=len(x_val), device=device, use_fp16=amp_enabled
    )
    thresholds, val_f1s = tune_per_label_thresholds(
        y_true=y_val,
        y_prob=best_val_probs,
        label_list=label_list,
        threshold_min=float(baseline_cfg["threshold_min"]),
        threshold_max=float(baseline_cfg["threshold_max"]),
        threshold_step=float(baseline_cfg["threshold_step"]),
        default_threshold=float(baseline_cfg["default_threshold"]),
    )

    test_probs = predict_clause_probabilities(
        best_model, test_loader, num_examples=len(x_test), device=device, use_fp16=amp_enabled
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
    metrics["model_key"] = selected_key
    metrics["model_name"] = hf_model_name
    metrics["seed"] = seed
    metrics["best_epoch"] = best_epoch
    metrics["best_val_macro_f1_at_default"] = round(best_val_macro_f1, 6)
    metrics["history"] = history
    metrics["split_sizes"] = {
        "train": len(x_train),
        "val": len(x_val),
        "test": len(x_test),
    }

    with (save_dir / "thresholds.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_key": selected_key,
                "model_name": hf_model_name,
                "labels": label_list,
                "thresholds": metrics["thresholds"],
            },
            handle,
            indent=2,
        )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with (save_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    if drive_dir is not None:
        _sync_artifacts_to_drive(save_dir, drive_dir)
        print(f"Synced best checkpoint and artifacts to Google Drive: {drive_dir}")

    print(
        f"\n=== Test Results ({selected_key}) ===\n"
        f"Micro-F1: {metrics['micro_f1']:.4f} | "
        f"Macro-F1 (all {metrics['num_labels']}): {metrics['macro_f1']:.4f} | "
        f"Macro-F1 (present {metrics['num_present_test_labels']}): "
        f"{metrics['macro_f1_present_labels']:.4f}"
    )

    return metrics


def main() -> None:
    """CLI entrypoint for Stage 3 transformer fine-tuning."""
    default_config = Path(__file__).resolve().parent.parent / "config.yaml"
    parser = argparse.ArgumentParser(
        description="Fine-tune multi-label Legal-BERT or DeBERTa-v3-base."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--model-key",
        type=str,
        default=None,
        help="Model key in config.yaml (e.g., legal_bert or deberta). Defaults to training.active_model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override directory to save best model, tokenizer, and thresholds.",
    )
    parser.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Optional Google Drive directory to copy best checkpoint artifacts into.",
    )
    args = parser.parse_args()
    train_transformer(
        config_path=args.config,
        model_key=args.model_key,
        output_dir=args.output_dir,
        drive_dir=args.drive_dir,
    )


if __name__ == "__main__":
    main()
