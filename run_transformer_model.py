from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from welfake_utils import DEFAULT_DATASET_PATH, load_welfake_dataset


DEFAULT_MODEL_NAME = "distilbert-base-uncased"
DEFAULT_OUTPUT_DIR = Path("artifacts/transformer")
DEFAULT_MAX_LENGTH = 256
LONGFORMER_DEFAULT_MAX_LENGTH = 1024

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "distilbert-base-uncased": {"default_max_length": 256, "optional": False},
    "bert-base-uncased": {"default_max_length": 256, "optional": False},
    "roberta-base": {"default_max_length": 256, "optional": False},
    "microsoft/deberta-v3-small": {"default_max_length": 256, "optional": False},
    "microsoft/deberta-v3-base": {"default_max_length": 256, "optional": False},
    "allenai/longformer-base-4096": {"default_max_length": LONGFORMER_DEFAULT_MAX_LENGTH, "optional": True},
}


@dataclass
class RunMetadata:
    model_name: str
    run_name: str
    run_started_at_utc: str
    dataset_path: str
    sample_size: int | None
    max_length: int
    epochs: float
    batch_size: int
    learning_rate: float
    weight_decay: float
    seed: int
    fp16: bool
    dry_run: bool
    device: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a Hugging Face transformer for fake-news sequence classification on WELFake."
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--sample-size", type=int, default=2000, help="Use 0 to train on the full processed dataset.")
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision when CUDA is available.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check data loading, tokenization, and one small batch without full training.",
    )
    return parser.parse_args()


def import_transformer_stack() -> dict[str, Any]:
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise SystemExit(
            "Transformer experiment dependencies are missing. Install: torch, transformers, datasets, accelerate"
            " and, for some tokenizers such as DeBERTa, sentencepiece."
        ) from exc

    return {
        "torch": torch,
        "Dataset": Dataset,
        "AutoModelForSequenceClassification": AutoModelForSequenceClassification,
        "AutoTokenizer": AutoTokenizer,
        "DataCollatorWithPadding": DataCollatorWithPadding,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
        "set_seed": set_seed,
    }


def sanitize_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def recommended_max_length(model_name: str) -> int:
    preset = MODEL_PRESETS.get(model_name)
    if preset is not None:
        return int(preset["default_max_length"])
    if "longformer" in model_name.lower():
        return LONGFORMER_DEFAULT_MAX_LENGTH
    return DEFAULT_MAX_LENGTH


def warn_if_longformer(model_name: str, max_length: int) -> None:
    if "longformer" not in model_name.lower():
        return
    print(
        "Warning: Longformer is substantially heavier than BERT-like models. "
        f"Current max_length={max_length}. Expect higher memory and slower training."
    )


def build_run_dir(output_root: Path, model_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{sanitize_model_name(model_name)}_{timestamp}"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def load_and_split_data(dataset_path: Path, sample_size: int | None, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_welfake_dataset(dataset_path, sample_size=sample_size, seed=seed)
    train_df, test_df = train_test_split(
        df[["content", "label"]],
        test_size=0.2,
        stratify=df["label"],
        random_state=seed,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def dataset_from_pandas(dataset_cls: Any, df: pd.DataFrame) -> Any:
    return dataset_cls.from_pandas(df.reset_index(drop=True), preserve_index=False)


def tokenize_dataset(dataset: Any, tokenizer: Any, max_length: int) -> Any:
    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        # Transformers provide contextual embeddings, which is why we need tokenization instead of BoW/TF-IDF.
        # For long news articles this truncates the tail, so max_length is a meaningful experimental choice.
        return tokenizer(batch["content"], truncation=True, max_length=max_length)

    encoded = dataset.map(tokenize_batch, batched=True)
    encoded = encoded.remove_columns(["content"])
    encoded = encoded.rename_column("label", "labels")
    return encoded


def compute_metric_bundle(y_true: Iterable[int], y_pred: Iterable[int], y_score: Iterable[float]) -> dict[str, float]:
    y_true_arr = np.asarray(list(y_true))
    y_pred_arr = np.asarray(list(y_pred))
    y_score_arr = np.asarray(list(y_score))
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_score_arr)),
    }


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_predictions(path: Path, texts: Iterable[str], y_true: Iterable[int], y_pred: Iterable[int], y_score: Iterable[float]) -> None:
    rows = zip(texts, y_true, y_pred, y_score)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["content", "y_true", "y_pred", "y_score"])
        writer.writerows(rows)


def run_dry_run(
    tokenizer: Any,
    data_collator_cls: Any,
    train_df: pd.DataFrame,
    max_length: int,
    dataset_cls: Any,
) -> dict[str, Any]:
    preview_df = train_df.head(min(16, len(train_df))).copy()
    preview_ds = dataset_from_pandas(dataset_cls, preview_df)
    encoded_preview = tokenize_dataset(preview_ds, tokenizer, max_length)
    collator = data_collator_cls(tokenizer=tokenizer)
    batch_examples = [encoded_preview[i] for i in range(min(4, len(encoded_preview)))]
    batch = collator(batch_examples)

    return {
        "rows_checked": int(len(preview_df)),
        "max_length": int(max_length),
        "batch_input_shape": list(batch["input_ids"].shape),
        "batch_attention_shape": list(batch["attention_mask"].shape),
        "label_values": sorted(pd.Series(preview_df["label"]).unique().tolist()),
    }


def main() -> None:
    args = parse_args()
    stack = import_transformer_stack()
    torch = stack["torch"]
    Dataset = stack["Dataset"]
    AutoModelForSequenceClassification = stack["AutoModelForSequenceClassification"]
    AutoTokenizer = stack["AutoTokenizer"]
    DataCollatorWithPadding = stack["DataCollatorWithPadding"]
    Trainer = stack["Trainer"]
    TrainingArguments = stack["TrainingArguments"]
    set_seed = stack["set_seed"]

    set_seed(args.seed)

    sample_size = None if args.sample_size == 0 else args.sample_size
    max_length = int(args.max_length or recommended_max_length(args.model_name))
    warn_if_longformer(args.model_name, max_length)

    if not args.dry_run and not torch.cuda.is_available():
        raise SystemExit(
            "No CUDA device detected. Full transformer fine-tuning is intentionally blocked on CPU to avoid very slow runs. "
            "Use --dry-run to validate the pipeline, or rerun on a GPU-enabled environment."
        )

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    run_dir = build_run_dir(args.output_dir, args.model_name)
    run_started_at = datetime.now(timezone.utc).isoformat()
    run_metadata = RunMetadata(
        model_name=args.model_name,
        run_name=run_dir.name,
        run_started_at_utc=run_started_at,
        dataset_path=str(args.dataset_path),
        sample_size=sample_size,
        max_length=max_length,
        epochs=float(args.epochs),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        seed=int(args.seed),
        fp16=bool(args.fp16),
        dry_run=bool(args.dry_run),
        device=device_name,
    )

    train_df, test_df = load_and_split_data(args.dataset_path, sample_size, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    if args.dry_run:
        dry_run_summary = run_dry_run(tokenizer, DataCollatorWithPadding, train_df, max_length, Dataset)
        dry_run_payload = {
            **asdict(run_metadata),
            **dry_run_summary,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
        }
        save_json(run_dir / "dry_run_summary.json", dry_run_payload)
        save_json(run_dir / "training_args.json", asdict(run_metadata))
        print(json.dumps(dry_run_payload, indent=2))
        return

    train_ds = dataset_from_pandas(Dataset, train_df)
    test_ds = dataset_from_pandas(Dataset, test_df)
    tokenized_train = tokenize_dataset(train_ds, tokenizer, max_length)
    tokenized_test = tokenize_dataset(test_ds, tokenizer, max_length)

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        probs = torch.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]
        preds = logits.argmax(axis=1)
        return compute_metric_bundle(labels, preds, probs)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=float(args.epochs),
        per_device_train_batch_size=int(args.batch_size),
        per_device_eval_batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        logging_steps=25,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        seed=int(args.seed),
        fp16=bool(args.fp16),
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    prediction_output = trainer.predict(tokenized_test)
    logits = np.asarray(prediction_output.predictions)
    y_true = np.asarray(prediction_output.label_ids)
    y_score = torch.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]
    y_pred = logits.argmax(axis=1)

    metric_bundle = compute_metric_bundle(y_true, y_pred, y_score)
    classification = classification_report(y_true, y_pred, target_names=["real", "fake"], zero_division=0, output_dict=True)
    confusion = confusion_matrix(y_true, y_pred).tolist()

    metrics_payload: dict[str, Any] = {
        **asdict(run_metadata),
        **metric_bundle,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "run_finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    save_json(run_dir / "metrics.json", metrics_payload)
    pd.DataFrame([metrics_payload]).to_csv(run_dir / "metrics.csv", index=False)
    save_predictions(run_dir / "predictions.csv", test_df["content"], y_true, y_pred, y_score)
    save_json(run_dir / "training_args.json", asdict(run_metadata))
    save_json(run_dir / "classification_report.json", classification)
    pd.DataFrame(confusion, index=["real", "fake"], columns=["pred_real", "pred_fake"]).to_csv(
        run_dir / "confusion_matrix.csv"
    )

    print(json.dumps(metrics_payload, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted by user.") from None
