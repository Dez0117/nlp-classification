from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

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

from welfake_utils import (
    DEFAULT_DATASET_PATH,
    load_processed_welfake_dataset,
    load_raw_welfake_dataset,
)


DEFAULT_CHECKPOINT = "chathurab1120/bert-fake-news-detector"
DEFAULT_ZERO_SHOT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_OUTPUT_DIR = Path("artifacts/transformer_inference")


@dataclass
class RunMetadata:
    mode: str
    model_name: str
    run_name: str
    run_started_at_utc: str
    dataset_path: str
    sample_size: int | None
    max_length: int
    batch_size: int
    seed: int
    processed_data: bool
    candidate_labels: list[str] | None
    hypothesis_template: str | None
    device: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference for external fake-news checkpoints or zero-shot transformer models on WELFake."
    )
    parser.add_argument(
        "--mode",
        choices=["checkpoint", "zero-shot"],
        default="checkpoint",
        help="checkpoint = external fine-tuned classifier, zero-shot = NLI-based classification.",
    )
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fake-label-id",
        type=int,
        default=None,
        help="Override the fake-class id for checkpoints with ambiguous labels such as LABEL_0 / LABEL_1.",
    )
    parser.add_argument(
        "--use-raw-data",
        action="store_true",
        help="Use the raw/minimally prepared dataset instead of the processed deduplicated version.",
    )
    parser.add_argument(
        "--candidate-labels",
        nargs="+",
        default=["real news", "fake news"],
        help="Candidate labels for zero-shot inference.",
    )
    parser.add_argument(
        "--hypothesis-template",
        type=str,
        default="This news article is {}.",
        help="Hypothesis template for zero-shot inference.",
    )
    return parser.parse_args()


def import_transformer_stack() -> dict[str, Any]:
    try:
        import torch
        from transformers import AutoConfig, pipeline
    except ImportError as exc:
        raise SystemExit(
            "Transformer inference dependencies are missing. Install: torch, transformers, datasets, accelerate"
            " and, for some tokenizers such as DeBERTa, sentencepiece."
        ) from exc
    return {"torch": torch, "AutoConfig": AutoConfig, "pipeline": pipeline}


def sanitize_model_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def build_run_dir(output_root: Path, mode: str, model_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_name = f"{mode}_{sanitize_model_name(model_name)}_{timestamp}"
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def load_eval_data(
    dataset_path: Path,
    *,
    processed_data: bool,
    sample_size: int | None,
    seed: int,
) -> pd.DataFrame:
    loader = load_processed_welfake_dataset if processed_data else load_raw_welfake_dataset
    df = loader(dataset_path, sample_size=sample_size, seed=seed)
    _, eval_df = train_test_split(
        df[["content", "label"]],
        test_size=0.2,
        stratify=df["label"],
        random_state=seed,
    )
    return eval_df.reset_index(drop=True)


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


def save_predictions(
    path: Path,
    texts: Iterable[str],
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_score: Iterable[float],
    predicted_label_name: Iterable[str],
) -> None:
    rows = zip(texts, y_true, y_pred, y_score, predicted_label_name)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["content", "y_true", "y_pred", "y_score_fake", "predicted_label_name"])
        writer.writerows(rows)


def normalize_label_name(label: str) -> str:
    return re.sub(r"[^a-z]+", " ", label.lower()).strip()


def infer_fake_label_id(config: Any, explicit_fake_label_id: int | None = None) -> int:
    if explicit_fake_label_id is not None:
        return int(explicit_fake_label_id)
    for raw_id, raw_label in config.id2label.items():
        normalized = normalize_label_name(str(raw_label))
        if "fake" in normalized:
            return int(raw_id)
        if normalized == "label 0":
            continue
    raise SystemExit(
        "Could not infer which classifier label corresponds to the fake-news class from the checkpoint config."
    )


def run_checkpoint_inference(
    *,
    model_name: str,
    eval_df: pd.DataFrame,
    max_length: int,
    batch_size: int,
    fake_label_id_override: int | None,
    torch: Any,
    AutoConfig: Any,
    pipeline_factory: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    config = AutoConfig.from_pretrained(model_name)
    fake_label_id = infer_fake_label_id(config, fake_label_id_override)
    label_lookup = {int(key): str(value) for key, value in config.id2label.items()}
    real_label_name = next(
        (label for label_id, label in label_lookup.items() if label_id != fake_label_id),
        "real",
    )
    fake_label_name = label_lookup.get(fake_label_id, "fake")

    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline_factory(
        "text-classification",
        model=model_name,
        tokenizer=model_name,
        device=device,
    )

    outputs = classifier(
        eval_df["content"].tolist(),
        truncation=True,
        max_length=max_length,
        batch_size=batch_size,
        top_k=None,
    )

    y_true = eval_df["label"].to_numpy(dtype=int)
    y_score_fake: list[float] = []
    y_pred: list[int] = []
    predicted_label_name: list[str] = []

    for sample_scores in outputs:
        by_label = {item["label"]: float(item["score"]) for item in sample_scores}
        fake_score = float(by_label[label_lookup[fake_label_id]])
        y_score_fake.append(fake_score)
        pred_id = int(fake_score >= 0.5)
        y_pred.append(pred_id)
        predicted_label_name.append(fake_label_name if pred_id == 1 else real_label_name)

    extra = {
        "model_labels": label_lookup,
        "fake_label_id": fake_label_id,
        "note": (
            "This is an external fine-tuned checkpoint used for inference only. "
            "If it was trained on WELFake or a related corpus, its score should not be treated "
            "as a fully independent project benchmark."
        ),
    }
    return y_true, np.asarray(y_pred), np.asarray(y_score_fake), predicted_label_name, extra


def run_zero_shot_inference(
    *,
    model_name: str,
    eval_df: pd.DataFrame,
    max_length: int,
    batch_size: int,
    torch: Any,
    pipeline_factory: Any,
    candidate_labels: list[str],
    hypothesis_template: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    if len(candidate_labels) != 2:
        raise SystemExit("Zero-shot mode currently expects exactly two candidate labels.")

    normalized_labels = [normalize_label_name(label) for label in candidate_labels]
    try:
        fake_label_index = next(index for index, label in enumerate(normalized_labels) if "fake" in label)
    except StopIteration as exc:
        raise SystemExit("One of --candidate-labels must contain the word 'fake'.") from exc

    device = 0 if torch.cuda.is_available() else -1
    classifier = pipeline_factory(
        "zero-shot-classification",
        model=model_name,
        device=device,
    )

    y_true = eval_df["label"].to_numpy(dtype=int)
    y_score_fake: list[float] = []
    y_pred: list[int] = []
    predicted_label_name: list[str] = []

    texts = eval_df["content"].tolist()
    for text in texts:
        result = classifier(
            text,
            candidate_labels=candidate_labels,
            hypothesis_template=hypothesis_template,
            multi_label=False,
            truncation=True,
            max_length=max_length,
        )
        score_by_label = {label: float(score) for label, score in zip(result["labels"], result["scores"])}
        fake_score = float(score_by_label[candidate_labels[fake_label_index]])
        y_score_fake.append(fake_score)
        pred_id = int(fake_score >= 0.5)
        y_pred.append(pred_id)
        predicted_label_name.append(candidate_labels[fake_label_index] if pred_id == 1 else candidate_labels[1 - fake_label_index])

    extra = {
        "candidate_labels": candidate_labels,
        "fake_label_index": fake_label_index,
        "hypothesis_template": hypothesis_template,
        "note": (
            "This is a zero-shot NLI-style classifier. It is useful as an external reference point, "
            "but not as a directly comparable in-project trained fake-news detector."
        ),
    }
    return y_true, np.asarray(y_pred), np.asarray(y_score_fake), predicted_label_name, extra


def main() -> None:
    args = parse_args()
    stack = import_transformer_stack()
    torch = stack["torch"]
    AutoConfig = stack["AutoConfig"]
    pipeline_factory = stack["pipeline"]

    model_name = args.model_name or (
        DEFAULT_CHECKPOINT if args.mode == "checkpoint" else DEFAULT_ZERO_SHOT_MODEL
    )
    sample_size = None if args.sample_size == 0 else args.sample_size
    processed_data = not args.use_raw_data

    run_dir = build_run_dir(args.output_dir, args.mode, model_name)
    run_started_at = datetime.now(timezone.utc).isoformat()
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    metadata = RunMetadata(
        mode=args.mode,
        model_name=model_name,
        run_name=run_dir.name,
        run_started_at_utc=run_started_at,
        dataset_path=str(args.dataset_path),
        sample_size=sample_size,
        max_length=int(args.max_length),
        batch_size=int(args.batch_size),
        seed=int(args.seed),
        processed_data=processed_data,
        candidate_labels=args.candidate_labels if args.mode == "zero-shot" else None,
        hypothesis_template=args.hypothesis_template if args.mode == "zero-shot" else None,
        device=device_name,
    )

    eval_df = load_eval_data(
        args.dataset_path,
        processed_data=processed_data,
        sample_size=sample_size,
        seed=args.seed,
    )

    if args.mode == "checkpoint":
        y_true, y_pred, y_score_fake, predicted_label_name, extra = run_checkpoint_inference(
            model_name=model_name,
            eval_df=eval_df,
            max_length=int(args.max_length),
            batch_size=int(args.batch_size),
            fake_label_id_override=args.fake_label_id,
            torch=torch,
            AutoConfig=AutoConfig,
            pipeline_factory=pipeline_factory,
        )
    else:
        y_true, y_pred, y_score_fake, predicted_label_name, extra = run_zero_shot_inference(
            model_name=model_name,
            eval_df=eval_df,
            max_length=int(args.max_length),
            batch_size=int(args.batch_size),
            torch=torch,
            pipeline_factory=pipeline_factory,
            candidate_labels=list(args.candidate_labels),
            hypothesis_template=args.hypothesis_template,
        )

    metric_bundle = compute_metric_bundle(y_true, y_pred, y_score_fake)
    classification = classification_report(y_true, y_pred, target_names=["real", "fake"], zero_division=0, output_dict=True)
    confusion = confusion_matrix(y_true, y_pred).tolist()

    metrics_payload: dict[str, Any] = {
        **metadata.__dict__,
        **metric_bundle,
        "eval_rows": int(len(eval_df)),
        "run_finished_at_utc": datetime.now(timezone.utc).isoformat(),
        **extra,
    }

    save_json(run_dir / "metrics.json", metrics_payload)
    pd.DataFrame([metrics_payload]).to_csv(run_dir / "metrics.csv", index=False)
    save_predictions(run_dir / "predictions.csv", eval_df["content"], y_true, y_pred, y_score_fake, predicted_label_name)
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
