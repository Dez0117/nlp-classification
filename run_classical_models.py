from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from welfake_utils import DEFAULT_DATASET_PATH, dataset_summary, load_welfake_dataset, save_summary


def get_probability_like_scores(model: Any, X_test: Any) -> Any:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return None


def evaluate_pipeline(
    name: str,
    model: Pipeline,
    X_train: Iterable[str],
    X_test: Iterable[str],
    y_train: Iterable[int],
    y_test: Iterable[int],
) -> Dict[str, Any]:
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    y_pred = model.predict(X_test)
    y_score = get_probability_like_scores(model, X_test)

    metrics: Dict[str, Any] = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "train_seconds": train_seconds,
    }
    if y_score is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, y_score)
    else:
        metrics["roc_auc"] = None

    return metrics


def build_models(seed: int) -> List[Tuple[str, Pipeline]]:
    return [
        (
            "count_logreg_baseline",
            Pipeline(
                [
                    ("vectorizer", CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.95)),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "tfidf_logreg_baseline",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.95)),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "tfidf_selectk_logreg",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.95)),
                    ("selector", SelectKBest(score_func=chi2, k=20000)),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "hashing_logreg",
            Pipeline(
                [
                    ("vectorizer", HashingVectorizer(stop_words="english", ngram_range=(1, 2), n_features=2**18, alternate_sign=False)),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "tfidf_svd_mlp",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.95)),
                    ("svd", TruncatedSVD(n_components=300, random_state=seed)),
                    ("classifier", MLPClassifier(hidden_layer_sizes=(256, 64), max_iter=30, random_state=seed, early_stopping=True)),
                ]
            ),
        ),
        (
            "tfidf_linear_svc_calibrated",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.95)),
                    ("classifier", CalibratedClassifierCV(LinearSVC(random_state=seed, dual="auto"), cv=3)),
                ]
            ),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classical text-classification experiments on WELFake.")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--sample-size", type=int, default=20000, help="Use 0 to train on the full cleaned dataset.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/classical"))
    args = parser.parse_args()

    sample_size = None if args.sample_size == 0 else args.sample_size
    df = load_welfake_dataset(args.dataset_path, sample_size=sample_size, seed=args.seed)
    summary = dataset_summary(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["content"],
        df["label"],
        test_size=args.test_size,
        stratify=df["label"],
        random_state=args.seed,
    )

    results = []
    for name, model in build_models(args.seed):
        print(f"Training {name} ...")
        metrics = evaluate_pipeline(name, model, X_train, X_test, y_train, y_test)
        results.append(metrics)
        print(json.dumps(metrics, indent=2))

    results_df = pd.DataFrame(results).sort_values(by="f1", ascending=False).reset_index(drop=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(args.output_dir / "metrics.csv", index=False)
    save_summary(summary, args.output_dir / "dataset_summary.json")

    print("\nFinal ranking:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
