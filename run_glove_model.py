from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gensim.downloader as api
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from welfake_utils import DEFAULT_DATASET_PATH, load_welfake_dataset, simple_tokenize


def average_embedding(text: str, embeddings: any, vector_size: int) -> np.ndarray:
    tokens = simple_tokenize(text)
    vectors = [embeddings[token] for token in tokens if token in embeddings]
    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GloVe-based averaged-embedding classifier on WELFake.")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--sample-size", type=int, default=12000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/glove"))
    parser.add_argument("--embedding-name", type=str, default="glove-wiki-gigaword-100")
    args = parser.parse_args()

    sample_size = None if args.sample_size == 0 else args.sample_size
    df = load_welfake_dataset(args.dataset_path, sample_size=sample_size, seed=args.seed)
    X_train, X_test, y_train, y_test = train_test_split(
        df["content"],
        df["label"],
        test_size=args.test_size,
        stratify=df["label"],
        random_state=args.seed,
    )

    print(f"Loading embeddings: {args.embedding_name}")
    embeddings = api.load(args.embedding_name)
    vector_size = int(embeddings.vector_size)

    print("Vectorizing training texts ...")
    X_train_vec = np.vstack([average_embedding(text, embeddings, vector_size) for text in X_train])
    print("Vectorizing test texts ...")
    X_test_vec = np.vstack([average_embedding(text, embeddings, vector_size) for text in X_test])

    start = time.perf_counter()
    classifier = LogisticRegression(max_iter=1000, random_state=args.seed)
    classifier.fit(X_train_vec, y_train)
    train_seconds = time.perf_counter() - start

    y_pred = classifier.predict(X_test_vec)
    y_proba = classifier.predict_proba(X_test_vec)[:, 1]

    metrics = {
        "model": f"{args.embedding_name}_avg_logreg",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "train_seconds": train_seconds,
        "vector_size": vector_size,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(args.output_dir / "metrics.csv", index=False)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
