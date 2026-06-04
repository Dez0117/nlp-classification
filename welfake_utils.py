from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = "https://zenodo.org/records/4561253/files/WELFake_Dataset.csv?download=1"
DEFAULT_DATASET_PATH = Path("data/WELFake_Dataset.csv")


def download_dataset_if_needed(dataset_path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Download the dataset once if it is missing locally."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if not dataset_path.exists():
        print(f"Downloading dataset to {dataset_path} ...")
        urllib.request.urlretrieve(DATA_URL, dataset_path)
    return dataset_path


def load_welfake_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    min_words: int = 10,
    apply_min_words_filter: bool = True,
    drop_duplicates: bool = True,
    sample_size: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load the dataset, build the text column, and optionally apply filters."""
    dataset_path = download_dataset_if_needed(dataset_path)
    df = pd.read_csv(dataset_path)

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df["content"] = (df["title"] + " " + df["text"]).str.replace(r"\s+", " ", regex=True).str.strip()
    df["word_count"] = df["content"].str.split().str.len()

    if apply_min_words_filter:
        df = df[df["word_count"] >= min_words].copy()
    if drop_duplicates:
        df = df.drop_duplicates(subset=["content"]).reset_index(drop=True)

    if sample_size is not None and sample_size > 0 and sample_size < len(df):
        _, df = train_test_split(
            df,
            test_size=sample_size,
            stratify=df["label"],
            random_state=seed,
        )
        df = df.reset_index(drop=True)

    return df


def load_raw_welfake_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    sample_size: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Return the most raw usable version of the dataset for the baseline stage."""
    return load_welfake_dataset(
        dataset_path,
        min_words=0,
        apply_min_words_filter=False,
        drop_duplicates=False,
        sample_size=sample_size,
        seed=seed,
    )


def load_processed_welfake_dataset(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    min_words: int = 10,
    sample_size: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Return the filtered version used in the improvements stage."""
    return load_welfake_dataset(
        dataset_path,
        min_words=min_words,
        apply_min_words_filter=True,
        drop_duplicates=True,
        sample_size=sample_size,
        seed=seed,
    )


def dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return compact dataset statistics for the report."""
    label_share = df["label"].value_counts(normalize=True).sort_index().round(4).to_dict()
    label_counts = df["label"].value_counts().sort_index().to_dict()

    return {
        "rows": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "label_share": {str(k): float(v) for k, v in label_share.items()},
        "word_count": {
            "min": int(df["word_count"].min()),
            "median": float(df["word_count"].median()),
            "mean": float(df["word_count"].mean()),
            "p90": float(df["word_count"].quantile(0.9)),
            "max": int(df["word_count"].max()),
        },
    }


def save_summary(summary: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


TOKEN_RE = re.compile(r"[A-Za-z']+")


def simple_tokenize(text: str) -> list[str]:
    """A lightweight tokenizer that works well enough for averaged embeddings."""
    return [token.lower() for token in TOKEN_RE.findall(text)]
