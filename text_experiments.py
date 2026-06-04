from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DEFAULT_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": "f1",
    "roc_auc": "roc_auc",
}


@dataclass
class SearchResult:
    best_params: Dict[str, Any]
    best_score: float
    cv_results: pd.DataFrame


def build_cv(seed: int = 42, n_splits: int = 5) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def baseline_models(seed: int = 42) -> List[Tuple[str, Pipeline]]:
    return [
        (
            "count_logreg",
            Pipeline(
                [
                    ("vectorizer", CountVectorizer()),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "tfidf_logreg",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer()),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "hashing_logreg",
            Pipeline(
                [
                    ("vectorizer", HashingVectorizer(n_features=2**18, alternate_sign=False)),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
    ]


def improved_models(seed: int = 42) -> List[Tuple[str, Pipeline]]:
    return [
        (
            "tfidf_bigrams_logreg",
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
            "tfidf_linear_svc",
            Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=5, max_df=0.95)),
                    ("classifier", LinearSVC(random_state=seed, dual="auto")),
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
    ]


def evaluate_models_cv(
    models: Sequence[Tuple[str, Any]],
    X: Iterable[str],
    y: Sequence[int],
    *,
    cv: StratifiedKFold | None = None,
    scoring: Dict[str, Any] | None = None,
    n_jobs: int = -1,
) -> pd.DataFrame:
    cv = cv or build_cv()
    scoring = scoring or DEFAULT_SCORING

    rows: List[Dict[str, Any]] = []
    for model_name, model in models:
        scores = cross_validate(
            clone(model),
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            return_train_score=False,
        )
        row: Dict[str, Any] = {"model": model_name}
        for metric_name in scoring:
            test_key = f"test_{metric_name}"
            row[metric_name] = float(np.mean(scores[test_key]))
            row[f"{metric_name}_std"] = float(np.std(scores[test_key]))
        row["fit_time"] = float(np.mean(scores["fit_time"]))
        rows.append(row)

    return pd.DataFrame(rows).sort_values(by="f1", ascending=False).reset_index(drop=True)


def fit_linear_model_and_get_top_features(
    pipeline: Pipeline,
    X: Sequence[str],
    y: Sequence[int],
    *,
    top_n: int = 15,
) -> pd.DataFrame:
    fitted = clone(pipeline).fit(X, y)
    vectorizer = fitted.named_steps["vectorizer"]
    classifier = fitted.named_steps["classifier"]

    if hasattr(classifier, "base_estimator"):
        estimator = classifier.base_estimator
    else:
        estimator = classifier

    if not hasattr(estimator, "coef_"):
        raise ValueError("Feature importance is only available for linear models with coef_.")

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    weights = estimator.coef_[0]
    top_idx = np.argsort(weights)[-top_n:][::-1]
    bottom_idx = np.argsort(weights)[:top_n]

    top_positive = pd.DataFrame(
        {"feature": feature_names[top_idx], "weight": weights[top_idx], "direction": "fake"}
    )
    top_negative = pd.DataFrame(
        {"feature": feature_names[bottom_idx], "weight": weights[bottom_idx], "direction": "real"}
    )
    return pd.concat([top_positive, top_negative], ignore_index=True)


def build_tuning_search(seed: int = 42, n_iter: int = 20, n_splits: int = 5) -> RandomizedSearchCV:
    pipeline = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            ("classifier", LinearSVC(random_state=seed, dual="auto")),
        ]
    )

    param_distributions = {
        "vectorizer__ngram_range": [(1, 1), (1, 2)],
        "vectorizer__min_df": [3, 5, 7, 10],
        "vectorizer__max_df": [0.9, 0.95, 0.98],
        "vectorizer__sublinear_tf": [True, False],
        "classifier__C": loguniform(1e-2, 10),
    }

    return RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="f1",
        n_jobs=-1,
        cv=build_cv(seed=seed, n_splits=n_splits),
        verbose=1,
        random_state=seed,
        refit=True,
    )


def summarize_search(search: RandomizedSearchCV, top_n: int = 10) -> SearchResult:
    results = pd.DataFrame(search.cv_results_).sort_values(by="rank_test_score").reset_index(drop=True)
    columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "param_vectorizer__ngram_range",
        "param_vectorizer__min_df",
        "param_vectorizer__max_df",
        "param_vectorizer__sublinear_tf",
        "param_classifier__C",
    ]
    return SearchResult(
        best_params=search.best_params_,
        best_score=float(search.best_score_),
        cv_results=results.loc[: top_n - 1, columns].copy(),
    )
