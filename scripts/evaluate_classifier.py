"""
Honest evaluation of the saved classifier. Writes no files and retrains nothing
on disk.

    uv run python scripts/evaluate_classifier.py

D7  The saved vectoriser and classifier use the notebook's default settings.
E1  Accuracy of the saved model on the notebook's real held-out split. This is
    the number for the shipped artefact.
E2  Accuracy of the method: clones of the saved objects (same settings, no
    fitted state) evaluated with repeated stratified folds on all 200 rows.
    The vectoriser is refitted inside every fold. This estimates the recipe,
    not the saved file.
"""

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
Z_95 = 1.959964


def wilson_interval(correct: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for a proportion."""
    p      = correct / n
    denom  = 1 + Z_95 ** 2 / n
    centre = (p + Z_95 ** 2 / (2 * n)) / denom
    half   = Z_95 * math.sqrt(p * (1 - p) / n + Z_95 ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def main():
    df  = pd.read_csv(ROOT / "data" / "media_dataset.csv")
    clf = joblib.load(ROOT / "models" / "content_classifier.pkl")
    vec = joblib.load(ROOT / "models" / "tfidf_vectorizer.pkl")

    # D7 — settings check
    print(
        "D7 saved settings equal the notebook's defaults:",
        vec.get_params() == TfidfVectorizer().get_params(),
        clf.get_params() == MultinomialNB().get_params(),
    )

    # E1 — the saved model on the notebook's held-out split (no stratification)
    idx = np.arange(len(df))
    _, test_idx = train_test_split(idx, test_size=0.2, random_state=42)
    y_true = df["category"].iloc[test_idx]
    y_pred = clf.predict(vec.transform(df["text"].iloc[test_idx]))

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    low, high = wilson_interval(int((y_true == y_pred).sum()), len(y_true))
    print(
        f"E1 saved model, notebook held-out split (n = {len(y_true)}): "
        f"accuracy {accuracy:.3f} (Wilson 95% {low:.3f}-{high:.3f}), macro-F1 {macro_f1:.3f}"
    )

    # E2 — the method, with the vectoriser refitted inside every fold
    pipeline = make_pipeline(clone(vec), clone(clf))
    folds    = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    scores   = cross_validate(
        pipeline, df["text"], df["category"], cv=folds, scoring=("accuracy", "f1_macro")
    )
    print(
        f"E2 method, 5x10 repeated stratified folds: "
        f"accuracy {scores['test_accuracy'].mean():.3f} ± {scores['test_accuracy'].std():.3f}, "
        f"macro-F1 {scores['test_f1_macro'].mean():.3f} ± {scores['test_f1_macro'].std():.3f}"
    )


if __name__ == "__main__":
    main()
