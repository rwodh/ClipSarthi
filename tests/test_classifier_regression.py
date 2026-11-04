"""
Regression test for the Naive Bayes content classifier.

Purpose
-------
Pins the saved classifier so that any future change — dependency upgrade,
pickle version mismatch, replaced model file — shows up here as a clear
failure instead of a buried warning in the logs.

Two checks do different jobs:

1. test_predictions_match_snapshot compares the predictions for all 200
   dataset rows with a frozen snapshot, so any drift fails exactly, with no
   accuracy threshold involved.

2. test_heldout_accuracy_on_notebook_split reports the honest number. The
   notebook splits without stratification, so notebook_split() does the same.
   A stratified split with the same seed selects different rows, 32 of the 40
   of which were training rows, and that is where the old 97.5% figure came
   from.

Regenerating the snapshot
-------------------------
Only after a deliberate, approved retrain:

    uv run python -m tests.test_classifier_regression --regenerate-snapshot
"""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from config import MODELS_DIR, DATASET_PATH

# ── Configuration ──────────────────────────────────────────────────────────────
SNAPSHOT_PATH      = Path(__file__).parent / "fixtures" / "classifier_predictions.json"
ACCURACY_THRESHOLD = 0.70   # saved model scores 0.725 on the notebook's held-out split

# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def models():
    """Load the saved classifier and vectorizer once for the whole module."""
    clf = joblib.load(MODELS_DIR / "content_classifier.pkl")
    vec = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    return clf, vec


def notebook_split():
    """
    Rebuilds the held-out rows of ml_classifier.ipynb. This mirrors the
    notebook: a plain shuffle with test_size=0.2 and random_state=42, without
    stratification. The split depends only on the row count and the seed.
    """
    df  = pd.read_csv(DATASET_PATH)
    idx = np.arange(len(df))
    _, test_idx = train_test_split(idx, test_size=0.2, random_state=42)
    return df["text"].iloc[test_idx], df["category"].iloc[test_idx]


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_models_load(models):
    """Pickle files exist and deserialise without error."""
    clf, vec = models
    assert clf is not None
    assert vec is not None


def test_vectorizer_output_shape(models):
    """Vectorizer produces a matrix whose column count matches the vocabulary."""
    _, vec    = models
    X_test, _ = notebook_split()
    X_vec     = vec.transform(X_test)
    assert X_vec.shape[0] == len(X_test)
    assert X_vec.shape[1] == len(vec.vocabulary_)


def test_predictions_match_snapshot(models):
    """
    Predictions on all 200 rows equal the frozen snapshot exactly. A failure
    means the model, sklearn or numpy changed behaviour. Investigate it; do not
    regenerate the snapshot to make it pass.
    """
    clf, vec = models
    df       = pd.read_csv(DATASET_PATH)
    snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    predictions = clf.predict(vec.transform(df["text"])).tolist()

    assert snapshot["n_rows"] == len(df)
    assert predictions == snapshot["predictions"]


def test_heldout_accuracy_on_notebook_split(models):
    """
    Accuracy on the notebook's real held-out split stays above the threshold.

    Known value: 0.725 (29 of 40 rows), Wilson 95% interval 0.572–0.839. With
    n = 40 each row is worth 2.5 points, so this guards against a large drop
    only. The exact guard is test_predictions_match_snapshot.
    """
    clf, vec       = models
    X_test, y_test = notebook_split()
    accuracy       = accuracy_score(y_test, clf.predict(vec.transform(X_test)))

    print(f"\nClassifier accuracy on the notebook held-out split: {accuracy:.4f} "
          f"(threshold: {ACCURACY_THRESHOLD:.2f})")

    assert accuracy >= ACCURACY_THRESHOLD


def test_predict_category_returns_expected_keys():
    """
    predict_category() returns the expected keys so callers never get a
    silent KeyError downstream.
    """
    from ml.predictor import predict_category

    X_test, _   = notebook_split()
    sample_text = X_test.iloc[0]
    result      = predict_category(sample_text)

    assert result["success"] is True
    assert "category"        in result
    assert "confidence"      in result
    assert "top_predictions" in result
    assert isinstance(result["top_predictions"], list)
    assert len(result["top_predictions"]) > 0


# ── Snapshot regeneration ──────────────────────────────────────────────────────

def _regenerate_snapshot():
    clf = joblib.load(MODELS_DIR / "content_classifier.pkl")
    vec = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    df  = pd.read_csv(DATASET_PATH)

    snapshot = {
        "sklearn_version": sklearn.__version__,
        "n_rows":          len(df),
        "model_sha256": {
            name: hashlib.sha256((MODELS_DIR / name).read_bytes()).hexdigest()
            for name in ("content_classifier.pkl", "tfidf_vectorizer.pkl")
        },
        "predictions": clf.predict(vec.transform(df["text"])).tolist(),
    }

    SNAPSHOT_PATH.parent.mkdir(exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] != ["--regenerate-snapshot"]:
        sys.exit("usage: python -m tests.test_classifier_regression --regenerate-snapshot")
    _regenerate_snapshot()
