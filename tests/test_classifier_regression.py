"""
Regression test for the Naive Bayes content classifier.

Purpose
-------
Pins the classifier's accuracy on a fixed train/test split so that any
future change — dependency upgrade, retraining, pickle version mismatch —
that silently shifts the numbers shows up here as a clear failure instead
of a buried warning in the logs.

The split mirrors ml_classifier.ipynb exactly:
    test_size=0.2, random_state=42, stratify=y

ACCURACY_THRESHOLD is intentionally set 5 percentage points below the
known baseline so the test doesn't become a flaky burden on normal runs
(minor float variance between sklearn patch versions is expected), while
still catching a real regression. Update it deliberately if you retrain
the model on new data.
"""

import joblib
import pandas as pd
import pytest

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from config import MODELS_DIR, DATASET_PATH

# ── Configuration ──────────────────────────────────────────────────────────────
ACCURACY_THRESHOLD = 0.92   # tightened from 0.75 after confirming 97.5% baseline

# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def models():
    """Load the saved classifier and vectorizer once for the whole module."""
    clf = joblib.load(MODELS_DIR / "content_classifier.pkl")
    vec = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    return clf, vec


@pytest.fixture(scope="module")
def test_split():
    """
    Reconstruct the held-out test set using the same parameters as the
    training notebook, so the accuracy here is directly comparable to the
    number recorded there.
    """
    df = pd.read_csv(DATASET_PATH)
    X  = df["text"]
    y  = df["category"]
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    return X_test, y_test


# ── Tests ──────────────────────────────────────────────────────────────────────

def test_models_load(models):
    """Pickle files exist and deserialise without error."""
    clf, vec = models
    assert clf is not None
    assert vec is not None


def test_vectorizer_output_shape(models, test_split):
    """Vectorizer produces a matrix whose column count matches the vocabulary."""
    _, vec    = models
    X_test, _ = test_split
    X_vec     = vec.transform(X_test)
    assert X_vec.shape[0] == len(X_test)
    assert X_vec.shape[1] == len(vec.vocabulary_)


def test_classifier_accuracy_regression(models, test_split):
    """
    Accuracy on the fixed held-out split must stay above ACCURACY_THRESHOLD.

    If this test fails after a dependency upgrade (e.g. a new sklearn patch
    version), first check whether the accuracy merely drifted by a fraction
    of a percent — that is acceptable. A drop of several points signals a
    real problem: check for a pickle/sklearn version mismatch
    (InconsistentVersionWarning) and consider retraining + re-saving the
    models with the current sklearn version.
    """
    clf, vec       = models
    X_test, y_test = test_split
    X_vec          = vec.transform(X_test)
    y_pred         = clf.predict(X_vec)
    accuracy       = accuracy_score(y_test, y_pred)

    print(f"\nClassifier accuracy on held-out test set: {accuracy:.4f} "
          f"(threshold: {ACCURACY_THRESHOLD:.2f})")

    assert accuracy >= ACCURACY_THRESHOLD, (
        f"Classifier accuracy {accuracy:.4f} fell below the regression "
        f"threshold of {ACCURACY_THRESHOLD:.2f}. This may indicate a "
        f"sklearn version mismatch — check for InconsistentVersionWarning "
        f"and consider retraining the model with the current sklearn version."
    )


def test_predict_category_returns_expected_keys(models, test_split):
    """
    predict_category() returns the expected keys so callers never get a
    silent KeyError downstream.
    """
    from ml.predictor import predict_category

    X_test, _   = test_split
    sample_text = X_test.iloc[0]
    result      = predict_category(sample_text)

    assert result["success"] is True
    assert "category"        in result
    assert "confidence"      in result
    assert "top_predictions" in result
    assert isinstance(result["top_predictions"], list)
    assert len(result["top_predictions"]) > 0