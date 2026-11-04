import joblib
import numpy as np
import streamlit as st

from config import MODELS_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


@st.cache_resource
def _load_models():
    """
    Loads the classifier and TF-IDF vectorizer once per session, on first use.
    Cached the same way every other model in the app is (Whisper, summarizer,
    sentiment) — keeps this module consistent, and lets a missing/corrupt
    model file fail gracefully here instead of crashing the whole app at
    import time.
    """
    clf = joblib.load(MODELS_DIR / "content_classifier.pkl")
    vec = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    return clf, vec


def predict_category(text: str) -> dict:

    try:
        clf, vec      = _load_models()
        text_vector   = vec.transform([text])
        probabilities = clf.predict_proba(text_vector)[0]

        # Top-3 indices sorted by confidence descending
        top3_indices  = np.argsort(probabilities)[-3:][::-1]

        top_predictions = [
            {
                "category":   clf.classes_[i],
                "confidence": round(float(probabilities[i]) * 100, 1),
            }
            for i in top3_indices
        ]

        # Top-1 kept at the root level for backward compatibility
        return {
            "success":         True,
            "category":        top_predictions[0]["category"],
            "confidence":      top_predictions[0]["confidence"],
            "top_predictions": top_predictions,
        }

    except Exception as e:
        logger.exception("Category prediction failed")
        return {"success": False, "error": str(e)}