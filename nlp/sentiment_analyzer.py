import streamlit as st
from utils.logger import get_logger
logger = get_logger(__name__)

@st.cache_resource
def _load_sentiment():
    from transformers import pipeline
    return pipeline("sentiment-analysis")


def analyze_sentiment(text, max_chars: int = 1000):

    try:
        model = _load_sentiment()
        result = model(text[:max_chars])[0]

        return {
            "success": True,
            "label": result["label"],
            "score": round(result["score"] * 100, 1)
        }

    except Exception as e:
        logger.exception("Sentiment analysis failed")
        return {"success": False, "error": str(e)}