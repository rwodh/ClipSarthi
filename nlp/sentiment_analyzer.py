import streamlit as st
from config import SENTIMENT_MODEL, SENTIMENT_MODEL_REVISION
from utils.logger import get_logger
logger = get_logger(__name__)

@st.cache_resource
def _load_sentiment():
    from transformers import pipeline
    return pipeline(
        "sentiment-analysis",
        model=SENTIMENT_MODEL,
        revision=SENTIMENT_MODEL_REVISION,
    )


def analyze_sentiment(text, max_chars: int = 1000):
    """
    Scores the sentiment of a text. Only the first 1,000 characters are scored
    (max_chars), and the tokenizer truncates anything over the model's limit.
    """

    try:
        model = _load_sentiment()
        result = model(text[:max_chars], truncation=True)[0]

        return {
            "success": True,
            "label": result["label"],
            "score": round(result["score"] * 100, 1)
        }

    except Exception as e:
        logger.exception("Sentiment analysis failed")
        return {"success": False, "error": str(e)}
