"""
The sentiment model is pinned and long text is truncated. transformers.pipeline
is replaced with a recorder, so no model is loaded.
"""

import pytest
import transformers
import transformers.pipelines

from config import SENTIMENT_MODEL, SENTIMENT_MODEL_REVISION
from nlp.sentiment_analyzer import _load_sentiment, analyze_sentiment

SCORE = 0.98765


@pytest.fixture
def recorder(monkeypatch):
    calls = {}

    def fake_pipeline(task, **kwargs):
        calls["task"]    = task
        calls["kwargs"]  = kwargs

        def scorer(text, **score_kwargs):
            calls["text"]         = text
            calls["score_kwargs"] = score_kwargs
            return [{"label": "POSITIVE", "score": SCORE}]

        return scorer

    # transformers is a lazy module: `from transformers import pipeline` resolves
    # through transformers.pipelines and overwrites a patch on the package alone.
    monkeypatch.setattr(transformers.pipelines, "pipeline", fake_pipeline)
    monkeypatch.setattr(transformers, "pipeline", fake_pipeline)
    _load_sentiment.clear()
    yield calls
    _load_sentiment.clear()


def test_pipeline_is_pinned(recorder):
    analyze_sentiment("Some text.")

    assert recorder["task"] == "sentiment-analysis"
    assert recorder["kwargs"] == {
        "model":    SENTIMENT_MODEL,
        "revision": SENTIMENT_MODEL_REVISION,
    }


def test_scorer_truncates_and_limits_characters(recorder):
    analyze_sentiment("x" * 5000)

    assert recorder["score_kwargs"] == {"truncation": True}
    assert len(recorder["text"]) == 1000


def test_output_schema_is_unchanged(recorder):
    result = analyze_sentiment("Some text.")

    assert recorder["text"] == "Some text."
    assert result == {
        "success": True,
        "label":   "POSITIVE",
        "score":   round(SCORE * 100, 1),
    }
