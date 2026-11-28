"""legacy_view(analysis) fills the old predict_category() keys with the old types (plan v3 section 5),
including the "Not sure" and failure cases, so the summariser and UI keep working unchanged."""

import pytest

from ml.content_analyzer import NOT_SURE, ContentAnalysis, TopicScore, legacy_view

NAMES = {"sports": "Sports", "economy": "Economy, Business and Finance", "politics": "Politics and Government",
         "health": "Health and Medicine"}


def analysis(probs: dict, passed: set, primary=None, success=True):
    topics = sorted((TopicScore(t, NAMES[t], p, t in passed) for t, p in probs.items()), key=lambda s: -s.probability)
    labels = ([primary] if primary else []) + [s.topic for s in topics if s.above_threshold and s.topic != primary]
    return ContentAnalysis(success, topics, labels, primary, "en", "en", "experimental", "v", "1.0-draft")


def test_primary_topic_fills_category_and_confidence_with_the_old_types():
    out = legacy_view(analysis({"sports": 0.8734, "economy": 0.1, "politics": 0.02}, {"sports"}, "sports"))
    assert out == {"success": True, "category": "Sports", "confidence": 87.3,
                   "top_predictions": [{"category": "Sports", "confidence": 87.3}]}
    assert isinstance(out["confidence"], float) and isinstance(out["top_predictions"], list)


def test_top_predictions_are_the_topics_above_threshold_primary_first_at_most_three():
    probs = {"sports": 0.61, "economy": 0.70, "politics": 0.55, "health": 0.52}
    out = legacy_view(analysis(probs, set(probs), "sports"))
    assert [p["category"] for p in out["top_predictions"]] == ["Sports", "Economy, Business and Finance",
                                                               "Politics and Government"]
    assert out["category"] == "Sports" and out["confidence"] == 61.0
    assert all(set(p) == {"category", "confidence"} and isinstance(p["confidence"], float) for p in out["top_predictions"])


def test_not_sure_when_no_topic_passes():
    out = legacy_view(analysis({"sports": 0.4, "economy": 0.3}, set(), None))
    assert out == {"success": True, "category": NOT_SURE, "confidence": 0.0, "top_predictions": []}
    assert NOT_SURE == "Not sure"


def test_a_failed_analysis_gives_the_old_failure_shape():
    out = legacy_view(ContentAnalysis(False, error="model missing"))
    assert out == {"success": False, "error": "model missing"}


@pytest.mark.parametrize("p,shown", [(0.12345, 12.3), (0.99999, 100.0), (0.5, 50.0)])
def test_confidence_is_the_calibrated_probability_times_100_rounded_to_one_decimal(p, shown):
    assert legacy_view(analysis({"sports": p}, {"sports"}, "sports"))["confidence"] == shown
