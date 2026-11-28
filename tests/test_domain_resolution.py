"""How the summary style is chosen (plan v3 section 5): the legacy path keeps today's category
mapping; the multilingual_v1 path uses only a validated format, so with no format head it always
gets the default configuration, and topics never choose the style. Includes the pipeline wiring."""

import pytest

import config
import core.pipeline as pipeline
from ml.content_analyzer import ContentAnalysis, TopicScore
from summarization.summarizer import (
    FORMAT_TO_DOMAIN,
    REASON_FORMAT_BELOW,
    REASON_FORMAT_UNKNOWN,
    _CATEGORY_TO_DOMAIN,
    resolve_summary_domain,
)
from tests.test_language_gate import lang, run_clip, stages  # noqa: F401  (fixtures)
from tests.test_pipeline_resilience import LEGACY_KEYS


@pytest.mark.parametrize("category,domain", [
    ("Education", "education"), ("Entertainment", "entertainment"), ("News", "news"),
    ("Sports", "entertainment"), ("Technology", None), ("", None), ("Unknown", None),
])
def test_legacy_flag_gives_todays_mapping(category, domain):
    got, reason = resolve_summary_domain("legacy_nb", category)
    assert got == domain == (_CATEGORY_TO_DOMAIN.get(category.lower()) if category else None)
    assert reason == f"legacy category '{category}' -> {domain or 'default'}"


@pytest.mark.parametrize("category", ["Sports", "Politics and Government", "News", "Not sure", ""])
def test_new_flag_without_a_format_head_always_gives_the_default(category):
    assert resolve_summary_domain("multilingual_v1", category) == (None, REASON_FORMAT_UNKNOWN)
    assert REASON_FORMAT_UNKNOWN == "format unknown -> default"


def test_a_format_below_its_threshold_gives_the_default():
    assert resolve_summary_domain("multilingual_v1", format_label="news_report", format_above_threshold=False) \
        == (None, REASON_FORMAT_BELOW)
    assert REASON_FORMAT_BELOW == "format below threshold -> default"


@pytest.mark.parametrize("fmt", sorted(FORMAT_TO_DOMAIN))
def test_a_format_above_its_threshold_gives_its_mapped_domain(fmt):
    domain, reason = resolve_summary_domain("multilingual_v1", format_label=fmt, format_above_threshold=True)
    assert domain == FORMAT_TO_DOMAIN[fmt]
    assert reason == f"format '{fmt}' -> {domain or 'default'}"


# ------------------------------------------------------------------------------------- pipeline wiring

def fake_analysis(text, language):
    topics = [TopicScore("sports", "Sports", 0.9, True), TopicScore("economy", "Economy, Business and Finance", 0.1, False)]
    return ContentAnalysis(True, topics, ["sports"], "sports", language, language, "experimental", "test-v", "1.0-draft")


@pytest.fixture
def v1(monkeypatch, stages):
    calls = {"summary_category": [], "analyze": []}
    monkeypatch.setattr(config, "CATEGORY_MODEL", "multilingual_v1")
    monkeypatch.setattr(pipeline, "predict_category", lambda text: pytest.fail("legacy classifier must not run on v1"))
    monkeypatch.setattr(pipeline, "analyze_content", lambda t, l: (calls["analyze"].append(l), fake_analysis(t, l))[1])
    orig = stages.generate_summary

    def summary(text, name="output", category=""):
        calls["summary_category"].append(category)
        return orig(text, name, category)

    monkeypatch.setattr(pipeline, "generate_summary", summary)
    return calls


def test_v1_english_summary_ignores_the_topic_and_records_the_reason(v1, lang, tmp_path):
    result = run_clip(tmp_path)
    assert v1["summary_category"] == [""]                      # the topic never reaches the summariser
    assert result["summary_domain_reason"] == "format unknown -> default"
    assert result["category"] == "Sports" and result["top_predictions"] == [{"category": "Sports", "confidence": 90.0}]
    assert result["category_model"] == "multilingual_v1" and result["format"] is None
    assert result["topics"]["primary_topic"] == "sports" and result["topics"]["status"] == "experimental"
    assert set(result) >= LEGACY_KEYS                         # every old key is still there


def test_legacy_flag_passes_the_category_and_adds_no_keys(stages, lang, tmp_path, monkeypatch):
    assert config.CATEGORY_MODEL == "legacy_nb"               # the shipped default
    seen = []
    orig = stages.generate_summary
    monkeypatch.setattr(pipeline, "generate_summary", lambda text, name="output", category="": (seen.append(category), orig(text, name, category))[1])
    monkeypatch.setattr(pipeline, "analyze_content", lambda *a: pytest.fail("v1 must not run on the legacy flag"))
    result = run_clip(tmp_path)
    assert seen == ["News"] and len(result) == 21 and "summary_domain_reason" not in result
