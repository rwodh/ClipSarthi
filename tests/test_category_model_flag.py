"""CATEGORY_MODEL = "multilingual_v1" (plan v3 section 5): category runs for en and bn (Experimental),
the 7-topic Bangla CNN topic is hidden on that path, Bangla CNN and English sentiment are unchanged,
other languages are still skipped; the UI shows up to 3 topic tiles or "Not sure"."""

import pytest
from streamlit.testing.v1 import AppTest

import config
import core.pipeline as pipeline
from ml.content_analyzer import ContentAnalysis, TopicScore, legacy_view, topics_payload
from tests.test_english_unchanged import bangla_transcription
from tests.test_language_gate import lang, run_clip, stages  # noqa: F401  (fixtures)
from tests.test_pipeline_resilience import LEGACY_KEYS

V1_KEYS = {"category_model", "topics", "format", "summary_domain_reason"}


def analysis(primary="sports", language="bn"):
    topics = [TopicScore("sports", "Sports", 0.91 if primary else 0.3, primary is not None),
              TopicScore("economy", "Economy, Business and Finance", 0.2, False)]
    return ContentAnalysis(True, topics, [primary] if primary else [], primary, language, language,
                           "experimental", "test-v", "1.0-draft")


def test_the_default_is_the_legacy_model():
    assert config.CATEGORY_MODEL == "legacy_nb" and config.CATEGORY_MODELS == ("legacy_nb", "multilingual_v1")


@pytest.fixture
def v1(monkeypatch):
    monkeypatch.setattr(config, "CATEGORY_MODEL", "multilingual_v1")


def test_bangla_gets_v1_topics_and_keeps_its_cnn_sentiment(v1, stages, lang, tmp_path, monkeypatch):
    seen = {"analyze": [], "bangla": []}
    monkeypatch.setattr(pipeline, "transcribe_audio", bangla_transcription)
    monkeypatch.setattr(pipeline, "analyze_content", lambda t, l: (seen["analyze"].append((t, l)), analysis())[1])
    monkeypatch.setattr(pipeline, "analyze_bangla", lambda texts: (seen["bangla"].append(texts), {"success": True})[1])
    for name in ("predict_category", "analyze_sentiment", "extract_keywords", "generate_summary"):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: pytest.fail("English-only stages must not run for Bangla"))

    result = run_clip(tmp_path)

    assert seen["analyze"] == [("আজ আবহাওয়া সুন্দর। মন ভালো আছে।", "bn")]     # the whole transcript
    assert len(seen["bangla"]) == 1 and result["bangla_analysis"] == {"success": True}
    assert result["nlp_skipped"] is True and result["summary"] == "" and result["sentiment"]["label"] == "Unknown"
    assert result["category"] == "Sports" and result["topics"]["primary_topic"] == "sports"
    assert result["summary_domain_reason"] is None                # no summary for Bangla
    assert set(result) == LEGACY_KEYS | {"summary_error", "subtitle_error", "language_status", "nlp_skipped",
                                         "bangla_analysis", "asr_model"} | V1_KEYS


def test_other_languages_are_still_skipped_on_v1(v1, stages, lang, tmp_path, monkeypatch):
    lang.code = "fr"
    monkeypatch.setattr(pipeline, "analyze_content", lambda *a: pytest.fail("no topics for French"))
    result = run_clip(tmp_path)
    assert result["category"] == "Unknown" and result["topics"] is None


def test_english_on_v1_keeps_distilbert_sentiment_and_keywords(v1, stages, lang, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "analyze_content", lambda t, l: analysis(language=l))
    result = run_clip(tmp_path)
    assert result["sentiment"] == {"label": "POSITIVE", "score": 99.0} and result["keywords"] == ["transcript"]
    assert result["topics"]["calibration"] == "en"


def test_a_failed_v1_analysis_falls_back_to_unknown(v1, stages, lang, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "analyze_content", lambda t, l: ContentAnalysis(False, language=l, error="no bundle"))
    result = run_clip(tmp_path)
    assert result["success"] is True and result["category"] == "Unknown" and result["topics"]["success"] is False


# ------------------------------------------------------------------------------------- UI

def v1_result(a, language="en", nlp_skipped=False, bangla=None):
    view = legacy_view(a)
    res = {"language": language, "duration": 12.0, "word_count": 20, "processing_time": 3.0, "transcript": "x",
           "video_name": "clip", "summary": "s", "nlp_skipped": nlp_skipped, "category_model": "multilingual_v1",
           "topics": topics_payload(a), "category": view["category"], "confidence": view["confidence"],
           "top_predictions": view["top_predictions"], "keywords": []}
    if bangla:
        res["bangla_analysis"] = bangla
    return res


def render(res):
    def script(res):
        from ui.results import _render_bangla_analysis, _render_v1_topics, is_multilingual_v1
        if res.get("bangla_analysis"):
            _render_bangla_analysis(res)
        if is_multilingual_v1(res):
            _render_v1_topics(res)
    return AppTest.from_function(script, args=(res,), default_timeout=30).run()


def test_ui_shows_topic_tiles_and_the_experimental_badge():
    at = render(v1_result(analysis(language="en")))
    assert [m.label for m in at.metric] == ["Sports"] and at.metric[0].value == "91.0%"
    assert [m.value for m in at.markdown if "-badge[" in m.value] == [":orange-badge[🧪 Experimental]"]


def test_ui_says_not_sure_when_no_topic_passes():
    at = render(v1_result(analysis(primary=None, language="en")))
    assert [(m.label, m.value) for m in at.metric] == [("Predicted Category", "Not sure")]


def test_ui_hides_the_cnn_topic_section_on_v1_but_keeps_bangla_sentiment():
    from tests.test_bangla_ui import SHOWN
    at = render(v1_result(analysis(), "bn", True, SHOWN["bangla_analysis"]))
    assert any("Sentiment (experimental guess)" in m.value for m in at.markdown)
    assert not any("Experimental: topic" in e.label for e in at.expander)
    assert [m.label for m in at.metric] == ["Sports"]
