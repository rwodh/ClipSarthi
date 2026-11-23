"""
The Bangla result view (A7 spec section 14) and the calibration files that drive it.

  * one plain sentence per task; sentiment visible, "Not sure" below its threshold;
  * topic only inside a collapsed Experimental section, with its own threshold and "Not sure";
  * technical details collapsed, always saying "target not confirmed", "validated only for the cross-validation models" and
    "real-video reliability unmeasured" when that is the verdict;
  * the hint under the language shown;
  * calibration.json of both models equals the A7 output.
"""

import json
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config
import nlp.bangla_classifier as bc
from ui.results import REAL_VIDEO, VALIDATED_ONLY, bangla_task_view

FIX = Path(__file__).parent / "fixtures"
CAL = {"sentiment": json.loads((config.BANGLA_SENTIMENT_DIR / "calibration.json").read_text(encoding="utf-8")),
       "topic": json.loads((config.BANGLA_TOPIC_DIR / "calibration.json").read_text(encoding="utf-8"))}
HINT = "Wrong language? Choose it manually above and run again."


def task(name, label, confidence, abstain, calibration="shipped", top=None):
    cal = CAL[name] if calibration == "shipped" else calibration
    return {"success": True, "label": label, "confidence": confidence, "confidence_raw": confidence / 100, "temperature": cal["temperature"] if cal else 1.0,
            "threshold": cal["threshold"] if cal else None, "abstain": abstain, "pieces": 7, "model": "x", "licence": "CC BY 4.0", "calibration": cal,
            "top_predictions": top or [{"category": label, "confidence": confidence}, {"category": "other", "confidence": 100 - confidence}]}


def result(sentiment, topic, language="bn"):
    return {"language": language, "duration": 12.0, "word_count": 20, "processing_time": 3.0,
            "bangla_analysis": {"success": True, "status": "Experimental", "segments": 4, "sentiment": sentiment, "topic": topic}}


TOPIC_TOP = [{"category": "travel", "confidence": 61.2}, {"category": "geography", "confidence": 14.0}, {"category": "sports", "confidence": 9.1}]
SHOWN = result(task("sentiment", "positive", 86.2, False), task("topic", "travel", 61.2, False, top=TOPIC_TOP))
UNSURE = result(task("sentiment", "negative", 55.0, True), task("topic", "politics", 31.0, True))


def single(res):
    def script(res):
        from ui.results import _render_bangla_analysis, _render_metadata_row
        _render_metadata_row(res)
        _render_bangla_analysis(res)
    return AppTest.from_function(script, args=(res,), default_timeout=30).run()


def batch(res):
    def script(res):
        import streamlit as st
        from ui.results import _render_bangla_analysis
        with st.expander("item"):
            _render_bangla_analysis(res, compact=True)
    return AppTest.from_function(script, args=(res,), default_timeout=30).run()


def texts(elements):
    return [e.value for e in elements]


def everything(at):
    return " ".join(texts(at.markdown) + texts(at.caption) + [m.value for m in at.metric])


def badges(at):
    return [t for t in texts(at.markdown) if "-badge[" in t]


def expander(at, label_start):
    return next(e for e in at.expander if e.label.startswith(label_start))


# ------------------------------------------------------------------------------------------------ the sentences
def test_a_shown_sentiment_is_one_plain_visible_sentence_outside_every_expander():
    at = single(SHOWN)

    assert not at.exception
    inside = " ".join(texts(expander(at, "Technical").markdown) + texts(expander(at, "🧪").markdown))
    assert "Sentiment (experimental guess): Positive." in texts(at.markdown) and "Sentiment (experimental guess): Positive." not in inside


def test_the_topic_is_only_inside_the_collapsed_experimental_section():
    at = single(SHOWN)

    topic_box = expander(at, "🧪 Experimental: topic")
    assert topic_box.proto.expanded is False
    assert "Topic (experimental guess): Travel." in texts(topic_box.markdown)
    outside = [m.value for m in at.markdown if m.value not in texts(topic_box.markdown) and m.value not in texts(expander(at, "Technical").markdown)]
    assert not any("Topic" in t or "Travel" in t for t in outside)


def test_below_the_threshold_the_sentence_says_not_sure_and_the_label_is_not_revealed():
    at = single(UNSURE)

    assert "Sentiment: Not sure." in texts(at.markdown)
    assert "Topic: Not sure." in texts(expander(at, "🧪").markdown)
    page = everything(at) + " " + " ".join(texts(expander(at, "Technical").markdown) + texts(expander(at, "🧪").markdown))
    assert "Negative" not in page and "negative" not in page and "Politics" not in page and "politics" not in page
    assert "below the threshold" in page


def test_a_topic_whose_held_out_check_failed_outright_is_not_available_and_sentiment_says_not_sure():
    failed_topic = dict(CAL["topic"], verdict="target_not_met")
    failed_sent = dict(CAL["sentiment"], verdict="target_not_met")
    at = single(result(task("sentiment", "positive", 99.0, False, calibration=failed_sent), task("topic", "travel", 99.0, False, calibration=failed_topic)))

    assert "Sentiment: Not sure." in texts(at.markdown)
    assert "Topic: not available." in texts(expander(at, "🧪").markdown)
    assert "Positive" not in everything(at) and "Travel" not in everything(at)


# ------------------------------------------------------------------------------------------------ the technical details
def test_the_technical_details_are_collapsed_and_carry_the_three_required_statements():
    at = single(SHOWN)

    for label in ("Technical details: sentiment", "🧪 Experimental: topic"):
        box = expander(at, label)
        assert box.proto.expanded is False
        body = " ".join(texts(box.markdown))
        assert "target not confirmed" in body
        assert VALIDATED_ONLY in body and "Validated only for the research cross-validation models" in body
        assert REAL_VIDEO in body and "Real-video reliability has not been measured" in body


def test_the_details_show_the_calibrated_confidence_the_threshold_and_the_held_out_numbers():
    body = " ".join(bangla_task_view("sentiment", SHOWN["bangla_analysis"]["sentiment"], 4)["details"])

    assert "Confidence 86.2% (calibrated, temperature 0.63)" in body and "58.5% or more" in body
    assert "precision 0.904 [0.876, 0.930] at 93.8% coverage, against a target of 0.9" in body
    topic = " ".join(bangla_task_view("topic", SHOWN["bangla_analysis"]["topic"], 4)["details"])
    assert "48.7% or more" in topic and "precision 0.759 [0.690, 0.825] at 31.9% coverage, against a target of 0.7" in topic
    assert "Top 3: travel 61.2%, geography 14.0%, sports 9.1%." in topic


def test_the_top_three_topics_are_not_listed_when_the_topic_is_not_shown():
    topic = " ".join(bangla_task_view("topic", UNSURE["bangla_analysis"]["topic"], 4)["details"])

    assert "Top 3" not in topic and "politics" not in topic.lower()


def test_the_experimental_badge_and_the_credits_are_present():
    at = single(SHOWN)

    assert badges(at) == [":orange-badge[🧪 Experimental]"]                                  # st.badge reaches the test as one markdown element
    assert "BanglaMUSE" in " ".join(texts(at.caption)) + " ".join(texts(expander(at, "Technical").caption)) and "CC BY-SA 4.0" in " ".join(texts(expander(at, "Technical").caption))


# ------------------------------------------------------------------------------------------------ the batch view
def test_in_the_batch_view_the_same_content_is_captions_because_expanders_cannot_nest():
    at = batch(SHOWN)

    assert not at.exception
    assert len(at.expander) == 1 and at.expander[0].label == "item"                       # only the batch item's own expander
    assert "Sentiment (experimental guess): Positive." in texts(at.markdown) and "Topic (experimental guess): Travel." in texts(at.markdown)
    body = " ".join(texts(at.caption))
    assert "target not confirmed" in body and VALIDATED_ONLY in body and REAL_VIDEO in body


def test_in_the_batch_view_the_abstentions_are_not_sure_too():
    at = batch(UNSURE)

    assert "Sentiment: Not sure." in texts(at.markdown) and "Topic: Not sure." in texts(at.markdown)
    assert "Negative" not in everything(at) and "Politics" not in everything(at)


# ------------------------------------------------------------------------------------------------ failure and English
def test_a_failed_analysis_says_so_and_shows_no_label():
    res = {"language": "bn", "bangla_analysis": {"success": False, "error": "no text to classify"}}
    at = single(res)

    assert not at.exception and any("could not be computed: no text to classify" in c for c in texts(at.caption))
    assert not at.expander


def test_an_english_result_has_no_bangla_block():
    at = single({"language": "en", "duration": 5.0, "word_count": 9, "processing_time": 1.0})

    assert not at.exception and not at.expander and not badges(at)


@pytest.mark.parametrize("language", ["bn", "en", "fr"])
def test_the_language_hint_is_under_the_language_shown(language):
    at = single({"language": language, "duration": 5.0, "word_count": 9, "processing_time": 1.0})

    assert HINT in texts(at.caption)
    assert at.metric[0].label == "Language" and at.metric[0].value == language.upper()


def test_a_model_without_calibration_still_renders_and_says_so():
    res = result(task("sentiment", "positive", 80.0, False, calibration=None), task("topic", "travel", 40.0, False, calibration=None))
    at = single(res)

    assert not at.exception and "Sentiment (experimental guess): Positive." in texts(at.markdown)
    assert "not calibrated" in " ".join(texts(expander(at, "Technical").markdown))


# ------------------------------------------------------------------------------------------------ calibration.json
def test_calibration_json_of_both_models_equals_the_a7_output():
    excerpt = json.loads((FIX / "a7_calibration_excerpt.json").read_text(encoding="utf-8"))

    for name in ("sentiment", "topic"):
        c, e = CAL[name], excerpt[name]
        assert (c["temperature"], c["threshold"], c["target_precision"], c["verdict"]) == (e["temperature"], e["threshold"], e["target_precision"], e["verdict"])
        assert c["held_out"]["precision"] == e["held_out_precision"] and c["held_out"]["coverage"] == e["held_out_coverage"]
        assert c["source"]["a7_results_sha256"] == excerpt["source"]["a7_results_sha256"] and c["source"]["a7_results_commit"] == excerpt["source"]["a7_results_commit"]
        assert c["verdict"] == "target_not_confirmed" and c["transfer_to_this_model"] == "not validated" and c["real_video_reliability"] == "unmeasured"
        assert c["validated_for"] == "the P3 cross-validation models only"
    assert (CAL["sentiment"]["target_precision"], CAL["topic"]["target_precision"]) == (0.9, 0.7)


@pytest.mark.skipif(not os.environ.get("CLIPSARTHI_A7_RESULTS"), reason="set CLIPSARTHI_A7_RESULTS to research/outputs/m2/a7/a7_results.json")
def test_calibration_json_equals_the_real_a7_results_file():
    import hashlib

    path = Path(os.environ["CLIPSARTHI_A7_RESULTS"])
    data = json.loads(path.read_text(encoding="utf-8"))["tasks"]

    for name in ("sentiment", "topic"):
        cal = data[name]["variants"]["calibrated"]
        assert CAL[name]["temperature"] == cal["temperature"] and CAL[name]["threshold"] == cal["selection"]["threshold"]
        assert CAL[name]["held_out"]["precision"] == cal["evaluation"]["precision"] and CAL[name]["held_out"]["precision_ci95"] == cal["evaluation"]["precision_ci"]
        assert CAL[name]["verdict"] == cal["verdict"]["verdict"]
        assert CAL[name]["source"]["a7_results_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_shipped_models_load_their_calibration_and_classify_with_it():
    sentiment, topic = bc.load_model(config.BANGLA_SENTIMENT_DIR), bc.load_model(config.BANGLA_TOPIC_DIR)

    assert sentiment.calibration["temperature"] == CAL["sentiment"]["temperature"] and topic.calibration["threshold"] == CAL["topic"]["threshold"]
    out = bc.classify(sentiment, ["আজকের আবহাওয়া খুব সুন্দর এবং মন ভালো আছে।"])
    assert out["temperature"] == CAL["sentiment"]["temperature"] and out["threshold"] == CAL["sentiment"]["threshold"]
    assert out["abstain"] is (out["confidence_raw"] < CAL["sentiment"]["threshold"])


def test_analyze_bangla_passes_each_models_calibration_on_to_the_view(monkeypatch):
    monkeypatch.setattr(bc, "load_sentiment_model", lambda: bc.load_model(config.BANGLA_SENTIMENT_DIR))
    monkeypatch.setattr(bc, "load_topic_model", lambda: bc.load_model(config.BANGLA_TOPIC_DIR))

    out = bc.analyze_bangla(["আজকের আবহাওয়া খুব সুন্দর।", "কক্সবাজারের সমুদ্রসৈকত দেখতে প্রতিদিন হাজার মানুষ আসে।"])

    assert out["sentiment"]["calibration"]["verdict"] == "target_not_confirmed" and out["topic"]["calibration"]["target_precision"] == 0.7
    for name in ("sentiment", "topic"):
        view = bangla_task_view(name, out[name], out["segments"])
        assert view["state"] in ("show", "not_sure") and view["sentence"].startswith(name.capitalize())
