"""
The Mixed choice in the UI: the radio offers it only when config.ASR_ROUTING is "segment" (Auto stays the default and
the other choices are untouched), the choice reaches the URL and batch jobs, and a mixed result shows its notice, its
language breakdown and, when routing fell back, why. Results of every other language show none of this.
"""

import pytest
from streamlit.testing.v1 import AppTest

import config
from core.language import MIXED_NOTICE
from tests.test_language_override import app  # noqa: F401  (fixture)
from tests.test_subtitle_download import make_result

MIXED_FIELDS = {
    "language": "mixed", "language_status": "experimental", "nlp_skipped": True,
    "language_runs": [{"start": 0.0, "end": 5.0, "lang": "bn", "p_bn": 0.98}],
    "language_shares": {"en": 0.38, "bn": 0.62},
    "routing": {"mode": "segment", "p_high": 0.7, "min_run_s": 3.0},
}


@pytest.fixture
def routing_on(monkeypatch):
    monkeypatch.setattr(config, "ASR_ROUTING", "segment")


def render(result, compact=False):
    def script(result, compact):
        import streamlit as st
        from ui.results import _render_language_notice, _render_metadata_row
        _render_metadata_row(result)
        _render_language_notice(result, compact=compact)
    return AppTest.from_function(script, args=(result, compact), default_timeout=30).run()


def everything(at):
    return " ".join([e.value for e in at.markdown] + [e.value for e in at.caption] + [e.value for e in at.info])


# ------------------------------------------------------------------------------------------------ the radio
def test_without_routing_the_radio_has_no_mixed_choice(app):
    at, _ = app
    radio = at.radio(key="language_choice")
    assert radio.options == ["Auto-detect", "Bangla", "English"] and radio.value == "auto"


def test_with_routing_the_radio_adds_mixed_and_still_defaults_to_auto(routing_on, app):
    at, _ = app
    radio = at.radio(key="language_choice")
    assert not at.exception
    assert radio.options == ["Auto-detect", "Bangla", "English", "Mixed Bangla + English (experimental)"]
    assert radio.value == "auto"


def test_mixed_reaches_a_url_job_and_a_batch_job(routing_on, app):
    at, started = app
    at.radio(key="language_choice").set_value("mixed").run()
    at.text_input[0].set_value("https://example.com/video").run()
    at.button(key="url_button").click().run()
    at.text_area[0].set_value("https://example.com/a\nhttps://example.com/b").run()
    at.button(key="batch_button").click().run()

    assert not at.exception
    assert started == [("run_from_url", "https://example.com/video", "mixed"),
                       ("batch", ("https://example.com/a", "https://example.com/b"), "mixed")]


# ------------------------------------------------------------------------------------------- the result view
def test_a_mixed_result_shows_the_notice_the_breakdown_and_collapsed_technical_details(tmp_path):
    at = render(make_result(tmp_path, "x", "en") | MIXED_FIELDS)

    assert not at.exception
    assert any(i.value == MIXED_NOTICE for i in at.info)
    assert "Bangla 62 %, English 38 % of the speech" in [c.value for c in at.caption]      # largest share first
    box = next(e for e in at.expander if e.label.startswith("Technical details: how Mixed works"))
    assert box.proto.expanded is False
    assert "synthetic clips of read speech" in " ".join(m.value for m in box.markdown)
    assert "70 %" in " ".join(m.value for m in box.markdown) and "3 s" in " ".join(m.value for m in box.markdown)


def test_in_a_batch_the_technical_text_is_a_caption_because_expanders_cannot_nest(tmp_path):
    at = render(make_result(tmp_path, "x", "en") | MIXED_FIELDS, compact=True)
    assert not at.exception
    assert not [e for e in at.expander if "Mixed" in e.label]
    assert any(c.value.startswith("How Mixed works") for c in at.caption)


def test_a_fallback_says_why_and_that_the_whole_file_was_transcribed_with_auto(tmp_path):
    result = make_result(tmp_path, "x", "en") | {"routing_fallback": "every segment's language is uncertain"}
    at = render(result)
    assert any("Mixed routing could not decide (every segment's language is uncertain)" in i.value and "Auto-detect" in i.value for i in at.info)


@pytest.mark.parametrize("language", ["en", "bn"])
def test_other_results_show_none_of_it(tmp_path, language):
    at = render(make_result(tmp_path, "x", language))
    assert not at.exception
    text = everything(at)
    assert "of the speech" not in text and "Mixed" not in text
