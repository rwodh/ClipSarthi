"""
The Bangla language notice and the "Show timestamps" switch of the results view.

  * the Bangla notice is one plain sentence; the technical text sits under "Technical details";
  * the switch (off by default) turns the transcript into "[mm:ss] text" lines from the subtitle cues, for both languages.
"""

import pytest
from streamlit.testing.v1 import AppTest

from core.language import BANGLA_NOTICE, bangla_technical_notice
from subtitle.subtitle_generator import format_clock, generate_srt, parse_srt, timestamped_lines
from tests.test_subtitle_download import CUES, make_result, render


# ── the Bangla notice ─────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_bangla_notice_is_one_plain_sentence_and_the_rest_is_under_technical_details(tmp_path):
    at = render(make_result(tmp_path, "x", "bn"))
    assert [i.value for i in at.info] == [BANGLA_NOTICE]
    assert BANGLA_NOTICE == "Bangla support is experimental, so the transcript may contain mistakes."
    tech = [e for e in at.expander if e.label == "Technical details: speech recognition"]
    assert len(tech) == 1
    assert tech[0].proto.expanded is False
    assert [m.value for m in tech[0].markdown] == [bangla_technical_notice()]
    assert "44.1%" in tech[0].markdown[0].value
    outside = [m.value for m in at.markdown if m.value != bangla_technical_notice()]   # the long text is nowhere else
    assert not any("word error rate" in v for v in outside)


def test_an_english_result_has_no_language_notice(tmp_path):
    at = render(make_result(tmp_path, "x", "en"))
    assert not at.info and not at.warning
    assert not [e for e in at.expander if e.label.startswith("Technical details")]


# ── Show timestamps ───────────────────────────────────────────────────────────────────────────────────────────────────

def test_parse_srt_is_the_inverse_of_generate_srt(tmp_path):
    path = tmp_path / "a.srt"
    generate_srt(CUES, str(path))
    cues = parse_srt(path.read_text(encoding="utf-8"))
    assert [c["text"] for c in cues] == [c["text"] for c in CUES]
    assert all(abs(a["start"] - b["start"]) < 0.002 and abs(a["end"] - b["end"]) < 0.002 for a, b in zip(cues, CUES))


def test_parse_srt_accepts_crlf_multiline_cues_and_junk_blocks():
    text = "1\r\n00:00:01,000 --> 00:00:02,500\r\nfirst\r\nsecond line\r\n\r\nnot a cue\r\n\r\n2\r\n00:01:00.250 --> 00:01:01,000\r\nthird\r\n"
    cues = parse_srt(text)
    assert cues == [{"start": 1.0, "end": 2.5, "text": "first second line"}, {"start": 60.25, "end": 61.0, "text": "third"}]
    assert parse_srt("") == []


@pytest.mark.parametrize("seconds,expected", [(0, "[00:00]"), (5.219, "[00:05]"), (59.99, "[00:59]"), (60, "[01:00]"), (75 * 60 + 3.5, "[75:03]"), (-1, "[00:00]")])
def test_the_clock_is_mm_ss_with_whole_seconds_and_minutes_that_do_not_wrap(seconds, expected):
    assert format_clock(seconds) == expected


def test_timestamped_lines_skip_empty_cues():
    cues = CUES + [{"start": 100.0, "end": 101.0, "text": "  "}]
    assert timestamped_lines(cues) == ["[00:05] দেশের পা বিভাগের", "[00:09] বিছু এলাকায়", "[75:03] last cue after an hour"]


@pytest.mark.parametrize("language", ["bn", "en"])
def test_the_timestamps_switch_is_off_by_default_and_shows_the_plain_transcript(tmp_path, language):
    result = make_result(tmp_path, "x", language)
    at = render(result)
    assert [t.label for t in at.toggle] == ["Show timestamps"]
    assert at.toggle[0].value is False
    assert not at.text
    assert result["transcript"] in [m.value for m in at.markdown]


@pytest.mark.parametrize("language", ["bn", "en"])
def test_turning_the_switch_on_shows_mm_ss_lines_from_the_subtitle_cues(tmp_path, language):
    result = make_result(tmp_path, "x", language)
    at = render(result).toggle[0].set_value(True).run()
    assert not at.exception
    assert [t.value for t in at.text] == ["\n".join(timestamped_lines(CUES))]
    assert at.text[0].value.splitlines()[0] == "[00:05] দেশের পা বিভাগের"
    assert result["transcript"] not in [m.value for m in at.markdown]
    at = at.toggle[0].set_value(False).run()                              # and back
    assert not at.text and result["transcript"] in [m.value for m in at.markdown]


def test_without_subtitles_the_switch_says_so_and_still_shows_the_transcript(tmp_path):
    result = make_result(tmp_path, "x", "en", subtitles=False)
    at = render(result).toggle[0].set_value(True).run()
    assert not at.exception and not at.text
    assert any("Timestamps are not available" in c.value for c in at.caption)
    assert result["transcript"] in [m.value for m in at.markdown]


def test_the_batch_view_has_its_own_switch_per_video(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
    batch = {"results": [make_result(tmp_path / "a", "a", "en"), make_result(tmp_path / "b", "b", "bn")], "failed": []}

    def script(batch):
        from ui.results import render_batch_results
        render_batch_results(batch)

    at = AppTest.from_function(script, args=(batch,), default_timeout=30).run()
    assert not at.exception
    assert [t.key for t in at.toggle] == ["batch_timestamps_1", "batch_timestamps_2"]
    assert all(t.value is False for t in at.toggle)
    at = at.toggle[1].set_value(True).run()
    assert [t.value for t in at.text] == ["\n".join(timestamped_lines(CUES))]
