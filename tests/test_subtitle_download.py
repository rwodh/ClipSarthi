"""
The Subtitles download of a finished run hands Streamlit the .srt (its bytes, "<video_name>.srt", text/plain) and not the
video, after a Bangla run exactly as after an English one. It is checked through the real result view with the bytes,
file name and type that reach st.download_button (what Streamlit then serves); a real browser (Chrome and Edge, upload
and URL runs) downloaded the .srt in every case too.
"""

import pytest
from streamlit.testing.v1 import AppTest

import streamlit.elements.widgets.button as st_button
from subtitle.subtitle_generator import generate_srt

BANGLA_NAME = "ClipSarthi_দেশের_৫_বিভাগে_বৃষ্টি,_নতুন_বার্তা"      # a real Bangla title: non-ASCII, with a comma
CUES = [
    {"start": 5.219, "end": 8.8, "text": "দেশের পা বিভাগের"},
    {"start": 9.019, "end": 12.0, "text": "বিছু এলাকায়"},
    {"start": 75 * 60 + 3.5, "end": 75 * 60 + 6.0, "text": "last cue after an hour"},
]


def make_result(tmp_path, name, language="bn", subtitles=True):
    """A pipeline result with real video, audio and subtitle files on disk (the video is clearly not an .srt)."""
    video = tmp_path / f"{name}.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"V" * 5000)
    audio = tmp_path / f"{name}.mp3"
    audio.write_bytes(b"ID3" + b"A" * 300)
    srt = tmp_path / f"{name}.srt"
    ok = generate_srt(CUES, str(srt))["success"] if subtitles else False
    assert ok == subtitles
    bangla = language == "bn"
    return {
        "success": True, "video_name": name, "video_path": str(video), "audio_path": str(audio),
        "transcript": "প্লেইন ট্রান্সক্রিপ্ট" if bangla else "plain transcript", "summary": "", "summary_error": None,
        "subtitle_path": str(srt) if subtitles else None, "subtitle_error": None if subtitles else "failed",
        "category": "Unknown", "confidence": 0, "top_predictions": [], "sentiment": {"label": "Unknown", "score": 0},
        "language": language, "duration": 120.0, "word_count": 20, "processing_time": 3.0, "keywords": [],
        "summary_domain": "none", "language_status": "experimental" if bangla else "supported", "nlp_skipped": bangla,
    }


def render(result):
    def script(result):
        from ui.results import render_results
        render_results(result)
    return AppTest.from_function(script, args=(result,), default_timeout=30).run()


@pytest.fixture
def downloads(monkeypatch):
    """Every st.download_button call as (label, bytes, mime, file_name): what Streamlit is asked to serve."""
    calls = []
    real = st_button.marshall_file

    def spy(coordinates, data, proto, mimetype, file_name=None):
        raw = data if isinstance(data, (bytes, bytearray)) else data.read() if hasattr(data, "read") else str(data).encode("utf-8")
        if hasattr(data, "seek"):
            data.seek(0)
        calls.append({"label": proto.label, "bytes": bytes(raw), "mime": mimetype, "file_name": file_name})
        return real(coordinates, data, proto, mimetype, file_name)

    monkeypatch.setattr(st_button, "marshall_file", spy)
    return calls


# ── the Subtitles download ────────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("language,name", [("bn", BANGLA_NAME), ("en", "librispeech_6930-75918-0004")])
def test_the_subtitles_button_serves_the_srt_not_the_video(tmp_path, downloads, language, name):
    result = make_result(tmp_path, name, language)
    expected = (tmp_path / f"{name}.srt").read_bytes()
    assert not expected.startswith(b"\x00\x00\x00\x18ftyp")

    at = render(result)
    assert not at.exception

    subtitles = [c for c in downloads if c["label"] == "📝 Subtitles"]
    assert len(subtitles) == 1
    got = subtitles[0]
    assert got["bytes"] == expected                                    # the .srt itself, byte for byte
    assert got["bytes"] != (tmp_path / f"{name}.mp4").read_bytes()     # and not the video
    assert got["file_name"] == f"{name}.srt"
    assert got["mime"] == "text/plain"

    video = [c for c in downloads if c["label"] == "🎬 Video"]
    assert len(video) == 1 and video[0]["file_name"] == f"{name}.mp4" and video[0]["mime"] == "video/mp4"


def test_the_subtitles_content_is_a_real_srt(tmp_path, downloads):
    render(make_result(tmp_path, BANGLA_NAME, "bn"))
    text = next(c for c in downloads if c["label"] == "📝 Subtitles")["bytes"].decode("utf-8")
    assert text.splitlines()[:2] == ["1", "00:00:05,219 --> 00:00:08,800"]
    assert "দেশের পা বিভাগের" in text


def test_without_a_subtitle_file_the_button_is_replaced_by_a_note(tmp_path, downloads):
    at = render(make_result(tmp_path, "x", "bn", subtitles=False))
    assert not at.exception
    assert not [c for c in downloads if c["label"] == "📝 Subtitles"]
    assert any("Subtitles unavailable" in c.value for c in at.caption)
