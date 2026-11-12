"""
Language gate in core.pipeline: English-only stages run only for supported
languages. Every stage imported into core.pipeline is replaced by a fake that
writes only under pytest's tmp_path (same approach as test_pipeline_resilience).
"""

import pytest

import core.pipeline as pipeline
from tests.test_pipeline_resilience import LEGACY_KEYS, SEGMENTS, TRANSCRIPT, Stages


class Language:
    """Mutable language code returned by the fake transcriber."""

    def __init__(self):
        self.code = "en"


@pytest.fixture
def lang():
    return Language()


@pytest.fixture
def stages(tmp_path, monkeypatch, lang):
    fakes = Stages(tmp_path)
    monkeypatch.setattr(pipeline, "cleanup_old_files", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "OUTPUTS_SUBS", tmp_path)
    monkeypatch.setattr(pipeline, "download_video", fakes.download_video)
    monkeypatch.setattr(pipeline, "extract_audio", fakes.extract_audio)
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda audio_path: {
        "success":         True,
        "transcript":      TRANSCRIPT,
        "segments":        SEGMENTS,
        "language":        lang.code,
        "duration":        1.5,
        "word_count":      7,
        "processing_time": 0.1,
    })
    monkeypatch.setattr(pipeline, "predict_category", lambda text: {
        "success":         True,
        "category":        "News",
        "confidence":      80.0,
        "top_predictions": [{"category": "News", "confidence": 80.0}],
    })
    monkeypatch.setattr(pipeline, "analyze_sentiment", lambda text: {
        "success": True, "label": "POSITIVE", "score": 99.0,
    })
    monkeypatch.setattr(pipeline, "extract_keywords", lambda text: {
        "success": True, "keywords": ["transcript"],
    })
    monkeypatch.setattr(pipeline, "generate_srt", fakes.generate_srt)
    monkeypatch.setattr(pipeline, "generate_summary", fakes.generate_summary)
    return fakes


def expected_legacy(tmp_path, language):
    """The 17 pre-Handoff-#1 result values for the fake stages, hard-coded."""
    return {
        "success":         True,
        "video_name":      "clip",
        "video_path":      str(tmp_path / "clip.mp4"),
        "audio_path":      str(tmp_path / "audio.mp3"),
        "transcript":      "A short transcript. It has two sentences.",
        "summary":         "A summary.",
        "subtitle_path":   str(tmp_path / "clip.srt"),
        "category":        "News",
        "confidence":      80.0,
        "top_predictions": [{"category": "News", "confidence": 80.0}],
        "sentiment":       {"label": "POSITIVE", "score": 99.0},
        "language":        language,
        "duration":        1.5,
        "word_count":      7,
        "processing_time": 0.1,
        "keywords":        ["transcript"],
        "summary_domain":  "news",
    }


def run_clip(tmp_path):
    return pipeline.run_pipeline(str(tmp_path / "clip.mp4"))


@pytest.mark.parametrize("code", ["en", "EN"])
def test_english_legacy_values_are_unchanged(stages, lang, tmp_path, code):
    lang.code = code

    result = run_clip(tmp_path)

    expected = expected_legacy(tmp_path, code)
    assert set(expected) == LEGACY_KEYS
    assert {key: result[key] for key in LEGACY_KEYS} == expected


@pytest.mark.parametrize("code", ["en", "EN"])
def test_english_is_supported_and_not_skipped(stages, lang, tmp_path, code):
    lang.code = code

    result = run_clip(tmp_path)

    assert result["language_status"] == "supported"
    assert result["nlp_skipped"] is False
    assert result["summary_error"] is None


def forbid_english_only_stages(monkeypatch):
    """Fakes that fail the test if a skipped stage is ever called."""
    def boom(name):
        def fake(*args, **kwargs):
            raise AssertionError(f"{name} must not be called for this language")
        return fake

    monkeypatch.setattr(pipeline, "predict_category",  boom("predict_category"))
    monkeypatch.setattr(pipeline, "analyze_sentiment", boom("analyze_sentiment"))
    monkeypatch.setattr(pipeline, "extract_keywords",  boom("extract_keywords"))
    monkeypatch.setattr(pipeline, "generate_summary",  boom("generate_summary"))


@pytest.mark.parametrize("code, status", [
    ("bn",      "experimental"),
    ("fr",      "unsupported"),
    ("unknown", "unsupported"),
])
def test_other_languages_skip_english_only_stages(stages, lang, tmp_path, monkeypatch, code, status):
    lang.code = code
    forbid_english_only_stages(monkeypatch)

    result = run_clip(tmp_path)

    assert result["success"] is True
    assert result["language_status"] == status
    assert result["nlp_skipped"] is True
    assert result["category"] == "Unknown"
    assert result["confidence"] == 0
    assert result["top_predictions"] == []
    assert result["sentiment"] == {"label": "Unknown", "score": 0}
    assert result["keywords"] == []
    assert result["summary"] == ""
    assert result["summary_error"] is None
    assert result["summary_domain"] == "none"


@pytest.mark.parametrize("code", ["bn", "fr", "unknown"])
def test_other_languages_still_get_transcript_and_subtitles(stages, lang, tmp_path, monkeypatch, code):
    lang.code = code
    forbid_english_only_stages(monkeypatch)

    result = run_clip(tmp_path)

    assert result["transcript"] == TRANSCRIPT
    assert result["language"] == code
    assert result["subtitle_error"] is None
    assert result["subtitle_path"] == str(tmp_path / "clip.srt")
    assert (tmp_path / "clip.srt").is_file()


def test_result_keys_for_skipped_language_are_the_same_21(stages, lang, tmp_path):
    lang.code = "bn"

    skipped = run_clip(tmp_path)
    lang.code = "en"
    full = run_clip(tmp_path)

    assert set(skipped) == set(full)
    assert len(full) == 21


def test_batch_results_carry_their_own_flags(stages, monkeypatch, tmp_path):
    # One English and one Bangla item in the same batch.
    codes = {"u1": "en", "u2": "bn"}
    current = {"name": None}
    real_extract_audio = stages.extract_audio

    def tracking_extract_audio(video_path):
        current["name"] = video_path.rsplit("\\", 1)[-1].rsplit("/", 1)[-1].removesuffix(".mp4")
        return real_extract_audio(video_path)

    monkeypatch.setattr(pipeline, "extract_audio", tracking_extract_audio)
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda audio_path: {
        "success":         True,
        "transcript":      TRANSCRIPT,
        "segments":        SEGMENTS,
        "language":        codes[current["name"]],
        "duration":        1.5,
        "word_count":      7,
        "processing_time": 0.1,
    })

    batch = pipeline.run_batch_from_urls(["u1", "u2"])

    en, bn = batch["results"]
    assert (en["video_name"], en["language_status"], en["nlp_skipped"]) == ("u1", "supported", False)
    assert (bn["video_name"], bn["language_status"], bn["nlp_skipped"]) == ("u2", "experimental", True)
    assert en["category"] == "News" and en["summary"] == "A summary."
    assert bn["category"] == "Unknown" and bn["summary"] == ""
    assert bn["subtitle_path"] is not None
