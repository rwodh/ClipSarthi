"""
Optional stages must not take a finished job down with them.

Every stage imported into core.pipeline is replaced with a fake that writes
only under pytest's tmp_path. cleanup_old_files is always a no-op here: the
real one deletes user files from outputs/.
"""

from pathlib import Path

import pytest

import core.pipeline as pipeline

TRANSCRIPT = "A short transcript. It has two sentences."
SEGMENTS   = [{"start": 0.0, "end": 1.5, "text": " A short transcript."}]


class Stages:
    """Records which stages should fail, keyed by video name."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.subtitle_failures = {}

    def extract_audio(self, video_path):
        audio_path = self.tmp_path / "audio.mp3"
        audio_path.write_bytes(b"audio")
        return {"success": True, "audio_path": str(audio_path)}

    def generate_srt(self, segments, output_path):
        name = Path(output_path).stem
        if name in self.subtitle_failures:
            return {"success": False, "error": self.subtitle_failures[name]}
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("1\n00:00:00,000 --> 00:00:01,500\nA short transcript.\n\n")
        return {"success": True, "subtitle_path": output_path}

    def generate_summary(self, text, name="output", category=""):
        return {
            "success":      True,
            "summary":      "A summary.",
            "summary_path": str(self.tmp_path / f"{name}_summary.txt"),
            "domain":       "news",
        }


@pytest.fixture
def stages(tmp_path, monkeypatch):
    fakes = Stages(tmp_path)
    monkeypatch.setattr(pipeline, "cleanup_old_files", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "OUTPUTS_SUBS", tmp_path)
    monkeypatch.setattr(pipeline, "extract_audio", fakes.extract_audio)
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda audio_path: {
        "success":         True,
        "transcript":      TRANSCRIPT,
        "segments":        SEGMENTS,
        "language":        "en",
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


def run_clip(tmp_path):
    return pipeline.run_pipeline(str(tmp_path / "clip.mp4"))


def test_happy_path_has_subtitle_and_no_error(stages, tmp_path):
    result = run_clip(tmp_path)

    assert result["success"] is True
    assert result["subtitle_error"] is None
    assert isinstance(result["subtitle_path"], str)


def test_subtitle_failure_keeps_the_job(stages, tmp_path):
    stages.subtitle_failures["clip"] = "disk full"

    result = run_clip(tmp_path)

    assert result["success"] is True
    assert result["subtitle_path"] is None
    assert result["subtitle_error"] == "disk full"
    assert result["transcript"] == TRANSCRIPT


def test_empty_subtitle_error_uses_fallback_text(stages, tmp_path):
    stages.subtitle_failures["clip"] = ""

    result = run_clip(tmp_path)

    assert result["subtitle_path"] is None
    assert result["subtitle_error"] == "unknown subtitle error"


@pytest.mark.parametrize("failure", [None, "disk full", ""])
def test_subtitle_path_and_error_are_mutually_exclusive(stages, tmp_path, failure):
    if failure is not None:
        stages.subtitle_failures["clip"] = failure

    result = run_clip(tmp_path)

    assert (result["subtitle_path"] is None) == (result["subtitle_error"] is not None)
