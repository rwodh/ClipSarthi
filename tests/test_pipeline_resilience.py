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
FALLBACK_SUMMARY = "Summary could not be generated."

# The result keys of run_pipeline before Handoff #1, hard-coded on purpose.
LEGACY_KEYS = set(
    "success video_name video_path audio_path transcript summary subtitle_path "
    "category confidence top_predictions sentiment language duration word_count "
    "processing_time keywords summary_domain".split()
)


class Stages:
    """Records which stages should fail, keyed by video name."""

    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.subtitle_failures = {}
        self.summary_failures  = {}
        self.download_failures = {}

    def download_video(self, url):
        if url in self.download_failures:
            return {"success": False, "error": self.download_failures[url]}
        return {"success": True, "title": url, "filepath": str(self.tmp_path / f"{url}.mp4")}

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
        if name in self.summary_failures:
            return {"success": False, "error": self.summary_failures[name]}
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
    monkeypatch.setattr(pipeline, "download_video", fakes.download_video)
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


def test_summary_failure_keeps_the_job(stages, tmp_path):
    happy = run_clip(tmp_path)
    stages.summary_failures["clip"] = "model exploded"

    result = run_clip(tmp_path)

    assert result["success"] is True
    assert result["summary"] == FALLBACK_SUMMARY
    assert result["summary_error"] == "model exploded"
    assert result["summary_domain"] == "default"
    for key in ("transcript", "subtitle_path", "category", "sentiment", "keywords"):
        assert result[key] == happy[key]


def test_empty_summary_error_uses_fallback_text(stages, tmp_path):
    stages.summary_failures["clip"] = ""

    result = run_clip(tmp_path)

    assert result["summary_error"] == "unknown summary error"


def test_summary_and_subtitles_can_fail_together(stages, tmp_path):
    stages.summary_failures["clip"]  = "model exploded"
    stages.subtitle_failures["clip"] = "disk full"

    result = run_clip(tmp_path)

    assert result["success"] is True
    assert result["summary_error"] == "model exploded"
    assert result["subtitle_error"] == "disk full"
    assert result["subtitle_path"] is None


def test_result_keys_are_the_legacy_keys_plus_four(stages, tmp_path):
    result = run_clip(tmp_path)

    assert set(result) == LEGACY_KEYS | {
        "summary_error", "subtitle_error", "language_status", "nlp_skipped",
    }


def test_batch_with_mixed_outcomes(stages):
    stages.summary_failures["u1"]  = "model exploded"
    stages.download_failures["u3"] = "404"

    batch = pipeline.run_batch_from_urls(["u1", "u2", "u3"])

    assert batch["success"] is True
    assert [r["video_name"] for r in batch["results"]] == ["u1", "u2"]
    assert batch["failed"] == [{"url": "u3", "error": "404"}]

    u1, u2 = batch["results"]
    assert u1["summary_error"] == "model exploded"
    assert u1["summary"] == FALLBACK_SUMMARY
    assert u2["summary_error"] is None
    assert u2["summary"] == "A summary."


def test_batch_with_subtitle_failure_keeps_the_item(stages):
    stages.subtitle_failures["u2"] = "disk full"

    batch = pipeline.run_batch_from_urls(["u1", "u2"])

    assert [r["video_name"] for r in batch["results"]] == ["u1", "u2"]
    assert batch["failed"] == []
    assert batch["results"][1]["subtitle_path"] is None
