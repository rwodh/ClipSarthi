"""
The English path must be unchanged by the Bangla pathway.

transcribe_audio() with a fake Whisper model: for any language other than Bangla the original
model.transcribe(audio_path) call is made exactly as before and its result is returned in the
original shape. Bangla goes to transcribe_bangla(); a failure of language detection falls back
to the original path. The pipeline-level checks reuse the fakes of test_language_gate: an English
result has exactly the original 21 keys; a Bangla result from the Bangla pathway has two more.
"""

import types

import numpy as np
import pytest
import torch

import core.pipeline as pipeline
import transcription.transcriber as transcriber
from tests.test_language_gate import lang, run_clip, stages  # noqa: F401  (fixtures)
from tests.test_pipeline_resilience import LEGACY_KEYS, SEGMENTS, TRANSCRIPT

WHISPER_RESULT = {
    "text": " Hello world. This is a test.",
    "segments": [{"start": 0.0, "end": 2.0, "text": " Hello world."}, {"start": 2.0, "end": 4.4, "text": " This is a test."}],
    "language": "en",
}


class FakeWhisper:
    """Records what the transcriber asks of Whisper."""

    device = torch.device("cpu")
    dims = types.SimpleNamespace(n_mels=80)

    def __init__(self, probs):
        self.probs = probs
        self.transcribe_calls = []

    def detect_language(self, mel):
        assert tuple(mel.shape) == (80, 3000)                  # the first 30 s, as transcribe() would see them
        return None, self.probs

    def transcribe(self, *args, **kwargs):
        self.transcribe_calls.append((args, kwargs))
        return dict(WHISPER_RESULT)


@pytest.fixture
def whisper_env(monkeypatch, tmp_path):
    def make(probs):
        fake = FakeWhisper(probs)
        monkeypatch.setattr(transcriber, "_load_whisper", lambda name="base": fake)
        monkeypatch.setattr(transcriber.whisper, "load_audio", lambda path: np.zeros(16000 * 3, dtype="float32"))
        return fake
    return make


def test_english_calls_whisper_transcribe_exactly_as_before(whisper_env, tmp_path, monkeypatch):
    fake = whisper_env({"en": 0.93, "bn": 0.02})
    monkeypatch.setattr("transcription.bangla_asr.transcribe_bangla", lambda *a, **k: pytest.fail("the Bangla pathway must not run"))
    audio = str(tmp_path / "clip.mp3")

    result = transcriber.transcribe_audio(audio, output_folder=str(tmp_path))

    assert fake.transcribe_calls == [((audio,), {})]          # one call, one argument, no keyword arguments
    assert result == {
        "success":         True,
        "transcript":      " Hello world. This is a test.",
        "segments":        WHISPER_RESULT["segments"],
        "transcript_path": str(tmp_path / "clip.txt"),
        "language":        "en",
        "duration":        4.4,
        "word_count":      6,
        "processing_time": result["processing_time"],
    }
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == " Hello world. This is a test."


@pytest.mark.parametrize("probs", [{"fr": 0.8, "en": 0.1}, {"hi": 0.6, "bn": 0.3}, {"ur": 0.5}])
def test_every_other_language_takes_the_same_whisper_path(whisper_env, tmp_path, monkeypatch, probs):
    fake = whisper_env(probs)
    monkeypatch.setattr("transcription.bangla_asr.transcribe_bangla", lambda *a, **k: pytest.fail("the Bangla pathway must not run"))
    audio = str(tmp_path / "clip.mp3")

    result = transcriber.transcribe_audio(audio, output_folder=str(tmp_path))

    assert result["success"] is True and fake.transcribe_calls == [((audio,), {})]


def test_detected_bangla_goes_to_the_bangla_pathway_and_not_to_whisper(whisper_env, tmp_path, monkeypatch):
    fake = whisper_env({"bn": 0.7, "hi": 0.2})
    calls = []
    sentinel = {"success": True, "language": "bn", "transcript": "x"}
    monkeypatch.setattr("transcription.bangla_asr.transcribe_bangla", lambda audio, path, folder: (calls.append((len(audio), path, folder)), sentinel)[1])

    result = transcriber.transcribe_audio(str(tmp_path / "clip.mp3"), output_folder=str(tmp_path))

    assert result is sentinel and fake.transcribe_calls == []
    assert calls == [(16000 * 3, str(tmp_path / "clip.mp3"), str(tmp_path))]


def test_a_failure_of_language_detection_falls_back_to_the_original_path(whisper_env, tmp_path, monkeypatch):
    fake = whisper_env({"en": 1.0})
    fake.detect_language = lambda mel: (_ for _ in ()).throw(RuntimeError("boom"))
    audio = str(tmp_path / "clip.mp3")

    result = transcriber.transcribe_audio(audio, output_folder=str(tmp_path))

    assert result["success"] is True and result["language"] == "en" and fake.transcribe_calls == [((audio,), {})]


def test_the_detection_routine_picks_the_most_probable_language(whisper_env):
    fake = whisper_env({"en": 0.2, "bn": 0.7, "hi": 0.1})

    assert transcriber.detect_language(fake, np.zeros(16000 * 40, dtype="float32")) == ("bn", 0.7)


# ------------------------------------------------------------------------------------- the pipeline's result keys
ENGLISH_KEYS = LEGACY_KEYS | {"summary_error", "subtitle_error", "language_status", "nlp_skipped"}
BANGLA_SEGMENTS = [{"start": 0.0, "end": 2.0, "text": "আজ আবহাওয়া সুন্দর।"}, {"start": 2.5, "end": 5.0, "text": "মন ভালো আছে।"}]


def bangla_transcription(path):
    return {
        "success": True, "transcript": "আজ আবহাওয়া সুন্দর। মন ভালো আছে।", "segments": SEGMENTS, "asr_segments": BANGLA_SEGMENTS,
        "language": "bn", "duration": 5.0, "word_count": 6, "processing_time": 0.1,
        "asr_model": {"repo": "arijitx/wav2vec2-xls-r-300m-bengali", "revision": "45ed7c70"},
    }


def test_an_english_result_has_exactly_the_original_21_keys(stages, lang, tmp_path):
    lang.code = "en"

    result = run_clip(tmp_path)

    assert len(result) == 21 and set(result) == ENGLISH_KEYS and "bangla_analysis" not in result and "asr_model" not in result


def test_a_bangla_result_from_the_bangla_pathway_has_two_more_keys(stages, lang, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "transcribe_audio", bangla_transcription)
    monkeypatch.setattr(pipeline, "analyze_bangla", lambda texts: (seen.append(texts), {"success": True, "status": "Experimental"})[1])
    for name in ("predict_category", "analyze_sentiment", "extract_keywords", "generate_summary"):
        monkeypatch.setattr(pipeline, name, lambda *a, **k: pytest.fail("English-only stages must not run for Bangla"))

    result = run_clip(tmp_path)

    assert len(result) == 23 and set(result) == ENGLISH_KEYS | {"bangla_analysis", "asr_model"}
    assert result["language_status"] == "experimental" and result["nlp_skipped"] is True
    assert result["summary"] == "" and result["keywords"] == [] and result["category"] == "Unknown"
    assert result["bangla_analysis"] == {"success": True, "status": "Experimental"}
    assert result["asr_model"]["revision"] == "45ed7c70"
    assert seen == [["আজ আবহাওয়া সুন্দর।", "মন ভালো আছে।"]]               # the segment texts, not the transcript


def test_a_failure_of_the_bangla_analysis_keeps_the_job(stages, lang, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "transcribe_audio", bangla_transcription)

    def boom(texts):
        raise RuntimeError("model file missing")

    monkeypatch.setattr(pipeline, "analyze_bangla", boom)

    result = run_clip(tmp_path)

    assert result["success"] is True and result["transcript"].startswith("আজ")
    assert result["bangla_analysis"] == {"success": False, "error": "model file missing"}
    assert result["subtitle_error"] is None


def test_a_language_other_than_bangla_never_calls_the_bangla_analysis(stages, lang, tmp_path, monkeypatch):
    lang.code = "fr"
    monkeypatch.setattr(pipeline, "analyze_bangla", lambda texts: pytest.fail("not for French"))

    result = run_clip(tmp_path)

    assert result["success"] is True and len(result) == 21
