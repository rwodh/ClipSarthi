"""
The language choice in the UI: Auto (default, the original behaviour), Bangla, English.

transcribe_audio(): Auto detects as before; a manual choice skips detection (Bangla does not even
load Whisper; English makes Whisper transcribe as English). The pipeline passes the choice on without
changing the Auto call. The app's radio button defaults to Auto and its choice reaches the pipeline
entry points for a URL and for a batch.
"""

import numpy as np
import pytest

import config
import core.pipeline as pipeline
import transcription.transcriber as transcriber
from streamlit.testing.v1 import AppTest
from tests.test_english_unchanged import WHISPER_RESULT, FakeWhisper, whisper_env  # noqa: F401  (fixture)
from tests.test_language_gate import lang, run_clip, stages  # noqa: F401  (fixtures)

BANGLA_RESULT = {"success": True, "language": "bn", "transcript": "x", "asr_segments": [], "segments": []}


@pytest.fixture
def bangla_calls(monkeypatch):
    calls = []
    monkeypatch.setattr("transcription.bangla_asr.transcribe_bangla", lambda audio, path, folder: (calls.append((len(audio), path)), BANGLA_RESULT)[1])
    return calls


def forbid_detection(fake):
    def boom(mel):
        raise AssertionError("language detection must not run for a manual choice")
    fake.detect_language = boom


# --------------------------------------------------------------------------------------------------- the choices
def test_the_choices_are_auto_bangla_english_and_auto_is_the_default():
    assert list(config.LANGUAGE_CHOICES) == ["auto", "bn", "en"]
    assert config.LANGUAGE_AUTO == "auto"
    assert config.LANGUAGE_CHOICES["auto"] == "Auto-detect"


# ------------------------------------------------------------------------------------------------------- Auto
def test_auto_detects_the_language_and_is_the_default(whisper_env, tmp_path, bangla_calls):
    fake = whisper_env({"en": 0.9})
    audio = str(tmp_path / "clip.mp3")

    default = transcriber.transcribe_audio(audio, output_folder=str(tmp_path))
    explicit = transcriber.transcribe_audio(audio, output_folder=str(tmp_path), language="auto")

    assert default["language"] == explicit["language"] == "en"
    assert fake.transcribe_calls == [((audio,), {})] * 2           # the original call: one argument, nothing else
    assert bangla_calls == []


def test_auto_still_routes_detected_bangla_to_the_bangla_pathway(whisper_env, tmp_path, bangla_calls):
    fake = whisper_env({"bn": 0.8, "hi": 0.1})

    result = transcriber.transcribe_audio(str(tmp_path / "clip.mp3"), output_folder=str(tmp_path), language="auto")

    assert result is BANGLA_RESULT and fake.transcribe_calls == [] and len(bangla_calls) == 1


# ----------------------------------------------------------------------------------------------------- Bangla
def test_bangla_skips_detection_and_does_not_even_load_whisper(whisper_env, tmp_path, bangla_calls, monkeypatch):
    fake = whisper_env({"en": 0.99})                               # the detector would say English
    forbid_detection(fake)
    monkeypatch.setattr(transcriber, "_load_whisper", lambda *a, **k: pytest.fail("Whisper must not be loaded for a manual Bangla choice"))

    result = transcriber.transcribe_audio(str(tmp_path / "clip.mp3"), output_folder=str(tmp_path), language="bn")

    assert result is BANGLA_RESULT
    assert bangla_calls == [(16000 * 3, str(tmp_path / "clip.mp3"))]
    assert fake.transcribe_calls == []


# ---------------------------------------------------------------------------------------------------- English
def test_english_skips_detection_and_transcribes_as_english(whisper_env, tmp_path, bangla_calls):
    fake = whisper_env({"bn": 0.99})                               # the detector would say Bangla
    forbid_detection(fake)
    audio = str(tmp_path / "clip.mp3")

    result = transcriber.transcribe_audio(audio, output_folder=str(tmp_path), language="en")

    assert result["success"] is True and result["language"] == "en" and result["transcript"] == WHISPER_RESULT["text"]
    assert fake.transcribe_calls == [((audio,), {"language": "en"})]
    assert bangla_calls == []


def test_an_unknown_choice_is_a_clean_failure(whisper_env, tmp_path, bangla_calls):
    fake = whisper_env({"en": 1.0})

    result = transcriber.transcribe_audio(str(tmp_path / "clip.mp3"), output_folder=str(tmp_path), language="fr")

    assert result["success"] is False and "Unknown language choice" in result["error"]
    assert fake.transcribe_calls == [] and bangla_calls == []


# ------------------------------------------------------------------------------------- the pipeline passes it on
@pytest.fixture
def recorded(monkeypatch, stages):
    calls = []

    def fake_transcribe(audio_path, **kwargs):
        calls.append((audio_path, kwargs))
        return {"success": True, "transcript": "A short transcript.", "segments": [], "language": "en", "duration": 1.0,
                "word_count": 3, "processing_time": 0.1}

    monkeypatch.setattr(pipeline, "transcribe_audio", fake_transcribe)
    return calls


def test_auto_calls_transcribe_audio_with_the_audio_path_only(recorded, tmp_path):
    pipeline.run_pipeline(str(tmp_path / "clip.mp4"))
    pipeline.run_pipeline(str(tmp_path / "clip.mp4"), "auto")

    assert [kwargs for _, kwargs in recorded] == [{}, {}]


@pytest.mark.parametrize("choice", ["bn", "en"])
def test_a_manual_choice_reaches_transcribe_audio(recorded, tmp_path, choice):
    pipeline.run_pipeline(str(tmp_path / "clip.mp4"), choice)

    assert [kwargs for _, kwargs in recorded] == [{"language": choice}]


@pytest.mark.parametrize("choice", ["auto", "bn", "en"])
def test_the_choice_is_threaded_through_url_and_batch_runs(recorded, tmp_path, choice):
    pipeline.run_from_url("u1", choice)
    batch = pipeline.run_batch_from_urls(["u1", "u2"], choice)

    expected = {} if choice == "auto" else {"language": choice}
    assert [kwargs for _, kwargs in recorded] == [expected] * 3
    assert len(batch["results"]) == 2


# --------------------------------------------------------------------------------------------------------- the UI
@pytest.fixture
def app(monkeypatch):
    """The real app with the network and the background pipeline replaced; records what the buttons start."""
    started = []
    monkeypatch.setattr("utils.downloader.fetch_available_formats", lambda url: {"success": False, "error": "offline"})
    monkeypatch.setattr(pipeline, "start_background_pipeline", lambda fn, *args: started.append((fn.__name__, *args)))
    monkeypatch.setattr(pipeline, "start_batch_pipeline", lambda urls, language="auto": started.append(("batch", tuple(urls), language)))
    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=120).run()
    return at, started


def test_the_radio_offers_the_three_choices_and_defaults_to_auto(app):
    at, _ = app

    radio = at.radio(key="language_choice")

    assert not at.exception
    assert radio.options == ["Auto-detect", "Bangla", "English"]
    assert radio.value == "auto"


@pytest.mark.parametrize("label, choice", [("Auto-detect", "auto"), ("Bangla", "bn"), ("English", "en")])
def test_the_selected_language_is_passed_to_a_url_job(app, label, choice):
    at, started = app
    at.radio(key="language_choice").set_value(choice).run()
    at.text_input[0].set_value("https://example.com/video").run()

    at.button(key="url_button").click().run()

    assert not at.exception
    assert started == [("run_from_url", "https://example.com/video", choice)]


@pytest.mark.parametrize("choice", ["auto", "bn", "en"])
def test_the_selected_language_is_passed_to_a_batch_job(app, choice):
    at, started = app
    at.radio(key="language_choice").set_value(choice).run()
    at.text_area[0].set_value("https://example.com/a\nhttps://example.com/b").run()

    at.button(key="batch_button").click().run()

    assert not at.exception
    assert started == [("batch", ("https://example.com/a", "https://example.com/b"), choice)]
