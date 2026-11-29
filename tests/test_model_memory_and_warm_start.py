"""multilingual_v1 only: the speech models are released after transcription, and the topic encoder is
warm-loaded once in a background thread (analysis waits for it). The legacy path does neither."""

import threading
import time

import pytest

import config
import core.pipeline as pipeline
import ml.content_analyzer as ca
import ml.model_memory as mm
import transcription.bangla_asr as bangla_asr
import transcription.transcriber as transcriber
from tests.test_language_gate import lang, run_clip, stages  # noqa: F401  (fixtures)
from tests.test_category_model_flag import analysis


@pytest.fixture
def released(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "release_asr_models", lambda: calls.append("released") or [])
    return calls


def test_the_speech_models_are_released_after_transcription_on_v1(monkeypatch, stages, lang, tmp_path, released):
    order = []
    monkeypatch.setattr(config, "CATEGORY_MODEL", "multilingual_v1")
    monkeypatch.setattr(pipeline, "release_asr_models", lambda: order.append("release") or [])
    monkeypatch.setattr(pipeline, "analyze_content", lambda t, l: (order.append("topics"), analysis(language=l))[1])
    real = pipeline.transcribe_audio
    monkeypatch.setattr(pipeline, "transcribe_audio", lambda p: (order.append("transcribe"), real(p))[1])
    run_clip(tmp_path)
    assert order == ["transcribe", "release", "topics"]


def test_the_legacy_path_never_releases_anything(stages, lang, tmp_path, released):
    assert config.CATEGORY_MODEL == "legacy_nb"
    run_clip(tmp_path)
    assert released == []


def test_release_clears_both_speech_model_caches(monkeypatch):
    cleared = []
    monkeypatch.setattr(transcriber._load_whisper, "clear", lambda: cleared.append("w"), raising=False)
    monkeypatch.setattr(bangla_asr._load_bangla_asr, "clear", lambda: cleared.append("x"), raising=False)
    assert mm.release_asr_models() == ["whisper", "xlsr_bangla"] and cleared == ["w", "x"]


@pytest.fixture
def warm(monkeypatch):
    monkeypatch.setitem(ca._WARM, "thread", None)
    gate, calls = threading.Event(), []
    monkeypatch.setattr(ca, "load_bundle", lambda path=None: calls.append("bundle") or {"meta": {}})
    monkeypatch.setattr(ca, "raw_scores", lambda text, b: (calls.append("encode"), gate.wait(5))[0])
    yield gate, calls
    gate.set()
    ca.wait_for_warm_start(5)
    ca._WARM["thread"] = None


def test_warm_start_does_nothing_on_the_legacy_flag(warm):
    assert config.CATEGORY_MODEL == "legacy_nb"
    assert ca.warm_start() is False and ca.warm_start_info()["started"] is False


def test_warm_start_runs_once_in_the_background_and_analysis_waits(monkeypatch, warm):
    gate, calls = warm
    monkeypatch.setattr(config, "CATEGORY_MODEL", "multilingual_v1")
    assert ca.warm_start() is True and ca.warm_start() is False          # a second call starts no second thread
    assert ca.warm_start_info() == {"started": True, "ready": False, "seconds": None, "error": None}
    waited = []
    t = threading.Thread(target=lambda: (ca.wait_for_warm_start(5), waited.append(time.time())))
    t.start()
    time.sleep(0.2)
    assert waited == []                                                  # still waiting for the load
    gate.set()
    t.join(5)
    assert waited and calls == ["bundle", "encode"]
    info = ca.warm_start_info()
    assert info["ready"] is True and info["seconds"] is not None and info["error"] is None


def test_a_failed_warm_start_is_reported_not_raised(monkeypatch, warm):
    monkeypatch.setattr(config, "CATEGORY_MODEL", "multilingual_v1")
    monkeypatch.setattr(ca, "load_bundle", lambda path=None: (_ for _ in ()).throw(RuntimeError("no bundle")))
    ca.warm_start()
    ca.wait_for_warm_start(5)
    info = ca.warm_start_info()
    assert info["ready"] is False and info["error"] == "no bundle"
