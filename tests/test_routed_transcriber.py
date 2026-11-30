"""
Mixed-language transcription (transcription.routed_transcriber) with fakes: no models, no ffmpeg.

Checked: each run goes to the right speech model with the right audio, English times are offset and clamped to
their run, cues of both languages come out ordered with their language, only one speech model is in memory at a
time (Whisper is released before XLS-R is loaded, XLS-R is never loaded when no Bangla run exists), the result
language and shares, the keys Bangla analysis needs, every fallback case, and the switches in config and
transcribe_audio() that keep Auto and the default configuration exactly as they were.
"""

import types

import numpy as np
import pytest
import torch

import config
import ml.model_memory as model_memory
import transcription.bangla_asr as bangla_asr
import transcription.routed_transcriber as routed
import transcription.transcriber as transcriber
from tests.test_bangla_asr import FakeModel, FakeProcessor

SR = 16000
# bn 0-5 s, en 6-11 s, bn 12-17 s: loud noise is "Bangla" for the fake detector, quiet noise is "English"
SEGMENTS = [(0.0, 5.0), (6.0, 11.0), (12.0, 17.0)]
LANGS = ["bn", "en", "bn"]
BN_DECODINGS = [("এক দুই", [("এক", 10, 25), ("দুই", 30, 50)]), ("তিন চার", [("তিন", 5, 20), ("চার", 25, 40)])]


def make_audio(langs, segments):
    rng = np.random.default_rng(1)
    audio = np.zeros(int(segments[-1][1] * SR) + SR, dtype="float32")
    for lang, (a, b) in zip(langs, segments):
        amp = {"bn": 0.3, "en": 0.001, "music": 0.03}[lang]
        audio[int(a * SR):int(b * SR)] = (rng.standard_normal(int((b - a) * SR)) * amp).astype("float32")
    return audio


class FakeWhisper:
    device = torch.device("cpu")
    dims = types.SimpleNamespace(n_mels=80)
    is_multilingual = True
    num_languages = 99

    def __init__(self, fail_detection=False, zero_mass=False):
        self.transcribe_calls, self.fail_detection, self.zero_mass = [], fail_detection, zero_mass

    def embed_audio(self, mel):
        return mel

    def logits(self, tokens, features):
        out = torch.zeros(len(tokens), 1, 51865)
        for i, m in enumerate(features):
            if 0.5 < float(m.max()) <= 0.9:                      # the "music" level of make_audio()
                out[i, 0, 50362] = 20.0
        return out

    def detect_language(self, mel):
        if self.fail_detection:
            raise RuntimeError("detector exploded")
        if self.zero_mass:
            return None, [{"hi": 1.0, "bn": 0.0, "en": 0.0} for _ in mel]
        out = []
        for m in mel:
            level = float(m.max())
            out.append({"bn": 0.97, "en": 0.02} if level > 0.9 else {"bn": 0.9, "en": 0.01, "hi": 0.05} if level > 0.5 else {"bn": 0.02, "en": 0.97})
        return None, out

    def transcribe(self, audio, language=None, **kwargs):
        self.transcribe_calls.append((len(audio), language))
        return {"segments": [{"start": 0.5, "end": 2.0, "text": " Hello there."},
                             {"start": 2.0, "end": 9.0, "text": " this runs past the end of its run."},
                             {"start": 3.0, "end": 3.5, "text": "   "}]}


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Patches Whisper, XLS-R, the segmenter and the audio loader; returns a recorder of what happened."""
    rec = types.SimpleNamespace(events=[], whisper=FakeWhisper(), processor=None, audio=None, segments=list(SEGMENTS), langs=list(LANGS))

    def load_whisper(name="base"):
        rec.events.append("load_whisper")
        return rec.whisper

    def load_bangla():
        rec.events.append("load_xlsr")
        rec.processor = FakeProcessor(list(BN_DECODINGS) * 3)
        return rec.processor, FakeModel()

    def release(only=None):
        rec.events.append(("release", tuple(only) if only else None))
        return []

    def setup(langs=None, segments=None):
        rec.langs, rec.segments = langs or rec.langs, segments or rec.segments
        rec.audio = make_audio(rec.langs, rec.segments)

    setup()
    monkeypatch.setattr(transcriber, "_load_whisper", load_whisper)
    monkeypatch.setattr(bangla_asr, "_load_bangla_asr", load_bangla)
    monkeypatch.setattr(model_memory, "release_asr_models", release)
    monkeypatch.setattr(transcriber.whisper, "load_audio", lambda path: rec.audio)
    monkeypatch.setattr(routed, "segment_audio", lambda audio: (rec.segments, 2))
    rec.setup, rec.folder = setup, str(tmp_path)
    return rec


def run(env, name="clip"):
    return routed.transcribe_mixed(str(env.folder + f"/{name}.mp3"), output_folder=env.folder)


# -------------------------------------------------------------------------------------------- the routing
def test_each_run_goes_to_its_speech_model_with_its_own_audio(env):
    result = run(env)

    assert result["success"] is True
    assert env.whisper.transcribe_calls == [(5 * SR, "en")]                        # only the English run, as English
    assert [c[0] for c in env.processor.calls] == [5 * SR, 5 * SR]   # the two Bangla segments, whole
    assert [(r["lang"], r["start"], r["end"]) for r in result["language_runs"]] == [("bn", 0.0, 5.0), ("en", 6.0, 11.0), ("bn", 12.0, 17.0)]


def test_cues_of_both_languages_are_ordered_carry_their_language_and_english_is_offset_and_clamped(env):
    result = run(env)
    cues = result["segments"]

    assert [c["lang"] for c in cues] == ["bn", "en", "en", "bn"]
    assert [c["text"] for c in cues] == ["এক দুই", "Hello there.", "this runs past the end of its run.", "তিন চার"]
    assert cues[1]["start"] == pytest.approx(6.5) and cues[1]["end"] == pytest.approx(8.0)       # run start 6.0 + Whisper's 0.5 and 2.0
    assert cues[2]["start"] == pytest.approx(8.0) and cues[2]["end"] == pytest.approx(11.0)      # 6.0 + 9.0 = 15.0 is clamped to the run end
    assert all(b["start"] >= a["end"] - 1e-9 for a, b in zip(cues, cues[1:]))
    assert cues[0]["start"] == pytest.approx(0.2) and cues[3]["start"] == pytest.approx(12.1)    # CTC offsets plus the segment start


def test_only_one_speech_model_is_in_memory_at_a_time(env):
    run(env)
    assert env.events == ["load_whisper", ("release", ("whisper",)), "load_xlsr", ("release", None)]


def test_xlsr_is_never_loaded_when_there_is_no_bangla_run(env):
    env.setup(langs=["en", "en", "en"])
    result = run(env)
    assert "load_xlsr" not in env.events
    assert result["language"] == "en" and "asr_segments" not in result and "asr_model" not in result


def test_whisper_is_not_asked_to_transcribe_when_there_is_no_english_run(env):
    env.setup(langs=["bn", "bn", "bn"])
    result = run(env)
    assert env.whisper.transcribe_calls == []
    assert result["language"] == "bn"


# ------------------------------------------------------------------------------------------ the result
def test_a_mixed_result_has_the_language_runs_shares_and_routing_details_but_no_bangla_analysis_input(env):
    result = run(env)

    assert result["language"] == "mixed"
    assert result["language_shares"] == {"bn": pytest.approx(0.667, abs=1e-3), "en": pytest.approx(0.333, abs=1e-3)}
    assert result["language_runs"][1]["p_bn"] < 0.1 and result["language_runs"][0]["p_bn"] > 0.9
    assert result["routing"] == {"mode": "segment", "p_high": config.ROUTING_P_HIGH, "min_run_s": config.ROUTING_MIN_RUN_S,
                                 "min_share": config.ROUTING_MIN_SHARE, "segments": 3, "silences": 2, "uncertain_segments": 0, "runs": 3,
                                 "guard": config.ROUTING_GUARD, "other_segments": 0}
    assert "asr_segments" not in result and "asr_model" not in result            # Bangla models read Bangla text only
    assert "routing_fallback" not in result


def test_the_transcript_is_both_languages_in_time_order_and_is_written_to_disk(env, tmp_path):
    result = run(env)
    assert result["transcript"] == "এক দুই Hello there. this runs past the end of its run. তিন চার"
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == result["transcript"]
    assert result["transcript_path"] == str(tmp_path / "clip.txt")
    assert result["word_count"] == len(result["transcript"].split())
    assert result["duration"] == pytest.approx(18.0) and isinstance(result["processing_time"], float)


def test_a_mostly_bangla_result_is_bangla_and_gives_the_bangla_models_only_the_bangla_segments(env):
    segments = [(0.0, 30.0), (31.0, 61.0), (62.0, 92.0), (93.0, 96.0)]
    env.setup(langs=["bn", "bn", "bn", "en"], segments=segments)
    env.processor = None
    result = run(env)

    assert result["language"] == "bn"                                              # English is 3 of 93 s: below the minimum share
    assert [s["text"] for s in result["asr_segments"]] == ["এক দুই", "তিন চার", "এক দুই"]
    assert all(set(s) == {"start", "end", "text"} for s in result["asr_segments"])
    assert result["asr_model"] == {"repo": config.BANGLA_ASR_REPO, "revision": config.BANGLA_ASR_REVISION}


# ---------------------------------------------------------------------------------------------- fallback
@pytest.fixture
def file_level(monkeypatch):
    calls = []

    def fake(audio_path, model_name="base", output_folder="x", language="auto"):
        calls.append((audio_path, language))
        return {"success": True, "transcript": "file level", "segments": [], "language": "en"}

    monkeypatch.setattr(transcriber, "transcribe_audio", fake)
    return calls


def test_nothing_decidable_falls_back_to_the_auto_path_and_says_why(env, file_level):
    env.whisper = FakeWhisper(zero_mass=True)
    result = run(env)
    assert file_level == [(env.folder + "/clip.mp3", "auto")]
    assert result["transcript"] == "file level" and "uncertain" in result["routing_fallback"]
    assert "language_runs" not in result


def test_a_failing_detector_falls_back(env, file_level):
    env.whisper = FakeWhisper(fail_detection=True)
    result = run(env)
    assert file_level and "detector exploded" in result["routing_fallback"]


def test_no_speech_segments_fall_back(env, file_level):
    env.segments = []
    result = run(env)
    assert file_level and result["routing_fallback"] == "no speech segments"


def test_a_failing_bangla_model_falls_back_and_everything_is_released(env, file_level, monkeypatch):
    monkeypatch.setattr(bangla_asr, "_load_bangla_asr", lambda: (_ for _ in ()).throw(bangla_asr.BanglaModelUnavailable("no network")))
    result = run(env)
    assert file_level and "no network" in result["routing_fallback"]
    assert env.events[-1] == ("release", None)


def test_a_failed_fallback_is_reported_as_the_failure_it_is(env, monkeypatch):
    env.whisper = FakeWhisper(fail_detection=True)
    monkeypatch.setattr(transcriber, "transcribe_audio", lambda *a, **k: {"success": False, "error": "also failed"})
    assert run(env) == {"success": False, "error": "also failed"}


# ------------------------------------------------------------------- the switches: config and transcribe_audio
def test_the_default_is_file_level_and_the_radio_has_no_mixed_choice():
    assert config.ASR_ROUTING == "file"
    assert config.language_choices() == config.LANGUAGE_CHOICES
    assert list(config.LANGUAGE_CHOICES) == ["auto", "bn", "en"]


def test_segment_routing_adds_a_mixed_choice_and_leaves_the_base_choices_alone(monkeypatch):
    monkeypatch.setattr(config, "ASR_ROUTING", "segment")
    choices = config.language_choices()
    assert list(choices) == ["auto", "bn", "en", "mixed"] and "experimental" in choices["mixed"].lower()
    assert list(config.LANGUAGE_CHOICES) == ["auto", "bn", "en"]


def test_mixed_is_refused_while_routing_is_off(tmp_path):
    result = transcriber.transcribe_audio(str(tmp_path / "clip.mp3"), output_folder=str(tmp_path), language="mixed")
    assert result["success"] is False and "switched off" in result["error"]


def test_mixed_reaches_the_routed_transcriber_when_routing_is_on(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ASR_ROUTING", "segment")
    calls = []
    monkeypatch.setattr(routed, "transcribe_mixed", lambda path, model, folder: (calls.append((path, model, folder)), {"success": True})[1])
    result = transcriber.transcribe_audio(str(tmp_path / "clip.mp3"), output_folder=str(tmp_path), language="mixed")
    assert result == {"success": True} and calls == [(str(tmp_path / "clip.mp3"), config.WHISPER_MODEL, str(tmp_path))]


def test_auto_never_routes_even_when_routing_is_on(monkeypatch, tmp_path):
    from tests.test_english_unchanged import FakeWhisper as PlainWhisper
    monkeypatch.setattr(config, "ASR_ROUTING", "segment")
    fake = PlainWhisper({"en": 0.9})
    monkeypatch.setattr(transcriber, "_load_whisper", lambda name="base": fake)
    monkeypatch.setattr(transcriber.whisper, "load_audio", lambda path: np.zeros(16000 * 3, dtype="float32"))
    monkeypatch.setattr(routed, "transcribe_mixed", lambda *a, **k: pytest.fail("Auto must not use routing"))
    audio = str(tmp_path / "clip.mp3")

    assert transcriber.transcribe_audio(audio, output_folder=str(tmp_path))["language"] == "en"
    assert fake.transcribe_calls == [((audio,), {})]


def test_release_can_be_limited_to_one_model(monkeypatch):
    cleared = []
    monkeypatch.setattr(transcriber._load_whisper, "clear", lambda: cleared.append("w"), raising=False)
    monkeypatch.setattr(bangla_asr._load_bangla_asr, "clear", lambda: cleared.append("x"), raising=False)
    assert model_memory.release_asr_models(only=("whisper",)) == ["whisper"] and cleared == ["w"]
    assert model_memory.release_asr_models() == ["whisper", "xlsr_bangla"]


# ----------------------------------------------------------------------------------------------- the guard (B1 follow-up)
def test_a_non_speech_run_goes_to_whisper_in_english_never_to_xlsr_when_the_guard_is_on(env, monkeypatch):
    monkeypatch.setattr(config, "ROUTING_GUARD", "nospeech")
    env.setup(langs=["bn", "music", "bn"], segments=[(0.0, 5.0), (6.0, 16.0), (17.0, 22.0)])
    result = run(env)

    assert [c[0] for c in env.processor.calls] == [5 * SR, 5 * SR]                     # XLS-R: only the two Bangla segments
    assert env.whisper.transcribe_calls == [(10 * SR, "en")]                           # the music went to Whisper, as English
    assert [(r["lang"], r["start"], r["end"]) for r in result["language_runs"]] == [("bn", 0.0, 5.0), ("other", 6.0, 16.0), ("bn", 17.0, 22.0)]
    assert result["language"] == "bn" and result["language_shares"]["other"] == pytest.approx(0.5)
    assert result["routing"]["guard"] == "nospeech" and result["routing"]["other_segments"] == 1
    assert [c["lang"] for c in result["segments"]] == ["bn", "other", "other", "bn"]


def test_without_the_guard_the_same_music_is_decoded_by_xlsr(env, monkeypatch):
    monkeypatch.setattr(config, "ROUTING_GUARD", "none")
    env.setup(langs=["bn", "music", "bn"], segments=[(0.0, 5.0), (6.0, 16.0), (17.0, 22.0)])
    run(env)
    assert [c[0] for c in env.processor.calls] == [5 * SR, 10 * SR, 5 * SR]


def test_a_file_with_no_bangla_or_english_speech_falls_back_to_the_auto_path(env, file_level, monkeypatch):
    monkeypatch.setattr(config, "ROUTING_GUARD", "nospeech")
    env.setup(langs=["music", "music", "music"])
    result = run(env)
    assert file_level and result["routing_fallback"] == "no segment is Bangla or English speech"
    assert "load_xlsr" not in env.events
