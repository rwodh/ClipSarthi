"""
Bangla speech recognition (transcription.bangla_asr) with a fake model and processor: no download,
no torch weights. What is tested is the wiring: CTC frames to seconds, segment offsets, empty
segments, the result shape, the pinned revision and the error when the model cannot be loaded.
"""

import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import config
import transcription.bangla_asr as ba


class FakeProcessor:
    """Returns a fixed decoding per call, in order."""

    def __init__(self, decodings):
        self.decodings = list(decodings)
        self.feature_extractor = SimpleNamespace(sampling_rate=16000)
        self.calls = []

    def __call__(self, audio, sampling_rate, return_tensors):
        self.calls.append((len(audio), sampling_rate, return_tensors))
        return SimpleNamespace(input_values=torch.zeros(1, len(audio)))

    def batch_decode(self, ids, output_word_offsets=False):
        assert output_word_offsets is True
        text, offsets = self.decodings.pop(0)
        return SimpleNamespace(text=[text], word_offsets=[[{"word": w, "start_offset": s, "end_offset": e} for w, s, e in offsets]])


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(inputs_to_logits_ratio=320, conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2))

    def __call__(self, values):
        return SimpleNamespace(logits=torch.zeros(1, 10, 5))


def test_frames_are_converted_to_seconds_with_the_models_stride():
    proc = FakeProcessor([("এক দুই", [("এক", 10, 25), ("দুই", 30, 50)])])

    text, words = ba.decode_segment(proc, FakeModel(), np.zeros(16000, dtype="float32"))

    assert text == "এক দুই"
    assert words == [{"text": "এক", "start": pytest.approx(0.2), "end": pytest.approx(0.5)},
                     {"text": "দুই", "start": pytest.approx(0.6), "end": pytest.approx(1.0)}]
    assert proc.calls == [(16000, 16000, "pt")]


@pytest.fixture
def fake_pipeline(monkeypatch):
    """Two non-empty segments and one empty one; the segmenter and the model are replaced."""
    decodings = [("এক দুই", [("এক", 0, 10), ("দুই", 20, 40)]), ("", []), ("তিন", [("তিন", 5, 30)])]
    monkeypatch.setattr(ba, "_load_bangla_asr", lambda: (FakeProcessor(decodings), FakeModel()))
    monkeypatch.setattr(ba, "segment_audio", lambda audio: ([(0.0, 3.0), (3.0, 5.0), (6.0, 9.0)], 2))


def test_result_has_the_shape_of_the_whisper_result_plus_two_keys(fake_pipeline, tmp_path):
    audio = np.zeros(9 * 16000, dtype="float32")

    result = ba.transcribe_bangla(audio, str(tmp_path / "clip.mp3"), str(tmp_path))

    assert set(result) == {"success", "transcript", "segments", "transcript_path", "language", "duration", "word_count",
                           "processing_time", "asr_segments", "asr_model"}
    assert result["success"] is True and result["language"] == "bn"
    assert result["duration"] == 9.0 and result["word_count"] == 3
    assert result["transcript"] == "এক দুই তিন"
    assert (tmp_path / "clip.txt").read_text(encoding="utf-8") == "এক দুই তিন"


def test_empty_segments_are_dropped_and_asr_segments_keep_the_segment_times(fake_pipeline, tmp_path):
    result = ba.transcribe_bangla(np.zeros(9 * 16000, dtype="float32"), str(tmp_path / "clip.mp3"), str(tmp_path))

    assert result["asr_segments"] == [{"start": 0.0, "end": 3.0, "text": "এক দুই"}, {"start": 6.0, "end": 9.0, "text": "তিন"}]


def test_cue_times_are_the_segment_start_plus_the_word_offsets(fake_pipeline, tmp_path):
    result = ba.transcribe_bangla(np.zeros(9 * 16000, dtype="float32"), str(tmp_path / "clip.mp3"), str(tmp_path))

    cues = result["segments"]
    assert [c["text"] for c in cues] == ["এক দুই", "তিন"]
    assert cues[0]["start"] == pytest.approx(0.0) and cues[0]["end"] == pytest.approx(0.8)         # 40 frames x 0.02 s
    assert cues[1]["start"] == pytest.approx(6.0 + 0.1) and cues[1]["end"] == pytest.approx(6.0 + 0.6)


def test_the_model_is_pinned_to_the_a6_revision():
    assert config.BANGLA_ASR_REPO == "arijitx/wav2vec2-xls-r-300m-bengali"
    assert re.fullmatch(r"[0-9a-f]{40}", config.BANGLA_ASR_REVISION)
    assert config.BANGLA_ASR_REVISION.startswith("45ed7c70")


def test_loader_passes_the_pinned_revision_and_wraps_failures(monkeypatch):
    seen = {}

    def processor(repo, revision=None):
        seen["processor"] = (repo, revision)
        raise OSError("offline")

    import transformers
    monkeypatch.setattr(transformers.Wav2Vec2Processor, "from_pretrained", staticmethod(processor))
    ba._load_bangla_asr.clear()

    with pytest.raises(ba.BanglaModelUnavailable) as error:
        ba._load_bangla_asr()

    assert seen["processor"] == (config.BANGLA_ASR_REPO, config.BANGLA_ASR_REVISION)
    assert "1.3 GB" in str(error.value) and "offline" in str(error.value)
    ba._load_bangla_asr.clear()
