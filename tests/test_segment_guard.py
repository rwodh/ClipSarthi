"""
The minimum segment length guard (A7 finding): a very quiet clip could leave a speech interval of a few samples, which XLS-R cannot take
("Kernel size can't be greater than actual input size"). The guard drops segments shorter than the model's receptive field and the decoder
refuses to feed it anything shorter. Normal segmentation must not change at all: the 11 A6 test files segment exactly as before.
"""

import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import config
import transcription.bangla_asr as ba
from transcription import segmenter as seg

FIXTURES = Path(__file__).parent / "fixtures"
SR = seg.SAMPLE_RATE
CONV = {"conv_kernel": (10, 3, 3, 3, 3, 2, 2), "conv_stride": (5, 2, 2, 2, 2, 2, 2)}          # XLS-R 300m's feature encoder


# ----------------------------------------------------------------------------------------------- the constant
def test_the_minimum_input_is_the_receptive_field_of_the_feature_encoder():
    assert ba.min_input_samples(SimpleNamespace(**CONV)) == config.MODEL_MIN_INPUT_SAMPLES == 400


def test_the_constant_matches_the_real_model_config_when_it_is_cached():
    from transformers import AutoConfig

    try:
        cfg = AutoConfig.from_pretrained(config.BANGLA_ASR_REPO, revision=config.BANGLA_ASR_REVISION, local_files_only=True)
    except Exception:
        pytest.skip("the XLS-R config is not in the local cache")
    assert ba.min_input_samples(cfg) == config.MODEL_MIN_INPUT_SAMPLES


# ----------------------------------------------------------------------------------- muse_0792_m2's case (A7 note 3)
# silencedetect's own log for muse_0792_m2 after the app's MP3 step: two silences with a 4-sample gap, 3.237 s long
MUSE_0792_LOG = "silence_start: 0\nsilence_end: 1.6646 | silence_duration: 1.6646\nsilence_start: 1.6648\n"


def test_the_exact_log_of_muse_0792_m2_leaves_no_segment_instead_of_a_four_sample_sliver():
    silences = seg.parse_silences(MUSE_0792_LOG, 3.2369)
    intervals = seg.speech_intervals(silences, 3.2369)
    before_the_guard = seg.fit_segments(intervals)

    # one sliver of a few samples (4 in the real log; this log has 4-decimal times): far below what the model can take
    assert len(before_the_guard) == 1 and round((before_the_guard[0][1] - before_the_guard[0][0]) * SR) < 10
    assert seg.segments_from_log(MUSE_0792_LOG, 3.2369) == ([], 2)


def test_muse_0778_m2s_402_sample_interval_is_kept_as_before():
    log = "silence_start: 0\nsilence_end: 0.9046\nsilence_start: 0.9297\n"

    segments, _ = seg.segments_from_log(log, 3.0337)

    assert len(segments) == 1 and round((segments[0][1] - segments[0][0]) * SR) == 402                          # it decoded to empty text in A7: not a crash


@pytest.mark.parametrize("samples, kept", [(0, False), (1, False), (4, False), (399, False), (400, True), (401, True), (402, True)])
def test_the_boundary_is_400_samples(samples, kept):
    start = 1.0
    assert (len(seg.drop_unusable([(start, start + samples / SR)])) == 1) is kept


def test_a_sliver_among_normal_segments_is_dropped_and_the_others_are_untouched():
    segments = [(0.0, 5.0), (5.0, 5.0 + 4 / SR), (6.0, 12.0)]

    assert seg.drop_unusable(segments) == [(0.0, 5.0), (6.0, 12.0)]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_a_quiet_clip_with_one_tiny_click_reproduces_the_sliver_through_real_ffmpeg_and_is_guarded():
    rng = np.random.default_rng(1)
    audio = (rng.normal(0, 1, int(3.2369 * SR)) * 10 ** (-60 / 20) / 3).astype("float32")       # about -60 dBFS noise: far below -35 dB
    click = int(1.6646 * SR)
    audio[click:click + 4] = 0.5                                                                  # four loud samples in the middle

    log = seg.silencedetect_log(audio)
    silences = seg.parse_silences(log, len(audio) / SR)
    sliver = seg.fit_segments(seg.speech_intervals(silences, len(audio) / SR))

    assert len(silences) == 2 and len(sliver) == 1 and round((sliver[0][1] - sliver[0][0]) * SR) < config.MODEL_MIN_INPUT_SAMPLES
    assert seg.segment_audio(audio) == ([], 2)


# ---------------------------------------------------------------------------------------- the decoder refuses short input
class CountingModel:
    config = SimpleNamespace(inputs_to_logits_ratio=320, **CONV)

    def __call__(self, *a, **k):
        raise AssertionError("the model must not be called with an input it cannot take")


class NeverCalledProcessor:
    feature_extractor = SimpleNamespace(sampling_rate=16000)

    def __call__(self, *a, **k):
        raise AssertionError("the processor must not be called either")


def test_the_decoder_returns_nothing_for_input_shorter_than_the_model_minimum_without_calling_the_model():
    for n in (0, 4, 399):
        assert ba.decode_segment(NeverCalledProcessor(), CountingModel(), np.zeros(n, dtype="float32")) == ("", [])


def test_a_clip_whose_only_segment_is_a_sliver_gives_an_empty_result_not_an_exception(monkeypatch, tmp_path):
    monkeypatch.setattr(ba, "_load_bangla_asr", lambda: (NeverCalledProcessor(), CountingModel()))
    monkeypatch.setattr(ba, "segment_audio", lambda audio: seg.segments_from_log(MUSE_0792_LOG, 3.2369))        # silencedetect's log for that clip

    result = ba.transcribe_bangla(np.zeros(int(3.2369 * SR), dtype="float32"), str(tmp_path / "muse_0792_m2.mp3"), str(tmp_path))

    assert result["success"] is True and result["transcript"] == "" and result["asr_segments"] == [] and result["segments"] == []


# ------------------------------------------------------------------ the real model: the original crash and the fix (cached model)
@pytest.fixture(scope="module")
def real_xlsr():
    try:
        processor, model = ba._load_bangla_asr()
    except Exception:
        pytest.skip("the XLS-R model is not in the local cache")
    return processor, model


def test_the_real_model_rejects_four_samples_and_the_guard_prevents_that(real_xlsr):
    import torch

    processor, model = real_xlsr
    four = np.zeros(4, dtype="float32")
    inputs = processor(four, sampling_rate=SR, return_tensors="pt")
    with pytest.raises(RuntimeError, match="Kernel size can't be greater than actual input size"):                # the A7 error, reproduced
        with torch.inference_mode():
            model(inputs.input_values)

    assert ba.decode_segment(processor, model, four) == ("", [])                                                   # the guard
    assert ba.decode_segment(processor, model, np.zeros(config.MODEL_MIN_INPUT_SAMPLES, dtype="float32"))[0] == ""  # exactly the minimum runs


@pytest.mark.skipif(not os.environ.get("CLIPSARTHI_BANGLAMUSE_ZIP"), reason="set CLIPSARTHI_BANGLAMUSE_ZIP to the BanglaMUSE archive")
def test_the_real_muse_0792_m2_no_longer_crashes_the_bangla_pathway(real_xlsr, tmp_path):
    import csv
    import zipfile

    from transcription.transcriber import transcribe_audio
    from utils.audio_extractor import extract_audio

    manifest = os.environ.get("CLIPSARTHI_MANIFEST")
    if not manifest:
        pytest.skip("set CLIPSARTHI_MANIFEST to research/outputs/m2/p1/manifest.csv")
    row = next(r for r in csv.DictReader(open(manifest, encoding="utf-8", newline="")) if r["recording_id"] == "muse_0792_m2")
    src = tmp_path / ("muse_0792_m2" + os.path.splitext(row["source_path"])[1])
    src.write_bytes(zipfile.ZipFile(os.environ["CLIPSARTHI_BANGLAMUSE_ZIP"]).read(row["source_path"]))
    assert hashlib.sha256(src.read_bytes()).hexdigest() == row["source_sha256"]
    mp3 = extract_audio(str(src), output_folder=str(tmp_path / "audio"))["audio_path"]

    result = transcribe_audio(mp3, output_folder=str(tmp_path / "t"), language="bn")

    assert result["success"] is True and result["asr_segments"] == []                                              # was: RuntimeError (A7 note 3)


# ------------------------------------------------------------------------------- normal segmentation does not change at all
def test_the_guard_changes_nothing_when_every_segment_is_usable():
    rng = random.Random(11)
    for _ in range(300):
        dur, t, silences = rng.uniform(2.0, 60.0), 0.0, []
        while t < dur:
            t += rng.uniform(0.05, 6.0)
            gap = rng.uniform(0.5, 2.0)
            silences.append((t, min(dur, t + gap)))
            t += gap
        log = "".join(f"silence_start: {a}\nsilence_end: {b}\n" for a, b in silences)
        unguarded = seg.fit_segments(seg.speech_intervals(seg.parse_silences(log, dur), dur))
        if all(round((b - a) * SR) >= config.MODEL_MIN_INPUT_SAMPLES for a, b in unguarded):
            assert seg.segments_from_log(log, dur)[0] == unguarded


@pytest.mark.skipif(not os.environ.get("CLIPSARTHI_A6_AUDIO"), reason="set CLIPSARTHI_A6_AUDIO to the folder of the A6 .npy test arrays")
def test_the_11_a6_files_segment_exactly_as_before():
    golden = json.loads((FIXTURES / "a6_segments_golden.json").read_text(encoding="utf-8"))
    folder = Path(os.environ["CLIPSARTHI_A6_AUDIO"])
    checked = 0
    for f in golden["files"]:
        audio = np.load(folder / f"{f['name']}.npy")
        assert hashlib.sha256(audio.tobytes()).hexdigest() == f["audio_sha256"], f"{f['name']}: this is not the A6 audio"
        segments, n_silences = seg.segment_audio(audio)
        assert n_silences == f["silences"], f["name"]
        assert len(segments) == len(f["segments"]), f["name"]
        for (a, b), (ga, gb) in zip(segments, f["segments"]):
            assert abs(a - ga) < 0.002 and abs(b - gb) < 0.002, f["name"]                                          # A7 measured at most 0.2 ms
        checked += 1
    assert checked == 11


def test_the_a6_fixture_has_only_usable_segments_so_the_guard_cannot_touch_them():
    golden = json.loads((FIXTURES / "a6_segments_golden.json").read_text(encoding="utf-8"))

    assert len(golden["files"]) == 11 and sum(len(f["segments"]) for f in golden["files"]) == 29
    assert all((b - a) * SR >= config.MODEL_MIN_INPUT_SAMPLES for f in golden["files"] for a, b in f["segments"])
    assert min(b - a for f in golden["files"] for a, b in f["segments"]) > 1.0                                    # the shortest is 1.3 s
