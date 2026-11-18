"""
Silence-based segmentation for the Bangla pathway (transcription.segmenter): the A6 amendment
parameters, the merge and split rules, and FFmpeg silencedetect on a synthetic file.
No model and no audio from any dataset.
"""

import random
import shutil

import numpy as np
import pytest

import config
from transcription import segmenter as seg

LOG = """size=N/A time=00:00:00.00 bitrate=N/A speed=N/A
[silencedetect @ 000001] silence_start: 3.2
[silencedetect @ 000001] silence_end: 4.1 | silence_duration: 0.9
[silencedetect @ 000001] silence_start: 8.5
"""


def test_parameters_are_the_a6_amendment_parameters():
    assert config.SILENCE_NOISE_DB == -35
    assert config.SILENCE_MIN_S == 0.5
    assert (config.SEGMENT_MIN_S, config.SEGMENT_MAX_S) == (1.0, 15.0)


def test_log_is_parsed_and_an_open_silence_ends_at_the_audio_length():
    assert seg.parse_silences(LOG, 10.0) == [(3.2, 4.1), (8.5, 10.0)]
    assert seg.parse_silences("nothing here", 5.0) == []
    assert seg.parse_silences("silence_start: -0.0012\nsilence_end: 0.7", 5.0) == [(0.0, 0.7)]


def test_speech_is_what_lies_between_the_silences():
    assert seg.speech_intervals([(3.2, 4.1), (8.5, 10.0)], 10.0) == [(0.0, 3.2), (4.1, 8.5)]
    assert seg.speech_intervals([], 7.0) == [(0.0, 7.0)]            # no silence: one interval
    assert seg.speech_intervals([(0.0, 7.0)], 7.0) == []            # all silence: none
    assert seg.speech_intervals([(0.0, 1.0), (6.0, 7.0)], 7.0) == [(1.0, 6.0)]


def test_a_short_interval_is_joined_to_the_neighbour_across_the_smaller_gap():
    assert seg.fit_segments([(0, 0.4), (0.9, 5)]) == [(0, 5)]
    assert seg.fit_segments([(0, 3), (3.5, 3.8), (5, 9)]) == [(0, 3.8), (5, 9)]        # gaps 0.5 and 1.2: previous
    assert seg.fit_segments([(0, 3), (4.2, 4.5), (4.7, 9)]) == [(0, 3), (4.2, 9)]      # gaps 1.2 and 0.2: next
    assert seg.fit_segments([(0, 3), (3.5, 3.8), (4.3, 9)]) == [(0, 3.8), (4.3, 9)]    # a tie goes to the previous one


def test_merging_repeats_until_every_segment_is_long_enough():
    out = seg.fit_segments([(0, 0.2), (0.7, 0.9), (1.4, 1.5), (2.0, 8.0)])
    assert out[0][0] == 0 and out[-1][1] == 8.0 and all(b - a >= 1.0 - 1e-9 for a, b in out)


def test_a_long_interval_is_cut_into_equal_parts_of_at_most_15_s():
    assert seg.fit_segments([(0, 15.0)]) == [(0, 15.0)]
    two = seg.fit_segments([(0, 15.2)])
    assert len(two) == 2 and two[0][1] == pytest.approx(7.6) and two[1] == (pytest.approx(7.6), 15.2)
    three = seg.fit_segments([(2, 33)])
    assert len(three) == 3 and all(b - a == pytest.approx(31 / 3) for a, b in three)
    assert three[0][0] == 2 and three[-1][1] == 33
    assert seg.fit_segments([(0, 14), (14.5, 14.8)]) == [(0, 14.8)]                      # merged to 14.8 s: one segment
    assert len(seg.fit_segments([(0, 14), (14.5, 14.8), (15.3, 15.4)])) == 2             # merged to 15.4 s: then cut in two


def test_every_segment_is_between_1_and_15_s_for_random_inputs():
    rng = random.Random(7)
    for _ in range(300):
        dur, t, silences = rng.uniform(2.0, 60.0), 0.0, []
        while t < dur:
            t += rng.uniform(0.05, 6.0)
            gap = rng.uniform(0.5, 2.0)
            silences.append((t, min(dur, t + gap)))
            t += gap
        log = "".join(f"silence_start: {a}\nsilence_end: {b}\n" for a, b in silences)
        segs, _ = seg.segments_from_log(log, dur)
        if segs:
            assert seg.segments_ok(segs, dur), (dur, silences, segs)


def test_segments_ok_rejects_bad_segment_sets():
    assert not seg.segments_ok([], 5.0)
    assert not seg.segments_ok([(0, 16.0)], 16.0)               # too long
    assert not seg.segments_ok([(0, 0.5), (1, 4)], 4.0)         # too short
    assert not seg.segments_ok([(0, 5), (4, 9)], 9.0)           # overlap
    assert seg.segments_ok([(0, 0.6)], 0.6)                     # audio shorter than the minimum is exempt


def test_empty_audio_has_no_segments():
    assert seg.segment_audio(np.zeros(0, dtype="float32")) == ([], 0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_ffmpeg_silencedetect_finds_the_silence_in_a_synthetic_array():
    sr = seg.SAMPLE_RATE
    t = np.arange(int(3 * sr)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    audio = np.concatenate([tone, np.zeros(int(1.5 * sr), dtype="float32"), tone])      # 3 s tone, 1.5 s silence, 3 s tone

    segments, n_silences = seg.segment_audio(audio)

    assert n_silences == 1 and len(segments) == 2
    assert segments[0][1] == pytest.approx(3.0, abs=0.1)
    assert segments[1][0] == pytest.approx(4.5, abs=0.1)
    assert seg.segments_ok(segments, len(audio) / sr)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_a_file_with_no_silence_is_one_interval_cut_to_at_most_15_s():
    sr = seg.SAMPLE_RATE
    t = np.arange(int(20 * sr)) / sr
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")

    segments, n_silences = seg.segment_audio(audio)

    assert n_silences == 0 and len(segments) == 2
    assert segments[0] == (0.0, pytest.approx(10.0)) and seg.segments_ok(segments, 20.0)
