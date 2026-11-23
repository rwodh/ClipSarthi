"""
Silence-based segmentation for the Bangla pathway.

This is the one fixed external segmentation step of the A6 decision (research/m2,
amendment 1): FFmpeg ``silencedetect`` at -35 dB with a 0.5 s minimum silence, then
segments merged or split so that every segment is between 1 and 15 s long. The
constants live in config.py. Must not import streamlit (tests run it without a session).
"""

import math
import re

import numpy as np

from config import (
    MODEL_MIN_INPUT_SAMPLES,
    SEGMENT_MAX_S,
    SEGMENT_MIN_S,
    SILENCE_MIN_S,
    SILENCE_NOISE_DB,
)
from utils.logger import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 16000
EPS = 1e-6


def silencedetect_log(audio) -> str:
    """FFmpeg's log (stderr) of the silencedetect filter on a 16 kHz mono float32 array.

    The array is sent to FFmpeg as 16-bit PCM over a pipe: the same signal the A6
    measurements analysed, with no temporary file."""
    import ffmpeg

    pcm = (np.clip(np.asarray(audio, dtype="float32"), -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    stream = (
        ffmpeg.input("pipe:", format="s16le", ar=SAMPLE_RATE, ac=1)
        .filter("silencedetect", noise=f"{SILENCE_NOISE_DB}dB", d=SILENCE_MIN_S)
        .output("-", format="null")
    )
    _, err = stream.run(input=pcm, capture_stdout=True, capture_stderr=True)
    return err.decode("utf-8", errors="replace")


def parse_silences(log: str, duration: float) -> list[tuple[float, float]]:
    """Silences as (start, end) in seconds, clamped to [0, duration].
    A silence still open at the end of the audio ends at ``duration``."""
    silences, open_start = [], None
    for line in log.splitlines():
        m = re.search(r"silence_start:\s*(-?[\d.]+(?:e-?\d+)?)", line)
        if m:
            open_start = max(0.0, float(m.group(1)))
            continue
        m = re.search(r"silence_end:\s*(-?[\d.]+(?:e-?\d+)?)", line)
        if m and open_start is not None:
            silences.append((open_start, min(duration, float(m.group(1)))))
            open_start = None
    if open_start is not None:
        silences.append((open_start, duration))
    return [(a, b) for a, b in silences if b - a > EPS]


def speech_intervals(silences: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    """What lies between the silences, within [0, duration]. No silence: one interval. All silence: none."""
    out, cursor = [], 0.0
    for a, b in sorted(silences):
        if a - cursor > EPS:
            out.append((cursor, a))
        cursor = max(cursor, b)
    if duration - cursor > EPS:
        out.append((cursor, duration))
    return out


def fit_segments(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Bring every interval within [SEGMENT_MIN_S, SEGMENT_MAX_S].

    Merge: while an interval shorter than the minimum exists and there is more than
    one interval, take the shortest (the earliest on a tie) and join it to its
    neighbour across the smaller gap (the previous one on a tie); the joined interval
    runs from the earlier start to the later end.
    Split: an interval longer than the maximum is cut into ceil(length / maximum) equal parts."""
    segs = [tuple(x) for x in intervals]
    while len(segs) > 1:
        short = [(b - a, i) for i, (a, b) in enumerate(segs) if b - a < SEGMENT_MIN_S - EPS]
        if not short:
            break
        _, i = min(short)
        gap_prev = segs[i][0] - segs[i - 1][1] if i > 0 else math.inf
        gap_next = segs[i + 1][0] - segs[i][1] if i < len(segs) - 1 else math.inf
        j = i - 1 if gap_prev <= gap_next else i + 1
        lo, hi = min(i, j), max(i, j)
        segs[lo:hi + 1] = [(segs[lo][0], segs[hi][1])]
    out = []
    for a, b in segs:
        n = max(1, math.ceil((b - a) / SEGMENT_MAX_S - EPS))
        step = (b - a) / n
        out += [(a + k * step, a + (k + 1) * step if k < n - 1 else b) for k in range(n)]
    return out


def drop_unusable(segments: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Minimum segment length guard: drop segments with fewer samples than the speech model can take (MODEL_MIN_INPUT_SAMPLES).
    The sample count is the one the decoder will slice, so a kept segment can always be decoded. Very quiet audio can leave only such
    a sliver (A7: one 4-sample segment crashed XLS-R); no speech fits into 25 ms, so nothing is lost. Segments of normal speech are untouched."""
    keep = [(a, b) for a, b in segments if int(round(b * SAMPLE_RATE)) - int(round(a * SAMPLE_RATE)) >= MODEL_MIN_INPUT_SAMPLES]
    if len(keep) != len(segments):
        logger.info("Dropped %d segment(s) shorter than the speech model's minimum input (%d samples)", len(segments) - len(keep), MODEL_MIN_INPUT_SAMPLES)
    return keep


def segments_from_log(log: str, duration: float) -> tuple[list[tuple[float, float]], int]:
    """(final segments, number of silences found)."""
    silences = parse_silences(log, duration)
    return drop_unusable(fit_segments(speech_intervals(silences, duration))), len(silences)


def segments_ok(segments: list[tuple[float, float]], duration: float) -> bool:
    """Every segment between the minimum and maximum length (within 1 microsecond), disjoint,
    in order and inside the audio. Audio shorter than the minimum is exempt from the lower bound."""
    lower = min(SEGMENT_MIN_S, duration)
    return (
        bool(segments)
        and all(lower - EPS <= b - a <= SEGMENT_MAX_S + EPS for a, b in segments)
        and all(0 <= a and b <= duration + EPS for a, b in segments)
        and all(x[1] <= y[0] + EPS for x, y in zip(segments, segments[1:]))
    )


def segment_audio(audio) -> tuple[list[tuple[float, float]], int]:
    """Segments (start, end in seconds) of a 16 kHz mono float32 array, and the number of silences found."""
    duration = len(audio) / SAMPLE_RATE
    if duration <= 0:
        return [], 0
    return segments_from_log(silencedetect_log(audio), duration)
