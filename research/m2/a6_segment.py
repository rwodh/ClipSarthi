"""A6 amendment 1 (A6_DECISION.md section 8): the one fixed external segmentation step, FFmpeg ``silencedetect``.

Parameters are fixed in the amendment and are constants here: noise threshold -35 dB, minimum silence 0.5 s, segments
between 1.0 and 15.0 s (short ones merged into a neighbour, long ones cut into equal parts). Pure functions except
``silencedetect_log``, which runs FFmpeg. The same step is used for both candidates.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

NOISE_DB = -35
MIN_SILENCE_S = 0.5
MIN_SEGMENT_S = 1.0
MAX_SEGMENT_S = 15.0
SR = 16000
EPS = 1e-6


def ffmpeg_command(wav: str | Path) -> list[str]:
    return ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(wav), "-af", f"silencedetect=noise={NOISE_DB}dB:d={MIN_SILENCE_S}", "-f", "null", "-"]


def silencedetect_log(wav: str | Path) -> str:
    """FFmpeg's log (stderr) of the silencedetect filter on a WAV file."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not on PATH")
    proc = subprocess.run(ffmpeg_command(wav), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-300:]}")
    return proc.stderr


def parse_silences(log: str, duration: float) -> list[tuple[float, float]]:
    """Silences as (start, end) in seconds, clamped to [0, duration]. A silence still open at the end ends at ``duration``."""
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
    """Section 8.1, steps 3 and 4. Merge: while an interval shorter than 1.0 s exists and there is more than one interval, take the
    shortest (the earliest on a tie) and join it to its neighbour across the smaller gap (the previous one on a tie); the joined
    interval runs from the earlier start to the later end. Split: an interval longer than 15.0 s is cut into ceil(length / 15) equal parts."""
    segs = [tuple(x) for x in intervals]
    while len(segs) > 1:
        short = [(b - a, i) for i, (a, b) in enumerate(segs) if b - a < MIN_SEGMENT_S - EPS]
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
        n = max(1, math.ceil((b - a) / MAX_SEGMENT_S - EPS))
        step = (b - a) / n
        out += [(a + k * step, a + (k + 1) * step if k < n - 1 else b) for k in range(n)]
    return out


def segments_from_log(log: str, duration: float) -> tuple[list[tuple[float, float]], int]:
    """(final segments, number of silences found)."""
    silences = parse_silences(log, duration)
    return fit_segments(speech_intervals(silences, duration)), len(silences)


def segments_ok(segments: list[tuple[float, float]], duration: float) -> bool:
    """Every segment between 1.0 and 15.0 s (within 1 microsecond), disjoint, in order, inside the audio. A file shorter than 1 s is exempt from the lower bound."""
    lower = min(MIN_SEGMENT_S, duration)
    return bool(segments) and all(lower - EPS <= b - a <= MAX_SEGMENT_S + EPS for a, b in segments) and all(
        0 <= a and b <= duration + EPS for a, b in segments) and all(x[1] <= y[0] + EPS for x, y in zip(segments, segments[1:]))
