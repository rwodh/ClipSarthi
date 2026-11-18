"""A6: which ASR model goes into the app. Selection, checks and measurement exactly as in A6_DECISION.md.

Part 1 (this part, no ASR): the fixed test set. Part 2 (measurement) is added after A6_DECISION.md is committed.

    python -m research.m2.a6 select
"""
from __future__ import annotations

import hashlib
import json
import sys

from research.m2 import p3

SALT = "clipsarthi-m2-a6-v1"
N_PER_DATASET = 5
LONG_SECONDS = 120.0                    # the long file is the consecutive prefix whose total length is closest to this


def rank_key(recording_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{recording_id}".encode("utf-8")).hexdigest()


def pick_short(reported: list[dict], dataset: str, n: int = N_PER_DATASET) -> list[dict]:
    """The n reported test recordings of a dataset with the smallest SHA-256 of "salt|recording_id"."""
    rows = [r for r in reported if r["dataset"] == dataset]
    return sorted(rows, key=lambda r: rank_key(r["recording_id"]))[:n]


def pick_long(reported: list[dict], seconds: float = LONG_SECONDS) -> list[dict]:
    """Consecutive SIB-Fleurs recordings of the FLEURS test split in manifest order, from the first: the prefix whose total
    length is closest to ``seconds`` (a tie goes to the shorter prefix). asr_dev and the eight recordings over 30 s are
    not in ``reported``."""
    rows = [r for r in reported if r["dataset"] == p3.SIB and r["fleurs_split"] == "test"]
    best, total = None, 0.0
    for k, r in enumerate(rows, start=1):
        total += float(r["duration_s"])
        if best is None or abs(total - seconds) < abs(best[1] - seconds):
            best = (k, total)
        elif total > seconds:
            break
    if best is None:
        raise ValueError("no reported SIB-Fleurs test recordings")
    return rows[:best[0]]


def pick_warmup(manifest: list[dict]) -> dict:
    """One untimed warm-up recording: the BanglaMUSE ``asr_dev`` recording with the smallest SHA-256 of "salt|recording_id"."""
    rows = [r for r in manifest if r["dataset"] == p3.BM and int(r["asr_dev"]) == 1]
    return min(rows, key=lambda r: rank_key(r["recording_id"]))


def selection(inputs: dict | None = None) -> dict:
    inputs = inputs or p3.load_inputs()
    reported = inputs["reported"]
    short = pick_short(reported, p3.BM) + pick_short(reported, p3.SIB)
    long = pick_long(reported)
    ids = {r["recording_id"] for r in short}
    return {"short": [{"recording_id": r["recording_id"], "dataset": r["dataset"], "duration_s": float(r["duration_s"]),
                       "fleurs_split": r["fleurs_split"]} for r in short],
            "long": [{"recording_id": r["recording_id"], "duration_s": float(r["duration_s"])} for r in long],
            "long_total_s": round(sum(float(r["duration_s"]) for r in long), 3),
            "long_overlaps_short": sorted(ids & {r["recording_id"] for r in long}),
            "warmup": {"recording_id": (w := pick_warmup(inputs["manifest"]))["recording_id"], "duration_s": float(w["duration_s"])},
            "short_total_s": round(sum(float(r["duration_s"]) for r in short), 3)}


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        print(json.dumps(selection(), indent=1, ensure_ascii=False))
