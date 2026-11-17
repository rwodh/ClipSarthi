"""Shared fixtures for the P3 tests: the real manifest and folds with synthetic hypotheses, computed once per session."""
import pytest

from research.m2 import p3


@pytest.fixture(scope="session")
def pipeline():
    """char and word on the real frozen folds, four fake systems, 200 bootstrap draws. No CNN."""
    inputs = p3.load_inputs()
    ref = {r["recording_id"]: r["reference"] for r in inputs["manifest"]}
    spec = {s["key"]: s for s in p3.SYSTEMS}
    systems = [spec["whisper-large-v3-turbo"], spec["xls-r-300m-bengali"], spec["BanglaASR"], spec["whisper-base"]]
    hyps = {
        "whisper-large-v3-turbo": {r["recording_id"]: ref[r["recording_id"]] for r in inputs["reported"]},      # perfect
        "xls-r-300m-bengali": {r["recording_id"]: " ".join(ref[r["recording_id"]].split()[: max(1, len(ref[r["recording_id"]].split()) // 2)])
                               for r in inputs["reported"]},                                                       # half the words
        "BanglaASR": {r["recording_id"]: ref[r["recording_id"]] for r in inputs["reported"]},
        "whisper-base": {r["recording_id"]: "" if i % 3 == 0 else "hello" for i, r in enumerate(inputs["reported"])},    # empty and Latin
    }
    res = p3.compute(inputs, systems, hyps, n_boot=200, seed=p3.SEED)
    res.update({"hashes": {}, "files": {}, "decision": {}})
    res["timing"].update({"load_and_check_s": 0.0})
    return res
