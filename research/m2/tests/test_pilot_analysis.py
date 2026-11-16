"""Tests for the pilot analysis: paired bootstrap, RTF, hour estimates, and the committed pilot outputs."""
import json

import pytest

from research.m2 import pilot, pilot_analysis as pa

REFS = {"a": "আমি ভাত খাই", "b": "সে বাড়ি যায়", "c": "তুমি কোথায় থাকো", "d": "আজ রোদ উঠেছে"}


def _manifest():
    return [{"recording_id": k, "reference": v, "dataset": "d1", "asr_dev": "1", "duration_s": "3600"} for k, v in REFS.items()]


def _res(model, config, hyps, seconds=1.0):
    return [{"model": model, "config": config, "recording_id": k, "dataset": "d1", "hypothesis": h,
             "seconds": seconds, "audio_seconds": 4.0} for k, h in hyps.items()]


def test_paired_bootstrap_sign_and_interval():
    perfect = dict(REFS)
    worse = {k: v.split()[0] for k, v in REFS.items()}                 # words dropped
    results = _res("m", "greedy", worse) + _res("m", "beam5", perfect)
    out = pa.paired_bootstrap(results, _manifest(), "m", "greedy", "beam5", draws=300)
    assert out["clips"] == 4 and out["wer"]["difference"] < 0           # beam5 better -> negative
    lo, hi = out["wer"]["ci95"]
    assert lo <= out["wer"]["difference"] <= hi and hi < 0              # every clip improves, so the interval excludes 0
    same = pa.paired_bootstrap(_res("m", "greedy", perfect) + _res("m", "beam5", perfect), _manifest(), "m", "greedy", "beam5", draws=100)
    assert same["wer"]["difference"] == 0 and same["wer"]["ci95"] == [0, 0]


def test_bootstrap_is_reproducible_and_needs_common_clips():
    results = _res("m", "greedy", {"a": "x", "b": "y"}) + _res("m", "beam5", {"a": REFS["a"], "b": "y"})
    one = pa.paired_bootstrap(results, _manifest(), "m", "greedy", "beam5", draws=200)
    two = pa.paired_bootstrap(results, _manifest(), "m", "greedy", "beam5", draws=200)
    assert one == two
    with pytest.raises(ValueError):
        pa.paired_bootstrap(_res("m", "greedy", {"a": "x"}), _manifest(), "m", "greedy", "beam5")


def test_rtf_hours_and_estimate_arithmetic():
    results = _res("m", "greedy", REFS, seconds=2.0)                    # 8 s decoding for 16 s audio
    rtf = pa.rtf_by_dataset(results)
    assert rtf == {("m", "greedy", "d1"): 0.5}
    manifest = _manifest() + [{"recording_id": "dev", "dataset": "d1", "asr_dev": "1", "duration_s": "7200", "reference": ""},
                              {"recording_id": "t1", "dataset": "d1", "asr_dev": "0", "duration_s": "3600", "reference": ""},
                              {"recording_id": "long", "dataset": "d1", "asr_dev": "0", "duration_s": "7200", "reference": ""}]
    assert pa.audio_hours(manifest, excluded_ids=["long"], asr_dev=0) == {"d1": 1.0}
    assert pa.audio_hours(manifest, asr_dev=1) == {"d1": 4 + 2.0}
    est = pa.estimate_hours(rtf, {"d1": 10.0}, [("m", "greedy")])
    assert est["total_decode_hours"] == pytest.approx(5.0)


def test_committed_pilot_outputs_are_complete_and_the_comparison_is_what_the_code_gives():
    results = pa.load_jsonl(pa.P2 / "pilot_results.jsonl")
    clips = pilot.read_manifest(pa.P2 / "pilot_clips.csv")
    store = pilot.open_results(pa.P2 / "pilot_results.jsonl")
    try:
        assert store.verify(pilot.expected_result_keys(clips))["ok"] and len(results) == 450
    finally:
        store.close()
    manifest = pilot.read_manifest(pa.P1 / "manifest.csv")
    ids = {c["recording_id"] for c in clips}
    assert all(int(r["asr_dev"]) == 1 for r in manifest if r["recording_id"] in ids)       # asr_dev only
    saved = json.loads((pa.P2 / "decoding_comparison.json").read_text(encoding="utf-8"))
    fresh = pa.paired_bootstrap(results, manifest, "openai/whisper-large-v3", "greedy", "beam5")
    assert saved["beam5_minus_greedy"][-1] == fresh
    report = (pa.P2 / "PILOT_REPORT.md").read_text(encoding="utf-8")
    assert 'language="bn"' in report and "sib_fleurs_clean" in report and "<|startoftranscript|><|bn|><|transcribe|>" in report
