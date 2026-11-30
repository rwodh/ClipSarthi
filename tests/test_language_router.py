"""
Per-segment language routing (transcription.language_router), B1. Pure functions on plain lists, plus the
Whisper detection helper with a fake model: labels at the threshold edges, filling of uncertain segments,
runs, the short-run merge rule, the fallback cases, shares and the "mixed" decision, batching of detection.
"""

import types

import numpy as np
import pytest
import torch

import config
import transcription.language_router as lr

BN, EN = lr.BN, lr.EN


def probs(p_bn, mass=1.0):
    return {"bn": p_bn * mass, "en": (1 - p_bn) * mass}


# ------------------------------------------------------------------------------------------------ the labels
def test_renormalisation_ignores_other_languages():
    p, mass = lr.p_bn_from_probs({"bn": 0.3, "en": 0.1, "hi": 0.5})
    assert p == pytest.approx(0.75) and mass == pytest.approx(0.4)


def test_no_probability_mass_is_a_half_with_no_mass():
    assert lr.p_bn_from_probs({}) == (0.5, 0.0)


@pytest.mark.parametrize("p_bn, expected", [
    (1.0, BN), (0.70, BN), (0.6999, None), (0.5, None), (0.3001, None), (0.30, EN), (0.0, EN),
])
def test_labels_at_the_threshold_edges(p_bn, expected):
    assert lr.label_segment(p_bn, 1.0, p_high=0.70, min_mass=0.2) == expected


def test_low_mass_is_uncertain_even_when_the_share_is_extreme():
    assert lr.label_segment(0.99, 0.19, p_high=0.7, min_mass=0.2) is None
    assert lr.label_segment(0.99, 0.20, p_high=0.7, min_mass=0.2) == BN


def test_defaults_come_from_config(monkeypatch):
    monkeypatch.setattr(config, "ROUTING_P_HIGH", 0.9)
    assert lr.label_segment(0.8, 1.0) is None
    monkeypatch.setattr(config, "ROUTING_P_HIGH", 0.7)
    assert lr.label_segment(0.8, 1.0) == BN


# ------------------------------------------------------------------------------------------ uncertain filling
SEGS = [(0, 5), (6, 8), (9, 20), (21, 25)]


def test_uncertain_takes_the_longer_confident_neighbour():
    # segment 1 (2 s) sits between segment 0 (5 s, bn) and segment 2 (11 s, en)
    assert lr.fill_uncertain(SEGS, [BN, None, EN, EN]) == [BN, EN, EN, EN]


def test_uncertain_tie_goes_to_the_previous_neighbour():
    segs = [(0, 4), (5, 7), (8, 12)]
    assert lr.fill_uncertain(segs, [BN, None, EN]) == [BN, BN, EN]


def test_uncertain_at_an_edge_takes_the_only_neighbour():
    assert lr.fill_uncertain(SEGS, [None, BN, BN, EN]) == [BN, BN, BN, EN]
    assert lr.fill_uncertain(SEGS, [BN, BN, EN, None]) == [BN, BN, EN, EN]


def test_a_chain_of_uncertain_segments_uses_the_nearest_confident_ones():
    segs = [(0, 10), (11, 12), (13, 14), (15, 20)]
    assert lr.fill_uncertain(segs, [BN, None, None, EN]) == [BN, BN, BN, EN]


def test_filling_does_not_depend_on_the_order():
    segs = [(0, 3), (4, 5), (6, 7), (8, 9), (10, 14)]
    labels = [BN, None, None, None, EN]
    assert lr.fill_uncertain(segs, labels) == lr.fill_uncertain(segs, list(labels))
    assert lr.fill_uncertain(segs, labels) == [BN, EN, EN, EN, EN]       # the English neighbour (4 s) is longer than the Bangla one (3 s)


def test_nothing_confident_stays_uncertain():
    assert lr.fill_uncertain(SEGS, [None] * 4) == [None] * 4


# ----------------------------------------------------------------------------------------------------- runs
def test_adjacent_same_language_segments_form_one_run():
    runs = lr.runs_from_labels(SEGS, [BN, BN, EN, EN])
    assert [(r["start"], r["end"], r["lang"], r["segments"]) for r in runs] == [(0, 8, BN, [0, 1]), (9, 25, EN, [2, 3])]


def test_runs_shorter_than_the_minimum_join_across_the_smaller_gap():
    # bn 0-10, en 10.5-12 (short), bn 14-30: the gap to the first bn run is 0.5 s, to the second 2 s
    runs = [{"start": 0, "end": 10, "lang": BN, "segments": [0]},
            {"start": 10.5, "end": 12, "lang": EN, "segments": [1]},
            {"start": 14, "end": 30, "lang": BN, "segments": [2]}]
    out = lr.merge_short_runs(runs, 3.0)
    assert out == [{"start": 0, "end": 30, "lang": BN, "segments": [0, 1, 2]}]


def test_the_shortest_run_goes_first_and_the_earliest_on_a_tie():
    runs = [{"start": 0, "end": 2, "lang": BN, "segments": [0]},          # 2 s
            {"start": 2.5, "end": 4.5, "lang": EN, "segments": [1]},      # 2 s
            {"start": 5, "end": 20, "lang": BN, "segments": [2]}]
    out = lr.merge_short_runs(runs, 3.0)
    # the first run (earliest of the two shortest) has no previous neighbour: it joins the English run and takes its language,
    # then that 4.5 s run stays, and the English run is longer than 3 s
    assert [(r["start"], r["end"], r["lang"]) for r in out] == [(0, 4.5, EN), (5, 20, BN)]


def test_a_long_enough_run_is_kept():
    runs = [{"start": 0, "end": 3.0, "lang": BN, "segments": [0]}, {"start": 3.5, "end": 9, "lang": EN, "segments": [1]}]
    assert lr.merge_short_runs(runs, 3.0) == runs


def test_one_run_is_never_merged_away():
    runs = [{"start": 0, "end": 1.0, "lang": BN, "segments": [0]}]
    assert lr.merge_short_runs(runs, 3.0) == runs


def test_the_merge_does_not_change_its_input():
    runs = [{"start": 0, "end": 1, "lang": BN, "segments": [0]}, {"start": 2, "end": 9, "lang": EN, "segments": [1]}]
    before = [dict(r, segments=list(r["segments"])) for r in runs]
    lr.merge_short_runs(runs, 3.0)
    assert runs == before


def test_runs_cover_every_segment_once_and_in_order():
    segs = [(i * 3.0, i * 3.0 + 2.0) for i in range(12)]
    labels = [BN, EN, BN, BN, EN, EN, EN, BN, EN, BN, BN, BN]
    runs = lr.merge_short_runs(lr.runs_from_labels(segs, labels), 5.0)
    assert [i for r in runs for i in r["segments"]] == list(range(12))
    assert all(a["end"] <= b["start"] for a, b in zip(runs, runs[1:]))
    assert all(a["lang"] != b["lang"] for a, b in zip(runs, runs[1:]))


# ------------------------------------------------------------------------------------------------ the plan
def test_plan_routes_a_switch_and_smooths_a_stray_segment():
    segs = [(0, 10), (11, 21), (22, 24), (25, 35), (36, 46)]
    p = [probs(0.95), probs(0.9), probs(0.1), probs(0.92), probs(0.05)]        # one stray English segment inside Bangla
    plan = lr.plan_runs(segs, p, p_high=0.7, min_run_s=3.0, min_mass=0.2)
    assert plan["fallback"] is None
    assert [(r["start"], r["end"], r["lang"]) for r in plan["runs"]] == [(0, 35, BN), (36, 46, EN)]
    assert plan["labels_raw"] == [BN, BN, EN, BN, EN]


def test_plan_fills_an_uncertain_segment_from_its_neighbours():
    segs = [(0, 10), (11, 21), (22, 32)]
    plan = lr.plan_runs(segs, [probs(0.95), probs(0.5), probs(0.05)], p_high=0.7, min_run_s=3.0, min_mass=0.2)
    assert plan["labels_raw"] == [BN, None, EN]
    assert plan["labels"] == [BN, BN, EN]            # tie in length: the previous neighbour


def test_plan_falls_back_when_everything_is_uncertain():
    segs = [(0, 10), (11, 21)]
    plan = lr.plan_runs(segs, [probs(0.5), probs(0.99, mass=0.05)], p_high=0.7, min_run_s=3.0, min_mass=0.2)
    assert plan["runs"] == [] and "uncertain" in plan["fallback"]


def test_plan_falls_back_without_segments():
    plan = lr.plan_runs([], [])
    assert plan["runs"] == [] and plan["fallback"] == "no speech segments"


def test_plan_records_the_mean_bangla_share_of_each_run():
    segs = [(0, 10), (11, 21)]
    plan = lr.plan_runs(segs, [probs(0.9), probs(0.8)], p_high=0.7, min_run_s=3.0, min_mass=0.2)
    assert plan["runs"][0]["p_bn_mean"] == pytest.approx(0.85)


# -------------------------------------------------------------------------------------- shares and language
def test_shares_count_speech_time_not_the_gaps():
    segs = [(0, 10), (50, 60), (61, 91)]
    runs = [{"start": 0, "end": 60, "lang": BN, "segments": [0, 1]}, {"start": 61, "end": 91, "lang": EN, "segments": [2]}]
    shares = lr.language_shares(runs, segs)
    assert shares[BN] == pytest.approx(0.4) and shares[EN] == pytest.approx(0.6)


def test_no_runs_no_shares():
    assert lr.language_shares([], []) == {}


@pytest.mark.parametrize("shares, expected", [
    ({BN: 0.6, EN: 0.4}, "mixed"),
    ({BN: 0.9, EN: 0.1}, "mixed"),             # exactly the minimum share counts
    ({BN: 0.91, EN: 0.09}, BN),
    ({EN: 0.95, BN: 0.05}, EN),
    ({BN: 1.0}, BN),
    ({EN: 1.0}, EN),
    ({}, "unknown"),
])
def test_result_language(shares, expected):
    assert lr.result_language(shares, min_share=0.10) == expected


# ------------------------------------------------------------------------------------- Whisper detection
class FakeDetector:
    """A Whisper stand-in: records the batch shapes and answers Bangla for loud segments and English for quiet ones."""

    device = torch.device("cpu")
    dims = types.SimpleNamespace(n_mels=80)

    def __init__(self):
        self.shapes = []

    def detect_language(self, mel):
        self.shapes.append(tuple(mel.shape))
        # the loud test segments have a mel maximum near 1.1, the quiet ones near -0.1
        return None, [({"bn": 0.9, "en": 0.05, "hi": 0.05} if float(m.max()) > 0.5 else {"bn": 0.1, "en": 0.8, "hi": 0.1}) for m in mel]


def test_detection_batches_segments_pads_to_30_seconds_and_keeps_the_order():
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(16000 * 3) * 0.001).astype("float32")
    loud = (rng.standard_normal(16000 * 3) * 0.3).astype("float32")
    audio = np.concatenate([quiet, loud, quiet, loud, quiet])
    segments = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15)]
    model = FakeDetector()

    out = lr.detect_segment_probs(model, audio, segments, batch=2)

    assert model.shapes == [(2, 80, 3000), (2, 80, 3000), (1, 80, 3000)]       # each segment padded to Whisper's 30 s window
    assert len(out) == 5 and all(set(p) == {"bn", "en"} for p in out)
    assert [p["bn"] > p["en"] for p in out] == [False, True, False, True, False]


def test_detection_batch_size_comes_from_config(monkeypatch):
    monkeypatch.setattr(config, "ROUTING_DETECT_BATCH", 3)
    model = FakeDetector()
    lr.detect_segment_probs(model, np.zeros(16000 * 8, dtype="float32"), [(i, i + 1) for i in range(7)])
    assert [s[0] for s in model.shapes] == [3, 3, 1]
