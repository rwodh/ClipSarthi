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
NO_SPEECH_ID = 50362                                           # the id of Whisper's no-speech token in the multilingual vocabulary


class FakeDetector:
    """A Whisper stand-in: Bangla for loud segments (mel maximum near 1.1), English for quiet ones (near -0.1) and Hindi, with
    a high no-speech probability, for the in-between ones (near 0.7). Records the batch shapes the encoder would see."""

    device = torch.device("cpu")
    dims = types.SimpleNamespace(n_mels=80)
    is_multilingual = True
    num_languages = 99

    def __init__(self):
        self.shapes = []

    def embed_audio(self, mel):
        return mel                                             # stands in for the encoder: detect_language() gets the "features"

    def detect_language(self, features):
        self.shapes.append(tuple(features.shape))
        out = []
        for m in features:
            level = float(m.max())
            out.append({"bn": 0.9, "en": 0.05, "hi": 0.05} if level > 0.9 else {"bn": 0.1, "en": 0.2, "hi": 0.7} if level > 0.5 else {"bn": 0.1, "en": 0.8, "hi": 0.1})
        return None, out

    def logits(self, tokens, features):
        out = torch.zeros(len(tokens), 1, 51865)
        for i, m in enumerate(features):
            if 0.5 < float(m.max()) <= 0.9:
                out[i, 0, NO_SPEECH_ID] = 20.0
        return out


def test_detection_batches_segments_pads_to_30_seconds_and_keeps_the_order():
    rng = np.random.default_rng(0)
    quiet = (rng.standard_normal(16000 * 3) * 0.001).astype("float32")
    loud = (rng.standard_normal(16000 * 3) * 0.3).astype("float32")
    audio = np.concatenate([quiet, loud, quiet, loud, quiet])
    segments = [(0, 3), (3, 6), (6, 9), (9, 12), (12, 15)]
    model = FakeDetector()

    out = lr.detect_segment_probs(model, audio, segments, batch=2)

    assert model.shapes == [(2, 80, 3000), (2, 80, 3000), (1, 80, 3000)]       # each segment padded to Whisper's 30 s window
    assert len(out) == 5 and all(set(p) == {"bn", "en", "top", "top_p", "no_speech"} for p in out)
    assert [p["top"] for p in out] == ["en", "bn", "en", "bn", "en"] and out[1]["top_p"] == pytest.approx(0.9)
    assert [p["bn"] > p["en"] for p in out] == [False, True, False, True, False]


def test_detection_batch_size_comes_from_config(monkeypatch):
    monkeypatch.setattr(config, "ROUTING_DETECT_BATCH", 3)
    model = FakeDetector()
    lr.detect_segment_probs(model, np.zeros(16000 * 8, dtype="float32"), [(i, i + 1) for i in range(7)])
    assert [s[0] for s in model.shapes] == [3, 3, 1]


def test_detection_reports_the_top_language_and_whispers_no_speech_probability():
    rng = np.random.default_rng(0)
    parts = [(rng.standard_normal(16000 * 3) * a).astype("float32") for a in (0.3, 0.03, 0.001)]       # Bangla-like, non-speech-like, English-like
    out = lr.detect_segment_probs(FakeDetector(), np.concatenate(parts), [(0, 3), (3, 6), (6, 9)], batch=8)
    assert [p["top"] for p in out] == ["bn", "hi", "en"]
    assert out[1]["no_speech"] > 0.99 and out[0]["no_speech"] < 0.01 and out[2]["no_speech"] < 0.01


# ------------------------------------------------------------------------------------------------- the guards
def feat(bn=0.0, en=0.0, top=None, no_speech=0.0):
    top = top or ("bn" if bn >= en else "en")
    return {"bn": bn, "en": en, "top": top, "top_p": max(bn, en), "no_speech": no_speech}


def label(p, **kw):
    share, mass = lr.p_bn_from_probs(p)
    return lr.label_segment(share, mass, p_high=0.7, min_mass=0.2, probs=p, **kw)


def test_without_a_guard_nothing_is_other():
    assert label(feat(bn=0.3, en=0.0, top="bn", no_speech=0.99), guard="none") == BN
    assert label(feat(bn=0.9, en=0.0, top="hi", no_speech=0.99), guard="none") == BN


def test_top1_guard_makes_a_segment_other_when_bangla_or_english_is_not_whispers_top_language():
    assert label(feat(bn=0.3, en=0.01, top="as"), guard="top1") == lr.OTHER
    assert label(feat(bn=0.3, en=0.01, top="bn"), guard="top1") == BN
    assert label(feat(bn=0.01, en=0.5, top="en"), guard="top1") == EN
    assert label(feat(bn=0.05, en=0.04, top="ro"), guard="top1") == lr.OTHER           # another language: other, not undecided


def test_floor_guard_needs_the_raw_probability_of_the_chosen_language():
    assert label(feat(bn=0.4, en=0.01), guard="floor", floor=0.5) == lr.OTHER
    assert label(feat(bn=0.6, en=0.01), guard="floor", floor=0.5) == BN
    assert label(feat(bn=0.01, en=0.4, top="en"), guard="floor", floor=0.5) == lr.OTHER
    assert label(feat(bn=0.45, en=0.4), guard="floor", floor=0.5) is None              # undecided stays undecided: the floor only restricts labels


def test_nospeech_guard_uses_whispers_no_speech_probability_even_for_an_undecided_segment():
    assert label(feat(bn=0.9, en=0.01, no_speech=0.7), guard="nospeech", nospeech_max=0.6) == lr.OTHER
    assert label(feat(bn=0.9, en=0.01, no_speech=0.5), guard="nospeech", nospeech_max=0.6) == BN
    assert label(feat(bn=0.5, en=0.5, no_speech=0.9), guard="nospeech", nospeech_max=0.6) == lr.OTHER


def test_the_combined_guard_fires_on_either():
    assert label(feat(bn=0.9, en=0.0, top="hi"), guard="top1+nospeech") == lr.OTHER
    assert label(feat(bn=0.9, en=0.0, no_speech=0.9), guard="top1+nospeech") == lr.OTHER
    assert label(feat(bn=0.9, en=0.0), guard="top1+nospeech") == BN


def test_a_missing_feature_never_triggers_a_guard():
    assert label({"bn": 0.9, "en": 0.01}, guard="top1+nospeech") == BN


def test_other_is_not_filled_from_a_neighbour_and_is_not_a_language():
    segs = [(0, 10), (11, 40), (41, 51)]
    p = [feat(bn=0.95, en=0.01), feat(bn=0.5, en=0.01, top="ro", no_speech=0.9), feat(bn=0.01, en=0.95)]
    plan = lr.plan_runs(segs, p, p_high=0.7, min_run_s=3.0, min_mass=0.2, guard="top1+nospeech")
    assert [(r["lang"], r["start"], r["end"]) for r in plan["runs"]] == [(BN, 0, 10), (lr.OTHER, 11, 40), (EN, 41, 51)]
    assert plan["labels_raw"] == [BN, lr.OTHER, EN]


def test_an_undecided_segment_next_to_other_follows_its_longer_neighbour():
    segs = [(0, 10), (11, 40), (41, 44)]
    p = [feat(bn=0.95, en=0.01), feat(bn=0.01, en=0.01, top="ro"), feat(bn=0.5, en=0.5)]
    plan = lr.plan_runs(segs, p, p_high=0.7, min_run_s=3.0, min_mass=0.2, guard="top1")
    assert plan["labels"][1] == lr.OTHER and plan["labels"][2] == lr.OTHER


def test_when_every_segment_is_other_the_plan_falls_back():
    segs = [(0, 10), (11, 20)]
    plan = lr.plan_runs(segs, [feat(bn=0.9, en=0.0, no_speech=0.99)] * 2, p_high=0.7, min_run_s=3.0, min_mass=0.2, guard="nospeech")
    assert plan["runs"] == [] and plan["fallback"] == "no segment is Bangla or English speech"


def test_other_time_is_a_share_but_does_not_count_toward_the_result_language():
    segs = [(0, 10), (11, 21), (22, 52)]
    runs = [{"start": 0, "end": 10, "lang": BN, "segments": [0]}, {"start": 11, "end": 21, "lang": EN, "segments": [1]},
            {"start": 22, "end": 52, "lang": lr.OTHER, "segments": [2]}]
    shares = lr.language_shares(runs, segs)
    assert shares == {BN: pytest.approx(0.2), EN: pytest.approx(0.2), lr.OTHER: pytest.approx(0.6)}
    assert lr.result_language(shares, min_share=0.10) == "mixed"
    assert lr.result_language({BN: 0.5, lr.OTHER: 0.5}, min_share=0.10) == BN
    assert lr.result_language({lr.OTHER: 1.0}) == "unknown"
