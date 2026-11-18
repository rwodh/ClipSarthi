"""A7a calibration core (research/m2/a7_calibrate.py): temperature fit, threshold rule, verdicts, bootstrap, ECE, synthetic documents and the gate.
Pure numeric tests on synthetic data: no app worktree, no fold models, no hypotheses."""
import json
from pathlib import Path

import numpy as np
import pytest

from research.m2 import a7_calibrate as cal, a7_regenerate as rg, p3

SPEC = (Path(__file__).resolve().parents[3] / "research" / "m2" / "A7_CALIBRATION.md").read_text(encoding="utf-8")


def pp(logits, temperature):
    """The app's piece_probabilities in numpy: mean over seeds of softmax(logits / T)."""
    z = logits.astype(np.float64) / temperature
    e = np.exp(z - z.max(-1, keepdims=True))
    return np.mean(e / e.sum(-1, keepdims=True), axis=0)


# ------------------------------------------------------------------------------------------ constants against the spec
def test_constants_are_the_frozen_ones():
    assert cal.TASKS["sentiment"]["target"] == 0.90 and cal.TASKS["topic"]["target"] == 0.70
    assert cal.SELECTION_FOLDS == ("0", "1", "2") and cal.EVAL_FOLDS == ("3", "4")
    assert cal.SEED == 20261118 and cal.N_BOOT == 5000 and cal.MIN_ACCEPTED == 30 and cal.N_BINS == 10
    assert len(cal.T_GRID) == 1001 and cal.T_GRID[0] == pytest.approx(0.1) and cal.T_GRID[-1] == pytest.approx(10.0)
    assert np.allclose(np.diff(np.log(cal.T_GRID)), np.diff(np.log(cal.T_GRID))[0])               # even in log
    assert cal.K_VALUES == (1, 3, 6, 10) and cal.DOCS_PER_FOLD == 200
    assert cal.PRODUCT_COMMIT in SPEC and rg.APP_COMMIT in SPEC


# ------------------------------------------------------------------------------------------------------ temperature
def test_the_fitted_temperature_recovers_a_known_overconfidence():
    rng = np.random.default_rng(1)
    n, c = 30000, 3
    z = rng.normal(0, 1.2, (n, c))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(c, p=row) for row in p])
    over = (3.0 * z)[None].astype(np.float32)                                    # a model that is 3 times too confident

    fit = cal.fit_temperature(over, np.arange(n), np.ones(n, dtype=np.int64), y, n, pp)

    assert fit["temperature"] == pytest.approx(3.0, rel=0.08) and fit["nll"] < fit["nll_at_1"] and not fit["at_grid_edge"]


def test_a_calibrated_model_keeps_temperature_one_and_ties_go_to_the_value_nearest_one():
    n = 400
    logits = np.zeros((1, n, 2), dtype=np.float32)                                # every NLL is equal: log 2, for every T
    fit = cal.fit_temperature(logits, np.arange(n), np.ones(n, dtype=np.int64), np.zeros(n, dtype=np.int64), n, pp)

    assert fit["temperature"] == pytest.approx(1.0, abs=0.01)


def test_pieces_are_weighted_by_length_and_units_without_pieces_have_no_probability():
    logits = np.log(np.array([[[0.2, 0.8], [0.9, 0.1], [0.5, 0.5]]])).astype(np.float32)
    out, has = cal.aggregate_all(logits, np.array([0, 0, 2]), np.array([9, 2, 4]), 3, 1.0, pp)

    assert has.tolist() == [True, False, True]
    np.testing.assert_allclose(out[0], [(9 * 0.2 + 2 * 0.9) / 11, (9 * 0.8 + 2 * 0.1) / 11], atol=1e-6)
    assert np.isnan(out[1]).all()


# --------------------------------------------------------------------------------------------------- the threshold rule
def test_the_threshold_is_the_lowest_value_that_reaches_the_target_with_enough_accepted():
    conf = np.concatenate([np.full(40, 0.95), np.full(40, 0.90), np.full(40, 0.80), np.full(40, 0.60)])
    correct = np.concatenate([np.ones(40), np.r_[np.ones(38), np.zeros(2)], np.r_[np.ones(20), np.zeros(20)], np.zeros(40)]).astype(bool)

    out = cal.select_threshold(conf, correct, 0.90)

    assert out["threshold"] == 0.90 and out["accepted"] == 80 and out["precision"] == pytest.approx(78 / 80)      # 0.80 would give 98/120 = 0.82
    assert cal.select_threshold(conf, correct, 0.98)["threshold"] == 0.95 and cal.select_threshold(conf, correct, 0.999)["threshold"] == 0.95


def test_the_minimum_accepted_count_is_enforced_and_no_threshold_is_a_clean_none():
    conf = np.r_[np.full(20, 0.99), np.full(100, 0.5)]
    correct = np.r_[np.ones(20), np.zeros(100)].astype(bool)

    out = cal.select_threshold(conf, correct, 0.90)

    assert out["threshold"] is None and "no threshold" in out["reason"]
    assert cal.select_threshold(conf[:20], correct[:20], 0.90)["threshold"] is None           # 20 accepted < 30
    assert cal.select_threshold(np.full(30, 0.7), np.ones(30, dtype=bool), 0.90)["threshold"] == 0.7


def test_the_curve_runs_from_high_to_low_threshold_with_growing_coverage():
    rows = cal.curve(np.array([0.9, 0.9, 0.8, 0.6]), np.array([1, 1, 0, 1], dtype=bool), 8)

    assert [r["threshold"] for r in rows] == [0.9, 0.8, 0.6] and [r["accepted"] for r in rows] == [2, 3, 4]
    assert [r["coverage"] for r in rows] == [0.25, 0.375, 0.5] and rows[-1]["precision"] == pytest.approx(0.75)


# --------------------------------------------------------------------------------------------- evaluation and bootstrap
def groups_and_counts(n, n_groups, seed=3):
    gidx = np.arange(n) % n_groups
    return gidx, n_groups, p3.draw_counts(n_groups, 500, seed)


def test_precision_coverage_and_their_intervals_at_a_fixed_threshold():
    rng = np.random.default_rng(2)
    n = 600
    conf = rng.uniform(0.5, 1.0, n)
    correct = rng.uniform(size=n) < conf
    gidx, ng, counts = groups_and_counts(n, 150)

    ev = cal.eval_at_threshold(conf, np.ones(n, bool), correct, gidx, ng, 0.8, counts)

    acc = conf >= 0.8
    assert ev["accepted"] == acc.sum() and ev["precision"] == pytest.approx(correct[acc].mean()) and ev["coverage"] == pytest.approx(acc.mean())
    assert ev["precision_ci"][0] <= ev["precision"] <= ev["precision_ci"][1] and ev["coverage_ci"][0] <= ev["coverage"] <= ev["coverage_ci"][1]
    assert ev["abstained"] == n - acc.sum()


def test_nothing_accepted_has_no_precision_and_no_threshold_accepts_nothing():
    n = 100
    gidx, ng, counts = groups_and_counts(n, 25)
    ev = cal.eval_at_threshold(np.full(n, 0.6), np.ones(n, bool), np.ones(n, bool), gidx, ng, 0.9, counts)
    none = cal.eval_at_threshold(np.full(n, 0.6), np.ones(n, bool), np.ones(n, bool), gidx, ng, None, counts)

    assert ev["accepted"] == 0 and ev["precision"] is None and ev["coverage"] == 0
    assert none["accepted"] == 0 and none["abstained"] == n


def test_a_recording_without_text_is_never_accepted_but_stays_in_the_denominator():
    n = 100
    conf = np.where(np.arange(n) < 10, np.nan, 0.95)
    has = ~np.isnan(conf)
    gidx, ng, counts = groups_and_counts(n, 25)

    ev = cal.eval_at_threshold(conf, has, np.ones(n, bool) & has, gidx, ng, 0.9, counts)

    assert ev["accepted"] == 90 and ev["recordings"] == 100 and ev["coverage"] == pytest.approx(0.9)


@pytest.mark.parametrize("point, lower, expected", [(0.93, 0.91, "target_met"), (0.93, 0.88, "target_not_confirmed"), (0.89, 0.85, "target_not_met")])
def test_the_three_verdicts_follow_the_lower_bound_of_the_interval(point, lower, expected):
    ev = {"precision": point, "precision_ci": [lower, 0.97]}

    assert cal.verdict({"threshold": 0.8}, ev, 0.90)["verdict"] == expected


def test_no_threshold_or_nothing_accepted_is_not_met_and_the_boundary_counts_as_met():
    assert cal.verdict({"threshold": None}, {"precision": None, "precision_ci": [None, None]}, 0.9)["verdict"] == "target_not_met"
    assert cal.verdict({"threshold": 0.8}, {"precision": None, "precision_ci": [None, None]}, 0.9)["verdict"] == "target_not_met"
    assert cal.verdict({"threshold": 0.8}, {"precision": 0.95, "precision_ci": [0.90, 0.99]}, 0.90)["verdict"] == "target_met"


# ------------------------------------------------------------------------------------------------ reliability and ECE
def test_the_bins_cover_one_over_c_to_one_with_the_edges_in_the_right_bins():
    assert cal.bin_edges(2)[0] == 0.5 and cal.bin_edges(2)[-1] == 1.0 and len(cal.bin_edges(2)) == 11
    assert cal.bin_of(np.array([0.5, 0.55, 1.0, 0.999]), 2).tolist() == [0, 0, 9, 9]
    assert cal.bin_of(np.array([1 / 7, 1.0]), 7).tolist() == [0, 9]


def test_a_calibrated_sample_has_a_small_ece_and_an_overconfident_one_a_large_ece():
    rng = np.random.default_rng(4)
    conf = rng.uniform(0.5, 1.0, 20000)
    well = rng.uniform(size=conf.size) < conf
    over = rng.uniform(size=conf.size) < conf - 0.2

    assert cal.reliability(conf, well, 2)["ece"] < 0.02 and cal.reliability(conf, over, 2)["ece"] == pytest.approx(0.2, abs=0.02)
    assert sum(r["n"] for r in cal.reliability(conf, well, 2)["rows"]) == conf.size


def test_ece_draws_centre_on_the_point_estimate_and_nll_draws_on_the_mean():
    rng = np.random.default_rng(5)
    n = 2000
    conf = rng.uniform(0.5, 1.0, n)
    correct = rng.uniform(size=n) < conf - 0.1
    gidx, ng, counts = groups_and_counts(n, 400)

    ece = cal.ece_draws(conf, correct, gidx, ng, 2, counts)
    point = cal.reliability(conf, correct, 2)["ece"]
    p_true = rng.uniform(0.2, 1.0, n)

    assert abs(ece.mean() - point) < 0.01 and ece.min() < point < ece.max()
    nll = cal.nll_draws(p_true, gidx, ng, counts)
    assert abs(nll.mean() - (-np.log(p_true)).mean()) < 0.02


# ------------------------------------------------------------------------------------------------ synthetic documents
def units(n_per_fold=400, n_labels=3, groups=80):
    out = []
    for fold in ("3", "4"):
        for i in range(n_per_fold):
            out.append({"idx": len(out), "fold": fold, "group": f"{fold}g{i % groups}", "label": f"l{i % n_labels}"})
    return out


def test_documents_come_from_one_fold_distinct_groups_and_the_right_label_structure():
    us = units()
    docs = cal.sample_documents(us, np.random.default_rng(cal.SEED))
    by_idx = {u["idx"]: u for u in us}

    counts = {}
    for d in docs:
        counts[(d["fold"], d["k"], d["type"])] = counts.get((d["fold"], d["k"], d["type"]), 0) + 1
        members = [by_idx[i] for i in d["idx"]]
        assert len(members) == d["k"] and {m["fold"] for m in members} == {d["fold"]}
        assert len({m["group"] for m in members}) == d["k"] and len(set(d["idx"])) == d["k"]
        labels = {m["label"] for m in members}
        assert (labels == {d["label"]}) if d["type"] == "same_label" else (len(labels) >= 2)
    assert all(v == cal.DOCS_PER_FOLD for v in counts.values())
    assert {(f, k, t) for f, k, t in counts} == {(f, k, "same_label") for f in "34" for k in cal.K_VALUES} | {(f, k, "mixed_label") for f in "34" for k in cal.K_VALUES if k > 1}


def test_the_document_sampling_is_reproducible():
    a = cal.sample_documents(units(), np.random.default_rng(cal.SEED))
    b = cal.sample_documents(units(), np.random.default_rng(cal.SEED))

    assert [d["idx"] for d in a] == [d["idx"] for d in b]


def test_a_fold_that_cannot_supply_k_distinct_groups_stops():
    few = [{"idx": i, "fold": "3", "group": "g0", "label": "a"} for i in range(50)]

    with pytest.raises(cal.Stop, match="distinct sentence groups"):
        cal.sample_documents(few, np.random.default_rng(1), k_values=(3,), folds=("3",))


# ------------------------------------------------------------------------------------------------------ files and gate
def test_the_bundle_check_catches_a_missing_or_changed_file(tmp_path):
    (tmp_path / "sentiment").mkdir()
    f = tmp_path / "sentiment" / "a.pt"
    f.write_bytes(b"abc")
    import hashlib
    entry = {"file": "sentiment/a.pt", "sha256": hashlib.sha256(b"abc").hexdigest()}

    cal.check_bundle(tmp_path, {"tasks": {"sentiment": {"files": [entry]}}})
    f.write_bytes(b"abd")
    with pytest.raises(cal.Stop, match="differs"):
        cal.check_bundle(tmp_path, {"tasks": {"sentiment": {"files": [entry]}}})
    with pytest.raises(cal.Stop, match="no files"):
        cal.check_bundle(tmp_path, {"tasks": {"topic": {"files": None}}})


def test_calibration_does_not_run_before_the_regeneration_is_verified(monkeypatch, capsys):
    monkeypatch.setattr(rg, "verify", lambda path=rg.OUT, reported=None: {"ok": False, "records": 350, "expected": 5756})

    code = cal.main(["--tasks", "sentiment"])

    assert code == 2 and "not complete and verified" in capsys.readouterr().out


def test_the_product_worktree_must_be_at_the_pinned_commit(monkeypatch):
    monkeypatch.setattr(rg, "app_commit_of", lambda root: ("a" * 40, True))

    with pytest.raises(cal.Stop, match="not at"):
        cal.load_app_classifier(Path("."))


def test_numpy_scalars_survive_the_json_output():
    assert json.dumps({"a": np.float64(1.5), "b": np.int64(2), "c": np.bool_(True)}, default=cal._py) == '{"a": 1.5, "b": 2, "c": true}'
