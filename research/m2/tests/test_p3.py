"""Tests for P3 (P3_SPEC.md frozen at 3a7394c). CPU only, no ASR model: the real manifest and folds with synthetic hypotheses."""
import copy
import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from research.m2 import fullrun as fr, gold_gate as gg, m2_common as mc, p3, p3_output as po

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "research" / "m2" / "P3_SPEC.md"


# ------------------------------------------------------------------------- bootstrap
def test_draws_are_the_gold_gate_draws_and_do_not_depend_on_the_systems():
    rng = np.random.default_rng(3)
    confs = rng.integers(0, 4, size=(60, 4, 4))
    a = gg.cluster_bootstrap({"x": confs, "y": confs[:, ::-1, :]}, 2500, p3.SEED)
    counts = p3.draw_counts(60, 2500, p3.SEED)
    acc, macro = gg.metrics_from_confusion((counts @ confs.reshape(60, -1).astype(float)).reshape(2500, 4, 4))
    assert np.array_equal(a["x"][1], macro) and np.array_equal(a["x"][0], acc)
    assert np.array_equal(p3.draw_counts(60, 2500, p3.SEED), counts)               # same seed, same draws
    assert not np.array_equal(p3.draw_counts(60, 2500, p3.SEED + 1), counts)
    assert p3.SEED == 20261118 and p3.N_BOOT == 5000                                # spec 4


def _conds(n_groups=40, n_classes=7, seed=1, systems=("a", "b", "c")):
    rng = np.random.default_rng(seed)
    out = {"gold|char": rng.integers(0, 3, (n_groups, n_classes, n_classes)) + 5 * np.eye(n_classes, dtype=int),
           "gold|word": rng.integers(0, 3, (n_groups, n_classes, n_classes)) + 4 * np.eye(n_classes, dtype=int)}
    for s in systems:
        for k in p3.KINDS:
            out[f"{s}|{k}"] = rng.integers(0, 4, (n_groups, n_classes, n_classes)) + np.eye(n_classes, dtype=int)
    return out


def test_adding_systems_does_not_change_the_earlier_numbers():
    labels = [f"c{i}" for i in range(6)] + [p3.ENTERTAINMENT]
    full = p3.score_conditions(_conds(), labels, 600, p3.SEED, with_entertainment=True)
    small = p3.score_conditions({k: v for k, v in _conds().items() if k.split("|")[0] in ("gold", "a", "b")}, labels, 600, p3.SEED,
                                with_entertainment=True)
    for name, e in small.items():
        for key in ("macro7", "acc", "macro6"):
            assert e[key] == full[name][key]
        for key in ("d_macro7", "d_acc", "d_macro6"):
            assert np.array_equal(e[key], full[name][key])
    for kind in p3.KINDS:
        assert p3.drop_stats(small, "a", kind) == p3.drop_stats(full, "a", kind)
        assert p3.cvw_stats(small, "b") == p3.cvw_stats(full, "b")


def test_drop_is_gold_minus_asr_with_paired_draws_and_zero_for_the_same_confusions():
    conds = _conds(systems=("a",))
    conds["same|char"], conds["same|word"] = conds["gold|char"], conds["gold|word"]
    labels = [f"c{i}" for i in range(7)]
    s = p3.score_conditions(conds, labels, 400, p3.SEED)
    d = p3.drop_stats(s, "same", "char")
    assert d["drop"] == 0 and d["drop_ci"] == [0.0, 0.0]
    a = p3.drop_stats(s, "a", "char")
    assert a["drop"] == pytest.approx(s["gold|char"]["macro7"] - s["a|char"]["macro7"])
    assert a["drop_ci"][0] <= a["drop"] <= a["drop_ci"][1]
    c = p3.cvw_stats(s, "a")
    assert c["diff"] == pytest.approx(p3.drop_stats(s, "a", "word")["drop"] - a["drop"])


# ----------------------------------------------------------------------- entertainment
def test_macro_excluding_matches_scikit_learn_on_the_other_six_classes():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(5)
    y = rng.integers(0, 7, 400)
    p = np.where(rng.random(400) < 0.5, y, rng.integers(0, 7, 400))
    conf = np.zeros((7, 7))
    for t, q in zip(y, p):
        conf[t, q] += 1
    others = [i for i in range(7) if i != 3]
    assert p3.macro_excluding(conf, 3) == pytest.approx(f1_score(y, p, labels=others, average="macro"))
    assert gg.metrics_from_confusion(conf)[1] == pytest.approx(f1_score(y, p, average="macro"))


def test_entertainment_recordings_stay_in_and_count_as_errors_of_the_other_classes():
    # class 0 = entertainment. one recording of class 1 predicted as entertainment, one of entertainment predicted as class 1
    conf = np.array([[3, 1, 0], [1, 4, 0], [0, 0, 5]], dtype=float)
    f1_1 = 2 * 4 / (5 + 5)                       # tp 4, 5 true, 5 predicted: the entertainment errors count against class 1
    f1_2 = 1.0
    assert p3.macro_excluding(conf, 0) == pytest.approx((f1_1 + f1_2) / 2)
    conf2 = conf.copy()
    conf2[1, 0] = 0
    conf2[1, 1] += 1                             # removing the error raises class 1: it is not ignored
    assert p3.macro_excluding(conf2, 0) > p3.macro_excluding(conf, 0)
    absent = np.diag([4.0, 0.0, 6.0])            # a class with no true and no predicted item is left out of the mean
    assert p3.macro_excluding(absent, 0) == pytest.approx(1.0)


# ---------------------------------------------------------------- rho and the floor row
def _t7(n_fit=4, floor_wer=2.2):
    rows = []
    for sc in po.PRIMARY_SCOPES:
        for i in range(n_fit):
            rows.append({"system": f"s{i}", "scope": sc, "in_fit_and_rank": True, "wer_strict": 0.3 + 0.1 * i,
                         "drop_char": 0.05 * (i + 1), "drop_word": 0.07 * (i + 1)})
        rows.append({"system": "whisper-base", "scope": sc, "in_fit_and_rank": False, "wer_strict": floor_wer,
                     "drop_char": 0.001, "drop_word": 0.9})
    return rows


def test_rho_needs_all_four_non_floor_systems_and_never_uses_the_floor():
    assert po.rho_rows(_t7(3)) == []                                   # week 1: three systems, no rho (spec 5)
    rho = po.rho_rows(_t7(4))
    assert len(rho) == 4 and all(r["systems"] == 4 and r["spearman_rho"] == 1.0 for r in rho)
    assert po.rho_rows(_t7(4, floor_wer=0.0)) == rho                   # the floor row changes nothing


# --------------------------------------------------------------------- stop conditions
def test_a_changed_frozen_input_stops_the_run(tmp_path):
    bad = dict(p3.PINNED)
    bad["excluded"] = ("0" * 64, p3.PINNED["excluded"][1])
    with pytest.raises(p3.Stop, match="excluded"):
        p3.check_frozen_inputs(bad)
    assert set(p3.check_frozen_inputs()) == set(p3.PINNED)             # the real inputs pass


def test_a_system_must_cover_the_reported_recordings_exactly():
    ids = {"a", "b", "c"}
    p3.check_system_coverage("s", {"a": "x", "b": "y", "c": "z"}, ids)
    with pytest.raises(p3.Stop, match="2 of 3"):
        p3.check_system_coverage("s", {"a": "x", "b": "y"}, ids)
    with pytest.raises(p3.Stop, match="1 extra"):
        p3.check_system_coverage("s", {"a": "x", "b": "y", "c": "z", "d": "w"}, ids)


def test_the_week_1_results_files_pass_the_system_checks():
    inputs = p3.load_inputs()
    decision = json.loads(p3.PINNED["decision"][1].read_text(encoding="utf-8"))
    reported = {r["recording_id"] for r in inputs["reported"]}
    assert len(reported) == 5756
    for s in p3.SYSTEMS[:4]:
        loaded = p3.load_system(s, decision, inputs["manifest"])
        p3.check_system_coverage(s["key"], loaded["hyp"], reported)
    with pytest.raises(p3.Stop, match="missing"):
        p3.load_system(p3.SYSTEMS[4], decision, inputs["manifest"])    # whisper-large-v3 is week 2


def test_the_reported_set_has_no_asr_dev_and_none_of_the_eight():
    inputs = p3.load_inputs()
    assert not any(int(r["asr_dev"]) for r in inputs["reported"])
    assert not {r["recording_id"] for r in inputs["reported"]} & inputs["excluded"] and len(inputs["excluded"]) == 8
    counts = {ds: sum(1 for r in inputs["reported"] if r["dataset"] == ds) for ds in (p3.BM, p3.SIB)}
    assert counts == {p3.BM: 3752, p3.SIB: 2004}
    assert sum(1 for r in inputs["reported"] if r["dataset"] == p3.SIB and r["fleurs_split"] in ("dev", "test")) == 606


# ---------------------------------------------- real folds and the gold gate, synthetic hypotheses
@pytest.fixture(scope="module")
def pipeline():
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


def test_gold_predictions_equal_the_gold_gate_without_the_eight(pipeline):
    assert all(v["mismatches"] == 0 for v in pipeline["gate"].values())
    assert {k: v["recordings"] for k, v in pipeline["gate"].items()} == {
        "banglamuse/primary_folds": 3752, "banglamuse/neardup_merged_folds": 3752, "sib_fleurs_bn/primary_folds": 2004}


def test_t1_gold_equals_the_gold_gate_points(pipeline):
    rows = po.table_t1(pipeline)
    assert len(rows) == 8 and all(r["matches_gold_gate"] for r in rows)
    sib = {r["classifier"]: r for r in rows if r["scope"] == "sib_full"}
    assert sib["char"]["recordings"] == 2004 and sib["char"]["groups"] == 928


def test_a_perfect_system_has_zero_drop_and_the_empty_system_is_scored_not_dropped(pipeline):
    for sc in p3.SCOPES:
        s = pipeline["scores"][sc["id"]]
        for kind in p3.KINDS:
            d = p3.drop_stats(s, "whisper-large-v3-turbo", kind)
            assert d["drop"] == 0 and d["drop_ci"] == [0.0, 0.0]
        n = len(pipeline["scope_inputs"][sc["id"]]["recs"])
        assert int(s["whisper-base|char"]["pooled"].sum()) == n                     # every recording is in the confusion matrix
    empties = po.empty_counts(pipeline)
    assert empties["whisper-base"]["sib_full"] == sum(1 for i, r in enumerate(pipeline["inputs"]["reported"]) if i % 3 == 0 and r["dataset"] == p3.SIB)
    assert empties["BanglaASR"]["sib_full"] == 0


def test_an_asr_dev_recording_in_a_scope_stops_the_run(pipeline):
    bad = copy.deepcopy(pipeline["inputs"])
    dev = next(r for r in bad["manifest"] if int(r["asr_dev"]) == 1 and r["dataset"] == p3.SIB)
    bad["reported"].append(dev)
    with pytest.raises(p3.Stop, match="asr_dev"):
        p3.build_scope_inputs(bad, pipeline["systems"], pipeline["preds"])


def test_write_all_produces_exactly_the_files_of_the_spec_without_rho_or_averages(pipeline, tmp_path):
    results = po.write_all(pipeline, tmp_path, __import__("time").perf_counter())
    assert {p.name for p in tmp_path.iterdir()} == set(p3.OUTPUT_FILES)
    assert results["rho"] == []                                                    # three non-floor systems: no rho
    t2 = list(csv.DictReader((tmp_path / "p3_t2_drop.csv").open(encoding="utf-8")))
    assert {r["scope"] for r in t2} == {"banglamuse_published", "sib_full", "sib_clean"}
    assert all("mean" not in k and "average" not in k and "rank" not in k.replace("in_fit_and_rank", "") for k in t2[0])
    floor = [r for r in t2 if r["role"] == "failure_floor"]
    assert floor and all(r["in_fit_and_rank"] == "False" for r in floor) and t2[-1]["role"] == "failure_floor"
    assert all(r["fleurs"] and r["banglamuse"] for r in t2)                         # spec 1a: the training-data columns
    t6 = list(csv.DictReader((tmp_path / "p3_t6_neardup.csv").open(encoding="utf-8")))
    assert {r["scope"] for r in t6} == {"banglamuse_neardup"}
    t4 = list(csv.DictReader((tmp_path / "p3_t4_entertainment.csv").open(encoding="utf-8")))
    assert {r["scope"] for r in t4} == {"sib_full", "sib_clean"} and {r["row_type"] for r in t4} == {"condition", "char_vs_word"}
    report = (tmp_path / "P3_REPORT.md").read_text(encoding="utf-8")
    for needle in ("turbo is greedy, not beam5", "failure floor", "FLEURS", "BanglaMUSE", "rho is not computed", "Exploratory", "3a7394c"):
        assert needle in report
    x1 = list(csv.DictReader((tmp_path / "p3_x1_flip_by_wer.csv").open(encoding="utf-8")))
    assert all(r["exploratory"] == "True" for r in x1) and {r["wer_bin"] for r in x1} == {b for b, _ in p3.BINS}
    pred = list(csv.DictReader((tmp_path / "p3_predictions.csv").open(encoding="utf-8")))
    assert len(pred) == 3752 * 2 + 2004
    assert pipeline["invariance"] == {"checked_systems": ["whisper-large-v3-turbo", "xls-r-300m-bengali"], "identical": True}


# -------------------------------------------------------------- the spec and the code agree
def test_output_files_match_the_spec_table():
    text = SPEC.read_text(encoding="utf-8")
    section = text[text.index("## 7. Outputs"): text.index("## 8. Reported versus exploratory")]
    named = set(re.findall(r"`((?:P3_REPORT\.md)|(?:p3_[a-z0-9_]+\.(?:csv|png|json)))`", section))
    assert named == set(p3.OUTPUT_FILES)


def test_spec_constants_match_the_code():
    text = SPEC.read_text(encoding="utf-8")
    assert "seed `20261118`" in text and "5,000 draws" in text and str(p3.SEED) in text
    assert [b for b, _ in p3.BINS] == ["0", "(0,0.2]", "(0.2,0.4]", "(0.4,0.7]", "(0.7,1.0]", ">1.0"]
    assert [s["key"] for s in p3.SYSTEMS if s["role"] == "failure_floor"] == ["whisper-base"]
    assert p3.WEEK1 == ["whisper-base", "whisper-large-v3-turbo", "xls-r-300m-bengali", "BanglaASR"]
    assert {s["model"]: s for s in p3.SYSTEMS}.keys() == fr.DECODING.keys()
