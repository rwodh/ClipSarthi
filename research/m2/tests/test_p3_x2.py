"""Tests for P3 amendment 3 (P3_SPEC.md section 11): the post-hoc exploratory CNN run with the epoch cap raised to 60.
CPU only; tiny synthetic data for the training checks; the real folds with a stubbed CNN for the table and file checks."""
import csv
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research.m2 import p3, p3_cnn, p3_output as po, p3_x2  # noqa: E402
from test_p3_cnn import synthetic  # noqa: E402  (the tests folder is on sys.path: no package)
from test_p3_cnn_integration import stub_cnn  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SPEC = (ROOT / "research" / "m2" / "P3_SPEC.md").read_text(encoding="utf-8")
SECTION11 = SPEC[SPEC.index("## 11. Amendment 3"):]


def stub_cap60(sents, run, recs, hyps, labels):
    """Like stub_cnn, but its log shows models reaching epoch 60 and it flips a few more SIB-Fleurs predictions to the right label."""
    out = stub_cnn(sents, run, recs, hyps, labels)
    out["log"] = [{**r, "best_epoch": 41 + f, "epochs_run": 60 if f % 2 else 46 + f} for f, r in enumerate(out["log"])]
    if run["dataset"] == p3.SIB:
        label = {s["sentence_id"]: s["label"] for s in sents}
        for k in out["gold"]:
            if zlib_bucket(k) < 4:
                out["gold"][k] = label[k]
    return out


def zlib_bucket(key: str) -> int:
    import zlib
    return zlib.crc32(key.encode()) % 10


@pytest.fixture(scope="module")
def two_runs(pipeline):
    r30 = p3.compute(pipeline["inputs"], pipeline["systems"], pipeline["hyps"], n_boot=200, seed=p3.SEED, cnn=True, cnn_fn=stub_cnn)
    r60 = p3.compute(pipeline["inputs"], pipeline["systems"], pipeline["hyps"], n_boot=200, seed=p3.SEED, cnn=True, cnn_fn=stub_cap60)
    for r in (r30, r60):
        r.update({"hashes": {}, "files": {}, "decision": {}})
    return r30, r60


# ---------------------------------------------------------------------------------- the code path
def test_the_primary_cap_is_still_30_and_the_exploratory_cap_is_60_with_the_same_patience():
    assert p3_cnn.MAX_EPOCHS == 30 and p3_x2.PRIMARY_CAP == 30 and p3_x2.CAP == 60 and p3_cnn.PATIENCE == 5


def test_the_default_cap_is_the_primary_cap_and_an_explicit_30_changes_nothing():
    s = synthetic(120)
    texts = [t["reference"] for t in s]
    v = p3_cnn.build_vocab(texts)
    ids, lens, _ = p3_cnn.encode(texts, v, 48)
    y = np.array([0 if t["label"] == "x" else 1 for t in s])
    args = (ids[:90], lens[:90], y[:90], ids[90:], lens[90:], y[90:], len(v), 2, 11)
    a, b = p3_cnn.train_one(*args), p3_cnn.train_one(*args, max_epochs=30)
    assert a["best_epoch"] == b["best_epoch"] and a["epochs_run"] == b["epochs_run"]
    assert np.array_equal(p3_cnn.predict_proba(a["model"], ids, lens), p3_cnn.predict_proba(b["model"], ids, lens))


def test_a_higher_cap_gives_the_same_model_when_the_run_stops_early_on_its_own_and_a_lower_one_cuts_it():
    s = synthetic(120)
    texts = [t["reference"] for t in s]
    v = p3_cnn.build_vocab(texts)
    ids, lens, _ = p3_cnn.encode(texts, v, 48)
    y = np.array([0 if t["label"] == "x" else 1 for t in s])
    args = (ids[:90], lens[:90], y[:90], ids[90:], lens[90:], y[90:], len(v), 2, 11)
    low, high = p3_cnn.train_one(*args), p3_cnn.train_one(*args, max_epochs=60)
    assert low["epochs_run"] < 30 and high["epochs_run"] == low["epochs_run"] and high["best_epoch"] == low["best_epoch"]
    assert np.array_equal(p3_cnn.predict_proba(low["model"], ids, lens), p3_cnn.predict_proba(high["model"], ids, lens))
    cut = p3_cnn.train_one(*args, max_epochs=2)
    assert cut["epochs_run"] == 2 and cut["best_epoch"] <= 2


def test_the_retrain_check_uses_the_cap_of_the_run():
    s = synthetic(80)
    recs = [{"recording_id": f"r{i}", "sentence_id": x["sentence_id"]} for i, x in enumerate(s)]
    hyps = {"sys": {r["recording_id"]: s[i]["reference"] for i, r in enumerate(recs)}}
    keep = {}
    p3_cnn.set_cpu_determinism()
    p3_cnn.cnn_fit_predict(s, {"name": "d/primary", "dataset": "d", "fold_key": "fold", "group_key": "group_id"}, recs, hyps, ["x", "y"],
                           lambda t: t, None, keep, max_epochs=40)
    assert keep["max_epochs"] == 40 and p3_cnn.retrain_matches(keep)


def test_run_p3_and_compute_pass_the_cap_down_by_default_to_30():
    import inspect
    for fn in (p3.compute, p3.run_p3, p3_cnn.cnn_fit_predict, p3_cnn.train_one):
        assert inspect.signature(fn).parameters["max_epochs"].default == 30


# ---------------------------------------------------------------------------------- the primary must be reproduced
def _write_predictions(res, path, drop_column=None, flip=False):
    rows = po.predictions_rows(res)
    if flip:
        rows[0]["gold_cnn"] = "__changed__"
    cols = [c for c in rows[0] if c != drop_column]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def test_the_cap_30_run_must_reproduce_the_committed_primary_predictions(two_runs, tmp_path):
    r30, _ = two_runs
    path = tmp_path / "p3_predictions.csv"
    _write_predictions(r30, path)
    assert p3_x2.check_primary_reproduced(r30, path) == 3752 * 2 + 2004
    _write_predictions(r30, path, flip=True)
    with pytest.raises(p3.Stop, match="not reproduced"):
        p3_x2.check_primary_reproduced(r30, path)
    _write_predictions(r30, path, drop_column="BanglaASR_cnn")
    with pytest.raises(p3.Stop, match="no CNN column"):
        p3_x2.check_primary_reproduced(r30, path)


# ---------------------------------------------------------------------------------- the exploratory table
def test_the_outputs_are_only_the_three_exploratory_files_and_no_primary_file_is_written(two_runs, tmp_path):
    out = tmp_path / "x2_cap60"
    res = p3_x2.write(*two_runs, out, 12345, 60.0)
    assert {p.name for p in out.iterdir()} == set(p3_x2.FILES)
    assert not any(p.name in p3.OUTPUT_FILES or p.name in p3.CNN_OUTPUT_FILES for p in out.iterdir())
    assert out.name == "x2_cap60" and p3_x2.OUT == p3.OUT / "x2_cap60"
    assert set(res["rows"]) == {"gold", "drop", "sanity"}


def test_every_row_is_labelled_post_hoc_and_exploratory(two_runs, tmp_path):
    p3_x2.write(*two_runs, tmp_path, 1, 1.0)
    rows = list(csv.DictReader((tmp_path / "p3_x2_cnn_cap60.csv").open(encoding="utf-8")))
    assert rows and all(r["exploratory"] == "True" and r["label"] == "post-hoc, after seeing CNN results" for r in rows)
    log = list(csv.DictReader((tmp_path / "p3_x2_cnn_cap60_training_log.csv").open(encoding="utf-8")))
    assert len(log) == 45 and all(r["max_epochs"] == "60" and r["exploratory"] == "True" for r in log)
    assert any(r["ran_to_cap"] == "True" for r in log)
    md = (tmp_path / "P3_X2_CAP60.md").read_text(encoding="utf-8")
    assert "post-hoc, after seeing CNN results" in md and "Not a result of P3" in md and "never used in the conclusions" in md


def test_the_table_has_gold_drop_and_sanity_rows_for_both_datasets_and_every_scope(two_runs, tmp_path):
    p3_x2.write(*two_runs, tmp_path, 1, 1.0)
    rows = list(csv.DictReader((tmp_path / "p3_x2_cnn_cap60.csv").open(encoding="utf-8")))
    scopes = {s["id"] for s in p3.SCOPES}
    gold = [r for r in rows if r["row_type"] == "gold"]
    drop = [r for r in rows if r["row_type"] == "drop"]
    sanity = [r for r in rows if r["row_type"] == "sanity"]
    assert {r["scope"] for r in gold} == scopes == {r["scope"] for r in sanity} == {r["scope"] for r in drop}
    assert {r["dataset"] for r in drop} == {p3.BM, p3.SIB}
    assert len(drop) == len(scopes) * 4
    for sc in scopes:                                                     # the failure floor is last in each scope
        assert [r["role"] for r in drop if r["scope"] == sc][-1] == "failure_floor"
    for r in drop:
        assert float(r["drop_cap60_minus_cap30"]) == pytest.approx(float(r["drop_cnn_cap60"]) - float(r["drop_cnn_cap30"]), abs=2e-4)
        assert r["cap60_changes_drop"] in ("True", "False")


def test_the_paired_difference_is_zero_wherever_the_two_caps_give_identical_predictions(two_runs, tmp_path):
    """BanglaMUSE: the stub gives the same predictions at both caps, so every cap60-minus-cap30 difference is exactly 0 with a zero interval."""
    p3_x2.write(*two_runs, tmp_path, 1, 1.0)
    rows = [r for r in csv.DictReader((tmp_path / "p3_x2_cnn_cap60.csv").open(encoding="utf-8"))
            if r["row_type"] == "drop" and r["dataset"] == p3.BM]
    assert rows and all(float(r["drop_cap60_minus_cap30"]) == 0 and float(r["diff_lo"]) == 0 and float(r["diff_hi"]) == 0 for r in rows)
    assert all(r["cap60_changes_drop"] == "False" for r in rows)
    sib = [r for r in csv.DictReader((tmp_path / "p3_x2_cnn_cap60.csv").open(encoding="utf-8"))
           if r["row_type"] == "gold" and r["dataset"] == p3.SIB]
    assert any(float(r["gold_cap60_minus_cap30"]) != 0 for r in sib)             # the stub changed SIB-Fleurs gold predictions


def test_the_sanity_rows_apply_the_primary_rule_to_cap_60_and_count_models_at_the_caps(two_runs, tmp_path):
    p3_x2.write(*two_runs, tmp_path, 1, 1.0)
    sanity = {r["scope"]: r for r in csv.DictReader((tmp_path / "p3_x2_cnn_cap60.csv").open(encoding="utf-8")) if r["row_type"] == "sanity"}
    assert sanity["banglamuse_published"]["decided_on"] == "True" and sanity["sib_clean"]["decided_on"] == "False"
    assert sanity["banglamuse_published"]["passed_cap60"] == "True" and sanity["banglamuse_published"]["passed_cap30"] == "True"
    s = sanity["sib_full"]
    assert int(s["models"]) == 15
    assert int(s["models_ran_to_cap60"]) > 0 and int(s["models_ran_to_cap30"]) == 0
    assert int(s["models_cap60_best_epoch_above_30"]) == int(s["models"])
    assert len(s["per_seed_gold_macro_f1_cap60"].split("|")) == 3


def test_adding_cap_60_does_not_touch_the_char_and_word_numbers(two_runs):
    r30, r60 = two_runs
    for sc in p3.SCOPES:
        for name, e in r30["scores"][sc["id"]].items():
            if name.endswith("|cnn"):
                continue
            f = r60["scores"][sc["id"]][name]
            assert e["macro7"] == f["macro7"] and np.array_equal(e["d_macro7"], f["d_macro7"])


# ---------------------------------------------------------------------------------- the spec
def test_spec_section_11_is_dated_post_hoc_and_states_the_owner_conditions():
    for phrase in ("post-hoc, after seeing CNN results", "18 November 2026", "cap: 60 instead of 30", "patience stays 5", "never in the conclusions",
                   "not changed, not retrained", "separate exploratory table", "x2_cap60"):
        assert phrase.lower() in SECTION11.lower(), phrase
    assert "Epoch cap: 60 instead of 30" in SECTION11 and "Both datasets" in SECTION11
    head = " ".join(SPEC[:SPEC.index("## 0.")].split())
    assert "Amendment 3 (section 11)" in head and "post-hoc" in head and "after the CNN results were seen" in head


def test_spec_section_11_names_exactly_the_files_the_code_writes():
    table = SECTION11[SECTION11.index("### 11.4"): SECTION11.index("### 11.5")]
    named = set(re.findall(r"`((?:p3_x2_[a-z0-9_]+\.csv)|P3_X2_CAP60\.md)`", table))
    assert named == set(p3_x2.FILES)


def test_section_8_lists_x2_as_exploratory():
    section8 = SPEC[SPEC.index("## 8. Reported versus exploratory"): SPEC.index("## 9. Stop conditions")]
    assert "X2" in section8 and "Post-hoc" in section8
