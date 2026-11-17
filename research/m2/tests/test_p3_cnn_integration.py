"""P3 amendment 2 (character-level CNN) wired into the P3 pipeline, on the real frozen folds with a stubbed CNN.

The stub is perfect on BanglaMUSE gold (so it passes the gold sanity check) and constant on SIB-Fleurs (so it fails it).
What is tested is the wiring: no char or word number changes, the sanity rule decides per dataset, failed rows become
exploratory, and the new tables, logs and files are what the spec section 10.7 names.
"""
import copy
import csv
import json
import re
import time
import zlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from research.m2 import p3, p3_output as po  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "research" / "m2" / "P3_SPEC.md"


def stub_cnn(sents, run, recs, hyps, labels):
    passes = run["dataset"] == p3.BM
    idx = {l: i for i, l in enumerate(labels)}
    gold = {s["sentence_id"]: (s["label"] if passes else labels[0]) for s in sents}
    onehot = lambda lab: np.eye(len(labels))[idx[lab]]                                  # noqa: E731
    asr, asr_p, asr_seed, asr_trunc = {}, {}, {}, {}
    for name in hyps:
        asr[name], asr_p[name], asr_seed[name], asr_trunc[name] = {}, {}, {}, {}
        for r in recs:
            lab = gold[r["sentence_id"]]
            if passes and zlib.crc32(r["recording_id"].encode()) % 10 == 0:
                lab = next(l for l in labels if l != lab)
            asr[name][r["recording_id"]] = lab
            asr_p[name][r["recording_id"]] = onehot(lab)
            asr_seed[name][r["recording_id"]] = [idx[lab]] * 3
            asr_trunc[name][r["recording_id"]] = zlib.crc32(r["recording_id"].encode()) % 50 == 0
    log = [{"dataset": run["dataset"], "run": run["name"], "fold": str(f), "seed": sd, "max_length": 64, "vocab_size": 50,
            "inner_train_sentences": 100, "val_groups": 10, "val_sentences": 10, "best_epoch": 7 + f, "epochs_run": 12 + f,
            "val_macro_f1": 0.9, "train_seconds": 1.0, "total_seconds": 1.5, "parameters": 36000}
           for f in range(5) for sd in (11, 23, 37)]
    return {"gold": gold, "asr": asr, "gold_probs": {k: onehot(v) for k, v in gold.items()}, "asr_probs": asr_p,
            "gold_seed_labels": {k: [idx[v]] * 3 for k, v in gold.items()}, "asr_seed_labels": asr_seed,
            "gold_trunc": {k: False for k in gold}, "asr_trunc": asr_trunc, "log": log}


@pytest.fixture(scope="module")
def pipeline_cnn(pipeline):
    res = p3.compute(pipeline["inputs"], pipeline["systems"], pipeline["hyps"], n_boot=200, seed=p3.SEED, cnn=True, cnn_fn=stub_cnn)
    res.update({"hashes": {}, "files": {}, "decision": {}})
    res["timing"].update({"load_and_check_s": 0.0})
    return res


def _t7(n_fit=4):
    rows = []
    for sc in po.PRIMARY_SCOPES:
        for i in range(n_fit):
            rows.append({"system": f"s{i}", "scope": sc, "in_fit_and_rank": True, "wer_strict": 0.3 + 0.1 * i,
                         "drop_char": 0.05 * (i + 1), "drop_word": 0.07 * (i + 1)})
        rows.append({"system": "whisper-base", "scope": sc, "in_fit_and_rank": False, "wer_strict": 2.2, "drop_char": 0.001, "drop_word": 0.9})
    return rows


def test_adding_the_cnn_changes_no_char_or_word_number(pipeline, pipeline_cnn):
    for sc in p3.SCOPES:
        a, b = pipeline["scores"][sc["id"]], pipeline_cnn["scores"][sc["id"]]
        for name, e in a.items():
            if name.endswith("|cnn"):
                continue
            f = b[name]
            assert e["macro7"] == f["macro7"] and e["acc"] == f["acc"] and np.array_equal(e["d_macro7"], f["d_macro7"])
            assert np.array_equal(e["d_acc"], f["d_acc"]) and e["per_class"] == f["per_class"]
            if "d_macro6" in e:
                assert np.array_equal(e["d_macro6"], f["d_macro6"])
    for run in pipeline["preds"]:
        for kind in p3.TFIDF_KINDS:
            assert pipeline["preds"][run][0][kind] == pipeline_cnn["preds"][run][0][kind]
            assert pipeline["preds"][run][1][kind] == pipeline_cnn["preds"][run][1][kind]
    assert pipeline_cnn["kinds"] == p3.KINDS and pipeline["kinds"] == p3.TFIDF_KINDS


def test_the_majority_baseline_equals_the_gold_gates(pipeline_cnn):
    path = ROOT / "research" / "outputs" / "m2" / "gold_gate" / "excluding_over_30s" / "gold_gate.json"
    gate = json.loads(path.read_text(encoding="utf-8"))["results"]["char"]
    for sc in p3.SCOPES:
        m = pipeline_cnn["scores"][sc["id"]]["majority|base"]
        assert round(m["acc"], 4) == gate[sc["gate"]]["majority_baseline"]["accuracy"], sc["id"]


def test_the_gold_sanity_check_is_decided_per_dataset_on_the_primary_scope(pipeline, pipeline_cnn):
    v = po.sanity_verdicts(pipeline_cnn)
    assert v[p3.BM]["passed"] is True and v[p3.SIB]["passed"] is False
    assert v[p3.BM]["scope"] == "banglamuse_published" and v[p3.SIB]["scope"] == "sib_full"
    assert v[p3.BM]["cnn_macro_f1_ci_low"] > v[p3.BM]["majority_accuracy_ci_high"]
    assert v[p3.SIB]["cnn_macro_f1_ci_low"] <= v[p3.SIB]["majority_accuracy_ci_high"]
    assert po.sanity_verdicts(pipeline) == {}                                         # no CNN, no verdict


def test_cnn_rho_only_for_a_dataset_whose_sanity_check_passed():
    rows = _t7(4)
    for r in rows:
        r["drop_cnn"] = r["drop_char"]
    rho = po.rho_rows(rows, {p3.BM: True, p3.SIB: False})
    assert {(r["scope"], r["classifier"]) for r in rho} == {
        ("banglamuse_published", "char"), ("banglamuse_published", "word"), ("banglamuse_published", "cnn"),
        ("sib_full", "char"), ("sib_full", "word")}
    assert not any(r["classifier"] == "cnn" for r in po.rho_rows(rows, None))
    assert po.rho_rows(_t7(3), {p3.BM: True, p3.SIB: True}) == []                   # still needs all four non-floor systems


def test_the_cnn_tables_files_and_exploratory_labels(pipeline_cnn, tmp_path):
    results = po.write_all(pipeline_cnn, tmp_path, time.perf_counter())
    assert {p.name for p in tmp_path.iterdir()} == set(p3.OUTPUT_FILES) | set(p3.CNN_OUTPUT_FILES)
    assert results["rho"] == []
    t1 = list(csv.DictReader((tmp_path / "p3_t1_gold.csv").open(encoding="utf-8")))
    assert {r["classifier"] for r in t1} == {"char", "word", "cnn"} and len(t1) == 12
    assert all(r["matches_gold_gate"] == "True" for r in t1 if r["classifier"] != "cnn")
    assert all(r["matches_gold_gate"] == "" for r in t1 if r["classifier"] == "cnn")                     # n/a for the CNN
    t2 = list(csv.DictReader((tmp_path / "p3_t2_drop.csv").open(encoding="utf-8")))
    cnn = [r for r in t2 if r["classifier"] == "cnn"]
    bm = [r for r in cnn if r["scope"] == "banglamuse_published"]
    assert bm and all(r["exploratory"] == "False" and r["gold_sanity"] == "passed" for r in bm)
    sib = [r for r in cnn if r["scope"].startswith("sib")]
    assert sib and all(r["exploratory"] == "True" and "not interpretable" in r["gold_sanity"] for r in sib)
    assert all(r["exploratory"] == "False" for r in t2 if r["classifier"] != "cnn")
    t3b = list(csv.DictReader((tmp_path / "p3_t3b_cnn_vs_char.csv").open(encoding="utf-8")))
    assert {r["scope"] for r in t3b} == {"banglamuse_published", "sib_full", "sib_clean"} and t3b[-1]["role"] == "failure_floor"
    for r in t3b:
        assert float(r["cnn_minus_char"]) == pytest.approx(float(r["drop_cnn"]) - float(r["drop_char"]), abs=2e-4)
    t8 = list(csv.DictReader((tmp_path / "p3_t8_cnn_gold_sanity.csv").open(encoding="utf-8")))
    sanity = [r for r in t8 if r["row_type"] == "sanity"]
    assert len(sanity) == 4 and {r["scope"] for r in sanity if r["decided_on"] == "True"} == {"banglamuse_published", "sib_full"}
    assert all(len(r["per_seed_gold_macro_f1"].split("|")) == 3 for r in sanity)
    assert len([r for r in t8 if r["row_type"] == "truncation"]) == 4 * (1 + len(pipeline_cnn["systems"]))
    t4 = list(csv.DictReader((tmp_path / "p3_t4_entertainment.csv").open(encoding="utf-8")))
    assert {r["row_type"] for r in t4} == {"condition", "char_vs_word", "cnn_vs_char"}
    seed = list(csv.DictReader((tmp_path / "p3_cnn_seed_predictions.csv").open(encoding="utf-8")))
    assert len(seed) == (3752 * 2 + 2004) * (1 + len(pipeline_cnn["systems"]))
    assert len(list(csv.DictReader((tmp_path / "p3_cnn_training_log.csv").open(encoding="utf-8")))) == 45
    pred = list(csv.DictReader((tmp_path / "p3_predictions.csv").open(encoding="utf-8")))
    assert "gold_cnn" in pred[0] and "whisper-base_cnn" in pred[0]
    report = (tmp_path / "P3_REPORT.md").read_text(encoding="utf-8")
    assert "T8. CNN gold sanity check" in report and "T3b. CNN versus char TF-IDF" in report and "gold sanity failed" in report
    sib_block = report[report.index("### SIB-Fleurs full\n"): report.index("### SIB-Fleurs clean subset")]
    assert "| cnn |" not in sib_block                                                   # the failed dataset's CNN rows are not in the main table
    bm_block = report[report.index("### BanglaMUSE (published grouping)"): report.index("### SIB-Fleurs full\n")]
    assert "| cnn |" in bm_block
    assert "(exploratory)" in report


def test_a_run_with_the_cnn_stops_if_torch_is_missing(pipeline, monkeypatch):
    monkeypatch.setattr(p3.p3_cnn, "torch", None)
    with pytest.raises(p3.Stop, match="torch is missing"):
        p3.compute(pipeline["inputs"], pipeline["systems"], pipeline["hyps"], n_boot=50, cnn=True, cnn_fn=stub_cnn)


def test_the_cnn_does_not_touch_the_original_inputs(pipeline, pipeline_cnn):
    assert pipeline_cnn["inputs"] is pipeline["inputs"] and "cnn" not in pipeline["preds"]["sib_fleurs_bn/primary_folds"][0]
    assert copy.deepcopy(p3.SPEC_COMMIT) == "3a7394c"


def test_spec_section_10_7_names_exactly_the_outputs_of_the_code():
    text = SPEC.read_text(encoding="utf-8")
    section = text[text.index("### 10.7"): text.index("### 10.8")]
    named = set(re.findall(r"`(p3_[a-z0-9_]+\.csv)`", section))
    assert set(p3.CNN_OUTPUT_FILES) <= named
    assert named <= set(p3.OUTPUT_FILES) | set(p3.CNN_OUTPUT_FILES)
