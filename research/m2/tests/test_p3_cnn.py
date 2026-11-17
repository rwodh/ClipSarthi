"""Tests for the character-level CNN of P3 amendment 2 (P3_SPEC.md section 10, frozen at bc8df01) and for the app models.
CPU only; tiny synthetic data; no ASR model."""
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from research.m2 import p3, p3_app, p3_cnn  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SPEC = (ROOT / "research" / "m2" / "P3_SPEC.md").read_text(encoding="utf-8")
SECTION10 = SPEC[SPEC.index("## 10. Amendment 2"):]


@pytest.fixture(scope="module", autouse=True)
def determinism():
    return p3_cnn.set_cpu_determinism()


def synthetic(n=80, seed=3):
    """Sentences whose label is 'x' when the text contains 'z' and 'y' otherwise; five folds; one group per sentence."""
    rng = random.Random(seed)
    sents = []
    for i in range(n):
        label = "x" if i % 2 == 0 else "y"
        alphabet = "abcdef"
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(10, 30)))
        if label == "x":
            k = rng.randrange(len(text))
            text = text[:k] + "zz" + text[k:]
        sents.append({"sentence_id": f"s{i}", "reference": text, "label": label, "fold": str(i % 5), "group_id": f"g{i}", "asr_dev": 0})
    return sents


RUN = {"name": "d/primary", "dataset": "d", "fold_key": "fold", "group_key": "group_id"}


# ------------------------------------------------------------- the settings are the spec's
def test_settings_match_the_frozen_text():
    assert p3_cnn.SEEDS == (11, 23, 37) and "seeds: 11, 23 and 37" in SECTION10.replace("**", "")
    assert (p3_cnn.EMBEDDING, p3_cnn.FILTERS, p3_cnn.DROPOUT, p3_cnn.WIDTHS) == (32, 64, 0.5, (3, 5, 7))
    assert (p3_cnn.LEARNING_RATE, p3_cnn.BATCH_SIZE, p3_cnn.MAX_EPOCHS, p3_cnn.PATIENCE) == (1e-3, 32, 30, 5)
    assert (p3_cnn.VAL_FRACTION, p3_cnn.MIN_COUNT, p3_cnn.LENGTH_PERCENTILE, p3_cnn.LENGTH_MULTIPLE, p3_cnn.LENGTH_CAP) == (0.15, 2, 99, 16, 512)
    assert p3_cnn.THREADS == 4 and p3_cnn.BUDGET_MINUTES == 60.0
    for needle in ("Adam, learning rate 1e-3", "Batch | 32 sentences", "At most 30", "patience 5", "15 % of the training-fold sentence groups",
                   "32 dimensions", "widths 3, 5 and 7, 64 filters", "dropout 0.5", p3_cnn.VAL_SALT, "set_num_threads(4)", "99th percentile",
                   "multiple of 16", "ceiling of 512"):
        assert needle in SECTION10, needle


def test_the_cnn_is_the_third_classifier_and_char_word_paths_are_unchanged():
    assert p3.TFIDF_KINDS == ("char", "word") and p3.KINDS == ("char", "word", "cnn")
    assert p3.AMENDMENT2_COMMIT == "bc8df01"


def test_torch_missing_stops_the_run(monkeypatch):
    monkeypatch.setattr(p3_cnn, "torch", None)
    with pytest.raises(p3_cnn.Stop, match="torch is missing"):
        p3_cnn.require_torch()


def test_cpu_settings_are_reported_and_deterministic_mode_is_on(determinism):
    assert determinism["threads"] == 4 and determinism["deterministic_algorithms"] is True
    assert {"torch", "numpy", "python", "cpu"} <= set(determinism)


# -------------------------------------------------------------- vocabulary, length, encoding
def test_vocabulary_keeps_characters_seen_twice_and_reserves_pad_and_unknown():
    v = p3_cnn.build_vocab(["abca", "bd", "c"])
    assert set(v) == {"a", "b", "c"}                                     # 'd' is seen once
    assert sorted(v.values()) == [2, 3, 4] and v["a"] < v["b"] < v["c"]  # sorted by code point, 0 and 1 reserved
    ids, lens, trunc = p3_cnn.encode(["dab"], v, 4)
    assert ids.tolist() == [[p3_cnn.UNK, v["a"], v["b"], p3_cnn.PAD]] and lens.tolist() == [3] and not trunc[0]


def test_maximum_length_rule():
    assert p3_cnn.max_length(["a" * 60] * 100) == 64                     # p99 = 60 -> next multiple of 16
    assert p3_cnn.max_length(["a" * 64] * 100) == 64
    assert p3_cnn.max_length(["a" * 65] * 100) == 80
    assert p3_cnn.max_length(["a" * 2000] * 10) == 512                   # the ceiling
    assert p3_cnn.max_length(["a"] * 10) == 16                           # the floor
    lens = list(range(1, 101))
    assert p3_cnn.max_length(["a" * n for n in lens]) == 16 * int(np.ceil(np.percentile(lens, 99) / 16))


def test_longer_texts_keep_their_first_characters_and_are_flagged():
    v = {c: i + 2 for i, c in enumerate("abc")}
    ids, lens, trunc = p3_cnn.encode(["abcabc", "ab"], v, 4)
    assert ids[0].tolist() == [2, 3, 4, 2] and lens.tolist() == [4, 2] and trunc.tolist() == [True, False]


# ------------------------------------------------------------------ network behaviour
def test_padding_never_wins_the_max_and_an_empty_text_gives_zero_features():
    v = {c: i + 2 for i, c in enumerate("abc")}
    torch.manual_seed(0)
    model = p3_cnn.CharCNN(len(v), 2).eval()
    a, la, _ = p3_cnn.encode(["abcab"], v, 16)
    b, lb, _ = p3_cnn.encode(["abcab"], v, 48)
    assert torch.equal(model.features(a, la), model.features(b, lb))     # extra padding changes nothing
    e, le, _ = p3_cnn.encode([""], v, 16)
    assert torch.count_nonzero(model.features(e, le)) == 0
    assert torch.allclose(model(e, le)[0], model.out.bias)               # an empty text is answered by the bias alone


def test_parameter_count_is_small_enough_for_the_app():
    m = p3_cnn.CharCNN(110, 7)
    n = sum(p.numel() for p in m.parameters())
    assert 30_000 < n < 40_000 and n * 4 < 200_000                       # about 36k parameters, under 200 kB


def test_training_is_bit_identical_for_the_same_seed_and_differs_for_another():
    s = synthetic()
    texts = [t["reference"] for t in s]
    v = p3_cnn.build_vocab(texts)
    ids, lens, _ = p3_cnn.encode(texts, v, 48)
    y = np.array([0 if t["label"] == "x" else 1 for t in s])

    def run(seed):
        r = p3_cnn.train_one(ids[:60], lens[:60], y[:60], ids[60:], lens[60:], y[60:], len(v), 2, seed)
        return r, p3_cnn.predict_proba(r["model"], ids, lens)
    (r1, p1), (r2, p2), (r3, p3_) = run(11), run(11), run(23)
    for k in r1["model"].state_dict():
        assert torch.equal(r1["model"].state_dict()[k], r2["model"].state_dict()[k])
    assert np.array_equal(p1, p2) and r1["best_epoch"] == r2["best_epoch"]
    assert not np.array_equal(p1, p3_)


def test_early_stopping_keeps_the_best_epoch_and_respects_the_limits():
    s = synthetic(120)
    texts = [t["reference"] for t in s]
    v = p3_cnn.build_vocab(texts)
    ids, lens, _ = p3_cnn.encode(texts, v, 48)
    y = np.array([0 if t["label"] == "x" else 1 for t in s])
    r = p3_cnn.train_one(ids[:90], lens[:90], y[:90], ids[90:], lens[90:], y[90:], len(v), 2, 11)
    assert 1 <= r["best_epoch"] <= r["epochs_run"] <= p3_cnn.MAX_EPOCHS
    assert r["epochs_run"] == min(p3_cnn.MAX_EPOCHS, r["best_epoch"] + p3_cnn.PATIENCE)     # patience 5 after the best epoch
    assert r["val_macro_f1"] > 0.9                                                         # the toy task is learnable
    got = p3_cnn.macro_f1(y[90:], p3_cnn.predict_proba(r["model"], ids[90:], lens[90:]).argmax(1), 2)
    assert got == pytest.approx(r["val_macro_f1"])                                         # the kept weights are the best epoch's


def test_averaged_probabilities_then_argmax_and_ties_go_to_the_lower_class():
    a = np.array([[0.9, 0.1], [0.4, 0.6]])
    b = np.array([[0.1, 0.9], [0.2, 0.8]])
    c = np.array([[0.5, 0.5], [0.3, 0.7]])
    mean, am = p3_cnn.average_argmax([a, b, c])
    assert np.allclose(mean, (a + b + c) / 3) and am.tolist() == [0, 1]
    _, tie = p3_cnn.average_argmax([np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]])])
    assert tie.tolist() == [0]


# -------------------------------------------------------------------- the inner split
def test_inner_split_is_by_group_never_the_test_fold_stratified_and_fixed():
    inputs = p3.load_inputs()
    sents = inputs["sentences"][p3.SIB]
    run = next(r for r in p3.RUNS if r["name"] == "sib_fleurs_bn/primary_folds")
    train = [s for s in sents if s[run["fold_key"]] != "0"]
    inner, val, groups = p3_cnn.inner_split(train, run["group_key"], p3.SIB, run["name"], "0")
    assert not {s["group_id"] for s in inner} & {s["group_id"] for s in val}              # no group on both sides
    assert len(inner) + len(val) == len(train) and {s["group_id"] for s in val} == groups
    assert not any(s["fold"] == "0" for s in inner + val)                                  # the test fold is never used
    labels = p3_cnn.group_label(train, run["group_key"])
    by = {}
    for g, l in labels.items():
        by.setdefault(l, []).append(g)
    assert len(groups) == sum(int(round(0.15 * len(v))) for v in by.values())               # round(0.15 x stratum size) per label
    for l, gs in by.items():
        assert sum(1 for g in gs if g in groups) == int(round(0.15 * len(gs)))
    again = p3_cnn.inner_split(train, run["group_key"], p3.SIB, run["name"], "0")
    assert again[2] == groups                                                              # deterministic, and the same for all seeds
    other = p3_cnn.inner_split([s for s in sents if s["fold"] != "1"], run["group_key"], p3.SIB, run["name"], "1")
    assert other[2] != groups                                                              # the hash includes the test fold


def test_group_label_is_the_majority_label_with_ties_to_the_first():
    s = [{"group_id": "g", "label": "b"}, {"group_id": "g", "label": "a"}, {"group_id": "h", "label": "b"},
         {"group_id": "h", "label": "b"}, {"group_id": "h", "label": "a"}]
    assert p3_cnn.group_label(s, "group_id") == {"g": "a", "h": "b"}


# --------------------------------------------------------------------- the runtime guard
def test_runtime_guard_stops_after_three_trainings_when_the_projection_exceeds_an_hour():
    g = p3_cnn.RuntimeGuard({"d": 100})
    g.record("d", 50.0)
    g.record("d", 50.0)                                                  # nothing is decided before the third training
    with pytest.raises(p3_cnn.Stop, match="exceeds 60"):
        g.record("d", 50.0)                                              # 100 models x 50 s = 83 minutes
    ok = p3_cnn.RuntimeGuard({"d": 100})
    for _ in range(3):
        ok.record("d", 2.0)                                              # 200 s: fine
    assert ok.projection_minutes() == pytest.approx(200 / 60)


def test_runtime_guard_uses_the_overall_mean_for_a_dataset_not_yet_measured():
    g = p3_cnn.RuntimeGuard({"a": 10, "b": 10})
    g.times["a"] = [60.0, 60.0, 60.0]
    assert g.projection_minutes() == pytest.approx((10 * 60 + 10 * 60) / 60)


# --------------------------------------------------- the orchestration on a tiny dataset
@pytest.fixture(scope="module")
def tiny_run():
    s = synthetic(80)
    recs = [{"recording_id": f"r{i}_{k}", "sentence_id": x["sentence_id"]} for i, x in enumerate(s) for k in range(2)]
    hyps = {"sys": {r["recording_id"]: next(x["reference"] for x in s if x["sentence_id"] == r["sentence_id"]) for r in recs},
            "blank": {r["recording_id"]: "" for r in recs}}
    keep = {}
    guard = p3_cnn.RuntimeGuard({"d": 1000})
    out = p3_cnn.cnn_fit_predict(s, RUN, recs, hyps, ["x", "y"], lambda t: t, guard, keep)
    return s, recs, hyps, out, keep, guard


def test_every_gold_sentence_and_hypothesis_gets_an_averaged_prediction(tiny_run):
    s, recs, hyps, out, keep, _ = tiny_run
    assert set(out["gold"]) == {x["sentence_id"] for x in s}
    for name in hyps:
        assert set(out["asr"][name]) == {r["recording_id"] for r in recs}
        assert all(len(v) == 3 for v in out["asr_seed_labels"][name].values())
    assert len(out["log"]) == 5 * 3 and {r["seed"] for r in out["log"]} == {11, 23, 37}
    # the learnable toy task: gold text is classified well by the averaged model
    acc = np.mean([out["gold"][x["sentence_id"]] == x["label"] for x in s])
    assert acc > 0.9
    # a blank hypothesis is answered, not dropped, and all blanks of a fold get the same answer
    assert len(set(out["asr"]["blank"].values())) <= 2


def test_the_log_records_what_the_spec_asks_for(tiny_run):
    log = tiny_run[3]["log"]
    for k in ("max_length", "vocab_size", "best_epoch", "val_macro_f1", "train_seconds", "inner_train_sentences", "val_groups", "parameters"):
        assert all(k in r for r in log)
    assert all(r["max_length"] % 16 == 0 and r["best_epoch"] >= 1 for r in log)


def test_a_retrained_model_is_bit_identical(tiny_run):
    assert tiny_run[4]["unit"][2] == 11 and p3_cnn.retrain_matches(tiny_run[4])


def test_the_runtime_guard_is_fed_by_the_run(tiny_run):
    guard = tiny_run[5]
    assert len(guard.times["d"]) == 15 and 0 < guard.projection_minutes() < 60
    assert p3_cnn.RuntimeGuard({"d": 1}).projection_minutes() == 0.0


# ----------------------------------------------------------------------------- app models
@pytest.fixture(scope="module")
def app_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("root") / "models" / "experimental" / "cnn_sib_fleurs_bn"
    s = synthetic(100)
    cfg = p3_app.build_app_model(p3.SIB, s, 6, d, {"quality": "Q-LINE"}, {"created_utc": "2026-11-18T00:00:00Z"})
    return d, s, cfg


def test_app_model_files_are_small_labelled_experimental_and_licensed(app_dir):
    d, s, cfg = app_dir
    assert {f.name for f in d.iterdir()} == {"seed11.pt", "seed23.pt", "seed37.pt", "vocab.json", "config.json", "README.md"}
    assert all(f.stat().st_size < 1_000_000 for f in d.glob("*.pt"))
    c = json.loads((d / "config.json").read_text(encoding="utf-8"))
    assert c["status"] == "Experimental" and c["seeds"] == [11, 23, 37] and c["epochs"] == 6 and c["licence"] == "CC BY-SA 4.0"
    assert c["training_sentences"] == 100 and re.fullmatch(r"[0-9a-f]{64}", c["training_text_sha256"])
    readme = (d / "README.md").read_text(encoding="utf-8")
    assert readme.splitlines()[0].startswith("# **Experimental**")
    assert "released under **CC BY-SA 4.0**" in readme and "Q-LINE" in readme
    for credit in ("SIB-Fleurs", "BanglaMUSE", "Schmidt et al.", "Nayeem et al.", "CC BY-SA 4.0", "CC BY 4.0"):
        assert credit in readme                                                   # both datasets are credited in each README


def test_the_banglamuse_model_is_licensed_cc_by_4_0(tmp_path):
    d = tmp_path / "models" / "experimental" / "cnn_banglamuse"
    p3_app.build_app_model(p3.BM, synthetic(60), 3, d, {"quality": "Q"}, {})
    readme = (d / "README.md").read_text(encoding="utf-8")
    assert "released under **CC BY 4.0**" in readme and "released under **CC BY-SA 4.0**" not in readme
    assert "SIB-Fleurs" in readme and "BanglaMUSE" in readme


def test_a_saved_app_model_reloads_and_predicts(app_dir):
    d, s, _ = app_dir
    predict = p3_app.load_app_model(d)
    labels, probs = predict([x["reference"] for x in s])
    assert set(labels) <= {"x", "y"} and probs.shape == (100, 2) and np.allclose(probs.sum(1), 1.0)
    assert np.mean([a == x["label"] for a, x in zip(labels, s)]) > 0.9           # the weights were saved and loaded correctly
    labels2, probs2 = predict([x["reference"] for x in s])
    assert labels == labels2 and np.array_equal(probs, probs2)


def test_pt_files_are_allowed_only_in_the_exception_path_and_under_1_mb(tmp_path):
    good = tmp_path / "models" / "experimental" / "cnn_x"
    good.mkdir(parents=True)
    (good / "a.pt").write_bytes(b"0" * 1000)
    assert p3_app.check_pt_files(good) == [{"file": "a.pt", "bytes": 1000}]
    (good / "big.pt").write_bytes(b"0" * 1_000_000)
    with pytest.raises(p3_cnn.Stop, match="under 1 MB"):
        p3_app.check_pt_files(good)
    bad = tmp_path / "models" / "other"
    bad.mkdir(parents=True)
    (bad / "a.pt").write_bytes(b"0")
    with pytest.raises(p3_cnn.Stop, match="cnn_"):
        p3_app.check_pt_files(bad)


def test_median_best_epoch_needs_the_fifteen_primary_fold_models():
    rows = [{"run": "banglamuse/primary_folds", "best_epoch": str(e)} for e in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]]
    rows += [{"run": "banglamuse/neardup_merged_folds", "best_epoch": "99"}] * 15
    assert p3_app.median_best_epoch(rows, "banglamuse/primary_folds") == 10
    with pytest.raises(p3_cnn.Stop, match="expected 15"):
        p3_app.median_best_epoch(rows[:10], "banglamuse/primary_folds")


def test_app_models_are_only_trained_after_the_p3_cnn_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(p3_app, "P3_OUT", tmp_path)
    with pytest.raises(p3_cnn.Stop, match="do not exist yet"):
        p3_app.main()


def test_spec_names_the_new_outputs_and_the_exception():
    for name in p3.CNN_OUTPUT_FILES:
        assert name in SECTION10
    for needle in ("models/experimental/cnn_*/*.pt", "CC BY-SA 4.0", "CC BY 4.0", "stop", "torch>=2.12.1"):
        assert needle in SECTION10
