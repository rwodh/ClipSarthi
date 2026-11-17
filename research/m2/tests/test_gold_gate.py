"""Tests for the gold-gate metrics and bootstrap. Synthetic data only."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from research.m2.gold_gate import (
    ci, cluster_bootstrap, evaluate, group_confusions, make_model, metrics_from_confusion, out_of_fold,
)


def _random_case(seed, n=400, n_classes=5, n_groups=60):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, n).tolist()
    p = [t if rng.random() < 0.6 else int(rng.integers(0, n_classes)) for t in y]
    g = [f"g{int(i)}" for i in rng.integers(0, n_groups, n)]
    return g, y, p, n_classes


def test_confusion_metrics_agree_with_scikit_learn():
    for seed in range(5):
        g, y, p, c = _random_case(seed)
        conf, _ = group_confusions(g, y, p, c)
        acc, macro = metrics_from_confusion(conf.sum(0))
        assert abs(float(acc) - accuracy_score(y, p)) < 1e-12
        assert abs(float(macro) - f1_score(y, p, average="macro")) < 1e-12


def test_absent_class_is_left_out_of_macro_f1_like_scikit_learn():
    y, p = [0, 0, 1, 1], [0, 1, 1, 1]                       # class 2 never appears
    conf, _ = group_confusions(["a", "a", "b", "b"], y, p, 3)
    _, macro = metrics_from_confusion(conf.sum(0))
    assert abs(float(macro) - f1_score(y, p, average="macro")) < 1e-12
    # a class that is only predicted counts, with F1 = 0
    y, p = [0, 0, 1, 1], [0, 2, 1, 1]
    conf, _ = group_confusions(["a", "a", "b", "b"], y, p, 3)
    _, macro = metrics_from_confusion(conf.sum(0))
    assert abs(float(macro) - f1_score(y, p, average="macro")) < 1e-12


def test_bootstrap_is_deterministic_shared_and_brackets_the_estimate():
    g, y, p, c = _random_case(1)
    conf, _ = group_confusions(g, y, p, c)
    a = cluster_bootstrap({"m": conf, "same": conf}, n_boot=2000, seed=7)
    b = cluster_bootstrap({"m": conf, "same": conf}, n_boot=2000, seed=7)
    assert np.array_equal(a["m"][1], b["m"][1])
    assert np.array_equal(a["m"][1], a["same"][1])          # same draws for every system
    lo, hi = ci(a["m"][1])
    point = float(metrics_from_confusion(conf.sum(0))[1])
    assert lo < point < hi and hi - lo < 0.2


def test_bootstrap_resamples_whole_groups():
    # one group is always right, the other always wrong: accuracy can only be
    # 0, 0.5 or 1 when whole groups are drawn
    conf = np.array([[[4, 0], [0, 0]], [[0, 4], [0, 0]]])
    acc = cluster_bootstrap({"m": conf}, n_boot=500, seed=1)["m"][0]
    assert set(np.round(acc, 6)) <= {0.0, 0.5, 1.0}


def _toy_sentences():
    pos = ["খুব ভালো লাগলো", "দারুণ সুন্দর দিন", "ভালো সুন্দর খাবার", "খুব দারুণ ছবি", "সুন্দর ভালো গান"]
    neg = ["খুব খারাপ লাগলো", "বাজে নোংরা দিন", "খারাপ বাজে খাবার", "খুব নোংরা ছবি", "বাজে খারাপ গান"]
    out = []
    for i, (texts, label) in enumerate(((pos, "positive"), (neg, "negative"))):
        for j, t in enumerate(texts * 2):
            out.append({"sentence_id": f"s{i}{j}", "reference": t + (" আজ" if j >= 5 else ""),
                        "label": label, "fold": str(j % 5)})
    return out


def test_out_of_fold_predicts_every_sentence_once_and_baseline_uses_training_folds():
    sentences = _toy_sentences()
    pred, base = out_of_fold(sentences, "fold")
    assert set(pred) == set(base) == {s["sentence_id"] for s in sentences}
    assert set(pred.values()) <= {"positive", "negative"}
    correct = sum(pred[s["sentence_id"]] == s["label"] for s in sentences)
    assert correct >= 16                                        # an easy, separable toy task
    assert set(base.values()) == {"negative"}                   # tie broken alphabetically


def test_word_classifier_keeps_bangla_words_whole():
    # scikit-learn's default token pattern would give ['আম', 'কথ', 'বল']
    vec = make_model("word").steps[0][1]
    assert vec.build_analyzer()("আমি বাংলায় কথা বলি")[:4] == ["আমি", "বাংলায়", "কথা", "বলি"]
    assert "আমি বাংলায়" in vec.build_analyzer()("আমি বাংলায় কথা বলি")       # bigrams


def test_word_classifier_out_of_fold_and_unknown_kind():
    sentences = _toy_sentences()
    pred, _ = out_of_fold(sentences, "fold", "word")
    assert sum(pred[s["sentence_id"]] == s["label"] for s in sentences) >= 16
    with pytest.raises(ValueError):
        make_model("bert")


def test_evaluate_gate_passes_on_separable_data_and_fails_on_noise():
    rng = np.random.default_rng(0)
    labels = ["negative", "positive"]
    rows = [{"label": labels[i % 2], "pred": labels[i % 2], "base": "negative", "g": f"g{i}"}
            for i in range(200)]
    assert evaluate(rows, "g", labels)["gate"]["passed"] is True
    rows = [{"label": labels[i % 2], "pred": labels[int(rng.integers(0, 2))], "base": "negative",
             "g": f"g{i}"} for i in range(200)]
    res = evaluate(rows, "g", labels)
    assert res["gate"]["passed"] is False
    assert res["majority_baseline"]["accuracy"] == 0.5


def test_exclusion_option_drops_only_the_excluded_recordings_from_the_scored_sets(tmp_path):
    """The 8 SIB-Fleurs recordings over 30 s leave every reported set; predictions do not change."""
    import csv
    import json
    from research.m2 import freeze, gold_gate

    excluded = frozenset(r["recording_id"] for r in csv.DictReader(
        (freeze.OUT / "excluded_over_30s.csv").open(encoding="utf-8", newline="")))
    assert len(excluded) == 8
    gold_gate.main(excluded, tmp_path)
    new = json.loads((tmp_path / "gold_gate.json").read_text(encoding="utf-8"))
    old = json.loads((gold_gate.OUT / "gold_gate.json").read_text(encoding="utf-8"))
    assert new["excluded_recordings"] == sorted(excluded) and "excluded_recordings" not in old
    for kind in ("char", "word"):
        assert new["results"][kind]["sib_fleurs_bn/primary_folds/full"]["recordings"] == 2004
        assert old["results"][kind]["sib_fleurs_bn/primary_folds/full"]["recordings"] == 2012
        assert new["results"][kind]["banglamuse/primary_folds/full"] == old["results"][kind]["banglamuse/primary_folds/full"]
    rows = {(r["dataset"], r["run"], r["recording_id"]): (r["pred_char"], r["pred_word"])
            for r in csv.DictReader((tmp_path / "gold_gate_predictions.csv").open(encoding="utf-8", newline=""))}
    base = {(r["dataset"], r["run"], r["recording_id"]): (r["pred_char"], r["pred_word"])
            for r in csv.DictReader((gold_gate.OUT / "gold_gate_predictions.csv").open(encoding="utf-8", newline=""))}
    assert rows == base
