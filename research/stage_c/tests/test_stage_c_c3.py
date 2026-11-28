"""C3/C4: chunker, aggregation, heads/masked loss, calibration, thresholds and Not sure, evaluation
metrics on hand-checked fixtures, bootstrap reproducibility, splits and the C2 gold reader."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import torch

from research.stage_c import aggregate as agg
from research.stage_c import c3lib
from research.stage_c import calibrate as cal
from research.stage_c import chunker as ck
from research.stage_c import evaluate as ev
from research.stage_c import heads as hd
from research.stage_c import make_splits as ms
from research.stage_c import thresholds as th

K = 16


# ============================================================================ chunker

class WordTokenizer:
    """Tiny stand-in for a HF tokenizer: one id per whitespace word (punctuation stays attached)."""
    cls_token_id, sep_token_id, pad_token_id = 0, 2, 1

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(self, text, add_special_tokens=False, verbose=False):
        return {"input_ids": [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in text.split()]}


def test_normalise_removes_punctuation_keeps_words_case_and_joiners():
    assert ck.normalise("Hello, world! It's -- fine.") == "Hello world Its fine"
    assert ck.normalise("আমি ভাত খাই। তুমি?") == "আমি ভাত খাই তুমি"
    assert ck.normalise("র‍য‌ক") == "র‍য‌ক"        # ZWJ / ZWNJ kept
    assert ck.normalise(None) == "" and ck.normalise("  \n\t ") == ""


@pytest.mark.parametrize("n,W,S", [(0, 8, 2), (5, 8, 2), (8, 8, 2), (9, 8, 2), (30, 8, 2), (100, 128, 32)])
def test_windows_cover_every_token_with_overlap_s(n, W, S):
    spans = ck.window_starts(n, W, S)
    if n == 0:
        assert spans == []
        return
    covered = set()
    for a, b in spans:
        assert 0 < b - a <= W
        covered.update(range(a, b))
    assert covered == set(range(n)) and spans[-1][1] == n
    for (a1, _), (a2, _) in zip(spans, spans[1:]):
        assert a2 - a1 == W - S                                   # stride W - S, overlap S


def test_chunks_identical_for_punctuated_and_unpunctuated_text():
    tok = WordTokenizer()
    spec = ck.ChunkSpec(W=8, S=2, W_eff=8, prefix_ids=(5, 6), cls_id=0, sep_id=2, max_doc_tokens=None)
    words = [f"w{i}" for i in range(40)]
    plain = " ".join(words)
    punct = ", ".join(words[:10]) + ". " + "! ".join(words[10:25]) + "?\n\n" + "; ".join(words[25:]) + "।"
    a = ck.chunk_ids(tok, plain, spec)
    b = ck.chunk_ids(tok, punct, spec)
    assert a == b and len(a) == len(ck.window_starts(40, 8, 2))
    assert ck.chunk_ids(tok, plain, spec) == a                   # deterministic
    assert ck.model_input(a[0], spec) == [0, 5, 6, *a[0], 2]


def _real_tokenizer():
    if os.environ.get("C3_SKIP_HF"):
        return None
    try:
        from transformers import AutoTokenizer
        cfg = c3lib.load_config()
        return AutoTokenizer.from_pretrained(cfg["encoder"]["model_id"], revision=cfg["encoder"]["revision"],
                                             local_files_only=True)
    except Exception:
        return None


def test_real_tokenizer_chunks_punctuation_independent_and_w512_capped():
    tok = _real_tokenizer()
    if tok is None:
        pytest.skip("e5 tokenizer not in the local HF cache")
    cfg = c3lib.load_config()
    enc = cfg["encoder"]
    ref = ("The minister said, on Monday, that prices would fall. Farmers disagreed! " * 30
           + "আজ ঢাকায় বৃষ্টি হয়েছে। কাল আবার হবে? " * 20)
    asr = ref.replace(",", "").replace(".", "").replace("!", "").replace("।", "").replace("?", "")
    for W in enc["windows"]:
        spec = ck.make_spec(tok, W, enc["prefix"], enc["max_input_tokens"], enc["overlap_ratio"], enc["max_doc_tokens"])
        assert spec.S == W // 4
        assert spec.W_eff + len(spec.prefix_ids) + 2 <= enc["max_input_tokens"]
        assert ck.chunk_ids(tok, ref, spec) == ck.chunk_ids(tok, asr, spec)
    assert ck.make_spec(tok, 512, "query: ", 512).W_eff < 512


# ============================================================================ aggregation

def test_e1_is_token_length_weighted_mean_and_empty_doc_is_zero():
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    doc_ptr = np.array([0, 2, 2, 3])                              # doc0: 2 chunks, doc1: empty, doc2: 1 chunk
    chunk_len = np.array([3, 1, 5])
    out = agg.e1(emb, doc_ptr, chunk_len)
    np.testing.assert_allclose(out[0], [0.75, 0.25])
    np.testing.assert_allclose(out[1], [0.0, 0.0])
    np.testing.assert_allclose(out[2], [2.0, 2.0])
    w = agg.chunk_weights(doc_ptr, chunk_len)
    np.testing.assert_allclose(w, [0.75, 0.25, 1.0])
    np.testing.assert_array_equal(agg.chunk_doc_index(doc_ptr), [0, 0, 2])


def test_empty_documents_get_zero_probabilities_and_not_sure():
    raw = {"main": np.full((2, K), 0.7)}
    out = agg.zero_empty(raw, np.array([0, 2, 2]))                 # doc 1 has no chunks
    assert (out["main"][1] == 0).all() and (out["main"][0] == 0.7).all()
    res = th.apply_post(out, _post_sigmoid(0.5))
    assert res["primary"].tolist()[1] == -1 and not res["pred"][1].any()


def test_e2_averages_chunk_probabilities_not_embeddings():
    probs = np.array([[0.9, 0.1], [0.1, 0.9]])
    out = agg.e2(probs, np.array([0, 2]), np.array([1, 3]))
    np.testing.assert_allclose(out[0], [0.3, 0.7])


# ============================================================================ heads / masked loss

def test_masked_bce_ignores_masked_cells():
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    mask = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    w = torch.ones(2)
    z1 = torch.tensor([[2.0, 5.0], [-9.0, 1.0]])
    z2 = torch.tensor([[2.0, -7.0], [3.0, 1.0]])                # differs only on masked cells
    assert torch.isclose(hd.masked_bce(z1, y, mask, w), hd.masked_bce(z2, y, mask, w))
    full = hd.masked_bce(z1, y, torch.ones_like(y), w)
    assert not torch.isclose(full, hd.masked_bce(z1, y, mask, w))


def _toy(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    lab = (X[:, 0] > 0).astype(int)                               # topic 0 if x0 > 0 else topic 1
    y = np.full((n, K), -1, np.int8)
    y[np.arange(n), lab] = 1
    return X, y, lab


CFG_H = {"epochs": 30, "lr": 0.05, "weight_decay": 0.0, "batch_size": 64}


def test_objective_a_learns_and_untrained_labels_output_zero():
    X, y, lab = _toy()
    h = hd.train_objective("A", X, y, CFG_H, seed=1)["main"]
    P = h.probs(X)
    assert P.shape == (len(X), K) and (P[:, 2:] == 0).all()
    assert ((P[:, 0] > P[:, 1]) == (lab == 0)).mean() > 0.95


def test_objective_b_without_negatives_sees_positives_only():
    X, y, _ = _toy()
    h = hd.train_objective("B", X, y, CFG_H, seed=1)["main"]
    assert h.info["known_negative_cells"] == 0
    assert (h.probs(X)[:, :2] > 0.5).mean() > 0.8                 # no negatives -> mostly says yes to every label


def test_objective_d_softmax_primary_and_provisional_secondary():
    X, y, lab = _toy()
    heads = hd.train_objective("D", X, y, CFG_H, seed=1)
    P = heads["primary"].probs(X)
    np.testing.assert_allclose(P.sum(1), 1.0, rtol=1e-5)
    assert (P[:, 2:] == 0).all() and (P.argmax(1) == lab).mean() > 0.95
    assert heads["secondary"].info["provisional"] is True


def test_other_is_never_a_training_column():
    X, y, _ = _toy()
    with pytest.raises(ValueError):
        hd.train_objective("A", X, np.hstack([y, np.ones((len(y), 1), np.int8)]), CFG_H, seed=1)


def test_head_roundtrip_gives_identical_probabilities(tmp_path):
    X, y, _ = _toy()
    heads = hd.train_objective("D", X, y, CFG_H, seed=1)
    blob = {}
    for n, h in heads.items():
        blob.update(h.to_dict(n))
    np.savez(tmp_path / "h.npz", **blob)
    z = dict(np.load(tmp_path / "h.npz"))
    for n, h in heads.items():
        np.testing.assert_array_equal(hd.LinearHead.from_dict(z, n).probs(X), h.probs(X))


# ============================================================================ calibration

def test_temperature_scaling_recovers_known_temperature():
    rng = np.random.default_rng(0)
    n, k = 4000, 4
    true_logits = rng.normal(scale=2.0, size=(n, k))
    p_true = np.exp(true_logits) / np.exp(true_logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=p) for p in p_true])
    over = np.exp(true_logits * 3) / np.exp(true_logits * 3).sum(1, keepdims=True)   # overconfident x3
    fit = cal.temperature_fit(over, np.eye(k)[y])
    assert 2.5 < fit["T"] < 3.5
    calibrated = cal.temperature_apply(over, fit)
    assert cal.ece(calibrated.max(1), (calibrated.argmax(1) == y)) < cal.ece(over.max(1), (over.argmax(1) == y))


def test_platt_fixes_a_shifted_sigmoid_and_keeps_untrained_at_zero():
    rng = np.random.default_rng(1)
    z = rng.normal(size=5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-z))).astype(int)
    shifted = 1 / (1 + np.exp(-(z + 2.0)))
    P = np.c_[shifted, np.zeros(5000)]
    fit = cal.platt_fit(P, np.c_[y, np.zeros(5000)], np.array([True, False]))
    assert abs(fit["b"][0] + 2.0) < 0.3 and abs(fit["a"][0] - 1.0) < 0.2
    out = cal.platt_apply(P, fit)
    assert (out[:, 1] == 0).all()
    assert cal.ece(out[:, 0], y) < cal.ece(shifted, y)


def test_ece_and_brier_by_hand():
    p = np.array([0.1, 0.1, 0.9, 0.9])
    y = np.array([0, 0, 1, 0])
    # bins: {0.1, 0.1} conf 0.1 freq 0 -> gap 0.1; {0.9, 0.9} conf 0.9 freq 0.5 -> gap 0.4
    assert cal.ece(p, y, bins=10) == pytest.approx((2 * 0.1 + 2 * 0.4) / 4)
    assert cal.brier(p, y) == pytest.approx((0.01 + 0.01 + 0.01 + 0.81) / 4)
    tab = cal.reliability_table(p, y, bins=10)
    assert sum(r["n"] for r in tab) == 4


# ============================================================================ thresholds / Not sure

def test_best_threshold_by_hand():
    s = np.array([0.9, 0.8, 0.3, 0.2])
    y = np.array([1, 1, 0, 1])
    t, f = th.best_threshold(s, y, np.array([0.1, 0.25, 0.5, 0.85]))
    # t=0.1: tp3 fp1 -> 6/7=0.857; 0.25: tp2 fp1 fn1 -> 4/6; 0.5: tp2 fn1 -> 0.8; 0.85: 2/4
    assert t == 0.1 and f == pytest.approx(6 / 7)


def test_global_fallback_for_labels_with_few_dev_positives():
    rng = np.random.default_rng(0)
    S = rng.random((200, K))
    Y = np.zeros((200, K), int)
    Y[:, 0] = S[:, 0] > 0.7                                       # plenty of positives
    Y[:3, 1] = 1                                                  # 3 positives: fallback
    active = np.zeros(K, bool)
    active[:2] = True
    t, status = th.tune_thresholds(S, Y, active, th.grid(), min_pos=10)
    assert status[0] == "per-label" and status[1] == "global fallback" and status[2] == "untrained"
    assert t[1] == t[0] and t[2] == th.NEVER


def _post_sigmoid(t):
    return {"max_labels": 3, "cal_main": {"kind": "platt", "a": np.ones(K), "b": np.zeros(K)},
            "t_main": np.full(K, t)}


def test_not_sure_when_no_label_passes_and_cap_of_three_labels():
    P = np.zeros((2, K))
    P[0, :5] = [0.9, 0.8, 0.7, 0.6, 0.55]                         # 5 pass, keep top 3
    P[1, :2] = [0.3, 0.2]                                         # none pass
    res = th.apply_post({"main": P}, _post_sigmoid(0.5))
    assert res["primary"].tolist() == [0, -1]
    assert np.flatnonzero(res["pred"][0]).tolist() == [0, 1, 2]
    assert not res["pred"][1].any()


def test_objective_d_union_and_primary_from_softmax():
    Ps = np.zeros((1, K))
    Ps[0, :3] = [0.6, 0.3, 0.1]
    Pc = np.zeros((1, K))
    Pc[0, 4] = 0.9
    post = {"max_labels": 3, "cal_primary": {"kind": "temperature", "T": 1.0},
            "cal_secondary": {"kind": "platt", "a": np.ones(K), "b": np.zeros(K)},
            "t_primary": np.full(K, 0.5), "t_secondary": np.full(K, 0.8)}
    res = th.apply_post({"primary": Ps, "secondary": Pc}, post)
    assert res["primary"][0] == 0 and np.flatnonzero(res["pred"][0]).tolist() == [0, 4]


# ============================================================================ evaluation

def test_wilson_interval_known_values():
    lo, hi = ev.wilson(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert ev.wilson(0, 0) == (None, None)


def test_average_precision_by_hand():
    assert ev.average_precision(np.array([0.9, 0.8, 0.7]), np.array([1, 0, 1]))[0] == pytest.approx((1 + 2 / 3) / 2)


def _fixture():
    """6 items, 3 used topics. Hand-checked: label0 tp2 fp1 fn0; label1 tp1 fp0 fn1; label2 support 1."""
    Y = np.zeros((6, K), int)
    Y[[0, 1], 0] = 1
    Y[[2, 3], 1] = 1
    Y[4, 2] = 1
    P = np.zeros((6, K), bool)
    P[[0, 1, 5], 0] = True
    P[2, 1] = True
    S = P.astype(float) * 0.9 + 0.01
    S[3, 1] = 0.5
    primary = np.where(P.any(1), P.argmax(1), -1)
    return Y, S, P, primary


def test_point_metrics_on_hand_checked_fixture():
    Y, S, P, primary = _fixture()
    evaluable = Y.sum(0) >= 2                                     # m_lang = 2: labels 0 and 1
    m = ev.point_metrics(Y, S, P, primary, np.zeros(6, bool), evaluable)
    f0, f1 = 2 * 2 / (2 * 2 + 1 + 0), 2 * 1 / (2 * 1 + 0 + 1)
    assert m["n_evaluable_labels"] == 2
    assert m["macro_f1"] == pytest.approx((f0 + f1) / 2)
    assert m["micro_f1"] == pytest.approx(2 * 3 / (2 * 3 + 1 + 1))
    assert m["per_label"][c3lib.TOPICS[2]]["evaluable"] is False and "f1" not in m["per_label"][c3lib.TOPICS[2]]
    # P@1 over the 5 items with a positive: items 0,1,2,3 hit (item 3: label1 scores 0.5 > 0.01), item 4 misses
    assert m["precision_at_1"] == pytest.approx(4 / 5)
    assert m["coverage"] == pytest.approx(4 / 6)
    assert m["per_label"][c3lib.TOPICS[0]]["precision"] == pytest.approx(2 / 3)


def test_bootstrap_is_reproducible_and_paired():
    Y, S, P, primary = _fixture()
    cl = np.array(["a", "a", "b", "c", "d", "e"])
    ev_mask = Y.sum(0) >= 1
    c1, W1 = ev.resample_weights(cl, 200, 20261127)
    c2, W2 = ev.resample_weights(cl, 200, 20261127)
    np.testing.assert_array_equal(W1, W2)
    assert (W1.sum(1) == len(np.unique(cl))).all()                # clusters, not items, are resampled
    b1 = ev.boot_metrics(Y, S, P, ev_mask, c1, W1)
    b2 = ev.boot_metrics(Y, S, P, ev_mask, c2, W2)
    np.testing.assert_array_equal(b1["macro_f1"], b2["macro_f1"])
    np.testing.assert_allclose(b1["map"], b2["map"])
    same = b1["macro_f1"] - b2["macro_f1"]
    assert ev.three_outcome(*ev.interval(same)) == "insufficient evidence"
    assert ev.three_outcome(0.01, 0.2) == "better" and ev.three_outcome(-0.3, -0.01) == "worse"


def test_weighted_average_precision_matches_duplicated_items():
    s = np.array([0.9, 0.6, 0.4, 0.2])
    y = np.array([1, 0, 1, 1])
    w = np.array([[2, 1, 0, 1]])
    dup_s, dup_y = np.repeat(s, w[0]), np.repeat(y, w[0])
    assert ev.average_precision(s, y, w)[0] == pytest.approx(ev.average_precision(dup_s, dup_y)[0])


def test_evaluate_language_marks_not_evaluable_and_compares():
    Y, S, P, primary = _fixture()
    es = ev.EvalSet("t", [str(i) for i in range(6)], np.array(["en"] * 6), Y.astype(np.int8), np.zeros(6, bool),
                    np.array(list("aabcde")))
    cfg = {"evaluation": {"m_lang": 2, "bootstrap_resamples": 100, "bootstrap_seed": 1, "ece_bins": 10}}
    preds = {"base": {"scores": S, "pred": P, "primary": primary},
             "cand": {"scores": S, "pred": P, "primary": primary}}
    r = ev.evaluate_language(es, "en", preds, cfg, comparator="base")
    assert set(r["not_evaluable_labels"]) == set(c3lib.TOPICS[2:])
    assert r["paired"]["cand"]["delta_macro_f1"] == 0.0
    assert r["paired"]["cand"]["outcome"] == "insufficient evidence"


def test_c2_gold_reader(tmp_path):
    cols = open(c3lib.HERE / "annotation_template.csv", encoding="utf-8").readline().strip().split(",")
    rows = [
        {"item_id": "v1", "language": "bn", "primary_topic": "sports", "secondary_topic_1": "economy", "channel_id_hash": "c1"},
        {"item_id": "v2", "language": "en", "primary_topic": "other", "channel_id_hash": "c2"},
        {"item_id": "v3", "language": "en", "primary_topic": "politics", "topic_could_not_tell": "yes", "channel_id_hash": "c3"},
        {"item_id": "v4", "language": "code-mixed", "primary_topic": "religion", "channel_id_hash": ""},
    ]
    df = pd.DataFrame([{c: r.get(c, "") for c in cols} | {"split": "dev", "tier": "A", "text_gold": f"text {r['item_id']}",
                                                          "text_asr": f"asr {r['item_id']}"} for r in rows])
    path = tmp_path / "gold.csv"
    df.to_csv(path, index=False)
    es = ev.c2_set(path, "dev", "asr")
    assert es.item_ids == ["v1", "v2", "v4"]                     # sorted by lang: bn, en, mixed
    assert es.info["excluded_could_not_tell"] == 1
    assert es.Y[0, c3lib.TOPIC_INDEX["sports"]] == 1 and es.Y[0, c3lib.TOPIC_INDEX["economy"]] == 1
    assert es.Y[0].sum() == 2 and (es.Y[0] != -1).all()           # fully annotated: 0, never unknown
    assert es.other.tolist() == [False, True, False] and es.Y[1].sum() == 0
    assert es.cluster[2] == "v4" and es.texts[0] == "asr v1"


# ============================================================================ splits

def test_hash_split_is_deterministic_and_close_to_ratios():
    r = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = [ms.hash_split(7, "src", str(i), r) for i in range(5000)]
    assert a == [ms.hash_split(7, "src", str(i), r) for i in range(5000)]
    share = pd.Series(a).value_counts(normalize=True)
    assert abs(share["train"] - 0.8) < 0.02 and abs(share["val"] - 0.1) < 0.02


def test_grouped_assignment_keeps_groups_whole_and_balanced():
    sizes = {f"g{i}": 10 + (i * 7) % 50 for i in range(60)}
    a = ms.grouped_assignment(sizes, {"train": 0.8, "val": 0.1, "test": 0.1}, 3)
    assert set(a) == set(sizes)
    tot = sum(sizes.values())
    share = {s: sum(v for g, v in sizes.items() if a[g] == s) / tot for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.8) < 0.05 and abs(share["val"] - 0.1) < 0.05


def test_capped_selection_respects_cap_per_label():
    df = pd.DataFrame({"item_id": [str(i) for i in range(100)],
                       "label_list": [["a"] if i < 70 else ["b"] for i in range(100)]})
    sel = ms.capped_selection(df, 20, 5, "t")
    picked = df[sel]
    assert (picked["label_list"].str[0] == "a").sum() == 20 and (picked["label_list"].str[0] == "b").sum() == 20
    np.testing.assert_array_equal(sel, ms.capped_selection(df, 20, 5, "t"))


# ============================================================================ Kaggle notebook

def test_kaggle_notebook_is_generated_from_source_and_compiles(tmp_path):
    import json

    from research.stage_c import kaggle_bundle as kb
    fresh = json.loads(kb.write_notebook(tmp_path / "nb.ipynb").read_text(encoding="utf-8"))
    committed = json.loads(kb.NOTEBOOK.read_text(encoding="utf-8"))
    src = lambda nb: ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert src(fresh) == src(committed), "run: python -m research.stage_c.kaggle_bundle --write-notebook"
    for cell in kb.NOTEBOOK_CELLS:
        compile(cell, "<notebook cell>", "exec")
    joined = "\n".join(kb.NOTEBOOK_CELLS)
    for check in ("input_fingerprint", "prefix_ids", "probe_cosine", "pip', 'install'", "version pin failed"):
        assert check in joined, check
    assert joined.index("pip', 'install'") < joined.index("import torch, transformers")   # pin before import


# ============================================================================ predict

def _any_bundle():
    for cfg_name in ("c3_config.yaml", "c3_config_local500.yaml"):
        cfg = c3lib.load_config(c3lib.HERE / cfg_name)
        d = c3lib.REPO / cfg["paths"]["work"] / "models" / "selected"
        if (d / "meta.json").exists():
            return d
    return None


def test_predict_topics_schema_and_punctuation_independence():
    bundle = _any_bundle()
    if bundle is None or os.environ.get("C3_SKIP_HF"):
        pytest.skip("no selected bundle on this machine (run run_c3 first)")
    from research.stage_c.predict import predict_topics
    ref = "The cricket board met on Monday. Players, coaches and fans discussed the new season! " * 10
    asr = ref.replace(".", "").replace(",", "").replace("!", "")
    a = predict_topics([ref, asr, ""], "en", bundle)
    assert a[0]["probabilities"] == a[1]["probabilities"] and a[0]["labels"] == a[1]["labels"]
    assert set(a[0]["probabilities"]) == set(c3lib.TOPICS) and "other" not in a[0]["probabilities"]
    assert len(a[0]["labels"]) <= 3 and (a[0]["primary_topic"] is None) == a[0]["not_sure"]
    assert a[0]["primary_topic"] in (None, *a[0]["labels"][:1])
    assert a[2]["not_sure"] is True and a[2]["labels"] == []                  # empty text -> Not sure
    for k in ("model_version", "taxonomy_version", "encoder", "calibration", "provisional"):
        assert k in a[0]
    assert predict_topics([ref], "mixed", bundle)[0]["calibration"] == "pooled"


# ============================================================================ export bundle

def test_export_bundle_reproduces_the_heads_and_stays_small(tmp_path):
    bundle = _any_bundle()
    if bundle is None:
        pytest.skip("no selected bundle on this machine (run run_c3 first)")
    import json

    from research.stage_c import export_bundle as eb
    cfg_name = "c3_config.yaml" if "c3_local500" not in str(bundle) else "c3_config_local500.yaml"
    out = eb.export(c3lib.load_config(c3lib.HERE / cfg_name), tmp_path / "content_v1")
    assert {p.name for p in out.iterdir()} == {"heads.json", "post.json", "meta.json", "taxonomy_v1.yaml", "README.md"}
    assert all(p.stat().st_size < 1_000_000 for p in out.iterdir())
    z = dict(np.load(bundle / "heads.npz", allow_pickle=False))
    X = np.random.default_rng(0).normal(size=(5, 384)).astype(np.float32)
    for name, h in json.loads((out / "heads.json").read_text(encoding="utf-8")).items():
        ref = hd.LinearHead.from_dict(z, name)
        got = hd.LinearHead(h["kind"], np.asarray(h["mean"], np.float32), np.asarray(h["std"], np.float32),
                            np.asarray(h["W"], np.float32), np.asarray(h["b"], np.float32), np.asarray(h["trained"], bool))
        np.testing.assert_array_equal(got.probs(X), ref.probs(X))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["encoder"]["revision"] == c3lib.load_config()["encoder"]["revision"] and len(meta["topics"]) == 16
    assert "NELA" in (out / "README.md").read_text(encoding="utf-8")
