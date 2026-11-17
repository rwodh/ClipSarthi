"""P3: downstream classification on gold versus ASR transcripts, exactly as in P3_SPEC.md (frozen at 3a7394c).

    python -m research.m2.p3                 # the four week-1 systems
    python -m research.m2.p3 --systems all   # adds whisper-large-v3 (week 2); computes rho

CPU only. Nothing is written unless every stop condition of spec section 9 passes. No result here
is a model ranking or an average over systems; whisper-base is a separate failure-floor row.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from research.m2 import freeze_record, fullrun as fr, fullrun_local as fl, gold_gate as gg, m2_common as mc, p3_cnn, pilot

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "research" / "outputs" / "m2" / "p1"
P2FULL = ROOT / "research" / "outputs" / "m2" / "p2_full"
GOLD_EXCL = ROOT / "research" / "outputs" / "m2" / "gold_gate" / "excluding_over_30s"
SPEC = ROOT / "research" / "m2" / "P3_SPEC.md"
OUT = ROOT / "research" / "outputs" / "m2" / "p3"

SPEC_COMMIT = "3a7394c"
AMENDMENT2_COMMIT = "bc8df01"                  # P3_SPEC.md section 10, approved and frozen 18 November 2026
SEED = 20261118
N_BOOT = 5000
TFIDF_KINDS = ("char", "word")                   # fitted by fit_predict, unchanged by amendment 2
KINDS = TFIDF_KINDS + ("cnn",)                  # amendment 2 (spec 10): the character-level CNN is the third classifier
BM, SIB = fr.BM, fr.SIB
ENTERTAINMENT = "entertainment"

PINNED = {   # SHA-256; raw bytes or LF-normalised (the working copy may carry CRLF on Windows)
    "manifest": ("125709ed3cc514d49a4f22d74c2ff9d9eb940934cb81caa2971046379ce97b71", P1 / "manifest.csv"),
    "folds": ("6d818bc936ed97339f394a166d46a6e3f15bed8765b0bce7a98e2c4f33a52a40", P1 / "folds.csv"),
    "folds_neardup": ("c74f73f612894246427533e6524b3bb120856f35909b0cb79d4146aa23800f20", P1 / "folds_neardup_sensitivity.csv"),
    "excluded": ("fa06693265cf43b6618014b9f23a24ba33275dfd42f6ebf97ec1bd6df8f66f31", P1 / "excluded_over_30s.csv"),
    "decision": ("d219f6a96c6440bc409a25f22ba20297cdb509b0b832d07e6494bacee161c236",
                 P2FULL / "confirmation" / "decoding_decision.json"),
}

# ----------------------------------------------------------------------------- systems
_UNV = "Unverified (web-scale data; no dataset or split named)"
_PRE = "Not possible (revision predates the dataset)"
SYSTEMS = [
    {"key": "whisper-base", "model": "openai/whisper-base", "label": "whisper-base (greedy)", "role": "failure_floor",
     "tags": ["t1_base"], "training": "680k h from the internet; no dataset named", "fleurs": _UNV, "banglamuse": _PRE,
     "note": "failure floor: no Bengali script under forced bn; outside every fit, ranking and average"},
    {"key": "whisper-large-v3-turbo", "model": "openai/whisper-large-v3-turbo", "label": "turbo (greedy)", "role": "system",
     "tags": ["t2_turbo"], "training": "No information provided (pruned, fine-tuned large-v3)", "fleurs": _UNV, "banglamuse": _PRE,
     "note": "greedy decoding; no beam5 run (limitation, decision 14)"},
    {"key": "xls-r-300m-bengali", "model": "arijitx/wav2vec2-xls-r-300m-bengali", "label": "XLS-R 300m Bengali (CTC)", "role": "system",
     "tags": ["t3_xlsr"], "training": "OpenSLR 53, first 95 %; base pretrained on 436k h unlabelled speech",
     "fleurs": "Not named on either card", "banglamuse": _PRE, "note": ""},
    {"key": "BanglaASR", "model": "bangla-speech-processing/BanglaASR", "label": "BanglaASR (greedy)", "role": "system",
     "tags": ["t4_banglaasr"], "training": "Common Voice Bangla 40k train / 7k validation; Whisper-small base unverified",
     "fleurs": "Not named; Whisper-small base unverified", "banglamuse": _PRE, "note": ""},
    {"key": "whisper-large-v3", "model": "openai/whisper-large-v3", "label": "whisper-large-v3 (beam5)", "role": "system",
     "tags": ["t5_lv3_banglamuse", "t5_lv3_sib"], "training": "1M h weakly + 4M h pseudo-labelled; no dataset named",
     "fleurs": _UNV, "banglamuse": _PRE, "note": "week 2"},
]
WEEK1 = ["whisper-base", "whisper-large-v3-turbo", "xls-r-300m-bengali", "BanglaASR"]

# ------------------------------------------------------------------------------ scopes
RUNS = [
    {"name": "banglamuse/primary_folds", "dataset": BM, "run": "primary_folds", "fold_key": "fold", "group_key": "group_id"},
    {"name": "banglamuse/neardup_merged_folds", "dataset": BM, "run": "neardup_merged_folds",
     "fold_key": "neardup_fold", "group_key": "neardup_group_id"},
    {"name": "sib_fleurs_bn/primary_folds", "dataset": SIB, "run": "primary_folds", "fold_key": "fold", "group_key": "group_id"},
]
SCOPES = [   # id, run name, which recordings, key of the gold gate result
    {"id": "banglamuse_published", "run": "banglamuse/primary_folds", "clean_only": False,
     "gate": "banglamuse/primary_folds/full", "primary": True},
    {"id": "banglamuse_neardup", "run": "banglamuse/neardup_merged_folds", "clean_only": False,
     "gate": "banglamuse/neardup_merged_folds/full", "primary": False},
    {"id": "sib_full", "run": "sib_fleurs_bn/primary_folds", "clean_only": False,
     "gate": "sib_fleurs_bn/primary_folds/full", "primary": True},
    {"id": "sib_clean", "run": "sib_fleurs_bn/primary_folds", "clean_only": True,
     "gate": "sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test", "primary": False},
]
BINS = [("0", lambda w: w == 0), ("(0,0.2]", lambda w: 0 < w <= 0.2), ("(0.2,0.4]", lambda w: 0.2 < w <= 0.4),
        ("(0.4,0.7]", lambda w: 0.4 < w <= 0.7), ("(0.7,1.0]", lambda w: 0.7 < w <= 1.0), (">1.0", lambda w: w > 1.0)]

CNN_OUTPUT_FILES = ["p3_t3b_cnn_vs_char.csv", "p3_t8_cnn_gold_sanity.csv", "p3_cnn_seed_predictions.csv", "p3_cnn_training_log.csv"]
OUTPUT_FILES = ["P3_REPORT.md", "p3_results.json", "p3_predictions.csv", "p3_t1_gold.csv", "p3_t2_drop.csv",
                "p3_t3_char_vs_word.csv", "p3_t4_entertainment.csv", "p3_t5_per_class.csv", "p3_t6_neardup.csv",
                "p3_t7_wer_vs_drop.csv", "p3_fig1_drop_forest.png", "p3_fig2_wer_vs_drop.png",
                "p3_fig3_per_class_sib.png", "p3_x1_flip_by_wer.csv"]


Stop = p3_cnn.Stop                               # a stop condition of spec section 9 or 10: nothing is reported


# ============================================================================ inputs and checks
def _hashes(path: Path) -> tuple[str, str]:
    b = Path(path).read_bytes()
    return hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def check_frozen_inputs(pinned: dict = PINNED) -> dict:
    """Spec 9, first condition: every frozen input has its hash; the normaliser and parser match the freeze record."""
    bad, got = [], {}
    for name, (expected, path) in pinned.items():
        raw, lf = _hashes(path)
        got[name] = expected if expected in (raw, lf) else raw
        if expected not in (raw, lf):
            bad.append(f"{name}: {path.name} is {raw}, frozen {expected}")
    problems = freeze_record.verify()
    if problems:
        bad += [f"freeze record: {p}" for p in problems]
    if bad:
        raise Stop("a frozen input differs:\n  " + "\n  ".join(bad))
    return got


def read_csv(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_inputs() -> dict:
    manifest = read_csv(P1 / "manifest.csv")
    sens = {r["sentence_id"]: r for r in read_csv(P1 / "folds_neardup_sensitivity.csv")}
    excluded = set(fr.read_ids(P1 / "excluded_over_30s.csv"))
    reported = [r for r in manifest if int(r["asr_dev"]) == 0 and r["recording_id"] not in excluded]
    sentences = {BM: {}, SIB: {}}
    for r in manifest:                                    # manifest order, as in gold_gate.main
        d = sentences[r["dataset"]]
        s = d.setdefault(r["sentence_id"], {"sentence_id": r["sentence_id"], "reference": r["reference"], "label": r["label"],
                                            "fold": r["fold"], "group_id": r["group_id"], "asr_dev": int(r["asr_dev"])})
        if (s["reference"], s["label"], s["fold"]) != (r["reference"], r["label"], r["fold"]):
            raise Stop(f"{r['sentence_id']}: recordings of one sentence disagree on reference, label or fold")
    for sid, s in sentences[BM].items():
        s["neardup_fold"], s["neardup_group_id"] = sens[sid]["neardup_fold"], sens[sid]["neardup_group_id"]
    return {"manifest": manifest, "excluded": excluded, "reported": reported,
            "sentences": {d: list(v.values()) for d, v in sentences.items()}}


def load_system(spec: dict, decision: dict, manifest: list[dict]) -> dict:
    """recording_id -> hypothesis for one system. Spec 9: exactly one hypothesis per reported recording,
    decoded with the config of the decision file; otherwise Stop."""
    records, files = [], {}
    for tag in spec["tags"]:
        path = P2FULL / tag / fr.results_name(tag)
        if not path.exists():
            raise Stop(f"{spec['key']}: {path} is missing")
        recs = fl._load_jsonl(path)
        ver = fl.verify_outputs(recs, tag, manifest, decision["decoding"])
        if not ver["ok"]:
            raise Stop(f"{spec['key']}/{tag}: results fail verification: missing {len(ver['missing'])}, "
                       f"duplicates {len(ver['duplicates'])}, unexpected {len(ver['unexpected'])}, "
                       f"asr_dev {ver['asr_dev_records']}, excluded {ver['excluded_records']}")
        want = decision["decoding"][spec["model"]]
        if any(r["model"] != spec["model"] or r["config"] != want for r in recs):
            raise Stop(f"{spec['key']}/{tag}: records are not all {spec['model']} / {want}")
        records += recs
        files[tag] = _hashes(path)[0]
    return {"hyp": {r["recording_id"]: r["hypothesis"] for r in records}, "files": files, "n": len(records)}


def check_system_coverage(name: str, hyp: dict, reported_ids: set) -> None:
    if set(hyp) != reported_ids:
        raise Stop(f"{name}: hypotheses cover {len(set(hyp) & reported_ids)} of {len(reported_ids)} reported recordings, "
                   f"{len(set(hyp) - reported_ids)} extra")


# ============================================================================== predictions
def norm(text) -> str:
    return mc.normalise(text, "strict")


def fit_predict(sentences: list[dict], run: dict, recs: list[dict], hyps: dict) -> tuple[dict, dict]:
    """One model per (fold, classifier), trained on the sentences of the other folds, all of them (asr_dev included),
    gold transcripts only. Returns gold[kind][sentence_id] and asr[kind][system][recording_id].

    gold covers every sentence of the held-out fold (as in the gold gate); asr only the reported recordings."""
    fold_key = run["fold_key"]
    texts = {s["sentence_id"]: norm(s["reference"]) for s in sentences}
    sent_fold = {s["sentence_id"]: s[fold_key] for s in sentences}
    gold = {k: {} for k in TFIDF_KINDS}
    asr = {k: {name: {} for name in hyps} for k in TFIDF_KINDS}
    for fold in sorted({s[fold_key] for s in sentences}):
        train = [s for s in sentences if s[fold_key] != fold]
        test = [s for s in sentences if s[fold_key] == fold]
        rec_fold = [r for r in recs if sent_fold[r["sentence_id"]] == fold]
        for kind in TFIDF_KINDS:
            model = gg.make_model(kind).fit([texts[s["sentence_id"]] for s in train], [s["label"] for s in train])
            for s, p in zip(test, model.predict([texts[s["sentence_id"]] for s in test])):
                gold[kind][s["sentence_id"]] = str(p)
            for name, h in hyps.items():
                if rec_fold:
                    preds = model.predict([norm(h[r["recording_id"]]) for r in rec_fold])
                    for r, p in zip(rec_fold, preds):
                        asr[kind][name][r["recording_id"]] = str(p)
    return gold, asr


# ============================================================================ metrics
def draw_counts(n_groups: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Resample counts per group, (n_boot, n_groups). The same sequence as gold_gate.cluster_bootstrap for the
    same seed, and it depends only on (n_groups, n_boot, seed): adding a system cannot change a draw."""
    rng = np.random.default_rng(seed)
    out, done = [], 0
    while done < n_boot:
        b = min(1000, n_boot - done)
        out.append(rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=b).astype(np.float64))
        done += b
    return np.concatenate(out)


def macro_excluding(conf: np.ndarray, exclude: int) -> np.ndarray:
    """Macro-F1 over every class but ``exclude``, from the same confusion matrix (rows = truth).
    The excluded class's recordings stay in: predicted as k they are false positives of k, and k predicted as the
    excluded class are false negatives of k. A class with no true and no predicted item is left out of the mean."""
    conf = conf.astype(float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    denom = conf.sum(-1) + conf.sum(-2)
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.where(present, denom, 1), 0.0)
    keep = np.ones(conf.shape[-1], dtype=bool)
    keep[exclude] = False
    pres = present & keep
    return (f1 * keep).sum(-1) / np.maximum(pres.sum(-1), 1)


def per_class(pooled: np.ndarray, labels: list[str]) -> dict:
    out = {}
    for i, l in enumerate(labels):
        tp, n_true, n_pred = pooled[i, i], pooled[i].sum(), pooled[:, i].sum()
        denom = n_true + n_pred
        out[l] = {"precision": float(tp / n_pred) if n_pred else None, "recall": float(tp / n_true) if n_true else None,
                  "f1": float(2 * tp / denom) if denom else None, "support": int(n_true)}
    return out


def score_conditions(conds: dict, labels: list[str], n_boot: int = N_BOOT, seed: int = SEED, with_entertainment: bool = False) -> dict:
    """conds: condition name -> (G, C, C) confusion per group. Every condition sees the same draws."""
    n_groups, C = next(iter(conds.values())).shape[:2]
    counts = draw_counts(n_groups, n_boot, seed)
    ent = labels.index(ENTERTAINMENT) if with_entertainment else None
    out = {}
    for name, conf in conds.items():
        pooled = conf.sum(0)
        draws = (counts @ conf.reshape(n_groups, -1).astype(np.float64)).reshape(n_boot, C, C)
        d_acc, d_m7 = gg.metrics_from_confusion(draws)
        acc, m7 = gg.metrics_from_confusion(pooled)
        e = {"macro7": float(m7), "acc": float(acc), "d_macro7": d_m7, "d_acc": d_acc, "pooled": pooled,
             "per_class": per_class(pooled, labels)}
        if ent is not None:
            e["macro6"] = float(macro_excluding(pooled, ent))
            e["d_macro6"] = macro_excluding(draws, ent)
        out[name] = e
    return out


def drop_stats(scores: dict, system: str, kind: str, metric: str = "macro7") -> dict:
    g, a = scores[f"gold|{kind}"], scores[f"{system}|{kind}"]
    return {"gold": g[metric], "asr": a[metric], "drop": g[metric] - a[metric],
            "drop_ci": gg.ci(g["d_" + metric] - a["d_" + metric]),
            "gold_ci": gg.ci(g["d_" + metric]), "asr_ci": gg.ci(a["d_" + metric])}


def cvw_stats(scores: dict, system: str, metric: str = "macro7") -> dict:
    """drop(word) - drop(char), paired draws. Positive: the word classifier loses more."""
    def draws(kind):
        return scores[f"gold|{kind}"]["d_" + metric] - scores[f"{system}|{kind}"]["d_" + metric]
    point = drop_stats(scores, system, "word", metric)["drop"] - drop_stats(scores, system, "char", metric)["drop"]
    return {"diff": point, "ci": gg.ci(draws("word") - draws("char"))}


def kind_diff_stats(scores: dict, system: str, kind_a: str, kind_b: str, metric: str = "macro7") -> dict:
    """drop(kind_a) - drop(kind_b), paired draws. Positive: classifier a loses more than classifier b."""
    def draws(kind):
        return scores[f"gold|{kind}"]["d_" + metric] - scores[f"{system}|{kind}"]["d_" + metric]
    point = drop_stats(scores, system, kind_a, metric)["drop"] - drop_stats(scores, system, kind_b, metric)["drop"]
    return {"diff": point, "ci": gg.ci(draws(kind_a) - draws(kind_b))}


def spearman(xs: list[float], ys: list[float]) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(xs, ys).statistic)


# ================================================================================= run
def majority_predictions(sentences: list[dict], fold_key: str) -> dict:
    """sentence_id -> the majority label of its training folds (the gold gate's baseline; ties go to the first label)."""
    out = {}
    for fold in sorted({s[fold_key] for s in sentences}):
        counts = collections.Counter(s["label"] for s in sentences if s[fold_key] != fold)
        majority = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        out.update({s["sentence_id"]: majority for s in sentences if s[fold_key] == fold})
    return out


def build_scope_inputs(inputs: dict, systems: list[dict], preds: dict, kinds: tuple = TFIDF_KINDS) -> dict:
    """scope id -> {recs, labels, conds, groups}. Asserts that no asr_dev or excluded recording is scored."""
    sent_label = {}
    out = {}
    for sc in SCOPES:
        run = next(r for r in RUNS if r["name"] == sc["run"])
        recs = [r for r in inputs["reported"] if r["dataset"] == run["dataset"]]
        if sc["clean_only"]:
            recs = [r for r in recs if r["fleurs_split"] in ("dev", "test")]
        if any(int(r["asr_dev"]) for r in recs) or any(r["recording_id"] in inputs["excluded"] for r in recs):
            raise Stop(f"{sc['id']}: an asr_dev or excluded recording is in the scored set")
        sents = inputs["sentences"][run["dataset"]]
        labels = sorted({s["label"] for s in sents})
        idx = {l: i for i, l in enumerate(labels)}
        gold, asr = preds[sc["run"]]
        group_key = run["group_key"]
        sent_group = {s["sentence_id"]: s[group_key] for s in sents}
        groups = [sent_group[r["sentence_id"]] for r in recs]
        y = [idx[r["label"]] for r in recs]
        conds = {}
        for kind in kinds:
            yg = [idx[gold[kind][r["sentence_id"]]] for r in recs]
            conds[f"gold|{kind}"], order = gg.group_confusions(groups, y, yg, len(labels))
            for s in systems:
                yp = [idx[asr[kind][s["key"]][r["recording_id"]]] for r in recs]
                conds[f"{s['key']}|{kind}"] = gg.group_confusions(groups, y, yp, len(labels))[0]
        if "base" in gold:                                       # the majority-class baseline of the training folds (spec 10.6)
            yb = [idx[gold["base"][r["sentence_id"]]] for r in recs]
            conds["majority|base"] = gg.group_confusions(groups, y, yb, len(labels))[0]
        out[sc["id"]] = {"recs": recs, "labels": labels, "conds": conds, "n_groups": len(order), "groups": groups}
    return out


def gold_gate_check(preds: dict, inputs: dict) -> dict:
    """Spec 3 and 9: the gold predictions must equal the gold gate's, recording by recording."""
    rows = read_csv(GOLD_EXCL / "gold_gate_predictions.csv")
    ref = {(r["dataset"], r["run"], r["recording_id"]): (r["pred_char"], r["pred_word"])
           for r in rows if int(r["reported_test"])}
    report = {}
    for run in RUNS:
        gold, _ = preds[run["name"]]
        recs = [r for r in inputs["reported"] if r["dataset"] == run["dataset"]]
        mism = 0
        for r in recs:
            mine = (gold["char"][r["sentence_id"]], gold["word"][r["sentence_id"]])
            if ref.get((run["dataset"], run["run"], r["recording_id"])) != mine:
                mism += 1
        report[run["name"]] = {"recordings": len(recs), "mismatches": mism}
    n_gate = collections.Counter((k[0], k[1]) for k in ref)
    for run in RUNS:
        if n_gate[(run["dataset"], run["run"])] != report[run["name"]]["recordings"]:
            raise Stop(f"{run['name']}: the gold gate scored {n_gate[(run['dataset'], run['run'])]} recordings, "
                       f"P3 {report[run['name']]['recordings']}")
    if any(v["mismatches"] for v in report.values()):
        raise Stop(f"gold predictions differ from the gold gate without the 8 recordings: {report}")
    return report


def compute(inputs: dict, systems: list[dict], hyps: dict, n_boot: int = N_BOOT, seed: int = SEED,
            cnn: bool = False, cnn_fn=None, max_epochs: int = p3_cnn.MAX_EPOCHS) -> dict:
    """Fit, predict, check against the gold gate, score. ``hyps``: system key -> {recording_id: hypothesis}.

    ``cnn`` adds the character-level CNN of spec section 10. ``cnn_fn`` replaces its training (tests only):
    cnn_fn(sentences, run, recs, hyps, labels) -> the dict of ``p3_cnn.cnn_fit_predict``."""
    t_fit = time.perf_counter()
    preds, cnn_extra, cnn_meta = {}, {}, {}
    guard = keep = None
    if cnn:
        cnn_meta["settings"] = p3_cnn.set_cpu_determinism()
        guard = p3_cnn.RuntimeGuard({BM: 2 * 5 * len(p3_cnn.SEEDS) + len(p3_cnn.SEEDS), SIB: 5 * len(p3_cnn.SEEDS) + len(p3_cnn.SEEDS)})
        keep = {}
    for run in RUNS:
        recs = [r for r in inputs["reported"] if r["dataset"] == run["dataset"]]
        sents = inputs["sentences"][run["dataset"]]
        gold, asr = fit_predict(sents, run, recs, hyps)
        gold["base"] = majority_predictions(sents, run["fold_key"])
        if cnn:
            labels = sorted({s["label"] for s in sents})
            if cnn_fn is None:
                c = p3_cnn.cnn_fit_predict(sents, run, recs, hyps, labels, norm, guard, keep, max_epochs)
            else:
                c = cnn_fn(sents, run, recs, hyps, labels)
            gold["cnn"], asr["cnn"] = c["gold"], c["asr"]
            cnn_extra[run["name"]] = c
        preds[run["name"]] = (gold, asr)
    if cnn and cnn_fn is None:
        if not p3_cnn.retrain_matches(keep):
            raise Stop("the retrained CNN model differs from the first one: training is not deterministic here")
        cnn_meta["retrain_identical"] = True
        cnn_meta["unit_retrained"] = list(keep["unit"])
        cnn_meta["peak_memory_mb"] = p3_cnn.peak_memory_mb()
        cnn_meta["projection_minutes_after_first_trainings"] = round(guard.projection_minutes(), 1)
    kinds = KINDS if cnn else TFIDF_KINDS
    gate = gold_gate_check(preds, inputs)
    scope_inputs = build_scope_inputs(inputs, systems, preds, kinds)
    t_boot = time.perf_counter()
    scores = {}
    for sc in SCOPES:
        si = scope_inputs[sc["id"]]
        scores[sc["id"]] = score_conditions(si["conds"], si["labels"], n_boot, seed, with_entertainment=sc["id"].startswith("sib"))
    # real-data invariance check: scoring a smaller set of systems gives the same numbers (spec 4)
    keys = [s["key"] for s in systems]
    invariance = {"checked_systems": keys[:2], "identical": True}
    if len(keys) > 2:
        for sc in SCOPES:
            si = scope_inputs[sc["id"]]
            sub = {k: v for k, v in si["conds"].items() if k.split("|")[0] in ("gold", *keys[:2])}
            again = score_conditions(sub, si["labels"], n_boot, seed, with_entertainment=sc["id"].startswith("sib"))
            for name, e in again.items():
                f = scores[sc["id"]][name]
                same = e["macro7"] == f["macro7"] and np.array_equal(e["d_macro7"], f["d_macro7"]) and np.array_equal(e["d_acc"], f["d_acc"])
                if "d_macro6" in e:
                    same = same and np.array_equal(e["d_macro6"], f["d_macro6"])
                if not same:
                    raise Stop(f"adding systems changed {sc['id']}/{name}")
    return {"inputs": inputs, "systems": systems, "hyps": hyps, "preds": preds, "gate": gate, "scope_inputs": scope_inputs,
            "scores": scores, "invariance": invariance, "n_boot": n_boot, "seed": seed, "kinds": kinds,
            "cnn_extra": cnn_extra, "cnn_meta": cnn_meta,
            "timing": {"fit_predict_s": t_boot - t_fit, "bootstrap_s": time.perf_counter() - t_boot}}


def run_p3(system_keys: list[str], n_boot: int = N_BOOT, seed: int = SEED, cnn: bool = True,
           max_epochs: int = p3_cnn.MAX_EPOCHS) -> dict:
    """Load and check every input (spec section 9), then compute. Returns the full result structure or raises Stop."""
    t0 = time.perf_counter()
    hashes = check_frozen_inputs()
    decision = json.loads(PINNED["decision"][1].read_text(encoding="utf-8"))
    if decision.get("confirmed") is not True:
        raise Stop("decoding_decision.json does not say confirmed: true")
    inputs = load_inputs()
    systems = [s for s in SYSTEMS if s["key"] in system_keys]
    if len(systems) != len(system_keys):
        raise Stop(f"unknown system in {system_keys}")
    reported_ids = {r["recording_id"] for r in inputs["reported"]}
    hyps, files = {}, {}
    for s in systems:
        loaded = load_system(s, decision, inputs["manifest"])
        check_system_coverage(s["key"], loaded["hyp"], reported_ids)
        hyps[s["key"]], files[s["key"]] = loaded["hyp"], loaded["files"]
    t_loaded = time.perf_counter()
    res = compute(inputs, systems, hyps, n_boot, seed, cnn=cnn, max_epochs=max_epochs)
    res.update({"hashes": hashes, "files": files, "decision": decision})
    res["timing"]["load_and_check_s"] = t_loaded - t0
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P3 per P3_SPEC.md")
    ap.add_argument("--systems", choices=["week1", "all"], default="week1")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-cnn", action="store_true", help="char and word only (development; the spec's P3 includes the CNN)")
    args = ap.parse_args(argv)
    keys = WEEK1 if args.systems == "week1" else [s["key"] for s in SYSTEMS]
    t0 = time.perf_counter()
    try:
        res = run_p3(keys, cnn=not args.no_cnn)
        from research.m2 import p3_output
        p3_output.write_all(res, Path(args.out), t0)
    except Stop as e:
        print(f"STOP (spec section 9): {e}")
        return 2
    print(f"P3 written to {args.out} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
