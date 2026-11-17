"""Gold gate: can the labels be predicted from the reference transcripts at all?

    python -m research.m2.gold_gate

Runs on CPU in under a minute. No ASR output is involved. For each dataset two
fixed text classifiers are trained on gold transcripts with the frozen
sentence-grouped folds and tested out of fold. A classifier passes when the 95%
bootstrap interval of its gold macro-F1 lies entirely above the interval of the
majority-class baseline's accuracy.

Classifiers, both kept for P3:
  char  (primary; this one decides the gate)
        TF-IDF over character n-grams (2-5, within word boundaries), sublinear tf
        + multinomial logistic regression, C=10. Fixed before any result was seen.
  word  (secondary; same gate rule, reported next to char)
        TF-IDF over whitespace tokens, unigrams and bigrams, sublinear tf
        + multinomial logistic regression, C=10. Fixed on 15 November 2026 before
        it was first run. Whitespace tokens, because scikit-learn's default token
        pattern splits Bangla words at vowel signs (আমি -> আম).

Shared settings (nothing is tuned here):
  input text  strict view of the frozen normaliser (v1.0.2)
  training    one row per sentence; asr_dev groups stay in training
  testing     every recording of a held-out sentence, asr_dev groups excluded
  bootstrap   sentence groups resampled with all their recordings, 10,000 draws,
              the same draws for both classifiers and the baseline
"""
from __future__ import annotations

import collections
import csv
import json
from importlib import metadata
from pathlib import Path

import numpy as np

from research.m2 import m2_common as mc
from research.m2.freeze import OUT as P1, ROOT, is_clean_subset, is_reported_test, write_csv, write_json

OUT = ROOT / "research" / "outputs" / "m2" / "gold_gate"
N_BOOT = 10_000
BOOT_SEED = 20261115
CLASSIFIERS = ("char", "word")          # char decides the gate
CONFIG = {
    "classifiers": {
        "char": {"features": "TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True)",
                 "classifier": "LogisticRegression(C=10, max_iter=2000)", "role": "primary, decides the gate"},
        "word": {"features": "TfidfVectorizer(analyzer='word', token_pattern=r'(?u)\\S+', "
                             "ngram_range=(1, 2), sublinear_tf=True)",
                 "classifier": "LogisticRegression(C=10, max_iter=2000)", "role": "secondary, same gate rule"},
    },
    "input_view": "strict",
    "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
}


def make_model(kind: str = "char"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    if kind == "char":
        features = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    elif kind == "word":
        features = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\S+", ngram_range=(1, 2),
                                   sublinear_tf=True)
    else:
        raise ValueError(f"unknown classifier {kind!r}")
    return make_pipeline(features, LogisticRegression(C=10, max_iter=2000))


# ------------------------------------------------------------------ metrics
def metrics_from_confusion(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(accuracy, macro-F1) from confusion matrices of shape (..., C, C), rows = truth.
    A class with no true and no predicted item is left out of the mean, as
    scikit-learn does."""
    conf = conf.astype(float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    denom = conf.sum(-1) + conf.sum(-2)                  # 2TP + FN + FP
    present = denom > 0
    f1 = np.where(present, 2 * tp / np.where(present, denom, 1), 0.0)
    macro = f1.sum(-1) / np.maximum(present.sum(-1), 1)
    acc = tp.sum(-1) / np.maximum(conf.sum((-2, -1)), 1)
    return acc, macro


def group_confusions(groups: list[str], y_true: list[int], y_pred: list[int], n_classes: int):
    """One confusion matrix per group, shape (G, C, C), plus the group order."""
    order = sorted(set(groups))
    index = {g: i for i, g in enumerate(order)}
    conf = np.zeros((len(order), n_classes, n_classes), dtype=np.int64)
    for g, t, p in zip(groups, y_true, y_pred):
        conf[index[g], t, p] += 1
    return conf, order


def cluster_bootstrap(confs: dict[str, np.ndarray], n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Resample groups with replacement; every system sees the same draws.
    Returns arrays of (accuracy, macro-F1) per system, each of length n_boot."""
    rng = np.random.default_rng(seed)
    n_groups = next(iter(confs.values())).shape[0]
    flat = {k: v.reshape(n_groups, -1).astype(np.float64) for k, v in confs.items()}
    shape = next(iter(confs.values())).shape[1:]
    out = {k: ([], []) for k in confs}
    done = 0
    while done < n_boot:
        b = min(1000, n_boot - done)
        counts = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=b).astype(np.float64)
        for k in confs:
            acc, macro = metrics_from_confusion((counts @ flat[k]).reshape(b, *shape))
            out[k][0].append(acc)
            out[k][1].append(macro)
        done += b
    return {k: (np.concatenate(a), np.concatenate(m)) for k, (a, m) in out.items()}


def ci(values: np.ndarray) -> list[float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


# --------------------------------------------------------------------- runs
def out_of_fold(sentences: list[dict], fold_key: str, kind: str = "char") -> tuple[dict, dict]:
    """sentence_id -> predicted label, and sentence_id -> majority label of its
    training folds. One training row per sentence."""
    texts = {s["sentence_id"]: mc.normalise(s["reference"], CONFIG["input_view"]) for s in sentences}
    pred, base = {}, {}
    for k in sorted({s[fold_key] for s in sentences}):
        train = [s for s in sentences if s[fold_key] != k]
        test = [s for s in sentences if s[fold_key] == k]
        model = make_model(kind).fit([texts[s["sentence_id"]] for s in train], [s["label"] for s in train])
        for s, p in zip(test, model.predict([texts[s["sentence_id"]] for s in test])):
            pred[s["sentence_id"]] = str(p)
        counts = collections.Counter(s["label"] for s in train)
        majority = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for s in test:
            base[s["sentence_id"]] = majority
    return pred, base


def evaluate(rows: list[dict], group_key: str, labels: list[str]) -> dict:
    """rows: reported-test recordings with label, pred, base and a group column."""
    from sklearn.metrics import accuracy_score, f1_score

    idx = {l: i for i, l in enumerate(labels)}
    y = [idx[r["label"]] for r in rows]
    yp = [idx[r["pred"]] for r in rows]
    yb = [idx[r["base"]] for r in rows]
    groups = [r[group_key] for r in rows]
    conf_m, order = group_confusions(groups, y, yp, len(labels))
    conf_b, _ = group_confusions(groups, y, yb, len(labels))
    acc_m, f1_m = (float(v) for v in metrics_from_confusion(conf_m.sum(0)))
    acc_b, f1_b = (float(v) for v in metrics_from_confusion(conf_b.sum(0)))
    # the fast confusion-matrix metrics must agree with scikit-learn
    assert abs(f1_m - f1_score(y, yp, average="macro")) < 1e-12
    assert abs(acc_m - accuracy_score(y, yp)) < 1e-12
    assert abs(f1_b - f1_score(y, yb, average="macro")) < 1e-12
    boot = cluster_bootstrap({"model": conf_m, "baseline": conf_b})
    (ba_m, bf_m), (ba_b, bf_b) = boot["model"], boot["baseline"]
    per_class = {}
    total = conf_m.sum(0)
    for l, i in idx.items():
        denom = total[i].sum() + total[:, i].sum()
        n_true, n_pred = total[i].sum(), total[:, i].sum()
        per_class[l] = {"f1": round(float(2 * total[i, i] / denom), 4) if denom else None,
                        "precision": round(float(total[i, i] / n_pred), 4) if n_pred else None,
                        "recall": round(float(total[i, i] / n_true), 4) if n_true else None,
                        "support": int(n_true)}
    gold_f1_ci, base_acc_ci, base_f1_ci = ci(bf_m), ci(ba_b), ci(bf_b)
    return {
        "recordings": len(rows), "groups": len(order),
        "gold": {"macro_f1": round(f1_m, 4), "macro_f1_ci95": gold_f1_ci,
                 "accuracy": round(acc_m, 4), "accuracy_ci95": ci(ba_m)},
        "majority_baseline": {"accuracy": round(acc_b, 4), "accuracy_ci95": base_acc_ci,
                              "macro_f1": round(f1_b, 4), "macro_f1_ci95": base_f1_ci},
        "difference_macro_f1_minus_baseline_accuracy": {
            "value": round(f1_m - acc_b, 4), "ci95": ci(bf_m - ba_b)},
        "difference_macro_f1_minus_baseline_macro_f1": {
            "value": round(f1_m - f1_b, 4), "ci95": ci(bf_m - bf_b)},
        "gate": {
            "rule": "lower bound of gold macro-F1 CI > upper bound of majority-baseline accuracy CI",
            "gold_macro_f1_ci_low": gold_f1_ci[0], "baseline_accuracy_ci_high": base_acc_ci[1],
            "passed": bool(gold_f1_ci[0] > base_acc_ci[1]),
        },
        "per_class": per_class,
        "confusion_rows_truth_cols_pred": {"labels": labels, "matrix": total.tolist()},
    }


def main(exclude_ids=frozenset(), out=OUT) -> int:
    """exclude_ids: recordings removed from every reported test set (the 8 SIB-Fleurs recordings over 30 s,
    owner's decision of 17 November 2026). Training is one row per sentence, so the models and their
    predictions are the same; only the recordings that are scored change."""
    with (P1 / "manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    with (P1 / "folds_neardup_sensitivity.csv").open(encoding="utf-8", newline="") as f:
        sens = {r["sentence_id"]: r for r in csv.DictReader(f)}
    out.mkdir(parents=True, exist_ok=True)

    results, predictions = {c: {} for c in CLASSIFIERS}, []
    for dataset in ("banglamuse", "sib_fleurs_bn"):
        recs = [r for r in manifest if r["dataset"] == dataset]
        sentences = {}
        for r in recs:
            sentences.setdefault(r["sentence_id"], {
                "sentence_id": r["sentence_id"], "reference": r["reference"], "label": r["label"],
                "fold": r["fold"], "group_id": r["group_id"]})
        sentences = list(sentences.values())
        labels = sorted({s["label"] for s in sentences})
        runs = [("primary_folds", "fold", "group_id")]
        if dataset == "banglamuse":
            for s in sentences:
                s["neardup_fold"] = sens[s["sentence_id"]]["neardup_fold"]
                s["neardup_group_id"] = sens[s["sentence_id"]]["neardup_group_id"]
            runs.append(("neardup_merged_folds", "neardup_fold", "neardup_group_id"))
        by_sentence = {s["sentence_id"]: s for s in sentences}
        for run, fold_key, group_key in runs:
            preds = {}
            for kind in CLASSIFIERS:
                preds[kind], base = out_of_fold(sentences, fold_key, kind)
            rows = []
            for r in recs:
                s = by_sentence[r["sentence_id"]]
                rows.append({**r, "run": run, "base": base[r["sentence_id"]],
                             **{f"pred_{k}": preds[k][r["sentence_id"]] for k in CLASSIFIERS},
                             "eval_fold": s[fold_key], "eval_group": s[group_key],
                             "reported_test": int(is_reported_test(r) and r["recording_id"] not in exclude_ids),
                             "clean_subset": int(is_clean_subset(r))})
            predictions += rows
            reported = [r for r in rows if r["reported_test"]]
            assert not any(int(r["asr_dev"]) for r in reported)
            subsets = {f"{dataset}/{run}/full": reported}
            if dataset == "sib_fleurs_bn":
                subsets[f"{dataset}/{run}/clean_subset_fleurs_dev_test"] = [
                    r for r in reported if r["clean_subset"]]
            for key, subset in subsets.items():
                for kind in CLASSIFIERS:
                    rows_k = [{**r, "pred": r[f"pred_{kind}"]} for r in subset]
                    results[kind][key] = evaluate(rows_k, "eval_group", labels)

    gate_sets = ["banglamuse/primary_folds/full", "sib_fleurs_bn/primary_folds/full"]
    passed = {k: all(results[k][s]["gate"]["passed"] for s in gate_sets) for k in CLASSIFIERS}
    summary = {
        "config": CONFIG,
        "versions": {"normaliser": mc.NORMALISER_VERSION, "parser": mc.numparse.PARSER_VERSION,
                     "scikit-learn": metadata.version("scikit-learn"),
                     "numpy": metadata.version("numpy")},
        "gate_sets": gate_sets,
        "gate_classifier": "char",
        "gate_passed": passed["char"],
        "passed_by_classifier": passed,
        "all_sets_passed_by_classifier": {
            k: all(v["gate"]["passed"] for v in results[k].values()) for k in CLASSIFIERS},
        "results": results,
        "excluded_recordings": sorted(exclude_ids),
    }
    write_json(out / "gold_gate.json", summary)
    write_csv(out / "gold_gate_predictions.csv", predictions,
              ["dataset", "run", "recording_id", "sentence_id", "eval_group", "eval_fold", "label",
               *(f"pred_{k}" for k in CLASSIFIERS), "base", "reported_test", "clean_subset", "asr_dev"])

    lines = ["# Gold gate result", "",
             f"Overall: **{'PASSED' if summary['gate_passed'] else 'FAILED'}** (decided by the char "
             "classifier on the gate sets: BanglaMUSE full and SIB-Fleurs full, primary folds). "
             f"Word classifier, same rule: **{'passed' if passed['word'] else 'failed'}**.", "",
             f"Normaliser v{mc.NORMALISER_VERSION}, strict view as classifier input.", "",
             *([f"{len(exclude_ids)} recordings are excluded from every set below (the SIB-Fleurs recordings over 30 s; "
                "owner's decision of 17 November 2026). Training is unchanged.", ""] if exclude_ids else []),
             "| Set | Classifier | Recordings | Groups | Gold macro-F1 [95% CI] | Gold accuracy | Majority accuracy [95% CI] | Gate |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in results["char"]:
        for kind in CLASSIFIERS:
            v = results[kind][key]
            g, b = v["gold"], v["majority_baseline"]
            lines.append(f"| {key} | {kind} | {v['recordings']:,} | {v['groups']} | {g['macro_f1']:.3f} "
                         f"[{g['macro_f1_ci95'][0]:.3f}, {g['macro_f1_ci95'][1]:.3f}] | {g['accuracy']:.3f} | "
                         f"{b['accuracy']:.3f} [{b['accuracy_ci95'][0]:.3f}, {b['accuracy_ci95'][1]:.3f}] | "
                         f"{'pass' if v['gate']['passed'] else 'FAIL'} |")
    n_table = len(lines)
    lines += ["", "Gate rule: the lower bound of the gold macro-F1 interval must be above the upper bound of the",
              "majority-baseline accuracy interval. Intervals are 95% percentile intervals from 10,000",
              "bootstrap draws over sentence groups, the same draws for both classifiers. asr_dev groups",
              "are excluded from every number here.", "",
              "Classifiers (nothing tuned, no ASR output involved):", ""]
    for kind, c in CONFIG["classifiers"].items():
        lines.append(f"- **{kind}** ({c['role']}): `{c['features']}` + `{c['classifier']}`")
    lines += ["", "## Per class", "",
              "Precision, recall and F1 of each classifier on gold transcripts; support is the number of",
              "reported-test recordings with that label.", ""]
    for key in results["char"]:
        lines += [f"### {key}", "",
                  "| Class | Support | char P | char R | char F1 | word P | word R | word F1 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for label, pc in results["char"][key]["per_class"].items():
            pw = results["word"][key]["per_class"][label]
            fmt = lambda x: "n/a" if x is None else f"{x:.3f}"   # noqa: E731
            lines.append(f"| {label} | {pc['support']:,} | {fmt(pc['precision'])} | {fmt(pc['recall'])} | "
                         f"{fmt(pc['f1'])} | {fmt(pw['precision'])} | {fmt(pw['recall'])} | {fmt(pw['f1'])} |")
        lines.append("")
    (out / "GOLD_GATE.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[:n_table]))
    return 0 if summary["gate_passed"] else 1


def _cli() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Gold gate on the frozen manifest")
    ap.add_argument("--exclude-over-30s", action="store_true",
                    help="drop the 8 recordings of excluded_over_30s.csv from every reported set; "
                         "writes to gold_gate/excluding_over_30s/ and leaves the original result alone")
    args = ap.parse_args()
    if not args.exclude_over_30s:
        return main()
    with (P1 / "excluded_over_30s.csv").open(encoding="utf-8", newline="") as f:
        ids = frozenset(r["recording_id"] for r in csv.DictReader(f))
    return main(ids, OUT / "excluding_over_30s")


if __name__ == "__main__":
    raise SystemExit(_cli())
