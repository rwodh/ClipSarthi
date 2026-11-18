"""A7a sections 8 to 12 of A7_CALIBRATION.md (and notes 1 and 2): temperature scaling, thresholds, verdicts and synthetic documents.

Sentiment (BanglaMUSE) and topic (SIB-Fleurs) are analysed completely separately. The P3 fold models (the bundle written by a7_export) score
the app-style XLS-R hypotheses of a7_regenerate with the app's own ``nlp.bangla_classifier``, imported unchanged from a worktree of
``product/m3-bangla-pathway`` at PRODUCT_COMMIT. Folds 0 to 2 select (temperature, threshold); folds 3 and 4 evaluate, with the threshold fixed.

    python -m research.m2.a7_calibrate --product scratch/a7_product

Not run until the regeneration is verified (5,756 of 5,756): the gate is checked first. Run with the offline prefix.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research.m2 import a7_regenerate as rg, p3

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "research" / "outputs" / "m2" / "a7"
BUNDLE = ROOT / "scratch" / "a7_bundle"
PRODUCT_COMMIT = "559dd952e6813f70e89ed5aa31b40a2b252e2273"
SEED = 20261118
N_BOOT = 5000
SELECTION_FOLDS = ("0", "1", "2")
EVAL_FOLDS = ("3", "4")
TASKS = {"sentiment": {"dataset": p3.BM, "target": 0.90}, "topic": {"dataset": p3.SIB, "target": 0.70}}
MIN_ACCEPTED = 30
T_GRID = np.exp(np.linspace(np.log(0.1), np.log(10.0), 1001))
N_BINS = 10
NLL_CLIP = 1e-12
K_VALUES = (1, 3, 6, 10)
DOCS_PER_FOLD = 200
CHECK_SAMPLE = 200
QUANTILES = (5, 25, 50, 75, 95)
Stop = rg.Stop


# ================================================================================================ pure numeric core
def aggregate_all(logits: np.ndarray, owner: np.ndarray, plen: np.ndarray, n_units: int, temperature: float, pp) -> tuple[np.ndarray, np.ndarray]:
    """Character-length-weighted mean of the pieces' probabilities per unit (a recording or a document). ``pp(logits, T)`` is the app's
    ``piece_probabilities``. Returns (probabilities (n_units, C), has_text (n_units,)); units without pieces get NaN."""
    probs = pp(logits, temperature)
    w = plen.astype(np.float64)
    den = np.bincount(owner, weights=w, minlength=n_units)
    n_classes = probs.shape[1]
    num = np.stack([np.bincount(owner, weights=probs[:, c] * w, minlength=n_units) for c in range(n_classes)], axis=1)
    has = den > 0
    out = np.full((n_units, n_classes), np.nan)
    out[has] = num[has] / den[has][:, None]
    return out, has


def mean_nll(p: np.ndarray, y: np.ndarray, has: np.ndarray) -> float:
    return float(np.mean(-np.log(np.clip(p[has, y[has]], NLL_CLIP, None)))) if has.any() else float("nan")


def fit_temperature(logits, owner, plen, y, n_units, pp, grid=T_GRID) -> dict:
    """The temperature of ``grid`` with the lowest mean negative log-likelihood of the true label; ties within 1e-12 go to the value closest to 1."""
    nll = []
    for t in grid:
        p, has = aggregate_all(logits, owner, plen, n_units, float(t), pp)
        nll.append(mean_nll(p, y, has))
    nll = np.array(nll)
    best = nll.min()
    tied = np.flatnonzero(nll <= best + 1e-12)
    pick = int(tied[np.argmin(np.abs(np.log(grid[tied])))])
    one = int(np.argmin(np.abs(np.log(grid))))
    return {"temperature": float(grid[pick]), "nll": float(nll[pick]), "nll_at_1": float(nll[one]), "grid_size": int(len(grid)),
            "grid_min": float(grid[0]), "grid_max": float(grid[-1]), "at_grid_edge": bool(pick in (0, len(grid) - 1))}


def select_threshold(conf: np.ndarray, correct: np.ndarray, target: float, min_accepted: int = MIN_ACCEPTED) -> dict:
    """The lowest distinct confidence value whose accepted predictions (confidence >= value) have precision >= target and number at least
    ``min_accepted``. ``conf`` and ``correct`` cover only recordings with text. Returns the threshold or None with the best precision seen."""
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order].astype(np.float64)
    cum_n, cum_ok = np.arange(1, len(c) + 1), np.cumsum(ok)
    last = np.r_[c[1:] != c[:-1], True]                                 # last index of each run of equal confidence values
    n, k, thr = cum_n[last], cum_ok[last], c[last]
    precision = k / n
    good = (n >= min_accepted) & (k >= target * n - 1e-12)
    if not good.any():
        eligible = n >= min_accepted
        return {"threshold": None, "reason": "no threshold reaches the target with the minimum accepted count",
                "best_precision_with_min_accepted": float(precision[eligible].max()) if eligible.any() else None}
    i = int(np.flatnonzero(good)[-1])                                   # thresholds run from high to low: the last good one is the lowest
    return {"threshold": float(thr[i]), "accepted": int(n[i]), "precision": float(precision[i]), "candidates": int(len(thr))}


def curve(conf: np.ndarray, correct: np.ndarray, n_total: int) -> list[dict]:
    """Precision and coverage at every distinct confidence value (accepted = confidence >= value), as a list of rows."""
    order = np.argsort(-conf, kind="stable")
    c, ok = conf[order], correct[order].astype(np.float64)
    cum_n, cum_ok = np.arange(1, len(c) + 1), np.cumsum(ok)
    last = np.r_[c[1:] != c[:-1], True]
    return [{"threshold": float(t), "accepted": int(n), "coverage": float(n / n_total), "precision": float(k / n)}
            for t, n, k in zip(c[last], cum_n[last], cum_ok[last])]


def group_index(groups: list[str]) -> tuple[np.ndarray, int]:
    uniq = {g: i for i, g in enumerate(sorted(set(groups)))}
    return np.array([uniq[g] for g in groups]), len(uniq)


def pct(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]


def eval_at_threshold(conf, has, correct, gidx, n_groups, threshold, counts) -> dict:
    """Coverage and precision of the accepted predictions at a fixed threshold, with 95 % sentence-group bootstrap intervals.
    ``conf``/``correct`` are full-length arrays; entries without text (has False) are never accepted."""
    accepted = has & (np.nan_to_num(conf, nan=-1.0) >= threshold) if threshold is not None else np.zeros(len(conf), bool)
    ok = accepted & correct
    total_g = np.bincount(gidx, minlength=n_groups).astype(np.float64)
    acc_g = np.bincount(gidx, weights=accepted.astype(np.float64), minlength=n_groups)
    ok_g = np.bincount(gidx, weights=ok.astype(np.float64), minlength=n_groups)
    n_acc, n_ok, n_all = int(accepted.sum()), int(ok.sum()), len(conf)
    acc_d, ok_d, tot_d = counts @ acc_g, counts @ ok_g, counts @ total_g
    with np.errstate(invalid="ignore", divide="ignore"):
        prec_d = np.where(acc_d > 0, ok_d / acc_d, np.nan)
        cov_d = acc_d / tot_d
    out = {"threshold": threshold, "recordings": n_all, "accepted": n_acc, "correct_among_accepted": n_ok, "abstained": n_all - n_acc,
           "coverage": n_acc / n_all, "coverage_ci": pct(cov_d), "draws_without_accepted": int(np.isnan(prec_d).sum())}
    if n_acc:
        out["precision"] = n_ok / n_acc
        out["precision_ci"] = pct(prec_d) if not np.isnan(prec_d).all() else [None, None]
    else:
        out["precision"], out["precision_ci"] = None, [None, None]
    return out


def verdict(selection: dict, evaluation: dict, target: float) -> dict:
    """Section 11: target met / not confirmed / not met, for the P3 fold models."""
    if selection.get("threshold") is None or evaluation.get("precision") is None:
        return {"verdict": "target_not_met", "why": "no threshold was selected on folds 0 to 2" if selection.get("threshold") is None else "nothing was accepted on folds 3 and 4"}
    lo = evaluation["precision_ci"][0]
    if lo is not None and lo >= target:
        return {"verdict": "target_met", "why": f"lower bound {lo:.3f} >= target {target}"}
    if evaluation["precision"] >= target:
        return {"verdict": "target_not_confirmed", "why": f"point estimate {evaluation['precision']:.3f} >= target {target} but lower bound {lo} < target"}
    return {"verdict": "target_not_met", "why": f"point estimate {evaluation['precision']:.3f} < target {target}"}


def bin_edges(n_classes: int) -> np.ndarray:
    return np.linspace(1.0 / n_classes, 1.0, N_BINS + 1)


def bin_of(conf: np.ndarray, n_classes: int) -> np.ndarray:
    return np.clip(np.digitize(conf, bin_edges(n_classes)[1:-1], right=True), 0, N_BINS - 1)


def reliability(conf: np.ndarray, correct: np.ndarray, n_classes: int) -> dict:
    """10 equal-width bins of the top-label confidence over [1/C, 1], weighted by count: rows and the ECE."""
    b = bin_of(conf, n_classes)
    rows, n = [], len(conf)
    for i in range(N_BINS):
        m = b == i
        rows.append({"bin": i, "lo": float(bin_edges(n_classes)[i]), "hi": float(bin_edges(n_classes)[i + 1]), "n": int(m.sum()),
                     "mean_confidence": float(conf[m].mean()) if m.any() else None, "accuracy": float(correct[m].mean()) if m.any() else None})
    ece = sum(r["n"] / n * abs(r["accuracy"] - r["mean_confidence"]) for r in rows if r["n"]) if n else float("nan")
    return {"rows": rows, "ece": float(ece)}


def ece_draws(conf, correct, gidx, n_groups, n_classes, counts) -> np.ndarray:
    b = bin_of(conf, n_classes)
    n_gb, c_gb, k_gb = (np.zeros((n_groups, N_BINS)) for _ in range(3))
    np.add.at(n_gb, (gidx, b), 1.0)
    np.add.at(c_gb, (gidx, b), conf)
    np.add.at(k_gb, (gidx, b), correct.astype(np.float64))
    n_d, c_d, k_d = counts @ n_gb, counts @ c_gb, counts @ k_gb
    return np.abs(k_d - c_d).sum(axis=1) / n_d.sum(axis=1)


def nll_draws(p_true, gidx, n_groups, counts) -> np.ndarray:
    nll = -np.log(np.clip(p_true, NLL_CLIP, None))
    s_g, n_g = np.bincount(gidx, weights=nll, minlength=n_groups), np.bincount(gidx, minlength=n_groups).astype(np.float64)
    return (counts @ s_g) / (counts @ n_g)


# ================================================================================================ the synthetic documents
def sample_documents(units: list[dict], rng, k_values=K_VALUES, per_fold=DOCS_PER_FOLD, folds=EVAL_FOLDS) -> list[dict]:
    """Documents of k recordings from ONE fold, from distinct sentence groups, without reuse inside a document. Same-label documents
    (every k, per_fold per fold) and mixed-label documents (k > 1, at least two labels, per_fold per fold). ``units``: {"idx", "fold",
    "group", "label"} for the recordings that have text, in a fixed order."""
    docs = []
    for fold in folds:
        pool = [u for u in units if u["fold"] == fold]
        by_label = collections.defaultdict(list)
        for u in pool:
            by_label[u["label"]].append(u)
        label_of = {u["idx"]: u["label"] for u in pool}
        for k in k_values:
            usable = sorted(l for l, us in by_label.items() if len({u["group"] for u in us}) >= k)
            if not usable:
                raise Stop(f"fold {fold}: no label has {k} recordings from distinct sentence groups for the synthetic documents")
            for _ in range(per_fold):
                label = usable[int(rng.integers(len(usable)))]
                docs.append({"fold": fold, "k": k, "type": "same_label", "label": label, "idx": pick_distinct(by_label[label], k, rng)})
            if k == 1:
                continue
            made, tries = 0, 0
            while made < per_fold and tries < per_fold * 200:
                tries += 1
                idx = pick_distinct(pool, k, rng)
                labels = {label_of[i] for i in idx}
                if len(labels) >= 2:
                    docs.append({"fold": fold, "k": k, "type": "mixed_label", "label": None, "idx": idx})
                    made += 1
    return docs


def pick_distinct(pool: list[dict], k: int, rng) -> list[int]:
    order = rng.permutation(len(pool))
    seen, out = set(), []
    for i in order:
        u = pool[int(i)]
        if u["group"] not in seen:
            seen.add(u["group"])
            out.append(u["idx"])
            if len(out) == k:
                break
    return out


# ================================================================================================ the app's classifier
def load_app_classifier(product_root: Path):
    """The app's own nlp.bangla_classifier from the product worktree (commit PRODUCT_COMMIT, clean)."""
    head, clean = rg.app_commit_of(product_root)
    if head != PRODUCT_COMMIT:
        raise Stop(f"the product worktree is at {head}, not at {PRODUCT_COMMIT}")
    if not clean:
        raise Stop("the product worktree has uncommitted changes")
    import importlib
    for name in ("config", "nlp", "utils", "core", "transcription"):
        if name in sys.modules:
            raise Stop(f"{name} was imported before the product worktree was put on the path")
    os.chdir(product_root)
    sys.path.insert(0, str(product_root))
    bc = importlib.import_module("nlp.bangla_classifier")
    if not Path(bc.__file__).resolve().is_relative_to(product_root.resolve()):
        raise Stop(f"nlp.bangla_classifier was imported from {bc.__file__}, not from the product worktree")
    return bc, head


def check_bundle(bundle: Path, manifest: dict) -> None:
    """Every fold-model file of the bundle must have the SHA-256 recorded when the models were exported and checked against P3."""
    for task, entry in manifest["tasks"].items():
        if entry.get("files") is None:
            raise Stop(f"the fold-model manifest has no files for {task}")
        for f in entry["files"]:
            p = bundle / f["file"]
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != f["sha256"]:
                raise Stop(f"bundle file {f['file']} is missing or differs from the manifest")


# ================================================================================================ one task
class TaskData:
    """The pieces and logits of one task for one kind of input, scored by each recording's fold model.

    Every recording goes through the model on its own, exactly as in the app (all its pieces in one call), so that the logits are the
    ones the app would compute; and the confidences used for thresholds and curves come from the app's own ``aggregate()`` per recording
    (``exact_probs``), so the evaluated number is the shown number. The concatenated arrays (``logits``, ``owner``, ``plen``) serve only the
    vectorised temperature fit and the synthetic documents, which are descriptive."""

    def __init__(self, bc, models: dict, recs: list[dict], texts: dict):
        self.recs = recs
        self.n = len(recs)
        self.rec_logits, self.rec_len, owner, plen = [], [], [], []
        first = models[recs[0]["fold"]]
        self.n_seeds, self.n_classes = len(first.networks), len(first.labels)
        for i, r in enumerate(recs):
            model = models[r["fold"]]
            pieces = bc.prepare(model, texts[r["recording_id"]])
            lens = np.array([len(p) for p in pieces], dtype=np.int64)
            self.rec_len.append(lens)
            self.rec_logits.append(bc.piece_logits(model, pieces) if pieces else None)
            owner += [i] * len(pieces)
            plen += lens.tolist()
        parts = [l for l in self.rec_logits if l is not None]
        self.logits = np.concatenate(parts, axis=1) if parts else np.zeros((self.n_seeds, 0, self.n_classes), dtype=np.float32)
        self.owner, self.plen = np.array(owner, dtype=np.int64), np.array(plen, dtype=np.int64)

    def probs(self, temperature: float, pp):
        """Vectorised (fit and documents only)."""
        return aggregate_all(self.logits, self.owner, self.plen, self.n, temperature, pp)

    def exact_probs(self, temperature: float, bc) -> tuple[np.ndarray, np.ndarray]:
        """The app's aggregate() per recording. Returns (probabilities (n, C), has_text)."""
        out = np.full((self.n, self.n_classes), np.nan)
        has = np.zeros(self.n, dtype=bool)
        for i, logits in enumerate(self.rec_logits):
            if logits is not None:
                out[i] = bc.aggregate(logits, self.rec_len[i], temperature)
                has[i] = True
        return out, has


def load_hypotheses(path: Path) -> dict:
    return {r["recording_id"]: r for r in rg.read_records(path)}


def p2_xlsr_texts() -> dict:
    path = ROOT / "research" / "outputs" / "m2" / "p2_full" / "t3_xlsr" / "results_t3_xlsr.jsonl"
    return {r["recording_id"]: r["hypothesis"] for r in map(json.loads, (l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()))}


def analyse_task(task: str, spec: dict, bc, models: dict, manifest_rows: list[dict], hyps: dict, p2: dict, draws_cache: dict) -> dict:
    labels = models["0"].labels
    n_classes, idx_of = len(labels), {l: i for i, l in enumerate(models["0"].labels)}
    recs = [dict(recording_id=r["recording_id"], fold=r["fold"], group=r["group_id"], label=r["label"], sentence_id=r["sentence_id"], reference=r["reference"])
            for r in manifest_rows if r["dataset"] == spec["dataset"] and r["recording_id"] in hyps]
    recs.sort(key=lambda r: r["recording_id"])
    y = np.array([idx_of[r["label"]] for r in recs])
    folds = np.array([r["fold"] for r in recs])
    sel_mask, eval_mask = np.isin(folds, SELECTION_FOLDS), np.isin(folds, EVAL_FOLDS)
    inputs = {"app": {r["recording_id"]: [s["text"] for s in (hyps[r["recording_id"]].get("asr_segments") or [])] for r in recs},
              "gold": {r["recording_id"]: [r["reference"]] for r in recs},
              "p2": {r["recording_id"]: [p2[r["recording_id"]]] for r in recs}}
    data = {name: TaskData(bc, models, recs, texts) for name, texts in inputs.items()}
    pp = bc.piece_probabilities
    d = data["app"]

    # --- section 9: temperature on folds 0-2 (primary input)
    sel_recs = np.flatnonzero(sel_mask)
    remap = -np.ones(len(recs), dtype=np.int64)
    remap[sel_recs] = np.arange(len(sel_recs))
    keep = remap[d.owner] >= 0
    fit = fit_temperature(d.logits[:, keep, :], remap[d.owner[keep]], d.plen[keep], y[sel_mask], int(sel_mask.sum()), pp)
    variants = {"calibrated": fit["temperature"], "uncalibrated": 1.0}

    # --- evaluation groups and draws (section 10)
    ev_idx = np.flatnonzero(eval_mask)
    gidx, n_groups = group_index([recs[i]["group"] for i in ev_idx])
    key = (task, n_groups)
    if key not in draws_cache:
        draws_cache[key] = p3.draw_counts(n_groups, N_BOOT, SEED)
    counts = draws_cache[key]

    no_text = [{"recording_id": r["recording_id"], "fold": r["fold"],
                "reason": "app error" if hyps[r["recording_id"]].get("error") else "empty transcript" if hyps[r["recording_id"]].get("empty") else "no text after normalisation"}
               for i, r in enumerate(recs) if not data["app"].rec_len[i].size]
    result = {"task": task, "dataset": spec["dataset"], "labels": labels, "target": spec["target"], "recordings": len(recs), "app_input_without_text": no_text,
              "selection_recordings": int(sel_mask.sum()), "evaluation_recordings": int(eval_mask.sum()),
              "temperature_fit": fit, "variants": {}, "per_input": {}, "curves": {}, "reliability": {}, "bootstrap_groups_eval": n_groups}
    per_variant_conf = {}
    for vname, T in variants.items():
        p, has = d.exact_probs(T, bc)
        conf = np.where(has, np.nanmax(np.where(has[:, None], p, 0.0), axis=1), np.nan)
        pred = np.where(has, np.nanargmax(np.where(has[:, None], p, -1.0), axis=1), -1)
        correct = has & (pred == y)
        per_variant_conf[vname] = (p, has, conf, pred, correct)
        s_has = has & sel_mask
        selection = select_threshold(conf[s_has], correct[s_has], spec["target"])
        selection.update({"selection_recordings_with_text": int(s_has.sum()), "temperature": T})
        thr = selection["threshold"]
        evaluation = eval_at_threshold(conf[eval_mask], has[eval_mask], correct[eval_mask], gidx, n_groups, thr, counts)
        evaluation["recordings_without_text"] = int((~has[eval_mask]).sum())
        # abstention per true class and the accepted predictions' per-class precision
        per_class = {}
        accepted_all = has & (np.nan_to_num(conf, nan=-1.0) >= thr) if thr is not None else np.zeros(len(recs), bool)
        for ci, lab in enumerate(labels):
            m = eval_mask & (y == ci)
            acc_m = m & accepted_all
            pred_as = eval_mask & accepted_all & (pred == ci)
            per_class[lab] = {"recordings": int(m.sum()), "abstained": int(m.sum() - acc_m.sum()), "abstention_rate": float((m.sum() - acc_m.sum()) / max(m.sum(), 1)),
                              "recall_among_accepted": float((acc_m & (pred == ci)).sum() / max(acc_m.sum(), 1)) if acc_m.any() else None,
                              "precision_of_predicted_class": float((pred_as & (y == ci)).sum() / pred_as.sum()) if pred_as.any() else None, "predicted_accepted": int(pred_as.sum())}
        evaluation["per_class"] = per_class
        result["variants"][vname] = {"temperature": T, "selection": selection, "evaluation": evaluation, "verdict": verdict(selection, evaluation, spec["target"])}
        # curve and reliability on folds 3-4
        e_has = has[eval_mask]
        result["curves"][vname] = curve(conf[eval_mask][e_has], correct[eval_mask][e_has], int(eval_mask.sum()))
        result["reliability"][vname] = reliability(conf[eval_mask][e_has], correct[eval_mask][e_has], n_classes)

    # --- calibration comparison with intervals (before and after)
    ev_has = per_variant_conf["calibrated"][1][eval_mask]
    m = ev_has                                                  # recordings with text (all of them unless a transcript came out empty)
    gi2, ng2 = group_index([recs[i]["group"] for i in ev_idx[m]])
    c2 = draws_cache.setdefault((task, ng2), p3.draw_counts(ng2, N_BOOT, SEED))
    cc, cu = per_variant_conf["calibrated"], per_variant_conf["uncalibrated"]
    ece_c = ece_draws(cc[2][eval_mask][m], cc[4][eval_mask][m], gi2, ng2, n_classes, c2)
    ece_u = ece_draws(cu[2][eval_mask][m], cu[4][eval_mask][m], gi2, ng2, n_classes, c2)
    pt_c = cc[0][eval_mask][m][np.arange(int(m.sum())), y[eval_mask][m]]
    pt_u = cu[0][eval_mask][m][np.arange(int(m.sum())), y[eval_mask][m]]
    comp = {"recordings_without_text_in_eval": int((~ev_has).sum()),
            "ece_calibrated": result["reliability"]["calibrated"]["ece"], "ece_calibrated_ci": pct(ece_c),
            "ece_uncalibrated": result["reliability"]["uncalibrated"]["ece"], "ece_uncalibrated_ci": pct(ece_u),
            "ece_change": result["reliability"]["calibrated"]["ece"] - result["reliability"]["uncalibrated"]["ece"], "ece_change_ci": pct(ece_c - ece_u),
            "nll_calibrated": float(-np.log(np.clip(pt_c, NLL_CLIP, None)).mean()), "nll_uncalibrated": float(-np.log(np.clip(pt_u, NLL_CLIP, None)).mean()),
            "nll_change_ci": pct(nll_draws(pt_c, gi2, ng2, c2) - nll_draws(pt_u, gi2, ng2, c2))}
    result["calibration_comparison"] = comp

    # --- reference inputs (gold text, P2 hypothesis) with the same temperature and threshold (descriptive)
    primary = result["variants"]["calibrated"]
    for name in ("gold", "p2"):
        p, has = data[name].exact_probs(variants["calibrated"], bc)
        conf = np.where(has, np.nanmax(np.where(has[:, None], p, 0.0), axis=1), np.nan)
        pred = np.where(has, np.nanargmax(np.where(has[:, None], p, -1.0), axis=1), -1)
        result["per_input"][name] = eval_at_threshold(conf[eval_mask], has[eval_mask], (has & (pred == y))[eval_mask], gidx, n_groups, primary["selection"]["threshold"], counts)
        result["per_input"][name]["note"] = "descriptive: same temperature and threshold as the app-style hypothesis, folds 3 and 4"

    # --- section 12: synthetic documents (confidence distribution; not accuracy on real content)
    p_cal, has_cal = per_variant_conf["calibrated"][0], per_variant_conf["calibrated"][1]
    units = [{"idx": i, "fold": r["fold"], "group": r["group"], "label": r["label"]} for i, r in enumerate(recs) if has_cal[i] and r["fold"] in EVAL_FOLDS]
    rng = np.random.default_rng(SEED)
    docs = sample_documents(units, rng)
    result["synthetic_documents"] = score_documents(d, docs, recs, labels, primary["selection"]["threshold"], variants["calibrated"], pp, idx_of)

    # --- the number shown equals the number evaluated (a stop condition)
    result["shown_equals_evaluated"] = check_shown_equals_evaluated(bc, models, recs, inputs["app"], per_variant_conf["calibrated"], variants["calibrated"], labels)
    return result


def score_documents(d: TaskData, docs: list[dict], recs: list[dict], labels: list[str], threshold, temperature: float, pp, idx_of: dict) -> dict:
    """Aggregated confidence of each synthetic document (the pieces of its recordings), grouped by k and type."""
    rec_pieces = collections.defaultdict(list)
    for j, o in enumerate(d.owner):
        rec_pieces[int(o)].append(j)
    sel, owner = [], []
    for di, doc in enumerate(docs):
        for ri in doc["idx"]:
            sel += rec_pieces[ri]
            owner += [di] * len(rec_pieces[ri])
    sel = np.array(sel, dtype=np.int64)
    p, has = aggregate_all(d.logits[:, sel, :], np.array(owner, dtype=np.int64), d.plen[sel], len(docs), temperature, pp)
    conf, pred = p.max(axis=1), p.argmax(axis=1)
    rows = collections.defaultdict(list)
    for di, doc in enumerate(docs):
        rows[(doc["k"], doc["type"])].append(di)
    out = {"note": "descriptive: shows how averaging changes the confidence distribution; synthetic documents are not real-video evidence and no threshold was refitted",
           "documents": len(docs), "by_k_and_type": []}
    for (k, typ), ids in sorted(rows.items()):
        c = conf[ids]
        entry = {"k": k, "type": typ, "documents": len(ids), "confidence_quantiles": {str(q): float(np.percentile(c, q)) for q in QUANTILES},
                 "mean_confidence": float(c.mean()), "coverage_at_threshold": float((c >= threshold).mean()) if threshold is not None else None}
        if typ == "same_label":
            right = np.array([pred[i] == idx_of[docs[i]["label"]] for i in ids])
            acc = c >= threshold if threshold is not None else np.zeros(len(ids), bool)
            entry.update({"accepted": int(acc.sum()), "precision_of_accepted": float(right[acc].mean()) if acc.any() else None,
                          "accuracy_all_documents": float(right.mean())})
        out["by_k_and_type"].append(entry)
    return out


def check_shown_equals_evaluated(bc, models, recs, texts, variant, temperature, labels) -> dict:
    """200 recordings through the app's classify(): the label must be identical and confidence_raw equal to the evaluated value within 1e-9."""
    p, has, conf, pred, correct = variant
    rng = np.random.default_rng(SEED)
    pool = [i for i in range(len(recs)) if has[i]]
    sample = sorted(rng.choice(pool, size=min(CHECK_SAMPLE, len(pool)), replace=False).tolist())
    worst, bad = 0.0, []
    for i in sample:
        shown = bc.classify(models[recs[i]["fold"]], texts[recs[i]["recording_id"]], temperature=temperature)
        diff = abs(shown["confidence_raw"] - float(conf[i]))
        worst = max(worst, diff)
        if shown["label"] != labels[int(pred[i])] or diff > 1e-9:
            bad.append({"recording_id": recs[i]["recording_id"], "shown": [shown["label"], shown["confidence_raw"]], "evaluated": [labels[int(pred[i])], float(conf[i])]})
    return {"checked": len(sample), "max_abs_difference": worst, "mismatches": len(bad), "first_mismatches": bad[:3], "identical": not bad}


# ================================================================================================ outputs
def _py(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def descriptive(hyps: dict, manifest_rows: list[dict], results: dict) -> dict:
    """Context numbers for the report (descriptive, not criteria): what abstention buys, the app-style word error rate against P2, what the
    app's Auto language detection would have done, and how the audio was cut."""
    from research.m2 import m2_common as mc

    ref = {r["recording_id"]: r for r in manifest_rows}
    out = {"no_abstention": {}, "wer_strict": {}, "auto_detection": {}, "segments": {}, "app_step_seconds": {}}
    for t, r in results.items():
        last = r["curves"]["calibrated"][-1]                          # the lowest threshold: every recording with text
        out["no_abstention"][t] = {"precision": last["precision"], "coverage": last["coverage"], "accepted": last["accepted"]}
    p2_wer = {p3.BM: 0.276, p3.SIB: 0.543}
    for ds in (p3.BM, p3.SIB):
        rs = [r for r in hyps.values() if r["dataset"] == ds]
        w = mc.pooled_error_rates([ref[r["recording_id"]]["reference"] for r in rs], [r.get("transcript") or "" for r in rs], "strict")
        out["wer_strict"][ds] = {"app_style": w["wer"], "p2_whole_clip_gpu": p2_wer[ds], "recordings": len(rs)}
        det = [r for r in rs if r.get("detected_language")]
        langs = collections.Counter(r["detected_language"] for r in det)
        out["auto_detection"][ds] = {"recordings": len(det), "detected_bangla": langs.get("bn", 0), "share_bangla": langs.get("bn", 0) / len(det),
                                     "other_languages": {k: v for k, v in langs.most_common(6) if k != "bn"},
                                     "median_probability": float(np.median([r["detected_probability"] for r in det]))}
        segs = collections.Counter(min(r.get("n_segments", 0), 5) for r in rs)
        out["segments"][ds] = {("5 or more" if k == 5 else str(k)): v for k, v in sorted(segs.items())}
        out["app_step_seconds"][ds] = {"median": float(np.median([r["seconds"] for r in rs if "seconds" in r])), "total_hours": sum(r["seconds"] for r in rs if "seconds" in r) / 3600}
    return out


def write_outputs(results: dict, out: Path, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "a7_results.json").write_text(json.dumps({"meta": meta, "tasks": results}, indent=1, ensure_ascii=False, default=_py) + "\n", encoding="utf-8", newline="\n")
    with open(out / "a7_precision_coverage.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task", "variant", "threshold", "accepted", "coverage", "precision"])
        for t, r in results.items():
            for v, rows in r["curves"].items():
                for x in rows:
                    w.writerow([t, v, f"{x['threshold']:.10f}", x["accepted"], f"{x['coverage']:.6f}", f"{x['precision']:.6f}"])
    with open(out / "a7_reliability.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task", "variant", "bin", "lo", "hi", "n", "mean_confidence", "accuracy"])
        for t, r in results.items():
            for v, rel in r["reliability"].items():
                for x in rel["rows"]:
                    w.writerow([t, v, x["bin"], f"{x['lo']:.4f}", f"{x['hi']:.4f}", x["n"], "" if x["mean_confidence"] is None else f"{x['mean_confidence']:.6f}", "" if x["accuracy"] is None else f"{x['accuracy']:.6f}"])
    with open(out / "a7_synthetic_documents.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["task", "k", "type", "documents", "q5", "q25", "q50", "q75", "q95", "mean_confidence", "coverage_at_threshold", "accepted", "precision_of_accepted", "accuracy_all_documents"])
        for t, r in results.items():
            for e in r["synthetic_documents"]["by_k_and_type"]:
                q = e["confidence_quantiles"]
                w.writerow([t, e["k"], e["type"], e["documents"], *[f"{q[str(x)]:.4f}" for x in QUANTILES], f"{e['mean_confidence']:.4f}",
                            "" if e["coverage_at_threshold"] is None else f"{e['coverage_at_threshold']:.4f}", e.get("accepted", ""),
                            "" if e.get("precision_of_accepted") is None else f"{e['precision_of_accepted']:.4f}", "" if "accuracy_all_documents" not in e else f"{e['accuracy_all_documents']:.4f}"])
    figures(results, out)


def figures(results: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for t, r in results.items():
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        for ax, v in zip(axes[:2], ("uncalibrated", "calibrated")):
            rows = [x for x in r["reliability"][v]["rows"] if x["n"]]
            lo = 1.0 / len(r["labels"])
            ax.plot([lo, 1], [lo, 1], color="#999999", lw=1, ls="--")
            ax.plot([x["mean_confidence"] for x in rows], [x["accuracy"] for x in rows], "o-", color="#2a78d6")
            for x in rows:
                ax.annotate(str(x["n"]), (x["mean_confidence"], x["accuracy"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
            ax.set_title(f"{t}: {v} (ECE {r['reliability'][v]['ece']:.3f})", fontsize=10)
            ax.set_xlabel("mean confidence in bin")
            ax.set_ylabel("accuracy in bin")
            ax.set_xlim(lo - 0.02, 1.02)
            ax.set_ylim(0, 1.02)
        ax = axes[2]
        for v, color in (("uncalibrated", "#eb6834"), ("calibrated", "#2a78d6")):
            ax.plot([x["coverage"] for x in r["curves"][v]], [x["precision"] for x in r["curves"][v]], color=color, label=v)
        ax.axhline(r["target"], color="#999999", lw=1, ls="--")
        ax.set_title(f"{t}: precision against coverage, folds 3 and 4", fontsize=10)
        ax.set_xlabel("coverage")
        ax.set_ylabel("precision of accepted")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"a7_{t}_reliability_and_coverage.png", dpi=110)
        plt.close(fig)


def render_report(results: dict, meta: dict) -> str:
    L = ["# A7a: confidence, abstention and thresholds for the Bangla sentiment and topic models", "",
         "Specification: `A7_CALIBRATION.md` (frozen 19 November 2026 before any A7 result; notes 1 and 2). Post-hoc with respect to P3 (untouched), "
         "pre-specified for its own numbers. **Thresholds are validated only for the P3 fold models; their transfer to the app's models is not validated. "
         "Reliability on real video (spontaneous, noisy or code-mixed speech) has not been measured.**", "",
         f"Inputs: app-style XLS-R hypotheses from the app at `{meta['hypotheses_app_commit'][:12]}` (5,756 of 5,756 verified), scored by the P3 fold models with the app's own "
         f"`nlp.bangla_classifier` at `{meta['product_commit'][:12]}`. Folds 0 to 2 select (temperature, threshold); folds 3 and 4 evaluate. Intervals: 95 % percentile, "
         f"{N_BOOT:,} draws of whole sentence groups, seed {SEED}.", ""]
    for t, r in results.items():
        cal, unc = r["variants"]["calibrated"], r["variants"]["uncalibrated"]
        L += [f"## {t.capitalize()} ({r['dataset']}, {len(r['labels'])} classes, target precision {r['target']})", "",
              f"Recordings: {r['selection_recordings']:,} for selection (folds 0 to 2), {r['evaluation_recordings']:,} for evaluation (folds 3 and 4).", "",
              f"**Temperature** (fitted on folds 0 to 2): {r['temperature_fit']['temperature']:.3f} (mean NLL {r['temperature_fit']['nll']:.4f}, at T=1 {r['temperature_fit']['nll_at_1']:.4f}"
              f"{'; at the edge of the grid' if r['temperature_fit']['at_grid_edge'] else ''}).", "",
              "| Variant | Threshold (folds 0-2) | Selection: accepted, precision | Folds 3-4: accepted | Coverage [95 %] | Precision [95 %] | Verdict |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, v in (("calibrated (primary)", cal), ("uncalibrated (reference)", unc)):
            s, e = v["selection"], v["evaluation"]
            thr = "none" if s["threshold"] is None else f"{s['threshold']:.4f}"
            sel = "n/a" if s["threshold"] is None else f"{s['accepted']}, {s['precision']:.3f}"
            prec = "n/a" if e["precision"] is None else f"{e['precision']:.3f} [{e['precision_ci'][0]:.3f}, {e['precision_ci'][1]:.3f}]"
            L.append(f"| {name} | {thr} | {sel} | {e['accepted']} of {e['recordings']} | {e['coverage']:.3f} [{e['coverage_ci'][0]:.3f}, {e['coverage_ci'][1]:.3f}] | {prec} | **{v['verdict']['verdict']}** |")
        L += ["", f"Verdict reason (calibrated): {cal['verdict']['why']}. Abstention on folds 3 and 4: {cal['evaluation']['abstained']} of {cal['evaluation']['recordings']} recordings "
              f"({cal['evaluation']['recordings_without_text']} without any text).", ""]
        c = r["calibration_comparison"]
        if "ece_calibrated" in c:
            L += [f"**Calibration, folds 3 and 4:** ECE {c['ece_uncalibrated']:.3f} [{c['ece_uncalibrated_ci'][0]:.3f}, {c['ece_uncalibrated_ci'][1]:.3f}] before, "
                  f"{c['ece_calibrated']:.3f} [{c['ece_calibrated_ci'][0]:.3f}, {c['ece_calibrated_ci'][1]:.3f}] after; change {c['ece_change']:+.3f} [{c['ece_change_ci'][0]:+.3f}, {c['ece_change_ci'][1]:+.3f}]. "
                  f"Mean NLL {c['nll_uncalibrated']:.4f} before, {c['nll_calibrated']:.4f} after.", ""]
        L += ["Per true class (calibrated, folds 3 and 4):", "", "| Class | Recordings | Abstained | Abstention rate | Predicted and accepted | Precision of that prediction |", "| --- | --- | --- | --- | --- | --- |"]
        for lab, pc in cal["evaluation"]["per_class"].items():
            pr = "n/a" if pc["precision_of_predicted_class"] is None else f"{pc['precision_of_predicted_class']:.3f}"
            L.append(f"| {lab} | {pc['recordings']} | {pc['abstained']} | {pc['abstention_rate']:.3f} | {pc['predicted_accepted']} | {pr} |")
        L += ["", "Same temperature and threshold on other inputs (descriptive, folds 3 and 4):", "", "| Input | Accepted | Coverage | Precision |", "| --- | --- | --- | --- |"]
        for name, label in (("gold", "gold transcript"), ("p2", "P2 XLS-R hypothesis (whole clip, GPU)")):
            e = r["per_input"][name]
            L.append(f"| {label} | {e['accepted']} of {e['recordings']} | {e['coverage']:.3f} | {'n/a' if e['precision'] is None else f'{e['precision']:.3f}'} |")
        L += ["", "Synthetic multi-sentence documents (descriptive: how averaging changes the confidence distribution; not document-level accuracy on real content, no threshold refitted):", "",
              "| k | Type | Documents | Median confidence [5th, 95th] | Coverage at threshold | Precision of accepted |", "| --- | --- | --- | --- | --- | --- |"]
        for e in r["synthetic_documents"]["by_k_and_type"]:
            q = e["confidence_quantiles"]
            cov = "n/a" if e["coverage_at_threshold"] is None else f"{e['coverage_at_threshold']:.3f}"
            pa = "-" if e["type"] != "same_label" else ("n/a" if e.get("precision_of_accepted") is None else f"{e['precision_of_accepted']:.3f}")
            L.append(f"| {e['k']} | {e['type']} | {e['documents']} | {q['50']:.3f} [{q['5']:.3f}, {q['95']:.3f}] | {cov} | {pa} |")
        s = r["shown_equals_evaluated"]
        L += ["", f"**Shown equals evaluated:** {s['checked']} recordings scored through the app's `classify()`: identical labels and `confidence_raw` within {s['max_abs_difference']:.2e}: **{'yes' if s['identical'] else 'NO'}**.", "",
              f"![{t}](a7_{t}_reliability_and_coverage.png)", ""]
    d = meta["descriptive"]
    L += ["## Context (descriptive, not criteria)", "",
          "**What abstention buys** (calibrated, folds 3 and 4): " + "; ".join(
              f"{t}: precision {d['no_abstention'][t]['precision']:.3f} with no abstention (all {d['no_abstention'][t]['accepted']} recordings with text) against "
              f"{results[t]['variants']['calibrated']['evaluation']['precision']:.3f} at the threshold, which answers {results[t]['variants']['calibrated']['evaluation']['coverage']:.1%} of recordings"
              for t in results) + ".", "",
          "**App-style transcripts against P2** (strict word error rate, all reported recordings): " + "; ".join(
              f"{ds} {w['app_style'] * 100:.1f} % against {w['p2_whole_clip_gpu'] * 100:.1f} % (whole clip, GPU)" for ds, w in d["wer_strict"].items()) + ".", "",
          "**What Auto language detection would have done** (Whisper `base`, the app's `detect_language`, on the MP3 the app makes): " + "; ".join(
              f"{ds}: {a['detected_bangla']} of {a['recordings']} recordings ({a['share_bangla']:.1%}) detected as Bangla, median probability of the detected language {a['median_probability']:.2f}, "
              f"most common other detections {a['other_languages']}" for ds, a in d["auto_detection"].items()) + ". "
          "The rest would not reach the Bangla pathway unless the user chooses Bangla.", "",
          "**Segments per recording:** " + "; ".join(f"{ds} {v}" for ds, v in d["segments"].items()) + ". "
          "The two recordings with zero segments are the two very quiet clips of note 3.", "",
          "**App step time per recording** (feature step plus decoding, one recording at a time): " + "; ".join(
              f"{ds} median {a['median']:.2f} s, total {a['total_hours']:.1f} h" for ds, a in d["app_step_seconds"].items()) + ".", ""]
    L += ["## What this does and does not show", "",
          "- The verdicts are for the **P3 cross-validation models** scoring **read speech** decoded by the app's pipeline. They say nothing about the app's final models "
          "(trained on all sentences, with no held-out data) or about real video.",
          "- Thirty accepted predictions is only a minimum-sample safeguard; read the intervals and the accepted counts.",
          "- Synthetic documents are a best case for single-label content and are not evidence of real-video reliability."]
    return "\n".join(L) + "\n"


# ================================================================================================ the run
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--product", default=str(ROOT / "scratch" / "a7_product"))
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--hypotheses", default=str(rg.OUT))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    args = ap.parse_args(argv)
    for name in ("product", "bundle", "hypotheses", "out"):            # absolute now: the run changes into the product worktree
        setattr(args, name, str(Path(getattr(args, name)).resolve()))
    t0 = time.time()
    try:
        gate = rg.verify(Path(args.hypotheses))
        if not gate["ok"]:
            raise Stop(f"the regeneration is not complete and verified: {json.dumps(gate)}")
        manifest = json.loads((OUT_DIR / "fold_models_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("stop"):
            raise Stop(f"the fold-model export stopped: {manifest['stop']}")
        check_bundle(Path(args.bundle), manifest)
        research_head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        manifest_rows = list(csv.DictReader((ROOT / "research" / "outputs" / "m2" / "p1" / "manifest.csv").open(encoding="utf-8", newline="")))
        hyps, p2 = load_hypotheses(Path(args.hypotheses)), p2_xlsr_texts()
        out_dir = Path(args.out).resolve()
        bundle = Path(args.bundle).resolve()
        bc, product_head = load_app_classifier(Path(args.product).resolve())
        results, draws_cache = {}, {}
        for task in args.tasks:
            spec = TASKS[task]
            models = {str(k): bc.load_model(bundle / task / f"fold{k}") for k in range(5)}
            print(f"{task}: scoring {sum(1 for r in manifest_rows if r['dataset'] == spec['dataset'] and r['recording_id'] in hyps):,} recordings with 5 fold models", flush=True)
            results[task] = analyse_task(task, spec, bc, models, manifest_rows, hyps, p2, draws_cache)
            r = results[task]
            print(f"  T={r['temperature_fit']['temperature']:.3f}; calibrated threshold {r['variants']['calibrated']['selection']['threshold']}; "
                  f"verdict {r['variants']['calibrated']['verdict']['verdict']}; shown equals evaluated: {r['shown_equals_evaluated']['identical']}", flush=True)
            if not r["shown_equals_evaluated"]["identical"]:
                raise Stop(f"{task}: the confidence shown by the app differs from the evaluated confidence: {r['shown_equals_evaluated']['first_mismatches']}")
        import torch
        meta = {"spec": "research/m2/A7_CALIBRATION.md (notes 1 and 2)", "research_commit": research_head, "product_commit": product_head, "hypotheses_app_commit": rg.APP_COMMIT,
                "hypotheses_sha256": hashlib.sha256(Path(args.hypotheses).read_bytes()).hexdigest(), "fold_models_manifest_sha256": hashlib.sha256((OUT_DIR / "fold_models_manifest.json").read_bytes()).hexdigest(),
                "gate": gate, "seed": SEED, "n_boot": N_BOOT, "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "seconds": round(time.time() - t0)}
        meta["descriptive"] = descriptive(hyps, manifest_rows, results)
        write_outputs(results, out_dir, meta)
        (out_dir / "A7_REPORT.md").write_text(render_report(results, meta), encoding="utf-8", newline="\n")
        print(f"A7a results written to {out_dir} in {meta['seconds']} s")
    except Stop as e:
        print(f"STOP (A7_CALIBRATION.md): {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
