"""Per-label thresholds, "Not sure" abstention and the post-processing bundle (PREREG section 9).

A model's raw output is a dict of probability matrices (n, 16):
  sigmoid models (objective A, B, TF-IDF + LR):  {"main": P}
  objective D:                                   {"primary": softmax P, "secondary": sigmoid P}

`fit_post` fits, on dev only and per language, the calibration (Platt per label on sigmoid heads,
temperature on the softmax head) and the per-label thresholds (max per-label F1 on a grid; a global
fallback threshold, max micro-F1, for labels with fewer than `min_dev_pos` dev positives).
`apply_post` turns raw output into calibrated scores, a label set (at most `max_labels`, highest
first), a primary topic or -1 = "Not sure" when no label passes.

For D the label set is {j: softmax_j >= t_j} union {j: secondary_j >= t2_j}. t is tuned first on
the softmax scores; t2 is then tuned per label on the union (it may be "never", 1.01, when the
secondary head only hurts F1 on dev). Primary = softmax argmax if it passes, else the best label
that passes.
"""
from __future__ import annotations

import numpy as np

from research.stage_c import calibrate as cal

NEVER = 1.01


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def grid(n: int = 99) -> np.ndarray:
    return np.round(np.linspace(0.01, 0.99, n), 4)


def best_threshold(s: np.ndarray, y: np.ndarray, g: np.ndarray, base: np.ndarray | None = None) -> tuple[float, float]:
    """Threshold on s maximising F1 of (base OR s >= t) against y. Ties -> lowest t. Includes NEVER."""
    cands = np.append(g, NEVER)
    pred = s[None, :] >= cands[:, None]
    if base is not None:
        pred |= base[None, :].astype(bool)
    y = y.astype(bool)
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = (~pred & y).sum(1)
    f = _f1(tp, fp, fn)
    k = int(np.argmax(f))
    return float(cands[k]), float(f[k])


def tune_thresholds(S: np.ndarray, Y: np.ndarray, active: np.ndarray, g: np.ndarray, min_pos: int,
                    base: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    K = S.shape[1]
    t = np.full(K, NEVER)
    status = ["untrained"] * K
    enough = [j for j in range(K) if active[j] and Y[:, j].sum() >= min_pos]
    for j in enough:
        t[j], _ = best_threshold(S[:, j], Y[:, j], g, None if base is None else base[:, j])
        status[j] = "per-label"
    # global fallback: one threshold maximising micro-F1 over the labels that had enough positives
    if enough:
        cands = np.append(g, NEVER)
        Yb = Y[:, enough].astype(bool)
        Sb = S[:, enough]
        Bb = np.zeros_like(Yb) if base is None else base[:, enough].astype(bool)
        f = []
        for c in cands:
            p = (Sb >= c) | Bb
            f.append(float(_f1((p & Yb).sum(), (p & ~Yb).sum(), (~p & Yb).sum())))
        tg = float(cands[int(np.argmax(f))])
    else:
        tg = 0.5
    for j in range(K):
        if active[j] and status[j] == "untrained":
            t[j], status[j] = tg, "global fallback"
    return t, status


def calibrate_raw(raw: dict, post: dict) -> dict:
    out = {}
    if "main" in raw:
        out["main"] = cal.platt_apply(raw["main"], post["cal_main"])
    if "primary" in raw:
        out["primary"] = cal.temperature_apply(raw["primary"], post["cal_primary"])
        out["secondary"] = cal.platt_apply(raw["secondary"], post["cal_secondary"])
    return out


def fit_post(raw: dict, Y: np.ndarray, cfg_post: dict) -> dict:
    """Calibration + thresholds on one dev set (one language). Y: binary gold (n, 16)."""
    g = grid(cfg_post.get("threshold_grid", 99))
    m = cfg_post["min_dev_pos_for_label_threshold"]
    post: dict = {"max_labels": cfg_post["max_labels"], "n_dev": int(len(Y))}
    if "main" in raw:
        active = raw["main"].max(axis=0) > 0
        post["cal_main"] = cal.platt_fit(raw["main"], Y, active)
        C = cal.platt_apply(raw["main"], post["cal_main"])
        post["t_main"], post["t_main_status"] = tune_thresholds(C, Y, active, g, m)
    else:
        active = raw["primary"].max(axis=0) > 0
        target = Y.astype(float)
        target = np.divide(target, target.sum(1, keepdims=True), out=np.zeros_like(target),
                           where=target.sum(1, keepdims=True) > 0)
        post["cal_primary"] = cal.temperature_fit(raw["primary"], target)
        Cp = cal.temperature_apply(raw["primary"], post["cal_primary"])
        post["t_primary"], post["t_primary_status"] = tune_thresholds(Cp, Y, active, g, m)
        act2 = raw["secondary"].max(axis=0) > 0
        post["cal_secondary"] = cal.platt_fit(raw["secondary"], Y, act2)
        Cs = cal.platt_apply(raw["secondary"], post["cal_secondary"])
        base = Cp >= post["t_primary"]
        post["t_secondary"], post["t_secondary_status"] = tune_thresholds(Cs, Y, act2, g, m, base=base)
    return post


def apply_post(raw: dict, post: dict) -> dict:
    """-> {"scores": calibrated ranking scores, "pred": bool (n,16), "primary": int (n,), -1 = Not sure}."""
    C = calibrate_raw(raw, post)
    if "main" in C:
        S = C["main"]
        passed = S >= post["t_main"]
        rank = np.where(passed, S, -1.0)
        first = rank.argmax(1)                       # best passing label
    else:
        S, S2 = C["primary"], C["secondary"]
        p1 = S >= post["t_primary"]
        p2 = S2 >= post["t_secondary"]
        passed = p1 | p2
        rank = np.where(p1, S, np.where(p2, S2, -1.0))
        top = S.argmax(1)
        first = np.where(p1[np.arange(len(S)), top], top, rank.argmax(1))
    any_pass = passed.any(1)
    primary = np.where(any_pass, first, -1)
    # keep at most max_labels, highest calibrated score first; the primary always stays
    order = np.argsort(-rank, axis=1, kind="stable")[:, :post["max_labels"]]
    keep = np.zeros_like(passed)
    np.put_along_axis(keep, order, True, axis=1)
    pred = passed & keep
    rows = np.flatnonzero(any_pass)
    pred[rows, primary[rows]] = True
    return {"scores": S, "pred": pred, "primary": primary}


def crossfit(raw: dict, Y: np.ndarray, folds: np.ndarray, cfg_post: dict) -> dict:
    """Out-of-fold post-processing on dev: fit on the other fold(s), apply to each fold."""
    n = len(Y)
    out = {"scores": np.zeros((n, Y.shape[1])), "pred": np.zeros((n, Y.shape[1]), bool), "primary": np.full(n, -1)}
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        post = fit_post({h: v[tr] for h, v in raw.items()}, Y[tr], cfg_post)
        res = apply_post({h: v[te] for h, v in raw.items()}, post)
        for key in out:
            out[key][te] = res[key]
    return out
