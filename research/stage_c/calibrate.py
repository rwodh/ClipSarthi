"""Calibration (PREREG section 9): temperature scaling for softmax heads, Platt per label for sigmoid
heads, both fitted on the dev set only. ECE, Brier score and reliability tables.

Both work on probabilities, so they apply equally to E1 (head on the mean embedding) and E2 (mean of
chunk probabilities): sigmoid -> logit(p), softmax -> log(p), then the fitted scale.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


# ----------------------------------------------------------------------------- Platt

def platt_fit_one(p: np.ndarray, y: np.ndarray) -> tuple[float, float, str]:
    """(a, b, status) with calibrated = sigmoid(a * logit(p) + b). Identity if y has one class."""
    if y.sum() == 0 or y.sum() == len(y):
        return 1.0, 0.0, "identity (dev has one class only)"
    z = _logit(p)

    def nll(theta):
        a, b = theta
        s = a * z + b
        return np.mean(np.logaddexp(0, s) - y * s) + 1e-4 * (a - 1) ** 2

    res = minimize(nll, x0=np.array([1.0, 0.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), "fitted"


def platt_fit(P: np.ndarray, Y: np.ndarray, active: np.ndarray | None = None) -> dict:
    K = P.shape[1]
    a, b, status = np.ones(K), np.zeros(K), []
    for j in range(K):
        if active is not None and not active[j]:
            status.append("identity (untrained label)")
            continue
        a[j], b[j], s = platt_fit_one(P[:, j], Y[:, j].astype(float))
        status.append(s)
    return {"kind": "platt", "a": a, "b": b, "status": status}


def platt_apply(P: np.ndarray, cal: dict) -> np.ndarray:
    out = _sigmoid(np.asarray(cal["a"]) * _logit(P) + np.asarray(cal["b"]))
    return np.where(P > 0, out, 0.0)     # untrained / empty stays 0


# ----------------------------------------------------------------------------- temperature

def temperature_fit(P: np.ndarray, target: np.ndarray) -> dict:
    """T minimising NLL of softmax(log P / T) against soft targets (rows sum to 1)."""
    rows = target.sum(axis=1) > 0
    if not rows.any():
        return {"kind": "temperature", "T": 1.0, "status": "identity (no dev targets)"}
    L = np.log(np.clip(P[rows], 1e-12, 1.0))
    t = target[rows]

    def nll(T):
        Z = L / T
        Z = Z - Z.max(axis=1, keepdims=True)
        logp = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
        return -(t * logp).sum(axis=1).mean()

    res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return {"kind": "temperature", "T": float(res.x), "status": "fitted"}


def temperature_apply(P: np.ndarray, cal: dict) -> np.ndarray:
    live = P > 0
    Z = np.where(live, np.log(np.clip(P, 1e-12, 1.0)) / cal["T"], -np.inf)
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.where(live, np.exp(Z), 0.0)
    s = E.sum(axis=1, keepdims=True)
    return np.divide(E, s, out=np.zeros_like(E), where=s > 0)


# ----------------------------------------------------------------------------- metrics

def reliability_table(p: np.ndarray, y: np.ndarray, bins: int = 15) -> list[dict]:
    """Equal-width bins over [0, 1]: count, mean confidence, observed frequency."""
    p, y = np.asarray(p, float).ravel(), np.asarray(y, float).ravel()
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    out = []
    for k in range(bins):
        m = idx == k
        n = int(m.sum())
        out.append({"lo": float(edges[k]), "hi": float(edges[k + 1]), "n": n,
                    "conf": float(p[m].mean()) if n else None, "freq": float(y[m].mean()) if n else None})
    return out


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    tab = reliability_table(p, y, bins)
    n = sum(r["n"] for r in tab)
    if n == 0:
        return float("nan")
    return float(sum(r["n"] * abs(r["conf"] - r["freq"]) for r in tab if r["n"]) / n)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_report(P: np.ndarray, Y: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict:
    """Pooled (label x item) ECE/Brier over the given label columns, macro ECE, top-label ECE."""
    cols = np.flatnonzero(labels)
    if len(cols) == 0 or len(P) == 0:
        return {"ece_pooled": None, "ece_macro": None, "ece_top_label": None, "brier": None, "reliability": []}
    p, y = P[:, cols], Y[:, cols]
    top = P.argmax(axis=1)
    top_conf = P[np.arange(len(P)), top]
    top_hit = Y[np.arange(len(P)), top]
    return {"ece_pooled": ece(p, y, bins), "ece_macro": float(np.mean([ece(p[:, j], y[:, j], bins) for j in range(p.shape[1])])),
            "ece_top_label": ece(top_conf, top_hit, bins), "brier": brier(p, y),
            "reliability": reliability_table(p, y, bins)}
