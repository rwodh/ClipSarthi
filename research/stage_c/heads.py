"""Linear heads on frozen embeddings for objectives A, B and D (plan section 2; PREREG section 8).

Label matrix y: int8 (n, 16), 1 = positive, 0 = known negative, -1 = unknown. Other is never a
column, so it is never a training target.

  A  assume-negative one-vs-rest: sigmoid per label, BCE with every unknown read as 0.
  B  masked binary loss: sigmoid per label, BCE only on known cells (1 or 0); unknowns ignored.
     Public sources give no 0 cells, so on public data B sees positives only. That is the plan's
     reason for calling B an ablation; the run reports what it does rather than patching it.
  D  primary softmax over the topics that have training positives (soft target spread over an
     item's positives) + a multi-label secondary head trained only where reliable negatives
     exist. No C2 dev labels and no approved incompatibility list (D12) exist yet, so the
     secondary head is trained on A-style negatives and flagged PROVISIONAL.

Features are standardised with the training mean and std (stored with the head). A label with no
training positive is "untrained": its sigmoid output is 0 and it has no softmax class.
Training: full-data Adam, fixed epochs, seeded, L2 via weight decay. Deterministic on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

K = 16


@dataclass
class LinearHead:
    kind: str                      # "sigmoid" | "softmax"
    mean: np.ndarray
    std: np.ndarray
    W: np.ndarray                  # (d, K)
    b: np.ndarray                  # (K,)
    trained: np.ndarray            # (K,) bool
    info: dict = field(default_factory=dict)

    def logits(self, X: np.ndarray) -> np.ndarray:
        Z = ((X - self.mean) / self.std) @ self.W + self.b
        if self.kind == "softmax":
            Z = np.where(self.trained, Z, -np.inf)
        return Z

    def probs(self, X: np.ndarray) -> np.ndarray:
        Z = self.logits(X)
        if self.kind == "softmax":
            Z = Z - Z.max(axis=1, keepdims=True)
            E = np.exp(Z)
            return E / E.sum(axis=1, keepdims=True)
        P = 1.0 / (1.0 + np.exp(-np.clip(Z, -50, 50)))
        return np.where(self.trained, P, 0.0)

    def to_dict(self, prefix: str) -> dict:
        return {f"{prefix}_{k}": v for k, v in
                {"mean": self.mean, "std": self.std, "W": self.W, "b": self.b, "trained": self.trained}.items()} | \
               {f"{prefix}_kind": np.asarray(self.kind)}

    @classmethod
    def from_dict(cls, d: dict, prefix: str) -> "LinearHead":
        return cls(kind=str(d[f"{prefix}_kind"]), mean=d[f"{prefix}_mean"], std=d[f"{prefix}_std"],
                   W=d[f"{prefix}_W"], b=d[f"{prefix}_b"], trained=d[f"{prefix}_trained"].astype(bool))


def masked_bce(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Mean BCE over cells where mask == 1, rows weighted by w. Masked cells add nothing."""
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    loss = loss * mask * w[:, None]
    return loss.sum() / (mask * w[:, None]).sum().clamp(min=1e-12)


def soft_ce(logits: torch.Tensor, target: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits, dim=1)
    return -((target * logp).sum(1) * w).sum() / w.sum().clamp(min=1e-12)


def _standardise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return mean.astype(np.float32), np.where(std > 1e-8, std, 1.0).astype(np.float32)


def _fit(X: np.ndarray, kind: str, Y: np.ndarray, M: np.ndarray, w: np.ndarray, trained: np.ndarray,
         cfg: dict, seed: int) -> LinearHead:
    torch.manual_seed(seed)
    mean, std = _standardise(X)
    Xt = torch.from_numpy(((X - mean) / std).astype(np.float32))
    Yt, Mt, wt = (torch.from_numpy(a.astype(np.float32)) for a in (Y, M, w))
    lin = torch.nn.Linear(X.shape[1], K)
    opt = torch.optim.Adam(lin.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n, bs = len(Xt), cfg["batch_size"]
    g = torch.Generator().manual_seed(seed)
    mask_cls = torch.from_numpy(np.where(trained, 0.0, -1e9).astype(np.float32))
    for _ in range(cfg["epochs"]):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            z = lin(Xt[idx])
            if kind == "softmax":
                loss = soft_ce(z + mask_cls, Yt[idx], wt[idx])
            else:
                loss = masked_bce(z, Yt[idx], Mt[idx], wt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    W = lin.weight.detach().numpy().T.copy()
    b = lin.bias.detach().numpy().copy()
    return LinearHead(kind, mean, std, W, b, trained.copy())


def train_objective(objective: str, X: np.ndarray, y: np.ndarray, cfg: dict, seed: int,
                    sample_weight: np.ndarray | None = None) -> dict[str, LinearHead]:
    """Heads for one objective. Returns {"main": head} for A/B; {"primary", "secondary"} for D."""
    if y.shape[1] != K:
        raise ValueError("label matrix must have 16 topic columns (Other is never a column)")
    w = np.ones(len(X), dtype=np.float32) if sample_weight is None else sample_weight.astype(np.float32)
    pos = (y == 1)
    has_pos = pos.any(axis=0)
    if objective == "A":
        h = _fit(X, "sigmoid", pos.astype(np.float32), np.ones_like(y, dtype=np.float32), w, has_pos, cfg, seed)
        h.info = {"objective": "A", "negatives": "all unknowns = 0"}
        return {"main": h}
    if objective == "B":
        known = (y != -1)
        h = _fit(X, "sigmoid", pos.astype(np.float32), known.astype(np.float32), w, known.any(axis=0) & has_pos, cfg, seed)
        h.info = {"objective": "B", "negatives": "known 0 cells only (unknowns masked)",
                  "known_negative_cells": int((y == 0).sum())}
        return {"main": h}
    if objective == "D":
        rows = pos.any(axis=1)
        target = pos[rows].astype(np.float32)
        target /= target.sum(axis=1, keepdims=True)
        prim = _fit(X[rows], "softmax", target, np.ones_like(target), w[rows], has_pos, cfg, seed)
        prim.info = {"objective": "D", "role": "primary softmax", "soft_targets": "uniform over positives"}
        reliable = bool((y == 0).any())
        # With explicit negatives: train only on known cells. Without: A-style, flagged provisional.
        mask = (y != -1) if reliable else np.ones_like(y, dtype=bool)
        sec = _fit(X, "sigmoid", pos.astype(np.float32), mask.astype(np.float32), w,
                   has_pos & mask.any(axis=0), cfg, seed + 1)
        sec.info = {"objective": "D", "role": "secondary multi-label",
                    "negatives": "explicit 0 cells" if reliable else "A-style (unknown = 0)",
                    "provisional": True,
                    "why_provisional": "no C2 dev labels and no approved incompatibility list (D12) yet"}
        return {"primary": prim, "secondary": sec}
    raise ValueError(f"objective {objective!r} is not in this run (A, B, D)")


def head_scores(heads: dict[str, LinearHead], X: np.ndarray) -> dict[str, np.ndarray]:
    """Uncalibrated probabilities per head ('main' or 'primary' + 'secondary')."""
    return {name: h.probs(X) for name, h in heads.items()}


def head_logits(heads: dict[str, LinearHead], X: np.ndarray) -> dict[str, np.ndarray]:
    return {name: h.logits(X) for name, h in heads.items()}
