"""Character-level CNN for P3, exactly as in P3_SPEC.md section 10 (amendment 2, frozen at bc8df01).

A small Kim-style CNN over Unicode code points, trained from scratch on gold sentences, on CPU, with the torch that
is already installed for the Whisper work. No new dependency; if torch is missing the run stops (10.9 (a)).
Nothing here is tuned on a test fold: the only model selection is early stopping on an inner validation split
taken by sentence group from the training folds.
"""
from __future__ import annotations

import collections
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np

from research.m2 import gold_gate as gg, pilot


class Stop(RuntimeError):
    """A stop condition (P3_SPEC.md section 9 and 10): nothing is reported."""


_TORCH_ERROR = None
try:
    import torch
    from torch import nn
except ImportError as e:                          # 10.9 (a): the torch already installed, or stop
    torch = None
    nn = None
    _TORCH_ERROR = e

# ----------------------------------------------------------------- fixed settings (spec 10.1 to 10.5)
SEEDS = (11, 23, 37)
EMBEDDING = 32
WIDTHS = (3, 5, 7)
FILTERS = 64
DROPOUT = 0.5
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 5
VAL_FRACTION = 0.15
MIN_COUNT = 2
LENGTH_PERCENTILE = 99
LENGTH_MULTIPLE = 16
LENGTH_CAP = 512
THREADS = 4
VAL_SALT = "clipsarthi-m2-p3-cnn-val-v1"
BUDGET_MINUTES = 60.0
PAD, UNK = 0, 1


def require_torch() -> None:
    if torch is None:
        raise Stop(f"torch is missing ({_TORCH_ERROR}); P3 amendment 2 forbids a new dependency, so the run stops")


def set_cpu_determinism() -> dict:
    """Spec 10.5. Interop threads can be set once per process; a second call is harmless."""
    require_torch()
    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    return {"torch": torch.__version__, "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "cpu": platform.processor(),
            "numpy": np.__version__, "python": platform.python_version()}


def peak_memory_mb():
    """Peak resident memory of this process in MB, or None when the platform will not say."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return round(pmc.PeakWorkingSetSize / 1e6, 1)
    except Exception:
        pass
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


# ==================================================================== data preparation
def group_label(sentences: list[dict], group_key: str) -> dict:
    """group -> the most frequent label among its sentences; ties go to the alphabetically first label."""
    by = collections.defaultdict(collections.Counter)
    for s in sentences:
        by[s[group_key]][s["label"]] += 1
    return {g: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for g, c in by.items()}


def inner_split(train: list[dict], group_key: str, dataset: str, run_name: str, test_fold: str):
    """Spec 10.3: 15 % of the training-fold sentence groups, per label stratum, ranked by a fixed hash.
    Returns (inner_train, validation, validation_group_ids). The test fold is never in ``train``."""
    labels = group_label(train, group_key)
    strata = collections.defaultdict(list)
    for g, l in labels.items():
        strata[l].append(g)
    val_groups = set()
    for l in sorted(strata):
        ranked = sorted(strata[l], key=lambda g: (pilot.stable_hash(VAL_SALT, dataset, run_name, test_fold, g), g))
        val_groups.update(ranked[: int(round(VAL_FRACTION * len(ranked)))])
    inner = [s for s in train if s[group_key] not in val_groups]
    val = [s for s in train if s[group_key] in val_groups]
    return inner, val, val_groups


def build_vocab(texts: list[str]) -> dict:
    """Code points seen at least twice in these texts; 0 = padding, 1 = unknown; sorted by code point."""
    counts = collections.Counter(c for t in texts for c in t)
    kept = sorted(c for c, n in counts.items() if n >= MIN_COUNT)
    return {c: i + 2 for i, c in enumerate(kept)}


def max_length(texts: list[str]) -> int:
    """Spec 10.2: the 99th percentile of the lengths, rounded up to a multiple of 16, at least 16, at most 512."""
    p = float(np.percentile([len(t) for t in texts], LENGTH_PERCENTILE)) if texts else 0.0
    return int(min(LENGTH_CAP, max(LENGTH_MULTIPLE, LENGTH_MULTIPLE * math.ceil(p / LENGTH_MULTIPLE))))


def encode(texts: list[str], vocab: dict, length: int):
    """(ids, lengths, truncated). Longer texts keep their first ``length`` characters; shorter ones are padded."""
    ids = np.zeros((len(texts), length), dtype=np.int64)
    lens = np.zeros(len(texts), dtype=np.int64)
    trunc = np.zeros(len(texts), dtype=bool)
    for i, t in enumerate(texts):
        trunc[i] = len(t) > length
        row = [vocab.get(c, UNK) for c in t[:length]]
        ids[i, : len(row)] = row
        lens[i] = len(row)
    return torch.from_numpy(ids), torch.from_numpy(lens), trunc


# ========================================================================== the network
if nn is not None:
    class CharCNN(nn.Module):
        """Embedding, three parallel same-padded convolutions, global max over the valid positions, dropout, linear."""

        def __init__(self, vocab_size: int, n_classes: int):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size + 2, EMBEDDING, padding_idx=PAD)
            self.convs = nn.ModuleList([nn.Conv1d(EMBEDDING, FILTERS, w, padding=(w - 1) // 2) for w in WIDTHS])
            self.dropout = nn.Dropout(DROPOUT)
            self.out = nn.Linear(FILTERS * len(WIDTHS), n_classes)

        def features(self, ids, lengths):
            x = self.embedding(ids).transpose(1, 2)
            valid = (torch.arange(ids.shape[1])[None, :] < lengths[:, None]).unsqueeze(1).to(x.dtype)
            # ReLU outputs are >= 0, so zeroing the padding positions cannot raise a max: padding never wins
            pooled = [(torch.relu(c(x)) * valid).max(dim=-1).values for c in self.convs]
            return torch.cat(pooled, dim=1)

        def forward(self, ids, lengths):
            return self.out(self.dropout(self.features(ids, lengths)))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    conf = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(conf, (y_true, y_pred), 1)
    return float(gg.metrics_from_confusion(conf)[1])


def predict_proba(model, ids, lengths, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            out.append(torch.softmax(model(ids[i:i + batch], lengths[i:i + batch]), dim=-1))
    return torch.cat(out).numpy().astype(np.float64) if out else np.zeros((0, model.out.out_features))


def train_one(train_ids, train_len, train_y, val_ids, val_len, val_y, vocab_size: int, n_classes: int, seed: int,
              max_epochs: int = MAX_EPOCHS) -> dict:
    """Spec 10.3: Adam 1e-3, batch 32 reshuffled each epoch, at most 30 epochs, early stopping with patience 5 on
    inner-validation macro-F1, best epoch's weights kept (ties go to the earlier epoch). ``max_epochs`` differs from 30
    only in the post-hoc exploratory run of amendment 3 (spec section 11), never in the primary P3."""
    require_torch()
    t0 = time.perf_counter()
    seed_everything(seed)
    model = CharCNN(vocab_size, n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    y = torch.as_tensor(train_y, dtype=torch.long)
    val_y = np.asarray(val_y)
    best, best_epoch, best_state, epochs_run = -1.0, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=gen)
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss_fn(model(train_ids[idx], train_len[idx]), y[idx]).backward()
            opt.step()
        epochs_run = epoch
        f1 = macro_f1(val_y, predict_proba(model, val_ids, val_len).argmax(1), n_classes) if len(val_y) else 0.0
        if f1 > best:                                           # strictly greater: ties keep the earlier epoch
            best, best_epoch = f1, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return {"model": model, "best_epoch": best_epoch, "val_macro_f1": best, "epochs_run": epochs_run,
            "train_seconds": time.perf_counter() - t0}


def train_fixed(train_ids, train_len, train_y, vocab_size: int, n_classes: int, seed: int, epochs: int) -> dict:
    """The app model (10.8): no validation split; a fixed number of epochs, same optimiser and batch."""
    require_torch()
    seed_everything(seed)
    model = CharCNN(vocab_size, n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    y = torch.as_tensor(train_y, dtype=torch.long)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_ids), generator=gen)
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss_fn(model(train_ids[idx], train_len[idx]), y[idx]).backward()
            opt.step()
    return {"model": model}


def average_argmax(probs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Spec 10.4: mean of the seeds' probabilities, then argmax (np.argmax: ties go to the lower class index)."""
    mean = np.mean(np.stack(probs), axis=0)
    return mean, mean.argmax(axis=1)


# ================================================================ runtime guard (spec 10.5)
class RuntimeGuard:
    """After the first three trainings of each dataset, project the total from measured times; stop past 60 minutes."""

    def __init__(self, plan_counts: dict, limit_minutes: float = BUDGET_MINUTES):
        self.plan, self.limit, self.times = dict(plan_counts), limit_minutes, collections.defaultdict(list)

    def projection_minutes(self) -> float:
        allt = [t for ts in self.times.values() for t in ts]
        if not allt:
            return 0.0
        overall = sum(allt) / len(allt)
        total = 0.0
        for ds, n in self.plan.items():
            ts = self.times.get(ds)
            total += (sum(ts) / len(ts) if ts else overall) * n
        return total / 60.0

    def record(self, dataset: str, seconds: float) -> None:
        self.times[dataset].append(seconds)
        if len(self.times[dataset]) == 3:
            proj = self.projection_minutes()
            if proj > self.limit:
                raise Stop(f"projected CNN time {proj:.1f} min exceeds {self.limit:.0f} min after three {dataset} trainings; "
                           "stopped (the architecture is not shrunk without a further amendment)")


# ====================================================================== P3 orchestration
def cnn_fit_predict(sentences: list[dict], run: dict, recs: list[dict], hyps: dict, labels: list[str], norm,
                    guard: RuntimeGuard | None = None, keep_first: dict | None = None, max_epochs: int = MAX_EPOCHS) -> dict:
    """Train 3 seeds per fold on the strict-view gold text of the training folds; predict gold sentences of the held-out
    fold and every system's hypotheses for the reported recordings. ``norm`` maps raw text to the strict view.

    Returns gold/asr label dicts (averaged-probability argmax), the averaged probabilities, per-seed labels,
    per-text truncation flags and one log row per trained model."""
    require_torch()
    idx = {l: i for i, l in enumerate(labels)}
    fold_key, group_key, dataset = run["fold_key"], run["group_key"], run["dataset"]
    texts = {s["sentence_id"]: norm(s["reference"]) for s in sentences}
    sent_fold = {s["sentence_id"]: s[fold_key] for s in sentences}
    out = {"gold": {}, "asr": {n: {} for n in hyps}, "gold_probs": {}, "asr_probs": {n: {} for n in hyps},
           "gold_seed_labels": {}, "asr_seed_labels": {n: {} for n in hyps}, "gold_trunc": {}, "asr_trunc": {n: {} for n in hyps},
           "log": []}
    for fold in sorted({s[fold_key] for s in sentences}):
        train = [s for s in sentences if s[fold_key] != fold]
        test = [s for s in sentences if s[fold_key] == fold]
        inner, val, val_groups = inner_split(train, group_key, dataset, run["name"], fold)
        if any(sent_fold[s["sentence_id"]] == fold for s in inner + val):
            raise Stop("a test-fold sentence reached CNN training")
        inner_texts = [texts[s["sentence_id"]] for s in inner]
        vocab = build_vocab(inner_texts)
        L = max_length(inner_texts)
        tr_ids, tr_len, _ = encode(inner_texts, vocab, L)
        va_ids, va_len, _ = encode([texts[s["sentence_id"]] for s in val], vocab, L)
        tr_y, va_y = np.array([idx[s["label"]] for s in inner]), np.array([idx[s["label"]] for s in val])
        gold_ids, gold_len, gold_trunc = encode([texts[s["sentence_id"]] for s in test], vocab, L)
        rec_fold = [r for r in recs if sent_fold[r["sentence_id"]] == fold]
        asr_enc = {n: encode([norm(h[r["recording_id"]]) for r in rec_fold], vocab, L) for n, h in hyps.items()}
        gold_p, asr_p = [], {n: [] for n in hyps}
        for seed in SEEDS:
            t0 = time.perf_counter()
            res = train_one(tr_ids, tr_len, tr_y, va_ids, va_len, va_y, len(vocab), len(labels), seed, max_epochs)
            model = res["model"]
            gold_p.append(predict_proba(model, gold_ids, gold_len))
            for n, (ids, ln, _) in asr_enc.items():
                asr_p[n].append(predict_proba(model, ids, ln))
            total = time.perf_counter() - t0
            if keep_first is not None and not keep_first:
                keep_first.update({"unit": (run["name"], fold, seed), "probs": gold_p[-1].copy(), "max_epochs": max_epochs,
                                   "args": (tr_ids, tr_len, tr_y, va_ids, va_len, va_y, len(vocab), len(labels), seed, gold_ids, gold_len)})
            out["log"].append({"dataset": dataset, "run": run["name"], "fold": fold, "seed": seed, "max_length": L,
                               "vocab_size": len(vocab), "inner_train_sentences": len(inner), "val_groups": len(val_groups),
                               "val_sentences": len(val), "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
                               "val_macro_f1": round(res["val_macro_f1"], 4), "train_seconds": round(res["train_seconds"], 2),
                               "total_seconds": round(total, 2), "parameters": sum(p.numel() for p in model.parameters())})
            if guard is not None:
                guard.record(dataset, total)
        mean, am = average_argmax(gold_p)
        for j, (s, m, a, trn) in enumerate(zip(test, mean, am, gold_trunc)):
            out["gold"][s["sentence_id"]] = labels[a]
            out["gold_probs"][s["sentence_id"]] = m
            out["gold_trunc"][s["sentence_id"]] = bool(trn)
            out["gold_seed_labels"][s["sentence_id"]] = [int(p[j].argmax()) for p in gold_p]
        for n in hyps:
            mean, am = average_argmax(asr_p[n])
            trunc = asr_enc[n][2]
            for j, r in enumerate(rec_fold):
                rid = r["recording_id"]
                out["asr"][n][rid] = labels[am[j]]
                out["asr_probs"][n][rid] = mean[j]
                out["asr_trunc"][n][rid] = bool(trunc[j])
                out["asr_seed_labels"][n][rid] = [int(p[j].argmax()) for p in asr_p[n]]
    return out


def retrain_matches(keep: dict) -> bool:
    """Spec 10.5: retrain one model with identical inputs; its probabilities must be bit-identical."""
    tr_ids, tr_len, tr_y, va_ids, va_len, va_y, vs, nc, seed, g_ids, g_len = keep["args"]
    again = train_one(tr_ids, tr_len, tr_y, va_ids, va_len, va_y, vs, nc, seed, keep.get("max_epochs", MAX_EPOCHS))["model"]
    return bool(np.array_equal(predict_proba(again, g_ids, g_len), keep["probs"]))
