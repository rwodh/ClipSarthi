"""Evaluation (PREREG sections 3-5): per language, never pooled-only.

Metrics over the 16 topics (Other excluded): macro-F1 over evaluable labels (>= m_lang gold
positives in that language's evaluated items; others are shown "not evaluable", never as numbers),
micro-F1 over the same labels, Precision@1 (top-scored label is a gold positive; threshold-free),
mAP (per-label average precision, averaged over evaluable labels), coverage (share not "Not sure"),
Hamming loss and subset accuracy (reported, not optimised), per-label precision / recall / F1 /
support with Wilson 95% intervals for precision and recall and a bootstrap interval for F1.
Other: support, precision and recall reported separately; the provisional rule is that "Not sure"
(no topic passes its threshold) is read as Other.

Intervals: cluster bootstrap (2,000 resamples, seed 20261127): clusters are resampled with
replacement, never items. Every model scored on the same items gets the SAME resamples, so
paired differences are read with the three-outcome rule:
  interval of Delta entirely above 0 -> "better"; entirely below 0 -> "worse";
  includes 0 -> "insufficient evidence" (not proof of equality).

Gold sets
  public   the pool split (`--dev public`): binary gold = source positives, everything else 0
           (assume-negative reading, see c3lib.eval_targets)
  c2       the C2 gold CSV (`--gold file.csv`): annotation_template.csv columns + `split`
           (dev | test) + `text_gold` + `text_asr`. Labels = primary + secondary topics; fully
           annotated, so every other topic is a true 0. Items with topic_could_not_tell are left
           out and counted. Cluster = channel_id_hash (else speaker_id_hash, else item_id).

CLI (normally called through run_c3.py)
  python -m research.stage_c.evaluate --dev public --split val
  python -m research.stage_c.evaluate --dev c2 --gold c2_gold.csv --condition asr --split dev
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from research.stage_c import c3lib
from research.stage_c import calibrate as cal

TOPICS = c3lib.TOPICS
K = len(TOPICS)


# ============================================================================ gold sets

@dataclass
class EvalSet:
    name: str                      # e.g. public_val, c2_dev_asr
    item_ids: list[str]
    lang: np.ndarray               # (n,) str
    Y: np.ndarray                  # (n, 16) int8: 1 / 0 / -1
    other: np.ndarray              # (n,) bool: gold is Other
    cluster: np.ndarray            # (n,) str: bootstrap unit
    texts: list[str] | None = None
    embed_set: str = ""            # embedding cache set name
    info: dict = field(default_factory=dict)

    @property
    def gold(self) -> np.ndarray:
        return c3lib.eval_targets(self.Y)

    def langs(self) -> list[str]:
        return [l for l in ("en", "bn", "mixed") if (self.lang == l).any()]

    def take(self, mask: np.ndarray) -> "EvalSet":
        idx = np.flatnonzero(mask)
        return EvalSet(self.name, [self.item_ids[i] for i in idx], self.lang[idx], self.Y[idx], self.other[idx],
                       self.cluster[idx], None if self.texts is None else [self.texts[i] for i in idx],
                       self.embed_set, dict(self.info))


def public_set(cfg: dict, split: str, with_texts: bool = True) -> EvalSet:
    df = c3lib.read_splits(cfg)
    parts = [c3lib.subset(df, lang, split) for lang in c3lib.LANGS]
    import pandas as pd
    d = pd.concat(parts, ignore_index=True)
    ids = d["item_id"].tolist()
    texts = None
    if with_texts:
        tx = c3lib.read_texts(cfg, ids)
        texts = [tx[i] for i in ids]
    return EvalSet(f"public_{split}", ids, d["lang"].to_numpy(dtype=str), c3lib.labels_to_matrix(d["label_list"]),
                   np.zeros(len(d), bool), d["cluster"].to_numpy(dtype=str), texts, embed_set=split,
                   info={"source": "public pool split", "split": split, "reading": "assume-negative"})


_TRUE = {"1", "true", "yes", "y", "x"}


def c2_set(path: Path | str, split: str, condition: str, tier: str | None = "A") -> EvalSet:
    """C2 gold CSV -> EvalSet for one split (dev | test) and one condition (gold | asr)."""
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    need = {"item_id", "language", "primary_topic", "secondary_topic_1", "secondary_topic_2",
            "topic_could_not_tell", "channel_id_hash", "split", f"text_{condition}"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"C2 gold CSV lacks columns: {sorted(missing)}")
    n_all = len(df)
    df = df[df["split"].str.strip().str.lower() == split]
    if tier and "tier" in df.columns:
        df = df[df["tier"].str.strip().str.upper() == tier.upper()]
    cnt = df["topic_could_not_tell"].str.strip().str.lower().isin(_TRUE)
    no_text = df[f"text_{condition}"].str.strip() == ""
    info = {"source": str(path), "split": split, "condition": condition, "tier": tier, "rows_in_file": n_all,
            "excluded_could_not_tell": int(cnt.sum()), "excluded_no_text": int((~cnt & no_text).sum()),
            "reading": "fully annotated"}
    df = df[~cnt & ~no_text].copy()
    df["lang"] = df["language"].str.strip().str.lower().replace({"code-mixed": "mixed", "codemixed": "mixed",
                                                                  "bn-en": "mixed", "english": "en", "bangla": "bn"})
    df = df.sort_values(["lang", "item_id"], kind="stable").reset_index(drop=True)
    Y = np.zeros((len(df), K), dtype=np.int8)
    other = np.zeros(len(df), bool)
    bad = []
    for r, row in enumerate(df.itertuples(index=False)):
        labs = [getattr(row, c).strip() for c in ("primary_topic", "secondary_topic_1", "secondary_topic_2")]
        labs = [l for l in labs if l]
        if "other" in labs:
            if len(labs) > 1:
                bad.append(row.item_id)
            other[r] = True
            continue
        for l in labs:
            if l not in c3lib.TOPIC_INDEX:
                bad.append(row.item_id)
            else:
                Y[r, c3lib.TOPIC_INDEX[l]] = 1
    if bad:
        raise ValueError(f"invalid topic labels (unknown id, or Other with another label): {bad[:5]}")
    cl = df["channel_id_hash"].where(df["channel_id_hash"].str.strip() != "",
                                     df.get("speaker_id_hash", df["item_id"]))
    cl = cl.where(cl.str.strip() != "", df["item_id"])
    return EvalSet(f"c2_{split}_{condition}", df["item_id"].tolist(), df["lang"].to_numpy(dtype=str), Y, other,
                   cl.to_numpy(dtype=str), df[f"text_{condition}"].tolist(), embed_set=f"c2_{split}_{condition}", info=info)


# ============================================================================ point metrics

def wilson(k: float, n: float, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def counts(Y: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Y, P = Y.astype(bool), P.astype(bool)
    return (Y & P).sum(0), (~Y & P).sum(0), (Y & ~P).sum(0)


def f1_from(tp, fp, fn):
    tp, fp, fn = (np.asarray(a, float) for a in (tp, fp, fn))
    d = 2 * tp + fp + fn
    return np.divide(2 * tp, d, out=np.zeros_like(d), where=d > 0)


def average_precision(s: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """AP of scores s for binary y; w (B, n) item weights gives B weighted APs (bootstrap)."""
    order = np.argsort(-s, kind="stable")
    y = y[order].astype(float)
    if w is None:
        w = np.ones((1, len(s)))
    W = w[:, order].astype(float)
    tpw = np.cumsum(W * y, axis=1)
    allw = np.cumsum(W, axis=1)
    prec = np.divide(tpw, allw, out=np.zeros_like(tpw), where=allw > 0)
    npos = (W * y).sum(1)
    ap = (prec * W * y).sum(1)
    return np.divide(ap, npos, out=np.full_like(ap, np.nan), where=npos > 0)


def point_metrics(Y: np.ndarray, S: np.ndarray, P: np.ndarray, primary: np.ndarray, other: np.ndarray,
                  evaluable: np.ndarray) -> dict:
    tp, fp, fn = counts(Y, P)
    f1 = f1_from(tp, fp, fn)
    ev = np.flatnonzero(evaluable)
    top = S.argmax(1)
    has_pos = Y.any(1)
    p1_hits = Y[np.arange(len(Y)), top].astype(bool) & has_pos
    not_sure = primary < 0
    res = {
        "n_items": int(len(Y)), "n_evaluable_labels": int(len(ev)),
        "macro_f1": float(f1[ev].mean()) if len(ev) else None,
        "micro_f1": float(f1_from(tp[ev].sum(), fp[ev].sum(), fn[ev].sum())) if len(ev) else None,
        "precision_at_1": float(p1_hits.sum() / has_pos.sum()) if has_pos.any() else None,
        "map": float(np.nanmean([average_precision(S[:, j], Y[:, j])[0] for j in ev])) if len(ev) else None,
        "coverage": float(1 - not_sure.mean()) if len(Y) else None,
        "hamming_loss": float((Y.astype(bool) != P.astype(bool)).mean()) if len(Y) else None,
        "subset_accuracy": float((Y.astype(bool) == P.astype(bool)).all(1).mean()) if len(Y) else None,
        "labels_per_item_pred": float(P.sum(1).mean()) if len(Y) else None,
        "per_label": {},
        "other": {"support": int(other.sum())},
    }
    for j, t in enumerate(TOPICS):
        sup = int(Y[:, j].sum())
        row = {"support": sup, "evaluable": bool(evaluable[j]), "predicted": int(P[:, j].sum())}
        if evaluable[j]:
            prec = float(tp[j] / (tp[j] + fp[j])) if tp[j] + fp[j] else None     # None: never predicted
            rec = tp[j] / sup if sup else 0.0
            row.update({"precision": prec, "recall": float(rec), "f1": float(f1[j]),
                        "precision_ci": wilson(tp[j], tp[j] + fp[j]), "recall_ci": wilson(tp[j], sup)})
        res["per_label"][t] = row
    if other.any():                                   # provisional rule: Not sure reads as Other
        o_tp = int((other & not_sure).sum())
        res["other"].update({"rule": "Not sure counted as Other (provisional)",
                             "precision": o_tp / not_sure.sum() if not_sure.any() else 0.0,
                             "recall": o_tp / other.sum(),
                             "recall_ci": wilson(o_tp, other.sum())})
    return res


# ============================================================================ bootstrap

def resample_weights(cluster: np.ndarray, B: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(cluster index per item, (B, n_clusters) multiplicity of each cluster in each resample)."""
    uniq, cidx = np.unique(cluster, return_inverse=True)
    rng = np.random.default_rng(seed)
    G = len(uniq)
    draws = rng.integers(0, G, size=(B, G))
    Wc = np.zeros((B, G), dtype=np.int32)
    for b in range(B):
        Wc[b] = np.bincount(draws[b], minlength=G)
    return cidx, Wc


def boot_metrics(Y, S, P, evaluable, cidx, Wc, with_map: bool = True) -> dict[str, np.ndarray]:
    """Metric distributions over the resamples (identical resamples for every model)."""
    G = Wc.shape[1]
    Yb, Pb = Y.astype(bool), P.astype(bool)
    ev = np.flatnonzero(evaluable)

    def per_cluster(M):
        out = np.zeros((G, M.shape[1]))
        np.add.at(out, cidx, M.astype(float))
        return out

    TPc, FPc, FNc = per_cluster(Yb & Pb), per_cluster(~Yb & Pb), per_cluster(Yb & ~Pb)
    TP, FP, FN = Wc @ TPc, Wc @ FPc, Wc @ FNc                     # (B, K)
    f1 = f1_from(TP, FP, FN)
    out = {"macro_f1": f1[:, ev].mean(1) if len(ev) else np.full(len(Wc), np.nan),
           "micro_f1": f1_from(TP[:, ev].sum(1), FP[:, ev].sum(1), FN[:, ev].sum(1)),
           "per_label_f1": f1}
    top = S.argmax(1)
    hit = Y[np.arange(len(Y)), top].astype(float) * Y.any(1)
    hc, nc = np.zeros(G), np.zeros(G)
    np.add.at(hc, cidx, hit)
    np.add.at(nc, cidx, Y.any(1).astype(float))
    num, den = Wc @ hc, Wc @ nc
    out["precision_at_1"] = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    if with_map and len(ev):
        Wi = Wc[:, cidx]
        out["map"] = np.nanmean(np.stack([average_precision(S[:, j], Y[:, j], Wi) for j in ev], 1), axis=1)
    return out


def interval(x: np.ndarray) -> tuple[float | None, float | None]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None, None
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def three_outcome(lo: float | None, hi: float | None) -> str:
    if lo is None:
        return "not computed"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "insufficient evidence"


# ============================================================================ one language, many models

def evaluate_language(es: EvalSet, lang: str, preds: dict[str, dict], cfg: dict, comparator: str | None,
                      with_map_ci: bool = True) -> dict:
    """preds: {model: {"scores", "pred", "primary"}} aligned with es (full set; sliced here)."""
    ev_cfg = cfg["evaluation"]
    m = es.lang == lang
    Y, other, cl = es.gold[m], es.other[m], es.cluster[m]
    support = Y.sum(0)
    evaluable = support >= ev_cfg["m_lang"]
    cidx, Wc = resample_weights(cl, ev_cfg["bootstrap_resamples"], ev_cfg["bootstrap_seed"])
    out = {"lang": lang, "n_items": int(m.sum()), "n_clusters": int(Wc.shape[1]), "m_lang": ev_cfg["m_lang"],
           "evaluable_labels": [t for t, e in zip(TOPICS, evaluable) if e],
           "not_evaluable_labels": {t: int(s) for t, s, e in zip(TOPICS, support, evaluable) if not e},
           "positive_clusters": {t: int(len(np.unique(cl[Y[:, j] == 1]))) for j, t in enumerate(TOPICS) if evaluable[j]},
           "models": {}, "paired": {}}
    boots = {}
    for name, p in preds.items():
        S, P, prim = p["scores"][m], p["pred"][m], p["primary"][m]
        pm = point_metrics(Y, S, P, prim, other, evaluable)
        bm = boot_metrics(Y, S, P, evaluable, cidx, Wc, with_map=with_map_ci)
        boots[name] = bm
        for key in ("macro_f1", "micro_f1", "precision_at_1", "map"):
            if key in bm:
                pm[f"{key}_ci"] = interval(bm[key])
        for j, t in enumerate(TOPICS):
            if evaluable[j]:
                pm["per_label"][t]["f1_ci"] = interval(bm["per_label_f1"][:, j])
        pm["calibration"] = cal.calibration_report(S, Y, evaluable, ev_cfg["ece_bins"])
        if "scores_uncal" in p:
            pm["calibration_uncalibrated"] = cal.calibration_report(p["scores_uncal"][m], Y, evaluable, ev_cfg["ece_bins"])
        out["models"][name] = pm
    if comparator and comparator in boots:
        for name in preds:
            if name == comparator:
                continue
            d = boots[name]["macro_f1"] - boots[comparator]["macro_f1"]
            lo, hi = interval(d)
            pt = (out["models"][name]["macro_f1"] or 0) - (out["models"][comparator]["macro_f1"] or 0)
            out["paired"][name] = {"vs": comparator, "delta_macro_f1": pt, "ci": (lo, hi),
                                   "outcome": three_outcome(lo, hi)}
    return out


# ============================================================================ legacy NB check

LEGACY_TO_TOPIC = {"education": "education_careers", "entertainment": "arts_entertainment",
                   "technology": "science_technology", "sports": "sports", "news": None}


def legacy_subset(es: EvalSet) -> np.ndarray:
    """English items whose gold positives include one of the 4 mappable legacy topics."""
    cols = [c3lib.TOPIC_INDEX[t] for t in LEGACY_TO_TOPIC.values() if t]
    return (es.lang == "en") & es.gold[:, cols].any(1)


def legacy_comparison(es: EvalSet, legacy_pred: list[str | None], candidates: dict[str, np.ndarray], cfg: dict) -> dict:
    """Single-label macro-F1 over the 4 mapped topics on the legacy subset, candidate vs legacy NB.

    legacy_pred: topic id or None per subset item; candidates: {name: top topic index per subset item}.
    A prediction outside the 4 topics (or legacy "News") counts as a miss. Same cluster resamples.
    """
    mask = legacy_subset(es)
    four = [t for t in LEGACY_TO_TOPIC.values() if t]
    cols = [c3lib.TOPIC_INDEX[t] for t in four]
    Y = es.gold[mask][:, cols]
    cidx, Wc = resample_weights(es.cluster[mask], cfg["evaluation"]["bootstrap_resamples"],
                                cfg["evaluation"]["bootstrap_seed"])

    def as_matrix(top_topics):
        P = np.zeros_like(Y)
        for r, t in enumerate(top_topics):
            if t in four:
                P[r, four.index(t)] = 1
        return P

    ones = np.ones(len(four), bool)
    res = {"n_items": int(mask.sum()), "topics": four, "models": {}, "paired": {}}
    boots = {}
    allp = {"legacy_nb": as_matrix(legacy_pred)}
    allp.update({n: as_matrix([TOPICS[i] for i in top]) for n, top in candidates.items()})
    for name, P in allp.items():
        tp, fp, fn = counts(Y, P)
        f1 = f1_from(tp, fp, fn)
        bm = boot_metrics(Y, P.astype(float), P, ones, cidx, Wc, with_map=False)
        boots[name] = bm["macro_f1"]
        res["models"][name] = {"macro_f1": float(f1.mean()), "macro_f1_ci": interval(bm["macro_f1"]),
                               "accuracy": float((P.argmax(1) == Y.argmax(1))[P.any(1)].sum() / len(Y)) if len(Y) else None,
                               "per_label_f1": dict(zip(four, map(float, f1)))}
    for name in candidates:
        lo, hi = interval(boots[name] - boots["legacy_nb"])
        res["paired"][name] = {"vs": "legacy_nb", "delta_macro_f1": res["models"][name]["macro_f1"] - res["models"]["legacy_nb"]["macro_f1"],
                               "ci": (lo, hi), "outcome": three_outcome(lo, hi)}
    return res


# ============================================================================ CLI

def load_preds(pred_dir: Path, es: EvalSet) -> dict[str, dict]:
    out = {}
    for f in sorted(pred_dir.glob("*.npz")):
        z = np.load(f, allow_pickle=False)
        if list(z["item_ids"]) != list(es.item_ids):
            raise ValueError(f"{f.name}: item order differs from the gold set {es.name}")
        out[f.stem] = {k: z[k] for k in z.files if k != "item_ids"}
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dev", choices=["public", "c2"], default="public")
    ap.add_argument("--gold", default=None, help="C2 gold CSV (with --dev c2)")
    ap.add_argument("--condition", choices=["gold", "asr"], default="asr")
    ap.add_argument("--split", default="val", help="public: val | test; c2: dev | test")
    ap.add_argument("--comparator", default="tfidf_lr")
    ap.add_argument("--out", default=None, help="JSON output path")
    args = ap.parse_args(argv)
    cfg = c3lib.load_config(args.config)
    es = public_set(cfg, args.split, with_texts=False) if args.dev == "public" else c2_set(args.gold, args.split, args.condition)
    pred_dir = c3lib.work_dir(cfg) / "preds" / es.name
    preds = load_preds(pred_dir, es)
    res = {"set": es.name, "info": es.info, "languages": {l: evaluate_language(es, l, preds, cfg, args.comparator)
                                                          for l in es.langs()}}
    out = Path(args.out) if args.out else c3lib.work_dir(cfg) / "eval" / f"{es.name}.json"
    c3lib.write_json(out, res)
    print(f"[evaluate] {es.name}: {len(preds)} models -> {out}")


if __name__ == "__main__":
    main()
