"""Multilingual video-level topic analysis (Stage C plan v3, section 5). Used only when
config.CATEGORY_MODEL == "multilingual_v1"; the legacy path (ml/predictor.py) is untouched.

    analyze_content(text, language) -> ContentAnalysis
    legacy_view(analysis)           -> {"success", "category", "confidence", "top_predictions"}

Model: frozen intfloat/multilingual-e5-small at a pinned revision (downloaded from Hugging Face on
first use; HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are honoured by transformers) plus the linear heads,
calibration and per-label thresholds in models/content_v1/ (JSON, exported from research/stage-c).

Steps (identical to research/stage_c: chunker.py, embed.py, aggregate.py, heads.py, thresholds.py):
  1. NFC, punctuation removed, whitespace collapsed (so punctuated and ASR text give the same windows)
  2. encoder tokenizer, first max_doc_tokens tokens, windows of W tokens with overlap W/4
  3. each window -> [CLS] "query: " window [SEP] -> mean-pooled, L2-normalised embedding
  4. E1: token-weighted mean of chunk embeddings, then the heads; E2: heads per chunk, then the mean
  5. calibration and per-label thresholds for the language (pooled fallback); at most 3 labels;
     no label above threshold -> primary_topic None ("Not sure"). Empty text -> "Not sure".
Topics never choose the summary style (summarization/summarizer.py).
"""
from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit as st
import yaml

import config
from config import CONTENT_V1_DIR
from utils.logger import get_logger

logger = get_logger(__name__)

NOT_SURE = "Not sure"
_APOSTROPHES = "'’ʼ"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_LOCK = threading.Lock()


# ── result types ──────────────────────────────────────────────────────────────

@dataclass
class TopicScore:
    topic: str                 # taxonomy id, e.g. "sports"
    name: str                  # display name, e.g. "Sports"
    probability: float         # calibrated, 0..1
    above_threshold: bool


@dataclass
class ContentAnalysis:
    success: bool
    topics: list[TopicScore] = field(default_factory=list)    # all 16 topics, highest probability first
    labels: list[str] = field(default_factory=list)           # ids above threshold, primary first (<= 3)
    primary_topic: str | None = None                          # None = Not sure
    language: str = ""
    calibration: str = ""                                     # "en" | "bn" | "pooled"
    status: str = "experimental"
    model_version: str = ""
    taxonomy_version: str = ""
    error: str | None = None

    @property
    def not_sure(self) -> bool:
        return self.primary_topic is None


# ── text and chunking ─────────────────────────────────────────────────────────

def normalise(text: str | None) -> str:
    """NFC; apostrophes deleted; other punctuation, whitespace and control characters -> one space."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = _CONTROL.sub(" ", text)
    out = []
    for ch in text:
        if ch in _APOSTROPHES:
            continue
        cat = unicodedata.category(ch)
        out.append(" " if cat.startswith("P") or cat.startswith("Z") or ch in "\t\n\r" else ch)
    return " ".join("".join(out).split())


def window_spans(n: int, W: int, S: int) -> list[tuple[int, int]]:
    """[(start, end)] covering n tokens with windows of W and overlap S; the last ends at n."""
    if n <= 0:
        return []
    if n <= W:
        return [(0, n)]
    spans, start = [], 0
    while True:
        end = start + W
        if end >= n:
            spans.append((start, n))
            return spans
        spans.append((start, end))
        start += W - S


# ── bundle and encoder ────────────────────────────────────────────────────────

@lru_cache(maxsize=2)
def load_bundle(path: str | None = None) -> dict:
    d = Path(path) if path else CONTENT_V1_DIR
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    heads = {name: {k: (np.asarray(v, dtype=np.float32) if k in ("mean", "std", "W", "b") else
                        np.asarray(v, dtype=bool) if k == "trained" else v) for k, v in h.items()}
             for name, h in json.loads((d / "heads.json").read_text(encoding="utf-8")).items()}
    posts = {}
    for lang, p in json.loads((d / "post.json").read_text(encoding="utf-8")).items():
        q = dict(p)
        for k, v in p.items():
            if isinstance(v, dict) and v.get("kind") == "platt":
                q[k] = {**v, "a": np.asarray(v["a"], dtype=float), "b": np.asarray(v["b"], dtype=float)}
            elif k.startswith("t_") and not k.endswith("_status"):
                q[k] = np.asarray(v, dtype=float)
        posts[lang] = q
    tax = yaml.safe_load((d / "taxonomy_v1.yaml").read_text(encoding="utf-8"))
    names = {t["id"]: t["name"] for t in tax["topics"]}
    return {"meta": meta, "heads": heads, "posts": posts, "names": names, "dir": str(d)}


_LOAD_LOCK = threading.Lock()


@st.cache_resource
def _load_encoder(model_id: str, revision: str):
    """The frozen encoder, loaded once per process (Streamlit cache_resource). The lock makes a
    warm-start thread and a first analysis share one load instead of loading twice."""
    from transformers import AutoModel, AutoTokenizer
    with _LOAD_LOCK:
        logger.info("Loading topic encoder %s @ %s", model_id, revision[:8])
        tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModel.from_pretrained(model_id, revision=revision)
        model.eval()
        return tok, model


# ── warm start (config.CATEGORY_MODEL == "multilingual_v1" only) ──────────────

_WARM: dict = {"thread": None, "started": None, "seconds": None, "error": None}
_WARM_GUARD = threading.Lock()


def _warm_worker(bundle_path: str | None) -> None:
    t0 = time.time()
    try:
        b = load_bundle(bundle_path)
        raw_scores("warm up", b)                       # loads the encoder and runs one forward pass
    except Exception as e:                             # the first real analysis reports the failure
        logger.exception("Topic encoder warm start failed")
        _WARM["error"] = str(e)
    _WARM["seconds"] = round(time.time() - t0, 2)
    logger.info("Topic encoder warm start finished in %.1f s", _WARM["seconds"])


def warm_start(bundle_path: str | None = None) -> bool:
    """Load the bundle and encoder once in a background thread. Does nothing (False) unless
    config.CATEGORY_MODEL is "multilingual_v1", so the legacy path loads nothing extra. Safe to
    call on every Streamlit rerun: only the first call starts a thread."""
    if config.CATEGORY_MODEL != "multilingual_v1":
        return False
    with _WARM_GUARD:
        if _WARM["thread"] is not None:
            return False
        _WARM.update(started=time.time(), seconds=None, error=None)
        t = threading.Thread(target=_warm_worker, args=(bundle_path,), daemon=True, name="topic-encoder-warm-start")
        _WARM["thread"] = t
        t.start()
    return True


def wait_for_warm_start(timeout: float | None = None) -> None:
    """Block until a running warm start has finished (analysis calls this, so it never loads twice)."""
    t = _WARM["thread"]
    if t is not None and t.is_alive() and t is not threading.current_thread():
        t.join(timeout)


def warm_start_info() -> dict:
    """{"started": bool, "ready": bool, "seconds": load time or None, "error": str or None}."""
    t = _WARM["thread"]
    return {"started": t is not None, "ready": t is not None and not t.is_alive() and _WARM["error"] is None,
            "seconds": _WARM["seconds"], "error": _WARM["error"]}


def _chunks(tok, text: str, meta: dict) -> list[list[int]]:
    enc = meta["encoder"]
    prefix_ids = tok(enc["prefix"], add_special_tokens=False)["input_ids"] if enc["prefix"] else []
    W = meta["W"]
    W_eff = min(W, enc["max_input_tokens"] - 2 - len(prefix_ids))
    S = int(round(W * enc["overlap_ratio"]))
    ids = tok(normalise(text), add_special_tokens=False, verbose=False)["input_ids"]
    if enc.get("max_doc_tokens"):
        ids = ids[:enc["max_doc_tokens"]]
    return [ids[a:b] for a, b in window_spans(len(ids), W_eff, S)], prefix_ids


def _embed(tok, model, windows: list[list[int]], prefix_ids: list[int], batch_size: int = 32) -> np.ndarray:
    import torch
    out = np.zeros((len(windows), model.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(w) for w in windows], kind="stable")[::-1]
    with torch.inference_mode():
        for s in range(0, len(windows), batch_size):
            idx = order[s:s + batch_size]
            seqs = [[tok.cls_token_id, *prefix_ids, *windows[i], tok.sep_token_id] for i in idx]
            L = max(len(q) for q in seqs)
            ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), L), dtype=torch.long)
            for r, q in enumerate(seqs):
                ids[r, :len(q)] = torch.tensor(q)
                mask[r, :len(q)] = 1
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(h.dtype)
            e = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), p=2, dim=1)
            out[idx] = e.float().numpy()
    return out


# ── heads, calibration, thresholds ────────────────────────────────────────────

def _head_probs(h: dict, X: np.ndarray) -> np.ndarray:
    Z = ((X - h["mean"]) / h["std"]) @ h["W"] + h["b"]
    if h["kind"] == "softmax":
        Z = np.where(h["trained"], Z, -np.inf)
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)
    P = 1.0 / (1.0 + np.exp(-np.clip(Z, -50, 50)))
    return np.where(h["trained"], P, 0.0)


def _weighted_mean(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.zeros((1, values.shape[1] if values.ndim == 2 else 384))
    w = lengths / lengths.sum()
    return (values.astype(np.float64) * w[:, None]).sum(0, keepdims=True)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _platt(P, c):
    out = 1.0 / (1.0 + np.exp(-np.clip(c["a"] * _logit(P) + c["b"], -50, 50)))
    return np.where(P > 0, out, 0.0)


def _temperature(P, c):
    live = P > 0
    Z = np.where(live, np.log(np.clip(P, 1e-12, 1.0)) / c["T"], -np.inf)
    with np.errstate(invalid="ignore"):          # an all-zero row (empty text) gives -inf - -inf; it ends as 0
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.where(live, np.exp(Z), 0.0)
    s = E.sum(axis=1, keepdims=True)
    return np.divide(E, s, out=np.zeros_like(E), where=s > 0)


def _decide(raw: dict, post: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """(calibrated scores (16,), above-threshold mask (16,), primary index or -1)."""
    if "main" in raw:
        S = _platt(raw["main"], post["cal_main"])
        passed = S >= post["t_main"]
        rank = np.where(passed, S, -1.0)
        first = rank.argmax(1)
    else:
        S = _temperature(raw["primary"], post["cal_primary"])
        S2 = _platt(raw["secondary"], post["cal_secondary"])
        p1, p2 = S >= post["t_primary"], S2 >= post["t_secondary"]
        passed = p1 | p2
        rank = np.where(p1, S, np.where(p2, S2, -1.0))
        top = S.argmax(1)
        first = np.where(p1[np.arange(len(S)), top], top, rank.argmax(1))
    any_pass = passed.any(1)
    primary = np.where(any_pass, first, -1)
    order = np.argsort(-rank, axis=1, kind="stable")[:, :post["max_labels"]]
    keep = np.zeros_like(passed)
    np.put_along_axis(keep, order, True, axis=1)
    pred = passed & keep
    rows = np.flatnonzero(any_pass)
    pred[rows, primary[rows]] = True
    return S[0], pred[0], int(primary[0])


def raw_scores(text: str, bundle: dict) -> tuple[dict, int]:
    """Uncalibrated head probabilities (each (1, 16)) and the number of chunks."""
    meta = bundle["meta"]
    wait_for_warm_start()
    tok, model = _load_encoder(meta["encoder"]["model_id"], meta["encoder"]["revision"])
    with _LOCK:
        windows, prefix_ids = _chunks(tok, text, meta)
        if not windows:
            return {n: np.zeros((1, 16)) for n in bundle["heads"]}, 0
        emb = _embed(tok, model, windows, prefix_ids)
    lengths = np.asarray([len(w) for w in windows], dtype=np.float64)
    if meta["aggregation"] == "E1":
        X = _weighted_mean(emb, lengths).astype(np.float32)
        return {n: _head_probs(h, X) for n, h in bundle["heads"].items()}, len(windows)
    return {n: _weighted_mean(_head_probs(h, emb), lengths) for n, h in bundle["heads"].items()}, len(windows)


def analyze_content(text: str, language: str, bundle_path: str | None = None) -> ContentAnalysis:
    """Calibrated topics for one transcript. Never raises: failures come back with success=False."""
    try:
        b = load_bundle(bundle_path)
        meta = b["meta"]
        raw, _ = raw_scores(text, b)
        which = language if language in b["posts"] else "pooled"
        S, passed, primary = _decide(raw, b["posts"][which])
        topics = meta["topics"]
        scores = [TopicScore(t, b["names"].get(t, t), float(S[j]), bool(passed[j])) for j, t in enumerate(topics)]
        scores.sort(key=lambda s: -s.probability)
        prim = topics[primary] if primary >= 0 else None
        labels = ([prim] if prim else []) + [s.topic for s in scores if s.above_threshold and s.topic != prim]
        return ContentAnalysis(True, scores, labels, prim, language, which, meta.get("status", "experimental"),
                               meta["model_version"], meta["taxonomy_version"])
    except Exception as e:
        logger.exception("Content analysis failed")
        return ContentAnalysis(False, language=language, error=str(e))


def legacy_view(analysis: ContentAnalysis) -> dict:
    """The old predict_category() shape (plan section 5, compatibility view):
    category = primary topic's display name or "Not sure"; confidence = its calibrated probability x 100
    (one decimal, 0.0 when Not sure); top_predictions = up to 3 topics above threshold, best first."""
    if not analysis.success:
        return {"success": False, "error": analysis.error or "content analysis failed"}
    by_id = {s.topic: s for s in analysis.topics}
    top = [{"category": by_id[t].name, "confidence": round(by_id[t].probability * 100, 1)} for t in analysis.labels[:3]]
    if analysis.primary_topic is None:
        return {"success": True, "category": NOT_SURE, "confidence": 0.0, "top_predictions": []}
    return {"success": True, "category": by_id[analysis.primary_topic].name,
            "confidence": round(by_id[analysis.primary_topic].probability * 100, 1), "top_predictions": top}


def topics_payload(analysis: ContentAnalysis) -> dict:
    """The richer result kept beside the legacy keys in the pipeline result."""
    return {"success": analysis.success, "status": analysis.status, "primary_topic": analysis.primary_topic,
            "labels": list(analysis.labels), "calibration": analysis.calibration, "error": analysis.error,
            "model_version": analysis.model_version, "taxonomy_version": analysis.taxonomy_version,
            "topics": [{"topic": s.topic, "name": s.name, "probability": round(s.probability, 4),
                        "above_threshold": s.above_threshold} for s in analysis.topics]}
