"""Chunk -> item aggregation (plan section 3; PREREG section 7).

E1: token-length-weighted mean of chunk embeddings, then the heads (training documents go through
    the same chunk-and-mean step).
E2: the heads on each chunk, then the token-length-weighted mean of chunk probabilities.
    E2 heads are trained on chunks that inherit their document's labels, each chunk weighted by
    its share of the document's tokens, so every document carries total weight 1.

A document with no chunks (empty text) gets a zero embedding (E1) or zero probabilities (E2);
downstream that is "Not sure".
"""
from __future__ import annotations

import numpy as np


def chunk_doc_index(doc_ptr: np.ndarray) -> np.ndarray:
    """Document index of every chunk."""
    counts = np.diff(doc_ptr)
    return np.repeat(np.arange(len(counts)), counts)


def chunk_weights(doc_ptr: np.ndarray, chunk_len: np.ndarray) -> np.ndarray:
    """Each chunk's share of its document's tokens (sums to 1 per non-empty document)."""
    doc = chunk_doc_index(doc_ptr)
    totals = np.bincount(doc, weights=chunk_len.astype(np.float64), minlength=len(doc_ptr) - 1)
    return chunk_len / np.where(totals[doc] > 0, totals[doc], 1.0)


def weighted_mean(values: np.ndarray, doc_ptr: np.ndarray, chunk_len: np.ndarray) -> np.ndarray:
    """Token-length-weighted mean of per-chunk rows (embeddings or probabilities) per document."""
    n_docs = len(doc_ptr) - 1
    out = np.zeros((n_docs, values.shape[1]), dtype=np.float64)
    if len(values) == 0:
        return out
    w = chunk_weights(doc_ptr, chunk_len)
    doc = chunk_doc_index(doc_ptr)
    np.add.at(out, doc, values.astype(np.float64) * w[:, None])
    return out


def e1(emb: np.ndarray, doc_ptr: np.ndarray, chunk_len: np.ndarray) -> np.ndarray:
    return weighted_mean(emb, doc_ptr, chunk_len).astype(np.float32)


def e2(chunk_probs: np.ndarray, doc_ptr: np.ndarray, chunk_len: np.ndarray) -> np.ndarray:
    return weighted_mean(chunk_probs, doc_ptr, chunk_len)


def zero_empty(raw: dict, doc_ptr: np.ndarray) -> dict:
    """Documents with no chunks (empty text) get all-zero probabilities in every head, so
    calibration keeps them at 0, no threshold passes, and the output is "Not sure"."""
    empty = np.diff(doc_ptr) == 0
    if not empty.any():
        return raw
    out = {}
    for k, v in raw.items():
        v = np.array(v, dtype=float, copy=True)
        v[empty] = 0.0
        out[k] = v
    return out
