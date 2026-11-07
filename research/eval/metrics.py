"""Normalised WER/CER and RTF helpers for the ASR benchmark."""
from __future__ import annotations

from functools import lru_cache

import jiwer


@lru_cache(maxsize=1)
def _normaliser():
    from whisper.normalizers import EnglishTextNormalizer

    return EnglishTextNormalizer()


def normalise(text: str) -> str:
    """Whisper's English normaliser, applied to references and hypotheses."""
    return _normaliser()(text or "").strip()


def pooled_wer_cer(refs: list[str], hyps: list[str]) -> dict:
    """Pooled (total errors / total reference units) WER and CER.

    Inputs are raw text; both sides are normalised here.
    """
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps must have the same length")
    w_err = w_tot = c_err = c_tot = 0
    for r, h in zip(refs, hyps):
        r, h = normalise(r), normalise(h)
        r_words = r.split()
        w_tot += len(r_words)
        c_tot += len(r)
        if not r_words:
            # Empty reference: every hypothesis word is an insertion.
            w_err += len(h.split())
            c_err += len(h)
            continue
        if not h:
            w_err += len(r_words)
            c_err += len(r)
            continue
        wo = jiwer.process_words(r, h)
        w_err += wo.substitutions + wo.deletions + wo.insertions
        co = jiwer.process_characters(r, h)
        c_err += co.substitutions + co.deletions + co.insertions
    return {
        "word_errors": w_err,
        "word_total": w_tot,
        "char_errors": c_err,
        "char_total": c_tot,
        "wer": w_err / w_tot if w_tot else 0.0,
        "cer": c_err / c_tot if c_tot else 0.0,
    }


def rtf(proc_s: float, audio_s: float) -> float:
    """Real-time factor: processing seconds per audio second."""
    if audio_s <= 0:
        raise ValueError("audio_s must be positive")
    return proc_s / audio_s
