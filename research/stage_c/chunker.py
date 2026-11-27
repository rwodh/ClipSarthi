"""The plan's chunker (section 3; PREREG section 6). Gold and ASR text use exactly this code.

Steps, all deterministic:
  1. normalise: NFC, punctuation removed (apostrophes deleted inside words, every other Unicode
     punctuation character -> space), control characters removed, whitespace collapsed. ZWJ/ZWNJ
     are kept (Bangla needs them). Case is kept (the encoder is cased).
     Removing punctuation *before* tokenising is what makes the cut independent of punctuation,
     sentence ends and ASR-segment boundaries: a punctuated reference and an unpunctuated ASR
     string with the same words give the same token ids and so the same windows.
  2. tokenise with the encoder's own tokenizer, no special tokens, no prefix.
  3. optional cap: keep the first `max_doc_tokens` tokens (config; provisional, D7).
  4. windows of W tokens with overlap S = W/4: starts 0, W-S, 2(W-S), ...; the last window ends
     at the last token. A text of n <= W tokens is one window.
  5. each window becomes [CLS] + prefix ids + window + [SEP]. If that exceeds the encoder limit,
     W is capped to fit (PREREG section 6), and S stays W_nominal / 4.

The chunk's weight for E1/E2 is its number of window tokens (prefix and specials excluded).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

NORMALISER_VERSION = "c3-norm-1"
_APOSTROPHES = "'’ʼ"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def normalise(text: str | None) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = _CONTROL.sub(" ", text)
    out = []
    for ch in text:
        if ch in _APOSTROPHES:
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("P") or (cat.startswith("Z") or ch in "\t\n\r"):
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


@dataclass(frozen=True)
class ChunkSpec:
    W: int                 # nominal window (128, 256, 512)
    S: int                 # overlap, W_nominal / 4
    W_eff: int             # window actually used after fitting prefix + specials
    prefix_ids: tuple[int, ...]
    cls_id: int
    sep_id: int
    max_doc_tokens: int | None

    @property
    def stride(self) -> int:
        return self.W_eff - self.S


def make_spec(tokenizer, W: int, prefix: str, max_input_tokens: int, overlap_ratio: float = 0.25,
              max_doc_tokens: int | None = None) -> ChunkSpec:
    prefix_ids = tuple(tokenizer(prefix, add_special_tokens=False)["input_ids"]) if prefix else ()
    W_eff = min(W, max_input_tokens - 2 - len(prefix_ids))
    S = int(round(W * overlap_ratio))
    if not 0 <= S < W_eff:
        raise ValueError(f"overlap {S} does not fit window {W_eff}")
    return ChunkSpec(W=W, S=S, W_eff=W_eff, prefix_ids=prefix_ids, cls_id=tokenizer.cls_token_id,
                     sep_id=tokenizer.sep_token_id, max_doc_tokens=max_doc_tokens)


def window_starts(n: int, W: int, S: int) -> list[tuple[int, int]]:
    """[(start, end)] covering n tokens with windows of W and overlap S."""
    if n <= 0:
        return []
    if n <= W:
        return [(0, n)]
    stride = W - S
    spans, start = [], 0
    while True:
        end = start + W
        if end >= n:
            spans.append((start, n))
            return spans
        spans.append((start, end))
        start += stride


def token_ids(tokenizer, text: str, max_doc_tokens: int | None = None) -> list[int]:
    ids = tokenizer(normalise(text), add_special_tokens=False, verbose=False)["input_ids"]
    return ids[:max_doc_tokens] if max_doc_tokens else ids


def chunk_ids(tokenizer, text: str, spec: ChunkSpec) -> list[list[int]]:
    """Window token ids (without prefix and specials) for one text. Empty text -> no chunks."""
    ids = token_ids(tokenizer, text, spec.max_doc_tokens)
    return [ids[a:b] for a, b in window_starts(len(ids), spec.W_eff, spec.S)]


def model_input(window: list[int], spec: ChunkSpec) -> list[int]:
    return [spec.cls_id, *spec.prefix_ids, *window, spec.sep_id]
