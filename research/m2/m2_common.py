"""Text normalisation and ASR metrics for ClipSarthi M2 (public track, v1.0.2).

Implements PHASE_C_SPEC.md, version 1.0.2 (v1.0.0 plus amendments 1 and 2). Frozen: see
FREEZE_RECORD.json. Any change is a documented amendment made before models are run.

Steps, applied identically to references and hypotheses:
  a  NFC
  b  consistent nukta composition (ড় ঢ় য়)
  c  remove ZWJ / ZWNJ
  d  strip punctuation (including the danda, quotes and hyphens); apostrophes
     are deleted (the two sides join), all other punctuation becomes a space
  e  NUM canonicalisation: number spans -> NUM:<value>, with a fused counting
     suffix kept in the same token (NUM:14|টি)                (primary view only)
  f  lowercase Latin
  g  collapse whitespace

Views: ``primary`` = a-g, ``strict`` = the same without e.

The Kaggle notebooks attach this file and m2_numparse.py unchanged, so local
tests and Kaggle runs score with the same rules. Nothing is imported from the
app or from research.eval. Third-party imports: ``regex`` and ``jiwer``.
"""
from __future__ import annotations

import unicodedata

import regex

try:                                    # package import (local)
    from research.m2 import m2_numparse as numparse
except ImportError:                     # flat import (Kaggle input folder)
    import m2_numparse as numparse

NORMALISER_VERSION = "1.0.2"
VIEWS = ("primary", "strict")
NUM_PREFIX = "NUM:"

_ZW = str.maketrans("", "", "‌‍")
_LATIN_RUN = regex.compile(r"\p{Script=Latin}+")
# Apostrophes: U+0027 APOSTROPHE, U+2019 RIGHT SINGLE QUOTATION MARK (the usual
# typographic apostrophe), U+02BC MODIFIER LETTER APOSTROPHE. Other quote marks,
# including U+2018, are ordinary punctuation and become spaces.
APOSTROPHES = "'’ʼ"
_APOS_DELETE = str.maketrans("", "", APOSTROPHES)
# An apostrophe inside a word, except between two digits (5'10 is not one number).
_APOS_IN_WORD = regex.compile(
    rf"(?<=[\p{{L}}\p{{M}}])[{APOSTROPHES}](?=[\p{{L}}\p{{M}}\p{{Nd}}])"
    rf"|(?<=\p{{Nd}})[{APOSTROPHES}](?=[\p{{L}}\p{{M}}])")


# ---------------------------------------------------------------- normaliser
def _steps_abc(text: str) -> str:
    """a, b, c, and the in-word part of d's apostrophe rule.

    Apostrophes inside a word are deleted here, before the number parser, so
    দু'টি is read like দুটি. Every other apostrophe is deleted in step d. The
    text that comes out is the same as deleting all apostrophes in step d.
    """
    return _APOS_IN_WORD.sub("", numparse.nfc_nukta(text).translate(_ZW))


def _steps_dfg(text: str) -> str:
    """d: apostrophes are deleted; every other punctuation or symbol character
    (Unicode P*, S*) becomes a space. Combining marks are never touched, so
    Bangla vowel signs stay attached.
    f: Latin letters are lowercased. g: whitespace is collapsed."""
    text = text.translate(_APOS_DELETE)
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    text = _LATIN_RUN.sub(lambda m: m.group().lower(), text)
    return " ".join(text.split())


def normalise_with_log(text: str | None, view: str = "primary") -> tuple[str, list[dict]]:
    """Normalised text plus the number-parser log (empty in the strict view).

    Step e runs before step d inside the primary view, because the parser has to
    see grouping commas, decimal points, hyphens and percent signs to tell a
    supported number from an unsupported one. A converted span becomes the
    single token ``NUM:<value>`` or, with a fused counting suffix,
    ``NUM:<value>|<suffix>``; an unsupported span stays as written and then
    goes through steps d, f and g like any other text.
    """
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}, got {view!r}")
    text = _steps_abc(text or "")
    if view == "strict":
        return _steps_dfg(text), []
    items, events = numparse.canonicalise(text)
    out = []
    for kind, value in items:
        if kind == "num":
            out.append(NUM_PREFIX + value)
        else:
            out.extend(_steps_dfg(value).split())
    return " ".join(out), events


def normalise(text: str | None, view: str = "primary") -> str:
    """Normalise one reference or hypothesis. Apply to both sides, always."""
    return normalise_with_log(text, view)[0]


def graphemes(text: str) -> list[str]:
    """Extended grapheme clusters; one visual Bangla unit is one item."""
    return regex.findall(r"\X", text)


# -------------------------------------------------------------------- metrics
_SPACE = "▁"


def _edit_counts(ref_items: list[str], hyp_items: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) between two item lists, via jiwer."""
    if not ref_items:
        return 0, 0, len(hyp_items)
    if not hyp_items:
        return 0, len(ref_items), 0
    import jiwer

    vocab: dict[str, str] = {}

    def enc(items):
        return " ".join(vocab.setdefault(i, f"t{len(vocab)}") for i in items)

    out = jiwer.process_words(enc(ref_items), enc(hyp_items))
    return out.substitutions, out.deletions, out.insertions


def _char_counts(ref: str, hyp: str) -> tuple[int, int, int]:
    """Code-point edits via jiwer.process_characters (spaces between words count)."""
    if not ref:
        return 0, 0, len(hyp)
    if not hyp:
        return 0, len(ref), 0
    import jiwer

    out = jiwer.process_characters(ref, hyp)
    return out.substitutions, out.deletions, out.insertions


def _log_counts(events: list[dict]) -> dict:
    out = {"converted": 0, "unsupported": 0, "unsupported_by_reason": {}}
    for e in events:
        if e["type"] == "converted":
            out["converted"] += 1
        else:
            out["unsupported"] += 1
            by = out["unsupported_by_reason"]
            by[e["reason"]] = by.get(e["reason"], 0) + 1
    return out


def utterance_errors(reference: str, hypothesis: str, view: str = "primary") -> dict:
    """Error counts for one pair. Inputs are raw text; both sides are normalised."""
    r, r_log = normalise_with_log(reference, view)
    h, h_log = normalise_with_log(hypothesis, view)
    ws, wd, wi = _edit_counts(r.split(), h.split())
    cs, cd, ci = _char_counts(r, h)
    r_g = [_SPACE if g == " " else g for g in graphemes(r)]
    h_g = [_SPACE if g == " " else g for g in graphemes(h)]
    gs, gd, gi = _edit_counts(r_g, h_g)
    return {
        "word_sub": ws, "word_del": wd, "word_ins": wi, "word_total": len(r.split()),
        "char_sub": cs, "char_del": cd, "char_ins": ci, "char_total": len(r),
        "grapheme_sub": gs, "grapheme_del": gd, "grapheme_ins": gi, "grapheme_total": len(r_g),
        "ref_numbers": _log_counts(r_log), "hyp_numbers": _log_counts(h_log),
    }


_COUNT_KEYS = ("word_sub", "word_del", "word_ins", "word_total",
               "char_sub", "char_del", "char_ins", "char_total",
               "grapheme_sub", "grapheme_del", "grapheme_ins", "grapheme_total")


def pooled_error_rates(refs: list[str], hyps: list[str], view: str = "primary") -> dict:
    """Pooled error rates: total errors / total reference units.

    wer            whitespace tokens
    cer            code points, via jiwer (primary CER)
    cer_grapheme   extended grapheme clusters (secondary CER)
    Both CERs count the space between words as one unit.
    ``ref_numbers`` / ``hyp_numbers`` count number spans converted to NUM and
    spans left unchanged, by reason (always zero in the strict view).
    """
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps must have the same length")
    tot = dict.fromkeys(_COUNT_KEYS, 0)
    numbers = {"ref_numbers": _log_counts([]), "hyp_numbers": _log_counts([])}
    for r, h in zip(refs, hyps):
        e = utterance_errors(r, h, view)
        for k in _COUNT_KEYS:
            tot[k] += e[k]
        for side in numbers:
            numbers[side]["converted"] += e[side]["converted"]
            numbers[side]["unsupported"] += e[side]["unsupported"]
            for reason, c in e[side]["unsupported_by_reason"].items():
                by = numbers[side]["unsupported_by_reason"]
                by[reason] = by.get(reason, 0) + c
    w_err = tot["word_sub"] + tot["word_del"] + tot["word_ins"]
    c_err = tot["char_sub"] + tot["char_del"] + tot["char_ins"]
    g_err = tot["grapheme_sub"] + tot["grapheme_del"] + tot["grapheme_ins"]
    return {
        **tot,
        "word_errors": w_err, "char_errors": c_err, "grapheme_errors": g_err,
        "wer": w_err / tot["word_total"] if tot["word_total"] else 0.0,
        "cer": c_err / tot["char_total"] if tot["char_total"] else 0.0,
        "cer_grapheme": g_err / tot["grapheme_total"] if tot["grapheme_total"] else 0.0,
        **numbers,
        "view": view,
        "normaliser_version": NORMALISER_VERSION,
        "parser_version": numparse.PARSER_VERSION,
    }


# --------------------------------------------------------------- script share
def script_share(text: str | None) -> dict:
    """Share of letters (and their marks) by script: bengali, latin, other.

    Digits, punctuation and spaces are ignored. An empty or letter-free string
    gives zeros and ``n_letters == 0``.
    """
    counts = {"bengali": 0, "latin": 0, "other": 0}
    for ch in unicodedata.normalize("NFC", text or ""):
        if unicodedata.category(ch)[0] not in "LM":
            continue
        if "ঀ" <= ch <= "৿":
            counts["bengali"] += 1
        elif "LATIN" in unicodedata.name(ch, ""):
            counts["latin"] += 1
        else:
            counts["other"] += 1
    n = sum(counts.values())
    out = {k: (v / n if n else 0.0) for k, v in counts.items()}
    out["n_letters"] = n
    return out
