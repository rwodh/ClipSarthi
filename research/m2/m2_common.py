"""Shared text normalisation and ASR metrics for ClipSarthi M2.

One self-contained file on purpose: the Kaggle notebooks attach this exact file,
so local tests and Kaggle runs score with identical rules. It imports nothing
from the app and nothing from research.eval.

Two scoring profiles (see NORMALISER.md for the rules and their status):

  strict   base rules only
  primary  base rules + number canonicalisation + alias mapping

Filler tags are removed in both profiles, by exact token match only.

Third-party imports: ``regex`` (grapheme clusters) and ``jiwer`` (alignment).
"""
from __future__ import annotations

import hashlib
import json
import unicodedata

import regex

# --------------------------------------------------------------------- spec
# The rule tables are data, so a rule change is a visible diff and changes
# SPEC_SHA256 (pinned in tests/test_m2_common.py).
#
# STATUS: DRAFT. `fil_tokens`, `aliases` and the scope of number
# canonicalisation must be copied from the approved Phase C document before
# this is frozen as 1.0.0. See NORMALISER.md, "Open items".
NORMALISER_VERSION = "0.1.0-draft"

SPEC: dict = {
    "version": NORMALISER_VERSION,
    # Tokens removed when the whole whitespace token equals one of these
    # (compared case-insensitively, before punctuation is touched).
    "fil_tokens": ["[FIL]", "<FIL>"],
    # primary only: token -> canonical token, applied after the base rules.
    "aliases": {},
    # primary only: digits written in these scripts become ASCII digits.
    "digit_map": {
        "০": "0", "১": "1", "২": "2", "৩": "3", "৪": "4",
        "৫": "5", "৬": "6", "৭": "7", "৮": "8", "৯": "9",
    },
    # Deleted (not replaced by a space) so that "don't" stays one token.
    "apostrophes": ["'", "’", "‘", "ʼ"],
}

PROFILES = ("primary", "strict")


def spec_sha256(spec: dict | None = None) -> str:
    """Hash of the rule tables. Stored with every result that used them."""
    blob = json.dumps(spec or SPEC, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


SPEC_SHA256 = spec_sha256()

# ---------------------------------------------------------------- normaliser
_DIGIT_GROUP = regex.compile(r"(?<=\d),(?=\d{3}(?!\d))")  # 1,000 -> 1000
_DECIMAL_POINT = regex.compile(r"(?<=\d)\.(?=\d)")
_DECIMAL_SENTINEL = ""  # private-use code point; never in real text


def _base_chars(text: str, apostrophes: frozenset[str]) -> str:
    """Punctuation and symbols to spaces; format characters deleted.

    Combining marks (category M*) are never touched: Bangla vowel signs,
    hasanta, nukta, anusvara and chandrabindu are all marks, and removing them
    (as Whisper's BasicTextNormalizer does) splits words into fragments.
    """
    out = []
    for ch in text:
        if ch in apostrophes:
            continue
        cat = unicodedata.category(ch)
        if cat == "Cf":            # ZWJ, ZWNJ, BOM, soft hyphen
            continue
        if cat[0] in "PSZ" or cat == "Cc":
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def normalise(text: str | None, profile: str = "primary", spec: dict | None = None) -> str:
    """Normalise one reference or hypothesis. Apply to both sides, always."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    spec = spec or SPEC
    text = unicodedata.normalize("NFC", text or "")

    # 1. Filler tags: exact whitespace-token match, before punctuation rules
    #    (the tags themselves contain brackets).
    fil = {t.casefold() for t in spec["fil_tokens"]}
    if fil:
        text = " ".join(t for t in text.split() if t.casefold() not in fil)

    # 2. Number canonicalisation (primary only): one digit script, no
    #    thousands separators, decimal point kept inside a number.
    if profile == "primary":
        text = text.translate(str.maketrans(spec["digit_map"]))
        text = _DIGIT_GROUP.sub("", text)
        text = _DECIMAL_POINT.sub(_DECIMAL_SENTINEL, text)

    # 3. Base rules: lowercase Latin, punctuation/symbols to space.
    text = _base_chars(text.lower(), frozenset(spec["apostrophes"]))
    text = text.replace(_DECIMAL_SENTINEL, ".")
    tokens = text.split()

    # 4. Aliases (primary only): whole-token replacement.
    if profile == "primary" and spec["aliases"]:
        aliases = spec["aliases"]
        tokens = [aliases.get(t, t) for t in tokens]

    return unicodedata.normalize("NFC", " ".join(tokens))


def graphemes(text: str) -> list[str]:
    """Extended grapheme clusters; one visual Bangla unit is one item."""
    return regex.findall(r"\X", text)


# -------------------------------------------------------------------- metrics
_SPACE = "▁"  # stands for a space when scoring characters


def _edit_counts(ref_items: list[str], hyp_items: list[str]) -> tuple[int, int, int]:
    """(substitutions, deletions, insertions) between two token lists."""
    if not ref_items:
        return 0, 0, len(hyp_items)
    if not hyp_items:
        return 0, len(ref_items), 0
    import jiwer

    # Map each distinct item to a single private token so jiwer's whitespace
    # tokenisation cannot split or merge anything.
    vocab: dict[str, str] = {}
    def enc(items):
        return " ".join(vocab.setdefault(i, f"t{len(vocab)}") for i in items)
    out = jiwer.process_words(enc(ref_items), enc(hyp_items))
    return out.substitutions, out.deletions, out.insertions


def utterance_errors(reference: str, hypothesis: str, profile: str = "primary",
                     spec: dict | None = None) -> dict:
    """Error counts for one pair. Inputs are raw text; both sides are normalised."""
    r = normalise(reference, profile, spec)
    h = normalise(hypothesis, profile, spec)
    r_w, h_w = r.split(), h.split()
    r_c = [_SPACE if g == " " else g for g in graphemes(r)]
    h_c = [_SPACE if g == " " else g for g in graphemes(h)]
    ws, wd, wi = _edit_counts(r_w, h_w)
    cs, cd, ci = _edit_counts(r_c, h_c)
    return {
        "word_sub": ws, "word_del": wd, "word_ins": wi, "word_total": len(r_w),
        "char_sub": cs, "char_del": cd, "char_ins": ci, "char_total": len(r_c),
    }


def pooled_error_rates(refs: list[str], hyps: list[str], profile: str = "primary",
                       spec: dict | None = None) -> dict:
    """Pooled WER and grapheme CER: total errors / total reference units.

    WER is over whitespace tokens. CER is over extended grapheme clusters and
    counts the space between words as one unit.
    """
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps must have the same length")
    tot = dict.fromkeys(
        ("word_sub", "word_del", "word_ins", "word_total",
         "char_sub", "char_del", "char_ins", "char_total"), 0)
    for r, h in zip(refs, hyps):
        for k, v in utterance_errors(r, h, profile, spec).items():
            tot[k] += v
    w_err = tot["word_sub"] + tot["word_del"] + tot["word_ins"]
    c_err = tot["char_sub"] + tot["char_del"] + tot["char_ins"]
    return {
        **tot,
        "word_errors": w_err,
        "char_errors": c_err,
        "wer": w_err / tot["word_total"] if tot["word_total"] else 0.0,
        "cer": c_err / tot["char_total"] if tot["char_total"] else 0.0,
        "profile": profile,
        "normaliser_version": (spec or SPEC)["version"],
        "spec_sha256": spec_sha256(spec),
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
