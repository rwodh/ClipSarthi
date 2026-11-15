"""Frozen lookup-table number parser for the M2 normaliser (Phase C, step e).

Turns supported number spans into ``NUM:<value>`` and leaves everything else
exactly as it was, logging each span it declined. It never guesses: a span is
converted only when the tables and the grammar below give one reading.

Supported
  * Bangla or ASCII digits, optionally with valid grouping commas
    (1,000 / 12,34,567), optionally with a fused suffix (টা টি টায় টার জন)
  * Bangla number words 0-99 from a lookup table, fused hundreds (পাঁচশো),
    হাজার লাখ লক্ষ কোটি শো শত, and আড়াই, দেড়, সাড়ে + n
  * English number words with hundred, thousand, lakh, million, crore, billion
  * digits as the coefficient of a multiplier word (১০ লাখ)

Unsupported (left unchanged, logged with a reason)
  year, year_like, phone_or_code, decimal, range, ordinal, percentage,
  mixed_string, fraction_word, ambiguous_word, bare_multiplier,
  mixed_language, unparsable_sequence

Self-contained: standard library plus ``regex``.
"""
from __future__ import annotations

import unicodedata

import regex

PARSER_VERSION = "1.0.2"
# 1.0.1 (amendment 1): a fused counting suffix stays in the converted token,
# NUM:<value>|<suffix>, so the number of tokens is unchanged (১৪টি -> NUM:14|টি).
# 1.0.2 (amendment 2): লক্ষ is a multiplier (100,000) with the same rule as লাখ:
# it is converted only after a number (কুড়ি লক্ষ -> NUM:2000000); on its own
# (লক্ষ করুন, "notice") it stays as written and is logged as bare_multiplier.

_NUKTA = {"ড়": "ড়", "ঢ়": "ঢ়", "য়": "য়"}


def nfc_nukta(text: str) -> str:
    """Steps a and b: NFC, then ড় ঢ় য় as single precomposed code points.

    NFC alone always decomposes these three letters (they are composition
    exclusions), so they are recomposed here to get one consistent form.
    """
    text = unicodedata.normalize("NFC", text)
    for decomposed, composed in _NUKTA.items():
        text = text.replace(decomposed, composed)
    return text


def _table(d: dict) -> dict:
    return {nfc_nukta(k): v for k, v in d.items()}


def _set(*words) -> frozenset:
    return frozenset(nfc_nukta(w) for w in words)


# ------------------------------------------------------------------ tables
# Bangla has a separate word for every number up to 99; spelling variants in
# common use are listed next to each other. বার (12) is left out on purpose:
# it also means "times".
BN_UNITS = _table({
    "শূন্য": 0, "এক": 1, "দুই": 2, "তিন": 3, "চার": 4, "পাঁচ": 5, "ছয়": 6, "সাত": 7, "আট": 8,
    "নয়": 9, "দশ": 10,
    "এগারো": 11, "এগার": 11, "বারো": 12, "তেরো": 13, "তের": 13, "চৌদ্দ": 14, "চোদ্দ": 14,
    "পনেরো": 15, "পনের": 15, "ষোলো": 16, "ষোল": 16, "সতেরো": 17, "সতের": 17,
    "আঠারো": 18, "আঠার": 18, "উনিশ": 19, "ঊনিশ": 19, "বিশ": 20, "কুড়ি": 20,
    "একুশ": 21, "বাইশ": 22, "তেইশ": 23, "চব্বিশ": 24, "পঁচিশ": 25, "ছাব্বিশ": 26, "সাতাশ": 27,
    "আটাশ": 28, "ঊনত্রিশ": 29, "উনত্রিশ": 29, "ত্রিশ": 30, "তিরিশ": 30,
    "একত্রিশ": 31, "বত্রিশ": 32, "তেত্রিশ": 33, "চৌত্রিশ": 34, "পঁয়ত্রিশ": 35, "পঁইত্রিশ": 35,
    "ছত্রিশ": 36, "সাঁইত্রিশ": 37, "সাতত্রিশ": 37, "আটত্রিশ": 38, "ঊনচল্লিশ": 39, "উনচল্লিশ": 39,
    "চল্লিশ": 40,
    "একচল্লিশ": 41, "বিয়াল্লিশ": 42, "তেতাল্লিশ": 43, "চুয়াল্লিশ": 44, "চৌচল্লিশ": 44,
    "পঁয়তাল্লিশ": 45, "ছেচল্লিশ": 46, "সাতচল্লিশ": 47, "আটচল্লিশ": 48, "ঊনপঞ্চাশ": 49,
    "উনপঞ্চাশ": 49, "পঞ্চাশ": 50,
    "একান্ন": 51, "বায়ান্ন": 52, "বাহান্ন": 52, "তিপ্পান্ন": 53, "তেপ্পান্ন": 53, "চুয়ান্ন": 54,
    "পঞ্চান্ন": 55, "ছাপ্পান্ন": 56, "সাতান্ন": 57, "আটান্ন": 58, "ঊনষাট": 59, "উনষাট": 59,
    "ষাট": 60,
    "একষট্টি": 61, "বাষট্টি": 62, "তেষট্টি": 63, "চৌষট্টি": 64, "পঁয়ষট্টি": 65, "ছেষট্টি": 66,
    "ছিষট্টি": 66, "সাতষট্টি": 67, "আটষট্টি": 68, "ঊনসত্তর": 69, "উনসত্তর": 69, "সত্তর": 70,
    "একাত্তর": 71, "বাহাত্তর": 72, "তিয়াত্তর": 73, "চুয়াত্তর": 74, "পঁচাত্তর": 75, "ছিয়াত্তর": 76,
    "সাতাত্তর": 77, "আটাত্তর": 78, "ঊনআশি": 79, "উনআশি": 79, "আশি": 80,
    "একাশি": 81, "বিরাশি": 82, "তিরাশি": 83, "চুরাশি": 84, "পঁচাশি": 85, "ছিয়াশি": 86,
    "সাতাশি": 87, "আটাশি": 88, "ঊননব্বই": 89, "উননব্বই": 89, "নব্বই": 90,
    "একানব্বই": 91, "বিরানব্বই": 92, "তিরানব্বই": 93, "চুরানব্বই": 94, "পঁচানব্বই": 95,
    "ছিয়ানব্বই": 96, "সাতানব্বই": 97, "আটানব্বই": 98, "নিরানব্বই": 99,
})
# Stems that only occur fused (দুটি, দুজন, দুশো).
BN_FUSED_STEMS = _table({"দু": 2})
BN_HALVES = _table({"দেড়": 1.5, "আড়াই": 2.5})
BN_SARE = nfc_nukta("সাড়ে")
BN_MULT = _table({"শো": 100, "শত": 100, "হাজার": 1000, "লাখ": 100_000, "লক্ষ": 100_000,
                  "কোটি": 10_000_000})
BN_HUNDRED_SUFFIXES = ("শো", "শত", "শ")
FUSED_SUFFIXES = tuple(nfc_nukta(s) for s in ("টায়", "টার", "টা", "টি", "জন"))

EN_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
EN_TENS = {w: 10 * i for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
EN_MULT = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "million": 10**6,
           "crore": 10**7, "billion": 10**9}

YEAR_AFTER = _set("সাল", "সালে", "সালের", "সালেই", "সালেও", "সালটি", "খ্রিস্টাব্দ", "খ্রিস্টাব্দে",
                  "খ্রিস্টাব্দের", "খ্রিষ্টাব্দ", "খ্রিষ্টাব্দে", "খ্রিষ্টাব্দের", "খ্রিস্টপূর্বাব্দ",
                  "খ্রিস্টপূর্বাব্দে", "বঙ্গাব্দ", "বঙ্গাব্দে")
YEAR_BEFORE = _set("সাল", "সন", "খ্রিস্টপূর্ব", "খ্রিষ্টপূর্ব")
PERCENT_AFTER = ("শতাংশ", "পার্সেন্ট", "percent")          # prefixes of the next word
FRACTION_BEFORE = _set("সোয়া", "পৌনে")
DECIMAL_WORDS = _set("দশমিক", "পয়েন্ট", "point")
AMBIGUOUS_ALONE = _set("নয়")                               # also "is not"
ORDINAL_SUFFIXES = tuple(nfc_nukta(s) for s in (
    "তম", "র্থ", "ষ্ঠ", "শে", "লা", "রা", "ঠা", "ম", "য়", "ই", "st", "nd", "rd", "th"))

# --------------------------------------------------------------- digit forms
_BN_DIGITS = "০১২৩৪৫৬৭৮৯"
_TO_ASCII = str.maketrans(_BN_DIGITS, "0123456789")
_ANY_DIGIT = regex.compile(r"[0-9০-৯]")
_SUFFIX_ALT = "|".join(FUSED_SUFFIXES)
_NUM_TOKEN = regex.compile(rf"NUM:[0-9]+(?:\.5)?(?:\|(?:{_SUFFIX_ALT}))?")
_ORDINAL_ALT = "|".join(ORDINAL_SUFFIXES)


def _digit_patterns(d: str) -> dict:
    integer = rf"(?:{d}{{1,3}}(?:,{d}{{3}})+|{d}{{1,2}}(?:,{d}{{2}})+,{d}{{3}}|{d}+)"
    return {
        "int": regex.compile(rf"(?P<int>{integer})(?P<suffix>{_SUFFIX_ALT})?"),
        "decimal": regex.compile(rf"[{d[1:-1]},]+\.{d}+"),
        "range": regex.compile(rf"[{d[1:-1]},]+[-–—][{d[1:-1]},]+"),
        "ordinal": regex.compile(rf"{d}+(?:{_ORDINAL_ALT})"),
    }


_PATTERNS = {"ascii": _digit_patterns("[0-9]"), "bn": _digit_patterns("[০-৯]")}


def _is_punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def _split_punct(token: str) -> tuple[str, str, str]:
    """(leading punctuation, core, trailing punctuation)."""
    i, j = 0, len(token)
    while i < j and _is_punct(token[i]):
        i += 1
    while j > i and _is_punct(token[j - 1]):
        j -= 1
    return token[:i], token[i:j], token[j:]


def _classify_digits(core: str, trail: str) -> dict:
    """A token whose core contains a digit."""
    has_ascii = bool(regex.search(r"[0-9]", core))
    has_bn = bool(regex.search(r"[০-৯]", core))
    if has_ascii and has_bn:
        return {"kind": "unsupported", "reason": "mixed_string"}
    pat = _PATTERNS["ascii" if has_ascii else "bn"]
    percent = trail.startswith("%")
    m = pat["int"].fullmatch(core)
    if m:
        raw = m.group("int").translate(_TO_ASCII)
        plain, digits = "," not in raw, raw.replace(",", "")
        if percent:
            return {"kind": "unsupported", "reason": "percentage"}
        if plain and (len(digits) >= 7 or (digits[0] == "0" and len(digits) > 1)):
            return {"kind": "unsupported", "reason": "phone_or_code"}
        return {"kind": "digits", "value": int(digits), "suffix": m.group("suffix") or "",
                "year_like": plain and len(digits) == 4 and 1000 <= int(digits) <= 2999
                and not m.group("suffix")}
    if pat["decimal"].fullmatch(core):
        return {"kind": "unsupported", "reason": "percentage" if percent else "decimal"}
    if pat["range"].fullmatch(core):
        return {"kind": "unsupported", "reason": "range"}
    if pat["ordinal"].fullmatch(core):
        return {"kind": "unsupported", "reason": "ordinal"}
    return {"kind": "unsupported", "reason": "mixed_string"}


def _bn_word(word: str):
    """(kind, value) for a Bangla number word without a counting suffix, or None."""
    if word in BN_UNITS:
        return "unit", BN_UNITS[word]
    if word in BN_HALVES:
        return "half", BN_HALVES[word]
    if word == BN_SARE:
        return "sare", None
    if word in BN_MULT:
        return "mult", BN_MULT[word]
    for suffix in BN_HUNDRED_SUFFIXES:
        if word.endswith(suffix) and len(word) > len(suffix):
            stem = word[: -len(suffix)]
            if stem in BN_UNITS and 1 <= BN_UNITS[stem] <= 99:
                return "hundred_fused", BN_UNITS[stem] * 100
            if stem in BN_FUSED_STEMS:
                return "hundred_fused", BN_FUSED_STEMS[stem] * 100
            if stem in BN_HALVES:
                return "hundred_fused", int(BN_HALVES[stem] * 100)
    return None


def _classify_word(core: str) -> list[dict]:
    """Number-word reading(s) of a token without digits; [] if it is not one.
    A hyphenated English compound (twenty-one) gives two parts."""
    if core in DECIMAL_WORDS or core.lower() in DECIMAL_WORDS:
        return [{"kind": "decimal_word", "lang": None}]
    hit = _bn_word(core)
    if hit:
        return [{"kind": hit[0], "value": hit[1], "lang": "bn", "suffix": ""}]
    for suffix in FUSED_SUFFIXES:
        if core.endswith(suffix) and len(core) > len(suffix):
            stem = core[: -len(suffix)]
            hit = _bn_word(stem)
            if hit and hit[0] in ("unit", "hundred_fused"):
                return [{"kind": hit[0], "value": hit[1], "lang": "bn", "suffix": suffix}]
            if stem in BN_FUSED_STEMS:
                return [{"kind": "unit", "value": BN_FUSED_STEMS[stem], "lang": "bn", "suffix": suffix}]
    parts = []
    for piece in core.lower().split("-"):
        if piece in EN_ONES:
            parts.append({"kind": "ones", "value": EN_ONES[piece], "lang": "en", "suffix": ""})
        elif piece in EN_TENS:
            parts.append({"kind": "tens", "value": EN_TENS[piece], "lang": "en", "suffix": ""})
        elif piece in EN_MULT:
            parts.append({"kind": "mult", "value": EN_MULT[piece], "lang": "en", "suffix": ""})
        else:
            return []
    return parts


def _compose(parts: list[tuple[str, object]]):
    """Value of a run of number parts, or None when the grammar has no single
    reading. Magnitudes must strictly decrease (কোটি > লাখ > হাজার > শো)."""
    total, cur, cur_kind, last_big, sare = 0, None, None, float("inf"), False
    for kind, val in parts:
        if kind == "sare":
            if cur is not None or sare:
                return None
            sare = True
        elif kind in ("unit", "ones", "tens"):
            if val == 0 and len(parts) > 1:
                return None
            if sare:
                if kind == "tens" or val == 0:
                    return None
                cur, cur_kind, sare = val + 0.5, "half", False
            elif cur is None:
                cur, cur_kind = val, "tens" if kind == "tens" else "unit"
            elif cur_kind == "hundred" and cur % 100 == 0:
                cur, cur_kind = cur + val, "hundred+tens" if kind == "tens" else "hundred+unit"
            elif cur_kind in ("tens", "hundred+tens") and kind == "ones" and 1 <= val <= 9:
                cur, cur_kind = cur + val, "unit" if cur_kind == "tens" else "hundred+unit"
            else:
                return None
        elif kind == "hundred_fused":
            if sare:
                cur, cur_kind, sare = val + 50, "hundred", False
            elif cur is None:
                cur, cur_kind = val, "hundred"
            else:
                return None
        elif kind in ("half", "digits"):
            if cur is not None or sare:
                return None
            cur, cur_kind = val, kind
        elif kind == "mult":
            if cur is None or sare:
                return None
            if val == 100:
                if cur_kind not in ("unit", "half", "digits") or cur >= 100:
                    return None
                cur, cur_kind = cur * 100, "hundred"
            else:
                if val >= last_big:
                    return None
                total, last_big, cur, cur_kind = total + cur * val, val, None, None
        else:
            return None
    if sare or cur_kind == "digits":
        return None
    if cur is not None:
        total += cur
    elif total == 0:
        return None
    return total


def _format(value) -> str | None:
    if float(value).is_integer():
        return str(int(value))
    if float(value * 2).is_integer():
        return f"{value:.1f}"
    return None


def _with_suffix(value: str, suffix: str) -> str:
    return f"{value}|{suffix}" if suffix else value


def canonicalise(text: str) -> tuple[list[tuple[str, str]], list[dict]]:
    """Split ``text`` (already through steps a-c) into items and a log.

    Items are ("text", token) for unchanged tokens and ("num", value) for a
    converted span. A fused counting suffix stays in the same item as
    ``<value>|<suffix>`` (``১৪টি`` -> ``14|টি``); a suffix written as a separate
    word stays a separate text item (``১৪ টি`` -> ``14``, ``টি``).
    The log has one entry per number span: converted, or unsupported + reason.
    """
    raw = text.split()
    toks = []
    for t in raw:
        lead, core, trail = _split_punct(t)
        if _NUM_TOKEN.fullmatch(t):
            # Already canonical (text normalised twice): pass through, not logged.
            info, parts = {"kind": "num_token", "value": t[4:]}, []
        elif _ANY_DIGIT.search(core):
            info = _classify_digits(core, trail)
            parts = []
        else:
            parts = _classify_word(core)
            info = {"kind": "word" if parts else "other"}
        toks.append({"raw": t, "lead": lead, "core": core, "trail": trail, "info": info, "parts": parts})

    def joined(a: int, b: int) -> bool:
        """No punctuation between token a and the next token b."""
        return not toks[a]["trail"] and not toks[b]["lead"]

    def is_mult(i: int) -> bool:
        return any(p["kind"] == "mult" for p in toks[i]["parts"])

    def is_decimal_word(i: int) -> bool:
        return bool(toks[i]["parts"]) and toks[i]["parts"][0]["kind"] == "decimal_word"

    def is_number(i: int) -> bool:
        kind = toks[i]["info"]["kind"]
        return kind in ("digits", "unsupported") or (kind == "word" and not is_decimal_word(i))

    def decimal_follows(i: int) -> bool:
        """Token i+1 is a decimal word with a number right after it (দুই দশমিক পাঁচ).
        A decimal word anywhere else is an ordinary word (তিন পয়েন্ট পেয়েছে)."""
        return (i + 2 < n and is_decimal_word(i + 1) and joined(i, i + 1)
                and joined(i + 1, i + 2) and is_number(i + 2))

    items, events, i, n = [], [], 0, len(toks)

    def keep(a: int, b: int, reason: str | None) -> None:
        for k in range(a, b):
            items.append(("text", toks[k]["raw"]))
        if reason:
            events.append({"type": "unsupported", "reason": reason,
                           "span": " ".join(toks[k]["raw"] for k in range(a, b))})

    def context_reason(a: int, b: int) -> str | None:
        """Why the span toks[a:b] must not be converted, judged from its neighbours."""
        if a > 0 and joined(a - 1, a):
            before = toks[a - 1]["core"]
            if before in FRACTION_BEFORE:
                return "fraction_word"
            if before in YEAR_BEFORE:
                return "year"
        if toks[b - 1]["trail"].startswith("%"):
            return "percentage"
        if b < n and joined(b - 1, b):
            after = toks[b]["core"]
            if after in YEAR_AFTER:
                return "year"
            if after.lower().startswith(PERCENT_AFTER):
                return "percentage"
        return None

    while i < n:
        tok = toks[i]
        kind = tok["info"]["kind"]
        starts_run = (kind == "word" and not is_decimal_word(i)) or (
            kind == "digits" and not tok["info"]["suffix"] and i + 1 < n and joined(i, i + 1)
            and (is_mult(i + 1) or decimal_follows(i)))
        if not starts_run:
            if kind == "digits":
                reason = context_reason(i, i + 1) or ("year_like" if tok["info"]["year_like"] else None)
                if reason:
                    keep(i, i + 1, reason)
                else:
                    value = str(tok["info"]["value"])
                    items.append(("num", _with_suffix(value, tok["info"]["suffix"])))
                    events.append({"type": "converted", "span": tok["raw"], "value": value,
                                   "suffix": tok["info"]["suffix"]})
            elif kind == "unsupported":
                keep(i, i + 1, tok["info"]["reason"])
            elif kind == "num_token":
                items.append(("num", tok["info"]["value"]))
            else:
                keep(i, i + 1, None)
            i += 1
            continue

        # collect the maximal run of number parts starting at i
        j = i
        while True:
            last = toks[j]
            ended = any(p.get("suffix") for p in last["parts"]) or j + 1 >= n or not joined(j, j + 1)
            if ended:
                break
            nxt = toks[j + 1]
            if is_decimal_word(j + 1):
                if not decimal_follows(j):
                    break
                j += 2
            elif nxt["info"]["kind"] == "word":
                j += 1
            elif (nxt["core"].lower() == "and" and j + 2 < n and joined(j + 1, j + 2)
                  and toks[j + 2]["info"]["kind"] == "word"
                  and all(p["lang"] == "en" for p in toks[j + 2]["parts"])
                  and all(p.get("lang") == "en" for p in last["parts"])):
                j += 2
            else:
                break
        end = j + 1
        span = toks[i:end]
        parts = []
        for t in span:
            if t["info"]["kind"] == "digits":
                parts.append({"kind": "digits", "value": t["info"]["value"], "lang": None})
            else:
                parts.extend(t["parts"])
        langs = {p["lang"] for p in parts if p.get("lang")}
        suffix = next((p["suffix"] for p in parts if p.get("suffix")), "")

        reason = None
        if any(p["kind"] == "decimal_word" for p in parts) or any(
                t["info"]["kind"] == "unsupported" for t in span):
            reason = "decimal"
        elif len(langs) > 1:
            reason = "mixed_language"
        elif len(span) == 1 and span[0]["core"] in AMBIGUOUS_ALONE:
            reason = "ambiguous_word"
        else:
            reason = context_reason(i, end)
        value = None
        if reason is None:
            composed = _compose([(p["kind"], p.get("value")) for p in parts])
            value = None if composed is None else _format(composed)
            if value is None:
                reason = ("bare_multiplier" if all(p["kind"] == "mult" for p in parts)
                          else "unparsable_sequence")
        if reason:
            keep(i, end, reason)
        else:
            items.append(("num", _with_suffix(value, suffix)))
            events.append({"type": "converted", "value": value, "suffix": suffix,
                           "span": " ".join(t["raw"] for t in span)})
        i = end
    return items, events
