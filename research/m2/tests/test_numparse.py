"""The frozen number parser against the numeral test list, plus table checks."""
from pathlib import Path

import pytest

from research.m2 import m2_common as mc
from research.m2 import m2_numparse as np_

CASES_FILE = Path(__file__).with_name("numeral_cases.tsv")


def load_cases():
    cases = []
    for n, line in enumerate(CASES_FILE.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.rstrip("\t").split("\t")
        assert len(cols) in (2, 3), f"line {n}: expected 2 or 3 tab-separated columns, got {len(cols)}"
        reasons = [r for r in cols[2].split(",") if r] if len(cols) == 3 else []
        cases.append(pytest.param(cols[0], cols[1], reasons, id=f"L{n}"))
    return cases


CASES = load_cases()


def test_the_list_is_large_enough_and_covers_every_reason():
    assert len(CASES) >= 120
    reasons = {r for c in CASES for r in c.values[2]}
    assert reasons == {"year", "year_like", "phone_or_code", "decimal", "range", "ordinal",
                       "percentage", "mixed_string", "fraction_word", "ambiguous_word",
                       "bare_multiplier", "mixed_language", "unparsable_sequence"}


@pytest.mark.parametrize("text,expected,reasons", CASES)
def test_numeral_case(text, expected, reasons):
    out, log = mc.normalise_with_log(text, "primary")
    assert out == np_.nfc_nukta(expected)
    assert [e["reason"] for e in log if e["type"] == "unsupported"] == reasons


@pytest.mark.parametrize("text,expected,reasons", CASES)
def test_strict_view_never_produces_num(text, expected, reasons):
    out, log = mc.normalise_with_log(text, "strict")
    assert "NUM:" not in out and log == []


@pytest.mark.parametrize("text,expected,reasons", CASES)
def test_unsupported_spans_are_left_exactly_as_the_strict_view_has_them(text, expected, reasons):
    # If nothing was converted, primary and strict must be the same string.
    out, log = mc.normalise_with_log(text, "primary")
    if not any(e["type"] == "converted" for e in log):
        assert out == mc.normalise(text, "strict")


def test_bangla_table_covers_every_value_once_or_as_a_listed_variant():
    assert set(np_.BN_UNITS.values()) == set(range(0, 100))
    assert "বার" not in np_.BN_UNITS                      # also means "times"
    assert all(k == np_.nfc_nukta(k) for k in np_.BN_UNITS)


def test_bangla_table_agrees_with_an_independent_list():
    # num2words 0.5.14, lang="bn", values 0-99 (generated once, stored here).
    independent = (
        "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনের ষোল সতের আঠারো উনিশ "
        "বিশ একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ উনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ "
        "পঁইত্রিশ ছত্রিশ সাতত্রিশ আটত্রিশ উনচল্লিশ চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চৌচল্লিশ পঁয়তাল্লিশ "
        "ছেচল্লিশ সাতচল্লিশ আটচল্লিশ উনপঞ্চাশ পঞ্চাশ একান্ন বাহান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন "
        "আটান্ন উনষাট ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছিষট্টি সাতষট্টি আটষট্টি উনসত্তর সত্তর "
        "একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর উনআশি আশি একাশি বিরাশি তিরাশি "
        "চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি উননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই "
        "ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই").split()
    assert len(independent) == 100
    for value, word in enumerate(independent):
        assert np_.BN_UNITS[np_.nfc_nukta(word)] == value, (value, word)


@pytest.mark.parametrize("value", [0, 7, 19, 20, 45, 99, 100, 101, 250, 999, 1000, 1001, 2009, 12345,
                                   100000, 150000, 1234567, 10000000, 25000000, 999999999])
def test_round_trip_from_composed_bangla_words(value):
    """Build the standard Bangla wording of a number from the table and parse it back."""
    words = {v: k for k, v in reversed(list(np_.BN_UNITS.items()))}
    parts, rest = [], value
    for mult, name in ((10_000_000, "কোটি"), (100_000, "লাখ"), (1000, "হাজার")):
        if rest >= mult:
            parts += [words[rest // mult], name]
            rest %= mult
    if rest >= 100:
        parts.append(words[rest // 100] + "শো")
        rest %= 100
    if rest or not parts:
        parts.append(words[rest])
    out, log = mc.normalise_with_log(" ".join(parts), "primary")
    assert out == f"NUM:{value}", (parts, out, log)


def test_digit_script_and_grouping_give_the_same_value():
    forms = ["১২৩৪৫", "12345", "১২,৩৪৫", "12,345", "বারো হাজার তিনশো পঁয়তাল্লিশ",
             "twelve thousand three hundred forty five"]
    assert {mc.normalise(f) for f in forms} == {"NUM:12345"}


def test_nukta_forms_of_number_words_parse_the_same():
    composed, decomposed = "আড়াই", "আড়াই"            # আড়াই
    assert mc.normalise(composed) == mc.normalise(decomposed) == "NUM:2.5"
    assert mc.normalise("ছয়") == mc.normalise("ছয়") == "NUM:6"


def test_log_records_span_and_value():
    out, log = mc.normalise_with_log("মোট ১৯,৫০০ জন এবং ২০০৯ সালে ৫০% ছাড়")
    assert out == np_.nfc_nukta("মোট NUM:19500 জন এবং ২০০৯ সালে ৫০ ছাড়")
    assert log == [
        {"type": "converted", "span": "১৯,৫০০", "value": "19500", "suffix": ""},
        {"type": "unsupported", "reason": "year", "span": "২০০৯"},
        {"type": "unsupported", "reason": "percentage", "span": "৫০%"},
    ]


def test_punctuation_breaks_a_number_run():
    assert mc.normalise("দুই। তিন") == "NUM:2 NUM:3"
    assert mc.normalise("এক (দুই) তিন") == "NUM:1 NUM:2 NUM:3"
    assert mc.normalise("দুই হাজার তিন") == "NUM:2003"
