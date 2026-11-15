"""Unit tests for the M2 normaliser and metrics. No models, no network."""
import copy
import unicodedata

import pytest

from research.m2 import m2_common as mc
from research.m2.m2_common import (
    graphemes, normalise, pooled_error_rates, script_share, utterance_errors,
)

# "ami banglay kotha boli" - 4 words, 8 combining marks
BN = "আমি বাংলায় কথা বলি"


def _marks(s):
    return [c for c in unicodedata.normalize("NFC", s) if unicodedata.category(c)[0] == "M"]


# ------------------------------------------------------------ vowel signs
@pytest.mark.parametrize("profile", mc.PROFILES)
def test_bangla_vowel_signs_survive(profile):
    out = normalise(BN, profile)
    assert out.split() == unicodedata.normalize("NFC", BN).split()
    assert len(out.split()) == 4
    assert _marks(out) == _marks(BN)


def test_whisper_basic_normaliser_failure_is_not_reproduced():
    # Whisper's BasicTextNormalizer turns these 4 words into 6 fragments.
    assert len(normalise(BN, "strict").split()) == 4
    for sign in ("া", "ি", "ে", "ো", "্", "ং", "ঁ", "়"):
        word = "ক" + sign + "ক"
        assert normalise(word, "strict") == unicodedata.normalize("NFC", word)


# -------------------------------------------------------- unicode forms
def test_precomposed_and_decomposed_forms_are_equal():
    assert normalise("য়") == normalise("য়")                 # yya
    assert normalise("কো") == normalise("কো")               # o-kar
    assert normalise("ড়") == normalise("ড়")                 # rra


def test_zero_width_characters_are_deleted():
    assert normalise("র‍্য") == normalise("র্য")
    assert normalise("ক‌খ") == "কখ"
    assert normalise("﻿কথা") == "কথা"


# ----------------------------------------------------------- base rules
def test_punctuation_and_danda_become_spaces():
    assert normalise("কথা। বলি, তুমি?") == "কথা বলি তুমি"
    assert normalise("কী-বোর্ড (এফকেপি)") == "কী বোর্ড এফকেপি"
    assert normalise("  কথা \n\t বলি  ") == "কথা বলি"


def test_latin_is_lowercased_and_apostrophes_deleted():
    assert normalise("Don't open the FILE") == "dont open the file"
    assert normalise("আমি Machine Learning পড়ি") == "আমি machine learning পড়ি"


def test_idempotent_and_handles_none():
    for p in mc.PROFILES:
        once = normalise("কথা। 1,000 টাকা [FIL] Don't", p)
        assert normalise(once, p) == once
    assert normalise(None) == ""
    assert normalise("") == ""


def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        normalise("x", "loose")


# ------------------------------------------------------------- FIL removal
@pytest.mark.parametrize("profile", mc.PROFILES)
def test_fil_is_removed_only_as_an_exact_token(profile):
    assert normalise("আমি [FIL] যাব", profile) == "আমি যাব"
    assert normalise("আমি [fil] যাব <FIL>", profile) == "আমি যাব"
    # not exact tokens: nothing is removed
    assert normalise("open the FILE", profile) == "open the file"
    assert normalise("ফিল করি", profile) == "ফিল করি"
    assert normalise("x[FIL]y", profile) == "x fil y"


def test_fil_only_utterance_becomes_empty():
    assert normalise("[FIL]") == ""
    assert normalise("[FIL] [FIL]", "strict") == ""


# --------------------------------------------------- primary versus strict
def test_number_canonicalisation_is_primary_only():
    assert normalise("২০০৯ সালে", "primary") == normalise("2009 সালে", "primary") == "2009 সালে"
    assert normalise("২০০৯ সালে", "strict") != normalise("2009 সালে", "strict")
    assert normalise("1,000 টাকা", "primary") == "1000 টাকা"
    assert normalise("1,000 টাকা", "strict") == "1 000 টাকা"
    assert normalise("২.৫ কেজি", "primary") == "2.5 কেজি"
    assert normalise("2.5 কেজি", "strict") == "2 5 কেজি"
    # a full stop after a number is still punctuation
    assert normalise("সাল 2009. পরে", "primary") == "সাল 2009 পরে"
    # commas that are not thousands separators stay separators
    assert normalise("1,2,3", "primary") == "1 2 3"


def test_aliases_are_primary_only_and_whole_token():
    spec = copy.deepcopy(mc.SPEC)
    spec["aliases"] = {"কম্পিউটার": "computer"}
    assert normalise("আমার কম্পিউটার", "primary", spec) == "আমার computer"
    assert normalise("আমার কম্পিউটার", "strict", spec) == "আমার কম্পিউটার"
    assert normalise("কম্পিউটারে", "primary", spec) == "কম্পিউটারে"


def test_primary_wer_is_never_above_strict_for_digit_script_differences():
    ref, hyp = ["২০০৯ সালে ১,০০০ টাকা"], ["2009 সালে 1000 টাকা"]
    assert pooled_error_rates(ref, hyp, "primary")["wer"] == 0.0
    assert pooled_error_rates(ref, hyp, "strict")["wer"] > 0.0


# ---------------------------------------------------------------- metrics
def test_one_substitution_in_four_words():
    r = pooled_error_rates(["আমি বাংলায় কথা বলি"], ["আমি বাংলায় গান বলি"])
    assert r["wer"] == 0.25
    assert (r["word_sub"], r["word_del"], r["word_ins"]) == (1, 0, 0)


def test_pooled_is_total_errors_over_total_words():
    refs = ["এক দুই তিন চার", "পাঁচ"]
    hyps = ["এক দুই তিন চার", "ছয়"]
    r = pooled_error_rates(refs, hyps)
    assert r["word_errors"] == 1 and r["word_total"] == 5
    assert r["wer"] == pytest.approx(0.2)          # mean of per-utterance WER would be 0.5


def test_empty_hypothesis_and_empty_reference():
    r = pooled_error_rates(["এক দুই তিন"], [""])
    assert r["wer"] == 1.0 and r["cer"] == 1.0 and r["word_del"] == 3
    r = pooled_error_rates([""], ["এক দুই"])
    assert r["word_ins"] == 2 and r["word_total"] == 0 and r["wer"] == 0.0


def test_deletion_and_insertion_counts():
    e = utterance_errors("এক দুই তিন", "এক তিন")
    assert (e["word_sub"], e["word_del"], e["word_ins"]) == (0, 1, 0)
    e = utterance_errors("এক তিন", "এক দুই তিন")
    assert (e["word_sub"], e["word_del"], e["word_ins"]) == (0, 0, 1)


def test_cer_counts_grapheme_clusters_not_code_points():
    assert graphemes("কি") == ["কি"] and len("কি") == 2
    assert len(graphemes("ক্ষ")) == 1 and len("ক্ষ") == 3
    e = utterance_errors("কি", "কী")
    assert (e["char_sub"], e["char_total"]) == (1, 1)
    e = utterance_errors("কথা বলি", "কথা বল")
    assert e["char_total"] == 5                     # ka, tha+aa, space, ba, la+i
    assert e["char_sub"] == 1


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        pooled_error_rates(["a"], [])


def test_result_records_profile_version_and_spec_hash():
    r = pooled_error_rates(["এক"], ["এক"], "strict")
    assert r["profile"] == "strict"
    assert r["normaliser_version"] == mc.NORMALISER_VERSION
    assert r["spec_sha256"] == mc.SPEC_SHA256


# ------------------------------------------------------------ script share
def test_script_share():
    s = script_share(BN)
    assert s["bengali"] == 1.0 and s["latin"] == 0.0
    s = script_share("ami banglay kotha boli")
    assert s["latin"] == 1.0 and s["bengali"] == 0.0
    s = script_share("আমি AI পড়ি ২০২৬!")
    assert 0 < s["latin"] < s["bengali"] < 1
    s = script_share("हिन्दी")
    assert s["other"] == 1.0
    assert script_share("123 ?!")["n_letters"] == 0
    assert script_share(None)["n_letters"] == 0


# ------------------------------------------------------------ version pin
def test_spec_is_pinned():
    # Changing any rule table changes this hash. Update it only together with
    # NORMALISER_VERSION and NORMALISER.md.
    assert mc.NORMALISER_VERSION == "0.1.0-draft"
    assert mc.SPEC_SHA256 == mc.spec_sha256(mc.SPEC)
    assert mc.SPEC_SHA256 == PINNED_SPEC_SHA256


PINNED_SPEC_SHA256 = "9090530f9491746ee95a0406e4359fd465ae4993042bc53cba4ab0b31a7cca52"
