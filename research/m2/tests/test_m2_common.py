"""Unit tests for the M2 normaliser (v1.0.2) and metrics. No models, no network."""
import unicodedata

import pytest

from research.m2 import m2_common as mc
from research.m2.m2_common import (
    graphemes, normalise, normalise_with_log, pooled_error_rates, script_share, utterance_errors,
)

# "ami banglay kotha boli" - 4 words
BN = "আমি বাংলায় কথা বলি"


def _marks(s):
    return [c for c in s if unicodedata.category(c)[0] == "M"]


# ---------------------------------------------------------- a: NFC, vowel signs
@pytest.mark.parametrize("view", mc.VIEWS)
def test_bangla_vowel_signs_survive(view):
    out = normalise(BN, view)
    assert len(out.split()) == 4
    # every combining mark of the input is still there (the nukta of য় is
    # folded into the precomposed letter by step b, so compare without it)
    assert [m for m in _marks(out)] == [m for m in _marks(unicodedata.normalize("NFC", BN)) if m != "়"]


def test_whisper_basic_normaliser_failure_is_not_reproduced():
    # Whisper's BasicTextNormalizer turns these 4 words into 6 fragments.
    assert len(normalise(BN, "strict").split()) == 4
    for sign in ("া", "ি", "ে", "ো", "্", "ং", "ঁ"):
        word = "ক" + sign + "ক"
        assert normalise(word, "strict") == unicodedata.normalize("NFC", word)


def test_two_part_vowel_signs_compare_equal():
    assert normalise("কো") == normalise("কো")               # o-kar
    assert normalise("কৌ") == normalise("কৌ")               # ou-kar


# ------------------------------------------------------- b: nukta composition
@pytest.mark.parametrize("composed,decomposed", [
    ("ড়", "ড়"),      # ড়
    ("ঢ়", "ঢ়"),      # ঢ়
    ("য়", "য়"),      # য়
])
def test_nukta_letters_end_up_as_one_precomposed_code_point(composed, decomposed):
    for view in mc.VIEWS:
        assert normalise("ক" + composed + "ক", view) == "ক" + composed + "ক"
        assert normalise("ক" + decomposed + "ক", view) == "ক" + composed + "ক"


def test_nukta_form_does_not_change_scores():
    ref = "বাংলায় বড় বাড়ি"
    hyp = "বাংলায় বড় বাড়ি"
    r = pooled_error_rates([ref], [hyp], "strict")
    assert r["wer"] == 0.0 and r["cer"] == 0.0 and r["cer_grapheme"] == 0.0


# -------------------------------------------------------------- c: ZWJ / ZWNJ
def test_zwj_and_zwnj_are_removed():
    assert normalise("র‍্য") == normalise("র্য")
    assert normalise("ক‌খ") == "কখ"


# -------------------------------------------------------------- d: punctuation
def test_punctuation_danda_quotes_and_hyphens_become_spaces():
    assert normalise("কথা। বলি, তুমি?") == "কথা বলি তুমি"
    assert normalise("কী-বোর্ড (এফকেপি)") == "কী বোর্ড এফকেপি"
    assert normalise("\"কথা\" “বলি” 'তুমি'") == "কথা বলি তুমি"
    assert normalise("কথা—বলি–তুমি") == "কথা বলি তুমি"
    assert normalise("কথা।বলি") == "কথা বলি"          # no space in the source


# ------------------------------------------------------- f, g: Latin, whitespace
def test_latin_is_lowercased_and_whitespace_collapsed():
    assert normalise("আমি Machine Learning পড়ি") == normalise("আমি machine learning পড়ি")
    assert normalise("Open The FILE", "strict") == "open the file"
    assert normalise("  কথা \n\t বলি  ") == "কথা বলি"


def test_idempotent_and_handles_none():
    for v in mc.VIEWS:
        once = normalise("কথা। ১,০০০ টাকা ২০০৯ সালে Don't \"বলি\"", v)
        assert normalise(once, v) == once
    assert normalise(None) == "" and normalise("") == ""


def test_unknown_view_raises():
    with pytest.raises(ValueError):
        normalise("x", "loose")


# ------------------------------------------------------ e: primary versus strict
def test_views_differ_only_by_number_canonicalisation():
    text = "মোট ১,০০০ টাকা এবং পাঁচ জন"
    assert normalise(text, "primary") == "মোট NUM:1000 টাকা এবং NUM:5 জন"
    assert normalise(text, "strict") == "মোট ১ ০০০ টাকা এবং পাঁচ জন"
    plain = "আমি বাংলায় কথা বলি।"
    assert normalise(plain, "primary") == normalise(plain, "strict")


def test_primary_unifies_digit_script_and_number_words_strict_does_not():
    ref, hyp = ["মোট ১৪টি বই"], ["মোট চৌদ্দটি বই"]
    assert pooled_error_rates(ref, hyp, "primary")["wer"] == 0.0
    assert pooled_error_rates(ref, hyp, "strict")["wer"] > 0.0
    ref, hyp = ["মোট ১৪ টি বই"], ["মোট চৌদ্দ টি বই"]
    assert pooled_error_rates(ref, hyp, "primary")["wer"] == 0.0
    ref, hyp = ["১২,০০০ টাকা"], ["12000 টাকা"]
    assert pooled_error_rates(ref, hyp, "primary")["wer"] == 0.0
    assert pooled_error_rates(ref, hyp, "strict")["wer"] > 0.0


def test_fused_suffix_stays_in_one_token_so_token_counts_do_not_change():
    # v1.0.1: NUM:<value>|<suffix>. A fused suffix is one word in both views.
    for text in ("১৪টি বই", "চৌদ্দটি বই", "দুজন এলেন", "নয়টায় আসবেন"):
        assert len(normalise(text, "primary").split()) == len(normalise(text, "strict").split())
    assert normalise("চৌদ্দটি বই") == "NUM:14|টি বই"
    # A number of several words is still one token, by design of step e.
    assert normalise("সাড়ে পাঁচটায় আসবেন") == mc.numparse.nfc_nukta("NUM:5.5|টায় আসবেন")
    # Written with a space, the suffix is a separate word, as in the strict view;
    # fused versus spaced is therefore a word-boundary difference in both views.
    assert normalise("১৪ টি বই") == "NUM:14 টি বই"
    assert pooled_error_rates(["১৪ টি বই"], ["১৪টি বই"], "primary")["word_errors"] == 2
    assert pooled_error_rates(["১৪ টি বই"], ["১৪টি বই"], "strict")["word_errors"] == 2


def test_apostrophes_are_deleted_and_other_punctuation_becomes_space():
    assert normalise("Don't stop", "strict") == "dont stop"
    assert normalise("হ'ল") == normalise("হ’ল") == normalise("হʼল") == "হল"
    assert normalise("'মুক্ত বায়ু'") == normalise("মুক্ত বায়ু")
    assert normalise("কী-বোর্ড") == "কী বোর্ড"                 # a hyphen still splits
    assert normalise("‘কথা’") == "কথা"                       # U+2018 is a quote mark
    # in a word, the apostrophe goes before the number parser runs
    assert normalise("দু'টি গোল") == normalise("দুটি গোল") == "NUM:2|টি গোল"
    # both views give the same text apart from step e
    for text in ("দু'জন হাসপাতালে", "5'ই আগস্ট", "5'10\"", "ড্রাইভারস' চ্যাম্পিয়নশিপ"):
        assert normalise(text, "strict") == normalise(text.replace("'", ""), "strict")


def test_lakkho_is_lakh_only_after_a_number_and_matches_lakh():
    # v1.0.2 (amendment 2): লক্ষ follows the same rule as লাখ.
    for a, b in (("কুড়ি লক্ষ", "কুড়ি লাখ"), ("৫ লক্ষ", "৫ লাখ"), ("সাড়ে তিন লক্ষ", "সাড়ে তিন লাখ"),
                 ("এক লক্ষ বিশ হাজার", "এক লাখ বিশ হাজার")):
        assert normalise(a) == normalise(b) and normalise(a).startswith("NUM:")
        assert pooled_error_rates([a], [b], "primary")["wer"] == 0.0
        assert pooled_error_rates([a], [b], "strict")["wer"] > 0.0
    assert normalise("কুড়ি লক্ষ বছর আগে") == "NUM:2000000 বছর আগে"
    # the verb "to notice" is unchanged in both views; it is logged like a bare লাখ
    for text in ("লক্ষ করা", "এটি লক্ষ করুন"):
        assert normalise(text, "primary") == normalise(text, "strict")
    _, log = normalise_with_log("এটি লক্ষ করুন")
    assert [e["reason"] for e in log] == ["bare_multiplier"]
    assert [e["reason"] for e in normalise_with_log("এটি লাখ করুন")[1]] == ["bare_multiplier"]
    assert normalise("লক্ষ্য স্থির") == "লক্ষ্য স্থির"        # লক্ষ্য (aim) is a different word


def test_bare_four_digit_numbers_in_the_year_band_are_not_unified():
    # Known cost of "never guess": 1000-2999 without a comma could be a year,
    # so it is left as written even when the other side has "1,000".
    r = pooled_error_rates(["১,০০০ টাকা"], ["1000 টাকা"], "primary")
    assert r["wer"] == 0.5
    assert r["hyp_numbers"]["unsupported_by_reason"] == {"year_like": 1}


def test_unsupported_numbers_are_not_unified_in_either_view():
    ref, hyp = ["২০০৯ সালে"], ["2009 সালে"]              # a year: never guessed
    assert pooled_error_rates(ref, hyp, "primary")["wer"] == 0.5
    assert pooled_error_rates(ref, hyp, "strict")["wer"] == 0.5


def test_number_log_is_counted_per_side():
    r = pooled_error_rates(["১৪ টি বই ২০০৯ সালে", "৫০% ছাড়"], ["চৌদ্দটি বই", "পঞ্চাশ শতাংশ ছাড়"])
    assert r["ref_numbers"] == {"converted": 1, "unsupported": 2,
                                "unsupported_by_reason": {"year": 1, "percentage": 1}}
    assert r["hyp_numbers"] == {"converted": 1, "unsupported": 1,
                                "unsupported_by_reason": {"percentage": 1}}
    s = pooled_error_rates(["১৪ টি"], ["চৌদ্দটি"], "strict")
    assert s["ref_numbers"]["converted"] == 0 and s["hyp_numbers"]["unsupported"] == 0


def test_log_is_empty_in_strict_view():
    assert normalise_with_log("১৪ টি", "strict") == ("১৪ টি", [])


# ---------------------------------------------------------------- metrics
def test_one_substitution_in_four_words():
    r = pooled_error_rates(["আমি বাংলায় কথা বলি"], ["আমি বাংলায় গান বলি"])
    assert r["wer"] == 0.25
    assert (r["word_sub"], r["word_del"], r["word_ins"]) == (1, 0, 0)


def test_pooled_is_total_errors_over_total_words():
    refs = ["আমি ভাত খাই না", "যাও"]
    hyps = ["আমি ভাত খাই না", "খাও"]
    r = pooled_error_rates(refs, hyps)
    assert r["word_errors"] == 1 and r["word_total"] == 5
    assert r["wer"] == pytest.approx(0.2)          # mean of per-utterance WER would be 0.5


def test_empty_hypothesis_and_empty_reference():
    r = pooled_error_rates(["আমি ভাত খাই"], [""])
    assert r["wer"] == 1.0 and r["cer"] == 1.0 and r["cer_grapheme"] == 1.0 and r["word_del"] == 3
    r = pooled_error_rates([""], ["আমি ভাত"])
    assert r["word_ins"] == 2 and r["word_total"] == 0 and r["wer"] == 0.0
    assert r["char_ins"] == len("আমি ভাত")


def test_deletion_and_insertion_counts():
    e = utterance_errors("আমি ভাত খাই", "আমি খাই")
    assert (e["word_sub"], e["word_del"], e["word_ins"]) == (0, 1, 0)
    e = utterance_errors("আমি খাই", "আমি ভাত খাই")
    assert (e["word_sub"], e["word_del"], e["word_ins"]) == (0, 0, 1)


def test_primary_cer_is_code_points_and_secondary_is_grapheme_clusters():
    assert graphemes("কি") == ["কি"] and len("কি") == 2
    assert len(graphemes("ক্ষ")) == 1 and len("ক্ষ") == 3
    e = utterance_errors("কি", "কী")
    assert (e["char_sub"], e["char_total"]) == (1, 2)            # code points
    assert (e["grapheme_sub"], e["grapheme_total"]) == (1, 1)    # clusters
    r = pooled_error_rates(["কি"], ["কী"])
    assert r["cer"] == 0.5 and r["cer_grapheme"] == 1.0


def test_cer_counts_the_space_between_words():
    e = utterance_errors("কথা বলি", "কথা বল")
    assert e["char_total"] == len("কথা বলি") == 7
    assert e["grapheme_total"] == 5                              # ka, tha+aa, space, ba, la+i
    assert e["char_del"] + e["char_sub"] == 1


def test_code_point_cer_matches_jiwer_directly():
    import jiwer

    ref, hyp = "আমি বাংলায় কথা বলি", "আমি বাংলা কথা বলছি"
    r, h = normalise(ref, "strict"), normalise(hyp, "strict")
    assert pooled_error_rates([ref], [hyp], "strict")["cer"] == pytest.approx(jiwer.cer(r, h))
    assert pooled_error_rates([ref], [hyp], "strict")["wer"] == pytest.approx(jiwer.wer(r, h))


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        pooled_error_rates(["a"], [])


def test_result_records_view_and_versions():
    r = pooled_error_rates(["কথা"], ["কথা"], "strict")
    assert (r["view"], r["normaliser_version"], r["parser_version"]) == ("strict", "1.0.2", "1.0.2")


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


# ------------------------------------------------------------ freeze record
def test_frozen_files_match_the_freeze_record():
    # Fails as soon as the normaliser, the parser or the numeral test list is
    # edited. A change needs a documented amendment:
    #   python -m research.m2.freeze_record --write --note "..."
    from research.m2 import freeze_record

    assert freeze_record.verify() == []
