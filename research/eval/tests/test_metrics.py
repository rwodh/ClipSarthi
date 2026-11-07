import pytest

from research.eval.metrics import normalise, pooled_wer_cer, rtf


def test_normalise_titles_and_case():
    # Whisper's normaliser expands/strips titles and lower-cases.
    assert normalise("Mr. Smith") == "mister smith"


def test_normalise_numbers():
    assert normalise("I have twenty five apples") == "i have 25 apples"


def test_one_substitution_in_four_words():
    r = pooled_wer_cer(["the cat sat down"], ["the dog sat down"])
    assert r["word_errors"] == 1 and r["word_total"] == 4
    assert r["wer"] == pytest.approx(0.25)


def test_pooled_is_total_over_total_not_mean_of_means():
    # Avoid number words: the Whisper normaliser merges them ("one two" -> "12").
    refs = ["red blue", "alpha beta gamma delta eps zeta eta theta"]
    hyps = ["red green", "alpha beta gamma delta eps zeta eta theta"]
    r = pooled_wer_cer(refs, hyps)
    # per-utterance WER: 0.5 and 0.0 -> mean 0.25; pooled is 1/10
    assert r["word_errors"] == 1 and r["word_total"] == 10
    assert r["wer"] == pytest.approx(0.1)


def test_empty_hypothesis_gives_wer_one():
    r = pooled_wer_cer(["hello there world"], [""])
    assert r["wer"] == 1.0
    assert r["cer"] == 1.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        pooled_wer_cer(["a"], [])


def test_rtf_arithmetic():
    assert rtf(5.0, 10.0) == 0.5
    with pytest.raises(ValueError):
        rtf(1.0, 0.0)
