"""Language-support lookup and notice texts (core.language)."""

import pytest

from core.language import bangla_technical_notice, language_notice, language_status

EXPERIMENTAL_BN = "Bangla support is experimental, so the transcript may contain mistakes."
# The long text moved under "Technical details" (core.language.bangla_technical_notice).
TECHNICAL_BN = (
    "Experimental language (Bangla): the transcript comes from the XLS-R 300m Bengali speech "
    "model, which had a measured word error rate of 44.1% on read speech "
    "(95% interval 43.0 to 45.1; 27.6% on short studio-read sentences, 54.3% on longer read "
    "FLEURS sentences), so expect many wrong words, especially with spontaneous, noisy or "
    "mixed-language audio. Subtitle timing comes from silence detection and word positions. "
    "Sentiment and topic are experimental: the models were trained on single read sentences "
    "only. Category, keywords and summary are not available for Bangla yet."
)
# Any other language marked experimental keeps the generic text.
EXPERIMENTAL_GENERIC = (
    "Experimental language ({name}): the transcript and subtitles are "
    "provided, but accuracy has not been validated. Category, sentiment, "
    "keywords and summary are not available for this language yet. "
    "Mixed-language audio is not validated."
)
UNSUPPORTED_TEMPLATE = (
    "Unsupported language ({name}): the transcript and subtitles are provided "
    "as produced by the speech model and may be unreliable. Category, sentiment, "
    "keywords and summary are not available for this language. "
    "Mixed-language audio is not validated."
)


@pytest.mark.parametrize("code", ["en", "EN", " en ", "En\n"])
def test_english_is_supported(code):
    assert language_status(code) == "supported"


@pytest.mark.parametrize("code", ["bn", "BN", " bn "])
def test_bangla_is_experimental(code):
    assert language_status(code) == "experimental"


@pytest.mark.parametrize("code", ["fr", "hi", "unknown", "", "  ", None])
def test_everything_else_is_unsupported(code):
    assert language_status(code) == "unsupported"


def test_notice_is_none_for_supported():
    assert language_notice("en", "supported") is None


def test_experimental_notice_text():
    assert language_notice("bn", "experimental") == EXPERIMENTAL_BN


def test_the_bangla_notice_is_one_plain_sentence():
    notice = language_notice("bn", "experimental")
    assert notice.count(".") == 1 and notice.endswith(".") and len(notice) < 100
    assert not any(ch.isdigit() for ch in notice)             # no numbers: they are in the technical details


def test_the_technical_text_cites_the_measured_word_error_rate():
    text = bangla_technical_notice()
    assert text == TECHNICAL_BN
    assert "44.1%" in text and "27.6%" in text and "54.3%" in text
    assert "Sentiment and topic are experimental" in text and "keywords and summary are not available" in text


def test_another_experimental_language_keeps_the_generic_notice():
    assert language_notice("hi", "experimental") == EXPERIMENTAL_GENERIC.format(name="HI")


def test_unsupported_notice_uses_upper_cased_code():
    assert language_notice("fr", "unsupported") == UNSUPPORTED_TEMPLATE.format(name="FR")


@pytest.mark.parametrize("code", ["", None])
def test_unsupported_notice_for_empty_code_says_unknown(code):
    assert language_notice(code, "unsupported") == UNSUPPORTED_TEMPLATE.format(name="unknown")


def test_unsupported_notice_for_the_unknown_marker():
    assert language_notice("unknown", "unsupported") == UNSUPPORTED_TEMPLATE.format(name="UNKNOWN")


def test_notice_follows_the_status_it_is_given():
    assert language_notice("bn", "unsupported") == UNSUPPORTED_TEMPLATE.format(name="Bangla")
