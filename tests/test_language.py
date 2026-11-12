"""Language-support lookup and notice texts (core.language)."""

import pytest

from core.language import language_notice, language_status

EXPERIMENTAL_BN = (
    "Experimental language (Bangla): the transcript and subtitles are provided, "
    "but accuracy has not been validated. Category, sentiment, keywords and "
    "summary are not available for this language yet. "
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


def test_unsupported_notice_uses_upper_cased_code():
    assert language_notice("fr", "unsupported") == UNSUPPORTED_TEMPLATE.format(name="FR")


@pytest.mark.parametrize("code", ["", None])
def test_unsupported_notice_for_empty_code_says_unknown(code):
    assert language_notice(code, "unsupported") == UNSUPPORTED_TEMPLATE.format(name="unknown")


def test_unsupported_notice_for_the_unknown_marker():
    assert language_notice("unknown", "unsupported") == UNSUPPORTED_TEMPLATE.format(name="UNKNOWN")


def test_notice_follows_the_status_it_is_given():
    assert language_notice("bn", "unsupported") == UNSUPPORTED_TEMPLATE.format(name="Bangla")
