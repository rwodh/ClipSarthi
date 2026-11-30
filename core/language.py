"""
Language-support lookup. Must not import streamlit: the pipeline and the UI
both use it, and tests run it without a Streamlit session.
"""

from config import BANGLA_WER, LANGUAGE_NAMES, LANGUAGE_SUPPORT


def _normalise(code) -> str:
    return code.strip().lower() if isinstance(code, str) else ""


def language_status(code) -> str:
    """Returns "supported", "experimental" or "unsupported" for a language code."""
    return LANGUAGE_SUPPORT.get(_normalise(code), "unsupported")


BANGLA_NOTICE = "Bangla support is experimental, so the transcript may contain mistakes."


def bangla_technical_notice() -> str:
    """The long technical text about the Bangla speech model; shown under "Technical details", not as the notice."""
    pooled, banglamuse, sib = BANGLA_WER["pooled"], BANGLA_WER["banglamuse"], BANGLA_WER["sib_fleurs"]
    return (
        "Experimental language (Bangla): the transcript comes from the XLS-R 300m Bengali speech "
        f"model, which had a measured word error rate of {pooled[0]}% on read speech "
        f"(95% interval {pooled[1]} to {pooled[2]}; {banglamuse[0]}% on short studio-read "
        f"sentences, {sib[0]}% on longer read FLEURS sentences), so expect many wrong words, "
        "especially with spontaneous, noisy or mixed-language audio. Subtitle timing comes from "
        "silence detection and word positions. Sentiment and topic are experimental: the models "
        "were trained on single read sentences only. Category, keywords and summary are not "
        "available for Bangla yet."
    )


MIXED_NOTICE = (
    "Mixed Bangla and English (experimental): each stretch of speech was transcribed by the Bangla or the English speech "
    "model, so the transcript may contain mistakes, especially where the language changes inside a sentence. Category, "
    "sentiment, keywords and summary are not available for mixed audio yet."
)


def language_notice(code, status: str):
    """Returns the user-facing notice for a language status, or None if supported."""
    if status == "supported":
        return None

    norm = _normalise(code)

    if status == "experimental" and norm == "bn":
        return BANGLA_NOTICE

    if status == "experimental" and norm == "mixed":
        return MIXED_NOTICE

    if status == "experimental":
        name = LANGUAGE_NAMES.get(norm) or (norm.upper() or "unknown")
        return (
            f"Experimental language ({name}): the transcript and subtitles are "
            "provided, but accuracy has not been validated. Category, sentiment, "
            "keywords and summary are not available for this language yet. "
            "Mixed-language audio is not validated."
        )

    name = LANGUAGE_NAMES.get(norm) or (norm.upper() or "unknown")
    return (
        f"Unsupported language ({name}): the transcript and subtitles are provided "
        "as produced by the speech model and may be unreliable. Category, "
        "sentiment, keywords and summary are not available for this language. "
        "Mixed-language audio is not validated."
    )
