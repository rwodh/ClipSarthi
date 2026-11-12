"""
Language-support lookup. Must not import streamlit: the pipeline and the UI
both use it, and tests run it without a Streamlit session.
"""

from config import LANGUAGE_NAMES, LANGUAGE_SUPPORT


def _normalise(code) -> str:
    return code.strip().lower() if isinstance(code, str) else ""


def language_status(code) -> str:
    """Returns "supported", "experimental" or "unsupported" for a language code."""
    return LANGUAGE_SUPPORT.get(_normalise(code), "unsupported")


def language_notice(code, status: str):
    """Returns the user-facing notice for a language status, or None if supported."""
    if status == "supported":
        return None

    norm = _normalise(code)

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
