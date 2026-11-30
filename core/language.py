"""
Language-support lookup. Must not import streamlit: the pipeline and the UI
both use it, and tests run it without a Streamlit session.
"""

from config import BANGLA_WER, LANGUAGE_NAMES, LANGUAGE_SUPPORT, ROUTING_MIN_RUN_S, ROUTING_P_HIGH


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


def language_breakdown(shares: dict) -> str:
    """"Bangla 62 %, English 38 % of the speech" from a result's language_shares ({code: share of the speech time})."""
    names = {**LANGUAGE_NAMES, "other": "other or no speech"}
    parts = [f"{names.get(code) or code.upper()} {round(share * 100)} %"
             for code, share in sorted(shares.items(), key=lambda kv: -kv[1])]
    return ", ".join(parts) + " of the audio" if "other" in shares else ", ".join(parts) + " of the speech"


def mixed_technical_notice(routing: dict | None = None) -> str:
    """The long technical text about Mixed routing; shown under "Technical details", not as the notice."""
    routing = routing or {}
    p_high = routing.get("p_high", ROUTING_P_HIGH)
    min_run = routing.get("min_run_s", ROUTING_MIN_RUN_S)
    return (
        "How Mixed works (experimental): the audio is cut at pauses, and Whisper's language detector gives each stretch a "
        f"language, Bangla when at least {round(p_high * 100)} % of its Bangla-or-English probability is Bangla and English when at "
        f"most {round((1 - p_high) * 100)} %; an undecided stretch takes the language of its longer neighbour, and a run shorter than "
        f"{min_run:g} s joins its neighbour. English stretches are transcribed by Whisper (base), Bangla stretches by the XLS-R 300m "
        "Bengali model, one model at a time. Words that switch language inside a sentence are not handled: they stay with "
        "whichever model got that stretch. The settings were checked on synthetic clips of read speech that switch at pauses, not "
        "on real code-mixed video."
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
