import os
import re
import streamlit as st

from config import OUTPUTS_SUMM, SUMMARIZER_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Domain configuration ───────────────────────────────────────────────────────
# Controls summarization behaviour per content domain.
# max_length/min_length are in tokens (roughly 1 token ≈ 0.75 words).
# chunk_size is in characters.

_DOMAIN_CONFIG = {
    "education": {
        "max_length": 150,
        "min_length": 50,
        "chunk_size": 3000,
        "intro": "This educational content covers:",
    },
    "podcast": {
        "max_length": 180,
        "min_length": 60,
        "chunk_size": 3500,   # larger chunks preserve conversational context
        "intro": "In this podcast episode:",
    },
    "news": {
        "max_length": 100,
        "min_length": 30,
        "chunk_size": 2000,   # dense content — smaller focused chunks
        "intro": "Key points from this news segment:",
    },
    "interview": {
        "max_length": 160,
        "min_length": 50,
        "chunk_size": 3000,
        "intro": "Highlights from this interview:",
    },
    "entertainment": {
        "max_length": 120,
        "min_length": 40,
        "chunk_size": 2500,
        "intro": "This content covers:",
    },
}

_DEFAULT_CONFIG = {
    "max_length": 130,
    "min_length": 30,
    "chunk_size": 3000,
    "intro": None,
}

# ── Category → domain mapping ──────────────────────────────────────────────────
# Maps your ML model's category labels to domain config keys.
# Add your model's actual category names here (case-insensitive).

_CATEGORY_TO_DOMAIN: dict[str, str | None] = {
    "education":     "education",
    "tutorial":      "education",
    "lecture":       "education",
    "course":        "education",
    "how-to":        "education",
    "podcast":       "podcast",
    "talk":          "podcast",
    "discussion":    "podcast",
    "commentary":    "podcast",
    "news":          "news",
    "report":        "news",
    "documentary":   "news",
    "breaking":      "news",
    "interview":     "interview",
    "q&a":           "interview",
    "panel":         "interview",
    "entertainment": "entertainment",
    "music":         "entertainment",
    "sports":        "entertainment",
    "comedy":        "entertainment",
    "gaming":        "entertainment",
    "vlog":          "entertainment",
    "technology":    None,  # intentionally uses _DEFAULT_CONFIG until a tech profile exists
}


def _resolve_domain(category: str) -> str | None:
    """Maps a predicted category label to a domain config key."""
    return _CATEGORY_TO_DOMAIN.get(category.strip().lower())


# ── Summary style on the multilingual_v1 path (Stage C plan v3, section 5) ─────
# Only a validated FORMAT prediction may choose the style; topics never do. Every format label of
# models/content_v1/taxonomy_v1.yaml is listed, including those that use the default (None).
# No format head exists yet, so today the new path always gets the default configuration.
FORMAT_TO_DOMAIN: dict[str, str | None] = {
    "news_report":       "news",
    "lecture_tutorial":  "education",
    "interview_panel":   "interview",
    "podcast_talk":      "podcast",
    "speech_sermon":     "podcast",
    "music_performance": "entertainment",
    "comedy_drama":      "entertainment",
    "vlog":              "entertainment",
    "review":            None,
    "other_format":      None,
}

REASON_FORMAT_UNKNOWN = "format unknown -> default"
REASON_FORMAT_BELOW = "format below threshold -> default"


def resolve_summary_domain(category_model: str, category: str = "", format_label: str | None = None,
                           format_above_threshold: bool = False) -> tuple[str | None, str]:
    """(domain, summary_domain_reason) for the summary style.

    legacy_nb: today's mapping, unchanged (the legacy category through _CATEGORY_TO_DOMAIN).
    multilingual_v1: a format above its threshold picks its domain; otherwise the default config.
    """
    if category_model == "legacy_nb":
        domain = _resolve_domain(category) if category else None
        return domain, f"legacy category '{category}' -> {domain or 'default'}"
    if format_label is None:
        return None, REASON_FORMAT_UNKNOWN
    if not format_above_threshold:
        return None, REASON_FORMAT_BELOW
    domain = FORMAT_TO_DOMAIN[format_label]
    return domain, f"format '{format_label}' -> {domain or 'default'}"


def _get_config(domain: str | None) -> dict:
    """Returns the domain config, falling back to default if domain unknown."""
    if domain and domain in _DOMAIN_CONFIG:
        return _DOMAIN_CONFIG[domain]
    return _DEFAULT_CONFIG


@st.cache_resource
def _load_summarizer():
    from transformers import pipeline
    return pipeline("summarization", model=SUMMARIZER_MODEL)


def _chunk_text(text: str, max_chars: int = 3000) -> list:
    # Split on ". " and on the Bangla danda "। ", keeping the separator that
    # ended each sentence. The last sentence always takes ". ".
    parts = re.split(r"(\. |। )", text.replace("\n", " "))
    sentences = zip(parts[::2], parts[1::2] + [". "])

    chunks, current = [], ""
    for s, separator in sentences:
        candidate = current + s + separator
        if len(candidate) > max_chars and current:
            chunks.append(current.strip())
            current = s + separator
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())

    # A long run without a separator is still one chunk here. Split it at the
    # last whitespace within max_chars, or hard-cut if the window has none.
    bounded = []
    for chunk in chunks:
        while len(chunk) > max_chars:
            cut = next(
                (i for i in range(max_chars, 0, -1) if chunk[i].isspace()),
                max_chars,
            )
            bounded.append(chunk[:cut].rstrip())
            chunk = chunk[cut:].lstrip()
        bounded.append(chunk)
    return bounded


def generate_summary(
    text,
    name="output",
    category: str = "",
    output_folder=str(OUTPUTS_SUMM)
) -> dict:
    """
    Generates a domain-aware summary of the given text.

    Args:
        text:          Transcript text to summarize.
        name:          Used for the output filename.
        category:      Predicted ML category label (e.g. "Education", "News").
                       Used to select the domain config. Optional.
        output_folder: Where to save the summary file.
    """

    os.makedirs(output_folder, exist_ok=True)

    domain = _resolve_domain(category) if category else None
    config = _get_config(domain)

    logger.info(
        "Summarizing — category='%s'  domain='%s'  chunk_size=%d",
        category or "—", domain or "default", config["chunk_size"]
    )

    try:
        model  = _load_summarizer()
        parts  = []
        chunks = _chunk_text(text, max_chars=config["chunk_size"])

        for chunk in chunks:
            if len(chunk) > 80:
                out = model(
                    chunk,
                    max_length=config["max_length"],
                    min_length=config["min_length"],
                    do_sample=False
                )
                parts.append(out[0]["summary_text"])

        if not parts:
            final_summary = "Summary could not be generated."
        else:
            body = " ".join(parts)
            # Prepend domain intro line if one is defined
            intro = config.get("intro")
            final_summary = f"{intro}\n\n{body}" if intro else body

        summary_path = os.path.join(output_folder, f"{name}_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(final_summary)

        logger.info(
            "Summary complete — %d chunks → %d chars",
            len(chunks), len(final_summary)
        )

        return {
            "success":      True,
            "summary":      final_summary,
            "summary_path": summary_path,
            "domain":       domain or "default",
        }

    except Exception as e:
        logger.exception("Summary generation failed for: %s", name)
        return {"success": False, "error": str(e)}