import streamlit as st
import spacy
from collections import Counter

from utils.logger import get_logger

logger = get_logger(__name__)


@st.cache_resource
def _load_spacy():
    return spacy.load("en_core_web_sm")


def extract_keywords(text: str, max_keywords: int = 12) -> dict:
    """
    Extracts the most relevant keywords from a transcript using spacy.
    Combines noun chunks and named entities, scored by frequency.
    Returns a list of keyword strings.
    """

    try:
        nlp = _load_spacy()

        # spacy has a 1M character limit — chunk if needed
        chunk_size = 900_000
        doc = nlp(text[:chunk_size])

        candidates = []

        # Named entities — people, places, orgs, products, events
        for ent in doc.ents:
            if ent.label_ in {"PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "WORK_OF_ART"}:
                candidates.append(ent.text.strip().lower())

        # Noun chunks — key phrases
        for chunk in doc.noun_chunks:
            # Skip very short or overly long chunks
            token_count = len(chunk.text.split())
            if 1 <= token_count <= 3:
                cleaned = chunk.root.lemma_.strip().lower()
                if len(cleaned) > 2:
                    candidates.append(cleaned)

        # Score by frequency, take top N
        counts   = Counter(candidates)
        keywords = [word for word, _ in counts.most_common(max_keywords)]

        logger.info("Keyword extraction complete — %d keywords found", len(keywords))

        return {
            "success":  True,
            "keywords": keywords,
        }

    except Exception as e:
        logger.exception("Keyword extraction failed")
        return {"success": False, "keywords": [], "error": str(e)}