"""
_chunk_text must keep English behaviour exactly, recognise the Bangla danda,
never return a chunk over max_chars, and lose no text. No model is loaded.
"""

import re

import pytest

from summarization.summarizer import _chunk_text


def _legacy_chunk_text(text: str, max_chars: int = 3000) -> list:
    """The function as it was before Handoff #1, kept as the reference."""
    sentences = text.replace("\n", " ").split(". ")
    chunks, current = [], ""
    for s in sentences:
        candidate = current + s + ". "
        if len(candidate) > max_chars and current:
            chunks.append(current.strip())
            current = s + ". "
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks


BANGLA_SENTENCE = "এটি একটি পরীক্ষার বাক্য যা দুই শত অক্ষরের কাছাকাছি লম্বা করা হয়েছে " * 3
BANGLA_TEXT     = "। ".join(BANGLA_SENTENCE.strip() for _ in range(20))

ENGLISH_MANY = " ".join(f"Sentence number {i} is here." for i in range(20))

# The first sentence plus its "." is exactly max_chars=50 long.
EXACT_FIT = "x" * 49 + ". " + "y" * 20


@pytest.mark.parametrize("text,max_chars", [
    ("", 3000),
    ("one sentence without a period", 3000),
    ("Text that ends in a period.", 3000),
    ("First line\nsecond line. Third line\nfourth.", 3000),
    (ENGLISH_MANY, 50),
    (EXACT_FIT, 50),
], ids=["empty", "no-period", "ends-in-period", "newlines", "many-sentences", "exact-fit"])
def test_english_matches_legacy_exactly(text, max_chars):
    assert _chunk_text(text, max_chars=max_chars) == _legacy_chunk_text(text, max_chars=max_chars)


@pytest.mark.parametrize("text,max_chars", [
    (ENGLISH_MANY, 50),
    ("x" * 10000, 3000),
    (" ".join(["word"] * 2000), 3000),
    (BANGLA_TEXT, 1000),
    ("Mixed English. " + BANGLA_TEXT + " and more English. Done", 700),
    ("ক" * 5000, 1000),
], ids=["english", "no-whitespace", "no-separator", "bangla", "mixed", "bangla-no-whitespace"])
def test_every_character_survives_in_order(text, max_chars):
    chunks = _chunk_text(text, max_chars=max_chars)
    joined = re.sub(r"\s+", "", "".join(chunks))
    assert joined == re.sub(r"\s+", "", text) + "."


def test_bangla_separators_survive():
    chunks = _chunk_text(BANGLA_TEXT, max_chars=1000)
    assert "".join(chunks).count("।") == BANGLA_TEXT.count("।")


@pytest.mark.parametrize("text,max_chars", [
    (ENGLISH_MANY, 50),
    ("x" * 10000, 3000),
    (" ".join(["word"] * 2000), 3000),
    (BANGLA_TEXT, 1000),
    ("no separators here " * 500, 100),
], ids=["english", "no-whitespace", "no-separator", "bangla", "trailing-space"])
def test_chunks_are_bounded_and_trimmed(text, max_chars):
    chunks = _chunk_text(text, max_chars=max_chars)
    assert chunks
    for chunk in chunks:
        assert chunk
        assert len(chunk) <= max_chars
        assert chunk == chunk.strip()


def test_hard_cut_when_there_is_no_whitespace():
    chunks = _chunk_text("x" * 10000, max_chars=3000)
    assert [len(c) for c in chunks] == [3000, 3000, 3000, 1001]


def test_long_sentence_splits_only_between_words():
    text   = " ".join(["word"] * 2000)
    assert len(text) == 9999

    chunks = _chunk_text(text, max_chars=3000)
    tokens = " ".join(chunks).split()

    assert tokens[:-1] == ["word"] * 1999
    assert tokens[-1] == "word."


def test_bangla_text_packs_on_the_danda():
    chunks = _chunk_text(BANGLA_TEXT, max_chars=1000)

    assert len(chunks) > 1
    for chunk in chunks[:-1]:
        assert chunk.endswith("।")
    assert chunks[-1].endswith(".")
