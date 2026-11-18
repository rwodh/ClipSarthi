"""
SRT building for the Bangla pathway: cues from CTC word offsets (subtitle.subtitle_generator),
written by the unchanged generate_srt() and read back by pysrt and by a strict parser.
"""

import re

import pysrt
import pytest

from subtitle.subtitle_generator import MIN_CUE_SECONDS, cues_from_word_offsets, format_timestamp, generate_srt


def words(texts, start, step=0.5, length=0.4):
    return [{"text": t, "start": start + i * step, "end": start + i * step + length} for i, t in enumerate(texts)]


def segment(start, end, texts):
    return {"start": start, "end": end, "words": words(texts, start + 0.1)}


def test_a_segment_of_ten_words_becomes_two_cues_of_eight_and_two():
    seg = segment(0.0, 6.0, [f"শব্দ{i}" for i in range(10)])

    cues = cues_from_word_offsets([seg], 8)

    assert [c["text"].count(" ") + 1 for c in cues] == [8, 2]
    assert cues[0]["start"] == pytest.approx(0.1) and cues[0]["end"] == pytest.approx(0.1 + 7 * 0.5 + 0.4)
    assert cues[1]["start"] == pytest.approx(0.1 + 8 * 0.5)


def test_cues_are_trimmed_to_the_words_and_clamped_to_the_segment():
    seg = {"start": 10.0, "end": 12.0, "words": [{"text": "এক", "start": 9.8, "end": 10.3}, {"text": "দুই", "start": 11.0, "end": 12.4}]}

    [cue] = cues_from_word_offsets([seg], 8)

    assert cue["start"] == 10.0 and cue["end"] == 12.0                       # clamped into [10, 12]


def test_cues_are_ordered_and_never_overlap_across_segments():
    segs = [segment(0.0, 3.0, ["এক", "দুই", "তিন"]), segment(3.0, 6.0, ["চার", "পাঁচ"]), segment(7.0, 9.0, ["ছয়"])]
    segs[1]["words"][0]["start"] = 2.9                                       # a word that starts before the previous cue ended

    cues = cues_from_word_offsets(segs, 2)

    assert len(cues) == 4
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(cues, cues[1:]))
    assert all(c["end"] - c["start"] >= MIN_CUE_SECONDS - 1e-9 for c in cues)
    assert [c["text"] for c in cues] == ["এক দুই", "তিন", "চার পাঁচ", "ছয়"]


def test_a_zero_length_word_still_gets_a_minimum_length_cue():
    seg = {"start": 0.0, "end": 5.0, "words": [{"text": "এক", "start": 1.0, "end": 1.0}]}

    [cue] = cues_from_word_offsets([seg], 8)

    assert cue["end"] - cue["start"] == pytest.approx(MIN_CUE_SECONDS)


def test_empty_words_and_empty_segments_give_no_cues():
    assert cues_from_word_offsets([], 8) == []
    assert cues_from_word_offsets([{"start": 0, "end": 3, "words": []}, {"start": 3, "end": 6, "words": [{"text": "", "start": 3, "end": 4}]}], 8) == []


def test_all_words_are_kept_in_order():
    texts = [f"শব্দ{i}" for i in range(23)]

    cues = cues_from_word_offsets([segment(0.0, 15.0, texts)], 8)

    assert " ".join(c["text"] for c in cues).split() == texts


STRICT_BLOCK = re.compile(r"(\d+)\n(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})\n(.+)")


def test_generate_srt_writes_a_file_that_pysrt_and_a_strict_parser_read_back(tmp_path):
    segs = [segment(0.0, 6.0, ["আজ", "আবহাওয়া", "সুন্দর"]), segment(6.5, 12.0, ["এবং", "মন", "ভালো", "আছে"])]
    cues = cues_from_word_offsets(segs, 3)
    path = tmp_path / "clip.srt"

    result = generate_srt(cues, str(path))

    assert result["success"] is True
    items = pysrt.open(str(path), encoding="utf-8")
    assert len(items) == len(cues) == 3
    assert [i.text for i in items] == [c["text"] for c in cues]
    assert all(a.end <= b.start for a, b in zip(items, items[1:]))           # pysrt compares SubRipTime values
    blocks = [b for b in path.read_text(encoding="utf-8").strip("\n").split("\n\n")]
    for i, block in enumerate(blocks, start=1):
        m = STRICT_BLOCK.fullmatch(block)
        assert m and int(m.group(1)) == i


def test_timestamp_format_is_unchanged():
    assert format_timestamp(3723.456) == "01:02:03,456"
    assert format_timestamp(0.0) == "00:00:00,000"
