"""
merge_cues() and place_cue() (subtitle.subtitle_generator), the cue ordering shared by the routed (Mixed) path and
cues_from_word_offsets(): cues of several sources come out in time order, never overlapping, never shorter than
MIN_CUE_SECONDS, with their extra keys kept and the inputs untouched. cues_from_word_offsets() itself is unchanged.
"""

import pytest

from subtitle.subtitle_generator import MIN_CUE_SECONDS, cues_from_word_offsets, merge_cues, place_cue


def test_place_cue_starts_after_the_previous_cue_and_keeps_a_minimum_length():
    assert place_cue(1.0, 2.0, 0.0) == (1.0, 2.0)
    assert place_cue(1.0, 2.0, 1.5) == (1.5, 2.0)
    start, end = place_cue(1.0, 1.0, 3.0)
    assert (start, end) == (3.0, pytest.approx(3.0 + MIN_CUE_SECONDS))


def test_cues_of_two_sources_are_interleaved_in_time_order():
    en = [{"start": 0.0, "end": 2.0, "text": "hello", "lang": "en"}, {"start": 10.0, "end": 12.0, "text": "bye", "lang": "en"}]
    bn = [{"start": 3.0, "end": 5.0, "text": "এক", "lang": "bn"}, {"start": 6.0, "end": 8.0, "text": "দুই", "lang": "bn"}]
    out = merge_cues(bn, en)
    assert [c["text"] for c in out] == ["hello", "এক", "দুই", "bye"]
    assert [c["lang"] for c in out] == ["en", "bn", "bn", "en"]


def test_overlapping_cues_are_pushed_to_start_when_the_previous_one_ends():
    out = merge_cues([{"start": 0.0, "end": 3.0, "text": "a"}], [{"start": 2.0, "end": 4.0, "text": "b"}])
    assert (out[1]["start"], out[1]["end"]) == (3.0, 4.0)


def test_every_cue_is_ordered_non_overlapping_and_at_least_the_minimum_long():
    cues = [{"start": s, "end": e, "text": str(i)} for i, (s, e) in enumerate([(5, 5), (0, 1), (0.5, 0.5), (4, 4.01), (9, 8)])]
    out = merge_cues(cues)
    assert all(b["start"] >= a["end"] - 1e-9 for a, b in zip(out, out[1:]))
    assert all(c["end"] - c["start"] >= MIN_CUE_SECONDS - 1e-9 for c in out)
    assert [c["start"] for c in out] == sorted(c["start"] for c in out)


def test_inputs_are_not_modified_and_no_sources_gives_no_cues():
    cues = [{"start": 1.0, "end": 1.0, "text": "x", "lang": "en"}]
    merge_cues(cues)
    assert cues == [{"start": 1.0, "end": 1.0, "text": "x", "lang": "en"}]
    assert merge_cues() == [] and merge_cues([], []) == []


def test_cues_from_word_offsets_keeps_its_rule():
    seg = {"start": 0.0, "end": 4.0, "words": [{"text": "a", "start": 0.0, "end": 1.0}, {"text": "b", "start": 0.5, "end": 0.5}]}
    cues = cues_from_word_offsets([seg], max_words=1)
    assert [(c["text"], c["start"]) for c in cues] == [("a", 0.0), ("b", 1.0)]
    assert cues[1]["end"] == pytest.approx(1.0 + MIN_CUE_SECONDS)
