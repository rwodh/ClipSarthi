"""A6: the silencedetect step (amendment 1), the timestamp and long-input checks, SRT reading and writing, licence reading and the ranking rule.
CPU only, no model, no audio from the study."""
import random
import shutil
from pathlib import Path

import numpy as np
import pytest

from research.m2 import a6, a6_segment as seg

DECISION = (Path(__file__).resolve().parents[1] / "A6_DECISION.md").read_text(encoding="utf-8")

LOG = """size=N/A time=00:00:00.00 bitrate=N/A speed=N/A
[silencedetect @ 000001] silence_start: 3.2
[silencedetect @ 000001] silence_end: 4.1 | silence_duration: 0.9
[silencedetect @ 000001] silence_start: 8.5
"""


# ------------------------------------------------------------------------------------------- the fixed parameters
def test_the_parameters_equal_the_amendment_text():
    assert (seg.NOISE_DB, seg.MIN_SILENCE_S, seg.MIN_SEGMENT_S, seg.MAX_SEGMENT_S) == (-35, 0.5, 1.0, 15.0)
    section = DECISION[DECISION.index("## 8. Amendment 1"):]
    for phrase in ("silencedetect=noise=-35dB:d=0.5", "Noise threshold −35 dB, minimum silence duration 0.5 s", "between 1.0 and 15.0 s",
                   "Dated 18 November 2026", "Not post-hoc", "applied identically to both candidates", "source recorded per candidate"):
        assert phrase.lower() in section.lower(), phrase
    assert " ".join(seg.ffmpeg_command("x.wav")).count("silencedetect=noise=-35dB:d=0.5") == 1


# ----------------------------------------------------------------------------------------------------- segmentation
def test_the_log_is_parsed_and_an_open_silence_ends_at_the_audio_length():
    assert seg.parse_silences(LOG, 10.0) == [(3.2, 4.1), (8.5, 10.0)]
    assert seg.parse_silences("nothing here", 5.0) == []
    assert seg.parse_silences("silence_start: -0.0012\nsilence_end: 0.7", 5.0) == [(0.0, 0.7)]       # a tiny negative start is clamped


def test_speech_is_what_lies_between_the_silences():
    assert seg.speech_intervals([(3.2, 4.1), (8.5, 10.0)], 10.0) == [(0.0, 3.2), (4.1, 8.5)]
    assert seg.speech_intervals([], 7.0) == [(0.0, 7.0)]                                              # no silence: one interval
    assert seg.speech_intervals([(0.0, 7.0)], 7.0) == []                                              # all silence: none
    assert seg.speech_intervals([(0.0, 1.0), (6.0, 7.0)], 7.0) == [(1.0, 6.0)]


def test_a_short_interval_is_joined_to_the_neighbour_across_the_smaller_gap():
    assert seg.fit_segments([(0, 0.4), (0.9, 5)]) == [(0, 5)]
    out = seg.fit_segments([(0, 3), (3.5, 3.8), (5, 9)])                                              # gaps 0.5 before, 1.2 after: joins the previous one
    assert out == [(0, 3.8), (5, 9)]
    assert seg.fit_segments([(0, 3), (4.2, 4.5), (4.7, 9)]) == [(0, 3), (4.2, 9)]                    # gaps 1.2 before, 0.2 after: joins the next one
    assert seg.fit_segments([(0, 3), (3.5, 3.8), (4.3, 9)]) == [(0, 3.8), (4.3, 9)]                  # gaps 0.5 and 0.5: a tie goes to the previous one


def test_the_shortest_short_interval_goes_first_and_merging_repeats():
    out = seg.fit_segments([(0, 0.2), (0.7, 0.9), (1.4, 1.5), (2.0, 8.0)])
    assert len(out) <= 2 and all(b - a >= 1.0 - 1e-9 for a, b in out) and out[-1][1] == 8.0 and out[0][0] == 0


def test_a_long_interval_is_cut_into_equal_parts_of_at_most_15_s():
    assert seg.fit_segments([(0, 15.0)]) == [(0, 15.0)]
    two = seg.fit_segments([(0, 15.2)])
    assert len(two) == 2 and two[0][1] == pytest.approx(7.6) and two[1] == (pytest.approx(7.6), 15.2)
    three = seg.fit_segments([(2, 33)])
    assert len(three) == 3 and all(b - a == pytest.approx(31 / 3) for a, b in three) and three[0][0] == 2 and three[-1][1] == 33
    merged_long = seg.fit_segments([(0, 14), (14.5, 14.8)])                                          # merging makes 14.8 s: still one segment
    assert merged_long == [(0, 14.8)]
    assert len(seg.fit_segments([(0, 14), (14.5, 14.8), (15.3, 15.4)])) == 2                         # merged to 15.4 s: then cut in two


def test_every_segment_is_between_1_and_15_s_for_random_inputs():
    rng = random.Random(7)
    for _ in range(300):
        dur, t, silences = rng.uniform(2.0, 60.0), 0.0, []
        while t < dur:
            t += rng.uniform(0.05, 6.0)
            gap = rng.uniform(0.5, 2.0)
            silences.append((t, min(dur, t + gap)))
            t += gap
        segs = seg.fit_segments(seg.speech_intervals(seg.parse_silences("".join(f"silence_start: {a}\nsilence_end: {b}\n" for a, b in silences), dur), dur))
        if segs:
            assert seg.segments_ok(segs, dur), (dur, silences, segs)
    assert not seg.segments_ok([], 5.0) and not seg.segments_ok([(0, 16.0)], 16.0) and not seg.segments_ok([(0, 0.5), (1, 4)], 4.0)
    assert not seg.segments_ok([(0, 5), (4, 9)], 9.0)                                                  # overlap


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_ffmpeg_silencedetect_finds_the_silence_in_a_synthetic_file(tmp_path):
    import soundfile as sf
    sr = 16000
    t = np.arange(int(3 * sr)) / sr
    tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    audio = np.concatenate([tone, np.zeros(int(1.5 * sr), dtype="float32"), tone])               # 3 s tone, 1.5 s silence, 3 s tone
    wav = tmp_path / "t.wav"
    sf.write(wav, audio, sr, subtype="PCM_16")
    segments, n = seg.segments_from_log(seg.silencedetect_log(wav), len(audio) / sr)
    assert n == 1 and len(segments) == 2
    assert segments[0][1] == pytest.approx(3.0, abs=0.1) and segments[1][0] == pytest.approx(4.5, abs=0.1) and seg.segments_ok(segments, len(audio) / sr)


# ----------------------------------------------------------------------------------------------- SRT reading and writing
def test_srt_times_and_the_strict_reader():
    assert a6.srt_time(3723.456) == "01:02:03,456" and a6.srt_time(0.0004) == "00:00:00,000"
    cues = [{"start": 0.0, "end": 2.5, "text": "এক"}, {"start": 2.5, "end": 61.2, "text": "দুই তিন"}]
    back = a6.parse_srt(a6.build_srt(cues))
    assert [(c["start_ms"], c["end_ms"], c["text"]) for c in back] == [(0, 2500, "এক"), (2500, 61200, "দুই তিন")]
    for bad in ("1\n00:00:00,000 --> 00:00:01,000\n\n", "2\n00:00:00,000 --> 00:00:01,000\nx\n", "1\n0:00:00,000 --> 00:00:01,000\nx\n", "hello"):
        with pytest.raises(ValueError):
            a6.parse_srt(bad)


# ----------------------------------------------------------------------------------------- source `model`: the checks
def whisper_out(chunks):
    return {"text": " ".join(c[0] for c in chunks), "chunks": [{"text": c[0], "timestamp": list(c[1])} for c in chunks]}


def test_a_whisper_output_with_real_segments_passes_every_check():
    out = whisper_out([("এক দুই", (0.0, 4.2)), ("তিন", (4.2, 9.0))])
    r = a6.check_timestamps("whisper", out, 9.0)
    assert all(r["checks"].values()) and r["cues"] == 2 and r["srt"].startswith("1\n00:00:00,000 --> 00:00:04,200")


@pytest.mark.parametrize("chunks,why", [
    ([("এক", (0.0, None))], "times_present"),
    ([("এক", (3.0, 2.0))], "ordered"),
    ([("এক", (0.0, 2.0)), ("দুই", (1.0, 3.0))], None),                 # overlapping but starts non-decreasing: allowed
    ([("এক", (0.0, 2.0)), ("দুই", (-1.0, 3.0))], "ordered"),
    ([("এক", (0.0, 40.0))], "within_audio"),
    ([("", (0.0, 2.0))], "text_nonempty"),
])
def test_whisper_timestamp_checks_fail_for_the_right_reason(chunks, why):
    r = a6.check_timestamps("whisper", whisper_out(chunks), 10.0)
    if why is None:
        assert r["checks"]["ordered"]
    else:
        assert not r["checks"][why]


def test_the_transcript_must_equal_the_joined_cues():
    out = whisper_out([("এক", (0.0, 2.0))])
    out["text"] = "এক দুই"
    assert not a6.check_timestamps("whisper", out, 5.0)["checks"]["text_matches_transcript"]
    assert a6.check_timestamps("whisper", {"text": "", "chunks": []}, 5.0)["checks"]["has_cues"] is False


def test_on_the_long_file_cues_that_are_just_30_s_windows_fail():
    windows = whisper_out([("এক", (0.0, 30.0)), ("দুই", (30.0, 60.0)), ("তিন", (60.0, 90.0)), ("চার", (90.0, 119.4))])
    assert not a6.check_timestamps("whisper", windows, 119.4, is_long=True)["checks"]["not_window_only"]
    real = whisper_out([("এক", (0.0, 12.0)), ("দুই", (12.0, 60.0)), ("তিন", (60.0, 90.0)), ("চার", (90.0, 119.4))])
    assert all(a6.check_timestamps("whisper", real, 119.4, is_long=True)["checks"].values())


def ctc_out(words):
    return {"text": " ".join(w[0] for w in words), "chunks": [{"text": w[0], "timestamp": [w[1], w[2]]} for w in words]}


def test_ctc_word_offsets_make_cues_of_eight_words_and_need_one_pair_per_word():
    words = [(f"শব্দ{i}", i * 0.5, i * 0.5 + 0.4) for i in range(19)]
    r = a6.check_timestamps("ctc", ctc_out(words), 10.0)
    assert all(r["checks"].values()) and r["cues"] == 3                                                # 8 + 8 + 3
    assert r["cue_list"][0]["start"] == 0.0 and r["cue_list"][0]["end"] == pytest.approx(7 * 0.5 + 0.4)
    broken = ctc_out(words)
    broken["text"] += " extra"
    assert not a6.check_timestamps("ctc", broken, 10.0)["checks"]["one_offset_per_word"]
    unordered = ctc_out([("এক", 2.0, 2.4), ("দুই", 1.0, 1.4)])
    assert not a6.check_timestamps("ctc", unordered, 10.0)["checks"]["word_offsets_ordered"]


def test_boundary_hits_are_descriptive_and_use_word_edges_for_ctc():
    cues = [{"start": 0.0, "end": 18.4, "text": "a"}, {"start": 18.6, "end": 36.0, "text": "b"}]
    assert a6.boundary_hits(cues, [], [18.54, 35.82, 60.0]) == 2
    assert a6.boundary_hits(cues, [{"start": 59.5, "end": 60.4}], [60.0]) == 1


# ------------------------------------------------------------------------------------------------ source `silencedetect`
def seg_row(cues, dur=20.0, ok=True):
    return {"cues": [{"start": a, "end": b, "text": t} for a, b, t in cues], "audio_seconds": dur, "segments_ok": ok, "empty_segments": 0, "silences": 1}


def test_segment_cue_checks():
    good = a6.check_segment_cues(seg_row([(0.0, 9.5, "এক"), (10.0, 19.0, "দুই")]))
    assert all(good["checks"].values()) and good["cues"] == 2
    assert not a6.check_segment_cues(seg_row([]))["checks"]["has_cues"]
    assert not a6.check_segment_cues(seg_row([(0.0, 9.5, "এক")], ok=False))["checks"]["segments_1_to_15_s"]
    assert not a6.check_segment_cues(seg_row([(0.0, 9.5, "এক"), (9.0, 15.0, "দুই")]))["checks"]["ordered_disjoint"]
    assert not a6.check_segment_cues(seg_row([(0.0, 9.5, "এক"), (10.0, 30.0, "দুই")]))["checks"]["within_audio"]
    assert not a6.check_segment_cues(seg_row([(0.0, 9.5, " ")]))["checks"]["text_nonempty"]


# --------------------------------------------------------------------------------------------- criterion 5 and the licence
def test_long_input_checks():
    ref = " ".join(["বাংলা"] * 40)
    cues = [{"start": 0.0, "end": 100.0, "text": "x"}]
    good = a6.check_long({"text": " ".join(["বাংলা"] * 30)}, cues, 119.4, ref, None)
    assert all(good["checks"].values()) and good["last_end_share"] == pytest.approx(0.838, abs=1e-3)
    assert not a6.check_long({"text": " ".join(["বাংলা"] * 30)}, cues, 119.4, ref, "RuntimeError: x")["checks"]["no_exception"]
    assert not a6.check_long({"text": ""}, cues, 119.4, ref, None)["checks"]["non_empty"]
    assert not a6.check_long({"text": " ".join(["hello"] * 30)}, cues, 119.4, ref, None)["checks"]["bengali_share_at_least_90"]
    assert not a6.check_long({"text": " ".join(["বাংলা"] * 30)}, [{"start": 0, "end": 60.0, "text": "x"}], 119.4, ref, None)["checks"]["covers_80_percent_of_audio"]
    assert not a6.check_long({"text": " ".join(["বাংলা"] * 10)}, cues, 119.4, ref, None)["checks"]["at_least_half_the_reference_words"]


def test_licence_reading_and_the_permissive_rule():
    assert a6.licence_in_card("---\nlicense: MIT\ntags:\n- x\n---\ntext") == "mit"
    assert a6.licence_in_card("---\nlanguage:\n- bn\nlicense: apache-2.0 # comment\n---\n") == "apache-2.0"
    assert a6.licence_in_card("no front matter\nlicense: mit") is None and a6.licence_in_card("---\ntags: []\n---\n") is None
    assert a6.licence_passes("mit", "apache-2.0") and not a6.licence_passes("cc-by-nc-4.0", "mit") and not a6.licence_passes(None, "mit")
    assert a6.licence_passes("apache-2.0", None) is False


# ------------------------------------------------------------------------------------------------------------- ranking
WER = {"BanglaASR": {"wer": 0.3727, "lo": 0.3645, "hi": 0.3808}, "xls-r-300m-bengali": {"wer": 0.4407, "lo": 0.4301, "hi": 0.4507}}
DROPS = {"BanglaASR": {"char_mean": 0.0422}, "xls-r-300m-bengali": {"char_mean": 0.0564}}


def test_ranking_follows_section_5():
    both = ["BanglaASR", "xls-r-300m-bengali"]
    assert a6.rank(both, WER, DROPS)["chosen"] == "BanglaASR"
    assert a6.rank(["xls-r-300m-bengali"], WER, DROPS)["chosen"] == "xls-r-300m-bengali"
    none = a6.rank([], WER, DROPS)
    assert none["chosen"] is None and "no model is chosen" in none["rule"]
    overlap = {"BanglaASR": {"wer": 0.40, "lo": 0.38, "hi": 0.43}, "xls-r-300m-bengali": {"wer": 0.41, "lo": 0.39, "hi": 0.44}}
    tie = a6.rank(both, overlap, {"BanglaASR": {"char_mean": 0.06}, "xls-r-300m-bengali": {"char_mean": 0.05}})
    assert tie["chosen"] == "xls-r-300m-bengali" and "overlap" in tie["rule"]


def test_the_frozen_ranking_inputs_are_read_from_the_frozen_files():
    wer, drops = a6.pooled_wer_rows(), a6.p3_char_drops()
    assert wer["BanglaASR"]["wer"] == pytest.approx(0.3727, abs=1e-4) and wer["xls-r-300m-bengali"]["wer"] == pytest.approx(0.4407, abs=1e-4)
    assert wer["BanglaASR"]["hi"] < wer["xls-r-300m-bengali"]["lo"]
    assert drops["BanglaASR"]["char_bm"] == pytest.approx(0.0245, abs=1e-4) and drops["xls-r-300m-bengali"]["char_sib"] == pytest.approx(0.0947, abs=1e-4)
