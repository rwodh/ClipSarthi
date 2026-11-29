"""A5 scoring on a tiny synthetic fixture (hand-checked numbers). No audio, no model: hypotheses are given."""
import csv
import json

import pytest

from research.m2 import a5_score as a5

# clip, reference (hand transcript with markup), xlsr hypothesis, whisper hypothesis
FIXTURE = {
    "SPK001-READ": ("আমি ভাত খাই", "আমি ভাত খাই", "আমি ভাত"),                       # xlsr 0 errors; whisper 1 deletion of 3
    "SPK002-READ": ("সে স্কুলে যায়", "সে স্কুলে যায়", "সে স্কুলে গেছে"),                # whisper 1 substitution of 3
    "SPK003-SP": ("[[fil|উম]] আজ বৃষ্টি হচ্ছে [[noise]]", "আজ বৃষ্টি হচ্ছে", "উম আজ বৃষ্টি"),
    "SPK004-SP": ("আমরা [[frag|যা]] কাল যাব", "আমরা কাল যাব", "আমরা কাল যাব"),
    "SPK005-CM": ("পাঁচ হাজার টাকা", "৫০০০ টাকা", "পাঁচ হাজার টাকা"),
    "SPK006-CM": ("আমি [[unc|bhalo kichu]] জানি না", "আমি জানি না", "আমি জানি"),
}


@pytest.fixture
def clips():
    return [{"clip_id": k, "speaker": a5.parse_clip_id(k)[0], "type": a5.parse_clip_id(k)[1], "reference": v[0]}
            for k, v in FIXTURE.items()]


@pytest.fixture
def hyps():
    return {(k, "xlsr"): v[1] for k, v in FIXTURE.items()} | {(k, "whisper"): v[2] for k, v in FIXTURE.items()}


def row(summary, system, kind, subset, view):
    return next(r for r in summary if (r["system"], r["clip_type"], r["subset"], r["view"]) == (system, kind, subset, view))


# --------------------------------------------------------------------------- clip names

@pytest.mark.parametrize("name,expected", [("SPK007-READ", ("SPK007", "read")), ("spk007-sp", ("SPK007", "spontaneous")),
                                           ("SPK007-CM-2", ("SPK007", "code-mixed")), ("clip1", None), ("SPK7-XX", None)])
def test_clip_names(name, expected):
    if expected is None:
        with pytest.raises(ValueError):
            a5.parse_clip_id(name)
    else:
        assert a5.parse_clip_id(name) == expected


# --------------------------------------------------------------------------- markup

def test_filler_is_removed_in_primary_and_kept_in_strict():
    assert a5.resolve_markup("[[fil|উম]] আজ", "primary")[0].split() == ["আজ"]
    assert a5.resolve_markup("[[fil|উম]] আজ", "strict")[0].split() == ["উম", "আজ"]
    assert a5.resolve_markup("আ [[fil|ইয়ে]] আজ", "primary")[0].split() == ["আ", "ইয়ে", "আজ"]   # not in the FIL list: kept
    assert a5.view_text("আ উম আজ", "primary").split() == ["আজ"] and a5.view_text("আ উম আজ", "strict").split() == ["আ", "উম", "আজ"]


def test_frag_and_noise_are_removed_everywhere_and_never_glue_words():
    for view in ("primary", "strict"):
        text, info = a5.resolve_markup("আমরা[[frag|যা]]কাল [[noise]] যাব", view)
        assert text.split() == ["আমরা", "কাল", "যাব"] and info["tags"]["frag"] == 1 and info["tags"]["noise"] == 1


def test_unc_is_flagged_and_its_span_removed():
    text, info = a5.resolve_markup("আমি [[unc|bhalo kichu]] জানি", "primary")
    assert info["unc"] is True and text.split() == ["আমি", "জানি"]
    assert a5.resolve_markup("আমি [[unc]] জানি", "primary")[1]["unc"] is True


@pytest.mark.parametrize("bad", ["আমি [[laugh]] জানি", "আমি [[fil|উম জানি", "আমি ]] জানি"])
def test_unknown_or_broken_markup_is_an_error(bad):
    with pytest.raises(ValueError):
        a5.resolve_markup(bad, "primary")


# --------------------------------------------------------------------------- scoring, hand-checked

def test_pooled_wer_per_clip_type_by_hand(clips, hyps):
    s, _ = a5.score(clips, hyps, ["xlsr", "whisper"])
    # READ, whisper: clip 1 deletes 1 of 3 words, clip 2 substitutes 1 of 3 -> 2 errors / 6 words
    r = row(s, "whisper", "read", "main", "primary")
    assert (r["n_clips"], r["ref_words"], r["word_errors"]) == (2, 6, 2) and r["wer"] == pytest.approx(2 / 6)
    assert row(s, "xlsr", "read", "main", "primary")["wer"] == 0.0
    # SPONTANEOUS, xlsr is perfect once the [[fil]] and [[noise]] and [[frag]] are dealt with
    assert row(s, "xlsr", "spontaneous", "main", "primary")["wer"] == 0.0
    # whisper on SP: clip 3 hypothesis keeps the filler "উম" (removed in primary) and drops 'হচ্ছে' (1 deletion of 3);
    # clip 4 is right -> 1 / 6 in primary. In strict the reference keeps উম: hyp has it too, so still 1 deletion, ref 4 + 3 words
    assert row(s, "whisper", "spontaneous", "main", "primary")["word_errors"] == 1
    assert row(s, "whisper", "spontaneous", "main", "primary")["ref_words"] == 6
    assert row(s, "whisper", "spontaneous", "main", "strict")["ref_words"] == 7


def test_number_canonicalisation_only_in_the_primary_view(clips, hyps):
    s, _ = a5.score(clips, hyps, ["xlsr"])
    cm_primary, cm_strict = row(s, "xlsr", "code-mixed", "main", "primary"), row(s, "xlsr", "code-mixed", "main", "strict")
    # the only code-mixed clip in the main numbers is SPK005 (SPK006 has [[unc]]): "পাঁচ হাজার টাকা" vs "৫০০০ টাকা"
    assert cm_primary["n_clips"] == 1 and cm_primary["wer"] == 0.0           # both become NUM:5000 টাকা
    assert cm_strict["wer"] == pytest.approx(2 / 3)                          # one substitution and one deletion of 3 words


def test_unc_clips_are_out_of_the_main_numbers_and_in_the_second_table(clips, hyps):
    s, per_clip = a5.score(clips, hyps, ["whisper"])
    main, withu = row(s, "whisper", "code-mixed", "main", "primary"), row(s, "whisper", "code-mixed", "with_unc", "primary")
    assert main["n_clips"] == 1 and main["n_unc_clips"] == 1 and withu["n_clips"] == 2
    # SPK006 with the span removed: "আমি জানি না" vs "আমি জানি" -> 1 deletion of 3
    # (primary view: SPK005 is "NUM:5000 টাকা" = 2 tokens, SPK006 is 3 tokens; SPK005 has no error)
    assert withu["ref_words"] == 2 + 3 and withu["word_errors"] == 1
    assert next(r for r in per_clip if r["clip_id"] == "SPK006-CM")["unc"] == 1
    assert row(s, "whisper", "all", "main", "primary")["n_clips"] == 5


def test_aliases_apply_to_both_sides_in_primary_only(clips):
    aliases = {"কম্পিউটার": "কমপিউটার"}
    c = [{"clip_id": "SPK009-READ", "speaker": "SPK009", "type": "read", "reference": "কমপিউটার চালু"}]
    h = {("SPK009-READ", "xlsr"): "কম্পিউটার চালু"}
    assert row(a5.score(c, h, ["xlsr"], aliases)[0], "xlsr", "read", "main", "primary")["wer"] == 0.0
    assert row(a5.score(c, h, ["xlsr"], aliases)[0], "xlsr", "read", "main", "strict")["wer"] == 0.5
    assert row(a5.score(c, h, ["xlsr"])[0], "xlsr", "read", "main", "primary")["wer"] == 0.5


def test_bootstrap_by_speaker_is_reproducible_and_needs_five_speakers(clips, hyps):
    s1, _ = a5.score(clips, hyps, ["whisper"])
    s2, _ = a5.score(clips, hyps, ["whisper"])
    r1, r2 = row(s1, "whisper", "all", "main", "primary"), row(s2, "whisper", "all", "main", "primary")
    assert r1["n_speakers"] == 5 and r1["wer_lo"] == r2["wer_lo"] and r1["wer_lo"] <= r1["wer"] <= r1["wer_hi"]
    assert "wer_lo" not in row(s1, "whisper", "read", "main", "primary")      # 2 speakers: no interval


# --------------------------------------------------------------------------- the command

@pytest.fixture
def folders(tmp_path):
    tr = tmp_path / "transcripts"
    tr.mkdir()
    for k, v in FIXTURE.items():
        (tr / f"{k}.txt").write_text(v[0] + "\n", encoding="utf-8")
    return tr


def write_hyps(path, hyps):
    path.write_text("".join(json.dumps({"clip_id": c, "system": s, "text": t}, ensure_ascii=False) + "\n" for (c, s), t in hyps.items()),
                    encoding="utf-8")


def test_command_writes_all_outputs_from_a_hypotheses_file(folders, hyps, tmp_path):
    hp = tmp_path / "h.jsonl"
    write_hyps(hp, hyps)
    out = tmp_path / "out"
    assert a5.main(["--transcripts", str(folders), "--hypotheses", str(hp), "--no-run", "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} >= {"a5_scores.csv", "a5_per_clip.csv", "A5_SCORES.md", "a5_meta.json"}
    rows = list(csv.DictReader(open(out / "a5_scores.csv", encoding="utf-8")))
    got = next(r for r in rows if (r["system"], r["clip_type"], r["subset"], r["view"]) == ("whisper", "read", "main", "primary"))
    assert float(got["wer"]) == pytest.approx(2 / 6) and got["n_clips"] == "2"
    meta = json.loads((out / "a5_meta.json").read_text(encoding="utf-8"))
    assert meta["clips_by_type"] == {"read": 2, "spontaneous": 2, "code-mixed": 2} and meta["clips_with_unc"] == 1
    assert "NOT frozen" in meta["normaliser_note"] and meta["normaliser_version"] == "1.0.2"
    assert "A5 scores" in (out / "A5_SCORES.md").read_text(encoding="utf-8")


def test_missing_hypotheses_are_reported_with_exit_code_2(folders, hyps, tmp_path):
    hp = tmp_path / "h.jsonl"
    write_hyps(hp, {k: v for k, v in hyps.items() if k != ("SPK001-READ", "whisper")})
    assert a5.main(["--transcripts", str(folders), "--hypotheses", str(hp), "--no-run", "--out", str(tmp_path / "o")]) == 2
    assert json.loads((tmp_path / "o" / "a5_meta.json").read_text(encoding="utf-8"))["missing_hypotheses"] == {"whisper": 1}


def test_models_run_only_for_missing_pairs_and_results_are_cached(folders, hyps, tmp_path, monkeypatch):
    rec = tmp_path / "rec"
    rec.mkdir()
    for k in FIXTURE:
        (rec / f"{k}.m4a").write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir()
    write_hyps(out / "hypotheses.jsonl", {k: v for k, v in hyps.items() if k[1] == "xlsr"})      # xlsr already done
    calls = []

    def fake(todo, language):
        calls.append({s: [c for c, _ in v] for s, v in todo.items()})
        return {(c, s): "x" for s, v in todo.items() for c, _ in v}

    monkeypatch.setattr(a5, "run_systems", fake)
    assert a5.main(["--transcripts", str(folders), "--recordings", str(rec), "--out", str(out)]) == 0
    assert list(calls[0]) == ["whisper"] and len(calls[0]["whisper"]) == 6
    assert a5.main(["--transcripts", str(folders), "--recordings", str(rec), "--out", str(out)]) == 0
    assert len(calls) == 1                                                                           # second run only scores


def test_bad_names_empty_files_and_bad_markup_stop_before_any_model(folders, tmp_path):
    (folders / "notes.txt").write_text("not a clip", encoding="utf-8")
    with pytest.raises(ValueError, match="clip names look like"):
        a5.main(["--transcripts", str(folders), "--no-run", "--out", str(tmp_path / "o")])
    (folders / "notes.txt").unlink()
    (folders / "SPK010-SP.txt").write_text("আমি [[laugh]] যাই", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown markup tag"):
        a5.main(["--transcripts", str(folders), "--no-run", "--out", str(tmp_path / "o")])
