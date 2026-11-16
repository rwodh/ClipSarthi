"""Tests for the P2 pilot support: draw, integrity checks, resumable JSONL, report.
No models, no network, no real audio: synthetic data and the committed manifest only."""
import ast
import collections
import json
import random
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from research.m2 import freeze, freeze_record, pilot

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "research" / "outputs" / "m2" / "p1" / "manifest.csv"
CLIPS_CSV = ROOT / "research" / "outputs" / "m2" / "p2_pilot" / "pilot_clips.csv"
NOTEBOOK = ROOT / "research" / "m2" / "notebooks" / "02_pilot" / "02_asr_pilot.ipynb"
CONTAMINATION = ROOT / "research" / "outputs" / "m2" / "p1" / "model_contamination.md"


@pytest.fixture(scope="module")
def manifest():
    return pilot.read_manifest(MANIFEST)


def _rec(rid, ds="d", group=None, spk="s1", container="wav", dev=1, dur="3.0"):
    return {"recording_id": rid, "dataset": ds, "group_id": group or f"g_{rid}", "sentence_id": f"s_{rid}",
            "speaker_id": spk, "container": container, "duration_s": dur, "label": "x", "fleurs_split": "",
            "asr_dev": str(dev), "reference": "আমি"}


# ----------------------------------------------------------------------- the draw
def test_stable_hash_is_the_freeze_one():
    for parts in [("a", "b"), (pilot.PILOT_SEED, "muse_0003_m2"), ("x", 1, "y")]:
        assert pilot.stable_hash(*parts) == freeze.stable_hash(*parts)


def test_real_draw_follows_the_approved_rules(manifest):
    clips = pilot.draw_pilot_clips(manifest)
    assert len(clips) == 50
    for ds in ("banglamuse", "sib_fleurs_bn"):
        rs = [c for c in clips if c["dataset"] == ds]
        assert len(rs) == 25
        assert len({c["group_id"] for c in rs}) == 25                       # one recording per group
        spk = collections.Counter(c["speaker_id"] for c in rs)
        assert max(spk.values()) - min(spk.values()) <= 1, spk              # as even as possible
    assert all(int(c["asr_dev"]) == 1 for c in clips)
    assert not any(freeze.is_reported_test(c) for c in clips)               # nothing a reported test could contain
    ogg = [c for c in clips if c["container"] == "ogg"]
    assert ogg and all(c["speaker_id"] == "f1" for c in ogg)                # the Ogg/Opus decoding path is exercised
    assert max(float(c["duration_s"]) for c in clips) <= 30.0               # fits Whisper's window


def test_draw_does_not_depend_on_row_order_and_changes_with_the_seed(manifest):
    base = [c["recording_id"] for c in pilot.draw_pilot_clips(manifest)]
    shuffled = list(manifest)
    random.Random(7).shuffle(shuffled)
    assert [c["recording_id"] for c in pilot.draw_pilot_clips(shuffled)] == base
    other = [c["recording_id"] for c in pilot.draw_pilot_clips(manifest, seed="another-seed")]
    assert other != base


def test_committed_draw_is_a_fresh_draw_and_the_notebook_pins_it(manifest):
    fresh = pilot.draw_pilot_clips(manifest)
    tmp = CLIPS_CSV.with_suffix(".fresh")
    try:
        pilot.write_clips_csv(tmp, fresh)
        assert tmp.read_bytes() == CLIPS_CSV.read_bytes()
    finally:
        tmp.unlink(missing_ok=True)
    assert f'PILOT_CLIPS_SHA256 = "{pilot.sha256_file(CLIPS_CSV)}"' in _notebook_code()


def test_synthetic_draw_balances_speakers_and_uses_only_asr_dev():
    rows = [_rec(f"r{i}", spk=f"s{i % 3}") for i in range(30)]
    rows += [_rec(f"x{i}", dev=0) for i in range(10)]
    got = pilot.draw_pilot_clips(rows, n_per_dataset=10, ensure_containers=())
    assert len(got) == 10 and not any(r["recording_id"].startswith("x") for r in got)
    counts = collections.Counter(r["speaker_id"] for r in got)
    assert sorted(counts.values()) == [3, 3, 4]


def test_one_recording_per_group_even_when_groups_have_several_recordings():
    rows = [_rec(f"r{i}", group=f"g{i // 3}", spk=f"s{i % 3}") for i in range(30)]      # 10 groups x 3 speakers
    got = pilot.draw_pilot_clips(rows, n_per_dataset=10, ensure_containers=())
    assert len({r["group_id"] for r in got}) == 10


def test_ogg_is_forced_in_even_when_the_hash_order_would_skip_it():
    rows = [_rec(f"r{i}", spk=f"s{i % 2}") for i in range(40)]
    rows += [_rec("the_ogg", spk="s1", container="ogg")]
    for seed in ("a", "b", "c", "d", "e"):
        got = pilot.draw_pilot_clips(rows, n_per_dataset=5, seed=seed, ensure_containers=("ogg",))
        assert any(r["container"] == "ogg" for r in got), seed


def test_draw_fails_loudly_when_it_cannot_meet_the_rules():
    rows = [_rec(f"r{i}") for i in range(5)]
    with pytest.raises(ValueError, match="asr_dev groups available"):
        pilot.draw_pilot_clips(rows, n_per_dataset=10, ensure_containers=())
    with pytest.raises(ValueError, match="no 'ogg' recording"):
        pilot.draw_pilot_clips([_rec(f"r{i}") for i in range(10)], n_per_dataset=5)


def test_a_speaker_with_few_groups_does_not_stop_the_draw():
    rows = [_rec(f"a{i}", spk="rare") for i in range(2)] + [_rec(f"b{i}", spk="common") for i in range(20)]
    got = pilot.draw_pilot_clips(rows, n_per_dataset=10, ensure_containers=())
    counts = collections.Counter(r["speaker_id"] for r in got)
    assert counts["rare"] == 2 and counts["common"] == 8


# ------------------------------------------------------------- frozen-input guard
def _notebook_code():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_hashes_are_the_frozen_ones():
    code = _notebook_code()
    record = json.loads(freeze_record.RECORD.read_text(encoding="utf-8"))["frozen"]["1.0.2"]["components"]
    p1 = json.loads((ROOT / "research" / "outputs" / "m2" / "p1" / "p1_summary.json").read_text(encoding="utf-8"))
    assert f'"manifest": "{p1["manifest_sha256"]}"' in code
    assert f'"m2_common": "{record["normaliser"]["sha256"]}"' in code
    assert f'"m2_numparse": "{record["parser"]["sha256"]}"' in code
    assert pilot.sha256_file(MANIFEST) == p1["manifest_sha256"]


def test_check_frozen_inputs(tmp_path):
    a, m = tmp_path / "m2_common.py", tmp_path / "manifest.csv"
    a.write_bytes(b"x = 1\r\ny = 2\r\n")
    m.write_bytes(b"a,b\n1,2\n")
    good = {"m2_common": pilot.sha256_file(a, lf=True), "manifest": pilot.sha256_file(m)}
    import hashlib
    assert good["m2_common"] == hashlib.sha256(b"x = 1\ny = 2\n").hexdigest()
    got = pilot.check_frozen_inputs({"m2_common": a, "manifest": m}, good)      # CRLF checkout is not a change
    assert got == good
    a.write_bytes(b"x = 1\r\ny = 3\r\n")
    with pytest.raises(pilot.IntegrityError, match="m2_common"):
        pilot.check_frozen_inputs({"m2_common": a, "manifest": m}, good)
    m.write_bytes(b"a,b\r\n1,2\r\n")                                            # the manifest is hashed as delivered
    a.write_bytes(b"x = 1\r\ny = 2\r\n")
    with pytest.raises(pilot.IntegrityError, match="manifest"):
        pilot.check_frozen_inputs({"m2_common": a, "manifest": m}, good)
    with pytest.raises(pilot.IntegrityError, match="missing"):
        pilot.check_frozen_inputs({"m2_common": tmp_path / "nope.py", "manifest": m}, good)


def test_model_line_up_is_the_approved_one_and_revisions_match_the_reviewed_cards():
    assert [m["id"] for m in pilot.MODELS] == [
        "openai/whisper-base", "openai/whisper-large-v3-turbo", "arijitx/wav2vec2-xls-r-300m-bengali",
        "bangla-speech-processing/BanglaASR", "openai/whisper-large-v3"]
    text = CONTAMINATION.read_text(encoding="utf-8")
    for m in pilot.MODELS:
        row = next(l for l in text.splitlines() if l.startswith(f"| `{m['id']}` (`"))
        assert f"`{m['revision_prefix']}`" in row, m["id"]
    ctc = next(m for m in pilot.MODELS if m["family"] == "ctc")
    assert list(ctc["configs"]) == ["ctc_greedy"] and ctc["configs"]["ctc_greedy"]["language_model"] is None


# ------------------------------------------------------------- the JSONL store
def _result(i, model="m", config="c"):
    return {"model": model, "config": config, "recording_id": f"r{i}", "dataset": "d",
            "hypothesis": f"হ{i}", "seconds": 0.5, "audio_seconds": 3.0}


def test_store_round_trip_and_duplicate_refusal(tmp_path):
    p = tmp_path / "r.jsonl"
    with pilot.open_results(p) as s:
        for i in range(3):
            s.append(_result(i))
        with pytest.raises(pilot.DuplicateKey):
            s.append(_result(1))
        with pytest.raises(ValueError, match="lacks"):
            s.append({"model": "m"})
    with pilot.open_results(p) as s:
        assert len(s.records) == 3 and s.done(("m", "c", "r2")) and not s.done(("m", "c", "r3"))
        assert s.records[0]["hypothesis"] == "হ0"                     # Bangla survives the round trip
    assert p.read_bytes().count(b"\n") == 3


def test_torn_last_line_is_cut_and_only_that_clip_is_rerun(tmp_path):
    p = tmp_path / "r.jsonl"
    with pilot.open_results(p) as s:
        for i in range(3):
            s.append(_result(i))
    with open(p, "ab") as f:
        f.write('{"model":"m","config":"c","recording_id":"r3","hyp'.encode())      # died mid-write
    with pilot.open_results(p) as s:
        assert s.repaired_tail_bytes > 0 and len(s.records) == 3
        assert s.verify({("m", "c", f"r{i}") for i in range(4)})["missing"] == [("m", "c", "r3")]
        s.append(_result(3))
    assert pilot.open_results(p).verify({("m", "c", f"r{i}") for i in range(4)})["ok"]


def test_complete_line_that_is_complete_json_but_unterminated_is_rerun_not_trusted(tmp_path):
    p = tmp_path / "r.jsonl"
    with pilot.open_results(p) as s:
        s.append(_result(0))
    line = json.dumps({"schema": 1, **_result(1)}).encode()
    with open(p, "ab") as f:
        f.write(line)                                                   # newline lost: the write did not finish
    with pilot.open_results(p) as s:
        assert [r["recording_id"] for r in s.records] == ["r0"] and s.repaired_tail_bytes == len(line)


def test_corruption_in_the_middle_is_an_error_not_a_repair(tmp_path):
    p = tmp_path / "r.jsonl"
    with pilot.open_results(p) as s:
        s.append(_result(0))
        s.append(_result(1))
    lines = p.read_bytes().split(b"\n")
    p.write_bytes(lines[0] + b"\n{not json}\n" + lines[1] + b"\n")
    with pytest.raises(pilot.StoreCorrupt, match="line 2"):
        pilot.open_results(p)
    p.write_bytes(lines[0] + b'\n{"model":"m"}\n')                      # valid JSON, key fields missing
    with pytest.raises(pilot.StoreCorrupt):
        pilot.open_results(p)


def test_verify_reports_missing_unexpected_and_duplicate_keys(tmp_path):
    p = tmp_path / "r.jsonl"
    rec = json.dumps({"schema": 1, **_result(0)}).encode() + b"\n"
    p.write_bytes(rec + rec + json.dumps({"schema": 1, **_result(9)}).encode() + b"\n")   # a duplicated file concatenation
    s = pilot.open_results(p)
    v = s.verify({("m", "c", "r0"), ("m", "c", "r1")})
    assert v["missing"] == [("m", "c", "r1")] and v["unexpected"] == [("m", "c", "r9")]
    assert v["duplicates"] == [("m", "c", "r0")] and not v["ok"]


# --------------------------------------------------------------- run and resume
def _clips(n=10):
    return [{"recording_id": f"r{i}", "dataset": "d", "duration_s": "3.0"} for i in range(n)]


class Counter:
    def __init__(self):
        self.calls = []

    def __call__(self, clip):
        self.calls.append(clip["recording_id"])
        return {"hypothesis": f"hyp {clip['recording_id']}", "seconds": 0.1}


def test_run_skips_finished_clips_and_never_duplicates(tmp_path):
    p, clips = tmp_path / "r.jsonl", _clips()
    with pilot.open_results(p) as s:
        c1 = Counter()
        assert pilot.run_clips(s, "m", "c", clips, c1, "run1") == {"skipped": 0, "ran": 10}
    with pilot.open_results(p) as s:
        c2 = Counter()
        assert pilot.run_clips(s, "m", "c", clips, c2, "run2") == {"skipped": 10, "ran": 0}
        assert c2.calls == []
    assert pilot.open_results(p).verify(pilot.expected_result_keys(clips, [{"id": "m", "configs": {"c": 1}}]))["ok"]


def test_deliberate_interruption_then_resume_loses_and_repeats_nothing(tmp_path):
    p, clips = tmp_path / "r.jsonl", _clips()
    s = pilot.open_results(p)
    first = Counter()
    with pytest.raises(pilot.DeliberateInterrupt):
        pilot.run_clips(s, "m", "c", clips, first, "run1", pilot.InterruptBudget(4))
    s.close()
    assert first.calls == ["r0", "r1", "r2", "r3"]                      # the 5th clip never started
    s = pilot.open_results(p)                                           # a new process would do exactly this
    assert len(s.records) == 4
    second = Counter()
    stats = pilot.run_clips(s, "m", "c", clips, second, "run2")
    assert stats == {"skipped": 4, "ran": 6} and second.calls == [f"r{i}" for i in range(4, 10)]
    assert s.verify({("m", "c", c["recording_id"]) for c in clips})["ok"]
    assert {r["run_id"] for r in s.records} == {"run1", "run2"}


def test_interruption_spanning_two_models_and_configs(tmp_path):
    p, clips = tmp_path / "r.jsonl", _clips(4)
    plan = [("m1", "a"), ("m1", "b"), ("m2", "a")]
    budget = pilot.InterruptBudget(6)
    s = pilot.open_results(p)
    with pytest.raises(pilot.DeliberateInterrupt):
        for model, cfg in plan:
            pilot.run_clips(s, model, cfg, clips, Counter(), "run1", budget)
    s.close()
    s = pilot.open_results(p)
    assert len(s.records) == 6
    for model, cfg in plan:
        pilot.run_clips(s, model, cfg, clips, Counter(), "run2")
    expected = {(m, c, cl["recording_id"]) for m, c in plan for cl in clips}
    assert s.verify(expected)["ok"] and len(s.records) == 12


KILL_SCRIPT = """
import os, sys
sys.path.insert(0, sys.argv[1])
from research.m2 import pilot
s = pilot.open_results(sys.argv[2])
clips = [{"recording_id": f"r{i}", "dataset": "d", "duration_s": "3.0"} for i in range(10)]
def transcribe(clip):
    if clip["recording_id"] == "r6":
        s._fh.write(b'{"model":"m","config":"c","recor')        # the process dies in the middle of a write
        s._fh.flush()
        os._exit(137)
    return {"hypothesis": "h " + clip["recording_id"], "seconds": 0.1}
pilot.run_clips(s, "m", "c", clips, transcribe, "killed-run")
"""


def test_a_killed_process_leaves_a_file_that_resumes_cleanly(tmp_path):
    script, p = tmp_path / "kill.py", tmp_path / "r.jsonl"
    script.write_text(KILL_SCRIPT, encoding="utf-8")
    proc = subprocess.run([sys.executable, "-I", str(script), str(ROOT), str(p)], capture_output=True, text=True)
    assert proc.returncode == 137, proc.stderr
    assert not p.read_bytes().endswith(b"\n")                           # really torn
    s = pilot.open_results(p)
    assert s.repaired_tail_bytes > 0 and len(s.records) == 6
    c = Counter()
    assert pilot.run_clips(s, "m", "c", _clips(), c, "resumed") == {"skipped": 6, "ran": 4}
    assert c.calls == ["r6", "r7", "r8", "r9"]
    assert s.verify({("m", "c", f"r{i}") for i in range(10)})["ok"]


def test_resume_input_discovery_and_seeding(tmp_path):
    inp = tmp_path / "input"
    (inp / "other").mkdir(parents=True)
    assert pilot.find_resume_file(inp) is None
    prev = inp / "other" / "pilot_results.jsonl"
    with pilot.open_results(prev) as s:
        s.append(_result(0))
    assert pilot.find_resume_file(inp) == prev
    target = tmp_path / "work" / "pilot_results.jsonl"
    assert pilot.seed_from_previous(prev, target)["copied_from"] == str(prev)
    with pilot.open_results(target) as s:
        s.append(_result(1))                                            # appends to the copy only
    assert len(pilot.open_results(prev).records) == 1 and len(pilot.open_results(target).records) == 2
    assert pilot.seed_from_previous(prev, target)["copied_from"] is None  # never overwrites work in progress
    second = inp / "third" / "pilot_results.jsonl"
    second.parent.mkdir()
    second.write_bytes(prev.read_bytes())
    with pytest.raises(RuntimeError, match="several"):
        pilot.find_resume_file(inp)


# --------------------------------------------------------------- audio inputs
def _write_flac(path, seconds, sr=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, (0.1 * np.sin(np.arange(int(seconds * sr)) / 20)).astype("float32"), sr, format="FLAC")


def test_extract_clips_takes_only_the_pilot_members_and_checks_length(tmp_path):
    src = tmp_path / "src"
    for rid, sec in [("a1", 1.0), ("a2", 2.0), ("a3", 3.0)]:
        _write_flac(src / "audio" / "d" / f"{rid}.flac", sec)
    tar_path = tmp_path / "audio_d.tar"
    with tarfile.open(tar_path, "w") as t:
        t.add(src / "audio" / "d", arcname="audio/d")
    clips = [{"recording_id": "a1", "dataset": "d"}, {"recording_id": "a3", "dataset": "d"}]
    got = pilot.extract_clips(clips, {"d": tar_path}, tmp_path / "out")
    assert sorted(got) == ["a1", "a3"] and not (tmp_path / "out" / "a2.flac").exists()
    assert len(pilot.load_audio(got["a3"], 3.0)) == 48000
    with pytest.raises(RuntimeError, match="manifest says"):
        pilot.load_audio(got["a3"], 3.5)
    with pytest.raises(KeyError):
        pilot.extract_clips([{"recording_id": "zz", "dataset": "d"}], {"d": tar_path}, tmp_path / "out2")
    stereo = tmp_path / "st.flac"
    sf.write(stereo, np.zeros((16000, 2), dtype="float32"), 16000, format="FLAC")
    with pytest.raises(RuntimeError, match="16 kHz mono"):
        pilot.load_audio(stereo, 1.0)


# --------------------------------------------------------------- report
def _summary_inputs():
    manifest = [{"recording_id": "m1", "dataset": "banglamuse", "fleurs_split": "", "reference": "আমি ভাত খাই"},
                {"recording_id": "m2", "dataset": "banglamuse", "fleurs_split": "", "reference": "সে বাড়ি যায়"},
                {"recording_id": "s1", "dataset": "sib_fleurs_bn", "fleurs_split": "test", "reference": "১৪টি বই আছে"},
                {"recording_id": "s2", "dataset": "sib_fleurs_bn", "fleurs_split": "train", "reference": "সে বই পড়ে"}]
    spec = [{"id": "mod", "family": "whisper", "contamination": "Clean", "configs": {"greedy": {}, "beam5": {}}}]
    results = [
        {"model": "mod", "config": "greedy", "recording_id": "m1", "dataset": "banglamuse",
         "hypothesis": "আমি ভাত খাই", "seconds": 1.0, "audio_seconds": 4.0},
        {"model": "mod", "config": "greedy", "recording_id": "m2", "dataset": "banglamuse",
         "hypothesis": "সে বাড়ি", "seconds": 3.0, "audio_seconds": 4.0},
        {"model": "mod", "config": "greedy", "recording_id": "s1", "dataset": "sib_fleurs_bn",
         "hypothesis": "chaudo boi", "seconds": 2.0, "audio_seconds": 8.0},
        {"model": "mod", "config": "greedy", "recording_id": "s2", "dataset": "sib_fleurs_bn",
         "hypothesis": "সে বই পড়ে", "seconds": 2.0, "audio_seconds": 8.0},
    ]
    meta = [{"model": "mod", "config": "greedy", "run_id": "r1", "peak_vram_bytes": 2_000_000_000, "load_seconds": 5.0},
            {"model": "mod", "config": "greedy", "run_id": "r2", "peak_vram_bytes": 3_000_000_000, "load_seconds": 4.0}]
    return results, meta, manifest, spec


def test_summarise_uses_the_frozen_scorer_and_reports_speed_memory_and_script():
    results, meta, manifest, spec = _summary_inputs()
    (row,) = pilot.summarise(results, meta, manifest, spec)                  # beam5 has no results: no row
    assert (row["model"], row["config"], row["clips"]) == ("mod", "greedy", 4)
    assert row["seconds_per_clip_mean"] == pytest.approx(2.0) and row["seconds_per_clip_median"] == 2.0
    assert row["real_time_factor"] == pytest.approx(8.0 / 24.0)
    assert row["peak_vram_bytes"] == 3_000_000_000 and row["load_seconds"] == pytest.approx(9.0)
    muse = row["scopes"]["banglamuse"]
    assert muse["strict"]["wer"] == pytest.approx(1 / 6)                     # one word deleted of six
    assert muse["primary"]["wer"] == muse["strict"]["wer"]                   # no numbers in these two
    sib = row["scopes"]["sib_fleurs_bn"]
    assert sib["clips"] == 2 and 0 < sib["script_share"]["latin"] < 1
    assert sib["primary"]["ref_numbers"]["converted"] == 1                    # ১৪টি -> NUM:14|টি
    assert sib["strict"]["ref_numbers"]["converted"] == 0
    clean = row["scopes"][pilot.CLEAN_SCOPE]                                  # FLEURS test clip only, not the train clip
    assert clean["clips"] == 1 and clean["script_share"]["latin"] == 1.0 and clean["strict"]["wer"] == 1.0
    assert sib["strict"]["wer"] < clean["strict"]["wer"]                      # the train clip is perfect, so it differs
    allscope = row["scopes"]["all"]
    from research.m2 import m2_common as mc
    direct = mc.pooled_error_rates([m["reference"] for m in manifest], [r["hypothesis"] for r in results], "strict")
    assert allscope["strict"]["wer"] == direct["wer"] and allscope["strict"]["cer_grapheme"] == direct["cer_grapheme"]


def test_report_has_every_requested_column_and_the_contamination_note():
    results, meta, manifest, spec = _summary_inputs()
    rows = pilot.summarise(results, meta, manifest, spec)
    text = pilot.render_report(rows, {"banglamuse": {"clips": 2, "groups": 2, "speakers": {}, "containers": {},
                                                     "fleurs_split": {}, "audio_seconds": 8.0, "longest_s": 4.0}},
                               {"run_id": "r2", "gpu": "T4"})
    for needle in ("s/clip", "RTF", "Peak VRAM", "Bengali %", "Latin %", "Primary WER", "Strict WER",
                   "Strict CER-g", "Clean", "Number-parser log", "converted", "2.00", "No confidence intervals",
                   "sib_fleurs_clean", 'language="bn"', 'task="transcribe"', "forced", "beam5"):
        assert needle in text, needle


def test_the_eight_recordings_over_30_seconds_are_listed_and_not_in_asr_dev(manifest):
    listed = pilot.read_manifest(ROOT / "research" / "outputs" / "m2" / "p1" / "excluded_over_30s.csv")
    long = sorted(r["recording_id"] for r in manifest if float(r["duration_s"]) > 30.0)
    assert sorted(r["recording_id"] for r in listed) == long and len(long) == 8
    assert all(r["dataset"] == "sib_fleurs_bn" and r["asr_dev"] == "0" for r in listed)
    notes = (ROOT / "research" / "outputs" / "m2" / "p1" / "manifest_notes.md").read_text(encoding="utf-8")
    assert all(rid in notes for rid in long)                                   # the notes name every excluded recording
    pilot_ids = {r["recording_id"] for r in pilot.draw_pilot_clips(manifest)}
    assert not pilot_ids & set(long)


# --------------------------------------------------------------- the notebook
def test_notebook_is_valid_and_its_code_parses():
    import nbformat

    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    ids = [c["id"] for c in nb.cells]
    assert len(ids) == len(set(ids))
    for c in nb.cells:
        if c.cell_type == "code":
            assert not c.outputs
            src = "\n".join(re.sub(r"^(\s*)%.*$", r"\1pass", l) for l in c.source.splitlines())   # IPython magics
            ast.parse(src)
    code = _notebook_code()
    for needle in ("check_frozen_inputs", "draw_pilot_clips", "resolve_revision", "reset_peak_memory_stats",
                   "run_clips", "verify(expected)", "find_resume_file", "assert check[\"ok\"]",
                   "STOP_AFTER_NEW", "SMOKE", 'os.environ["CUDA_VISIBLE_DEVICES"] = "0"'):
        assert needle in code, needle
    assert code.index("CUDA_VISIBLE_DEVICES") < code.index("import torch")      # one T4, set before torch loads
    meta = json.loads((NOTEBOOK.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["enable_gpu"] is True and meta["code_file"] == NOTEBOOK.name
    assert meta["id"].split("/")[0] == "rwoddh" and "rwoddh/clipsarthi-m2-01-data-freeze" in meta["kernel_sources"]
    assert "KAGGLE_USERNAME" not in json.dumps(meta)


def test_notebook_01_finds_its_inputs_instead_of_assuming_a_mount_path():
    nb01 = ROOT / "research" / "m2" / "notebooks" / "01_data_freeze.ipynb"
    src = "\n".join("".join(c["source"]) for c in json.loads(nb01.read_text(encoding="utf-8"))["cells"]
                    if c["cell_type"] == "code")
    assert 'rglob("materialise.py")' in src and "/kaggle/input/clipsarthi-m2-p1" not in src
    meta = json.loads((nb01.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "rwoddh/clipsarthi-m2-01-data-freeze" and meta["dataset_sources"] == ["rwoddh/clipsarthi-m2-p1"]
