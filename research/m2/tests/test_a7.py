"""A7a: the app-style regeneration script and the fold-model export (research/m2/a7_regenerate.py, a7_export.py).
No app worktree and no ASR model are needed: the app modules are replaced by fakes, and the CNN training is tiny and synthetic."""
import csv
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from research.m2 import a7_export as ex, a7_regenerate as rg, p3, p3_cnn

ROOT = Path(__file__).resolve().parents[3]
SPEC = (ROOT / "research" / "m2" / "A7_CALIBRATION.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------------------------------------ the frozen spec
def test_the_spec_note_and_the_code_agree_on_the_app_commit():
    assert rg.APP_COMMIT == "262da2331640d3c96be5fae3de761b8a62299387"
    assert rg.APP_COMMIT in SPEC
    note = SPEC[SPEC.index("### Note 1, 19 November 2026"):]
    for phrase in ("separate git worktree", "recorded in every output record", "Section 13", "optional", "UV_OFFLINE=1", "not run until the regeneration is complete and verified"):
        assert phrase.lower() in note.lower(), phrase


# ------------------------------------------------------------------------------------------------ resume and verify
def write_jsonl(path, records, torn=None):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_bytes(data.encode("utf-8") + (torn.encode("utf-8") if torn else b""))


def test_resume_keeps_good_records_retries_errors_and_cuts_a_torn_line(tmp_path):
    path = tmp_path / "h.jsonl"
    write_jsonl(path, [{"recording_id": "a", "error": None}, {"recording_id": "b", "error": "RuntimeError: x"}, {"recording_id": "c", "error": None}],
                torn='{"recording_id": "d", "err')

    done = rg.load_done(path)

    assert done == {"a", "c"}
    assert path.read_text(encoding="utf-8").endswith("\n") and "recording_id\": \"d" not in path.read_text(encoding="utf-8")
    assert rg.load_done(tmp_path / "missing.jsonl") == set()


@pytest.fixture(scope="module")
def reported():
    return p3.load_inputs()["reported"]


def fake_record(r, **kw):
    rec = {"schema": rg.SCHEMA, "recording_id": r["recording_id"], "dataset": r["dataset"], "app_commit": rg.APP_COMMIT, "error": None,
           "empty": False, "transcript": "x", "asr_segments": []}
    rec.update(kw)
    return rec


def test_verify_accepts_exactly_5756_distinct_error_free_records_with_one_commit(tmp_path, reported):
    path = tmp_path / "h.jsonl"
    write_jsonl(path, [fake_record(r) for r in reported])

    v = rg.verify(path, reported)

    assert v["ok"] is True and v["records"] == v["expected"] == rg.EXPECTED_RECORDINGS == 5756
    assert v["missing"] == v["unexpected"] == v["duplicates"] == v["with_error"] == 0 and v["commits"] == [rg.APP_COMMIT]


@pytest.mark.parametrize("break_it, field", [
    (lambda recs: recs[1:], "missing"),
    (lambda recs: recs + [recs[0]], "duplicates"),
    (lambda recs: [dict(recs[0], recording_id="not_a_reported_recording")] + recs[1:], "unexpected"),
    (lambda recs: [dict(recs[0], error="RuntimeError: x")] + recs[1:], "with_error"),
    (lambda recs: [dict(recs[0], app_commit="0" * 40)] + recs[1:], "commits"),
    (lambda recs: [dict(recs[0], schema=2)] + recs[1:], "wrong_schema"),
])
def test_verify_fails_for_each_defect(tmp_path, reported, break_it, field):
    path = tmp_path / "h.jsonl"
    write_jsonl(path, break_it([fake_record(r) for r in reported]))

    v = rg.verify(path, reported)

    assert v["ok"] is False
    assert v[field] if field != "commits" else len(v["commits"]) == 2


def test_no_asr_dev_or_excluded_recording_is_among_the_expected_ones(reported):
    inputs = p3.load_inputs()
    assert not any(int(r["asr_dev"]) for r in reported) and not {r["recording_id"] for r in reported} & inputs["excluded"]
    assert len(reported) == 5756


# -------------------------------------------------------------------------------------------------- the app worktree
def test_the_app_worktree_must_be_at_the_pinned_commit_and_clean(monkeypatch):
    def fake_run(head, dirty):
        def run(cmd, **kw):
            return SimpleNamespace(stdout=head if "rev-parse" in cmd else dirty)
        return run

    monkeypatch.setattr(rg.subprocess, "run", fake_run(rg.APP_COMMIT + "\n", ""))
    assert rg.check_app_root(Path(".")) == rg.APP_COMMIT
    monkeypatch.setattr(rg.subprocess, "run", fake_run("a" * 40 + "\n", ""))
    with pytest.raises(rg.Stop, match="not at"):
        rg.check_app_root(Path("."))
    monkeypatch.setattr(rg.subprocess, "run", fake_run(rg.APP_COMMIT + "\n", " M config.py\n"))
    with pytest.raises(rg.Stop, match="uncommitted"):
        rg.check_app_root(Path("."))


# ------------------------------------------------------------------------------------------------------- one recording
class FakeExtract:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def extract_audio(self, path, output_folder):
        self.calls.append(path)
        if not self.ok:
            return {"success": False, "error": "ffmpeg said no"}
        out = Path(output_folder) / (Path(path).stem + ".mp3")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp3")
        return {"success": True, "audio_path": str(out)}


class FakeTranscriber:
    calls = []

    @staticmethod
    def transcribe_audio(path, output_folder, language):
        FakeTranscriber.calls.append((path, language))
        Path(output_folder).mkdir(parents=True, exist_ok=True)
        (Path(output_folder) / (Path(path).stem + ".txt")).write_text("t", encoding="utf-8")
        return {"success": True, "transcript": "এক দুই", "asr_segments": [{"start": 0.0, "end": 1.23456, "text": "এক দুই"}]}

    @staticmethod
    def _load_whisper():
        return object()

    @staticmethod
    def detect_language(model, audio):
        return "bn", 0.87654


FAKE_WHISPER = SimpleNamespace(load_audio=lambda path: np.zeros(16000, dtype="float32"))
ROW = {"recording_id": "muse_9999_x1", "dataset": "banglamuse", "duration_s": "2.5"}


def test_one_recording_goes_through_the_apps_functions_with_the_manual_bangla_choice(tmp_path):
    ex_ = FakeExtract()
    FakeTranscriber.calls = []

    rec = rg.transcribe_one(ex_, FakeTranscriber, FAKE_WHISPER, tmp_path, ROW, b"bytes", ".ogg")

    assert rec["error"] is None and rec["transcript"] == "এক দুই" and rec["empty"] is False and rec["n_segments"] == 1
    assert rec["asr_segments"] == [{"start": 0.0, "end": 1.235, "text": "এক দুই"}]
    assert (rec["detected_language"], rec["detected_probability"]) == ("bn", 0.8765) and rec["audio_seconds"] == 2.5
    assert FakeTranscriber.calls == [(str(tmp_path / "audios" / "muse_9999_x1.mp3"), "bn")]
    assert ex_.calls == [str(tmp_path / "source" / "muse_9999_x1.ogg")]                 # the original extension is kept
    assert not list((tmp_path / "source").iterdir()) and not list((tmp_path / "audios").iterdir()) and not list((tmp_path / "transcripts").iterdir())


def test_a_failure_is_recorded_not_raised_and_still_cleaned_up(tmp_path):
    rec = rg.transcribe_one(FakeExtract(ok=False), FakeTranscriber, FAKE_WHISPER, tmp_path, ROW, b"bytes", ".mp3")

    assert rec["error"].startswith("RuntimeError: audio extraction failed") and "transcript" not in rec
    assert not list((tmp_path / "source").iterdir())


# ------------------------------------------------------------------------------------------------------------ sources
def test_banglamuse_sources_are_checked_against_the_manifest_hash(tmp_path, monkeypatch):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("Voice/a.mp3", b"audio-a")
    monkeypatch.setattr(rg, "BM_ZIP", z)
    monkeypatch.setattr(rg, "BM_ZIP_SHA256", hashlib.sha256(z.read_bytes()).hexdigest())
    good = {"recording_id": "muse_1", "source_path": "Voice/a.mp3", "source_sha256": hashlib.sha256(b"audio-a").hexdigest()}

    assert [(r["recording_id"], data, ext) for r, data, ext in rg.banglamuse_items([good], set())] == [("muse_1", b"audio-a", ".mp3")]
    with pytest.raises(rg.Stop, match="do not match"):
        list(rg.banglamuse_items([dict(good, source_sha256="0" * 64)], set()))
    monkeypatch.setattr(rg, "BM_ZIP_SHA256", "0" * 64)
    with pytest.raises(rg.Stop, match="archive"):
        list(rg.banglamuse_items([good], set()))


def test_all_five_sib_shards_are_named_and_a_missing_one_stops_the_run(monkeypatch):
    assert len(rg.SIB_SHARDS) == 5 and sum("validation" in s for s in rg.SIB_SHARDS) == 1

    def boom(*a, **k):
        raise OSError("not cached")

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", boom)
    with pytest.raises(rg.Stop, match="not in the local cache"):
        rg.sib_shard_paths()


# --------------------------------------------------------------------------------------------- the fold-model export
def tiny_dataset(n=100):
    rng = np.random.default_rng(5)
    sents = []
    for i in range(n):
        label = "x" if i % 2 == 0 else "y"
        text = "".join(rng.choice(list("abcdef"), size=int(rng.integers(10, 28))))
        text = text[:3] + ("zz" if label == "x" else "") + text[3:]
        sents.append({"sentence_id": f"s{i}", "reference": text, "label": label, "fold": str(i % 5), "group_id": f"g{i}", "asr_dev": 0})
    return sents


RUN = {"name": "tiny/primary_folds", "dataset": "tiny", "run": "primary_folds", "fold_key": "fold", "group_key": "group_id"}


@pytest.fixture(scope="module")
def tiny_folds():
    p3_cnn.set_cpu_determinism()
    return ex.train_folds(tiny_dataset(), RUN, ["x", "y"])


def frozen_from(folds, sents, hyps):
    """The rows a P3 run would have written for these fold models (same formatting as p3_output.cnn_seed_rows)."""
    labels = ["x", "y"]
    out = {}
    recs = [{"recording_id": f"r{s['sentence_id']}", "sentence_id": s["sentence_id"]} for s in sents]
    sent_fold = {s["sentence_id"]: s["fold"] for s in sents}
    for fold in folds:
        rr = [r for r in recs if sent_fold[r["sentence_id"]] == fold["fold"]]
        conds = {"gold": [p3.norm(next(s["reference"] for s in sents if s["sentence_id"] == r["sentence_id"])) for r in rr]}
        conds.update({n: [p3.norm(h[r["recording_id"]]) for r in rr] for n, h in hyps.items()})
        for cond, texts in conds.items():
            mean, seeds, trunc = ex.predict_texts(fold, texts)
            for r, m, sd, tr in zip(rr, mean, seeds, trunc):
                out[(r["recording_id"], cond)] = {"seed_labels": "|".join(labels[i] for i in sd), "averaged_label": labels[int(np.argmax(m))],
                                                 "averaged_probs": ";".join(f"{p:.4f}" for p in m), "truncated": str(int(tr))}
    return out, recs


def test_five_folds_of_three_seeds_are_kept_with_their_own_vocabulary(tiny_folds):
    assert [f["fold"] for f in tiny_folds] == ["0", "1", "2", "3", "4"]
    assert all(set(f["models"]) == set(p3_cnn.SEEDS) and f["max_length"] % 16 == 0 and f["vocab"] for f in tiny_folds)


def test_retraining_gives_bit_identical_networks(tiny_folds):
    again = ex.train_folds(tiny_dataset(), RUN, ["x", "y"])
    for a, b in zip(tiny_folds, again):
        for seed in p3_cnn.SEEDS:
            for k, v in a["models"][seed]["model"].state_dict().items():
                assert np.array_equal(v.numpy(), b["models"][seed]["model"].state_dict()[k].numpy())


def test_the_check_passes_for_identical_rows_and_catches_each_kind_of_difference(tiny_folds):
    sents = tiny_dataset()
    hyps = {"sysA": {f"r{s['sentence_id']}": s["reference"][::-1] for s in sents}}
    frozen, recs = frozen_from(tiny_folds, sents, hyps)
    inputs = {"sentences": {"tiny": sents}, "reported": [dict(r, dataset="tiny") for r in recs]}

    ok = ex.check_against_frozen(tiny_folds, RUN, ["x", "y"], inputs, hyps, frozen)
    assert ok["identical"] and ok["rows_compared"] == ok["rows_in_frozen_file"] == len(sents) * 2

    key = next(iter(frozen))
    changed = {**frozen, key: dict(frozen[key], averaged_probs="0.5000;0.5000")}
    assert ex.check_against_frozen(tiny_folds, RUN, ["x", "y"], inputs, hyps, changed)["mismatches"] == 1
    flipped = {**frozen, key: dict(frozen[key], seed_labels="x|x|x" if frozen[key]["seed_labels"] != "x|x|x" else "y|y|y")}
    assert ex.check_against_frozen(tiny_folds, RUN, ["x", "y"], inputs, hyps, flipped)["mismatches"] == 1
    missing = {k: v for k, v in frozen.items() if k != key}
    result = ex.check_against_frozen(tiny_folds, RUN, ["x", "y"], inputs, hyps, missing)
    assert result["mismatches"] == 1 and not result["identical"]


def test_the_bundle_has_the_layout_of_an_app_model_folder(tiny_folds, tmp_path):
    files = ex.write_bundle(tiny_folds, "sentiment", ["x", "y"], RUN, tmp_path)

    d = tmp_path / "sentiment" / "fold2"
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    chars = json.loads((d / "vocab.json").read_text(encoding="utf-8"))["chars"]
    assert sorted(p.name for p in d.iterdir()) == ["config.json", "seed11.pt", "seed23.pt", "seed37.pt", "vocab.json"]
    assert cfg["seeds"] == [11, 23, 37] and cfg["labels"] == ["x", "y"] and cfg["max_length"] == tiny_folds[2]["max_length"] and cfg["licence"] == "CC BY 4.0"
    assert {c: i + 2 for i, c in enumerate(chars)} == tiny_folds[2]["vocab"]
    assert len(files) == 5 * 5 and all(re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) for f in files)


def test_the_frozen_p3_file_has_the_rows_the_check_expects():
    assert ex.FROZEN_CSV == p3.OUT / "p3_cnn_seed_predictions.csv"
    for run, rows in (("banglamuse/primary_folds", 3752 * 6), ("sib_fleurs_bn/primary_folds", 2004 * 6)):
        spec = ex.run_spec(run)
        frozen = ex.frozen_rows(ex.FROZEN_CSV, spec["dataset"], spec["run"])
        assert len(frozen) == rows
        assert {c for _, c in frozen} == {"gold"} | {s["key"] for s in p3.SYSTEMS}


# ---------------------------------------------------------------------------------- note 3: confirmed app errors
def test_an_error_record_passes_the_gate_only_when_a_retry_confirmed_the_same_error(tmp_path, reported):
    path, conf = tmp_path / "h.jsonl", tmp_path / "confirmed.json"
    recs = [fake_record(r) for r in reported]
    recs[7] = dict(recs[7], error="RuntimeError: transcription failed: boom")
    write_jsonl(path, recs)

    assert rg.verify(path, reported, conf)["ok"] is False and rg.verify(path, reported, conf)["unconfirmed_errors"] == 1
    conf.write_text(json.dumps({recs[7]["recording_id"]: {"error": "RuntimeError: transcription failed: boom"}}), encoding="utf-8")
    v = rg.verify(path, reported, conf)
    assert v["ok"] is True and v["with_error"] == 1 and v["unconfirmed_errors"] == 0
    conf.write_text(json.dumps({recs[7]["recording_id"]: {"error": "RuntimeError: a different error"}}), encoding="utf-8")
    assert rg.verify(path, reported, conf)["ok"] is False


def test_confirming_errors_needs_the_same_error_text_and_commit_from_the_retry(tmp_path):
    main, retry, out = tmp_path / "m.jsonl", tmp_path / "r.jsonl", tmp_path / "c.json"
    bad = {"recording_id": "muse_1", "error": "RuntimeError: x", "app_commit": rg.APP_COMMIT, "audio_seconds": 3.0}
    write_jsonl(main, [{"recording_id": "muse_0", "error": None}, bad])

    write_jsonl(retry, [dict(bad)])
    assert list(rg.confirm_errors(main, retry, out)) == ["muse_1"] and json.loads(out.read_text(encoding="utf-8"))["muse_1"]["retry_error"] == "RuntimeError: x"
    for changed in (dict(bad, error="RuntimeError: y"), dict(bad, error=None), dict(bad, app_commit="0" * 40)):
        write_jsonl(retry, [changed])
        with pytest.raises(rg.Stop, match="not reproduced"):
            rg.confirm_errors(main, retry, out)
    write_jsonl(retry, [])
    with pytest.raises(rg.Stop, match="not reproduced"):
        rg.confirm_errors(main, retry, out)


def test_the_real_run_has_exactly_one_confirmed_app_error_and_it_is_the_quiet_clip():
    confirmed = json.loads(rg.CONFIRMED.read_text(encoding="utf-8"))

    assert list(confirmed) == ["muse_0792_m2"] and "Kernel size can't be greater than actual input size" in confirmed["muse_0792_m2"]["error"]
    assert confirmed["muse_0792_m2"]["error"] == confirmed["muse_0792_m2"]["retry_error"] and confirmed["muse_0792_m2"]["app_commit"] == rg.APP_COMMIT


def test_spec_note_3_states_the_handling_before_any_calibration_number():
    note = " ".join(SPEC[SPEC.index("### Note 3, 19 November 2026"):].split())          # line breaks in the markdown do not matter
    for phrase in ("kept as recorded", "exactly like an empty transcript", "confirmed by a retry", "reported, not fixed", "before any calibration number exists"):
        assert phrase.lower() in note.lower(), phrase
