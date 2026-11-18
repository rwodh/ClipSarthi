"""A7a section 5 and note 1: app-style XLS-R hypotheses for the 5,756 reported recordings.

The app's own code is run from a separate git worktree of ``product/m3-bangla-pathway`` checked out at APP_COMMIT. For every reported
recording the original source bytes are written to a temporary file with their own extension, converted to MP3 by the app's
``extract_audio`` (as for a user's video) and transcribed by ``transcribe_audio(mp3, language="bn")`` (the manual Bangla choice, so no
recording is lost to language detection). Whisper-base's detected language is recorded on the side, descriptive only.

    python -m research.m2.a7_regenerate --app-root scratch/a7_app            # the full run, resumable
    python -m research.m2.a7_regenerate --app-root scratch/a7_app --limit 6 --out scratch/a7_smoke.jsonl
    python -m research.m2.a7_regenerate --verify                              # the gate before calibration

Run with the offline prefix (A7_CALIBRATION.md note 1). Provenance of every source is checked against the frozen manifest.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from research.m2 import p3

ROOT = Path(__file__).resolve().parents[2]
APP_COMMIT = "262da2331640d3c96be5fae3de761b8a62299387"
OUT_DIR = ROOT / "research" / "outputs" / "m2" / "a7"
OUT = OUT_DIR / "app_hypotheses_xlsr.jsonl"
META = OUT_DIR / "app_hypotheses_meta.json"
CONFIRMED = OUT_DIR / "app_hypotheses_confirmed_errors.json"      # note 3: an error record counts only if a retry reproduced it
BM_ZIP = ROOT / "research" / "data" / "m2" / "raw" / "banglamuse" / "Multimodal_Dataset.zip"
BM_ZIP_SHA256 = "8d7ed63385ad1458f45078d10c1145e9a78221d92b98728a198123764477fee6"
SIB_REPO, SIB_REVISION = "WueNLP/sib-fleurs", "cca3194c3b179faec8b67a05d1a8d4ab47390e7a"
SIB_SHARDS = [f"data/ben_Beng/train-0000{i}-of-00003.parquet" for i in range(3)] + [
    "data/ben_Beng/validation-00000-of-00001.parquet", "data/ben_Beng/test-00000-of-00001.parquet"]
SCHEMA = 1
EXPECTED_RECORDINGS = 5756


class Stop(RuntimeError):
    """A stop condition of A7_CALIBRATION.md: nothing is reported past it."""


# ------------------------------------------------------------------------------------------------ provenance and resume
def app_commit_of(app_root: Path) -> tuple[str, bool]:
    """(HEAD hash, worktree is clean) of the app worktree."""
    head = subprocess.run(["git", "-C", str(app_root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(app_root), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    return head, not dirty


def check_app_root(app_root: Path) -> str:
    head, clean = app_commit_of(app_root)
    if head != APP_COMMIT:
        raise Stop(f"the app worktree is at {head}, not at {APP_COMMIT}")
    if not clean:
        raise Stop("the app worktree has uncommitted changes")
    return head


def load_done(path: Path) -> set[str]:
    """IDs of the records already written without an error. A torn last line (a killed run) is cut off the file first."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep != len(data):
        path.write_bytes(data[:keep])
    done = set()
    for line in data[:keep].decode("utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("error") is None:
                done.add(rec["recording_id"])
    return done


def read_records(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def confirm_errors(path: Path, retry_path: Path, out: Path = CONFIRMED) -> dict:
    """Note 3: every error record of ``path`` must be reproduced, with the same error text, by the retry in ``retry_path``. Writes ``out``."""
    retries = {r["recording_id"]: r for r in read_records(retry_path)}
    confirmed, unconfirmed = {}, []
    for r in read_records(path):
        if r.get("error") is None:
            continue
        again = retries.get(r["recording_id"])
        if again is not None and again.get("error") == r["error"] and again.get("app_commit") == r.get("app_commit"):
            confirmed[r["recording_id"]] = {"error": r["error"], "retry_error": again["error"], "app_commit": r["app_commit"], "audio_seconds": r["audio_seconds"]}
        else:
            unconfirmed.append(r["recording_id"])
    if unconfirmed:
        raise Stop(f"errors not reproduced by the retry: {unconfirmed}")
    out.write_text(json.dumps(confirmed, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return confirmed


def verify(path: Path = OUT, reported: list[dict] | None = None, confirmed_path: Path = CONFIRMED) -> dict:
    """The gate before calibration (notes 1 and 3): 5,756 of 5,756, none missing, duplicated or unexpected, one commit hash on every
    record, and every error record confirmed by a retry (the same error text)."""
    if reported is None:
        reported = p3.load_inputs()["reported"]
    confirmed = json.loads(confirmed_path.read_text(encoding="utf-8")) if confirmed_path.exists() else {}
    want = {r["recording_id"] for r in reported}
    recs = read_records(path) if path.exists() else []
    counts = collections.Counter(r["recording_id"] for r in recs)
    ids = set(counts)
    out = {"records": len(recs), "expected": len(want), "missing": len(want - ids), "unexpected": len(ids - want),
           "duplicates": sum(1 for c in counts.values() if c > 1), "with_error": sum(1 for r in recs if r.get("error") is not None),
           "unconfirmed_errors": sum(1 for r in recs if r.get("error") is not None and confirmed.get(r["recording_id"], {}).get("error") != r["error"]),
           "commits": sorted({r.get("app_commit") for r in recs}),
           "wrong_schema": sum(1 for r in recs if r.get("schema") != SCHEMA),
           "empty_transcripts": sum(1 for r in recs if r.get("empty"))}
    out["ok"] = (out["records"] == out["expected"] == len(ids) and not out["missing"] and not out["unexpected"] and not out["duplicates"]
                 and not out["unconfirmed_errors"] and not out["wrong_schema"] and out["commits"] == [APP_COMMIT])
    return out


# --------------------------------------------------------------------------------------------------------------- sources
def sib_shard_paths() -> list[str]:
    from huggingface_hub import hf_hub_download

    paths = []
    for name in SIB_SHARDS:
        try:
            paths.append(hf_hub_download(SIB_REPO, name, repo_type="dataset", revision=SIB_REVISION, local_files_only=True))
        except Exception as e:
            raise Stop(f"the SIB-Fleurs shard {name} is not in the local cache: {e}") from e
    return paths


def banglamuse_items(rows: list[dict], skip: set[str]):
    """(row, bytes, extension) in manifest order; the archive and every file are checked against the manifest hashes."""
    import zipfile

    if hashlib.sha256(BM_ZIP.read_bytes()).hexdigest() != BM_ZIP_SHA256:
        raise Stop("the BanglaMUSE archive does not match the frozen SHA-256")
    z = zipfile.ZipFile(BM_ZIP)
    for r in rows:
        if r["recording_id"] in skip:
            continue
        data = z.read(r["source_path"])
        if hashlib.sha256(data).hexdigest() != r["source_sha256"]:
            raise Stop(f"{r['recording_id']}: source bytes do not match the manifest hash")
        yield r, data, os.path.splitext(r["source_path"])[1] or ".mp3"


def sib_items(rows: list[dict], skip: set[str]):
    """(row, bytes, extension) in shard order; the decoded length of every file is checked against the manifest duration."""
    from research.m2 import materialise as mat

    wanted = {}
    for r in rows:
        if r["recording_id"] not in skip:
            _, index_id, stem = r["recording_id"].split("_", 2)
            wanted[(int(index_id), stem)] = r
    for index_id, fn, data in mat.iter_sib_audio(sib_shard_paths()):
        stem, _, ext = fn.rpartition(".")
        r = wanted.pop((index_id, stem), None)
        if r is None:
            continue
        audio, _ = mat.to_mono_16k(data)
        if len(audio) != round(float(r["duration_s"]) * mat.TARGET_SR):
            raise Stop(f"{r['recording_id']}: decoded length differs from the manifest")
        yield r, data, "." + (ext or "wav")
        if not wanted:                                              # everything asked for has been yielded: do not read the rest of the shards
            break
    if wanted:
        raise Stop(f"{len(wanted)} SIB-Fleurs recordings were not found in the shards, for example {sorted(r['recording_id'] for r in wanted.values())[:3]}")


# ------------------------------------------------------------------------------------------------------------ the app run
def load_app(app_root: Path, work: Path):
    """Import the app from its worktree with every output folder redirected into ``work``. Returns the modules the run needs."""
    import importlib

    for name in ("config", "utils", "core", "transcription", "nlp", "subtitle", "ui"):          # nothing of the app may be imported yet
        if name in sys.modules:
            raise Stop(f"{name} was imported before the app worktree was put on the path")
    os.chdir(app_root)
    sys.path.insert(0, str(app_root))
    config = importlib.import_module("config")
    if not Path(config.__file__).resolve().is_relative_to(app_root.resolve()):
        raise Stop(f"config was imported from {config.__file__}, not from the app worktree")
    work.mkdir(parents=True, exist_ok=True)
    config.TEMP_DIR = work / "temp"
    for attr, sub in (("OUTPUTS_VIDEO", "videos"), ("OUTPUTS_AUDIO", "audios"), ("OUTPUTS_TRANS", "transcripts"), ("OUTPUTS_SUMM", "summaries"), ("OUTPUTS_SUBS", "subtitles")):
        setattr(config, attr, work / sub)
    extract = importlib.import_module("utils.audio_extractor")
    transcriber = importlib.import_module("transcription.transcriber")
    return config, extract, transcriber


def transcribe_one(extract, transcriber, whisper, work: Path, row: dict, data: bytes, ext: str) -> dict:
    """The app's path for one recording. Returns the record without the commit hash and timestamp."""
    rid = row["recording_id"]
    src = work / "source" / f"{rid}{ext}"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(data)
    mp3 = None
    rec = {"schema": SCHEMA, "recording_id": rid, "dataset": row["dataset"], "audio_seconds": float(row["duration_s"]), "error": None}
    try:
        got = extract.extract_audio(str(src), output_folder=str(work / "audios"))
        if not got["success"]:
            raise RuntimeError(f"audio extraction failed: {got.get('error', '')[:200]}")
        mp3 = got["audio_path"]
        t0 = time.perf_counter()
        res = transcriber.transcribe_audio(mp3, output_folder=str(work / "transcripts"), language="bn")
        seconds = time.perf_counter() - t0
        if not res["success"]:
            raise RuntimeError(f"transcription failed: {res.get('error', '')[:200]}")
        segs = [{"start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"]} for s in res["asr_segments"]]
        code, prob = transcriber.detect_language(transcriber._load_whisper(), whisper.load_audio(mp3))
        rec.update({"transcript": res["transcript"], "asr_segments": segs, "n_segments": len(segs), "empty": not res["transcript"].strip(),
                    "seconds": round(seconds, 3), "detected_language": code, "detected_probability": round(prob, 4)})
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    finally:
        for p in (src, mp3, work / "transcripts" / f"{rid}.txt"):
            if p:
                try:
                    os.remove(p)
                except OSError:
                    pass
    return rec


def run(app_root: Path, out: Path, limit: int | None, work: Path, only: list[str] | None = None) -> dict:
    t_start = time.time()
    commit = check_app_root(app_root)
    inputs = p3.load_inputs()
    reported = inputs["reported"]
    if only:                                                        # a retry of named recordings (note 3), written to another file
        reported = [r for r in reported if r["recording_id"] in set(only)]
        if len(reported) != len(set(only)):
            raise Stop(f"unknown recording IDs in --only: {sorted(set(only) - {r['recording_id'] for r in reported})}")
    if limit:                                                       # a small smoke run: the first recordings of each dataset
        reported = [r for r in reported if r["dataset"] == p3.BM][: limit // 2] + [r for r in reported if r["dataset"] == p3.SIB][: limit - limit // 2]
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    todo = [r for r in reported if r["recording_id"] not in done]
    print(f"{len(reported)} recordings, {len(done)} already done, {len(todo)} to do; app commit {commit[:12]}", flush=True)

    import whisper
    sys.path.insert(0, str(ROOT))
    config, extract, transcriber = load_app(app_root, work)
    import torch

    meta = {"app_commit": commit, "script": "research/m2/a7_regenerate.py", "python": platform.python_version(), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(), "platform": platform.platform(), "processor": platform.processor(),
            "offline": {k: os.environ.get(k) for k in ("UV_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")},
            "asr_model": {"repo": config.BANGLA_ASR_REPO, "revision": config.BANGLA_ASR_REVISION}, "banglamuse_archive_sha256": BM_ZIP_SHA256,
            "sib_fleurs": {"repo": SIB_REPO, "revision": SIB_REVISION}, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
            "recordings_expected": len(reported)}
    if not limit and not only:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        META.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    bm_rows = [r for r in todo if r["dataset"] == p3.BM]
    sib_rows = [r for r in todo if r["dataset"] == p3.SIB]
    n_done, errors, audio_done = 0, 0, 0.0
    t0 = time.time()
    with open(out, "ab") as f:
        for source in (banglamuse_items(bm_rows, set()) if bm_rows else (), sib_items(sib_rows, set()) if sib_rows else ()):
            for row, data, ext in source:
                rec = transcribe_one(extract, transcriber, whisper, work, row, data, ext)
                rec["app_commit"] = commit
                rec["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                f.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                f.flush()
                n_done += 1
                audio_done += rec["audio_seconds"]
                errors += rec["error"] is not None
                if n_done % 50 == 0 or n_done == len(todo):
                    rate = audio_done / max(time.time() - t0, 1e-9)
                    left = (sum(float(r["duration_s"]) for r in todo) - audio_done) / max(rate, 1e-9)
                    print(f"{n_done}/{len(todo)} done, {errors} errors, {rate:.1f} s of audio per s, about {left / 3600:.1f} h left", flush=True)
    return {"written": n_done, "errors": errors, "seconds": round(time.time() - t_start)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--app-root", default=str(ROOT / "scratch" / "a7_app"))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--work", default=str(ROOT / "scratch" / "a7_work"))
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--only", nargs="+", help="retry only these recording IDs (use a separate --out file)")
    ap.add_argument("--confirm-errors", metavar="RETRY_FILE", help="write the confirmed-errors file from a retry run (note 3)")
    args = ap.parse_args(argv)
    try:
        if args.confirm_errors:
            print(json.dumps(confirm_errors(Path(args.out), Path(args.confirm_errors)), indent=1, ensure_ascii=False))
            return 0
        if args.verify:
            v = verify(Path(args.out))
            print(json.dumps(v, indent=1))
            return 0 if v["ok"] else 2
        # every path is made absolute now: the run changes into the app worktree
        print(json.dumps(run(Path(args.app_root).resolve(), Path(args.out).resolve(), args.limit, Path(args.work).resolve(), args.only)))
    except Stop as e:
        print(f"STOP (A7_CALIBRATION.md): {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
