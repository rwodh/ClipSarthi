"""Turn the frozen manifest into 16 kHz mono FLAC files (runs on Kaggle).

Self-contained on purpose (no imports from the repository), so the file can be
attached to a Kaggle notebook on its own next to manifest.csv.

Every file is checked against the manifest while it is written:
  BanglaMUSE  the source bytes must have the SHA-256 recorded in the manifest
  SIB-Fleurs  the decoded length must equal the duration recorded in the manifest
A mismatch is an error, not a warning: the manifest is the frozen truth.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

TARGET_SR = 16000


def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_mono_16k(data: bytes):
    """Decode by content (not by file extension), downmix, resample to 16 kHz."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR, res_type="soxr_hq")
    return np.clip(audio, -1.0, 1.0), sr


def _write_flac(path: Path, audio) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, TARGET_SR, format="FLAC", subtype="PCM_16")


def materialise_banglamuse(rows: list[dict], zip_path, out_dir: Path) -> list[dict]:
    z = zipfile.ZipFile(zip_path)
    done = []
    for r in rows:
        data = z.read(r["source_path"])
        if hashlib.sha256(data).hexdigest() != r["source_sha256"]:
            raise RuntimeError(f"{r['recording_id']}: source bytes do not match the manifest hash")
        audio, sr = to_mono_16k(data)
        expected = float(r["duration_s"]) * TARGET_SR
        if abs(len(audio) - expected) > 0.01 * TARGET_SR + 0.001 * expected:
            raise RuntimeError(f"{r['recording_id']}: length {len(audio)} vs manifest {expected:.0f}")
        rel = f"audio/banglamuse/{r['recording_id']}.flac"
        _write_flac(out_dir / rel, audio)
        done.append({"recording_id": r["recording_id"], "audio_path": rel, "n_samples": len(audio),
                     "source_sample_rate": sr})
    return done


def iter_sib_audio(parquet_files):
    """Yield (index_id, filename, audio_bytes) for every recording in the files."""
    import pyarrow.parquet as pq

    for pf in parquet_files:
        for batch in pq.ParquetFile(pf).iter_batches(batch_size=8, columns=["index_id", "filename", "audio"]):
            for row in batch.to_pylist():
                for fn, a in zip(row["filename"], row["audio"]):
                    yield row["index_id"], fn, a["bytes"]


def materialise_sib(rows: list[dict], parquet_files, out_dir: Path) -> list[dict]:
    wanted = {}
    for r in rows:
        _, index_id, stem = r["recording_id"].split("_", 2)
        wanted[(int(index_id), stem)] = r
    done = []
    for index_id, fn, data in iter_sib_audio(parquet_files):
        r = wanted.pop((index_id, fn.rsplit(".", 1)[0]), None)
        if r is None:
            continue
        audio, sr = to_mono_16k(data)
        if len(audio) != round(float(r["duration_s"]) * TARGET_SR):
            raise RuntimeError(f"{r['recording_id']}: length {len(audio)} differs from the manifest")
        rel = f"audio/sib_fleurs_bn/{r['recording_id']}.flac"
        _write_flac(out_dir / rel, audio)
        done.append({"recording_id": r["recording_id"], "audio_path": rel, "n_samples": len(audio),
                     "source_sample_rate": sr})
    if wanted:
        missing = sorted(r["recording_id"] for r in wanted.values())
        raise RuntimeError(f"{len(missing)} SIB-Fleurs recordings not found in the parquet files: {missing[:5]}")
    return done


def run(manifest_csv, out_dir, muse_zip=None, sib_parquet_files=None) -> dict:
    """Materialise whichever datasets have a source given. Returns a summary and
    writes audio_index.csv and materialise_summary.json into out_dir."""
    out_dir = Path(out_dir)
    manifest = read_manifest(manifest_csv)
    done = []
    if muse_zip is not None:
        done += materialise_banglamuse([r for r in manifest if r["dataset"] == "banglamuse"], muse_zip, out_dir)
    if sib_parquet_files is not None:
        done += materialise_sib([r for r in manifest if r["dataset"] == "sib_fleurs_bn"],
                                sorted(map(str, sib_parquet_files)), out_dir)
    done.sort(key=lambda d: d["recording_id"])
    with open(out_dir / "audio_index.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["recording_id", "audio_path", "n_samples", "source_sample_rate"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(done)
    by = {}
    lookup = {r["recording_id"]: r["dataset"] for r in manifest}
    for d in done:
        s = by.setdefault(lookup[d["recording_id"]], {"recordings": 0, "samples": 0})
        s["recordings"] += 1
        s["samples"] += d["n_samples"]
    summary = {
        "manifest_sha256": hashlib.sha256(Path(manifest_csv).read_bytes()).hexdigest(),
        "manifest_rows": len(manifest), "materialised": len(done),
        "datasets": {k: {"recordings": v["recordings"], "hours": round(v["samples"] / TARGET_SR / 3600, 2)}
                     for k, v in sorted(by.items())},
        "complete": len(done) == len(manifest),
    }
    (out_dir / "materialise_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
