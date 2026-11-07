"""Deterministic LibriSpeech test-clean / test-other sample.

Reads the parquet files directly with pyarrow and decodes the FLAC bytes with
soundfile, so neither torchcodec nor FFmpeg is needed. The dataset revision is
pinned so reruns always use the same files. Audio is never written to the repo.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

REPO_ID = "openslr/librispeech_asr"
REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
FILES = {
    "test-clean": "clean/test/0000.parquet",
    "test-other": "other/test/0000.parquet",
}
REQUIRED_COLUMNS = ("id", "speaker_id", "text", "audio")
SAMPLE_RATE = 16000


def select_ids(ids, n: int) -> list[str]:
    """First n ids ordered by sha256(id) hex digest ascending (order-independent)."""
    ordered = sorted(set(map(str, ids)), key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    return ordered[:n]


def parquet_path(subset: str) -> str:
    """Local path of the pinned parquet file (downloads only if not cached and online)."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(REPO_ID, FILES[subset], repo_type="dataset", revision=REVISION)


def check_columns(subset: str) -> list[str]:
    import pyarrow.parquet as pq

    names = pq.ParquetFile(parquet_path(subset)).schema_arrow.names
    missing = [c for c in REQUIRED_COLUMNS if c not in names]
    if missing:
        raise RuntimeError(f"{subset}: missing columns {missing}; found {names}")
    return names


def load_subset(subset: str, n: int) -> list[dict]:
    """Return n deterministic utterances: metadata plus float32 mono 16 kHz audio."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf

    check_columns(subset)
    pf = pq.ParquetFile(parquet_path(subset))
    all_ids = pf.read(columns=["id"]).column("id").to_pylist()
    wanted = set(select_ids(all_ids, n))
    rows: dict[str, dict] = {}
    for batch in pf.iter_batches(batch_size=32, columns=list(REQUIRED_COLUMNS)):
        for r in batch.to_pylist():
            if str(r["id"]) not in wanted:
                continue
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1).astype(np.float32)
            if sr != SAMPLE_RATE:
                raise RuntimeError(f"{r['id']}: unexpected sample rate {sr}")
            rows[str(r["id"])] = {
                "utterance_id": str(r["id"]),
                "speaker_id": str(r["speaker_id"]),
                "subset": subset,
                "duration_s": len(audio) / sr,
                "reference": r["text"],
                "audio": audio,
            }
    # Return in the deterministic hash order.
    return [rows[i] for i in select_ids(wanted, n)]


def write_manifest(items: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("utterance_id", "speaker_id", "subset", "duration_s", "reference")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for it in items:
            rec = {k: it[k] for k in keys}
            rec["duration_s"] = round(rec["duration_s"], 4)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
