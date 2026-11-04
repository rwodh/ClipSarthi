"""
research/estimator/audit_data.py

Phase 0 (read-only) audit of the locally cached FLEURS Bengali test Parquet.
No Whisper, no audio decoding, no network (local_files_only=True).
Writes research/outputs/estimator/data_audit.json
"""

import json
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

REPO_ID = "google/fleurs"
CONFIG = "bn_in"
SPLIT = "test"
PARQUET_NAME = f"parquet-data/{CONFIG}/{SPLIT}-00000-of-00001.parquet"
SAMPLE_RATE = 16000

RESEARCH_DIR = Path(__file__).resolve().parent.parent   # .../research
OUT_DIR = RESEARCH_DIR / "outputs" / "estimator"
OUT_JSON = OUT_DIR / "data_audit.json"


def normalize(text):
    """NFC, lowercase, drop Unicode punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
    return " ".join(text.split())


def script_counts(text):
    counts = Counter()
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if name.startswith("BENGALI"):
                counts["bengali"] += 1
            elif name.startswith("LATIN"):
                counts["latin"] += 1
            elif name.startswith("ARABIC"):
                counts["arabic"] += 1
            else:
                counts["other"] += 1
    return counts


def describe(values):
    if not values:
        return None
    values = sorted(values)
    p90 = values[min(len(values) - 1, int(0.9 * len(values)))]
    return {
        "n": len(values),
        "min": round(values[0], 3),
        "median": round(statistics.median(values), 3),
        "mean": round(statistics.fmean(values), 3),
        "p90": round(p90, 3),
        "max": round(values[-1], 3),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    try:
        path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=PARQUET_NAME,
            local_files_only=True,
        )
    except LocalEntryNotFoundError as e:
        raise SystemExit(
            f"Cached Parquet not found: {PARQUET_NAME}. Refusing to download."
        ) from e

    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    meta_cols = [n for n in names if n != "audio"]   # never load the audio column
    rows = pf.read(columns=meta_cols).to_pylist()
    n_rows = len(rows)

    raw_refs = [r.get("raw_transcription") or "" for r in rows]
    norm_src = [r.get("transcription") or r.get("raw_transcription") or "" for r in rows]
    norm_refs = [normalize(t) for t in norm_src]

    # --- groups / leakage ---
    group_sizes = Counter(t for t in norm_refs if t)
    multi = {k: v for k, v in group_sizes.items() if v > 1}
    rows_in_multi = sum(multi.values())
    ids = [r.get("id") for r in rows] if "id" in names else []

    # --- lengths / durations ---
    words = [len(t.split()) for t in norm_refs if t]
    chars = [len(t) for t in norm_refs if t]
    durations = (
        [r["num_samples"] / SAMPLE_RATE for r in rows if r.get("num_samples")]
        if "num_samples" in names else []
    )

    # --- scripts in references ---
    refs_with_latin = refs_with_digit = 0
    bengali_share = []
    for raw in raw_refs:
        c = script_counts(raw)
        total = sum(c.values())
        if c["latin"]:
            refs_with_latin += 1
        if any(ch.isascii() and ch.isdigit() for ch in raw):
            refs_with_digit += 1
        if total:
            bengali_share.append(c["bengali"] / total)

    mismatch = None
    if "transcription" in names:
        mismatch = sum(normalize(raw) != norm for raw, norm in zip(raw_refs, norm_refs))

    audit = {
        "parquet_path": str(path),
        "file_size_mb": round(Path(path).stat().st_size / 1e6, 1),
        "config": CONFIG,
        "split": SPLIT,
        "num_rows": n_rows,
        "num_row_groups": pf.metadata.num_row_groups,
        "rows_per_row_group": [pf.metadata.row_group(i).num_rows
                               for i in range(min(pf.metadata.num_row_groups, 10))],
        "columns": names,
        "audio_type": str(pf.schema_arrow.field("audio").type) if "audio" in names else None,
        "empty_raw_refs": sum(not t.strip() for t in raw_refs),
        "empty_norm_refs": sum(not t for t in norm_refs),
        "raw_vs_normalized_mismatch_rows": mismatch,
        "unique_ids": len(set(ids)) if ids else None,
        "unique_reference_groups": len(group_sizes),
        "groups_with_multiple_clips": len(multi),
        "max_group_size": max(group_sizes.values()) if group_sizes else 0,
        "rows_in_multi_clip_groups": rows_in_multi,
        "pct_rows_in_multi_clip_groups": round(100 * rows_in_multi / n_rows, 1) if n_rows else None,
        "reference_words": describe(words),
        "reference_chars": describe(chars),
        "duration_s": describe(durations),
        "total_hours": round(sum(durations) / 3600, 2) if durations else None,
        "gender_counts": dict(Counter(r.get("gender") for r in rows)) if "gender" in names else None,
        "lang_id_counts": dict(Counter(r.get("lang_id") for r in rows)) if "lang_id" in names else None,
        "refs_containing_latin_letters": refs_with_latin,
        "refs_containing_ascii_digits": refs_with_digit,
        "mean_bengali_char_share_in_refs": round(statistics.fmean(bengali_share), 3) if bengali_share else None,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("=" * 70)
    print("FLEURS bn_in test — cached Parquet audit (read-only)")
    print("=" * 70)
    for key in ("file_size_mb", "num_rows", "num_row_groups", "rows_per_row_group",
                "columns", "audio_type", "empty_raw_refs", "empty_norm_refs",
                "raw_vs_normalized_mismatch_rows", "unique_ids",
                "unique_reference_groups", "groups_with_multiple_clips", "max_group_size",
                "rows_in_multi_clip_groups", "pct_rows_in_multi_clip_groups",
                "reference_words", "reference_chars", "duration_s", "total_hours",
                "gender_counts", "lang_id_counts", "refs_containing_latin_letters",
                "refs_containing_ascii_digits", "mean_bengali_char_share_in_refs"):
        print(f"{key:36}: {audit[key]}")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
