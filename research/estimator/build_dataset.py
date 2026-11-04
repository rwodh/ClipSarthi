"""
research/estimator/build_dataset.py

Pilot / dataset extractor for the transcript-quality-estimator study.
Runs Whisper over the locally cached FLEURS Bengali test Parquet (never
downloads) and writes one JSON line per clip: hypothesis, references, Whisper
segment signals, script ratios, WER/CER (raw and normalized), timing.

Decoding is production-equivalent by default: no forced language, default
temperature, no word timestamps. Resumable. Research-only; touches no
production code.
"""

import argparse
import hashlib
import io
import json
import re
import statistics
import sys
import time
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

import jiwer
import pyarrow.parquet as pq
import soundfile as sf
import whisper
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

REPO_ID = "google/fleurs"
CONFIG = "bn_in"
SPLIT = "test"
PARQUET_NAME = f"parquet-data/{CONFIG}/{SPLIT}-00000-of-00001.parquet"
SAMPLE_RATE = 16000
THRESHOLDS = (0.20, 0.30, 0.40, 0.50)

warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")


# ---- text helpers ------------------------------------------------------
def normalize(text):
    """NFC, lowercase, drop Unicode punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(ch for ch in text if not unicodedata.category(ch).startswith("P"))
    return " ".join(text.split())


def script_ratio(text):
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
    total = sum(counts.values())
    keys = ("bengali", "latin", "arabic", "other")
    return {k: (round(counts[k] / total, 4) if total else 0.0) for k in keys}


def dominant_script(ratio):
    if not any(ratio.values()):
        return "none"
    top = max(ratio, key=lambda k: ratio[k])
    return top if ratio[top] > 0.5 else "mixed"


def error_rates(reference, hypothesis):
    """(wer, cer). None if reference empty; 1.0/1.0 if hypothesis empty."""
    if not reference.strip():
        return None, None
    if not hypothesis.strip():
        return 1.0, 1.0
    return jiwer.wer(reference, hypothesis), jiwer.cer(reference, hypothesis)


# ---- baseline comparison ----------------------------------------------
def load_baseline(path):
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"Baseline file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"Baseline file unreadable: {p}: {e}") from e
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, list) or not results:
        raise SystemExit("Baseline format mismatch: expected a dict with a non-empty 'results' list.")
    by_index = {}
    for r in results:
        missing = {"clip_id", "hypothesis_text", "reference_text"} - set(r)
        if missing:
            raise SystemExit(f"Baseline format mismatch: result missing keys {sorted(missing)}.")
        m = re.fullmatch(r"cv_bn_(\d+)", r["clip_id"])
        if not m:
            raise SystemExit(f"Baseline format mismatch: unexpected clip_id {r['clip_id']!r}.")
        idx = int(m.group(1))
        if idx in by_index:
            raise SystemExit(f"Baseline format mismatch: duplicate clip_id {r['clip_id']!r}.")
        by_index[idx] = r
    return by_index


def compare_with_baseline(rows, baseline, stable):
    print("\n--- Baseline comparison (exact hypothesis match, reference match) ---")
    hyp_ok = {}
    for r in sorted(rows, key=lambda x: x["row_index"]):
        b = baseline.get(r["row_index"])
        if b is None:
            continue
        hyp_match = r["hypothesis"].strip() == b["hypothesis_text"].strip()
        ref_match = r["reference_raw"] == b["reference_text"]
        hyp_ok[r["row_index"]] = hyp_match
        print(f"row {r['row_index']:3d}: hyp_match={hyp_match!s:5} ref_match={ref_match!s:5} "
              f"cer_raw ours={r['cer_raw']} baseline={b.get('cer')}")
    if hyp_ok:
        print(f"hypothesis exact matches: {sum(hyp_ok.values())}/{len(hyp_ok)}")
    if stable:
        in_scope = [i for i in stable if i in hyp_ok]
        print(f"stable-set matches {in_scope}: {sum(hyp_ok[i] for i in in_scope)}/{len(in_scope)}")


# ---- file helpers ------------------------------------------------------
def read_rows(path):
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"WARNING: skipping unparsable line {n} in {path}")
    return rows


def ensure_trailing_newline(path):
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            last = f.read(1)
        if last != b"\n":
            with open(path, "ab") as f:
                f.write(b"\n")


def iter_rows(pf, limit):
    index = 0
    for batch in pf.iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if index >= limit:
                return
            yield index, row
            index += 1


# ---- summary -----------------------------------------------------------
def summarize(rows, total_rows, model_load_s):
    print("\n" + "=" * 70)
    print(f"PILOT SUMMARY  (rows in file: {len(rows)}, split size: {total_rows})")
    print("=" * 70)
    if not rows:
        return
    times = [r["transcribe_s"] for r in rows]
    mean_t, med_t = statistics.fmean(times), statistics.median(times)
    print(f"transcribe s/clip: mean {mean_t:.1f}  median {med_t:.1f}  max {max(times):.1f}")
    print(f"projected full split ({total_rows} clips): mean-based "
          f"{mean_t * total_rows / 3600:.2f} h, median-based {med_t * total_rows / 3600:.2f} h "
          f"(excludes model load{'' if model_load_s is None else f', this run {model_load_s:.1f}s'})")
    print(f"detected language   : {dict(Counter(r['language'] for r in rows))}")
    print(f"hypothesis script   : {dict(Counter(dominant_script(r['script_ratio']) for r in rows))}")
    for key in ("cer_norm", "cer_raw"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        print(f"\nLabel table on {key} (reliable = CER <= t), n={len(vals)}:")
        for t in THRESHOLDS:
            pos = sum(v <= t for v in vals)
            neg = len(vals) - pos
            share = pos / len(vals) if vals else 0.0
            print(f"  t={t:.2f}: reliable {pos:3d} ({share:6.1%})  unreliable {neg:3d} ({1 - share:6.1%})")
        if vals:
            print(f"  min {min(vals):.3f}  median {statistics.median(vals):.3f}  max {max(vals):.3f}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--limit", type=int, default=None, help="process first N rows (default: all)")
    ap.add_argument("--model", default="base")
    ap.add_argument("--language", default=None, help="force language (default: auto-detect)")
    ap.add_argument("--word-timestamps", action="store_true")
    ap.add_argument("--compare-baseline", default=None, help="feasibility_summary JSON to compare against")
    ap.add_argument("--stable", default="", help="comma-separated row indices expected to match baseline")
    ap.add_argument("--check-baseline-only", action="store_true",
                    help="validate --compare-baseline file and exit (no Whisper)")
    args = ap.parse_args()

    baseline = load_baseline(args.compare_baseline) if args.compare_baseline else None
    stable = [int(x) for x in args.stable.split(",") if x.strip()]
    if args.check_baseline_only:
        if baseline is None:
            raise SystemExit("--check-baseline-only requires --compare-baseline.")
        print(f"Baseline OK: {len(baseline)} clips, indices {min(baseline)}..{max(baseline)}")
        return

    try:
        parquet_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=PARQUET_NAME,
            local_files_only=True,
        )
    except LocalEntryNotFoundError as e:
        raise SystemExit(
            f"Cached Parquet not found: {PARQUET_NAME}. Refusing to download."
        ) from e

    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    limit = min(args.limit, total_rows) if args.limit else total_rows

    decode_config = {
        "model": args.model,
        "language": args.language,
        "word_timestamps": bool(args.word_timestamps),
        "temperature": "default",
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_rows(out_path)
    for r in existing:
        if r.get("decode_config") != decode_config:
            raise SystemExit(f"{out_path} holds rows with a different decode_config; use a new --out.")
    done = {r["row_index"] for r in existing}
    todo = [i for i in range(limit) if i not in done]
    print(f"Rows: split={total_rows}, target={limit}, already done={len(done & set(range(limit)))}, to do={len(todo)}")

    model_load_s = None
    if todo:
        t0 = time.perf_counter()
        model = whisper.load_model(args.model)
        model_load_s = time.perf_counter() - t0
        ensure_trailing_newline(out_path)
        kwargs = {}
        if args.language:
            kwargs["language"] = args.language
        if args.word_timestamps:
            kwargs["word_timestamps"] = True

        with open(out_path, "a", encoding="utf-8", newline="\n") as out:
            for i, row in iter_rows(pf, limit):
                if i in done:
                    continue
                audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if sr != SAMPLE_RATE or audio.ndim != 1:
                    raise SystemExit(f"Row {i}: expected mono {SAMPLE_RATE} Hz audio, got sr={sr}, ndim={audio.ndim}.")

                t1 = time.perf_counter()
                result = model.transcribe(audio, **kwargs)
                took = time.perf_counter() - t1

                hypothesis = result["text"].strip()
                reference_raw = row.get("raw_transcription") or ""
                reference_norm = normalize(row.get("transcription") or reference_raw)
                hypothesis_norm = normalize(hypothesis)
                wer_raw, cer_raw = error_rates(reference_raw, hypothesis)
                wer_norm, cer_norm = error_rates(reference_norm, hypothesis_norm)

                segments = [{
                    "start": s["start"], "end": s["end"], "text": s["text"],
                    "temperature": s.get("temperature"),
                    "avg_logprob": s.get("avg_logprob"),
                    "compression_ratio": s.get("compression_ratio"),
                    "no_speech_prob": s.get("no_speech_prob"),
                    "n_tokens": len(s.get("tokens", [])),
                } for s in result.get("segments", [])]
                record = {
                    "row_index": i,
                    "clip_id": f"{CONFIG}_{SPLIT}_{i:04d}",
                    "fleurs_id": row.get("id"),
                    "group_id": hashlib.sha1(reference_norm.encode("utf-8")).hexdigest()[:12],
                    "reference_raw": reference_raw,
                    "reference_norm": reference_norm,
                    "hypothesis": hypothesis,
                    "language": result.get("language"),
                    "duration_s": round(len(audio) / SAMPLE_RATE, 3),
                    "segments": segments,
                    "wer_raw": wer_raw, "cer_raw": cer_raw,
                    "wer_norm": wer_norm, "cer_norm": cer_norm,
                    "script_ratio": script_ratio(hypothesis),
                    "whisper_model": args.model,
                    "whisper_version": getattr(whisper, "__version__", "unknown"),
                    "decode_config": decode_config,
                    "transcribe_s": round(took, 3),
                }
                if args.word_timestamps:
                    record["words"] = [
                        {"word": w.get("word"), "start": w.get("start"),
                         "end": w.get("end"), "probability": w.get("probability")}
                        for s in result.get("segments", []) for w in s.get("words", [])
                    ]
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                print(f"[{i + 1}/{limit}] {took:5.1f}s lang={record['language']} "
                      f"script={dominant_script(record['script_ratio'])} cer_norm={cer_norm}")

    rows = read_rows(out_path)
    summarize(rows, total_rows, model_load_s)
    if baseline is not None:
        compare_with_baseline(rows, baseline, stable)
    print(f"\nOutput: {out_path}")


if __name__ == "__main__":
    main()
