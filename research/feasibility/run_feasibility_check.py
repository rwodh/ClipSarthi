"""
research/feasibility/run_feasibility_check.py

Research-only feasibility check for the ClipSarthi ASR error-propagation study.
Does NOT touch production code. Answers exactly these questions:
  1. Does Whisper transcribe Bengali at all?
  2. Does word_timestamps=True actually return per-word data for Bengali?
  3. Is per-word confidence/probability present?
  4. Can WER be computed against a reference transcript?
  5. Can CER be computed?
  6. Are reference and hypothesis correctly paired (audit trail)?
"""

import csv
import io
import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
import whisper
import jiwer
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

# ---- Config -----------------------------------------------------------
N_SAMPLES = 15                     # keep small on purpose — this is a feasibility check
WHISPER_MODEL_SIZE = os.environ.get("FEAS_MODEL", "base")   # default matches production config.py
CV_DATASET = "google/fleurs"
CV_LANG = "bn_in"
CV_SPLIT = "test"

RESEARCH_DIR = Path(__file__).resolve().parent.parent   # .../research
AUDIO_CACHE_DIR = RESEARCH_DIR / "data" / "feasibility_samples"
OUTPUT_DIR = RESEARCH_DIR / "outputs"
OUTPUT_CSV = OUTPUT_DIR / f"feasibility_results_{WHISPER_MODEL_SIZE}.csv"
OUTPUT_JSON = OUTPUT_DIR / f"feasibility_summary_{WHISPER_MODEL_SIZE}.json"

AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_samples(n=N_SAMPLES):
    """
    Loads the first N Bengali FLEURS samples (audio + reference transcript)
    from the already-cached FLEURS test Parquet (local_files_only=True).
    Never downloads; raises RuntimeError if the file is not cached.
    """
    print(f"Loading {n} samples from cached {CV_DATASET} ({CV_LANG}, {CV_SPLIT}) ...")
    parquet_name = f"parquet-data/{CV_LANG}/{CV_SPLIT}-00000-of-00001.parquet"
    try:
        parquet_path = hf_hub_download(
            repo_id=CV_DATASET,
            repo_type="dataset",
            filename=parquet_name,
            local_files_only=True,
        )
    except LocalEntryNotFoundError as e:
        raise RuntimeError(
            f"Cached Parquet not found: {parquet_name}. Refusing to download."
        ) from e

    subset = []
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=n):
        subset.extend(batch.to_pylist())
        if len(subset) >= n:
            break
    subset = subset[:n]
    if len(subset) < n:
        raise RuntimeError(f"Parquet has only {len(subset)} rows; need {n}.")

    samples = []
    for i, row in enumerate(subset):
        clip_id = f"cv_bn_{i:03d}"
        audio_array, sampling_rate = sf.read(io.BytesIO(row["audio"]["bytes"]))
        reference_text = row["raw_transcription"]

        # Save audio locally as WAV so Whisper can load it like any other file,
        # and so there's a permanent, listenable copy for the pairing audit.
        wav_path = AUDIO_CACHE_DIR / f"{clip_id}.wav"
        sf.write(wav_path, audio_array, sampling_rate)

        samples.append({
            "clip_id": clip_id,
            "audio_path": str(wav_path),
            "reference_text": reference_text,
        })

    print(f"Cached {len(samples)} clips to {AUDIO_CACHE_DIR}")
    return samples


def transcribe_with_word_confidence(model, audio_path):
    """
    Runs Whisper with word_timestamps=True explicitly enabled — this flag
    is NOT set anywhere in the current production transcriber.py.
    """
    result = model.transcribe(audio_path, language="bn", word_timestamps=True)

    all_words = []
    for segment in result.get("segments", []):
        for word_info in segment.get("words", []):
            all_words.append(word_info)

    has_word_confidence = len(all_words) > 0 and all("probability" in w for w in all_words)

    return {
        "hypothesis_text": result["text"].strip(),
        "segments": result.get("segments", []),
        "words": all_words,
        "has_word_confidence": has_word_confidence,
    }


def compute_error_rates(reference_text, hypothesis_text):
    """Computes WER and CER via jiwer. Returns None if reference is empty."""
    if not reference_text.strip():
        return {"wer": None, "cer": None}
    wer = jiwer.wer(reference_text, hypothesis_text)
    cer = jiwer.cer(reference_text, hypothesis_text)
    return {"wer": wer, "cer": cer}


def main():
    print("=" * 70)
    print("ClipSarthi research feasibility check — Bengali ASR quality data")
    print("=" * 70)

    samples = load_samples()

    print(f"\nLoading Whisper '{WHISPER_MODEL_SIZE}' model (CPU) ...")
    model = whisper.load_model(WHISPER_MODEL_SIZE)

    results = []
    for sample in samples:
        print(f"\n--- {sample['clip_id']} ---")
        print(f"Reference : {sample['reference_text']}")

        transcription = transcribe_with_word_confidence(model, sample["audio_path"])
        print(f"Whisper   : {transcription['hypothesis_text']}")
        print(f"Word-level confidence present: {transcription['has_word_confidence']}")

        error_rates = compute_error_rates(sample["reference_text"], transcription["hypothesis_text"])
        print(f"WER: {error_rates['wer']}   CER: {error_rates['cer']}")

        results.append({
            "clip_id": sample["clip_id"],
            "audio_path": sample["audio_path"],
            "reference_text": sample["reference_text"],
            "hypothesis_text": transcription["hypothesis_text"],
            "wer": error_rates["wer"],
            "cer": error_rates["cer"],
            "num_words_returned": len(transcription["words"]),
            "has_word_confidence": transcription["has_word_confidence"],
            "example_word_entry": transcription["words"][0] if transcription["words"] else None,
        })

    # ---- CSV: quick spreadsheet inspection ----
    csv_fields = ["clip_id", "audio_path", "reference_text", "hypothesis_text",
                  "wer", "cer", "num_words_returned", "has_word_confidence"]
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in csv_fields})

    # ---- JSON: full detail including one raw word entry per clip ----
    valid_wers = [r["wer"] for r in results if r["wer"] is not None]
    valid_cers = [r["cer"] for r in results if r["cer"] is not None]

    summary = {
        "n_samples": len(results),
        "n_with_word_confidence": sum(r["has_word_confidence"] for r in results),
        "mean_wer": sum(valid_wers) / len(valid_wers) if valid_wers else None,
        "mean_cer": sum(valid_cers) / len(valid_cers) if valid_cers else None,
        "results": results,
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("FEASIBILITY SUMMARY")
    print("=" * 70)
    print(f"Samples processed             : {summary['n_samples']}")
    print(f"Samples with word confidence  : {summary['n_with_word_confidence']} / {summary['n_samples']}")
    print(f"Mean WER                      : {summary['mean_wer']}")
    print(f"Mean CER                      : {summary['mean_cer']}")
    print(f"\nFull results saved to:\n  {OUTPUT_CSV}\n  {OUTPUT_JSON}")
    print(f"Cached audio saved to:\n  {AUDIO_CACHE_DIR}")


if __name__ == "__main__":
    main()