"""A6 amendment 1: the silencedetect pipeline for one candidate, in one fresh process (A6_DECISION.md section 8).

Per file: FFmpeg silencedetect (the one fixed step), segments of 1 to 15 s, each segment transcribed on its own by the candidate
(same model, float32, 4 threads, greedy, no timestamps). Seconds = FFmpeg + segmentation + the ASR of all segments; writing the
temporary WAV and reading the array are outside the timing, as audio reading is in section 3. Imports only numpy, torch,
transformers and psutil (through ``a6_worker``), so the peak working set is the ASR step's.

    python -m research.m2.a6_worker_seg BanglaASR --audio scratch/a6_audio --out scratch/a6_worker_seg_BanglaASR.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

from research.m2 import a6_segment as seg
from research.m2.a6_worker import BAND, CANDIDATES, SR, THREADS, peak_mb, snapshot


def build(cand: dict):
    import torch
    from transformers import pipeline

    path = snapshot(cand["repo"], cand["revision"])
    return pipeline("automatic-speech-recognition", model=path, device=-1, torch_dtype=torch.float32), path


def asr_segment(pipe, audio, cand: dict) -> str:
    import torch

    kwargs = {"return_timestamps": False}
    if cand["family"] == "whisper":
        kwargs["generate_kwargs"] = {"language": "bengali", "task": "transcribe", "num_beams": 1}
    else:
        kwargs = {}
    with torch.inference_mode():
        out = pipe({"raw": audio, "sampling_rate": SR}, **kwargs)
    return (out.get("text") or "").strip()


def process_file(pipe, audio, wav: Path, cand: dict) -> tuple[dict, float]:
    """One timed pass: silencedetect, segmentation, per-segment ASR. Returns (details, seconds)."""
    duration = len(audio) / SR
    t0 = time.perf_counter()
    log = seg.silencedetect_log(wav)
    ff = time.perf_counter() - t0
    segments, n_silences = seg.segments_from_log(log, duration)
    cues, empty = [], 0
    for a, b in segments:
        text = asr_segment(pipe, audio[int(round(a * SR)):int(round(b * SR))], cand)
        if text:
            cues.append({"start": a, "end": b, "text": text})
        else:
            empty += 1
    seconds = time.perf_counter() - t0
    return {"segments": [[a, b] for a, b in segments], "segments_ok": seg.segments_ok(segments, duration), "silences": n_silences,
            "empty_segments": empty, "ffmpeg_seconds": round(ff, 4), "cues": cues,
            "text": " ".join(c["text"] for c in cues)}, seconds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", choices=sorted(CANDIDATES))
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import numpy as np
    import soundfile as sf
    import torch
    import transformers

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    cand = CANDIDATES[args.candidate]
    audio_dir = Path(args.audio)
    index = json.loads((audio_dir / "audio_manifest.json").read_text(encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp(prefix="a6seg_"))
    res = {"candidate": args.candidate, "repo": cand["repo"], "revision": cand["revision"], "family": cand["family"], "source": "silencedetect",
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                        "numpy": np.__version__, "threads": THREADS, "dtype": "float32", "platform": platform.platform()},
           "settings": {"noise_db": seg.NOISE_DB, "min_silence_s": seg.MIN_SILENCE_S, "segment_s": [seg.MIN_SEGMENT_S, seg.MAX_SEGMENT_S],
                        "ffmpeg": " ".join(seg.ffmpeg_command("<file>.wav"))},
           "peaks_mb": {"after_imports": peak_mb()}, "files": [], "error": None}
    t0 = time.perf_counter()
    try:
        pipe, path = build(cand)
        res["load_seconds"] = round(time.perf_counter() - t0, 2)
        res["snapshot"] = Path(path).name
        res["peaks_mb"]["after_load"] = peak_mb()
        warm = np.load(audio_dir / f"{index['warmup']['recording_id']}.npy")
        sf.write(tmp / "warm.wav", warm, SR, subtype="PCM_16")
        process_file(pipe, warm, tmp / "warm.wav", cand)                           # untimed, never a result
        res["peaks_mb"]["after_warmup"] = peak_mb()
        for item in index["short"] + [index["long"]]:
            audio = np.load(audio_dir / f"{item['name']}.npy")
            wav = tmp / f"{item['name']}.wav"
            sf.write(wav, audio, SR, subtype="PCM_16")
            dur = len(audio) / SR
            row = {"name": item["name"], "audio_seconds": round(dur, 3), "error": None}
            try:
                det, sec = process_file(pipe, audio, wav, cand)
                runs = [sec]
                if BAND[0] <= sec / dur <= BAND[1]:
                    runs += [process_file(pipe, audio, wav, cand)[1] for _ in range(3)]
                row.update({"seconds": round(statistics.median(runs), 4), "runs_seconds": [round(x, 4) for x in runs],
                            "rtf": round(statistics.median(runs) / dur, 4), **det})
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"
            res["files"].append(row)
            if item["name"] == index["short"][-1]["name"]:
                res["peaks_mb"]["after_short_set"] = peak_mb()
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    res["peaks_mb"]["final"] = peak_mb()
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"candidate": args.candidate, "source": "silencedetect", "error": res["error"], "files": len(res["files"]), "peak_mb": res["peaks_mb"]}))
    return 0 if res["error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
