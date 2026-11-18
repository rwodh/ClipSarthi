"""A6 measurement worker: one candidate, one fresh process (A6_DECISION.md section 3).

Imports only numpy, torch and transformers (and psutil for the peak), so that the peak working set it reports is the ASR
step's and not the study's. Reads the prepared 16 kHz mono float32 arrays, runs the transformers ASR pipeline, and writes
raw outputs and measurements as JSON. All judgement (the five criteria) is done afterwards in ``a6.py``.

    python -m research.m2.a6_worker BanglaASR --audio scratch/a6_audio --out scratch/a6_worker_BanglaASR.json
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

SR = 16000
THREADS = 4
CANDIDATES = {
    "BanglaASR": {"repo": "bangla-speech-processing/BanglaASR", "revision": "89c3a1b9585be48d9527cd8964c150fe2eebdbaa", "family": "whisper"},
    "xls-r-300m-bengali": {"repo": "arijitx/wav2vec2-xls-r-300m-bengali", "revision": "45ed7c704f276acb9ed6ef234b66e67a1a2cb864", "family": "ctc"},
}
BAND = (0.9, 1.1)                         # a recording whose RTF lands here is run three times more; the median of four is used
CHUNK_S, STRIDE_S = 30, 5


def peak_mb() -> float:
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)


def snapshot(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, revision=revision, local_files_only=True)


def build_pipeline(cand: dict):
    import torch
    from transformers import pipeline

    path = snapshot(cand["repo"], cand["revision"])
    kwargs = dict(task="automatic-speech-recognition", model=path, device=-1, torch_dtype=torch.float32,
                  chunk_length_s=CHUNK_S, stride_length_s=STRIDE_S)
    return pipeline(**kwargs), path


def call_kwargs(cand: dict) -> dict:
    if cand["family"] == "whisper":
        return {"return_timestamps": True, "generate_kwargs": {"language": "bengali", "task": "transcribe", "num_beams": 1}}
    return {"return_timestamps": "word"}


def transcribe(pipe, audio, cand: dict) -> tuple[dict, float]:
    import torch
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = pipe({"raw": audio, "sampling_rate": SR}, **call_kwargs(cand))
    return out, time.perf_counter() - t0


def jsonable(out: dict) -> dict:
    chunks = []
    for c in out.get("chunks") or []:
        ts = c.get("timestamp")
        chunks.append({"text": c.get("text"), "timestamp": None if ts is None else [None if x is None else float(x) for x in ts]})
    return {"text": (out.get("text") or "").strip(), "chunks": chunks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", choices=sorted(CANDIDATES))
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import numpy as np
    import torch
    import transformers

    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    cand = CANDIDATES[args.candidate]
    audio_dir = Path(args.audio)
    index = json.loads((audio_dir / "audio_manifest.json").read_text(encoding="utf-8"))
    load = lambda name: np.load(audio_dir / f"{name}.npy")                            # noqa: E731
    res = {"candidate": args.candidate, "repo": cand["repo"], "revision": cand["revision"], "family": cand["family"],
           "versions": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                        "numpy": np.__version__, "threads": THREADS, "dtype": "float32", "platform": platform.platform(),
                        "processor": platform.processor()},
           "settings": {"chunk_length_s": CHUNK_S, "stride_length_s": STRIDE_S, "call": call_kwargs(cand)},
           "peaks_mb": {"after_imports": peak_mb()}, "files": [], "error": None}
    t0 = time.perf_counter()
    try:
        pipe, path = build_pipeline(cand)
        res["load_seconds"] = round(time.perf_counter() - t0, 2)
        res["snapshot"] = Path(path).name
        res["peaks_mb"]["after_load"] = peak_mb()
        warm = load(index["warmup"]["recording_id"])
        transcribe(pipe, warm, cand)                                                  # untimed, never a result
        res["peaks_mb"]["after_warmup"] = peak_mb()
        for item in index["short"] + [index["long"]]:
            audio = load(item["name"])
            dur = len(audio) / SR
            row = {"name": item["name"], "audio_seconds": round(dur, 3), "error": None}
            try:
                out, sec = transcribe(pipe, audio, cand)
                runs = [sec]
                if BAND[0] <= sec / dur <= BAND[1]:
                    for _ in range(3):
                        runs.append(transcribe(pipe, audio, cand)[1])
                row.update({"seconds": round(statistics.median(runs), 4), "runs_seconds": [round(x, 4) for x in runs],
                            "rtf": round(statistics.median(runs) / dur, 4), "output": jsonable(out)})
            except Exception as e:                                                    # a failure on one file is a result, not a crash
                row["error"] = f"{type(e).__name__}: {e}"
            res["files"].append(row)
            if item["name"] == index["short"][-1]["name"]:
                res["peaks_mb"]["after_short_set"] = peak_mb()
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
    res["peaks_mb"]["final"] = peak_mb()
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"candidate": args.candidate, "error": res["error"], "files": len(res["files"]), "peak_mb": res["peaks_mb"]}))
    return 0 if res["error"] is None else 1


if __name__ == "__main__":
    sys.exit(main())
