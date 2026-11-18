"""
Peak memory and speed of the Bangla pathway in ONE process.

Loads, in this order: Whisper-base (language detection), XLS-R 300m Bengali (the pinned revision),
and the two Bangla CNNs, runs the Bangla files through transcribe_audio() and analyze_bangla(), and
prints the process's peak working set after every stage. With --after-english the full English
pipeline runs first, so the English models (category classifier, sentiment, spaCy, summariser) are
loaded too: the worst case for an 8 GB laptop.

Everything the run writes goes to a temporary folder; nothing in outputs/ is touched.

    uv run python scripts/check_bangla_memory.py clip_bn.wav [more.wav ...] [--after-english english.wav] [--json out.json]

Limits checked: 3,000 MB for the ASR step (the A6 limit: whole process, Whisper-base included, no English
models) and 5,000 MB for the whole process.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ASR_LIMIT_MB = 3000.0
PROCESS_LIMIT_MB = 5000.0


def working_set_mb() -> tuple[float, float]:
    """(peak, current) working set of this process in MB (Windows), or (peak, current) resident size elsewhere.
    Windows trims idle pages out of the working set, so a peak can hide memory that is still committed: see peak_commit_mb()."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE            # 64-bit handle: the default int type would corrupt it
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise OSError(f"GetProcessMemoryInfo failed (error {ctypes.get_last_error()})")
        return round(counters.PeakWorkingSetSize / 1e6, 1), round(counters.WorkingSetSize / 1e6, 1)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = round(peak / 1e6 if sys.platform == "darwin" else peak / 1e3, 1)
    try:
        with open("/proc/self/statm") as f:
            return peak, round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6, 1)
    except OSError:
        return peak, peak


def peak_working_set_mb() -> float:
    return working_set_mb()[0]


def peak_commit_mb():
    """Peak committed private memory of this process in MB (Windows only; None elsewhere). Idle-page trimming cannot hide it."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]

    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return round(counters.PeakPagefileUsage / 1e6, 1)


def redirect_outputs(out: Path) -> None:
    """Send every output folder of the app into ``out`` and disable the pipeline's cleanup of old files."""
    import config

    config.TEMP_DIR = out / "temp"
    for name, sub in (("OUTPUTS_VIDEO", "videos"), ("OUTPUTS_AUDIO", "audios"), ("OUTPUTS_TRANS", "transcripts"),
                      ("OUTPUTS_SUMM", "summaries"), ("OUTPUTS_SUBS", "subtitles")):
        setattr(config, name, out / sub)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bangla", nargs="+", help="Bangla audio or video files")
    ap.add_argument("--after-english", help="run the full English pipeline on this file first (loads the English models)")
    ap.add_argument("--json", help="write the measurements to this file")
    args = ap.parse_args(argv)

    out = Path(tempfile.mkdtemp(prefix="bangla_memory_"))
    redirect_outputs(out)
    stages, current = {"start": peak_working_set_mb()}, {}

    import torch
    import whisper

    import core.pipeline as pipeline
    import transcription.transcriber as transcriber
    from nlp.bangla_classifier import analyze_bangla

    pipeline.cleanup_old_files = lambda *a, **k: None
    transcriber.OUTPUTS_TRANS = out / "transcripts"
    stages["after_imports"], current["after_imports"] = working_set_mb()
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, output folder {out}")

    if args.after_english:
        t0 = time.time()
        result = pipeline.run_pipeline(args.after_english)
        stages["after_english_job"], current["after_english_job"] = working_set_mb()
        print(f"English job: success={result['success']} language={result.get('language')} in {time.time() - t0:.1f} s; peak {stages['after_english_job']} MB")

    files = []
    for path in args.bangla:
        audio = whisper.load_audio(path)
        seconds = len(audio) / whisper.audio.SAMPLE_RATE
        model = transcriber._load_whisper()
        code, probability = transcriber.detect_language(model, audio)
        t0 = time.time()
        result = transcriber.transcribe_audio(path, output_folder=str(out / "transcripts"))
        took = time.time() - t0
        row = {"file": os.path.basename(path), "audio_seconds": round(seconds, 1), "detected": code, "probability": round(probability, 2),
               "success": result["success"], "seconds": round(took, 1), "rtf": round(took / seconds, 3)}
        if result["success"] and result.get("asr_segments") is not None:
            analysis = analyze_bangla([s["text"] for s in result["asr_segments"]])
            row.update({"segments": len(result["asr_segments"]), "cues": len(result["segments"]),
                        "sentiment": analysis.get("sentiment", {}).get("label"), "topic": analysis.get("topic", {}).get("label")})
        row["peak_mb"], row["current_mb"] = working_set_mb()
        row["peak_commit_mb"] = peak_commit_mb()
        files.append(row)
        print(row)

    stages["final"], current["final"] = working_set_mb()
    stages["final_peak_commit"] = peak_commit_mb()
    verdict = {
        "asr_limit_mb": ASR_LIMIT_MB, "process_limit_mb": PROCESS_LIMIT_MB,
        "within_limit": stages["final"] <= (PROCESS_LIMIT_MB if args.after_english else ASR_LIMIT_MB),
    }
    report = {"stages_peak_mb": stages, "stages_current_mb": current, "files": files, "verdict": verdict, "after_english": bool(args.after_english)}
    print(json.dumps(report, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if verdict["within_limit"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
