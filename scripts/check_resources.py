"""C6 resource check for CATEGORY_MODEL = "multilingual_v1" (Stage C plan v3, section 6, C6).

Criteria, fixed BEFORE measuring (owner proposal, 2026-11-28); the run reports pass/fail:
  C1  peak RAM <= 6,000 MB on the 8 GB laptop, with Whisper (base), XLS-R 300m Bengali, DistilBART
      and the topic encoder loaded in ONE process (DistilBERT sentiment loaded too, as in the app),
      measured over the whole run including one summary and the topic analyses.
      "Peak RAM" = the larger of the process's peak working set and peak committed memory (Windows
      can trim idle pages from the working set; committed memory cannot hide).
  C2  content analysis adds <= 10 s to a 10-minute video: analyze_content() on a 1,500-word
      transcript (about 10 minutes of speech at 150 words per minute), for English and for Bangla,
      each <= 10 s. The English call is the first in the process, so it includes loading the encoder
      (from the local cache) and the bundle; the Bangla call follows it.

    uv run python scripts/check_resources.py [--json out.json]          # run 1 (all models loaded at once)

Run 2 (2026-11-29, labelled C1b / C2b, SAME limits, run 1 is kept and stays FAIL; criteria above unchanged):
  C1b peak RAM <= 6,000 MB during a real 10-minute video through the whole pipeline with the flag on,
      one English and one Bangla; working set AND committed memory reported, the larger one is judged
      (same definition as C1).
  C2b time added by content analysis per video <= 10 s, with the encoder warm (loaded in the background at
      app start); the cold start-up time of that warm start is reported separately and is not judged.
    uv run python scripts/check_resources.py --mode real-video --video clip.mp4 --language en         --category-model multilingual_v1 --json out.json
  The video is run through core.pipeline.run_pipeline with its file cleanup switched off (so nothing
  in outputs/ is deleted); legacy_nb runs give the baseline the flag is compared with.

Transcripts: built by repeating varied sentences up to 1,500 words (no real 10-minute transcript is
stored in the repo). Content above max_doc_tokens (2,048) is not read by the model, so a longer
real transcript costs no more.
"""

import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PEAK_RAM_LIMIT_MB = 6000.0
ANALYSIS_LIMIT_S = 10.0
WORDS = 1500

EN_SENTENCES = [
    "The minister said the new budget would raise spending on schools and hospitals next year",
    "Opposition leaders argued that taxes on small businesses were already too high",
    "Meanwhile the national team prepared for the final match against a strong rival",
    "Doctors warned that the flu season had started earlier than usual in the north",
    "Farmers reported that heavy rain had damaged rice fields across several districts",
    "In the interview the actor talked about his new film and the music behind it",
    "Engineers explained how the new phone camera uses artificial intelligence",
    "Police arrested two men after a robbery at a jewellery shop in the city centre",
]
BN_SENTENCES = [
    "সরকার আগামী বছরের বাজেটে শিক্ষা ও স্বাস্থ্য খাতে বরাদ্দ বাড়ানোর ঘোষণা দিয়েছে",
    "বিরোধী দলের নেতারা বলেছেন ছোট ব্যবসার ওপর করের বোঝা ইতিমধ্যে অনেক বেশি",
    "এদিকে জাতীয় দল শক্তিশালী প্রতিপক্ষের বিরুদ্ধে ফাইনাল ম্যাচের প্রস্তুতি নিচ্ছে",
    "চিকিৎসকেরা সতর্ক করেছেন যে এবার উত্তরাঞ্চলে ফ্লুর মৌসুম আগেই শুরু হয়েছে",
    "ভারী বৃষ্টিতে কয়েকটি জেলায় ধানক্ষেতের ক্ষতি হয়েছে বলে কৃষকেরা জানিয়েছেন",
    "সাক্ষাৎকারে অভিনেতা তার নতুন ছবি এবং ছবির গান নিয়ে কথা বলেছেন",
    "প্রকৌশলীরা ব্যাখ্যা করেছেন নতুন ফোনের ক্যামেরা কীভাবে কৃত্রিম বুদ্ধিমত্তা ব্যবহার করে",
    "শহরের কেন্দ্রে একটি গয়নার দোকানে ডাকাতির পর পুলিশ দুজনকে গ্রেপ্তার করেছে",
]


def transcript(sentences: list[str], words: int = WORDS) -> str:
    out: list[str] = []
    i = 0
    while len(out) < words:
        out.extend(sentences[i % len(sentences)].split())
        i += 1
    return " ".join(out[:words])


def ram_mb() -> dict:
    from check_bangla_memory import peak_commit_mb, working_set_mb
    peak_ws, cur_ws = working_set_mb()
    commit = peak_commit_mb()
    return {"peak_working_set_mb": peak_ws, "working_set_mb": cur_ws, "peak_commit_mb": commit,
            "peak_ram_mb": max(peak_ws, commit or 0.0)}


def real_video(args) -> dict:
    """Run 2: one real video through the real pipeline in this (fresh) process; see the module docstring."""
    import config
    config.CATEGORY_MODEL = args.category_model
    config.ASR_ROUTING = args.asr_routing
    import core.pipeline as pipeline
    from ml.content_analyzer import warm_start, wait_for_warm_start, warm_start_info

    pipeline.cleanup_old_files = lambda *a, **k: None          # never delete anything in outputs/
    if args.no_release:
        pipeline.release_asr_models = lambda: []
    marks = []

    import psutil
    proc = psutil.Process()

    def mark(label):
        marks.append({"label": label, "t": time.time(), **ram_mb(), "page_faults": proc.memory_info().num_page_faults,
                      "free_ram_mb": round(psutil.virtual_memory().available / 1e6, 1)})

    import ml.content_analyzer as ca
    breakdown = {"chunking_s": 0.0, "encoding_s": 0.0, "calls": 0}

    def timed(name, fn):
        def wrapper(*a, **k):
            t = time.time()
            try:
                return fn(*a, **k)
            finally:
                breakdown[name] += time.time() - t
        return wrapper

    if args.category_model == "multilingual_v1":
        ca._chunks = timed("chunking_s", ca._chunks)
        ca._embed = timed("encoding_s", ca._embed)
        real_analyze = pipeline.analyze_content
        pipeline.analyze_content = lambda *a, **k: (breakdown.__setitem__("calls", breakdown["calls"] + 1), real_analyze(*a, **k))[1]
    real_set_step = pipeline._set_step
    pipeline._set_step = lambda label: (mark(label), real_set_step(label))[1]
    base = ram_mb()
    free_at_start = round(psutil.virtual_memory().available / 1e6, 1)
    startup = {"flag": args.category_model}
    if args.category_model == "multilingual_v1":
        t0 = time.time()
        warm_start()
        wait_for_warm_start()
        info = warm_start_info()
        startup.update(warm_start_submitted_at=time.strftime("%H:%M:%S", time.localtime(t0)),
                       warm_start_finished_at=time.strftime("%H:%M:%S", time.localtime()),
                       warm_start_finished_before_video=bool(info["ready"]),
                       wall_seconds=round(time.time() - t0, 2), load_seconds=info["seconds"], ready=info["ready"],
                       error=info["error"], **{f"after_{k}": v for k, v in ram_mb().items()})
        print(f"warm start: {startup['wall_seconds']} s, committed peak {startup['after_peak_commit_mb']} MB", flush=True)
    t_run = time.time()
    mark("run start")
    result = pipeline.run_pipeline(args.video, args.language)
    mark("run end")
    t_end = time.time()
    steps = []
    for a, b in zip(marks, marks[1:]):
        steps.append({"step": a["label"], "seconds": round(b["t"] - a["t"], 2), "peak_working_set_mb_after": a["peak_working_set_mb"],
                      "peak_commit_mb_after": a["peak_commit_mb"], "working_set_mb_at_start": a["working_set_mb"]})
    for x, a, b in zip(steps, marks, marks[1:]):
        x["page_faults_during_step"] = b["page_faults"] - a["page_faults"]
        x["free_ram_mb_at_start"] = a["free_ram_mb"]
    topic_steps = [x for x in steps if x["step"].startswith(("Predicting content category", "Predicting content topics"))]
    analysis_s = round(sum(x["seconds"] for x in topic_steps), 2)
    run3 = {"free_ram_mb_before_warm_start": free_at_start,
            "video_submitted_at": time.strftime("%H:%M:%S", time.localtime(t_run)),
            "free_ram_mb_at_video_submit": marks[0]["free_ram_mb"],
            "process_working_set_mb_at_analysis_start": topic_steps[0]["working_set_mb_at_start"] if topic_steps else None,
            "page_faults_during_analysis": sum(x["page_faults_during_step"] for x in topic_steps),
            "note": "psutil num_page_faults on Windows counts all page faults (soft + hard), cumulative per process; "
                    "working set is the whole process (the encoder cannot be separated from torch/transformers)."}
    final = ram_mb()
    peak = final["peak_ram_mb"]
    res = {"mode": "real-video", "run": "2 (C1b/C2b)", "criteria": {"C1b_peak_ram_mb_max": PEAK_RAM_LIMIT_MB,
           "C2b_analysis_seconds_max": ANALYSIS_LIMIT_S}, "video": Path(args.video).name, "language_arg": args.language,
           "analysis_breakdown": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in breakdown.items()},
           "category_model": args.category_model, "speech_models_released": not args.no_release, "success": bool(result.get("success")),
           "detected_language": result.get("language"), "duration_s": result.get("duration"), "word_count": result.get("word_count"),
           "primary_topic_category": result.get("category"), "summary_domain_reason": result.get("summary_domain_reason"),
           "asr_routing": args.asr_routing,
           "routing_result": {k: result[k] for k in ("language_runs", "language_shares", "routing", "routing_fallback") if k in result},
           "run3_controlled": run3, "total_pipeline_seconds": round(t_end - t_run, 1), "startup": startup, "baseline_before_run": base, "steps": steps,
           "peak_working_set_mb": final["peak_working_set_mb"], "peak_commit_mb": final["peak_commit_mb"],
           "C1b": {"peak_ram_mb": peak, "pass": peak <= PEAK_RAM_LIMIT_MB},
           "C2b": {"analysis_seconds_warm": analysis_s if args.category_model == "multilingual_v1" else None,
                   "pass": (analysis_s <= ANALYSIS_LIMIT_S) if args.category_model == "multilingual_v1" else None},
           "machine": {"platform": platform.platform(), "python": platform.python_version()}}
    print(json.dumps({k: res[k] for k in ("category_model", "video", "success", "detected_language", "duration_s",
                                           "total_pipeline_seconds", "peak_working_set_mb", "peak_commit_mb", "C1b", "C2b")}, indent=1), flush=True)
    for x in steps:
        print(f"  {x['step'][:48]:<50}{x['seconds']:>8.1f}s  commit peak {x['peak_commit_mb_after']:>8.1f}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None)
    ap.add_argument("--mode", choices=["loaded", "real-video"], default="loaded")
    ap.add_argument("--video", default=None, help="real-video mode: a video or audio file")
    ap.add_argument("--language", default="auto", choices=["auto", "en", "bn", "mixed"])
    ap.add_argument("--asr-routing", default="file", choices=["file", "segment"],
                    help='real-video: config.ASR_ROUTING for this run; "mixed" needs "segment" (B1, per-segment language routing)')
    ap.add_argument("--no-release", action="store_true", help="real-video: keep the speech models loaded (A/B for the release step)")
    ap.add_argument("--category-model", default="multilingual_v1", choices=["legacy_nb", "multilingual_v1"])
    args = ap.parse_args(argv)
    if args.mode == "real-video":
        if not args.video:
            ap.error("--mode real-video needs --video")
        return real_video(args)
    stages = []

    def mark(name, t0):
        stages.append({"stage": name, "seconds": round(time.time() - t0, 2), **ram_mb()})
        print(f"{name:<34} {stages[-1]['seconds']:>7.2f}s  peak RAM {stages[-1]['peak_ram_mb']:>8.1f} MB", flush=True)

    mark("start", time.time())
    t0 = time.time()
    from transcription.transcriber import _load_whisper
    _load_whisper("base")
    mark("Whisper base loaded", t0)
    t0 = time.time()
    from transcription.bangla_asr import _load_bangla_asr
    _load_bangla_asr()
    mark("XLS-R 300m Bengali loaded", t0)
    t0 = time.time()
    from summarization.summarizer import _load_summarizer
    summarizer = _load_summarizer()
    mark("DistilBART loaded", t0)
    t0 = time.time()
    from nlp.sentiment_analyzer import analyze_sentiment
    analyze_sentiment("A short warm-up sentence.")
    mark("DistilBERT sentiment loaded", t0)

    from ml.content_analyzer import analyze_content
    texts = {"en": transcript(EN_SENTENCES), "bn": transcript(BN_SENTENCES)}
    timings = {}
    for i, lang in enumerate(("en", "bn")):
        t0 = time.time()
        a = analyze_content(texts[lang], lang)
        timings[lang] = {"seconds": round(time.time() - t0, 2), "first_call": i == 0, "primary": a.primary_topic,
                         "labels": a.labels, "success": a.success}
        mark(f"topics {lang} ({'cold' if i == 0 else 'warm'})", t0)
    t0 = time.time()
    a = analyze_content(texts["en"], "en")
    timings["en_warm"] = {"seconds": round(time.time() - t0, 2)}
    mark("topics en (warm)", t0)
    t0 = time.time()
    summarizer(texts["en"][:3000], max_length=130, min_length=30, do_sample=False)
    mark("one summary chunk", t0)

    peak = max(s["peak_ram_mb"] for s in stages)
    cold = max(timings["en"]["seconds"], timings["bn"]["seconds"])
    res = {"criteria": {"C1_peak_ram_mb_max": PEAK_RAM_LIMIT_MB, "C2_analysis_seconds_max": ANALYSIS_LIMIT_S,
                        "words": WORDS},
           "machine": {"platform": platform.platform(), "python": platform.python_version(),
                       "cpu": platform.processor()},
           "stages": stages, "topic_timings": timings,
           "C1": {"peak_ram_mb": peak, "pass": peak <= PEAK_RAM_LIMIT_MB},
           "C2": {"worst_first_call_seconds": cold, "pass": all(timings[l]["seconds"] <= ANALYSIS_LIMIT_S for l in ("en", "bn"))}}
    print(json.dumps({"C1": res["C1"], "C2": res["C2"]}, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
