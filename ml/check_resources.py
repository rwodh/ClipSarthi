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

    uv run python -m ml.check_resources [--json out.json]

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


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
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
