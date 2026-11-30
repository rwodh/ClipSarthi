"""
Mixed-language transcription (milestone item 4, B1; experimental, reached only through the "Mixed" language choice
when config.ASR_ROUTING is "segment").

The audio is cut at silences (transcription.segmenter, the same cuts the Bangla pathway uses), Whisper gives each
segment a language (transcription.language_router), and each run of one language is transcribed by that language's
speech model: English runs by Whisper, Bangla runs by XLS-R. Only one speech model is in memory at a time:
detect and transcribe the English runs with Whisper, release Whisper, then load XLS-R for the Bangla runs, then
release it. If routing cannot decide, or anything fails, the job falls back to the file-level Auto path and says why.
"""

import os
import time

import numpy as np

import config
from config import LANGUAGE_AUTO, OUTPUTS_TRANS, SUBTITLE_MAX_WORDS, WHISPER_MODEL
from subtitle.subtitle_generator import cues_from_word_offsets, merge_cues
from transcription import language_router as lr
from transcription import transcriber
from transcription.segmenter import SAMPLE_RATE, segment_audio
from utils.logger import get_logger

logger = get_logger(__name__)


class RoutingFallback(Exception):
    """Routing could not decide; the message is the reason that goes into the result."""


def _slice(audio, start, end):
    return np.asarray(audio[int(round(start * SAMPLE_RATE)):int(round(end * SAMPLE_RATE))], dtype="float32")


def _whisper_phase(audio, segments, model_name):
    """Detect every segment's language and transcribe the English runs, all on one loaded Whisper.
    Returns (plan, english cues). The model is only referenced in here, so the caller can release it afterwards."""
    model = transcriber._load_whisper(model_name)
    probs = lr.detect_segment_probs(model, audio, segments)
    plan = lr.plan_runs(segments, probs)
    en_cues = []
    if plan["fallback"]:
        return plan, en_cues
    for run in plan["runs"]:
        if run["lang"] not in (lr.EN, lr.OTHER):          # "other" (non-speech, another language) is given to Whisper too, as English:
            continue                                      # it returns an empty text for non-speech, which is what the file-level path does
        result = model.transcribe(_slice(audio, run["start"], run["end"]), language="en")
        for seg in result.get("segments", []):
            text = seg["text"].strip()
            if not text:
                continue
            start = min(max(run["start"] + seg["start"], run["start"]), run["end"])
            end = min(max(run["start"] + seg["end"], run["start"]), run["end"])
            en_cues.append({"start": start, "end": end, "text": text, "lang": run["lang"]})
    return plan, en_cues


def _bangla_phase(audio, segments):
    """Decode the given Bangla segments with XLS-R. Returns (asr_segments, with_words)."""
    from transcription.bangla_asr import _load_bangla_asr, decode_segments
    processor, model = _load_bangla_asr()
    return decode_segments(processor, model, audio, segments)


def _transcribe_routed(audio_path, model_name, output_folder) -> dict:
    from ml.model_memory import release_asr_models

    t_start = time.time()
    audio = transcriber.whisper.load_audio(audio_path)
    segments, n_silences = segment_audio(audio)
    if not segments:
        raise RoutingFallback("no speech segments")
    try:
        plan, en_cues = _whisper_phase(audio, segments, model_name)
        release_asr_models(only=("whisper",))             # Whisper is not needed again: free it before XLS-R is loaded
        if plan["fallback"]:
            raise RoutingFallback(plan["fallback"])
        runs = plan["runs"]
        bn_segments = [segments[i] for run in runs if run["lang"] == lr.BN for i in run["segments"]]
        bn_asr, bn_words = _bangla_phase(audio, bn_segments) if bn_segments else ([], [])
    finally:
        release_asr_models()

    bn_cues = [dict(c, lang=lr.BN) for c in cues_from_word_offsets(bn_words, SUBTITLE_MAX_WORDS)]
    cues = merge_cues(en_cues, bn_cues)
    asr_segments = sorted(
        [dict(s, lang=lr.BN) for s in bn_asr] + [dict(c) for c in en_cues],
        key=lambda s: (s["start"], s["end"]),
    )
    transcript_text = " ".join(s["text"] for s in asr_segments)

    shares = lr.language_shares(runs, segments)
    language = lr.result_language(shares)
    duration = round(len(audio) / SAMPLE_RATE, 1)
    processing_time = round(time.time() - t_start, 1)

    os.makedirs(output_folder, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(audio_path))[0]
    transcript_path = os.path.join(output_folder, f"{video_name}.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)

    logger.info(
        "Mixed transcription complete — language=%s  shares=%s  segments=%d  runs=%d  words=%d  took=%.1fs",
        language, {k: round(v, 2) for k, v in shares.items()}, len(segments), len(runs), len(transcript_text.split()), processing_time,
    )
    result = {
        "success":         True,
        "transcript":      transcript_text,
        "segments":        cues,
        "transcript_path": transcript_path,
        "language":        language,
        "duration":        duration,
        "word_count":      len(transcript_text.split()),
        "processing_time": processing_time,
        "language_runs":   [{"start": round(r["start"], 2), "end": round(r["end"], 2), "lang": r["lang"], "p_bn": r["p_bn_mean"]} for r in runs],
        "language_shares": {k: round(v, 3) for k, v in shares.items()},
        "routing": {
            "mode": "segment", "p_high": config.ROUTING_P_HIGH, "min_run_s": config.ROUTING_MIN_RUN_S,
            "min_share": config.ROUTING_MIN_SHARE, "segments": len(segments), "silences": n_silences,
            "uncertain_segments": sum(label is None for label in plan["labels_raw"]), "runs": len(runs),
            "guard": config.ROUTING_GUARD, "other_segments": sum(label == lr.OTHER for label in plan["labels_raw"]),
        },
    }
    if language == lr.BN:
        # The Bangla sentiment and topic models read only Bangla text: when Bangla is the dominant language they get the Bangla segments.
        result["asr_segments"] = [{k: v for k, v in s.items() if k != "lang"} for s in asr_segments if s["lang"] == lr.BN]
        result["asr_model"] = {"repo": config.BANGLA_ASR_REPO, "revision": config.BANGLA_ASR_REVISION}
    return result


def transcribe_mixed(audio_path, model_name=WHISPER_MODEL, output_folder=str(OUTPUTS_TRANS)) -> dict:
    """The result has the shape of transcribe_audio()'s, plus "language_runs", "language_shares" and "routing"
    (and "asr_segments"/"asr_model" when Bangla is the dominant language). When routing cannot decide or fails, the
    result is the file-level Auto path's, with "routing_fallback" holding the reason."""
    try:
        return _transcribe_routed(audio_path, model_name, output_folder)
    except RoutingFallback as e:
        reason = str(e)
        logger.warning("Mixed routing fell back to the file-level path for %s: %s", audio_path, reason)
    except Exception as e:
        reason = f"routing failed: {e}"
        logger.exception("Mixed routing failed for %s — using the file-level path", audio_path)
    result = transcriber.transcribe_audio(audio_path, model_name, output_folder, LANGUAGE_AUTO)
    if result.get("success"):
        result["routing_fallback"] = reason
    return result
