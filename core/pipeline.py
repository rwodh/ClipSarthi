import os
import threading
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

import config
from config import LANGUAGE_AUTO, TEMP_DIR, OUTPUTS_VIDEO, OUTPUTS_AUDIO, OUTPUTS_TRANS, OUTPUTS_SUMM, OUTPUTS_SUBS
from core.file_manager import cleanup_old_files
from core.language import language_status
from utils.logger import get_logger
from utils.downloader import download_video
from utils.audio_extractor import extract_audio
from transcription.transcriber import transcribe_audio
from summarization.summarizer import generate_summary, resolve_summary_domain
from subtitle.subtitle_generator import generate_srt
from ml.predictor import predict_category
from ml.content_analyzer import analyze_content, legacy_view, topics_payload
from ml.model_memory import release_asr_models
from nlp.sentiment_analyzer import analyze_sentiment
from nlp.keyword_extractor import extract_keywords
from nlp.bangla_classifier import analyze_bangla

logger = get_logger(__name__)

# Languages the multilingual_v1 topic model runs for; all are shown as Experimental for now.
V1_LANGUAGES = ("en", "bn")

# ── Per-session progress store ─────────────────────────────────────────────────
# Keyed by Streamlit session ID so concurrent users never share state.
# Background threads bind their session ID to a thread-local at startup;
# _set_step() and _set_batch_counters() read from it — no signature changes
# needed anywhere in the pipeline logic itself.
#
# Why thread-local instead of passing session_id through every call?
# run_pipeline() → _set_step() is a deep call chain; adding a session_id
# parameter to every intermediate function would clutter the API with
# infrastructure concerns. thread-local keeps it invisible to callers.

_progress_store: dict[str, dict] = {}
_store_lock   = threading.Lock()
_thread_local = threading.local()


def _make_empty_progress() -> dict:
    return {
        "status":      "idle",
        "step":        "",
        "result":      None,
        "error":       None,
        "batch_index": 0,
        "batch_total": 0,
    }


def _get_session_id() -> str:
    """
    Returns the current Streamlit session ID.
    Only reliable when called from the main Streamlit thread (e.g. inside
    a button handler or at the top of app.py). Falls back to 'default'
    when called outside a session context (e.g. in tests or CLI use).
    """
    ctx = get_script_run_ctx()
    return ctx.session_id if ctx else "default"


def get_progress() -> dict:
    """Returns the progress dict for the current Streamlit session."""
    session_id = _get_session_id()
    with _store_lock:
        return _progress_store.get(session_id, _make_empty_progress())


def _reset_progress(session_id: str):
    with _store_lock:
        _progress_store[session_id] = _make_empty_progress()


def _set_step(label: str):
    logger.info("Pipeline step: %s", label)
    session_id = getattr(_thread_local, "session_id", "default")
    with _store_lock:
        if session_id in _progress_store:
            _progress_store[session_id]["step"] = label


def _set_batch_counters(index: int, total: int):
    """Updates batch progress counters for the current background thread's session."""
    session_id = getattr(_thread_local, "session_id", "default")
    with _store_lock:
        if session_id in _progress_store:
            _progress_store[session_id]["batch_index"] = index
            _progress_store[session_id]["batch_total"] = total


def run_pipeline(video_path: str, language: str = LANGUAGE_AUTO) -> dict:
    """
    Runs the full processing pipeline from a video file path.
    ``language`` is the user's choice ("auto", "bn" or "en", and "mixed" when config.ASR_ROUTING is "segment");
    "auto" is the original behaviour.
    Returns a results dict on success, or {"success": False, "error": ...} on failure.
    """

    cleanup_old_files(str(TEMP_DIR))
    cleanup_old_files(str(OUTPUTS_AUDIO))
    cleanup_old_files(str(OUTPUTS_VIDEO), max_age_hours=24)
    cleanup_old_files(str(OUTPUTS_TRANS), max_age_hours=24)
    cleanup_old_files(str(OUTPUTS_SUMM), max_age_hours=24)
    cleanup_old_files(str(OUTPUTS_SUBS), max_age_hours=24)

    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # STEP 1 — EXTRACT AUDIO
    _set_step("Extracting audio...")
    audio_result = extract_audio(video_path)
    if not audio_result["success"]:
        logger.error("Audio extraction failed for: %s", video_path)
        return audio_result
    audio_path = audio_result["audio_path"]

    # STEP 2 — TRANSCRIBE
    _set_step("Transcribing audio with Whisper AI...")
    if language == LANGUAGE_AUTO:
        transcription_result = transcribe_audio(audio_path)
    else:
        transcription_result = transcribe_audio(audio_path, language=language)
    if not transcription_result["success"]:
        logger.error("Transcription failed for: %s", audio_path)
        return transcription_result
    transcript       = transcription_result["transcript"]
    segments         = transcription_result["segments"]
    language         = transcription_result.get("language", "unknown")
    duration         = transcription_result.get("duration", 0.0)
    word_count       = transcription_result.get("word_count", 0)
    processing_time  = transcription_result.get("processing_time", 0.0)

    # Memory (multilingual_v1 only): the speech models are not needed after transcription, so free them
    # before the topic encoder, sentiment and summary models run. The legacy path is untouched.
    if config.CATEGORY_MODEL == "multilingual_v1":
        release_asr_models()

    # LANGUAGE GATE — the category, sentiment, keyword and summary steps are
    # English-only; any other language still gets transcript and subtitles.
    lang_status = language_status(language)
    nlp_skipped = lang_status != "supported"
    if nlp_skipped:
        logger.info(
            "Language '%s' is %s — skipping category, sentiment, keywords and summary",
            language, lang_status,
        )

    category_model = config.CATEGORY_MODEL
    use_v1 = category_model == "multilingual_v1"
    content_topics = None

    def _v1_category():
        analysis = analyze_content(transcript, language)
        return legacy_view(analysis), topics_payload(analysis)

    if nlp_skipped:
        prediction_result = {
            "success":         False,
            "category":        "Unknown",
            "confidence":      0,
            "top_predictions": [],
        }
        sentiment_result = {"success": False, "label": "Unknown", "score": 0}
        keywords = []
    else:
        # STEP 3 — ML CATEGORY PREDICTION
        _set_step("Predicting content category...")
        if use_v1:
            prediction_result, content_topics = _v1_category()
        else:
            prediction_result = predict_category(transcript)
        if not prediction_result["success"]:
            logger.warning("Category prediction failed — using defaults")
            prediction_result = {
                "success":         False,
                "category":        "Unknown",
                "confidence":      0,
                "top_predictions": [{"category": "Unknown", "confidence": 0}],
            }

        # STEP 4 — SENTIMENT ANALYSIS
        _set_step("Analysing sentiment...")
        sentiment_result = analyze_sentiment(transcript)
        if not sentiment_result["success"]:
            logger.warning("Sentiment analysis failed — using defaults")
            sentiment_result = {"success": False, "label": "Unknown", "score": 0}

        # STEP 4b — KEYWORD EXTRACTION
        _set_step("Extracting keywords...")
        keyword_result = extract_keywords(transcript)
        keywords = keyword_result.get("keywords", [])

    # STEP 3b — MULTILINGUAL TOPICS FOR BANGLA (multilingual_v1 only; experimental)
    if use_v1 and nlp_skipped and language in V1_LANGUAGES:
        _set_step("Predicting content topics (experimental)...")
        v1_prediction, content_topics = _v1_category()
        if v1_prediction["success"]:
            prediction_result = v1_prediction
        else:
            logger.warning("Multilingual topic prediction failed for %s", video_name)

    # STEP 4c — BANGLA SENTIMENT AND TOPIC (experimental; only for the Bangla pathway)
    bangla_extra = {}
    if transcription_result.get("asr_segments") is not None:
        _set_step("Analysing Bangla sentiment and topic (experimental)...")
        try:
            bangla_analysis = analyze_bangla([s["text"] for s in transcription_result["asr_segments"]])
        except Exception as e:
            logger.exception("Bangla sentiment and topic failed for %s", video_name)
            bangla_analysis = {"success": False, "error": str(e)}
        bangla_extra = {
            "bangla_analysis": bangla_analysis,
            "asr_model":       transcription_result.get("asr_model"),
        }

    # What the routed (Mixed) transcription adds to the result: the language runs and shares, and the reason when it fell
    # back to the file-level path. Absent for every other run, so a normal result keeps exactly its keys.
    routing_extra = {k: transcription_result[k] for k in ("language_runs", "language_shares", "routing", "routing_fallback") if k in transcription_result}

    # STEP 5 — GENERATE SUBTITLES
    _set_step("Generating subtitles...")
    subtitle_path = os.path.join(str(OUTPUTS_SUBS), f"{video_name}.srt")
    subtitle_result = generate_srt(segments, subtitle_path)
    subtitle_error = None
    if not subtitle_result["success"]:
        subtitle_error = subtitle_result.get("error") or "unknown subtitle error"
        logger.warning("Subtitle generation failed for %s: %s", video_name, subtitle_error)
        subtitle_path = None

    # STEP 6 — GENERATE SUMMARY
    summary_error = None
    summary_domain_reason = None
    if nlp_skipped:
        summary_result = {"summary": "", "domain": "none"}
    else:
        _set_step("Generating AI summary...")
        # Topics never choose the summary style: on the new path the category is not passed, so the
        # summariser uses its default configuration until a validated format head exists.
        summary_category = "" if use_v1 else prediction_result.get("category", "")
        _, summary_domain_reason = resolve_summary_domain(category_model, summary_category)
        logger.info("Summary domain for %s: %s", video_name, summary_domain_reason)
        summary_result = generate_summary(
            transcript,
            name=video_name,
            category=summary_category,
        )
        if not summary_result["success"]:
            summary_error = summary_result.get("error") or "unknown summary error"
            logger.error("Summary generation failed for %s: %s", video_name, summary_error)
            summary_result = {"summary": "Summary could not be generated.", "domain": "default"}

    # The legacy result keeps exactly its original keys; the new path adds its own beside them.
    v1_extra = {}
    if use_v1:
        v1_extra = {
            "category_model":        category_model,
            "topics":                content_topics,
            "format":                None,          # no validated format head exists
            "summary_domain_reason": summary_domain_reason,
        }

    return {
        "success":         True,
        "video_name":      video_name,
        "video_path":      video_path,
        "audio_path":      audio_path,
        "transcript":      transcript,
        "summary":         summary_result["summary"],
        "summary_error":   summary_error,
        "subtitle_path":   subtitle_path,
        "subtitle_error":  subtitle_error,
        "category":        prediction_result.get("category", "Unknown"),
        "confidence":      prediction_result.get("confidence", 0),
        "top_predictions": prediction_result.get("top_predictions", []),
        "sentiment": {
            "label": sentiment_result.get("label", "Unknown"),
            "score": sentiment_result.get("score", 0),
        },
        "language":        language,
        "duration":        duration,
        "word_count":      word_count,
        "processing_time": processing_time,
        "keywords":        keywords,
        "summary_domain":  summary_result.get("domain", "default"),
        "language_status": lang_status,
        "nlp_skipped":     nlp_skipped,
        **bangla_extra,
        **v1_extra,
        **routing_extra,
    }


def run_from_url(url: str, language: str = LANGUAGE_AUTO) -> dict:
    """Downloads the video from a URL then runs the full pipeline."""
    _set_step("Downloading video...")
    download_result = download_video(url)
    if not download_result["success"]:
        logger.error("Download failed for: %s", url)
        return download_result
    return run_pipeline(download_result["filepath"], language)


# ── Background runner ──────────────────────────────────────────────────────────

def _background_run(fn, session_id: str, *args):
    """
    Runs fn(*args) in a thread, writing outcome to the session's progress slot.

    Binds session_id to thread-local immediately so _set_step() and
    _set_batch_counters() can find the right slot without it being threaded
    through every intermediate function in the pipeline.
    """
    _thread_local.session_id = session_id
    try:
        with _store_lock:
            _progress_store[session_id]["status"] = "running"
        result = fn(*args)
        with _store_lock:
            if result["success"]:
                _progress_store[session_id]["result"] = result
                _progress_store[session_id]["status"] = "done"
            else:
                _progress_store[session_id]["error"]  = result.get("error", "Unknown error")
                _progress_store[session_id]["status"] = "error"
    except Exception as e:
        logger.exception("Unhandled error in background pipeline")
        with _store_lock:
            _progress_store[session_id]["error"]  = str(e)
            _progress_store[session_id]["status"] = "error"


def start_background_pipeline(fn, *args):
    """
    Kicks off fn(*args) in a daemon thread and returns immediately.
    Captures the Streamlit session ID from the calling (main) thread —
    the only place it is safely available — before handing off to the thread.
    Call get_progress() to poll the result.
    """
    session_id = _get_session_id()
    _reset_progress(session_id)
    t = threading.Thread(
        target=_background_run,
        args=(fn, session_id, *args),
        daemon=True,
    )
    t.start()


def run_batch_from_urls(urls: list, language: str = LANGUAGE_AUTO) -> dict:
    """
    Processes a list of URLs sequentially, all with the same language choice.
    Returns {"success": True, "results": [...], "failed": [...]}
    """
    results = []
    failed  = []
    total   = len(urls)

    _set_batch_counters(0, total)

    for i, url in enumerate(urls, start=1):
        _set_batch_counters(i, total)
        _set_step(f"Processing {i} of {total}: {url[:60]}...")

        result = run_from_url(url, language)

        if result["success"]:
            results.append(result)
        else:
            logger.warning("Batch item failed: %s — %s", url, result.get("error"))
            failed.append({"url": url, "error": result.get("error", "Unknown error")})

    return {
        "success": True,
        "results": results,
        "failed":  failed,
    }


def start_batch_pipeline(urls: list, language: str = LANGUAGE_AUTO):
    """Kicks off batch processing in a background thread."""
    session_id = _get_session_id()
    _reset_progress(session_id)
    t = threading.Thread(
        target=_background_run,
        args=(run_batch_from_urls, session_id, urls, language),
        daemon=True,
    )
    t.start()