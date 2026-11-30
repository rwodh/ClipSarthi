import os
import time
import streamlit as st
from urllib.parse import urlparse

from core.file_manager import save_uploaded_file
from core.pipeline import (
    run_pipeline,
    run_from_url,
    start_background_pipeline,
    start_batch_pipeline,
    get_progress,
)
from ui.results import render_results, render_sentiment, render_batch_results
from utils.downloader import fetch_available_formats, download_video_format
from config import LANGUAGE_AUTO, OUTPUTS_AUDIO, language_choices
from utils.logger import get_logger
logger = get_logger(__name__)

def _is_valid_url(url: str) -> bool:
    try:
        r = urlparse(url)
        return r.scheme in ("http", "https") and bool(r.netloc)
    except Exception:
        return False


def _prepared_label(fmt: dict, result: dict) -> str:
    """Download-button label; names the substitute when the chosen format was gone."""
    if result.get("fell_back"):
        return f"{result['got_label']} ({fmt['label']} unavailable)"
    return fmt["label"]


st.set_page_config(
    page_title="ClipSarthi",
    page_icon="🎬",
    layout="wide"
)

# ── TOPIC ENCODER WARM START ───────────────────────────────────────────────────
# Only when CATEGORY_MODEL == "multilingual_v1": load the topic encoder in a background thread so the
# first video does not wait for it. With the default "legacy_nb" this does nothing.
from ml.content_analyzer import warm_start
warm_start()

# ── SESSION STATE INIT ─────────────────────────────────────────────────────────

for key, default in [
    ("processing",              False),
    ("results",                 None),
    ("sentiment",               None),
    ("batch_results",           None),
    ("available_formats",       None),
    ("pending_video_download",   None),
    ("pending_audio_download",   None),
    ("prepared_video",           None),
    ("prepared_audio",           None),
    ("start_processing",        False),
    ("start_upload_processing", False),
    ("upload_path",             None),
    ("video_url",               ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── POLL BACKGROUND THREAD ─────────────────────────────────────────────────────
# If a pipeline is running, check if it has finished before rendering the UI.

progress = get_progress()

if progress["status"] == "running":
    st.session_state.processing = True

elif progress["status"] == "done":
    result = progress["result"]
    # Batch result has a "results" list; single result has "video_name"
    if "results" in result:
        st.session_state.batch_results = result
    else:
        st.session_state.results   = result
        st.session_state.sentiment = result["sentiment"]
    st.session_state.processing = False

elif progress["status"] == "error":
    st.session_state.processing = False

# ── HANDLE PENDING FORMAT DOWNLOADS ───────────────────────────────────────────
# When the user picks a quality in the selector, a pending download is set.
# We process it here on the next rerun — before the UI renders.

if st.session_state.pending_video_download:
    fmt      = st.session_state.pending_video_download
    url      = st.session_state.video_url
    fmt_title = (st.session_state.available_formats or {}).get("title", "video")

    with st.spinner(f"Preparing {fmt['label']} download..."):
        result = download_video_format(
            url       = url,
            format_id = fmt["format_id"],
            ext       = fmt["ext"],
            title     = fmt_title,
            has_audio = fmt.get("has_audio", True),
        )

    st.session_state.pending_video_download = None

    if result["success"]:
        st.session_state.prepared_video = {
            "path":  result["filepath"],
            "label": _prepared_label(fmt, result),
        }
    else:
        # Shown after the rerun below; st.error() here would be wiped by it.
        st.session_state.download_error = f"Video download failed: {result['error']}"

    st.rerun()


if st.session_state.pending_audio_download:
    fmt      = st.session_state.pending_audio_download
    url      = st.session_state.video_url
    fmt_title = (st.session_state.available_formats or {}).get("title", "audio")

    with st.spinner(f"Preparing {fmt['label']} audio download..."):
        result = download_video_format(
            url         = url,
            format_id   = fmt["format_id"],
            ext         = fmt["ext"],
            title       = fmt_title,
            output_path = str(OUTPUTS_AUDIO),
            fallback    = "bestaudio",
        )

    st.session_state.pending_audio_download = None

    if result["success"]:
        st.session_state.prepared_audio = {
            "path":  result["filepath"],
            "label": _prepared_label(fmt, result),
        }
    else:
        st.session_state.download_error = f"Audio download failed: {result['error']}"

    st.rerun()

if st.session_state.get("download_error"):
    st.error(st.session_state.pop("download_error"))

# ── HEADER ─────────────────────────────────────────────────────────────────────

st.markdown(
    '''
    # 🎬 ClipSarthi

    ### AI Media Intelligence Platform

    Upload or process media links to generate:
    - AI transcripts
    - subtitles
    - summaries
    - media insights
    '''
)

language_options = language_choices()      # Auto, Bangla, English; plus Mixed only when config.ASR_ROUTING is "segment"
language_choice = st.radio(
    "Spoken language",
    options=list(language_options),
    format_func=language_options.get,
    index=list(language_options).index(LANGUAGE_AUTO),
    horizontal=True,
    key="language_choice",
    disabled=st.session_state.processing,
    help=(
        "Auto-detect lets Whisper decide, as before. Choosing Bangla or English skips detection: "
        "use it when the detector gets the language wrong. Bangla is experimental."
        + (" Mixed sends each stretch of speech to the Bangla or the English speech model: use it for a video that "
           "switches between the two. It is experimental." if "mixed" in language_options else "")
    ),
)

tab1, tab2, tab3 = st.tabs(["🌐 Process URL", "📁 Upload File", "📋 Batch Process"])

# ── TAB 1 — URL ────────────────────────────────────────────────────────────────

with tab1:

    video_url = st.text_input(
        "Paste Video/Audio URL (YouTube, Facebook, Instagram, etc.)",
        placeholder="https://youtube.com/watch?v=...",
        disabled=st.session_state.processing
    )

    if st.button("Process URL", key="url_button", disabled=st.session_state.processing):
        if not _is_valid_url(video_url):
            st.warning("Please enter a valid URL starting with https://")
        else:
            st.session_state.results           = None
            st.session_state.sentiment         = None
            st.session_state.available_formats = None
            st.session_state.prepared_video    = None
            st.session_state.prepared_audio    = None
            st.session_state.video_url         = video_url

            # Fetch format list before starting pipeline —
            # fast (no download), stored for the quality selector UI later
            with st.spinner("Fetching available formats..."):
                fmt_result = fetch_available_formats(video_url)
                if fmt_result["success"]:
                    st.session_state.available_formats = fmt_result
                    logger.info(
                        "Formats stored — %d video, %d audio",
                        len(fmt_result["video_formats"]),
                        len(fmt_result["audio_formats"])
                    )

            start_background_pipeline(run_from_url, video_url, language_choice)
            st.rerun()

# ── TAB 2 — UPLOAD ─────────────────────────────────────────────────────────────

with tab2:

    uploaded_video = st.file_uploader(
        "Upload Video File",
        type=["mp4", "mov", "avi", "mkv"],
        disabled=st.session_state.processing
    )

    if uploaded_video is not None:
        st.info("Uploaded video detected")

        if st.button("Process Upload", key="upload_button", disabled=st.session_state.processing):
            st.session_state.results           = None
            st.session_state.sentiment         = None
            st.session_state.prepared_video    = None
            st.session_state.prepared_audio    = None
            video_path = save_uploaded_file(uploaded_video)
            start_background_pipeline(run_pipeline, video_path, language_choice)
            st.rerun()

# ── TAB 3 — BATCH ─────────────────────────────────────────────────────────────

with tab3:

    st.markdown("Paste one URL per line. Each video will be processed sequentially.")

    urls_input = st.text_area(
        "URLs (one per line)",
        placeholder="https://youtube.com/watch?v=...\nhttps://youtube.com/watch?v=...",
        height=160,
        disabled=st.session_state.processing
    )

    col1, col2 = st.columns([1, 4])

    with col1:
        process_batch = st.button(
            "Process All",
            key="batch_button",
            disabled=st.session_state.processing,
            use_container_width=True
        )

    with col2:
        if st.session_state.processing and progress["batch_total"] > 0:
            done  = progress["batch_index"]
            total = progress["batch_total"]
            st.progress(
                done / total,
                text=f"Processing {done} of {total}..."
            )

    if process_batch:
        urls = [u.strip() for u in urls_input.splitlines() if u.strip()]

        if not urls:
            st.warning("Please enter at least one URL.")
        elif not all(_is_valid_url(u) for u in urls):
            invalid = [u for u in urls if not _is_valid_url(u)]
            st.warning(f"Invalid URLs found:\n" + "\n".join(invalid))
        else:
            st.session_state.batch_results = None
            start_batch_pipeline(urls, language_choice)
            st.rerun()

# ── LIVE PROGRESS ──────────────────────────────────────────────────────────────

if progress["status"] == "running":
    st.markdown("---")
    st.info(f"⏳ {progress['step']}" if progress["step"] else "⏳ Starting...")

    # Auto-rerun every second to poll progress
    time.sleep(1)
    st.rerun()

elif progress["status"] == "error":
    st.markdown("---")
    st.error(f"Something went wrong: {progress['error']}")

# ── RESULTS ────────────────────────────────────────────────────────────────────

render_results(st.session_state.results)
render_sentiment(st.session_state.sentiment)
render_batch_results(st.session_state.batch_results)