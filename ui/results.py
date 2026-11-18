import os
import streamlit as st

from core.language import language_notice


def _format_duration(seconds: float) -> str:
    """Converts seconds to a readable m:ss string."""
    seconds = int(seconds)
    m, s = divmod(seconds, 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def _format_time(seconds: float) -> str:
    """Formats processing time — shows seconds under 60, minutes above."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"


def _render_keywords(keywords: list):
    """Renders keywords as inline tags."""
    if not keywords:
        return
    st.markdown("**Keywords**")
    # Render as space-separated inline code tags
    st.markdown(
        " &nbsp; ".join(
            f"`{kw}`" for kw in keywords
        )
    )


def _render_language_notice(result: dict):
    """Shows why the English-only sections are hidden (info if experimental, warning otherwise)."""
    status = result.get("language_status", "supported")
    notice = language_notice(result.get("language"), status)
    if notice is None:
        return
    if status == "experimental":
        st.info(notice)
    else:
        st.warning(notice)


BANGLA_CREDITS = (
    "Bangla models and data: speech recognition by XLS-R 300m Bengali (arijitx/wav2vec2-xls-r-300m-bengali, "
    "Apache-2.0; fine-tuned from facebook/wav2vec2-xls-r-300m on OpenSLR 53). Sentiment: a small character-level CNN "
    "trained on BanglaMUSE (Nayeem et al., 2025, Mendeley Data, CC BY 4.0; model released under CC BY 4.0). Topic: a "
    "small character-level CNN trained on SIB-Fleurs (Schmidt et al., Fleurs-SLU, 2025, CC BY-SA 4.0; built on FLEURS, "
    "Conneau et al., 2022, CC BY 4.0, and SIB-200; model released under CC BY-SA 4.0). Measured on clean read text: "
    "sentiment macro-F1 0.90, topic macro-F1 0.49 (always guessing the most common topic is right 26% of the time). "
    "Neither model was tested on video transcripts."
)


def _render_bangla_analysis(result: dict):
    """Experimental Bangla sentiment and topic, with confidence, the badge and the data credits.
    Plain captions, not an expander: the batch view already renders this inside an expander."""
    analysis = result.get("bangla_analysis")
    if not analysis:
        return

    st.markdown("**Sentiment and topic (Bangla)**")
    st.badge("Experimental", icon="🧪", color="orange")

    if not analysis.get("success"):
        st.caption(f"Sentiment and topic could not be computed: {analysis.get('error', 'unknown error')}")
        return

    sentiment, topic = analysis["sentiment"], analysis["topic"]
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Sentiment", str(sentiment["label"]).capitalize())
        st.caption(f"Confidence {sentiment['confidence']}%")
    with col2:
        st.metric("Topic", str(topic["label"]).capitalize())
        top3 = ", ".join(f"{p['category']} {p['confidence']}%" for p in topic["top_predictions"][:3])
        st.caption(f"Confidence {topic['confidence']}% — top 3: {top3}")
    st.caption(
        f"Based on {sentiment['pieces']} pieces of text from {analysis['segments']} speech segments. "
        "Experimental: the models were trained on single read sentences, so confidence can be high and still wrong."
    )
    st.caption(BANGLA_CREDITS)


def _render_metadata_row(result: dict):
    """Renders the 4-column transcription metadata row."""
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Language",
        result.get("language", "—").upper()
    )
    col2.metric(
        "Duration",
        _format_duration(result.get("duration", 0))
    )
    col3.metric(
        "Word count",
        f"{result.get('word_count', 0):,}"
    )
    col4.metric(
        "Transcription time",
        _format_time(result.get("processing_time", 0))
    )


def _render_video_download(results: dict):
    """
    Renders the video download control.
    Shows quality selector popover when formats are available (URL processing),
    falls back to direct download for uploaded files.
    """
    available_formats = st.session_state.get("available_formats")
    prepared_video    = st.session_state.get("prepared_video")
    video_formats     = (available_formats or {}).get("video_formats", [])

    if video_formats:
        if prepared_video and os.path.exists(prepared_video["path"]):
            # File is ready — show download button
            with open(prepared_video["path"], "rb") as f:
                st.download_button(
                    label=f"⬇️ {prepared_video['label']}",
                    data=f,
                    file_name=os.path.basename(prepared_video["path"]),
                    mime="video/mp4",
                    key="prepared_video_dl",
                    use_container_width=True,
                )
            if st.button("↩ Change quality", key="reset_video_q", use_container_width=True):
                st.session_state.prepared_video = None
                st.rerun()
        else:
            # Show quality selector
            with st.popover("🎬 Video", use_container_width=True):
                st.markdown("**Select video quality**")

                options = [f["label"] for f in video_formats]
                selected_label = st.radio(
                    "Quality",
                    options,
                    key="video_quality_radio",
                    label_visibility="collapsed",
                )

                selected_fmt = next(
                    f for f in video_formats if f["label"] == selected_label
                )

                if selected_fmt.get("filesize"):
                    size_mb = selected_fmt["filesize"] / (1024 * 1024)
                    st.caption(f"Approx. size: {size_mb:.0f} MB")

                if st.button("Prepare Download", key="prepare_video_btn", use_container_width=True):
                    st.session_state.pending_video_download = selected_fmt
                    st.rerun()
    else:
        # Fallback — direct download of the already-processed file (uploads)
        if os.path.exists(results.get("video_path", "")):
            with open(results["video_path"], "rb") as f:
                st.download_button(
                    label="🎬 Video",
                    data=f,
                    file_name=os.path.basename(results["video_path"]),
                    mime="video/mp4",
                    key="direct_video_dl",
                    use_container_width=True,
                )


def _render_audio_download(results: dict):
    """
    Renders the audio download control.
    Same pattern as video — quality selector when formats available.
    """
    available_formats = st.session_state.get("available_formats")
    prepared_audio    = st.session_state.get("prepared_audio")
    audio_formats     = (available_formats or {}).get("audio_formats", [])

    if audio_formats:
        if prepared_audio and os.path.exists(prepared_audio["path"]):
            with open(prepared_audio["path"], "rb") as f:
                st.download_button(
                    label=f"⬇️ {prepared_audio['label']}",
                    data=f,
                    file_name=os.path.basename(prepared_audio["path"]),
                    mime="audio/mp4",
                    key="prepared_audio_dl",
                    use_container_width=True,
                )
            if st.button("↩ Change quality", key="reset_audio_q", use_container_width=True):
                st.session_state.prepared_audio = None
                st.rerun()
        else:
            with st.popover("🎵 Audio", use_container_width=True):
                st.markdown("**Select audio quality**")

                options = [f["label"] for f in audio_formats]
                selected_label = st.radio(
                    "Quality",
                    options,
                    key="audio_quality_radio",
                    label_visibility="collapsed",
                )

                selected_fmt = next(
                    f for f in audio_formats if f["label"] == selected_label
                )

                if st.button("Prepare Download", key="prepare_audio_btn", use_container_width=True):
                    st.session_state.pending_audio_download = selected_fmt
                    st.rerun()
    else:
        if os.path.exists(results.get("audio_path", "")):
            with open(results["audio_path"], "rb") as f:
                st.download_button(
                    label="🎵 Audio",
                    data=f,
                    file_name=os.path.basename(results["audio_path"]),
                    mime="audio/mp3",
                    key="direct_audio_dl",
                    use_container_width=True,
                )


def render_results(results: dict):

    if not results:
        return

    st.markdown("---")
    st.subheader("📊 AI Analysis Results")

    # ── Transcription metadata ─────────────────────────────────────────────────
    _render_metadata_row(results)

    nlp_skipped = results.get("nlp_skipped", False)
    if nlp_skipped:
        _render_language_notice(results)
        _render_bangla_analysis(results)

    st.markdown("")

    if not nlp_skipped:
        # ── Top-3 category predictions ─────────────────────────────────────────
        top_predictions = results.get("top_predictions", [])

        if top_predictions:
            st.markdown("**Content Category Predictions**")
            cols = st.columns(len(top_predictions))
            for col, pred in zip(cols, top_predictions):
                col.metric(
                    pred["category"],
                    f"{pred['confidence']}%",
                    help="Confidence score"
                )
        else:
            col1, col2 = st.columns(2)
            col1.metric("Predicted Category", results.get("category", "Unknown"))
            col2.metric("Confidence Score",   f"{results.get('confidence', 0)}%")

        # ── Keywords ───────────────────────────────────────────────────────────
        _render_keywords(results.get("keywords", []))

    # ── Transcript ─────────────────────────────────────────────────────────────
    with st.expander("📄 Transcript", expanded=False):
        st.write(results["transcript"])

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.markdown("#### 📥 Downloads")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        _render_video_download(results)

    with col2:
        _render_audio_download(results)

    with col3:
        subtitle_path = results.get("subtitle_path")
        if isinstance(subtitle_path, str) and os.path.isfile(subtitle_path):
            with open(subtitle_path, "rb") as f:
                st.download_button(
                    label="📝 Subtitles",
                    data=f,
                    file_name=f"{results['video_name']}.srt",
                    mime="text/plain",
                    use_container_width=True
                )
        else:
            st.caption("📝 Subtitles unavailable")

    with col4:
        st.download_button(
            label="📄 Transcript",
            data=results["transcript"],
            file_name=f"{results['video_name']}_transcript.txt",
            mime="text/plain",
            use_container_width=True
        )

    # ── Summary ────────────────────────────────────────────────────────────────
    if nlp_skipped:
        st.caption("🧠 Summary not available for this language.")
    else:
        with st.expander("🧠 AI Summary", expanded=True):
            st.write(results["summary"])

        st.download_button(
            label="Download Summary",
            data=results["summary"],
            file_name=f"{results['video_name']}_summary.txt",
            mime="text/plain"
        )


def render_sentiment(sentiment: dict):

    if not sentiment:
        return

    # app.py stores the sentiment next to the results and calls this function
    # separately; hide the section when the language gate skipped sentiment.
    if (st.session_state.get("results") or {}).get("nlp_skipped", False):
        return

    st.markdown("---")
    st.subheader("😊 Sentiment Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Sentiment", sentiment.get("label", "Unknown"))

    with col2:
        st.metric("Confidence Score", f"{sentiment.get('score', 0)}%")


def render_batch_results(batch: dict):

    if not batch:
        return

    results = batch.get("results", [])
    failed  = batch.get("failed", [])

    st.markdown("---")
    st.subheader("📦 Batch Results")

    # ── Summary metrics ────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Processed", len(results) + len(failed))
    col2.metric("Succeeded",       len(results))
    col3.metric("Failed",          len(failed))

    # ── Failed items ───────────────────────────────────────────────────────────
    if failed:
        st.markdown("---")
        with st.expander(f"⚠️ {len(failed)} failed", expanded=True):
            for item in failed:
                st.error(f"**{item['url']}**\n\n{item['error']}")

    if not results:
        return

    st.markdown("---")

    for i, result in enumerate(results, start=1):

        nlp_skipped = result.get("nlp_skipped", False)
        title_suffix = "" if nlp_skipped else f"  —  {result.get('category', '—')}"

        with st.expander(
            f"✅ {i}. {result['video_name']}{title_suffix}",
            expanded=False
        ):
            # Metadata row per video
            _render_metadata_row(result)

            if nlp_skipped:
                _render_language_notice(result)
                _render_bangla_analysis(result)

            st.markdown("")

            if not nlp_skipped:
                top_predictions = result.get("top_predictions", [])
                sentiment_label = result.get("sentiment", {}).get("label", "—")

                if top_predictions:
                    pred_cols = st.columns(len(top_predictions) + 1)
                    for col, pred in zip(pred_cols, top_predictions):
                        col.metric(pred["category"], f"{pred['confidence']}%")
                    pred_cols[-1].metric("Sentiment", sentiment_label)
                else:
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Category",   result.get("category", "—"))
                    col2.metric("Confidence", f"{result.get('confidence', 0)}%")
                    col3.metric("Sentiment",  sentiment_label)

                _render_keywords(result.get("keywords", []))

            with st.expander("📄 Transcript", expanded=False):
                st.write(result["transcript"])

            if not nlp_skipped:
                with st.expander("🧠 Summary", expanded=False):
                    st.write(result["summary"])

            st.markdown("**Downloads**")
            dl1, dl2, dl3, dl4 = st.columns(4)

            with dl1:
                with open(result["video_path"], "rb") as f:
                    st.download_button(
                        "🎬 Video", f,
                        file_name=os.path.basename(result["video_path"]),
                        mime="video/mp4",
                        key=f"batch_video_{i}",
                        use_container_width=True
                    )
            with dl2:
                with open(result["audio_path"], "rb") as f:
                    st.download_button(
                        "🎵 Audio", f,
                        file_name=os.path.basename(result["audio_path"]),
                        mime="audio/mp3",
                        key=f"batch_audio_{i}",
                        use_container_width=True
                    )
            with dl3:
                subtitle_path = result.get("subtitle_path")
                if isinstance(subtitle_path, str) and os.path.isfile(subtitle_path):
                    with open(subtitle_path, "rb") as f:
                        st.download_button(
                            "📝 Subtitles", f,
                            file_name=f"{result['video_name']}.srt",
                            mime="text/plain",
                            key=f"batch_subs_{i}",
                            use_container_width=True
                        )
                else:
                    st.caption("📝 Subtitles unavailable")
            with dl4:
                st.download_button(
                    "📄 Transcript",
                    data=result["transcript"],
                    file_name=f"{result['video_name']}_transcript.txt",
                    mime="text/plain",
                    key=f"batch_transcript_{i}",
                    use_container_width=True
                )