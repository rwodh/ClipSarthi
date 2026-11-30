import os
import streamlit as st

from core.language import (
    BANGLA_NOTICE, MIXED_NOTICE, bangla_technical_notice, language_breakdown, language_notice, mixed_technical_notice,
)
from subtitle.subtitle_generator import parse_srt, timestamped_lines


def _mime_for(path: str, kind: str) -> str:
    """MIME type from the file's real extension (yt-dlp keeps whatever container it got)."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if not ext:
        return "application/octet-stream"
    sub = {"m4a": "mp4", "mp3": "mpeg", "mkv": "x-matroska", "opus": "ogg"}.get(ext, ext)
    return f"{kind}/{sub}"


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


def _render_language_notice(result: dict, compact: bool = False):
    """Shows why the English-only sections are hidden (info if experimental, warning otherwise).
    For Bangla the notice is one plain sentence and the technical text about the speech model sits under
    "Technical details" (a caption when ``compact``: the batch view is already an expander and they cannot nest)."""
    status = result.get("language_status", "supported")
    notice = language_notice(result.get("language"), status)
    if notice is None:
        return
    if status == "experimental":
        st.info(notice)
        if notice == BANGLA_NOTICE:
            if compact:
                st.caption(bangla_technical_notice())
            else:
                with st.expander("Technical details: speech recognition", expanded=False):
                    st.markdown(bangla_technical_notice())
        elif notice == MIXED_NOTICE:
            if compact:
                st.caption(mixed_technical_notice(result.get("routing")))
            else:
                with st.expander("Technical details: how Mixed works", expanded=False):
                    st.markdown(mixed_technical_notice(result.get("routing")))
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


VERDICT_TEXT = {"target_met": "target met", "target_not_confirmed": "target not confirmed", "target_not_met": "target not met"}
VALIDATED_ONLY = "Validated only for the research cross-validation models; whether this holds for the model used in the app has not been validated."
REAL_VIDEO = "Real-video reliability has not been measured: the checks used read speech only."


def bangla_task_view(name: str, task: dict, segments: int) -> dict:
    """What to show for one Bangla task (no Streamlit): {"state": "show" | "not_sure" | "unavailable", "sentence": one plain sentence,
    "details": the technical lines}. A label is shown only when the calibrated confidence is at least the task's threshold and the held-out
    check did not fail outright; below the threshold the sentence says "Not sure" and the label is not revealed."""
    calibration = task.get("calibration") or {}
    verdict = calibration.get("verdict")
    title = name.capitalize()
    if verdict == "target_not_met":
        state = "unavailable"
    elif task.get("abstain"):
        state = "not_sure"
    else:
        state = "show"
    if state == "show":
        sentence = f"{title} (experimental guess): {str(task['label']).capitalize()}."
    elif name == "topic" and state == "unavailable":
        sentence = "Topic: not available."
    else:
        sentence = f"{title}: Not sure."

    details = []
    threshold = task.get("threshold")
    if calibration:
        details.append(f"Confidence {task['confidence']}% (calibrated, temperature {task['temperature']:.2f}); "
                       + (f"a label is shown at {threshold * 100:.1f}% or more." if threshold is not None else "no threshold."))
    else:
        details.append(f"Confidence {task['confidence']}% (not calibrated: this model has no calibration or threshold).")
    if state == "not_sure":
        details.append("The confidence is below the threshold, so no label is shown.")
    elif state == "unavailable":
        details.append("The held-out check did not reach the target, so no label is shown.")
    elif name == "topic":
        details.append("Top 3: " + ", ".join(f"{p['category']} {p['confidence']}%" for p in task["top_predictions"][:3]) + ".")
    details.append(f"Based on {task['pieces']} pieces of text from {segments} speech segments.")
    if calibration:
        h = calibration["held_out"]
        details.append(f"Held-out check on read speech: precision {h['precision']:.3f} [{h['precision_ci95'][0]:.3f}, {h['precision_ci95'][1]:.3f}] "
                       f"at {h['coverage'] * 100:.1f}% coverage, against a target of {calibration['target_precision']}: **{VERDICT_TEXT.get(verdict, verdict)}**.")
        details.append(VALIDATED_ONLY)
    else:
        details.append("No held-out check exists for this model.")
    details.append(REAL_VIDEO)
    return {"state": state, "sentence": sentence, "details": details}


def is_multilingual_v1(result: dict) -> bool:
    """True for a result from the multilingual_v1 topic model (config.CATEGORY_MODEL)."""
    return result.get("category_model") == "multilingual_v1"


def topic_tiles(result: dict) -> list[dict]:
    """The topic tiles for a multilingual_v1 result: up to 3 topics above threshold, best first. Empty = Not sure."""
    return list(result.get("top_predictions") or [])[:3]


def _render_v1_topics(result: dict, compact: bool = False):
    """multilingual_v1 topics: up to 3 tiles above threshold, otherwise "Not sure"; always labelled Experimental."""
    topics = result.get("topics")
    st.markdown("**Content Category Predictions**")
    st.badge("Experimental", icon="🧪", color="orange")
    if not topics or not topics.get("success"):
        st.caption("Topics could not be computed" + (f": {topics['error']}" if topics and topics.get("error") else "."))
        return
    tiles = topic_tiles(result)
    if tiles:
        cols = st.columns(len(tiles))
        for col, pred in zip(cols, tiles):
            col.metric(pred["category"], f"{pred['confidence']}%", help="Calibrated confidence")
    else:
        st.metric("Predicted Category", "Not sure")


def _render_bangla_analysis(result: dict, compact: bool = False):
    """Experimental Bangla sentiment and topic. Single view: the sentiment sentence, its technical details collapsed, and the topic in a collapsed
    Experimental section. ``compact`` (the batch view, which is already an expander and Streamlit does not nest expanders): the same content as captions."""
    analysis = result.get("bangla_analysis")
    if not analysis:
        return

    st.markdown("**Sentiment and topic (Bangla)**")
    st.badge("Experimental", icon="🧪", color="orange")

    if not analysis.get("success"):
        st.caption(f"Sentiment and topic could not be computed: {analysis.get('error', 'unknown error')}")
        return

    sentiment = bangla_task_view("sentiment", analysis["sentiment"], analysis["segments"])
    topic = bangla_task_view("topic", analysis["topic"], analysis["segments"])
    st.markdown(sentiment["sentence"])
    show_cnn_topic = not is_multilingual_v1(result)       # multilingual_v1 replaces the 7-topic CNN
    if compact:
        for line in sentiment["details"]:
            st.caption(line)
        if not show_cnn_topic:
            st.caption(BANGLA_CREDITS)
            return
        st.markdown("**Experimental: topic**")
        st.markdown(topic["sentence"])
        for line in topic["details"]:
            st.caption(line)
        st.caption(BANGLA_CREDITS)
        return
    with st.expander("Technical details: sentiment", expanded=False):
        for line in sentiment["details"]:
            st.markdown(f"- {line}")
        st.caption(BANGLA_CREDITS)
    if not show_cnn_topic:
        return
    with st.expander("🧪 Experimental: topic", expanded=False):
        st.markdown(topic["sentence"])
        for line in topic["details"]:
            st.markdown(f"- {line}")


def _render_metadata_row(result: dict):
    """Renders the 4-column transcription metadata row."""
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Language",
        result.get("language", "—").upper()
    )
    col1.caption("Wrong language? Choose it manually above and run again.")
    if result.get("language_shares"):                         # a Mixed run: how the speech divides between the languages
        col1.caption(language_breakdown(result["language_shares"]))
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
    if result.get("routing_fallback"):                        # Mixed was chosen but routing could not decide
        st.info(
            f"Mixed routing could not decide ({result['routing_fallback']}), so the whole file was transcribed with "
            "Auto-detect instead."
        )


def timestamped_transcript(result: dict):
    """The transcript as "[mm:ss] text" lines built from the subtitle cues (the .srt the pipeline wrote), or None when
    there is no readable subtitle file. Same for every language."""
    path = result.get("subtitle_path")
    if not (isinstance(path, str) and os.path.isfile(path)):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            lines = timestamped_lines(parse_srt(f.read()))
    except (OSError, UnicodeDecodeError):
        return None
    return "\n".join(lines) or None


def _render_transcript(result: dict, key: str):
    """The transcript, with a 'Show timestamps' switch above it (off by default)."""
    if st.toggle("Show timestamps", value=False, key=key):
        text = timestamped_transcript(result)
        if text is not None:
            st.text(text)
            return
        st.caption("Timestamps are not available for this video (no subtitles were generated).")
    st.write(result["transcript"])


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
                    mime=_mime_for(prepared_video["path"], "video"),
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
                    mime=_mime_for(prepared_audio["path"], "audio"),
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
        if is_multilingual_v1(results) and results.get("topics") is not None:
            _render_v1_topics(results)

    st.markdown("")

    if not nlp_skipped:
        # ── Top-3 category predictions ─────────────────────────────────────────
        top_predictions = results.get("top_predictions", [])

        if is_multilingual_v1(results):
            _render_v1_topics(results)
        elif top_predictions:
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
        _render_transcript(results, key="show_timestamps")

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
                _render_language_notice(result, compact=True)
                _render_bangla_analysis(result, compact=True)
                if is_multilingual_v1(result) and result.get("topics") is not None:
                    _render_v1_topics(result, compact=True)

            st.markdown("")

            if not nlp_skipped:
                top_predictions = result.get("top_predictions", [])
                sentiment_label = result.get("sentiment", {}).get("label", "—")

                if is_multilingual_v1(result):
                    _render_v1_topics(result, compact=True)
                    st.metric("Sentiment", sentiment_label)
                elif top_predictions:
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
                _render_transcript(result, key=f"batch_timestamps_{i}")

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