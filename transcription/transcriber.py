import os
import time
import streamlit as st
import whisper

from config import OUTPUTS_TRANS, WHISPER_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)


@st.cache_resource
def _load_whisper(model_name: str = "base"):
    return whisper.load_model(model_name)


def transcribe_audio(audio_path, model_name=WHISPER_MODEL, output_folder=str(OUTPUTS_TRANS)):

    os.makedirs(output_folder, exist_ok=True)

    try:
        model = _load_whisper(model_name)

        t_start = time.time()
        result  = model.transcribe(audio_path)
        t_end   = time.time()

        transcript_text  = result["text"]
        segments         = result.get("segments", [])
        language         = result.get("language", "unknown")
        duration         = round(segments[-1]["end"], 1) if segments else 0.0
        word_count       = len(transcript_text.split())
        processing_time  = round(t_end - t_start, 1)

        video_name = os.path.splitext(os.path.basename(audio_path))[0]
        transcript_path = os.path.join(output_folder, f"{video_name}.txt")

        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript_text)

        logger.info(
            "Transcription complete — lang=%s  duration=%.1fs  words=%d  took=%.1fs",
            language, duration, word_count, processing_time
        )

        return {
            "success":         True,
            "transcript":      transcript_text,
            "segments":        segments,
            "transcript_path": transcript_path,
            "language":        language,
            "duration":        duration,
            "word_count":      word_count,
            "processing_time": processing_time,
        }

    except Exception as e:
        logger.exception("Transcription failed for: %s", audio_path)
        return {"success": False, "error": str(e)}