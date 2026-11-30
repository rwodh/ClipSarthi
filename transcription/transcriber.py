import os
import time
import streamlit as st
import whisper

import config
from config import LANGUAGE_AUTO, LANGUAGE_CHOICES, LANGUAGE_MIXED, OUTPUTS_TRANS, WHISPER_MODEL
from utils.logger import get_logger

logger = get_logger(__name__)

BANGLA_CODE = "bn"


@st.cache_resource
def _load_whisper(model_name: str = "base"):
    return whisper.load_model(model_name)


def detect_language(model, audio):
    """
    The language Whisper would detect for this audio: the same routine transcribe() runs
    when no language is given (first 30 s, highest-probability language). Returns
    (code, probability).
    """
    import torch

    dtype = torch.float32 if model.device == torch.device("cpu") else torch.float16
    mel = whisper.log_mel_spectrogram(audio, model.dims.n_mels, padding=whisper.audio.N_SAMPLES)
    segment = whisper.audio.pad_or_trim(mel, whisper.audio.N_FRAMES).to(model.device).to(dtype)
    _, probs = model.detect_language(segment)
    code = max(probs, key=probs.get)
    return code, float(probs[code])


def transcribe_audio(audio_path, model_name=WHISPER_MODEL, output_folder=str(OUTPUTS_TRANS), language=LANGUAGE_AUTO):
    """
    ``language`` is the user's choice: "auto" (default, Whisper detects the language), "bn" or "en".
    A manual choice skips detection: "bn" goes straight to the Bangla pathway (Whisper is not even
    loaded), "en" makes Whisper transcribe as English. "mixed" (only when config.ASR_ROUTING is "segment")
    routes each stretch of the audio to the Bangla or the English speech model.
    """

    os.makedirs(output_folder, exist_ok=True)

    try:
        if language not in LANGUAGE_CHOICES and language != LANGUAGE_MIXED:
            raise ValueError(f"Unknown language choice: {language!r} (expected one of {sorted(LANGUAGE_CHOICES)})")

        if language == LANGUAGE_MIXED:
            if config.ASR_ROUTING != "segment":
                raise ValueError("Mixed-language routing is switched off (config.ASR_ROUTING is not 'segment')")
            from transcription.routed_transcriber import transcribe_mixed
            return transcribe_mixed(audio_path, model_name, output_folder)

        if language == BANGLA_CODE:
            logger.info("Language chosen manually: Bangla — using the Bangla pathway without detection")
            from transcription.bangla_asr import transcribe_bangla
            return transcribe_bangla(whisper.load_audio(audio_path), audio_path, output_folder)

        model = _load_whisper(model_name)

        if language == LANGUAGE_AUTO:
            # Bangla goes to the experimental Bangla pathway; every other language takes the
            # unchanged Whisper path below. If detection itself fails, the unchanged path runs.
            try:
                audio = whisper.load_audio(audio_path)
                detected, probability = detect_language(model, audio)
            except Exception:
                logger.exception("Language detection failed for %s — using the default path", audio_path)
                audio, detected, probability = None, None, 0.0
            if detected == BANGLA_CODE:
                logger.info("Detected Bangla (p=%.2f) — using the Bangla pathway", probability)
                from transcription.bangla_asr import transcribe_bangla
                return transcribe_bangla(audio, audio_path, output_folder)

        t_start = time.time()
        if language == LANGUAGE_AUTO:
            result = model.transcribe(audio_path)
        else:
            logger.info("Language chosen manually: %s — detection skipped", language)
            result = model.transcribe(audio_path, language=language)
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