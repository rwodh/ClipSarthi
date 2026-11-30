"""
Bangla speech recognition (experimental): XLS-R 300m Bengali, CTC, on CPU.

Chosen by the A6 decision in research/m2 (the only candidate that passed all five
criteria). The audio is cut at silences (transcription/segmenter.py), each segment is
decoded on its own, and the CTC word offsets give the subtitle timing. No language model.
"""

import os
import time

import numpy as np
import streamlit as st

from config import (
    BANGLA_ASR_REPO,
    BANGLA_ASR_REVISION,
    OUTPUTS_TRANS,
    SUBTITLE_MAX_WORDS,
)
from subtitle.subtitle_generator import cues_from_word_offsets
from transcription.segmenter import SAMPLE_RATE, segment_audio
from utils.logger import get_logger

logger = get_logger(__name__)


class BanglaModelUnavailable(RuntimeError):
    """The pinned Bangla speech model could not be loaded (for example: no network on first use)."""


@st.cache_resource
def _load_bangla_asr():
    """(processor, model), pinned to BANGLA_ASR_REVISION. About 1.3 GB on first use, then cached on disk."""
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    # The pinned revision has no model.safetensors, so transformers would start a background thread that downloads a
    # converted copy (about 1.26 GB) from a Hub pull request. The copy is never used: switch that conversion off.
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "true"
    try:
        processor = Wav2Vec2Processor.from_pretrained(BANGLA_ASR_REPO, revision=BANGLA_ASR_REVISION)
        model = Wav2Vec2ForCTC.from_pretrained(
            BANGLA_ASR_REPO, revision=BANGLA_ASR_REVISION, dtype=torch.float32
        ).eval()
    except Exception as e:
        raise BanglaModelUnavailable(
            f"The Bangla speech model ({BANGLA_ASR_REPO}, revision {BANGLA_ASR_REVISION[:8]}) "
            f"could not be loaded: {e}. The first Bangla job downloads about 1.3 GB, so it "
            "needs a network connection once."
        ) from e
    return processor, model


def min_input_samples(model_config) -> int:
    """The shortest input the CTC feature encoder can process: the receptive field of its convolution stack."""
    length = 1
    for kernel, stride in zip(reversed(model_config.conv_kernel), reversed(model_config.conv_stride)):
        length = (length - 1) * stride + kernel
    return length


def decode_segment(processor, model, audio) -> tuple[str, list[dict]]:
    """Greedy CTC decoding of one segment. Returns (text, words) with word times in seconds
    relative to the segment start: words = [{"text", "start", "end"}]."""
    import torch

    if len(audio) < min_input_samples(model.config):        # too short to hold speech, and the model would raise: nothing to decode
        return "", []
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.inference_mode():
        logits = model(inputs.input_values).logits
    decoded = processor.batch_decode(logits.argmax(dim=-1), output_word_offsets=True)
    seconds_per_frame = model.config.inputs_to_logits_ratio / processor.feature_extractor.sampling_rate
    words = [
        {
            "text": w["word"],
            "start": w["start_offset"] * seconds_per_frame,
            "end": w["end_offset"] * seconds_per_frame,
        }
        for w in decoded.word_offsets[0]
    ]
    return decoded.text[0].strip(), words


def decode_segments(processor, model, audio, segments) -> tuple[list[dict], list[dict]]:
    """Decode each (start, end) segment of a 16 kHz mono float32 array, skipping empty decodings.
    Returns (asr_segments, with_words): [{"start", "end", "text"}] and [{"start", "end", "words": [{"text", "start", "end"}]}],
    all times in seconds from the start of the audio. Shared by transcribe_bangla() and the routed (Mixed) path."""
    asr_segments, with_words = [], []
    for start, end in segments:
        chunk = np.asarray(audio[int(round(start * SAMPLE_RATE)):int(round(end * SAMPLE_RATE))], dtype="float32")
        text, words = decode_segment(processor, model, chunk)
        if not text:
            continue
        asr_segments.append({"start": start, "end": end, "text": text})
        with_words.append({
            "start": start,
            "end": end,
            "words": [{"text": w["text"], "start": start + w["start"], "end": start + w["end"]} for w in words],
        })
    return asr_segments, with_words


def transcribe_bangla(audio, audio_path, output_folder=str(OUTPUTS_TRANS)) -> dict:
    """Transcript, subtitle cues and the per-segment texts of a 16 kHz mono float32 array.

    The result has the shape of transcribe_audio()'s, plus "asr_segments" (one entry per
    non-empty speech segment, used for sentiment and topic) and "asr_model"."""
    t_start = time.time()
    processor, model = _load_bangla_asr()

    segments, n_silences = segment_audio(audio)
    asr_segments, with_words = decode_segments(processor, model, audio, segments)

    cues = cues_from_word_offsets(with_words, SUBTITLE_MAX_WORDS)
    transcript_text = " ".join(s["text"] for s in asr_segments)
    duration = round(len(audio) / SAMPLE_RATE, 1)
    processing_time = round(time.time() - t_start, 1)

    os.makedirs(output_folder, exist_ok=True)
    video_name = os.path.splitext(os.path.basename(audio_path))[0]
    transcript_path = os.path.join(output_folder, f"{video_name}.txt")
    with open(transcript_path, "w", encoding="utf-8") as f:
        f.write(transcript_text)

    logger.info(
        "Bangla transcription complete — segments=%d (silences=%d)  words=%d  took=%.1fs",
        len(asr_segments), n_silences, len(transcript_text.split()), processing_time,
    )
    return {
        "success":         True,
        "transcript":      transcript_text,
        "segments":        cues,
        "asr_segments":    asr_segments,
        "transcript_path": transcript_path,
        "language":        "bn",
        "duration":        duration,
        "word_count":      len(transcript_text.split()),
        "processing_time": processing_time,
        "asr_model":       {"repo": BANGLA_ASR_REPO, "revision": BANGLA_ASR_REVISION},
    }
