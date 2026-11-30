from pathlib import Path

# ── Base directory (always absolute, works from any launch location) ──────────
BASE_DIR = Path(__file__).parent

# ── Output folders ─────────────────────────────────────────────────────────────
OUTPUTS_DIR     = BASE_DIR / "outputs"
OUTPUTS_VIDEO   = OUTPUTS_DIR / "videos"
OUTPUTS_AUDIO   = OUTPUTS_DIR / "audios"
OUTPUTS_TRANS   = OUTPUTS_DIR / "transcripts"
OUTPUTS_SUMM    = OUTPUTS_DIR / "summaries"
OUTPUTS_SUBS    = OUTPUTS_DIR / "subtitles"

# ── Temp & model paths ─────────────────────────────────────────────────────────
TEMP_DIR        = BASE_DIR / "temp"
MODELS_DIR      = BASE_DIR / "models"

# ── Dataset path ────────────────────────────────────────────────────────────────
DATASET_PATH    = BASE_DIR / "data" / "media_dataset.csv"

# ── Model names ────────────────────────────────────────────────────────────────
WHISPER_MODEL      = "base"
SUMMARIZER_MODEL   = "sshleifer/distilbart-cnn-12-6"
SENTIMENT_MODEL    = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
SENTIMENT_MODEL_REVISION = "714eb0f"

# ── Content category model (Stage C plan v3, section 5) ───────────────────────
# "legacy_nb": the original English-only 5-class classifier (ml/predictor.py). Default.
# "multilingual_v1": multilingual e5-small topic model (ml/content_analyzer.py), English and
# Bangla, shown as Experimental. Rollback = set this back to "legacy_nb"; no code change needed.
CATEGORY_MODEL  = "legacy_nb"
CATEGORY_MODELS = ("legacy_nb", "multilingual_v1")
CONTENT_V1_DIR  = MODELS_DIR / "content_v1"   # heads, calibration, thresholds (encoder downloaded on first use)

# ── Language support ────────────────────────────────────────────────────
# Any language code not listed here is "unsupported".
LANGUAGE_SUPPORT = {"en": "supported", "bn": "experimental", "mixed": "experimental"}   # "mixed": only produced by segment routing
LANGUAGE_NAMES   = {"en": "English", "bn": "Bangla", "mixed": "Bangla and English (mixed)"}

# ── Bangla pathway (experimental; research/m2 A6 decision, commit f7355fd) ────
# Speech model: pinned to the full revision that A6 measured.
BANGLA_ASR_REPO     = "arijitx/wav2vec2-xls-r-300m-bengali"
BANGLA_ASR_REVISION = "45ed7c704f276acb9ed6ef234b66e67a1a2cb864"

# Silence-based segmentation: the A6 amendment 1 parameters (FFmpeg silencedetect).
SILENCE_NOISE_DB    = -35
SILENCE_MIN_S       = 0.5
SEGMENT_MIN_S       = 1.0
SEGMENT_MAX_S       = 15.0
SUBTITLE_MAX_WORDS  = 8        # CTC words per subtitle cue
# Shortest audio XLS-R can take: the receptive field of its CNN feature encoder (kernels 10,3,3,3,3,2,2 with strides 5,2,2,2,2,2,2).
# A shorter input raises "Kernel size can't be greater than actual input size" (seen on a very quiet clip, A7).
MODEL_MIN_INPUT_SAMPLES = 400  # 25 ms at 16 kHz

# Sentiment (BanglaMUSE CNN) and topic (SIB-Fleurs CNN, 7 classes). Experimental.
BANGLA_SENTIMENT_DIR = MODELS_DIR / "experimental" / "cnn_banglamuse"
BANGLA_TOPIC_DIR     = MODELS_DIR / "experimental" / "cnn_sib_fleurs_bn"

# Frozen text normaliser v1.0.2 that both CNNs were trained with (vendored, byte-identical).
NORMALISER_DIR = BASE_DIR / "nlp" / "vendor" / "normaliser_v1_0_2"
NORMALISER_SHA256 = {
    "m2_common.py":   "819d2cfad3121577d772675972ab272094d2716af26d40ed9012a6ffb991a62a",
    "m2_numparse.py": "fd16cb4780be8125b9ee06fb13d6ff27c677ea267f57149c05e71a1bec1f492d",
}

# Measured on read speech (research/m2 P2 full run, strict word error rate, 95 % interval).
BANGLA_WER = {
    "pooled":     (44.1, 43.0, 45.1),
    "banglamuse": (27.6, 26.7, 28.5),
    "sib_fleurs": (54.3, 53.1, 55.4),
}

# ── Language choice in the UI ──────────────────────────────────────────────────
# "auto" is the default and keeps the original behaviour (Whisper detects the language).
# A manual choice skips detection: "bn" goes straight to the Bangla pathway, "en" makes
# Whisper transcribe as English.
LANGUAGE_AUTO    = "auto"
LANGUAGE_CHOICES = {"auto": "Auto-detect", "bn": "Bangla", "en": "English"}

# ── Per-segment language routing (milestone item 4, B1; experimental) ─────────
# "file" (default) = the behaviour described above, nothing changes and the UI has no "Mixed" option.
# "segment" adds the "Mixed" choice: the audio is cut at silences, each segment gets a language (Bangla or
# English) from Whisper, short stretches are smoothed into their neighbours, and each run of one language is
# transcribed by that language's speech model (English: Whisper, Bangla: XLS-R). Auto is never routed.
# Mixed is NOT a third speech model: code-switched ASR is a separate item (B5). Rollback = set back to "file".
ASR_ROUTING       = "file"
ASR_ROUTING_MODES = ("file", "segment")
LANGUAGE_MIXED    = "mixed"
ROUTING_P_HIGH       = 0.70   # Bangla share (renormalised over bn+en) at or above this: Bangla; at or below 1 - this: English
ROUTING_MIN_RUN_S    = 3.0    # a run of one language shorter than this joins its neighbour across the smaller gap
ROUTING_MIN_SHARE    = 0.10   # both languages need at least this share of the speech for the result to be "mixed"
ROUTING_MIN_MASS     = 0.20   # P(bn) + P(en) below this (some other language or no speech): the segment is uncertain
ROUTING_DETECT_BATCH = 8      # segments per Whisper language-detection call
# Guard against non-speech and other-language segments (B1 follow-up): such a segment gets the label "other" and goes to
# Whisper (English), which returns an empty text for non-speech, instead of to the Bangla model. See docs/b1_routing/dev_clips_report.md.
# "none" | "top1" | "floor" | "nospeech" | "top1+nospeech"
ROUTING_GUARD        = "none"
ROUTING_FLOOR        = 0.5    # "floor": the raw Whisper probability of the segment's language must be at least this
ROUTING_NOSPEECH_MAX = 0.6    # "nospeech": a segment whose no-speech probability is at least this is "other"


def language_choices() -> dict:
    """The choices of the language radio: LANGUAGE_CHOICES, plus "Mixed" when segment routing is switched on."""
    choices = dict(LANGUAGE_CHOICES)
    if ASR_ROUTING == "segment":
        choices[LANGUAGE_MIXED] = "Mixed Bangla + English (experimental)"
    return choices
