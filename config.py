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

# ── Language support ────────────────────────────────────────────────────
# Any language code not listed here is "unsupported".
LANGUAGE_SUPPORT = {"en": "supported", "bn": "experimental"}
LANGUAGE_NAMES   = {"en": "English", "bn": "Bangla"}
