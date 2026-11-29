"""Release the speech models once transcription is done (multilingual_v1 path only).

Whisper and XLS-R are only needed while the audio is transcribed. On the multilingual_v1 path the
pipeline calls release_asr_models() right after transcription so their memory is free before the
topic, sentiment and summary steps run on an 8 GB laptop. The legacy_nb path never calls it, so its
behaviour is unchanged. The next video loads the speech model again (from the local disk cache).
"""
import gc

from utils.logger import get_logger

logger = get_logger(__name__)


def release_asr_models() -> list[str]:
    """Drop the cached Whisper and XLS-R models and return the names that were cleared."""
    cleared = []
    try:
        from transcription.transcriber import _load_whisper
        from transcription.bangla_asr import _load_bangla_asr
        for name, loader in (("whisper", _load_whisper), ("xlsr_bangla", _load_bangla_asr)):
            try:
                loader.clear()
                cleared.append(name)
            except Exception:
                logger.exception("Could not clear the %s model cache", name)
    finally:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    logger.info("Released speech models: %s", ", ".join(cleared) or "none")
    return cleared
