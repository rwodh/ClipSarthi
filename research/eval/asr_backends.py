"""Three ASR systems behind one interface: load(), transcribe(audio), close().

Settings follow research/eval/README (methodology): greedy decoding,
temperature 0.0, no conditioning on previous text, language en, 4 CPU threads.
Heavy imports are lazy so each worker process imports only what it needs.
"""
from __future__ import annotations

from pathlib import Path

THREADS = 4

SYSTEMS = {
    "A": {"name": "openai-whisper-base", "kind": "openai", "model": "base"},
    "B": {"name": "faster-whisper-base-int8", "kind": "faster", "model": "Systran/faster-whisper-base"},
    "C": {"name": "faster-whisper-small-int8", "kind": "faster", "model": "Systran/faster-whisper-small"},
}


class OpenAIWhisper:
    def __init__(self, model: str):
        self.model_name = model
        self.model = None

    def load(self):
        import torch
        import whisper

        torch.set_num_threads(THREADS)
        ckpt = Path.home() / ".cache" / "whisper" / f"{self.model_name}.pt"
        if not ckpt.exists():  # never let openai-whisper reach for the network
            raise FileNotFoundError(f"{ckpt} missing; refusing to download")
        self.model = whisper.load_model(str(ckpt), device="cpu")

    def transcribe(self, audio) -> dict:
        r = self.model.transcribe(
            audio,
            language="en",
            task="transcribe",
            fp16=False,
            temperature=0.0,
            condition_on_previous_text=False,
            verbose=None,
        )
        segs = [
            {
                "start": s["start"],
                "end": s["end"],
                "text": s["text"],
                "avg_logprob": s["avg_logprob"],
                "no_speech_prob": s["no_speech_prob"],
                "compression_ratio": s["compression_ratio"],
            }
            for s in r["segments"]
        ]
        return {"text": r["text"].strip(), "segments": segs}

    def close(self):
        self.model = None


class FasterWhisper:
    def __init__(self, model: str):
        self.repo = model
        self.model = None

    def load(self):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        path = snapshot_download(self.repo, local_files_only=True)
        self.model = WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=THREADS)

    def transcribe(self, audio) -> dict:
        gen, _info = self.model.transcribe(
            audio,
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            language="en",
            task="transcribe",
        )
        segs = [
            {
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "avg_logprob": s.avg_logprob,
                "no_speech_prob": s.no_speech_prob,
                "compression_ratio": s.compression_ratio,
            }
            for s in gen  # generator: decoding happens here, so it is inside the timed call
        ]
        return {"text": "".join(s["text"] for s in segs).strip(), "segments": segs}

    def close(self):
        self.model = None


def make_backend(key: str):
    cfg = SYSTEMS[key]
    return (OpenAIWhisper if cfg["kind"] == "openai" else FasterWhisper)(cfg["model"])
