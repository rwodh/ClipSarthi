"""Model backends for the P2 pilot (Kaggle GPU). Whisper-family seq2seq and CTC.

Heavy imports (torch, transformers) are inside the functions, so this file imports
anywhere. Batch size is 1 on purpose: per-clip timing is then clean.

    lm = load_model(spec, device, revision)
    lm.warm_up(audio)                       # not timed, not recorded
    out = lm.transcribe(audio, config)      # {"hypothesis", "seconds", "n_output_tokens", ...}
"""
from __future__ import annotations

import gc
import time

SAMPLE_RATE = 16000


class RevisionMismatch(RuntimeError):
    pass


def resolve_revision(repo_id: str, prefix: str, allow_drift: bool = False) -> str:
    """Full commit hash of the repository's main branch. It must start with the revision whose
    model card was reviewed (model_contamination.md); a moved model needs a new review."""
    from huggingface_hub import HfApi

    sha = HfApi().model_info(repo_id).sha
    if not sha.startswith(prefix) and not allow_drift:
        raise RevisionMismatch(f"{repo_id}: main is {sha}, the reviewed revision starts with {prefix}")
    return sha


class LoadedModel:
    def __init__(self, spec, model, processor, device, dtype_name, revision, load_seconds):
        self.spec, self.model, self.processor = spec, model, processor
        self.device, self.dtype_name, self.revision = device, dtype_name, revision
        self.load_seconds = load_seconds
        self.prompt_path = None             # whisper: how language and task reach generate()

    # ------------------------------------------------------------------ helpers
    def _sync(self):
        if self.device == "cuda":
            import torch

            torch.cuda.synchronize()

    def _to_input(self, tensor):
        import torch

        t = tensor.to(self.device)
        return t.to(torch.float16) if (self.dtype_name == "float16" and t.is_floating_point()) else t

    # ---------------------------------------------------------------- whisper
    def _generate_whisper(self, feats, config):
        base = {"num_beams": config["num_beams"], "do_sample": config["do_sample"]}
        if self.prompt_path in (None, "language_task"):
            try:
                ids = self.model.generate(feats, language=config["language"], task=config["task"], **base)
                self.prompt_path = "language_task"
                return ids
            except (ValueError, AttributeError, TypeError, KeyError):
                if self.prompt_path == "language_task":
                    raise
        forced = self.processor.get_decoder_prompt_ids(language=config["language"], task=config["task"])
        ids = self.model.generate(feats, forced_decoder_ids=forced, **base)
        self.prompt_path = "forced_decoder_ids"
        return ids

    def _transcribe_whisper(self, audio, config):
        feats = self.processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE,
                                                 return_tensors="pt").input_features
        feats = self._to_input(feats)
        ids = self._generate_whisper(feats, config)
        text = self.processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return text, int(ids.shape[-1]), {}

    # -------------------------------------------------------------------- ctc
    def _transcribe_ctc(self, audio, config):
        inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        values = self._to_input(inputs.input_values)
        logits = self.model(values).logits
        ids = logits.argmax(dim=-1)
        text = self.processor.batch_decode(ids)[0].strip()
        return text, int(ids.shape[-1]), {}

    # ----------------------------------------------------------------- public
    def transcribe(self, audio, config) -> dict:
        """Seconds cover feature extraction, the forward pass or generation, and decoding to
        text; they exclude model loading and reading the audio file."""
        import torch

        fn = self._transcribe_whisper if self.spec["family"] == "whisper" else self._transcribe_ctc
        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            text, n_out, extra = fn(audio, config)
        self._sync()
        return {"hypothesis": text, "seconds": time.perf_counter() - t0, "n_output_tokens": n_out, **extra}

    def warm_up(self, audio, config) -> dict:
        return self.transcribe(audio, config)

    def probe_prompt(self, audio, config):
        """The decoder prompt the model really received on its first step, as token strings
        (for example ``<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>``).

        Read from a forward pre-hook, because generate() does not return the prompt in every
        transformers version. Not timed, not recorded as a result. Returns None for CTC models
        and when the hook saw no ``decoder_input_ids`` (the caller must treat that as unverified)."""
        import torch

        if self.spec["family"] != "whisper":
            return None
        seen = []

        def hook(module, args, kwargs):
            ids = kwargs.get("decoder_input_ids")
            if ids is not None and not seen:
                seen.append([int(i) for i in ids[0]])

        handle = self.model.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            feats = self._to_input(self.processor.feature_extractor(
                audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features)
            with torch.inference_mode():
                self._generate_whisper(feats, config)
        finally:
            handle.remove()
        if not seen:
            return None
        return "".join(self.processor.tokenizer.convert_ids_to_tokens(seen[0]))


def load_model(spec: dict, device: str, revision: str) -> LoadedModel:
    """Whisper in float16 on GPU (float32 on CPU); CTC always float32.
    XLS-R is loaded with Wav2Vec2Processor, never the LM processor: no language model."""
    import torch

    t0 = time.perf_counter()
    if spec["family"] == "whisper":
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(spec["id"], revision=revision)
        model = WhisperForConditionalGeneration.from_pretrained(spec["id"], revision=revision,
                                                                torch_dtype=dtype)
    elif spec["family"] == "ctc":
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        dtype = torch.float32
        processor = Wav2Vec2Processor.from_pretrained(spec["id"], revision=revision)
        model = Wav2Vec2ForCTC.from_pretrained(spec["id"], revision=revision, torch_dtype=dtype)
    else:
        raise ValueError(f"unknown model family {spec['family']!r}")
    model = model.to(device).eval()
    return LoadedModel(spec, model, processor, device, str(dtype).replace("torch.", ""), revision,
                       time.perf_counter() - t0)


def free_model(lm: LoadedModel) -> None:
    lm.model = lm.processor = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
