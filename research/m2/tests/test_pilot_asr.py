"""Tests for the model backends without downloading any model.

Whisper: fake model and processor, to check the arguments and the fallback path.
CTC: a tiny randomly initialised Wav2Vec2ForCTC with a hand-made vocabulary, which runs the real
transformers code (feature extraction, forward pass, argmax, decode)."""
import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from research.m2 import pilot, pilot_asr as pa  # noqa: E402

AUDIO = (0.1 * np.sin(np.arange(16000) / 15)).astype("float32")


class FakeWhisper:
    def __init__(self, accept_language=True):
        self.accept_language, self.calls = accept_language, []

    def generate(self, feats, **kw):
        self.calls.append((tuple(feats.shape), kw))
        if "language" in kw and not self.accept_language:
            raise ValueError("Cannot find a language-to-id mapping in the generation config")
        return torch.tensor([[1, 2, 3, 4]])


class FakeProcessor:
    def __init__(self):
        self.feature_extractor = lambda audio, sampling_rate, return_tensors: types.SimpleNamespace(
            input_features=torch.zeros(1, 80, 3000))

    def batch_decode(self, ids, skip_special_tokens=True):
        return ["  আমি ভাত খাই "]

    def get_decoder_prompt_ids(self, language, task):
        return [(1, 50302), (2, 50359)]


def _lm(accept_language=True, device="cpu", dtype="float32"):
    spec = {"id": "fake/whisper", "family": "whisper"}
    return pa.LoadedModel(spec, FakeWhisper(accept_language), FakeProcessor(), device, dtype, "abc", 1.0)


def test_whisper_gets_language_and_task_and_the_decoding_config():
    lm = _lm()
    cfg = pilot.WHISPER_CONFIGS["beam5"]
    out = lm.transcribe(AUDIO, cfg)
    assert out["hypothesis"] == "আমি ভাত খাই" and out["seconds"] > 0 and out["n_output_tokens"] == 4
    shape, kw = lm.model.calls[0]
    assert shape == (1, 80, 3000)
    assert kw == {"num_beams": 5, "do_sample": False, "language": "bn", "task": "transcribe"}
    assert lm.prompt_path == "language_task"


def test_whisper_falls_back_to_forced_decoder_ids_and_remembers_it():
    lm = _lm(accept_language=False)
    lm.transcribe(AUDIO, pilot.WHISPER_CONFIGS["greedy"])
    lm.transcribe(AUDIO, pilot.WHISPER_CONFIGS["greedy"])
    assert lm.prompt_path == "forced_decoder_ids"
    kws = [kw for _, kw in lm.model.calls]
    assert "language" in kws[0] and "forced_decoder_ids" in kws[1]            # tried once, then fell back
    assert "language" not in kws[2] and kws[2]["forced_decoder_ids"] == [(1, 50302), (2, 50359)]


def test_a_failure_after_the_prompt_path_is_known_is_not_swallowed():
    lm = _lm()
    lm.transcribe(AUDIO, pilot.WHISPER_CONFIGS["greedy"])
    lm.accept_language = False
    lm.model.accept_language = False
    with pytest.raises(ValueError):
        lm.transcribe(AUDIO, pilot.WHISPER_CONFIGS["greedy"])


def test_revision_check(monkeypatch):
    import huggingface_hub

    class Api:
        def model_info(self, repo):
            return types.SimpleNamespace(sha="e37978b9" + "0" * 32)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert pa.resolve_revision("openai/whisper-base", "e37978b9").startswith("e37978b9")
    with pytest.raises(pa.RevisionMismatch):
        pa.resolve_revision("openai/whisper-base", "deadbeef")
    assert pa.resolve_revision("openai/whisper-base", "deadbeef", allow_drift=True)


@pytest.fixture(scope="module")
def tiny_ctc(tmp_path_factory):
    from transformers import Wav2Vec2Config, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor

    d = tmp_path_factory.mktemp("ctc")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4, "ক": 5, "খ": 6, "গ": 7}
    (d / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    tok = Wav2Vec2CTCTokenizer(str(d / "vocab.json"), word_delimiter_token="|")
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True,
                                  return_attention_mask=False)
    cfg = Wav2Vec2Config(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, conv_dim=(8, 8), conv_stride=(5, 4), conv_kernel=(10, 4),
                         num_feat_extract_layers=2, num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2,
                         pad_token_id=0, ctc_loss_reduction="mean")
    torch.manual_seed(0)
    return Wav2Vec2ForCTC(cfg).eval(), Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)


def test_ctc_path_runs_real_transformers_code(tiny_ctc):
    model, processor = tiny_ctc
    lm = pa.LoadedModel(pilot.MODELS[2], model, processor, "cpu", "float32", "abc", 0.5)
    out = lm.transcribe(AUDIO, pilot.CTC_CONFIGS["ctc_greedy"])
    assert isinstance(out["hypothesis"], str) and out["seconds"] > 0 and out["n_output_tokens"] > 0
    with torch.inference_mode():
        manual = model(processor(AUDIO, sampling_rate=16000, return_tensors="pt").input_values).logits.argmax(-1)
    assert out["hypothesis"] == processor.batch_decode(manual)[0].strip()


def test_free_model_drops_references(tiny_ctc):
    model, processor = tiny_ctc
    lm = pa.LoadedModel(pilot.MODELS[2], model, processor, "cpu", "float32", "abc", 0.5)
    pa.free_model(lm)
    assert lm.model is None and lm.processor is None
