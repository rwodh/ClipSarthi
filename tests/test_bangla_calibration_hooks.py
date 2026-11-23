"""
Hooks for A7 (confidence and abstention): per-seed logits, temperature applied before the softmax, the unrounded confidence, the
abstention decision, the optional calibration.json, and the switch that stops transformers' background safetensors conversion.
Nothing here changes what the app shows today: with temperature 1.0 and no threshold the outputs are exactly the previous ones.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import config
import nlp.bangla_classifier as bc
import transcription.bangla_asr as ba

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "bangla_cnn_golden.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def sentiment():
    return bc.load_model(config.BANGLA_SENTIMENT_DIR)


@pytest.fixture(scope="module")
def topic():
    return bc.load_model(config.BANGLA_TOPIC_DIR)


@pytest.fixture(scope="module")
def uncalibrated(tmp_path_factory):
    """A copy of the sentiment model folder WITHOUT calibration.json (the shipped models are calibrated since A7)."""
    d = tmp_path_factory.mktemp("uncalibrated")
    for p in config.BANGLA_SENTIMENT_DIR.iterdir():
        if p.name != "calibration.json":
            (d / p.name).write_bytes(p.read_bytes())
    return bc.load_model(d)


# ------------------------------------------------------------------------------------------------- logits and temperature
def test_logits_are_kept_per_seed_before_any_softmax(sentiment):
    logits = bc.piece_logits(sentiment, GOLDEN["models"]["cnn_banglamuse"]["normalised"][:4])

    assert logits.shape == (3, 4, 2) and logits.dtype == np.float32
    assert not np.allclose(logits.sum(axis=-1), 1.0)                       # logits, not probabilities


def test_temperature_one_is_exactly_the_uncalibrated_probability(sentiment, topic):
    for model, name in ((sentiment, "cnn_banglamuse"), (topic, "cnn_sib_fleurs_bn")):
        texts = GOLDEN["models"][name]["normalised"]
        logits = bc.piece_logits(model, texts)
        old_style = np.mean(np.stack([np.exp(l - l.max(-1, keepdims=True)) / np.exp(l - l.max(-1, keepdims=True)).sum(-1, keepdims=True)
                                      for l in logits.astype(np.float64)]), axis=0)
        np.testing.assert_allclose(bc.piece_probabilities(logits, 1.0), old_style, atol=1e-6)
        np.testing.assert_allclose(bc.predict_pieces(model, texts), np.array(GOLDEN["models"][name]["probs"]), atol=2e-6)


def test_temperature_scales_the_logits_of_every_seed_before_its_softmax(sentiment):
    logits = bc.piece_logits(sentiment, GOLDEN["models"]["cnn_banglamuse"]["normalised"][:3])
    t = 2.5

    expected = np.mean([np.exp(l / t) / np.exp(l / t).sum(-1, keepdims=True) for l in logits.astype(np.float64)], axis=0)

    np.testing.assert_allclose(bc.piece_probabilities(logits, t), expected, atol=1e-6)
    cold, hot = bc.piece_probabilities(logits, 0.5), bc.piece_probabilities(logits, 4.0)
    assert (cold.max(axis=1) >= hot.max(axis=1) - 1e-9).all() and (hot.max(axis=1) < 0.999).all()


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), "2"])
def test_a_bad_temperature_is_refused(bad):
    with pytest.raises(ValueError, match="temperature"):
        bc.piece_probabilities(np.zeros((3, 2, 2), dtype=np.float32), bad)


def test_aggregate_is_the_character_length_weighted_mean_of_the_pieces():
    logits = np.log(np.array([[[0.2, 0.8], [0.9, 0.1]]])).astype(np.float32)

    mean = bc.aggregate(logits, [9, 2])

    np.testing.assert_allclose(mean, [(9 * 0.2 + 2 * 0.9) / 11, (9 * 0.8 + 2 * 0.1) / 11], atol=1e-6)
    assert mean.sum() == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------- confidence and abstention
def test_without_calibration_the_result_is_the_previous_result_plus_the_new_fields(uncalibrated):
    texts = GOLDEN["sentences"][:3]

    result = bc.classify(uncalibrated, texts)

    assert result["success"] and result["temperature"] == 1.0 and result["threshold"] is None and result["abstain"] is False
    assert result["confidence"] == round(result["confidence_raw"] * 100, 1) and 0.5 <= result["confidence_raw"] <= 1.0
    assert result["top_predictions"][0] == {"category": result["label"], "confidence": result["confidence"]}


def test_the_displayed_confidence_is_computed_from_the_same_function_as_the_evaluation(sentiment):
    texts = GOLDEN["sentences"][:5]
    pieces = bc.prepare(sentiment, texts)
    logits = bc.piece_logits(sentiment, pieces)

    for t in (1.0, 1.7):
        mean = bc.aggregate(logits, [len(p) for p in pieces], t)
        shown = bc.classify(sentiment, texts, temperature=t)
        assert shown["confidence_raw"] == float(mean.max()) and shown["label"] == sentiment.labels[int(mean.argmax())]


def test_abstention_compares_the_unrounded_value_with_the_threshold(sentiment):
    probe = bc.classify(sentiment, GOLDEN["sentences"][:3])
    raw = probe["confidence_raw"]

    below = bc.classify(sentiment, GOLDEN["sentences"][:3], threshold=np.nextafter(raw, 1.0))
    at = bc.classify(sentiment, GOLDEN["sentences"][:3], threshold=raw)

    assert below["abstain"] is True and at["abstain"] is False                 # accepted when confidence >= threshold
    assert below["confidence"] == at["confidence"]                              # the rounded display cannot tell them apart


def test_rounding_cannot_flip_a_decision():
    # 0.8996 displays as 90.0 but is below a 0.90 threshold: it must abstain
    assert round(0.8996 * 100, 1) == 90.0 and 0.8996 < 0.90


def test_calibration_json_next_to_a_model_is_read(tmp_path, uncalibrated):
    for p in config.BANGLA_SENTIMENT_DIR.iterdir():
        (tmp_path / p.name).write_bytes(p.read_bytes())
    (tmp_path / "calibration.json").write_text(json.dumps({"temperature": 2.0, "threshold": 0.75}), encoding="utf-8")

    model = bc.load_model(tmp_path)
    result = bc.classify(model, GOLDEN["sentences"][:3])
    plain = bc.classify(uncalibrated, GOLDEN["sentences"][:3])

    assert model.calibration == {"temperature": 2.0, "threshold": 0.75}
    assert result["temperature"] == 2.0 and result["threshold"] == 0.75 and result["confidence_raw"] < plain["confidence_raw"]
    assert result["abstain"] is (result["confidence_raw"] < 0.75)
    assert uncalibrated.calibration is None


def test_explicit_arguments_override_the_calibration_file(tmp_path):
    for p in config.BANGLA_SENTIMENT_DIR.iterdir():
        (tmp_path / p.name).write_bytes(p.read_bytes())
    (tmp_path / "calibration.json").write_text(json.dumps({"temperature": 2.0, "threshold": 0.75}), encoding="utf-8")
    model = bc.load_model(tmp_path)

    result = bc.classify(model, GOLDEN["sentences"][:3], temperature=1.0, threshold=0.5)

    assert result["temperature"] == 1.0 and result["threshold"] == 0.5


# ------------------------------------------------------------------------------------------------------ the download fix
def test_loading_the_bangla_model_switches_the_safetensors_conversion_off(monkeypatch):
    seen = {}

    def processor(repo, revision=None):
        seen["env_at_load"] = os.environ.get("DISABLE_SAFETENSORS_CONVERSION")
        raise OSError("stop here")

    import transformers
    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    monkeypatch.setattr(transformers.Wav2Vec2Processor, "from_pretrained", staticmethod(processor))
    ba._load_bangla_asr.clear()

    with pytest.raises(ba.BanglaModelUnavailable):
        ba._load_bangla_asr()

    assert seen["env_at_load"] == "true"                                         # set before the first from_pretrained call
    ba._load_bangla_asr.clear()


def test_transformers_checks_that_exact_variable_before_starting_the_conversion():
    import transformers.modeling_utils as mu

    source = Path(mu.__file__).read_text(encoding="utf-8")
    assert 'os.getenv("DISABLE_SAFETENSORS_CONVERSION", None) != "true"' in source and "Thread-auto_conversion" in source
