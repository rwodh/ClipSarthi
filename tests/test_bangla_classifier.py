"""
Bangla sentiment and topic (nlp.bangla_classifier) and the vendored normaliser (nlp.bangla_normaliser).

The golden file holds the predictions of the research loader (research/m2/p3_app.py) on fixed
sentences; the app's own loader must reproduce them. The normaliser files must be byte-identical
to the frozen v1.0.2 (hash test).
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import config
import nlp.bangla_classifier as bc
import nlp.bangla_normaliser as bn

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "bangla_cnn_golden.json").read_text(encoding="utf-8"))
MODEL_DIRS = {"cnn_banglamuse": config.BANGLA_SENTIMENT_DIR, "cnn_sib_fleurs_bn": config.BANGLA_TOPIC_DIR}


# ---------------------------------------------------------------------------------------- the vendored normaliser
def test_vendored_normaliser_files_match_the_frozen_hashes():
    assert config.NORMALISER_SHA256 == {
        "m2_common.py":   "819d2cfad3121577d772675972ab272094d2716af26d40ed9012a6ffb991a62a",
        "m2_numparse.py": "fd16cb4780be8125b9ee06fb13d6ff27c677ea267f57149c05e71a1bec1f492d",
    }
    for name, expected in config.NORMALISER_SHA256.items():
        assert bn.file_hash(config.NORMALISER_DIR / name) == expected
    bn.verify_vendored_files()


def test_a_changed_normaliser_file_is_refused(tmp_path, monkeypatch):
    for name in config.NORMALISER_SHA256:
        (tmp_path / name).write_bytes((config.NORMALISER_DIR / name).read_bytes())
    (tmp_path / "m2_numparse.py").write_bytes((tmp_path / "m2_numparse.py").read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(bn, "NORMALISER_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="m2_numparse.py differs from the frozen version"):
        bn.verify_vendored_files()


def test_crlf_line_endings_do_not_count_as_a_change(tmp_path, monkeypatch):
    for name in config.NORMALISER_SHA256:
        (tmp_path / name).write_bytes((config.NORMALISER_DIR / name).read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(bn, "NORMALISER_DIR", tmp_path)

    bn.verify_vendored_files()


def test_the_normaliser_loads_unchanged_and_gives_the_golden_strict_text():
    assert bn.normaliser_version() == GOLDEN["normaliser_version"] == "1.0.2"
    for name, model in GOLDEN["models"].items():
        assert [bn.normalise_strict(s) for s in GOLDEN["sentences"]] == model["normalised"], name


# ------------------------------------------------------------------------------------------------- the model files
def test_model_files_are_byte_identical_to_the_research_models_and_each_under_1_mb():
    for name, directory in MODEL_DIRS.items():
        for file, expected in GOLDEN["models"][name]["pt_sha256"].items():
            data = (directory / file).read_bytes()
            assert hashlib.sha256(data).hexdigest() == expected, (name, file)
            assert len(data) < 1_000_000
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        assert cfg["status"] == "Experimental"


@pytest.fixture(scope="module")
def models():
    return {"cnn_banglamuse": bc.load_model(config.BANGLA_SENTIMENT_DIR), "cnn_sib_fleurs_bn": bc.load_model(config.BANGLA_TOPIC_DIR)}


def test_models_load_strictly_with_their_labels_and_licences(models):
    sentiment, topic = models["cnn_banglamuse"], models["cnn_sib_fleurs_bn"]
    assert sentiment.labels == ["negative", "positive"] and sentiment.max_length == 64 and sentiment.licence == "CC BY 4.0"
    assert len(topic.labels) == 7 and topic.max_length == 256 and topic.licence == "CC BY-SA 4.0"
    assert len(sentiment.networks) == len(topic.networks) == 3
    assert all(not net.training for model in models.values() for net in model.networks)


def test_predictions_equal_the_research_loaders_golden_values(models):
    for name, model in models.items():
        gold = GOLDEN["models"][name]
        probs = bc.predict_pieces(model, gold["normalised"])
        assert model.labels == gold["labels_order"]
        np.testing.assert_allclose(probs, np.array(gold["probs"]), atol=2e-6)
        assert [model.labels[i] for i in probs.argmax(axis=1)] == gold["predicted"]


# ------------------------------------------------------------------------------------------ splitting into pieces
def test_pieces_are_cut_at_word_boundaries_and_never_exceed_the_limit():
    pieces = bc.split_pieces("aa bb cc dd ee", 5)

    assert pieces == ["aa bb", "cc dd", "ee"]
    assert all(len(p) <= 5 for p in pieces)
    assert " ".join(pieces).split() == "aa bb cc dd ee".split()


def test_a_text_within_the_limit_is_one_piece_and_empty_text_has_none():
    assert bc.split_pieces("aa bb", 64) == ["aa bb"]
    assert bc.split_pieces("", 64) == [] and bc.split_pieces("   ", 64) == []


def test_a_word_longer_than_the_limit_is_cut_into_limit_sized_chunks():
    pieces = bc.split_pieces("ab abcdefghij cd", 4)
    assert pieces == ["ab", "abcd", "efgh", "ij", "cd"]
    assert all(len(p) <= 4 for p in pieces)


def test_random_texts_always_split_within_the_limit():
    import random
    rng = random.Random(3)
    for _ in range(200):
        text = " ".join("x" * rng.randint(1, 30) for _ in range(rng.randint(1, 40)))
        limit = rng.choice([5, 16, 64, 256])
        pieces = bc.split_pieces(text, limit)
        assert all(1 <= len(p) <= limit for p in pieces)
        assert "".join(pieces).replace(" ", "") == text.replace(" ", "")


# ----------------------------------------------------------------------------------------------- the aggregation
class StubModel:
    """predict_pieces is replaced; the model only needs its max length and labels."""

    labels = ["negative", "positive"]
    max_length = 10
    name, licence, dataset = "stub", "CC BY 4.0", "stub"
    calibration = None


def logits_for(probs):
    """Float32 logits (one seed) whose softmax is ``probs``."""
    return np.log(np.asarray(probs, dtype=np.float64))[None, :, :].astype(np.float32)


def test_probabilities_are_averaged_weighted_by_piece_length(monkeypatch):
    # pieces after normalisation and splitting at 10 characters: "aaaa bbbb" (9), "cc" (2)
    seen = []

    def fake_logits(model, pieces):
        seen.extend(pieces)
        return logits_for([[0.2, 0.8], [0.9, 0.1]])

    monkeypatch.setattr(bc, "piece_logits", fake_logits)
    monkeypatch.setattr(bc, "normalise_strict", lambda t: t)

    result = bc.classify(StubModel(), ["aaaa bbbb cc"])

    assert seen == ["aaaa bbbb", "cc"]
    expected_positive = (9 * 0.8 + 2 * 0.1) / 11
    assert result["label"] == "positive"
    assert result["confidence"] == pytest.approx(expected_positive * 100, abs=0.06)
    assert result["top_predictions"][0] == {"category": "positive", "confidence": round(expected_positive * 100, 1)}
    assert result["pieces"] == 2


def test_pieces_never_cross_segments(monkeypatch):
    seen = []
    monkeypatch.setattr(bc, "piece_logits", lambda m, p: (seen.extend(p), np.zeros((1, len(p), 2), dtype=np.float32))[1])
    monkeypatch.setattr(bc, "normalise_strict", lambda t: t)

    bc.classify(StubModel(), ["aa bb", "cc dd"])

    assert seen == ["aa bb", "cc dd"]


def test_no_text_is_a_failure_not_a_guess(monkeypatch):
    monkeypatch.setattr(bc, "normalise_strict", lambda t: t)

    assert bc.classify(StubModel(), [])["success"] is False
    assert bc.classify(StubModel(), ["  ", ""])["success"] is False


def test_analyze_bangla_with_the_real_models_returns_both_results(monkeypatch, models):
    monkeypatch.setattr(bc, "load_sentiment_model", lambda: models["cnn_banglamuse"])
    monkeypatch.setattr(bc, "load_topic_model", lambda: models["cnn_sib_fleurs_bn"])
    texts = GOLDEN["sentences"][:8]

    result = bc.analyze_bangla(texts)

    assert result["success"] is True and result["status"] == "Experimental" and result["segments"] == 8
    assert result["sentiment"]["label"] in ("negative", "positive") and result["sentiment"]["licence"] == "CC BY 4.0"
    assert result["topic"]["label"] in models["cnn_sib_fleurs_bn"].labels and result["topic"]["licence"] == "CC BY-SA 4.0"
    for part in (result["sentiment"], result["topic"]):
        confidences = [p["confidence"] for p in part["top_predictions"]]
        assert confidences == sorted(confidences, reverse=True) and confidences[0] == part["confidence"]
        assert 0 < part["confidence"] <= 100 and part["pieces"] >= 8
    assert len(result["topic"]["top_predictions"]) == 7 and len(result["sentiment"]["top_predictions"]) == 2


def test_a_long_transcript_is_classified_in_pieces(monkeypatch, models):
    monkeypatch.setattr(bc, "load_sentiment_model", lambda: models["cnn_banglamuse"])
    monkeypatch.setattr(bc, "load_topic_model", lambda: models["cnn_sib_fleurs_bn"])
    long_segment = " ".join(GOLDEN["sentences"][:8])                       # far longer than the sentiment model's 64 characters

    result = bc.analyze_bangla([long_segment])

    assert result["success"] is True and result["sentiment"]["pieces"] > 1


def test_regex_is_a_declared_dependency():
    text = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert '"regex' in text
