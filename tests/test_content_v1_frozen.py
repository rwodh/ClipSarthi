"""Frozen predictions of the shipped models/content_v1 bundle on 10 short texts (en, bn, ASR-style,
empty). A change of bundle, encoder revision, chunker or post-processing changes these and must come
with a regenerated fixture:  uv run python -m tests.test_content_v1_frozen  (writes the fixture).

Needs the pinned encoder in the local Hugging Face cache (or network); skipped if it cannot load.
"""

import json
from pathlib import Path

import pytest

from ml.content_analyzer import analyze_content, legacy_view, load_bundle

FIX = Path(__file__).parent / "fixtures"
TEXTS = FIX / "content_v1_texts.json"
FROZEN = FIX / "content_v1_frozen.json"


def predict_all() -> dict:
    out = {}
    for it in json.loads(TEXTS.read_text(encoding="utf-8")):
        a = analyze_content(it["text"], it["lang"])
        if not a.success:
            raise RuntimeError(a.error)
        out[it["id"]] = {"primary_topic": a.primary_topic, "labels": a.labels, "calibration": a.calibration,
                         "legacy_view": legacy_view(a),
                         "probabilities": {s.topic: round(s.probability, 6) for s in a.topics}}
    return {"model_version": load_bundle()["meta"]["model_version"], "predictions": out}


@pytest.fixture(scope="module")
def got():
    try:
        return predict_all()
    except Exception as e:                     # encoder not downloadable / not cached
        pytest.skip(f"encoder unavailable: {e}")


def test_fixture_matches_the_shipped_bundle(got):
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert got["model_version"] == frozen["model_version"], "bundle changed: regenerate the fixture"
    assert set(got["predictions"]) == set(frozen["predictions"])
    for key, exp in frozen["predictions"].items():
        g = got["predictions"][key]
        assert (g["primary_topic"], g["labels"], g["calibration"], g["legacy_view"]) == \
               (exp["primary_topic"], exp["labels"], exp["calibration"], exp["legacy_view"]), key
        for t, p in exp["probabilities"].items():
            assert g["probabilities"][t] == pytest.approx(p, abs=1e-5), (key, t)


def test_punctuation_does_not_change_the_prediction(got):
    a = analyze_content("Prices rose, again. The bank (finally) raised rates!", "en")
    b = analyze_content("Prices rose again The bank finally raised rates", "en")
    assert [s.probability for s in a.topics] == [s.probability for s in b.topics] and a.labels == b.labels


def test_empty_text_is_not_sure(got):
    assert got["predictions"]["empty"]["primary_topic"] is None
    assert got["predictions"]["empty"]["legacy_view"]["category"] == "Not sure"


if __name__ == "__main__":
    FROZEN.write_text(json.dumps(predict_all(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", FROZEN)
