"""models/content_v1 and its taxonomy copy (plan v3 sections 1 and 5):
every format label has an explicit summary domain; no topic label is in the domain mapping; the
bundle's topics are the taxonomy's 16 topics (Other never predicted); files are small JSON/YAML/MD."""

import json

import pytest
import yaml

import config
from summarization.summarizer import _DOMAIN_CONFIG, FORMAT_TO_DOMAIN

BUNDLE = config.CONTENT_V1_DIR


@pytest.fixture(scope="module")
def tax():
    return yaml.safe_load((BUNDLE / "taxonomy_v1.yaml").read_text(encoding="utf-8"))


def test_every_format_label_has_an_explicit_domain(tax):
    formats = [f["id"] for f in tax["formats"]]
    assert sorted(FORMAT_TO_DOMAIN) == sorted(formats)
    assert FORMAT_TO_DOMAIN == tax["format_to_summary_domain"]
    for domain in FORMAT_TO_DOMAIN.values():
        assert domain is None or domain in _DOMAIN_CONFIG


def test_no_topic_label_in_the_domain_mapping(tax):
    topics = {t["id"] for t in tax["topics"]}
    assert not set(FORMAT_TO_DOMAIN) & topics


def test_bundle_topics_are_the_sixteen_taxonomy_topics_without_other(tax):
    meta = json.loads((BUNDLE / "meta.json").read_text(encoding="utf-8"))
    assert meta["topics"] == [t["id"] for t in tax["topics"] if not t.get("exclusive")]
    assert len(meta["topics"]) == 16 and "other" not in meta["topics"]
    assert meta["taxonomy_version"] == tax["version"]
    heads = json.loads((BUNDLE / "heads.json").read_text(encoding="utf-8"))
    for h in heads.values():
        assert len(h["b"]) == len(h["trained"]) == 16 and len(h["W"]) == meta["encoder"]["hidden_size"]


def test_encoder_is_pinned_and_not_stored(tax):
    meta = json.loads((BUNDLE / "meta.json").read_text(encoding="utf-8"))
    assert meta["encoder"]["model_id"] == "intfloat/multilingual-e5-small"
    assert meta["encoder"]["revision"].startswith("614241f6") and len(meta["encoder"]["revision"]) == 40
    names = {p.name for p in BUNDLE.iterdir()}
    assert names == {"heads.json", "post.json", "meta.json", "taxonomy_v1.yaml", "README.md"}
    for p in BUNDLE.iterdir():
        assert p.stat().st_size < 1_000_000, p.name


def test_post_has_calibration_and_thresholds_per_language_and_pooled():
    post = json.loads((BUNDLE / "post.json").read_text(encoding="utf-8"))
    assert {"en", "bn", "pooled"} <= set(post)
    for p in post.values():
        assert p["max_labels"] == 3
        assert any(k.startswith("t_") and not k.endswith("_status") and len(v) == 16 for k, v in p.items())


def test_the_model_card_names_every_training_licence_and_the_nela_caveat():
    card = (BUNDLE / "README.md").read_text(encoding="utf-8")
    for needle in ("News Category", "Potrika", "BNAD", "MN-DS", "CC BY 4.0", "NELA", "614241f6", "Experimental"):
        assert needle in card, needle
