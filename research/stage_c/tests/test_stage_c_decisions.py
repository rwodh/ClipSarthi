"""The owner decisions of 2026-11-27 are written down where they apply."""
from pathlib import Path

import pytest
import yaml

STAGE_C = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def prereg():
    return (STAGE_C / "PREREG.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def guide():
    return (STAGE_C / "annotation_guide_v1.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def tax():
    return yaml.safe_load((STAGE_C / "taxonomy_v1.yaml").read_text(encoding="utf-8"))


def test_prereg_bootstrap_settings(prereg):
    assert "2,000 resamples" in prereg
    assert "20261127" in prereg


def test_prereg_chunk_overlap_is_a_quarter_of_the_window(prereg):
    assert "S = W/4" in prereg
    for w, s in ((128, 32), (256, 64), (512, 128)):
        assert f"({w}, {s})" in prereg
        assert s == w // 4


def test_prereg_other_is_excluded_from_evaluable_count_and_macro_f1(prereg):
    assert "Other is not part of it" in prereg
    assert "Other excluded" in prereg


def test_prereg_leaves_owner_values_open(prereg):
    for decision in ("D6", "D9", "D12", "D13"):
        assert f"| {decision} |" in prereg
    assert "TBD (owner)" in prereg


def test_prereg_records_the_d11_rule(prereg):
    assert "clearly stated by the dataset" in prereg
    assert "research-only" in prereg


def test_guide_documents_the_merged_gold_file_list_column(guide):
    assert "annotator_ids" in guide
    assert 'json.loads' in guide


def test_guide_has_the_new_tie_breaks(guide):
    assert "Devotional music" in guide
    assert "Labour and jobs" in guide


def test_guide_says_format_and_sentiment_agreement_is_not_gated(guide):
    assert "reported, not gated" in guide


def test_sentiment_is_annotated_in_the_pilot(tax):
    assert tax["sentiment"]["annotated_in"] == {"pilot": True, "c2": "decided_after_pilot"}


def test_labour_split_is_reflected_in_the_definitions(tax):
    by_id = {t["id"]: t for t in tax["topics"]}
    assert "workers' rights" in by_id["society_human_interest"]["definition"]
    assert "job market" in by_id["economy"]["definition"]
    assert "career advice" in by_id["education_careers"]["definition"]


def test_devotional_music_is_religion_primary(tax):
    by_id = {t["id"]: t for t in tax["topics"]}
    assert "Religion (primary)" in by_id["religion"]["definition"]
    assert "Secular performance is Arts only" in by_id["arts_entertainment"]["definition"]
