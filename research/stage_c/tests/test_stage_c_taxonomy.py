"""Schema tests for taxonomy_v1.yaml and annotation_template.csv (plan v3, C0)."""
import ast
import csv
from pathlib import Path

import pytest
import yaml

STAGE_C = Path(__file__).resolve().parents[1]
REPO = STAGE_C.parents[1]
TAXONOMY = STAGE_C / "taxonomy_v1.yaml"
TEMPLATE = STAGE_C / "annotation_template.csv"
SUMMARIZER = REPO / "summarization" / "summarizer.py"


@pytest.fixture(scope="module")
def tax():
    with open(TAXONOMY, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.fixture(scope="module")
def topic_ids(tax):
    return [t["id"] for t in tax["topics"]]


@pytest.fixture(scope="module")
def format_ids(tax):
    return [f["id"] for f in tax["formats"]]


def test_version(tax):
    assert tax["version"] == "1.0-draft"


def test_sixteen_topics_plus_other(tax, topic_ids):
    assert len(topic_ids) == 17
    assert topic_ids[-1] == "other"


OWNER_TOPIC_NAMES = [
    "Politics and Government",
    "Economy, Business and Finance",
    "Science and Technology",
    "Health and Medicine",
    "Education and Careers",
    "Sports",
    "Arts, Entertainment and Media",
    "Crime, Law and Justice",
    "Disasters and Accidents",
    "Environment, Climate and Weather",
    "Religion and Belief",
    "Lifestyle and Leisure",
    "Food and Cooking",
    "Travel and Places",
    "Society and Human Interest",
    "Gaming",
    "Other",
]
OWNER_FORMAT_NAMES = [
    "News report", "Lecture or tutorial", "Interview or panel", "Podcast or talk", "Vlog",
    "Review", "Music or performance", "Comedy or drama", "Speech or sermon", "Other",
]


def test_topic_names_match_the_owner_list_exactly_and_in_order(tax):
    assert [t["name"] for t in tax["topics"]] == OWNER_TOPIC_NAMES


def test_format_names_match_the_owner_list_exactly_and_in_order(tax):
    assert [f["name"] for f in tax["formats"]] == OWNER_FORMAT_NAMES


def test_iptc_version_is_recorded(tax):
    assert "2020" in tax["iptc_version"]


def test_other_is_outside_macro_f1(tax):
    assert tax["topic_rules"]["macro_f1_excludes"] == ["other"]


def test_ids_unique_within_and_across_label_sets(tax, topic_ids, format_ids):
    sentiment_ids = [s["id"] for s in tax["sentiment"]["labels"]]
    for ids in (topic_ids, format_ids, sentiment_ids):
        assert len(ids) == len(set(ids))
    assert not set(topic_ids) & set(format_ids)


def test_every_topic_is_fully_defined(tax, topic_ids):
    for t in tax["topics"]:
        assert t["name"].strip() and t["definition"].strip(), t["id"]
        assert len(t["include"]) == 3 and all(s.strip() for s in t["include"]), t["id"]
        assert len(t["exclude"]) == 3 and all(s.strip() for s in t["exclude"]), t["id"]
        assert isinstance(t["see_also"], list), t["id"]
        for ref in t["see_also"]:
            assert ref in topic_ids and ref != t["id"], (t["id"], ref)


def test_exclude_examples_point_to_real_topics(tax, topic_ids):
    for t in tax["topics"]:
        for example in t["exclude"]:
            if "->" in example:
                target = example.rsplit("->", 1)[1].strip()
                if target in topic_ids:
                    assert target != t["id"], (t["id"], example)


def test_other_is_the_only_exclusive_label(tax):
    exclusive = [t["id"] for t in tax["topics"] if t["exclusive"]]
    assert exclusive == ["other"]
    assert tax["topic_rules"]["exclusive_labels"] == ["other"]


def test_formats_and_sentiment_have_definitions(tax):
    assert len(tax["formats"]) == 10
    for item in tax["formats"] + tax["sentiment"]["labels"]:
        assert item["name"].strip() and item["definition"].strip(), item["id"]


def test_sentiment_labels(tax):
    assert tax["sentiment"]["definition"] == "expressed_opinion"
    assert tax["sentiment"]["unit"] == "video"
    assert [s["id"] for s in tax["sentiment"]["labels"]] == [
        "positive", "negative", "neutral", "mixed", "could_not_tell"]


def test_every_format_label_has_an_explicit_domain(tax, format_ids):
    mapping = tax["format_to_summary_domain"]
    assert sorted(mapping) == sorted(format_ids)
    allowed = set(tax["summary_domains"]) | {None}
    for fmt, domain in mapping.items():
        assert domain in allowed, (fmt, domain)


def test_no_topic_label_in_the_domain_mapping(tax, topic_ids):
    assert not set(tax["format_to_summary_domain"]) & set(topic_ids)


def test_domain_mapping_matches_plan_section_5(tax):
    assert tax["format_to_summary_domain"] == {
        "news_report": "news",
        "lecture_tutorial": "education",
        "interview_panel": "interview",
        "podcast_talk": "podcast",
        "speech_sermon": "podcast",
        "music_performance": "entertainment",
        "comedy_drama": "entertainment",
        "vlog": "entertainment",
        "review": None,
        "other_format": None,
    }


def test_summary_domains_exist_in_the_summarizer(tax):
    """Read (never import or edit) the production _DOMAIN_CONFIG keys."""
    tree = ast.parse(SUMMARIZER.read_text(encoding="utf-8"))
    keys = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "_DOMAIN_CONFIG" for t in node.targets):
            keys = {k.value for k in node.value.keys}
    assert keys is not None
    assert set(tax["summary_domains"]) == keys


def test_each_iptc_level1_term_is_used_exactly_once(tax):
    terms = tax["iptc_level1_terms"]
    assert len(terms) == len(set(terms)) == 17
    used = [term for t in tax["topics"] for term in t["iptc_level1"]]
    assert sorted(used) == sorted(terms)


def test_template_has_protocol_metadata_columns():
    with open(TEMPLATE, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 1, "the template is a header only"
    header = rows[0]
    assert len(header) == len(set(header))
    required = {
        "item_id", "language", "script", "format", "format_evidence", "duration_sec",
        "tier", "reference_source", "channel_id_hash", "speaker_id_hash", "annotator_id",
        "guideline_version", "topic_could_not_tell", "format_could_not_tell",
        "primary_topic", "secondary_topic_1", "secondary_topic_2", "sentiment",
        "labelled_at_utc", "label_minutes",
    }
    assert required <= set(header), required - set(header)
