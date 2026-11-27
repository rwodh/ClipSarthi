"""C1-b part 1: mapping tables, counts, coverage file and download manifest."""
import csv
import json
import unicodedata
from pathlib import Path

import pytest
import yaml

from research.stage_c import coverage

STAGE_C = Path(__file__).resolve().parents[1]
REPO = STAGE_C.parents[1]
MAPPING = STAGE_C / "mapping"
SOURCES = ["news_category", "potrika", "bnad", "mnds_level1", "sib200"]
COLUMNS = ["source_label", "taxonomy_id", "rule", "note"]
MAPPED_RULES = {"exact", "partial", "keyword-review"}
DROP_RULES = {"none", "keyword-review"}


def nfc(text):
    return unicodedata.normalize("NFC", text)


def read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def topics():
    tax = yaml.safe_load((STAGE_C / "taxonomy_v1.yaml").read_text(encoding="utf-8"))
    return [t["id"] for t in tax["topics"] if not t.get("exclusive")]


@pytest.fixture(scope="module")
def maps():
    return {s: read(MAPPING / f"{s}.csv") for s in SOURCES}


@pytest.fixture(scope="module")
def counts():
    return read(STAGE_C / "source_counts.csv")


@pytest.mark.parametrize("source", SOURCES)
def test_header_is_exactly_the_four_columns(source):
    with open(MAPPING / f"{source}.csv", encoding="utf-8", newline="") as fh:
        assert next(csv.reader(fh)) == COLUMNS


def test_sixteen_topics_and_no_other_in_the_topic_list(topics):
    assert len(topics) == 16 and "other" not in topics


@pytest.mark.parametrize("source", SOURCES)
def test_taxonomy_ids_are_our_ids_or_drop_and_never_other(maps, topics, source):
    for row in maps[source]:
        assert row["taxonomy_id"] in set(topics) | {"DROP"}, row
        assert row["taxonomy_id"] != "other", row


@pytest.mark.parametrize("source", SOURCES)
def test_rule_values(maps, source):
    for row in maps[source]:
        allowed = DROP_RULES if row["taxonomy_id"] == "DROP" else MAPPED_RULES
        assert row["rule"] in allowed, row


@pytest.mark.parametrize("source", SOURCES)
def test_source_labels_are_unique_and_non_empty(maps, source):
    labels = [nfc(r["source_label"]) for r in maps[source]]
    assert all(labels)
    assert len(labels) == len(set(labels))


@pytest.mark.parametrize("source", SOURCES)
def test_every_partial_or_keyword_review_target_is_flagged(maps, source):
    """Unsure mappings must be flagged, never silent."""
    for row in maps[source]:
        unsure = row["rule"] == "partial" or (row["rule"] == "keyword-review" and row["taxonomy_id"] != "DROP")
        if unsure:
            assert row["note"].startswith("FLAG"), row


def test_label_sets_match_the_sources(maps):
    assert len(maps["news_category"]) == 42
    assert {r["source_label"] for r in maps["potrika"]} == {
        "National", "International", "Sports", "Entertainment", "Economy", "Education",
        "Politics", "Science_Technology", "science-and-tech"}
    assert len(maps["mnds_level1"]) == 17
    assert {r["source_label"] for r in maps["sib200"]} == {
        "science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"}


def test_sib200_is_marked_evaluation_only(maps):
    for row in maps["sib200"]:
        if row["taxonomy_id"] != "DROP":
            assert "evaluation" in row["note"].lower(), row


def test_news_category_decisions_that_the_plan_depends_on(maps):
    by = {r["source_label"]: r for r in maps["news_category"]}
    assert by["POLITICS"]["taxonomy_id"] == "politics"
    assert by["FOOD & DRINK"]["taxonomy_id"] == "food_cooking"
    assert by["TRAVEL"]["taxonomy_id"] == "travel_places"
    assert by["COMEDY"]["taxonomy_id"] == "DROP"          # tone, not topic (guide rule 5)
    assert by["U.S. NEWS"]["taxonomy_id"] == "DROP"
    for lens in ("QUEER VOICES", "BLACK VOICES", "LATINO VOICES", "WOMEN", "IMPACT"):
        assert (by[lens]["taxonomy_id"], by[lens]["rule"]) == ("DROP", "none")   # owner decision 2026-11-27
    for family in ("PARENTING", "PARENTS"):
        assert (by[family]["taxonomy_id"], by[family]["rule"]) == ("society_human_interest", "partial")
        assert by[family]["note"].startswith("FLAG")


def test_labour_is_not_mapped_at_level_one(maps):
    by = {r["source_label"]: r for r in maps["mnds_level1"]}
    assert by["labour"]["taxonomy_id"] == "DROP"          # needs the level-2 split


def test_national_and_international_are_not_topic_labels(maps):
    for source, labels in (("potrika", ("National", "International")),
                           ("bnad", ("বাংলাদেশ", "জাতীয়", "আন্তর্জাতিক"))):
        by = {nfc(r["source_label"]): r for r in maps[source]}
        for label in labels:
            assert by[nfc(label)]["taxonomy_id"] == "DROP", (source, label)


def test_counts_cover_exactly_the_mapped_labels(maps, counts):
    keys = {(r["source"], nfc(r["source_label"])) for r in counts}
    wanted = {(s, nfc(r["source_label"])) for s in SOURCES for r in maps[s]}
    assert keys == wanted


def test_count_rows_are_well_formed(counts):
    for r in counts:
        assert r["kind"] in {"exact", "paper_rounded", "estimate"}, r
        assert int(r["count"]) >= 0
        assert (r["kind"] == "estimate") == (r["source"] == "bnad"), r
        assert (r["sampled_n"] != "") == (r["kind"] == "estimate"), r


def test_exact_counts_sum_to_the_published_totals(counts):
    total = lambda s: sum(int(r["count"]) for r in counts if r["source"] == s)
    assert total("news_category") == 209_527
    assert total("sib200") == 1_004
    assert total("potrika") == 665_000                    # Table 3, in thousands; paper total 664,880
    assert total("mnds_level1") == 10_630                 # article-label pairs after merging by data_id


def test_bnad_estimates_come_from_the_committed_sample(counts):
    ev = json.loads((STAGE_C / "evidence" / "bnad_method_a_sections.json").read_text(encoding="utf-8"))
    assert ev["seed"] == 20261127 and ev["blocks_total"] == 8_322 and ev["block_bytes"] == 2_000_000
    assert ev["bytes_read"] == ev["blocks_read"] * 2_000_000
    assert ev["articles_seen"] == sum(ev["articles_per_site"].values())
    fraction = ev["blocks_read"] / ev["blocks_total"]
    for r in counts:
        if r["source"] != "bnad":
            continue
        n = int(r["sampled_n"])
        assert int(r["count"]) == round(n / fraction), r
    seen_total = sum(int(r["sampled_n"]) for r in counts if r["source"] == "bnad")
    assert seen_total <= ev["articles_seen"]            # sections outside the mapping are not counted here


def test_bnad_mapping_agrees_with_category_txt_when_present(maps):
    path = REPO / "research" / "data" / "stage_c" / "bnad" / "category.txt"
    if not path.exists():
        pytest.skip("research/data is git-ignored; category.txt not downloaded on this machine")
    expected = {"বাংলাদেশ": "DROP", "আন্তর্জাতিক": "DROP", "খেলা": "sports", "শিক্ষা": "education_careers",
                "বিনোদন": "arts_entertainment", "তথ্য ও প্রযুক্তি": "science_technology", "রাজনীতি": "politics",
                "অর্থনীতি": "economy", "স্বাস্থ্য": "health"}
    by = {nfc(r["source_label"]): r for r in maps["bnad"]}
    checked = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        _site, section, unified = [x.strip().strip("'") for x in line.split(";")]
        got = by[nfc(section.split(",")[0].strip())]["taxonomy_id"]
        assert got == expected[nfc(unified)], (section, unified, got)
        checked += 1
    assert checked == 52


def test_coverage_md_is_in_sync_with_its_inputs():
    on_disk = (STAGE_C / "coverage.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert on_disk == coverage.render().replace("\r\n", "\n"), "run: python -m research.stage_c.coverage --write"


def test_coverage_gaps_are_the_ones_reported():
    data = coverage.compute()
    base = lambda t, langs: sum(coverage._base(data[t][s]) for s, (l, u, _n) in coverage.SOURCES.items()
                                if l == langs and u == "shippable")
    assert [t for t in data if base(t, "en") == 0] == ["gaming"]
    assert [t for t in data if base(t, "bn") == 0] == [
        "disasters_accidents", "food_cooking", "society_human_interest", "gaming"]


def test_sib200_never_counts_toward_shippable_totals():
    assert coverage.SOURCES["sib200"][1] == "eval_only"


MANIFEST = STAGE_C / "download_manifest.csv"


def test_manifest_columns_and_paths():
    rows = read(MANIFEST)
    assert list(rows[0]) == ["source", "file", "bytes", "checksum_algo", "checksum", "url", "local_path", "action", "note"]
    for r in rows:
        assert r["local_path"].startswith("research/data/stage_c/"), r
        assert r["action"] in {"done", "planned", "skip", "range-sample"}, r
        assert r["checksum"] and r["url"].startswith("https://"), r


def test_nothing_planned_is_over_100_mb_and_balanced_set_is_never_planned():
    for r in read(MANIFEST):
        if r["action"] == "planned":
            assert int(r["bytes"]) <= 100_000_000, r
            assert not r["file"].endswith("_40k.csv"), r
            assert "national" not in r["file"] and "worldnews" not in r["file"], r


def test_manifest_totals_match_the_plan():
    rows = read(MANIFEST)
    total = lambda src, act: sum(int(r["bytes"]) for r in rows if r["source"] == src and r["action"] == act)
    assert total("potrika", "planned") == 886_939_721
    assert sum(1 for r in rows if r["source"] == "potrika" and r["action"] == "planned") == 45
    assert total("news_category", "planned") == 87_295_572
    assert total("bnad", "range-sample") == 16_650_268_203
    assert total("mnds", "done") == 47_598_602
    assert total("sib200", "done") == 504_364


def test_done_files_on_disk_have_the_manifest_size():
    checked = 0
    for r in read(MANIFEST):
        path = REPO / r["local_path"]
        if r["action"] == "done" and path.exists():
            assert path.stat().st_size == int(r["bytes"]), r
            checked += 1
    if checked == 0:
        pytest.skip("research/data is git-ignored; nothing downloaded on this machine")


def test_no_large_or_data_files_were_added_under_stage_c():
    for path in STAGE_C.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            assert path.stat().st_size < 1_000_000, path
