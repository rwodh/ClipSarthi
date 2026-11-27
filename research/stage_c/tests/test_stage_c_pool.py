"""C1-b part 2: normalisation, mapping application, MN-DS merge, dedup, pool build, downloader."""
import csv
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from research.stage_c import build_pool as bp
from research.stage_c import bnad_method_a as bm
from research.stage_c import bnad_method_b as bb
from research.stage_c import fetch_sources as fs
from research.stage_c import pool_lib as pl

STAGE_C = Path(__file__).resolve().parents[1]
REPO = STAGE_C.parents[1]
TOPICS = pl.topics()


# ------------------------------------------------------------------ normalisation

def test_there_are_sixteen_topics_without_other():
    assert len(TOPICS) == 16 and "other" not in TOPICS


def test_nfc_makes_composed_and_decomposed_bangla_equal():
    composed, decomposed = "য়", "য়"          # য় as one code point and as য + nukta
    assert composed != decomposed
    assert pl.normalise_text(composed) == pl.normalise_text(decomposed) == decomposed
    assert pl.normalise_text("ড়ঢ়") == "ড়ঢ়"


def test_normalise_keeps_zwnj_and_zwj_which_bangla_needs():
    text = "র‍য‌ক"
    assert pl.normalise_text(text) == text


def test_normalise_whitespace_controls_and_none():
    assert pl.normalise_text("a  b\t\tc\r\n\r\n\r\nd e") == "a b c\n\nd e"
    assert pl.normalise_text("a\x00b\x07c") == "abc"
    assert pl.normalise_text(None) == "" and pl.normalise_text("   ") == ""
    assert pl.join_title_body("Title", "Body text") == "Title\n\nBody text"
    assert pl.join_title_body("Title", None) == "Title"


# ---------------------------------------------------------------------- mapping

MAP = {
    "POLITICS": {"taxonomy_id": "politics", "rule": "exact"},
    "WELLNESS": {"taxonomy_id": "health", "rule": "partial"},
    "COMEDY": {"taxonomy_id": "DROP", "rule": "none"},
    "WORLD NEWS": {"taxonomy_id": "DROP", "rule": "keyword-review"},
    "QUEER": {"taxonomy_id": "society_human_interest", "rule": "keyword-review"},
    pl.nfc("জাতীয়"): {"taxonomy_id": "DROP", "rule": "keyword-review"},
    pl.nfc("খেলা"): {"taxonomy_id": "sports", "rule": "exact"},
}


def test_apply_mapping_exact_partial_drop_and_unknown():
    assert pl.apply_mapping(["POLITICS"], MAP) == ({"politics": "exact"}, [])
    assert pl.apply_mapping(["WELLNESS"], MAP) == ({"health": "partial"}, [])
    assert pl.apply_mapping(["COMEDY"], MAP) == ({}, [("COMEDY", "drop")])
    assert pl.apply_mapping(["WORLD NEWS"], MAP) == ({}, [("WORLD NEWS", "drop_keyword_review")])
    assert pl.apply_mapping(["NOT A LABEL"], MAP) == ({}, [("NOT A LABEL", "unmapped_label")])


def test_keyword_review_rows_give_no_label_until_a_rule_is_approved():
    assert pl.apply_mapping(["QUEER"], MAP) == ({}, [("QUEER", "keyword_review_pending")])


def test_apply_mapping_unions_labels_and_the_strongest_rule_wins():
    pos, skipped = pl.apply_mapping(["POLITICS", "COMEDY", "WELLNESS"], MAP)
    assert pos == {"politics": "exact", "health": "partial"} and skipped == [("COMEDY", "drop")]
    assert pl.merge_positives({"politics": "partial"}, {"politics": "exact"}) == {"politics": "exact"}
    assert pl.merge_positives({"politics": "exact"}, {"politics": "partial"}) == {"politics": "exact"}


def test_mapping_lookup_is_nfc_insensitive_in_both_directions():
    typed = "য়"                                              # composed y-nukta, as a person would type it
    mapping = {pl.nfc("বিনোদন" + typed): {"taxonomy_id": "arts_entertainment", "rule": "exact"}}
    assert pl.apply_mapping(["বিনোদন" + typed], mapping)[0] == {"arts_entertainment": "exact"}
    assert pl.apply_mapping(["বিনোদন" + "য়"], mapping)[0] == {"arts_entertainment": "exact"}


def test_label_vector_has_only_one_and_minus_one_never_zero():
    v = pl.label_vector(["politics", "health"], TOPICS)
    assert len(v) == 16 and set(v) == {1, -1} and v.count(1) == 2
    assert pl.label_vector([], TOPICS) == [-1] * 16
    with pytest.raises(ValueError):
        pl.label_vector(["other"], TOPICS)


@pytest.mark.parametrize("source", ["news_category", "potrika", "bnad", "mnds_level1"])
def test_real_mappings_only_ever_give_known_topics(source):
    mapping = pl.load_mapping(source)
    for label, row in mapping.items():
        pos, _ = pl.apply_mapping([label], mapping)
        assert set(pos) <= set(TOPICS), (source, label)
        if row["taxonomy_id"] == "DROP" or row["rule"] == "keyword-review":
            assert pos == {}, (source, label)


# ----------------------------------------------------------------------- loaders

def test_mnds_merges_rows_by_data_id_and_takes_the_union(tmp_path):
    path = tmp_path / "mnds.csv"
    rows = [
        {"data_id": "1", "source": "BBC", "title": "T1", "content": "body one", "category_level_1": "politics", "category_level_2": "election"},
        {"data_id": "1", "source": "BBC", "title": "T1", "content": "body one", "category_level_1": "religion and belief", "category_level_2": "x"},
        {"data_id": "1", "source": "BBC", "title": "T1", "content": "body one", "category_level_1": "politics", "category_level_2": "y"},
        {"data_id": "2", "source": "CNN", "title": "T2", "content": "body two", "category_level_1": "labour", "category_level_2": "unions"},
    ]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    items = list(pl.iter_mnds(path))
    assert [i["item_id"] for i in items] == ["mnds:1", "mnds:2"]
    assert items[0]["source_labels"] == ["politics", "religion and belief"] and items[0]["n_rows"] == 3
    assert items[0]["text"] == "T1\n\nbody one" and items[0]["group"] == "bbc"
    mapping = pl.load_mapping("mnds_level1")
    assert pl.apply_mapping(items[0]["source_labels"], mapping)[0] == {"politics": "exact", "religion": "exact"}
    assert pl.apply_mapping(items[1]["source_labels"], mapping)[0] == {}          # labour stays dropped


def test_mnds_two_level_one_labels_mapping_to_one_topic_give_one_positive():
    mapping = pl.load_mapping("mnds_level1")
    pos, _ = pl.apply_mapping(["conflict, war and peace", "politics"], mapping)
    assert pos == {"politics": "exact"}                                           # partial + exact -> exact


def test_news_category_potrika_and_bnad_loaders(tmp_path):
    nc = tmp_path / "data.json"
    nc.write_text(json.dumps({"headline": "Head", "short_description": "Desc", "category": "POLITICS"}) + "\n\n"
                  + json.dumps({"headline": "H2", "short_description": "", "category": "TECH"}) + "\n", encoding="utf-8")
    items = list(pl.iter_news_category(nc))
    assert [i["item_id"] for i in items] == ["news_category:1", "news_category:3"]   # the id is the line number
    assert items[0]["text"] == "Head\n\nDesc" and items[1]["text"] == "H2" and items[0]["lang"] == "en"

    pdir = tmp_path / "raw"; pdir.mkdir()
    with open(pdir / "jugantor_2018_2020_sports_text.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(["", "News", "Category", "Heading", "Date", "Source"])
        w.writerow([0, "লাইন এক\nলাইন দুই, \"quoted\"", "Sports", "শিরোনাম", "2019-01-01", "jugantor"])
    (item,) = list(pl.iter_potrika(pdir))
    assert item["item_id"] == "potrika:jugantor_2018_2020_sports_text.csv:1" and item["source_labels"] == ["Sports"]
    assert item["text"].startswith("শিরোনাম\n\nলাইন এক") and item["group"] == "jugantor"

    lines = tmp_path / "sample_lines.jsonl"
    lines.write_text(json.dumps({"file": "ittefaq.jsonl", "offset": 1234, "Category": "খেলা, ক্রিকেট", "Title": "শি", "Content": "বডি"},
                                 ensure_ascii=False) + "\n", encoding="utf-8")
    (b,) = list(pl.iter_bnad(lines))
    assert b["item_id"] == "bnad:ittefaq:1234" and b["source_labels"] == [pl.nfc("খেলা")] and b["group"] == "ittefaq"
    assert pl.bnad_section(None) == "null" and pl.bnad_section("  ") == "null"


# ------------------------------------------------------------------------- dedup

BASE = ("the committee met on tuesday to discuss the new budget and the minister said that the plan would cut "
        "taxes for small firms while raising spending on schools and roads across the northern districts "
        "after months of debate between the parties and a long public consultation with local leaders who "
        "asked for clearer rules on funding and faster payment of grants to villages that lost crops in the "
        "recent floods and storms that hit the coast and damaged many homes and bridges").split()


def text(words):
    return " ".join(words)


def test_dedup_exact_near_and_distinct():
    d = pl.Deduper()
    a = d.add(text(BASE))
    b = d.add(text(BASE).upper() + " !!")                         # same tokens after casefold and punctuation strip
    changed = list(BASE); changed[40] = "something"
    c = d.add(text(changed))                                      # one word different: near duplicate
    other = ("completely different words about football matches players coaches trophies and fans " * 8).split()
    e = d.add(text(other))
    half = d.add(text(BASE[:50] + other[:50]))                    # shares only part of its shingles
    roots, exact_pairs, near_pairs = d.clusters()
    assert roots[a] == roots[b] == roots[c]
    assert roots[e] != roots[a] and roots[half] != roots[a]
    assert exact_pairs == [(b, a)]
    assert any({x, y} == {a, c} or {x, y} == {b, c} for x, y in near_pairs)


def test_dedup_short_texts_are_exact_only():
    d = pl.Deduper()
    a, b, c = d.add("Short headline here"), d.add("short headline here."), d.add("Short headline there")
    roots, _, near = d.clusters()
    assert roots[a] == roots[b] and roots[c] != roots[a] and near == []


def test_dedup_is_deterministic_and_keepers_follow_priority():
    def run():
        d = pl.Deduper(); [d.add(text(BASE)) for _ in range(3)]
        return d.clusters()[0]
    assert run() == run() == [0, 0, 0]
    roots = [0, 0, 2]
    keep = pl.pick_keepers(roots, [(3, "bnad:x"), (1, "news_category:5"), (0, "mnds:9")])
    assert keep == {0: 1, 2: 2}                                   # lowest (source rank, id) in each cluster


# ---------------------------------------------------------------- end-to-end build

def write_mapping(dir_, name, rows):
    with open(dir_ / f"{name}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(["source_label", "taxonomy_id", "rule", "note"]); w.writerows(rows)


def item(source, n, lang, txt, labels, group="g"):
    return {"item_id": f"{source}:{n}", "source": source, "lang": lang, "text": pl.normalise_text(txt),
            "source_labels": labels, "group": group}


def test_build_pool_on_a_fixture(tmp_path):
    md = tmp_path / "mapping"; md.mkdir()
    write_mapping(md, "news_category", [["POLITICS", "politics", "exact", ""], ["WELLNESS", "health", "partial", ""],
                                          ["COMEDY", "DROP", "none", ""], ["TRAVEL", "travel_places", "exact", ""]])
    write_mapping(md, "potrika", [["Sports", "sports", "exact", ""], ["National", "DROP", "keyword-review", ""],
                                  ["Politics", "politics", "partial", ""]])
    inputs = {
        "news_category": iter([
            item("news_category", 1, "en", text(BASE), ["POLITICS"]),
            item("news_category", 2, "en", "joke " * 30, ["COMEDY"]),                  # dropped: DROP
            item("news_category", 3, "en", "A trip to the hills " * 5, ["TRAVEL"]),
            item("news_category", 4, "en", "", ["TRAVEL"]),                            # dropped: empty text
            item("news_category", 5, "en", "wellness words " * 10, ["WELLNESS"]),
            item("news_category", 6, "en", "mystery " * 12, ["UNKNOWN"]),              # dropped: not in mapping
        ]),
        "potrika": iter([
            item("potrika", 1, "bn", text(BASE), ["Politics"]),                        # duplicate of news_category:1, other language label
            item("potrika", 2, "bn", "football match report " * 12, ["Sports"]),
            item("potrika", 3, "bn", "national story " * 12, ["National"]),            # dropped: keyword-review
        ]),
    }
    out = tmp_path / "pool.parquet"
    summary = bp.build_pool(inputs, out, tmp_path / "stage.parquet", mapping_dir=md, log=lambda *_: None)
    table = pq.read_table(out)
    rows = {r["item_id"]: r for r in table.to_pylist()}
    assert set(rows) == {"news_category:1", "news_category:3", "news_category:5", "potrika:2"}
    kept = rows["news_category:1"]                                                       # the higher-priority source is kept
    assert kept["labels_1"] == ["politics"] and kept["mapping_rule"] == ["exact"] and kept["n_merged"] == 1
    assert kept["source_label"] == ["POLITICS"] and kept["licence"].startswith("CC BY 4.0")
    assert rows["news_category:5"]["labels_1"] == ["health"] and rows["news_category:5"]["mapping_rule"] == ["partial"]
    for r in rows.values():
        assert len(r["label_vector"]) == 16 and set(r["label_vector"]) <= {1, -1}      # never 0
        assert [t for t, v in zip(TOPICS, r["label_vector"]) if v == 1] == r["labels_1"]
    s = summary["sources"]
    assert s["news_category"]["rows_read"] == 6 and s["news_category"]["in_pool"] == 3
    assert s["news_category"]["dropped"] == {"drop": 1, "empty_text": 1, "unmapped_label": 1}
    assert s["potrika"]["dropped"] == {"drop_keyword_review": 1} and s["potrika"]["removed_exact"] == 1
    assert summary["dedup"]["cross_source"] == {"potrika -> kept in news_category": 1}
    assert summary["topics"]["en"]["politics"]["items"] == 1 and summary["topics"]["bn"]["sports"]["items"] == 1
    assert summary["pool"]["rows"] == 4 and not (tmp_path / "stage.parquet").exists()
    md_text = bp.render_stats(summary)
    assert "**4 items**" in md_text and "Items checked" in md_text


def test_merging_twins_adds_positives_and_keeps_the_strongest_rule(tmp_path):
    md = tmp_path / "mapping"; md.mkdir()
    write_mapping(md, "news_category", [["POLITICS", "politics", "partial", ""]])
    write_mapping(md, "potrika", [["Economy", "economy", "exact", ""], ["Politics", "politics", "exact", ""]])
    inputs = {"news_category": iter([item("news_category", 1, "en", text(BASE), ["POLITICS"])]),
              "potrika": iter([item("potrika", 1, "bn", text(BASE), ["Economy", "Politics"])])}
    summary = bp.build_pool(inputs, tmp_path / "p.parquet", tmp_path / "s.parquet", mapping_dir=md, log=lambda *_: None)
    (row,) = pq.read_table(tmp_path / "p.parquet").to_pylist()
    assert row["item_id"] == "news_category:1" and row["labels_1"] == ["politics", "economy"]
    assert row["mapping_rule"] == ["exact", "exact"]                 # partial upgraded by the exact twin
    assert summary["dedup"]["positives_added_by_merging"] == 1 and summary["dedup"]["twins_with_different_positives"] == 1


# ------------------------------------------------------------------ the real pool

POOL_FILE = REPO / "research" / "data" / "stage_c" / "pool" / "pool_v0.parquet"


def test_real_pool_has_no_zero_labels_and_consistent_columns():
    if not POOL_FILE.exists():
        pytest.skip("pool not built on this machine (research/data is git-ignored)")
    pf = pq.ParquetFile(POOL_FILE)
    assert pf.schema_arrow.names == bp.POOL_SCHEMA.names
    seen = set()
    for batch in pf.iter_batches(batch_size=50_000, columns=["item_id", "label_vector", "labels_1", "mapping_rule", "licence", "lang"]):
        for r in batch.to_pylist():
            assert len(r["label_vector"]) == 16 and set(r["label_vector"]) <= {1, -1}, r["item_id"]
            assert [t for t, v in zip(TOPICS, r["label_vector"]) if v == 1] == r["labels_1"], r["item_id"]
            assert len(r["mapping_rule"]) == len(r["labels_1"]) >= 1 and r["licence"] and r["lang"] in ("en", "bn")
            seen.add(r["item_id"])
    assert len(seen) == pf.metadata.num_rows                          # item ids are unique


def test_committed_stats_are_in_sync_with_the_summary():
    summary = STAGE_C / "pool_summary.json"
    if not summary.exists():
        pytest.skip("pool not built yet")
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert (STAGE_C / "pool_stats.md").read_text(encoding="utf-8").replace("\r\n", "\n") == bp.render_stats(data)
    manifest = json.loads((STAGE_C / "pool_manifest.json").read_text(encoding="utf-8"))
    assert manifest["pool"]["rows"] == data["pool"]["rows"] == sum(v["in_pool"] for v in data["sources"].values())


# ------------------------------------------------------------------- downloader

def make_row(tmp_path, content: bytes, algo: str, checksum: str | None = None, name="f.bin"):
    src = tmp_path / "remote" / name
    src.parent.mkdir(exist_ok=True)
    src.write_bytes(content)
    return {"source": "t", "file": name, "bytes": str(len(content)), "checksum_algo": algo,
            "checksum": checksum or "", "url": src.as_uri(), "local_path": f"out/{name}", "action": "planned"}


@pytest.mark.parametrize("algo", ["sha256", "md5", "git-blob-sha1"])
def test_hash_file_matches_hashlib(tmp_path, algo):
    data = b"hello\nworld" * 1000
    path = tmp_path / "x"; path.write_bytes(data)
    expected = {"sha256": hashlib.sha256(data).hexdigest(), "md5": hashlib.md5(data).hexdigest(),
                "git-blob-sha1": hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()}[algo]
    assert fs.hash_file(path, algo) == expected


def test_download_verifies_and_renames(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "REPO", tmp_path)
    data = b"abc" * 5000
    row = make_row(tmp_path, data, "sha256", hashlib.sha256(data).hexdigest())
    assert fs.verify(row) == (False, "missing")
    fs.download(row)
    assert fs.verify(row)[0] and (tmp_path / "out" / "f.bin").read_bytes() == data
    assert not list((tmp_path / "out").glob("*.part"))


def test_download_recovers_from_a_leftover_partial_file(tmp_path, monkeypatch):
    """A stale or truncated .part file never leaks into the result: the checksum decides."""
    monkeypatch.setattr(fs, "REPO", tmp_path)
    data = bytes(range(256)) * 400
    row = make_row(tmp_path, data, "sha256", hashlib.sha256(data).hexdigest())
    part = tmp_path / "out" / "f.bin.part"
    part.parent.mkdir()
    part.write_bytes(b"garbage")                                    # a partial file from an interrupted run
    fs.download(row)                                                # file:// ignores Range, so it starts over
    assert (tmp_path / "out" / "f.bin").read_bytes() == data and not part.exists()
    part.write_bytes(data + b"extra")                               # longer than the file: discarded
    (tmp_path / "out" / "f.bin").unlink()
    fs.download(row)
    assert fs.verify(row)[0]


def test_checksum_mismatch_stops_and_keeps_the_bad_file_aside(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "REPO", tmp_path)
    row = make_row(tmp_path, b"abc" * 5000, "sha256", "0" * 64)
    with pytest.raises(fs.ChecksumMismatch):
        fs.download(row)
    assert not (tmp_path / "out" / "f.bin").exists() and (tmp_path / "out" / "f.bin.bad").exists()


def test_verify_catches_wrong_size_and_wrong_content(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "REPO", tmp_path)
    data = b"abc" * 10
    row = make_row(tmp_path, data, "md5", hashlib.md5(data).hexdigest())
    fs.download(row)
    (tmp_path / "out" / "f.bin").write_bytes(b"xyz" * 10)             # same size, other bytes
    assert fs.verify(row)[0] is False
    (tmp_path / "out" / "f.bin").write_bytes(b"xyz")
    assert "size" in fs.verify(row)[1]


# ------------------------------------------------------------ BNAD method A pieces

def test_parse_block_offsets_and_cut_lines():
    lines = [json.dumps({"Category": f"c{i}", "Title": "t"}).encode() for i in range(4)]
    data = b"\n".join(lines) + b"\n"
    # a block starting mid-file: its first piece is the tail of a cut line and its last piece has no newline
    nl = bytes([10])
    block = b"xx" + lines[0] + nl + lines[1] + nl + lines[2] + nl + lines[3]
    got = bm.parse_block(block, start=100, site="s", file_size=10_000)
    assert [r["Category"] for _o, r in got] == ["c1", "c2"]
    first = 100 + len(b"xx" + lines[0]) + 1
    assert [o for o, _r in got] == [first, first + len(lines[1]) + 1]
    assert block[first - 100:first - 100 + len(lines[1])] == lines[1]       # the offset points at the line
    # block at offset 0 keeps the first line, with offset 0
    got0 = bm.parse_block(data, start=0, site="s", file_size=10_000)
    assert got0[0][0] == 0 and [r["Category"] for _o, r in got0] == ["c0", "c1", "c2", "c3"]
    assert got0[1][0] == len(lines[0]) + 1
    # a block that reaches the end of the file keeps its unterminated last line
    tail = bm.parse_block(b"cut" + b"\n" + lines[0], start=50, site="s", file_size=50 + 4 + len(lines[0]))
    assert [r["Category"] for _o, r in tail] == ["c0"]


def test_classify_and_block_order():
    mapping = {pl.nfc("খেলা"): {"taxonomy_id": "sports", "rule": "exact"},
               pl.nfc("জাতীয়"): {"taxonomy_id": "DROP", "rule": "keyword-review"}}
    assert bm.classify({"Category": "খেলা, ক্রিকেট"}, mapping) == (pl.nfc("খেলা"), "mapped")
    assert bm.classify({"Category": "জাতীয়"}, mapping)[1] == "drop"
    assert bm.classify({"Category": "নতুন"}, mapping)[1] == "unmapped"
    assert bm.classify({"Category": None}, mapping) == ("null", "unmapped")
    files = {"a.jsonl": {"bytes": str(5 * bm.BLOCK + 10)}, "b.jsonl": {"bytes": str(2 * bm.BLOCK)}}
    order = bm.block_order(files)
    assert len(order) == 7 and len(set(order)) == 7 and order == bm.block_order(files)
    assert sorted(order) == sorted([("a.jsonl", i * bm.BLOCK) for i in range(5)] + [("b.jsonl", i * bm.BLOCK) for i in range(2)])



# ------------------------------------------------------------ BNAD method B pieces

def test_split_lines_gives_true_byte_offsets():
    lines, rest = bb.split_lines(b"aa\nbbb\ncc", 100)
    assert lines == [(100, b"aa"), (103, b"bbb")] and rest == b"cc"
    assert bb.split_lines(b"x\n", 5) == ([(5, b"x")], b"")
    assert bb.split_lines(b"", 0) == ([], b"")


def test_method_b_stream_scan_matches_md5_offsets_and_skips_method_a(tmp_path, monkeypatch):
    mapping = {pl.nfc("স্বাস্থ্য"): {"taxonomy_id": "health", "rule": "exact"},
               pl.nfc("খেলা"): {"taxonomy_id": "sports", "rule": "exact"},
               pl.nfc("জাতীয়"): {"taxonomy_id": "DROP", "rule": "keyword-review"}}
    recs = [{"Category": "স্বাস্থ্য, রোগ", "Title": "ক", "Content": "এক"}, {"Category": "খেলা", "Title": "খ", "Content": "দুই"},
            {"Category": "স্বাস্থ্য", "Title": "গ", "Content": "তিন"}, {"Category": "জাতীয়", "Title": "ঘ", "Content": "চার"},
            {"Category": "নতুন", "Title": "ঙ", "Content": "পাঁচ"}, {"Category": "স্বাস্থ্য", "Title": "চ", "Content": "ছয়"}]
    raw = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs).encode("utf-8")   # no newline at the end
    offsets, pos = [], 0
    for line in raw.split(b"\n"):
        offsets.append(pos)
        pos += len(line) + 1
    monkeypatch.setattr(bb, "OUT", tmp_path)
    monkeypatch.setattr(bb, "SEGMENT", 37)            # lines are cut by the segment edges
    monkeypatch.setattr(bb, "fetch_segment", lambda url, start, length: raw[start:start + length])
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(3) as ex:
        res = bb.stream_file("t.jsonl", "unused", len(raw), ex, mapping, {("t.jsonl", offsets[2])}, lambda m: None)
    assert res["bytes"] == len(raw) and res["md5"] == hashlib.md5(raw).hexdigest()
    assert res["outcome"] == {"new": 2, "other": 3, "already_in_A": 1}
    assert res["sections"][pl.nfc("নতুন")] == 1 and res["sections"][pl.nfc("স্বাস্থ্য")] == 3
    out = [json.loads(ln) for ln in (tmp_path / "t.matches.jsonl.part").read_text(encoding="utf-8").splitlines()]
    assert [o["offset"] for o in out] == [offsets[0], offsets[5]]       # the line without final newline is kept
    assert [o["Title"] for o in out] == ["ক", "চ"] and all(o["section_status"] == "mapped" for o in out)
