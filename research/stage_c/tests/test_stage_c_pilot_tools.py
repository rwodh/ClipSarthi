"""Pilot tools: select_pilot.py, make_annotator_packs.py, merge_annotations.py on synthetic data."""
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from research.stage_c import make_annotator_packs as packs
from research.stage_c import merge_annotations as merge
from research.stage_c import select_pilot as sp

STAGE_C = Path(sp.__file__).resolve().parent
TEMPLATE_COLUMNS = (STAGE_C / "annotation_template.csv").read_text(encoding="utf-8").splitlines()[0].split(",")


def candidates(n_en=40, n_bn=40, n_mixed=40, channels=12):
    rows = []
    for lang, n in (("en", n_en), ("bn", n_bn), ("mixed", n_mixed)):
        for i in range(n):
            rows.append({"item_id": f"{lang}{i:03d}", "title": f"Title {lang} {i}", "language": lang, "duration_sec": "120",
                         "tier": "A", "reference_source": "a5_hand", "channel_id_hash": f"ch{lang}{i % channels}",
                         "reference_text": f"hand transcript {lang} {i} " * 3, "script": "bengali" if lang == "bn" else "latin"})
    return pd.DataFrame(rows)


def write_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- select_pilot

def test_selects_fifty_stratified_deterministic_and_capped(tmp_path):
    src = write_csv(candidates(), tmp_path / "c.csv")
    assert sp.main([str(src), "--out", str(tmp_path / "o1")]) == 0
    assert sp.main([str(src), "--out", str(tmp_path / "o2")]) == 0
    a = pd.read_csv(tmp_path / "o1" / "pilot_items.csv", dtype=str)
    b = pd.read_csv(tmp_path / "o2" / "pilot_items.csv", dtype=str)
    assert a.equals(b) and len(a) == 50
    assert a["language"].value_counts().to_dict() == {"en": 17, "bn": 17, "mixed": 16}
    assert a["channel_id_hash"].value_counts().max() <= 3
    man = json.loads((tmp_path / "o1" / "pilot_selection_manifest.json").read_text(encoding="utf-8"))
    assert man["seed"] == 20261127 and man["n_selected"] == 50 and len(man["candidates_sha256"]) == 64
    assert sp.main([str(src), "--out", str(tmp_path / "o3"), "--seed", "1"]) == 0
    assert not a["item_id"].equals(pd.read_csv(tmp_path / "o3" / "pilot_items.csv", dtype=str)["item_id"])


def test_drops_ineligible_rows_and_counts_reasons():
    df = candidates(10, 10, 10)
    df.loc[0, "tier"] = "B"
    df.loc[1, "reference_source"] = "whisper_asr"
    df.loc[2, "reference_text"] = ""
    df.loc[3, "duration_sec"] = "900"
    df.loc[4, "item_id"] = df.loc[5, "item_id"]
    ok, dropped = sp.screen(df, 300, {"bn000"})
    assert dropped == {"not Tier A": 1, "reference source is not a human source": 1, "no reference text": 1,
                       "longer than 300 s": 1, "duplicate item_id": 1, "in the exclude list": 1}
    assert len(ok) == 24 and not (ok["tier"] != "A").any()


def test_a_short_language_gives_its_places_to_the_others(tmp_path):
    src = write_csv(candidates(40, 40, 5), tmp_path / "c.csv")
    assert sp.main([str(src), "--out", str(tmp_path / "o")]) == 0
    got = pd.read_csv(tmp_path / "o" / "pilot_items.csv", dtype=str)["language"].value_counts().to_dict()
    assert got["mixed"] == 5 and sum(got.values()) == 50 and got["en"] + got["bn"] == 45


def test_reports_a_shortfall_with_exit_code_2(tmp_path):
    src = write_csv(candidates(5, 5, 5), tmp_path / "c.csv")
    assert sp.main([str(src), "--out", str(tmp_path / "o")]) == 2
    assert len(pd.read_csv(tmp_path / "o" / "pilot_items.csv")) == 15


def test_missing_columns_fail_loudly(tmp_path):
    src = write_csv(candidates(3, 3, 3).drop(columns=["tier"]), tmp_path / "c.csv")
    with pytest.raises(ValueError, match="missing columns"):
        sp.main([str(src), "--out", str(tmp_path / "o")])


def test_reference_path_column_is_read(tmp_path):
    (tmp_path / "t.txt").write_text("from a file", encoding="utf-8")
    df = candidates(1, 1, 1).drop(columns=["reference_text"])
    df["reference_path"] = "t.txt"
    cand = sp.read_candidates(write_csv(df, tmp_path / "c.csv"))
    assert (cand["reference_text"] == "from a file").all()


# --------------------------------------------------------------------------- packs

@pytest.fixture
def pilot(tmp_path):
    src = write_csv(candidates(6, 6, 6), tmp_path / "c.csv")
    sp.main([str(src), "--out", str(tmp_path / "pilot"), "--n", "12"])
    return tmp_path / "pilot" / "pilot_items.csv"


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_packs_hold_titles_and_references_only(pilot, tmp_path):
    out = tmp_path / "packs"
    assert packs.main([str(pilot), "--annotators", "ann1", "ann2", "--out", str(out)]) == 0
    items = pd.read_csv(pilot, dtype=str, keep_default_na=False)
    for a in ("ann1", "ann2"):
        folder = out / a
        assert {p.name for p in folder.iterdir()} == {"items", "annotation.csv", "annotation_guide_v1.md",
                                                       "taxonomy_v1.yaml", "README.txt"}
        assert len(list((folder / "items").iterdir())) == 12
        text = (folder / "items" / f"{items.item_id[0]}.txt").read_text(encoding="utf-8")
        assert items.title[0] in text and items.reference_text[0].strip() in text
        rows = read_rows(folder / "annotation.csv")
        assert list(rows[0]) == TEMPLATE_COLUMNS and {r["annotator_id"] for r in rows} == {a}
        assert all(not r["primary_topic"] and not r["sentiment"] for r in rows)
        assert {r["guideline_version"] for r in rows} == {"1.0-draft"} and {r["taxonomy_version"] for r in rows} == {"1.0-draft"}
    order = {a: [r["item_id"] for r in read_rows(out / a / "annotation.csv")] for a in ("ann1", "ann2")}
    assert sorted(order["ann1"]) == sorted(order["ann2"]) and order["ann1"] != order["ann2"]
    assert "ann2" not in " ".join(p.read_text(encoding="utf-8") for p in (out / "ann1").rglob("*.csv"))
    man = json.loads((out / "_coordinator" / "pack_manifest.json").read_text(encoding="utf-8"))
    assert set(man["annotators"]) == {"ann1", "ann2"}


def test_packs_refuse_asr_sources_asr_columns_and_overwrites(pilot, tmp_path):
    df = pd.read_csv(pilot, dtype=str, keep_default_na=False)
    bad = df.copy()
    bad.loc[0, "reference_source"] = "asr_draft"
    with pytest.raises(ValueError, match="not a human source"):
        packs.check_items(bad)
    with pytest.raises(ValueError, match="ASR/prediction columns"):
        packs.check_items(df.assign(text_asr="x"))
    bad = df.copy()
    bad.loc[0, "item_id"] = "../evil"
    with pytest.raises(ValueError, match="file name"):
        packs.check_items(bad)
    out = tmp_path / "packs"
    packs.main([str(pilot), "--annotators", "ann1", "--out", str(out)])
    with pytest.raises(FileExistsError):
        packs.main([str(pilot), "--annotators", "ann1", "--out", str(out)])


# --------------------------------------------------------------------------- merge

def fill(path, name, labels):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for i, row in df.iterrows():
        for k, v in labels(row["item_id"]).items():
            df.at[i, k] = v
    out = path.with_name(f"{name}.csv")
    df.to_csv(out, index=False, encoding="utf-8")
    return out


def annotated(pilot, tmp_path):
    out = tmp_path / "packs"
    packs.main([str(pilot), "--annotators", "ann1", "ann2", "--out", str(out)])
    topics = ["sports", "politics", "economy", "health"]

    def labels(flip):
        def f(item):
            n = int(item[-3:]) % 4
            t = topics[(n + (1 if flip and n == 0 else 0)) % 4]
            return {"primary_topic": t, "topic_could_not_tell": "0", "format": "news_report",
                    "format_evidence": "transcript_title", "format_could_not_tell": "0", "sentiment": "neutral",
                    "label_minutes": "2.5"}
        return f

    return (fill(out / "ann1" / "annotation.csv", "ann1_filled", labels(False)),
            fill(out / "ann2" / "annotation.csv", "ann2_filled", labels(True)))


def test_merge_writes_merged_and_adjudication_files(pilot, tmp_path, capsys):
    a, b = annotated(pilot, tmp_path)
    assert merge.main([str(a), str(b), "--out", str(tmp_path / "m"), "--items", str(pilot), "--run-agreement"]) == 0
    m = pd.read_csv(tmp_path / "m" / "merged_annotations.csv", dtype=str, keep_default_na=False)
    assert len(m) == 12 and set(m["annotator_ids"]) == {"ann1;ann2"}
    assert {"primary_topic__ann1", "primary_topic__ann2", "sentiment__ann1", "needs_adjudication"} <= set(m.columns)
    adj = pd.read_csv(tmp_path / "m" / "adjudication_list.csv", dtype=str, keep_default_na=False)
    assert len(adj) > 0 and adj["reasons"].str.contains("primary_topic").all()
    assert int(m["needs_adjudication"].astype(int).sum()) == len(adj)
    assert (tmp_path / "m" / "per_label_ann1_ann2.csv").exists()
    out = capsys.readouterr().out
    assert "agreement report:" in out and "items_scored" in out


def test_merge_lists_all_problems_and_writes_nothing(pilot, tmp_path, capsys):
    a, b = annotated(pilot, tmp_path)
    df = pd.read_csv(b, dtype=str, keep_default_na=False)
    df.loc[0, "primary_topic"] = "not_a_topic"
    df.loc[1, "sentiment"] = "angry"
    df.loc[2, "format"] = "podcast_chat"
    df.to_csv(b, index=False)
    assert merge.main([str(a), str(b), "--out", str(tmp_path / "m"), "--items", str(pilot)]) == 1
    text = capsys.readouterr().out
    assert "unknown topic" in text and "unknown sentiment" in text and "unknown format" in text
    assert not (tmp_path / "m").exists()


def test_merge_needs_distinct_annotators_and_full_coverage(pilot, tmp_path, capsys):
    a, _ = annotated(pilot, tmp_path)
    assert merge.main([str(a), str(a), "--out", str(tmp_path / "m")]) == 1
    assert "already used" in capsys.readouterr().out
    short = tmp_path / "short.csv"
    pd.read_csv(a, dtype=str, keep_default_na=False).iloc[:8].to_csv(short, index=False)
    other = tmp_path / "other.csv"
    pd.read_csv(a, dtype=str, keep_default_na=False).assign(annotator_id="ann9").to_csv(other, index=False)
    assert merge.main([str(short), str(other), "--out", str(tmp_path / "m"), "--items", str(pilot)]) == 1
    assert "not labelled" in capsys.readouterr().out


# --------------------------------------------------------------------------- PREREG section 10: pilot never in test

def test_pilot_item_in_test_split_fails_the_split_check():
    from research.stage_c import make_splits as ms
    df = pd.DataFrame({"item_id": ["a", "b", "c", "d"], "split": ["train", "val", "test", "test"]})
    ms.check_no_pilot_in_test(df, {"a", "b", "zzz"})                  # pilot items only in train/val: fine
    with pytest.raises(ValueError, match="pilot item"):
        ms.check_no_pilot_in_test(df, {"c"})
    with pytest.raises(ValueError):
        ms.check_no_pilot_in_test(df, ["a", "d"])


def test_read_pilot_ids_missing_file_is_empty(tmp_path):
    from research.stage_c import make_splits as ms
    assert ms.read_pilot_ids(tmp_path / "nope.csv") == set()
    f = tmp_path / "p.csv"
    f.write_text("item_id,title\nx1,t\nx2,u\n", encoding="utf-8")
    assert ms.read_pilot_ids(f) == {"x1", "x2"}
