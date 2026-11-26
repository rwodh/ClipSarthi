"""Tests for research/stage_c/agreement.py on hand-made fixtures.

Every expected value below was worked out by hand from the 2x2 table
(a both yes, b only A, c only B, d both no) and is written as a fraction.
"""
import csv
import math

import pandas as pd
import pytest

from research.stage_c import agreement as ag

LABELS = ["politics", "economy", "sports", "other", "health"]
COLUMNS = [
    "item_id", "primary_topic", "secondary_topic_1", "secondary_topic_2",
    "topic_could_not_tell", "format", "format_could_not_tell", "sentiment"]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow(r)
    return path


def row(item, p="", s1="", s2="", cnt="0", fmt="", fcnt="0", sent=""):
    return [item, p, s1, s2, cnt, fmt, fcnt, sent]


# Annotator A and B on five items:
#   i1  A: politics + economy     B: politics
#   i2  A: sports                 B: sports
#   i3  A: economy                B: politics + economy
#   i4  A: other                  B: other
#   i5  A: sports + economy       B: economy + sports
A_ROWS = [
    row("i1", "politics", "economy", fmt="news_report", sent="negative"),
    row("i2", "sports", fmt="news_report", sent="neutral"),
    row("i3", "economy", fmt="podcast_talk", sent="neutral"),
    row("i4", "other", fmt="vlog", sent="positive"),
    row("i5", "sports", "economy", fmt="", fcnt="1", sent="mixed"),
]
B_ROWS = [
    row("i1", "politics", fmt="news_report", sent="negative"),
    row("i2", "sports", fmt="interview_panel", sent="neutral"),
    row("i3", "politics", "economy", fmt="podcast_talk", sent="negative"),
    row("i4", "other", fmt="vlog", sent="positive"),
    row("i5", "economy", "sports", fmt="review", sent="mixed"),
]


@pytest.fixture
def result(tmp_path):
    a = ag.read_annotations(write(tmp_path / "a.csv", A_ROWS))
    b = ag.read_annotations(write(tmp_path / "b.csv", B_ROWS))
    table, summary = ag.compare(a, b, LABELS)
    return table.set_index("label"), summary


def close(x, y):
    return math.isclose(x, y, rel_tol=0, abs_tol=1e-12)


def test_binary_agreement_textbook_case():
    # a=4 b=1 c=2 d=3, N=10. p_e = 0.5*0.6 + 0.5*0.4 = 0.5.
    r = ag.binary_agreement(4, 1, 2, 3)
    assert close(r["raw"], 7 / 10)
    assert close(r["positive"], 8 / 11)
    assert close(r["negative"], 6 / 9)
    assert close(r["kappa"], (0.7 - 0.5) / 0.5)


def test_politics(result):
    t, _ = result
    r = t.loc["politics"]  # a=1 (i1), b=0, c=1 (i3), d=3
    assert (r.a, r.b, r.c, r.d, r.n) == (1, 0, 1, 3, 5)
    assert close(r.raw, 4 / 5)
    assert close(r.positive, 2 / 3)
    assert close(r.negative, 6 / 7)
    # p_e = 0.2*0.4 + 0.8*0.6 = 0.56
    assert close(r.kappa, (0.8 - 0.56) / (1 - 0.56))


def test_economy(result):
    t, _ = result
    r = t.loc["economy"]  # a=2 (i3,i5), b=1 (i1), c=0, d=2
    assert (r.a, r.b, r.c, r.d) == (2, 1, 0, 2)
    assert close(r.raw, 4 / 5)
    assert close(r.positive, 4 / 5)
    assert close(r.negative, 4 / 5)
    # p_e = 0.6*0.4 + 0.4*0.6 = 0.48
    assert close(r.kappa, (0.8 - 0.48) / (1 - 0.48))


def test_perfect_agreement_labels(result):
    t, _ = result
    for label in ("sports", "other"):
        r = t.loc[label]
        assert close(r.raw, 1) and close(r.positive, 1) and close(r.negative, 1)
        assert close(r.kappa, 1)


def test_unused_label_gives_nan_not_a_number(result):
    t, _ = result
    r = t.loc["health"]  # a=b=c=0, d=5: positive and kappa undefined
    assert (r.a, r.d) == (0, 5)
    assert close(r.raw, 1) and close(r.negative, 1)
    assert math.isnan(r.positive) and math.isnan(r.kappa)


def test_primary_label_agreement(result):
    _, s = result
    p = s["primary"]  # i1, i2, i4 agree; i3, i5 do not
    assert (p["n"], p["agree"]) == (5, 3)
    assert close(p["share"], 3 / 5)
    # A primaries: politics 1, sports 2, economy 1, other 1
    # B primaries: politics 2, sports 1, economy 1, other 1
    # p_e = (1*2 + 2*1 + 1*1 + 1*1) / 25 = 6/25
    assert close(p["kappa"], (3 / 5 - 6 / 25) / (1 - 6 / 25))


def test_format_skips_could_not_tell(result):
    _, s = result
    f = s["format"]  # i5 skipped (A could not tell); i1, i3, i4 agree; i2 does not
    assert (f["n"], f["agree"]) == (4, 3)
    # A: news 2, podcast 1, vlog 1; B: news 1, interview 1, podcast 1, vlog 1
    # p_e = (2*1 + 1*1 + 1*1) / 16 = 4/16
    assert close(f["kappa"], (3 / 4 - 4 / 16) / (1 - 4 / 16))


def test_sentiment(result):
    _, s = result
    x = s["sentiment"]  # i3 differs (neutral vs negative)
    assert (x["n"], x["agree"]) == (5, 4)
    # A: negative 1, neutral 2, positive 1, mixed 1; B: negative 2, neutral 1, positive 1, mixed 1
    # p_e = (1*2 + 2*1 + 1*1 + 1*1) / 25 = 6/25
    assert close(x["kappa"], (4 / 5 - 6 / 25) / (1 - 6 / 25))


def test_all_positive_label_has_undefined_negative_agreement():
    r = ag.binary_agreement(5, 0, 0, 0)
    assert close(r["positive"], 1) and math.isnan(r["negative"]) and math.isnan(r["kappa"])


def test_unmatched_and_could_not_tell_items_are_counted_not_scored(tmp_path):
    a = write(tmp_path / "a.csv", A_ROWS + [row("only_a", "sports"), row("x", cnt="1")])
    b = write(tmp_path / "b.csv", B_ROWS + [row("only_b", "sports"), row("x", "sports")])
    table, s = ag.compare(ag.read_annotations(a), ag.read_annotations(b), LABELS)
    assert s["only_in_a"] == ["only_a"] and s["only_in_b"] == ["only_b"]
    assert s["topic_could_not_tell_excluded"] == ["x"]
    assert s["items_scored"] == 5
    assert set(table["n"]) == {5}


@pytest.mark.parametrize("bad, message", [
    (row("z", "other", "sports"), "exclusive"),
    (row("z", "politcs"), "unknown topic"),
    (row("z", "sports", "sports"), "twice"),
    (row("z", "", "sports"), "no primary_topic"),
    (row("z", "sports", cnt="1"), "labels given"),
    (row("i1", "sports"), "duplicate item_id"),
    (row("z", "sports", cnt="yes"), "flag must be"),
])
def test_invalid_rows_are_rejected(tmp_path, bad, message):
    df = ag.read_annotations(write(tmp_path / "a.csv", A_ROWS + [bad]))
    with pytest.raises(ValueError, match=message):
        ag.topic_sets(df, LABELS)


def test_real_taxonomy_and_cli(tmp_path, capsys):
    tax = ag.load_taxonomy()
    labels = ag.topic_ids(tax)
    assert ag.exclusive_ids(tax) == {"other"}
    a = write(tmp_path / "a.csv", [row("i1", "politics", "crime_law"), row("i2", "religion")])
    b = write(tmp_path / "b.csv", [row("i1", "crime_law", "politics"), row("i2", "religion")])
    out = tmp_path / "per_label.csv"
    assert ag.main([str(a), str(b), "--out-csv", str(out)]) == 0
    table = pd.read_csv(out)
    assert list(table["label"]) == labels
    crime = table.set_index("label").loc["crime_law"]
    assert (crime.a, crime.d) == (1, 1) and close(crime.raw, 1.0)
    assert '"items_scored": 2' in capsys.readouterr().out


def test_template_columns_are_readable():
    df = ag.read_annotations(ag.TAXONOMY_PATH.with_name("annotation_template.csv"))
    assert df.empty
    assert set(ag.REQUIRED_COLUMNS) <= set(df.columns)
