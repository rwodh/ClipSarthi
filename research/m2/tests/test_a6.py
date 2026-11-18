"""A6 (ASR model for the app): the fixed test set is exactly what A6_DECISION.md says, and the selection is a pure function of the manifest."""
from pathlib import Path

import pytest

from research.m2 import a6, p3

DECISION = (Path(__file__).resolve().parents[1] / "A6_DECISION.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sel():
    return a6.selection(p3.load_inputs())


def test_the_selection_equals_the_recordings_named_in_the_decision_file(sel):
    assert len(sel["short"]) == 10 and sum(r["dataset"] == p3.BM for r in sel["short"]) == 5
    for r in sel["short"] + sel["long"]:
        assert f"`{r['recording_id']}`" in DECISION, r["recording_id"]
    assert f"`{sel['warmup']['recording_id']}`" in DECISION
    assert sel["long_total_s"] == pytest.approx(119.4) and not sel["long_overlaps_short"]
    assert [r["recording_id"] for r in sel["long"]][-1] == "sib_1011_8664990033458211399"


def test_the_short_set_is_reported_test_only_and_the_long_file_is_fleurs_test_only(sel):
    inputs = p3.load_inputs()
    rows = {r["recording_id"]: r for r in inputs["reported"]}
    for r in sel["short"] + sel["long"]:
        row = rows[r["recording_id"]]                                   # in the reported set: no asr_dev, none of the eight
        assert int(row["asr_dev"]) == 0 and row["recording_id"] not in inputs["excluded"]
    assert all(rows[r["recording_id"]]["fleurs_split"] == "test" for r in sel["long"])
    assert all(float(rows[r["recording_id"]]["duration_s"]) <= 30 for r in sel["short"])
    warm = next(r for r in inputs["manifest"] if r["recording_id"] == sel["warmup"]["recording_id"])
    assert int(warm["asr_dev"]) == 1 and warm["dataset"] == p3.BM       # the warm-up is never a reported recording


def test_selection_is_by_hash_and_independent_of_row_order():
    rows = [{"recording_id": f"r{i}", "dataset": p3.BM, "duration_s": "1", "fleurs_split": ""} for i in range(30)]
    a = [r["recording_id"] for r in a6.pick_short(rows, p3.BM)]
    b = [r["recording_id"] for r in a6.pick_short(list(reversed(rows)), p3.BM)]
    assert a == b and len(set(a)) == 5
    assert a == sorted((r["recording_id"] for r in rows), key=a6.rank_key)[:5]


def test_the_long_file_is_the_prefix_closest_to_120_seconds():
    mk = lambda d: {"recording_id": f"x{d}", "dataset": p3.SIB, "fleurs_split": "test", "duration_s": str(d)}   # noqa: E731
    assert len(a6.pick_long([mk(60), mk(50), mk(30), mk(30)])) == 2      # 110 (two) versus 140 (three): 110 is closer
    assert len(a6.pick_long([mk(60), mk(65), mk(30)])) == 2              # 125 versus 155
    assert len(a6.pick_long([mk(100), mk(40)])) == 1                     # 100 versus 140: 20 versus 20 is a tie, the shorter wins
    with pytest.raises(ValueError):
        a6.pick_long([])


def test_the_decision_states_the_five_criteria_the_ranking_and_the_limitation():
    for phrase in ("3 GB", "Real-time factor ≤ 1.0", "Timestamps usable for SRT", "Licence allows use in the app", "2-minute input",
                   "pooled strict WER", "No spontaneous speech and no code-mixed speech was tested", "fixed on 18 November 2026, before any measurement"):
        assert phrase.lower() in DECISION.lower(), phrase
