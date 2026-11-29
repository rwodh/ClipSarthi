"""Merge the annotators' files of the pilot and prepare the agreement report (plan v3, section 2).

    uv run python -m research.stage_c.merge_annotations ann1.csv ann2.csv --out research/data/stage_c/pilot/merged ^
        [--items pilot_items.csv] [--run-agreement]

Each input is one annotator's annotation.csv (the template columns, one annotator_id per file). The tool
  * checks every file (labels are taxonomy ids, at most 2 secondaries, `other` alone, could-not-tell
    flags, format / format_evidence / sentiment values, one annotator id per file, all item ids in --items
    present, no duplicates), and lists every problem at once;
  * writes <out>/merged_annotations.csv: one row per item, the shared metadata once, an `annotator_ids`
    column ("ann1;ann2") and, for each annotator, the label columns suffixed `__<annotator_id>`;
  * writes <out>/adjudication_list.csv: items where the annotators differ in the topic label set, the
    primary topic, a could-not-tell flag, the format or the sentiment, with the reasons, for the third
    person or the owner;
  * prints (and with --run-agreement runs) the agreement report:
        python -m research.stage_c.agreement ann1.csv ann2.csv   (per-label raw / positive / negative
        agreement and kappa, primary-label agreement, format and sentiment agreement)
Only two annotators can be compared by agreement.py; with more files the merge still works and the
agreement report is run for every pair.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from research.stage_c import agreement, c3lib

LABEL_COLUMNS = ("primary_topic", "secondary_topic_1", "secondary_topic_2", "topic_could_not_tell", "format",
                 "format_evidence", "format_could_not_tell", "sentiment", "labelled_at_utc", "label_minutes", "notes")
SHARED_COLUMNS = ("item_id", "title", "language", "script", "duration_sec", "tier", "reference_source", "channel_id_hash",
                  "speaker_id_hash", "guideline_version", "taxonomy_version")
COMPARED = ("primary_topic", "topic_could_not_tell", "format", "format_could_not_tell", "sentiment")


def validate(df: pd.DataFrame, name: str, tax: dict) -> list[str]:
    """Problems of one annotator's file (empty list = fine). Reuses agreement.topic_sets for the topic rules."""
    errors: list[str] = []
    ids = {x for x in df["annotator_id"].unique() if x}
    if len(ids) != 1:
        errors.append(f"{name}: annotator_id must be filled and the same on every row (found {sorted(ids) or 'none'})")
    try:
        agreement.topic_sets(df, agreement.topic_ids(tax), agreement.exclusive_ids(tax))
    except ValueError as exc:
        errors.append(f"{name}: {exc}")
    formats = {f["id"] for f in tax["formats"]}
    sentiments = {s["id"] for s in tax["sentiment"]["labels"]}
    evidence = set(tax["format_evidence_values"])
    for n, row in enumerate(df.to_dict("records"), start=2):
        where = f"{name} row {n} ({row['item_id']})"
        if row["format"] and row["format"] not in formats:
            errors.append(f"{where}: unknown format {row['format']!r}")
        if row["format_evidence"] and row["format_evidence"] not in evidence:
            errors.append(f"{where}: unknown format_evidence {row['format_evidence']!r}")
        if row["sentiment"] and row["sentiment"] not in sentiments:
            errors.append(f"{where}: unknown sentiment {row['sentiment']!r}")
        if row["format_could_not_tell"] == "1" and row["format"]:
            errors.append(f"{where}: format_could_not_tell=1 but a format is given")
        if row["label_minutes"]:
            try:
                if float(row["label_minutes"]) < 0:
                    raise ValueError
            except ValueError:
                errors.append(f"{where}: label_minutes must be a non-negative number")
    return errors


def label_set(row: dict) -> frozenset[str]:
    return frozenset(x for x in (row["primary_topic"], row["secondary_topic_1"], row["secondary_topic_2"]) if x)


def merge(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(merged wide table, adjudication list). frames: {annotator_id: validated dataframe}."""
    ann = list(frames)
    indexed = {a: f.set_index("item_id") for a, f in frames.items()}
    items = sorted(set().union(*[set(f.index) for f in indexed.values()]))
    rows, adjudicate = [], []
    for item in items:
        present = [a for a in ann if item in indexed[a].index]
        base = indexed[present[0]].loc[item]
        row = {c: base[c] for c in SHARED_COLUMNS if c in base.index and c != "item_id"}
        row = {"item_id": item, "annotator_ids": ";".join(present), **row}
        for a in present:
            r = indexed[a].loc[item]
            for c in LABEL_COLUMNS:
                row[f"{c}__{a}"] = r[c]
        reasons = []
        if len(present) < len(ann):
            reasons.append("missing from " + ", ".join(sorted(set(ann) - set(present))))
        for a, b in itertools.combinations(present, 2):
            ra, rb = indexed[a].loc[item].to_dict(), indexed[b].loc[item].to_dict()
            if label_set(ra) != label_set(rb):
                reasons.append(f"topic set {a}={sorted(label_set(ra)) or '-'} {b}={sorted(label_set(rb)) or '-'}")
            for c in COMPARED:
                if ra[c] != rb[c]:
                    reasons.append(f"{c}: {a}={ra[c] or '-'} {b}={rb[c] or '-'}")
        row["n_annotators"] = len(present)
        row["needs_adjudication"] = int(bool(reasons))
        rows.append(row)
        if reasons:
            adjudicate.append({"item_id": item, "title": base["title"], "reasons": " | ".join(dict.fromkeys(reasons))})
    return pd.DataFrame(rows), pd.DataFrame(adjudicate, columns=["item_id", "title", "reasons"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("annotations", type=Path, nargs="+", help="one annotation.csv per annotator (at least 2)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--items", type=Path, default=None, help="pilot_items.csv: every item must be labelled by everyone")
    ap.add_argument("--taxonomy", type=Path, default=agreement.TAXONOMY_PATH)
    ap.add_argument("--run-agreement", action="store_true")
    args = ap.parse_args(argv)
    if len(args.annotations) < 2:
        ap.error("give at least two annotation files")
    tax = agreement.load_taxonomy(args.taxonomy)
    frames, errors = {}, []
    for path in args.annotations:
        df = agreement.read_annotations(path)
        errors += validate(df, path.name, tax)
        a = next(iter({x for x in df["annotator_id"] if x}), path.stem)
        if a in frames:
            errors.append(f"{path.name}: annotator id {a!r} is already used by another file")
        frames[a] = df
    if args.items is not None:
        want = set(pd.read_csv(args.items, dtype=str, keep_default_na=False)["item_id"])
        for a, df in frames.items():
            have = set(df["item_id"])
            if want - have:
                errors.append(f"{a}: {len(want - have)} pilot item(s) not labelled, e.g. {sorted(want - have)[:3]}")
            if have - want:
                errors.append(f"{a}: {len(have - want)} item(s) not in the pilot list, e.g. {sorted(have - want)[:3]}")
    if errors:
        print("PROBLEMS (nothing written):\n  " + "\n  ".join(errors))
        return 1
    merged, adjudication = merge(frames)
    args.out.mkdir(parents=True, exist_ok=True)
    merged.to_csv(args.out / "merged_annotations.csv", index=False, encoding="utf-8", lineterminator="\n")
    adjudication.to_csv(args.out / "adjudication_list.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"{len(merged)} items, annotators {sorted(frames)}; {len(adjudication)} need adjudication "
          f"({100 * len(adjudication) / max(len(merged), 1):.0f}%)")
    print(f"wrote {args.out / 'merged_annotations.csv'} and {args.out / 'adjudication_list.csv'}")
    names = {}
    for path in args.annotations:
        names[path] = next(iter({x for x in agreement.read_annotations(path)["annotator_id"] if x}))
    for a, b in itertools.combinations(args.annotations, 2):
        out_csv = args.out / f"per_label_{names[a]}_{names[b]}.csv"
        print(f"agreement report: uv run python -m research.stage_c.agreement {a} {b} --out-csv {out_csv}")
        if args.run_agreement:
            agreement.main([str(a), str(b), "--out-csv", str(out_csv)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
