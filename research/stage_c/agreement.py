"""Inter-annotator agreement for the Stage C pilot (plan v3, section 2).

Reads two annotators' copies of annotation_template.csv and reports, per topic
label, from the 2x2 table (a = both yes, b = only A yes, c = only B yes,
d = both no, N = a + b + c + d):

    raw agreement       (a + d) / N
    positive agreement  2a / (2a + b + c)
    negative agreement  2d / (2d + b + c)
    Cohen's kappa       (p_o - p_e) / (1 - p_e)

plus primary-label agreement (share of items with the same primary topic, and
its Cohen's kappa), and the same two figures for format and sentiment where
both annotators gave a value. Undefined values (zero denominators, or p_e = 1)
are NaN, never 0 or 1.

Items are matched on item_id. Items present in only one file, and items where
either annotator set topic_could_not_tell, are counted but not scored.

Usage:
    python -m research.stage_c.agreement annotator_a.csv annotator_b.csv
        [--taxonomy research/stage_c/taxonomy_v1.yaml] [--out-csv per_label.csv]
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

TAXONOMY_PATH = Path(__file__).with_name("taxonomy_v1.yaml")
TOPIC_COLUMNS = ("primary_topic", "secondary_topic_1", "secondary_topic_2")
REQUIRED_COLUMNS = ("item_id", *TOPIC_COLUMNS, "topic_could_not_tell")
NAN = float("nan")


def load_taxonomy(path: Path | str = TAXONOMY_PATH) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def topic_ids(taxonomy: dict) -> list[str]:
    return [t["id"] for t in taxonomy["topics"]]


def exclusive_ids(taxonomy: dict) -> set[str]:
    return {t["id"] for t in taxonomy["topics"] if t.get("exclusive")}


def read_annotations(path: Path | str) -> pd.DataFrame:
    """Read one annotator's CSV; every cell as a stripped string, empty for blank."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return df.apply(lambda col: col.str.strip())


def _flag(value: str) -> bool:
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"flag must be 0, 1 or empty, got {value!r}")


def topic_sets(
    df: pd.DataFrame, labels: list[str], exclusive: set[str] = frozenset({"other"})
) -> tuple[dict[str, tuple[str, frozenset[str]]], set[str]]:
    """Validate rows and return ({item_id: (primary, label set)}, could-not-tell ids).

    Raises ValueError listing every invalid row.
    """
    valid = set(labels)
    errors: list[str] = []
    sets: dict[str, tuple[str, frozenset[str]]] = {}
    could_not_tell: set[str] = set()
    seen: set[str] = set()
    for row_no, row in enumerate(df.to_dict("records"), start=2):  # 1 = header
        item = row["item_id"]
        where = f"row {row_no} (item_id={item!r})"
        if not item:
            errors.append(f"{where}: empty item_id")
            continue
        if item in seen:
            errors.append(f"{where}: duplicate item_id")
            continue
        seen.add(item)
        given = [row[c] for c in TOPIC_COLUMNS if row[c]]
        try:
            cnt = _flag(row["topic_could_not_tell"])
        except ValueError as exc:
            errors.append(f"{where}: topic_could_not_tell: {exc}")
            continue
        if cnt:
            if given:
                errors.append(f"{where}: topic_could_not_tell=1 but topic labels given")
            could_not_tell.add(item)
            continue
        if not row["primary_topic"]:
            errors.append(f"{where}: no primary_topic and topic_could_not_tell is not 1")
            continue
        unknown = [g for g in given if g not in valid]
        if unknown:
            errors.append(f"{where}: unknown topic label(s) {unknown}")
            continue
        if len(set(given)) != len(given):
            errors.append(f"{where}: the same label is given twice {given}")
            continue
        if len(given) > 1 and exclusive.intersection(given):
            errors.append(f"{where}: exclusive label combined with others {given}")
            continue
        sets[item] = (row["primary_topic"], frozenset(given))
    if errors:
        raise ValueError("invalid annotations:\n  " + "\n  ".join(errors))
    return sets, could_not_tell


def binary_agreement(a: int, b: int, c: int, d: int) -> dict:
    """Agreement figures for one label from its 2x2 table."""
    n = a + b + c + d
    if n == 0:
        return {"n": 0, "a": a, "b": b, "c": c, "d": d,
                "raw": NAN, "positive": NAN, "negative": NAN, "kappa": NAN}
    raw = (a + d) / n
    pos_den = 2 * a + b + c
    neg_den = 2 * d + b + c
    p_yes_a = (a + b) / n
    p_yes_b = (a + c) / n
    p_e = p_yes_a * p_yes_b + (1 - p_yes_a) * (1 - p_yes_b)
    return {
        "n": n, "a": a, "b": b, "c": c, "d": d,
        "raw": raw,
        "positive": 2 * a / pos_den if pos_den else NAN,
        "negative": 2 * d / neg_den if neg_den else NAN,
        "kappa": (raw - p_e) / (1 - p_e) if not math.isclose(p_e, 1.0) else NAN,
    }


def categorical_agreement(x: list[str], y: list[str]) -> dict:
    """Share of equal pairs and Cohen's kappa for one single-choice field."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    n = len(x)
    if n == 0:
        return {"n": 0, "agree": 0, "share": NAN, "kappa": NAN}
    agree = sum(1 for p, q in zip(x, y) if p == q)
    p_o = agree / n
    cx, cy = Counter(x), Counter(y)
    p_e = sum(cx[k] * cy[k] for k in cx) / (n * n)
    kappa = (p_o - p_e) / (1 - p_e) if not math.isclose(p_e, 1.0) else NAN
    return {"n": n, "agree": agree, "share": p_o, "kappa": kappa}


def per_label_agreement(
    sets_a: dict[str, frozenset[str]], sets_b: dict[str, frozenset[str]], labels: list[str]
) -> pd.DataFrame:
    """One row per label, over the items present in both inputs."""
    items = sorted(set(sets_a) & set(sets_b))
    rows = []
    for label in labels:
        a = b = c = d = 0
        for item in items:
            in_a, in_b = label in sets_a[item], label in sets_b[item]
            if in_a and in_b:
                a += 1
            elif in_a:
                b += 1
            elif in_b:
                c += 1
            else:
                d += 1
        rows.append({"label": label, **binary_agreement(a, b, c, d)})
    return pd.DataFrame(rows)


def _paired_values(df_a: pd.DataFrame, df_b: pd.DataFrame, items: list[str], column: str,
                   skip_flag: str | None = None) -> tuple[list[str], list[str]]:
    if column not in df_a.columns or column not in df_b.columns:
        return [], []
    ia, ib = df_a.set_index("item_id"), df_b.set_index("item_id")
    xs, ys = [], []
    for item in items:
        if skip_flag and skip_flag in ia.columns and skip_flag in ib.columns:
            if _flag(ia.at[item, skip_flag]) or _flag(ib.at[item, skip_flag]):
                continue
        va, vb = ia.at[item, column], ib.at[item, column]
        if va and vb:
            xs.append(va)
            ys.append(vb)
    return xs, ys


def compare(df_a: pd.DataFrame, df_b: pd.DataFrame, labels: list[str],
            exclusive: set[str] = frozenset({"other"})) -> tuple[pd.DataFrame, dict]:
    """Per-label table and a summary dict for two annotators' rows."""
    full_a, cnt_a = topic_sets(df_a, labels, exclusive)
    full_b, cnt_b = topic_sets(df_b, labels, exclusive)
    ids_a = set(full_a) | cnt_a
    ids_b = set(full_b) | cnt_b
    shared = ids_a & ids_b
    scored = sorted(i for i in shared if i in full_a and i in full_b)

    sets_a = {i: full_a[i][1] for i in scored}
    sets_b = {i: full_b[i][1] for i in scored}
    table = per_label_agreement(sets_a, sets_b, labels)
    primary = categorical_agreement([full_a[i][0] for i in scored], [full_b[i][0] for i in scored])
    shared_sorted = sorted(shared)
    summary = {
        "items_a": len(ids_a),
        "items_b": len(ids_b),
        "only_in_a": sorted(ids_a - ids_b),
        "only_in_b": sorted(ids_b - ids_a),
        "topic_could_not_tell_excluded": sorted(shared - set(scored)),
        "items_scored": len(scored),
        "primary": primary,
        "format": categorical_agreement(*_paired_values(df_a, df_b, shared_sorted, "format",
                                                        "format_could_not_tell")),
        "sentiment": categorical_agreement(*_paired_values(df_a, df_b, shared_sorted, "sentiment")),
    }
    return table, summary


def _json_safe(obj):
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("annotator_a", type=Path)
    parser.add_argument("annotator_b", type=Path)
    parser.add_argument("--taxonomy", type=Path, default=TAXONOMY_PATH)
    parser.add_argument("--out-csv", type=Path, help="write the per-label table here")
    args = parser.parse_args(argv)

    taxonomy = load_taxonomy(args.taxonomy)
    table, summary = compare(read_annotations(args.annotator_a), read_annotations(args.annotator_b),
                             topic_ids(taxonomy), exclusive_ids(taxonomy))
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(table.round(3).to_string(index=False))
    print(json.dumps(_json_safe(summary), indent=2))
    if args.out_csv:
        table.to_csv(args.out_csv, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
