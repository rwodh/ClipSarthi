"""Public train/val/test split of the pool (80/10/10 per language), plus training and eval caps.

Rules (c3_config.yaml, `splits` and `caps`):
  * Per source, the split is GROUPED by `group` (site / newspaper) when the source has at least
    `grouped_min_groups` groups and every label of the source appears in at least
    `grouped_min_groups_per_label` groups. Grouped assignment: groups sorted by size (ties by a
    seeded hash), each given to the split furthest below its target share of items.
  * Otherwise each item goes by a seeded hash of source + item_id (< 0.8 train, < 0.9 val, else test).
  * Bootstrap cluster: the group for grouped sources, the item itself for hash-split sources (their
    groups are spread over all splits, so the item is the independent unit).
  * Train cap: per language, labels in ascending order of train positives; for each label, items
    carrying it are taken in seeded-hash order until `train_per_label` items with that label are
    selected (items already selected for another label count). Eval cap: the same on val and test
    with `eval_per_label`.

Outputs
  <work>/splits/public_v0.csv              one row per pool item (git-ignored: ~20 MB)
  research/stage_c/splits/public_v0_manifest.json   counts, verdicts, sha256 of the CSV (in Git)

Run: python -m research.stage_c.make_splits
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from research.stage_c import c3lib

SPLITS = ("train", "val", "test")


def hash_split(seed: int, source: str, item_id: str, ratios: dict) -> str:
    u = c3lib.unit_hash(seed, "split", source, item_id)
    if u < ratios["train"]:
        return "train"
    if u < ratios["train"] + ratios["val"]:
        return "val"
    return "test"


def grouped_assignment(group_sizes: dict[str, int], ratios: dict, seed: int) -> dict[str, str]:
    """Greedy size-balanced assignment of whole groups to splits (deterministic)."""
    total = sum(group_sizes.values())
    target = {s: ratios[s] * total for s in SPLITS}
    filled = dict.fromkeys(SPLITS, 0)
    order = sorted(group_sizes, key=lambda g: (-group_sizes[g], c3lib.unit_hash(seed, "group", g)))
    out = {}
    for g in order:
        s = max(SPLITS, key=lambda s: ((target[s] - filled[s]) / target[s], -SPLITS.index(s)))
        out[g] = s
        filled[s] += group_sizes[g]
    return out


def group_verdict(df_src: pd.DataFrame, cfg: dict) -> tuple[bool, str]:
    n_groups = df_src["group"].nunique()
    if n_groups < cfg["splits"]["grouped_min_groups"]:
        return False, f"{n_groups} group(s) < {cfg['splits']['grouped_min_groups']}"
    per_label = Counter()
    for lab, grp in df_src[["label_list", "group"]].explode("label_list").drop_duplicates().itertuples(index=False):
        per_label[lab] += 1
    low = {k: v for k, v in per_label.items() if v < cfg["splits"]["grouped_min_groups_per_label"]}
    if low:
        return False, f"labels in too few groups: {low}"
    return True, f"{n_groups} groups; every label in >= {cfg['splits']['grouped_min_groups_per_label']} groups"


def capped_selection(df: pd.DataFrame, cap: int | None, seed: int, tag: str) -> np.ndarray:
    """Boolean mask over df rows (one language, one split) selected under the per-label cap."""
    if cap is None:
        return np.ones(len(df), dtype=bool)
    h = np.array([c3lib.unit_hash(seed, tag, i) for i in df["item_id"]])
    order = np.argsort(h, kind="stable")
    by_label: dict[str, list[int]] = defaultdict(list)
    for pos in order:
        for lab in df["label_list"].iat[pos]:
            by_label[lab].append(pos)
    selected = np.zeros(len(df), dtype=bool)
    count = Counter()
    for lab in sorted(by_label, key=lambda k: (len(by_label[k]), k)):
        for pos in by_label[lab]:
            if count[lab] >= cap:
                break
            if not selected[pos]:
                selected[pos] = True
                for l2 in df["label_list"].iat[pos]:
                    count[l2] += 1
    return selected


PILOT_ITEMS = c3lib.REPO / "research" / "data" / "stage_c" / "pilot" / "pilot_items.csv"


def check_no_pilot_in_test(df: pd.DataFrame, pilot_ids) -> None:
    """PREREG section 10: pilot videos never enter the test split. Raises ValueError listing the offenders."""
    pilot = {str(i) for i in pilot_ids}
    bad = sorted(set(df.loc[df["split"] == "test", "item_id"].astype(str)) & pilot)
    if bad:
        raise ValueError(f"{len(bad)} pilot item(s) in the test split (PREREG section 10): {bad[:10]}")


def read_pilot_ids(path=PILOT_ITEMS) -> set[str]:
    if not path.is_file():
        return set()
    return set(pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")["item_id"])


def build(cfg: dict) -> tuple[pd.DataFrame, dict]:
    seed, ratios = cfg["seed"], cfg["splits"]["ratios"]
    pool = pq.read_table(c3lib.pool_path(cfg), columns=["item_id", "source", "lang", "group", "labels_1",
                                                        "mapping_rule"]).to_pandas()
    pool["label_list"] = pool["labels_1"].map(list)
    pool["rules"] = pool["mapping_rule"].map(list)
    if not cfg["caps"].get("include_partial", True):
        keep = [[l for l, r in zip(ls, rs) if r == "exact"] for ls, rs in zip(pool["label_list"], pool["rules"])]
        pool["label_list"] = keep
        pool = pool[pool["label_list"].map(len) > 0]
    pool = pool.drop(columns=["labels_1", "mapping_rule", "rules"]).sort_values("item_id", kind="stable")

    verdicts, parts = {}, []
    for source, d in pool.groupby("source", sort=True):
        d = d.copy()
        grouped, why = group_verdict(d, cfg)
        verdicts[source] = {"mode": "grouped" if grouped else "hash", "reason": why,
                            "groups": int(d["group"].nunique())}
        if grouped:
            assign = grouped_assignment(d["group"].value_counts().to_dict(), ratios, seed)
            d["split"] = d["group"].map(assign)
            d["cluster"] = source + ":" + d["group"]
        else:
            d["split"] = [hash_split(seed, source, i, ratios) for i in d["item_id"]]
            d["cluster"] = d["item_id"]
        d["split_mode"] = verdicts[source]["mode"]
        parts.append(d)
    df = pd.concat(parts).sort_values(["lang", "item_id"], kind="stable").reset_index(drop=True)

    df["in_train_cap"] = 0
    df["in_eval_cap"] = 0
    for lang in c3lib.LANGS:
        m = (df["lang"] == lang) & (df["split"] == "train")
        df.loc[m, "in_train_cap"] = capped_selection(df[m], cfg["caps"]["train_per_label"], seed, "cap-train").astype(int)
        for s in ("val", "test"):
            m = (df["lang"] == lang) & (df["split"] == s)
            df.loc[m, "in_eval_cap"] = capped_selection(df[m], cfg["caps"]["eval_per_label"], seed, f"cap-{s}").astype(int)
    df["labels"] = df["label_list"].map(lambda ls: "|".join(sorted(ls)))
    return df, verdicts


def summarise(df: pd.DataFrame, verdicts: dict, cfg: dict) -> dict:
    out = {"name": cfg["splits"]["name"], "seed": cfg["seed"], "ratios": cfg["splits"]["ratios"],
           "caps": cfg["caps"], "pool_sha256_expected": None, "source_split_mode": verdicts,
           "items": {}, "positives": {}, "capped_positives": {}, "groups_per_split": {}}
    for lang in c3lib.LANGS:
        d = df[df["lang"] == lang]
        out["items"][lang] = {s: int((d["split"] == s).sum()) for s in SPLITS}
        out["items"][lang]["train_capped"] = int(d["in_train_cap"].sum())
        out["items"][lang]["val_capped"] = int(((d["split"] == "val") & (d["in_eval_cap"] == 1)).sum())
        out["items"][lang]["test_capped"] = int(((d["split"] == "test") & (d["in_eval_cap"] == 1)).sum())
        pos, cpos = {}, {}
        for t in c3lib.TOPICS:
            has = d["label_list"].map(lambda ls, t=t: t in ls)
            pos[t] = {s: int((has & (d["split"] == s)).sum()) for s in SPLITS}
            cpos[t] = {"train": int((has & (d["in_train_cap"] == 1)).sum()),
                       "val": int((has & (d["split"] == "val") & (d["in_eval_cap"] == 1)).sum()),
                       "test": int((has & (d["split"] == "test") & (d["in_eval_cap"] == 1)).sum())}
        out["positives"][lang], out["capped_positives"][lang] = pos, cpos
    for source, d in df.groupby("source"):
        if verdicts[source]["mode"] == "grouped":
            out["groups_per_split"][source] = {s: int(d.loc[d["split"] == s, "group"].nunique()) for s in SPLITS}
    # leakage check for grouped sources: no group in two splits
    leaks = {src: int((d.groupby("group")["split"].nunique() > 1).sum())
             for src, d in df.groupby("source") if verdicts[src]["mode"] == "grouped"}
    out["grouped_sources_groups_in_two_splits"] = leaks
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = c3lib.load_config(args.config)
    df, verdicts = build(cfg)
    check_no_pilot_in_test(df, read_pilot_ids())
    path = c3lib.splits_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[c3lib.SPLIT_COLUMNS].to_csv(path, index=False, lineterminator="\n")
    man = summarise(df, verdicts, cfg)
    man["pool_file"] = cfg["paths"]["pool"]
    man["pool_sha256"] = c3lib.sha256_file(c3lib.pool_path(cfg))
    man.pop("pool_sha256_expected")
    man["splits_file"] = str(path.relative_to(c3lib.REPO)).replace("\\", "/")
    man["splits_sha256"] = c3lib.sha256_file(path)
    man["rows"] = len(df)
    c3lib.write_json(c3lib.HERE / "splits" / f"{cfg['splits']['name']}_manifest.json", man)
    write_markdown(man, c3lib.HERE / "splits" / f"{cfg['splits']['name']}.md")
    print(f"[splits] {len(df):,} rows -> {path}")
    for lang in c3lib.LANGS:
        print(lang, man["items"][lang])


def write_markdown(man: dict, path) -> None:
    L = [f"# Public split `{man['name']}`", "",
         "Generated by `make_splits.py`; do not edit. Split CSV (git-ignored): "
         f"`{man['splits_file']}`, sha256 `{man['splits_sha256'][:16]}...`. Seed {man['seed']}.", "",
         "## How each source was split", "", "| Source | Mode | Groups | Reason |", "|---|---|---:|---|"]
    for s, v in man["source_split_mode"].items():
        L.append(f"| {s} | {v['mode']} | {v['groups']} | {v['reason']} |")
    L += ["", "## Items per split", "", "| Lang | train | val | test | train (capped) | val (eval cap) | test (eval cap) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for lang, d in man["items"].items():
        L.append(f"| {lang} | {d['train']:,} | {d['val']:,} | {d['test']:,} | {d['train_capped']:,} | "
                 f"{d['val_capped']:,} | {d['test_capped']:,} |")
    for lang in man["positives"]:
        L += ["", f"## Positives per topic, {lang} (full split -> capped subset used)", "",
              "| Topic | train | val | test | train capped | val capped | test capped |", "|---|---:|---:|---:|---:|---:|---:|"]
        for t, p in man["positives"][lang].items():
            c = man["capped_positives"][lang][t]
            L.append(f"| `{t}` | {p['train']:,} | {p['val']:,} | {p['test']:,} | {c['train']:,} | {c['val']:,} | {c['test']:,} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
