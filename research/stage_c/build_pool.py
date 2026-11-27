"""Build the Stage C training pool (C1-b part 2).

    python -I research/stage_c/build_pool.py            # build from research/data/stage_c/
    python -I research/stage_c/build_pool.py --limit 20000   # quick dry run, first N rows per source

Three passes, all streaming (nothing large is held in memory except 128 numbers per document):

  1. read each source, NFC-normalise text, apply mapping/<source>.csv, drop rows with no mapped
     label or no text, write the surviving texts to a stage parquet, and register each text in
     the deduper (exact key + MinHash signature);
  2. cluster exact and near duplicates (within and across sources), keep one item per cluster,
     and merge the positives of the removed twins into it (strongest rule wins);
  3. write the pool parquet row by row from the stage file, with label_vector in {1, -1}.

Outputs
  research/data/stage_c/pool/pool_v0.parquet       the pool (git-ignored, never committed)
  research/stage_c/pool_summary.json               every number (committed)
  research/stage_c/pool_counts.csv                 rows per source / label / outcome (committed)
  research/stage_c/pool_stats.md                   rendered from the summary (committed)
  research/stage_c/pool_manifest.json              file list + sha256 + row counts (committed)

Pool columns: item_id, source, lang, text, labels_1 (topic ids), label_vector (16 topics, 1 or -1;
-1 = unknown; never 0), source_label (the source's own labels), mapping_rule (aligned with
labels_1), licence, plus group (newspaper or site, for grouped splits) and n_merged (duplicates
merged into the item).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from research.stage_c import pool_lib as pl

HERE = Path(__file__).parent
REPO = HERE.parents[1]
DATA = REPO / "research" / "data" / "stage_c"
POOL_PATH = DATA / "pool" / "pool_v0.parquet"
SOURCE_ORDER = ["mnds_level1", "news_category", "potrika", "bnad"]
SOURCE_PRIORITY = {s: pl.SOURCE_INFO[s][2] for s in SOURCE_ORDER}
BATCH = 10_000

POOL_SCHEMA = pa.schema([
    ("item_id", pa.string()), ("source", pa.string()), ("lang", pa.string()), ("text", pa.string()),
    ("labels_1", pa.list_(pa.string())), ("label_vector", pa.list_(pa.int8())),
    ("source_label", pa.list_(pa.string())), ("mapping_rule", pa.list_(pa.string())),
    ("licence", pa.string()), ("group", pa.string()), ("n_merged", pa.int32()),
])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_pool(inputs: dict, out_path: Path, stage_path: Path, mapping_dir: Path = pl.MAPPING_DIR,
               threshold: float = pl.THRESHOLD, log=print) -> dict:
    """inputs: {source: iterator of loader dicts}. Returns the summary dict."""
    topic_ids = pl.topics()
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mappings = {s: pl.load_mapping(s, mapping_dir) for s in inputs}
    dedup = pl.Deduper()
    meta: list[tuple] = []                      # per stage item: (source, item_id, lang, group, positives, source_labels)
    read: Counter = Counter()
    dropped: Counter = Counter()                # (source, reason)
    label_read: Counter = Counter()             # (source, label)
    label_dropped: Counter = Counter()          # (source, label, reason)
    t0 = time.time()
    stage_writer = pq.ParquetWriter(stage_path, pa.schema([("text", pa.string())]), compression="zstd")
    buffer: list[str] = []
    for source in SOURCE_ORDER:
        if source not in inputs:
            continue
        for item in inputs[source]:
            read[source] += 1
            for label in item["source_labels"]:
                label_read[(source, label)] += 1
            positives, skipped = pl.apply_mapping(item["source_labels"], mappings[source])
            if not positives:
                reason = skipped[0][1] if skipped else "unmapped_label"
                dropped[(source, reason)] += 1
                for label, why in skipped:
                    label_dropped[(source, label, why)] += 1
                continue
            if not item["text"]:
                dropped[(source, "empty_text")] += 1
                for label in item["source_labels"]:
                    label_dropped[(source, label, "empty_text")] += 1
                continue
            dedup.add(item["text"])
            meta.append((source, item["item_id"], item["lang"], item.get("group", ""), positives, tuple(item["source_labels"])))
            buffer.append(item["text"])
            if len(buffer) >= BATCH:
                stage_writer.write_table(pa.table({"text": buffer}))
                buffer = []
        log(f"pass 1: {source}: read {read[source]:,}, kept so far {len(meta):,} ({time.time() - t0:,.0f}s)")
    if buffer:
        stage_writer.write_table(pa.table({"text": buffer}))
    stage_writer.close()

    # ---- pass 2: duplicates
    log(f"pass 2: clustering {len(meta):,} items")
    roots, exact_pairs, near_pairs = dedup.clusters(threshold)
    priority = [(SOURCE_PRIORITY[m[0]], m[1]) for m in meta]
    keeper_of_root = pl.pick_keepers(roots, priority)
    keeper = [keeper_of_root[r] for r in roots]
    removed = [keeper[i] != i for i in range(len(meta))]
    merged_pos: dict[int, dict[str, str]] = {}
    n_merged: Counter = Counter()
    removed_kind: Counter = Counter()           # exact / near
    within: Counter = Counter()                 # source
    cross: Counter = Counter()                  # (removed source, keeper source)
    added_positives = conflicts = 0
    removed_by_source: Counter = Counter()
    for i, gone in enumerate(removed):
        if not gone:
            continue
        k = keeper[i]
        removed_kind["exact" if dedup.keys[i] == dedup.keys[k] else "near"] += 1
        removed_by_source[(meta[i][0], "exact" if dedup.keys[i] == dedup.keys[k] else "near")] += 1
        if meta[i][0] == meta[k][0]:
            within[meta[i][0]] += 1
        else:
            cross[(meta[i][0], meta[k][0])] += 1
        before = merged_pos.get(k, meta[k][4])
        after = pl.merge_positives(before, meta[i][4])
        if set(after) != set(before):
            added_positives += len(set(after) - set(before))
        if set(meta[i][4]) != set(meta[k][4]):
            conflicts += 1
        merged_pos[k] = after
        n_merged[k] += 1

    # ---- pass 3: write the pool
    log("pass 3: writing the pool")
    pool_rows = Counter()                       # source
    topic_items: dict[str, Counter] = {"en": Counter(), "bn": Counter()}
    topic_exact: dict[str, Counter] = {"en": Counter(), "bn": Counter()}
    topic_source: dict[tuple, Counter] = defaultdict(Counter)   # (lang, topic) -> source -> n
    label_in_pool: Counter = Counter()          # (source, label)
    n_labels: Counter = Counter()
    writer = pq.ParquetWriter(out_path, POOL_SCHEMA, compression="zstd")
    cols = {name: [] for name in POOL_SCHEMA.names}
    idx = 0
    stage = pq.ParquetFile(stage_path)
    for batch in stage.iter_batches(batch_size=BATCH, columns=["text"]):
        for text in batch.column("text").to_pylist():
            i, idx = idx, idx + 1
            if removed[i]:
                continue
            source, item_id, lang, group, positives, labels = meta[i]
            positives = merged_pos.get(i, positives)
            ordered = [t for t in topic_ids if t in positives]
            vector = pl.label_vector(ordered, topic_ids)
            row = {"item_id": item_id, "source": source, "lang": lang, "text": text, "labels_1": ordered,
                   "label_vector": vector, "source_label": list(labels), "mapping_rule": [positives[t] for t in ordered],
                   "licence": pl.SOURCE_INFO[source][1], "group": group, "n_merged": n_merged.get(i, 0)}
            for name in cols:
                cols[name].append(row[name])
            pool_rows[source] += 1
            n_labels[len(ordered)] += 1
            for t in ordered:
                topic_items[lang][t] += 1
                topic_source[(lang, t)][source] += 1
                if positives[t] == "exact":
                    topic_exact[lang][t] += 1
            for label in labels:
                label_in_pool[(source, label)] += 1
            if len(cols["item_id"]) >= BATCH:
                writer.write_table(pa.table(cols, schema=POOL_SCHEMA))
                cols = {name: [] for name in POOL_SCHEMA.names}
    stage.close()                                  # Windows cannot delete an open file
    if cols["item_id"]:
        writer.write_table(pa.table(cols, schema=POOL_SCHEMA))
    writer.close()

    labels_table = []
    for source in SOURCE_ORDER:
        if source not in inputs:
            continue
        for (s, label), n in sorted(label_read.items()):
            if s != source:
                continue
            row = mappings[source].get(pl.nfc(label).strip())
            labels_table.append({
                "source": source, "lang": pl.SOURCE_INFO[source][0], "source_label": label,
                "taxonomy_id": row["taxonomy_id"] if row else "(not in mapping)", "rule": row["rule"] if row else "",
                "items_read": n,
                "dropped_no_label": sum(c for (s2, l2, why), c in label_dropped.items() if s2 == source and l2 == label and why != "empty_text"),
                "dropped_empty_text": label_dropped[(source, label, "empty_text")],
                "in_pool": label_in_pool[(source, label)]})
    reasons = defaultdict(dict)
    for (source, reason), n in sorted(dropped.items()):
        reasons[source][reason] = n
    summary = {
        "params": {"normalisation": "NFC, control characters removed, whitespace collapsed", "shingle_tokens": pl.SHINGLE,
                   "max_tokens_shingled": pl.MAX_TOKENS, "min_tokens_for_near": pl.MIN_TOKENS_NEAR,
                   "permutations": pl.NUM_PERM, "lsh_bands": pl.BANDS, "lsh_rows": pl.ROWS, "jaccard_threshold": threshold,
                   "keeper_priority": SOURCE_ORDER},
        "sources": {s: {"lang": pl.SOURCE_INFO[s][0], "rows_read": read[s], "dropped": reasons.get(s, {}),
                        "stage_kept": sum(1 for m in meta if m[0] == s),
                        "removed_exact": removed_by_source[(s, "exact")], "removed_near": removed_by_source[(s, "near")],
                        "in_pool": pool_rows[s]} for s in SOURCE_ORDER if s in inputs},
        "topics": {lang: {t: {"items": topic_items[lang][t], "exact_only": topic_exact[lang][t],
                              "by_source": dict(topic_source[(lang, t)])} for t in topic_ids} for lang in ("en", "bn")},
        "dedup": {"items_checked": len(meta), "clusters_with_duplicates": len({keeper[i] for i, g in enumerate(removed) if g}),
                  "removed_total": sum(removed), "removed_exact": removed_kind["exact"], "removed_near": removed_kind["near"],
                  "exact_pairs": len(exact_pairs), "near_pairs_verified": len(near_pairs),
                  "within_source": dict(within), "cross_source": {f"{a} -> kept in {b}": n for (a, b), n in sorted(cross.items())},
                  "twins_with_different_positives": conflicts, "positives_added_by_merging": added_positives},
        "labels_per_item": {str(k): v for k, v in sorted(n_labels.items())},
        "labels": labels_table,
        "pool": {"rows": sum(pool_rows.values()), "path": str(out_path.relative_to(REPO)) if out_path.is_relative_to(REPO) else str(out_path),
                 "bytes": out_path.stat().st_size},
    }
    stage_path.unlink()
    return summary


def render_stats(summary: dict) -> str:
    topic_ids = list(summary["topics"]["en"])
    s = summary
    d = s["dedup"]
    L = ["# Pool statistics", "",
         "Generated by `build_pool.py` from `pool_summary.json`. Do not edit by hand. The pool file itself "
         "(`research/data/stage_c/pool/pool_v0.parquet`) is git-ignored; its checksum is in `pool_manifest.json`.", "",
         f"**{s['pool']['rows']:,} items** in the pool. Positives per item: "
         + ", ".join(f"{n:,} with {k}" for k, n in s["labels_per_item"].items()) + ".", "",
         "## Rows by source", "",
         "| Source | Lang | Rows read | Dropped: no mapped label | Dropped: empty text | Duplicates removed (exact) | Duplicates removed (near) | **In pool** |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for src, v in s["sources"].items():
        no_label = sum(n for r, n in v["dropped"].items() if r != "empty_text")
        L.append(f"| {src} | {v['lang']} | {v['rows_read']:,} | {no_label:,} | {v['dropped'].get('empty_text', 0):,} | "
                 f"{v['removed_exact']:,} | {v['removed_near']:,} | **{v['in_pool']:,}** |")
    L += ["", "MN-DS rows are counted per article (`data_id`) after merging the repeated rows.", "",
          "### Dropped rows by reason", "", "| Source | Reason | Rows |", "|---|---|---:|"]
    names = {"drop": "mapped to DROP (topic-less section)", "drop_keyword_review": "DROP, keyword rule not approved",
             "keyword_review_pending": "keyword-review pending", "unmapped_label": "label not in the mapping",
             "empty_text": "empty text"}
    for src, v in s["sources"].items():
        for reason, n in sorted(v["dropped"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {src} | {names.get(reason, reason)} | {n:,} |")
    L += ["", "Per source label: `pool_counts.csv`.", "", "## Positives per topic and language (final pool)", "",
          "Items carrying the topic. **Exact only** leaves out `partial` mappings. An item can carry several topics.", "",
          "| Topic | EN items | EN exact only | News Category | MN-DS | BN items | BN exact only | Potrika | BNAD |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in topic_ids:
        en, bn = s["topics"]["en"][t], s["topics"]["bn"][t]
        g = lambda d_, k: f"{d_['by_source'].get(k, 0):,}"
        L.append(f"| `{t}` | {en['items']:,} | {en['exact_only']:,} | {g(en, 'news_category')} | {g(en, 'mnds_level1')} | "
                 f"{bn['items']:,} | {bn['exact_only']:,} | {g(bn, 'potrika')} | {g(bn, 'bnad')} |")
    p = s["params"]
    L += ["", "## Duplicates", "",
          f"**Method.** Texts (title + body, NFC-normalised) are split on whitespace; each token is stripped of punctuation "
          f"and casefolded. *Exact*: identical token sequences (blake2b-128). *Near*: {p['shingle_tokens']}-token shingles over the first "
          f"{p['max_tokens_shingled']:,} tokens, {p['permutations']}-value MinHash signatures, LSH with {p['lsh_bands']} bands x "
          f"{p['lsh_rows']} rows (about 95% recall at Jaccard 0.8), accepted when the estimated Jaccard is "
          f">= **{p['jaccard_threshold']}**. Texts under {p['min_tokens_for_near']} tokens are checked for exact twins only. Clusters are "
          f"closed transitively. One item per cluster is kept, chosen by source priority "
          f"({' > '.join(p['keeper_priority'])}) and then item id. The positives of the removed twins are merged into the kept item "
          f"(strongest rule wins).", "",
          f"- Items checked: **{d['items_checked']:,}** (after mapping and empty-text filtering).",
          f"- Clusters with duplicates: **{d['clusters_with_duplicates']:,}**; items removed: **{d['removed_total']:,}** "
          f"({d['removed_exact']:,} exact, {d['removed_near']:,} near).",
          f"- Twins whose positives differed from the kept item's: {d['twins_with_different_positives']:,}; "
          f"positives added to kept items by merging: {d['positives_added_by_merging']:,}.", "",
          "| Removed within one source | Items |", "|---|---:|"]
    L += [f"| {k} | {v:,} |" for k, v in sorted(d["within_source"].items())] or ["| (none) | 0 |"]
    L += ["", "| Removed across sources | Items |", "|---|---:|"]
    L += [f"| {k} | {v:,} |" for k, v in sorted(d["cross_source"].items())] or ["| (none) | 0 |"]
    L.append("")
    return "\n".join(L)


def write_outputs(summary: dict, out_path: Path, input_report: Path | None) -> None:
    (HERE / "pool_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    (HERE / "pool_stats.md").write_text(render_stats(summary), encoding="utf-8", newline="\n")
    with open(HERE / "pool_counts.csv", "w", encoding="utf-8", newline="") as fh:
        cols = ["source", "lang", "source_label", "taxonomy_id", "rule", "items_read", "dropped_no_label", "dropped_empty_text", "in_pool"]
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows({c: r[c] for c in cols} for r in summary["labels"])
    manifest = {
        "pool": {"file": "pool_v0.parquet", "rows": summary["pool"]["rows"], "bytes": summary["pool"]["bytes"],
                 "sha256": sha256_file(out_path), "columns": POOL_SCHEMA.names, "git_ignored": True},
        "rows_per_source": {s: v["in_pool"] for s, v in summary["sources"].items()},
        "rows_per_lang": {lang: sum(v["in_pool"] for v in summary["sources"].values() if v["lang"] == lang) for lang in ("en", "bn")},
        "params": summary["params"],
        "inputs": {"download_verification_sha256": sha256_file(input_report) if input_report and input_report.exists() else None,
                   "mapping_sha256": {p.stem: sha256_file(p) for p in sorted(pl.MAPPING_DIR.glob("*.csv"))},
                   "taxonomy_sha256": sha256_file(pl.TAXONOMY_PATH)},
    }
    (HERE / "pool_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=0, help="dry run: only the first N rows of each source")
    parser.add_argument("--out", type=Path, default=POOL_PATH)
    args = parser.parse_args(argv)
    cut = (lambda it: itertools.islice(it, args.limit)) if args.limit else (lambda it: it)
    bad = [r for r in csv.DictReader(open(HERE / "download_verification.csv", encoding="utf-8", newline="")) if r["ok"] != "True"]
    if bad:
        raise SystemExit(f"{len(bad)} source files failed verification; run fetch_sources.py first")
    inputs = {
        "mnds_level1": cut(pl.iter_mnds(DATA / "mnds" / "MN-DS-news-classification.csv")),
        "news_category": cut(pl.iter_news_category(DATA / "news_category" / "data.json")),
        "potrika": cut(pl.iter_potrika(DATA / "potrika" / "raw")),
        "bnad": cut(itertools.chain(pl.iter_bnad(DATA / "bnad" / "sample_lines.jsonl"),     # method A
                                    *(pl.iter_bnad(p) for p in sorted((DATA / "bnad" / "method_b").glob("*.matches.jsonl"))))),  # method B
    }
    out = args.out if not args.limit else args.out.with_name("pool_dryrun.parquet")
    summary = build_pool(inputs, out, out.with_name("stage1.parquet"))
    if args.limit:
        print(render_stats(summary))
        return 0
    write_outputs(summary, out, HERE / "download_verification.csv")
    print(render_stats(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
