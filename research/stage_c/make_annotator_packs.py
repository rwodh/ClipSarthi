"""One folder per annotator for the pilot (plan v3, section 2 "Ground-truth annotation protocol").

    uv run python -m research.stage_c.make_annotator_packs research/data/stage_c/pilot/pilot_items.csv ^
        --annotators ann1 ann2 --out research/data/stage_c/pilot/packs

For every annotator id it writes  <out>/<annotator>/  with
    items/<item_id>.txt       the title and the HUMAN reference transcript, nothing else
    annotation.csv            the annotation template with the item metadata and the annotator id filled in,
                              labels blank, the items in a shuffled order that differs per annotator
    annotation_guide_v1.md    the guideline  (and taxonomy_v1.yaml, the label ids)
    README.txt                what to do and what never to look at
and a coordinator-only <out>/_coordinator/pack_manifest.json (sha256 of every file, the item list).

Never in a pack: ASR text, model predictions, another annotator's labels, or an item whose reference
source is not a human source. The input CSV is checked again here (a row with an `asr` reference source,
a `text_asr`/`hypothesis` column is refused, so a wrong file fails loudly instead of leaking into a pack).
Tier B items (no reference) are not pilot items and are refused.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from pathlib import Path

import pandas as pd
import yaml

from research.stage_c import c3lib
from research.stage_c.select_pilot import reference_ok

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "annotation_template.csv"
GUIDE = HERE / "annotation_guide_v1.md"
TAXONOMY = HERE / "taxonomy_v1.yaml"
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
FORBIDDEN_COLUMNS = ("text_asr", "asr_text", "hypothesis", "asr_transcript", "prediction", "predicted_topic")
CARRIED = ("item_id", "title", "language", "script", "duration_sec", "tier", "reference_source", "channel_id_hash",
           "speaker_id_hash")

README = """Pilot annotation pack for annotator {annotator}

1. Open items/<item_id>.txt: it holds the video title and the human reference transcript.
2. Fill one row per item in annotation.csv (do not change the other columns). The rules and the label
   ids are in annotation_guide_v1.md and taxonomy_v1.yaml. Write the minutes you spent in label_minutes.
3. Work alone. Do not look at any other annotator's file.
4. Look ONLY at the reference transcript and the title. For the format field only, if they are not
   enough, you may open the original audio or video and then write format_evidence = audiovisual.
5. Never use an automatic (ASR) transcript or a model's output. If you have seen one for an item,
   do not label it: tell the coordinator.
6. When done, send back annotation.csv unchanged in its columns (keep it as UTF-8).
"""


def guideline_version() -> str:
    m = re.search(r"Guideline version: `([^`]+)`", GUIDE.read_text(encoding="utf-8"))
    return m.group(1) if m else ""


def check_items(df: pd.DataFrame) -> None:
    bad_cols = [c for c in df.columns if c.lower() in FORBIDDEN_COLUMNS]
    if bad_cols:
        raise ValueError(f"the items file has ASR/prediction columns {bad_cols}: refusing to build packs")
    for need in ("item_id", "title", "reference_text", "reference_source", "tier", "language"):
        if need not in df.columns:
            raise ValueError(f"the items file lacks the column {need!r}")
    errors = []
    seen = set()
    for row in df.to_dict("records"):
        i = row["item_id"]
        if not SAFE_NAME.match(i):
            errors.append(f"{i!r}: item_id must be letters, digits, '_', '-' or '.' (it becomes a file name)")
        if i in seen:
            errors.append(f"{i!r}: duplicate item_id")
        seen.add(i)
        if row["tier"].strip().upper() != "A":
            errors.append(f"{i}: not Tier A")
        if not reference_ok(row["reference_source"]):
            errors.append(f"{i}: reference source {row['reference_source']!r} is not a human source")
        if not row["reference_text"].strip():
            errors.append(f"{i}: empty reference text")
    if errors:
        raise ValueError("cannot build packs:\n  " + "\n  ".join(errors))


def build_pack(df: pd.DataFrame, annotator: str, out: Path, tax_version: str, guide_version: str) -> list[str]:
    folder = out / annotator
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; remove it or pick another --out (packs are never overwritten)")
    (folder / "items").mkdir(parents=True)
    for row in df.to_dict("records"):
        text = f"TITLE\n{row['title']}\n\nREFERENCE TRANSCRIPT (human-made)\n{row['reference_text'].strip()}\n"
        (folder / "items" / f"{row['item_id']}.txt").write_text(text, encoding="utf-8", newline="\n")
    order = list(df["item_id"])
    random.Random(f"{c3lib.load_config()['seed']}:{annotator}").shuffle(order)
    by_id = df.set_index("item_id")
    with open(TEMPLATE, encoding="utf-8", newline="") as fh:
        columns = next(csv.reader(fh))
    with open(folder / "annotation.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for item in order:
            r = by_id.loc[item]
            row = {c: "" for c in columns}
            for c in CARRIED:
                if c in by_id.columns:
                    row[c] = r[c]
            row["item_id"] = item
            row.update(annotator_id=annotator, guideline_version=guide_version, taxonomy_version=tax_version)
            w.writerow(row)
    shutil.copy2(GUIDE, folder / GUIDE.name)
    shutil.copy2(TAXONOMY, folder / TAXONOMY.name)
    (folder / "README.txt").write_text(README.format(annotator=annotator), encoding="utf-8", newline="\n")
    return order


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", type=Path, help="pilot_items.csv from select_pilot.py")
    ap.add_argument("--annotators", nargs="+", required=True, help="annotator ids, e.g. ann1 ann2 (hashed or coded, no names)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if len(set(args.annotators)) != len(args.annotators) or any(not SAFE_NAME.match(a) for a in args.annotators):
        ap.error("annotator ids must be distinct and made of letters, digits, '_', '-'")
    df = pd.read_csv(args.items, dtype=str, keep_default_na=False, encoding="utf-8")
    check_items(df)
    tax_version = str(yaml.safe_load(TAXONOMY.read_text(encoding="utf-8"))["version"])
    gv = guideline_version()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"items_file": str(args.items), "items_sha256": c3lib.sha256_file(args.items), "n_items": len(df),
                "guideline_version": gv, "taxonomy_version": tax_version, "annotators": {}}
    for a in args.annotators:
        order = build_pack(df, a, args.out, tax_version, gv)
        files = {str(p.relative_to(args.out / a)).replace("\\", "/"): c3lib.sha256_file(p)
                 for p in sorted((args.out / a).rglob("*")) if p.is_file()}
        manifest["annotators"][a] = {"order": order, "files": files}
        print(f"pack for {a}: {len(order)} items -> {args.out / a}")
    c3lib.write_json(args.out / "_coordinator" / "pack_manifest.json", manifest)
    print(f"coordinator manifest: {args.out / '_coordinator' / 'pack_manifest.json'} (do not send this folder to annotators)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
