"""BNAD method A: random-block sampling by HTTP range, never downloading whole files.

Proposal approved by the owner on 2026-11-27 (download_plan.md, "Method A"). The nine BNAD site
files (Zenodo 11111869, CC BY 4.0, 16.65 GB) are cut into fixed 2 MB blocks. The blocks of all
files are put in one seeded random order, which samples every site in proportion to its size.
Blocks are read in batches (range requests, a few threads) until each COMMON topic has at least
QUOTA mapped articles. Block order, batches and the stopping rule do not depend on thread timing,
so a run is reproducible and can be resumed.

Per block: the cut first line is dropped (unless the block starts the file) and the last,
unterminated line is dropped. Every other line is one article. Its section is the first comma
part of `Category`, NFC-normalised, looked up in mapping/bnad.csv:

  mapped topic (exact / partial)      -> saved to sample_lines.jsonl
  section not in the mapping          -> saved too (section_status "unmapped"), so that new sections can
                                         be reviewed and mapped later without re-reading the blocks
  DROP section (national, opinion...) -> only counted

Saved under research/data/stage_c/bnad/ (git-ignored): sample_lines.jsonl (one JSON per article,
with file and byte offset), sections_seen.json (counts of every section seen, per site),
blocks_done.txt (resume state), run_log.json (bytes read, stop reason).

    python -I research/stage_c/bnad_method_a.py
"""
from __future__ import annotations

import collections
import csv
import json
import random
import sys
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parents[1]
OUT = REPO / "research" / "data" / "stage_c" / "bnad"
MANIFEST = HERE / "download_manifest.csv"
MAPPING = HERE / "mapping" / "bnad.csv"
BLOCK = 2_000_000
SEED = 20261127
QUOTA = 3_000
COMMON = ("sports", "arts_entertainment", "economy", "politics", "science_technology",
          "education_careers", "lifestyle_leisure")
BATCH = 64
WORKERS = 32
HEADERS = {"User-Agent": "research-sampler/1.0"}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def first_component(category) -> str:
    """Section label of an article: first comma part of Category, NFC; 'null' when missing."""
    if category is None or not str(category).strip():
        return "null"
    return nfc(str(category).split(",")[0].strip())


def load_mapping(path: Path = MAPPING) -> dict[str, dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return {nfc(r["source_label"]): r for r in csv.DictReader(fh)}


def parse_block(data: bytes, start: int, site: str, file_size: int) -> list[tuple[int, dict]]:
    """(byte offset of the line, record) for every complete line inside a block."""
    out, pos = [], 0
    pieces = data.split(b"\n")
    for i, piece in enumerate(pieces):
        offset = start + pos
        pos += len(piece) + 1
        if i == 0 and start != 0:
            continue                      # cut first line
        if i == len(pieces) - 1:
            if not (start + len(data) >= file_size and piece.strip()):
                continue                  # unterminated last line, unless it is the end of the file
        if not piece.strip():
            continue
        try:
            record = json.loads(piece)
        except ValueError:
            continue
        if isinstance(record, dict):
            out.append((offset, record))
    return out


def classify(record: dict, mapping: dict[str, dict]) -> tuple[str, str]:
    """(section label, status): status is 'mapped', 'drop' or 'unmapped'."""
    section = first_component(record.get("Category"))
    row = mapping.get(section)
    if row is None:
        return section, "unmapped"
    if row["taxonomy_id"] != "DROP" and row["rule"] in ("exact", "partial"):
        return section, "mapped"
    return section, "drop"


def fetch(url: str, start: int, length: int, tries: int = 30) -> bytes:
    """One block by range request. Zenodo cuts connections now and then; retry with a growing pause."""
    req = urllib.request.Request(url, headers={**HEADERS, "Range": f"bytes={start}-{start + length - 1}"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) == length:      # blocks are whole, so anything shorter is a truncated reply
                return data
            print(f"  retry {attempt}/{tries} {url[-30:]} @{start}: short reply {len(data)} of {length}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"  retry {attempt}/{tries} {url[-30:]} @{start}: {type(exc).__name__}", file=sys.stderr, flush=True)
        time.sleep(min(attempt, 10))
    raise SystemExit(f"giving up on {url} @{start}")


def block_order(files: dict[str, dict]) -> list[tuple[str, int]]:
    """All (file, block start) pairs in one seeded random order. Only whole blocks."""
    blocks = [(name, i * BLOCK) for name, f in sorted(files.items()) for i in range(int(f["bytes"]) // BLOCK)]
    random.Random(SEED).shuffle(blocks)
    return blocks


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        files = {r["file"]: r for r in csv.DictReader(fh) if r["source"] == "bnad" and r["action"] == "range-sample"}
    mapping = load_mapping()
    order = block_order(files)
    done_path, lines_path = OUT / "blocks_done.txt", OUT / "sample_lines.jsonl"
    done = set(done_path.read_text(encoding="utf-8").split("\n")) if done_path.exists() else set()
    sections: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    kept = collections.Counter()           # topic -> mapped articles saved
    seen_offsets: set[tuple[str, int]] = set()
    if lines_path.exists():                # resume: rebuild counters from what is saved
        with open(lines_path, encoding="utf-8") as fh:
            for ln in fh:
                rec = json.loads(ln)
                seen_offsets.add((rec["file"], rec["offset"]))
                if rec["section_status"] == "mapped":
                    kept[mapping[rec["section"]]["taxonomy_id"]] += 1
    sections_path = OUT / "sections_seen.json"
    if sections_path.exists():
        for site, c in json.loads(sections_path.read_text(encoding="utf-8")).items():
            sections[site].update(c)
    bytes_read = 0
    todo = [b for b in order if f"{b[0]}:{b[1]}" not in done]
    print(f"{len(order):,} blocks in the seeded order, {len(done):,} done, quota {QUOTA:,} per common topic")
    stop = "blocks exhausted"
    with open(lines_path, "a", encoding="utf-8") as sink, ThreadPoolExecutor(WORKERS) as pool:
        for i in range(0, len(todo), BATCH):
            if all(kept[t] >= QUOTA for t in COMMON):
                stop = "quota reached"
                break
            batch = todo[i:i + BATCH]
            datas = list(pool.map(lambda b: fetch(files[b[0]]["url"], b[1], BLOCK), batch))  # order kept
            for (name, start), data in zip(batch, datas):
                bytes_read += len(data)
                site = name[:-6]
                for offset, rec in parse_block(data, start, site, int(files[name]["bytes"])):
                    section, status = classify(rec, mapping)
                    sections[site][section] += 1
                    if status == "drop" or (name, offset) in seen_offsets:
                        continue
                    sink.write(json.dumps({"file": name, "offset": offset, "section": section, "section_status": status,
                                           "Category": rec.get("Category"), "Title": rec.get("Title"),
                                           "Time": rec.get("Time"), "Content": rec.get("Content")}, ensure_ascii=False) + "\n")
                    seen_offsets.add((name, offset))
                    if status == "mapped":
                        kept[mapping[section]["taxonomy_id"]] += 1
            sink.flush()
            with open(done_path, "a", encoding="utf-8") as fh:
                fh.write("".join(f"{n}:{s}\n" for n, s in batch))
            sections_path.write_text(json.dumps(sections, ensure_ascii=False), encoding="utf-8")
            n_done = len(done) + i + len(batch)
            print(f"{n_done:,}/{len(order):,} blocks, {bytes_read / 1e6:,.0f} MB read this run; "
                  f"min common topic {min(kept[t] for t in COMMON):,}; kept {dict(kept)}", flush=True)
    (OUT / "run_log.json").write_text(json.dumps({"seed": SEED, "block": BLOCK, "quota": QUOTA, "stop": stop,
                                                   "bytes_read_this_run": bytes_read, "kept": dict(kept)}, indent=1), encoding="utf-8")
    print("stop:", stop, dict(kept))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
