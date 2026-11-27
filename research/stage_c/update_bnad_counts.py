"""Turn the BNAD method A sample into per-section count estimates (rewrites the BNAD rows of source_counts.csv).

Method A (bnad_method_a.py) reads whole 2 MB blocks chosen in a seeded random order, so the articles
it sees are a random sample of the corpus by position. With `read` of `total` blocks read, a section
seen n times is estimated at n * total / read articles in the whole of BNAD. The saved evidence file
holds only counts (section names per site), never article text.

    python -I research/stage_c/update_bnad_counts.py
"""
from __future__ import annotations

import csv
import json
import unicodedata
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parents[1]
DATA = REPO / "research" / "data" / "stage_c" / "bnad"
COUNTS = HERE / "source_counts.csv"
EVIDENCE = HERE / "evidence" / "bnad_method_a_sections.json"
BLOCK = 2_000_000


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def blocks_total() -> int:
    with open(HERE / "download_manifest.csv", encoding="utf-8", newline="") as fh:
        return sum(int(r["bytes"]) // BLOCK for r in csv.DictReader(fh) if r["source"] == "bnad" and r["action"] == "range-sample")


def main() -> None:
    seen = json.loads((DATA / "sections_seen.json").read_text(encoding="utf-8"))
    done = [line for line in (DATA / "blocks_done.txt").read_text(encoding="utf-8").split("\n") if line]
    total = blocks_total()
    fraction = len(done) / total
    per_section: dict[str, int] = {}
    for counter in seen.values():
        for section, n in counter.items():
            per_section[nfc(section)] = per_section.get(nfc(section), 0) + n
    articles_seen = sum(per_section.values())
    EVIDENCE.write_text(json.dumps({
        "method": "bnad_method_a.py: seeded random 2 MB blocks, range requests", "seed": 20261127, "block_bytes": BLOCK,
        "blocks_read": len(done), "blocks_total": total, "fraction_of_corpus_bytes": round(fraction, 5),
        "bytes_read": len(done) * BLOCK, "articles_seen": articles_seen,
        "articles_per_site": {s: sum(c.values()) for s, c in sorted(seen.items())},
        "sections_per_site": {s: dict(sorted(c.items(), key=lambda kv: -kv[1])) for s, c in sorted(seen.items())},
    }, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    with open(COUNTS, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] != "bnad"]
    with open(HERE / "mapping" / "bnad.csv", encoding="utf-8", newline="") as fh:
        mapping = list(csv.DictReader(fh))
    for r in mapping:
        n = per_section.get(nfc(r["source_label"]), 0)
        rows.append({"source": "bnad", "source_label": r["source_label"], "count": str(round(n / fraction)), "kind": "estimate",
                     "sampled_n": str(n),
                     "basis": (f"{n:,} of {articles_seen:,} articles seen in {len(done):,} of {total:,} random 2 MB blocks "
                               f"({fraction:.1%} of the corpus bytes); count = seen / fraction; indicative only") if n
                              else "not seen in the method A sample; 0 used"})
    with open(COUNTS, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "source_label", "count", "kind", "sampled_n", "basis"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(done):,}/{total:,} blocks ({fraction:.1%}); {articles_seen:,} articles seen; wrote {len(mapping)} BNAD rows")


if __name__ == "__main__":
    main()
