"""Estimate BNAD section shares from random byte-range blocks, without downloading the files.

BNAD (Zenodo 11111869, CC BY 4.0) is 16.7 GB of JSON lines, one article per line with the keys
Title, Category, Time, Content, Tags. `Category` is the news site's own section name.

For each of the nine site files this reads K blocks of BLOCK bytes at seeded random offsets
(one block per equal slice of the file) with HTTP Range requests, drops the cut first and last
line of each block, and counts the `Category` values. Only counts are kept; article text is
never written to disk. With the defaults it transfers about 21.6 MB in total.

    python -I research/stage_c/bnad_section_sample.py research/stage_c/evidence/bnad_section_sample.json

The same range-block method is the proposed way to draw a per-category sample (see
download_plan.md). It is an estimate: with K = 6 and BLOCK = 400,000 about 180-530 articles are
read per site, so shares of rare sections (health, education) are only indicative.
"""
from __future__ import annotations

import collections
import json
import random
import sys
import urllib.request

RECORD_URL = "https://zenodo.org/api/records/11111869"
K, BLOCK, SEED = 6, 400_000, 20261127
HEADERS = {"User-Agent": "research-sampler/1.0"}


def _get(url: str, extra: dict | None = None, tries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers={**HEADERS, **(extra or {})})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except Exception as exc:  # network blips: IncompleteRead happens on Zenodo
            print(f"retry {attempt + 1}/{tries} {url[-40:]} {type(exc).__name__}", file=sys.stderr)
    raise SystemExit(f"giving up on {url}")


def sample_site(url: str, size: int, rng: random.Random) -> tuple[dict, int]:
    sections: collections.Counter = collections.Counter()
    n_articles = line_bytes = transferred = 0
    for i in range(K):
        lo, hi = int(size * i / K), int(size * (i + 1) / K) - BLOCK
        start = rng.randint(lo, hi)
        data = _get(url, {"Range": f"bytes={start}-{start + BLOCK - 1}"})
        transferred += len(data)
        for line in data.split(b"\n")[1:-1]:  # drop the cut first and last lines
            try:
                record = json.loads(line)
            except ValueError:
                continue
            sections[record.get("Category")] += 1
            n_articles += 1
            line_bytes += len(line) + 1
    mean = line_bytes / max(n_articles, 1)
    return {
        "size": size,
        "sampled_articles": n_articles,
        "mean_line_bytes": mean,
        "est_articles": size / mean,
        "sections": dict(sections.most_common()),
    }, transferred


def main(out_path: str) -> None:
    record = json.loads(_get(RECORD_URL))
    files = {f["key"]: f for f in record["files"] if f["key"].endswith(".jsonl")}
    rng = random.Random(SEED)
    result, total = {}, 0
    for name, f in sorted(files.items()):
        result[name], moved = sample_site(f["links"]["self"], f["size"], rng)
        total += moved
        print(f"{name}: {result[name]['sampled_articles']} articles sampled", file=sys.stderr)
    print(f"total bytes transferred: {total:,}", file=sys.stderr)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"zenodo_record": 11111869, "k_blocks": K, "block_bytes": BLOCK, "seed": SEED,
                   "bytes_transferred": total, "sites": result}, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
