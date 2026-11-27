"""BNAD method B: targeted streaming scan for the rare topics (health, crime_law, religion).

Approved by the owner on 2026-11-27: scan the BNAD site files that carry these topics, WITHOUT
ittefaq (4.3 GB), and keep only the articles whose section maps to one of the three topics.

Each file is streamed from start to end. Nothing but the matching articles is stored. The stream is
fetched in 8 MB range segments by a few threads, but the segments are consumed strictly in order, so
the md5 of the whole file is computed on the very bytes that were scanned and compared with the md5
in the manifest (Zenodo record). A file is only accepted when its size and md5 match; otherwise its
output is discarded and the script stops with an error.

Resume: a finished file leaves `method_b/<site>.matches.jsonl` and an entry in `method_b/files_done.json`
(written only after the md5 matched). A rerun skips finished files. A file that was interrupted starts
again from byte 0 (the md5 of a half-read file cannot be saved); network errors inside a run are
retried per segment, without restarting.

Line format and offsets are those of method A (offset = byte offset of the line start in the file), so
an article that method A already saved is recognised by (file, offset) and not written twice.

Outputs under research/data/stage_c/bnad/ (git-ignored):
  method_b/<site>.matches.jsonl    new mapped articles of the target topics (same fields as sample_lines.jsonl)
  method_b/files_done.json         per file: bytes, md5, articles, section counts, matches, already-in-A
Committed: research/stage_c/evidence/bnad_method_b_sections.json (counts only, no text).

    python -I research/stage_c/bnad_method_b.py
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:                                    # as a package (tests) or as a script under `python -I`
    from research.stage_c import bnad_method_a as bm
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent))
    import bnad_method_a as bm

HERE = Path(__file__).parent
REPO = HERE.parents[1]
OUT = bm.OUT / "method_b"
EVIDENCE = HERE / "evidence" / "bnad_method_b_sections.json"
TARGETS = ("health", "crime_law", "religion")
FILES = ("BanglaTribune.jsonl", "DailyInqilab.jsonl", "AjkerPatrika.jsonl", "ManabZamin.jsonl", "ekattorTv.jsonl")
SEGMENT = 8_000_000
WINDOW = 5                       # segments in flight per file
FETCH_THREADS = 16


def split_lines(buffer: bytes, base: int):
    """Complete lines of `buffer` (which starts at file offset `base`): [(offset, line)], rest."""
    out, pos = [], 0
    while True:
        j = buffer.find(b"\n", pos)
        if j < 0:
            break
        out.append((base + pos, buffer[pos:j]))
        pos = j + 1
    return out, buffer[pos:]


def scan_line(offset: int, line: bytes, name: str, mapping: dict, targets, sections, known: set, sink):
    """Count the line's section; write it when it is a mapped article of a target topic. Returns the outcome."""
    if not line.strip():
        return None
    try:
        rec = json.loads(line)
    except ValueError:
        return "bad_json"
    if not isinstance(rec, dict):
        return "bad_json"
    section, status = bm.classify(rec, mapping)
    sections[section] += 1
    if status != "mapped" or mapping[section]["taxonomy_id"] not in targets:
        return "other"
    if (name, offset) in known:
        return "already_in_A"
    sink.write(json.dumps({"file": name, "offset": offset, "section": section, "section_status": status,
                           "Category": rec.get("Category"), "Title": rec.get("Title"),
                           "Time": rec.get("Time"), "Content": rec.get("Content")}, ensure_ascii=False) + "\n")
    return "new"


def fetch_segment(url: str, start: int, length: int) -> bytes:
    return bm.fetch(url, start, length)


def stream_file(name: str, url: str, size: int, executor, mapping: dict, known: set, log) -> dict:
    """Scan one file start to end. Returns the result dict (md5 NOT yet compared)."""
    part = OUT / f"{name[:-6]}.matches.jsonl.part"
    md5 = hashlib.md5()
    sections: collections.Counter = collections.Counter()
    outcome: collections.Counter = collections.Counter()
    starts = list(range(0, size, SEGMENT))
    pending: collections.deque = collections.deque()
    rest, rest_base, next_i, done_bytes, t0 = b"", 0, 0, 0, time.time()
    with open(part, "w", encoding="utf-8") as sink:
        while next_i < len(starts) or pending:
            while next_i < len(starts) and len(pending) < WINDOW:
                s = starts[next_i]
                pending.append((s, executor.submit(fetch_segment, url, s, min(SEGMENT, size - s))))
                next_i += 1
            s, fut = pending.popleft()
            data = fut.result()
            md5.update(data)
            done_bytes += len(data)
            lines, rest = split_lines(rest + data, rest_base)
            rest_base = s + len(data) - len(rest)
            for offset, line in lines:
                r = scan_line(offset, line, name, mapping, TARGETS, sections, known, sink)
                if r:
                    outcome[r] += 1
            if (s // SEGMENT) % 25 == 0:
                log(f"{name}: {done_bytes / 1e6:,.0f}/{size / 1e6:,.0f} MB, {done_bytes / 1e6 / max(time.time() - t0, 1):.2f} MB/s, "
                    f"new {outcome['new']:,}, in A {outcome['already_in_A']:,}")
        if rest.strip():                             # file ends without a newline
            r = scan_line(rest_base, rest, name, mapping, TARGETS, sections, known, sink)
            if r:
                outcome[r] += 1
    return {"bytes": done_bytes, "md5": md5.hexdigest(), "sections": dict(sections), "outcome": dict(outcome)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(bm.MANIFEST, encoding="utf-8", newline="") as fh:
        files = {r["file"]: r for r in csv.DictReader(fh) if r["source"] == "bnad" and r["action"] == "range-sample"}
    mapping = bm.load_mapping()
    done_path = OUT / "files_done.json"
    done = json.loads(done_path.read_text(encoding="utf-8")) if done_path.exists() else {}
    known: set[tuple[str, int]] = set()              # articles method A saved already
    with open(bm.OUT / "sample_lines.jsonl", encoding="utf-8") as fh:
        for ln in fh:
            rec = json.loads(ln)
            if rec["file"] in FILES:
                known.add((rec["file"], rec["offset"]))
    lock = threading.Lock()

    def log(msg: str) -> None:
        with lock:
            print(msg, flush=True)

    todo = [n for n in FILES if n not in done]
    log(f"{len(FILES) - len(todo)} of {len(FILES)} files done; to scan: {todo}; "
        f"{sum(int(files[n]['bytes']) for n in todo) / 1e9:.2f} GB")
    errors: list[str] = []

    def work(name: str) -> None:
        row = files[name]
        res = stream_file(name, row["url"], int(row["bytes"]), executor, mapping, known, log)
        ok = res["bytes"] == int(row["bytes"]) and res["md5"] == row["checksum"]
        part = OUT / f"{name[:-6]}.matches.jsonl.part"
        if not ok:
            part.unlink(missing_ok=True)
            errors.append(f"{name}: size {res['bytes']} vs {row['bytes']}, md5 {res['md5']} vs {row['checksum']}")
            log("VERIFICATION FAILED " + errors[-1])
            return
        os.replace(part, OUT / f"{name[:-6]}.matches.jsonl")
        with lock:
            done[name] = {**res, "md5_expected": row["checksum"], "md5_ok": True}
            done_path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"{name}: verified md5 {res['md5']}; {res['outcome']}")

    with ThreadPoolExecutor(FETCH_THREADS) as executor, ThreadPoolExecutor(len(FILES)) as file_pool:
        for fut in [file_pool.submit(work, n) for n in todo]:
            fut.result()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
