"""Download the planned source files and verify every checksum against download_manifest.csv.

    python -I research/stage_c/fetch_sources.py                  # download + verify what is planned
    python -I research/stage_c/fetch_sources.py --verify-only    # re-verify files already on disk

Rules (owner, 2026-11-27):
- Files stream to disk in 1 MB chunks and are hashed on the fly; nothing is loaded whole.
- A checksum mismatch STOPS the run (exit code 2). The bad file is kept as `<name>.bad` for
  inspection, never renamed into place.
- Data goes only under research/data/stage_c/ (git-ignored). Only the verification table
  (`download_verification.csv`: file, bytes, expected and actual checksum) is meant for git.

BNAD is not handled here: it is never fetched whole (see bnad_method_a.py).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
REPO = HERE.parents[1]
MANIFEST = HERE / "download_manifest.csv"
REPORT = HERE / "download_verification.csv"
CHUNK = 1 << 20
HEADERS = {"User-Agent": "research-fetch/1.0"}  # Mendeley answers 403 to the default Python agent
SOURCES = ("news_category", "potrika", "mnds", "sib200")
STOP = False


class ChecksumMismatch(Exception):
    pass


def new_hasher(algo: str):
    if algo in ("sha256", "md5"):
        return hashlib.new(algo)
    raise ValueError(f"streaming hash not supported for {algo}")


def hash_file(path: Path, algo: str) -> str:
    """Hex digest of a file, read in chunks. `git-blob-sha1` hashes 'blob <size>\\0' + content."""
    if algo == "git-blob-sha1":
        h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    else:
        h = new_hasher(algo)
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest() -> list[dict]:
    with open(MANIFEST, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def local(row: dict) -> Path:
    return REPO / row["local_path"]


def verify(row: dict) -> tuple[bool, str]:
    """(ok, actual checksum) for a file already on disk."""
    path = local(row)
    if not path.exists():
        return False, "missing"
    if path.stat().st_size != int(row["bytes"]):
        return False, f"size {path.stat().st_size} != {row['bytes']}"
    actual = hash_file(path, row["checksum_algo"])
    return actual == row["checksum"], actual


def download(row: dict, tries: int = 60) -> None:
    """Fetch one file, resuming a partial `.part` file with a Range request after any interruption.

    Connections to the Hub and Mendeley reset or stall now and then; restarting a 77-87 MB file from
    zero each time never finishes. The checksum is computed from the finished file, not on the fly.
    """
    path = local(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    total = int(row["bytes"])
    last = None
    for attempt in range(1, tries + 1):
        if STOP:
            return
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > total:
                part.unlink()
                have = 0
            headers = dict(HEADERS)
            if have:
                headers["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(row["url"], headers=headers), timeout=120) as resp:
                if have and getattr(resp, "status", 206) != 206:
                    have = 0                      # the server ignored the range: start over
                with open(part, "ab" if have else "wb") as out:
                    for block in iter(lambda: resp.read(CHUNK), b""):
                        out.write(block)
            if part.stat().st_size != total:
                raise IOError(f"have {part.stat().st_size} bytes of {total}")
            break
        except Exception as exc:
            last = exc
            have = part.stat().st_size if part.exists() else 0
            print(f"  retry {attempt}/{tries} {row['file']} (kept {have:,} B): {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            time.sleep(min(2 * attempt, 15))
    else:
        raise RuntimeError(f"giving up on {row['file']}: {last}")
    actual = hash_file(part, row["checksum_algo"])
    if actual != row["checksum"]:
        bad = path.with_name(path.name + ".bad")
        part.replace(bad)
        raise ChecksumMismatch(f"{row['source']}/{row['file']}: expected {row['checksum']} got {actual} (kept as {bad.name})")
    part.replace(path)


def process(row: dict) -> dict:
    global STOP
    if STOP:
        return {**row, "actual": "not run", "ok": "False", "fetched": "no"}
    fetched = "no"
    ok, actual = verify(row)
    if not ok and row["action"] == "planned":
        try:
            download(row)
        except ChecksumMismatch as exc:
            STOP = True
            print(f"CHECKSUM MISMATCH, STOPPING: {exc}", file=sys.stderr, flush=True)
            return {**row, "actual": str(exc).split("got ")[-1].split(" ")[0], "ok": "False", "fetched": "mismatch"}
        except RuntimeError as exc:                # gave up after many retries: report the file, keep going
            print(f"FAILED: {exc}", file=sys.stderr, flush=True)
            return {**row, "actual": "download failed", "ok": "False", "fetched": "failed"}
        fetched = "yes"
        ok, actual = verify(row)
    print(f"{'ok ' if ok else 'BAD'} {row['source']}/{row['file']} ({int(row['bytes']):,} B) {'fetched' if fetched == 'yes' else ''}", flush=True)
    return {**row, "actual": actual, "ok": str(ok), "fetched": fetched}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify-only", action="store_true", help="never download")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    rows = [r for r in read_manifest() if r["source"] in SOURCES and r["action"] in ("planned", "done")]
    if args.verify_only:
        for r in rows:
            r["action"] = "done"
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(process, rows))
    with open(REPORT, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["source", "file", "bytes", "checksum_algo", "expected", "actual", "ok"])
        for r in results:
            w.writerow([r["source"], r["file"], r["bytes"], r["checksum_algo"], r["checksum"], r["actual"], r["ok"]])
    bad = [r for r in results if r["ok"] != "True"]
    print(f"{len(results) - len(bad)} of {len(results)} files verified; {len(bad)} problems")
    return 2 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
