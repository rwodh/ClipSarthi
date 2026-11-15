"""Freeze record for the Phase C normaliser: SHA-256 and timestamp per component.

    python -m research.m2.freeze_record            # verify the files against the record
    python -m research.m2.freeze_record --write --note "..." [--change "..."]...

``--write`` freezes the versions in COMPONENTS. A frozen version that is no
longer in COMPONENTS (it was replaced by a newer one) moves to ``amendments``
with its hashes, the time of the amendment, the note and the listed changes, so
the history of every frozen file stays in the record.

Hashes are taken over the file content with line endings normalised to LF, so a
checkout with different line endings does not look like a change.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "FREEZE_RECORD.json"

# component name -> file, for the version currently in force on each track.
# v1.0.1 replaced v1.0.0 (amendment 1) and v1.0.2 replaced v1.0.1 (amendment 2),
# both before any model run.
COMPONENTS = {
    "1.0.2": {
        "normaliser": "m2_common.py",
        "parser": "m2_numparse.py",
        "numeral_test_list": "tests/numeral_cases.tsv",
    },
}
NOT_YET_FROZEN = {
    "1.1.0": {
        "fil_list": "not frozen: custom track, defined in PHASE_C_SPEC.md section 3",
        "alias_table": "not frozen: built from the custom-dataset references before any ASR run",
        "markup_parser": "not implemented",
    },
}


def lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def current_hashes(version: str) -> dict[str, str]:
    return {name: lf_sha256(HERE / rel) for name, rel in COMPONENTS[version].items()}


def verify() -> list[str]:
    """Differences between the files on disk and the record; empty when frozen state holds."""
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    problems = []
    for version, entry in record["frozen"].items():
        now = current_hashes(version)
        for name, item in entry["components"].items():
            if now.get(name) != item["sha256"]:
                problems.append(f"v{version} {name} ({item['file']}) differs from the freeze record")
    return problems


def write(note: str, changes: list[str] | None = None) -> None:
    record = json.loads(RECORD.read_text(encoding="utf-8")) if RECORD.exists() else {
        "frozen": {}, "pending": NOT_YET_FROZEN, "amendments": []}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    retired = {v: e for v, e in record["frozen"].items() if v not in COMPONENTS}
    new_versions = []
    for version, files in COMPONENTS.items():
        components = {name: {"file": files[name], "sha256": sha}
                      for name, sha in current_hashes(version).items()}
        previous = record["frozen"].get(version)
        if previous and previous["components"] == components:
            continue
        if previous:                    # same version number, new content
            retired[version] = previous
        record["frozen"][version] = {"frozen_at": stamp, "note": note, "components": components}
        new_versions.append(version)
    for old, entry in retired.items():
        record["frozen"].pop(old, None)
        record["amendments"].append({
            "amendment": len(record["amendments"]) + 1,
            "made_at": stamp,
            "replaces": old,
            "replaced_by": new_versions,
            "note": note,
            "changes": changes or [],
            "previous": entry,
        })
    record["pending"] = NOT_YET_FROZEN
    RECORD.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8",
                      newline="\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--change", action="append", default=[],
                    help="one line per change, recorded with an amendment (repeatable)")
    args = ap.parse_args(argv)
    if args.write:
        if not args.note:
            ap.error("--write needs --note (what was frozen or amended, and why)")
        write(args.note, args.change)
    problems = verify()
    print("\n".join(problems) if problems else "freeze record matches the files")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
