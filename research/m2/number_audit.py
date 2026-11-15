"""Number-parser audit of the reference sentences (Phase C step e).

    python -m research.m2.number_audit

Writes ``research/outputs/m2/p1/number_audit.json``: for every dataset (and the
SIB-Fleurs clean subset), the number spans the parser converts, the spans it
leaves unchanged by reason, and how often two words it never parses occur as
standalone tokens with their contexts:

  নয়   "nine" or "is not"; standalone it is logged as ``ambiguous_word``
  লক্ষ  "lakh" or "notice / aim"; not in the approved list, never parsed

Counts are per distinct reference sentence, not per recording. Reads only
``manifest.csv``; no models, no network.
"""
from __future__ import annotations

import collections
import csv

try:
    from research.m2 import m2_common as mc
    from research.m2.freeze import OUT, is_clean_subset, write_json
except ImportError:                     # pragma: no cover - flat layout
    import m2_common as mc
    from freeze import OUT, is_clean_subset, write_json

WATCH_WORDS = {"nay": mc.numparse.nfc_nukta("নয়"), "lakkho": mc.numparse.nfc_nukta("লক্ষ")}
CONTEXT = 4


def sentences(manifest_rows: list[dict]) -> dict[str, list[dict]]:
    """Distinct sentences per subset: each dataset, plus the SIB-Fleurs clean subset."""
    out: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in manifest_rows:
        s = {"sentence_id": r["sentence_id"], "reference": r["reference"]}
        out[r["dataset"]][r["sentence_id"]] = s
        if is_clean_subset(r):
            out[r["dataset"] + "/clean_subset"][r["sentence_id"]] = s
    return {k: list(v.values()) for k, v in sorted(out.items())}


def audit(sents: list[dict]) -> dict:
    converted, unsupported, by_reason = 0, 0, collections.Counter()
    examples: dict[str, list[str]] = collections.defaultdict(list)
    watch = {k: {"standalone_tokens": 0, "sentences": 0, "contexts": []} for k in WATCH_WORDS}
    for s in sents:
        _, log = mc.normalise_with_log(s["reference"], "primary")
        for e in log:
            if e["type"] == "converted":
                converted += 1
            else:
                unsupported += 1
                by_reason[e["reason"]] += 1
                if len(examples[e["reason"]]) < 5:
                    examples[e["reason"]].append(e["span"])
        toks = mc.normalise(s["reference"], "strict").split()
        for key, word in WATCH_WORDS.items():
            hits = [i for i, t in enumerate(toks) if t == word]
            if hits:
                watch[key]["sentences"] += 1
            watch[key]["standalone_tokens"] += len(hits)
            for i in hits:
                watch[key]["contexts"].append({
                    "sentence_id": s["sentence_id"],
                    "context": " ".join(toks[max(0, i - CONTEXT): i + CONTEXT + 1])})
    return {
        "sentences": len(sents),
        "converted_spans": converted,
        "unchanged_spans": unsupported,
        "unchanged_by_reason": dict(by_reason.most_common()),
        "unchanged_examples": dict(sorted(examples.items())),
        "standalone_nay": watch["nay"],
        "standalone_lakkho": watch["lakkho"],
    }


def main() -> int:
    with open(OUT / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {
        "normaliser_version": mc.NORMALISER_VERSION,
        "parser_version": mc.numparse.PARSER_VERSION,
        "unit": "distinct reference sentence",
        "subsets": {name: audit(s) for name, s in sentences(rows).items()},
    }
    write_json(OUT / "number_audit.json", result)
    for name, r in result["subsets"].items():
        print(f"{name}: {r['sentences']} sentences, {r['converted_spans']} converted, "
              f"{r['unchanged_spans']} unchanged {r['unchanged_by_reason']}; "
              f"standalone নয় {r['standalone_nay']['standalone_tokens']}, "
              f"লক্ষ {r['standalone_lakkho']['standalone_tokens']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
