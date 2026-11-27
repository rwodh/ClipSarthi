"""Building blocks for the Stage C training pool (C1-b part 2).

Pure Python + numpy + pyarrow; no new dependencies. Everything streams: the loaders are
generators, and the dedup keeps only 128 numbers per document, never the documents.

Pieces
  normalise_text / nfc          NFC, control characters, whitespace
  apply_mapping                 source labels -> {topic: rule} using mapping/<source>.csv
  merge_positives               union of positives, strongest rule wins (exact > partial)
  label_vector                  16 topics, 1 = positive, -1 = unknown. Never 0.
  loaders                       news_category, potrika, bnad, mnds (merged by data_id)
  Deduper                       exact + MinHash/LSH near-duplicate clusters

Near-duplicate method (documented in pool_stats.md):
  tokens        text.split(), each token stripped of punctuation and casefolded
  exact         blake2b-128 of the token sequence
  shingles      5-token shingles over the first 1,500 tokens (texts under 8 tokens: exact only)
  signature     128 min-hash values (multiply-shift hashing, seeded)
  candidates    LSH with 16 bands x 8 rows (about 95% recall at Jaccard 0.8)
  decision      estimated Jaccard (share of equal signature values) >= 0.80
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import yaml

HERE = Path(__file__).parent
MAPPING_DIR = HERE / "mapping"
TAXONOMY_PATH = HERE / "taxonomy_v1.yaml"

RULE_RANK = {"exact": 2, "partial": 1}
SOURCE_INFO = {  # lang, licence string (with the attribution that rule B requires), dedup priority
    "mnds_level1": ("en", "CC BY 4.0; attribution: Petukhova and Fachada, MN-DS (Data 2023)", 0),
    "news_category": ("en", "CC BY 4.0; attribution: Misra, News Category Dataset (arXiv 2209.11429)", 1),
    "potrika": ("bn", "CC BY 4.0; attribution: Ahmad et al., Potrika (arXiv 2210.09389)", 2),
    "bnad": ("bn", "CC BY 4.0; attribution: Saad et al., BNAD (Data in Brief 2024, Zenodo 11111869)", 3),
}


def topics() -> list[str]:
    tax = yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))
    return [t["id"] for t in tax["topics"] if not t.get("exclusive")]


# --------------------------------------------------------------------------- text

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_HSPACE = re.compile(r"[ \t  -   　]+")  # never ZWNJ/ZWJ (U+200C/D): Bangla needs them


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalise_text(text: str | None) -> str:
    """NFC; control characters removed; horizontal whitespace collapsed; at most one blank line."""
    if not text:
        return ""
    text = nfc(str(text))
    text = _CONTROL.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _HSPACE.sub(" ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def join_title_body(title: str | None, body: str | None) -> str:
    return normalise_text("\n\n".join(p for p in (title or "", body or "") if str(p).strip()))


# ------------------------------------------------------------------------ mapping

def load_mapping(source: str, mapping_dir: Path = MAPPING_DIR) -> dict[str, dict]:
    with open(mapping_dir / f"{source}.csv", encoding="utf-8", newline="") as fh:
        return {nfc(r["source_label"]): r for r in csv.DictReader(fh)}


def apply_mapping(labels: Iterable[str], mapping: dict[str, dict]) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """({topic: rule}, [(source_label, reason)]) for the source labels of one item.

    Only `exact` and `partial` rows give positives. DROP rows, `keyword-review` rows (no rule is
    approved) and labels missing from the mapping give nothing; the reason says which.
    """
    positives: dict[str, str] = {}
    skipped: list[tuple[str, str]] = []
    for label in labels:
        row = mapping.get(nfc(label).strip())
        if row is None:
            skipped.append((label, "unmapped_label"))
        elif row["taxonomy_id"] == "DROP":
            skipped.append((label, "drop_keyword_review" if row["rule"] == "keyword-review" else "drop"))
        elif row["rule"] in RULE_RANK:
            positives = merge_positives(positives, {row["taxonomy_id"]: row["rule"]})
        else:
            skipped.append((label, "keyword_review_pending"))
    return positives, skipped


def merge_positives(a: dict[str, str], b: dict[str, str]) -> dict[str, str]:
    out = dict(a)
    for topic, rule in b.items():
        if topic not in out or RULE_RANK[rule] > RULE_RANK[out[topic]]:
            out[topic] = rule
    return out


def label_vector(positive_topics: Iterable[str], all_topics: list[str]) -> list[int]:
    """1 where positive, -1 (unknown) elsewhere. A public source never gives 0."""
    pos = set(positive_topics)
    unknown = pos - set(all_topics)
    if unknown:
        raise ValueError(f"not a topic id: {sorted(unknown)}")
    return [1 if t in pos else -1 for t in all_topics]


# ------------------------------------------------------------------------ loaders
# Each loader yields dicts: item_id, source, lang, text, source_labels (list), group.

def iter_news_category(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            rec = json.loads(line)
            yield {"item_id": f"news_category:{n}", "source": "news_category", "lang": "en",
                   "text": join_title_body(rec.get("headline"), rec.get("short_description")),
                   "source_labels": [rec.get("category") or ""], "group": "huffpost"}


def iter_potrika(directory: Path) -> Iterator[dict]:
    csv.field_size_limit(2 ** 30)
    for path in sorted(directory.glob("*.csv")):
        with open(path, encoding="utf-8", newline="") as fh:
            for n, row in enumerate(csv.DictReader(fh), start=1):
                yield {"item_id": f"potrika:{path.name}:{n}", "source": "potrika", "lang": "bn",
                       "text": join_title_body(row.get("Heading"), row.get("News")),
                       "source_labels": [row.get("Category") or ""],
                       "group": (row.get("Source") or path.name.split("_")[0]).strip().lower()}


def bnad_section(category) -> str:
    """First comma part of Category, NFC; 'null' when missing."""
    if category is None or not str(category).strip():
        return "null"
    return nfc(str(category).split(",")[0].strip())


def iter_bnad(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            site = rec["file"][:-len(".jsonl")]
            yield {"item_id": f"bnad:{site}:{rec['offset']}", "source": "bnad", "lang": "bn",
                   "text": join_title_body(rec.get("Title"), rec.get("Content")),
                   "source_labels": [bnad_section(rec.get("Category"))], "group": site}


def iter_mnds(path: Path) -> Iterator[dict]:
    """One item per data_id: the file repeats an article once per level-2 label."""
    csv.field_size_limit(2 ** 30)
    merged: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            item = merged.get(row["data_id"])
            if item is None:
                item = merged[row["data_id"]] = {
                    "item_id": f"mnds:{row['data_id']}", "source": "mnds_level1", "lang": "en",
                    "text": join_title_body(row.get("title"), row.get("content")),
                    "source_labels": [], "group": (row.get("source") or "").strip().lower(), "n_rows": 0}
            item["n_rows"] += 1
            label = nfc(row["category_level_1"]).strip()
            if label not in item["source_labels"]:
                item["source_labels"].append(label)
    yield from merged.values()


# ------------------------------------------------------------------------- dedup

PUNCT = "".join(chr(c) for c in range(33, 48)) + ":;<=>?@[\\]^_`{|}~" + "।॥“”‘’—–…‚„«»·•​﻿"
SHINGLE = 5
MAX_TOKENS = 1500
MIN_TOKENS_NEAR = 8
NUM_PERM, BANDS, ROWS = 128, 16, 8
THRESHOLD = 0.80
_U64 = np.uint64
_rng = np.random.RandomState(20261127)
_A = (_rng.randint(1, 2 ** 31, size=NUM_PERM).astype(np.uint64) * _U64(2) + _U64(1))
_B = _rng.randint(0, 2 ** 31, size=NUM_PERM).astype(np.uint64)
_P = _U64(0x9E3779B97F4A7C15)
_C = _U64(0xBF58476D1CE4E5B9)
_word_cache: dict[str, int] = {}


def tokens_for_dedup(text: str) -> list[str]:
    out = []
    for word in text.split():
        word = word.strip(PUNCT).casefold()
        if word:
            out.append(word)
    return out


def exact_key(tokens: list[str]) -> bytes:
    return hashlib.blake2b(" ".join(tokens).encode("utf-8"), digest_size=16).digest()


def _word_id(token: str) -> int:
    wid = _word_cache.get(token)
    if wid is None:
        wid = _word_cache[token] = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little")
    return wid


def minhash(tokens: list[str]) -> np.ndarray | None:
    """128-value signature, or None for texts too short for near-duplicate detection."""
    if len(tokens) < MIN_TOKENS_NEAR:
        return None
    ids = np.fromiter((_word_id(t) for t in tokens[:MAX_TOKENS]), dtype=np.uint64, count=min(len(tokens), MAX_TOKENS))
    n = len(ids) - SHINGLE + 1
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(SHINGLE):
            h = h * _P + ids[j:j + n]
        h ^= h >> _U64(31)
        h *= _C
        h ^= h >> _U64(29)
        prod = h[:, None] * _A[None, :] + _B[None, :]
    return (prod >> _U64(32)).min(axis=0).astype(np.uint32)


class Deduper:
    """Collects exact keys and signatures item by item, then clusters them."""

    def __init__(self) -> None:
        self.exact: dict[bytes, int] = {}
        self.exact_pairs: list[tuple[int, int]] = []   # (duplicate, first seen)
        self.sigs: list[np.ndarray] = []
        self.sig_owner: list[int] = []                  # item index of each stored signature
        self.n = 0
        self.keys: list[bytes] = []

    def add(self, text: str) -> int:
        idx = self.n
        self.n += 1
        tokens = tokens_for_dedup(text)
        key = exact_key(tokens)
        self.keys.append(key)
        first = self.exact.setdefault(key, idx)
        if first != idx:
            self.exact_pairs.append((idx, first))       # an exact twin needs no signature
        else:
            sig = minhash(tokens)
            if sig is not None:
                self.sigs.append(sig)
                self.sig_owner.append(idx)
        return idx

    def near_pairs(self, threshold: float = THRESHOLD) -> list[tuple[int, int]]:
        if len(self.sigs) < 2:
            return []
        sig = np.vstack(self.sigs)
        owner = np.asarray(self.sig_owner, dtype=np.int64)
        pairs: list[tuple[int, int]] = []
        for b in range(BANDS):
            part = sig[:, b * ROWS:(b + 1) * ROWS].astype(np.uint64)
            h = np.zeros(len(part), dtype=np.uint64)
            with np.errstate(over="ignore"):
                for c in range(ROWS):
                    h = h * _P + part[:, c]
            order = np.argsort(h, kind="stable")
            hs = h[order]
            start = np.r_[True, hs[1:] != hs[:-1]]
            run_start = np.maximum.accumulate(np.where(start, np.arange(len(hs)), 0))
            member = np.nonzero(run_start != np.arange(len(hs)))[0]
            if member.size == 0:
                continue
            a, c = order[member], order[run_start[member]]
            for lo in range(0, len(a), 200_000):
                aa, cc = a[lo:lo + 200_000], c[lo:lo + 200_000]
                sim = (sig[aa] == sig[cc]).mean(axis=1)
                ok = sim >= threshold
                pairs.extend(zip(owner[aa[ok]].tolist(), owner[cc[ok]].tolist()))
        return pairs

    def clusters(self, threshold: float = THRESHOLD) -> tuple[list[int], list[tuple[int, int]], list[tuple[int, int]]]:
        """(root of every item, exact pairs, near pairs). Union-find over both kinds of pair."""
        near = self.near_pairs(threshold)
        parent = list(range(self.n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in self.exact_pairs + near:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        return [find(i) for i in range(self.n)], self.exact_pairs, near


def pick_keepers(roots: list[int], priority: list[tuple]) -> dict[int, int]:
    """cluster root -> index of the item to keep (lowest priority tuple)."""
    best: dict[int, int] = {}
    for i, root in enumerate(roots):
        if root not in best or priority[i] < priority[best[root]]:
            best[root] = i
    return best


def count_by(items: Iterable[tuple]) -> Counter:
    return Counter(items)
