"""Shared helpers for the C3/C4 provisional run: config, paths, hashing, pool and split access.

Label convention (label_matrix.md): 1 = positive, 0 = known negative, -1 = unknown. Public sources
only ever give 1 and -1. Other is never a column and never a training target.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

from research.stage_c import pool_lib as pl

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONFIG_PATH = HERE / "c3_config.yaml"
TOPICS: list[str] = pl.topics()            # the 16 topics, Other excluded
TOPIC_INDEX = {t: i for i, t in enumerate(TOPICS)}
LANGS = ("en", "bn")


def load_config(path: Path | str | None = None) -> dict:
    """Load a config. A file with `extends: <other.yaml>` is deep-merged over that file."""
    path = Path(path or CONFIG_PATH)
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    base = cfg.pop("extends", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    return cfg


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def work_dir(cfg: dict) -> Path:
    p = REPO / cfg["paths"]["work"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def pool_path(cfg: dict) -> Path:
    return REPO / cfg["paths"]["pool"]


def taxonomy_version() -> str:
    tax = yaml.safe_load((HERE / "taxonomy_v1.yaml").read_text(encoding="utf-8"))
    return str(tax.get("version", "unknown"))


# ----------------------------------------------------------------------------- hashing

def unit_hash(*parts: object) -> float:
    """Deterministic number in [0, 1) from the parts (sha256; independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2.0**64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def data_hash(item_ids: Iterable[str], texts: Iterable[str]) -> str:
    """Order-sensitive hash of (item_id, text) pairs: the embedding cache key's data part."""
    h = hashlib.sha256()
    for i, t in zip(item_ids, texts):
        h.update(str(i).encode("utf-8") + b"\x00" + sha256_text(t).encode("ascii") + b"\n")
    return h.hexdigest()


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ----------------------------------------------------------------------------- labels

def labels_to_matrix(label_lists: Iterable[Iterable[str]]) -> np.ndarray:
    """Positive topic lists -> int8 matrix (n, 16) with 1 where positive and -1 elsewhere."""
    rows = list(label_lists)
    y = np.full((len(rows), len(TOPICS)), -1, dtype=np.int8)
    for r, labels in enumerate(rows):
        for t in labels:
            if t in TOPIC_INDEX:
                y[r, TOPIC_INDEX[t]] = 1
    return y


def eval_targets(y: np.ndarray) -> np.ndarray:
    """Binary gold for scoring: 1 stays 1; 0 and unknown (-1) count as 0.

    On public data this is the assume-negative reading (a news section label says nothing about
    the other topics), so correct secondary predictions are scored as false positives. C2 items
    are fully annotated, so there the reading is exact.
    """
    return (y == 1).astype(np.int8)


# ----------------------------------------------------------------------------- pool / splits

SPLIT_COLUMNS = ["item_id", "source", "lang", "group", "split", "split_mode", "cluster",
                 "in_train_cap", "in_eval_cap", "labels"]


def splits_path(cfg: dict) -> Path:
    return work_dir(cfg) / "splits" / f"{cfg['splits']['name']}.csv"


def read_splits(cfg: dict):
    import pandas as pd
    df = pd.read_csv(splits_path(cfg), dtype={"item_id": str, "group": str, "cluster": str, "labels": str},
                     keep_default_na=False)
    df["label_list"] = df["labels"].map(lambda s: [t for t in s.split("|") if t])
    return df


def subset(df, lang: str, split: str):
    """Rows of one language and split that the run uses: train is capped; val/test use the eval cap."""
    flag = "in_train_cap" if split == "train" else "in_eval_cap"
    out = df[(df["lang"] == lang) & (df["split"] == split) & (df[flag] == 1)]
    return out.sort_values("item_id", kind="stable").reset_index(drop=True)


def read_texts(cfg: dict, item_ids: list[str]) -> dict[str, str]:
    """Texts for the given item ids, read from the pool parquet without loading all of it."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    wanted = set(item_ids)
    out: dict[str, str] = {}
    pf = pq.ParquetFile(pool_path(cfg))
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["item_id", "text"])
        mask = pc.is_in(tbl["item_id"], value_set=__import__("pyarrow").array(sorted(wanted)))
        sub = tbl.filter(mask)
        for i, t in zip(sub["item_id"].to_pylist(), sub["text"].to_pylist()):
            out[i] = t
    missing = wanted - out.keys()
    if missing:
        raise KeyError(f"{len(missing)} item ids not in the pool, e.g. {sorted(missing)[:3]}")
    return out
