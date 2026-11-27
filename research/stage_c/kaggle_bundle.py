"""Kaggle GPU path for the training-set embeddings (CPU would take ~6 h for the three windows).

  python -m research.stage_c.kaggle_bundle --make       build the upload folder (git-ignored)
  python -m research.stage_c.kaggle_bundle --import DIR copy the downloaded embeddings into the cache

--make writes <work>/kaggle_bundle/ with
  dataset/   items_train.parquet (item_id, text, in the exact order the cache key uses), the code the
             notebook runs (c3lib, chunker, embed, pool_lib, config, taxonomy), expected_keys.json,
             dataset-metadata.json (private dataset)
  kernel/    c3_embed_train.ipynb + kernel-metadata.json (GPU on, internet on for the model download)
The notebook runs the SAME chunker/embed code with the same pinned model revision, checks the data
hash and every cache key against expected_keys.json, and writes c3_train_embeddings.zip.

--import checks each downloaded file's key ingredients (model, revision, W, S, W_eff, prefix,
max_doc_tokens, normaliser, data hash) against the local recomputation before copying it into
<emb_cache>/. A mismatch stops the import; nothing is overwritten.

Kaggle username: read from KAGGLE_USERNAME or ~/.kaggle/kaggle.json ("username" only; the key is
never read into the bundle).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

from research.stage_c import c3lib
from research.stage_c import embed as em

DATASET_SLUG = "clipsarthi-c3-train-bundle"
KERNEL_SLUG = "clipsarthi-c3-embed-train"
CODE_FILES = ["c3lib.py", "chunker.py", "embed.py", "pool_lib.py", "c3_config.yaml", "taxonomy_v1.yaml"]
NOTEBOOK = c3lib.HERE / "kaggle" / "c3_embed_train.ipynb"


def kaggle_username() -> str:
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    p = Path.home() / ".kaggle" / "kaggle.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["username"]
    return "<KAGGLE_USERNAME>"


def expected_keys(cfg: dict, ids: list[str], texts: list[str]) -> dict:
    from transformers import AutoTokenizer
    enc = cfg["encoder"]
    tok = AutoTokenizer.from_pretrained(enc["model_id"], revision=enc["revision"])
    dh = c3lib.data_hash(ids, texts)
    out = {"data_hash": dh, "n_items": len(ids), "windows": {}}
    for W in enc["windows"]:
        k = em.cache_key(cfg, em.spec_for(cfg, tok, W), dh)
        out["windows"][str(W)] = {"key": k["key"], "file": em.cache_path(cfg, "train", W, k["key"]).name, "ingredients": k}
    return out


def make(cfg: dict) -> Path:
    import pandas as pd
    root = c3lib.work_dir(cfg) / "kaggle_bundle"
    if root.exists():
        shutil.rmtree(root)
    ds, kn = root / "dataset", root / "kernel"
    (ds / "code" / "research" / "stage_c").mkdir(parents=True)
    kn.mkdir(parents=True)
    ids, texts = em.set_items(cfg, "train")
    pd.DataFrame({"item_id": ids, "text": texts}).to_parquet(ds / "items_train.parquet", index=False)
    for f in CODE_FILES:
        shutil.copy2(c3lib.HERE / f, ds / "code" / "research" / "stage_c" / f)
    exp = expected_keys(cfg, ids, texts)
    c3lib.write_json(ds / "expected_keys.json", exp)
    user = kaggle_username()
    c3lib.write_json(ds / "dataset-metadata.json", {
        "title": "ClipSarthi C3 train bundle", "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC-BY-4.0"}],
        "description": "Private research bundle: capped training texts from MN-DS, News Category, Potrika and BNAD "
                       "(all CC BY 4.0; attribution in research/stage_c/sources.md) plus embedding code."})
    shutil.copy2(NOTEBOOK, kn / NOTEBOOK.name)
    c3lib.write_json(kn / "kernel-metadata.json", {
        "id": f"{user}/{KERNEL_SLUG}", "title": "ClipSarthi C3 embed train", "code_file": NOTEBOOK.name,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [f"{user}/{DATASET_SLUG}"], "competition_sources": [],
        "kernel_sources": []})
    size = sum(p.stat().st_size for p in ds.rglob("*") if p.is_file())
    print(f"[kaggle] bundle: {root}  ({len(ids):,} items, {size / 1e6:.1f} MB); data hash {exp['data_hash'][:16]}")
    for W, v in exp["windows"].items():
        print(f"[kaggle]   W={W}: expect {v['file']}")
    return root


def do_import(cfg: dict, src: Path) -> list[Path]:
    """Verify and copy train_W*.npz (+ .json) from a folder or zip into the embedding cache."""
    if src.is_file() and src.suffix == ".zip":
        tmp = c3lib.work_dir(cfg) / "kaggle_import"
        if tmp.exists():
            shutil.rmtree(tmp)
        with zipfile.ZipFile(src) as z:
            for name in z.namelist():                     # only flat .npz / .json members, no paths outside tmp
                base = Path(name).name
                if base.endswith((".npz", ".json")) and base.startswith("train_W"):
                    (tmp / base).parent.mkdir(parents=True, exist_ok=True)
                    (tmp / base).write_bytes(z.read(name))
        src = tmp
    ids, texts = em.set_items(cfg, "train")
    exp = expected_keys(cfg, ids, texts)
    copied = []
    for W, v in exp["windows"].items():
        hits = list(src.rglob(v["file"]))
        if not hits:
            print(f"[kaggle] W={W}: {v['file']} not found in {src}")
            continue
        npz = hits[0]
        meta = json.loads(npz.with_suffix(".json").read_text(encoding="utf-8"))
        diff = {k: (meta.get(k), want) for k, want in v["ingredients"].items() if meta.get(k) != want}
        if diff:
            raise SystemExit(f"[kaggle] W={W}: key ingredients differ, not imported: {diff}")
        data = em.load_cache(npz)
        if list(data["item_ids"]) != ids or len(data["doc_ptr"]) != len(ids) + 1:
            raise SystemExit(f"[kaggle] W={W}: item ids differ from the local training set")
        dst = em.cache_path(cfg, "train", int(W), v["key"])
        if dst.exists():
            print(f"[kaggle] W={W}: already in cache ({dst.name})")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz, dst)
        shutil.copy2(npz.with_suffix(".json"), dst.with_suffix(".json"))
        copied.append(dst)
        print(f"[kaggle] W={W}: imported {dst.name} ({meta['n_chunks']:,} chunks, {meta['seconds']}s on {meta['device']})")
    return copied


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--make", action="store_true")
    g.add_argument("--import", dest="src", default=None, help="downloaded output folder or zip")
    args = ap.parse_args(argv)
    cfg = c3lib.load_config(args.config)
    if args.make:
        make(cfg)
    else:
        do_import(cfg, Path(args.src))


if __name__ == "__main__":
    main()
