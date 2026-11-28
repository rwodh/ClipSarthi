"""Frozen multilingual-e5-small embeddings per chunk, cached by data hash + W.

Cache file  <emb_cache>/<set>_W<W>_<key12>.npz  holding
    emb       float16 [n_chunks, 384]   L2-normalised mean-pooled chunk embeddings (model card)
    doc_ptr   int64   [n_docs + 1]      chunks of doc i are emb[doc_ptr[i]:doc_ptr[i+1]]
    chunk_len int32   [n_chunks]        window tokens per chunk (the E1/E2 weight)
    item_ids  str     [n_docs]
and a sidecar <same>.json with the key's ingredients. The key is sha256 over model id + revision,
W, S, W_eff, prefix, max_doc_tokens, normaliser version and the data hash (item ids + text hashes,
in order). Any change to any of them gives a new file; nothing is overwritten silently.

A document with no tokens gets zero chunks; aggregation gives it a zero vector.

CLI
  python -m research.stage_c.embed --benchmark 500         CPU throughput on 500 training items
  python -m research.stage_c.embed --sets val test         embed the eval subsets for every W
  python -m research.stage_c.embed --sets train            (Kaggle notebook does this on a GPU)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from research.stage_c import c3lib
from research.stage_c import chunker as ck

_MODEL_CACHE: dict = {}


def load_encoder(cfg: dict, device: str | None = None):
    import torch
    from transformers import AutoModel, AutoTokenizer
    enc = cfg["encoder"]
    key = (enc["model_id"], enc["revision"], device)
    if key not in _MODEL_CACHE:
        if enc.get("torch_threads"):
            torch.set_num_threads(int(enc["torch_threads"]))
        tok = AutoTokenizer.from_pretrained(enc["model_id"], revision=enc["revision"])
        model = AutoModel.from_pretrained(enc["model_id"], revision=enc["revision"])
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model.eval().to(dev)
        _MODEL_CACHE[key] = (tok, model, dev)
    return _MODEL_CACHE[key]


def spec_for(cfg: dict, tokenizer, W: int) -> ck.ChunkSpec:
    enc = cfg["encoder"]
    return ck.make_spec(tokenizer, W, enc["prefix"], enc["max_input_tokens"], enc["overlap_ratio"],
                        enc.get("max_doc_tokens"))


def cache_key(cfg: dict, spec: ck.ChunkSpec, dhash: str) -> dict:
    enc = cfg["encoder"]
    ingredients = {"model_id": enc["model_id"], "revision": enc["revision"], "W": spec.W, "S": spec.S,
                   "W_eff": spec.W_eff, "prefix": enc["prefix"], "max_doc_tokens": spec.max_doc_tokens,
                   "normaliser": ck.NORMALISER_VERSION, "data_hash": dhash}
    ingredients["key"] = c3lib.sha256_text(json.dumps(ingredients, sort_keys=True))
    return ingredients


def cache_path(cfg: dict, set_name: str, W: int, key: str) -> Path:
    root = c3lib.REPO / cfg["paths"]["emb_cache"] if cfg["paths"].get("emb_cache") else c3lib.work_dir(cfg) / "emb"
    return root / f"{set_name}_W{W}_{key[:12]}.npz"


def token_fingerprint(tokenizer, texts: list[str], spec: ck.ChunkSpec, n: int = 200) -> str:
    """sha256 of the window token ids of the first n texts: proves another machine's tokenizer cuts
    exactly the same chunks (the cache key covers settings and data, not tokenizer behaviour)."""
    import hashlib
    h = hashlib.sha256()
    for t in texts[:n]:
        for w in ck.chunk_ids(tokenizer, t, spec):
            h.update(json.dumps(w).encode("ascii"))
        h.update(b"|")
    return h.hexdigest()


def input_fingerprint(tokenizer, texts: list[str], spec: ck.ChunkSpec, n: int = 200) -> str:
    """sha256 of the FULL model inputs ([CLS] + prefix + window + [SEP]) of the first n texts. Unlike
    token_fingerprint it also catches a different prefix tokenisation (seen with transformers 5)."""
    import hashlib
    h = hashlib.sha256()
    for t in texts[:n]:
        for w in ck.chunk_ids(tokenizer, t, spec):
            h.update(json.dumps(ck.model_input(w, spec)).encode("ascii"))
        h.update(b"|")
    return h.hexdigest()


def chunk_documents(tokenizer, texts: list[str], spec: ck.ChunkSpec):
    windows, doc_ptr = [], [0]
    for t in texts:
        w = ck.chunk_ids(tokenizer, t, spec)
        windows.extend(w)
        doc_ptr.append(len(windows))
    return windows, np.asarray(doc_ptr, dtype=np.int64)


def encode_windows(model, device: str, windows: list[list[int]], spec: ck.ChunkSpec, batch_size: int,
                   pad_id: int, progress: bool = False) -> np.ndarray:
    """Mean-pooled, L2-normalised embeddings of each window (+prefix, +specials). Length-sorted batches."""
    import torch
    n = len(windows)
    out = np.zeros((n, model.config.hidden_size), dtype=np.float32)
    order = np.argsort([len(w) for w in windows], kind="stable")[::-1]
    t0 = time.time()
    with torch.inference_mode():
        for b in range(0, n, batch_size):
            idx = order[b:b + batch_size]
            seqs = [ck.model_input(windows[i], spec) for i in idx]
            L = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(seqs), L), dtype=torch.long)
            for r, s in enumerate(seqs):
                ids[r, :len(s)] = torch.tensor(s)
                mask[r, :len(s)] = 1
            ids, mask = ids.to(device), mask.to(device)
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(h.dtype)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            e = torch.nn.functional.normalize(e, p=2, dim=1)
            out[idx] = e.float().cpu().numpy()
            if progress and (b // batch_size) % 50 == 0:
                print(f"  {min(b + batch_size, n):,}/{n:,} chunks, {time.time() - t0:,.0f}s", flush=True)
    return out


def embed_texts(cfg: dict, item_ids: list[str], texts: list[str], W: int, set_name: str,
                use_cache: bool = True, progress: bool = True, device: str | None = None) -> dict:
    """Embed (or load from cache) the chunks of these texts for window W. Returns the npz dict."""
    tok, model, dev = load_encoder(cfg, device)
    spec = spec_for(cfg, tok, W)
    meta = cache_key(cfg, spec, c3lib.data_hash(item_ids, texts))
    path = cache_path(cfg, set_name, W, meta["key"])
    if use_cache and path.exists():
        return load_cache(path)
    t0 = time.time()
    windows, doc_ptr = chunk_documents(tok, texts, spec)
    emb = encode_windows(model, dev, windows, spec, cfg["encoder"]["batch_size"], tok.pad_token_id, progress)
    data = {"emb": emb.astype(np.float16), "doc_ptr": doc_ptr,
            "chunk_len": np.asarray([len(w) for w in windows], dtype=np.int32),
            "item_ids": np.asarray(item_ids, dtype=object)}
    meta.update({"set": set_name, "n_docs": len(item_ids), "n_chunks": len(windows),
                 "n_tokens": int(data["chunk_len"].sum()), "seconds": round(time.time() - t0, 1),
                 "device": dev})
    if use_cache:
        save_cache(path, data, meta)
    return data


def save_cache(path: Path, data: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, emb=data["emb"], doc_ptr=data["doc_ptr"], chunk_len=data["chunk_len"],
             item_ids=np.asarray(data["item_ids"], dtype=str))
    c3lib.write_json(path.with_suffix(".json"), meta)


def load_cache(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {"emb": z["emb"], "doc_ptr": z["doc_ptr"], "chunk_len": z["chunk_len"],
            "item_ids": z["item_ids"].astype(object)}


def find_cache(cfg: dict, set_name: str, W: int, item_ids: list[str], texts: list[str]) -> Path:
    """Cache path for this data and W (without loading the model: tokenizer only for the spec)."""
    from transformers import AutoTokenizer
    enc = cfg["encoder"]
    tok = AutoTokenizer.from_pretrained(enc["model_id"], revision=enc["revision"])
    meta = cache_key(cfg, spec_for(cfg, tok, W), c3lib.data_hash(item_ids, texts))
    return cache_path(cfg, set_name, W, meta["key"])


# ----------------------------------------------------------------------------- set helpers

def set_items(cfg: dict, set_name: str) -> tuple[list[str], list[str]]:
    """(item_ids, texts) for a named set: train | val | test (both languages, sorted by lang, id)."""
    df = c3lib.read_splits(cfg)
    parts = [c3lib.subset(df, lang, set_name) for lang in c3lib.LANGS]
    ids = [i for p in parts for i in p["item_id"].tolist()]
    texts = c3lib.read_texts(cfg, ids)
    return ids, [texts[i] for i in ids]


def benchmark(cfg: dict, n: int) -> dict:
    """Throughput on n training items (seeded sample, both languages) for each W."""
    import psutil
    import torch
    df = c3lib.read_splits(cfg)
    tr = df[(df["split"] == "train") & (df["in_train_cap"] == 1)].copy()
    tr["h"] = [c3lib.unit_hash(cfg["seed"], "bench", i) for i in tr["item_id"]]
    sample = tr.sort_values("h").head(n)
    ids = sample["item_id"].tolist()
    texts_by_id = c3lib.read_texts(cfg, ids)
    texts = [texts_by_id[i] for i in ids]
    t_load = time.time()
    tok, model, dev = load_encoder(cfg)
    load_s = time.time() - t_load
    res = {"n_items": n, "max_doc_tokens": cfg["encoder"].get("max_doc_tokens"), "device": dev, "torch_threads": torch.get_num_threads(), "model_load_s": round(load_s, 1),
           "by_lang_items": sample["lang"].value_counts().to_dict(), "windows": {}}
    for W in cfg["encoder"]["windows"]:
        spec = spec_for(cfg, tok, W)
        t0 = time.time()
        windows, _ = chunk_documents(tok, texts, spec)
        t_chunk = time.time() - t0
        t1 = time.time()
        encode_windows(model, dev, windows, spec, cfg["encoder"]["batch_size"], tok.pad_token_id)
        t_enc = time.time() - t1
        ntok = sum(len(w) for w in windows)
        res["windows"][W] = {"W_eff": spec.W_eff, "S": spec.S, "chunks": len(windows), "window_tokens": ntok,
                             "chunk_s": round(t_chunk, 1), "encode_s": round(t_enc, 1),
                             "items_per_s": round(n / (t_chunk + t_enc), 2),
                             "tokens_per_s": round(ntok / t_enc, 0)}
        print(W, res["windows"][W], flush=True)
    res["peak_rss_gb"] = round(psutil.Process().memory_info().rss / 1e9, 2)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--benchmark", type=int, default=0, help="measure throughput on N training items")
    ap.add_argument("--sets", nargs="*", default=[], choices=["train", "val", "test"])
    ap.add_argument("--windows", nargs="*", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = c3lib.load_config(args.config)
    if args.benchmark:
        res = benchmark(cfg, args.benchmark)
        c3lib.write_json(c3lib.work_dir(cfg) / "benchmark_embed.json", res)
        c3lib.write_json(c3lib.HERE / "results" / "embed_benchmark.json", res)
        print(json.dumps(res, indent=1))
        return
    for s in args.sets:
        ids, texts = set_items(cfg, s)
        for W in args.windows or cfg["encoder"]["windows"]:
            print(f"[embed] {s}: {len(ids):,} items, W={W}", flush=True)
            d = embed_texts(cfg, ids, texts, W, s)
            print(f"[embed] done: {len(d['chunk_len']):,} chunks", flush=True)


if __name__ == "__main__":
    main()
