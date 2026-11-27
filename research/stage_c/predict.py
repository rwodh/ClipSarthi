"""Inference for the selected topic model: predict_topics(texts, lang).

Loads the bundle written by run_c3.py (<work>/models/selected/: heads.npz, post.json, meta.json)
and the encoder at the pinned revision. Per text: chunker -> e5 chunk embeddings -> E1 or E2 ->
heads -> calibration -> per-label thresholds -> "Not sure" when no label passes.

    from research.stage_c.predict import predict_topics
    predict_topics(["...transcript..."], "bn")
    -> [{"probabilities": {topic: p, ...},          calibrated, all 16 topics
         "secondary_probabilities": {...},          objective D only
         "primary_topic": "sports" | None,          None = Not sure
         "labels": ["sports", "economy"],           above threshold, best first (<= 3)
         "not_sure": False,
         "model_version": ..., "taxonomy_version": ..., "encoder": "id@revision",
         "calibration": "bn" | "pooled", "provisional": True}]

`lang` selects the per-language calibration and thresholds; a language without its own (e.g.
code-mixed before C2) uses the pooled ones and says so.

CLI
  python -m research.stage_c.predict --text-file transcript.txt --lang en
  python -m research.stage_c.predict --measure            load time, peak RAM, 1,500-word timing
  (add --config <yaml> to use another run's bundle, e.g. c3_config_local500.yaml)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from research.stage_c import aggregate as agg
from research.stage_c import c3lib
from research.stage_c import embed as em
from research.stage_c import heads as hd
from research.stage_c import thresholds as th

_BUNDLE: dict = {}


def bundle_dir(cfg: dict | None = None) -> Path:
    return c3lib.work_dir(cfg or c3lib.load_config()) / "models" / "selected"


def _post_from_json(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and "kind" in v:
            out[k] = {kk: (np.asarray(vv) if kk in ("a", "b") else vv) for kk, vv in v.items()}
        elif isinstance(v, list) and k.startswith("t_") and not k.endswith("_status"):
            out[k] = np.asarray(v, dtype=float)
        else:
            out[k] = v
    return out


def load_bundle(path: Path | str | None = None) -> dict:
    """Bundle folder: `path`, else $C3_BUNDLE, else <work>/models/selected of c3_config.yaml."""
    import os
    path = Path(path or os.environ.get("C3_BUNDLE") or bundle_dir())
    key = str(path)
    if key not in _BUNDLE:
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        z = dict(np.load(path / "heads.npz", allow_pickle=False))
        heads = {n: hd.LinearHead.from_dict(z, n) for n in ("main", "primary", "secondary") if f"{n}_W" in z}
        posts = {lang: _post_from_json(p) for lang, p in json.loads((path / "post.json").read_text(encoding="utf-8")).items()}
        cfg = {"encoder": meta["encoder"], "paths": c3lib.load_config()["paths"]}
        tok, model, dev = em.load_encoder(cfg, device="cpu")
        spec = em.spec_for(cfg, tok, meta["W"])
        _BUNDLE[key] = {"meta": meta, "heads": heads, "posts": posts, "tok": tok, "model": model, "device": dev,
                        "spec": spec, "cfg": cfg}
    return _BUNDLE[key]


def predict_topics(texts: list[str], lang: str, bundle: Path | str | None = None) -> list[dict]:
    b = load_bundle(bundle)
    meta, spec = b["meta"], b["spec"]
    windows, doc_ptr = em.chunk_documents(b["tok"], list(texts), spec)
    emb = em.encode_windows(b["model"], b["device"], windows, spec, b["cfg"]["encoder"]["batch_size"],
                            b["tok"].pad_token_id) if windows else np.zeros((0, 384), np.float32)
    chunk_len = np.asarray([len(w) for w in windows], dtype=np.int32)
    if meta["aggregation"] == "E1":
        raw = hd.head_scores(b["heads"], agg.e1(emb, doc_ptr, chunk_len))
    else:
        raw = {n: agg.e2(P, doc_ptr, chunk_len) for n, P in hd.head_scores(b["heads"], emb).items()}
    which = lang if lang in b["posts"] else "pooled"
    post = b["posts"][which]
    res = th.apply_post(raw, post)
    C = th.calibrate_raw(raw, post)
    topics = c3lib.TOPICS
    out = []
    for i in range(len(texts)):
        labels = [topics[j] for j in np.argsort(-res["scores"][i]) if res["pred"][i, j]]
        if res["primary"][i] >= 0:
            prim = topics[res["primary"][i]]
            labels = [prim] + [l for l in labels if l != prim]
        else:
            prim = None
        row = {"probabilities": {t: float(res["scores"][i, j]) for j, t in enumerate(topics)},
               "primary_topic": prim, "labels": labels, "not_sure": prim is None,
               "model_version": meta["model_version"], "taxonomy_version": meta["taxonomy_version"],
               "encoder": f"{meta['encoder']['model_id']}@{meta['encoder']['revision']}",
               "calibration": which, "provisional": bool(meta.get("provisional", True))}
        if "secondary" in C:
            row["secondary_probabilities"] = {t: float(C["secondary"][i, j]) for j, t in enumerate(topics)}
        out.append(row)
    return out


def measure(n_words: int = 1500, repeats: int = 3, cfg_path: str | None = None) -> dict:
    """Load time, peak RAM, and time for a n_words transcript per language (from public test texts)."""
    import gc
    import threading

    import psutil
    proc = psutil.Process()
    peak = {"rss": proc.memory_info().rss}
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak["rss"] = max(peak["rss"], proc.memory_info().rss)
            time.sleep(0.05)

    th_ = threading.Thread(target=watch, daemon=True)
    th_.start()
    rss0 = proc.memory_info().rss
    t0 = time.time()
    cfg = c3lib.load_config(cfg_path)
    b = load_bundle(bundle_dir(cfg))
    load_s = time.time() - t0
    rss_loaded = proc.memory_info().rss
    df = c3lib.read_splits(cfg)
    res = {"n_words": n_words, "model_load_s": round(load_s, 2), "rss_before_gb": round(rss0 / 1e9, 3),
           "rss_after_load_gb": round(rss_loaded / 1e9, 3), "max_doc_tokens": b["spec"].max_doc_tokens,
           "W": b["meta"]["W"], "aggregation": b["meta"]["aggregation"], "per_language": {}}
    for lang in c3lib.LANGS:
        sub = c3lib.subset(df, lang, "test")
        ids = sub["item_id"].tolist()[:400]
        tx = c3lib.read_texts(cfg, ids)
        words: list[str] = []
        for i in ids:
            words.extend(tx[i].split())
            if len(words) >= n_words:
                break
        text = " ".join(words[:n_words])
        times = []
        for _ in range(repeats):
            t1 = time.time()
            out = predict_topics([text], lang, bundle_dir(cfg))
            times.append(time.time() - t1)
        n_tok = len(em.ck.token_ids(b["tok"], text, None))
        res["per_language"][lang] = {"seconds_median": round(float(np.median(times)), 2), "seconds_all": [round(t, 2) for t in times],
                                     "tokens_uncapped": n_tok, "primary": out[0]["primary_topic"]}
        gc.collect()
    stop.set()
    th_.join()
    res["peak_rss_gb"] = round(peak["rss"] / 1e9, 3)
    res["torch_threads"] = __import__("torch").get_num_threads()
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config whose <work>/models/selected bundle is used")
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--measure", action="store_true")
    args = ap.parse_args(argv)
    if args.measure:
        cfg = c3lib.load_config(args.config)
        res = measure(cfg_path=args.config)
        res["config_version"] = cfg["version"]
        c3lib.write_json(c3lib.HERE / "results" / cfg["version"] / "predict_resources.json", res)
        print(json.dumps(res, indent=1))
        return
    text = Path(args.text_file).read_text(encoding="utf-8")
    cfg = c3lib.load_config(args.config)
    print(json.dumps(predict_topics([text], args.lang, bundle_dir(cfg))[0], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
