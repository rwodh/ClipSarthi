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
    raw = agg.zero_empty(raw, doc_ptr)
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
    """Load time, peak RAM, and time for an n_words transcript per language.

    The texts (built from public test items) are prepared here; the measurement runs in a fresh
    child process that only loads the bundle and predicts, so its RAM figures are what the app
    would pay, not the cost of reading the split table.
    """
    import subprocess
    import sys
    import tempfile
    cfg = c3lib.load_config(cfg_path)
    df = c3lib.read_splits(cfg)
    texts = {}
    for lang in c3lib.LANGS:
        ids = c3lib.subset(df, lang, "test")["item_id"].tolist()[:400]
        tx = c3lib.read_texts(cfg, ids)
        words: list[str] = []
        for i in ids:
            words.extend(tx[i].split())
            if len(words) >= n_words:
                break
        texts[lang] = " ".join(words[:n_words])
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.json"
        job.write_text(json.dumps({"texts": texts, "bundle": str(bundle_dir(cfg)), "repeats": repeats}), encoding="utf-8")
        out = subprocess.run([sys.executable, "-m", "research.stage_c.predict", "--measure-child", str(job)],
                             cwd=c3lib.REPO, capture_output=True, text=True, check=True)
    res = json.loads(out.stdout.strip().splitlines()[-1])
    res["n_words"] = n_words
    return res


def _measure_child(job_path: str) -> dict:
    import threading

    import psutil
    import torch
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    proc = psutil.Process()
    peak = {"rss": proc.memory_info().rss}
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            peak["rss"] = max(peak["rss"], proc.memory_info().rss)
            time.sleep(0.02)

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    rss0 = proc.memory_info().rss
    t0 = time.time()
    b = load_bundle(job["bundle"])
    res = {"model_load_s": round(time.time() - t0, 2), "rss_before_load_gb": round(rss0 / 1e9, 3),
           "rss_after_load_gb": round(proc.memory_info().rss / 1e9, 3), "max_doc_tokens": b["spec"].max_doc_tokens,
           "W": b["meta"]["W"], "aggregation": b["meta"]["aggregation"], "objective": b["meta"]["objective"],
           "torch_threads": torch.get_num_threads(), "per_language": {}}
    for lang, text in job["texts"].items():
        times = []
        for _ in range(job["repeats"]):
            t1 = time.time()
            out = predict_topics([text], lang, job["bundle"])
            times.append(time.time() - t1)
        res["per_language"][lang] = {"seconds_median": round(float(np.median(times)), 2),
                                     "seconds_all": [round(x, 2) for x in times],
                                     "tokens_uncapped": len(em.ck.token_ids(b["tok"], text, None)),
                                     "primary": out[0]["primary_topic"], "labels": out[0]["labels"]}
    stop.set()
    t.join()
    res["peak_rss_gb"] = round(peak["rss"] / 1e9, 3)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config whose <work>/models/selected bundle is used")
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--measure-child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.measure_child:
        print(json.dumps(_measure_child(args.measure_child)))
        return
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
