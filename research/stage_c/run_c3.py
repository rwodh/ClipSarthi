"""One command for the C3/C4 provisional run: baselines + encoder heads, dev choices, report.

  python -m research.stage_c.run_c3                     public val as dev (PROVISIONAL), public test sanity
  python -m research.stage_c.run_c3 --dev c2 --gold c2_gold.csv
                                                        the same choices re-made on the C2 dev split
                                                        (gold + ASR dev items together, plan section 3);
                                                        the C2 test split is NOT scored
  python -m research.stage_c.run_c3 --dev c2 --gold c2_gold.csv --score-test
                                                        after FREEZE.md: the single test scoring

Steps (each cached, so a re-run only redoes what changed):
  1. splits (make_splits) if missing
  2. TF-IDF + LR per language (C chosen on dev), prior-only, legacy NB (English mapped subset)
  3. encoder: for every W with training embeddings in the cache (local or imported from Kaggle),
     dev/test embeddings (computed here if missing), heads for objectives A, B, D x E1, E2
  4. post-processing per language on dev: Platt / temperature + per-label thresholds + Not sure.
     Dev metrics use 2-fold out-of-fold post-processing (folds by bootstrap cluster), so the dev
     table is not scored on the data the thresholds were tuned on. The saved bundle is fitted on
     all of dev.
  5. evaluate dev (and, for --dev public only, the public test split as an engineering sanity check)
  6. provisional selection: the encoder config with the best mean over languages of dev macro-F1;
     bundle written to <work>/models/selected/ for predict.py
  7. report: research/stage_c/results/<dev name>.md and .json (small, committed)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

from research.stage_c import aggregate as agg
from research.stage_c import baselines as bl
from research.stage_c import c3lib
from research.stage_c import embed as em
from research.stage_c import evaluate as ev
from research.stage_c import heads as hd
from research.stage_c import thresholds as th

RESULTS = c3lib.HERE / "results"


def log(msg: str) -> None:
    print(f"[run_c3 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def folds_for(es: ev.EvalSet, seed: int) -> np.ndarray:
    return np.array([int(c3lib.unit_hash(seed, "fold", c) < 0.5) for c in es.cluster])


# ----------------------------------------------------------------------------- post per language

def post_by_language(raw: dict, es: ev.EvalSet, cfg: dict, crossfit: bool) -> tuple[dict, dict]:
    """Fit post per language on dev. Returns (dev predictions [out-of-fold if crossfit], posts)."""
    n = len(es.item_ids)
    out = {"scores": np.zeros((n, ev.K)), "pred": np.zeros((n, ev.K), bool), "primary": np.full(n, -1)}
    posts = {}
    folds = folds_for(es, cfg["seed"])
    gold = es.gold
    for lang in es.langs():
        m = es.lang == lang
        r = {k: v[m] for k, v in raw.items()}
        posts[lang] = th.fit_post(r, gold[m], cfg["post"])
        res = th.crossfit(r, gold[m], folds[m], cfg["post"]) if crossfit else th.apply_post(r, posts[lang])
        for k in out:
            out[k][m] = res[k]
    posts["pooled"] = th.fit_post(raw, gold, cfg["post"])
    out["scores_uncal"] = raw["main"] if "main" in raw else raw["primary"]
    return out, posts


def apply_posts(raw: dict, es: ev.EvalSet, posts: dict) -> dict:
    n = len(es.item_ids)
    out = {"scores": np.zeros((n, ev.K)), "pred": np.zeros((n, ev.K), bool), "primary": np.full(n, -1)}
    for lang in es.langs():
        m = es.lang == lang
        res = th.apply_post({k: v[m] for k, v in raw.items()}, posts.get(lang, posts["pooled"]))
        for k in out:
            out[k][m] = res[k]
    out["scores_uncal"] = raw["main"] if "main" in raw else raw["primary"]
    return out


def save_preds(cfg: dict, es: ev.EvalSet, name: str, p: dict) -> None:
    d = c3lib.work_dir(cfg) / "preds" / es.name
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", item_ids=np.asarray(es.item_ids, dtype=str),
                        **{k: np.asarray(v) for k, v in p.items() if k in ("scores", "pred", "primary", "scores_uncal")})


def posts_to_json(posts: dict) -> dict:
    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return o
    return conv(posts)


# ----------------------------------------------------------------------------- baselines

def model_lang(lang: str) -> str:
    """Per-language baseline used for an item: code-mixed (C2 only) uses the Bangla model, because
    the app's Bangla ASR writes Bengali script."""
    return lang if lang in c3lib.LANGS else "bn"


def run_baselines(cfg: dict, dev: ev.EvalSet, tests: list[ev.EvalSet]) -> dict:
    df = c3lib.read_splits(cfg)
    wd = c3lib.work_dir(cfg)
    logs = {"tfidf_lr": {}, "prior": {}}
    raw_dev = {"main": np.zeros((len(dev.item_ids), ev.K))}
    raw_tests = [{"main": np.zeros((len(t.item_ids), ev.K))} for t in tests]
    folds = folds_for(dev, cfg["seed"])
    needed = {model_lang(l) for es in [dev, *tests] for l in es.langs()}
    for lang in c3lib.LANGS:
        m = dev.lang == lang
        if lang not in needed or not m.any():
            continue
        tr = c3lib.subset(df, lang, "train")
        path = wd / "models" / f"tfidf_lr_{lang}.joblib"
        tr_hash = c3lib.sha256_text(cfg["splits"]["name"] + json.dumps(cfg["caps"], sort_keys=True))
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        if path.exists() and meta.get("train_key") == tr_hash and meta.get("dev") == dev.name:
            model = bl.load_tfidf(path)
            logs["tfidf_lr"][lang] = meta["log"]
            log(f"tfidf_lr {lang}: cached (C={model.C})")
        else:
            log(f"tfidf_lr {lang}: training on {len(tr):,} items")
            texts = c3lib.read_texts(cfg, tr["item_id"].tolist())
            model, lg = bl.train_tfidf(cfg, lang, [texts[i] for i in tr["item_id"]],
                                       c3lib.labels_to_matrix(tr["label_list"]),
                                       [dev.texts[i] for i in np.flatnonzero(m)], dev.gold[m], folds[m])
            bl.save_tfidf(model, path)
            c3lib.write_json(meta_path, {"train_key": tr_hash, "dev": dev.name, "log": lg})
            logs["tfidf_lr"][lang] = lg
            log(f"tfidf_lr {lang}: C={model.C}, {lg['seconds']}s")
        for es, rt in [(dev, raw_dev), *zip(tests, raw_tests)]:
            mt = np.array([model_lang(l) == lang for l in es.lang], dtype=bool)
            if mt.any():
                rt["main"][mt] = model.raw([es.texts[i] for i in np.flatnonzero(mt)])["main"]
        # prior-only, from the uncapped training split
        full_tr = df[(df["lang"] == lang) & (df["split"] == "train")]
        logs["prior"][lang] = bl.prior_predictions(full_tr["label_list"].tolist(), 1)["label_set"]
    # prior predictions per set
    for es in [dev, *tests]:
        n = len(es.item_ids)
        p = {"scores": np.zeros((n, ev.K)), "pred": np.zeros((n, ev.K), bool), "primary": np.full(n, -1)}
        for lang in es.langs():
            m = es.lang == lang
            full_tr = df[(df["lang"] == model_lang(lang)) & (df["split"] == "train")]
            pp = bl.prior_predictions(full_tr["label_list"].tolist(), int(m.sum()))
            for k in p:
                p[k][m] = pp[k]
        p["scores_uncal"] = p["scores"]
        save_preds(cfg, es, "prior", p)
    dev_pred, posts = post_by_language(raw_dev, dev, cfg, crossfit=True)
    save_preds(cfg, dev, "tfidf_lr", dev_pred)
    for t, rt in zip(tests, raw_tests):
        save_preds(cfg, t, "tfidf_lr", apply_posts(rt, t, posts))
    c3lib.write_json(wd / "models" / "tfidf_lr_post.json", posts_to_json(posts))
    return logs


# ----------------------------------------------------------------------------- encoder

def train_cache_path(cfg: dict, W: int) -> Path | None:
    """The training-set embedding cache for W, if present (computed locally or imported from Kaggle)."""
    ids, texts = em.set_items(cfg, "train")
    p = em.find_cache(cfg, "train", W, ids, texts)
    return p if p.exists() else None


def labels_for(cfg: dict, set_name: str, ids: list[str]) -> np.ndarray:
    df = c3lib.read_splits(cfg).set_index("item_id")
    return c3lib.labels_to_matrix(df.loc[ids, "label_list"].tolist())


def model_dir(cfg: dict, name: str) -> Path:
    return c3lib.work_dir(cfg) / "models" / name


def train_heads(cfg: dict, W: int, E: str, obj: str, train: dict, y: np.ndarray) -> dict:
    name = f"e5_{obj}_{E}_W{W}"
    path = model_dir(cfg, name) / "heads.npz"
    key = c3lib.sha256_text(json.dumps({"train_items": list(map(str, train["item_ids"][:5])), "n": len(train["item_ids"]),
                                        "chunks": int(len(train["emb"])), "heads": cfg["heads"], "seed": cfg["seed"]},
                                       sort_keys=True))
    if path.exists():
        z = dict(np.load(path, allow_pickle=False))
        if str(z.get("key")) == key:
            return {n: hd.LinearHead.from_dict(z, n) for n in ("main", "primary", "secondary") if f"{n}_W" in z}
    emb = train["emb"].astype(np.float32)
    if E == "E1":
        X = agg.e1(emb, train["doc_ptr"], train["chunk_len"])
        heads = hd.train_objective(obj, X, y, cfg["heads"], cfg["seed"])
    else:
        doc = agg.chunk_doc_index(train["doc_ptr"])
        w = agg.chunk_weights(train["doc_ptr"], train["chunk_len"])
        heads = hd.train_objective(obj, emb, y[doc], cfg["heads"], cfg["seed"], sample_weight=w)
    blob = {"key": np.asarray(key)}
    for n, h in heads.items():
        blob.update(h.to_dict(n))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **blob)
    c3lib.write_json(path.with_name("heads_info.json"), {n: h.info for n, h in heads.items()})
    return heads


def raw_scores(heads: dict, E: str, data: dict) -> dict:
    emb = data["emb"].astype(np.float32)
    if E == "E1":
        raw = hd.head_scores(heads, agg.e1(emb, data["doc_ptr"], data["chunk_len"]))
    else:
        raw = {n: agg.e2(P, data["doc_ptr"], data["chunk_len"]) for n, P in hd.head_scores(heads, emb).items()}
    return agg.zero_empty(raw, data["doc_ptr"])


def embeddings_for(cfg: dict, es: ev.EvalSet, W: int) -> dict:
    d = em.embed_texts(cfg, es.item_ids, es.texts, W, es.embed_set)
    if list(d["item_ids"]) != list(es.item_ids):
        raise ValueError("embedding cache order differs from the eval set")
    return d


def run_encoder(cfg: dict, dev: ev.EvalSet, tests: list[ev.EvalSet], only_w: list[int] | None) -> dict:
    status = {"windows": {}}
    wd = c3lib.work_dir(cfg)
    for W in only_w or cfg["encoder"]["windows"]:
        tp = train_cache_path(cfg, W)
        if tp is None:
            status["windows"][W] = "no training embeddings (run the Kaggle notebook, then kaggle_bundle --import)"
            log(f"W={W}: {status['windows'][W]}")
            continue
        train = em.load_cache(tp)
        y = labels_for(cfg, "train", list(train["item_ids"]))
        log(f"W={W}: train {len(train['item_ids']):,} docs / {len(train['emb']):,} chunks; embedding dev/test")
        dev_emb = embeddings_for(cfg, dev, W)
        test_embs = [embeddings_for(cfg, t, W) for t in tests]
        for E in cfg["heads"]["aggregations"]:
            for obj in cfg["heads"]["objectives"]:
                name = f"e5_{obj}_{E}_W{W}"
                t0 = time.time()
                heads = train_heads(cfg, W, E, obj, train, y)
                raw_dev = raw_scores(heads, E, dev_emb)
                dev_pred, posts = post_by_language(raw_dev, dev, cfg, crossfit=True)
                save_preds(cfg, dev, name, dev_pred)
                for t, te in zip(tests, test_embs):
                    save_preds(cfg, t, name, apply_posts(raw_scores(heads, E, te), t, posts))
                c3lib.write_json(model_dir(cfg, name) / f"post_{dev.name}.json", posts_to_json(posts))
                log(f"{name}: {time.time() - t0:.0f}s")
        status["windows"][W] = "done"
    return status


# ----------------------------------------------------------------------------- selection + bundle

def select(cfg: dict, dev_eval: dict, dev: ev.EvalSet) -> dict | None:
    rows = []
    for name in next(iter(dev_eval["languages"].values()))["models"]:
        if not name.startswith("e5_"):
            continue
        per = {l: r["models"][name]["macro_f1"] for l, r in dev_eval["languages"].items() if l in c3lib.LANGS}
        if any(v is None for v in per.values()):
            continue
        rows.append((float(np.mean(list(per.values()))), name, per))
    if not rows:
        return None
    rows.sort(key=lambda r: (-r[0], r[1]))
    score, name, per = rows[0]
    _, obj, E, w = name.split("_")
    sel = {"selected": name, "objective": obj, "aggregation": E, "W": int(w[1:]), "dev": dev.name,
           "rule": "max mean over languages (en, bn) of out-of-fold dev macro-F1", "mean_macro_f1": score,
           "per_language": per, "provisional": dev.name.startswith("public"),
           "ranking": [{"model": n, "mean": s, **p} for s, n, p in rows]}
    src = model_dir(cfg, name)
    dst = c3lib.work_dir(cfg) / "models" / "selected"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copy2(src / "heads.npz", dst / "heads.npz")
    shutil.copy2(src / f"post_{dev.name}.json", dst / "post.json")
    c3lib.write_json(dst / "meta.json", {
        "model_version": f"{cfg['version']}:{name}:{dev.name}", "taxonomy_version": c3lib.taxonomy_version(),
        "topics": c3lib.TOPICS, "encoder": cfg["encoder"], "objective": obj, "aggregation": E, "W": int(w[1:]),
        "dev": dev.name, "provisional": sel["provisional"], "config_version": cfg["version"]})
    return sel


# ----------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--dev", choices=["public", "c2"], default="public")
    ap.add_argument("--gold", default=None, help="C2 gold CSV (with --dev c2)")
    ap.add_argument("--condition", choices=["gold", "asr", "both"], default="both",
                    help="C2: which transcript the dev items are read from (plan: W chosen on gold + ASR together)")
    ap.add_argument("--windows", nargs="*", type=int, default=None)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-encoder", action="store_true")
    ap.add_argument("--score-test", action="store_true",
                    help="C2 only: also score the C2 test split (gold and ASR). Refused unless FREEZE.md exists")
    args = ap.parse_args(argv)
    cfg = c3lib.load_config(args.config)

    if not c3lib.splits_path(cfg).exists():
        from research.stage_c import make_splits
        make_splits.main([] if args.config is None else ["--config", args.config])

    if args.dev == "public":
        dev = ev.public_set(cfg, "val")
        tests = [ev.public_set(cfg, "test")]
    else:
        if not args.gold:
            ap.error("--dev c2 needs --gold")
        conds = ["gold", "asr"] if args.condition == "both" else [args.condition]
        parts = [ev.c2_set(args.gold, "dev", c) for c in conds]
        dev = parts[0] if len(parts) == 1 else concat_sets(parts, f"c2_dev_{args.condition}")
        tests = []                                       # C2 test is scored only after FREEZE.md
        if args.score_test:
            freeze = c3lib.HERE / "FREEZE.md"
            if not freeze.exists():
                ap.error("--score-test needs research/stage_c/FREEZE.md (PREREG section 11) committed first")
            tests = [ev.c2_set(args.gold, "test", c) for c in ("gold", "asr")]
            log(f"scoring the C2 test split once, frozen per {freeze.name}")
    log(f"dev = {dev.name}: {len(dev.item_ids):,} items {dict(zip(*np.unique(dev.lang, return_counts=True)))}")

    run = {"config_version": cfg["version"], "dev": dev.name, "dev_info": dev.info}
    if not args.skip_baselines:
        run["baselines"] = run_baselines(cfg, dev, tests)
    if not args.skip_encoder:
        run["encoder"] = run_encoder(cfg, dev, tests, args.windows)

    dev_eval = {"set": dev.name, "info": dev.info,
                "languages": {l: ev.evaluate_language(dev, l, ev.load_preds(c3lib.work_dir(cfg) / "preds" / dev.name, dev),
                                                      cfg, "tfidf_lr") for l in dev.langs()}}
    if any(l == "en" for l in dev.langs()) and dev.texts is not None:
        dev_eval["legacy_nb"] = legacy_check(cfg, dev)
    run["selection"] = select(cfg, dev_eval, dev)
    test_evals = {t.name: {"set": t.name, "info": t.info,
                           "languages": {l: ev.evaluate_language(t, l, ev.load_preds(c3lib.work_dir(cfg) / "preds" / t.name, t),
                                                                 cfg, "tfidf_lr") for l in t.langs()}} for t in tests}
    from research.stage_c import report
    report.write(cfg, run, dev_eval, test_evals)
    log("done")


def concat_sets(parts: list[ev.EvalSet], name: str) -> ev.EvalSet:
    return ev.EvalSet(name, [f"{p.name}:{i}" for p in parts for i in p.item_ids], np.concatenate([p.lang for p in parts]),
                      np.concatenate([p.Y for p in parts]), np.concatenate([p.other for p in parts]),
                      np.concatenate([p.cluster for p in parts]), [t for p in parts for t in p.texts],
                      embed_set=name, info={"parts": [p.info for p in parts]})


def legacy_check(cfg: dict, dev: ev.EvalSet) -> dict:
    mask = ev.legacy_subset(dev)
    texts = [dev.texts[i] for i in np.flatnonzero(mask)]
    legacy = bl.legacy_nb_predict(texts)
    preds = ev.load_preds(c3lib.work_dir(cfg) / "preds" / dev.name, dev)
    cands = {n: p["scores"][mask].argmax(1) for n, p in preds.items() if n == "tfidf_lr" or n.startswith("e5_")}
    return ev.legacy_comparison(dev, legacy, cands, cfg)


if __name__ == "__main__":
    main()
