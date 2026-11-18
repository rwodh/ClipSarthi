"""A7a section 6: the P3 primary-fold CNNs, retrained deterministically, checked against the frozen P3 output, and exported.

For sentiment (BanglaMUSE, ``banglamuse/primary_folds``) and topic (SIB-Fleurs, ``sib_fleurs_bn/primary_folds``): 5 folds x 3 seeds each,
trained with P3's own functions and settings (``p3_cnn``: inner split, vocabulary, maximum length, training, seeds, 4 CPU threads,
deterministic algorithms). **Stop condition:** with P3's own encoding (one text per recording, truncated), the recomputed seed-averaged
probabilities, the per-seed labels and the truncation flags must equal ``p3_cnn_seed_predictions.csv`` for every row of the two
primary runs (gold and every system), probabilities rounded to 4 decimals as in P3. Any difference stops A7.

The networks are written in the layout of an app model folder (``config.json``, ``vocab.json``, ``seed<seed>.pt``) to a git-ignored bundle,
so that the app's own ``nlp.bangla_classifier.load_model`` scores them unchanged. Only a manifest with SHA-256 hashes is committed.

    python -m research.m2.a7_export [--bundle scratch/a7_bundle]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from research.m2 import p3, p3_cnn

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "research" / "outputs" / "m2" / "a7"
MANIFEST = OUT_DIR / "fold_models_manifest.json"
FROZEN_CSV = p3.OUT / "p3_cnn_seed_predictions.csv"
BUNDLE = ROOT / "scratch" / "a7_bundle"
TASKS = {
    "sentiment": {"run": "banglamuse/primary_folds", "licence": "CC BY 4.0"},
    "topic": {"run": "sib_fleurs_bn/primary_folds", "licence": "CC BY-SA 4.0"},
}
Stop = p3_cnn.Stop


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_spec(name: str) -> dict:
    return next(r for r in p3.RUNS if r["name"] == name)


def train_folds(sentences: list[dict], run: dict, labels: list[str]) -> list[dict]:
    """The fold models of ``p3_cnn.cnn_fit_predict``, kept: one entry per fold with its vocabulary, maximum length and the three networks.
    Same functions, same order of operations, so the networks are the ones P3 trained."""
    fold_key, group_key, dataset = run["fold_key"], run["group_key"], run["dataset"]
    idx = {l: i for i, l in enumerate(labels)}
    texts = {s["sentence_id"]: p3.norm(s["reference"]) for s in sentences}
    out = []
    for fold in sorted({s[fold_key] for s in sentences}):
        train = [s for s in sentences if s[fold_key] != fold]
        inner, val, _ = p3_cnn.inner_split(train, group_key, dataset, run["name"], fold)
        inner_texts = [texts[s["sentence_id"]] for s in inner]
        vocab = p3_cnn.build_vocab(inner_texts)
        length = p3_cnn.max_length(inner_texts)
        tr_ids, tr_len, _ = p3_cnn.encode(inner_texts, vocab, length)
        va_ids, va_len, _ = p3_cnn.encode([texts[s["sentence_id"]] for s in val], vocab, length)
        tr_y, va_y = np.array([idx[s["label"]] for s in inner]), np.array([idx[s["label"]] for s in val])
        models = {}
        for seed in p3_cnn.SEEDS:
            res = p3_cnn.train_one(tr_ids, tr_len, tr_y, va_ids, va_len, va_y, len(vocab), len(labels), seed)
            models[seed] = {"model": res["model"], "best_epoch": res["best_epoch"], "val_macro_f1": round(res["val_macro_f1"], 4)}
        out.append({"fold": fold, "vocab": vocab, "max_length": length, "models": models, "inner_train_sentences": len(inner),
                    "validation_sentences": len(val)})
        print(f"  {run['name']} fold {fold}: L={length}, vocab {len(vocab)}, best epochs {[m['best_epoch'] for m in models.values()]}", flush=True)
    return out


def predict_texts(fold: dict, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(averaged probabilities, per-seed argmax labels, truncated flags) with P3's encoding: one text, truncated to the fold's maximum length."""
    ids, lens, trunc = p3_cnn.encode(texts, fold["vocab"], fold["max_length"])
    probs = [p3_cnn.predict_proba(m["model"], ids, lens) for m in fold["models"].values()]
    mean, _ = p3_cnn.average_argmax(probs)
    seeds = np.stack([p.argmax(1) for p in probs], axis=1)
    return mean, seeds, trunc


def frozen_rows(path: Path, dataset: str, run_tag: str) -> dict:
    """(recording_id, condition) -> the frozen row, for one primary run."""
    rows = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == dataset and r["run"] == run_tag:
                rows[(r["recording_id"], r["condition"])] = r
    return rows


def check_against_frozen(folds: list[dict], run: dict, labels: list[str], inputs: dict, hyps: dict, frozen: dict) -> dict:
    """Recompute every frozen row of the run with the retrained models and compare. Returns counts and the first differences."""
    sent_fold = {s["sentence_id"]: s[run["fold_key"]] for s in inputs["sentences"][run["dataset"]]}
    ref = {s["sentence_id"]: s["reference"] for s in inputs["sentences"][run["dataset"]]}
    recs = [r for r in inputs["reported"] if r["dataset"] == run["dataset"]]
    by_fold = {f["fold"]: f for f in folds}
    compared, bad = 0, []
    for fold_id, fold in by_fold.items():
        rr = [r for r in recs if sent_fold[r["sentence_id"]] == fold_id]
        conds = {"gold": [p3.norm(ref[r["sentence_id"]]) for r in rr]}
        for name, h in hyps.items():
            conds[name] = [p3.norm(h[r["recording_id"]]) for r in rr]
        for cond, texts in conds.items():
            mean, seeds, trunc = predict_texts(fold, texts)
            for r, m, sd, tr in zip(rr, mean, seeds, trunc):
                row = frozen.get((r["recording_id"], cond))
                if row is None:
                    bad.append({"recording_id": r["recording_id"], "condition": cond, "missing_in_frozen_file": True})
                    continue
                mine = {"seed_labels": "|".join(labels[i] for i in sd), "averaged_label": labels[int(np.argmax(m))],
                        "averaged_probs": ";".join(f"{p:.4f}" for p in m), "truncated": str(int(tr))}
                compared += 1
                diff = {k: (row[k], v) for k, v in mine.items() if row[k] != v}
                if diff:
                    bad.append({"recording_id": r["recording_id"], "condition": cond, **{k: list(v) for k, v in diff.items()}})
    expected = len(frozen)
    return {"rows_compared": compared, "rows_in_frozen_file": expected, "mismatches": len(bad), "first_mismatches": bad[:5],
            "identical": compared == expected and not bad}


def write_bundle(folds: list[dict], task: str, labels: list[str], run: dict, bundle: Path) -> list[dict]:
    """Each fold as an app-model folder: config.json, vocab.json and one .pt per seed. Returns the file hashes."""
    import torch

    files = []
    for fold in folds:
        d = bundle / task / f"fold{fold['fold']}"
        d.mkdir(parents=True, exist_ok=True)
        chars = [c for c, _ in sorted(fold["vocab"].items(), key=lambda kv: kv[1])]
        (d / "vocab.json").write_text(json.dumps({"pad": p3_cnn.PAD, "unk": p3_cnn.UNK, "chars": chars, "first_index": 2}, ensure_ascii=False), encoding="utf-8")
        cfg = {"status": "Experimental", "task": task, "dataset": run["dataset"], "labels": labels, "licence": TASKS[task]["licence"],
               "max_length": fold["max_length"], "vocab_size": len(chars), "seeds": list(p3_cnn.SEEDS), "p3_fold": fold["fold"],
               "p3_run": run["name"], "inner_train_sentences": fold["inner_train_sentences"], "validation_sentences": fold["validation_sentences"],
               "best_epochs": {str(s): m["best_epoch"] for s, m in fold["models"].items()}}
        (d / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        for seed, m in fold["models"].items():
            torch.save(m["model"].state_dict(), d / f"seed{seed}.pt")
        for p in sorted(d.iterdir()):
            files.append({"file": str(p.relative_to(bundle)).replace("\\", "/"), "sha256": sha256(p), "bytes": p.stat().st_size})
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bundle", default=str(BUNDLE))
    args = ap.parse_args(argv)
    t0 = time.time()
    settings = p3_cnn.set_cpu_determinism()
    hashes = p3.check_frozen_inputs()
    decision = json.loads(p3.PINNED["decision"][1].read_text(encoding="utf-8"))
    inputs = p3.load_inputs()
    reported_ids = {r["recording_id"] for r in inputs["reported"]}
    hyps = {}
    for s in p3.SYSTEMS:
        loaded = p3.load_system(s, decision, inputs["manifest"])
        p3.check_system_coverage(s["key"], loaded["hyp"], reported_ids)
        hyps[s["key"]] = loaded["hyp"]
    manifest = {"spec": "research/m2/A7_CALIBRATION.md section 6", "frozen_csv": str(FROZEN_CSV.relative_to(ROOT)).replace("\\", "/"),
                "frozen_csv_sha256": sha256(FROZEN_CSV), "settings": settings, "python": platform.python_version(), "tasks": {}}
    stop = None
    for task, spec in TASKS.items():
        run = run_spec(spec["run"])
        sentences = inputs["sentences"][run["dataset"]]
        labels = sorted({s["label"] for s in sentences})
        print(f"{task}: training {len(set(s[run['fold_key']] for s in sentences))} folds x {len(p3_cnn.SEEDS)} seeds ({run['name']})", flush=True)
        folds = train_folds(sentences, run, labels)
        frozen = frozen_rows(FROZEN_CSV, run["dataset"], run["run"])
        check = check_against_frozen(folds, run, labels, inputs, hyps, frozen)
        print(f"  frozen-CSV check: {check['rows_compared']} of {check['rows_in_frozen_file']} rows compared, {check['mismatches']} mismatches", flush=True)
        entry = {"run": run["name"], "labels": labels, "frozen_check": check,
                 "folds": [{"fold": f["fold"], "max_length": f["max_length"], "vocab_size": len(f["vocab"]),
                            "best_epochs": {str(s): m["best_epoch"] for s, m in f["models"].items()}} for f in folds]}
        if check["identical"]:
            entry["files"] = write_bundle(folds, task, labels, run, Path(args.bundle))
        else:
            stop = stop or f"{task}: the retrained models do not reproduce the frozen P3 rows ({check['mismatches']} differ)"
        manifest["tasks"][task] = entry
    manifest["seconds"] = round(time.time() - t0)
    manifest["stop"] = stop
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if stop:
        print(f"STOP (A7_CALIBRATION.md section 6): {stop}")
        return 2
    print(f"all frozen rows reproduced; {sum(len(t['files']) for t in manifest['tasks'].values())} bundle files; manifest {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
