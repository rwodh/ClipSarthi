"""Experimental app models for P3 amendment 2 (spec section 10.8). Run only after the CNN P3 outputs exist.

    python -m research.m2.p3_app

One final character-level CNN per dataset, trained on all gold sentences of that dataset (asr_dev included) with the
settings of spec 10.1 to 10.5, for a fixed number of epochs (the median best epoch of that dataset's 15 primary-fold
models in the P3 training log), three seeds. Saved under ``models/experimental/cnn_<dataset>/`` and labelled
Experimental. These models have no held-out test: P3's cross-validated numbers are the estimate of their quality.
No app code is changed by this module.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from research.m2 import m2_common as mc, p3, p3_cnn
from research.m2.p3_cnn import Stop

ROOT = Path(__file__).resolve().parents[2]
P3_OUT = ROOT / "research" / "outputs" / "m2" / "p3"
APP_ROOT = ROOT / "models" / "experimental"
MAX_PT_BYTES = 1_000_000                              # the owner's exception (10.9 (b)): each .pt under 1 MB

DATASETS = {
    p3.BM: {"dir": "cnn_banglamuse", "run": "banglamuse/primary_folds", "scope": "banglamuse_published", "task": "sentiment",
            "licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/"},
    p3.SIB: {"dir": "cnn_sib_fleurs_bn", "run": "sib_fleurs_bn/primary_folds", "scope": "sib_full", "task": "topic",
             "licence": "CC BY-SA 4.0", "licence_url": "https://creativecommons.org/licenses/by-sa/4.0/"},
}
CREDITS = [
    ("SIB-Fleurs `ben_Beng` (revision `cca3194c`)", "Schmidt et al., Fleurs-SLU (2025); built on FLEURS (Conneau et al., 2022, CC BY 4.0) and SIB-200",
     "CC BY-SA 4.0", p3.SIB),
    ("BanglaMUSE (Mendeley Data `5yb4jjzrx3`, v1)", "Nayeem et al. (2025)", "CC BY 4.0", p3.BM),
]


def median_best_epoch(log_rows: list[dict], run_name: str) -> int:
    """Spec 10.8: the median best epoch of the dataset's 15 primary-fold models (5 folds x 3 seeds)."""
    ep = [int(r["best_epoch"]) for r in log_rows if r["run"] == run_name]
    if len(ep) != 5 * len(p3_cnn.SEEDS):
        raise Stop(f"{run_name}: {len(ep)} trained models in the training log, expected {5 * len(p3_cnn.SEEDS)}")
    return int(round(float(np.median(ep))))


def text_hash(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(texts)).encode("utf-8")).hexdigest()


def check_pt_files(directory: Path) -> list[dict]:
    """The safety rule of 10.9 (b): a .pt file is allowed only at models/experimental/cnn_*/*.pt and under 1 MB."""
    out = []
    for f in sorted(Path(directory).glob("*.pt")):
        ok_path = f.parent.name.startswith("cnn_") and f.parent.parent.name == "experimental" and f.parent.parent.parent.name == "models"
        size = f.stat().st_size
        if not ok_path or size >= MAX_PT_BYTES:
            raise Stop(f"{f}: a .pt file must be at models/experimental/cnn_*/ and under 1 MB (size {size})")
        out.append({"file": f.name, "bytes": size})
    return out


def build_app_model(dataset: str, sentences: list[dict], epochs: int, out_dir: Path, credits_extra: dict, provenance: dict) -> dict:
    """Train three seeds on all ``sentences`` for ``epochs`` epochs and save them with vocab, config and README."""
    p3_cnn.require_torch()
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = sorted({s["label"] for s in sentences})
    idx = {l: i for i, l in enumerate(labels)}
    texts = [p3.norm(s["reference"]) for s in sentences]
    vocab = p3_cnn.build_vocab(texts)
    L = p3_cnn.max_length(texts)
    ids, lens, _ = p3_cnn.encode(texts, vocab, L)
    y = np.array([idx[s["label"]] for s in sentences])
    for seed in p3_cnn.SEEDS:
        model = p3_cnn.train_fixed(ids, lens, y, len(vocab), len(labels), seed, epochs)["model"]
        torch.save(model.state_dict(), out_dir / f"seed{seed}.pt")
    pt = check_pt_files(out_dir)
    chars = [c for c, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    (out_dir / "vocab.json").write_text(json.dumps({"pad": p3_cnn.PAD, "unk": p3_cnn.UNK, "chars": chars, "first_index": 2},
                                                   ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    cfg = {"status": "Experimental", "model_type": "character-level CNN (Kim-style), trained from scratch", "dataset": dataset,
           "task": DATASETS[dataset]["task"], "labels": labels, "licence": DATASETS[dataset]["licence"],
           "architecture": {"embedding": p3_cnn.EMBEDDING, "widths": list(p3_cnn.WIDTHS), "filters": p3_cnn.FILTERS,
                            "dropout": p3_cnn.DROPOUT, "pooling": "global max over valid positions"},
           "max_length": L, "vocab_size": len(vocab), "epochs": epochs, "epochs_rule": "median best epoch of the 15 primary-fold models of the P3 CNN run",
           "seeds": list(p3_cnn.SEEDS), "prediction": "average the softmax probabilities of the three seed models, then argmax",
           "input": "strict-view text: research.m2.m2_common.normalise(text, 'strict')",
           "optimiser": {"name": "Adam", "lr": p3_cnn.LEARNING_RATE, "batch_size": p3_cnn.BATCH_SIZE},
           "training_sentences": len(sentences), "asr_dev_sentences_included": sum(int(s.get("asr_dev", 0)) for s in sentences),
           "training_text_sha256": text_hash(texts),
           "trained_on": "all gold sentences of the dataset, asr_dev included; no held-out test",
           "versions": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
           "p3_spec_commit": p3.SPEC_COMMIT, "p3_amendment2_commit": p3.AMENDMENT2_COMMIT, "pt_files": pt, **provenance}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "README.md").write_text(render_readme(dataset, cfg, credits_extra), encoding="utf-8", newline="\n")
    return cfg


def render_readme(dataset: str, cfg: dict, extra: dict) -> str:
    d = DATASETS[dataset]
    L = [f"# **Experimental**: ClipSarthi character-level CNN for {d['task']} ({'BanglaMUSE' if dataset == p3.BM else 'SIB-Fleurs'})", "",
         "**Experimental.** This model is a research artefact of the ClipSarthi M2 study. It is not wired into the app, and it has not been evaluated "
         "on data it was not trained on. Do not use it for decisions about people.", "",
         "## What it is", "",
         f"- A small character-level CNN ({cfg['vocab_size']} characters, maximum length {cfg['max_length']}, labels: {', '.join(cfg['labels'])}), "
         "trained from scratch: no pretrained weights.",
         f"- Three seed models ({', '.join(f'`seed{s}.pt`' for s in cfg['seeds'])}); the prediction is the argmax of their averaged softmax probabilities.",
         "- Input: the text normalised with `research.m2.m2_common.normalise(text, \"strict\")` (normaliser v1.0.2).",
         f"- Trained on all {cfg['training_sentences']} gold sentences of the dataset for {cfg['epochs']} epochs "
         f"(the median best epoch of the cross-validation models). The {cfg['asr_dev_sentences_included']} `asr_dev` sentences are included. "
         "There is no held-out test set for this final model.", "",
         "## Expected quality", "",
         extra["quality"], "",
         "Source: `research/outputs/m2/p3/P3_REPORT.md` (T1 and T8) and the specification `research/m2/P3_SPEC.md`, section 10.", "",
         "## Licence", "",
         f"This model is released under **{d['licence']}** ({d['licence_url']}), the licence of the dataset it was trained on.", "",
         "## Data credits (both datasets of the study)", ""]
    for name, citation, lic, ds in CREDITS:
        mark = " **(the training data of this model)**" if ds == dataset else " (the other dataset of the same study; not used to train this model)"
        L.append(f"- {name}: {citation}; licence {lic}.{mark}")
    L += ["", "Training sentences are the datasets' transcripts. No audio is part of this model.", ""]
    return "\n".join(L)


def quality_line(dataset: str, t1_rows: list[dict], t8_rows: list[dict]) -> str:
    sc = DATASETS[dataset]["scope"]
    g = next(r for r in t1_rows if r["scope"] == sc and r["classifier"] == "cnn")
    ch = next(r for r in t1_rows if r["scope"] == sc and r["classifier"] == "char")
    s = next(r for r in t8_rows if r["row_type"] == "sanity" and r["scope"] == sc)
    verdict = "passed" if str(s["passed"]) == "True" else "FAILED"
    return (f"Cross-validated on gold text (P3, 5 folds, three seeds averaged), macro-F1 {float(g['macro_f1']):.3f} "
            f"[{float(g['macro_f1_lo']):.3f}, {float(g['macro_f1_hi']):.3f}] on {sc.replace('_', ' ')} "
            f"(char TF-IDF: {float(ch['macro_f1']):.3f}; majority-class accuracy {float(s['majority_accuracy']):.3f}). "
            f"Gold sanity check against the majority baseline: **{verdict}**. This is an estimate for the recipe, not a measurement of this exact model.")


def load_app_model(directory: Path):
    """Reload a saved app model; returns predict(texts) -> (labels, averaged probabilities). For tests and later use."""
    p3_cnn.require_torch()
    import torch

    d = Path(directory)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    chars = json.loads((d / "vocab.json").read_text(encoding="utf-8"))["chars"]
    vocab = {c: i + 2 for i, c in enumerate(chars)}
    models = []
    for seed in cfg["seeds"]:
        m = p3_cnn.CharCNN(len(vocab), len(cfg["labels"]))
        m.load_state_dict(torch.load(d / f"seed{seed}.pt", map_location="cpu", weights_only=True))
        m.eval()
        models.append(m)

    def predict(texts: list[str]):
        ids, lens, _ = p3_cnn.encode([p3.norm(t) for t in texts], vocab, cfg["max_length"])
        mean, am = p3_cnn.average_argmax([p3_cnn.predict_proba(m, ids, lens) for m in models])
        return [cfg["labels"][i] for i in am], mean
    return predict


def main() -> int:
    p3_cnn.set_cpu_determinism()
    log_path = P3_OUT / "p3_cnn_training_log.csv"
    if not log_path.exists():
        raise Stop("the CNN P3 outputs do not exist yet; the app models are trained only after them (spec 10.8)")
    with open(log_path, encoding="utf-8", newline="") as f:
        log = list(csv.DictReader(f))
    with open(P3_OUT / "p3_t1_gold.csv", encoding="utf-8", newline="") as f:
        t1 = list(csv.DictReader(f))
    with open(P3_OUT / "p3_t8_cnn_gold_sanity.csv", encoding="utf-8", newline="") as f:
        t8 = list(csv.DictReader(f))
    inputs = p3.load_inputs()
    t0 = time.perf_counter()
    for dataset, d in DATASETS.items():
        epochs = median_best_epoch(log, d["run"])
        cfg = build_app_model(dataset, inputs["sentences"][dataset], epochs, APP_ROOT / d["dir"],
                              {"quality": quality_line(dataset, t1, t8)}, {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"{dataset}: {cfg['training_sentences']} sentences, {epochs} epochs, L={cfg['max_length']}, vocab={cfg['vocab_size']}, "
              f"pt sizes {[p['bytes'] for p in cfg['pt_files']]}")
    print(f"app models written to {APP_ROOT} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Stop as e:
        print(f"STOP: {e}")
        raise SystemExit(2)
