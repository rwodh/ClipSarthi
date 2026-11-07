"""ASR benchmark CLI.

  python -m research.eval.asr_bench --n 200 --out DIR
  python -m research.eval.asr_bench compare DIR_A DIR_B

Each system runs in its own subprocess (clean peak RAM). Everything must run
with the offline environment variables set; a worker refuses to start otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

OFFLINE_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
SUBSETS = ("test-clean", "test-other")


# ------------------------------------------------------------------ worker
def _peak_ram_mb() -> float:
    import psutil

    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


def _cur_ram_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**20


def worker(system: str, audio_npz: str, meta_json: str, out_dir: str) -> None:
    import numpy as np

    for v in OFFLINE_VARS:
        if os.environ.get(v) != "1":
            sys.exit(f"refusing to run: {v} is not 1 (benchmark runs must be offline)")
    from research.eval.asr_backends import SYSTEMS, make_backend

    meta = json.loads(Path(meta_json).read_text(encoding="utf-8"))
    npz = np.load(audio_npz)
    backend = make_backend(system)

    ram_before_load = _cur_ram_mb()
    t0 = time.perf_counter()
    backend.load()
    load_s = time.perf_counter() - t0

    out_path = Path(out_dir) / f"hypotheses_{SYSTEMS[system]['name']}.jsonl"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for m in meta:
            audio = npz[m["utterance_id"]]
            t = time.perf_counter()
            res = backend.transcribe(audio)
            proc_s = time.perf_counter() - t
            rec = {
                "utterance_id": m["utterance_id"],
                "subset": m["subset"],
                "speaker_id": m["speaker_id"],
                "duration_s": m["duration_s"],
                "reference": m["reference"],
                "hypothesis": res["text"],
                "segments": res["segments"],
                "proc_s": proc_s,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    backend.close()
    Path(out_dir, f"worker_{system}.json").write_text(
        json.dumps({"load_s": load_s, "peak_ram_mb": _peak_ram_mb(), "ram_before_load_mb": ram_before_load}),
        encoding="utf-8",
    )


# ------------------------------------------------------------------ parent
def _versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for p in ("openai-whisper", "faster-whisper", "ctranslate2", "torch", "jiwer", "numpy"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def run(n: int, out: str) -> dict:
    import numpy as np

    from research.eval import data, metrics
    from research.eval.asr_backends import SYSTEMS, THREADS

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    per = n // len(SUBSETS)
    items = []
    for s in SUBSETS:
        items += data.load_subset(s, per)
    data.write_manifest(items, out_dir / "manifest.jsonl")

    results = {"n_per_subset": per, "threads": THREADS, "versions": _versions(), "systems": {}}
    with tempfile.TemporaryDirectory(prefix="clipsarthi_bench_") as tmp:
        npz = Path(tmp) / "audio.npz"
        np.savez(npz, **{i["utterance_id"]: i["audio"] for i in items})
        meta = Path(tmp) / "meta.json"
        meta.write_text(
            json.dumps([{k: v for k, v in i.items() if k != "audio"} for i in items]), encoding="utf-8"
        )
        del items
        for key, cfg in SYSTEMS.items():
            print(f"[{key}] {cfg['name']} ...", flush=True)
            cmd = [sys.executable, "-m", "research.eval.asr_bench", "worker",
                   "--system", key, "--audio", str(npz), "--meta", str(meta), "--out", str(out_dir)]
            subprocess.run(cmd, check=True, env=os.environ.copy())
            w = json.loads((out_dir / f"worker_{key}.json").read_text(encoding="utf-8"))
            (out_dir / f"worker_{key}.json").unlink()
            hyp_path = out_dir / f"hypotheses_{cfg['name']}.jsonl"
            recs = _read_jsonl(hyp_path)
            for r in recs:  # per-utterance WER, stored for later phases
                r["wer"] = metrics.pooled_wer_cer([r["reference"]], [r["hypothesis"]])["wer"]
            with hyp_path.open("w", encoding="utf-8", newline="\n") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            entry = {"name": cfg["name"], "load_s": w["load_s"], "peak_ram_mb": w["peak_ram_mb"],
                     "ram_before_load_mb": w["ram_before_load_mb"], "subsets": {}}
            for s in SUBSETS:
                rs = [r for r in recs if r["subset"] == s]
                m = metrics.pooled_wer_cer([r["reference"] for r in rs], [r["hypothesis"] for r in rs])
                m["rtf"] = metrics.rtf(sum(r["proc_s"] for r in rs), sum(r["duration_s"] for r in rs))
                m["n"] = len(rs)
                entry["subsets"][s] = m
            results["systems"][key] = entry
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(table(results))
    return results


def table(results: dict) -> str:
    lines = [
        f"threads={results['threads']}  n/subset={results['n_per_subset']}",
        "",
        "| system | subset | WER % | CER % | RTF | load s | peak RAM MB |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for e in results["systems"].values():
        for s, m in e["subsets"].items():
            lines.append(
                f"| {e['name']} | {s} | {100*m['wer']:.2f} | {100*m['cer']:.2f} | {m['rtf']:.3f} "
                f"| {e['load_s']:.2f} | {e['peak_ram_mb']:.0f} |"
            )
    return "\n".join(lines)


def compare(a: str, b: str) -> bool:
    ra = json.loads((Path(a) / "results.json").read_text(encoding="utf-8"))
    rb = json.loads((Path(b) / "results.json").read_text(encoding="utf-8"))
    ok = True
    for key, ea in ra["systems"].items():
        eb = rb["systems"][key]
        ha = {r["utterance_id"]: r["hypothesis"] for r in _read_jsonl(Path(a) / f"hypotheses_{ea['name']}.jsonl")}
        hb = {r["utterance_id"]: r["hypothesis"] for r in _read_jsonl(Path(b) / f"hypotheses_{eb['name']}.jsonl")}
        same_h = ha == hb
        same_m = all(
            ea["subsets"][s][k] == eb["subsets"][s][k]
            for s in ea["subsets"] for k in ("word_errors", "word_total", "char_errors", "char_total", "wer", "cer")
        )
        ok &= same_h and same_m
        print(f"{ea['name']}: hypotheses identical={same_h} ({len(ha)} utts), WER/CER identical={same_m}")
        for s in ea["subsets"]:  # timing is informational only
            print(f"   {s}: RTF {ea['subsets'][s]['rtf']:.3f} vs {eb['subsets'][s]['rtf']:.3f}")
        print(f"   load {ea['load_s']:.2f}s vs {eb['load_s']:.2f}s; peak RAM {ea['peak_ram_mb']:.0f} vs {eb['peak_ram_mb']:.0f} MB")
    print("RESULT:", "IDENTICAL" if ok else "DIFFERENT (G5)")
    return ok


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "worker":
        p = argparse.ArgumentParser()
        p.add_argument("--system", required=True)
        p.add_argument("--audio", required=True)
        p.add_argument("--meta", required=True)
        p.add_argument("--out", required=True)
        a = p.parse_args(argv[1:])
        worker(a.system, a.audio, a.meta, a.out)
    elif argv and argv[0] == "compare":
        p = argparse.ArgumentParser()
        p.add_argument("dir_a")
        p.add_argument("dir_b")
        a = p.parse_args(argv[1:])
        sys.exit(0 if compare(a.dir_a, a.dir_b) else 1)
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--n", type=int, default=200, help="total utterances (split evenly across subsets)")
        p.add_argument("--out", required=True)
        a = p.parse_args(argv)
        run(a.n, a.out)


if __name__ == "__main__":
    main()
