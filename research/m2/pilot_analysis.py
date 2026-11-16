"""Decoding-setting comparison and GPU-hour estimate from the pilot results (asr_dev clips only).

    python -m research.m2.pilot_analysis

Reads research/outputs/m2/p2_pilot/{pilot_results.jsonl, pilot_model_meta.jsonl} and the P1 manifest;
writes research/outputs/m2/p2_pilot/decoding_comparison.json. Scoring is the frozen m2_common
(``utterance_errors``); nothing here touches a reported test set.

The bootstrap resamples clips with replacement. In the pilot draw every clip is its own sentence
group, so a clip resample is a group resample.
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

from research.m2 import m2_common as mc, pilot

ROOT = Path(__file__).resolve().parents[2]
P2 = ROOT / "research" / "outputs" / "m2" / "p2_pilot"
P1 = ROOT / "research" / "outputs" / "m2" / "p1"
BOOT_SEED = 20261117
DRAWS = 5000


def load_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _clip_counts(ref: str, hyp: str, view: str) -> dict:
    e = mc.utterance_errors(ref, hyp, view)
    return {"w_err": e["word_sub"] + e["word_del"] + e["word_ins"], "w_tot": e["word_total"],
            "c_err": e["char_sub"] + e["char_del"] + e["char_ins"], "c_tot": e["char_total"]}


def paired_bootstrap(results: list[dict], manifest: list[dict], model: str, config_a: str, config_b: str,
                     view: str = "strict", draws: int = DRAWS, seed: int = BOOT_SEED) -> dict:
    """Pooled WER and CER of config_b minus config_a on the same clips, with a 95 % percentile
    interval over clip resamples. A negative value means config_b is better."""
    ref = {r["recording_id"]: r["reference"] for r in manifest}
    by = {c: {r["recording_id"]: r for r in results if r["model"] == model and r["config"] == c}
          for c in (config_a, config_b)}
    ids = sorted(set(by[config_a]) & set(by[config_b]))
    if not ids:
        raise ValueError(f"no common clips for {model}: {config_a} / {config_b}")
    a = {i: _clip_counts(ref[i], by[config_a][i]["hypothesis"], view) for i in ids}
    b = {i: _clip_counts(ref[i], by[config_b][i]["hypothesis"], view) for i in ids}

    def diff(sample, key):
        tot = sum(a[i][key[0] + "_tot"] for i in sample)
        return (sum(b[i][key] for i in sample) - sum(a[i][key] for i in sample)) / tot

    rng = random.Random(seed)
    out = {"model": model, "a": config_a, "b": config_b, "view": view, "clips": len(ids), "draws": draws}
    for name, key in (("wer", "w_err"), ("cer", "c_err")):
        stats = sorted(diff([rng.choice(ids) for _ in ids], key) for _ in range(draws))
        out[name] = {"difference": diff(ids, key), "ci95": [stats[int(0.025 * draws)], stats[int(0.975 * draws) - 1]]}
    return out


def rtf_by_dataset(results: list[dict]) -> dict:
    """(model, config, dataset) -> decode seconds / audio seconds, batch size 1."""
    acc = collections.defaultdict(lambda: [0.0, 0.0])
    for r in results:
        k = (r["model"], r["config"], r["dataset"])
        acc[k][0] += r["seconds"]
        acc[k][1] += r["audio_seconds"]
    return {k: s / a for k, (s, a) in acc.items()}


def audio_hours(manifest: list[dict], excluded_ids=(), asr_dev: int = 0) -> dict:
    """Hours of audio per dataset: the reported set (asr_dev == 0, minus excluded) or asr_dev itself."""
    out = collections.defaultdict(float)
    for r in manifest:
        if int(r["asr_dev"]) == asr_dev and r["recording_id"] not in set(excluded_ids):
            out[r["dataset"]] += float(r["duration_s"]) / 3600
    return dict(out)


def estimate_hours(rtf: dict, hours: dict, plan: list[tuple]) -> dict:
    """Decode hours for a plan of (model, config) pairs: sum of RTF(dataset) x audio hours(dataset)."""
    per = {f"{m}|{c}": sum(rtf[(m, c, ds)] * h for ds, h in hours.items()) for m, c in plan}
    return {"per_model_config": per, "total_decode_hours": sum(per.values())}


def main() -> int:
    results = load_jsonl(P2 / "pilot_results.jsonl")
    manifest = pilot.read_manifest(P1 / "manifest.csv")
    excluded = [r["recording_id"] for r in pilot.read_manifest(P1 / "excluded_over_30s.csv")]
    whisper = [m["id"] for m in pilot.MODELS if m["family"] == "whisper"]
    rtf = rtf_by_dataset(results)
    reported, dev = audio_hours(manifest, excluded, 0), audio_hours(manifest, excluded, 1)
    all_pairs = [(m["id"], c) for m in pilot.MODELS for c in m["configs"]]
    option_greedy = [(m["id"], "ctc_greedy" if m["family"] == "ctc" else "greedy") for m in pilot.MODELS]
    option_beam = [(m["id"], "ctc_greedy" if m["family"] == "ctc" else
                    "greedy" if m["id"] == "openai/whisper-base" else "beam5") for m in pilot.MODELS]
    out = {
        "note": "asr_dev pilot clips only; scoring by the frozen m2_common; batch size 1 on one Tesla T4",
        "beam5_minus_greedy": [paired_bootstrap(results, manifest, m, "greedy", "beam5") for m in whisper],
        "rtf": {f"{m}|{c}|{ds}": v for (m, c, ds), v in sorted(rtf.items())},
        "audio_hours": {"reported_test_set": reported, "asr_dev_all": dev,
                        "excluded_over_30s": len(excluded)},
        "estimates": {
            "full_run_all_greedy": estimate_hours(rtf, reported, option_greedy),
            "full_run_proposed": estimate_hours(rtf, reported, option_beam),
            "full_run_both_configs_everywhere": estimate_hours(rtf, reported, all_pairs),
            "asr_dev_confirmation_all_configs": estimate_hours(rtf, dev, all_pairs),
        },
    }
    (P2 / "decoding_comparison.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in out["beam5_minus_greedy"]:
        print(f"{r['model']:40s} WER {100 * r['wer']['difference']:+.1f} "
              f"[{100 * r['wer']['ci95'][0]:+.1f}, {100 * r['wer']['ci95'][1]:+.1f}]")
    for k, v in out["estimates"].items():
        print(f"{k:38s} {v['total_decode_hours']:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
