"""P2 full run, local side: quota gate, GPU-hour estimates, kernel builder, verification, scoring,
and the decoding-confirmation rule. Nothing here needs a GPU or a model.

    python -m research.m2.fullrun_local estimate
    python -m research.m2.fullrun_local quota-gate <tag>
    python -m research.m2.fullrun_local build-kernel <tag> --out DIR [--smoke]
    python -m research.m2.fullrun_local confirm  --results FILE --out DIR
    python -m research.m2.fullrun_local score --run TAG=DIR [--run ...] --out DIR
    python -m research.m2.fullrun_local env-compare DIR...

Scoring is the frozen ``m2_common`` only, through ``pilot.summarise`` and ``m2_common.utterance_errors``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from research.m2 import fullrun as fr, m2_common as mc, pilot, pilot_analysis

ROOT = Path(__file__).resolve().parents[2]
P1 = ROOT / "research" / "outputs" / "m2" / "p1"
P2 = ROOT / "research" / "outputs" / "m2" / "p2_pilot"
NOTEBOOK = ROOT / "research" / "m2" / "notebooks" / "03_full_run" / "03_asr_full.ipynb"
P2FULL = ROOT / "research" / "outputs" / "m2" / "p2_full"
DECISION_PATH = P2FULL / "confirmation" / "decoding_decision.json"
USERNAME = "rwoddh"
CODE_DATASET = f"{USERNAME}/clipsarthi-m2-p1"
NB01_KERNEL = f"{USERNAME}/clipsarthi-m2-01-data-freeze"

OVERHEAD_H = 0.25          # session start, model download, tar extraction, scoring: not decode time
QUOTA_MARGIN_H = 1.0       # the owner's rule: remaining hours must exceed the estimate plus this
BUDGET_FACTOR = 1.5        # a run that is 50 % slower than the estimate stops cleanly
CAP_EXTRA_S = 1200         # the kernel-level cap (-t) sits this far above the in-notebook budget
BOOT_DRAWS = 5000
BOOT_SEED = 20261118
PUBLISHED = {"banglamuse_strict_wer": {"openai/whisper-large-v3": 0.687,
                                       "arijitx/wav2vec2-xls-r-300m-bengali": 0.276}, "tolerance": 0.05}


# ============================================================ quota and estimates
def parse_quota(text: str) -> dict:
    """``kaggle quota`` output -> {"GPU": {"used": h, "remaining": h, "total": h, "refresh_at": iso}, ...}."""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(GPU|TPU)\s+([\d.]+)h\s+([\d.]+)h\s+([\d.]+)h\s+(\S+)\s*$", line.strip())
        if m:
            out[m.group(1)] = {"used": float(m.group(2)), "remaining": float(m.group(3)),
                               "total": float(m.group(4)), "refresh_at": m.group(5)}
    if "GPU" not in out:
        raise ValueError(f"no GPU row in the quota output: {text!r}")
    return out


def quota_gate(remaining_h: float, estimate_h: float, margin_h: float = QUOTA_MARGIN_H) -> dict:
    """The owner's rule: start only if the remaining hours exceed the estimate plus the margin."""
    need = estimate_h + margin_h
    return {"remaining_h": remaining_h, "estimate_h": round(estimate_h, 2), "margin_h": margin_h,
            "needed_h": round(need, 2), "go": remaining_h > need}


def kaggle_quota() -> dict:
    p = subprocess.run(["kaggle", "quota"], capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"kaggle quota failed: {p.stderr.strip()}")
    return parse_quota(p.stdout)


def load_decoding(path=None) -> dict | None:
    """model -> config from the confirmed decision, or None while nothing is confirmed."""
    p = Path(path or DECISION_PATH)
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["decoding"] if d.get("confirmed") is True else None


def load_manifest():
    return pilot.read_manifest(P1 / "manifest.csv")


def scope_of(tag: str, manifest=None) -> list[dict]:
    run = fr.RUNS[tag]
    return fr.scope_clips(manifest or load_manifest(), run["scope"], run["dataset"],
                          fr.read_ids(P2 / "pilot_clips.csv"), fr.read_ids(P1 / "excluded_over_30s.csv"))


def estimate_run(tag: str, rtf: dict, manifest=None, decoding: dict | None = None) -> dict:
    """Decode hours = sum of RTF(model, config, dataset) x audio hours(dataset); plus a fixed overhead.
    ``decoding``: the confirmed model -> config map (test scope); None uses the proposal."""
    plan = fr.plan_for(tag, decoding)
    clips = scope_of(tag, manifest)
    hours = collections.defaultdict(float)
    for c in clips:
        hours[c["dataset"]] += float(c["duration_s"]) / 3600
    per = {f"{m}|{cfg}": sum(rtf[(m, cfg, ds)] * h for ds, h in hours.items())
           for m, cfgs in plan.items() for cfg in cfgs}
    decode = sum(per.values())
    return {"tag": tag, "clips": len(clips), "audio_hours": {k: round(v, 3) for k, v in hours.items()},
            "decode_hours_by_config": {k: round(v, 3) for k, v in per.items()},
            "decode_hours": round(decode, 3), "overhead_hours": OVERHEAD_H,
            "estimate_hours": round(decode + OVERHEAD_H, 3),
            "time_budget_s": int((decode * BUDGET_FACTOR + OVERHEAD_H) * 3600)}


def pilot_rtf() -> dict:
    return pilot_analysis.rtf_by_dataset(pilot_analysis.load_jsonl(P2 / "pilot_results.jsonl"))


def push_cap_s(est: dict) -> int:
    return est["time_budget_s"] + CAP_EXTRA_S


# ================================================================== kernel builder
def kernel_title(tag: str, smoke: bool = False) -> str:
    return "ClipSarthi M2 03 " + tag.replace("_", " ") + (" smoke" if smoke else "")


def build_kernel(tag: str, out_dir, time_budget_s=None, smoke: bool = False, state_dataset: str | None = None,
                 interrupt_after: int | None = None) -> dict:
    """Write the notebook (settings rewritten) and kernel-metadata.json for one run tag."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and any(l.startswith("RUN_TAG = ") for l in c["source"]))
    sub = {"RUN_TAG": json.dumps(tag), "SMOKE": str(bool(smoke)),
           "TIME_BUDGET_S": "None" if time_budget_s is None else str(int(time_budget_s)),
           "STOP_AFTER_NEW": "None" if interrupt_after is None else str(int(interrupt_after))}
    seen = set()
    for i, line in enumerate(cell["source"]):
        for name, value in sub.items():
            m = re.match(rf"^{name} = (\S+)(\s*#.*)?$", line.rstrip("\n"))
            if m:
                tail = m.group(2) or ""
                cell["source"][i] = f"{name} = {value}{tail}\n"
                seen.add(name)
    if seen != set(sub):
        raise RuntimeError(f"settings not found in the notebook: {set(sub) - seen}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / NOTEBOOK.name).write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    slug = fr.kernel_slug(tag) + ("-smoke" if smoke else "")
    meta = {"id": f"{USERNAME}/{slug}", "title": kernel_title(tag, smoke), "code_file": NOTEBOOK.name,
            "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": not smoke, "enable_internet": True,
            "dataset_sources": [CODE_DATASET] + ([state_dataset] if state_dataset else []),
            "competition_sources": [], "kernel_sources": [NB01_KERNEL], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    return meta


# ==================================================================== verification
def verify_outputs(results: list[dict], tag: str, manifest=None, decoding: dict | None = None) -> dict:
    """Independent of the kernel's own claim: rebuild the expected keys from the manifest and the plan."""
    manifest = manifest or load_manifest()
    run = fr.RUNS[tag]
    clips = scope_of(tag, manifest)
    by_id = {r["recording_id"]: r for r in manifest}
    expected = fr.expected_keys(clips, fr.plan_for(tag, decoding))
    counts = collections.Counter((r["model"], r["config"], r["recording_id"]) for r in results)
    have = set(counts)
    problems = []
    for r in results:
        m = by_id.get(r["recording_id"])
        if m is None:
            problems.append(f"{r['recording_id']}: not in the manifest")
        elif r["dataset"] != m["dataset"] or abs(r["audio_seconds"] - float(m["duration_s"])) > 1e-6:
            problems.append(f"{r['recording_id']}: dataset or duration differs from the manifest")
        if not isinstance(r.get("hypothesis"), str):
            problems.append(f"{r['recording_id']}: hypothesis is not text")
        if not (r.get("seconds", -1) > 0):
            problems.append(f"{r['recording_id']}: no positive decoding time")
    out = {"tag": tag, "records": len(results), "expected": len(expected),
           "missing": sorted(expected - have), "unexpected": sorted(have - expected),
           "duplicates": sorted(k for k, c in counts.items() if c > 1), "problems": problems,
           "asr_dev_records": sum(1 for r in results if int(by_id[r["recording_id"]]["asr_dev"]) == 1
                                  and run["scope"] == "test"),
           "excluded_records": len({r["recording_id"] for r in results} & set(fr.read_ids(P1 / "excluded_over_30s.csv"))),
           "empty_hypotheses": sum(1 for r in results if not mc.normalise(r["hypothesis"], "strict"))}
    out["ok"] = not (out["missing"] or out["unexpected"] or out["duplicates"] or problems
                     or out["asr_dev_records"] or out["excluded_records"])
    return out


# ============================================================ bootstrap over groups
VIEWS = ("primary", "strict")


def per_recording_counts(refs_hyps: dict, view: str) -> dict:
    """recording_id -> error counts of one (reference, hypothesis) pair."""
    out = {}
    for rid, (ref, hyp) in refs_hyps.items():
        e = mc.utterance_errors(ref, hyp, view)
        out[rid] = np.array([e["word_sub"] + e["word_del"] + e["word_ins"], e["word_total"],
                             e["char_sub"] + e["char_del"] + e["char_ins"], e["char_total"],
                             e["grapheme_sub"] + e["grapheme_del"] + e["grapheme_ins"], e["grapheme_total"]], dtype=float)
    return out


def _group_matrix(counts: dict, group_of: dict, order: list[str]) -> np.ndarray:
    acc = {g: np.zeros(6) for g in order}
    for rid, v in counts.items():
        acc[group_of[rid]] += v
    return np.stack([acc[g] for g in order])


def rates(mat: np.ndarray) -> dict:
    s = mat.sum(0)
    return {"wer": float(s[0] / s[1]), "cer": float(s[2] / s[3]), "cer_grapheme": float(s[4] / s[5])}


def group_bootstrap(mat: np.ndarray, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> dict:
    """95 % percentile intervals of WER, CER, grapheme CER with whole sentence groups resampled."""
    rng = np.random.default_rng(seed)
    n = len(mat)
    idx = rng.integers(0, n, size=(draws, n))
    sums = mat[idx].sum(1)                                # draws x 6
    out = {}
    for name, (e, t) in {"wer": (0, 1), "cer": (2, 3), "cer_grapheme": (4, 5)}.items():
        v = np.sort(sums[:, e] / sums[:, t])
        out[name] = [float(v[int(0.025 * draws)]), float(v[int(0.975 * draws) - 1])]
    return out


def paired_group_bootstrap(mat_a: np.ndarray, mat_b: np.ndarray, draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> dict:
    """Pooled WER/CER of b minus a on the same groups. Negative: b is better."""
    rng = np.random.default_rng(seed)
    n = len(mat_a)
    idx = rng.integers(0, n, size=(draws, n))
    a, b = mat_a[idx].sum(1), mat_b[idx].sum(1)
    out = {}
    for name, (e, t) in {"wer": (0, 1), "cer": (2, 3)}.items():
        # the reference length is the same for both configs, so the denominator comes from a
        v = np.sort((b[:, e] - a[:, e]) / a[:, t])
        full = (mat_b[:, e].sum() - mat_a[:, e].sum()) / mat_a[:, t].sum()
        out[name] = {"difference": float(full), "ci95": [float(v[int(0.025 * draws)]), float(v[int(0.975 * draws) - 1])]}
    return out


def scoped_records(records: list[dict], manifest_by_id: dict) -> dict:
    """scope name -> records. Scopes as in pilot.summarise: all, each dataset, sib_fleurs_clean."""
    out = {"all": records}
    for ds in sorted({r["dataset"] for r in records}):
        out[ds] = [r for r in records if r["dataset"] == ds]
    clean = [r for r in records if r["dataset"] == fr.SIB and manifest_by_id[r["recording_id"]]["fleurs_split"] in ("dev", "test")]
    if clean:
        out[pilot.CLEAN_SCOPE] = clean
    return out


def score_with_intervals(results: list[dict], manifest: list[dict], draws: int = BOOT_DRAWS) -> dict:
    """(model, config, scope, view) -> pooled rates and 95 % group-bootstrap intervals."""
    by_id = {r["recording_id"]: r for r in manifest}
    group_of = {rid: r["group_id"] for rid, r in by_id.items()}
    out = {}
    by_cfg = collections.defaultdict(list)
    for r in results:
        by_cfg[(r["model"], r["config"])].append(r)
    for (model, cfg), recs in sorted(by_cfg.items()):
        for scope, rs in scoped_records(recs, by_id).items():
            pairs = {r["recording_id"]: (by_id[r["recording_id"]]["reference"], r["hypothesis"]) for r in rs}
            order = sorted({group_of[rid] for rid in pairs})
            for view in VIEWS:
                mat = _group_matrix(per_recording_counts(pairs, view), group_of, order)
                out[(model, cfg, scope, view)] = {"groups": len(order), "rates": rates(mat),
                                                  "ci95": group_bootstrap(mat, draws)}
    return out


# ==================================================== the decoding-confirmation rule
RULE = ("Written before the confirmation run; part 1 and 2 include the owner's addition of 17 November 2026, "
        "also made before any result was seen. Data: the 319 confirmation recordings (asr_dev, not pilot clips), "
        "strict-view pooled WER of beam5 minus greedy per Whisper-family model, 95 % percentile interval from "
        "5,000 resamples of whole sentence groups. (1) FINAL CHOICE: beam5 only if the whole interval is below "
        "zero; if the interval includes zero (or lies above it) the choice is greedy, which is cheaper and faster. "
        "(2) REVERSAL, which stops the run for the owner: the proposal was beam5 and the interval lies entirely "
        "above zero (greedy is significantly better), or the proposal was greedy (whisper-base) and the interval "
        "lies entirely below zero (beam5 is significantly better). A proposal of beam5 that becomes greedy "
        "because the interval includes zero is a change, reported, not a reversal. The sign of the point estimate, "
        "the by-dataset figures and the 369-recording pooled figure (pilot + confirmation) are reported and do not "
        "change the rule. XLS-R has one config and is not tested.")


def confirmation(results: list[dict], pilot_results: list[dict], manifest: list[dict], draws: int = BOOT_DRAWS) -> dict:
    by_id = {r["recording_id"]: r for r in manifest}
    group_of = {rid: r["group_id"] for rid, r in by_id.items()}
    out = {"rule": RULE, "draws": draws, "models": {}, "reversed": [], "changed_to_greedy": []}

    def diff(records_a, records_b, view="strict"):
        ids = sorted({r["recording_id"] for r in records_a} & {r["recording_id"] for r in records_b})
        pa = {r["recording_id"]: (by_id[r["recording_id"]]["reference"], r["hypothesis"]) for r in records_a if r["recording_id"] in ids}
        pb = {r["recording_id"]: (by_id[r["recording_id"]]["reference"], r["hypothesis"]) for r in records_b if r["recording_id"] in ids}
        order = sorted({group_of[i] for i in ids})
        ma = _group_matrix(per_recording_counts(pa, view), group_of, order)
        mb = _group_matrix(per_recording_counts(pb, view), group_of, order)
        d = paired_group_bootstrap(ma, mb, draws)
        d.update({"recordings": len(ids), "groups": len(order),
                  "wer_greedy": rates(ma)["wer"], "wer_beam5": rates(mb)["wer"]})
        return d

    for model in fr.WHISPER_IDS:
        sel = {c: [r for r in results if r["model"] == model and r["config"] == c] for c in ("greedy", "beam5")}
        proposed = fr.DECODING[model]
        entry = {"proposed": proposed, "confirmation": diff(sel["greedy"], sel["beam5"])}
        entry["by_dataset"] = {ds: diff([r for r in sel["greedy"] if r["dataset"] == ds],
                                        [r for r in sel["beam5"] if r["dataset"] == ds])
                               for ds in (fr.BM, fr.SIB)}
        pil = {c: [r for r in pilot_results if r["model"] == model and r["config"] == c] for c in ("greedy", "beam5")}
        entry["pilot_plus_confirmation"] = diff(pil["greedy"] + sel["greedy"], pil["beam5"] + sel["beam5"])
        w = entry["confirmation"]["wer"]
        lo, hi = w["ci95"]
        entry["final"] = "beam5" if hi < 0 else "greedy"
        entry["interval_includes_zero"] = bool(lo <= 0 <= hi)
        entry["point_estimate_favours"] = "beam5" if w["difference"] < 0 else "greedy" if w["difference"] > 0 else "neither"
        entry["reversed"] = bool((proposed == "beam5" and lo > 0) or (proposed == "greedy" and hi < 0))
        entry["changed_to_greedy"] = bool(proposed == "beam5" and entry["final"] == "greedy" and not entry["reversed"])
        if entry["reversed"]:
            out["reversed"].append(model)
        if entry["changed_to_greedy"]:
            out["changed_to_greedy"].append(model)
        out["models"][model] = entry
    out["final_decoding"] = {m: e["final"] for m, e in out["models"].items()}
    out["final_decoding"]["arijitx/wav2vec2-xls-r-300m-bengali"] = "ctc_greedy"
    out["confirmed"] = not out["reversed"]
    return out


def decision_record(conf: dict, results_sha256: str) -> dict:
    """The file the test-scope kernels check. Only written when nothing was reversed."""
    if not conf["confirmed"]:
        raise ValueError("a choice was reversed: no decision file is written")
    return {"confirmed": True, "confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "decoding": conf["final_decoding"], "proposal": fr.DECODING, "changed_to_greedy": conf["changed_to_greedy"],
            "rule": RULE, "confirmation_results_sha256": results_sha256}


# ======================================================================== reporting
def _pct(x) -> str:
    return f"{100 * x:.1f}"


def render_confirmation(conf: dict) -> str:
    L = ["# P2 decoding confirmation (319 `asr_dev` recordings)", "",
         "Not a reported result. " + conf["rule"], "",
         "WER points, strict view, beam5 minus greedy (negative: beam5 is better). Interval: 95 % percentile, whole sentence groups resampled.", "",
         "| Model | Proposed | Recordings (groups) | Greedy WER | Beam5 WER | Difference [95 % interval] | CER difference [95 %] | Pilot + confirmation | Final | Reversed |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, e in conf["models"].items():
        c, p = e["confirmation"], e["pilot_plus_confirmation"]
        L.append(f"| `{m}` | {e['proposed']} | {c['recordings']} ({c['groups']}) | {_pct(c['wer_greedy'])} | {_pct(c['wer_beam5'])} | "
                 f"{100 * c['wer']['difference']:+.1f} [{100 * c['wer']['ci95'][0]:+.1f}, {100 * c['wer']['ci95'][1]:+.1f}] | "
                 f"{100 * c['cer']['difference']:+.1f} [{100 * c['cer']['ci95'][0]:+.1f}, {100 * c['cer']['ci95'][1]:+.1f}] | "
                 f"{100 * p['wer']['difference']:+.1f} [{100 * p['wer']['ci95'][0]:+.1f}, {100 * p['wer']['ci95'][1]:+.1f}] ({p['recordings']}) | "
                 f"**{e['final']}**{' (changed)' if e['changed_to_greedy'] else ''} | **{'YES' if e['reversed'] else 'no'}** |")
    L += ["", "By dataset (information only; the rule uses the pooled figure):", "",
          "| Model | Dataset | Recordings | Greedy WER | Beam5 WER | Difference [95 %] |", "| --- | --- | --- | --- | --- | --- |"]
    for m, e in conf["models"].items():
        for ds, c in e["by_dataset"].items():
            L.append(f"| `{m}` | {ds} | {c['recordings']} | {_pct(c['wer_greedy'])} | {_pct(c['wer_beam5'])} | "
                     f"{100 * c['wer']['difference']:+.1f} [{100 * c['wer']['ci95'][0]:+.1f}, {100 * c['wer']['ci95'][1]:+.1f}] |")
    L += ["", f"**Outcome: {'no choice reversed' if conf['confirmed'] else 'REVERSED: ' + ', '.join(conf['reversed'])}"
          f"{'; changed to greedy by the interval rule: ' + ', '.join(conf['changed_to_greedy']) if conf['changed_to_greedy'] else ''}.**", ""]
    return "\n".join(L)


def render_test_report(tags: list[str], rows: list[dict], intervals: dict, verifications: dict, envs: dict,
                       replication: list[dict], quota_notes: list[str], title: str = "P2 full run, week 1: reported test set") -> str:
    L = [f"# {title}", "",
         "Scored with the frozen normaliser v1.0.2 (`m2_common`). Reported test set: every recording outside `asr_dev`, "
         "without the 8 SIB-Fleurs recordings over 30 s. WER and CER are percentages pooled over recordings; intervals are "
         "95 % percentile intervals with whole sentence groups resampled (5,000 draws). CER = code points; CER-g = grapheme "
         "clusters (secondary). `sib_fleurs_clean` = SIB-Fleurs recordings whose sentence is in FLEURS dev or test.", "",
         "## Integrity", "", "| Run | Records | Expected | Missing | Duplicated | Unexpected | `asr_dev` | Excluded | Empty hypotheses | OK |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, v in verifications.items():
        L.append(f"| {t} | {v['records']} | {v['expected']} | {len(v['missing'])} | {len(v['duplicates'])} | {len(v['unexpected'])} | "
                 f"{v['asr_dev_records']} | {v['excluded_records']} | {v['empty_hypotheses']} | {'yes' if v['ok'] else '**NO**'} |")
    L += ["", "## WER and CER, both views", "",
          "| Model | Config | Scope | n | Primary WER [95 %] | Primary CER | Strict WER [95 %] | Strict CER [95 %] | Strict CER-g |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        for scope, s in r["scopes"].items():
            p, t = intervals[(r["model"], r["config"], scope, "primary")], intervals[(r["model"], r["config"], scope, "strict")]
            L.append(f"| `{r['model']}` | {r['config']} | {scope} | {s['clips']:,} | {_pct(p['rates']['wer'])} "
                     f"[{_pct(p['ci95']['wer'][0])}, {_pct(p['ci95']['wer'][1])}] | {_pct(p['rates']['cer'])} | "
                     f"{_pct(t['rates']['wer'])} [{_pct(t['ci95']['wer'][0])}, {_pct(t['ci95']['wer'][1])}] | "
                     f"{_pct(t['rates']['cer'])} [{_pct(t['ci95']['cer'][0])}, {_pct(t['ci95']['cer'][1])}] | "
                     f"{_pct(t['rates']['cer_grapheme'])} |")
    L += ["", "## Speed, memory, script share (all recordings of the run)", "",
          "| Model | Config | Contamination | s/clip (mean, median) | RTF | Peak VRAM (GB) | Load (s) | Bengali % | Latin % | Other % |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        sh = r["scopes"]["all"]["script_share"]
        vram = f"{r['peak_vram_bytes'] / 1e9:.2f}" if r["peak_vram_bytes"] else "n/a"
        load = f"{r['load_seconds']:.1f}" if r["load_seconds"] else "n/a"
        L.append(f"| `{r['model']}` | {r['config']} | {r['contamination']} | {r['seconds_per_clip_mean']:.2f}, "
                 f"{r['seconds_per_clip_median']:.2f} | {r['real_time_factor']:.3f} | {vram} | {load} | "
                 f"{_pct(sh['bengali'])} | {_pct(sh['latin'])} | {_pct(sh['other'])} |")
    L += ["", "## Where the word errors come from (strict view, all recordings)", "",
          "| Model | Config | Substitutions % | Deletions % | Insertions % | WER % |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        s = r["scopes"]["all"]["strict"]
        n = s["word_total"] or 1
        L.append(f"| `{r['model']}` | {r['config']} | {_pct(s['word_sub'] / n)} | {_pct(s['word_del'] / n)} | "
                 f"{_pct(s['word_ins'] / n)} | {_pct(s['wer'])} |")
    L += ["", "## Number-parser log (primary view, all recordings)", "", "| Model | Config | References | Hypotheses |", "| --- | --- | --- | --- |"]
    for r in rows:
        p = r["scopes"]["all"]["primary"]
        L.append(f"| `{r['model']}` | {r['config']} | {pilot._num_log(p['ref_numbers'])} | {pilot._num_log(p['hyp_numbers'])} |")
    if replication:
        L += ["", "## BanglaMUSE replication check (strict view, reported test set)", "",
              f"Published WER, tolerance ±{PUBLISHED['tolerance']}. The check compares strict-view WER; grapheme CER is shown for the record.", "",
              "| Model | Published WER | Our strict WER [95 %] | Difference | Within tolerance | Our strict CER-g |", "| --- | --- | --- | --- | --- | --- |"]
        for x in replication:
            L.append(f"| `{x['model']}` | {x['published']:.3f} | {x['wer']:.3f} [{x['ci'][0]:.3f}, {x['ci'][1]:.3f}] | "
                     f"{x['wer'] - x['published']:+.3f} | {'yes' if x['within'] else '**no**'} | {x['cer_grapheme']:.3f} |")
    L += ["", "## Software and hardware, per kernel", "",
          "| Kernel | Python | torch | transformers | CUDA | GPU | Driver | OS | pip set (SHA-256, first 12) |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, e in envs.items():
        pk = e["packages"]
        L.append(f"| {t} | {e['python']} | {pk['torch']} | {pk['transformers']} | {e['torch_cuda']} | {e['gpu']} | {e['driver']} | "
                 f"{e['os']} | {(e.get('pip_freeze_sha256') or 'n/a')[:12]} |")
    L += [""] + quota_notes + [""]
    return "\n".join(L)


# ============================================================================= CLI
def _load_jsonl(path):
    return pilot_analysis.load_jsonl(path)


def _cmd_estimate(args) -> int:
    rtf, manifest, decoding = pilot_rtf(), load_manifest(), load_decoding()
    print("decoding:", "confirmed decision" if decoding else "proposal (nothing confirmed yet)")
    total = 0.0
    print(f"{'tag':20s} {'week':>4s} {'clips':>6s} {'decode h':>9s} {'estimate h':>10s} {'in-notebook budget':>19s} {'push cap -t':>12s}")
    for tag, run in fr.RUNS.items():
        e = estimate_run(tag, rtf, manifest, decoding)
        total += e["estimate_hours"] if run["week"] == 1 else 0
        print(f"{tag:20s} {run['week']:>4d} {e['clips']:>6d} {e['decode_hours']:>9.2f} {e['estimate_hours']:>10.2f} "
              f"{e['time_budget_s']:>17d} s {push_cap_s(e):>10d} s")
    print(f"week 1 total (estimates): {total:.2f} h")
    return 0


def _cmd_quota_gate(args) -> int:
    est = estimate_run(args.tag, pilot_rtf(), None, load_decoding())
    q = kaggle_quota()["GPU"]
    g = quota_gate(q["remaining"], est["estimate_hours"])
    print(json.dumps({"tag": args.tag, **g, "refresh_at": q["refresh_at"]}))
    return 0 if g["go"] else 1


def _cmd_build(args) -> int:
    est = estimate_run(args.tag, pilot_rtf(), None, load_decoding())
    meta = build_kernel(args.tag, args.out, est["time_budget_s"] if not args.smoke else None, args.smoke,
                        args.state_dataset, args.interrupt_after)
    print(json.dumps({"kernel": meta["id"], "estimate_hours": est["estimate_hours"], "time_budget_s": est["time_budget_s"],
                      "push": f"kaggle kernels push -p {args.out} -t {push_cap_s(est)}"}))
    return 0


def _cmd_confirm(args) -> int:
    manifest = load_manifest()
    results = _load_jsonl(args.results)
    ver = verify_outputs(results, "c1_confirm", manifest)
    if not ver["ok"]:
        print(json.dumps({k: (v if not isinstance(v, list) else v[:5]) for k, v in ver.items()}, default=str))
        return 2
    conf = confirmation(results, _load_jsonl(P2 / "pilot_results.jsonl"), manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "confirmation.json").write_text(json.dumps(conf, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "CONFIRMATION.md").write_text(render_confirmation(conf), encoding="utf-8", newline="\n")
    print(render_confirmation(conf))
    if conf["confirmed"]:
        sha = hashlib.sha256(Path(args.results).read_bytes()).hexdigest()
        (out / "decoding_decision.json").write_text(json.dumps(decision_record(conf, sha), indent=1) + "\n", encoding="utf-8")
        print("decoding_decision.json written")
        return 0
    print("REVERSED:", conf["reversed"], "(no decision file written)")
    return 3


def replication_rows(results: list[dict], manifest: list[dict], intervals: dict, decoding: dict | None = None) -> list[dict]:
    out = []
    for model, published in PUBLISHED["banglamuse_strict_wer"].items():
        cfg = (decoding or fr.DECODING)[model]
        key = (model, cfg, fr.BM, "strict")
        if key not in intervals or not any(r["model"] == model and r["dataset"] == fr.BM for r in results):
            continue
        v = intervals[key]
        out.append({"model": model, "published": published, "wer": v["rates"]["wer"], "ci": v["ci95"]["wer"],
                    "cer_grapheme": v["rates"]["cer_grapheme"],
                    "within": bool(abs(v["rates"]["wer"] - published) <= PUBLISHED["tolerance"])})
    return out


def _cmd_score(args) -> int:
    """Verify and score finished test-scope runs. ``--run tag=DIR`` per kernel output folder."""
    manifest, decoding = load_manifest(), load_decoding()
    runs = dict(x.split("=", 1) for x in args.run)
    results, meta, verifications, envs = [], [], {}, {}
    for tag, d in runs.items():
        d = Path(d)
        recs = _load_jsonl(d / fr.results_name(tag))
        verifications[tag] = verify_outputs(recs, tag, manifest, decoding)
        results += recs
        meta += _load_jsonl(d / fr.meta_name(tag))
        envs[tag] = json.loads((d / "environment.json").read_text(encoding="utf-8"))
    if not all(v["ok"] for v in verifications.values()):
        print(json.dumps({t: {k: (v if not isinstance(v, list) else v[:5]) for k, v in x.items()} for t, x in verifications.items()}, default=str))
        return 2
    specs = [s for s in pilot.MODELS if any(r["model"] == s["id"] for r in results)]
    rows = pilot.summarise(results, meta, manifest, specs)
    intervals = score_with_intervals(results, manifest)
    repl = replication_rows(results, manifest, intervals, decoding)
    report = render_test_report(list(runs), rows, intervals, verifications, envs, repl, args.note or [], args.title)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / args.name).write_text(report, encoding="utf-8", newline="\n")
    (out / args.summary).write_text(json.dumps(
        {"runs": list(runs), "rows": rows, "replication": repl, "verification": {t: {k: (v if not isinstance(v, list) else len(v)) for k, v in x.items()} for t, x in verifications.items()},
         "intervals": [{"model": k[0], "config": k[1], "scope": k[2], "view": k[3], **v} for k, v in intervals.items()]},
        ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(report)
    return 0


def _cmd_env_compare(args) -> int:
    envs = {Path(d).name: json.loads((Path(d) / "environment.json").read_text(encoding="utf-8")) for d in args.dirs}
    pilot_env = fr.from_pilot_environment(json.loads((P2 / "environment.json").read_text(encoding="utf-8")))
    labels = list(envs)
    flagged = False
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ch = fr.compare_environments(envs[a], envs[b])
            flagged |= bool(ch)
            print(f"{a} -> {b}:", "no change" if not ch else ch)
        ch = fr.compare_environments(pilot_env, envs[a], known_only=True)
        flagged |= bool(ch)
        print(f"pilot -> {a}:", "no change" if not ch else ch)
    return 1 if flagged else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("estimate").set_defaults(fn=_cmd_estimate)
    g = sp.add_parser("quota-gate")
    g.add_argument("tag", choices=sorted(fr.RUNS))
    g.set_defaults(fn=_cmd_quota_gate)
    b = sp.add_parser("build-kernel")
    b.add_argument("tag", choices=sorted(fr.RUNS))
    b.add_argument("--out", required=True)
    b.add_argument("--smoke", action="store_true")
    b.add_argument("--state-dataset", default=None)
    b.add_argument("--interrupt-after", type=int, default=None)
    b.set_defaults(fn=_cmd_build)
    c = sp.add_parser("confirm")
    c.add_argument("--results", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(fn=_cmd_confirm)
    sc = sp.add_parser("score")
    sc.add_argument("--run", action="append", required=True, help="tag=DIR with that kernel's output files")
    sc.add_argument("--out", required=True)
    sc.add_argument("--name", default="FULL_RUN_REPORT.md")
    sc.add_argument("--title", default="P2 full run, week 1: reported test set")
    sc.add_argument("--summary", default="summary_week1.json", help="name of the JSON summary written next to the report")
    sc.add_argument("--note", action="append")
    sc.set_defaults(fn=_cmd_score)
    e = sp.add_parser("env-compare")
    e.add_argument("dirs", nargs="+")
    e.set_defaults(fn=_cmd_env_compare)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
