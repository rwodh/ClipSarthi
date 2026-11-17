"""P3 amendment 3 (P3_SPEC.md section 11): the CNN with the epoch cap raised from 30 to 60.

POST-HOC, AFTER SEEING CNN RESULTS, EXPLORATORY ONLY. Every other CNN setting is that of amendment 2 (section 10) and the
early stopping patience is unchanged. The run writes a separate exploratory table into ``x2_cap60/`` and touches no file of
the primary P3. It repeats the primary cap-30 run in the same process and stops if that run does not reproduce the
committed ``p3_predictions.csv`` CNN columns exactly. The app models are not changed.

    python -m research.m2.p3_x2 [--systems week1|all]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from research.m2 import gold_gate as gg, p3, p3_output as po
from research.m2.p3 import Stop

CAP = 60
PRIMARY_CAP = p3.p3_cnn.MAX_EPOCHS
OUT = p3.OUT / "x2_cap60"
LABEL = "post-hoc, after seeing CNN results"
FILES = ["p3_x2_cnn_cap60.csv", "p3_x2_cnn_cap60_training_log.csv", "P3_X2_CAP60.md"]


def _flags() -> dict:
    return {"exploratory": True, "label": LABEL}


def _gold_draws(res: dict, scope: str) -> np.ndarray:
    return res["scores"][scope]["gold|cnn"]["d_macro7"]


def _drop_draws(res: dict, scope: str, system: str) -> np.ndarray:
    sco = res["scores"][scope]
    return sco["gold|cnn"]["d_macro7"] - sco[f"{system}|cnn"]["d_macro7"]


def check_primary_reproduced(res30: dict, predictions_csv: Path = p3.OUT / "p3_predictions.csv") -> int:
    """The cap-30 CNN of this process must equal the committed primary predictions, recording by recording.
    Returns the number of recordings compared. Raises Stop on any difference."""
    with open(predictions_csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    runs = {(r["dataset"], r["run"]): r["name"] for r in p3.RUNS}
    keys = [s["key"] for s in res30["systems"]]
    header = rows[0].keys()
    missing = [k for k in keys if f"{k}_cnn" not in header]
    if missing:
        raise Stop(f"the committed p3_predictions.csv has no CNN column for {missing}: nothing to compare the cap-30 run with")
    bad = 0
    for r in rows:
        gold, asr = res30["preds"][runs[(r["dataset"], r["run"])]]
        if gold["cnn"][r["sentence_id"]] != r["gold_cnn"]:
            bad += 1
        for k in keys:
            if asr["cnn"][k][r["recording_id"]] != r[f"{k}_cnn"]:
                bad += 1
    if bad:
        raise Stop(f"the cap-30 CNN of this run differs from the primary p3_predictions.csv in {bad} predictions: "
                   "the primary numbers are not reproduced, so the comparison is not against the reported numbers")
    return len(rows)


def gold_rows(res30: dict, res60: dict) -> list[dict]:
    rows = []
    for sc in p3.SCOPES:
        a, b = res30["scores"][sc["id"]]["gold|cnn"], res60["scores"][sc["id"]]["gold|cnn"]
        d = gg.ci(_gold_draws(res60, sc["id"]) - _gold_draws(res30, sc["id"]))
        rows.append({"row_type": "gold", "scope": sc["id"], "dataset": po.SCOPE_DATASET[sc["id"]],
                     "gold_macro_f1_cap30": po.r4(a["macro7"]), "gold_cap30_lo": gg.ci(a["d_macro7"])[0], "gold_cap30_hi": gg.ci(a["d_macro7"])[1],
                     "gold_macro_f1_cap60": po.r4(b["macro7"]), "gold_cap60_lo": gg.ci(b["d_macro7"])[0], "gold_cap60_hi": gg.ci(b["d_macro7"])[1],
                     "gold_cap60_minus_cap30": po.r4(b["macro7"] - a["macro7"]), "diff_lo": d[0], "diff_hi": d[1],
                     "char_gold_macro_f1": po.r4(res60["scores"][sc["id"]]["gold|char"]["macro7"]), **_flags()})
    return rows


def drop_rows(res30: dict, res60: dict, v60: dict) -> list[dict]:
    rows = []
    for sc in p3.SCOPES:
        sid = sc["id"]
        s30, s60 = res30["scores"][sid], res60["scores"][sid]
        for s in po.ordered(res60["systems"]):
            k = s["key"]
            d30, d60 = p3.drop_stats(s30, k, "cnn"), p3.drop_stats(s60, k, "cnn")
            diff = gg.ci(_drop_draws(res60, sid, k) - _drop_draws(res30, sid, k))
            c = p3.kind_diff_stats(s60, k, "cnn", "char")
            rows.append({"row_type": "drop", "scope": sid, "dataset": po.SCOPE_DATASET[sid], "system": k, "role": s["role"],
                         "in_fit_and_rank": s["role"] != "failure_floor",
                         "drop_char": po.r4(p3.drop_stats(s60, k, "char")["drop"]),
                         "drop_cnn_cap30": po.r4(d30["drop"]), "drop_cap30_lo": d30["drop_ci"][0], "drop_cap30_hi": d30["drop_ci"][1],
                         "drop_cnn_cap60": po.r4(d60["drop"]), "drop_cap60_lo": d60["drop_ci"][0], "drop_cap60_hi": d60["drop_ci"][1],
                         "drop_cap60_minus_cap30": po.r4(d60["drop"] - d30["drop"]), "diff_lo": diff[0], "diff_hi": diff[1],
                         "cap60_changes_drop": bool(diff[0] > 0 or diff[1] < 0),
                         "cnn60_minus_char": po.r4(c["diff"]), "cnn60_minus_char_lo": c["ci"][0], "cnn60_minus_char_hi": c["ci"][1],
                         "gold_sanity_cap60": "passed" if v60[po.SCOPE_DATASET[sid]]["passed"] else po.SANITY_FAILED, **_flags()})
    return rows


def sanity_rows(res30: dict, res60: dict, v30: dict, v60: dict) -> list[dict]:
    t30 = {r["scope"]: r for r in po.table_t8(res30, v30) if r["row_type"] == "sanity"}
    t60 = {r["scope"]: r for r in po.table_t8(res60, v60) if r["row_type"] == "sanity"}
    rows = []
    for sc in p3.SCOPES:
        ds = po.SCOPE_DATASET[sc["id"]]
        a, b = t30[sc["id"]], t60[sc["id"]]
        log30 = res30["cnn_extra"][sc["run"]]["log"]
        log60 = res60["cnn_extra"][sc["run"]]["log"]
        rows.append({"row_type": "sanity", "scope": sc["id"], "dataset": ds, "decided_on": sc["id"] == po.SANITY_SCOPE[ds],
                     "cnn_gold_macro_f1_cap60": b["cnn_gold_macro_f1"], "cnn_lo": b["cnn_lo"], "cnn_hi": b["cnn_hi"],
                     "majority_accuracy": b["majority_accuracy"], "majority_lo": b["majority_lo"], "majority_hi": b["majority_hi"],
                     "passed_cap60": bool(v60[ds]["passed"]), "passed_cap30": bool(v30[ds]["passed"]),
                     "per_seed_gold_macro_f1_cap30": a["per_seed_gold_macro_f1"], "per_seed_gold_macro_f1_cap60": b["per_seed_gold_macro_f1"],
                     "median_best_epoch_cap30": a["median_best_epoch"], "median_best_epoch_cap60": b["median_best_epoch"],
                     "models": len(log60),
                     "models_ran_to_cap30": sum(1 for m in log30 if m["epochs_run"] == PRIMARY_CAP),
                     "models_ran_to_cap60": sum(1 for m in log60 if m["epochs_run"] == CAP),
                     "models_cap60_best_epoch_above_30": sum(1 for m in log60 if m["best_epoch"] > PRIMARY_CAP),
                     "training_seconds_cap60": b["training_seconds"], **_flags()})
    return rows


def log_rows(res60: dict) -> list[dict]:
    return [{**r, "max_epochs": CAP, "ran_to_cap": r["epochs_run"] == CAP, **_flags()} for r in po.cnn_log_rows(res60)]


def render(rows: dict, meta: dict) -> str:
    L = ["# P3 exploratory run X2: CNN with the epoch cap raised from 30 to 60", "",
         f"**{LABEL}. Exploratory. Not a result of P3, never used in the conclusions.** Written down in `P3_SPEC.md` section 11 (amendment 3, "
         "18 November 2026) before any cap-60 number existed. The primary CNN (cap 30) is unchanged in every primary table, in rho and in the app models.", "",
         "Every setting is that of amendment 2 (section 10) except the cap on the number of epochs (60); early stopping patience is still 5. "
         f"Systems: {', '.join(meta['systems'])}. Paired 95 % sentence-group bootstrap, {meta['n_boot']:,} draws, seed {meta['seed']}, the same draws as the primary P3.", "",
         f"Check passed: the cap-30 CNN of this run reproduced the committed primary predictions exactly ({meta['primary_compared']:,} recordings). "
         f"Retrained model bit-identical: {meta['retrain_identical']}. Runtime of both runs: {meta['runtime_s'] / 60:.1f} min; projected cap-60 CNN time after the first trainings "
         f"{meta['projection_minutes']} min against the 60-minute guard.", "",
         "A difference is only looked at when its interval excludes zero. No cap is chosen from this table.", "",
         "## X2a. Gold-text CNN macro-F1 and the gold sanity check (section 10.6 rule, applied to cap 60)", ""]
    L.append(po.md_table(rows["sanity"], [("scope", "Scope"), ("dataset", "Dataset"), ("decided_on", "Decides sanity"),
                                           ("cnn_gold_macro_f1_cap60", "CNN gold macro-F1, cap 60"), ("majority_accuracy", "Majority accuracy"),
                                           ("passed_cap60", "Sanity, cap 60"), ("passed_cap30", "Sanity, cap 30"),
                                           ("median_best_epoch_cap30", "Median best epoch, cap 30"), ("median_best_epoch_cap60", "Median best epoch, cap 60"),
                                           ("models_ran_to_cap30", "Models at the cap, cap 30"), ("models_ran_to_cap60", "Models at the cap, cap 60"),
                                           ("models_cap60_best_epoch_above_30", "Cap-60 best epoch above 30"), ("models", "Models")]))
    L += ["", "| Scope | Cap 30 gold macro-F1 [95 %] | Cap 60 gold macro-F1 [95 %] | Cap 60 minus cap 30 [95 %] | Char TF-IDF gold, for reference |", "| --- | --- | --- | --- | --- |"]
    for r in rows["gold"]:
        L.append(f"| {r['scope']} | {r['gold_macro_f1_cap30']:.3f} [{r['gold_cap30_lo']:.3f}, {r['gold_cap30_hi']:.3f}] | "
                 f"{r['gold_macro_f1_cap60']:.3f} [{r['gold_cap60_lo']:.3f}, {r['gold_cap60_hi']:.3f}] | "
                 f"{r['gold_cap60_minus_cap30']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | {r['char_gold_macro_f1']:.3f} |")
    L += ["", "Per-seed gold macro-F1 (cap 30 | cap 60), decided scopes:", ""]
    for r in rows["sanity"]:
        if r["decided_on"]:
            L.append(f"- {r['dataset']}: {r['per_seed_gold_macro_f1_cap30'].replace('|', ', ')} | {r['per_seed_gold_macro_f1_cap60'].replace('|', ', ')}")
    L += ["", "## X2b. Macro-F1 drop (gold minus ASR text), CNN at cap 30 and cap 60", "",
          "Positive drop: the classifier loses accuracy on ASR text. `Cap 60 minus cap 30` uses the paired draws; `yes` in the last column means its interval excludes zero. "
          "whisper-base is the failure floor, listed last in each scope, outside any comparison across systems.", ""]
    for sc in p3.SCOPES:
        L += [f"### {po.SCOPE_TITLE[sc['id']]}", "",
              "| System | Char drop | CNN drop, cap 30 [95 %] | CNN drop, cap 60 [95 %] | Cap 60 minus cap 30 [95 %] | Excludes zero | Cap-60 CNN minus char [95 %] |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in [x for x in rows["drop"] if x["scope"] == sc["id"]]:
            L.append(f"| {r['system']}{' (failure floor)' if r['role'] == 'failure_floor' else ''} | {r['drop_char']:+.3f} | "
                     f"{r['drop_cnn_cap30']:+.3f} [{r['drop_cap30_lo']:+.3f}, {r['drop_cap30_hi']:+.3f}] | "
                     f"{r['drop_cnn_cap60']:+.3f} [{r['drop_cap60_lo']:+.3f}, {r['drop_cap60_hi']:+.3f}] | "
                     f"{r['drop_cap60_minus_cap30']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | {'yes' if r['cap60_changes_drop'] else 'no'} | "
                     f"{r['cnn60_minus_char']:+.3f} [{r['cnn60_minus_char_lo']:+.3f}, {r['cnn60_minus_char_hi']:+.3f}] |")
        L.append("")
    L += ["App models: not changed (they keep the cap-30 median best epochs). Files: `p3_x2_cnn_cap60.csv`, `p3_x2_cnn_cap60_training_log.csv`.", ""]
    return "\n".join(L)


def run(system_keys: list[str], out: Path = OUT) -> dict:
    t0 = time.perf_counter()
    res30 = p3.run_p3(system_keys, cnn=True, max_epochs=PRIMARY_CAP)
    compared = check_primary_reproduced(res30)
    res60 = p3.run_p3(system_keys, cnn=True, max_epochs=CAP)
    return write(res30, res60, out, compared, time.perf_counter() - t0)


def write(res30: dict, res60: dict, out: Path, compared: int, runtime_s: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    v30, v60 = po.sanity_verdicts(res30), po.sanity_verdicts(res60)
    rows = {"gold": gold_rows(res30, res60), "drop": drop_rows(res30, res60, v60), "sanity": sanity_rows(res30, res60, v30, v60)}
    po.write_csv(out / FILES[0], rows["gold"] + rows["drop"] + rows["sanity"])
    po.write_csv(out / FILES[1], log_rows(res60))
    meta = {"systems": [s["key"] for s in res60["systems"]], "n_boot": res60["n_boot"], "seed": res60["seed"], "primary_compared": compared,
            "retrain_identical": res60["cnn_meta"].get("retrain_identical"), "runtime_s": runtime_s,
            "projection_minutes": res60["cnn_meta"].get("projection_minutes_after_first_trainings")}
    (out / FILES[2]).write_text(render(rows, meta), encoding="utf-8", newline="\n")
    return {"rows": rows, "meta": meta, "verdicts": {"cap30": v30, "cap60": v60}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P3 amendment 3 (exploratory): CNN epoch cap 60")
    ap.add_argument("--systems", choices=["week1", "all"], default="week1")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    keys = p3.WEEK1 if args.systems == "week1" else [s["key"] for s in p3.SYSTEMS]
    t0 = time.perf_counter()
    try:
        run(keys, Path(args.out))
    except Stop as e:
        print(f"STOP (spec section 9 / 11): {e}")
        return 2
    print(f"X2 written to {args.out} in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
