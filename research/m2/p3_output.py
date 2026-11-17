"""P3 tables, figures and report (spec sections 7 and 10.7). Called by ``p3.main`` only after every stop condition passed.

No ranking and no average over systems is computed anywhere in this file. whisper-base (the failure floor) is
listed in its own row, last, and never enters a fit, a rank or an average. rho (spec 5) is computed only when
the four non-floor systems are all present, that is in the final report after week 2, and for the CNN only for a
dataset whose gold sanity check passed (spec 10.6).
"""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from research.m2 import fullrun as fr, gold_gate as gg, m2_common as mc, p3
from research.m2.p3 import BM, SCOPES, SIB, Stop

TR_SHORT = {
    "whisper-base": "FLEURS unverified; BanglaMUSE impossible (predates it)",
    "whisper-large-v3-turbo": "FLEURS unverified; BanglaMUSE impossible (predates it)",
    "xls-r-300m-bengali": "FLEURS not named; BanglaMUSE impossible (predates it)",
    "BanglaASR": "FLEURS not named, base unverified; BanglaMUSE impossible (predates it)",
    "whisper-large-v3": "FLEURS unverified; BanglaMUSE impossible (predates it)",
}
MAIN_SCOPES = ["banglamuse_published", "sib_full", "sib_clean"]
PRIMARY_SCOPES = ["banglamuse_published", "sib_full"]
SCOPE_TITLE = {"banglamuse_published": "BanglaMUSE (published grouping)", "banglamuse_neardup": "BanglaMUSE (near-duplicates merged)",
               "sib_full": "SIB-Fleurs full", "sib_clean": "SIB-Fleurs clean subset (FLEURS dev+test)"}
SCOPE_DATASET = {"banglamuse_published": BM, "banglamuse_neardup": BM, "sib_full": SIB, "sib_clean": SIB}
SANITY_SCOPE = {BM: "banglamuse_published", SIB: "sib_full"}          # spec 10.6: decided on the primary scopes
SHORT = {"whisper-base": "whisper-base\n(greedy)", "whisper-large-v3-turbo": "turbo\n(greedy)", "xls-r-300m-bengali": "XLS-R\n(CTC)",
         "BanglaASR": "BanglaASR\n(greedy)", "whisper-large-v3": "whisper-large-v3\n(beam5)"}
LABEL_OFFSET = {"whisper-large-v3-turbo": (0, 10, "center"), "xls-r-300m-bengali": (-9, 10, "right"),
                "BanglaASR": (0, -11, "center"), "whisper-large-v3": (0, 10, "center")}
KIND_STYLE = {"char": ("#2a78d6", "o", "char classifier"), "word": ("#eb6834", "D", "word classifier"),
              "cnn": ("#1baf7a", "s", "character CNN")}     # validated categorical slots 1 to 3 (dataviz skill), all-pairs
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SANITY_FAILED = "gold sanity failed: drop not interpretable"


def r4(x):
    return None if x is None else round(float(x), 4)


def kinds_of(res: dict) -> tuple:
    return tuple(res.get("kinds", p3.TFIDF_KINDS))


def ordered(systems: list[dict]) -> list[dict]:
    """Non-floor systems in the approved order, then the failure floor last."""
    return [s for s in systems if s["role"] != "failure_floor"] + [s for s in systems if s["role"] == "failure_floor"]


def sys_cols(s: dict) -> dict:
    return {"system": s["key"], "label": s["label"] + (" [failure floor]" if s["role"] == "failure_floor" else ""),
            "role": s["role"], "in_fit_and_rank": s["role"] != "failure_floor",
            "training_data": s["training"], "fleurs": s["fleurs"], "banglamuse": s["banglamuse"], "note": s["note"]}


def empty_counts(res: dict) -> dict:
    """system -> scope -> number of reported recordings whose normalised strict hypothesis is empty."""
    return {s["key"]: {sc["id"]: sum(1 for r in res["scope_inputs"][sc["id"]]["recs"]
                                     if not p3.norm(res["hyps"][s["key"]][r["recording_id"]])) for sc in SCOPES}
            for s in res["systems"]}


# ============================================================================ the CNN gold sanity check
def sanity_verdicts(res: dict) -> dict:
    """Spec 10.6: dataset -> {passed, ...}. Passed when the lower bound of the CNN's gold macro-F1 interval is above the
    upper bound of the majority-class accuracy interval, on the dataset's primary scope. {} when there is no CNN."""
    if "cnn" not in kinds_of(res):
        return {}
    out = {}
    for ds, sc in SANITY_SCOPE.items():
        sco = res["scores"][sc]
        lo, hi = gg.ci(sco["gold|cnn"]["d_macro7"])[0], gg.ci(sco["majority|base"]["d_acc"])[1]
        out[ds] = {"scope": sc, "cnn_macro_f1_ci_low": lo, "majority_accuracy_ci_high": hi, "passed": bool(lo > hi)}
    return out


def cnn_flags(scope: str, kind: str, verdicts: dict) -> dict:
    """Columns on a CNN row: its dataset's sanity verdict, and whether the row is exploratory (spec 10.6)."""
    if kind != "cnn":
        return {"gold_sanity": "", "exploratory": False}
    ok = verdicts[SCOPE_DATASET[scope]]["passed"]
    return {"gold_sanity": "passed" if ok else SANITY_FAILED, "exploratory": not ok}


# ================================================================================= tables
def table_t1(res: dict) -> list[dict]:
    gate = json.loads((p3.GOLD_EXCL / "gold_gate.json").read_text(encoding="utf-8"))["results"]
    rows = []
    for sc in SCOPES:
        si, sco = res["scope_inputs"][sc["id"]], res["scores"][sc["id"]]
        for kind in kinds_of(res):
            g = sco[f"gold|{kind}"]
            m7, acc = r4(g["macro7"]), r4(g["acc"])
            row = {"scope": sc["id"], "classifier": kind, "recordings": len(si["recs"]), "groups": si["n_groups"],
                   "macro_f1": m7, "macro_f1_lo": gg.ci(g["d_macro7"])[0], "macro_f1_hi": gg.ci(g["d_macro7"])[1],
                   "accuracy": acc, "accuracy_lo": gg.ci(g["d_acc"])[0], "accuracy_hi": gg.ci(g["d_acc"])[1]}
            if kind == "cnn":                                   # not in the gold gate: the equality columns are n/a (spec 10.7)
                row.update({"gold_gate_macro_f1": None, "gold_gate_accuracy": None, "matches_gold_gate": None})
            else:
                gg_ = gate[kind][sc["gate"]]["gold"]
                match = (m7 == gg_["macro_f1"]) and (acc == gg_["accuracy"])
                if not match:
                    raise Stop(f"T1 {sc['id']}/{kind}: gold macro-F1 {m7} / accuracy {acc} differ from the gold gate "
                               f"{gg_['macro_f1']} / {gg_['accuracy']}")
                row.update({"gold_gate_macro_f1": gg_["macro_f1"], "gold_gate_accuracy": gg_["accuracy"], "matches_gold_gate": match})
            rows.append(row)
    return rows


def table_t2(res: dict, scopes: list[str], empties: dict, verdicts: dict) -> list[dict]:
    rows = []
    for sc in scopes:
        sco = res["scores"][sc]
        for s in ordered(res["systems"]):
            for kind in kinds_of(res):
                d = p3.drop_stats(sco, s["key"], kind)
                rows.append({**sys_cols(s), "scope": sc, "classifier": kind,
                             "macro_f1_gold": r4(d["gold"]), "macro_f1_asr": r4(d["asr"]), "drop": r4(d["drop"]),
                             "drop_lo": d["drop_ci"][0], "drop_hi": d["drop_ci"][1],
                             "accuracy_gold": r4(sco[f"gold|{kind}"]["acc"]), "accuracy_asr": r4(sco[f"{s['key']}|{kind}"]["acc"]),
                             "empty_hypotheses": empties[s["key"]][sc], **cnn_flags(sc, kind, verdicts)})
    return rows


def table_t3(res: dict, scopes: list[str]) -> list[dict]:
    rows = []
    for sc in scopes:
        sco = res["scores"][sc]
        for s in ordered(res["systems"]):
            c = p3.cvw_stats(sco, s["key"])
            rows.append({**sys_cols(s), "scope": sc,
                         "drop_char": r4(p3.drop_stats(sco, s["key"], "char")["drop"]),
                         "drop_word": r4(p3.drop_stats(sco, s["key"], "word")["drop"]),
                         "word_minus_char": r4(c["diff"]), "lo": c["ci"][0], "hi": c["ci"][1],
                         "word_loses_more": bool(c["ci"][0] > 0), "char_loses_more": bool(c["ci"][1] < 0)})
    return rows


def table_t3b(res: dict, scopes: list[str], verdicts: dict) -> list[dict]:
    """New (spec 10.7): drop(cnn) - drop(char), the same paired draws. Positive: the CNN loses more."""
    rows = []
    for sc in scopes:
        sco = res["scores"][sc]
        for s in ordered(res["systems"]):
            c = p3.kind_diff_stats(sco, s["key"], "cnn", "char")
            rows.append({**sys_cols(s), "scope": sc,
                         "drop_char": r4(p3.drop_stats(sco, s["key"], "char")["drop"]),
                         "drop_cnn": r4(p3.drop_stats(sco, s["key"], "cnn")["drop"]),
                         "cnn_minus_char": r4(c["diff"]), "lo": c["ci"][0], "hi": c["ci"][1],
                         "cnn_loses_more": bool(c["ci"][0] > 0), "char_loses_more": bool(c["ci"][1] < 0),
                         **cnn_flags(sc, "cnn", verdicts)})
    return rows


def table_t4(res: dict, verdicts: dict) -> list[dict]:
    rows = []
    kinds = kinds_of(res)
    for sc in ("sib_full", "sib_clean"):
        sco = res["scores"][sc]
        for kind in kinds:
            g = sco[f"gold|{kind}"]
            rows.append({"row_type": "condition", "scope": sc, "condition": "gold", "label": "gold", "role": "gold", "classifier": kind,
                         "macro_f1_with": r4(g["macro7"]), "with_lo": gg.ci(g["d_macro7"])[0], "with_hi": gg.ci(g["d_macro7"])[1],
                         "macro_f1_without": r4(g["macro6"]), "without_lo": gg.ci(g["d_macro6"])[0], "without_hi": gg.ci(g["d_macro6"])[1],
                         **cnn_flags(sc, kind, verdicts)})
        for s in ordered(res["systems"]):
            for kind in kinds:
                a = sco[f"{s['key']}|{kind}"]
                dw = p3.drop_stats(sco, s["key"], kind, "macro7")
                do = p3.drop_stats(sco, s["key"], kind, "macro6")
                rows.append({**sys_cols(s), "row_type": "condition", "scope": sc, "condition": s["key"], "classifier": kind,
                             "macro_f1_with": r4(a["macro7"]), "with_lo": dw["asr_ci"][0], "with_hi": dw["asr_ci"][1],
                             "macro_f1_without": r4(a["macro6"]), "without_lo": do["asr_ci"][0], "without_hi": do["asr_ci"][1],
                             "drop_with": r4(dw["drop"]), "drop_with_lo": dw["drop_ci"][0], "drop_with_hi": dw["drop_ci"][1],
                             "drop_without": r4(do["drop"]), "drop_without_lo": do["drop_ci"][0], "drop_without_hi": do["drop_ci"][1],
                             **cnn_flags(sc, kind, verdicts)})
            cw, co = p3.cvw_stats(sco, s["key"], "macro7"), p3.cvw_stats(sco, s["key"], "macro6")
            rows.append({**sys_cols(s), "row_type": "char_vs_word", "scope": sc, "condition": s["key"], "classifier": "word-char",
                         "word_minus_char_with": r4(cw["diff"]), "cvw_with_lo": cw["ci"][0], "cvw_with_hi": cw["ci"][1],
                         "word_minus_char_without": r4(co["diff"]), "cvw_without_lo": co["ci"][0], "cvw_without_hi": co["ci"][1]})
            if "cnn" in kinds:
                cw, co = p3.kind_diff_stats(sco, s["key"], "cnn", "char", "macro7"), p3.kind_diff_stats(sco, s["key"], "cnn", "char", "macro6")
                rows.append({**sys_cols(s), "row_type": "cnn_vs_char", "scope": sc, "condition": s["key"], "classifier": "cnn-char",
                             "cnn_minus_char_with": r4(cw["diff"]), "cvc_with_lo": cw["ci"][0], "cvc_with_hi": cw["ci"][1],
                             "cnn_minus_char_without": r4(co["diff"]), "cvc_without_lo": co["ci"][0], "cvc_without_hi": co["ci"][1],
                             **cnn_flags(sc, "cnn", verdicts)})
    return rows


def table_t5(res: dict) -> list[dict]:
    rows = []
    for sc in SCOPES:
        sco = res["scores"][sc["id"]]
        for kind in kinds_of(res):
            conds = [("gold", None)] + [(s["key"], s) for s in ordered(res["systems"])]
            for cond, s in conds:
                for label, v in sco[f"{cond}|{kind}"]["per_class"].items():
                    rows.append({**(sys_cols(s) if s else {"system": "gold", "label": "gold", "role": "gold"}),
                                 "scope": sc["id"], "classifier": kind, "class": label, "precision": r4(v["precision"]),
                                 "recall": r4(v["recall"]), "f1": r4(v["f1"]), "support": v["support"]})
    return rows


def scope_wer_cer(res: dict, system_key: str, scope: str) -> dict:
    ref = {r["recording_id"]: r["reference"] for r in res["inputs"]["manifest"]}
    recs = res["scope_inputs"][scope]["recs"]
    s = mc.pooled_error_rates([ref[r["recording_id"]] for r in recs], [res["hyps"][system_key][r["recording_id"]] for r in recs], "strict")
    return {"wer": s["wer"], "cer": s["cer"], "cer_grapheme": s["cer_grapheme"]}


def rho_rows(rows: list[dict], cnn_passed: dict | None = None) -> list[dict]:
    """Spec 5 and 10.7: Spearman rho between strict WER and drop across the non-floor systems, descriptive only.
    Computed only when all four non-floor systems are present (after week 2); the failure floor is never a point.
    The CNN gets a rho only for a dataset whose gold sanity check passed."""
    fit_keys = {r["system"] for r in rows if r["in_fit_and_rank"]}
    if len(fit_keys) != 4:
        return []
    kinds = ["char", "word"] + (["cnn"] if rows and "drop_cnn" in rows[0] else [])
    out = []
    for sc in PRIMARY_SCOPES:
        for kind in kinds:
            if kind == "cnn" and not (cnn_passed or {}).get(SCOPE_DATASET[sc], False):
                continue
            pts = [r for r in rows if r["scope"] == sc and r["in_fit_and_rank"]]
            out.append({"scope": sc, "classifier": kind, "systems": len(pts),
                        "spearman_rho": r4(p3.spearman([r["wer_strict"] for r in pts], [r[f"drop_{kind}"] for r in pts])),
                        "note": "descriptive; 4 points; whisper-base excluded; no p-value"})
    return out


def table_t7(res: dict, verdicts: dict) -> tuple[list[dict], list[dict]]:
    rows, kinds = [], kinds_of(res)
    for sc in PRIMARY_SCOPES:
        sco = res["scores"][sc]
        for s in ordered(res["systems"]):
            e = scope_wer_cer(res, s["key"], sc)
            row = {**sys_cols(s), "scope": sc, "wer_strict": r4(e["wer"]), "cer_strict": r4(e["cer"]),
                   "cer_grapheme_strict": r4(e["cer_grapheme"])}
            for kind in kinds:
                d = p3.drop_stats(sco, s["key"], kind)
                row.update({f"drop_{kind}": r4(d["drop"]), f"drop_{kind}_lo": d["drop_ci"][0], f"drop_{kind}_hi": d["drop_ci"][1]})
            if "cnn" in kinds:
                row["cnn_gold_sanity"] = cnn_flags(sc, "cnn", verdicts)["gold_sanity"]
            rows.append(row)
    return rows, rho_rows(rows, {ds: v["passed"] for ds, v in verdicts.items()})


def table_t8(res: dict, verdicts: dict) -> list[dict]:
    """Spec 10.6 and 10.2: the CNN's gold sanity check, per-seed stability, training summary and truncation counts."""
    if "cnn" not in kinds_of(res):
        return []
    rows = []
    extra = res["cnn_extra"]
    for sc in SCOPES:
        si, sco = res["scope_inputs"][sc["id"]], res["scores"][sc["id"]]
        run = extra[sc["run"]]
        ds = SCOPE_DATASET[sc["id"]]
        labels = si["labels"]
        idx = {l: i for i, l in enumerate(labels)}
        y = np.array([idx[r["label"]] for r in si["recs"]])
        per_seed = []
        for k in range(len(p3.p3_cnn.SEEDS)):
            yp = np.array([run["gold_seed_labels"][r["sentence_id"]][k] for r in si["recs"]])
            per_seed.append(r4(p3.p3_cnn.macro_f1(y, yp, len(labels))))
        epochs = sorted(m["best_epoch"] for m in run["log"])
        g, c, m = sco["gold|cnn"], sco["gold|char"], sco["majority|base"]
        rows.append({"row_type": "sanity", "scope": sc["id"], "dataset": ds, "decided_on": sc["id"] == SANITY_SCOPE[ds],
                     "cnn_gold_macro_f1": r4(g["macro7"]), "cnn_lo": gg.ci(g["d_macro7"])[0], "cnn_hi": gg.ci(g["d_macro7"])[1],
                     "majority_accuracy": r4(m["acc"]), "majority_lo": gg.ci(m["d_acc"])[0], "majority_hi": gg.ci(m["d_acc"])[1],
                     "char_gold_macro_f1": r4(c["macro7"]), "passed": verdicts[ds]["passed"],
                     "gold_sanity": cnn_flags(sc["id"], "cnn", verdicts)["gold_sanity"],
                     "per_seed_gold_macro_f1": "|".join(map(str, per_seed)), "median_best_epoch": float(np.median(epochs)),
                     "models_trained": len(run["log"]), "training_seconds": r4(sum(m_["total_seconds"] for m_ in run["log"]))})
        n = len(si["recs"])
        counts = [("gold", sum(1 for r in si["recs"] if run["gold_trunc"][r["sentence_id"]]))] + [
            (s["key"], sum(1 for r in si["recs"] if run["asr_trunc"][s["key"]][r["recording_id"]])) for s in ordered(res["systems"])]
        for name, t in counts:
            rows.append({"row_type": "truncation", "scope": sc["id"], "dataset": ds, "condition": name, "recordings": n,
                         "truncated": t, "share": r4(t / n)})
    return rows


def table_x1(res: dict) -> list[dict]:
    """Exploratory: pooled over the non-floor systems; flip rate against the gold-text prediction, by recording WER bin."""
    ref = {r["recording_id"]: r["reference"] for r in res["inputs"]["manifest"]}
    out = []
    for sc in PRIMARY_SCOPES:
        si = res["scope_inputs"][sc]
        run = next(r for r in p3.RUNS if r["name"] == next(x for x in SCOPES if x["id"] == sc)["run"])
        gold, asr = res["preds"][run["name"]]
        wer = {}
        for s in res["systems"]:
            if s["role"] == "failure_floor":
                continue
            for r in si["recs"]:
                e = mc.utterance_errors(ref[r["recording_id"]], res["hyps"][s["key"]][r["recording_id"]], "strict")
                wer[(s["key"], r["recording_id"])] = (e["word_sub"] + e["word_del"] + e["word_ins"]) / e["word_total"] if e["word_total"] else 0.0
        for kind in kinds_of(res):
            cells = {b: [0, 0, 0] for b, _ in p3.BINS}
            for s in res["systems"]:
                if s["role"] == "failure_floor":
                    continue
                for r in si["recs"]:
                    w = wer[(s["key"], r["recording_id"])]
                    b = next(name for name, f in p3.BINS if f(w))
                    pred = asr[kind][s["key"]][r["recording_id"]]
                    cells[b][0] += 1
                    cells[b][1] += pred != gold[kind][r["sentence_id"]]
                    cells[b][2] += pred == r["label"]
            for b, (n, flips, ok) in cells.items():
                out.append({"exploratory": True, "scope": sc, "classifier": kind, "wer_bin": b, "recordings": n,
                            "flip_rate": r4(flips / n) if n else None, "accuracy": r4(ok / n) if n else None})
    return out


def predictions_rows(res: dict) -> list[dict]:
    rows, kinds = [], kinds_of(res)
    for run in p3.RUNS:
        gold, asr = res["preds"][run["name"]]
        sents = {s["sentence_id"]: s for s in res["inputs"]["sentences"][run["dataset"]]}
        for r in res["inputs"]["reported"]:
            if r["dataset"] != run["dataset"]:
                continue
            s = sents[r["sentence_id"]]
            row = {"dataset": run["dataset"], "run": run["run"], "recording_id": r["recording_id"], "sentence_id": r["sentence_id"],
                   "group": s[run["group_key"]], "fold": s[run["fold_key"]], "label": r["label"],
                   "clean_subset": int(run["dataset"] == SIB and r["fleurs_split"] in ("dev", "test"))}
            for kind in kinds:
                row[f"gold_{kind}"] = gold[kind][r["sentence_id"]]
            for sy in res["systems"]:
                for kind in kinds:
                    row[f"{sy['key']}_{kind}"] = asr[kind][sy["key"]][r["recording_id"]]
                row[f"{sy['key']}_empty"] = int(not p3.norm(res["hyps"][sy["key"]][r["recording_id"]]))
            rows.append(row)
    return rows


def cnn_seed_rows(res: dict) -> list[dict]:
    """Per-seed labels and the averaged probabilities (spec 10.7), gold and every system, per recording."""
    rows = []
    for run in p3.RUNS:
        c = res["cnn_extra"][run["name"]]
        labels = sorted({s["label"] for s in res["inputs"]["sentences"][run["dataset"]]})
        for r in res["inputs"]["reported"]:
            if r["dataset"] != run["dataset"]:
                continue
            conds = [("gold", c["gold_seed_labels"][r["sentence_id"]], c["gold_probs"][r["sentence_id"]], c["gold_trunc"][r["sentence_id"]])] + [
                (sy["key"], c["asr_seed_labels"][sy["key"]][r["recording_id"]], c["asr_probs"][sy["key"]][r["recording_id"]],
                 c["asr_trunc"][sy["key"]][r["recording_id"]]) for sy in res["systems"]]
            for name, seeds, probs, trunc in conds:
                rows.append({"dataset": run["dataset"], "run": run["run"], "recording_id": r["recording_id"], "condition": name,
                             "seed_labels": "|".join(labels[i] for i in seeds), "averaged_label": labels[int(np.argmax(probs))],
                             "averaged_probs": ";".join(f"{p:.4f}" for p in probs), "truncated": int(trunc)})
    return rows


def cnn_log_rows(res: dict) -> list[dict]:
    return [row for run in p3.RUNS for row in res["cnn_extra"][run["name"]]["log"]]


# ================================================================================ output
def write_csv(path: Path, rows: list[dict]) -> None:
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _py(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def md_table(rows: list[dict], cols: list[tuple[str, str]], fmt=None) -> str:
    def cell(v):
        if v is None:
            return "n/a"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v)
    head = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(cell(fmt(r, k) if fmt else r.get(k)) for k, _ in cols) + " |" for r in rows]
    return "\n".join([head, sep] + body)


def interval(r: dict, v: str, lo: str, hi: str) -> str:
    return f"{r[v]:+.3f} [{r[lo]:+.3f}, {r[hi]:+.3f}]"


# =================================================================================== figures
def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _shown_kinds(res: dict, scope: str, verdicts: dict) -> list[str]:
    """The kinds drawn for a scope: the CNN is left out of a dataset whose gold sanity check failed (exploratory)."""
    return [k for k in kinds_of(res) if k != "cnn" or verdicts[SCOPE_DATASET[scope]]["passed"]]


def _legend(fig, kinds, linewidth=2):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=KIND_STYLE[k][0], marker=KIND_STYLE[k][1], linewidth=linewidth, markersize=7, label=KIND_STYLE[k][2])
               for k in kinds]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, ncol=len(kinds), labelcolor=INK)


def fig1_forest(res: dict, path: Path, verdicts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = kinds_of(res)
    systems = ordered(res["systems"])
    ypos, y = {}, 0.0
    for s in systems:
        if s["role"] == "failure_floor":
            y += 0.7                                         # a gap sets the floor row apart
        ypos[s["key"]] = y
        y += 1.0
    offsets = dict(zip(kinds, np.linspace(-0.22, 0.22, len(kinds)) if len(kinds) > 2 else [-0.15, 0.15]))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.62 * len(systems) + 2.6), sharey=True, facecolor=SURFACE)
    for ax, sc in zip(axes, MAIN_SCOPES):
        _style(ax)
        sco = res["scores"][sc]
        for s in systems:
            for kind in _shown_kinds(res, sc, verdicts):
                colour, marker, _ = KIND_STYLE[kind]
                d = p3.drop_stats(sco, s["key"], kind)
                yy = ypos[s["key"]] + offsets[kind]
                ax.plot(d["drop_ci"], [yy, yy], color=colour, linewidth=2, solid_capstyle="round", zorder=2)
                ax.plot(d["drop"], yy, marker=marker, markersize=7, color=colour, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.axvline(0, color=INK2, linewidth=1, zorder=1)
        ax.set_title(SCOPE_TITLE[sc], fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("macro-F1 drop (gold minus ASR); 95 % paired interval", fontsize=9, color=INK2)
    axes[0].set_yticks([ypos[s["key"]] for s in systems])
    axes[0].set_yticklabels([s["label"] + ("\nfailure floor, outside any fit" if s["role"] == "failure_floor" else
                                           "\nno beam5 run (limitation)" if s["key"] == "whisper-large-v3-turbo" else "")
                             for s in systems], fontsize=9, color=INK)
    axes[0].invert_yaxis()
    _legend(fig, kinds)
    note = "" if all(v["passed"] for v in verdicts.values()) else "  The CNN is omitted where its gold sanity check failed."
    fig.suptitle("P3 F1: macro-F1 lost when the classifier reads ASR text instead of the reference" + note, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig2_scatter(res: dict, t7: list[dict], path: Path, verdicts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kinds = kinds_of(res)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.1), facecolor=SURFACE)
    floors = []
    for ax, sc in zip(axes, PRIMARY_SCOPES):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        rows = [r for r in t7 if r["scope"] == sc]
        shown = _shown_kinds(res, sc, verdicts)
        for r in rows:
            for kind in shown:
                colour, marker, _ = KIND_STYLE[kind]
                x, yv = 100 * r["wer_strict"], r[f"drop_{kind}"]
                if r["in_fit_and_rank"]:
                    ax.plot(x, yv, marker=marker, markersize=8, color=colour, markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none", zorder=3)
                else:                                          # the floor: a reference line, not a point in the cloud
                    ax.axhline(yv, color=colour, linewidth=1, linestyle=":", zorder=1)
            if r["in_fit_and_rank"]:
                name = SHORT[r["system"]] + ("\n(see limitation)" if r["system"] == "whisper-large-v3-turbo" else "")
                dx, dy, ha = LABEL_OFFSET[r["system"]]
                top = max(r[f"drop_{k}"] for k in shown)
                ax.annotate(name, (100 * r["wer_strict"], top), textcoords="offset points", xytext=(dx, dy), ha=ha,
                            va="top" if dy < 0 else "bottom", fontsize=8, color=INK2)
        floor = next(r for r in rows if not r["in_fit_and_rank"])
        floors.append(f"{SCOPE_TITLE[sc]}: strict WER {100 * floor['wer_strict']:.0f} %")
        ax.set_title(SCOPE_TITLE[sc], fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("strict-view WER, % (same recordings)", fontsize=9, color=INK2)
        ax.set_ylabel("macro-F1 drop", fontsize=9, color=INK2)
        ax.set_xlim(left=0)
        ax.margins(y=0.18)
    _legend(fig, kinds, linewidth=0)
    fig.suptitle("P3 F2: ASR error against downstream drop (points only; no fitted line)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Dotted lines: whisper-base, the failure floor, at its own drop (" + "; ".join(floors) +
             "). It is not part of any comparison.", fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig3_per_class(res: dict, path: Path, verdicts: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#eaf1fb", "#2a78d6", "#0f3d7a"])
    sco = res["scores"]["sib_full"]
    labels = res["scope_inputs"]["sib_full"]["labels"]
    systems = ordered(res["systems"])
    cols = ["gold"] + [s["key"] for s in systems if s["role"] != "failure_floor"] + [None] + [s["key"] for s in systems if s["role"] == "failure_floor"]
    names = {"gold": "gold"} | {s["key"]: SHORT[s["key"]] for s in systems}
    kinds = _shown_kinds(res, "sib_full", verdicts)
    fig, axes = plt.subplots(1, len(kinds), figsize=(6.6 * len(kinds), 4.8), facecolor=SURFACE)
    axes = np.atleast_1d(axes)
    for ax, kind in zip(axes, kinds):
        mat = np.full((len(labels), len(cols)), np.nan)
        for j, c in enumerate(cols):
            if c is None:
                continue
            for i, l in enumerate(labels):
                v = sco[f"{c}|{kind}"]["per_class"][l]["f1"]
                mat[i, j] = np.nan if v is None else v
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(labels)):
            for j in range(len(cols)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([names.get(c, "") for c in cols], fontsize=7.5, color=INK)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if ax is axes[0] else [""] * len(labels), fontsize=9, color=INK)
        ax.set_title(f"{KIND_STYLE[kind][2]}", fontsize=10.5, color=INK, loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("P3 F3: SIB-Fleurs full, per-class F1, gold and each ASR system (failure floor set apart on the right)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# =================================================================================== report
def _ci_cell(r, v, lo, hi):
    return f"{r[v]:.3f} [{r[lo]:.3f}, {r[hi]:.3f}]"


def render_report(res: dict, tabs: dict, rho: list[dict], meta: dict) -> str:
    final = bool(rho)
    kinds = kinds_of(res)
    cnn = "cnn" in kinds
    verdicts = tabs.get("verdicts", {})
    sysl = ordered(res["systems"])
    keys = [s["key"] for s in sysl]
    shown = lambda r: not r.get("exploratory")               # noqa: E731
    L = ["# P3 report: downstream classification on gold versus ASR transcripts", "",
         f"Specification: `P3_SPEC.md`, frozen at `{p3.SPEC_COMMIT}` plus amendment 2 (the character-level CNN, frozen at `{p3.AMENDMENT2_COMMIT}`; "
         f"SHA-256 of the file `{meta['spec_sha256'][:12]}`). "
         f"{'Final report, all five systems.' if final else 'Week-1 report: four systems; whisper-large-v3 is added after week 2 under the same specification.'}",
         "", "## Settings and checks", "",
         "- Classifiers: `gold_gate.make_model(\"char\")`, `make_model(\"word\")`" + (" and a character-level CNN trained from scratch (spec section 10)" if cnn else "") +
         ", trained on gold transcripts (strict view) with the frozen sentence-grouped 5 folds; "
         "`asr_dev` sentences stay in training and are in no test set. The same fold model scores gold and every ASR system.",
         f"- Intervals: paired 95 % sentence-group bootstrap, {res['n_boot']:,} draws, seed {res['seed']}, the same draws for gold, every system and every classifier within a scope.",
         "- Reported test recordings: 3,752 BanglaMUSE and 2,004 SIB-Fleurs (606 in the clean subset); `asr_dev` and the 8 recordings over 30 s are excluded.",
         "- Systems and decoding (`decoding_decision.json`): " + "; ".join(f"{s['label']}" for s in sysl) + ".",
         "- Stop conditions of spec section 9: **all passed** (frozen hashes, exactly one hypothesis per reported recording per system, gold predictions identical "
         "to the gold gate without the 8 recordings for char and word, no `asr_dev` or excluded recording scored)." +
         (" Amendment 2: torch present, retrained CNN model bit-identical, runtime guard not triggered." if cnn else ""),
         f"- Invariance: scoring only {meta['invariance']['checked_systems']} gives numbers identical to the full run, bit for bit "
         f"({'checked' if len(keys) > 2 else 'not applicable with two systems'}).",
         "- Gold predictions against the gold gate: " + ", ".join(f"{k}: {v['mismatches']} of {v['recordings']:,} differ" for k, v in res["gate"].items()) + "."]
    if cnn:
        cm = meta["cnn"]
        L += [f"- CNN: Kim-style, 32-dim embedding, widths 3/5/7 x 64 filters, dropout 0.5, Adam 1e-3, batch 32, up to 30 epochs with early stopping (patience 5) on an inner "
              f"group-level validation split of the training folds, seeds {list(p3.p3_cnn.SEEDS)} averaged. torch {cm['settings']['torch']}, {cm['settings']['threads']} threads, "
              f"deterministic algorithms {cm['settings']['deterministic_algorithms']}; peak memory {cm.get('peak_memory_mb')} MB; "
              f"{cm['models_trained']} models trained in {cm['training_seconds_total'] / 60:.1f} min."]
    L += ["", "Limitations stated with every result (spec section 8):", "",
          "- **turbo is greedy, not beam5** (decision 14); its numbers are not the model's best decoding.",
          "- **whisper-base is a failure floor** (decision 15): no Bengali script under forced `bn`. It is listed last in each table, and is outside every fit, ranking and average.",
          "- **FLEURS:** training on FLEURS cannot be ruled out for the Whisper checkpoints and for BanglaASR's Whisper-small base; the SIB-Fleurs clean subset is the comparison free of it.",
          "- **BanglaMUSE:** no system can have been trained on it (every revision predates it) and the source has no published split; the origin of the sentences is undocumented, "
          "a low residual risk for web-scale Whisper data, stated once here for every BanglaMUSE comparison.",
          "- Training data per system (from the model cards, spec 1a): " + " ".join(f"**{s['key']}**: {TR_SHORT[s['key']]}." for s in sysl),
          "", "## T1. Gold baseline (char and word must equal the gold gate without the 8 recordings)", "",
          "Point values equal the gold gate's to four decimals in every char and word row. The intervals here use 5,000 draws and seed 20261118, so they differ slightly from the gold gate's "
          "10,000-draw intervals. The CNN is not in the gold gate.", "",
          md_table(tabs["t1"], [("scope", "Scope"), ("classifier", "Classifier"), ("recordings", "Recordings"), ("groups", "Groups"),
                                ("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("gold_gate_macro_f1", "Gold gate macro-F1"),
                                ("matches_gold_gate", "Equal")],
                   lambda r, k: f"{r['macro_f1']:.4f} [{r['macro_f1_lo']:.3f}, {r['macro_f1_hi']:.3f}]" if k == "macro_f1" else
                   (f"{r['accuracy']:.4f} [{r['accuracy_lo']:.3f}, {r['accuracy_hi']:.3f}]" if k == "accuracy" else r.get(k))), ""]
    if cnn:
        L += ["## T8. CNN gold sanity check (read before any CNN drop)", "",
              "Passed when the lower bound of the CNN's gold macro-F1 interval is above the upper bound of the majority-class accuracy interval, decided on each dataset's primary scope "
              "(spec 10.6). Nothing was retuned.", "",
              md_table([r for r in tabs["t8"] if r["row_type"] == "sanity"],
                       [("scope", "Scope"), ("decided_on", "Decides"), ("cnn", "CNN gold macro-F1"), ("maj", "Majority accuracy"),
                        ("char_gold_macro_f1", "Char gold macro-F1"), ("passed", "Passed"), ("per_seed_gold_macro_f1", "Per seed"),
                        ("median_best_epoch", "Median best epoch")],
                       lambda r, k: _ci_cell(r, "cnn_gold_macro_f1", "cnn_lo", "cnn_hi") if k == "cnn" else
                       (_ci_cell(r, "majority_accuracy", "majority_lo", "majority_hi") if k == "maj" else r.get(k))), "",
              "Truncated texts (longer than the fold's maximum length *L*; the same rule for every condition):", "",
              md_table([r for r in tabs["t8"] if r["row_type"] == "truncation"],
                       [("scope", "Scope"), ("condition", "Condition"), ("truncated", "Truncated"), ("recordings", "Recordings"), ("share", "Share")]), ""]
        failed = [ds for ds, v in verdicts.items() if not v["passed"]]
        if failed:
            L += [f"**Gold sanity failed for: {', '.join(failed)}.** Those CNN rows are labelled \"{SANITY_FAILED}\", are exploratory, and are left out of the main tables, ρ and the figures.", ""]
    L += ["## T2. Main result: macro-F1 drop (gold minus ASR)", "",
          "A positive drop means the ASR text is classified worse. Intervals are 95 % paired bootstrap intervals. The last rows of each block are the failure floor.", ""]
    for sc in MAIN_SCOPES:
        L += [f"### {SCOPE_TITLE[sc]}" + (" (sensitivity)" if sc == "sib_clean" else ""), "",
              md_table([r for r in tabs["t2"] if r["scope"] == sc and shown(r)],
                       [("label", "System"), ("classifier", "Classifier"), ("macro_f1_gold", "Gold macro-F1"), ("macro_f1_asr", "ASR macro-F1"),
                        ("drop", "Drop [95 %]"), ("accuracy_gold", "Gold acc."), ("accuracy_asr", "ASR acc."), ("empty_hypotheses", "Empty hyp."),
                        ("training", "Training data")],
                       lambda r, k: interval(r, "drop", "drop_lo", "drop_hi") if k == "drop" else
                       (TR_SHORT[r["system"]] if k == "training" else r.get(k))), ""]
    L += ["## T3. Char versus word", "",
          "drop(word) minus drop(char); positive means the word classifier loses more. It is read as \"word loses more\" only when the interval lies above zero.", "",
          md_table(tabs["t3"], [("scope", "Scope"), ("label", "System"), ("drop_char", "Drop char"), ("drop_word", "Drop word"),
                                ("diff", "Word minus char [95 %]"), ("word_loses_more", "Word loses more"), ("char_loses_more", "Char loses more")],
                   lambda r, k: interval(r, "word_minus_char", "lo", "hi") if k == "diff" else r.get(k)), ""]
    if cnn:
        L += ["## T3b. CNN versus char TF-IDF", "",
              "drop(CNN) minus drop(char), the same paired draws; positive means the CNN loses more. Read as a difference only when the interval excludes zero.", "",
              md_table([r for r in tabs["t3b"] if shown(r)],
                       [("scope", "Scope"), ("label", "System"), ("drop_char", "Drop char"), ("drop_cnn", "Drop CNN"),
                        ("diff", "CNN minus char [95 %]"), ("cnn_loses_more", "CNN loses more"), ("char_loses_more", "Char loses more")],
                       lambda r, k: interval(r, "cnn_minus_char", "lo", "hi") if k == "diff" else r.get(k)), ""]
    L += ["## T4. SIB-Fleurs without the `entertainment` class", "",
          "No retraining: the 7-class predictions are unchanged. \"Without\" is the mean F1 of the other six classes from the same confusion matrix. "
          "Gold F1 of `entertainment` is already low (0.46 char, 0.16 word on the full set; 0.34 and 0.10 on the clean subset), so a drop there says little about ASR.", ""]
    for sc in ("sib_full", "sib_clean"):
        cond = [r for r in tabs["t4"] if r["scope"] == sc and r["row_type"] == "condition" and shown(r)]
        L += [f"### {SCOPE_TITLE[sc]}", "",
              md_table(cond, [("label", "Condition"), ("classifier", "Classifier"), ("w", "Macro-F1 with"), ("wo", "without"),
                              ("dw", "Drop with"), ("do", "Drop without")],
                       lambda r, k: {"w": f"{r['macro_f1_with']:.3f} [{r['with_lo']:.3f}, {r['with_hi']:.3f}]",
                                     "wo": f"{r['macro_f1_without']:.3f} [{r['without_lo']:.3f}, {r['without_hi']:.3f}]",
                                     "dw": interval(r, "drop_with", "drop_with_lo", "drop_with_hi") if "drop_with" in r else "-",
                                     "do": interval(r, "drop_without", "drop_without_lo", "drop_without_hi") if "drop_without" in r else "-"}.get(k, r.get(k))),
              "", "Word minus char, with and without `entertainment`:", "",
              md_table([r for r in tabs["t4"] if r["scope"] == sc and r["row_type"] == "char_vs_word"],
                       [("label", "System"), ("a", "With"), ("b", "Without")],
                       lambda r, k: {"a": interval(r, "word_minus_char_with", "cvw_with_lo", "cvw_with_hi"),
                                     "b": interval(r, "word_minus_char_without", "cvw_without_lo", "cvw_without_hi")}.get(k, r.get(k))), ""]
        if cnn:
            L += ["CNN minus char, with and without `entertainment`:", "",
                  md_table([r for r in tabs["t4"] if r["scope"] == sc and r["row_type"] == "cnn_vs_char" and shown(r)],
                           [("label", "System"), ("a", "With"), ("b", "Without")],
                           lambda r, k: {"a": interval(r, "cnn_minus_char_with", "cvc_with_lo", "cvc_with_hi"),
                                         "b": interval(r, "cnn_minus_char_without", "cvc_without_lo", "cvc_without_hi")}.get(k, r.get(k))), ""]
    L += ["## T5. Per-class results", "", "Point values for every scope, classifier, condition and class: `p3_t5_per_class.csv`. Figure F3 shows SIB-Fleurs full.", "",
          "## T6. BanglaMUSE with near-duplicate sentences merged (sensitivity)", "",
          md_table([r for r in tabs["t6"] if shown(r)],
                   [("label", "System"), ("classifier", "Classifier"), ("macro_f1_gold", "Gold macro-F1"), ("macro_f1_asr", "ASR macro-F1"), ("drop", "Drop [95 %]")],
                   lambda r, k: interval(r, "drop", "drop_lo", "drop_hi") if k == "drop" else r.get(k)), "",
          "## T7. ASR error against drop", "",
          "One row per system on the primary scopes. The failure floor is the last row of each block and is outside every fit. Strict-view WER and CER of the same recordings.", "",
          md_table(tabs["t7"], [("scope", "Scope"), ("label", "System"), ("wer_strict", "WER"), ("cer_strict", "CER"), ("dc", "Drop char [95 %]"), ("dw", "Drop word [95 %]")] +
                   ([("dn", "Drop CNN [95 %]")] if cnn else []),
                   lambda r, k: interval(r, "drop_char", "drop_char_lo", "drop_char_hi") if k == "dc" else
                   (interval(r, "drop_word", "drop_word_lo", "drop_word_hi") if k == "dw" else
                    ((interval(r, "drop_cnn", "drop_cnn_lo", "drop_cnn_hi") + ("" if r["cnn_gold_sanity"] == "passed" else " (exploratory)")) if k == "dn" else r.get(k)))), ""]
    if final:
        L += ["Spearman rho between strict WER and drop, across the four non-floor systems (descriptive; four points; no p-value; whisper-base excluded; "
              "the CNN only for a dataset whose gold sanity check passed):", "",
              md_table(rho, [("scope", "Scope"), ("classifier", "Classifier"), ("systems", "Points"), ("spearman_rho", "rho")]), ""]
    else:
        L += ["rho is not computed in this report: spec section 5 allows it only with the four non-floor systems, after week 2.", ""]
    L += ["## Figures", "", "- `p3_fig1_drop_forest.png` (F1): the drop with 95 % intervals, per system, scope and classifier; the failure floor set apart.",
          "- `p3_fig2_wer_vs_drop.png` (F2): strict WER against the drop, points only (no fitted line); the failure floor drawn as dotted reference lines.",
          "- `p3_fig3_per_class_sib.png` (F3): SIB-Fleurs full, per-class F1, gold and each system, one panel per classifier.",
          "- The CNN uses categorical slot 3 (aqua, 2.7:1 against the surface), so every figure has its table: T2 and T7.", "",
          "## Exploratory (not a result)", "",
          "`p3_x1_flip_by_wer.csv` (X1): recording-level view pooled over the non-floor systems, by the recording's own WER bin: the share of recordings whose ASR prediction "
          "differs from the gold-text prediction. No intervals. It is exploratory and supports no claim."]
    expl = [r for r in tabs["t2"] if not shown(r)]
    if expl:
        L += ["", "CNN rows whose dataset failed the gold sanity check (computed and written, not interpretable): " +
              ", ".join(sorted({f"{r['scope']}" for r in expl})) + ". They are in `p3_t2_drop.csv` with `exploratory = True`."]
    L += ["", "## Run", "", f"- Python {platform.python_version()}, numpy {meta['versions']['numpy']}, scikit-learn {meta['versions']['scikit-learn']}, "
          f"scipy {meta['versions']['scipy']}, matplotlib {meta['versions']['matplotlib']}" + (f", torch {meta['versions']['torch']}" if cnn else "") +
          f"; normaliser {mc.NORMALISER_VERSION}.",
          f"- Runtime on CPU: {meta['runtime_s']['total']:.0f} s (load and checks {meta['runtime_s']['load_and_check']:.0f} s, model fits and predictions "
          f"{meta['runtime_s']['fit_predict']:.0f} s, bootstrap {meta['runtime_s']['bootstrap']:.0f} s, tables and figures {meta['runtime_s']['output']:.0f} s).", ""]
    return "\n".join(L)


def write_all(res: dict, out: Path, t_start: float) -> dict:
    from importlib import metadata

    t_out = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    kinds = kinds_of(res)
    cnn = "cnn" in kinds
    empties = empty_counts(res)
    verdicts = sanity_verdicts(res)
    t1 = table_t1(res)                                          # raises Stop if char or word gold differs from the gold gate
    t2 = table_t2(res, MAIN_SCOPES, empties, verdicts)
    t3 = table_t3(res, MAIN_SCOPES)
    t3b = table_t3b(res, MAIN_SCOPES, verdicts) if cnn else []
    t4 = table_t4(res, verdicts)
    t5 = table_t5(res)
    t6 = table_t2(res, ["banglamuse_neardup"], empties, verdicts)
    t7, rho = table_t7(res, verdicts)
    t8 = table_t8(res, verdicts)
    x1 = table_x1(res)
    preds = predictions_rows(res)
    files = [("p3_t1_gold.csv", t1), ("p3_t2_drop.csv", t2), ("p3_t3_char_vs_word.csv", t3), ("p3_t4_entertainment.csv", t4),
             ("p3_t5_per_class.csv", t5), ("p3_t6_neardup.csv", t6), ("p3_t7_wer_vs_drop.csv", t7 + rho if rho else t7),
             ("p3_x1_flip_by_wer.csv", x1), ("p3_predictions.csv", preds)]
    if cnn:
        files += [("p3_t3b_cnn_vs_char.csv", t3b), ("p3_t8_cnn_gold_sanity.csv", t8), ("p3_cnn_seed_predictions.csv", cnn_seed_rows(res)),
                  ("p3_cnn_training_log.csv", cnn_log_rows(res))]
    for name, rows in files:
        write_csv(out / name, rows)
    fig1_forest(res, out / "p3_fig1_drop_forest.png", verdicts)
    fig2_scatter(res, t7, out / "p3_fig2_wer_vs_drop.png", verdicts)
    fig3_per_class(res, out / "p3_fig3_per_class_sib.png", verdicts)
    versions = {k: metadata.version(k) for k in ("numpy", "scikit-learn", "scipy", "matplotlib")}
    meta = {"spec_commit": p3.SPEC_COMMIT, "amendment2_commit": p3.AMENDMENT2_COMMIT, "spec_sha256": p3._hashes(p3.SPEC)[1],
            "seed": res["seed"], "n_boot": res["n_boot"], "versions": versions, "python": platform.python_version(),
            "normaliser": mc.NORMALISER_VERSION, "input_hashes": res.get("hashes", {}), "results_file_hashes": res.get("files", {}),
            "invariance": res["invariance"], "gold_gate_check": res["gate"], "systems": [s["key"] for s in res["systems"]],
            "classifiers": list(kinds)}
    if cnn:
        log = cnn_log_rows(res)
        meta["versions"]["torch"] = res["cnn_meta"]["settings"]["torch"]
        meta["cnn"] = {**res["cnn_meta"], "models_trained": len(log), "training_seconds_total": sum(r["total_seconds"] for r in log),
                       "gold_sanity": verdicts}
    total = time.perf_counter() - t_start
    meta["runtime_s"] = {"load_and_check": res["timing"].get("load_and_check_s", 0.0), "fit_predict": res["timing"]["fit_predict_s"],
                         "bootstrap": res["timing"]["bootstrap_s"], "output": time.perf_counter() - t_out, "total": total}
    report = render_report(res, {"t1": t1, "t2": t2, "t3": t3, "t3b": t3b, "t4": t4, "t6": t6, "t7": t7, "t8": t8, "verdicts": verdicts}, rho, meta)
    (out / "P3_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    results = {"meta": meta, "empty_hypotheses": empties, "t1": t1, "t2": t2, "t3": t3, "t3b": t3b, "t4": t4, "t5": t5, "t6": t6, "t7": t7,
               "t8": t8, "rho": rho, "x1_exploratory": x1}
    (out / "p3_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=_py) + "\n", encoding="utf-8", newline="\n")
    expected = list(p3.OUTPUT_FILES) + (list(p3.CNN_OUTPUT_FILES) if cnn else [])
    missing = [f for f in expected if not (out / f).exists()]
    if missing:
        raise Stop(f"output files not written: {missing}")
    return results
