"""P3 tables, figures and report (spec section 7). Called by ``p3.main`` only after every stop condition passed.

No ranking and no average over systems is computed anywhere in this file. whisper-base (the failure floor) is
listed in its own row, last, and never enters a fit, a rank or an average. rho (spec 5) is computed only when
the four non-floor systems are all present, that is in the final report after week 2.
"""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from research.m2 import fullrun as fr, m2_common as mc, p3
from research.m2.p3 import BM, KINDS, SCOPES, SIB, Stop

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
SHORT = {"whisper-base": "whisper-base\n(greedy)", "whisper-large-v3-turbo": "turbo\n(greedy)", "xls-r-300m-bengali": "XLS-R\n(CTC)",
         "BanglaASR": "BanglaASR\n(greedy)", "whisper-large-v3": "whisper-large-v3\n(beam5)"}
LABEL_OFFSET = {"whisper-large-v3-turbo": (0, 10, "center"), "xls-r-300m-bengali": (-9, 10, "right"),
                "BanglaASR": (0, -11, "center"), "whisper-large-v3": (0, 10, "center")}
CHAR_COLOUR, WORD_COLOUR = "#2a78d6", "#eb6834"      # validated categorical slots 1 and 2 (dataviz skill)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def r4(x):
    return None if x is None else round(float(x), 4)


def ordered(systems: list[dict]) -> list[dict]:
    """Non-floor systems in the approved order, then the failure floor last."""
    return [s for s in systems if s["role"] != "failure_floor"] + [s for s in systems if s["role"] == "failure_floor"]


def sys_cols(s: dict) -> dict:
    return {"system": s["key"], "label": s["label"] + (" [failure floor]" if s["role"] == "failure_floor" else ""),
            "role": s["role"], "in_fit_and_rank": s["role"] != "failure_floor",
            "training_data": s["training"], "fleurs": s["fleurs"], "banglamuse": s["banglamuse"], "note": s["note"]}


def empty_counts(res: dict) -> dict:
    """system -> scope -> number of reported recordings whose normalised strict hypothesis is empty."""
    out = {}
    for s in res["systems"]:
        out[s["key"]] = {sc["id"]: sum(1 for r in res["scope_inputs"][sc["id"]]["recs"]
                                       if not p3.norm(res["hyps"][s["key"]][r["recording_id"]]))
                         for sc in SCOPES}
    return out


# ================================================================================= tables
def table_t1(res: dict) -> list[dict]:
    gate = json.loads((p3.GOLD_EXCL / "gold_gate.json").read_text(encoding="utf-8"))["results"]
    rows = []
    for sc in SCOPES:
        si, sco = res["scope_inputs"][sc["id"]], res["scores"][sc["id"]]
        for kind in KINDS:
            g = sco[f"gold|{kind}"]
            gg_ = gate[kind][sc["gate"]]["gold"]
            m7, acc = r4(g["macro7"]), r4(g["acc"])
            match = (m7 == gg_["macro_f1"]) and (acc == gg_["accuracy"])
            if not match:
                raise Stop(f"T1 {sc['id']}/{kind}: gold macro-F1 {m7} / accuracy {acc} differ from the gold gate "
                           f"{gg_['macro_f1']} / {gg_['accuracy']}")
            from research.m2 import gold_gate as gg
            rows.append({"scope": sc["id"], "classifier": kind, "recordings": len(si["recs"]), "groups": si["n_groups"],
                         "macro_f1": m7, "macro_f1_lo": gg.ci(g["d_macro7"])[0], "macro_f1_hi": gg.ci(g["d_macro7"])[1],
                         "accuracy": acc, "accuracy_lo": gg.ci(g["d_acc"])[0], "accuracy_hi": gg.ci(g["d_acc"])[1],
                         "gold_gate_macro_f1": gg_["macro_f1"], "gold_gate_accuracy": gg_["accuracy"], "matches_gold_gate": match})
    return rows


def table_t2(res: dict, scopes: list[str], empties: dict) -> list[dict]:
    rows = []
    for sc in scopes:
        sco = res["scores"][sc]
        for s in ordered(res["systems"]):
            for kind in KINDS:
                d = p3.drop_stats(sco, s["key"], kind)
                rows.append({**sys_cols(s), "scope": sc, "classifier": kind,
                             "macro_f1_gold": r4(d["gold"]), "macro_f1_asr": r4(d["asr"]), "drop": r4(d["drop"]),
                             "drop_lo": d["drop_ci"][0], "drop_hi": d["drop_ci"][1],
                             "accuracy_gold": r4(sco[f"gold|{kind}"]["acc"]), "accuracy_asr": r4(sco[f"{s['key']}|{kind}"]["acc"]),
                             "empty_hypotheses": empties[s["key"]][sc]})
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


def table_t4(res: dict) -> list[dict]:
    from research.m2 import gold_gate as gg
    rows = []
    for sc in ("sib_full", "sib_clean"):
        sco = res["scores"][sc]
        for kind in KINDS:
            g = sco[f"gold|{kind}"]
            rows.append({"row_type": "condition", "scope": sc, "condition": "gold", "label": "gold", "role": "gold", "classifier": kind,
                         "macro_f1_with": r4(g["macro7"]), "with_lo": gg.ci(g["d_macro7"])[0], "with_hi": gg.ci(g["d_macro7"])[1],
                         "macro_f1_without": r4(g["macro6"]), "without_lo": gg.ci(g["d_macro6"])[0], "without_hi": gg.ci(g["d_macro6"])[1]})
        for s in ordered(res["systems"]):
            for kind in KINDS:
                a = sco[f"{s['key']}|{kind}"]
                dw = p3.drop_stats(sco, s["key"], kind, "macro7")
                do = p3.drop_stats(sco, s["key"], kind, "macro6")
                rows.append({**sys_cols(s), "row_type": "condition", "scope": sc, "condition": s["key"], "classifier": kind,
                             "macro_f1_with": r4(a["macro7"]), "with_lo": dw["asr_ci"][0], "with_hi": dw["asr_ci"][1],
                             "macro_f1_without": r4(a["macro6"]), "without_lo": do["asr_ci"][0], "without_hi": do["asr_ci"][1],
                             "drop_with": r4(dw["drop"]), "drop_with_lo": dw["drop_ci"][0], "drop_with_hi": dw["drop_ci"][1],
                             "drop_without": r4(do["drop"]), "drop_without_lo": do["drop_ci"][0], "drop_without_hi": do["drop_ci"][1]})
            cw, co = p3.cvw_stats(sco, s["key"], "macro7"), p3.cvw_stats(sco, s["key"], "macro6")
            rows.append({**sys_cols(s), "row_type": "char_vs_word", "scope": sc, "condition": s["key"], "classifier": "word-char",
                         "word_minus_char_with": r4(cw["diff"]), "cvw_with_lo": cw["ci"][0], "cvw_with_hi": cw["ci"][1],
                         "word_minus_char_without": r4(co["diff"]), "cvw_without_lo": co["ci"][0], "cvw_without_hi": co["ci"][1]})
    return rows


def table_t5(res: dict) -> list[dict]:
    rows = []
    for sc in SCOPES:
        sco = res["scores"][sc["id"]]
        for kind in KINDS:
            conds = [("gold", None)] + [(s["key"], s) for s in ordered(res["systems"])]
            for cond, s in conds:
                for label, v in sco[f"{cond}|{kind}"]["per_class"].items():
                    rows.append({**(sys_cols(s) if s else {"system": "gold", "label": "gold", "role": "gold"}),
                                 "scope": sc["id"], "classifier": kind, "class": label, "precision": r4(v["precision"]),
                                 "recall": r4(v["recall"]), "f1": r4(v["f1"]), "support": v["support"]})
    return rows


def table_t6(res: dict, empties: dict) -> list[dict]:
    return [r for r in table_t2(res, ["banglamuse_neardup"], empties)]


def scope_wer_cer(res: dict, system_key: str, scope: str) -> dict:
    ref = {r["recording_id"]: r["reference"] for r in res["inputs"]["manifest"]}
    recs = res["scope_inputs"][scope]["recs"]
    s = mc.pooled_error_rates([ref[r["recording_id"]] for r in recs], [res["hyps"][system_key][r["recording_id"]] for r in recs], "strict")
    return {"wer": s["wer"], "cer": s["cer"], "cer_grapheme": s["cer_grapheme"]}


def rho_rows(rows: list[dict]) -> list[dict]:
    """Spec 5: Spearman rho between strict WER and drop across the non-floor systems, descriptive only.
    Computed only when all four non-floor systems are present (after week 2); the failure floor is never a point."""
    fit_keys = {r["system"] for r in rows if r["in_fit_and_rank"]}
    if len(fit_keys) != 4:
        return []
    out = []
    for sc in PRIMARY_SCOPES:
        for kind in KINDS:
            pts = [r for r in rows if r["scope"] == sc and r["in_fit_and_rank"]]
            out.append({"scope": sc, "classifier": kind, "systems": len(pts),
                        "spearman_rho": r4(p3.spearman([r["wer_strict"] for r in pts], [r[f"drop_{kind}"] for r in pts])),
                        "note": "descriptive; 4 points; whisper-base excluded; no p-value"})
    return out


def table_t7(res: dict) -> tuple[list[dict], list[dict]]:
    rows = []
    for sc in PRIMARY_SCOPES:
        sco = res["scores"][sc]
        for s in ordered(res["systems"]):
            e = scope_wer_cer(res, s["key"], sc)
            dc, dw = p3.drop_stats(sco, s["key"], "char"), p3.drop_stats(sco, s["key"], "word")
            rows.append({**sys_cols(s), "scope": sc, "wer_strict": r4(e["wer"]), "cer_strict": r4(e["cer"]),
                         "cer_grapheme_strict": r4(e["cer_grapheme"]), "drop_char": r4(dc["drop"]), "drop_char_lo": dc["drop_ci"][0],
                         "drop_char_hi": dc["drop_ci"][1], "drop_word": r4(dw["drop"]), "drop_word_lo": dw["drop_ci"][0],
                         "drop_word_hi": dw["drop_ci"][1]})
    rho = rho_rows(rows)
    return rows, rho


def table_x1(res: dict) -> list[dict]:
    """Exploratory: pooled over the non-floor systems; flip rate against the gold-text prediction, by recording WER bin."""
    ref = {r["recording_id"]: r["reference"] for r in res["inputs"]["manifest"]}
    out = []
    for sc in PRIMARY_SCOPES:
        si = res["scope_inputs"][sc]
        run = next(r for r in p3.RUNS if r["name"] == next(x for x in SCOPES if x["id"] == sc)["run"])
        gold, asr = res["preds"][run["name"]]
        for kind in KINDS:
            cells = {b: [0, 0, 0] for b, _ in p3.BINS}
            for s in res["systems"]:
                if s["role"] == "failure_floor":
                    continue
                for r in si["recs"]:
                    e = mc.utterance_errors(ref[r["recording_id"]], res["hyps"][s["key"]][r["recording_id"]], "strict")
                    w = (e["word_sub"] + e["word_del"] + e["word_ins"]) / e["word_total"] if e["word_total"] else 0.0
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
    rows = []
    for run in p3.RUNS:
        gold, asr = res["preds"][run["name"]]
        sents = {s["sentence_id"]: s for s in res["inputs"]["sentences"][run["dataset"]]}
        for r in res["inputs"]["reported"]:
            if r["dataset"] != run["dataset"]:
                continue
            s = sents[r["sentence_id"]]
            row = {"dataset": run["dataset"], "run": run["run"], "recording_id": r["recording_id"], "sentence_id": r["sentence_id"],
                   "group": s[run["group_key"]], "fold": s[run["fold_key"]], "label": r["label"],
                   "clean_subset": int(run["dataset"] == SIB and r["fleurs_split"] in ("dev", "test")),
                   "gold_char": gold["char"][r["sentence_id"]], "gold_word": gold["word"][r["sentence_id"]]}
            for sy in res["systems"]:
                row[f"{sy['key']}_char"] = asr["char"][sy["key"]][r["recording_id"]]
                row[f"{sy['key']}_word"] = asr["word"][sy["key"]][r["recording_id"]]
                row[f"{sy['key']}_empty"] = int(not p3.norm(res["hyps"][sy["key"]][r["recording_id"]]))
            rows.append(row)
    return rows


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


def fig1_forest(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    systems = ordered(res["systems"])
    ypos, y = {}, 0.0
    for s in systems:
        if s["role"] == "failure_floor":
            y += 0.7                                         # a gap sets the floor row apart
        ypos[s["key"]] = y
        y += 1.0
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.55 * len(systems) + 2.6), sharey=True, facecolor=SURFACE)
    for ax, sc in zip(axes, MAIN_SCOPES):
        _style(ax)
        sco = res["scores"][sc]
        for s in systems:
            for kind, colour, marker, dy in (("char", CHAR_COLOUR, "o", -0.15), ("word", WORD_COLOUR, "D", 0.15)):
                d = p3.drop_stats(sco, s["key"], kind)
                yy = ypos[s["key"]] + dy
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
    handles = [Line2D([0], [0], color=CHAR_COLOUR, marker="o", linewidth=2, markersize=7, label="char classifier"),
               Line2D([0], [0], color=WORD_COLOUR, marker="D", linewidth=2, markersize=7, label="word classifier")]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    fig.suptitle("P3 F1: macro-F1 lost when the classifier reads ASR text instead of the reference", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig2_scatter(res: dict, t7: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.1), facecolor=SURFACE)
    floors = []
    for ax, sc in zip(axes, PRIMARY_SCOPES):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        rows = [r for r in t7 if r["scope"] == sc]
        for r in rows:
            for kind, colour, marker in (("char", CHAR_COLOUR, "o"), ("word", WORD_COLOUR, "D")):
                x, yv = 100 * r["wer_strict"], r[f"drop_{kind}"]
                if r["in_fit_and_rank"]:
                    ax.plot(x, yv, marker=marker, markersize=8, color=colour, markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none", zorder=3)
                else:                                          # the floor: a reference line, not a point in the cloud
                    ax.axhline(yv, color=colour, linewidth=1, linestyle=":", zorder=1)
            if r["in_fit_and_rank"]:
                name = SHORT[r["system"]] + ("\n(see limitation)" if r["system"] == "whisper-large-v3-turbo" else "")
                dx, dy, ha = LABEL_OFFSET[r["system"]]
                ax.annotate(name, (100 * r["wer_strict"], max(r["drop_char"], r["drop_word"])), textcoords="offset points",
                            xytext=(dx, dy), ha=ha, va="top" if dy < 0 else "bottom", fontsize=8, color=INK2)
        floor = next(r for r in rows if not r["in_fit_and_rank"])
        floors.append(f"{SCOPE_TITLE[sc]}: strict WER {100 * floor['wer_strict']:.0f} %")
        ax.set_title(SCOPE_TITLE[sc], fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("strict-view WER, % (same recordings)", fontsize=9, color=INK2)
        ax.set_ylabel("macro-F1 drop", fontsize=9, color=INK2)
        ax.set_xlim(left=0)
        ax.margins(y=0.18)
    handles = [Line2D([0], [0], color=CHAR_COLOUR, marker="o", linestyle="none", markersize=8, label="char classifier"),
               Line2D([0], [0], color=WORD_COLOUR, marker="D", linestyle="none", markersize=8, label="word classifier")]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, ncol=2, labelcolor=INK)
    fig.suptitle("P3 F2: ASR error against downstream drop (points only; no fitted line)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Dotted lines: whisper-base, the failure floor, at its own drop (" + "; ".join(floors) +
             "). It is not part of any comparison.", fontsize=8, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig3_per_class(res: dict, path: Path) -> None:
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
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
    for ax, kind in zip(axes, KINDS):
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
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if mat[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([names.get(c, "") for c in cols], fontsize=8, color=INK)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=9, color=INK)
        ax.set_title(f"{kind} classifier", fontsize=10.5, color=INK, loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("P3 F3: SIB-Fleurs full, per-class F1, gold and each ASR system (failure floor set apart on the right)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# =================================================================================== report
def render_report(res: dict, tabs: dict, rho: list[dict], meta: dict) -> str:
    final = bool(rho)
    sysl = ordered(res["systems"])
    keys = [s["key"] for s in sysl]
    L = ["# P3 report: downstream classification on gold versus ASR transcripts", "",
         f"Specification: `P3_SPEC.md`, frozen at `{p3.SPEC_COMMIT}` (SHA-256 of the file `{meta['spec_sha256'][:12]}`). "
         f"{'Final report, all five systems.' if final else 'Week-1 report: four systems; whisper-large-v3 is added after week 2 under the same specification.'}",
         "", "## Settings and checks", "",
         f"- Classifiers: `gold_gate.make_model(\"char\")` and `make_model(\"word\")`, trained on gold transcripts (strict view) with the frozen sentence-grouped 5 folds; "
         "`asr_dev` sentences stay in training and are in no test set. The same fold model scores gold and every ASR system.",
         f"- Intervals: paired 95 % sentence-group bootstrap, {res['n_boot']:,} draws, seed {res['seed']}, the same draws for gold, every system and both classifiers within a scope.",
         "- Reported test recordings: 3,752 BanglaMUSE and 2,004 SIB-Fleurs (606 in the clean subset); `asr_dev` and the 8 recordings over 30 s are excluded.",
         f"- Systems and decoding (`decoding_decision.json`): " + "; ".join(f"{s['label']}" for s in sysl) + ".",
         "- Stop conditions of spec section 9: **all passed** (frozen hashes, exactly one hypothesis per reported recording per system, gold predictions identical "
         "to the gold gate without the 8 recordings, no `asr_dev` or excluded recording scored).",
         f"- Invariance: scoring only {meta['invariance']['checked_systems']} gives numbers identical to the full run, bit for bit "
         f"({'checked' if len(keys) > 2 else 'not applicable with two systems'}).",
         f"- Gold predictions against the gold gate: " + ", ".join(f"{k}: {v['mismatches']} of {v['recordings']:,} differ" for k, v in res["gate"].items()) + ".",
         "", "Limitations stated with every result (spec section 8):", "",
         "- **turbo is greedy, not beam5** (decision 14); its numbers are not the model's best decoding.",
         "- **whisper-base is a failure floor** (decision 15): no Bengali script under forced `bn`. It is listed last in each table, and is outside every fit, ranking and average.",
         "- **FLEURS:** training on FLEURS cannot be ruled out for the Whisper checkpoints and for BanglaASR's Whisper-small base; the SIB-Fleurs clean subset is the comparison free of it.",
         "- **BanglaMUSE:** no system can have been trained on it (every revision predates it) and the source has no published split; the origin of the sentences is undocumented, "
         "a low residual risk for web-scale Whisper data, stated once here for every BanglaMUSE comparison.",
         "- Training data per system (from the model cards, spec 1a): " + " ".join(f"**{s['key']}**: {TR_SHORT[s['key']]}." for s in sysl),
         "", "## T1. Gold baseline (must equal the gold gate without the 8 recordings)", "",
         "Point values equal the gold gate's to four decimals in every row. The intervals here use 5,000 draws and seed 20261118, so they differ slightly from the gold gate's 10,000-draw intervals.", "",
         md_table(tabs["t1"], [("scope", "Scope"), ("classifier", "Classifier"), ("recordings", "Recordings"), ("groups", "Groups"),
                               ("macro_f1", "Macro-F1"), ("accuracy", "Accuracy"), ("gold_gate_macro_f1", "Gold gate macro-F1"),
                               ("matches_gold_gate", "Equal")],
                  lambda r, k: f"{r['macro_f1']:.4f} [{r['macro_f1_lo']:.3f}, {r['macro_f1_hi']:.3f}]" if k == "macro_f1" else
                  (f"{r['accuracy']:.4f} [{r['accuracy_lo']:.3f}, {r['accuracy_hi']:.3f}]" if k == "accuracy" else r.get(k))),
         "", "## T2. Main result: macro-F1 drop (gold minus ASR)", "",
         "A positive drop means the ASR text is classified worse. Intervals are 95 % paired bootstrap intervals. "
         "The last row of each block is the failure floor.", ""]
    for sc in MAIN_SCOPES:
        L += [f"### {SCOPE_TITLE[sc]}" + (" (sensitivity)" if sc == "sib_clean" else ""), "",
              md_table([r for r in tabs["t2"] if r["scope"] == sc],
                       [("label", "System"), ("classifier", "Classifier"), ("macro_f1_gold", "Gold macro-F1"), ("macro_f1_asr", "ASR macro-F1"),
                        ("drop", "Drop [95 %]"), ("accuracy_gold", "Gold acc."), ("accuracy_asr", "ASR acc."), ("empty_hypotheses", "Empty hyp."),
                        ("training", "Training data")],
                       lambda r, k: interval(r, "drop", "drop_lo", "drop_hi") if k == "drop" else
                       (TR_SHORT[r["system"]] if k == "training" else r.get(k))), ""]
    L += ["## T3. Char versus word", "",
          "drop(word) minus drop(char); positive means the word classifier loses more. It is read as \"word loses more\" only when the interval lies above zero.", "",
          md_table(tabs["t3"], [("scope", "Scope"), ("label", "System"), ("drop_char", "Drop char"), ("drop_word", "Drop word"),
                                ("diff", "Word minus char [95 %]"), ("word_loses_more", "Word loses more"), ("char_loses_more", "Char loses more")],
                   lambda r, k: interval(r, "word_minus_char", "lo", "hi") if k == "diff" else r.get(k)), "",
          "## T4. SIB-Fleurs without the `entertainment` class", "",
          "No retraining: 7-class predictions unchanged. \"Without\" is the mean F1 of the other six classes from the same confusion matrix. "
          "Gold F1 of `entertainment` is already low (0.46 char, 0.16 word on the full set; 0.34 and 0.10 on the clean subset), so a drop there says little about ASR.", ""]
    for sc in ("sib_full", "sib_clean"):
        cond = [r for r in tabs["t4"] if r["scope"] == sc and r["row_type"] == "condition"]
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
    L += ["## T5. Per-class results", "", "Point values for every scope, classifier, condition and class: `p3_t5_per_class.csv`. Figure F3 shows SIB-Fleurs full.", "",
          "## T6. BanglaMUSE with near-duplicate sentences merged (sensitivity)", "",
          md_table(tabs["t6"], [("label", "System"), ("classifier", "Classifier"), ("macro_f1_gold", "Gold macro-F1"), ("macro_f1_asr", "ASR macro-F1"),
                                ("drop", "Drop [95 %]")],
                   lambda r, k: interval(r, "drop", "drop_lo", "drop_hi") if k == "drop" else r.get(k)), "",
          "## T7. ASR error against drop", "",
          "One row per system on the primary scopes. The failure floor is the last row of each block and is outside every fit. Strict-view WER and CER of the same recordings.", "",
          md_table(tabs["t7"], [("scope", "Scope"), ("label", "System"), ("wer_strict", "WER"), ("cer_strict", "CER"), ("dc", "Drop char [95 %]"), ("dw", "Drop word [95 %]")],
                   lambda r, k: interval(r, "drop_char", "drop_char_lo", "drop_char_hi") if k == "dc" else
                   (interval(r, "drop_word", "drop_word_lo", "drop_word_hi") if k == "dw" else r.get(k))), ""]
    if final:
        L += ["Spearman rho between strict WER and drop, across the four non-floor systems (descriptive; four points; no p-value; whisper-base excluded):", "",
              md_table(rho, [("scope", "Scope"), ("classifier", "Classifier"), ("systems", "Points"), ("spearman_rho", "rho")]), ""]
    else:
        L += ["rho is not computed in this report: spec section 5 allows it only with the four non-floor systems, after week 2.", ""]
    L += ["## Figures", "", "- `p3_fig1_drop_forest.png` (F1): the drop with 95 % intervals, per system, scope and classifier; the failure floor set apart.",
          "- `p3_fig2_wer_vs_drop.png` (F2): strict WER against the drop, points only (no fitted line); the failure floor drawn as dotted reference lines.",
          "- `p3_fig3_per_class_sib.png` (F3): SIB-Fleurs full, per-class F1, gold and each system.", "",
          "## Exploratory (not a result)", "",
          "`p3_x1_flip_by_wer.csv` (X1): recording-level view pooled over the non-floor systems, by the recording's own WER bin: the share of recordings whose ASR prediction "
          "differs from the gold-text prediction. No intervals. It is exploratory and supports no claim.", "",
          "## Run", "", f"- Python {platform.python_version()}, numpy {meta['versions']['numpy']}, scikit-learn {meta['versions']['scikit-learn']}, "
          f"scipy {meta['versions']['scipy']}, matplotlib {meta['versions']['matplotlib']}; normaliser {mc.NORMALISER_VERSION}.",
          f"- Runtime on CPU: {meta['runtime_s']['total']:.0f} s (load and checks {meta['runtime_s']['load_and_check']:.0f} s, model fits and predictions {meta['runtime_s']['fit_predict']:.0f} s, "
          f"bootstrap {meta['runtime_s']['bootstrap']:.0f} s, tables and figures {meta['runtime_s']['output']:.0f} s).", ""]
    return "\n".join(L)


def write_all(res: dict, out: Path, t_start: float) -> dict:
    from importlib import metadata

    t_out = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    empties = empty_counts(res)
    t1 = table_t1(res)                                          # raises Stop if gold differs from the gold gate
    t2 = table_t2(res, MAIN_SCOPES, empties)
    t3 = table_t3(res, MAIN_SCOPES)
    t4 = table_t4(res)
    t5 = table_t5(res)
    t6 = table_t6(res, empties)
    t7, rho = table_t7(res)
    x1 = table_x1(res)
    preds = predictions_rows(res)
    for name, rows in (("p3_t1_gold.csv", t1), ("p3_t2_drop.csv", t2), ("p3_t3_char_vs_word.csv", t3), ("p3_t4_entertainment.csv", t4),
                       ("p3_t5_per_class.csv", t5), ("p3_t6_neardup.csv", t6), ("p3_t7_wer_vs_drop.csv", t7 + rho if rho else t7),
                       ("p3_x1_flip_by_wer.csv", x1), ("p3_predictions.csv", preds)):
        write_csv(out / name, rows)
    fig1, fig2, fig3 = out / "p3_fig1_drop_forest.png", out / "p3_fig2_wer_vs_drop.png", out / "p3_fig3_per_class_sib.png"
    fig1_forest(res, fig1)
    fig2_scatter(res, t7, fig2)
    fig3_per_class(res, fig3)
    versions = {k: metadata.version(k) for k in ("numpy", "scikit-learn", "scipy", "matplotlib")}
    total = time.perf_counter() - t_start
    runtime = {"load_and_check": res["timing"]["load_and_check_s"], "fit_predict": res["timing"]["fit_predict_s"],
               "bootstrap": res["timing"]["bootstrap_s"], "output": time.perf_counter() - t_out, "total": total}
    meta = {"spec_commit": p3.SPEC_COMMIT, "spec_sha256": p3._hashes(p3.SPEC)[1], "seed": res["seed"], "n_boot": res["n_boot"],
            "versions": versions, "python": platform.python_version(), "normaliser": mc.NORMALISER_VERSION,
            "input_hashes": res["hashes"], "results_file_hashes": res["files"], "invariance": res["invariance"],
            "gold_gate_check": res["gate"], "systems": [s["key"] for s in res["systems"]], "runtime_s": runtime}
    report = render_report(res, {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t6": t6, "t7": t7}, rho, meta)
    (out / "P3_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    results = {"meta": meta, "empty_hypotheses": empties, "t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5, "t6": t6, "t7": t7,
               "rho": rho, "x1_exploratory": x1}
    (out / "p3_results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=_py) + "\n", encoding="utf-8", newline="\n")
    missing = [f for f in p3.OUTPUT_FILES if not (out / f).exists()]
    if missing:
        raise Stop(f"output files not written: {missing}")
    return results
