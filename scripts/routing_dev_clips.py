"""Synthetic dev clips for the B1 language-routing thresholds (milestone item 4; owner decision 6, 2026-11-30).

The thresholds of transcription/language_router.py (ROUTING_P_HIGH, ROUTING_MIN_RUN_S) are set on synthetic
clips made of FLEURS utterances (google/fleurs, CC-BY-4.0; Bengali bn_in and English en_us, test split, pinned
revision): utterances of one language are concatenated, then utterances of the other, with digital silence in
between, so every switch point is known. The M2 recordings are NOT used (evaluation set, research-only consent),
and neither are the real check videos (c6_en_10min, c6_bn_10min, the 2026-11-23 vlog), which only serve the final
real-video check.

    uv run --group research python scripts/routing_dev_clips.py build     # 20 clips (14 mixed + 6 single-language) -> WAV + truth
    uv run --group research python scripts/routing_dev_clips.py detect    # Whisper base probabilities per segment, cached
    uv run --group research python scripts/routing_dev_clips.py tune      # grid on the 12 tuning clips, report on the 8 held-out ones
    uv run --group research python scripts/routing_dev_clips.py all

Audio goes to research/data/b1_dev_clips/ (git-ignored). The results (small json and md) go to docs/b1_routing/.

Clip design (fixed seed, so a rerun gives the same clips): a mixed clip has 4 to 7 turns that alternate between the
languages; a turn is 1 to 3 utterances (3 to 20 s each, each scaled to the same loudness so loudness is no cue); 0.7 s of
digital silence separates utterances, which is above the 0.5 s the segmenter needs. A true switch point is the middle of
the silence between two turns of different languages. The utterances of the tuning clips and of the held-out clips are
disjoint (the pool of each language is split in half by a seeded shuffle).

Limits worth knowing: these clips switch language at a silence, between sentences. Real code-mixed speech often
switches inside a sentence and without a pause, and no setting of these thresholds can fix that.
"""

import argparse
import io
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from transcription import language_router as lr  # noqa: E402

SR = 16000
SEED = 20261130
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
CONFIGS = {"bn": "bn_in", "en": "en_us"}
GAP_S = 0.7
TARGET_RMS = 0.05
N_MIXED, N_SINGLE = 14, 6                      # 20 clips: the first 9 mixed + 3 single are tuning clips, the rest held out
TUNE_MIXED, TUNE_SINGLE = 9, 3
OUT = ROOT / "research" / "data" / "b1_dev_clips"
RESULTS = ROOT / "docs" / "b1_routing"
TOLERANCE_S = 2.0                              # a predicted boundary within this of a true switch point counts as that switch
P_HIGH_GRID = [0.55, 0.60, 0.70, 0.80, 0.90]
MIN_RUN_GRID = [2.0, 3.0, 4.0, 5.0]


def shard(lang: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download("google/fleurs", f"parquet-data/{CONFIGS[lang]}/test-00000-of-00001.parquet",
                                repo_type="dataset", revision=FLEURS_REV))


def decode_wav(data: bytes) -> np.ndarray:
    """FLEURS stores its audio as WAV (float32 in these shards): decoded with soundfile, 16 kHz mono expected."""
    import soundfile as sf
    x, rate = sf.read(io.BytesIO(data), dtype="float32")
    assert rate == SR and x.ndim == 1, f"unexpected FLEURS audio format: {rate} Hz, shape {x.shape}"
    return x


def normalise(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x ** 2))) or 1.0
    return np.clip(x * (TARGET_RMS / rms), -1.0, 1.0).astype("float32")


def pools(rng) -> dict:
    """{lang: {"tune": [row ids], "held": [row ids]}}: usable utterances (3 to 20 s) split in half by a seeded shuffle."""
    import pyarrow.parquet as pq
    out = {}
    for lang in CONFIGS:
        table = pq.read_table(shard(lang), columns=["id", "num_samples"]).to_pydict()
        ids = [i for i, n in zip(table["id"], table["num_samples"]) if 3.0 <= n / SR <= 20.0]
        ids = sorted(set(ids))
        rng.shuffle(ids)
        half = len(ids) // 2
        out[lang] = {"tune": ids[:half], "held": ids[half:]}
    return out


def plan_clips(rng, pool) -> list[dict]:
    """The recipe of each clip: [{"name", "split", "turns": [{"lang", "ids": [...]}]}], no audio yet."""
    clips = []
    cursor = {(lang, split): 0 for lang in CONFIGS for split in ("tune", "held")}

    def take(lang, split, n):
        i = cursor[(lang, split)]
        cursor[(lang, split)] += n
        return pool[lang][split][i:i + n]

    def mixed(split, k):
        first = ["bn", "en"][int(rng.integers(2))]
        langs = [first if t % 2 == 0 else ("en" if first == "bn" else "bn") for t in range(int(rng.integers(4, 8)))]
        return {"name": f"mixed_{split}_{k:02d}", "split": split,
                "turns": [{"lang": lang, "ids": take(lang, split, int(rng.integers(1, 4)))} for lang in langs]}

    def single(split, k, lang):
        return {"name": f"single_{lang}_{split}_{k:02d}", "split": split,
                "turns": [{"lang": lang, "ids": take(lang, split, int(rng.integers(5, 9)))}]}

    for k in range(N_MIXED):
        clips.append(mixed("tune" if k < TUNE_MIXED else "held", k))
    for k in range(N_SINGLE):
        clips.append(single("tune" if k < TUNE_SINGLE else "held", k, ["bn", "en"][k % 2]))
    return clips


def build(args):
    import pyarrow.parquet as pq
    rng = np.random.default_rng(SEED)
    pool = pools(rng)
    clips = plan_clips(rng, pool)
    wanted = {lang: {i for c in clips for t in c["turns"] if t["lang"] == lang for i in t["ids"]} for lang in CONFIGS}
    audio = {lang: {} for lang in CONFIGS}
    for lang in CONFIGS:
        pf = pq.ParquetFile(shard(lang))
        for batch in pf.iter_batches(batch_size=16, columns=["id", "audio"]):
            for row in batch.to_pylist():
                if row["id"] in wanted[lang]:
                    audio[lang][row["id"]] = normalise(decode_wav(row["audio"]["bytes"]))
        missing = wanted[lang] - set(audio[lang])
        assert not missing, f"{lang}: utterances not found: {sorted(missing)[:5]}"
    OUT.mkdir(parents=True, exist_ok=True)
    truth = []
    gap = np.zeros(int(GAP_S * SR), dtype="float32")
    for clip in clips:
        pieces, cursor, utts, turn_ends = [], 0.0, [], []
        for t_index, turn in enumerate(clip["turns"]):
            for uid in turn["ids"]:
                x = audio[turn["lang"]][uid]
                utts.append({"id": uid, "lang": turn["lang"], "start": round(cursor, 3), "end": round(cursor + len(x) / SR, 3), "turn": t_index})
                pieces += [x, gap]
                cursor += len(x) / SR + GAP_S
            turn_ends.append(cursor - GAP_S / 2)          # the middle of the silence after the turn
        switches = [round(turn_ends[i], 3) for i in range(len(clip["turns"]) - 1) if clip["turns"][i]["lang"] != clip["turns"][i + 1]["lang"]]
        wav = np.concatenate(pieces[:-1])                  # no trailing gap
        pcm = (np.clip(wav, -1, 1) * 32767).round().astype("<i2")
        with wave.open(str(OUT / f"{clip['name']}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
        truth.append({"name": clip["name"], "split": clip["split"], "duration_s": round(len(wav) / SR, 2), "utterances": utts, "switches": switches})
    (OUT / "truth.json").write_text(json.dumps({"seed": SEED, "fleurs_revision": FLEURS_REV, "gap_s": GAP_S, "clips": truth}, indent=1), encoding="utf-8")
    print(f"built {len(truth)} clips in {OUT}: {sum(len(c['switches']) for c in truth)} true switches, "
          f"{sum(c['duration_s'] for c in truth) / 60:.1f} min of audio")


def detect(args):
    import whisper
    from transcription.segmenter import segment_audio
    truth = json.loads((OUT / "truth.json").read_text(encoding="utf-8"))
    model = whisper.load_model(config.WHISPER_MODEL)
    out = []
    t0 = time.time()
    for clip in truth["clips"]:
        with wave.open(str(OUT / f"{clip['name']}.wav")) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768.0
        segments, n_silences = segment_audio(audio)
        probs = lr.detect_segment_probs(model, audio, segments)
        out.append({"name": clip["name"], "segments": [list(s) for s in segments], "probs": probs, "silences": n_silences})
        print(f"{clip['name']}: {len(segments)} segments  ({time.time() - t0:.0f} s)", flush=True)
    (OUT / "detect.json").write_text(json.dumps({"whisper_model": config.WHISPER_MODEL, "clips": out}), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ evaluation
def truth_label(segment, utterances) -> str:
    """The language of the utterance that overlaps the segment most."""
    best, lang = -1.0, None
    for u in utterances:
        overlap = min(segment[1], u["end"]) - max(segment[0], u["start"])
        if overlap > best:
            best, lang = overlap, u["lang"]
    return lang


def boundaries(runs, segments) -> list[float]:
    """Predicted switch points: the middle of the gap between two neighbouring runs (they differ in language by construction)."""
    return [(a["end"] + b["start"]) / 2 for a, b in zip(runs, runs[1:])]


def match(true_points, predicted) -> list[tuple[float, float]]:
    """Greedy one-to-one match of true switch points to predicted boundaries within TOLERANCE_S, nearest pairs first."""
    pairs = sorted((abs(t - p), t, p) for t in true_points for p in predicted if abs(t - p) <= TOLERANCE_S)
    used_t, used_p, out = set(), set(), []
    for _, t, p in pairs:
        if t in used_t or p in used_p:
            continue
        used_t.add(t); used_p.add(p); out.append((t, p))
    return out


def evaluate_clip(truth_clip, det_clip, p_high, min_run_s, guard="none", floor=None, nospeech_max=None) -> dict:
    """Part 1 (clean clips) is evaluated with the guard off, whatever config.ROUTING_GUARD says, so it stays reproducible."""
    segments = [tuple(s) for s in det_clip["segments"]]
    plan = lr.plan_runs(segments, det_clip["probs"], p_high=p_high, min_run_s=min_run_s, guard=guard, floor=floor, nospeech_max=nospeech_max)
    truth_labels = [truth_label(s, truth_clip["utterances"]) for s in segments]
    dur = [b - a for a, b in segments]
    if plan["fallback"]:
        return {"fallback": True, "n_true": len(truth_clip["switches"]), "tp": 0, "predicted": 0, "errors": [],
                "acc_s": 0.0, "dur": sum(dur), "raw_uncertain_s": sum(dur), "raw_wrong_s": 0.0, "language": "fallback", "n_seg": len(segments)}
    final = plan["labels"]
    acc_s = sum(d for d, f, t in zip(dur, final, truth_labels) if f == t)
    raw_unc = sum(d for d, r in zip(dur, plan["labels_raw"]) if r is None)
    raw_wrong = sum(d for d, r, t in zip(dur, plan["labels_raw"], truth_labels) if r is not None and r != t)
    pred = boundaries(plan["runs"], segments)
    pairs = match(truth_clip["switches"], pred)
    return {"fallback": False, "n_true": len(truth_clip["switches"]), "tp": len(pairs), "predicted": len(pred),
            "errors": [abs(t - p) for t, p in pairs], "acc_s": acc_s, "dur": sum(dur), "raw_uncertain_s": raw_unc, "raw_wrong_s": raw_wrong,
            "language": lr.result_language(lr.language_shares(plan["runs"], segments)), "n_seg": len(segments)}


def summarise(rows) -> dict:
    n_true, tp, predicted = sum(r["n_true"] for r in rows), sum(r["tp"] for r in rows), sum(r["predicted"] for r in rows)
    errors = sorted(e for r in rows for e in r["errors"])
    recall = tp / n_true if n_true else float("nan")
    precision = tp / predicted if predicted else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    dur = sum(r["dur"] for r in rows)
    return {
        "clips": len(rows), "true_switches": n_true, "predicted_switches": predicted, "matched": tp,
        "switch_recall": round(recall, 3), "switch_precision": round(precision, 3), "switch_f1": round(f1, 3),
        "false_switches": predicted - tp, "missed_switches": n_true - tp,
        "boundary_error_s": {"median": round(float(np.median(errors)), 3) if errors else None,
                             "mean": round(float(np.mean(errors)), 3) if errors else None,
                             "max": round(float(max(errors)), 3) if errors else None},
        "segment_time_accuracy": round(sum(r["acc_s"] for r in rows) / dur, 4) if dur else None,
        "raw_uncertain_share": round(sum(r["raw_uncertain_s"] for r in rows) / dur, 4) if dur else None,
        "raw_wrong_share": round(sum(r["raw_wrong_s"] for r in rows) / dur, 4) if dur else None,
        "fallback_clips": sum(r["fallback"] for r in rows),
    }


def run_config(clips, p_high, min_run_s) -> dict:
    return summarise([evaluate_clip(t, d, p_high, min_run_s) for t, d in clips])


def tune(args):
    truth = {c["name"]: c for c in json.loads((OUT / "truth.json").read_text(encoding="utf-8"))["clips"]}
    det = {c["name"]: c for c in json.loads((OUT / "detect.json").read_text(encoding="utf-8"))["clips"]}
    split = {s: [(truth[n], det[n]) for n in truth if truth[n]["split"] == s] for s in ("tune", "held")}
    mixed_only = lambda clips: [(t, d) for t, d in clips if t["switches"]]
    grid = []
    for p_high in P_HIGH_GRID:
        for min_run_s in MIN_RUN_GRID:
            grid.append({"p_high": p_high, "min_run_s": min_run_s, "tune": run_config(split["tune"], p_high, min_run_s)})
    # Rule 1 (written before looking at any result): highest switch F1 on the tuning clips; ties by the fewest false switches,
    # then by segment-time accuracy, then by the lower p_high and the lower min_run_s (the least extreme setting).
    key = lambda g: (-g["tune"]["switch_f1"], g["tune"]["false_switches"], -g["tune"]["segment_time_accuracy"], g["p_high"], g["min_run_s"])
    best = min(grid, key=key)
    rule1 = {"p_high": best["p_high"], "min_run_s": best["min_run_s"]}
    default = {"p_high": config.ROUTING_P_HIGH, "min_run_s": config.ROUTING_MIN_RUN_S}
    # Rule 2 (added after the grid was seen, because the grid is a plateau and rule 1 then picks the least extreme setting,
    # which is the riskiest one for noisy real audio): if the plan's proposal lies inside the plateau (tuning F1 within 0.02 of
    # the best, no more false switches than the best), keep it; otherwise use rule 1.
    plateau = [g for g in grid if g["tune"]["switch_f1"] >= best["tune"]["switch_f1"] - 0.02 and g["tune"]["false_switches"] <= best["tune"]["false_switches"]]
    in_plateau = any(g["p_high"] == default["p_high"] and g["min_run_s"] == default["min_run_s"] for g in plateau)
    chosen = default if in_plateau else rule1
    held = run_config(split["held"], **chosen)
    held_grid = {f"{g['p_high']}/{g['min_run_s']}": run_config(split["held"], g["p_high"], g["min_run_s"]) for g in grid}
    all_probs = [(p, d["segments"][i]) for d in det.values() for i, p in enumerate(d["probs"])]
    masses = [lr.p_bn_from_probs(p)[1] for p, _ in all_probs]
    rows_final = [evaluate_clip(t, d, **chosen) for t, d in split["held"]]
    clip_language = {t["name"]: (r["language"], "mixed" if t["switches"] else t["utterances"][0]["lang"]) for (t, _), r in zip(split["held"], rows_final)}
    result = {
        "whisper_model": config.WHISPER_MODEL, "tolerance_s": TOLERANCE_S, "min_mass": config.ROUTING_MIN_MASS,
        "rule1_literal_output": rule1, "plateau_size": f"{len(plateau)} of {len(grid)} settings", "plan_proposal_inside_plateau": in_plateau,
        "selection": "rule 1 (best tuning F1, ties: fewest false switches, segment-time accuracy, lowest p_high, lowest min_run_s) was written first; "
                     "rule 2 (keep the plan's proposal if it lies inside the plateau) was added after the grid showed a plateau",
        "chosen": chosen, "config_default_in_force": default,
        "tune_clips_chosen": run_config(split["tune"], **chosen), "held_out_chosen": held,
        "held_out_default_config": run_config(split["held"], **default),
        "held_out_mixed_only_chosen": summarise([evaluate_clip(t, d, **chosen) for t, d in mixed_only(split["held"])]),
        "held_out_language_of_clip_(predicted, expected)": clip_language,
        "grid_tune": [{"p_high": g["p_high"], "min_run_s": g["min_run_s"], **{k: g["tune"][k] for k in
                       ("switch_f1", "switch_recall", "switch_precision", "false_switches", "segment_time_accuracy", "fallback_clips")}} for g in grid],
        "grid_held_out": {k: {x: v[x] for x in ("switch_f1", "switch_recall", "switch_precision", "false_switches", "segment_time_accuracy")} for k, v in held_grid.items()},
        "probability_mass_bn_plus_en": {"min": round(min(masses), 4), "p05": round(float(np.percentile(masses, 5)), 4),
                                         "median": round(float(np.median(masses)), 4), "share_below_min_mass": round(float(np.mean([m < config.ROUTING_MIN_MASS for m in masses])), 4)},
    }
    by_lang = {}
    for t, d in split["tune"] + split["held"]:
        for p, seg in zip(d["probs"], d["segments"]):
            lang = truth_label(tuple(seg), t["utterances"])
            by_lang.setdefault(lang, []).append(lr.p_bn_from_probs(p)[0])
    result["p_bn_by_true_language"] = {lang: {"n_segments": len(v), "median": round(float(np.median(v)), 3), "p10": round(float(np.percentile(v, 10)), 3),
                                              "p90": round(float(np.percentile(v, 90)), 3)} for lang, v in by_lang.items()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "dev_clip_results.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("chosen", "tune_clips_chosen", "held_out_chosen", "held_out_default_config",
                                             "p_bn_by_true_language", "probability_mass_bn_plus_en")}, indent=1))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "detect", "tune", "all"])
    args = ap.parse_args(argv)
    for step, fn in (("build", build), ("detect", detect), ("tune", tune)):
        if args.step in (step, "all"):
            fn(args)


if __name__ == "__main__":
    main()
