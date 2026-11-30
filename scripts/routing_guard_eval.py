"""Non-speech and other-language guard for the B1 router: dev clips with distractors, selection on tuning clips, one final
look at the held-out clips (owner decision 2, 2026-11-30).

Why: on one real video the router labelled a 253 s stretch of music or game sound as Bangla (Whisper's language scores there were
spread over many languages, and renormalising over Bangla + English turned "Bangla 0.3, English 0.0" into "97 % Bangla"), and
XLS-R wrote Bengali-script garbage for it. See docs/manual_tests/2026-11-30_b1_real_video.md.

The candidate guards, their parameter grids, the criteria and the selection rule are written in docs/b1_routing/dev_clips_report.md
(part 2) and were committed BEFORE the held-out clips were evaluated. This script follows that text.

    uv run --group research python scripts/routing_guard_eval.py build     # 20 clips with non-speech and other-language turns
    uv run --group research python scripts/routing_guard_eval.py detect    # Whisper features for those clips and the 20 clean ones
    uv run --group research python scripts/routing_guard_eval.py select    # tuning clips only: grid, criteria, the chosen guard
    uv run --group research python scripts/routing_guard_eval.py final     # held-out clips: the chosen guard and no guard, once

Sources (all disjoint between the tuning and the held-out clips): Bangla and English utterances from google/fleurs (CC-BY-4.0, pinned
revision, the utterances the 20 clean clips did not use); other-language utterances from google/fleurs Hindi, Assamese, Nepali and
Romanian (CC-BY-4.0, the same revision, split in half by a seeded shuffle); non-speech GENERATED here (white, pink and brown noise,
tones, synthetic chord-and-drum music, and music with sound-effect bursts), so there is no third-party licence to check. Generated
sound is not real music: it can only show that a guard fires on non-speech at all, and the real-video re-run is the real test.
"""

import argparse
import json
import sys
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import config  # noqa: E402
import routing_dev_clips as rd  # noqa: E402
from transcription import language_router as lr  # noqa: E402

SR = rd.SR
OTHER_LANGS = {"hi": "hi_in", "as": "as_in", "ne": "ne_np", "ro": "ro_ro"}
NONSPEECH_KINDS = ["white", "pink", "brown", "tones", "music", "game"]
N_DIST, N_DIST_TUNE = 20, 12
OUT = rd.OUT
RESULTS = rd.RESULTS

# The pre-registered grids, criteria and selection order (also in the report, part 2).
FAMILIES = [("top1", [None]), ("floor", [0.3, 0.5, 0.7, 0.9]), ("nospeech", [0.2, 0.4, 0.6, 0.8]), ("top1+nospeech", [0.2, 0.4, 0.6, 0.8])]
CRIT_CLEAN_F1 = 0.95          # (a) switch F1 on the clean tuning clips
CRIT_BN_LOST = 0.03           # (b) share of Bangla speech time not sent to XLS-R, tuning clips (clean and distractor)
CRIT_CONTAMINATION = 0.02     # (c) share of non-Bangla, non-English time (non-speech, other languages) sent to XLS-R, tuning distractor clips


# ------------------------------------------------------------------------------------------- generated non-speech
def _scale(x, rms):
    x = np.asarray(x, dtype="float64")
    x = x - x.mean()
    x = x * (rms / (np.sqrt((x ** 2).mean()) + 1e-12))
    return np.clip(x, -1.0, 1.0).astype("float32")


def _pink(n, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    k = np.arange(len(spec), dtype="float64")
    k[0] = 1.0
    return np.fft.irfft(spec / np.sqrt(k), n)


def _brown(n, rng):
    x = np.cumsum(rng.standard_normal(n))
    return x - np.convolve(x, np.ones(4000) / 4000, mode="same")


def _note(out, start, freq, dur, amp, rng):
    n = min(int(dur), len(out) - start)
    if n <= 0:
        return
    t = np.arange(n) / SR
    wave_ = sum(np.sin(2 * np.pi * freq * h * t + rng.uniform(0, 6.28)) / h for h in (1, 2, 3, 4))
    env = np.minimum(1.0, t / 0.01) * np.exp(-3.0 * t / (dur / SR))
    out[start:start + n] += amp * wave_ * env


def _tones(n, rng):
    out = np.zeros(n)
    pos = 0
    while pos < n:
        seg = min(int(rng.uniform(1.0, 3.0) * SR), n - pos)
        t = np.arange(seg) / SR
        f = rng.uniform(150, 1800)
        vib = 1 + 0.01 * np.sin(2 * np.pi * rng.uniform(3, 7) * t)
        out[pos:pos + seg] = np.hanning(seg) * sum(np.sin(2 * np.pi * f * h * t * vib) / h for h in (1, 2, 3))
        pos += seg
    return out


def _reverb(x, rng):
    ir = rng.standard_normal(int(0.3 * SR)) * np.exp(-np.arange(int(0.3 * SR)) / (0.08 * SR))
    ir[0] = 1.0
    m = 1 << int(np.ceil(np.log2(len(x) + len(ir))))
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)]


def _music(n, rng):
    bpm = rng.uniform(80, 140)
    beat = int(SR * 60 / bpm)
    root = rng.uniform(110, 220)
    prog = [0, 7, 9, 5]
    out = np.zeros(n)
    i, b = 0, 0
    third = 4 if rng.random() < 0.6 else 3
    while i < n:
        chord = prog[(b // 4) % 4]
        for iv in (0, third, 7):
            _note(out, i, root * 2 * 2 ** ((chord + iv) / 12), beat * 0.9, 0.25, rng)
        _note(out, i, root / 2 * 2 ** (chord / 12), beat, 0.5, rng)
        k = min(int(0.15 * SR), n - i)
        t = np.arange(k) / SR
        out[i:i + k] += 0.8 * np.sin(2 * np.pi * np.cumsum(50 + 100 * np.exp(-t * 30)) / SR) * np.exp(-t * 18)
        h = i + beat // 2
        k = min(int(0.05 * SR), n - h)
        if k > 0:
            out[h:h + k] += 0.15 * np.diff(rng.standard_normal(k + 1)) * np.exp(-np.arange(k) / SR * 60)
        i += beat
        b += 1
    return _reverb(out, rng)


def _game(n, rng):
    m = _music(n, rng)
    out = 0.5 * m / (np.abs(m).max() + 1e-9) + 0.02 * rng.standard_normal(n)
    for _ in range(int(n / SR / 2)):                       # about one sound effect every two seconds
        start = int(rng.uniform(0, max(1, n - SR)))
        k = min(int(rng.uniform(0.1, 0.6) * SR), n - start)
        t = np.arange(k) / SR
        if rng.random() < 0.5:
            sfx = rng.standard_normal(k) * np.exp(-t * rng.uniform(5, 20))
        else:
            sfx = np.sin(2 * np.pi * np.cumsum(rng.uniform(300, 2500) * (1 + rng.uniform(-1, 1) * t)) / SR) * np.exp(-t * 6)
        out[start:start + k] += rng.uniform(0.3, 1.0) * sfx
    return out


def nonspeech(kind, seconds, rng):
    n = int(seconds * SR)
    x = {"white": lambda: rng.standard_normal(n), "pink": lambda: _pink(n, rng), "brown": lambda: _brown(n, rng),
         "tones": lambda: _tones(n, rng), "music": lambda: _music(n, rng), "game": lambda: _game(n, rng)}[kind]()
    return _scale(x, rng.uniform(0.03, 0.2))               # speech is at 0.05; the real failure was at about 0.14


# ------------------------------------------------------------------------------------------------ clip building
def other_pools(rng) -> dict:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    out = {}
    for code, name in OTHER_LANGS.items():
        path = hf_hub_download("google/fleurs", f"parquet-data/{name}/test-00000-of-00001.parquet", repo_type="dataset", revision=rd.FLEURS_REV)
        t = pq.read_table(path, columns=["id", "num_samples"]).to_pydict()
        ids = sorted({i for i, n in zip(t["id"], t["num_samples"]) if 3.0 <= n / SR <= 20.0})
        rng.shuffle(ids)
        out[code] = {"path": path, "tune": ids[:len(ids) // 2], "held": ids[len(ids) // 2:]}
    return out


def plan_dist_clips() -> list[dict]:
    """The recipe of each distractor clip: turns of {"kind": "bn"|"en"|<other language code>|<non-speech kind>, "ids"/"seconds", "seed"}."""
    rng_main = np.random.default_rng(rd.SEED)                      # exactly as rd.build: the clean clips' utterances are then known
    pool = rd.pools(rng_main)
    clean = rd.plan_clips(rng_main, pool)
    used = {lang: {i for c in clean for t in c["turns"] if t["lang"] == lang for i in t["ids"]} for lang in rd.CONFIGS}
    rng = np.random.default_rng(rd.SEED + 1)
    others = other_pools(rng)
    free = {lang: {sp: [i for i in pool[lang][sp] if i not in used[lang]] for sp in ("tune", "held")} for lang in rd.CONFIGS}
    cursor = defaultdict(int)

    def take(group, split, n, ids):
        i = cursor[(group, split)]
        cursor[(group, split)] += n
        chunk = ids[i:i + n]
        assert len(chunk) == n, f"not enough {group} utterances for the {split} clips"
        return chunk

    clips = []
    for k in range(N_DIST):
        split = "tune" if k < N_DIST_TUNE else "held"
        turns = []
        speech = ["bn", "en"] + [["bn", "en"][int(rng.integers(2))] for _ in range(int(rng.integers(0, 3)))]
        for lang in speech:
            turns.append({"kind": lang, "ids": take(lang, split, int(rng.integers(1, 3)), free[lang][split])})
        long_used = False
        for _ in range(int(rng.integers(2, 4))):
            if rng.random() < 0.6:
                kind = NONSPEECH_KINDS[int(rng.integers(len(NONSPEECH_KINDS)))]
                long = (not long_used) and rng.random() < 0.2
                long_used = long_used or long
                seconds = float(rng.uniform(60, 120) if long else rng.uniform(8, 40))
                turns.append({"kind": kind, "seconds": round(seconds, 1), "seed": (1000 if split == "tune" else 2000) + k * 10 + len(turns)})
            else:
                code = list(OTHER_LANGS)[int(rng.integers(len(OTHER_LANGS)))]
                turns.append({"kind": code, "ids": take(code, split, int(rng.integers(1, 3)), others[code][split])})
        order = rng.permutation(len(turns))
        clips.append({"name": f"dist_{split}_{k:02d}", "split": split, "turns": [turns[i] for i in order]})
    return clips, pool, others


def build(args):
    import pyarrow.parquet as pq
    clips, pool, others = plan_dist_clips()
    want = {lang: {i for c in clips for t in c["turns"] if t["kind"] == lang for i in t["ids"]} for lang in list(rd.CONFIGS) + list(OTHER_LANGS)}
    audio = {lang: {} for lang in want}
    for lang, ids in want.items():
        path = rd.shard(lang) if lang in rd.CONFIGS else Path(others[lang]["path"])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["id", "audio"]):
            for row in batch.to_pylist():
                if row["id"] in ids:
                    audio[lang][row["id"]] = rd.normalise(rd.decode_wav(row["audio"]["bytes"]))
        missing = ids - set(audio[lang])
        assert not missing, f"{lang}: not found: {sorted(missing)[:5]}"
    gap = np.zeros(int(rd.GAP_S * SR), dtype="float32")
    OUT.mkdir(parents=True, exist_ok=True)
    truth = []
    for clip in clips:
        pieces, cursor, utts = [], 0.0, []
        for t_index, turn in enumerate(clip["turns"]):
            kind = turn["kind"]
            parts = ([(f"gen:{kind}:{turn['seed']}", nonspeech(kind, turn["seconds"], np.random.default_rng(turn["seed"])))] if kind in NONSPEECH_KINDS
                     else [(uid, audio[kind][uid]) for uid in turn["ids"]])
            for uid, x in parts:
                lang = kind if kind in ("bn", "en") else "other"
                utts.append({"id": uid, "lang": lang, "kind": kind if kind in NONSPEECH_KINDS else ("speech" if lang != "other" else f"speech-{kind}"),
                             "start": round(cursor, 3), "end": round(cursor + len(x) / SR, 3), "turn": t_index})
                pieces += [x, gap]
                cursor += len(x) / SR + rd.GAP_S
        wav = np.concatenate(pieces[:-1])
        pcm = (np.clip(wav, -1, 1) * 32767).round().astype("<i2")
        with wave.open(str(OUT / f"{clip['name']}.wav"), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
        truth.append({"name": clip["name"], "split": clip["split"], "duration_s": round(len(wav) / SR, 2), "utterances": utts, "switches": []})
    (OUT / "truth_dist.json").write_text(json.dumps({"seed": rd.SEED + 1, "fleurs_revision": rd.FLEURS_REV, "other_languages": OTHER_LANGS, "clips": truth}, indent=1), encoding="utf-8")
    secs = defaultdict(float)
    for c in truth:
        for u in c["utterances"]:
            secs[u["kind"]] += u["end"] - u["start"]
    print(f"built {len(truth)} distractor clips, {sum(c['duration_s'] for c in truth) / 60:.1f} min; seconds by kind:", {k: round(v) for k, v in sorted(secs.items())})


def load_truth() -> dict:
    out = {c["name"]: c for c in json.loads((OUT / "truth.json").read_text(encoding="utf-8"))["clips"]}
    out.update({c["name"]: c for c in json.loads((OUT / "truth_dist.json").read_text(encoding="utf-8"))["clips"]})
    return out


def detect(args):
    import whisper
    from transcription.segmenter import segment_audio
    truth = load_truth()
    model = whisper.load_model(config.WHISPER_MODEL)
    out = []
    for name in truth:
        with wave.open(str(OUT / f"{name}.wav")) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32768.0
        segments, n_silences = segment_audio(audio)
        probs = lr.detect_segment_probs(model, audio, segments)
        out.append({"name": name, "segments": [list(s) for s in segments], "probs": probs, "silences": n_silences})
        print(f"{name}: {len(segments)} segments", flush=True)
    (OUT / "detect_v2.json").write_text(json.dumps({"whisper_model": config.WHISPER_MODEL, "clips": out}), encoding="utf-8")


# ---------------------------------------------------------------------------------------------------- metrics
def segment_outcomes(t, d, guard, floor, nospeech_max):
    """[(truth language, kind, seconds, final language)] per segment; the final language is the language of the run the segment ends
    up in, or "fallback" when the plan hands the whole file to the file-level path."""
    segs = [tuple(s) for s in d["segments"]]
    plan = lr.plan_runs(segs, d["probs"], p_high=config.ROUTING_P_HIGH, min_run_s=config.ROUTING_MIN_RUN_S, guard=guard, floor=floor, nospeech_max=nospeech_max)
    final = ["fallback"] * len(segs)
    for run in plan["runs"]:
        for i in run["segments"]:
            final[i] = run["lang"]
    out = []
    for s, f in zip(segs, final):
        best, u_best = -1.0, None
        for u in t["utterances"]:
            ov = min(s[1], u["end"]) - max(s[0], u["start"])
            if ov > best:
                best, u_best = ov, u
        out.append((u_best["lang"], u_best.get("kind", u_best["lang"]), s[1] - s[0], f))
    return out


def metrics(clips, guard, floor=None, nospeech_max=None) -> dict:
    """Seconds-based guard metrics over (truth, detect) pairs: Bangla not sent to XLS-R, English sent to XLS-R, and non-Bangla/English
    time (non-speech, other-language speech) sent to XLS-R, in total and by kind."""
    tot = defaultdict(float)
    for t, d in clips:
        for lang, kind, sec, final in segment_outcomes(t, d, guard, floor, nospeech_max):
            tot[("truth", lang)] += sec
            if lang == "bn" and final != "bn":
                tot["bn_lost"] += sec
            if lang == "en" and final == "bn":
                tot["en_to_xlsr"] += sec
            if lang == "other":
                tot[("other_kind", "nonspeech" if kind in NONSPEECH_KINDS else "other-language speech")] += sec
                if final == "bn":
                    tot["other_to_xlsr"] += sec
                    tot[("other_to_xlsr", "nonspeech" if kind in NONSPEECH_KINDS else "other-language speech")] += sec
    r = lambda x: round(x, 1)
    bn_total, other_total = tot[("truth", "bn")], tot[("truth", "other")]
    return {
        "bn_seconds": r(bn_total), "bn_lost_s": r(tot["bn_lost"]), "bn_lost_share": round(tot["bn_lost"] / bn_total, 4) if bn_total else None,
        "en_seconds": r(tot[("truth", "en")]), "english_sent_to_xlsr_s": r(tot["en_to_xlsr"]),
        "other_seconds": r(other_total), "other_sent_to_xlsr_s": r(tot["other_to_xlsr"]),
        "other_sent_to_xlsr_share": round(tot["other_to_xlsr"] / other_total, 4) if other_total else None,
        "nonspeech_seconds": r(tot[("other_kind", "nonspeech")]), "nonspeech_sent_to_xlsr_s": r(tot[("other_to_xlsr", "nonspeech")]),
        "other_language_seconds": r(tot[("other_kind", "other-language speech")]),
        "other_language_sent_to_xlsr_s": r(tot[("other_to_xlsr", "other-language speech")]),
    }


def switches(clips, guard, floor=None, nospeech_max=None) -> dict:
    return rd.summarise([rd.evaluate_clip(t, d, config.ROUTING_P_HIGH, config.ROUTING_MIN_RUN_S, guard=guard, floor=floor, nospeech_max=nospeech_max)
                         for t, d in clips])


def groups():
    truth = load_truth()
    det = {c["name"]: c for c in json.loads((OUT / "detect_v2.json").read_text(encoding="utf-8"))["clips"]}
    g = {}
    for split in ("tune", "held"):
        g[split] = {"clean": [(truth[n], det[n]) for n in truth if truth[n]["split"] == split and not n.startswith("dist_")],
                    "dist": [(truth[n], det[n]) for n in truth if truth[n]["split"] == split and n.startswith("dist_")]}
    return g


def row(split_groups, guard, param):
    kw = {"floor": param} if guard == "floor" else {"nospeech_max": param} if "nospeech" in guard else {}
    allc = split_groups["clean"] + split_groups["dist"]
    return {"guard": guard, "param": param, "clean_switches": switches(split_groups["clean"], guard, **kw),
            "all_clips": metrics(allc, guard, **kw), "distractor_clips": metrics(split_groups["dist"], guard, **kw)}


def meets(r) -> dict:
    a = r["clean_switches"]["switch_f1"] >= CRIT_CLEAN_F1
    b = r["all_clips"]["bn_lost_share"] <= CRIT_BN_LOST
    c = r["distractor_clips"]["other_sent_to_xlsr_share"] <= CRIT_CONTAMINATION
    return {"a_clean_switch_f1": a, "b_bangla_lost": b, "c_contamination": c, "all": a and b and c}


def select(args):
    g = groups()["tune"]
    table = [dict(row(g, "none", None), criteria=None)]
    for guard, params in FAMILIES:
        for p in params:
            r = row(g, guard, p)
            r["criteria"] = meets(r)
            table.append(r)
    chosen, why = None, None
    for guard, params in FAMILIES:                                   # the simplest family that works; inside it the least strict setting
        ok = [r for r in table if r["guard"] == guard and r["criteria"] and r["criteria"]["all"]]
        if ok:
            if ok[0]["param"] is None:
                pick = ok[0]
            elif guard == "floor":
                pick = min(ok, key=lambda r: r["param"])                  # least strict floor
            else:
                pick = max(ok, key=lambda r: r["param"])                  # least strict no-speech limit
            chosen, why = pick, f"simplest family meeting (a), (b) and (c): {guard}"
            break
    if chosen is None:
        cand = [r for r in table if r["criteria"] and r["criteria"]["a_clean_switch_f1"] and r["criteria"]["b_bangla_lost"]] or [r for r in table if r["criteria"]]
        chosen = min(cand, key=lambda r: r["distractor_clips"]["other_sent_to_xlsr_share"])
        why = "NO setting met all three criteria; the least contaminated setting meeting (a) and (b) (or, failing that, the least contaminated overall) is shown, and the guard is NOT adopted"
    out = {"criteria": {"a_clean_tuning_switch_f1_min": CRIT_CLEAN_F1, "b_bangla_lost_share_max": CRIT_BN_LOST, "c_other_sent_to_xlsr_share_max": CRIT_CONTAMINATION},
           "split": "tuning clips only", "chosen": {"guard": chosen["guard"], "param": chosen["param"]}, "why": why, "table": table}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "guard_selection.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("tuning clips: guard | param | clean F1 | bn lost | other->XLS-R share | criteria")
    for r in table:
        print(f"{r['guard']:>14} | {r['param']} | {r['clean_switches']['switch_f1']} | {r['all_clips']['bn_lost_share']} | "
              f"{r['distractor_clips']['other_sent_to_xlsr_share']} | {r['criteria']['all'] if r['criteria'] else '-'}")
    print("CHOSEN:", out["chosen"], "-", why)


def final(args):
    sel = json.loads((RESULTS / "guard_selection.json").read_text(encoding="utf-8"))
    g = groups()["held"]
    ch = sel["chosen"]
    res = {"selection_file": "guard_selection.json (tuning clips only)", "guard_adopted": "NO setting met all criteria" not in sel["why"],
           "chosen": ch, "held_out_chosen": row(g, ch["guard"], ch["param"]), "held_out_no_guard": row(g, "none", None)}
    (RESULTS / "guard_final.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in ("held_out_no_guard", "held_out_chosen"):
        r = res[name]
        print(name, json.dumps({"clean_switches": {k: r["clean_switches"][k] for k in ("true_switches", "matched", "switch_recall", "switch_precision", "false_switches", "boundary_error_s")},
                                "all": r["all_clips"], "distractor": r["distractor_clips"]}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "detect", "select", "final"])
    args = ap.parse_args(argv)
    {"build": build, "detect": detect, "select": select, "final": final}[args.step](args)


if __name__ == "__main__":
    main()
