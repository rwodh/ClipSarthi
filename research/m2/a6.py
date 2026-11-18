"""A6: which ASR model goes into the app. Selection, checks and measurement exactly as in A6_DECISION.md.

Part 1 is the fixed test set (committed with A6_DECISION.md, before any measurement). Part 2, added after that commit,
prepares the audio, judges the worker's measurements against the five criteria and writes the report. The measurements
themselves are taken by ``a6_worker.py``, one fresh process per candidate.

    python -m research.m2.a6 select | prepare | run-model | run-seg | analyse
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

from research.m2 import m2_common as mc, p3

SALT = "clipsarthi-m2-a6-v1"
N_PER_DATASET = 5
LONG_SECONDS = 120.0                    # the long file is the consecutive prefix whose total length is closest to this


def rank_key(recording_id: str) -> str:
    return hashlib.sha256(f"{SALT}|{recording_id}".encode("utf-8")).hexdigest()


def pick_short(reported: list[dict], dataset: str, n: int = N_PER_DATASET) -> list[dict]:
    """The n reported test recordings of a dataset with the smallest SHA-256 of "salt|recording_id"."""
    rows = [r for r in reported if r["dataset"] == dataset]
    return sorted(rows, key=lambda r: rank_key(r["recording_id"]))[:n]


def pick_long(reported: list[dict], seconds: float = LONG_SECONDS) -> list[dict]:
    """Consecutive SIB-Fleurs recordings of the FLEURS test split in manifest order, from the first: the prefix whose total
    length is closest to ``seconds`` (a tie goes to the shorter prefix). asr_dev and the eight recordings over 30 s are
    not in ``reported``."""
    rows = [r for r in reported if r["dataset"] == p3.SIB and r["fleurs_split"] == "test"]
    best, total = None, 0.0
    for k, r in enumerate(rows, start=1):
        total += float(r["duration_s"])
        if best is None or abs(total - seconds) < abs(best[1] - seconds):
            best = (k, total)
        elif total > seconds:
            break
    if best is None:
        raise ValueError("no reported SIB-Fleurs test recordings")
    return rows[:best[0]]


def pick_warmup(manifest: list[dict]) -> dict:
    """One untimed warm-up recording: the BanglaMUSE ``asr_dev`` recording with the smallest SHA-256 of "salt|recording_id"."""
    rows = [r for r in manifest if r["dataset"] == p3.BM and int(r["asr_dev"]) == 1]
    return min(rows, key=lambda r: rank_key(r["recording_id"]))


def selection(inputs: dict | None = None) -> dict:
    inputs = inputs or p3.load_inputs()
    reported = inputs["reported"]
    short = pick_short(reported, p3.BM) + pick_short(reported, p3.SIB)
    long = pick_long(reported)
    ids = {r["recording_id"] for r in short}
    return {"short": [{"recording_id": r["recording_id"], "dataset": r["dataset"], "duration_s": float(r["duration_s"]),
                       "fleurs_split": r["fleurs_split"]} for r in short],
            "long": [{"recording_id": r["recording_id"], "duration_s": float(r["duration_s"])} for r in long],
            "long_total_s": round(sum(float(r["duration_s"]) for r in long), 3),
            "long_overlaps_short": sorted(ids & {r["recording_id"] for r in long}),
            "warmup": {"recording_id": (w := pick_warmup(inputs["manifest"]))["recording_id"], "duration_s": float(w["duration_s"])},
            "short_total_s": round(sum(float(r["duration_s"]) for r in short), 3)}


# ====================================================================================== part 2 (after the decision commit)
ROOT = p3.ROOT
A6_OUT = ROOT / "research" / "outputs" / "m2" / "a6"
SCRATCH = ROOT / "scratch"
AUDIO_DIR = SCRATCH / "a6_audio"
BM_ZIP = ROOT / "research" / "data" / "m2" / "raw" / "banglamuse" / "Multimodal_Dataset.zip"
BM_ZIP_SHA256 = "8d7ed63385ad1458f45078d10c1145e9a78221d92b98728a198123764477fee6"
SR = 16000
LONG_NAME = "long_2min"
RAM_LIMIT_MB = 3000.0
RTF_LIMIT = 1.0
GROUP_WORDS = 8                           # CTC words per SRT cue (criterion 3)
SLACK_S = 1.0                             # a cue may end this far past the audio (criterion 3)
WINDOW_ONLY_S = 29.0                      # on the long file, every cue this long or longer means no usable timestamps from the model
BOUNDARY_TOL_S = 1.0                      # descriptive boundary check on the long file
LONG_END_SHARE, LONG_WORD_SHARE, LONG_BENGALI_SHARE = 0.8, 0.5, 0.9
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"}
CANDS = {"BanglaASR": {"label": "BanglaASR", "model": "bangla-speech-processing/BanglaASR", "family": "whisper",
                       "base": "openai/whisper-small", "p2_tag": "t4_banglaasr", "base_card": "openai_whisper-small.md"},
         "xls-r-300m-bengali": {"label": "XLS-R 300m Bengali", "model": "arijitx/wav2vec2-xls-r-300m-bengali", "family": "ctc",
                                "base": "facebook/wav2vec2-xls-r-300m", "p2_tag": "t3_xlsr", "base_card": "facebook_wav2vec2-xls-r-300m.md"}}


def prepare(out_dir: Path = AUDIO_DIR) -> dict:
    """Decode the 11 test recordings and the warm-up recording from their sources, verify each against the manifest
    (BanglaMUSE: source bytes SHA-256; SIB-Fleurs: decoded length exactly), save float32 arrays, build the long file."""
    import zipfile

    import numpy as np

    from research.m2 import materialise as mat

    inputs = p3.load_inputs()
    sel = selection(inputs)
    rows = {r["recording_id"]: r for r in inputs["manifest"]}
    out_dir.mkdir(parents=True, exist_ok=True)
    if hashlib.sha256(BM_ZIP.read_bytes()).hexdigest() != BM_ZIP_SHA256:
        raise RuntimeError("the BanglaMUSE archive does not match the frozen SHA-256")
    z = zipfile.ZipFile(BM_ZIP)
    wanted_sib = {}
    for r in sel["short"] + sel["long"]:
        if r["recording_id"].startswith("sib_"):
            _, idx, stem = r["recording_id"].split("_", 2)
            wanted_sib[(int(idx), stem)] = r["recording_id"]
    arrays = {}
    for rid in [r["recording_id"] for r in sel["short"] if r["dataset"] == p3.BM] + [sel["warmup"]["recording_id"]]:
        data = z.read(rows[rid]["source_path"])
        if hashlib.sha256(data).hexdigest() != rows[rid]["source_sha256"]:
            raise RuntimeError(f"{rid}: source bytes do not match the manifest hash")
        audio, _ = mat.to_mono_16k(data)
        expected = float(rows[rid]["duration_s"]) * SR
        if abs(len(audio) - expected) > 0.01 * SR + 0.001 * expected:
            raise RuntimeError(f"{rid}: length differs from the manifest")
        arrays[rid] = audio.astype("float32")
    shards = json.loads((SCRATCH / "a6_sib_shards.json").read_text(encoding="utf-8"))
    for shard in sorted(set(shards.values())):
        for index_id, fn, data in mat.iter_sib_audio([shard]):
            rid = wanted_sib.get((index_id, fn.rsplit(".", 1)[0]))
            if rid is None or rid in arrays:
                continue
            audio, _ = mat.to_mono_16k(data)
            if len(audio) != round(float(rows[rid]["duration_s"]) * SR):
                raise RuntimeError(f"{rid}: decoded length differs from the manifest")
            arrays[rid] = audio.astype("float32")
    missing = [rid for rid in wanted_sib.values() if rid not in arrays]
    if missing:
        raise RuntimeError(f"SIB-Fleurs recordings not found in the shards: {missing}")
    long_audio = np.concatenate([arrays[r["recording_id"]] for r in sel["long"]]).astype("float32")
    bounds, t = [], 0.0
    for r in sel["long"][:-1]:
        t += len(arrays[r["recording_id"]]) / SR
        bounds.append(round(t, 3))

    def sha(a):
        return hashlib.sha256(a.tobytes()).hexdigest()

    for rid, a in arrays.items():
        np.save(out_dir / f"{rid}.npy", a)
    np.save(out_dir / f"{LONG_NAME}.npy", long_audio)
    short = [{"name": r["recording_id"], "recording_id": r["recording_id"], "dataset": r["dataset"], "audio_sha256": sha(arrays[r["recording_id"]]),
              "reference": rows[r["recording_id"]]["reference"]} for r in sel["short"]]
    long = {"name": LONG_NAME, "constituents": [r["recording_id"] for r in sel["long"]], "boundaries_s": bounds,
            "audio_sha256": sha(long_audio), "seconds": round(len(long_audio) / SR, 3),
            "reference": " ".join(rows[r["recording_id"]]["reference"] for r in sel["long"])}
    index = {"salt": SALT, "short": short, "long": long,
             "warmup": {"recording_id": sel["warmup"]["recording_id"], "audio_sha256": sha(arrays[sel["warmup"]["recording_id"]])},
             "banglamuse_archive_sha256": BM_ZIP_SHA256, "sib_fleurs_revision": "cca3194c3b179faec8b67a05d1a8d4ab47390e7a"}
    (out_dir / "audio_manifest.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return index


# ------------------------------------------------------------------------------- SRT and the timestamp checks (criterion 3)
def srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def build_srt(cues: list[dict]) -> str:
    return "\n".join(f"{i}\n{srt_time(c['start'])} --> {srt_time(c['end'])}\n{c['text']}\n" for i, c in enumerate(cues, start=1))


SRT_BLOCK = re.compile(r"(\d+)\n(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})\n(.+)")


def parse_srt(text: str) -> list[dict]:
    """A strict reader: blocks separated by a blank line, indices 1..n in order, one text line. Raises ValueError otherwise."""
    cues = []
    for i, block in enumerate([b for b in text.strip("\n").split("\n\n") if b.strip()], start=1):
        m = SRT_BLOCK.fullmatch(block.strip("\n"))
        if not m or int(m.group(1)) != i:
            raise ValueError(f"bad SRT block {i}: {block[:60]!r}")
        g = [int(x) for x in m.groups()[1:9]]
        cues.append({"start_ms": ((g[0] * 60 + g[1]) * 60 + g[2]) * 1000 + g[3], "end_ms": ((g[4] * 60 + g[5]) * 60 + g[6]) * 1000 + g[7],
                     "text": m.group(10)})
    return cues


def cues_from_output(family: str, output: dict) -> tuple[list[dict], list[dict]]:
    """(cues, words). Whisper-type: one cue per segment the model returned. CTC: one cue per GROUP_WORDS consecutive words."""
    def item(c):
        ts = c.get("timestamp") or [None, None]
        return {"start": ts[0], "end": ts[1], "text": (c.get("text") or "").strip()}
    items = [item(c) for c in output.get("chunks") or []]
    if family == "whisper":
        return items, []
    cues = []
    for k in range(0, len(items), GROUP_WORDS):
        grp = items[k:k + GROUP_WORDS]
        cues.append({"start": grp[0]["start"], "end": grp[-1]["end"], "text": " ".join(g["text"] for g in grp)})
    return cues, items


def check_timestamps(family: str, output: dict, duration: float, is_long: bool = False) -> dict:
    """The pass or fail checks of criterion 3 for one file, plus descriptive figures. Every value under ``checks`` must be True."""
    cues, words = cues_from_output(family, output)
    transcript = (output.get("text") or "").split()
    complete = (bool(cues) and all(c["start"] is not None and c["end"] is not None for c in cues)
                and all(w["start"] is not None and w["end"] is not None for w in words))
    checks = {"has_cues": len(cues) >= 1, "times_present": complete}
    checks["ordered"] = complete and all(0 <= c["start"] < c["end"] for c in cues) and all(a["start"] <= b["start"] for a, b in zip(cues, cues[1:]))
    checks["within_audio"] = complete and all(c["end"] <= duration + SLACK_S for c in cues)
    checks["text_nonempty"] = bool(cues) and all(c["text"] for c in cues)
    checks["text_matches_transcript"] = bool(cues) and " ".join(c["text"] for c in cues).split() == transcript
    if family == "ctc":
        checks["one_offset_per_word"] = bool(words) and len(words) == len(transcript)
        checks["word_offsets_ordered"] = complete and all(0 <= w["start"] <= w["end"] for w in words) and \
            all(a["start"] <= b["start"] for a, b in zip(words, words[1:]))
    srt = None
    if checks["ordered"] and checks["text_nonempty"]:
        srt = build_srt(cues)
        try:
            back = parse_srt(srt)
            checks["srt_roundtrip"] = len(back) == len(cues) and all(
                b["start_ms"] == round(c["start"] * 1000) and b["end_ms"] == round(c["end"] * 1000) and b["text"] == c["text"] for b, c in zip(back, cues))
        except ValueError:
            checks["srt_roundtrip"] = False
    else:
        checks["srt_roundtrip"] = False
    if family == "whisper" and is_long:                       # criterion 3: not just 30 s window boundaries
        checks["not_window_only"] = complete and any(c["end"] - c["start"] < WINDOW_ONLY_S for c in cues)
    lengths = [c["end"] - c["start"] for c in cues if c["start"] is not None and c["end"] is not None]
    return {"checks": checks, "cues": len(cues), "median_cue_s": round(statistics.median(lengths), 2) if lengths else None,
            "max_cue_s": round(max(lengths), 2) if lengths else None, "srt": srt, "cue_list": cues, "word_list": words}


def boundary_hits(cues: list[dict], words: list[dict], boundaries: list[float], tol: float = BOUNDARY_TOL_S) -> int:
    """Descriptive: how many of the known boundaries between concatenated recordings have a cue or word edge within ``tol`` seconds."""
    edges = [x for c in (words or cues) for x in (c["start"], c["end"]) if x is not None]
    return sum(1 for b in boundaries if any(abs(e - b) <= tol for e in edges))


def check_long(output: dict, cues: list[dict], duration: float, reference: str, error: str | None) -> dict:
    """Criterion 5, the checks on the long file itself (criteria 1 and 2 are judged on the whole run)."""
    text = (output or {}).get("text", "") or ""
    ends = [c["end"] for c in cues if c.get("end") is not None]
    ref_words = len(mc.normalise(reference, "strict").split())
    hyp_words = len(mc.normalise(text, "strict").split())
    share = mc.script_share(text)["bengali"] if text.strip() else 0.0
    checks = {"no_exception": error is None, "non_empty": bool(text.strip()), "bengali_share_at_least_90": share >= LONG_BENGALI_SHARE,
              "covers_80_percent_of_audio": bool(ends) and duration > 0 and max(ends) >= LONG_END_SHARE * duration,
              "at_least_half_the_reference_words": ref_words > 0 and hyp_words >= LONG_WORD_SHARE * ref_words}
    return {"checks": checks, "bengali_share": round(share, 4), "last_end_share": round(max(ends) / duration, 3) if ends and duration else None,
            "hyp_words": hyp_words, "ref_words": ref_words}


def licence_in_card(text: str) -> str | None:
    """The ``license:`` value in the YAML front matter of a model card, lower-cased; None when there is none."""
    if not text.startswith("---"):
        return None
    front = text.split("---")[1]
    m = re.search(r"^license:\s*([^\s#]+)", front, re.M)
    return m.group(1).strip().lower() if m else None


def licence_passes(model: str | None, base: str | None) -> bool:
    return model in PERMISSIVE and base in PERMISSIVE


# --------------------------------------------------------------------------------------------------------- analysis
def pooled_wer_rows() -> dict:
    """Frozen P2: pooled strict WER and 95 % interval, scope all (summary_full.json)."""
    s = json.loads((ROOT / "research" / "outputs" / "m2" / "p2_full" / "full" / "summary_full.json").read_text(encoding="utf-8"))
    out = {}
    for i in s["intervals"]:
        if i["scope"] == "all" and i["view"] == "strict":
            for k, c in CANDS.items():
                if i["model"] == c["model"]:
                    out[k] = {"wer": i["rates"]["wer"], "lo": i["ci95"]["wer"][0], "hi": i["ci95"]["wer"][1]}
    return out


def p3_char_drops() -> dict:
    rows = list(csv.DictReader((p3.OUT / "p3_t2_drop.csv").open(encoding="utf-8", newline="")))
    out = {}
    for k in CANDS:
        char = {r["scope"]: float(r["drop"]) for r in rows if r["system"] == k and r["classifier"] == "char"}
        word = {r["scope"]: float(r["drop"]) for r in rows if r["system"] == k and r["classifier"] == "word"}
        out[k] = {"char_bm": char["banglamuse_published"], "char_sib": char["sib_full"],
                  "char_mean": (char["banglamuse_published"] + char["sib_full"]) / 2,
                  "word_mean": (word["banglamuse_published"] + word["sib_full"]) / 2}
    return out


def rank(passers: list[str], wer: dict, drops: dict) -> dict:
    """Section 5 of A6_DECISION.md."""
    if not passers:
        return {"chosen": None, "rule": "no candidate passes all five criteria: no model is chosen"}
    if len(passers) == 1:
        return {"chosen": passers[0], "rule": "the only candidate that passes all five criteria; no ranking needed"}
    a, b = sorted(passers, key=lambda k: wer[k]["wer"])
    if wer[a]["hi"] < wer[b]["lo"]:
        return {"chosen": a, "rule": f"both pass; lower pooled strict WER and the 95 % intervals do not overlap ({wer[a]['wer'] * 100:.2f} % against {wer[b]['wer'] * 100:.2f} %)"}
    c = min(passers, key=lambda k: drops[k]["char_mean"])
    return {"chosen": c, "rule": "both pass; pooled WER intervals overlap, so the lower mean char TF-IDF drop on the two primary scopes decides"}


def _p2_hypotheses(tag: str) -> dict:
    path = ROOT / "research" / "outputs" / "m2" / "p2_full" / tag / f"results_{tag}.jsonl"
    return {r["recording_id"]: r["hypothesis"] for r in map(json.loads, (l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()))}


def check_segment_cues(row: dict) -> dict:
    """Section 8.2: the checks for source ``silencedetect`` on one file. Every value under ``checks`` must be True."""
    cues, dur = row["cues"], row["audio_seconds"]
    checks = {"has_cues": bool(cues), "segments_1_to_15_s": bool(row.get("segments_ok")),
              "ordered_disjoint": bool(cues) and all(0 <= c["start"] < c["end"] for c in cues) and all(a["end"] <= b["start"] + 1e-6 for a, b in zip(cues, cues[1:])),
              "within_audio": bool(cues) and all(c["end"] <= dur + SLACK_S for c in cues),
              "text_nonempty": bool(cues) and all(c["text"].strip() for c in cues)}
    srt = None
    if checks["ordered_disjoint"] and checks["text_nonempty"]:
        srt = build_srt(cues)
        try:
            back = parse_srt(srt)
            checks["srt_roundtrip"] = len(back) == len(cues) and all(
                b["start_ms"] == round(c["start"] * 1000) and b["end_ms"] == round(c["end"] * 1000) and b["text"] == c["text"] for b, c in zip(back, cues))
        except ValueError:
            checks["srt_roundtrip"] = False
    else:
        checks["srt_roundtrip"] = False
    lengths = [c["end"] - c["start"] for c in cues]
    return {"checks": checks, "cues": len(cues), "median_cue_s": round(statistics.median(lengths), 2) if lengths else None,
            "max_cue_s": round(max(lengths), 2) if lengths else None, "empty_segments": row.get("empty_segments"), "silences": row.get("silences"),
            "srt": srt, "cue_list": cues, "word_list": []}


def judge_run(c: dict, w: dict, index: dict, refs: dict, kind: str) -> dict:
    """One candidate's run of one source (``model`` or ``silencedetect``): the criterion-3 checks for that source and the figures
    that criteria 1, 2 and 5 are judged on."""
    files = {f["name"]: f for f in w["files"]}
    ok_files = {n: f for n, f in files.items() if not f.get("error")}
    if kind == "model":
        per_file = {n: check_timestamps(c["family"], f["output"], f["audio_seconds"], is_long=n == LONG_NAME) for n, f in ok_files.items()}
    else:
        per_file = {n: check_segment_cues(f) for n, f in ok_files.items()}
    short_names = [s["name"] for s in index["short"]]
    ts_ok = len(per_file) == 11 and all(all(v["checks"].values()) for v in per_file.values())
    short_ok = all(n in ok_files for n in short_names)
    rtf_short = sum(ok_files[n]["seconds"] for n in short_names) / sum(ok_files[n]["audio_seconds"] for n in short_names) if short_ok else None
    longf = ok_files.get(LONG_NAME)
    rtf_long = longf["rtf"] if longf else None
    peak = w["peaks_mb"].get("final")
    lt = per_file.get(LONG_NAME, {})
    long_out = ({"text": (longf["output"]["text"] if kind == "model" else longf["text"])} if longf else {})
    lc = check_long(long_out, lt.get("cue_list", []), (longf or {}).get("audio_seconds", 0.0), refs[LONG_NAME],
                    (files.get(LONG_NAME) or {}).get("error") or w.get("error") or (None if longf else "missing"))
    text_of = (lambda f: f["output"]["text"]) if kind == "model" else (lambda f: f["text"])
    hyp = {n: text_of(ok_files[n]) for n in short_names if n in ok_files}
    return {"source": kind, "timestamps_ok": ts_ok, "ram_mb": w["peaks_mb"], "ram_ok": peak is not None and peak <= RAM_LIMIT_MB and w.get("error") is None,
            "rtf_short_pooled": None if rtf_short is None else round(rtf_short, 4), "rtf_long": rtf_long,
            "rtf_ok": rtf_short is not None and rtf_long is not None and rtf_short <= RTF_LIMIT and rtf_long <= RTF_LIMIT,
            "long_input": lc, "long_input_checks_ok": all(lc["checks"].values()), "worker_error": w.get("error"),
            "file_errors": {n: f["error"] for n, f in files.items() if f.get("error")}, "load_seconds": w.get("load_seconds"),
            "timestamps": {n: {"checks": v["checks"], "cues": v["cues"], "median_cue_s": v["median_cue_s"], "max_cue_s": v["max_cue_s"],
                               **({"empty_segments": v["empty_segments"], "silences": v["silences"]} if kind != "model" else {})} for n, v in per_file.items()},
            "boundary_hits_of_5": boundary_hits(lt["cue_list"], lt["word_list"], index["long"]["boundaries_s"]) if lt else None,
            "hyp_short": hyp, "hyp_long": long_out.get("text"), "versions": w["versions"], "settings": w["settings"],
            "per_file": [{"name": n, "audio_seconds": f["audio_seconds"], "seconds": f.get("seconds"), "rtf": f.get("rtf"), "runs_seconds": f.get("runs_seconds"),
                          "error": f.get("error"), "text": (text_of(f) if not f.get("error") else None),
                          "cues": per_file[n]["cues"] if n in per_file else None} for n, f in files.items()],
            "srt": {n: v["srt"] for n, v in per_file.items()}}


def analyse(worker: dict, worker_seg: dict, index: dict) -> dict:
    """worker, worker_seg: candidate -> the JSON of the model-timestamp run and of the silencedetect run (amendment 1).
    Source per candidate: ``model`` if its checks pass, else ``silencedetect`` if those pass, else ``none``. Criteria 1, 2 and 5
    are judged on the run of the source that passed (on the model run when none did)."""
    from huggingface_hub import snapshot_download

    wer, drops = pooled_wer_rows(), p3_char_drops()
    refs = {r["name"]: r["reference"] for r in index["short"]}
    refs[LONG_NAME] = index["long"]["reference"]
    result = {"candidates": {}, "pooled_wer": wer, "p3_drops": drops, "audio": {"short": [s["name"] for s in index["short"]], "long": index["long"]}}
    for key, c in CANDS.items():
        runs = {"model": judge_run(c, worker[key], index, refs, "model"), "silencedetect": judge_run(c, worker_seg[key], index, refs, "silencedetect")}
        source = "model" if runs["model"]["timestamps_ok"] else "silencedetect" if runs["silencedetect"]["timestamps_ok"] else "none"
        judged = runs["silencedetect" if source == "silencedetect" else "model"]
        lic = base_lic = None
        if worker[key].get("snapshot"):
            snap = Path(snapshot_download(c["model"], revision=worker[key]["revision"], local_files_only=True))
            lic = licence_in_card((snap / "README.md").read_text(encoding="utf-8", errors="replace")) if (snap / "README.md").exists() else None
        card = SCRATCH / "cards" / c["base_card"]
        if card.exists():
            base_lic = licence_in_card(card.read_text(encoding="utf-8", errors="replace"))
        crit = {"1_ram": judged["ram_ok"], "2_rtf": judged["rtf_ok"], "3_timestamps": source != "none", "4_licence": licence_passes(lic, base_lic)}
        crit["5_long_input"] = judged["long_input_checks_ok"] and judged["ram_ok"] and judged["rtf_ok"]
        p2 = _p2_hypotheses(c["p2_tag"])
        side = {}
        for kind, r in runs.items():
            same = sum(1 for n, h in r["hyp_short"].items() if mc.normalise(h, "strict") == mc.normalise(p2[n], "strict"))
            side[kind] = {"same_text_as_frozen_p2_of_10": same,
                          "wer_short_10": mc.pooled_error_rates([refs[n] for n in r["hyp_short"]], list(r["hyp_short"].values()), "strict")["wer"] if r["hyp_short"] else None,
                          "wer_long": mc.pooled_error_rates([refs[LONG_NAME]], [r["hyp_long"]], "strict")["wer"] if r["hyp_long"] else None}
        result["candidates"][key] = {
            "label": c["label"], "model": c["model"], "revision": worker[key]["revision"], "family": c["family"], "source": source,
            "judged_on": judged["source"], "criteria": crit, "passes_all": all(crit.values()), "licence_model": lic, "licence_base": base_lic,
            "base_model": c["base"], "runs": runs, "side_checks": side}
    passers = [k for k, v in result["candidates"].items() if v["passes_all"]]
    result["decision"] = {**rank(passers, wer, drops), "passers": passers}
    return result


# ------------------------------------------------------------------------------------------------- outputs and the report
LIMITATION = ("The test set is read speech only (BanglaMUSE sentences read in a studio, FLEURS read sentences). **No spontaneous speech and no "
              "code-mixed speech was tested**, nor video audio with music or noise, nor other dialects, speakers or recording chains. "
              "Eleven files on one laptop and one run settle the pass or fail of the five criteria, not general quality. The long file is read "
              "sentences joined without pauses, which is easier for segmentation than real speech. Timestamp accuracy was not measured, only "
              "that the timestamps are structurally usable. The ranking uses the frozen P2 WER, which was measured without timestamps, in "
              "float16 on a GPU for BanglaASR and with other library versions; the app's timestamped CPU decoding can differ. The silence-based "
              "segmentation was tried only on read speech with clean silences; speech over music or noise, where `silencedetect` at -35 dB finds "
              "no pauses, is not covered, and cutting at fixed 15 s parts can cut a word.")


def _yn(x) -> str:
    return "pass" if x else "**FAIL**"


def render(result: dict, runtime_note: str) -> str:
    cands = result["candidates"]
    keys = list(cands)
    d = result["decision"]
    wer = result["pooled_wer"]
    L = ["# A6: ASR model for the app, results", "",
         "Criteria, test set and ranking rule: `A6_DECISION.md` (fixed on 18 November 2026, before any measurement; commit `ded1c62`; "
         "amendment 1 on criterion 3, commit `c9333d3`, written before any result was read). "
         "Measured on the owner's laptop (AMD Ryzen 5 7535HS, 7.2 GB RAM, Windows 11), CPU only, float32, 4 threads, the offline prefix, "
         "one fresh process per candidate and per source.", "", runtime_note, "",
         "## Result per candidate", "",
         "| | " + " | ".join(cands[k]["label"] for k in keys) + " |", "| --- | " + " | ".join("---" for _ in keys) + " |"]

    def row(name, f):
        L.append(f"| {name} | " + " | ".join(f(cands[k]) for k in keys) + " |")
    row("Model, revision", lambda c: f"`{c['model']}` `{c['revision'][:8]}`")
    row("**Timestamp source that passes (criterion 3)**", lambda c: f"**{c['source']}**")
    row("Criteria 1, 2 and 5 judged on the run of source", lambda c: c["judged_on"])
    row("Peak RAM, MB (after load / after short set / final), judged run", lambda c: " / ".join(str(c["runs"][c["judged_on"]]["ram_mb"].get(x, "n/a")) for x in ("after_load", "after_short_set", "final")))
    row("**1. Peak RAM ≤ 3,000 MB**", lambda c: _yn(c["criteria"]["1_ram"]))
    row("RTF, judged run: 10 short pooled / long file", lambda c: f"{c['runs'][c['judged_on']]['rtf_short_pooled']} / {c['runs'][c['judged_on']]['rtf_long']}")
    row("**2. RTF ≤ 1.0 (both)**", lambda c: _yn(c["criteria"]["2_rtf"]))
    row("Source `model`: files passing all checks", lambda c: f"{sum(all(v['checks'].values()) for v in c['runs']['model']['timestamps'].values())} of 11")
    row("Source `silencedetect`: files passing all checks", lambda c: f"{sum(all(v['checks'].values()) for v in c['runs']['silencedetect']['timestamps'].values())} of 11")
    row("Cues on the long file (model / silencedetect)", lambda c: " / ".join(str(c['runs'][s]['timestamps'].get(LONG_NAME, {}).get('cues')) for s in ('model', 'silencedetect')))
    row("Cue length on the long file, median / maximum s (model / silencedetect)", lambda c: " ; ".join(
        f"{c['runs'][s]['timestamps'].get(LONG_NAME, {}).get('median_cue_s')} / {c['runs'][s]['timestamps'].get(LONG_NAME, {}).get('max_cue_s')}" for s in ("model", "silencedetect")))
    row("Boundaries of the long file matched within 1 s (of 5, descriptive; model / silencedetect)", lambda c: " / ".join(str(c['runs'][s]['boundary_hits_of_5']) for s in ('model', 'silencedetect')))
    row("**3. Timestamps usable for SRT**", lambda c: _yn(c["criteria"]["3_timestamps"]))
    row("Licence: model card / base model card", lambda c: f"{c['licence_model']} / {c['licence_base']} (`{c['base_model']}`)")
    row("**4. Licence allows use in the app**", lambda c: _yn(c["criteria"]["4_licence"]))
    row("Long file, judged run: Bengali letter share / last cue end as share of audio / words against reference", lambda c: (
        lambda lc: f"{lc['bengali_share']} / {lc['last_end_share']} / {lc['hyp_words']} of {lc['ref_words']}")(c["runs"][c["judged_on"]]["long_input"]))
    row("**5. 2-minute input without failure**", lambda c: _yn(c["criteria"]["5_long_input"]))
    row("**All five**", lambda c: "**PASS**" if c["passes_all"] else "**FAIL**")
    L += ["", "## Both runs, side by side (criteria 1 and 2 shown for each source; only the judged run counts)", "",
          "| Candidate | Source | Peak RAM final, MB | RTF short / long | Timestamp files passing | Long-file checks all true |", "| --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        for s, r in cands[k]["runs"].items():
            L.append(f"| {cands[k]['label']} | {s} | {r['ram_mb'].get('final')} | {r['rtf_short_pooled']} / {r['rtf_long']} | "
                     f"{sum(all(v['checks'].values()) for v in r['timestamps'].values())} of 11 | {r['long_input_checks_ok']} |")
    L += ["", "## Ranking inputs (frozen)", "",
          "| | Pooled strict WER, all 5,756 recordings [95 %] | P3 char drop, BanglaMUSE / SIB-Fleurs full (mean) | P3 word drop (mean) |", "| --- | --- | --- | --- |"]
    for k in keys:
        dr = result["p3_drops"][k]
        L.append(f"| {cands[k]['label']} | {wer[k]['wer'] * 100:.2f} % [{wer[k]['lo'] * 100:.2f}, {wer[k]['hi'] * 100:.2f}] | "
                 f"{dr['char_bm']:.4f} / {dr['char_sib']:.4f} ({dr['char_mean']:.4f}) | {dr['word_mean']:.4f} |")
    L += ["", "## Decision", ""]
    if d["chosen"]:
        c = cands[d["chosen"]]
        L.append(f"**{c['label']}** (`{c['model']}`, revision `{c['revision'][:8]}`), timestamp source **{c['source']}**: {d['rule']}.")
    else:
        L.append(f"**No model is chosen:** {d['rule']}.")
    fails = [f"{cands[k]['label']}: " + ", ".join(n for n, v in cands[k]["criteria"].items() if not v) for k in keys if not cands[k]["passes_all"]]
    if fails:
        L += ["", "Failed criteria: " + "; ".join(fails) + "."]
    L += ["", "## Limitation", "", LIMITATION, "",
          "## Per file", "", "| Candidate | Source | File | Audio s | Seconds | RTF | Cues | Error |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        for s, r in cands[k]["runs"].items():
            for f in r["per_file"]:
                L.append(f"| {cands[k]['label']} | {s} | `{f['name']}` | {f['audio_seconds']} | {f['seconds']} | {f['rtf']} | {f['cues']} | {f['error'] or ''} |")
    L += ["", "## Descriptive side checks (not criteria)", "",
          "| Candidate | Source | Transcripts of the 10 equal to the frozen P2 hypothesis | Strict WER, 10 short (n tiny, no interval) | Strict WER, long file | Model load s | Software |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        for s, r in cands[k]["runs"].items():
            sc, v = cands[k]["side_checks"][s], r["versions"]
            L.append(f"| {cands[k]['label']} | {s} | {sc['same_text_as_frozen_p2_of_10']} of 10 | {sc['wer_short_10'] and round(sc['wer_short_10'] * 100, 1)} % | "
                     f"{sc['wer_long'] and round(sc['wer_long'] * 100, 1)} % | {r['load_seconds']} | torch {v['torch']}, transformers {v['transformers']}, Python {v['python']} |")
    L += ["", "The pipelines are not the P2 decoder (P2: whole clip, no timestamps, GPU, other library versions), so equality with the P2 text is not expected "
          "for every clip. The five SIB-Fleurs short recordings are FLEURS train-split recordings (A6_DECISION.md section 2).", ""]
    return "\n".join(L)


def write_outputs(result: dict, out: Path, runtime_note: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, c in result["candidates"].items():
        for kind, r in c["runs"].items():
            for name, srt in r["srt"].items():
                if srt:
                    p = out / "srt" / kind / k
                    p.mkdir(parents=True, exist_ok=True)
                    (p / f"{name}.srt").write_text(srt, encoding="utf-8", newline="\n")
    slim = json.loads(json.dumps(result, ensure_ascii=False, default=str))
    for c in slim["candidates"].values():
        for r in c["runs"].values():
            r.pop("srt", None)
    (out / "a6_results.json").write_text(json.dumps(slim, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    cols = ["candidate", "source", "file", "audio_seconds", "seconds", "rtf", "runs_seconds", "cues", "error", "text"]
    with open(out / "a6_results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for k, c in result["candidates"].items():
            for kind, r in c["runs"].items():
                for x in r["per_file"]:
                    w.writerow({"candidate": k, "source": kind, "file": x["name"], "audio_seconds": x["audio_seconds"], "seconds": x["seconds"], "rtf": x["rtf"],
                                "runs_seconds": "|".join(map(str, x["runs_seconds"] or [])), "cues": x["cues"], "error": x["error"], "text": x["text"]})
    (out / "A6_RESULTS.md").write_text(render(result, runtime_note), encoding="utf-8", newline="\n")


def run_workers(keys: list[str], module: str, tag: str, audio_dir: Path = AUDIO_DIR) -> dict:
    """One fresh process per candidate, the offline prefix, the same interpreter and no other work of this study in memory."""
    env = dict(os.environ)
    env.update({"UV_OFFLINE": "1", "UV_NO_SYNC": "1", "UV_FROZEN": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONPATH": str(ROOT)})
    out = {}
    for k in keys:
        dest = SCRATCH / f"a6_worker{tag}_{k}.json"
        proc = subprocess.run([sys.executable, "-m", module, k, "--audio", str(audio_dir), "--out", str(dest)],
                              env=env, cwd=ROOT, capture_output=True, text=True)
        print(proc.stdout.strip()[-400:], proc.stderr.strip()[-200:], flush=True)
        out[k] = json.loads(dest.read_text(encoding="utf-8"))
    return out


def load_workers() -> tuple[dict, dict]:
    return ({k: json.loads((SCRATCH / f"a6_worker_{k}.json").read_text(encoding="utf-8")) for k in CANDS},
            {k: json.loads((SCRATCH / f"a6_worker_seg_{k}.json").read_text(encoding="utf-8")) for k in CANDS})


def main(argv=None) -> int:
    cmd = (argv if argv is not None else sys.argv[1:]) or ["select"]
    if cmd == ["select"]:
        print(json.dumps(selection(), indent=1, ensure_ascii=False))
    elif cmd == ["prepare"]:
        idx = prepare()
        print(json.dumps({"short": len(idx["short"]), "long_seconds": idx["long"]["seconds"], "boundaries_s": idx["long"]["boundaries_s"]}))
    elif cmd == ["run-model"]:
        run_workers(list(CANDS), "research.m2.a6_worker", "")
    elif cmd == ["run-seg"]:
        run_workers(list(CANDS), "research.m2.a6_worker_seg", "_seg")
    elif cmd == ["analyse"]:
        index = json.loads((AUDIO_DIR / "audio_manifest.json").read_text(encoding="utf-8"))
        result = analyse(*load_workers(), index)
        vers = {c["label"]: c["runs"]["model"]["versions"] for c in result["candidates"].values()}
        note = "Software: " + "; ".join(f"{k}: torch {v['torch']}, transformers {v['transformers']}, Python {v['python']}" for k, v in vers.items()) + "."
        write_outputs(result, A6_OUT, note)
        print(json.dumps({"decision": result["decision"], "source": {k: v["source"] for k, v in result["candidates"].items()},
                          "criteria": {k: v["criteria"] for k, v in result["candidates"].items()}}, indent=1))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
