"""P2 pilot support for ClipSarthi M2: clip draw, resumable JSONL, integrity checks, report.

Self-contained like materialise.py: the Kaggle notebook attaches this file next to
m2_common.py and m2_numparse.py. No model or GPU code lives here (see pilot_asr.py),
so everything in this file is unit-tested without models.

    python -m research.m2.pilot --draw     # write research/outputs/m2/p2_pilot/pilot_clips.csv
    python -m research.m2.pilot --check    # is the committed draw what the manifest gives?

The pilot uses asr_dev groups only. It is not a reported result and never feeds P3.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

try:                                    # package import (local)
    from research.m2 import m2_common as mc
except ImportError:                     # flat import (Kaggle input folder)
    import m2_common as mc

PILOT_SEED = "clipsarthi-m2-p2-pilot-v1"
N_PER_DATASET = 25
ENSURE_CONTAINERS = ("ogg",)            # BanglaMUSE speaker f1 files are Ogg/Opus stored as .mp3
SCHEMA = 1
RESULT_KEY = ("model", "config", "recording_id")
META_KEY = ("model", "config", "run_id")
RESULT_FIELDS = ("model", "config", "recording_id", "dataset", "hypothesis", "seconds", "audio_seconds")
META_FIELDS = ("model", "config", "run_id")

CLEAN_SCOPE = "sib_fleurs_clean"        # SIB-Fleurs clips from FLEURS dev+test, i.e. not FLEURS train

CLIP_FIELDS = ["recording_id", "dataset", "group_id", "sentence_id", "speaker_id", "container",
               "duration_s", "label", "fleurs_split", "rank"]

# ----------------------------------------------------------------- the line-up
WHISPER_CONFIGS = {
    "greedy": {"num_beams": 1, "do_sample": False, "language": "bn", "task": "transcribe"},
    "beam5": {"num_beams": 5, "do_sample": False, "language": "bn", "task": "transcribe"},
}
CTC_CONFIGS = {"ctc_greedy": {"decoder": "argmax", "language_model": None}}

# Approved order (HANDOFF section 6). revision_prefix is the revision whose card was
# reviewed in model_contamination.md; the notebook refuses a different revision.
MODELS = [
    {"id": "openai/whisper-base", "family": "whisper", "revision_prefix": "e37978b9",
     "contamination": "Unknown, cannot be ruled out", "configs": WHISPER_CONFIGS},
    {"id": "openai/whisper-large-v3-turbo", "family": "whisper", "revision_prefix": "41f01f3f",
     "contamination": "Unknown, cannot be ruled out", "configs": WHISPER_CONFIGS},
    {"id": "arijitx/wav2vec2-xls-r-300m-bengali", "family": "ctc", "revision_prefix": "45ed7c70",
     "contamination": "Flagged (OpenSLR 53), zero overlap measured; no language model",
     "configs": CTC_CONFIGS},
    {"id": "bangla-speech-processing/BanglaASR", "family": "whisper", "revision_prefix": "89c3a1b9",
     "contamination": "Clean, zero overlap measured", "configs": WHISPER_CONFIGS},
    {"id": "openai/whisper-large-v3", "family": "whisper", "revision_prefix": "06f233fe",
     "contamination": "Unknown, cannot be ruled out", "configs": WHISPER_CONFIGS},
]


# ===================================================================== hashing
def stable_hash(*parts) -> str:
    """Same function as freeze.stable_hash (a test keeps them equal)."""
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def sha256_file(path, lf: bool = False) -> str:
    data = Path(path).read_bytes()
    if lf:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


class IntegrityError(RuntimeError):
    pass


def check_frozen_inputs(paths: dict, expected: dict) -> dict:
    """Refuse to run unless every input has its frozen hash.

    paths: name -> file. expected: name -> sha256. Names ending in ``.py`` are
    hashed with line endings normalised to LF (as freeze_record does); the manifest
    is hashed as delivered. Returns name -> hash; raises IntegrityError listing every mismatch.
    """
    if set(paths) != set(expected):
        raise IntegrityError(f"input names {sorted(paths)} differ from expected {sorted(expected)}")
    got, bad = {}, []
    for name, p in sorted(paths.items()):
        p = Path(p)
        if not p.exists():
            bad.append(f"{name}: {p} is missing")
            continue
        got[name] = sha256_file(p, lf=p.suffix == ".py")
        if got[name] != expected[name]:
            bad.append(f"{name}: {got[name]} != frozen {expected[name]}")
    if bad:
        raise IntegrityError("frozen inputs do not match:\n  " + "\n  ".join(bad))
    return got


# ==================================================================== the draw
def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _draw_dataset(dev: list[dict], n: int, seed: str, dataset: str, ensure: tuple) -> list[dict]:
    ranked = sorted(dev, key=lambda r: (stable_hash(seed, r["recording_id"]), r["recording_id"]))
    rank_of = {r["recording_id"]: i for i, r in enumerate(ranked)}
    chosen, used, count = [], set(), collections.Counter()

    def take(r):
        chosen.append(r)
        used.add(r["group_id"])
        count[r["speaker_id"]] += 1

    for container in ensure:                    # best-ranked file of each required container
        cand = next((r for r in ranked if r["container"] == container and r["group_id"] not in used), None)
        if cand is not None:
            take(cand)

    by_speaker = collections.defaultdict(list)
    for r in ranked:
        by_speaker[r["speaker_id"]].append(r)
    order = {s: stable_hash(seed, "speaker", dataset, s) for s in by_speaker}
    active = set(by_speaker)
    while len(chosen) < n and active:
        spk = min(active, key=lambda s: (count[s], order[s]))     # least-used speaker takes the next turn
        cand = next((r for r in by_speaker[spk] if r["group_id"] not in used), None)
        if cand is None:
            active.discard(spk)
            continue
        take(cand)
    if len(chosen) < n:
        raise ValueError(f"{dataset}: only {len(chosen)} asr_dev groups available, {n} wanted")
    return [{**r, "rank": rank_of[r["recording_id"]]} for r in chosen]


def draw_pilot_clips(manifest: list[dict], n_per_dataset: int = N_PER_DATASET, seed: str = PILOT_SEED,
                     ensure_containers: tuple = ENSURE_CONTAINERS) -> list[dict]:
    """n clips per dataset from asr_dev groups only, one recording per sentence group.

    Recordings are ranked by stable_hash(seed, recording_id). Speakers then take turns
    (the speaker with the fewest clips so far, ties broken by a seeded hash), each taking its
    best-ranked recording whose group is still unused, so the speaker counts differ by at most
    one unless a speaker runs out of groups. For each container in ``ensure_containers`` that
    exists in a dataset's asr_dev pool, the best-ranked file of that container is taken first.
    The result does not depend on the order of the manifest rows.
    """
    out = []
    for dataset in sorted({r["dataset"] for r in manifest}):
        dev = [r for r in manifest if r["dataset"] == dataset and int(r["asr_dev"]) == 1]
        out += _draw_dataset(dev, n_per_dataset, seed, dataset, ensure_containers)
    for c in ensure_containers:
        if not any(r["container"] == c for r in out):
            raise ValueError(f"the draw contains no {c!r} recording")
    out.sort(key=lambda r: (r["dataset"], r["recording_id"]))
    return out


def write_clips_csv(path, clips: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLIP_FIELDS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(clips)


def describe_draw(clips: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for c in clips:
        by[c["dataset"]].append(c)
    return {d: {"clips": len(rs),
                "groups": len({r["group_id"] for r in rs}),
                "speakers": dict(sorted(collections.Counter(r["speaker_id"] for r in rs).items())),
                "containers": dict(sorted(collections.Counter(r["container"] for r in rs).items())),
                "fleurs_split": dict(sorted(collections.Counter(r["fleurs_split"] or "-" for r in rs).items())),
                "audio_seconds": round(sum(float(r["duration_s"]) for r in rs), 1),
                "longest_s": max(float(r["duration_s"]) for r in rs)}
            for d, rs in sorted(by.items())}


# ====================================================== resumable JSONL storage
class StoreCorrupt(RuntimeError):
    pass


class DuplicateKey(RuntimeError):
    pass


class DeliberateInterrupt(Exception):
    """Raised on purpose to test that a run can be resumed."""


class JsonlStore:
    """Append-only JSON lines, one record per key, safe to resume after a crash.

    - ``append`` writes one whole line, flushes and fsyncs, so a crash loses at most
      the record being written.
    - On open, anything after the last newline is a torn write and is cut off
      (``repaired_tail_bytes`` says how much). A complete line that is not valid JSON,
      or lacks a key field, is corruption and raises StoreCorrupt: it is never repaired silently.
    - A second record with an existing key is refused (DuplicateKey).
    """

    def __init__(self, path, key_fields=RESULT_KEY, required=RESULT_FIELDS):
        self.path = Path(path)
        self.key_fields = tuple(key_fields)
        self.required = tuple(required)
        self.repaired_tail_bytes = 0
        self.records: list[dict] = []
        self._count: collections.Counter = collections.Counter()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._load()
        self._fh = open(self.path, "ab")

    def _load(self) -> None:
        data = self.path.read_bytes()
        cut = data.rfind(b"\n") + 1
        if cut != len(data):
            self.repaired_tail_bytes = len(data) - cut
            with open(self.path, "r+b") as f:
                f.truncate(cut)
            data = data[:cut]
        for n, line in enumerate(data.split(b"\n")[:-1] if data else [], start=1):
            try:
                rec = json.loads(line.decode("utf-8"))
                key = self.key_of(rec)
            except (ValueError, KeyError, TypeError) as e:
                raise StoreCorrupt(f"{self.path.name} line {n}: {e!r}") from e
            self.records.append(rec)
            self._count[key] += 1

    def key_of(self, rec: dict) -> tuple:
        return tuple(rec[k] for k in self.key_fields)

    def done(self, key: tuple) -> bool:
        return key in self._count

    def keys(self) -> set:
        return set(self._count)

    def duplicates(self) -> list:
        return sorted(k for k, c in self._count.items() if c > 1)

    def append(self, rec: dict) -> None:
        missing = [k for k in self.required if k not in rec]
        if missing:
            raise ValueError(f"record lacks {missing}")
        key = self.key_of(rec)
        if key in self._count:
            raise DuplicateKey(key)
        line = json.dumps({"schema": SCHEMA, **rec}, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")) + "\n"
        self._fh.write(line.encode("utf-8"))
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.records.append(json.loads(line))
        self._count[key] += 1

    def verify(self, expected_keys) -> dict:
        """No clip missing, none duplicated, none unexpected."""
        expected = set(expected_keys)
        have = set(self._count)
        out = {"records": len(self.records), "expected": len(expected),
               "missing": sorted(expected - have), "unexpected": sorted(have - expected),
               "duplicates": self.duplicates()}
        out["ok"] = not (out["missing"] or out["unexpected"] or out["duplicates"])
        return out

    def close(self) -> None:
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_results(path) -> JsonlStore:
    return JsonlStore(path, RESULT_KEY, RESULT_FIELDS)


def open_meta(path) -> JsonlStore:
    return JsonlStore(path, META_KEY, META_FIELDS)


class InterruptBudget:
    """Stops a run on purpose after ``limit`` newly written records (None = never)."""

    def __init__(self, limit=None):
        self.limit, self.used = limit, 0

    def check(self) -> None:
        if self.limit is not None and self.used >= self.limit:
            raise DeliberateInterrupt(f"deliberate interruption after {self.used} new records")

    def record(self) -> None:
        self.used += 1


def run_clips(store: JsonlStore, model: str, config: str, clips: list[dict], transcribe,
              run_id: str, budget: InterruptBudget | None = None) -> dict:
    """Run ``transcribe(clip) -> {"hypothesis", "seconds", ...}`` over the clips, skipping
    every (model, config, recording_id) already in the store and writing each result at once."""
    budget = budget or InterruptBudget()
    skipped = ran = 0
    for clip in clips:
        key = (model, config, clip["recording_id"])
        if store.done(key):
            skipped += 1
            continue
        budget.check()
        out = transcribe(clip)
        store.append({**out, "model": model, "config": config, "recording_id": clip["recording_id"],
                      "dataset": clip["dataset"], "audio_seconds": float(clip["duration_s"]),
                      "run_id": run_id, "written_at": time.time()})
        budget.record()
        ran += 1
    return {"skipped": skipped, "ran": ran}


def check_prompt(prompt: str | None, config: dict) -> str:
    """The decoder prompt must start with the configured language and task tokens. ``None`` (the
    probe could not see the prompt) is an error: forced decoding is a rule, so it is never assumed."""
    want = f"<|startoftranscript|><|{config['language']}|><|{config['task']}|>"
    if not prompt:
        raise RuntimeError(f"could not read the decoder prompt; cannot confirm {want}")
    if not prompt.startswith(want):
        raise RuntimeError(f"decoder prompt {prompt!r} does not start with {want!r}: language/task not forced")
    return prompt


def expected_result_keys(clips: list[dict], models=MODELS) -> set:
    return {(m["id"], cfg, c["recording_id"]) for m in models for cfg in m["configs"] for c in clips}


def find_resume_file(input_root, name: str = "pilot_results.jsonl"):
    """The previous run's results among the notebook inputs, or None. More than one is an error:
    which one to continue from is not for the code to guess."""
    found = sorted(Path(input_root).rglob(name)) if Path(input_root).exists() else []
    if len(found) > 1:
        raise RuntimeError(f"several {name} among the inputs, cannot choose: {[str(p) for p in found]}")
    return found[0] if found else None


def seed_from_previous(previous, target) -> dict:
    """Copy a previous run's results into the working directory (never touches the input)."""
    target = Path(target)
    if previous is None or target.exists():
        return {"copied_from": None}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(Path(previous).read_bytes())
    return {"copied_from": str(previous)}


# ================================================================ audio inputs
def extract_clips(clips: list[dict], tar_paths: dict, dest) -> dict:
    """Extract only the pilot clips from the notebook-01 tar files.

    tar_paths: dataset -> tar file with members ``audio/<dataset>/<recording_id>.flac``.
    Returns recording_id -> extracted path. A missing member is an error."""
    import tarfile

    dest = Path(dest)
    out = {}
    by_ds = collections.defaultdict(list)
    for c in clips:
        by_ds[c["dataset"]].append(c["recording_id"])
    for ds, ids in by_ds.items():
        with tarfile.open(tar_paths[ds]) as tar:
            for rid in ids:
                member = tar.getmember(f"audio/{ds}/{rid}.flac")   # KeyError if absent
                if not member.isfile():
                    raise RuntimeError(f"{rid}: not a regular file in the tar")
                target = dest / f"{rid}.flac"
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src:
                    target.write_bytes(src.read())
                out[rid] = target
    return out


def load_audio(path, expected_seconds: float, tolerance_s: float = 0.02):
    """float32 mono 16 kHz array; its length must match the manifest duration."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != 16000 or audio.ndim != 1:
        raise RuntimeError(f"{path}: expected 16 kHz mono, got {sr} Hz, shape {audio.shape}")
    if abs(len(audio) / sr - expected_seconds) > tolerance_s:
        raise RuntimeError(f"{path}: {len(audio) / sr:.3f} s, manifest says {expected_seconds} s")
    return audio


# ============================================================== scoring, report
def _share(texts: list[str]) -> dict:
    return mc.script_share(" ".join(texts))


def _score(refs, hyps, view):
    s = mc.pooled_error_rates(refs, hyps, view)
    return {"wer": s["wer"], "cer": s["cer"], "cer_grapheme": s["cer_grapheme"],
            "word_total": s["word_total"], "char_total": s["char_total"],
            "word_sub": s["word_sub"], "word_del": s["word_del"], "word_ins": s["word_ins"],
            "ref_numbers": s["ref_numbers"], "hyp_numbers": s["hyp_numbers"]}


def summarise(results: list[dict], meta: list[dict], manifest: list[dict], models=MODELS) -> list[dict]:
    """One row per (model, config), over all clips and per dataset. Scoring is the frozen
    m2_common.pooled_error_rates, nothing else. Model order is the approved order."""
    ref = {r["recording_id"]: r["reference"] for r in manifest}
    # SIB-Fleurs recordings whose sentence is in FLEURS dev or test, not train (freeze.is_clean_subset)
    clean_ids = {r["recording_id"] for r in manifest
                 if r["dataset"] == "sib_fleurs_bn" and r["fleurs_split"] in ("dev", "test")}
    by_key = collections.defaultdict(list)
    for r in results:
        by_key[(r["model"], r["config"])].append(r)
    meta_by = collections.defaultdict(list)
    for m in meta:
        meta_by[(m["model"], m["config"])].append(m)
    rows = []
    for spec in models:
        for cfg in spec["configs"]:
            rs = sorted(by_key.get((spec["id"], cfg), []), key=lambda r: r["recording_id"])
            if not rs:
                continue
            ms = meta_by.get((spec["id"], cfg), [])
            row = {"model": spec["id"], "config": cfg, "contamination": spec["contamination"],
                   "clips": len(rs),
                   "seconds_per_clip_mean": statistics.fmean(r["seconds"] for r in rs),
                   "seconds_per_clip_median": statistics.median(r["seconds"] for r in rs),
                   "real_time_factor": sum(r["seconds"] for r in rs) / sum(r["audio_seconds"] for r in rs),
                   "peak_vram_bytes": max((m.get("peak_vram_bytes") or 0 for m in ms), default=0) or None,
                   "load_seconds": sum(m.get("load_seconds", 0.0) for m in ms) or None,
                   "empty_hypotheses": sum(1 for r in rs if not mc.normalise(r["hypothesis"], "strict")),
                   "decoder_prompts": sorted({m["decoder_prompt"] for m in ms if m.get("decoder_prompt")}),
                   "scopes": {}}
            scopes = {"all": rs}
            for ds in sorted({r["dataset"] for r in rs}):
                scopes[ds] = [r for r in rs if r["dataset"] == ds]
            clean = [r for r in rs if r["recording_id"] in clean_ids]
            if clean:
                scopes[CLEAN_SCOPE] = clean
            for name, sub in scopes.items():
                refs = [ref[r["recording_id"]] for r in sub]
                hyps = [r["hypothesis"] for r in sub]
                row["scopes"][name] = {
                    "clips": len(sub), "script_share": _share(hyps),
                    "primary": _score(refs, hyps, "primary"), "strict": _score(refs, hyps, "strict")}
            rows.append(row)
    return rows


def _pct(x) -> str:
    return f"{100 * x:.1f}"


def _num_log(side: dict) -> str:
    reasons = ", ".join(f"{k} {v}" for k, v in sorted(side["unsupported_by_reason"].items())) or "none"
    return f"{side['converted']} converted, {side['unsupported']} unchanged ({reasons})"


def render_report(rows: list[dict], draw: dict, run_info: dict) -> str:
    """Markdown report: the tables the owner asked for, plus what must be said with them."""
    n_clips = sum(d["clips"] for d in draw.values())
    per_ds = min(d["clips"] for d in draw.values())
    L = [f"# P2 pilot report ({n_clips} clips, `asr_dev` only)", "",
         "Not a reported result. Decoding settings are chosen on `asr_dev`; these clips are never in a "
         "reported test number. Scored with the frozen normaliser v1.0.2 (`m2_common.pooled_error_rates`).",
         "WER and CER are percentages, pooled over clips. No confidence intervals: with "
         f"{per_ds} clips per dataset, differences of a few points between models are within noise.", ""]
    L += ["## Draw", "", "| Dataset | Clips | Groups | Speakers | Containers | FLEURS split | Audio (s) | Longest (s) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for ds, d in draw.items():
        L.append(f"| {ds} | {d['clips']} | {d['groups']} | {d['speakers']} | {d['containers']} | "
                 f"{d['fleurs_split']} | {d['audio_seconds']} | {d['longest_s']} |")
    L += ["", "## Speed, memory, script share", "",
          "Seconds per clip: audio in memory to text out, model loading excluded, batch size 1. "
          "RTF = decoding seconds / audio seconds. Peak VRAM = `torch.cuda.max_memory_allocated()` "
          "(weights included), reset before each model and config. Script share = share of letters "
          f"in the hypotheses, all {n_clips} clips.", "",
          "| Model | Config | Contamination | s/clip (mean, median) | RTF | Peak VRAM (GB) | Load (s) | "
          "Bengali % | Latin % | Other % | Empty |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        sh = r["scopes"]["all"]["script_share"]
        vram = f"{r['peak_vram_bytes'] / 1e9:.2f}" if r["peak_vram_bytes"] else "n/a"
        load = f"{r['load_seconds']:.1f}" if r["load_seconds"] else "n/a"
        L.append(f"| `{r['model']}` | {r['config']} | {r['contamination']} | "
                 f"{r['seconds_per_clip_mean']:.2f}, {r['seconds_per_clip_median']:.2f} | "
                 f"{r['real_time_factor']:.3f} | {vram} | {load} | {_pct(sh['bengali'])} | "
                 f"{_pct(sh['latin'])} | {_pct(sh['other'])} | {r['empty_hypotheses']} |")
    L += ["", "## WER and CER, both views", "",
          "CER = code points (primary figure); CER-g = grapheme clusters (secondary). "
          f"`{CLEAN_SCOPE}` = the SIB-Fleurs clips whose sentence is in FLEURS dev or test, i.e. not in FLEURS train "
          "(the clips a Whisper-family model is least likely to have seen); it is a subset of `sib_fleurs_bn` and "
          "very small, so read it as an illustration only.", "",
          "| Model | Config | Scope | Primary WER | Primary CER | Primary CER-g | Strict WER | Strict CER | Strict CER-g |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        for scope, s in r["scopes"].items():
            p, t = s["primary"], s["strict"]
            L.append(f"| `{r['model']}` | {r['config']} | {scope} ({s['clips']}) | {_pct(p['wer'])} | "
                     f"{_pct(p['cer'])} | {_pct(p['cer_grapheme'])} | {_pct(t['wer'])} | "
                     f"{_pct(t['cer'])} | {_pct(t['cer_grapheme'])} |")
    L += ["", "## Where the word errors come from (strict view, all clips)", "",
          "Substitutions + deletions + insertions = WER. A WER above 100 % means insertions: the model wrote more "
          "words than were spoken (repetition loops, or text in another script).", "",
          "| Model | Config | Substitutions % | Deletions % | Insertions % | WER % |", "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        s = r["scopes"]["all"]["strict"]
        n = s["word_total"] or 1
        L.append(f"| `{r['model']}` | {r['config']} | {_pct(s['word_sub'] / n)} | {_pct(s['word_del'] / n)} | "
                 f"{_pct(s['word_ins'] / n)} | {_pct(s['wer'])} |")
    L += ["", f"## Number-parser log (primary view, all {n_clips} clips)", "",
          "| Model | Config | References | Hypotheses |", "| --- | --- | --- | --- |"]
    for r in rows:
        p = r["scopes"]["all"]["primary"]
        L.append(f"| `{r['model']}` | {r['config']} | {_num_log(p['ref_numbers'])} | {_num_log(p['hyp_numbers'])} |")
    L += ["", "## Decoding", "",
          "- **Language and task are forced for every Whisper-family research run:** `language=\"bn\"`, "
          "`task=\"transcribe\"` (the owner's rule). The model's own language detection is never used, so a "
          "result here does not say how a model behaves when it must guess the language; script share still "
          "shows whether a forced-Bengali model writes Bengali.",
          "- Configs: `greedy` (1 beam) and `beam5` (5 beams), both without sampling; fp16 on GPU, batch size 1. "
          "XLS-R: greedy CTC (argmax), no language model.", "",
          "Decoder prompt the model actually received on its first step (read from a forward hook before each "
          "config; the run stops if it is not `<|startoftranscript|><|bn|><|transcribe|>...`):", ""]
    for r in rows:
        if r["decoder_prompts"]:
            L.append(f"- `{r['model']}` / {r['config']}: " + "; ".join(f"`{x}`" for x in r["decoder_prompts"]))
    L += ["", "## Run", ""] + [f"- {k}: {v}" for k, v in run_info.items()]
    L += ["", "## Reading these numbers", "",
          "- Contamination column is from `model_contamination.md`. Whisper-family results on SIB-Fleurs "
          "carry its caveat: FLEURS train text cannot be ruled out of web-scale training data.",
          "- `arijitx/wav2vec2-xls-r-300m-bengali` is decoded greedily, without the n-gram language model.",
          "- Timings come from one GPU session; the first clip of each config is preceded by a warm-up "
          "call that is not recorded.", ""]
    return "\n".join(L)


# ====================================================================== CLI
ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "research" / "outputs" / "m2" / "p1" / "manifest.csv"
OUT = ROOT / "research" / "outputs" / "m2" / "p2_pilot"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--draw", action="store_true", help="write pilot_clips.csv from the manifest")
    g.add_argument("--check", action="store_true", help="fail if pilot_clips.csv differs from a fresh draw")
    args = ap.parse_args(argv)
    clips = draw_pilot_clips(read_manifest(MANIFEST))
    target = OUT / "pilot_clips.csv"
    if args.draw:
        OUT.mkdir(parents=True, exist_ok=True)
        write_clips_csv(target, clips)
        print(json.dumps(describe_draw(clips), ensure_ascii=False, indent=1))
        print("pilot_clips.csv sha256", sha256_file(target))
        return 0
    tmp = OUT / "pilot_clips.check.tmp"
    write_clips_csv(tmp, clips)
    same = tmp.read_bytes() == target.read_bytes()
    tmp.unlink()
    print("committed draw matches a fresh draw" if same else "committed draw DIFFERS from a fresh draw")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
