"""A5 scoring: WER and CER of XLS-R and Whisper on the team's own recordings, per clip type.

One command (run from the repo root on the research/m2 branch):

    uv run python -m research.m2.a5_score --recordings <folder> --transcripts <folder> --out <folder>

  recordings   audio files named like the clip, e.g. SPK007-READ.m4a, SPK007-SP.wav, SPK007-CM.mp3
  transcripts  hand transcripts, one UTF-8 text file per clip, SPK007-READ.txt (no ASR drafts, ever)
  out          a5_scores.csv, a5_per_clip.csv, A5_SCORES.md, a5_meta.json, hypotheses.jsonl

Clip type comes from the name: SPKnnn-READ = read, SPKnnn-SP = spontaneous, SPKnnn-CM = code-mixed
(an optional number may follow: SPK007-SP-2). Speaker = the SPKnnn part; the 95% intervals resample speakers.

Hypotheses. For every clip and system ("xlsr", "whisper") missing from <out>/hypotheses.jsonl the
models are run on the recording (XLS-R 300m Bengali at the app's pinned revision on the app's
silence-cut segments, greedy; Whisper base, greedy, language Bangla), and the text is written there,
so a second run only scores. To score hypotheses made elsewhere give --hypotheses file.jsonl with one
JSON object per line {"clip_id": ..., "system": ..., "text": ...}; --no-run never starts a model.

Scoring (the A5 plan, PHASE_C_SPEC.md sections 1 and 3), the same text rules on reference and
hypothesis, always:
  * markup in the hand transcript is parsed first: [[fil|x]] (a filler; the primary view removes it if x
    is in the FIL list, the strict view keeps x), [[frag|x]] and [[noise]] (removed in every view),
    [[unc]] or [[unc|x]] (the clip is excluded from the main numbers; a second table scores it with the
    span removed). An unknown tag is an error, never silently ignored.
  * primary view = frozen normaliser v1.0.2 steps a to g (number canonicalisation included) plus the FIL
    removal and the optional alias file; strict view = the same without number canonicalisation, without
    FIL removal and without aliases. WER on whitespace tokens, CER on code points (jiwer), grapheme CER
    as a secondary, all pooled (total errors / total reference units).
  * the A5 normaliser v1.1.0 is SPECIFIED but NOT FROZEN (no alias table yet). This command is the
    implementation; the alias file is optional and empty by default. Say so when quoting numbers.
Nothing here changes research/m2/m2_common.py or the frozen v1.0.2 files.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import regex

from research.m2 import m2_common as mc

SEED = 20261127
BOOTSTRAP = 1000
MIN_SPEAKERS_FOR_CI = 5
FIL = ("আ", "আঁ", "উম", "উমম")
KNOWN_TAGS = ("fil", "frag", "noise", "unc")
CLIP_TYPES = {"READ": "read", "SP": "spontaneous", "CM": "code-mixed"}
TYPE_ORDER = ("read", "spontaneous", "code-mixed")
SYSTEMS = ("xlsr", "whisper")
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".mp4", ".webm", ".mkv", ".amr", ".3gp"}
CLIP_ID = re.compile(r"^(?P<spk>[A-Za-z]+\d+)-(?P<kind>READ|SP|CM)(?:[-_]?(?P<n>\d+))?$", re.IGNORECASE)
TAG = regex.compile(r"\[\[\s*(?P<tag>[A-Za-z]+)\s*(?:\|(?P<body>[^\[\]]*?))?\s*\]\]")
XLSR_REPO = "arijitx/wav2vec2-xls-r-300m-bengali"
XLSR_REVISION = "45ed7c704f276acb9ed6ef234b66e67a1a2cb864"      # the app's pin (config.BANGLA_ASR_REVISION)
SPEC_STATUS = "v1.1.0 specified in PHASE_C_SPEC.md section 3, NOT frozen; alias table empty unless --aliases is given"
NUMBERS_KEYS = ("wer", "cer", "cer_grapheme")


# --------------------------------------------------------------------------- clips

def parse_clip_id(clip_id: str) -> tuple[str, str]:
    """(speaker, clip type) from a clip id such as SPK007-SP. ValueError for a name that does not follow the scheme."""
    m = CLIP_ID.match(clip_id)
    if not m:
        raise ValueError(f"{clip_id!r}: clip names look like SPK007-READ, SPK007-SP or SPK007-CM")
    return m["spk"].upper(), CLIP_TYPES[m["kind"].upper()]


# --------------------------------------------------------------------------- markup and text rules

def resolve_markup(text: str, view: str) -> tuple[str, dict]:
    """Strip the hand-transcript markup for one view. Returns (plain text, info) with info = {"unc": bool, "tags": Counter}.
    Every tag leaves a space, so neighbouring words never glue together. Unknown tags and stray brackets raise ValueError."""
    info = {"unc": False, "tags": Counter()}

    def sub(m):
        tag, body = m["tag"].lower(), (m["body"] or "").strip()
        if tag not in KNOWN_TAGS:
            raise ValueError(f"unknown markup tag [[{m['tag']}]] (known: {', '.join(KNOWN_TAGS)})")
        info["tags"][tag] += 1
        if tag == "unc":
            info["unc"] = True
            return " "
        if tag == "fil":
            return f" {body} " if (view == "strict" or body not in FIL) else " "
        return " "                                          # frag, noise

    out = TAG.sub(sub, text)
    if "[[" in out or "]]" in out:
        raise ValueError("unbalanced [[ or ]] in the transcript")
    return out, info


def load_aliases(path: Path | None) -> dict[str, str]:
    """Tab-separated 'variant<TAB>canonical' lines; empty when no file is given."""
    if path is None:
        return {}
    out = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip() and not line.startswith("#"):
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}:{n}: expected variant<TAB>canonical")
            out[mc.normalise(parts[0], "strict")] = mc.normalise(parts[1], "strict")
    return out


def view_text(text: str, view: str, aliases: dict[str, str] | None = None) -> str:
    """Text as scored in one view (markup already resolved): the normaliser, then FIL removal and aliases in the primary view only."""
    if view == "strict":
        return mc.normalise(text, "strict")
    toks = mc.normalise(text, "primary").split()
    toks = [t for t in toks if t not in FIL]
    if aliases:
        toks = [aliases.get(t, t) for t in toks]
    return " ".join(toks)


def reference_views(raw: str, aliases: dict[str, str] | None = None) -> tuple[dict[str, str], dict]:
    out, info = {}, {}
    for view in mc.VIEWS:
        text, i = resolve_markup(raw, view)
        out[view] = view_text(text, view, aliases)
        info = i
    return out, info


# --------------------------------------------------------------------------- scoring

def clip_errors(ref: str, hyp: str, view: str, aliases: dict[str, str] | None = None) -> dict:
    """Error counts for one clip. `ref` has its markup resolved already; `hyp` is plain ASR text."""
    h = view_text(hyp, view, aliases)
    return mc.utterance_errors(ref, h, view)


def pooled(counts: list[dict]) -> dict:
    keys = ("word_sub", "word_del", "word_ins", "word_total", "char_sub", "char_del", "char_ins", "char_total",
            "grapheme_sub", "grapheme_del", "grapheme_ins", "grapheme_total")
    tot = {k: sum(c[k] for c in counts) for k in keys}
    we = tot["word_sub"] + tot["word_del"] + tot["word_ins"]
    ce = tot["char_sub"] + tot["char_del"] + tot["char_ins"]
    ge = tot["grapheme_sub"] + tot["grapheme_del"] + tot["grapheme_ins"]
    return {"ref_words": tot["word_total"], "ref_chars": tot["char_total"], "word_errors": we, "char_errors": ce,
            "wer": we / tot["word_total"] if tot["word_total"] else float("nan"),
            "cer": ce / tot["char_total"] if tot["char_total"] else float("nan"),
            "cer_grapheme": ge / tot["grapheme_total"] if tot["grapheme_total"] else float("nan")}


def bootstrap_ci(counts: list[dict], speakers: list[str], seed: int = SEED, n: int = BOOTSTRAP) -> dict:
    """95% percentile intervals of pooled WER and CER, resampling speakers (not clips). Empty when there are too few speakers."""
    uniq = sorted(set(speakers))
    if len(uniq) < MIN_SPEAKERS_FOR_CI:
        return {}
    idx = {s: [i for i, x in enumerate(speakers) if x == s] for s in uniq}
    w_err = np.array([c["word_sub"] + c["word_del"] + c["word_ins"] for c in counts], float)
    w_tot = np.array([c["word_total"] for c in counts], float)
    c_err = np.array([c["char_sub"] + c["char_del"] + c["char_ins"] for c in counts], float)
    c_tot = np.array([c["char_total"] for c in counts], float)
    rng = np.random.default_rng(seed)
    wer, cer = [], []
    for _ in range(n):
        pick = [i for s in rng.choice(uniq, size=len(uniq), replace=True) for i in idx[s]]
        if w_tot[pick].sum() > 0:
            wer.append(w_err[pick].sum() / w_tot[pick].sum())
        if c_tot[pick].sum() > 0:
            cer.append(c_err[pick].sum() / c_tot[pick].sum())
    out = {}
    if wer:
        out.update(wer_lo=float(np.percentile(wer, 2.5)), wer_hi=float(np.percentile(wer, 97.5)))
    if cer:
        out.update(cer_lo=float(np.percentile(cer, 2.5)), cer_hi=float(np.percentile(cer, 97.5)))
    return out


def score(clips: list[dict], hyps: dict[tuple[str, str], str], systems: list[str], aliases: dict[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """clips: [{"clip_id", "speaker", "type", "reference"}]. hyps: {(clip_id, system): text}.
    Returns (summary rows, per-clip rows). Summary rows: system x clip type (+ 'all') x subset (main | with_unc) x view."""
    refs = {}
    for c in clips:
        views, info = reference_views(c["reference"], aliases)
        refs[c["clip_id"]] = (views, info["unc"], info["tags"])
    per_clip, summary = [], []
    for system in systems:
        scored = []
        for c in clips:
            h = hyps.get((c["clip_id"], system))
            if h is None:
                continue
            views, unc, _ = refs[c["clip_id"]]
            row = {"system": system, "clip_id": c["clip_id"], "speaker": c["speaker"], "clip_type": c["type"], "unc": int(unc)}
            counts = {}
            for view in mc.VIEWS:
                counts[view] = clip_errors(views[view], h, view, aliases)
                p = pooled([counts[view]])
                row.update({f"wer_{view}": p["wer"], f"cer_{view}": p["cer"], f"ref_words_{view}": p["ref_words"]})
            per_clip.append(row)
            scored.append((c, unc, counts))
        for kind in (*TYPE_ORDER, "all"):
            for subset in ("main", "with_unc"):
                sel = [(c, counts) for c, unc, counts in scored if (kind == "all" or c["type"] == kind) and (subset == "with_unc" or not unc)]
                excluded = sum(1 for c, unc, _ in scored if (kind == "all" or c["type"] == kind) and unc)
                if not sel:
                    continue
                for view in mc.VIEWS:
                    cnts = [counts[view] for _, counts in sel]
                    row = {"system": system, "clip_type": kind, "subset": subset, "view": view, "n_clips": len(sel),
                           "n_speakers": len({c["speaker"] for c, _ in sel}), "n_unc_clips": excluded, **pooled(cnts),
                           **bootstrap_ci(cnts, [c["speaker"] for c, _ in sel])}
                    summary.append(row)
    return summary, per_clip


# --------------------------------------------------------------------------- the models

def read_audio(path: Path) -> np.ndarray:
    """16 kHz mono float32 through ffmpeg."""
    proc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg could not read {path}: {proc.stderr.decode(errors='replace')[-200:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def run_systems(todo: dict[str, list[tuple[str, Path]]], language: str = "bn") -> dict[tuple[str, str], str]:
    """Run the models. todo: {system: [(clip_id, audio path), ...]}. Heavy imports stay inside."""
    import soundfile as sf
    import torch

    from research.m2 import a6_segment as seg

    out: dict[tuple[str, str], str] = {}
    if todo.get("xlsr"):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        processor = Wav2Vec2Processor.from_pretrained(XLSR_REPO, revision=XLSR_REVISION)
        model = Wav2Vec2ForCTC.from_pretrained(XLSR_REPO, revision=XLSR_REVISION, torch_dtype=torch.float32).eval()
        for clip_id, path in todo["xlsr"]:
            audio = read_audio(path)
            with tempfile.TemporaryDirectory() as tmp:
                wav = Path(tmp) / "clip.wav"
                sf.write(wav, audio, seg.SR)
                segments, _ = seg.segments_from_log(seg.silencedetect_log(wav), len(audio) / seg.SR)
            pieces = []
            for a, b in segments or [(0.0, len(audio) / seg.SR)]:
                chunk = audio[int(a * seg.SR):int(b * seg.SR)]
                if len(chunk) < 400:
                    continue
                inputs = processor(chunk, sampling_rate=seg.SR, return_tensors="pt")
                with torch.inference_mode():
                    ids = model(inputs.input_values).logits.argmax(dim=-1)
                pieces.append(processor.batch_decode(ids)[0].strip())
            out[(clip_id, "xlsr")] = " ".join(p for p in pieces if p)
            print(f"  xlsr    {clip_id}", flush=True)
        del model
    if todo.get("whisper"):
        import whisper
        model = whisper.load_model("base")
        for clip_id, path in todo["whisper"]:
            res = model.transcribe(read_audio(path), language=language, task="transcribe", fp16=False, temperature=0.0,
                                   condition_on_previous_text=False)
            out[(clip_id, "whisper")] = res["text"].strip()
            print(f"  whisper {clip_id}", flush=True)
    return out


# --------------------------------------------------------------------------- files

def read_hypotheses(path: Path) -> dict[tuple[str, str], str]:
    hyps = {}
    if path.exists():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                d = json.loads(line)
                if not {"clip_id", "system", "text"} <= set(d):
                    raise ValueError(f"{path}:{n}: needs clip_id, system and text")
                hyps[(d["clip_id"], d["system"])] = d["text"]
    return hyps


def append_hypotheses(path: Path, new: dict[tuple[str, str], str]) -> None:
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        for (clip_id, system), text in new.items():
            fh.write(json.dumps({"clip_id": clip_id, "system": system, "text": text}, ensure_ascii=False) + "\n")


def load_clips(transcripts: Path) -> list[dict]:
    clips, problems = [], []
    for p in sorted(transcripts.glob("*.txt")):
        try:
            spk, kind = parse_clip_id(p.stem)
        except ValueError as e:
            problems.append(str(e))
            continue
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            problems.append(f"{p.name}: empty transcript")
            continue
        clips.append({"clip_id": p.stem, "speaker": spk, "type": kind, "reference": text})
    if problems:
        raise ValueError("transcripts folder problems:\n  " + "\n  ".join(problems))
    if not clips:
        raise ValueError(f"no .txt transcripts in {transcripts}")
    return clips


def find_recordings(folder: Path | None) -> dict[str, Path]:
    if folder is None:
        return {}
    found: dict[str, Path] = {}
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in AUDIO_EXT and p.stem not in found:
            found[p.stem] = p
    return found


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def write_outputs(out: Path, summary: list[dict], per_clip: list[dict], meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cols = ["system", "clip_type", "subset", "view", "n_clips", "n_speakers", "n_unc_clips", "ref_words", "ref_chars", "word_errors",
            "char_errors", "wer", "wer_lo", "wer_hi", "cer", "cer_lo", "cer_hi", "cer_grapheme"]
    with open(out / "a5_scores.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    if per_clip:
        with open(out / "a5_per_clip.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_clip[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(per_clip)
    (out / "a5_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# A5 scores", "", f"Normaliser: {meta['normaliser_note']}", "",
             "Pooled WER / CER (code points), percent; 95% interval resamples speakers (shown with 5 or more). "
             "Main = clips without [[unc]]; the second table adds them with the uncertain span removed.", ""]
    for subset, title in (("main", "Main numbers"), ("with_unc", "Including [[unc]] clips (span removed)")):
        lines += [f"## {title}", ""]
        for system in meta["systems"]:
            lines += [f"### {system}", "", "| Clip type | clips | speakers | ref words | WER primary | WER strict | CER primary | CER strict |",
                      "|---|---:|---:|---:|---|---|---|---|"]
            for kind in (*TYPE_ORDER, "all"):
                rows = {r["view"]: r for r in summary if r["system"] == system and r["clip_type"] == kind and r["subset"] == subset}
                if not rows:
                    continue
                p, s = rows["primary"], rows["strict"]

                def cell(r, key):
                    v = r.get(key)
                    if v is None or v != v:
                        return "n/a"
                    ci = f" [{100 * r[key + '_lo']:.1f}, {100 * r[key + '_hi']:.1f}]" if f"{key}_lo" in r else ""
                    return f"{100 * v:.1f}{ci}"
                lines.append(f"| {kind} | {p['n_clips']} | {p['n_speakers']} | {p['ref_words']} | {cell(p, 'wer')} | {cell(s, 'wer')} | "
                             f"{cell(p, 'cer')} | {cell(s, 'cer')} |")
            lines.append("")
    if meta["missing_hypotheses"]:
        lines += ["## Not scored", "", *[f"- {k}: {v} clip(s) without a hypothesis" for k, v in meta["missing_hypotheses"].items()], ""]
    (out / "A5_SCORES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", type=Path, required=True)
    ap.add_argument("--recordings", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hypotheses", type=Path, default=None, help="JSONL of hypotheses made elsewhere (default: <out>/hypotheses.jsonl)")
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    ap.add_argument("--no-run", action="store_true", help="never start a model; score what is in the hypotheses file")
    ap.add_argument("--aliases", type=Path, default=None, help="optional variant<TAB>canonical file (primary view only)")
    ap.add_argument("--language", default="bn", help="language given to Whisper")
    args = ap.parse_args(argv)

    clips = load_clips(args.transcripts)
    for c in clips:                                    # fail on bad markup before any model runs
        resolve_markup(c["reference"], "primary")
    aliases = load_aliases(args.aliases)
    hyp_path = args.hypotheses or args.out / "hypotheses.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    hyps = read_hypotheses(hyp_path)
    recordings = find_recordings(args.recordings)

    todo = {s: [(c["clip_id"], recordings[c["clip_id"]]) for c in clips if (c["clip_id"], s) not in hyps and c["clip_id"] in recordings]
            for s in args.systems}
    if not args.no_run and any(todo.values()):
        print("running the models on", {s: len(v) for s, v in todo.items() if v})
        new = run_systems({s: v for s, v in todo.items() if v}, args.language)
        append_hypotheses(args.out / "hypotheses.jsonl" if args.hypotheses is None else args.hypotheses, new)
        hyps.update(new)

    summary, per_clip = score(clips, hyps, args.systems, aliases)
    missing = {s: sum(1 for c in clips if (c["clip_id"], s) not in hyps) for s in args.systems}
    meta = {"normaliser_note": f"m2_common {mc.NORMALISER_VERSION} (frozen) + markup/FIL rules; {SPEC_STATUS}",
            "normaliser_version": mc.NORMALISER_VERSION, "fil_list": list(FIL), "aliases": len(aliases),
            "aliases_sha256": sha256_file(args.aliases) if args.aliases else None, "systems": args.systems,
            "n_clips": len(clips), "clips_by_type": dict(Counter(c["type"] for c in clips)),
            "speakers": len({c["speaker"] for c in clips}), "clips_with_unc": sum(1 for c in clips if resolve_markup(c["reference"], "primary")[1]["unc"]),
            "missing_hypotheses": {k: v for k, v in missing.items() if v}, "bootstrap": {"resamples": BOOTSTRAP, "seed": SEED, "unit": "speaker"},
            "xlsr": {"repo": XLSR_REPO, "revision": XLSR_REVISION}, "whisper": {"model": "base", "language": args.language},
            "transcripts_sha256": {c["clip_id"]: __import__("hashlib").sha256(c["reference"].encode("utf-8")).hexdigest() for c in clips}}
    write_outputs(args.out, summary, per_clip, meta)
    print((args.out / "A5_SCORES.md").read_text(encoding="utf-8"))
    print(f"wrote {args.out}")
    return 0 if not meta["missing_hypotheses"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
