"""
Per-segment language routing (milestone item 4, B1; experimental, off by default).

Decides, for each speech segment of an audio file, whether it is Bangla or English, and groups the
segments into runs of one language. Each run is then transcribed by that language's speech model
(transcription/transcriber.py). "Mixed" is not a model: a segment that cannot be decided takes the language
of its longer confident neighbour, and a run that is too short joins its neighbour.

The decision functions are pure (no torch, no Whisper, no Streamlit), so tests and the dev-clip script run
them on plain lists. Only detect_segment_probs() touches Whisper, and imports it lazily.
"""

import math

import config

BN, EN = "bn", "en"
EPS = 1e-6


def p_bn_from_probs(probs: dict) -> tuple[float, float]:
    """(Bangla share renormalised over Bangla + English, mass = P(bn) + P(en)). No mass: (0.5, 0.0)."""
    bn, en = float(probs.get(BN, 0.0)), float(probs.get(EN, 0.0))
    mass = bn + en
    return (bn / mass if mass > 0 else 0.5), mass


def label_segment(p_bn: float, mass: float, p_high=None, min_mass=None):
    """BN, EN, or None (uncertain). Too little Bangla + English probability mass is uncertain (another language, or no speech)."""
    p_high = config.ROUTING_P_HIGH if p_high is None else p_high
    min_mass = config.ROUTING_MIN_MASS if min_mass is None else min_mass
    if mass < min_mass:
        return None
    if p_bn >= p_high - EPS:
        return BN
    if p_bn <= 1.0 - p_high + EPS:
        return EN
    return None


def fill_uncertain(segments, labels) -> list:
    """Uncertain segments take the label of the longer of their nearest confident neighbours (the previous one on a tie).
    The neighbours are looked up in the original labels, so the result does not depend on the order of filling.
    Stays None only when no segment is confident."""
    confident = [i for i, label in enumerate(labels) if label is not None]
    out = list(labels)

    def length(j):
        return segments[j][1] - segments[j][0]

    for i, label in enumerate(labels):
        if label is not None:
            continue
        prev = max((j for j in confident if j < i), default=None)
        nxt = min((j for j in confident if j > i), default=None)
        if prev is None and nxt is None:
            continue
        if prev is None:
            pick = nxt
        elif nxt is None:
            pick = prev
        else:
            pick = prev if length(prev) >= length(nxt) else nxt
        out[i] = labels[pick]
    return out


def runs_from_labels(segments, labels) -> list[dict]:
    """Adjacent segments with the same label as runs: {"start", "end", "lang", "segments": [indices]}."""
    runs = []
    for i, ((start, end), label) in enumerate(zip(segments, labels)):
        if runs and runs[-1]["lang"] == label:
            runs[-1]["end"] = end
            runs[-1]["segments"].append(i)
        else:
            runs.append({"start": start, "end": end, "lang": label, "segments": [i]})
    return runs


def _join(a: dict, b: dict, lang) -> dict:
    return {"start": a["start"], "end": b["end"], "lang": lang, "segments": a["segments"] + b["segments"]}


def merge_short_runs(runs, min_run_s=None) -> list[dict]:
    """While a run shorter than min_run_s exists and there is more than one run, the shortest (the earliest on a tie)
    joins its neighbour across the smaller gap (the previous one on a tie) and takes that neighbour's language;
    runs of the same language that become adjacent are joined. The same rule as transcription.segmenter.fit_segments."""
    min_run_s = config.ROUTING_MIN_RUN_S if min_run_s is None else min_run_s
    runs = [dict(r, segments=list(r["segments"])) for r in runs]
    while len(runs) > 1:
        short = [(r["end"] - r["start"], i) for i, r in enumerate(runs) if r["end"] - r["start"] < min_run_s - EPS]
        if not short:
            break
        _, i = min(short)
        gap_prev = runs[i]["start"] - runs[i - 1]["end"] if i > 0 else math.inf
        gap_next = runs[i + 1]["start"] - runs[i]["end"] if i < len(runs) - 1 else math.inf
        j = i - 1 if gap_prev <= gap_next else i + 1
        lo, hi = min(i, j), max(i, j)
        runs[lo:hi + 1] = [_join(runs[lo], runs[hi], runs[j]["lang"])]
        k = 0
        while k < len(runs) - 1:                                  # join same-language neighbours
            if runs[k]["lang"] == runs[k + 1]["lang"]:
                runs[k:k + 2] = [_join(runs[k], runs[k + 1], runs[k]["lang"])]
            else:
                k += 1
    return runs


def plan_runs(segments, probs, p_high=None, min_run_s=None, min_mass=None) -> dict:
    """Segments (start, end) and one {"bn", "en"} probability dict per segment -> the routing plan:
    {"runs", "labels_raw", "labels", "p_bn", "fallback"}. ``fallback`` is a reason string, and ``runs`` is empty,
    when no segment could be decided (the caller then uses the file-level path)."""
    shares = [p_bn_from_probs(p) for p in probs]
    raw = [label_segment(p, mass, p_high, min_mass) for p, mass in shares]
    plan = {"labels_raw": raw, "p_bn": [round(p, 4) for p, _ in shares], "labels": raw, "runs": [], "fallback": None}
    if not segments:
        plan["fallback"] = "no speech segments"
    elif all(label is None for label in raw):
        plan["fallback"] = "every segment's language is uncertain"
    else:
        labels = fill_uncertain(segments, raw)
        runs = merge_short_runs(runs_from_labels(segments, labels), min_run_s)
        for run in runs:
            ps = [shares[i][0] for i in run["segments"]]
            run["p_bn_mean"] = round(sum(ps) / len(ps), 4)
        plan["labels"], plan["runs"] = labels, runs
    return plan


def language_shares(runs, segments) -> dict:
    """{language: share of the speech time} over the segments inside the runs (sums to 1; empty when there is no speech)."""
    totals = {}
    for run in runs:
        totals[run["lang"]] = totals.get(run["lang"], 0.0) + sum(segments[i][1] - segments[i][0] for i in run["segments"])
    whole = sum(totals.values())
    return {lang: t / whole for lang, t in totals.items()} if whole > 0 else {}


def result_language(shares: dict, min_share=None) -> str:
    """"mixed" when both languages have at least min_share of the speech, otherwise the dominant one ("unknown" if no speech)."""
    min_share = config.ROUTING_MIN_SHARE if min_share is None else min_share
    if not shares:
        return "unknown"
    if shares.get(BN, 0.0) >= min_share - EPS and shares.get(EN, 0.0) >= min_share - EPS:
        return config.LANGUAGE_MIXED
    return max(shares, key=shares.get)


def detect_segment_probs(model, audio, segments, batch=None) -> list[dict]:
    """Whisper's language probabilities for each segment: [{"bn": p, "en": p}], in segment order.
    The encoder runs on up to ``batch`` segments at a time; each segment is padded to Whisper's 30 s window
    the same way detect_language() in transcriber.py does it for the start of a file."""
    import numpy as np
    import torch
    import whisper

    batch = config.ROUTING_DETECT_BATCH if batch is None else batch
    sample_rate = whisper.audio.SAMPLE_RATE
    dtype = torch.float32 if model.device == torch.device("cpu") else torch.float16
    out = []
    for k in range(0, len(segments), batch):
        mels = []
        for start, end in segments[k:k + batch]:
            chunk = np.asarray(audio[int(round(start * sample_rate)):int(round(end * sample_rate))], dtype="float32")
            mel = whisper.log_mel_spectrogram(chunk, model.dims.n_mels, padding=whisper.audio.N_SAMPLES)
            mels.append(whisper.audio.pad_or_trim(mel, whisper.audio.N_FRAMES))
        with torch.inference_mode():
            _, probs = model.detect_language(torch.stack(mels).to(model.device).to(dtype))
        out += [{BN: float(p.get(BN, 0.0)), EN: float(p.get(EN, 0.0))} for p in probs]
    return out
