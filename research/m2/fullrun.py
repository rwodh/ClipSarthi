"""P2 full-run support for ClipSarthi M2 (Kaggle GPU): scopes, run plan, environment record.

Self-contained like pilot.py: the Kaggle notebook attaches this file next to ``pilot.py``,
``m2_common.py`` and ``m2_numparse.py``. No model or GPU code lives here, so everything in this
file is unit-tested without models. Local-only tools (quota gate, estimates, scoring, the
decoding-confirmation rule) are in ``fullrun_local.py``.

Two scopes, never mixed in one result file:

- ``confirm``: the 319 ``asr_dev`` recordings that are not in the 50-clip pilot. Used only to
  confirm the greedy-or-beam5 choice (owner's decision of 17 November 2026). Not a reported result.
- ``test``: the reported test set, that is every recording outside ``asr_dev`` except the 8
  SIB-Fleurs recordings longer than 30 s (3,752 BanglaMUSE + 2,004 SIB-Fleurs).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

try:                                    # package import (local)
    from research.m2 import pilot
except ImportError:                     # flat import (Kaggle input folder)
    import pilot

SCHEMA = 1
BM, SIB = "banglamuse", "sib_fleurs_bn"

# Pinned: the list of the 8 recordings over 30 s, and the size of every scope.
EXCLUDED_SHA256 = "fa06693265cf43b6618014b9f23a24ba33275dfd42f6ebf97ec1bd6df8f66f31"
EXPECTED_COUNTS = {
    ("confirm", None): 319, ("confirm", BM): 219, ("confirm", SIB): 100,
    ("test", None): 5756, ("test", BM): 3752, ("test", SIB): 2004,
}

# The decoding PROPOSAL of PILOT_REVIEW.md, approved on 17 November 2026 subject to the confirmation run.
# The configs a test kernel really runs come from decoding_decision.json (``plan_for``), which can
# only differ from this by the owner's rule: beam5 is kept only if its confidence interval is below zero.
DECODING = {
    "openai/whisper-base": "greedy",
    "openai/whisper-large-v3-turbo": "beam5",
    "arijitx/wav2vec2-xls-r-300m-bengali": "ctc_greedy",
    "bangla-speech-processing/BanglaASR": "beam5",
    "openai/whisper-large-v3": "beam5",
}
WHISPER_IDS = [m["id"] for m in pilot.MODELS if m["family"] == "whisper"]
_BASE, _TURBO, _XLSR, _BANGLAASR, _LV3 = (m["id"] for m in pilot.MODELS)


def _single(model_id):
    return {model_id: [DECODING[model_id]]}


# tag -> what one kernel does. Week 1 and week 2 are the owner's quota schedule of 17 November 2026.
RUNS = {
    "c1_confirm": {"scope": "confirm", "dataset": None, "week": 1,
                   "plan": {m: ["greedy", "beam5"] for m in (_BASE, _TURBO, _BANGLAASR, _LV3)}},
    "t1_base": {"scope": "test", "dataset": None, "week": 1, "plan": _single(_BASE)},
    "t2_turbo": {"scope": "test", "dataset": None, "week": 1, "plan": _single(_TURBO)},
    "t3_xlsr": {"scope": "test", "dataset": None, "week": 1, "plan": _single(_XLSR)},
    "t4_banglaasr": {"scope": "test", "dataset": None, "week": 1, "plan": _single(_BANGLAASR)},
    "t5_lv3_banglamuse": {"scope": "test", "dataset": BM, "week": 2, "plan": _single(_LV3)},
    "t5_lv3_sib": {"scope": "test", "dataset": SIB, "week": 2, "plan": _single(_LV3)},
}


def kernel_slug(tag: str) -> str:
    return "clipsarthi-m2-03-" + tag.replace("_", "-")


def results_name(tag: str) -> str:
    return f"results_{tag}.jsonl"


def meta_name(tag: str) -> str:
    return f"meta_{tag}.jsonl"


# ===================================================================== scopes
def read_ids(path) -> list[str]:
    with open(path, encoding="utf-8", newline="") as f:
        return [r["recording_id"] for r in csv.DictReader(f)]


def scope_clips(manifest: list[dict], scope: str, dataset: str | None = None,
                pilot_ids=(), excluded_ids=()) -> list[dict]:
    """Manifest rows of one scope, sorted by recording_id (the order the run decodes them in).

    confirm: asr_dev rows that are not pilot clips. test: rows outside asr_dev that are not excluded.
    The two scopes cannot overlap: ``confirm`` is inside asr_dev, ``test`` is outside it."""
    pilot_ids, excluded_ids = set(pilot_ids), set(excluded_ids)
    if scope == "confirm":
        rows = [r for r in manifest if int(r["asr_dev"]) == 1 and r["recording_id"] not in pilot_ids]
    elif scope == "test":
        rows = [r for r in manifest if int(r["asr_dev"]) == 0 and r["recording_id"] not in excluded_ids]
    else:
        raise ValueError(f"unknown scope {scope!r}")
    if dataset is not None:
        rows = [r for r in rows if r["dataset"] == dataset]
    return sorted(rows, key=lambda r: r["recording_id"])


def check_scope(clips: list[dict], scope: str, dataset: str | None, pilot_ids, excluded_ids) -> dict:
    """The facts a scope must satisfy before anything is decoded; raises on the first violation."""
    pilot_ids, excluded_ids = set(pilot_ids), set(excluded_ids)
    ids = [c["recording_id"] for c in clips]
    n_expected = EXPECTED_COUNTS[(scope, dataset)]
    if len(ids) != n_expected or len(set(ids)) != len(ids):
        raise RuntimeError(f"scope {scope}/{dataset}: {len(ids)} clips ({len(set(ids))} distinct), expected {n_expected}")
    if excluded_ids & set(ids):
        raise RuntimeError(f"scope {scope}/{dataset} contains an excluded recording: {sorted(excluded_ids & set(ids))}")
    longest = max(float(c["duration_s"]) for c in clips)
    if longest > 30.0:
        raise RuntimeError(f"scope {scope}/{dataset}: a clip of {longest} s is longer than Whisper's 30 s window")
    if scope == "test" and any(int(c["asr_dev"]) for c in clips):
        raise RuntimeError("a test-scope clip is in asr_dev")
    if scope == "confirm" and (not all(int(c["asr_dev"]) == 1 for c in clips) or pilot_ids & set(ids)):
        raise RuntimeError("a confirm-scope clip is outside asr_dev or is a pilot clip")
    return {"scope": scope, "dataset": dataset, "clips": len(ids), "longest_s": longest,
            "audio_seconds": round(sum(float(c["duration_s"]) for c in clips), 1)}


def expected_keys(clips: list[dict], plan: dict) -> set:
    return {(m, cfg, c["recording_id"]) for m, cfgs in plan.items() for cfg in cfgs for c in clips}


# ================================================================ decision check
def plan_for(tag: str, decoding: dict | None = None) -> dict:
    """The (model -> configs) plan of a run. A test-scope run takes its config from the confirmed
    decision (``decoding``: model -> config); without one, the proposal in RUNS is returned."""
    run = RUNS[tag]
    plan = {m: list(cfgs) for m, cfgs in run["plan"].items()}
    if run["scope"] != "test" or decoding is None:
        return plan
    specs = {m["id"]: m for m in pilot.MODELS}
    out = {}
    for m in plan:
        cfg = decoding.get(m)
        if cfg not in specs[m]["configs"]:
            raise RuntimeError(f"{m}: decision config {cfg!r} is not one of {sorted(specs[m]['configs'])}")
        out[m] = [cfg]
    return out


def check_decoding_decision(decision_path, tag: str) -> dict:
    """A test-scope kernel runs only with decoding settings that the confirmation rule produced.

    ``decoding_decision.json`` is written after the confirmation run is analysed. It must say
    ``confirmed: true`` and give a valid config for every model of the run; the CTC model has
    only one. A confirm-scope kernel needs none."""
    run = RUNS[tag]
    if run["scope"] != "test":
        return {"needed": False}
    p = Path(decision_path)
    if not p.exists():
        raise RuntimeError(f"{p} is missing: the decoding choice has not been confirmed")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("confirmed") is not True:
        raise RuntimeError("decoding_decision.json does not say confirmed: true")
    plan = plan_for(tag, d.get("decoding", {}))           # raises on an unknown config
    for m, cfgs in plan.items():
        if m == _XLSR and cfgs != ["ctc_greedy"]:
            raise RuntimeError(f"{m}: the CTC model has no choice, got {cfgs}")
    return {"needed": True, "confirmed_at": d.get("confirmed_at"), "decoding": d["decoding"]}


# =================================================================== time budget
class TimeBudget:
    """Same interface as pilot.InterruptBudget, but stops on elapsed seconds, so a run that
    is slower than planned ends cleanly (output kept, resumable) instead of hitting the kernel cap."""

    def __init__(self, seconds=None, clock=time.time):
        self.limit, self.clock, self.start, self.used = seconds, clock, clock(), 0

    def check(self) -> None:
        if self.limit is not None and self.clock() - self.start >= self.limit:
            raise pilot.DeliberateInterrupt(f"time budget of {self.limit} s used after {self.used} new records")

    def record(self) -> None:
        self.used += 1


# ================================================================== environment
KEY_PACKAGES = ["torch", "torchaudio", "transformers", "tokenizers", "huggingface_hub", "safetensors",
                "accelerate", "numpy", "scipy", "soundfile", "jiwer", "regex", "scikit-learn", "librosa",
                "sentencepiece", "protobuf"]
_SECRET_WORDS = ("TOKEN", "SECRET", "KEY", "PASSWORD", "AUTH", "CREDENTIAL", "COOKIE", "USER", "EMAIL", "PROXY")
_IMAGE_EXACT = ("GIT_COMMIT", "BUILD_DATE", "PYTHON_VERSION", "CUDA_VERSION", "NV_CUDA_LIB_VERSION",
                "NVIDIA_VISIBLE_DEVICES", "LANG", "TZ")
_IMAGE_PREFIX = ("KAGGLE_", "NV_", "CUDA")
# What a change between two kernels means a different software stack. Run-specific values
# (container name, kernel id) are recorded but not compared. ``KAGGLE_DOCKER_IMAGE`` is the image digest.
COMPARE_KEYS = ["python", "os", "torch_cuda", "cudnn", "gpu", "driver", "pip_freeze_sha256",
                "image.KAGGLE_DOCKER_IMAGE", "image.GIT_COMMIT", "image.BUILD_DATE"] + [f"packages.{p}" for p in KEY_PACKAGES]


def image_markers(environ: dict) -> dict:
    """Environment variables that identify the Kaggle image, secrets and user names left out."""
    out = {}
    for k in sorted(environ):
        if any(w in k.upper() for w in _SECRET_WORDS):
            continue
        if k in _IMAGE_EXACT or k.startswith(_IMAGE_PREFIX):
            out[k] = str(environ[k])[:200]
    return out


def package_versions(names=KEY_PACKAGES) -> dict:
    from importlib import metadata

    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def read_os_release(path="/etc/os-release") -> str | None:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None
    m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', text, re.M)
    return m.group(1) if m else None


def _run(cmd: list[str], timeout: int = 60) -> str | None:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout if p.returncode == 0 else None


def pip_freeze_text() -> str | None:
    return _run([sys.executable, "-m", "pip", "freeze", "--disable-pip-version-check"], timeout=120)


def collect_environment(device: str, pip_freeze: str | None = None, environ=None) -> dict:
    """Software and hardware stack of this kernel. ``torch`` is imported here, not at module level."""
    import torch

    environ = os.environ if environ is None else environ
    gpu = driver = None
    if device == "cuda":
        gpu = torch.cuda.get_device_name(0)
        out = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        driver = out.strip().splitlines()[0] if out else None
    return {
        "schema": SCHEMA,
        "python": platform.python_version(), "python_implementation": platform.python_implementation(),
        "os": read_os_release() or platform.platform(),
        "packages": package_versions(),
        "torch_cuda": torch.version.cuda, "cudnn": str(torch.backends.cudnn.version()) if device == "cuda" else None,
        "device": device, "gpu": gpu, "driver": driver, "visible_gpus": torch.cuda.device_count(),
        "image": image_markers(environ),
        "pip_freeze_sha256": hashlib.sha256(pip_freeze.encode("utf-8")).hexdigest() if pip_freeze else None,
        "pip_freeze_lines": len(pip_freeze.splitlines()) if pip_freeze else None,
    }


def _get(env: dict, dotted: str):
    if dotted.startswith("packages."):
        return (env.get("packages") or {}).get(dotted[len("packages."):])
    if dotted.startswith("image."):
        return (env.get("image") or {}).get(dotted[len("image."):])
    return env.get(dotted)


def compare_environments(ref: dict, cur: dict, keys=COMPARE_KEYS, known_only: bool = False) -> list[dict]:
    """Every key whose value differs between two environment records (None counts as a value).
    ``known_only`` skips keys the reference never recorded (the pilot recorded fewer)."""
    out = []
    for k in keys:
        was, now = _get(ref, k), _get(cur, k)
        if known_only and was is None:
            continue
        if was != now:
            out.append({"key": k, "was": was, "now": now})
    return out


def from_pilot_environment(old: dict) -> dict:
    """The pilot's environment.json (written before this schema) in the current schema; only what it recorded."""
    return {"python": old.get("python"), "torch_cuda": old.get("cuda"), "gpu": old.get("gpu"),
            "packages": {"torch": old.get("torch"), "transformers": old.get("transformers")}}


def environment_flags(env: dict, others: dict) -> dict:
    """``others``: label -> earlier environment record (the pilot, earlier kernels). Returns
    label -> list of changes; empty lists are kept so the output says what was compared."""
    return {label: compare_environments(other, env, known_only=True) for label, other in sorted(others.items())}
