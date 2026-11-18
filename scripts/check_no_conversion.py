"""
Online check for the background safetensors download (A7 section 4).

transformers 4.57 starts a thread (``Thread-auto_conversion``) when it loads a ``pytorch_model.bin`` online and the revision has no
``model.safetensors``; the thread downloads a converted copy (about 1.26 GB) that is never used. This script loads the pinned XLS-R
model with network access, records every call to ``auto_conversion`` (the function the thread would run), and lists what the load added
to the Hugging Face cache for that model.

    uv run python scripts/check_no_conversion.py            # the app's loader, with the fix: expect 0 calls and nothing new in the cache
    uv run python scripts/check_no_conversion.py --control  # without the fix: expect 1 call (recorded and NOT executed: nothing is downloaded)

Run it WITHOUT HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE: offline, transformers never starts the thread, so the check would prove nothing.
Exit code 0 when the result is as expected for the mode.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def cache_listing(repo: str) -> dict:
    from huggingface_hub.constants import HF_HUB_CACHE

    base = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    out = {}
    if base.exists():
        for p in base.rglob("*"):
            if p.is_file() or p.is_symlink():
                try:
                    out[str(p.relative_to(base)).replace("\\", "/")] = p.stat().st_size
                except OSError:
                    out[str(p.relative_to(base)).replace("\\", "/")] = -1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--control", action="store_true", help="load without the fix, to show that the conversion would start")
    args = ap.parse_args(argv)
    if os.environ.get("HF_HUB_OFFLINE") or os.environ.get("TRANSFORMERS_OFFLINE"):
        print("STOP: unset HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE; offline, the conversion never starts and the check proves nothing")
        return 2

    import transformers.modeling_utils as mu

    import config

    calls, threads_seen = [], set()
    original_start = threading.Thread.start

    def recording_start(self, *a, **k):
        threads_seen.add(self.name)
        return original_start(self, *a, **k)

    def recording_conversion(*a, **k):
        calls.append(a[0] if a else None)
        return None, k.get("revision"), False            # recorded, NOT executed: nothing is downloaded or converted

    threading.Thread.start = recording_start
    mu.auto_conversion = recording_conversion
    os.environ.pop("DISABLE_SAFETENSORS_CONVERSION", None)
    before = cache_listing(config.BANGLA_ASR_REPO)
    t0 = time.time()
    if args.control:
        from transformers import Wav2Vec2ForCTC
        Wav2Vec2ForCTC.from_pretrained(config.BANGLA_ASR_REPO, revision=config.BANGLA_ASR_REVISION)
    else:
        import transcription.bangla_asr as ba
        ba._load_bangla_asr()
    time.sleep(3)                                          # the conversion would run in a thread: give it time to start
    after = cache_listing(config.BANGLA_ASR_REPO)

    new = sorted(set(after) - set(before))
    report = {"mode": "control (no fix)" if args.control else "the app's loader (with the fix)",
              "env_DISABLE_SAFETENSORS_CONVERSION": os.environ.get("DISABLE_SAFETENSORS_CONVERSION"),
              "auto_conversion_calls": len(calls), "auto_conversion_thread_started": any("auto_conversion" in n for n in threads_seen),
              "threads_started": sorted(threads_seen), "new_cache_entries": new, "changed_cache_entries": sorted(k for k in before if k in after and before[k] != after[k]),
              "seconds": round(time.time() - t0, 1)}
    print(json.dumps(report, indent=1))
    expected = len(calls) == 1 if args.control else (len(calls) == 0 and not report["auto_conversion_thread_started"] and not new)
    print("RESULT:", "as expected" if expected else "NOT as expected")
    return 0 if expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
