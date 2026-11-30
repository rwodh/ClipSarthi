"""B1 real-video check driver: fresh-process runs of check_resources.py --mode real-video, one at a time.

For each check video it runs (a) the file-level path (Auto, ASR_ROUTING "file") on the b1-b3 branch and on a detached
worktree of main (6c06ff0), to confirm the flag-off subtitles are byte-identical, and (b) the routed path (language
"mixed", ASR_ROUTING "segment"). Per run it records the free RAM and the largest other processes before the run, the wall
time, and the SHA-256 and cue count of the .srt the run wrote; the resource numbers come from check_resources.py.

    uv run --group research python scripts/run_b1_real_video.py --main-worktree PATH [--only label,label] [--extra VIDEO]

The check videos are only used here, never for tuning (owner decision 6). Results: docs/b1_routing/real_video/.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "research/data/stage_c/c6_media"
OUT = ROOT / "docs/b1_routing/real_video"
CATEGORY_MODEL = "multilingual_v1"            # as in C6 run 3, so the file-level numbers are comparable with docs/c6_resource_report.md


def plan(main_worktree: Path, extra: Path | None):
    runs = []
    for lang, name in (("en", "c6_en_10min.mp4"), ("bn", "c6_bn_10min.mp4")):
        video = MEDIA / name
        runs += [
            (f"main_auto_{lang}", main_worktree, video, ["--language", "auto"]),
            (f"branch_auto_{lang}", ROOT, video, ["--language", "auto"]),
            (f"branch_mixed_{lang}", ROOT, video, ["--language", "mixed", "--asr-routing", "segment"]),
        ]
    if extra:
        runs += [
            ("extra_branch_auto", ROOT, extra, ["--language", "auto"]),
            ("extra_branch_mixed", ROOT, extra, ["--language", "mixed", "--asr-routing", "segment"]),
        ]
    return runs


def srt_facts(root: Path, video: Path, started: float):
    path = root / "outputs" / "subtitles" / f"{video.stem}.srt"
    if not path.exists() or path.stat().st_mtime < started - 1:
        return {"srt_found": False}
    data = path.read_bytes()
    return {"srt_found": True, "srt_sha256": hashlib.sha256(data).hexdigest(), "srt_cues": len(re.findall(rb"-->", data)), "srt_bytes": len(data)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main-worktree", required=True, help="a detached git worktree of main (6c06ff0) for the flag-off comparison")
    ap.add_argument("--only", default=None, help="comma-separated run labels")
    ap.add_argument("--extra", default=None, help="an additional video, reported separately")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    runs = plan(Path(args.main_worktree), Path(args.extra) if args.extra else None)
    if args.only:
        runs = [r for r in runs if r[0] in args.only.split(",")]
    for label, root, video, extra_args in runs:
        before = {"free_ram_mb_before_process_start": round(psutil.virtual_memory().available / 1e6, 1), "wall_clock": time.strftime("%H:%M:%S"),
                  "largest_other_processes_mb": sorted(((p.info["name"], round(p.info["memory_info"].rss / 1e6)) for p in psutil.process_iter(["name", "memory_info"])
                                                        if p.info["memory_info"] and p.info["memory_info"].rss > 150e6), key=lambda x: -x[1])[:8]}
        out = OUT / f"{label}.json"
        t = time.time()
        r = subprocess.run([sys.executable, str(root / "scripts/check_resources.py"), "--mode", "real-video", "--video", str(video),
                            "--category-model", CATEGORY_MODEL, "--json", str(out), *extra_args],
                           cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = out.exists()
        d = json.loads(out.read_text(encoding="utf-8")) if ok else {"mode": "real-video", "video": video.name, "success": False}
        d["b1"] = {"label": label, "code": "main 6c06ff0" if "main_" in label else "product/b1-b3-routing", **before, "returncode": r.returncode,
                   "wall_seconds": round(time.time() - t, 1), **srt_facts(root, video, t),
                   "stderr_tail": r.stderr[-1500:] if (r.returncode or not ok) else ""}
        out.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(label, "rc", r.returncode, "success", d.get("success"), "lang", d.get("detected_language"), "peak commit", d.get("peak_commit_mb"),
              "total s", d.get("total_pipeline_seconds"), d["b1"].get("srt_sha256", "")[:12], flush=True)


if __name__ == "__main__":
    main()
