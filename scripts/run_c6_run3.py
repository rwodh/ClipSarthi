"""Run 3 (controlled) driver: 5 English + 3 Bangla fresh-process runs of check_resources.py --mode real-video.
Each run: fresh process, warm start submitted and waited for BEFORE the video is submitted (timestamps in the json),
free RAM and the largest other processes logged before the run. Failures are saved too."""
import json, subprocess, sys, time
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "research/data/stage_c/c6_media"
OUT = ROOT / "docs/c6_resources"
PLAN = [("en", f"c6_en_10min.mp4", f"run3_en_multilingual_v1_rep{i}.json") for i in range(1, 6)] + \
       [("bn", f"c6_bn_10min.mp4", f"run3_bn_multilingual_v1_rep{i}.json") for i in range(1, 4)]
for lang, video, name in PLAN:
    before = {"free_ram_mb_before_process_start": round(psutil.virtual_memory().available / 1e6, 1),
              "wall_clock": time.strftime("%H:%M:%S"),
              "largest_other_processes_mb": sorted(
                  ((p.info["name"], round(p.info["memory_info"].rss / 1e6)) for p in psutil.process_iter(["name", "memory_info"])
                   if p.info["memory_info"] and p.info["memory_info"].rss > 150e6), key=lambda x: -x[1])[:8]}
    out = OUT / name
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_resources.py"), "--mode", "real-video", "--video", str(MEDIA / video),
                        "--language", "auto", "--category-model", "multilingual_v1", "--json", str(out)],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    ok = out.exists()
    d = json.loads(out.read_text(encoding="utf-8")) if ok else {"mode": "real-video", "video": video, "success": False}
    d["run"] = "3 (controlled)"
    d["driver"] = {**before, "returncode": r.returncode, "wall_seconds": round(time.time() - t, 1),
                   "stderr_tail": r.stderr[-1500:] if (r.returncode or not ok) else ""}
    out.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(name, "rc", r.returncode, "analysis", d.get("C2b"), flush=True)
