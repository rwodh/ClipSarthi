"""Export 20 audio-transcript pairs for a listening spot-check.

    python -m research.m2.spotcheck

Selection is deterministic (hash of the recording id), so the same 20 pairs come
out on every run: 10 from BanglaMUSE (2 per speaker plus 2 files that are
Ogg/Opus stored under an .mp3 name) and 10 from SIB-Fleurs (10 different
sentences). Audio goes to research/data/m2/spotcheck/ (never committed) with an
index.html to listen from; the list of pairs goes to research/outputs/m2/p1/.
"""
from __future__ import annotations

import csv
import html
import json
import urllib.request
import zipfile

from research.m2.freeze import (
    MUSE_ZIP, OUT, ROOT, SEED, SIB_CONFIG, SIB_REPO, UA, audio_kind, stable_hash, write_csv,
)

DEST = ROOT / "research" / "data" / "m2" / "spotcheck"
FIELDS = ["n", "recording_id", "dataset", "speaker_id", "label", "duration_s", "container",
          "audio_file", "reference"]


def select(manifest: list[dict]) -> list[dict]:
    key = lambda r: stable_hash(SEED, "spotcheck", r["recording_id"])
    muse = sorted((r for r in manifest if r["dataset"] == "banglamuse"), key=key)
    sib = sorted((r for r in manifest if r["dataset"] == "sib_fleurs_bn"), key=key)
    picked = []
    for spk in ("f1", "f2", "m1", "m2"):
        picked += [r for r in muse if r["speaker_id"] == spk][:2]
    mislabelled = [r for r in muse if r["container"] == "ogg" and r["source_path"].endswith(".mp3")
                   and r not in picked]
    picked += mislabelled[:2]
    seen = set()
    for r in sib:
        if r["group_id"] not in seen:
            seen.add(r["group_id"])
            picked.append(r)
        if len(seen) == 10:
            break
    return picked


def sib_audio_url(source_path: str) -> str:
    _, split, row, pos, _ = source_path.split("/")
    url = (f"https://datasets-server.huggingface.co/rows?dataset={SIB_REPO.replace('/', '%2F')}"
           f"&config={SIB_CONFIG}&split={split}&offset={row[3:]}&length=1")
    d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120))
    return d["rows"][0]["row"]["audio"][int(pos[5:])][0]["src"]


def main() -> int:
    with (OUT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = list(csv.DictReader(f))
    picked = select(manifest)
    DEST.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(MUSE_ZIP)
    rows = []
    for n, r in enumerate(picked, 1):
        if r["dataset"] == "banglamuse":
            data = z.read(r["source_path"])
            ext = {"ogg": "ogg", "mp3": "mp3"}[audio_kind(data[:4])]
        else:
            req = urllib.request.Request(sib_audio_url(r["source_path"]), headers=UA)
            data = urllib.request.urlopen(req, timeout=120).read()
            ext = "wav"
        name = f"{n:02d}_{r['recording_id']}.{ext}"
        (DEST / name).write_bytes(data)
        rows.append({**r, "n": n, "audio_file": name})
    write_csv(OUT / "spotcheck_pairs.csv", rows, FIELDS)

    cells = "\n".join(
        f"<tr><td>{r['n']}</td><td>{r['dataset']}<br><small>{html.escape(r['recording_id'])}</small></td>"
        f"<td>{html.escape(r['speaker_id'])}</td><td>{html.escape(r['label'])}</td>"
        f"<td>{float(r['duration_s']):.1f} s<br><small>{r['container']}</small></td>"
        f"<td><audio controls preload='none' src='{html.escape(r['audio_file'])}'></audio></td>"
        f"<td class='bn'>{html.escape(r['reference'])}</td><td class='ok'></td></tr>"
        for r in rows)
    (DEST / "index.html").write_text(f"""<!doctype html>
<html lang="bn"><head><meta charset="utf-8"><title>M2 P1 spot-check</title>
<style>
body{{font-family:system-ui,sans-serif;margin:24px;max-width:1100px}}
table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #bbb;padding:8px;vertical-align:top}}
th{{background:#eee;text-align:left}} .bn{{font-size:1.15em;line-height:1.6}} .ok{{width:70px}}
small{{color:#555}}
</style></head><body>
<h1>M2 P1 spot-check: 20 audio-transcript pairs</h1>
<p>Listen to each clip and compare it with the reference transcript. Note any pair where the
words spoken differ from the text, the audio is cut off, or the label is clearly wrong.</p>
<table><tr><th>#</th><th>Dataset</th><th>Speaker</th><th>Label</th><th>Length</th><th>Audio</th>
<th>Reference transcript</th><th>OK?</th></tr>
{cells}
</table></body></html>
""", encoding="utf-8")
    print(f"wrote {len(rows)} pairs to {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
