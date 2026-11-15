"""P1 data freeze for ClipSarthi M2: manifest, folds, leakage check, repair log.

    python -m research.m2.freeze            # uses cached raw files
    python -m research.m2.freeze --fetch    # also downloads what is missing

Reads (under research/data/m2/raw/, never committed):
  banglamuse/Multimodal_Dataset.zip   Mendeley 5yb4jjzrx3 v1 (CC BY 4.0)
  sib_fleurs_bn/rows.json             SIB-Fleurs ben_Beng metadata, no audio (CC BY-SA 4.0)
  fleurs_bn_in/{train,dev,test}.tsv   FLEURS split lists (CC BY 4.0)
  openslr53/utt_spk_text.tsv          optional, for the contamination check

Writes research/outputs/m2/p1/. Audio is only decoded here to read its length;
the 16 kHz copies used for ASR are produced on Kaggle (notebooks/01_data_freeze).

The functions above the "I/O" line are pure and unit-tested.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from research.m2 import m2_common as mc

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "research" / "data" / "m2" / "raw"
OUT = ROOT / "research" / "outputs" / "m2" / "p1"

SEED = "clipsarthi-m2-p1-v1"
N_FOLDS = 5
N_ASR_DEV_GROUPS = 60
NEAR_DUP_JACCARD = 0.7

MUSE_ZIP = RAW / "banglamuse" / "Multimodal_Dataset.zip"
MUSE_ZIP_SHA256 = "8d7ed63385ad1458f45078d10c1145e9a78221d92b98728a198123764477fee6"
MUSE_URL = ("https://data.mendeley.com/public-files/datasets/5yb4jjzrx3/files/"
            "3cd83937-89ec-4e67-8c65-d386cc09d25c/file_downloaded")
MUSE_SPEAKERS = {"f1": "FEMALE", "f2": "FEMALE", "m1": "MALE", "m2": "MALE"}

SIB_REPO = "WueNLP/sib-fleurs"
SIB_CONFIG = "ben_Beng"
SIB_SPLITS = {"train": 742, "validation": 71, "test": 176}
SIB_ROWS = RAW / "sib_fleurs_bn" / "rows.json"
SIB_LABELS = ["science/technology", "travel", "politics", "sports", "health",
              "entertainment", "geography"]

FLEURS_DIR = RAW / "fleurs_bn_in"
OPENSLR53_TSV = RAW / "openslr53" / "utt_spk_text.tsv"
COMMON_VOICE_BN_DIR = RAW / "common_voice_bn"
COMMON_VOICE_BN_FILES = ("sentence-collector.txt", "wiki.bn.txt")
COMMON_VOICE_BN_URL = "https://raw.githubusercontent.com/common-voice/common-voice/main/server/data/bn/"
UA = {"User-Agent": "Mozilla/5.0 (research-client)"}


# ===================================================================== pure
def stable_hash(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


_MUSE_NAME = re.compile(r"^(\d+)_(f1|f2|m1|m2)(?:\((\d+)\))?\.(mp3|ogg)$")


def parse_muse_name(filename: str):
    """'0003_m1(2).mp3' -> (3, 'm1', 2, 'mp3'). Identifiers are parsed as integers,
    so 590, 0590 and 00590 are the same sentence. None if the name does not match."""
    m = _MUSE_NAME.match(filename)
    if not m:
        return None
    return int(m.group(1)), m.group(2), int(m.group(3) or 0), m.group(4)


def repair_banglamuse(files: list[dict]) -> list[dict]:
    """Decide what happens to every audio file in the delivered archive.

    files: [{"name": path in zip, "sha256": hex}]. Returns one action per file:
      keep                 the recording used for its (sentence, speaker) slot
      drop_duplicate_copy  byte-identical to the kept file of the same slot
      exclude_ambiguous    the same audio bytes sit under two different slots
      exclude_slot_conflict different audio under one slot (no objective choice)
      exclude_unparsed     file name does not follow the naming scheme

    Rules are content-derived only; nothing is decided by listening.
    """
    actions = []
    slots = collections.defaultdict(list)
    for f in files:
        parsed = parse_muse_name(f["name"].rsplit("/", 1)[-1])
        if parsed is None:
            actions.append({**f, "action": "exclude_unparsed", "reason": "name does not match scheme"})
            continue
        no, spk, copy, ext = parsed
        slots[(no, spk)].append({**f, "sentence_no": no, "speaker": spk, "copy": copy, "ext": ext})

    sha_slots = collections.defaultdict(set)
    for slot, fs in slots.items():
        for f in fs:
            sha_slots[f["sha256"]].add(slot)

    for slot, fs in sorted(slots.items()):
        ambiguous = [s for f in fs for s in sha_slots[f["sha256"]] if s != slot]
        if ambiguous:
            other = ", ".join(f"{n:04d}_{s}" for n, s in sorted(set(ambiguous)))
            for f in fs:
                actions.append({**f, "action": "exclude_ambiguous",
                                "reason": f"same audio bytes also stored as {other}"})
            continue
        if len({f["sha256"] for f in fs}) > 1:
            for f in fs:
                actions.append({**f, "action": "exclude_slot_conflict",
                                "reason": "different audio under one sentence and speaker"})
            continue
        # canonical file: no copy suffix first, then the shortest name, then name order
        fs = sorted(fs, key=lambda f: (f["copy"], len(f["name"]), f["name"]))
        actions.append({**fs[0], "action": "keep", "reason": ""})
        for f in fs[1:]:
            actions.append({**f, "action": "drop_duplicate_copy",
                            "reason": f"byte-identical to {fs[0]['name'].rsplit('/', 1)[-1]}"})
    return sorted(actions, key=lambda a: a["name"])


def token_multiset_key(text: str) -> tuple:
    """Sentences with the same key contain the same words, in any order."""
    return tuple(sorted(mc.normalise(text, "strict").split()))


def merge_groups(sentences: list[tuple[str, str]]) -> dict[str, str]:
    """sentence_id -> group_id. Sentences with an identical token multiset share
    a group, named after the smallest sentence_id in it."""
    by_key = collections.defaultdict(list)
    for sid, text in sentences:
        by_key[token_multiset_key(text)].append(sid)
    out = {}
    for sids in by_key.values():
        gid = min(sids)
        for sid in sids:
            out[sid] = gid
    return out


def assign_folds(groups: list[tuple[str, str]], dataset: str, n_folds: int = N_FOLDS,
                 seed: str = SEED) -> dict[str, int]:
    """Label-stratified, group-level folds that depend only on (seed, dataset,
    group_id): no library RNG, same result on any machine and in any input order."""
    by_label = collections.defaultdict(list)
    for gid, label in groups:
        by_label[label].append(gid)
    out, offset = {}, 0
    for label in sorted(by_label):
        ordered = sorted(by_label[label], key=lambda g: stable_hash(seed, "fold", dataset, g))
        for rank, gid in enumerate(ordered):
            out[gid] = (offset + rank) % n_folds
        offset += len(ordered)
    return out


def pick_asr_dev(groups: list[tuple[str, str]], dataset: str, n_dev: int = N_ASR_DEV_GROUPS,
                 seed: str = SEED) -> set[str]:
    """Groups reserved for choosing ASR decoding settings (label-proportional)."""
    by_label = collections.defaultdict(list)
    for gid, label in groups:
        by_label[label].append(gid)
    total = len(groups)
    n_dev = min(n_dev, total)
    quota = {l: n_dev * len(g) / total for l, g in by_label.items()}
    take = {l: int(q) for l, q in quota.items()}
    for l in sorted(quota, key=lambda l: (-(quota[l] - take[l]), l))[: n_dev - sum(take.values())]:
        take[l] += 1
    out = set()
    for label, gids in by_label.items():
        ordered = sorted(gids, key=lambda g: stable_hash(seed, "asr_dev", dataset, g))
        out.update(ordered[: take[label]])
    return out


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def leakage_report(sentences: list[dict], recordings: list[dict], n_folds: int = N_FOLDS) -> dict:
    """sentences: sentence_id, group_id, label, text, fold. recordings: recording_id,
    group_id, fold, speaker_id. Returns checks (must all be zero/true) and facts."""
    group_folds = collections.defaultdict(set)
    group_labels = collections.defaultdict(set)
    for s in sentences:
        group_folds[s["group_id"]].add(s["fold"])
        group_labels[s["group_id"]].add(s["label"])
    rec_group_fold = {s["group_id"]: s["fold"] for s in sentences}

    def shared_across_folds(key):
        folds = collections.defaultdict(set)
        for s in sentences:
            folds[key(s["text"])].add(s["fold"])
        return sum(1 for f in folds.values() if len(f) > 1)

    toks = [(s, set(mc.normalise(s["text"], "strict").split())) for s in sentences]
    near = []
    for i in range(len(toks)):
        si, ti = toks[i]
        for j in range(i + 1, len(toks)):
            sj, tj = toks[j]
            if si["group_id"] == sj["group_id"]:
                continue
            jac = jaccard(ti, tj)
            if jac >= NEAR_DUP_JACCARD:
                near.append({"a": si["sentence_id"], "b": sj["sentence_id"], "jaccard": round(jac, 3),
                             "same_fold": si["fold"] == sj["fold"],
                             "same_label": si["label"] == sj["label"]})

    per_fold = []
    for k in range(n_folds):
        gs = {s["group_id"] for s in sentences if s["fold"] == k}
        rs = [r for r in recordings if r["fold"] == k]
        per_fold.append({
            "fold": k, "groups": len(gs),
            "sentences": sum(1 for s in sentences if s["fold"] == k),
            "recordings": len(rs),
            "labels": dict(sorted(collections.Counter(
                next(iter(group_labels[g])) for g in gs).items())),
            "speakers": sorted({str(r["speaker_id"]) for r in rs}),
        })

    return {
        "checks": {
            "groups_in_more_than_one_fold": sum(1 for f in group_folds.values() if len(f) > 1),
            "groups_with_conflicting_labels": sum(1 for l in group_labels.values() if len(l) > 1),
            "strict_text_shared_across_folds": shared_across_folds(lambda t: mc.normalise(t, "strict")),
            "primary_text_shared_across_folds": shared_across_folds(lambda t: mc.normalise(t, "primary")),
            "token_multiset_shared_across_folds": shared_across_folds(token_multiset_key),
            "recordings_whose_fold_differs_from_group": sum(
                1 for r in recordings if rec_group_fold.get(r["group_id"]) != r["fold"]),
            "recordings_without_group": sum(1 for r in recordings if r["group_id"] not in rec_group_fold),
        },
        "near_duplicates": {
            "threshold_token_jaccard": NEAR_DUP_JACCARD,
            "pairs": len(near),
            "pairs_in_different_folds": sum(1 for p in near if not p["same_fold"]),
            "pairs_with_opposite_labels": sum(1 for p in near if not p["same_label"]),
            "note": "reported, not merged (same policy as Raihan et al. 2026)",
            "list": sorted(near, key=lambda p: (-p["jaccard"], p["a"], p["b"])),
        },
        "per_fold": per_fold,
    }


def leakage_passed(report: dict) -> bool:
    return all(v == 0 for v in report["checks"].values())


def is_reported_test(row: dict) -> bool:
    """A recording may appear in a reported test result only if its group is not
    in asr_dev. asr_dev groups stay in classifier training folds, but ASR decoding
    settings are chosen on them, so no reported number may include them."""
    return int(row["asr_dev"]) == 0


def is_clean_subset(row: dict) -> bool:
    """SIB-Fleurs recordings whose sentence is in the FLEURS dev or test split,
    i.e. not in FLEURS train, which several ASR models were trained on."""
    return row["dataset"] == "sib_fleurs_bn" and row["fleurs_split"] in ("dev", "test")


def near_duplicate_groups(sentences: list[dict], pairs: list[dict]) -> dict[str, str]:
    """sentence_id -> group id when near-duplicate pairs are merged as well.

    Connected components over the primary groups plus the listed pairs, named
    after the smallest sentence_id in the component."""
    parent = {s["sentence_id"]: s["sentence_id"] for s in sentences}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_in_group = {}
    for s in sentences:
        union(s["sentence_id"], first_in_group.setdefault(s["group_id"], s["sentence_id"]))
    for p in pairs:
        union(p["a"], p["b"])
    return {sid: find(sid) for sid in parent}


# ====================================================================== I/O
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_xlsx_rows(data: bytes) -> list[list[str]]:
    """First worksheet of an .xlsx as rows of strings (standard library only)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(io.BytesIO(data))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
    sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    rows = []
    for row in ET.fromstring(z.read(sheet)).iter(f"{{{ns['m']}}}row"):
        cells = {}
        for c in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            idx = 0
            for ch in col:
                idx = idx * 26 + ord(ch) - 64
            v = c.find("m:v", ns)
            if c.get("t") == "s" and v is not None:
                val = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                val = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
            else:
                val = v.text if v is not None and v.text else ""
            cells[idx - 1] = val
        rows.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
    return rows


def audio_kind(head: bytes) -> str:
    if head[:4] == b"OggS":
        return "ogg"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return "mp3"
    return "unknown"


def _download(url: str, dest: Path) -> None:
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, tmp.open("wb") as f:
        for block in iter(lambda: r.read(1 << 20), b""):
            f.write(block)
    tmp.replace(dest)


def fetch_sib_rows(dest: Path = SIB_ROWS) -> None:
    """SIB-Fleurs metadata through the dataset viewer API (text and labels; the
    audio cells come back as links and are dropped)."""
    import time
    import urllib.request

    info = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/api/datasets/{SIB_REPO}", headers=UA), timeout=120))
    base = (f"https://datasets-server.huggingface.co/rows?dataset={SIB_REPO.replace('/', '%2F')}"
            f"&config={SIB_CONFIG}")
    rows = []
    for split, n in SIB_SPLITS.items():
        for off in range(0, n, 100):
            url = f"{base}&split={split}&offset={off}&length=100"
            for attempt in range(6):
                try:
                    d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120))
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(5)
            if d["num_rows_total"] != n:
                raise RuntimeError(f"{split}: expected {n} rows, server reports {d['num_rows_total']}")
            for item in d["rows"]:
                if item.get("truncated_cells"):
                    raise RuntimeError(f"truncated cells in {split} row {item['row_idx']}")
                row = {k: v for k, v in item["row"].items() if k != "audio"}
                row["_split"], row["_row_idx"] = split, item["row_idx"]
                rows.append(row)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"repo": SIB_REPO, "config": SIB_CONFIG, "revision": info["sha"],
                                "rows": rows}, ensure_ascii=False), encoding="utf-8")


def fetch_missing() -> None:
    if not MUSE_ZIP.exists():
        _download(MUSE_URL, MUSE_ZIP)
    if not SIB_ROWS.exists():
        fetch_sib_rows()
    for s in ("train", "dev", "test"):
        if not (FLEURS_DIR / f"{s}.tsv").exists():
            _download(f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/bn_in/{s}.tsv",
                      FLEURS_DIR / f"{s}.tsv")
    if not OPENSLR53_TSV.exists():
        _download("https://openslr.org/resources/53/utt_spk_text.tsv", OPENSLR53_TSV)
    for f in COMMON_VOICE_BN_FILES:
        if not (COMMON_VOICE_BN_DIR / f).exists():
            _download(COMMON_VOICE_BN_URL + f, COMMON_VOICE_BN_DIR / f)


def write_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------- BanglaMUSE
def build_banglamuse() -> dict:
    import soundfile as sf

    if sha256_file(MUSE_ZIP) != MUSE_ZIP_SHA256:
        raise RuntimeError("BanglaMUSE archive does not match the pinned SHA-256")
    z = zipfile.ZipFile(MUSE_ZIP)
    infos = [i for i in z.infolist() if not i.is_dir()]
    xlsx = [i for i in infos if i.filename.lower().endswith(".xlsx")]
    audio = [i for i in infos if i not in xlsx]

    # text and labels
    rows = read_xlsx_rows(z.read(xlsx[0]))
    header = [c.strip() for c in rows[0][:3]]
    if header != ["sentence_id", "text", "sentiment"]:
        raise RuntimeError(f"unexpected spreadsheet header {rows[0][:4]}")
    sentences, blank_rows, noted_rows = {}, 0, []
    for r in rows[1:]:
        r = r + [""] * (4 - len(r))
        sid, text, label = r[0].strip(), " ".join(r[1].split()), r[2].strip().lower()
        if not sid and not text:
            blank_rows += 1
            continue
        m = re.fullmatch(r"si_(\d+)", sid)
        if not m or label not in ("positive", "negative") or not text:
            raise RuntimeError(f"bad spreadsheet row {r[:4]}")
        no = int(m.group(1))
        if no in sentences:
            raise RuntimeError(f"duplicate sentence id {sid}")
        sentences[no] = {"sentence_no": no, "text": text, "label": label}
        if r[3].strip():
            noted_rows.append({"sentence_no": no, "note": r[3].strip()})

    # audio files
    files = []
    for i in audio:
        b = z.read(i)
        files.append({"name": i.filename, "sha256": hashlib.sha256(b).hexdigest(),
                      "bytes": i.file_size, "content": audio_kind(b[:4])})
    actions = repair_banglamuse(files)
    kept = [a for a in actions if a["action"] == "keep"]

    recordings = []
    for a in kept:
        no, spk = a["sentence_no"], a["speaker"]
        if no not in sentences:
            a["action"], a["reason"] = "exclude_no_text", "no spreadsheet row for this sentence"
            continue
        with sf.SoundFile(io.BytesIO(z.read(a["name"]))) as f:
            frames, sr, ch, fmt = f.frames, f.samplerate, f.channels, f.format
        recordings.append({
            "recording_id": f"muse_{no:04d}_{spk}", "dataset": "banglamuse",
            "sentence_id": f"muse_s{no:04d}", "speaker_id": spk, "gender": MUSE_SPEAKERS[spk],
            "label": sentences[no]["label"], "reference": sentences[no]["text"],
            "duration_s": round(frames / sr, 3), "sample_rate": sr, "channels": ch,
            "container": fmt.lower(), "source_path": a["name"], "source_sha256": a["sha256"],
            "orig_split": "", "fleurs_split": "",
        })

    slots = {(a["sentence_no"], a["speaker"]) for a in actions if "sentence_no" in a}
    usable = {(int(r["recording_id"][5:9]), r["speaker_id"]) for r in recordings}
    missing = sorted((no, spk) for no in sentences for spk in MUSE_SPEAKERS if (no, spk) not in slots)
    sent_list = [{"sentence_id": f"muse_s{no:04d}", "text": s["text"], "label": s["label"]}
                 for no, s in sorted(sentences.items())]
    return {"sentences": sent_list, "recordings": recordings, "actions": actions,
            "stats": {
                "archive_sha256": MUSE_ZIP_SHA256,
                "audio_files_in_archive": len(audio),
                "spreadsheet_sentences": len(sentences),
                "spreadsheet_blank_rows": blank_rows,
                "spreadsheet_rows_with_note": noted_rows,
                "labels": dict(collections.Counter(s["label"] for s in sentences.values())),
                "actions": dict(sorted(collections.Counter(a["action"] for a in actions).items())),
                "files_per_folder": dict(sorted(collections.Counter(
                    a["name"].split("/")[1] for a in actions).items())),
                "kept_per_speaker": dict(sorted(collections.Counter(
                    r["speaker_id"] for r in recordings).items())),
                "content_vs_extension": dict(sorted(collections.Counter(
                    f"{a['content']} stored as .{a['name'].rsplit('.', 1)[-1]}" for a in actions).items())),
                "kept_content": dict(sorted(collections.Counter(r["container"] for r in recordings).items())),
                "kept_sample_rates": dict(sorted(collections.Counter(
                    str(r["sample_rate"]) for r in recordings).items())),
                "nominal_slots": len(sentences) * len(MUSE_SPEAKERS),
                "usable_recordings": len(usable),
                "missing_slots": [f"{no:04d}_{spk}" for no, spk in missing],
                "nonstandard_names_kept": sorted(
                    a["name"].rsplit("/", 1)[-1] for a in kept
                    if not re.fullmatch(r"\d{4}_(f1|f2|m1|m2)\.mp3", a["name"].rsplit("/", 1)[-1])),
            }}


# -------------------------------------------------------------- SIB-Fleurs
def build_sib() -> dict:
    blob = json.loads(SIB_ROWS.read_text(encoding="utf-8"))
    rows = blob["rows"]
    fleurs_split = {}
    for s in ("train", "dev", "test"):
        for line in (FLEURS_DIR / f"{s}.tsv").read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) > 1:
                fleurs_split.setdefault(parts[1], set()).add(s)

    sentences, recordings = [], []
    for r in sorted(rows, key=lambda r: r["index_id"]):
        sid = f"sib_s{r['index_id']}"
        label = SIB_LABELS[r["category"]]
        if r["text"] != r["raw_transcription"]:
            raise RuntimeError(f"{sid}: text and raw_transcription differ")
        sentences.append({"sentence_id": sid, "text": r["text"], "label": label})
        n = len(r["filename"])
        if not (n == len(r["num_samples"]) == len(r["speaker_id"]) == len(r["gender"])):
            raise RuntimeError(f"{sid}: per-recording lists have different lengths")
        for pos in range(n):
            fn = r["filename"][pos]
            recordings.append({
                "recording_id": f"sib_{r['index_id']}_{fn.rsplit('.', 1)[0]}", "dataset": "sib_fleurs_bn",
                "sentence_id": sid, "speaker_id": f"fleurs_bn_{r['speaker_id'][pos]}",
                "gender": r["gender"][pos], "label": label, "reference": r["text"],
                "duration_s": round(r["num_samples"][pos] / 16000, 3), "sample_rate": 16000,
                "channels": 1, "container": "wav",
                "source_path": f"{SIB_CONFIG}/{r['_split']}/row{r['_row_idx']}/audio{pos}/{fn}",
                "source_sha256": "", "orig_split": r["_split"],
                "fleurs_split": "+".join(sorted(fleurs_split.get(fn, {"unknown"}))),
            })
    return {"sentences": sentences, "recordings": recordings,
            "stats": {
                "repo": blob["repo"], "config": blob["config"], "revision": blob["revision"],
                "sentences": len(sentences), "recordings": len(recordings),
                "orig_split_sentences": dict(collections.Counter(r["_split"] for r in rows)),
                "recordings_per_sentence": dict(sorted(collections.Counter(
                    str(len(r["filename"])) for r in rows).items())),
                "labels": dict(sorted(collections.Counter(s["label"] for s in sentences).items())),
                "recordings_by_fleurs_split": dict(sorted(collections.Counter(
                    r["fleurs_split"] for r in recordings).items())),
            }}


# ------------------------------------------------------------------- main
MANIFEST_FIELDS = ["recording_id", "dataset", "group_id", "sentence_id", "speaker_id", "gender",
                   "label", "fold", "asr_dev", "duration_s", "sample_rate", "channels", "container",
                   "orig_split", "fleurs_split", "source_path", "source_sha256", "reference"]
FOLD_FIELDS = ["dataset", "group_id", "label", "fold", "asr_dev", "n_sentences", "n_recordings",
               "sentence_ids"]
SENSITIVITY_FIELDS = ["dataset", "sentence_id", "label", "group_id", "fold", "neardup_group_id",
                      "neardup_fold"]
ACTION_FIELDS = ["name", "action", "reason", "sentence_no", "speaker", "copy", "content", "bytes", "sha256"]


def finish_dataset(name: str, built: dict) -> dict:
    sentences, recordings = built["sentences"], built["recordings"]
    group_of = merge_groups([(s["sentence_id"], s["text"]) for s in sentences])
    gid = {sid: g.replace("_s", "_g", 1) for sid, g in group_of.items()}
    for s in sentences:
        s["group_id"] = gid[s["sentence_id"]]
    labels = collections.defaultdict(set)
    for s in sentences:
        labels[s["group_id"]].add(s["label"])
    groups = sorted((g, sorted(l)[0]) for g, l in labels.items())
    folds = assign_folds(groups, name)
    dev = pick_asr_dev(groups, name)
    for s in sentences:
        s["fold"] = folds[s["group_id"]]
    for r in recordings:
        r["group_id"] = gid[r["sentence_id"]]
        r["fold"] = folds[r["group_id"]]
        r["asr_dev"] = int(r["group_id"] in dev)

    fold_rows = []
    for g, label in groups:
        sids = sorted(s["sentence_id"] for s in sentences if s["group_id"] == g)
        fold_rows.append({"dataset": name, "group_id": g, "label": label, "fold": folds[g],
                          "asr_dev": int(g in dev), "n_sentences": len(sids),
                          "n_recordings": sum(1 for r in recordings if r["group_id"] == g),
                          "sentence_ids": " ".join(sids)})
    report = leakage_report(sentences, recordings)
    report["summary"] = {
        "dataset": name, "sentences": len(sentences), "groups": len(groups),
        "merged_groups": [r["sentence_ids"] for r in fold_rows if r["n_sentences"] > 1],
        "groups_without_recordings": [r["group_id"] for r in fold_rows if r["n_recordings"] == 0],
        "recordings": len(recordings),
        "hours": round(sum(r["duration_s"] for r in recordings) / 3600, 2),
        "duration_s_min_median_max": [
            min(r["duration_s"] for r in recordings),
            sorted(r["duration_s"] for r in recordings)[len(recordings) // 2],
            max(r["duration_s"] for r in recordings)],
        "labels_by_group": dict(sorted(collections.Counter(l for _, l in groups).items())),
        "labels_by_recording": dict(sorted(collections.Counter(r["label"] for r in recordings).items())),
        "majority_class_share_of_recordings": round(
            max(collections.Counter(r["label"] for r in recordings).values()) / len(recordings), 4),
        "speakers": dict(sorted(collections.Counter(r["speaker_id"] for r in recordings).items())),
        "asr_dev_groups": len(dev),
        "asr_dev_recordings": sum(r["asr_dev"] for r in recordings),
        "asr_dev_labels": dict(sorted(collections.Counter(l for g, l in groups if g in dev).items())),
        "passed": leakage_passed(report),
    }

    # asr_dev: allowed in classifier training, never in a reported test result
    reported = [r for r in recordings if is_reported_test(r)]
    report["asr_dev"] = {
        "policy": ("asr_dev groups stay in the classifier training folds; ASR decoding settings are "
                   "chosen on them only; no reported test result may include them"),
        "groups": len(dev),
        "recordings": len(recordings) - len(reported),
        "recordings_per_fold": dict(sorted(collections.Counter(
            str(r["fold"]) for r in recordings if not is_reported_test(r)).items())),
        "reported_test_recordings": len(reported),
        "reported_test_groups": len({r["group_id"] for r in reported}),
        "reported_test_recordings_per_fold": dict(sorted(collections.Counter(
            str(r["fold"]) for r in reported).items())),
        "asr_dev_groups_in_reported_test": len({r["group_id"] for r in reported} & dev),
        "asr_dev_recordings_in_reported_test": sum(1 for r in reported if r["group_id"] in dev),
        "groups_split_between_asr_dev_and_reported_test": len(
            {r["group_id"] for r in reported} & {r["group_id"] for r in recordings if not is_reported_test(r)}),
    }
    report["checks"]["asr_dev_recordings_in_reported_test"] = report["asr_dev"]["asr_dev_recordings_in_reported_test"]
    report["checks"]["groups_split_between_asr_dev_and_reported_test"] = (
        report["asr_dev"]["groups_split_between_asr_dev_and_reported_test"])
    report["summary"]["passed"] = leakage_passed(report)

    # clean subset (SIB-Fleurs only): FLEURS dev + test sentences
    clean = [r for r in recordings if is_clean_subset(r)]
    if clean:
        clean_reported = [r for r in clean if is_reported_test(r)]
        report["clean_subset"] = {
            "definition": "recordings whose sentence is in the FLEURS dev or test split (not in FLEURS train)",
            "sentences": len({r["sentence_id"] for r in clean}),
            "recordings": len(clean),
            "reported_test_sentences": len({r["sentence_id"] for r in clean_reported}),
            "reported_test_recordings": len(clean_reported),
            "reported_test_recordings_per_fold": dict(sorted(collections.Counter(
                str(r["fold"]) for r in clean_reported).items())),
            "reported_test_labels_by_recording": dict(sorted(collections.Counter(
                r["label"] for r in clean_reported).items())),
            "majority_class_share_of_reported_test_recordings": round(
                max(collections.Counter(r["label"] for r in clean_reported).values()) / len(clean_reported), 4),
        }
    full_reported = collections.Counter(r["label"] for r in reported)
    report["asr_dev"]["majority_class_share_of_reported_test_recordings"] = round(
        max(full_reported.values()) / len(reported), 4)

    # sensitivity grouping: near-duplicate pairs merged into one group
    sens_rows = []
    pairs = report["near_duplicates"]["list"]
    if pairs:
        nd = near_duplicate_groups(sentences, pairs)
        nd_gid = {sid: g.replace("_s", "_n", 1) for sid, g in nd.items()}
        first_label = {}
        for s in sorted(sentences, key=lambda s: s["sentence_id"]):
            first_label.setdefault(nd_gid[s["sentence_id"]], s["label"])
        nd_folds = assign_folds(sorted(first_label.items()), name + ":neardup")
        nd_sentences = [{**s, "group_id": nd_gid[s["sentence_id"]], "fold": nd_folds[nd_gid[s["sentence_id"]]]}
                        for s in sentences]
        nd_report = leakage_report(nd_sentences, [])
        sizes = collections.Counter(nd_gid.values())
        report["near_duplicate_sensitivity"] = {
            "purpose": ("one sensitivity run: sentences sharing at least "
                        f"{NEAR_DUP_JACCARD:.0%} of their words are forced into the same fold"),
            "groups": len(first_label),
            "primary_groups": len(groups),
            "group_sizes": dict(sorted(collections.Counter(str(v) for v in sizes.values()).items())),
            "groups_with_both_labels": nd_report["checks"]["groups_with_conflicting_labels"],
            "near_duplicate_pairs_in_different_folds": nd_report["near_duplicates"]["pairs_in_different_folds"],
            "groups_in_more_than_one_fold": nd_report["checks"]["groups_in_more_than_one_fold"],
            "sentences_per_fold": {str(f["fold"]): f["sentences"] for f in nd_report["per_fold"]},
            "note": ("near_duplicate_pairs_in_different_folds counts pairs between different merged "
                     "groups; it is zero when the merge is complete"),
        }
        for s in sorted(sentences, key=lambda s: s["sentence_id"]):
            sens_rows.append({"dataset": name, "sentence_id": s["sentence_id"], "label": s["label"],
                              "group_id": s["group_id"], "fold": s["fold"],
                              "neardup_group_id": nd_gid[s["sentence_id"]],
                              "neardup_fold": nd_folds[nd_gid[s["sentence_id"]]]})
    return {"fold_rows": fold_rows, "report": report, "sensitivity_rows": sens_rows}


def contamination_overlap(datasets: dict) -> dict:
    """Text overlap between our evaluation sentences and known ASR training text."""
    out = {}
    slr = None
    if OPENSLR53_TSV.exists():
        slr = set()
        for line in OPENSLR53_TSV.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                slr.add(mc.normalise(parts[2], "strict"))
    # Common Voice Bangla prompt pool: every sentence that could have been read
    # for Common Voice, a superset of any model's Common Voice training text.
    cv = None
    if all((COMMON_VOICE_BN_DIR / f).exists() for f in COMMON_VOICE_BN_FILES):
        cv = set()
        for f in COMMON_VOICE_BN_FILES:
            with (COMMON_VOICE_BN_DIR / f).open(encoding="utf-8") as fh:
                for line in fh:
                    cv.add(mc.normalise(line, "strict"))
    for name, built in datasets.items():
        sents = built["sentences"]
        entry = {"sentences": len(sents)}
        if slr is not None:
            hits = [s["sentence_id"] for s in sents if mc.normalise(s["text"], "strict") in slr]
            entry["openslr53_exact_sentence_matches"] = len(hits)
            entry["openslr53_matching_sentence_ids"] = hits
            entry["openslr53_distinct_transcripts"] = len(slr)
        if cv is not None:
            hits = [s["sentence_id"] for s in sents if mc.normalise(s["text"], "strict") in cv]
            entry["common_voice_bn_exact_sentence_matches"] = len(hits)
            entry["common_voice_bn_matching_sentence_ids"] = hits
            entry["common_voice_bn_distinct_prompt_sentences"] = len(cv)
        if name == "sib_fleurs_bn":
            by_sent = collections.defaultdict(set)
            for r in built["recordings"]:
                by_sent[r["sentence_id"]].add(r["fleurs_split"])
            entry["sentences_by_fleurs_split"] = dict(sorted(collections.Counter(
                "+".join(sorted(v)) for v in by_sent.values()).items()))
            entry["recordings_by_fleurs_split"] = built["stats"]["recordings_by_fleurs_split"]
        out[name] = entry
    a = {mc.normalise(s["text"], "strict") for s in datasets["banglamuse"]["sentences"]}
    b = {mc.normalise(s["text"], "strict") for s in datasets["sib_fleurs_bn"]["sentences"]}
    out["sentences_shared_between_the_two_datasets"] = len(a & b)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="download raw inputs that are missing")
    args = ap.parse_args(argv)
    if args.fetch:
        fetch_missing()
    OUT.mkdir(parents=True, exist_ok=True)

    datasets = {"banglamuse": build_banglamuse(), "sib_fleurs_bn": build_sib()}
    manifest, fold_rows, sens_rows, leakage = [], [], [], {}
    for name, built in datasets.items():
        done = finish_dataset(name, built)
        manifest += built["recordings"]
        fold_rows += done["fold_rows"]
        sens_rows += done["sensitivity_rows"]
        leakage[name] = done["report"]

    ids = [r["recording_id"] for r in manifest]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate recording_id in manifest")

    write_csv(OUT / "manifest.csv", sorted(manifest, key=lambda r: r["recording_id"]), MANIFEST_FIELDS)
    write_csv(OUT / "folds.csv", fold_rows, FOLD_FIELDS)
    write_csv(OUT / "folds_neardup_sensitivity.csv", sens_rows, SENSITIVITY_FIELDS)
    write_csv(OUT / "banglamuse_file_actions.csv", datasets["banglamuse"]["actions"], ACTION_FIELDS)
    meta = {
        "seed": SEED, "n_folds": N_FOLDS, "n_asr_dev_groups": N_ASR_DEV_GROUPS,
        "normaliser_version": mc.NORMALISER_VERSION,
        "manifest_sha256": sha256_file(OUT / "manifest.csv"),
        "folds_sha256": sha256_file(OUT / "folds.csv"),
        "folds_neardup_sensitivity_sha256": sha256_file(OUT / "folds_neardup_sensitivity.csv"),
        "banglamuse": datasets["banglamuse"]["stats"],
        "sib_fleurs_bn": datasets["sib_fleurs_bn"]["stats"],
    }
    write_json(OUT / "leakage_check.json", leakage)
    write_json(OUT / "p1_summary.json", meta)
    write_json(OUT / "contamination_overlap.json", contamination_overlap(datasets))

    for name, rep in leakage.items():
        s = rep["summary"]
        print(f"{name}: {s['sentences']} sentences, {s['groups']} groups, {s['recordings']} recordings, "
              f"{s['hours']} h, leakage check {'PASSED' if s['passed'] else 'FAILED'}")
    return 0 if all(r["summary"]["passed"] for r in leakage.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
