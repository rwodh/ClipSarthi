"""Pick the Stage C pilot items from a CSV of candidates (plan v3, sections 2 and 6, C0).

    uv run python -m research.stage_c.select_pilot candidates.csv --out research/data/stage_c/pilot

Candidate CSV (UTF-8, one row per video or excerpt). Required columns:
    item_id, title, language, duration_sec, tier, reference_source, channel_id_hash
and the reference transcript, either as a column `reference_text` or as `reference_path` (a UTF-8
text file, relative to the CSV). Optional: speaker_id_hash, script, source, format_hint, and any other
column (kept as is).

What it does
  1. Checks every row and drops, with a counted reason, the rows that cannot be pilot items:
       not Tier A (labelling is from a human reference transcript), a reference source that is not a
       human source (see ALLOWED_REFERENCE_SOURCES; anything with "asr" in it is refused), no
       reference text, duplicate item_id, longer than --max-duration seconds (D7, default 300), or
       listed in --exclude (a CSV with an item_id column, e.g. test items: pilot items never enter test).
  2. Stratifies by language (en, bn, mixed): --n items (default 50) split as equally as possible, the
     remainder going to en, then bn. A language with too few candidates gives its unused places to the
     others (reported). At most --channel-cap items (default 3) per channel overall.
  3. Inside a language, candidates are ranked by sha256(seed, language, item_id), so the same input and
     seed always give the same pilot. Fixed seed 20261127.

Writes to --out:  pilot_items.csv (the chosen rows + stratum and rank), pilot_selection.md (human
summary), pilot_selection_manifest.json (input sha256, seed, parameters, counts, shortfalls).
The folder is under research/data/ (git-ignored): it holds reference texts.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from research.stage_c import c3lib

SEED = 20261127
LANGUAGES = ("en", "bn", "mixed")
ALLOWED_REFERENCE_SOURCES = ("a5_hand", "public_human", "creator_verified", "team_scratch")
REQUIRED = ("item_id", "title", "language", "duration_sec", "tier", "reference_source", "channel_id_hash")
LANGUAGE_ALIASES = {"english": "en", "bangla": "bn", "bengali": "bn", "code-mixed": "mixed", "codemixed": "mixed",
                    "bn-en": "mixed", "banglish": "mixed"}


def normalise_language(value: str) -> str:
    v = (value or "").strip().lower()
    return LANGUAGE_ALIASES.get(v, v)


def reference_ok(source: str) -> bool:
    s = (source or "").strip().lower()
    return s in ALLOWED_REFERENCE_SOURCES and "asr" not in s


def read_candidates(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if "reference_text" not in df.columns and "reference_path" not in df.columns:
        raise ValueError(f"{path}: needs a reference_text or a reference_path column")
    df = df.apply(lambda col: col.str.strip() if col.name not in ("reference_text",) else col)
    df["language"] = df["language"].map(normalise_language)
    if "reference_text" not in df.columns:
        df["reference_text"] = ""
    if "reference_path" in df.columns:
        base = Path(path).parent
        for i, p in enumerate(df["reference_path"]):
            if p and not df.at[i, "reference_text"]:
                f = base / p
                df.at[i, "reference_text"] = f.read_text(encoding="utf-8") if f.is_file() else ""
    return df


def screen(df: pd.DataFrame, max_duration: float, exclude: set[str]) -> tuple[pd.DataFrame, Counter]:
    """(rows that can be pilot items, counts of dropped rows by reason)."""
    dropped: Counter = Counter()
    keep = []
    seen: set[str] = set()
    for row in df.to_dict("records"):
        item = row["item_id"]
        reason = None
        if not item:
            reason = "empty item_id"
        elif item in seen:
            reason = "duplicate item_id"
        elif row["language"] not in LANGUAGES:
            reason = f"language not one of {'/'.join(LANGUAGES)}"
        elif row["tier"].upper() != "A":
            reason = "not Tier A"
        elif not reference_ok(row["reference_source"]):
            reason = "reference source is not a human source"
        elif not row["reference_text"].strip():
            reason = "no reference text"
        elif item in exclude:
            reason = "in the exclude list"
        else:
            try:
                too_long = float(row["duration_sec"]) > max_duration
            except ValueError:
                reason = "duration_sec is not a number"
            else:
                if too_long:
                    reason = f"longer than {max_duration:g} s"
        seen.add(item)
        if reason:
            dropped[reason] += 1
        else:
            keep.append(row)
    return pd.DataFrame(keep, columns=df.columns), dropped


def quotas(n: int, available: dict[str, int]) -> tuple[dict[str, int], dict[str, int]]:
    """Per-language places: equal split (remainder to en, then bn), unused places moved to languages with spare candidates."""
    base, extra = divmod(n, len(LANGUAGES))
    want = {lang: base + (1 if i < extra else 0) for i, lang in enumerate(LANGUAGES)}
    got = {lang: min(want[lang], available.get(lang, 0)) for lang in LANGUAGES}
    short = {lang: want[lang] - got[lang] for lang in LANGUAGES if got[lang] < want[lang]}
    spare = n - sum(got.values())
    while spare > 0:
        room = {lang: available.get(lang, 0) - got[lang] for lang in LANGUAGES}
        order = sorted((lang for lang in LANGUAGES if room[lang] > 0), key=lambda lang: (-room[lang], LANGUAGES.index(lang)))
        if not order:
            break
        got[order[0]] += 1
        spare -= 1
    return got, short


def select(df: pd.DataFrame, n: int, channel_cap: int, seed: int) -> tuple[pd.DataFrame, dict]:
    ranked = df.copy()
    ranked["_h"] = [c3lib.unit_hash(seed, "pilot", lang, item) for lang, item in zip(ranked["language"], ranked["item_id"])]
    ranked = ranked.sort_values(["language", "_h"], kind="stable")
    available = ranked["language"].value_counts().to_dict()
    # candidates that survive the channel cap, per language (a channel can fill places in several languages)
    want, short = quotas(n, available)
    chosen, per_channel = [], Counter()
    for _ in range(2):                                  # second pass hands places a language could not fill to the others
        for lang in LANGUAGES:
            have = sum(1 for r in chosen if r["language"] == lang)
            for row in ranked[ranked["language"] == lang].to_dict("records"):
                if have >= want[lang]:
                    break
                if any(r["item_id"] == row["item_id"] for r in chosen) or per_channel[row["channel_id_hash"]] >= channel_cap:
                    continue
                chosen.append(row)
                per_channel[row["channel_id_hash"]] += 1
                have += 1
        left = n - len(chosen)
        if left <= 0:
            break
        got = Counter(r["language"] for r in chosen)
        spare = {lang: sum(1 for r in ranked[ranked["language"] == lang].to_dict("records")
                           if per_channel[r["channel_id_hash"]] < channel_cap and all(c["item_id"] != r["item_id"] for c in chosen))
                 for lang in LANGUAGES}
        for lang in sorted(LANGUAGES, key=lambda x: (-spare[x], LANGUAGES.index(x))):
            if left <= 0:
                break
            give = min(left, spare[lang])
            want[lang] = got[lang] + give
            left -= give
    out = pd.DataFrame(chosen)
    if out.empty:
        return out, {"want": want, "short": short}
    out["stratum"] = out["language"]
    out["rank"] = out.groupby("language")["_h"].rank(method="first").astype(int)
    out = out.drop(columns="_h").sort_values(["language", "rank"], kind="stable").reset_index(drop=True)
    return out, {"want": want, "short": short}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates", type=Path)
    ap.add_argument("--out", type=Path, default=c3lib.REPO / "research" / "data" / "stage_c" / "pilot")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--channel-cap", type=int, default=3)
    ap.add_argument("--max-duration", type=float, default=300.0, help="seconds (D7: excerpts of up to 5 minutes)")
    ap.add_argument("--exclude", type=Path, default=None, help="CSV with an item_id column (items that must not be piloted)")
    args = ap.parse_args(argv)

    cand = read_candidates(args.candidates)
    exclude = set(pd.read_csv(args.exclude, dtype=str)["item_id"]) if args.exclude else set()
    ok, dropped = screen(cand, args.max_duration, exclude)
    chosen, info = select(ok, args.n, args.channel_cap, args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    chosen.to_csv(args.out / "pilot_items.csv", index=False, encoding="utf-8", lineterminator="\n")
    counts = chosen["language"].value_counts().to_dict() if len(chosen) else {}
    manifest = {"candidates_file": str(args.candidates), "candidates_sha256": c3lib.sha256_file(args.candidates),
                "seed": args.seed, "n_requested": args.n, "n_selected": int(len(chosen)), "channel_cap": args.channel_cap,
                "max_duration_s": args.max_duration, "rows_read": int(len(cand)), "rows_eligible": int(len(ok)),
                "dropped": dict(dropped), "eligible_by_language": ok["language"].value_counts().to_dict() if len(ok) else {},
                "selected_by_language": counts, "places_wanted": info["want"], "short_by_language": info["short"],
                "channels_used": int(chosen["channel_id_hash"].nunique()) if len(chosen) else 0,
                "pilot_items_sha256": c3lib.sha256_file(args.out / "pilot_items.csv")}
    c3lib.write_json(args.out / "pilot_selection_manifest.json", manifest)
    lines = [f"# Pilot selection", "", f"{len(chosen)} of {args.n} requested items selected from {len(cand)} candidates "
             f"({len(ok)} eligible). Seed {args.seed}, at most {args.channel_cap} per channel.", "",
             "| Language | eligible | selected | places wanted |", "|---|---:|---:|---:|"]
    for lang in LANGUAGES:
        lines.append(f"| {lang} | {manifest['eligible_by_language'].get(lang, 0)} | {counts.get(lang, 0)} | {info['want'][lang]} |")
    if dropped:
        lines += ["", "Dropped rows:", ""] + [f"- {k}: {v}" for k, v in sorted(dropped.items())]
    if len(chosen) < args.n:
        lines += ["", f"**Short by {args.n - len(chosen)} items.** Add candidates in: "
                  + (", ".join(sorted(info["short"])) or "any language") + "."]
    (args.out / "pilot_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {args.out / 'pilot_items.csv'}")
    return 0 if len(chosen) == args.n else 2


if __name__ == "__main__":
    raise SystemExit(main())
