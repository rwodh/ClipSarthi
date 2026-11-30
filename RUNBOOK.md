# ClipSarthi runbook

Every command below is for **cmd** (Windows Command Prompt), run from the repo root
`C:\WORKS\PROJECTS\ClipSarthi` unless a step says otherwise. Each step says what it does and what you
should see. Lines starting with `REM` are comments. Cmd continues a long command on the next line with `^`.

Two branches matter:

| Branch | What it holds | Where its commands are |
|---|---|---|
| `product/c6-category-v1` (this file) | the app, the `CATEGORY_MODEL` flag, `models/content_v1/` | sections 1-4, 8, 9 |
| `research/stage-c` | Stage C research code under `research/stage_c/` (splits, Kaggle, C3 runs, C2 re-run, freeze, pilot tools) | sections 5-7 |
| `research/m2` | the M2 research code, the frozen normaliser and the A5 scoring command | section 7b |

Neither branch is merged into `main`. The research branch has its own, longer instructions in
`research/stage_c/README.md`; this file is the short path through them.

---

## 0. One-time setup

```bat
REM what you need: Python via uv, FFmpeg on PATH, git
uv --version
ffmpeg -version
uv sync
```

`uv sync` installs the app, test and research packages into `.venv` (the default groups include
`research`). Expected: it ends without an error; `uv --version` prints a version and `ffmpeg -version`
prints a banner. If `ffmpeg` is not found, FFmpeg is not on your PATH (see README, "FFmpeg errors").

Which branch am I on, and is the tree clean?

```bat
git branch --show-current
git status --short
```

Expected on the product branch: `product/c6-category-v1`. The untracked `Claude outputs/` folder and
`docs/handoffs/HANDOFF_*.md` files are normal. `git stash list` shows one old stash
(`rewind-restored-baseline-2026-11-04`); leave it.

---

## 1. Run the app

```bat
git switch product/c6-category-v1
uv run streamlit run app.py
```

Starts the web app. Expected: `Local URL: http://localhost:8501` in the window, and the page opens in
your browser. Stop it with `Ctrl+C`.

First run with the new topic model downloads the encoder (about 470 MB, one time, needs internet):
`intfloat/multilingual-e5-small`. After that it works offline. To forbid downloads:

```bat
set HF_HUB_OFFLINE=1
uv run streamlit run app.py
```

---

## 2. Switch the category model (the flag)

The flag is the line `CATEGORY_MODEL = "legacy_nb"` in `config.py`.

| Value | Meaning |
|---|---|
| `"legacy_nb"` (default) | the original English-only 5-class classifier; nothing else changes |
| `"multilingual_v1"` | the new topic model for English and Bangla, shown as Experimental; the Bangla 7-topic section is hidden; the summary always uses the default style |

To switch: open `config.py`, change the value, save, restart the app.

```bat
findstr /n "CATEGORY_MODEL" config.py
```

Expected: a line like `CATEGORY_MODEL  = "legacy_nb"`. **Rollback is the same edit back to `"legacy_nb"`;
no other change is needed.** With `multilingual_v1` the app log shows
`Topic encoder warm start finished in N s` shortly after start.

---

## 2b. Mixed Bangla + English routing (the second flag; experimental)

The flag is the line `ASR_ROUTING = "file"` in `config.py` (branch `product/b1-b3-routing`).

| Value | Meaning |
|---|---|
| `"file"` (default) | nothing changes; the language radio has Auto, Bangla and English |
| `"segment"` | the radio gains **Mixed Bangla + English (experimental)**. Auto is still never routed |

With Mixed chosen, the audio is cut at pauses, Whisper gives each stretch a language, short runs are joined to their
neighbours, English runs go to Whisper and Bangla runs to the XLS-R Bengali model, one model in memory at a time. If routing
cannot decide, the whole file is transcribed with Auto and the result view says so. The knobs are `ROUTING_P_HIGH` (0.70),
`ROUTING_MIN_RUN_S` (3.0), `ROUTING_MIN_SHARE` (0.10), `ROUTING_MIN_MASS` (0.20) and `ROUTING_DETECT_BATCH` (8), all in `config.py`.
**Rollback is `ASR_ROUTING = "file"`; no other change is needed.**

Words that switch language inside a sentence are not handled: they stay with whichever model got that stretch.

Thresholds were set on synthetic clips (FLEURS Bengali + English joined at pauses). To rebuild and re-run them:

```bat
uv run --group research python scripts\routing_dev_clips.py all
```

The first run downloads the FLEURS English test shard (about 400 MB, CC-BY-4.0). Takes about 10 minutes. The audio goes to
`research\data\b1_dev_clips\` (not in git); the results go to `docs\b1_routing\` (`dev_clips_report.md`, `dev_clip_results.json`).

Real-video check of the routed path (one process per run; it needs a detached worktree of `main` for the flag-off comparison):

```bat
git worktree add --detach ..\clipsarthi_main 6c06ff0
uv run --group research python scripts\run_b1_real_video.py --main-worktree ..\clipsarthi_main
```

Takes about 30 to 40 minutes; close other programs first. A single run:
`uv run --group research python scripts\check_resources.py --mode real-video --video clip.mp4 --language mixed --asr-routing segment --json out.json`.
Remove the worktree afterwards with `git worktree remove ..\clipsarthi_main`.

---

## 3. Tests

Whole repo (flag at the default `legacy_nb`):

```bat
uv run pytest -q
```

Expected: `285 passed, 3 skipped` on this branch (the same 3 tests were already skipped
before this work), and a few warnings. The existing English-path checks
(`tests\test_english_unchanged.py`) must stay identical.

One file, or one test name:

```bat
uv run pytest -q tests\test_legacy_view.py
uv run pytest -q -k "warm_start"
```

Stage C research tests (switch to the research branch first, section 5):

```bat
git switch research/stage-c
uv run pytest research\stage_c\tests -q
```

Expected: about 164 passed.

If a test of `test_memory_probe.py` fails once under load, run it alone; it measures this process's
memory and is sensitive to a busy machine.

If you change `models\content_v1\` (a new bundle), regenerate the frozen fixture and re-run the tests:

```bat
uv run python -m tests.test_content_v1_frozen
uv run pytest -q
```

---

## 4. Resource check (8 GB laptop)

The report of what was measured is `docs\c6_resource_report.md`; the raw files are in `docs\c6_resources\`.

Run 1: all four models loaded at once, plus the topic encoder (criteria C1 and C2, kept as measured):

```bat
uv run python scripts\check_resources.py --json run1.json
```

Takes about 3 minutes. Expected: a table of stages with peak RAM, then `C1` and `C2` with `"pass"`.
The first run recorded **FAIL** for both (see `docs\c6_resource_report.md`); that result stays.

Run 2 (C1b and C2b): a real video through the whole pipeline, one process per run (add `--no-release`
to keep the speech models loaded, for an A/B comparison):

```bat
uv run python scripts\check_resources.py --mode real-video --video clip.mp4 --language auto ^
   --category-model multilingual_v1 --json run2.json
```

`--category-model legacy_nb` gives the baseline. Takes 5 to 8 minutes for a 10-minute video.
Expected: the warm-start time, one line per pipeline step with seconds, then `C1b` and `C2b`
(last measured: 4.3 to 4.6 GB committed, analysis 1.4 to 2.4 s warm, one slow run of 12.2 s).
It switches the pipeline's file cleanup off, so nothing in `outputs\` is deleted. Close other
programs first; free RAM changes the result.

---

## 5. Stage C research: branch, splits, Kaggle, C3 run

All research commands run on the research branch. The data (about 2 GB under `research\data\`) is
git-ignored and stays on this machine; do not delete it.

```bat
git switch research/stage-c
```

Expected: `Switched to branch 'research/stage-c'`. (If git complains about local changes, run
`git status` and ask before discarding anything.)

### 5.1 Splits (80/10/10 per language, seed 20261127)

```bat
uv run python -m research.stage_c.make_splits
```

What it does: splits `pool_v0.parquet` into public train/val/test and writes the manifest to
`research\stage_c\splits\public_v0_manifest.json`. About 40 seconds. Expected last lines: per language
`{'train': ..., 'val': ..., 'test': ..., 'train_capped': ...}`; en train_capped 28,347, bn 19,954.

### 5.2 Kaggle training embeddings (GPU)

You need the Kaggle CLI signed in (`kaggle datasets list --mine` must list your datasets; the account used so far is `rwoddh`).

```bat
uv run python -m research.stage_c.kaggle_bundle --make
cd research\data\stage_c\c3\kaggle_bundle\dataset
kaggle datasets version -p . -m "rebuild" --dir-mode zip -t
cd ..\..\..\..\..\..
```

`--make` builds the upload folder (about 50 MB). `datasets version` uploads it as a new version of the
**private** dataset (use `kaggle datasets create -p . --dir-mode zip -t` only the very first time; always
run it from inside the folder with `-p .`). Check it:

```bat
kaggle datasets status rwoddh/clipsarthi-c3-train-bundle
```

Expected: `ready`. Then push the notebook as a GPU batch run and poll its status:

```bat
cd research\data\stage_c\c3\kaggle_bundle\kernel
kaggle kernels push -p .
cd ..\..\..\..\..\..
kaggle kernels status rwoddh/clipsarthi-c3-embed-train
```

Expected: `QUEUED` (waits of 40 to 110 minutes happened), then `RUNNING` (about 25 minutes), then
`COMPLETE`. Repeat the status command now and then. Never open the notebook editor or cancel a
running session. If it ends in `ERROR`, download the log (next step) and read the last lines.

```bat
mkdir research\data\stage_c\c3\kaggle_out
cd research\data\stage_c\c3\kaggle_out
kaggle kernels output rwoddh/clipsarthi-c3-embed-train -p .
cd ..\..\..\..\..
uv run python -m research.stage_c.kaggle_bundle --import research\data\stage_c\c3\kaggle_out\c3_train_embeddings.zip
```

The import compares the downloaded embeddings with ones the laptop recomputes. Expected, per window size
W = 128, 256, 512: `cosine vs laptop: probe docs 1.000000, 16 fresh docs 1.000000` then `imported train_W...npz`.
If it says `embeddings differ from the laptop's ... not imported`, something differs (usually the
`transformers` version on Kaggle): do not force it.

### 5.3 The full C3 run on public data

```bat
uv run python -m research.stage_c.run_c3
```

What it does: TF-IDF baseline, prior-only, legacy NB, and encoder heads for every window size,
objective (A, B, D) and aggregation (E1, E2); calibration and thresholds; evaluation with
confidence intervals; picks the best configuration; writes the report. About 90 minutes (the TF-IDF
part is most of it; later runs reuse its cache). Expected last line: `done`. Output:
`research\stage_c\results\c3-provisional-v0\public_val.md` (tables) and `.json`.

Reduced run on the laptop only (500 items per label, no Kaggle), for a quick check:

```bat
uv run python -m research.stage_c.run_c3 --config research\stage_c\c3_config_local500.yaml
```

### 5.4 Export the chosen model into the app

The app bundle lives on the product branch. With the research branch checked out, write it into a copy
of the product tree (two checkouts side by side are the simplest):

```bat
git worktree add ..\ClipSarthi-product product/c6-category-v1
uv run python -m research.stage_c.export_bundle --out ..\ClipSarthi-product\models\content_v1
```

Expected: `[export] c3-provisional-v0:e5_...  -> ...models\content_v1: heads.json ..., meta.json ...`.
Then, in `..\ClipSarthi-product`, regenerate the frozen fixture and run the tests (section 3), and commit.

---

## 6. C2 in-domain data: dev re-run, freeze, test scoring

C2 is the hand-labelled, real-transcript set. Nothing in this section runs until the CSV exists.

**The gold CSV.** One row per item: the columns of `research\stage_c\annotation_template.csv` plus
`split` (`dev` or `test`), `text_gold` (human reference transcript) and `text_asr` (the ASR transcript
of the same audio). Topics are `primary_topic`, `secondary_topic_1`, `secondary_topic_2` (taxonomy ids; `other`
alone). Details: `research\stage_c\README.md`, "C2 gold CSV".

### 6.1 Re-make the provisional choices on C2 dev

```bat
uv run python -m research.stage_c.run_c3 --dev c2 --gold C:\path\to\c2_gold.csv
```

What it does: reads the dev items (gold and ASR text together), refits calibration and thresholds,
re-selects window / objective / aggregation on dev, and writes `results\c3-provisional-v0\c2_dev_both.md`.
It does **not** touch the test items. Expected: a table per language (en, bn, mixed) with the
three-outcome reading; `done`.

### 6.2 Freeze

Before the test split is scored, write `research\stage_c\FREEZE.md` and commit it (the list is in
`research\stage_c\PREREG.md`, section 11): model family, objective, aggregation, window W, per-label
thresholds, calibration parameters, abstention rule, taxonomy version, data manifest hash. Use the
commit hash of the code and the sha256 values printed in the manifests. A minimal file:

```bat
echo # FREEZE> research\stage_c\FREEZE.md
notepad research\stage_c\FREEZE.md
git add research\stage_c\FREEZE.md
git commit -m "research(stage-c): FREEZE before the C2 test scoring"
git push origin research/stage-c
```

### 6.3 Single test scoring

```bat
uv run python -m research.stage_c.run_c3 --dev c2 --gold C:\path\to\c2_gold.csv --score-test
```

Expected: refused with `--score-test needs research/stage_c/FREEZE.md ... committed first` if the file is
missing; otherwise scores the C2 test split once and writes `...c2_dev_both.md` including the test sections.
Score once per frozen candidate; any change afterwards is a new candidate (PREREG.md).

---

## 7. Pilot: select the items, build the packs, merge, agreement

All on the research branch (`git switch research/stage-c`). The pilot is 50 items, labelled by two
annotators from a **human reference transcript** and the title only (never an ASR text). Pilot items
never enter the test set. Data stays under `research\data\` (git-ignored).

### 7.1 Candidate list (you prepare it)

One CSV, one row per video or excerpt (UTF-8). Required columns: `item_id`, `title`, `language`
(`en`, `bn` or `mixed`), `duration_sec`, `tier` (`A` = a human reference exists), `reference_source`
(`a5_hand`, `public_human`, `creator_verified` or `team_scratch`; anything else, and anything with
"asr" in it, is refused), `channel_id_hash`, and the reference transcript as a column `reference_text`
or as `reference_path` (a text file next to the CSV). Optional: `speaker_id_hash`, `script`, `source`.

### 7.2 Select 50 items

```bat
uv run python -m research.stage_c.select_pilot candidates.csv --out research\data\stage_c\pilot
```

What it does: drops rows that cannot be pilot items (not Tier A, non-human reference, no reference text,
longer than 300 s, duplicate id, or listed in `--exclude test_items.csv`), splits the 50 places over
en / bn / mixed (17 / 17 / 16; a language without enough candidates hands its places to the others),
at most 3 per channel, in a fixed order from seed 20261127 (same input, same pilot). Expected output:

```
# Pilot selection
50 of 50 requested items selected from 120 candidates (120 eligible). Seed 20261127, at most 3 per channel.
| Language | eligible | selected | places wanted |
| en | 40 | 17 | 17 | ...
wrote ...\pilot\pilot_items.csv
```

Files: `pilot_items.csv`, `pilot_selection.md`, `pilot_selection_manifest.json` (hash of your input and the
counts). If it prints `Short by N items` it exits with code 2: add candidates in the languages it names.

### 7.3 One folder per annotator

```bat
uv run python -m research.stage_c.make_annotator_packs research\data\stage_c\pilot\pilot_items.csv ^
   --annotators ann1 ann2 --out research\data\stage_c\pilot\packs
```

Use codes, not names, for the annotator ids. Expected: `pack for ann1: 50 items -> ...\packs\ann1`
(and the same for `ann2`), then the coordinator manifest line. Each annotator folder holds `items\<id>.txt`
(title + reference transcript only), a blank `annotation.csv` (template columns, annotator id and the
versions filled in, items in a different order for each annotator), the guide, the taxonomy and a
`README.txt`. **Send each annotator only their own folder, never `_coordinator`.** The command refuses an
ASR source or an ASR column, and never overwrites an existing pack. The annotators need no tools: they
fill `annotation.csv` (Excel is fine, save as CSV UTF-8) and send it back.

### 7.4 Merge the two files and get the agreement report

```bat
uv run python -m research.stage_c.merge_annotations ann1.csv ann2.csv ^
   --items research\data\stage_c\pilot\pilot_items.csv --out research\data\stage_c\pilot\merged --run-agreement
```

(`ann1.csv` and `ann2.csv` are the returned files, renamed.) What it does: checks every file and lists
all problems at once without writing anything (unknown topic, `other` with another label, more than 2
secondaries, unknown format / evidence / sentiment, missing or extra items, one annotator id per file);
then writes `merged\merged_annotations.csv` (one row per item, an `annotator_ids` column such as
`ann1;ann2`, each annotator's labels in columns ending `__ann1` / `__ann2`), `merged\adjudication_list.csv`
(items where they differ, with the reasons, for the third person or the owner), and, with
`--run-agreement`, runs the agreement report: per topic raw, positive and negative agreement and Cohen's
kappa, primary-label agreement, format and sentiment agreement, saved as `merged\per_label_ann1_ann2.csv`.
Expected first line: `50 items, annotators ['ann1', 'ann2']; N need adjudication (P%)`. Without
`--run-agreement` it prints the exact `agreement` command instead. The pilot gate (PREREG D8): positive
agreement at least 0.70 and kappa at least 0.60 per topic label; format and sentiment are reported, not gated.

---

## 7b. A5 recordings: WER and CER per clip type (research/m2 branch)

A5 is the team's own Bangla recording set. Files are named `SPKnnn-READ`, `SPKnnn-SP` (spontaneous) and
`SPKnnn-CM` (code-mixed), for example `SPK007-SP.m4a`; the hand transcript of each clip is a UTF-8 file with
the same name and `.txt`, written from scratch (never corrected from ASR text). Markup in the transcript:
`[[fil|উম]]` a filler (removed in the primary view if it is in the FIL list আ, আঁ, উম, উমম; kept in the
strict view), `[[frag|x]]` a word fragment and `[[noise]]` (removed everywhere), `[[unc]]` or `[[unc|x]]`
an uncertain span (the clip is left out of the main numbers and scored in a second table with the span
removed). An unknown tag stops the command.

```bat
git switch research/m2
uv run python -m research.m2.a5_score --recordings C:\path\to\recordings --transcripts C:\path\to\transcripts ^
   --out research\data\a5_scores
```

What it does: runs XLS-R 300m Bengali (the app's pinned revision, cut at silences, greedy) and Whisper
base (greedy, language Bangla) on every recording that has no hypothesis yet (saved in
`hypotheses.jsonl`, so a second run only scores; model loading and decoding on this laptop's CPU take time, so start with a few clips),
then scores both systems with the frozen v1.0.2 normaliser plus the markup rules. Output files in `--out`:
`A5_SCORES.md` (the tables), `a5_scores.csv`, `a5_per_clip.csv`, `a5_meta.json`, `hypotheses.jsonl`.
Expected end of the output: `wrote ...\a5_scores` and per system a table:

```
| Clip type | clips | speakers | ref words | WER primary | WER strict | CER primary | CER strict |
| read | ... | spontaneous | ... | code-mixed | ... | all | ...
```

WER and CER are percent, pooled (total errors over total reference units); with 5 or more speakers the
95% interval (resampling speakers) is shown in brackets. Primary = number words and digits unified
(NUM) and fillers removed; strict = text exactly as written. Exit code 2 means some clip has no
hypothesis (listed in `A5_SCORES.md`). Options: `--no-run` (never start a model),
`--hypotheses file.jsonl` (score hypotheses made elsewhere, lines `{"clip_id":..,"system":..,"text":..}`),
`--aliases file.tsv` (variant TAB canonical, primary view only). **The A5 normaliser v1.1.0 is specified but
not frozen** (no alias table yet): the output says so; freeze it (`research\m2\PHASE_C_SPEC.md` section 3)
before quoting numbers. Whisper base often answers Bangla speech in Latin letters: that is a real
result, not a bug.

---

## 8. Git basics (no merging into main)

```bat
git fetch
git status
git log --oneline -5
```

`fetch` downloads remote changes without changing your files. `status` shows the branch and changes.

Update a branch from its own remote copy (fast-forward only, so it never makes a merge commit):

```bat
git pull --ff-only
```

Expected: `Already up to date.` or a list of updated files. If it refuses, someone changed the remote
branch in a different way; stop and look at `git log --oneline --graph origin/product/c6-category-v1..HEAD`.

Save and share work (always check what you are adding; never add `.env`, keys or files over 1 MB):

```bat
git status --short
git add <files>
git diff --cached --stat
git commit -m "describe the change"
git push origin product/c6-category-v1
```

A plain `git push` is enough; **never** use `--force`. **Do not merge anything into `main`** and do not
merge `origin/main` into the research or product branch: the plan is to review the two branches first.
To see what the product branch changes compared with `main`:

```bat
git diff --name-only origin/main
```

Expected: only `app.py`, `config.py`, `core\pipeline.py`, `ml\`, `models\content_v1\`,
`scripts\check_resources.py`, `summarization\summarizer.py`, `tests\`, `ui\results.py`, `RUNBOOK.md`,
`docs\c6_resource_report.md` and `docs\c6_resources\`.

---

## 9. If something goes wrong

| Symptom | Likely cause and fix |
|---|---|
| App says topics could not be computed | the encoder could not load: check internet on first use, or unset `HF_HUB_OFFLINE` once; run `uv run python -m tests.test_content_v1_frozen` to see the error |
| `uv run` reinstalls or removes research packages | use plain `uv sync` / `uv run` (do not use `--no-default-groups` on the research branch) |
| Out-of-memory or the PC freezes while processing | set `CATEGORY_MODEL = "legacy_nb"`, close browsers and IDEs, run `uv run python scripts\check_resources.py` to see the numbers |
| Kaggle `403 Forbidden` on `datasets status` right after creating | wait a minute and retry; run `kaggle datasets list --mine` to see if it exists |
| `kaggle datasets create` fails on a path with slashes | run it from inside the folder with `-p .` |
| Import refuses the Kaggle embeddings | read `docs`/README note: Kaggle's `transformers` must be the laptop's version; the notebook installs it, re-push the kernel |
| A test in `research\stage_c\tests` fails after a code edit | `uv run pytest research\stage_c\tests -q -x` and read the first failure |
