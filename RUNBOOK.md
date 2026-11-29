# ClipSarthi runbook

Every command below is for **cmd** (Windows Command Prompt), run from the repo root
`C:\WORKS\PROJECTS\ClipSarthi` unless a step says otherwise. Each step says what it does and what you
should see. Lines starting with `REM` are comments. Cmd continues a long command on the next line with `^`.

Two branches matter:

| Branch | What it holds | Where its commands are |
|---|---|---|
| `product/c6-category-v1` (this file) | the app, the `CATEGORY_MODEL` flag, `models/content_v1/` | sections 1-4, 8, 9 |
| `research/stage-c` | Stage C research code under `research/stage_c/` (splits, Kaggle, C3 runs, C2 re-run, freeze) | sections 5-7 |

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

## 7. Pilot agreement report (two annotators)

Each annotator fills their own copy of `research\stage_c\annotation_template.csv`. Then:

```bat
git switch research/stage-c
uv run python -m research.stage_c.agreement annotator_a.csv annotator_b.csv --out-csv per_label.csv
```

What it does: matches items by `item_id`; per topic prints raw, positive and negative agreement and
Cohen's kappa, plus primary-label agreement; items either annotator marked `topic_could_not_tell` are
counted but not scored. Expected: a table per label and a summary; `per_label.csv` is written. The pilot gate (PREREG D8): positive
agreement at least 0.70 and kappa at least 0.60 per topic label; format and sentiment are reported, not gated.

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
