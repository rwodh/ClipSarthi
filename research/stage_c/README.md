# Stage C research code (`research/stage_c/`)

Source of truth: Stage C plan v3 (`docs/reports/2026-11-27_stage-c-plan-v3.pdf` on `main`),
[PREREG.md](PREREG.md), [taxonomy_v1.yaml](taxonomy_v1.yaml), [label_matrix.md](label_matrix.md).
Nothing here touches production files. Data, embeddings and models live under
`research/data/stage_c/` (git-ignored); Git holds code, manifests and small result files.

All commands run from the repo root. Setup once: `uv sync` (the default groups include `research`).

## C1: public pool (done)

| Step | Command |
|---|---|
| Download sources | `uv run python -m research.stage_c.fetch_sources` |
| Build the pool | `uv run python -m research.stage_c.build_pool` |

## C3/C4: baselines, encoder, provisional choices

**Provisional until C2 exists.** Every choice the plan reserves for C2 dev (W, E1/E2, objective,
thresholds, calibration) is made on the *public* validation split and labelled provisional. The
same commands re-make them on C2 dev (step 5). Public test results are engineering sanity checks,
never the plan's endpoint. Settings: [c3_config.yaml](c3_config.yaml).

| # | What | Command | Time on the 8 GB laptop |
|---|---|---|---|
| 1 | Splits (80/10/10 per language, seed 20261127) | `uv run python -m research.stage_c.make_splits` | < 1 min |
| 2 | Training-set embeddings (Kaggle GPU, below) | `uv run python -m research.stage_c.kaggle_bundle --make`, then the Kaggle steps | ~6 h on CPU, so GPU |
| 3 | Val/test embeddings (local) | `uv run python -m research.stage_c.embed --sets val test` | ~25 min per set per W |
| 4 | Everything else (TF-IDF, prior, legacy NB, heads A/B/D x E1/E2 x W, calibration, thresholds, evaluation, selection, report) | `uv run python -m research.stage_c.run_c3` | see results |
| 5 | Re-make the choices on C2 dev | `uv run python -m research.stage_c.run_c3 --dev c2 --gold <c2_gold.csv>` | minutes |
| 6 | Single C2 test scoring, after `FREEZE.md` is committed | `uv run python -m research.stage_c.run_c3 --dev c2 --gold <c2_gold.csv> --score-test` | minutes |
| 7 | Predict | `uv run python -m research.stage_c.predict --text-file t.txt --lang bn` | see results |
| 8 | Resource check (load time, peak RAM, 1,500 words) | `uv run python -m research.stage_c.predict --measure` | ~5 min |
| 9 | Tests | `uv run pytest research/stage_c/tests -q` | ~1 min |
| 10 | Export the selected model as the app bundle (`models/content_v1/` on `product/c6-category-v1`) | `uv run python -m research.stage_c.export_bundle --out <app checkout>/models/content_v1` | seconds |

Step 4 runs step 1 and the val/test part of step 3 itself if they are missing, and skips any W
whose training embeddings are not in the cache (it says so). Every step is cached by content hash,
so re-running only redoes what changed. Results go to `results/<config version>/<dev set>.md`.

A smaller local run (500 training items per label, W = 256, embeddable on the laptop in ~30 min)
uses the same code: `--config research/stage_c/c3_config_local500.yaml` on steps 1, 3 (`--sets
train val test`), 4, 7 and 8.

### Kaggle steps (training embeddings, step 2)

The Kaggle CLI is set up on this laptop (`~/.kaggle/kaggle.json`). `<user>` is your Kaggle username.

1. `uv run python -m research.stage_c.kaggle_bundle --make`
   (writes `research/data/stage_c/c3/kaggle_bundle/{dataset,kernel}`)
2. Upload the data as a **private** dataset:
   `kaggle datasets create -p research/data/stage_c/c3/kaggle_bundle/dataset --dir-mode zip`
   (a later re-upload: `kaggle datasets version -p ... --dir-mode zip -m "rebuild"`).
   Wait until `kaggle datasets status <user>/clipsarthi-c3-train-bundle` says `ready`.
3. Run the notebook on a GPU: `kaggle kernels push -p research/data/stage_c/c3/kaggle_bundle/kernel`
   (GPU and internet are switched on in its metadata). The notebook installs the laptop's exact
   `transformers`/`tokenizers` versions first: Kaggle's transformers 5.x tokenises the `query: ` prefix
   differently, which a first run (2026-11-28) caught. Check with
   `kaggle kernels status <user>/clipsarthi-c3-embed-train` until `complete` (expect 20-40 min).
4. Download: `kaggle kernels output <user>/clipsarthi-c3-embed-train -p research/data/stage_c/c3/kaggle_out`
5. Import (checks every cache-key ingredient, the item order, and the embeddings themselves: the 8 probe
   documents and 16 freshly re-embedded ones must match the laptop at cosine >= 0.9999):
   `uv run python -m research.stage_c.kaggle_bundle --import research/data/stage_c/c3/kaggle_out/c3_train_embeddings.zip`
6. `uv run python -m research.stage_c.run_c3`

Without the CLI: create the dataset in the web UI from the `dataset/` folder (private), open
[kaggle/c3_embed_train.ipynb](kaggle/c3_embed_train.ipynb) as a new notebook, attach the dataset,
set Accelerator = GPU and Internet = on, Run All, download `c3_train_embeddings.zip` from Output,
then steps 5-6.

### C2 gold CSV (steps 5-6)

One row per item: the [annotation_template.csv](annotation_template.csv) columns plus `split`
(`dev` or `test`), `text_gold` (human reference transcript) and `text_asr` (ASR transcript of the
same audio). Topics come from `primary_topic`, `secondary_topic_1`, `secondary_topic_2` (fully
annotated: every other topic is a true 0; `other` must stand alone). Items with
`topic_could_not_tell` are left out and counted. `language` is `en`, `bn` or `code-mixed`. The
bootstrap unit is `channel_id_hash` (else `speaker_id_hash`, else the item). Only Tier A items are
used. Step 5 reads the dev items in both conditions together (plan section 3); `--condition gold`
or `--condition asr` restricts it.

### Files

| File | Role |
|---|---|
| `make_splits.py` | public split + caps; manifest in `splits/` |
| `chunker.py` | NFC, punctuation removed, e5 tokenizer, W/S windows, `query: ` prefix |
| `embed.py` | e5 chunk embeddings, cache by data hash + W + revision; `--benchmark` |
| `aggregate.py` | E1 (mean embedding), E2 (mean of chunk probabilities) |
| `heads.py` | objectives A, B, D (D's secondary head provisional) |
| `calibrate.py` | temperature, Platt, ECE, Brier, reliability tables |
| `thresholds.py` | per-label thresholds, global fallback, Not sure, out-of-fold post-processing |
| `baselines.py` | TF-IDF + LR (comparator), prior-only, legacy NB |
| `evaluate.py` | metrics, Wilson intervals, cluster bootstrap, paired three-outcome reading; C2 reader |
| `run_c3.py`, `report.py` | the one-command run and its report |
| `predict.py` | `predict_topics(texts, lang)`; `--measure` |
| `kaggle_bundle.py`, `kaggle/` | GPU path for the training embeddings |
| `export_bundle.py` | selected model -> JSON app bundle (heads, calibration, thresholds, taxonomy, model card) |
| `results/c6_resources_*.json` | C6 resource check output (`ml/check_resources.py` on the product branch) |
