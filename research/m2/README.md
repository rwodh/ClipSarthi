# ClipSarthi M2: ASR error propagation on Bangla (research)

Research code only. Nothing here is imported by the app. Scope: topic
classification and sentiment on reference transcripts versus ASR transcripts.
Summarisation is out of scope. The custom dataset is a separate track
(WER, CER and script share only) and is never mixed with these results.

## Status (17 November 2026)

| Step | State |
| --- | --- |
| P1 data freeze | Done locally, committed |
| Normaliser v1.0.2 (public track) | Frozen; v1.0.0 replaced by amendments 1 and 2 before any model run. See `PHASE_C_SPEC.md` and `FREEZE_RECORD.json` |
| Gold gate | Passed on v1.0.2 (char and word classifiers); see `../outputs/m2/gold_gate/GOLD_GATE.md` |
| Kaggle CLI | Installed as an isolated `uv tool` (2.2.5); authenticated; round trip, notebook 01, crash and resume tests done |
| Notebook 01 on Kaggle | Run on 17 November 2026: manifest hash identical to the freeze, 6,133 of 6,133 recordings materialised |
| Normaliser v1.1.0 (custom track) | Specified, not implemented, not frozen |
| P2 pilot code (`pilot.py`, `pilot_asr.py`, notebook 02, clip draw) | Written; unit-tested locally and run on Kaggle (CPU smoke, crash and resume, then the GPU pilot) |
| P2 50-clip pilot | Run and approved on 17 November 2026; report in `../outputs/m2/p2_pilot/` |
| P2 decoding confirmation, full run week 1 | Done on 17 November 2026: 319 `asr_dev` recordings, then whisper-base, turbo, XLS-R and BanglaASR on the reported test set; `../outputs/m2/p2_full/WEEK1_REPORT.md`. Waiting for the owner's review |
| P2 full run week 2 (whisper-large-v3) | Not started; after the quota reset on 2026-11-21 00:00 UTC and the owner's approval |

A new session starts from `HANDOFF.md`.

## Layout

| Path | What it is |
| --- | --- |
| `PHASE_C_SPEC.md` | The approved normalisation and scoring rules, with the implementation decisions |
| `FREEZE_RECORD.json`, `freeze_record.py` | SHA-256 and timestamp of the frozen normaliser, parser and numeral test list; `python -m research.m2.freeze_record` verifies them |
| `m2_common.py` | Normaliser (primary and strict views), pooled WER, code-point CER, grapheme CER, script share |
| `m2_numparse.py` | Frozen lookup-table number parser (step e) |
| `freeze.py` | Builds the manifest, folds, leakage check, repair actions and text-overlap checks |
| `gold_gate.py` | Gold-transcript classifiers (char n-gram, primary; word, secondary) against the majority baseline, with a sentence-clustered bootstrap |
| `number_audit.py` | Number spans converted and left unchanged in the references, and standalone নয় and লক্ষ, written to `../outputs/m2/p1/number_audit.json` |
| `spotcheck.py` | Exports 20 audio-transcript pairs with a page to listen from |
| `materialise.py` | Converts the manifest's audio to 16 kHz mono FLAC and verifies it against the manifest (Kaggle) |
| `notebooks/01_data_freeze.ipynb` | Kaggle wrapper around `materialise.py` |
| `pilot.py` | P2 pilot, no models: seeded clip draw, resumable JSONL store with integrity checks, frozen-hash guard, scoring and report. `python -m research.m2.pilot --draw` / `--check` |
| `pilot_asr.py` | Whisper-family and CTC backends (lazy `torch` / `transformers` imports), revision check, timing, decoder-prompt probe |
| `pilot_analysis.py` | Greedy-versus-beam5 paired bootstrap and the GPU-hour estimate from the pilot files, written to `decoding_comparison.json` |
| `fullrun.py`, `fullrun_local.py` | Full run: scopes, run plan, environment record (Kaggle side); quota gate, estimates, kernel builder, verification, scoring with sentence-group intervals, the decoding-confirmation rule (local) |
| `P3_SPEC.md`, `p3.py`, `p3_output.py` | P3: the frozen specification (with amendment 2), the computation (folds, predictions, paired bootstrap, stop conditions) and the tables, figures and report. `python -m research.m2.p3` |
| `A6_DECISION.md`, `a6.py`, `a6_worker.py`, `a6_segment.py`, `a6_worker_seg.py` | A6, the ASR model for the app: the criteria fixed before measuring, the CPU measurement code and the checks. `python -m research.m2.a6 prepare / run-model / run-seg / analyse`; results in `outputs/m2/a6/` |
| `p3_x2.py` | P3 amendment 3: the post-hoc exploratory CNN run with the epoch cap raised to 60, written to `outputs/m2/p3/x2_cap60/` only. `python -m research.m2.p3_x2` |
| `p3_cnn.py`, `p3_app.py` | The character-level CNN of amendment 2 (torch, CPU, deterministic) and the experimental app models it trains afterwards (`models/experimental/cnn_*`) |
| `../outputs/m2/p3/` | P3 report, tables T1 to T7, figures F1 to F3, predictions, exploratory X1 |
| `notebooks/03_full_run/` | Kaggle GPU notebook for the confirmation and test kernels; `fullrun_local build-kernel <tag>` writes the settings and metadata |
| `../outputs/m2/p2_full/` | Confirmation, per-kernel outputs, `WEEK1_REPORT.md` |
| `notebooks/02_pilot/` | Kaggle GPU notebook for the 50-clip pilot, with its own `kernel-metadata.json` (notebook 01 keeps its metadata in `notebooks/`) |
| `../outputs/m2/p2_pilot/pilot_clips.csv` | The approved 50-clip draw, pinned by SHA-256 in the notebook and by a test |
| `tests/` | Unit tests, no models and no network; `numeral_cases.tsv` is the numeral test list |
| `../outputs/m2/p1/` | P1 results: manifest, folds, checks, repair log, contamination table |
| `../outputs/m2/gold_gate/` | Gold gate results and out-of-fold predictions |
| `../data/m2/` | Raw downloads and spot-check audio (git-ignored) |

## Running locally

Use the project's offline prefix so `uv` does not sync packages:

```powershell
$env:UV_OFFLINE="1"; $env:UV_NO_SYNC="1"; $env:UV_FROZEN="1"; $env:PYTHONUTF8="1"
uv run pytest research/m2/tests -q
uv run python -m research.m2.freeze_record     # are the frozen files unchanged?
uv run python -m research.m2.freeze            # add --fetch to download missing raw files (about 530 MB)
uv run python -m research.m2.gold_gate         # CPU, under a minute
uv run python -m research.m2.number_audit      # parser counts on the references
uv run python -m research.m2.spotcheck         # then open research/data/m2/spotcheck/index.html
```

`freeze` is deterministic: the same raw files give byte-identical `manifest.csv`
and `folds.csv` (their hashes are in `p1_summary.json`). Folds depend only on a
seed string, the dataset name and the group id, not on any library's random
number generator.

## Running notebook 01 on Kaggle (done on 17 November 2026)

1. The Kaggle API token is saved as `~/.kaggle/kaggle.json` (never printed, never committed).
2. Private dataset `rwoddh/clipsarthi-m2-p1`: see the file list under "Running notebook 02", step 1.
3. `notebooks/kernel-metadata.json` holds the owner's Kaggle username. Settings: accelerator None, internet On.
4. `kaggle kernels push -p research/m2/notebooks`. About 4 minutes on CPU.
5. The notebook refuses to run if `manifest.csv` is not the frozen one, and fails if any recording does not match
   the manifest. Result: `manifest_sha256` in its `materialise_summary.json` equals the one in `p1_summary.json`, and
   6,133 of 6,133 recordings were materialised. `folds.csv` is not an input of notebook 01, so the folds were checked
   locally against the manifest copy that came back from Kaggle (no disagreement) and re-derived from scratch.

## Running notebook 02 (the pilot) on Kaggle

Kaggle facts learned on 17 November 2026 (Kaggle ran Python 3.13, torch 2.11, transformers 5.20; each is worth
re-checking, they change):

- Inputs are mounted at `/kaggle/input/datasets/<user>/<slug>` and `/kaggle/input/notebooks/<user>/<slug>`. Notebooks
  find their files with `rglob`, never with a fixed path.
- **A run that ends in an error keeps its `/kaggle/working` files**, and `kaggle kernels output <kernel>` returns them.
- **A run that ended in an error cannot be attached to another kernel** (`kernel_sources` rejects it). To resume a
  crashed run, download its output and upload `pilot_results.jsonl` (and `pilot_model_meta.jsonl`) as a private
  dataset, then list that dataset in `dataset_sources`. The notebook finds `pilot_results.jsonl` by name, skips what is
  done and proves nothing is missing or duplicated. Tested end to end with a deliberate crash.
- A notebook needs `kernelspec` in its metadata, or Kaggle fails with "No kernel name found".
- `kaggle quota` shows GPU and TPU hours used, remaining and the refresh date.

Steps:

1. The private dataset `rwoddh/clipsarthi-m2-p1` holds `manifest.csv`, `materialise.py`, `m2_common.py`,
   `m2_numparse.py`, `pilot.py`, `pilot_asr.py` and `pilot_clips.csv`. After changing any of them locally, publish a
   new dataset version and check file sizes with `kaggle datasets files` before pushing a kernel.
2. Notebook 01 first (`kaggle kernels push -p research/m2/notebooks`): CPU, about 4 minutes. Compare
   `manifest_sha256` in its `materialise_summary.json` with `p1_summary.json`.
3. **Debug run, no GPU quota:** copy `notebooks/02_pilot`, set `enable_gpu` to `false` and `SMOKE = True` in the first code
   cell (whisper-base, 3 clips per dataset), give it another kernel `id`, push.
4. **Pilot:** `kaggle kernels push -p research/m2/notebooks/02_pilot -t 10800` (the cap in seconds limits what a hang can cost).
   The notebook pins one T4 (`CUDA_VISIBLE_DEVICES=0`) even though the session offers two. Pull the output with
   `kaggle kernels output rwoddh/clipsarthi-m2-02-pilot -p <dir>`.
5. Commit `PILOT_REPORT.md`, `pilot_summary.json`, `resume_report.json` and the two JSONL files under
   `research/outputs/m2/p2_pilot/`.

Safeguards in the notebook: frozen hashes, the draw pinned by SHA-256, the reviewed model revision, a probe of the
decoder prompt before every Whisper config (the run stops unless the model really received
`<|startoftranscript|><|bn|><|transcribe|>`), and "no missing, no duplicated, no unexpected" before anything is scored.
`STOP_AFTER_NEW = N` with `INTERRUPT_MODE = "crash"` stops a run on purpose after N new records.

Tested locally: the draw, the JSONL store (torn writes, corruption, duplicates, a killed process), resume, audio
extraction, scoring, the report, the prompt probe against transformers' own `generate()`, and the notebook's cells
against a fake `/kaggle` tree with the models stubbed. Tested on Kaggle: the whole path on CPU with whisper-base
(crash, resume from a dataset, report).

## Rules every later experiment must follow

- **Unit of splitting:** the sentence group. All recordings of a sentence share a fold. Sentences made of the same words in a different order share a group.
- **Folds:** 5, stratified by label.
- **`asr_dev`:** 60 groups per dataset are reserved for choosing ASR decoding settings. They may stay in classifier training folds. They must never appear in a reported test result: filter with `freeze.is_reported_test`. `leakage_check.json` confirms the split.
- **SIB-Fleurs clean subset:** every metric is reported on the full set and on the 247 sentences from the FLEURS dev and test splits (`freeze.is_clean_subset`), because several ASR models were trained on FLEURS train.
- **BanglaMUSE grouping:** the published grouping is primary. One sensitivity run uses `folds_neardup_sensitivity.csv`, where near-duplicate sentences are forced into the same fold.
- **Views:** WER and CER are reported in the primary and the strict view. The BanglaMUSE replication is compared in the strict view.
- **Speakers** are shared across folds in both datasets (4 and 7 speakers). The classifiers read text only, so this does not leak labels; it is a stated limitation for ASR.
- **Contamination:** every ASR result table carries the contamination column from `model_contamination.md`.

## Data sources and licences

| Dataset | Licence | Attribution |
| --- | --- | --- |
| SIB-Fleurs `ben_Beng` (revision `cca3194c`) | CC BY-SA 4.0 | Schmidt et al., Fleurs-SLU (2025); built on FLEURS (CC BY 4.0) and SIB-200 |
| BanglaMUSE, Mendeley `5yb4jjzrx3` v1 | CC BY 4.0 | Nayeem et al. (2025) |
| FLEURS split lists | CC BY 4.0 | Conneau et al. (2022) |
| OpenSLR 53 transcripts (overlap check only) | CC BY-SA 4.0 | Kjartansson et al. (2018) |
| Common Voice Bangla prompt sentences (overlap check only) | CC0 | Mozilla Common Voice |

`manifest.csv` contains the reference sentences of both datasets. If the
repository is ever published, the SIB-Fleurs share-alike terms apply to that file.
