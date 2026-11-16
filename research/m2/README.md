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
| Kaggle CLI | Installed as an isolated `uv tool` (2.2.5); no token yet, no authenticated command run |
| Notebook 01 on Kaggle | Not run: waiting for a Kaggle API token |
| Normaliser v1.1.0 (custom track) | Specified, not implemented, not frozen |
| P2 pilot code (`pilot.py`, `pilot_asr.py`, notebook 02, clip draw) | Written and unit-tested locally; **no model has been run** |
| P2 50-clip pilot | Approved; waiting for the Kaggle token. Spec in `HANDOFF.md` |
| P2 full run | Not started; needs review of the pilot |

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
| `pilot_asr.py` | Whisper-family and CTC backends (lazy `torch` / `transformers` imports), revision check, timing |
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

## Running notebook 01 on Kaggle (not run yet)

1. Create a Kaggle API token and save it as `~/.kaggle/kaggle.json`.
2. Create a private dataset `clipsarthi-m2-p1` from four files:
   `research/outputs/m2/p1/manifest.csv`, `research/m2/materialise.py`,
   `research/m2/m2_common.py`, `research/m2/m2_numparse.py`.
3. In `notebooks/kernel-metadata.json`, replace `KAGGLE_USERNAME` with your username.
4. `uvx kaggle kernels push -p research/m2/notebooks`, or upload the notebook by hand.
   Settings: accelerator None, internet On.
5. The notebook refuses to run if `manifest.csv` is not the frozen one, and fails if any
   recording does not match the manifest. Afterwards, compare the `manifest_sha256` in its
   `materialise_summary.json` with the one in `p1_summary.json`.

## Running notebook 02 (the pilot) on Kaggle (not run yet)

1. Add three files to the private dataset `clipsarthi-m2-p1`: `pilot.py`, `pilot_asr.py` and
   `../outputs/m2/p2_pilot/pilot_clips.csv`. `m2_common.py`, `m2_numparse.py` and `manifest.csv` are already
   there (v1.0.2); the notebook checks their hashes and stops on any difference.
2. Replace `KAGGLE_USERNAME` in `notebooks/02_pilot/kernel-metadata.json`. Inputs: the dataset and the output of
   notebook 01 (`kernel_sources`).
3. **Debug run first, no GPU quota:** copy the folder, set `enable_gpu` to `false`, set `SMOKE = True` in the first
   code cell (whisper-base, 3 clips per dataset), push, check the output.
4. **Pilot:** `kaggle kernels push -p research/m2/notebooks/02_pilot`. Pull with `kaggle kernels output`.
5. **Interruption test.** Run once with `STOP_AFTER_NEW = 40` and `INTERRUPT_MODE = "crash"` (a failed run). Then check
   with `kaggle kernels output` whether the failed version kept `pilot_results.jsonl`. This is **not known** and must
   not be assumed. If it did, resume as a second kernel (same notebook, another `id`, the first kernel added to
   `kernel_sources`): the notebook finds `pilot_results.jsonl` among its inputs, skips finished clips and ends with
   `resume_report.json` (missing, duplicated, unexpected: all zero). If the failed version kept nothing, repeat with
   `INTERRUPT_MODE = "clean"` and report that a crash loses the run's output.
6. Commit `PILOT_REPORT.md`, `pilot_summary.json`, `resume_report.json` and the two JSONL files under
   `research/outputs/m2/p2_pilot/`.

Tested locally: the draw, the JSONL store (torn writes, corruption, duplicates, a killed process), resume,
audio extraction from the tar files, scoring, the report, and the notebook's own cells run against a fake
`/kaggle` tree with the models stubbed out. **Not tested until Kaggle:** loading the real models (Whisper prompt
path, `Wav2Vec2Processor` for XLS-R), real timings and VRAM, and how Kaggle hands one run's output to the next.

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
