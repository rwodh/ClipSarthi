# ClipSarthi M2: ASR error propagation on Bangla (research)

Research code only. Nothing here is imported by the app. Scope: topic
classification and sentiment on reference transcripts versus ASR transcripts.
Summarisation is out of scope. The custom dataset is a separate track
(WER, CER and script share only) and is never mixed with these results.

## Status (15 November 2026)

| Step | State |
| --- | --- |
| P1 data freeze | Done locally, committed |
| Normaliser v1.0.2 (public track) | Frozen; v1.0.0 replaced by amendments 1 and 2 before any model run. See `PHASE_C_SPEC.md` and `FREEZE_RECORD.json` |
| Gold gate | Passed on v1.0.2 (char and word classifiers); see `../outputs/m2/gold_gate/GOLD_GATE.md` |
| Notebook 01 on Kaggle | Not run: waiting for a Kaggle API token |
| Normaliser v1.1.0 (custom track) | Specified, not implemented, not frozen |
| P2 50-clip pilot | Approved; runs in a new session once the Kaggle token is in place. Spec in `HANDOFF.md` |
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
