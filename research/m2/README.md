# ClipSarthi M2: ASR error propagation on Bangla (research)

Research code only. Nothing here is imported by the app. Scope: topic
classification and sentiment on reference transcripts versus ASR transcripts.
Summarisation is out of scope. The custom dataset is a separate track
(WER, CER and script share only) and is never mixed with these results.

## Status

P1 (data freeze) is done locally. Not yet done: the Kaggle run of notebook 01,
and freezing the normaliser (it is a draft until the Phase C rules are copied
in; see `NORMALISER.md`).

## Layout

| Path | What it is |
| --- | --- |
| `m2_common.py` | Bangla normaliser (primary and strict profiles), pooled WER, grapheme CER, script share. One self-contained file, also attached to Kaggle. |
| `NORMALISER.md` | The normaliser rules, their status and the open items |
| `freeze.py` | Builds the manifest, the folds, the leakage check and the BanglaMUSE repair actions |
| `spotcheck.py` | Exports 20 audio-transcript pairs with a page to listen from |
| `materialise.py` | Converts the manifest's audio to 16 kHz mono FLAC and verifies it against the manifest (Kaggle) |
| `notebooks/01_data_freeze.ipynb` | Kaggle wrapper around `materialise.py` |
| `tests/` | Unit tests, no models and no network |
| `../outputs/m2/p1/` | P1 results (committed): manifest, folds, checks, repair log, contamination table |
| `../data/m2/` | Raw downloads and spot-check audio (git-ignored) |

## Running locally

Use the project's offline prefix so `uv` does not sync packages:

```powershell
$env:UV_OFFLINE="1"; $env:UV_NO_SYNC="1"; $env:UV_FROZEN="1"
uv run pytest research/m2/tests -q
uv run python -m research.m2.freeze            # add --fetch to download missing raw files (about 450 MB)
uv run python -m research.m2.spotcheck         # then open research/data/m2/spotcheck/index.html
```

`freeze` is deterministic: the same raw files give byte-identical `manifest.csv`
and `folds.csv` (their hashes are in `p1_summary.json`). Folds depend only on a
seed string, the dataset name and the group id, not on any library's random
number generator.

## Running notebook 01 on Kaggle (not run yet)

1. Create a Kaggle API token and save it as `~/.kaggle/kaggle.json`.
2. Create a private dataset `clipsarthi-m2-p1` from three files:
   `research/outputs/m2/p1/manifest.csv`, `research/m2/materialise.py`, `research/m2/m2_common.py`.
3. In `notebooks/kernel-metadata.json`, replace `KAGGLE_USERNAME` with your username.
4. `uvx kaggle kernels push -p research/m2/notebooks`, or upload the notebook by hand.
   Settings: accelerator None, internet On.
5. The notebook refuses to run if `manifest.csv` is not the frozen one, and fails if any
   recording does not match the manifest.

## Design decisions fixed in P1

- **Unit of splitting:** the sentence group. All recordings of a sentence share a fold. Sentences made of the same words in a different order share a group.
- **Folds:** 5, stratified by label.
- **`asr_dev`:** 60 groups per dataset (label-proportional) reserved for choosing ASR decoding settings. Decoding settings must not be chosen on any other recording.
- **Speakers** are shared across folds in both datasets (4 and 7 speakers). Sentence-disjoint and speaker-disjoint folds are not possible at the same time with this data. The downstream classifiers read text only, so this does not leak labels; it is a stated limitation for ASR.
- **`fleurs_split`** in the manifest records which FLEURS split each SIB-Fleurs recording came from, for the contamination analysis.

## Data sources and licences

| Dataset | Licence | Attribution |
| --- | --- | --- |
| SIB-Fleurs `ben_Beng` (revision `cca3194c`) | CC BY-SA 4.0 | Schmidt et al., Fleurs-SLU (2025); built on FLEURS (CC BY 4.0) and SIB-200 |
| BanglaMUSE, Mendeley `5yb4jjzrx3` v1 | CC BY 4.0 | Nayeem et al. (2025) |
| FLEURS split lists | CC BY 4.0 | Conneau et al. (2022) |
| OpenSLR 53 transcripts (overlap check only) | CC BY-SA 4.0 | Kjartansson et al. (2018) |

`manifest.csv` contains the reference sentences of both datasets. If the
repository is ever published, the SIB-Fleurs share-alike terms apply to that file.
