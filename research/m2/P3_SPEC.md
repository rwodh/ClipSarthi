# P3 specification: downstream classification on gold versus ASR transcripts

Status: **frozen, 17 November 2026, approved by the owner with amendment 1 (section 1a). No P3 result has
been computed.** The commit that holds this version is the frozen spec. Any later change is a dated
amendment written here before the affected numbers are computed, as with the normaliser.

Scope approved by the owner on 17 November 2026: run P3 on the four week-1 ASR systems now.
whisper-large-v3 rows are added after week 2 under this same specification, unchanged.
Source requirements: `HANDOFF.md` section 7 (owner's, 15 November 2026) and decisions 13 to 17 in
section 5 (17 November 2026).

## 0. `asr_dev` sentences in classifier training (decided)

**Owner's decision of 17 November 2026: keep them in training.** The 61 BanglaMUSE and 60 SIB-Fleurs
`asr_dev` sentences stay in classifier training. They are out of every test set and every reported number.

This is how the gold gate was run, and it follows the standing rule in `HANDOFF.md` section 9. As a
result, the gold condition here reproduces the gold gate run without the 8 long recordings
(`../outputs/m2/gold_gate/excluding_over_30s/`) prediction for prediction.

## 1. Tasks, data and labels

| Dataset | Task | Label set (fixed) | Reported test recordings | Sentence groups | Scopes |
| --- | --- | --- | --- | --- | --- |
| BanglaMUSE | Sentiment | 2 classes: `negative`, `positive` (1,875 and 1,877 test recordings) | 3,752 | 938 | Published grouping (primary); near-duplicates merged (sensitivity) |
| SIB-Fleurs `ben_Beng` | Topic | 7 classes: `entertainment`, `geography`, `health`, `politics`, `science/technology`, `sports`, `travel` | 2,004 | 928 | Full (primary); clean subset, FLEURS dev+test (606 recordings, 230 groups) |

- Labels are the manifest's `label` column (`../outputs/m2/p1/manifest.csv`, SHA-256 `125709ed…`).
  Class order is alphabetical, as in `gold_gate.py`.
- **Reported test recordings:** every recording outside `asr_dev` (`freeze.is_reported_test`), minus the
  8 SIB-Fleurs recordings over 30 s (`../outputs/m2/p1/excluded_over_30s.csv`). These are exactly the
  recordings decoded in the P2 test kernels, so gold and ASR use the same recording set.
- The clean subset is `freeze.is_clean_subset`: SIB-Fleurs recordings whose sentence is in FLEURS dev or test.

## 1a. Training-data overlap (amendment 1, owner's, 17 November 2026, before any P3 result)

**Sources.** Each system's Hugging Face model card was read at **the exact revision that produced its P2
transcripts** (the `revision` in the P2 `meta_*.jsonl` files). It was read again on 17 November 2026, and
the result agrees with `../outputs/m2/p1/model_contamination.md` (15 November). The revision dates are the
Hugging Face API's `lastModified` for that revision. The cards of the two base models were read at their
current `main`.

"Unverified" means the card does not say. It is not a finding that the data are absent.

| System (revision, date) | Training datasets and splits stated on the card | FLEURS | BanglaMUSE |
| --- | --- | --- | --- |
| whisper-base (`e37978b9`, 2024-02-29) | "680,000 hours of audio and the corresponding transcripts collected from the internet", 98 languages. **No dataset or split named: unverified.** | Unverified | Not possible: revision predates the dataset |
| whisper-large-v3-turbo (`41f01f3f`, 2024-10-04) | "Training Data: No information provided." A fine-tuned, pruned large-v3 (decoder layers 32 to 4). **Unverified.** | Unverified | Not possible: revision predates the dataset |
| XLS-R 300m Bengali (`45ed7c70`, 2022-03-23) | Fine-tuned on **OpenSLR 53 (SLR53) Bengali, the first 95 % of utterances**; the last 5 % (10,935 utterances) held out for its evaluation. Optional 5-gram LM from IndicCorp, **not used here**. Base `facebook/wav2vec2-xls-r-300m` (`1a640f32`, 2022-08-10) is pretrained on 436k h of **unlabelled** speech: VoxPopuli, MLS, Common Voice, BABEL, VoxLingua107. | Not named on either card | Not possible: revision predates the dataset |
| BanglaASR (`89c3a1b9`, 2023-11-13) | Fine-tuned on **Mozilla Common Voice Bangla, 40k training and 7k validation clips** (version unstated). Base `openai/whisper-small` (`973afd24`): the same 680,000 h web-scale data as whisper-base, **unverified**. | Not named; base unverified | Not possible: revision predates the dataset |
| whisper-large-v3 (`06f233fe`, 2024-08-12; week 2) | "1 million hours of weakly labeled audio and 4 million hours of pseudo-labeled audio collected using Whisper large-v2". **No dataset or split named: unverified.** | Unverified | Not possible: revision predates the dataset |

Measured text overlap (`../outputs/m2/p1/contamination_overlap.json`): none of the 1,989 evaluation sentences
appears in OpenSLR 53 (109,242 distinct transcripts) or in the Common Voice Bangla prompt pool (560,969
sentences). The two datasets share no sentence.

**BanglaMUSE check.** No system can have been trained on BanglaMUSE. Every decoded revision is dated between
March 2022 and October 2024, before BanglaMUSE was published (December 2025). No card names it either.

So the condition for a "BanglaMUSE published-test subset" scope (a system that may have trained on BanglaMUSE
train sentences) is not met, and **no such scope is added**. The split could not have been used anyway: the
source archive (Mendeley `5yb4jjzrx3` v1) holds only `Text_folder.xlsx` (`sentence_id`, `text`, `sentiment`)
and the audio, with no train or test column, and the manifest's `orig_split` is empty for all 3,996 BanglaMUSE
recordings. One residual risk remains, recorded in section 8.

**FLEURS check.** No card names FLEURS. The three Whisper checkpoints, and BanglaASR through its Whisper-small
base, rest on web-scale data that is not itemised, so FLEURS audio or text **cannot be ruled out** for them.
XLS-R's fine-tuning data (OpenSLR 53) is not FLEURS, and its base's pretraining list does not include FLEURS.

**The SIB-Fleurs clean subset already covers this:** its 606 recordings come from sentences in FLEURS dev and
test, never FLEURS train. Any system trained on FLEURS train is therefore evaluated there on sentences it
cannot have trained on. It stays a reported sensitivity scope (T2, T4), with the same paired-draw method as
section 4, and no extra scope is needed.

**In the report:** every ASR row of T2, T3, T4, T6 and T7 carries a training-data column with this table's
FLEURS and BanglaMUSE entries.

## 2. Classifiers and training

1. **Two classifiers, fixed, nothing tuned:** `gold_gate.make_model("char")`, which is TF-IDF over
   character n-grams 2 to 5 within word boundaries, sublinear tf, then `LogisticRegression(C=10,
   max_iter=2000)`. And `gold_gate.make_model("word")`, which is TF-IDF over whitespace tokens, unigrams and
   bigrams, sublinear tf, then the same logistic regression.
2. **Input text:** the strict view of the frozen normaliser v1.0.2 (`m2_common.normalise(text,
   "strict")`), for the training text and for every test text, gold or ASR. This is the gold gate's input
   view. The primary view (NUM canonicalisation) is not used in P3.
3. **Training data:** gold transcripts only, one row per sentence. Folds are the frozen sentence-grouped
   5 folds: `fold` in `manifest.csv` for the primary runs, and `neardup_fold` in
   `folds_neardup_sensitivity.csv` for the BanglaMUSE near-duplicate run. For test fold *k* the model is
   trained on the sentences of the other four folds, including their `asr_dev` sentences (section 0). ASR
   output is never used for training.
4. **One trained model per (dataset, fold run, fold, classifier).** The same model scores the gold text
   and every ASR system's text for the recordings of its held-out fold. Models are deterministic
   (lbfgs, fixed data order), and the scikit-learn and numpy versions are recorded.

## 3. Test conditions

For every reported test recording *r* in held-out fold *k*:

- **Gold:** the fold-*k* model's prediction on the strict-view reference sentence of *r*. All recordings of a
  sentence share the prediction. **Check:** these predictions must equal `pred_char` and `pred_word` in
  `gold_gate/excluding_over_30s/gold_gate_predictions.csv` for every recording, or the run stops.
- **ASR system *s*:** the fold-*k* model's prediction on the strict-view hypothesis of *r* from the P2 test
  run of *s*, with the decoding config in `../outputs/m2/p2_full/confirmation/decoding_decision.json`:

| System | Decoding | Source | Role |
| --- | --- | --- | --- |
| whisper-base | greedy | `p2_full/t1_base/results_t1_base.jsonl` | **Failure floor** (section 5) |
| whisper-large-v3-turbo | greedy | `p2_full/t2_turbo/results_t2_turbo.jsonl` | ASR system, with the no-beam5 limitation |
| XLS-R 300m Bengali | CTC greedy, no LM | `p2_full/t3_xlsr/results_t3_xlsr.jsonl` | ASR system |
| BanglaASR | greedy | `p2_full/t4_banglaasr/results_t4_banglaasr.jsonl` | ASR system |
| whisper-large-v3 | beam5 | week 2: `p2_full/t5_lv3_*/` | ASR system, added after week 2 |

- Before scoring, each system must have exactly one hypothesis per reported test recording
  (`fullrun_local.verify_outputs`); otherwise the run stops.
- **An empty hypothesis is kept**, an empty string after normalisation. The classifier predicts what it
  predicts for empty text. The count per system is reported. Nothing is dropped, which matches decision 11
  for WER.

## 4. Metrics and intervals

- **Per condition:** macro-F1 (primary) and accuracy (secondary) over the scope's recordings, from the
  pooled confusion matrix (`gold_gate.metrics_from_confusion`).
- **Primary metric: the macro-F1 drop** = macro-F1(gold) − macro-F1(ASR system). It is computed per system,
  dataset scope and classifier. A positive drop means the ASR text is classified worse.
- **Paired 95 % sentence-group bootstrap:**
  - Whole sentence groups are resampled with replacement (`group_id`; `neardup_group_id` in the
    near-duplicate run), using `gold_gate.cluster_bootstrap` with **5,000 draws** and **seed `20261118`**.
  - **The draws are paired:** within one scope, gold, every ASR system and both classifiers use the same
    resampled groups. Each draw gives the drop from the resampled confusion matrices. The interval is the
    2.5th and 97.5th percentiles of the drops (`gold_gate.ci`).
  - Each scope has its own draws (BanglaMUSE published, BanglaMUSE near-duplicate, SIB-Fleurs full,
    SIB-Fleurs clean), seeded with the same seed.
  - The draws depend only on the seed and the scope's group count, not on how many systems are scored. So
    adding whisper-large-v3 after week 2 leaves every week-1 number unchanged. A test checks this.
- **Char versus word** (`HANDOFF.md` section 7, item 2): for each system and scope, drop(word) − drop(char).
  A positive value means the word classifier loses more. It gets the same paired interval. The text is
  reported as "word loses more" only if the interval lies above zero; it is not assumed.
- **Language:** no p-values and no multiple-comparison correction. A difference is described as "the
  interval excludes zero" or "includes zero", nothing stronger.

## 5. ASR error versus downstream drop

- **Points that enter:** one point per ASR system, dataset scope and classifier, for **the primary scopes
  only** (BanglaMUSE published grouping, SIB-Fleurs full). The ASR systems are turbo, XLS-R, BanglaASR and,
  after week 2, whisper-large-v3.
  - x = that system's pooled strict-view WER on exactly the same recordings, from the frozen scorer.
  - y = the macro-F1 drop.
- **whisper-base is a separate failure-floor row** (owner's pre-set rule, decision 15):
  - It is reported in every table in its own row, labelled "failure floor".
  - It is **excluded from every fit and correlation, from every ranking, and from every average over
    systems**. In figures it is drawn as a separate marker or line, never joined to the others.
  - This is not revisited after seeing P3 numbers.
- **Statistic:** Spearman's rank correlation ρ between WER and drop, for each dataset (2) and classifier (2),
  across the non-floor systems. It is descriptive only: no p-value, no interval, no fitted line in any
  figure.
  - It is computed **only in the final report, with 4 systems** (after week 2). With 4 points ρ can take
    only a few values, so the report says so.
  - The week-1 report shows the WER and drop table and the scatter plot without ρ.
- **turbo carries the no-beam5 limitation** (decision 14) wherever it appears: its point is greedy decoding,
  whose WER is about 10 points above what beam5 gave on `asr_dev`, so it is not the model's best output.
  The tables carry a footnote, and turbo's marker in figures is labelled "greedy (see limitation)".
- The CER of the same recordings is shown in the table for information. It does not enter the statistic.

## 6. "Entertainment" sensitivity (SIB-Fleurs, `HANDOFF.md` section 7, item 1)

- **No retraining.** The 7-class models and their predictions are used unchanged.
- **"With entertainment"** is the ordinary 7-class macro-F1.
- **"Without entertainment"** is the mean of the per-class F1 of the other six classes, computed from the
  same 7×7 confusion matrix:
  - Recordings labelled `entertainment` stay in the data. When predicted as class *k* they count as false
    positives of *k*.
  - Recordings of class *k* predicted as `entertainment` count as false negatives of *k*.
  - A class with no true and no predicted recording is left out of the mean, as in
    `metrics_from_confusion`.
- **Reported:**
  - For gold and every ASR system (including the floor row), both classifiers, SIB-Fleurs full and clean
    subset: macro-F1 with and without, the drop with and without, and the char-versus-word difference
    with and without.
  - All of these use the same paired draws as section 4.
- The report states that gold F1 of `entertainment` is already low, so a drop there says little about ASR.
  The figures are 0.46 char and 0.16 word on the full set, and 0.34 and 0.10 on the clean subset. They are
  from the gold gate without the 8 recordings, and identical with them.

## 7. Outputs (all under `research/outputs/m2/p3/`)

Code (written after approval): `research/m2/p3.py` and `research/m2/tests/test_p3.py`. P3 is a CPU job,
run locally with the offline prefix.

| File | Content |
| --- | --- |
| `P3_REPORT.md` | The report: settings, checks, tables T1–T7 with their notes and limitations, figures |
| `p3_results.json` | Every number in the report, plus seed, draws, versions, input hashes (manifest, folds, results files, decision file) |
| `p3_predictions.csv` | One row per recording: dataset, scope flags, fold run, fold, group, label, gold prediction (char, word), each system's prediction (char, word) |
| `p3_t1_gold.csv` | **T1** Gold baseline per dataset scope and classifier: macro-F1 [95 %], accuracy; must equal the gold gate without the 8 recordings |
| `p3_t2_drop.csv` | **T2 (main)** Per system, scope and classifier: macro-F1 gold, macro-F1 ASR, drop [95 %], accuracy gold and ASR, empty-hypothesis count |
| `p3_t3_char_vs_word.csv` | **T3** drop(word) − drop(char) [95 %] per system and scope |
| `p3_t4_entertainment.csv` | **T4** SIB-Fleurs full and clean: macro-F1 with and without entertainment, the drops, and char-versus-word, with and without |
| `p3_t5_per_class.csv` | **T5** Per-class precision, recall and F1, gold and each system, per scope and classifier (point values) |
| `p3_t6_neardup.csv` | **T6** BanglaMUSE near-duplicate-merged folds: gold, ASR and drop [95 %] per system and classifier |
| `p3_t7_wer_vs_drop.csv` | **T7** Per system (floor row separate), primary scopes: strict WER, CER, drop char, drop word; ρ added in the final report |
| `p3_fig1_drop_forest.png` | **F1** Drop with 95 % intervals, per system, scope and classifier; floor row set apart |
| `p3_fig2_wer_vs_drop.png` | **F2** WER (x) against drop (y), one panel per dataset, char and word markers, no fitted line; the floor drawn separately; turbo labelled |
| `p3_fig3_per_class_sib.png` | **F3** SIB-Fleurs full: per-class F1, gold and each system, char and word |
| `p3_x1_flip_by_wer.csv` | **X1 (exploratory)** Section 8 |

The week-1 run writes these files without whisper-large-v3. The final run after week 2 regenerates them
with it and adds ρ. The week-1 numbers must come out identical (section 4).

## 8. Reported versus exploratory

**Reported results** (stated as findings, with intervals):

- T1 to T7 and F1 to F3, as specified above. T2 on the primary scopes is the main result.
- The clean subset (T2, T4), the near-duplicate run (T6) and the entertainment sensitivity (T4) are
  reported as sensitivity analyses of the main result.
- The ρ statistic of section 5 is reported as descriptive, in the final report only.

**Exploratory only** (labelled "exploratory" wherever shown; never used for a claim in the conclusions):

- **X1:** a recording-level view, pooled over the non-floor systems, per dataset and classifier.
  - Recordings are binned by their own strict WER into fixed bins: 0, (0, 0.2], (0.2, 0.4], (0.4, 0.7],
    (0.7, 1.0], above 1.0.
  - Per bin it shows the share of recordings whose ASR prediction differs from the gold-text prediction
    ("flip rate"), and the accuracy. No intervals.
- Anything not listed in this spec: other inputs (the primary view), other classifiers, retraining on ASR
  text, error examples, per-speaker breakdowns, or any analysis chosen after seeing P3 numbers.

**Limitations stated with every result** (from section 1a and decisions 14 and 15):

- **FLEURS (SIB-Fleurs):** for the Whisper checkpoints and BanglaASR's Whisper-small base, training on FLEURS
  cannot be ruled out. The SIB-Fleurs full-set results carry this caveat. The clean subset is the
  comparison free of it.
- **BanglaMUSE:** no system can have been trained on the dataset (every revision predates it), and no
  published train/test split exists in the source data. Residual and unverified: the origin of the
  BanglaMUSE sentences is not documented in our records. If the sentence text was public before the dataset,
  web-scale Whisper data could contain it. This applies to every BanglaMUSE system comparison, is stated
  once in the report, and is judged low because none of the 1,000 sentences is in OpenSLR 53 or Common Voice.
- **turbo** is greedy, not beam5 (decision 14). **whisper-base** is a failure floor (decision 15).

## 9. Stop conditions

The run stops, and nothing is reported, if any of the following happens:

- A frozen input differs from its hash: manifest, folds, normaliser and parser, the excluded list, or the
  decision file.
- A system lacks a hypothesis for a reported test recording, or has an extra one.
- Gold predictions differ from the gold gate without the 8 recordings.
- An `asr_dev` or excluded recording appears in any scored set.
