# P3 specification: downstream classification on gold versus ASR transcripts

Status: **frozen, 17 November 2026, approved by the owner with amendment 1 (section 1a)** (`3a7394c`). Any later
change is a dated amendment written here before the affected numbers are computed, as with the normaliser.
The P3 results for the char and word classifiers on the four week-1 systems were computed under the frozen
version (`5eac514`). **Amendment 2 (section 10, a character-level CNN) was approved by the owner on 18 November 2026
with three conditions (section 10.9) and is frozen by the commit that holds this text.** It was written before any CNN
model was trained or any CNN result existed. **Amendment 3 (section 11) is different: it is post-hoc, written after the CNN results
were seen, dated 18 November 2026, and exploratory only; it changes no primary number.**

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
- **X2 (amendment 3, section 11):** the CNN with the epoch cap raised from 30 to 60. Post-hoc, after seeing CNN results.
  Reported only in its own exploratory table; never in the conclusions.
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

## 10. Amendment 2 (owner's request, 17 November 2026): a character-level CNN as a third classifier

**Status: approved by the owner on 18 November 2026, with the three conditions of 10.9; frozen.** Written before
any CNN was trained and before any CNN result existed. Nothing below is tuned after a CNN result is seen: no
change to any number here without a further dated amendment, and no use of a test fold for any choice.

The only data facts used to write it are dataset-level descriptions of the gold text, computed without a
model:

- strict-view sentence length in characters (median, 99th percentile, maximum): BanglaMUSE 36, 60 and 78;
  SIB-Fleurs 116, 252 and 322;
- distinct characters: 59 and 109.

They size the network. The run itself sets the maximum length from the training folds (10.2).

### 10.0 What stays the same

- **Text and labels:** the same strict-view gold text, labels, reported recordings and scopes (sections 1 to 3).
- **Folds:** the same frozen folds and fold runs (BanglaMUSE published, BanglaMUSE near-duplicates merged,
  SIB-Fleurs). The `asr_dev` sentences stay in training as decided in section 0.
- **Training data:** one training row per sentence, gold transcripts only. ASR text never enters training.
- **Conditions:** the CNN is a third classifier, `cnn`, next to `char` and `word`. It scores gold and every
  ASR system with the same trained models per fold (section 3).
- **Paired draws:** CNN conditions join the same per-scope draws: 5,000, seed `20261118` (section 4). They
  are paired with char, word, gold and every system. Adding the CNN cannot change any existing char or word
  number (same draws; a test checks this).

### 10.1 Architecture (fixed)

A Kim-style single-layer CNN over Unicode code points of the strict-view text, trained from scratch with no
pretrained weights.

| Part | Setting |
| --- | --- |
| Vocabulary | Code points seen at least twice in the **inner-training** sentences (10.3) of that fold. Index 0 = padding, 1 = unknown. Built per fold; no test-fold or inner-validation text is used. |
| Embedding | 32 dimensions, `padding_idx=0`, random initialisation |
| Convolutions | Three parallel `Conv1d` layers, widths 3, 5 and 7, 64 filters each, stride 1, "same" padding ((w − 1)/2 each side), ReLU |
| Pooling | Global max over **valid positions only**, the first *n* positions for a text of *n* characters (*n* ≤ *L*). Padding never wins the max. An empty text gives an all-zero feature vector, so its prediction comes from the output bias (it is kept, as in section 3). |
| Head | Concatenation (192 features) → dropout 0.5 → linear layer to the classes (2 or 7) |
| Size | About 36k parameters for SIB-Fleurs, fewer for BanglaMUSE |

### 10.2 Maximum input length

- *L* is the 99th percentile of the strict-view lengths of the **inner-training** sentences of that fold,
  rounded up to a multiple of 16, with a ceiling of 512.
- Longer inputs keep their first *L* characters. Shorter ones are padded on the right.
- The same *L* is used for gold and ASR text of that fold.
- **Truncated ASR hypotheses** (for example repetition loops) are counted per system and scope and reported
  in T8. The truncation applies to every system alike.

### 10.3 Training

| Item | Setting |
| --- | --- |
| Inner validation split | From the training folds only, never the test fold: 15 % of the training-fold sentence groups (`group_id`, or `neardup_group_id` in the near-duplicate run), chosen per label stratum. A group's label is the most frequent label among its sentences; ties go to the alphabetically first. Within each stratum, groups are ranked by `stable_hash("clipsarthi-m2-p3-cnn-val-v1", dataset, fold run, test fold, group)` and the first round(0.15 × stratum size) are taken. The split is the same for all three seeds. |
| Loss | Cross-entropy, unweighted (the TF-IDF models are unweighted too) |
| Optimiser | Adam, learning rate 1e-3, betas (0.9, 0.999), no weight decay, no gradient clipping |
| Batch | 32 sentences, reshuffled every epoch by a generator seeded with the run seed |
| Epochs | At most 30. After each epoch, macro-F1 on the inner-validation sentences. Early stopping with patience 5. The model kept is the best epoch's weights (ties go to the earlier epoch). It is not retrained on the validation part. |

### 10.4 Seeds and the primary prediction

- **Three fixed seeds: 11, 23 and 37.** Each seed sets Python, numpy and torch random state, the
  initialisation, the dropout masks and the batch order.
- **Primary prediction:** the softmax probabilities of the three seed models are averaged, then argmax
  (ties go to the lower class index).
- Per-seed predictions are saved. Per-seed gold macro-F1 is reported in T8 as a stability description,
  not as a result.

### 10.5 CPU, determinism, versions

- **CPU only:** `torch.set_num_threads(4)`, `torch.set_num_interop_threads(1)` and
  `torch.use_deterministic_algorithms(True)`. No data-loader workers.
- **Reproducibility:** results are guaranteed only for the same versions and thread count.
  - Before the full run, a unit test trains a tiny model twice and requires bit-identical weights.
  - In the run, one (dataset, fold, seed) model is retrained at the end and its probabilities must equal
    the first ones exactly, or the run stops.
- **Recorded:** torch, numpy, scikit-learn and Python versions; the CPU model string; the thread count;
  and for every model its *L*, vocabulary size, best epoch, inner-validation macro-F1 and training seconds.

**Runtime budget (8 GB CPU laptop, under one hour in total):**

- **Total:** 45 fold models (3 fold runs × 5 folds × 3 seeds), plus 6 app models (10.8).
- **Stop rule:** after the first three trainings of each dataset, the run projects the total from measured
  times. If the projection exceeds 60 minutes, it stops and reports. The architecture is not shrunk
  without a further amendment.
- **Memory:** peak memory is recorded.

### 10.6 Gold sanity check (reported before any CNN drop is read)

- **Comparison:** the CNN's gold macro-F1 against the majority-class baseline of the same training folds,
  with the gold gate's rule and the P3 draws. It **passes** if the lower bound of its macro-F1 interval is
  above the upper bound of the majority-class accuracy interval.
- **Where it is decided:** on the primary scopes (BanglaMUSE published grouping, SIB-Fleurs full), per
  dataset. The sensitivity scopes follow their dataset's verdict.
- **Reported in T8:** CNN gold macro-F1 [95 %], majority accuracy [95 %], pass or fail, char TF-IDF gold
  macro-F1 for reference, per-seed gold macro-F1, median best epoch, truncation counts, training time.
- **If it fails for a dataset:** nothing is retuned. That dataset's CNN drops are still computed and written,
  but they are labelled "gold sanity failed: drop not interpretable" and moved to exploratory. They enter no
  reported table text, no ρ and no conclusion.
- **No test-fold numbers are used for any choice.** The comparison with char TF-IDF is descriptive.

### 10.7 Tables and figures that change

| Output | Change |
| --- | --- |
| T1 `p3_t1_gold.csv` | CNN gold rows per scope. The gold-gate equality columns are n/a for the CNN; the char and word rows are unchanged. |
| T2 `p3_t2_drop.csv` | Rows with `classifier = cnn` for every system and scope, with the same paired interval |
| **T3b `p3_t3b_cnn_vs_char.csv` (new)** | drop(cnn) − drop(char) [95 %] per system and main scope. Positive means the CNN loses more. It is read as a difference only when the interval excludes zero. Same paired draws. |
| T3 `p3_t3_char_vs_word.csv` | Unchanged |
| T4 `p3_t4_entertainment.csv` | CNN condition rows with and without `entertainment`, plus `cnn_vs_char` rows with and without |
| T5 `p3_t5_per_class.csv` | CNN per-class rows |
| T6 `p3_t6_neardup.csv` | CNN rows |
| T7 `p3_t7_wer_vs_drop.csv` | A `drop_cnn` column. In the final report, ρ for the CNN under the same rule as section 5 (four non-floor systems, whisper-base excluded), and only for a dataset whose CNN passed 10.6 |
| **T8 `p3_t8_cnn_gold_sanity.csv` (new)** | Section 10.6 |
| X1 `p3_x1_flip_by_wer.csv` | CNN rows (exploratory) |
| `p3_predictions.csv` | `gold_cnn` and `<system>_cnn` columns (the averaged prediction) |
| **`p3_cnn_seed_predictions.csv` (new)** | Per-seed predictions and averaged probabilities, gold and every system |
| **`p3_cnn_training_log.csv` (new)** | One row per trained model: dataset, fold run, fold, seed, *L*, vocabulary size, inner-validation groups, best epoch, inner-validation macro-F1, seconds |
| F1, F2 | A third marker for the CNN: categorical slot 3, aqua `#1baf7a`, square marker. The first three slots of the validated palette pass all-pairs. |
| F3 | A third panel for the CNN |

whisper-base stays the failure floor for the CNN too: its own row, outside every fit, ranking and average.
Turbo keeps its limitation. Section 8's reported and exploratory split applies unchanged, plus the sanity
rule of 10.6.

### 10.8 App model (after P3; never part of any P3 number)

- **When:** only after the CNN P3 outputs are written. The P3 numbers are the evaluation of this recipe; the
  app models themselves have no held-out test.
- **What:** for each dataset, one final model on **all** gold sentences of that dataset: 1,000 BanglaMUSE,
  989 SIB-Fleurs, with `asr_dev` included. The settings are those of 10.1 to 10.5. The vocabulary and *L*
  follow the same rules over all sentences.
- **Epochs:** no validation split is held out. The model is trained for a fixed number of epochs: the median
  best epoch of that dataset's 15 primary-fold models (5 folds × 3 seeds, BanglaMUSE published grouping
  for BanglaMUSE).
- **Seeds:** three seeds (11, 23, 37), with averaged probabilities at use time.
- **Saved to** `models/experimental/cnn_banglamuse/` and `models/experimental/cnn_sib_fleurs_bn/`:
  - `seed11.pt`, `seed23.pt`, `seed37.pt` (state dicts);
  - `vocab.json`;
  - `config.json`: architecture, *L*, labels, epochs, seeds, versions, the hashes of the training text,
    the P3 commit, and `"status": "Experimental"`;
  - `README.md`, which starts "**Experimental**", names the training data and its licence, and points to
    the P3 report for its expected quality.
- **No app code changes** in this amendment. Wiring the model into the app is a separate step for the owner
  to approve.
- **Git:** the owner made an exception to the push rule's model-file ban for exactly these files (10.9 (b)):
  `models/experimental/cnn_*/*.pt`, each under 1 MB. `config.json`, `vocab.json` and `README.md` are ordinary
  files. No `.gitignore` line is added for them.

### 10.9 The owner's conditions (18 November 2026)

(a) **Torch:** use the torch already installed for the Whisper work (`torch>=2.12.1` in `pyproject.toml`, CPU
build, 2.12.1). No new dependency is added. If torch is missing the run **stops**.

(b) **Push-rule exception:** `models/experimental/cnn_*/*.pt`, and only those, may be committed and pushed, each
under 1 MB. The safety scan checks the size and the path of every `.pt` file; any other model file is still a
finding. The exception is recorded in `HANDOFF.md` section 9.

(c) **Licences and credit:**
- The **SIB-Fleurs CNN** is released under **CC BY-SA 4.0**.
- The **BanglaMUSE CNN** is released under **CC BY 4.0**.
- **Both datasets are credited in the README of each model folder**, with the dataset the model was trained on
  marked as such:
  - SIB-Fleurs `ben_Beng` (revision `cca3194c`): Schmidt et al., Fleurs-SLU (2025), CC BY-SA 4.0; built on FLEURS
    (Conneau et al., 2022, CC BY 4.0) and SIB-200.
  - BanglaMUSE (Mendeley Data `5yb4jjzrx3`, v1): Nayeem et al. (2025), CC BY 4.0.

The open points of the draft are closed by these conditions: the licences by (c), the location of the `.pt`
files by (b) (in the repository, under `models/experimental/`).

## 11. Amendment 3 (owner's request, 18 November 2026): CNN epoch cap 60, post-hoc and exploratory

**Status: post-hoc, after seeing CNN results.** Written on 18 November 2026 after the amendment-2 CNN results were
seen and approved. The reason is something those results showed: the SIB-Fleurs CNN is much weaker on gold text than
char TF-IDF (gold macro-F1 0.492 against 0.698) and its median best epoch is 26 of the 30-epoch cap, so the cap may be
limiting it. The BanglaMUSE CNN is not limited this way (median best epoch 11). The owner approved one exploratory run
to look at this and nothing else.

**The primary results do not change.** The CNN of amendment 2 (cap 30) stays the CNN of P3: in T1 to T8, in the
figures, in rho, in the report text and in the app models. Whatever the run shows, the primary CNN stays as it is; a
change of the primary would need its own amendment, written by the owner's decision and not by this one.

### 11.1 What is identical

Everything in sections 10.0 to 10.5: architecture, vocabulary, maximum length, inner validation split and its salt,
loss, optimiser, batch, seeds 11, 23 and 37 with averaged probabilities, CPU, 4 threads, deterministic algorithms, the
same folds and fold runs, the same paired draws (5,000, seed 20261118), the same scopes and the same stop conditions
of section 9.

### 11.2 What is different

- **Epoch cap: 60 instead of 30.** Early stopping patience stays 5. Nothing else is changed: no learning rate, width,
  dropout, length or batch change.
- A model that stops early on its own (best epoch plus 5 not above 30) follows exactly the same path as in the primary
  run, since seed and order are the same; only models that reached epoch 30 can differ.
- The exploratory run repeats the primary run in the same process (cap 30) and requires its CNN predictions to equal the
  committed `p3_predictions.csv` columns of the primary P3 exactly. If they differ it stops: the comparison is then not
  against the reported numbers.

### 11.3 Scope

Both datasets (BanglaMUSE and SIB-Fleurs) and every scope of the primary P3: BanglaMUSE published grouping and its
near-duplicate run, SIB-Fleurs full and its clean subset. The systems are those in the primary P3 at the time of the
run: the four week-1 systems now. whisper-large-v3 rows may be added by the same code after week 2 together with the
primary rows; the week-1 rows cannot change then (same draws, deterministic training).

### 11.4 Output: a separate exploratory table

Folder `research/outputs/m2/p3/x2_cap60/` (no file of the primary P3 is written or changed):

| File | Contents |
| --- | --- |
| `p3_x2_cnn_cap60.csv` | Every row has `exploratory = True` and `label = post-hoc, after seeing CNN results`. `row_type = gold`: CNN gold macro-F1 [95 %] at cap 30 and at cap 60 per scope and their paired difference. `row_type = drop`: per system and scope, the drop at cap 30 and at cap 60 [95 %], the difference (cap 60 minus cap 30, paired draws) and the cap-60 CNN minus char drop difference. `row_type = sanity`: the section 10.6 check applied to the cap-60 gold result, per-seed gold macro-F1, median best epoch and the number of models that ended at the cap, at 30 and at 60. |
| `p3_x2_cnn_cap60_training_log.csv` | The training log of section 10.7 for the cap-60 models, plus `max_epochs`. |
| `P3_X2_CAP60.md` | The same table rendered, under a banner stating that it is post-hoc and exploratory. |

whisper-base stays the failure floor, in its own row, outside any comparison across systems. Nothing is averaged or
ranked across systems. No figure is made.

### 11.5 How it may be used

- **Never in the conclusions, never in a claim.** It is not in `P3_REPORT.md` tables T1 to T8, F1 to F3, rho or the
  conclusions. `P3_REPORT.md` and `HANDOFF.md` may point to the exploratory table, always labelled "post-hoc, after
  seeing CNN results".
- A cap-60 versus cap-30 difference is looked at only when its interval excludes zero. No cap is chosen from the table,
  and no further cap, other hyperparameter or architecture change follows from it without a new amendment.
- **App models:** not changed, not retrained. The saved app models and their fixed epoch counts (the cap-30 median best
  epochs) stay as they are.

### 11.6 Cost and checks

The 60-minute runtime guard (10.5) applies to the cap-60 run on its own, and the bit-identical retrain check applies to
it. The two runs (cap 30 and cap 60) need no more than about twenty minutes on the 8 GB CPU laptop; no GPU or Kaggle
quota is used.
