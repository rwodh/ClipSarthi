# A7: confidence, abstention and segmentation for the Bangla pathway

Status: **written and frozen on 18 November 2026, before any A7 result exists** (no hypothesis has been regenerated,
no fold model retrained, no calibration number computed, no segmentation variant run). It is **post-hoc with respect to
P3**: it was written after the P3 and A6 results were seen. It is **pre-specified with respect to its own numbers**:
every rule, parameter and threshold target below is fixed here before A7 computes anything. A change after this commit is
a dated amendment at the end of this file, written before the affected number is computed.

**P3 is not touched.** No P3 file, table, figure, report or method is changed, and P3's reported numbers stay as they
are. A7 reads the frozen P3 inputs and writes only to its own folder (section 15).

## 0. Why, and what is known when this is written

- The app shows Bangla sentiment and topic from two character-level CNNs (`product/m3-bangla-pathway`, commit `262da23`).
  The shown confidence is: per text piece, the softmax of each of the three seed networks, averaged as probabilities; then
  the character-length-weighted average over all pieces of all segments; the maximum of that vector times 100, rounded to
  0.1. **Nothing calibrates it**, and it was never evaluated: P3 scored each recording as one text truncated to the model's
  maximum length, without pieces or weighting.
- **No logits exist anywhere today.** The app applies the softmax immediately; the frozen P3 file
  `p3_cnn_seed_predictions.csv` holds seed-averaged probabilities rounded to 4 decimals and per-seed labels only; the P3
  fold models were not saved. P3's CNN training was shown to be bit-identical on retraining (P3 section 10.5).
- The XLS-R hypotheses in P2 and P3 come from whole-clip decoding on a GPU; the app decodes per silence segment on a CPU,
  after converting the input to MP3. They differ (A6: 3 of 10 short clips gave the same text).
- The background `model.safetensors` download seen on the owner's machine is transformers' `Thread-auto_conversion`
  (section 4).
- The owner's 8-minute Bangla run logged `segments=35 (silences=4)`: 35 non-empty segments, 4 silences, so at least 30 of at
  least 34 segment boundaries were fixed equal-length cuts. On the A6 read-speech files, 5 of 18 boundaries were forced cuts.

## 1. The owner's decisions and revisions (18 November 2026)

1. **Precision targets: sentiment 0.90, topic 0.70.** They are predefined **product acceptance requirements**, not values
   derived from macro-F1. Every result is reported with its confidence interval, its coverage and the number of accepted
   predictions.
2. **Regenerate app-style XLS-R hypotheses** for all 5,756 reported recordings with the exact app preprocessing,
   segmentation and decoding (section 5). It runs in the background so it does not delay the report.
3. **No cache deletion now.** The conversion-download prevention is implemented and validated first; cache cleanup is deferred.
4. **Validation of the P3 fold models' abstention is kept separate from the final app models.** The same inference code does
   not make thresholds transfer between models trained on different data (section 3).
5. **If transfer cannot be validated, nothing claims that the app models meet the targets.** The feature stays Experimental and
   the reliability limitation stays visible.
6. **Thirty accepted predictions is only a minimum-sample safeguard**, not evidence of reliability; the actual intervals and
   coverage are reported.
7. **The segmentation experiment is controlled.** Labelled-data WER comparisons and qualitative real-video observations are
   reported separately. Synthetic concatenation or added noise is not real-video validation.

Further fixed by the owner:

- (a) **"Reaches the target"** is defined in section 11: the lower bound of the 95 % sentence-group interval on folds 3–4 must
  reach the target for the target to count as met. If only the point estimate reaches it, the label may be shown, but the
  technical details say "target not confirmed".
- (b) **Two parts:** A7a (hypothesis regeneration, calibration, thresholds, then the UI and the download fix), **needed by
  20 November 2026**; A7b (segmentation experiment), **only if time allows before 22 November 2026, otherwise after**.
- (c) **Thresholds are validated only for the P3 fold models; transfer to the app models is unvalidated**, and the UI details and
  the report say so.

Other rules carried over: BanglaMUSE sentiment and SIB-Fleurs topic are analysed **completely separately** (data, temperature,
threshold, evaluation); synthetic multi-sentence documents describe how the confidence distribution changes and are kept apart
from document-level accuracy, and they do not establish real-video reliability; the confidence evaluated is exactly the
confidence the UI shows (section 7).

## 2. Parts and order

| Part | Content | Due |
| --- | --- | --- |
| **A7a** | 4. download fix; 5. app-style hypotheses; 6. fold models; 7. evaluated code; 8 to 12. calibration, thresholds, verdicts, synthetic documents; 13. transfer diagnostic; 14. UI | **20 November 2026** |
| **A7b** | 16. segmentation experiment | before 22 November 2026 if time allows, otherwise after |

Order of A7a: section 4 and the code change of section 7 first (both independent of any result); section 5 starts as soon
as section 4 is in, in the background; section 6 runs meanwhile; sections 8 to 13 run when both exist; section 14 last.

## 3. What is validated and what is not (fixed wording)

| Object | Validated by A7? | How it is described |
| --- | --- | --- |
| **P3 fold models** (5 folds × 3 seeds per task, trained without the evaluated fold) | **Yes**, on folds 3–4 (out of fold) with app-style hypotheses of read speech | With the verdict of section 11 and its interval, coverage and accepted count |
| **App models** (`models/experimental/cnn_*`, trained on all sentences for a fixed number of epochs) | **No.** There is no labelled data they were not trained on, so the transfer of a threshold to them cannot be validated | "Thresholds were validated for the research cross-validation models only; their transfer to the app's models is not validated." |
| **Any model on real video** | **No.** Every labelled recording is read speech | "Reliability on real video (spontaneous, noisy or code-mixed speech) has not been measured." |

The report and the UI details use these sentences. No text says or implies that the app models meet a target.

## 4. A7a: the conversion-download fix

- **Cause.** transformers 4.57 `modeling_utils.from_pretrained` (lines 1078–1116 of the installed file): when it loads
  `pytorch_model.bin` online and the pinned revision has no `model.safetensors`, it starts `Thread-auto_conversion`, which looks
  up the Hub's conversion pull request and downloads its `model.safetensors`. On the owner's machine: `refs/pr/23`
  (20:24, 18 November) and snapshot `7c571842…/model.safetensors` (21:00), blob `75d4a04f…`, about 1.26 GB. The model itself
  still loads the pinned `.bin` (blob `0074e749…`); the downloaded file is never used. `use_safetensors=False` does not prevent
  the thread in this version.
- **Remedy.** Set `DISABLE_SAFETENSORS_CONVERSION=true` (the switch transformers checks) in the process before the XLS-R load,
  in `transcription/bangla_asr.py`.
- **Validation.** (i) A unit test: the variable is set when the loader runs. (ii) One online load in a fresh process with
  `HF_HUB_OFFLINE` unset: no thread named `Thread-auto_conversion` is alive after the load, and no new `refs/pr/*` entry or
  snapshot appears in the cache (listing before and after). (iii) The usual product checks (section 17).
- **Cache cleanup is deferred** (decision 3).

## 5. A7a: app-style XLS-R hypotheses for the 5,756 reported recordings

- **Code:** the app itself on `product/m3-bangla-pathway`, at the commit that contains section 4 (recorded in the output).
- **Input per recording:** the original source bytes, written to a temporary file with their own extension: BanglaMUSE from
  the local archive (SHA-256 checked against the manifest, as in `materialise.py`); SIB-Fleurs from `WueNLP/sib-fleurs`
  `ben_Beng` revision `cca3194c` (decoded length checked against the manifest).
- **The app's path, unchanged:** `utils.audio_extractor.extract_audio(file)` (FFmpeg to MP3, as for a user's video), then
  `transcription.transcriber.transcribe_audio(mp3, language="bn")` (the manual Bangla choice: no detection, so every
  recording is decoded). Same segmentation, model revision, precision and decoding as the app; the torch thread count is the
  app's default and is recorded.
- **Recorded per recording:** recording ID, dataset, the transcript, the list of non-empty segments with their times and texts,
  seconds, and whether the transcript is empty. An empty transcript is kept (it counts as an abstention in section 9).
- **Side output, descriptive only:** Whisper-base's detected language and probability (the app's `detect_language`), to report
  how often Auto would route these recordings to the Bangla pathway. It is not used by any calibration step.
- **Checks:** exactly 5,756 records, no missing or duplicated ID, no `asr_dev` or excluded recording; strict WER of the app-style
  hypotheses (frozen normaliser v1.0.2) reported beside P2's XLS-R figure (44.07 % pooled), descriptive.
- **Execution:** resumable (one line per recording), offline prefix, in the background; expected 3 to 4 hours of CPU (about
  11.0 hours of audio, 13,781 s BanglaMUSE and 25,981 s SIB-Fleurs, at a real-time factor near 0.25, plus detection and conversion). Output in section 15.

## 6. A7a: the P3 fold models, regenerated and checked

- **Which:** the P3 primary fold runs only: BanglaMUSE `primary_folds` (sentiment) and SIB-Fleurs `primary_folds` (topic);
  5 folds × 3 seeds each. The near-duplicate run is not used.
- **How:** retrain with P3's own code and settings (`p3_cnn`: inner split, vocabulary, maximum length, training, seeds, CPU
  determinism, 4 threads), keeping each trained network's weights, vocabulary and maximum length.
- **Check before any use (stop condition):** with P3's own encoding (one text per recording, truncated), the recomputed
  seed-averaged probabilities must equal `p3_cnn_seed_predictions.csv`, rounded to 4 decimals, for **every** row of the two
  primary runs (gold and every system). Any difference stops A7: the models would not be P3's.
- **Export:** the 30 networks and their vocabularies to a git-ignored bundle under `scratch/`, with each file's SHA-256 recorded
  in the A7 output. The bundle is not committed (model files outside the `.pt` exception).

## 7. A7a: the evaluated confidence is the shown confidence

- The product's `nlp/bangla_classifier.py` gains, before any calibration number is computed: per-seed logits kept; an
  optional temperature *T* applied to each seed's logits before its softmax (piece probability = mean over seeds of
  softmax(logits / *T*)); the aggregation over pieces and segments unchanged (character-length-weighted mean); the
  **unrounded** confidence returned beside the rounded display value; an abstention decision against a threshold.
- **The same functions** score the fold models in A7 and the app models in the UI. Thresholds compare the unrounded value.
  A test checks that the number shown for a given input equals the number the A7 script records for the same model and input.
- With *T* = 1 the new code must reproduce today's outputs exactly (a test against the golden file of the product branch).

## 8. A7a: data and split

- **Units:** reported recordings of the primary fold runs (no `asr_dev`, none of the 8 recordings over 30 s). Label: the
  recording's sentence label. Group: `group_id` (sentence groups) for every interval.
- **Split:** P3's fold IDs are 0 to 4. The owner's "folds 1–3" are **IDs 0, 1, 2 (selection)**; "folds 4–5" are **IDs 3, 4
  (evaluation)**. Each recording is scored by the fold model that did not see its sentence.

| Task | Selection (folds 0–2) | Evaluation (folds 3–4) |
| --- | --- | --- |
| Sentiment, BanglaMUSE (2 classes) | 2,231 recordings | 1,521 recordings |
| Topic, SIB-Fleurs (7 classes) | 1,212 recordings | 792 recordings |

- **Inputs:** the app-style XLS-R hypothesis, scored as the app would: its list of segment texts (**primary**). For reference
  only, with the same *T* and threshold: the gold transcript and P2's XLS-R hypothesis (one text each).
- **Nothing is pooled across tasks.** Every step from section 9 on runs once per task.

## 9. A7a: temperature scaling

- **One *T* per task**, fitted on folds 0–2, primary inputs, by minimising the mean negative log-likelihood of the true label
  over a fixed grid of 1,001 values of *T* evenly spaced in log between 0.1 and 10 (ties: the value closest to 1).
- **The calibrated confidence is the primary variant**, fixed now; the uncalibrated (*T* = 1) results are reported beside it for
  reference. No choice between the two is made on folds 3–4.
- Note fixed in advance: for a single two-class network a common *T* would not change which predictions are most confident;
  with three averaged seeds and piece averaging it can, slightly, so both precision–coverage curves are reported.
- A recording with an empty transcript has no confidence: it counts as not accepted (an abstention) and stays in the
  denominator of coverage.

## 10. A7a: what is measured (each task separately, on folds 3–4)

- **Precision against coverage:** precision = the share of accepted predictions whose label is correct; coverage = accepted
  divided by all recordings of the folds; the curve over every threshold.
- **Abstention rate:** overall and per true class; per-class precision and recall of the accepted predictions.
- **Calibration:** reliability diagram and top-label ECE, 10 equal-width bins of the top-label confidence over [1/C, 1]
  (C = 2 or 7), each bin weighted by its count; also mean negative log-likelihood. Before and after temperature scaling.
- **Intervals:** 95 % percentile intervals from 5,000 bootstrap draws of whole sentence groups, seed `20261118`, for precision,
  coverage, ECE and the difference before and after scaling.
- **Counts:** the number of accepted predictions is always printed beside a precision.

## 11. A7a: the threshold rule and the verdicts (fixed now)

- **Selection, on folds 0–2, calibrated confidence:** the candidate thresholds are the distinct unrounded confidence values. The
  threshold is the **lowest** one whose precision is at least the target with **at least 30 accepted predictions**. The 30 is
  only a minimum-sample safeguard (decision 6). If no threshold qualifies, the task has no threshold.
- **Evaluation, on folds 3–4, with that threshold fixed:**

| Verdict | Condition on folds 3–4 | What the UI may do (for the app, section 14) |
| --- | --- | --- |
| **Target met** (for the P3 fold models) | the lower bound of the 95 % sentence-group interval of precision is at least the target | show the label above the threshold, "Not sure" below |
| **Target not confirmed** | the point estimate is at least the target, the lower bound is below it | show the label above the threshold; the details say "target not confirmed" |
| **Target not met** | the point estimate is below the target, or the task has no threshold | never show a label: sentiment shows "Not sure"; topic is shown as not available |

- In every case the details also carry the two sentences of section 3 (transfer unvalidated; real video unmeasured).
- **Targets:** sentiment 0.90, topic 0.70 (decision 1).

## 12. A7a: synthetic multi-sentence documents (folds 3–4 only)

- **Purpose:** to show how averaging over pieces changes the confidence distribution and the coverage at the fixed threshold. It
  is not a measure of document-level accuracy on real content and does not establish real-video reliability.
- **Construction, per task:** k ∈ {1, 3, 6, 10} recordings per document, all from **one fold** (so one fold model scores the whole
  document, as one model scores a whole video in the app), from distinct sentence groups, without reuse inside a document.
  Each recording contributes its app-style segment texts. For each k: 200 same-label documents from fold 3 and 200 from fold 4,
  and, for k > 1, 200 + 200 mixed-label documents (at least two labels present). Sampling seed `20261118`.
- **Reported:** quantiles of the aggregated confidence by k and document type; coverage at the threshold; for **same-label
  documents only** (where a true document label exists), the precision of accepted documents. Mixed-label documents have no
  accuracy figure. All of it is labelled descriptive; documents share recordings across documents, so no interval is claimed.
- **No threshold is refitted** on synthetic documents.

## 13. A7a: transfer diagnostic (descriptive, not a validation)

- **Why:** to see whether the app models behave very differently from the fold models on text neither was trained on. It cannot
  show that a threshold transfers (no labels).
- **Text:** 2,000 sentences drawn with seed `20261118` from the Common Voice Bangla sentence list in
  `research/data/m2/raw/common_voice_bn/sentence-collector.txt`, each scored as one segment. It is not known to overlap either
  training set; any sentence whose strict-normalised text equals a training sentence of either dataset is removed before sampling.
- **Reported per task:** the distribution of the calibrated confidence and the share at or above the threshold, for each of the
  5 fold models and for the app model. A large difference is flagged in the report. No conclusion beyond "similar" or
  "different" is drawn.

## 14. A7a: what the UI may show afterwards (implemented only after the results)

- **One plain sentence per task**, for example "Sentiment (experimental guess): Positive" or "Sentiment: Not sure".
- **Topic** moves into a collapsed "Experimental" section with its own threshold and verdict.
- **Technical details collapsed:** the calibrated confidence, the threshold, the verdict of section 11 with its interval,
  coverage and accepted count, the two sentences of section 3, the model credits. In the batch view, which is already an
  expander, the details are a caption.
- The feature stays labelled Experimental whatever the verdicts are (decision 5).
- The temperature and threshold of each task are stored with the model, in `models/experimental/cnn_*/calibration.json` on the
  product branch, with the A7 commit that produced them; a product test checks that they equal the values in the A7 output.

## 15. Outputs and files

On `research/m2` (committed): this file; `research/m2/a7_export.py` (section 6) with its tests; `research/outputs/m2/a7/`:
`app_hypotheses_xlsr.jsonl` (section 5, text only), `a7_results.json`, `a7_precision_coverage.csv`, `a7_reliability.csv`,
`a7_synthetic_documents.csv`, `a7_transfer_diagnostic.csv`, `A7_REPORT.md` and reliability-diagram PNGs. Not committed: the
fold-model bundle and any audio (`scratch/`).

On `product/m3-bangla-pathway` (committed when A7a is implemented): the download fix and the classifier change (sections 4 and
7); `scripts/a7_regenerate_hypotheses.py` and `scripts/a7_calibrate.py` (sections 5 and 8 to 13, using the app's own
functions); `models/experimental/cnn_*/calibration.json`; the UI and README changes (section 14); tests.

## 16. A7b: segmentation experiment (only if time allows before 22 November 2026)

**Question:** does cutting an over-long speech interval at its quietest point, instead of into equal parts, lower the word error
rate? Assessment so far: forced cuts were 5 of 18 boundaries on read speech but at least 30 of 34 in the owner's real 8-minute
talk; equal cuts ignore pauses and can split words. That justifies the test, not the change.

- **Variants** (the only difference between them is where an interval longer than 15 s is cut; silence detection, merging and
  every other setting stay the app's):
  - *equal*: today's rule, ceil(length / 15) equal parts;
  - *quietest*: from the interval start, while more than 15 s remain, cut at the start of the 20 ms frame with the lowest RMS
    energy in the window from 8 s to 15 s after the current start (ties: the earliest); if the remainder after that cut would be
    shorter than 1 s, the window ends 1 s before the interval end.
- **Labelled data (controlled):** 24 files of about 300 s, 12 per dataset, each made of consecutive reported recordings in
  manifest order joined without gaps (as A6's long file), with the joined references. Two audio conditions: *clean*, and *noise*
  (white Gaussian noise at −30 dBFS RMS, seed `20261118`, added once and saved, so that both variants get the same samples; at
  −30 dBFS it masks most pauses that silencedetect's −35 dB threshold would find).
- **Identical everywhere:** audio, model revision, decoding settings, normaliser, references; only the cut points differ.
- **Measured:** pooled strict WER (frozen normaliser v1.0.2) and CER per variant and condition; the paired difference
  (quietest minus equal) with a 95 % interval from 5,000 bootstrap draws of whole files, seed `20261118`; the numbers of
  silences found and of forced cuts per condition (to show what the noise did).
- **Rule, fixed now:** the *quietest* rule is proposed for the app only if, in the noise condition, the interval of the WER
  difference lies entirely below zero **and**, in the clean condition, it does not lie entirely above zero.
- **Reported separately:** qualitative observations on real video (the owner's 8-minute talk: forced cuts under each rule, and a
  reading of the text around a sample of cut points). No WER is computed for real video, and no conclusion about real-video
  accuracy is drawn from the labelled files. Synthetic concatenation and added noise are not real-video validation.
- **Cost:** about 2 hours of audio, decoded twice per condition: about 2 hours of CPU.
- **No change to the app's segmentation** is made in A7a; any change follows the rule above and the owner's approval.

## 17. Validation and checks

- research/m2: `uv run pytest tests research` (offline prefix); the stop condition of section 6; the record checks of section 5.
- product branch: `uv run pytest tests`; the live app health check; the English golden comparison against
  `product/m1-language-foundation` (two LibriSpeech clips, every field except `processing_time` identical); the online load check
  of section 4.
- Safety scan before every commit; no push without the owner's approval.

## 18. Limitations stated in advance

- Every labelled recording is read speech; real-video reliability is not measured by A7.
- Thresholds are validated for the P3 fold models only; their transfer to the app models is not validated (section 3).
- Synthetic documents are a best case for a single-label document and do not stand for mixed real content.
- The app-style hypotheses use the app's code at one commit and one machine; another CPU or thread count could change a few
  outputs.
- Topic may not meet its target at any useful coverage; that outcome is reported as it is.

## 19. Dated notes (amendments, each written before the number it affects)

### Note 1, 19 November 2026 (the owner's two changes; written before any A7 result)

1. **Where the app-style regeneration runs (changes the "code" line of section 5).** In a **separate git worktree of
   `product/m3-bangla-pathway`, checked out at `262da2331640d3c96be5fae3de761b8a62299387`** (the pushed head) and not "the commit that
   contains section 4". Offline prefix: `UV_OFFLINE=1 UV_NO_SYNC=1 UV_FROZEN=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
   TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1`. The full 40-character commit hash is read from the worktree at the start, must be
   the one above (otherwise the run stops), and is **recorded in every output record** and in the run's metadata. Consequences, stated
   now: that commit does not yet contain the download fix of section 4 (the conversion thread cannot start offline, and the fix
   changes only an environment variable before the model load, so the later commit cannot change a hypothesis); the script is
   `research/m2/a7_regenerate.py` on `research/m2` and takes the worktree path (not a product-branch script as listed in
   section 15); the app code it runs is the worktree's, imported unchanged.
2. **Section 13 (Common Voice transfer diagnostic) becomes optional.** It runs only after all core A7a results (sections 5 to 12)
   exist, and only if time allows. If it is skipped, the report says so; no verdict, threshold or UI rule depends on it.

### The gate between regeneration and calibration (the owner's instruction, 19 November 2026)

Calibration (sections 9 to 12) is **not run until the regeneration is complete and verified**: exactly 5,756 of 5,756 reported
recordings, none missing, none duplicated, none from `asr_dev` or the 8 excluded recordings, every record carrying the commit hash
above. Any other state is a stop condition that is reported. The deterministic fold-model retrain and the frozen-CSV check
(section 6) may run while the regeneration runs; they use no hypothesis of A7's own.

### Note 2, 19 November 2026 (written before any calibration number exists)

1. **Where the calibration analysis lives.** `research/m2/a7_calibrate.py` on `research/m2` (not `scripts/a7_calibrate.py` on the product
   branch as section 15 listed), because it needs the research data and the P3 bootstrap. It imports the app's own
   `nlp.bangla_classifier` **unchanged** from a git worktree of `product/m3-bangla-pathway` at commit
   `559dd952e6813f70e89ed5aa31b40a2b252e2273`, which contains the hooks of sections 4 and 7 (per-seed logits, temperature before the softmax,
   unrounded confidence, abstention decision, the download fix). The hash is checked at the start and recorded in every output.
   The product branch later receives only `calibration.json` and the UI change.
2. **Definitions the code implements (clarifications, not new methodology).**
   - A prediction is **accepted** when its unrounded calibrated confidence is **at least** the threshold. Precision is the share of
     accepted predictions whose label is correct; coverage is accepted divided by all recordings of the folds.
   - A recording with an **empty transcript** (no text) has no confidence: it is not accepted, stays in every coverage denominator,
     and is left out of the log-likelihood fit, ECE and the reliability bins (their number is reported).
   - **Candidate thresholds** are the distinct unrounded confidence values of folds 0 to 2. The chosen threshold is the lowest one with
     precision at least the target and at least 30 accepted predictions (section 11).
   - **Intervals** are 95 % percentile intervals (2.5th and 97.5th percentiles) over 5,000 draws of whole sentence groups (`group_id`),
     seed 20261118, the draws of `p3.draw_counts(n_groups, 5000, 20261118)` for the groups of the evaluated folds of that task. A draw
     with no accepted prediction has no precision and is left out of that interval; the number of such draws is reported.
     **"Reaches the target" uses the lower bound (2.5th percentile) of the precision interval** (section 11).
   - **ECE** uses 10 equal-width bins of the top-label confidence over [1/C, 1], each bin weighted by its recording count; the mean
     negative log-likelihood clips the true-label probability at 1e-12.
   - The **temperature** grid is 1,001 values evenly spaced in log between 0.1 and 10; the minimum mean negative log-likelihood on
     folds 0 to 2 wins, ties (within 1e-12) go to the value closest to 1.
   - **Inputs scored** per task: the app-style hypothesis (primary), and for reference with the same temperature and threshold the
     gold transcript and P2's XLS-R hypothesis, each as a single text.
   - **Shown equals evaluated.** After the numbers are computed, 200 recordings per task are also scored through the app's
     `classify()`; every label must be identical and `confidence_raw` equal to the evaluated value within 1e-9, or A7 stops.
3. The Common Voice transfer diagnostic (section 13) stays optional (note 1) and is not part of this script's core run.

### Note 3, 19 November 2026 (the regeneration has finished; written before any calibration number exists)

**Facts.** The regeneration finished in 15,025 s: 5,756 of 5,756 records, none missing, duplicated or unexpected, one commit hash
(`262da2331640d3c96be5fae3de761b8a62299387`) on every record. Two recordings gave no text. `muse_0792_m2` (3.2 s) has a recorded **app error**
(`RuntimeError: transcription failed: ... Kernel size can't be greater than actual input size`). `muse_0778_m2` (3.0 s) has an **empty
transcript**. A read-only reproduction with the app's own segmenter shows why: both clips are very quiet (RMS −50.2 and −47.9 dBFS after the
app's MP3 step; for 200 other BanglaMUSE recordings the median is −24.0 and the 5th percentile −37.0), so `silencedetect` at −35 dB marks
almost all of each clip as silence and leaves one speech interval of **4 samples** (`muse_0792_m2`: a segment shorter than XLS-R's
minimum input, which its convolutions reject) and **402 samples** (`muse_0778_m2`: decoded to nothing). The merge rule cannot enlarge a
single interval, so a sliver survives as the only segment.

**Decisions.**

1. An app error is **kept as recorded**: A7 measures the app at that commit, and the app is not changed. It is handled exactly like an
   empty transcript: not accepted, kept in every coverage denominator, left out of the temperature fit, the log-likelihood, ECE and the
   reliability bins. Their number and IDs are reported.
2. An error record is accepted by the gate **only if one retry of that recording with the same code and settings gives the same error**
   (a deterministic app failure, not an interruption). The retry and its result are stored in
   `research/outputs/m2/a7/app_hypotheses_confirmed_errors.json`.
3. The gate of note 1 is amended accordingly: 5,756 of 5,756, none missing, duplicated or unexpected, one commit hash on every record, and every
   error record confirmed by a retry. Any unconfirmed error is a stop condition.
4. The segmentation defect is **reported, not fixed**: a speech interval shorter than the model's minimum input crashes the decoder, and a
   fixed −35 dB threshold reduces very quiet audio to a sliver or to nothing. Changing the segmentation is outside A7a (owner's instruction). It is
   evidence for A7b (a loudness-relative threshold and a minimum segment length are candidates) and for the product (a guard against segments
   shorter than the model can take).
