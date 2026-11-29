# Stage C pre-registration (skeleton)

Status: **skeleton, not frozen.** Values marked "TBD (owner)" wait for an owner decision.
Values marked "provisional" follow the plan's proposal and are not yet approved.
This file must be completed and committed **before C3** (the first baseline run). Every change
after that is an amendment, logged in section 12 with its date and reason, made before the
affected result is seen.

Source of truth: Stage C plan v3, 27 Nov 2026 (sections 2, 3, 4 and 7).
Taxonomy: [taxonomy_v1.yaml](taxonomy_v1.yaml) `1.0-draft`. Guide: [annotation_guide_v1.md](annotation_guide_v1.md).

## 1. Decisions this file depends on

| Id | Decision | Value |
|---|---|---|
| D1 | Topic list | 16 topics + Other (owner) |
| D2 | Topic/format split; format model deferred | Provisional (plan proposal) |
| D4 | Sentiment definition | Expressed opinion, video level (owner). Annotated in the pilot (owner, 2026-11-27); inclusion in C2 decided after the pilot |
| D6 | N_dev and N_test per language | TBD (owner) |
| D7 | Item length | Provisional: fixed excerpts of up to 5 minutes |
| D8 | Pilot gate | Provisional: positive agreement >= 0.70 and kappa >= 0.60 per topic label. Format and sentiment agreement are reported, not gated (owner, 2026-11-27) |
| D9 | Non-inferiority margin m | TBD (owner) |
| D11 | Commercial use | Commercial-safe (owner). A licence clearly stated by the dataset (e.g. CC BY 4.0, CC BY-SA 4.0) counts as clear for training shipped models, with attribution. Missing, "other", conflicting or unreleased = research-only. Per-source verdicts: [sources.md](sources.md) |
| D12 | Incompatibility list | TBD (owner) |
| D13 | Per-language evidence rule | TBD (owner); see section 4 |

Other owner decisions of 2026-11-27 that this file applies: the Labour split in the taxonomy
(workers' rights to Society, job market to Economy, career advice to Education); the chunk
overlap S = W/4 (section 6); Other excluded from the evaluable-label count and from macro-F1
(sections 3 and 4); the bootstrap settings (section 3).

## 2. Candidates (only these are scored on test)

All on identical splits:

1. Prior-only: always predict the most frequent label set (floor).
2. Legacy NB, scored only on English items whose gold label maps to one of its 5 classes.
3. TF-IDF (word + char n-grams) + one-vs-rest logistic regression. **This is the comparator.**
4. Char-CNN (existing architecture, retrained on the new labels).
5. multilingual-e5-small, frozen, + linear or MLP heads (primary candidate).
6. bangla-embed-e5-small-banglish, frozen, + heads (challenger; licence to be checked first).

Any change after test scoring creates a new candidate, and every scored candidate is reported.

## 3. Endpoints

**Product primary endpoint.** Video-level topic macro-F1 on the locked test set, ASR condition,
Tier A items, computed separately per language. Each language gets its own decision.

**Macro-F1 is over the evaluable labels among the 16 topics. Other is not part of it.** Other's
precision and recall are reported separately, with its support. Other is exclusive, so for an
item whose gold label is Other no other topic is positive, and a prediction of Other
counts only in Other's own precision and recall.

**Research primary endpoint (R1, R2).** Paired drop in macro-F1 from the gold condition
(reference transcript) to the ASR condition on the same Tier A test items, per language and per
model family. Reported only for languages that pass section 4; others are exploratory.

**Secondary endpoints.** Precision@1 of the primary topic; mean average precision; per-label
precision, recall, F1 and support; post-calibration ECE; gold-condition macro-F1; Tier B results
(reported separately, never pooled); research secondaries: drop by WER band, per-label drop,
drop in Precision@1.

**Reported, not optimised.** Micro-F1, Hamming loss, subset accuracy.

**Intervals.** 95% cluster bootstrap, resampling channels (or speakers for A5), never items,
for every endpoint. **2,000 resamples, seed 20261127** (owner, 2026-11-27). Percentile
intervals; the same seed and resamples for every candidate, so paired comparisons use identical
resamples.

Both primary endpoints are computed in the single post-freeze test scoring. The research
analysis adds no extra test-set looks.

## 4. Per-language support rule (D13)

Checked before the adoption rule is read for a language.

| Parameter | Value |
|---|---|
| m_lang: minimum test positives for a label to be evaluable in a language | TBD (owner); plan proposal 10 |
| Minimum number of evaluable labels, **out of the 16 topics (Other excluded)** | TBD (owner); plan proposal 12 of 16 |
| Maximum width of the 95% interval of the macro-F1 difference | TBD (owner); no proposal in plan |

- A label below m_lang is shown as "not evaluable", never as a number.
- A language's macro-F1 is over its evaluable labels among the 16 only, and the label count is
  printed with it. Other is not counted among the 16 and is not part of macro-F1 (owner,
  2026-11-27). Its precision, recall and support are reported separately.
- A language that fails the rule gets **insufficient evidence** automatically, whatever its point
  estimate, and keeps its current status (legacy for English, Experimental CNN for Bangla).
  Code-mixed results are exploratory (A5 rule: at least 12 verified clips).
- A pooled result never stands in for a language-specific decision.

## 5. Adoption rule (three outcomes, per language)

Delta = macro-F1(candidate) - macro-F1(TF-IDF + LR comparator), paired, same test items.

| 95% interval of Delta | Meaning | Action |
|---|---|---|
| Entirely above 0 | Evidence the candidate is better | Eligible to adopt, subject to the checks below |
| Entirely below 0 | Evidence the candidate is worse | Reject for that language; keep the comparator |
| Includes 0 | Insufficient evidence (not proof of equality) | Not adopted as Supported. May ship as Experimental only if the lower bound is above -m (D9: **TBD (owner)**) and it adds something the comparator lacks (e.g. Bangla coverage, multi-label output). Otherwise keep the comparator and collect more test data |

Additional checks for adoption:

1. On English items whose labels map to the legacy 5 classes, the candidate is not worse than
   legacy NB (same three-outcome reading).
2. Post-calibration ECE is no worse than uncalibrated, per language.
3. It passes the C6 resource check on the 8 GB laptop (criteria fixed before measuring).

## 6. Chunker (gold and ASR use the same one)

- Normalise with the same frozen normaliser; tokenise with the encoder's tokenizer.
- Fixed windows of W tokens with overlap S, ignoring punctuation, sentence ends and ASR-segment
  boundaries. Prefix inputs as the model card requires (`query:` or `passage:`).
- **S = W/4, fixed** (owner, 2026-11-27): S is not tuned.
- Candidate W: 128, 256, 512 (within the encoder's input limit; 512 for e5, to be verified on
  the model card in C4). So the only candidate (W, S) pairs are (128, 32), (256, 64) and (512, 128).
  If the encoder's input limit is below 512 once special tokens and the prefix are counted, W is
  capped so that the window plus prefix fits.
- Only W is chosen, on dev only, using gold and ASR dev items together, and frozen before test.

## 7. Aggregation to one prediction per item

- **E1:** token-length-weighted mean of chunk embeddings, then the heads. Public training
  documents go through the same chunk-and-mean step.
- **E2:** heads on each chunk, then the token-length-weighted mean of chunk probabilities.

Chosen on the C2 dev set with the product primary endpoint, at video level, and frozen before
test. Also reported by item-length bucket. Chunk-level outputs are never evaluated or shown.

## 8. Training objectives (compared on dev in C4)

| Id | Objective | Role |
|---|---|---|
| A | Assume-negative one-vs-rest (all unknowns = 0) | Baseline / ablation |
| B | Masked binary loss (unknowns ignored) | Ablation |
| C | Source-specific softmax heads mapped into the taxonomy | Candidate for the primary topic |
| D | Primary softmax head + separate multi-label secondary head trained only on items with reliable negatives | Recommended v1 candidate |
| E | Positive-unlabelled learning with per-label class priors | Not in v1 |

Objective D is trained with and without the incompatibility list (D12: **TBD (owner)**); the
list is kept only if it helps on dev. Constrained negatives may be down-weighted (weight tuned
on dev). Pairs that co-occur in pilot or dev labels above a pre-set rate (TBD, part of D12) are removed.

## 9. Thresholds, abstention and calibration

- Per-label thresholds tuned on dev to maximise per-label F1; global fallback for labels with
  fewer than about 10 dev positives.
- "Not sure" when no label passes its threshold.
- Temperature or Platt scaling fitted on dev only, per label; ECE, Brier score and reliability
  diagrams reported per language, before and after scaling.

## 10. Data sizes and splits

- N_dev and N_test per language: **TBD (owner), D6**, from the workload formula after the pilot.
- Splits grouped by channel (by speaker for A5); GroupKFold on channel where CV is used.
- The test split is frozen and hashed before any model sees it.
- Pilot items never enter test.
- **Pilot videos are pilot/dev data only (amendment A1, 2026-11-30).** A video used in the pilot (any `item_id` in
  `pilot_items.csv`, annotated or not) never enters the C2 test set, in any language, even if the pilot guide
  later changes. The C2 test set is drawn only **after the annotation guide is frozen** (guide version and
  commit hash recorded in FREEZE.md before the draw). `make_splits.check_no_pilot_in_test` enforces the first
  part: it fails the run if any pilot `item_id` is in the test split, and `make_splits` calls it whenever
  `research/data/stage_c/pilot/pilot_items.csv` exists.

## 11. Freeze list (FREEZE.md, with commit hash, before the test set opens)

- model family
- training objective (A-E)
- aggregation (E1 or E2)
- chunker window W (S = W/4 is fixed; plan section 3)
- per-label thresholds
- calibration parameters
- abstention rule
- taxonomy version
- data manifest hash

## 12. Amendment log

| Date | Change | Reason | Seen any test result? |
|---|---|---|---|
| 2026-11-30 | Section 10: pilot videos are pilot/dev only and never enter the C2 test set; the test set is drawn only after the annotation guide is frozen; `make_splits.check_no_pilot_in_test` added | Owner request; closes the leakage path between guide tuning on the pilot and the test set | No (no C2 test set exists yet; no C2 test result seen) |
| | | | |
