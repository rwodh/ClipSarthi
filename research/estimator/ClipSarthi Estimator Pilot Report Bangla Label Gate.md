# ClipSarthi Estimator Pilot Report: Bangla Label Gate

Neural Networks Lab (0612-CSE-4312) · FLEURS bn\_in pilot results and recommendation · 16 October 2026

## Gate result

The Bangla label gate fails. Under the plan we agreed, the recommendation is to move to fallback F1 and not build a full Bangla dataset. Nothing was downloaded, and nothing beyond the pilot files was changed.

## 1. Cached split and audit

- **Size:** 920 clips, 791 MB, 3.43 hours of audio, in a single row group.
- **Schema:** 10 columns, with `audio` stored as `struct<bytes, path>`.
- **References:** none are empty. 51 rows differ between my normalization of the raw reference and FLEURS's `transcription` field. This has not been investigated.
- **Clip length:** median 12.8 s, max 34.6 s. References have a median of 18 words.
- **Code-switch content:** 50 references contain Latin letters and 123 contain digits.
- **Gender:** all 920 rows have `gender=0`, so the field is uninformative.

## 2. Pilot runtime

- **Per clip:** mean 13.2 s, median 4.6 s, max 33.2 s. The whole pilot took about 4.4 minutes.
- **Slow clips:** 7 of 20 clips took 24 to 33 s and account for about 80% of the time. Five of them (rows 1, 3, 9, 11, 14) are clips that earlier looked fallback-affected. That is consistent with fallback but not logged, so it is an inference.
- **Projected full split:** 3.36 h mean-based, 1.18 h median-based. Plan on the mean-based figure.
- **Language ID:** Whisper detected `bn` for 20/20 clips, yet the output scripts were 17 Latin, 2 Arabic, 1 other and 0 Bengali. So production auto-detect is not the cause.
- **Overlap with earlier work:** rows 0 to 14 are the same clips as the earlier feasibility run, so only rows 15 to 19 are new evidence.

## 3. Label counts (n=20)

Reliable means CER at or below the threshold.

- **CER ≤ 0.20:** 0 reliable (0%), 20 unreliable (100%)
- **CER ≤ 0.30:** 0 reliable (0%), 20 unreliable (100%)
- **CER ≤ 0.40:** 0 reliable (0%), 20 unreliable (100%)
- **CER ≤ 0.50:** 0 reliable (0%), 20 unreliable (100%)

The counts are identical for raw and normalized CER. Normalized CER ranges from 0.886 to 1.615, with a median of 0.971. A threshold near 0.9 would be needed to get even one positive, and that would not mean "reliable".

## 4. Leakage risks

- **Group structure:** `id` identifies the sentence, giving 349 sentence groups. 328 of them have 2 to 3 recordings, so 97.7% of clips share a sentence with another clip.
- **Required split:** a group split is mandatory. A row-level split would leak almost everything.
- **Split sizes:** a 70/15/15 group split gives roughly 640/140/140 clips (my estimate).
- **Speaker leakage:** there is no speaker ID and gender is uninformative, so speaker leakage cannot be controlled. It must be disclosed.

## 5. Pilot to full-construction criteria

- **Integrity: pass.** 20 rows were written, and the rerun reports "to do=0".
- **Harness equivalence: pass.** 6 of 6 stable clips match exactly and 8 of 8 references match. The two mismatches (rows 1 and 3) are slow, fallback-suspect clips.
- **Budget (about 3 h or less): marginal.** 3.36 h mean-based. It would need N capped or an overnight run, and it is moot for Bangla.
- **Label viability: fail.** 0 of 20 reliable at every threshold, on both CER variants.

## 6. F1 feasibility (English FLEURS)

### Data

- FLEURS `en_us` test is 402 MB, about 15 minutes at the measured \~442 KiB/s (an estimate). Validation adds 237 MB, about 9 minutes.
- The current repo path has not been confirmed, so verify it before downloading.

### Proposed sequence

1. A small parameterization of the research scripts for config and path.
2. Download English test only.
3. Audit it and run a 20-clip English pilot.
4. Add validation only if English test is too small or too imbalanced.
5. For the Bangla zero-shot check, use about 150 to 200 one-clip-per-sentence Bangla clips, roughly 35 to 45 minutes at the pilot mean.

### Gate

The minority class must be at least 15% at some CER threshold from {0.05, 0.10, 0.20, 0.30}. This is a proposed threshold.

### Evaluation limitations

- English test alone may be small and mostly "reliable", so use GroupKFold with bootstrap confidence intervals.
- Features must be language-agnostic: confidence, compression ratio, fallback temperature, duration, script and repetition ratios, not text n-grams.
- The zero-shot Bangla check gives only the share flagged unreliable. There is no reliable class, so no precision or F1.
- "Non-Bengali script implies unreliable" is a trivial rule that would already flag all Bangla clips. Include it as a baseline and do not oversell the estimator.
- This is a disclosed deviation from the proposal's Bangla framing, and the evidence covers Whisper `base` on FLEURS only.

### Side note

`uv add jiwer` reported no changes. Confirm it is declared with `Select-String -Path pyproject.toml -Pattern jiwer`.

## Decision needed

Approve F1 Step A: the small script parameterization, the path check, the English test download (402 MB) and the 20-clip English pilot. No work proceeds until this is approved.
