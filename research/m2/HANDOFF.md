# M2 handoff: start here

Last updated 23 November 2026 (A7a product side done, sections 1, 6g and 8; the rest of this paragraph dates from 17 November), at the end of **week 1 of the full P2 run**: decoding confirmed on
`asr_dev`, whisper-base, whisper-large-v3-turbo, XLS-R and BanglaASR decoded on the whole reported test
set and scored, then **approved by the owner**; week 2 (whisper-large-v3) was approved to run after the quota reset on
2026-11-21 00:00 UTC, and the owner then **moved the start to 17 November** (decision 18). Before that: the
50-clip pilot (17 November) and normaliser v1.0.2 plus the gold gate (15 November). A new session
starts from this file. Read it, then `PHASE_C_SPEC.md`, `README.md` and
`../outputs/m2/p1/model_contamination.md`.

## 1. Current phase

| Step | State |
| --- | --- |
| P0 Kaggle setup | **Done (17 November).** CLI `kaggle` 2.2.5 as an isolated `uv tool` (with `six` added; not in `pyproject.toml` or `uv.lock`), token in place, username `rwoddh`, round trip proven. Facts learned: README, "Running notebook 02" |
| P1 data freeze | Done and committed. Manifest, folds, leakage check, repair log, contamination table. Spot-check: **all 20 OK** (`../outputs/m2/p1/spotcheck_log.md`) |
| Normaliser v1.0.2 (public track) | Frozen. Replaced v1.0.0 by amendments 1 and 2, before any model run |
| Gold gate | **Passed** on v1.0.2, both classifiers, all four sets. Computed with the 8 over-30 s recordings included (section 6b) |
| Notebook 01 on Kaggle | **Done (17 November).** `manifest_sha256` identical to the freeze; 6,133 of 6,133 recordings materialised; folds re-derived and matching |
| Pilot code | Written, tested locally and on Kaggle. Section 6a |
| P2 50-clip pilot | Done (17 November), reviewed and approved by the owner the same day. 450 results, none missing or duplicated. `../outputs/m2/p2_pilot/` |
| P2 decoding confirmation | **Done (17 November).** 319 `asr_dev` recordings x 8 model/config pairs, 2,552 of 2,552, none missing or duplicated. No choice reversed; turbo and BanglaASR became greedy by the interval rule. Section 6c |
| **P2 full run, week 1** | **Done, scored and approved by the owner (17 November).** whisper-base, turbo, XLS-R, BanglaASR on the reported test set (5,756 recordings each), all verified. `../outputs/m2/p2_full/WEEK1_REPORT.md`. Quota used 7.03 h (notebook wall clock 6.33 h) against 7.45 h estimated (section 6c) |
| P2 full run, week 2 | **Done (17 and 18 November), scored, waiting for the owner's review; pushed in `e9632b9` (before that review).** whisper-large-v3 beam5 as two gated kernels: `t5_lv3_banglamuse` (3,752 records, 4.44 h) and `t5_lv3_sib` (2,004 records, 6.85 h wall clock, 6.846 h notebook). Both verified (no missing, duplicate, unexpected or empty record; environment identical to the pilot and all week-1 kernels; quota flat afterwards). Scored: `../outputs/m2/p2_full/week2/WEEK2_REPORT.md`, and all five systems in `full/FULL_RUN_REPORT.md`. BanglaMUSE replication check **within tolerance** (0.689 against the published 0.687). Section 6e |
| Gold side of P3 without the 8 long recordings | **Done (17 November).** `../outputs/m2/gold_gate/excluding_over_30s/`; gate unchanged, predictions identical (section 6b) |
| Normaliser v1.1.0 (custom track) | Specified in `PHASE_C_SPEC.md` section 3; not implemented, not frozen |
| P3 specification | **Frozen at `3a7394c`** (17 November, with amendment 1: training-data overlap). `P3_SPEC.md` |
| **P3, final, all five systems** | **Done, CPU (18 November): char, word and CNN, whisper-large-v3 added and rho computed; 527 s.** `python -m research.m2.p3 --systems all`. The week-1 numbers are unchanged (section 6e). Outputs `../outputs/m2/p3/` (`P3_REPORT.md`, final). **Waiting for the owner's review.** The exploratory X2 run (amendment 3) is in `../outputs/m2/p3/x2_cap60/`, not part of the report |
| **A6, ASR model for the app** | **Measured (18 November); waiting for the owner's review; not pushed.** Criteria fixed before measuring (`A6_DECISION.md`, `ded1c62`) and amended once, before any result was read, so that criterion 3 may pass from the model's timestamps or from one fixed FFmpeg `silencedetect` step (section 8 of that file, `c9333d3`). **Outcome: XLS-R 300m Bengali passes all five criteria (timestamp source: the model's own CTC word offsets); BanglaASR fails criterion 2 (real-time factor 2.2 and 2.7 on CPU) and so criterion 5.** Section 6f. No app code changed |
| **A7a, confidence and abstention for the Bangla CNNs** | **Done and approved by the owner (23 November); pushed 23 November (research and product branches).** Results of 19 November. `A7_CALIBRATION.md` (frozen before any result; notes 1 to 3). App-style XLS-R hypotheses regenerated for 5,756 of 5,756 recordings with the app at `262da23`; the P3 fold models were retrained and reproduce every frozen P3 row (34,536 of 34,536). **Both tasks: target not confirmed.** Sentiment precision 0.904 [0.876, 0.930] at 93.8 % coverage (target 0.90); topic 0.759 [0.690, 0.825] at 31.9 % coverage (target 0.70). Thresholds validated for the P3 fold models only; transfer to the app models unvalidated; real video unmeasured. Section 6g. **Product side done (23 November), commit `d003548` on `product/m3-bangla-pathway`:** `calibration.json` for both CNNs, the UI (one plain sentence, "Not sure", topic in a collapsed Experimental section, details collapsed), the minimum segment guard, the "Wrong language?" hint, the 1.26 GB cache snapshot deleted. A7b (segmentation) not started |
| **Experimental CNN app models** | **Trained (18 November), not wired into the app.** `models/experimental/cnn_banglamuse/` (CC BY 4.0) and `cnn_sib_fleurs_bn/` (CC BY-SA 4.0): three seeds each, each `.pt` about 140 kB, README labelled Experimental. `python -m research.m2.p3_app` |

Scope: topic classification (SIB-Fleurs) and sentiment (BanglaMUSE) on
reference versus ASR transcripts. Summarisation is out of M2. The custom
dataset is a separate track (WER, CER, script share only), never mixed with
public results.

## 2. Frozen versions and hashes

All hashes are SHA-256. Frozen files are hashed with line endings normalised to
LF; `python -m research.m2.freeze_record` checks them and a unit test fails if
they change.

| Item | Version | SHA-256 |
| --- | --- | --- |
| Normaliser `research/m2/m2_common.py` | 1.0.2 | `819d2cfad3121577d772675972ab272094d2716af26d40ed9012a6ffb991a62a` |
| Number parser `research/m2/m2_numparse.py` | 1.0.2 | `fd16cb4780be8125b9ee06fb13d6ff27c677ea267f57149c05e71a1bec1f492d` |
| Numeral test list `research/m2/tests/numeral_cases.tsv` (152 cases) | 1.0.2 | `f4941864ab17aa3ae847947dfb9f3e0d1afcdeb9182f525896f8e4d04f7b2295` |
| `research/outputs/m2/p1/manifest.csv` (6,133 recordings) | P1 | `125709ed3cc514d49a4f22d74c2ff9d9eb940934cb81caa2971046379ce97b71` |
| `research/outputs/m2/p1/folds.csv` | P1 | `6d818bc936ed97339f394a166d46a6e3f15bed8765b0bce7a98e2c4f33a52a40` |
| `research/outputs/m2/p1/folds_neardup_sensitivity.csv` | P1 | `c74f73f612894246427533e6524b3bb120856f35909b0cb79d4146aa23800f20` |
| BanglaMUSE archive (Mendeley `5yb4jjzrx3` v1, git-ignored) | source | `8d7ed63385ad1458f45078d10c1145e9a78221d92b98728a198123764477fee6` |
| SIB-Fleurs `WueNLP/sib-fleurs` `ben_Beng` | source | revision `cca3194c3b179faec8b67a05d1a8d4ab47390e7a` |

v1.0.0 (frozen 2026-11-15T14:45:08Z) and v1.0.1 (frozen 2026-11-15T16:50:01Z) are
kept with their hashes in the `amendments` list of `FREEZE_RECORD.json`.
v1.0.2 was frozen 2026-11-15T16:57:18Z.

Amendment 1 (owner's decision): apostrophes are deleted instead of becoming a
space; a fused counting suffix stays in the number token (`NUM:14|টি`);
standalone নয় and লক্ষ in the references are counted in
`../outputs/m2/p1/number_audit.json`. Effect: SIB-Fleurs converted spans
528 → 531, unchanged spans 189; gold-gate char predictions unchanged (0 of
10,129 differ); manifest and folds byte-identical.

Amendment 2 (owner's decision): লক্ষ is parsed as lakh with the same rule as লাখ,
that is, only after a number (`কুড়ি লক্ষ` → `NUM:2000000`); on its own
(`লক্ষ করা`, "to notice") it stays as written and is logged as `bare_multiplier`,
like a bare লাখ. নয় stays unchanged. Effect on SIB-Fleurs: converted spans stay
531, unchanged spans 189 → 190 (`লক্ষ লক্ষ`); gold-gate predictions unchanged for
both classifiers (0 of 10,129 differ); manifest and folds byte-identical. Note for
reports: a bare লক্ষ ("to notice") counts in the unchanged-span log, so that count is
slightly higher than a count of real numbers.

## 3. Commits on `research/m2` (remote `origin` = private GitHub repo `rwodh/clipsarthi`; first push 17 November 2026; push rule in section 9)

| Commit | What |
| --- | --- |
| `13eadc1` | P1 data freeze as first reviewed (manifest, folds, repair log, draft normaliser) |
| `18f7803` | Normaliser v1.0.0 frozen; P1 review corrections |
| `3c8da1d` | Normaliser v1.0.1 (amendment 1); gold gate with char and word classifiers; number audit |
| `f9fccc1` | `HANDOFF.md`, README status |
| `6e4f705` | Normaliser v1.0.2 (amendment 2); handoff update for P3 and the pilot defaults |
| `f1106a0` | Hash of v1.0.2 recorded in the handoff |
| `1d4b106` | 17 November: pilot code (`pilot.py`, `pilot_asr.py`, notebook 02, `pilot_clips.csv`), tests, README and handoff |
| `572f3e4` | 17 November: notebook 01 and the 50-clip pilot on Kaggle, pilot results, review note |
| `a698b81` | 17 November: full-run code (`fullrun.py`, `fullrun_local.py`, notebook 03), tests, gold gate without the 8 long recordings |
| `11326f2` | 17 November: confirmation rule with the owner's interval addition, committed before the confirmation run finished |
| `71b9b1a` | 17 November: confirmation run outputs and the decoding decision |
| `0a4124c` | `.gitignore`: `*.pkl` ignored except the two shipped app models (pushed 17 November) |
| `d534b23` | 17 November: week-1 test runs, scoring, `WEEK1_REPORT.md`, handoff |
| `20284be` | 17 November: owner's week-1 decisions in this handoff (pushed) |
| `3a7394c` | 17 November: P3 specification frozen (the earlier draft is `7634bbd`) |
| `5eac514` | 17 November: `p3.py`, tests, P3 week-1 outputs (char and word), handoff (pushed) |
| `2b46c6f` | 17 November: week 2 date change (decision 18) |
| `4da03c0` | 17 November: P3 amendment 2 draft (character-level CNN) |
| `bc8df01` | 18 November: **P3 amendment 2 frozen** with the owner's three conditions; quota line corrected |
| `18a7304` | 18 November: amendment 2 implemented and run; experimental app models (local only) |
| `f3ce2ac` | 18 November: week 2 BanglaMUSE kernel verified; SIB-Fleurs kernel started (local only) |
| `4aa9125` | 18 November: **P3 amendment 3** (post-hoc, CNN cap 60, exploratory) written before the run (local only) |
| `99db8c9` | 18 November: `p3_x2.py`, its tests, `x2_cap60/` outputs (local only) |
| `e9632b9` | 18 November: week-2 SIB-Fleurs output, week-2 and full scoring, final P3 on all five systems (**pushed**) |
| `ded1c62`, `c9333d3` | 18 November: A6 criteria fixed before measuring; A6 amendment 1 (local only) |
| `f7355fd` | 18 November: A6 measured (**pushed**) |
| see `git log` | 19 November: A7 spec and notes 1 to 3, `a7_regenerate.py`, `a7_export.py`, `a7_calibrate.py`, tests, A7a outputs, handoff (**pushed 23 November**); product `559dd95` (hooks, download fix) and `d003548` (calibration.json, UI, segment guard, language hint) on `product/m3-bangla-pathway` (**pushed 23 November**) |

The branch was created from `research/h02-asr-bench`. **No merges without the
owner's approval.** Pushing follows the rule in section 9.

## 4. Results so far

Gold gate (`../outputs/m2/gold_gate/GOLD_GATE.md`), normaliser v1.0.2, strict
view as input, `asr_dev` excluded, 10,000 sentence-group bootstrap draws.
Gate rule: lower bound of gold macro-F1 CI above upper bound of majority-class
accuracy CI. The char classifier decides the gate; the word classifier is
secondary with the same rule. Both are kept for P3.

| Set | Recordings | Char macro-F1 [95% CI] | Word macro-F1 [95% CI] | Majority accuracy [95% CI] |
| --- | --- | --- | --- | --- |
| BanglaMUSE, published grouping | 3,752 | 0.938 [0.922, 0.953] | 0.881 [0.860, 0.902] | 0.501 [0.468, 0.533] |
| BanglaMUSE, near-duplicates merged | 3,752 | 0.918 [0.899, 0.936] | 0.867 [0.843, 0.889] | 0.498 [0.465, 0.531] |
| SIB-Fleurs, full | 2,012 | 0.699 [0.662, 0.732] | 0.514 [0.476, 0.549] | 0.264 [0.234, 0.294] |
| SIB-Fleurs, clean subset (FLEURS dev+test) | 610 | 0.713 [0.642, 0.773] | 0.502 [0.422, 0.569] | 0.295 [0.234, 0.356] |

Without the 8 over-30 s recordings (`../outputs/m2/gold_gate/excluding_over_30s/`, run 17 November): the gate still passes for both
classifiers on every set, and the 10,129 predictions are identical. BanglaMUSE is unchanged. SIB-Fleurs full 2,012 to 2,004 recordings,
char 0.699 to 0.698 [0.663, 0.731], word 0.514 to 0.513 [0.474, 0.548]; clean subset 610 to 606, char 0.713 to 0.714, word 0.502 to 0.501.
P3 uses this version.

Weak class: SIB-Fleurs "entertainment" has gold F1 0.46 (char) and 0.16 (word)
on the full set. An ASR-induced drop cannot be measured well for a class that
is already near the floor on gold text; P3 must report per class and say so.

## 5. Open decisions and blockers

Blockers: **none for the pilot (closed 17 November)**: token in place, username `rwoddh`, GPU quota 30 h per week
(`kaggle quota` shows used, remaining and the refresh date; 1.32 h used and 28.68 h remaining at 04:46 UTC on
17 November, refresh 2026-11-21 00:00 UTC), spot-check all 20 OK.

**Decisions of 17 November 2026 (owner's):**

1. `beam5` stays alongside `greedy` for the Whisper-family models in the pilot.
2. Whisper decoding is **forced** to `language="bn"`, `task="transcribe"` for all research runs; stated in the pilot report and verified by a decoder-prompt probe.
3. **Full run: the 8 SIB-Fleurs recordings longer than 30 s are excluded from every condition and every system** (list in section 6b).
4. The pilot report also shows the 5 clean (non-FLEURS-train) SIB-Fleurs clips separately (`sib_fleurs_clean`).
5. Use a single T4 unless two are justified (not justified: peak VRAM is at most 4.73 GB; the notebook pins `CUDA_VISIBLE_DEVICES=0`).

**Decisions of 17 November 2026, later in the day (owner's):**

6. The pilot decoding proposal was approved subject to a confirmation run on the other 319 `asr_dev` recordings. Added before any result was seen:
   beam5 is kept only if the 95 % interval of beam5 minus greedy strict WER (sentence-group bootstrap) is entirely below zero; otherwise greedy.
   A significant result against the proposal stops the run. Result in section 6c.
7. Per-model kernels approved; whisper-large-v3 split by dataset.
8. The gold side of P3 excludes the 8 long recordings (done, section 6b).
9. Every run records Python, torch, transformers and the other key libraries plus the Kaggle image digest; any change between kernels is flagged (none so far).
10. Quota schedule: week 1 until the reset on 2026-11-21 00:00 UTC (confirmation, then the four test kernels); week 2 after it (whisper-large-v3 beam5, split by dataset).
    Before each kernel `fullrun_local quota-gate <tag>` must say go (remaining hours above the estimate plus 1 h). No GPU session is left running.
11. **Empty hypotheses are scored as full deletions, never dropped** (the frozen scorer already does this; a test pins it).
12. Approved through `t2_turbo`; `t3_xlsr` and `t4_banglaasr` then ran as planned. `t3_xlsr` ended `CANCEL_ACKNOWLEDGED` after its decode had finished,
    probably because the owner stopped sessions from the Kaggle panel; its results were complete and verified, so it was kept, not rerun.

**Decisions of 17 November 2026, after the week-1 review (owner's):**

13. Week 1 approved.
14. **No beam5 run for whisper-large-v3-turbo. Recorded as a limitation** (section 6c): turbo is greedy by the interval rule although its point estimate favoured beam5
    (about 10 WER points in both the 319 and the 369 figures, interval just including zero), and greedy turbo scores about 100 % WER. Any statement about turbo in P3 must carry this.
15. **whisper-base stays in P3 as a separate failure-floor row. Pre-set rule (made before any P3 result):** whisper-base is reported in its own row, labelled as a failure floor
    (no Bengali script under forced `bn`, WER above 200 %); it is **excluded from every fit of downstream degradation against WER** (any WER-versus-downstream regression, correlation or plot trend)
    and from any model ranking or average over ASR systems. It may appear only as the floor line in tables and figures. Its inclusion or exclusion is not revisited after seeing P3 numbers.
16. The `t1_base` quota gap (+0.68 h) is **closed as a likely Kaggle editor session of the owner**; no action. The pilot's 0.64 h is read the same way.
17. **Week 2 approved** for after 2026-11-21 00:00 UTC: two gated kernels, `t5_lv3_banglamuse` then `t5_lv3_sib`, one at a time. The SIB-Fleurs estimate and cap were checked against the Kaggle
    session limit (section 6c).

18. **Date change (owner's, 17 November 2026, after the P3 week-1 approval):** week 2 starts **now**, not after the reset on 2026-11-21 00:00 UTC. Reason: the quota left
    (21.65 h) is enough, since the two kernels are estimated at 11.74 h together. The deadline for the week-2 results is 22 November. Nothing else about week 2 changes: the same
    two kernels, one at a time, each gated (remaining hours above its estimate plus 1 h), each verified exactly as in week 1. Week-2 outputs are not pushed until the owner approves.
    **Quota rule (corrected 18 November):** Kaggle resets the quota to the full 30 h every week and unused hours do not carry over. Running week 2 now therefore does not reduce
    next week's quota, and the 21.65 h that were left would have been lost at the reset on 2026-11-21 00:00 UTC.
19. P3 week 1 approved (17 November) and pushed (`5eac514`).
20. **P3 amendment 2 approved and frozen (18 November 2026, `bc8df01`; implemented and run the same day):** a character-level CNN as a third downstream classifier, trained from scratch (`P3_SPEC.md` section 10), with three
    conditions: (a) the torch already installed, no new dependency, stop if it is missing; (b) a push-rule exception for `models/experimental/cnn_*/*.pt`, each under 1 MB (section 9 of
    this file); (c) the SIB-Fleurs CNN is released under CC BY-SA 4.0 and the BanglaMUSE CNN under CC BY 4.0, with both datasets credited in each model's README. The app models are
    trained after the CNN P3 run and are labelled Experimental. No app code changes.

21. **Week-2 BanglaMUSE kernel and the CNN results approved (18 November 2026); P3 amendment 3 added (`4aa9125`, post-hoc, after seeing CNN results).** The amendment-2 CNN (cap 30) stays primary and unchanged. One
    exploratory run with the epoch cap raised to 60 (patience 5 and everything else identical), both datasets, written into `P3_SPEC.md` section 11 before it ran and reported only in its own table
    (`../outputs/m2/p3/x2_cap60/`), never in the conclusions. The app models are not changed. Then the SIB-Fleurs kernel continues as planned.

**Waiting for the owner:** nothing open for week 1. Week 2 results come back for review; the P3 rows for whisper-large-v3 are added after that, under the same spec.

Open decisions:

5. *(Closed.)* লক্ষ: decided, amendment 2 (v1.0.2).
6. *(Closed.)* নয়: 24 standalone in SIB-Fleurs, 22 mean "is not" and 2 mean nine
   (`নয় সদস্যের`, `নয় মাইল`); left unconverted as approved.
7. **Held models.** `bengaliAI/tugstugi_bengaliai-asr_whisper-medium` (empty
   model card) and the gated ai4bharat models stay out until their training
   data is confirmed.
8. **Quota.** If the GPU quota is short, `openai/whisper-large-v3` is dropped first (owner's rule).

## 6. P2 50-clip pilot: approved specification

The owner approved the pilot on 15 November 2026, to run in a new session once the
Kaggle token is in place. **Do not start the full P2 run.**

Owner's requirements:

- **Clips:** 50, drawn **only from `asr_dev` groups**, from both datasets.
- **Models, in order:** `openai/whisper-base`, `openai/whisper-large-v3-turbo`,
  `arijitx/wav2vec2-xls-r-300m-bengali` (no language model),
  `bangla-speech-processing/BanglaASR`, `openai/whisper-large-v3`.
- **Report per model:** seconds per clip, peak VRAM, script share of the output,
  WER and CER in **both views** (primary and strict).
- **Resumability:** confirm that the resumable JSONL output survives an
  interrupted run (interrupt on purpose, resume, check that no clip is missing
  or duplicated).
- **Decoding settings** are chosen on `asr_dev` only.
- **Stop for the owner's review** before the full run.

Pilot defaults (proposed by the implementer, **accepted by the owner on 15 November 2026**;
state them in the pilot report):

- **Draw:** 25 recordings per dataset, one per sentence group, ranked by
  `freeze.stable_hash("clipsarthi-m2-p2-pilot-v1", recording_id)`, spread over
  speakers as evenly as possible. Include at least one BanglaMUSE Ogg/Opus file
  (speaker f1) so the second decoding path is exercised. `asr_dev` holds 244
  BanglaMUSE and 125 SIB-Fleurs recordings in 60 groups each.
- **Scoring:** with the frozen `m2_common.pooled_error_rates` only. Primary CER is
  code points; grapheme CER is reported as secondary. Report the number-parser
  log (converted and unchanged spans by reason) per model, for references and hypotheses.
- **Timing:** seconds per clip measured from audio in memory to text out,
  excluding model loading (load time reported separately), plus real-time factor.
  Peak VRAM from `torch.cuda.max_memory_allocated()`, reset before each model.
- **JSONL:** one line per (model, decoding config, recording_id), written and
  flushed after each clip; on start, completed keys are skipped. Before relying
  on it, verify how a Kaggle run can see a previous run's partial output
  (for example by attaching that version's output as an input); do not assume.
- **Integrity:** the notebook refuses to run unless `manifest.csv` has the hash
  above and `m2_common.py` and `m2_numparse.py` match the v1.0.2 hashes (LF-normalised).
- **Contamination:** every result table carries the contamination column from
  `model_contamination.md`.
- The pilot is not the BanglaMUSE replication check. Replication (published
  WER 0.687 Whisper large-v3, 0.276 XLS-R, ±0.05) is compared on the full
  reported BanglaMUSE set in the strict view, WER and grapheme CER, in the full run.

## 6a. Pilot code and what Kaggle showed (17 November)

Files: `pilot.py` (no models), `pilot_asr.py` (backends), `notebooks/02_pilot/` (notebook and its own
`kernel-metadata.json`), `tests/test_pilot.py`, `tests/test_pilot_asr.py`, and the draw
`../outputs/m2/p2_pilot/pilot_clips.csv` (SHA-256 `9e755cb27cb689de464109a69ad424d53172a52238594f432d4d5f21451cbd36`,
pinned in the notebook and by a test). Run steps are in `README.md`.

**The draw** (`python -m research.m2.pilot --check` reproduces it): 25 recordings per dataset, one per group, all
`asr_dev`. BanglaMUSE speakers 6/6/7/6 (f1/f2/m1/m2), 2 Ogg/Opus files (both f1; the Opus audio is stored under
`.mp3` names); SIB-Fleurs speakers 3 to 4 each over 7. Audio: 99.7 s and 300.5 s; longest clip 25.1 s.
Method: rank by `stable_hash("clipsarthi-m2-p2-pilot-v1", recording_id)`; the best-ranked Ogg file is taken first;
then speakers take turns (fewest clips first, ties by a seeded hash), each taking its best-ranked recording
from a group not yet used. No random-number generator, independent of row order.

**Decoding configs** (in `pilot.MODELS`). The pilot runs two for the four Whisper-family models, `greedy`
(num_beams 1) and `beam5` (num_beams 5), both with `language="bn"`, `task="transcribe"`, fp16 on GPU, batch size 1;
XLS-R runs `ctc_greedy` (argmax, `Wav2Vec2Processor`, no language model). Choosing between them is step 5 of the
owner's request and is done on `asr_dev` only. `RUN_BEAM = False` in the notebook drops `beam5`. Two configs
were added so that "decoding settings chosen on `asr_dev`" has something to choose from; this goes beyond the
single default the spec names, so say so in the report.

**Safeguards in the notebook:** frozen-hash check of `manifest.csv`, `m2_common.py`, `m2_numparse.py`;
draw must equal the pinned CSV; model `main` revision must start with the one reviewed in
`model_contamination.md` (tested against that file); **before every Whisper config the decoder prompt the model
really received is read from a forward hook and the run stops unless it is `<|startoftranscript|><|bn|><|transcribe|>...`**
(tested against transformers' real `generate()` on a tiny model); the file must pass "no missing, no duplicated, no
unexpected (model, config, clip)" before anything is scored; one unrecorded warm-up call per model.

**What the Kaggle runs showed (17 November):**

- 20 of the 25 pilot SIB-Fleurs clips are from FLEURS **train**, so the contamination caveat weighs heavily on Whisper-family pilot numbers there.
- Notebook 01 had never run; it assumed a mount path and failed. Inputs are at `/kaggle/input/datasets/<user>/<slug>` and
  `/kaggle/input/notebooks/<user>/<slug>`; both notebooks now find files with `rglob`.
- **A run that ends in an error keeps its output** (`kaggle kernels output` returns it) **but cannot be attached to another kernel**
  (`kernel_sources` refuses it). Resume route that works: upload `pilot_results.jsonl` as a private dataset and list it in
  `dataset_sources`. Tested: crash after 5 records, the resume found them, ran the remaining 7, 12 of 12, no duplicates
  (`../outputs/m2/p2_pilot/kaggle_tests/`).
- Kaggle ran Python 3.13, torch 2.11, transformers 5.20.2 (the laptop has 4.57.6). In 5.x `generate()` no longer returns the
  prompt tokens, which is why the prompt is probed with a hook. `language`/`task` worked directly; the `forced_decoder_ids`
  fallback was not needed.
- **Billing:** a 5-minute GPU kernel was charged 0.09 h, so about 1:1 with wall clock. The pilot ran 22:18:29 to about
  22:38:50 UTC, 0.34 h. The quota rose 1.07 h in total between the first check and 04:46 UTC; 0.43 h is the pilot plus calibration,
  **0.64 h is unexplained** (all other kernels were CPU). Possibly a GPU session open in the owner's Kaggle editor.
- Kaggle pushes need a `kernelspec` in the notebook metadata.

**Pilot result in one paragraph** (details in `PILOT_REVIEW.md`): XLS-R and BanglaASR are the best on these 50 clips (strict WER 48.2, and 38.4 to 41.2),
whisper-large-v3 68.2 greedy and 65.9 beam5, turbo 90.2 and 82.2, and whisper-base writes no Bengali script under forced `bn` (WER 134; beam search loops, 228).
Beam5 beats greedy for turbo, BanglaASR and large-v3 (paired bootstrap; the intervals exclude 0 for WER) at 1.5 to 1.9 times the time. The pilot used 0.34 GPU hours.
The BanglaMUSE strict WER on the 25 pilot clips is close to the published figures (67.3 against 68.7 for large-v3, 27.8 against 27.6 for XLS-R); this is **not** the replication check.

## 6b. Excluded recordings (owner's decision of 17 November 2026)

The 8 SIB-Fleurs recordings longer than 30 s are excluded from every condition and every system in the full run, and from the gold side of P3:
`sib_1158_18340769766236638968`, `sib_1272_11658927447830616877`, `sib_1272_2324526513438005041`, `sib_1337_15809932415234744727`,
`sib_1337_390639021197582383`, `sib_1423_8717501219306212161`, `sib_1545_3111190722628836731`, `sib_563_11570994221243199632`.
The manifest is frozen and unchanged; the list is `../outputs/m2/p1/excluded_over_30s.csv`, explained in `../outputs/m2/p1/manifest_notes.md`
(a test ties the list to the manifest). The week-1 test kernels exclude them (a scope check refuses a run that contains one). The gold gate was first computed with them; it was rerun without them on
17 November (`python -m research.m2.gold_gate --exclude-over-30s`, section 4): no change in the gate. SIB-Fleurs recordings remaining: 2,129 of 2,137;
reported test set (not `asr_dev`): 2,004.

## 6c. P2 full run, week 1 (17 November 2026)

Code: `fullrun.py` (scopes, run plan, environment record, no models; goes to Kaggle in the code dataset), `fullrun_local.py` (quota gate, estimates, kernel builder,
verification, scoring with sentence-group intervals, the confirmation rule), `notebooks/03_full_run/` (one notebook; `build-kernel <tag>` rewrites its settings),
`tests/test_fullrun.py`. Outputs: `../outputs/m2/p2_full/`. The notebook keeps every safeguard of notebook 02 and adds: pinned scope sizes, a refusal to run a test
scope without `decoding_decision.json`, a clean time budget (a slow run stops resumably instead of hitting the cap), and an environment record per kernel.

**Scopes.** `confirm`: the 319 `asr_dev` recordings that are not pilot clips (219 BanglaMUSE, 100 SIB-Fleurs). `test`: 3,752 BanglaMUSE and 2,004 SIB-Fleurs, outside
`asr_dev`, without the 8 long recordings.

**Decoding confirmation** (`../outputs/m2/p2_full/confirmation/CONFIRMATION.md`, strict WER, beam5 minus greedy, 319 recordings, 119 groups):

| Model | Difference [95 % interval] | Pilot + confirmation (369) | Final |
| --- | --- | --- | --- |
| whisper-base | -19.0 [-71.8, +41.5] | -1.2 [-50.4, +55.0] | greedy (proposal) |
| whisper-large-v3-turbo | -9.7 [-26.6, +2.3] | -9.5 [-23.2, +0.9] | **greedy** (changed; interval includes zero) |
| BanglaASR | +0.1 [-0.6, +1.0] | -0.4 [-1.0, +0.4] | **greedy** (changed) |
| whisper-large-v3 | -22.8 [-54.0, -3.2] | -19.5 [-44.8, -3.0] | beam5 (confirmed; week 2) |

Turbo needs the owner's eye: the point estimate favours beam5 by about 10 WER points in both the 319 and the 369 figures and the interval only just includes zero, so the
rule gave greedy, which scores about 100 % WER on the test set (below). A beam5 turbo run on the test set would cost about 2.4 h (estimate); not run.

**Week-1 results** (strict view, whole reported test set; intervals are in `WEEK1_REPORT.md`; the SIB-Fleurs clean subset is 606 recordings):

| Model (config) | WER all | WER BanglaMUSE | WER SIB-Fleurs | WER SIB clean | CER all | Bengali script share | s/clip, RTF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| whisper-base (greedy) | 218.3 | 201.5 | 228.6 | 188.9 | 173.2 | 0 % (86 % Latin) | 0.45, 0.065 |
| whisper-large-v3-turbo (greedy) | 100.7 | 101.1 | 100.4 | 98.7 | 58.0 | 81 % | 0.89, 0.129 |
| XLS-R 300m Bengali (CTC, no LM) | 44.1 | 27.6 | 54.3 | 48.5 | 14.1 | 100 % | 0.12, 0.017 |
| BanglaASR (greedy) | 37.3 | 35.7 | 38.3 | 33.1 | 13.0 | 100 % | 1.43, 0.207 |

- **Replication (XLS-R, BanglaMUSE strict WER): 0.276 [0.267, 0.285] against the published 0.276: within the 0.05 tolerance.** Strict grapheme CER 0.100.
  The whisper-large-v3 check (published 0.687) comes with week 2.
- whisper-base is not a usable transcriber under forced `bn` (no Bengali script; WER above 200 %, insertions 118 %); its P3 rows measure noise. Turbo greedy is weak
  (WER about 100 %, 14 % of its letters are in other scripts). BanglaASR has the lowest error overall (37.3) and on SIB-Fleurs (38.3, clean subset 33.1); XLS-R has the lowest on BanglaMUSE (27.6 against 35.7) and is much worse on SIB-Fleurs (54.3).
- Contamination caveats are in the report's table (Whisper-family: cannot be ruled out; XLS-R: flagged OpenSLR 53, zero overlap measured; BanglaASR: clean).
- Empty hypotheses (scored as full deletions): whisper-base 5, turbo 2, XLS-R 0, BanglaASR 0. Number-parser log per model: in the report.

**Limitations to state with these results.**

- **Turbo is greedy, not beam5.** The interval rule chose greedy; beam5 was not run on the test set (owner's decision of 17 November). Turbo's numbers are therefore a lower bound
  on what the model can do on this data and should not be read as its best decoding. The confirmation figures (strict WER, beam5 minus greedy, 319 recordings) are in `CONFIRMATION.md`.
- **whisper-base is a failure floor**, not a comparison point (rule 15, section 5).
- Whisper-family contamination on FLEURS train cannot be ruled out (contamination column); the SIB-Fleurs clean subset (606 recordings) is the cleaner view.
- XLS-R was decoded without its language model and in float32; BanglaASR and the Whisper models in float16, batch size 1, one T4.
- The replication check covered XLS-R only until week 2; whisper-large-v3 is now in (section 6e).

**Week-2 sizing against the Kaggle session limit** (checked 17 November; the limit is 12 h for a GPU session, the figure used throughout this handoff; the CLI cannot report it):

| Kernel | Audio | Decode estimate (pilot speed) | Decode with the confirmation-run speed | Estimate with 0.25 h overhead | In-notebook budget (1.5x + overhead) | `-t` cap |
| --- | --- | --- | --- | --- | --- | --- |
| `t5_lv3_banglamuse` | 3.83 h | 4.00 h | 4.27 h (RTF 1.116) | 4.25 h | 6.24 h | 6.58 h |
| `t5_lv3_sib` | 7.22 h | 7.24 h | 6.68 h (RTF 0.926) | 7.49 h | 11.11 h | 11.45 h |

Both fit: the larger cap, 11.45 h, is 0.55 h under 12 h. If the SIB-Fleurs kernel runs more than 1.5 times slower than estimated it stops cleanly at the budget and is resumed through
the state-dataset route; it does not hit the cap. Both estimates together are 11.74 h; run now they come out of the 21.65 h left before the reset (decision 18). The quota gate runs before each push.

**Integrity.** Every run: records equal expected, none missing, duplicated or unexpected, no `asr_dev` or excluded recording; verified inside the kernel and again locally from
the manifest (`fullrun_local.verify_outputs`).

**Environment** (identical in every kernel and in the pilot, on every key the pilot recorded): Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, CUDA 13.0, Tesla T4,
driver 580.178.04, Ubuntu 24.04.4, image `gcr.io/kaggle-gpu-images/python@sha256:de153e6d303881930c51286216393d56f56b26458d0661350305a1e8144eea01`, the same `pip freeze`
hash (`61d274f16926`) in all five kernels. Each output folder holds `environment.json` and `pip_freeze.txt`. A CPU smoke kernel ran Python 3.13.18 on a different (CPU) image,
which is why a CPU run is not a comparison. The pilot did not record the image digest, so only the three libraries it recorded can be compared with it.

**GPU hours.**

| Kernel | Wall clock (h) | Quota delta (h) | Final status |
| --- | --- | --- | --- |
| c1_confirm | 1.544 | 1.55 | COMPLETE |
| t1_base | 0.763 | 1.44 (gap +0.68, unexplained) | COMPLETE |
| t2_turbo | 1.464 | 1.47 | COMPLETE |
| t3_xlsr | 0.234 | 0.24 | CANCEL_ACKNOWLEDGED, results complete, kept |
| t4_banglaasr | 2.324 | 2.33 | COMPLETE |

Quota at the end of week 1: 8.35 h used, 21.65 h remaining (refresh 2026-11-21 00:00 UTC). Estimates were close: the confirmation was estimated at 1.79 h and took 1.54 h; the four test kernels were estimated at 5.66 h and took 4.79 h of wall clock.
Week 2 estimates (`fullrun_local estimate`): whisper-large-v3 beam5 on BanglaMUSE 4.25 h and on SIB-Fleurs 7.49 h, 11.7 h in all, which fits after the reset.

**Run steps** (offline prefix from section 9; `kaggle` must be authenticated):

1. `python -m research.m2.fullrun_local quota-gate <tag>` (exit code 1 = do not start).
2. `python -m research.m2.fullrun_local build-kernel <tag> --out <dir>`, then `kaggle kernels push -p <dir> -t <cap>` (the build step prints the cap).
3. Wait for COMPLETE, then `kaggle kernels output rwoddh/clipsarthi-m2-03-<tag-with-hyphens> -p ../outputs/m2/p2_full/<tag>`.
4. `python -m research.m2.fullrun_local score --run <tag>=<dir> ... --out <dir> --name <report>.md` verifies every run again and writes the report.
5. After any change to `fullrun.py`, `decoding_decision.json` or `environment_reference.json`, publish a new version of the private dataset `rwoddh/clipsarthi-m2-p1`
   (stage all its files in one folder, run `kaggle datasets version -p . -m ...` from inside that folder; a long staging path fails).
6. Never leave a GPU session open; check `kaggle quota` twice a minute apart after a run (flat means nothing is billing).

## 6d. P3 on the four week-1 systems (17 November 2026)

Run: `python -m research.m2.p3` (offline prefix; CPU; about 90 s). It checks every stop condition of `P3_SPEC.md` section 9 first and writes nothing if one fails; none did.
Gold predictions equal the gold gate without the 8 recordings for every one of the 9,508 recording-and-run rows (0 mismatches), T1 equals the gold gate to four decimals, and a second full run
gave bit-identical numbers. Scoring only two systems gives the same numbers as scoring four, checked on the real data (`invariance` in `p3_results.json`) and by `test_adding_systems_does_not_change_the_earlier_numbers`.
Results are in `../outputs/m2/p3/P3_REPORT.md`. whisper-base is the last row of every table and outside every fit, rank and average; turbo carries the greedy limitation; rho is not computed until week 2.

**CNN (amendment 2, run 18 November).** `python -m research.m2.p3` now includes the CNN (`--no-cnn` for char and word only). Settings are those of `P3_SPEC.md` section 10; torch 2.12.1 (CPU), 4 threads, deterministic
algorithms on, 45 fold models (3 fold runs x 5 folds x 3 seeds) in 4.7 min, peak memory 490 MB, projected time 5.5 min against the 60-minute guard, a retrained model bit-identical to the first. Added outputs:
`p3_t3b_cnn_vs_char.csv`, `p3_t8_cnn_gold_sanity.csv`, `p3_cnn_seed_predictions.csv`, `p3_cnn_training_log.csv`, and CNN rows in the other tables.

- **Gold sanity check (T8): passed for both datasets**, so the CNN drops are interpretable. BanglaMUSE CNN gold macro-F1 0.904 [0.885, 0.922] against majority accuracy 0.501 [0.468, 0.534] (char 0.938);
  SIB-Fleurs CNN 0.492 [0.455, 0.528] against 0.264 [0.234, 0.294] (char 0.698).
- **The SIB-Fleurs CNN is much weaker than char TF-IDF on gold text** (0.49 against 0.70), and its median best epoch is 26 of the 30-epoch cap, so the cap may be limiting it. By the spec nothing was retuned.
  Raising the cap is a possible further amendment for the owner to decide; it would change the SIB-Fleurs CNN numbers and the SIB-Fleurs app model. The CNN drops are absolute, so a lower gold baseline leaves less to lose:
  read CNN-versus-char differences on SIB-Fleurs with that in mind.
- **CNN minus char (T3b):** on BanglaMUSE no non-floor system has an interval excluding zero. On SIB-Fleurs full only turbo does (-0.087 [-0.132, -0.044], char loses more); on the clean subset only XLS-R
  (-0.068 [-0.131, -0.004]). The failure floor row differs everywhere, as it should.
- **Char and word numbers are bit-identical to `5eac514`** in every table (checked by script on all of T1 to T7, X1, the empty counts and the gold-gate check), and `test_adding_the_cnn_changes_no_char_or_word_number` pins it.

**Exploratory X2, cap 60 (amendment 3, post-hoc, after seeing CNN results; run 18 November).** `python -m research.m2.p3_x2` repeats the cap-30 run (which must reproduce the committed `p3_predictions.csv` exactly, and did: 9,508 recordings),
then trains the same CNN with the epoch cap 60 (10.3 min for both runs). Outputs only in `../outputs/m2/p3/x2_cap60/` (`p3_x2_cnn_cap60.csv`, `p3_x2_cnn_cap60_training_log.csv`, `P3_X2_CAP60.md`); no primary file changed.
Summary, exploratory and not for conclusions: BanglaMUSE is identical at both caps (no model needed more than 30 epochs). SIB-Fleurs gold macro-F1 0.492 to 0.509 (difference +0.016 [-0.005, +0.038]) and clean 0.512 to 0.539
(+0.028 [-0.018, +0.077]); no drop difference between the caps has an interval excluding zero in any scope or system. The SIB-Fleurs CNN stays far below char TF-IDF on gold text (0.51 against 0.70). The sanity check passes at both caps.

**Experimental app models** (spec 10.8). `python -m research.m2.p3_app` trains, after the CNN P3 outputs, one model per dataset on all gold sentences (asr_dev included) for the median best epoch of the 15 primary-fold models
(BanglaMUSE 11, SIB-Fleurs 26), three seeds. Saved under `models/experimental/cnn_banglamuse/` (CC BY 4.0) and `models/experimental/cnn_sib_fleurs_bn/` (CC BY-SA 4.0): `seed11.pt`, `seed23.pt`, `seed37.pt` (each about 136 and
146 kB), `vocab.json`, `config.json` (`"status": "Experimental"`), `README.md` (labelled Experimental, credits both datasets, states the licence). Training is bit-reproducible. No app code was changed. The `.pt` files fall under
the push-rule exception of section 9.

## 6e. P2 week 2 and the final P3 (18 November 2026)

**Week 2 (whisper-large-v3, beam5, from the confirmed decision file).** Two kernels in sequence, each gated before its push: `t5_lv3_banglamuse` (gate 21.65 h at the time of week-2 start; 4.25 h estimated, 4.44 h taken) and
`t5_lv3_sib` (gate: 17.20 h remaining against 8.49 h needed; 7.49 h estimated, 6.85 h taken, cap 41,204 s, under the 12 h session limit). Verified as in week 1: records 3,752 and 2,004, none missing, duplicated, unexpected or empty;
no `asr_dev` or excluded recording; `env-compare` no change across the pilot and all seven kernels (same pip set `61d274f16926`, model revision `06f233fe`); quota deltas 4.45 h and 6.85 h against notebook wall clocks of 4.44 h
and 6.846 h, flat on two checks a minute apart after each run. Both ended COMPLETE.

| whisper-large-v3 beam5 | Strict WER [95 %] | Strict CER | Bengali script share |
| --- | --- | --- | --- |
| BanglaMUSE (3,752) | 68.9 [67.5, 70.4] | 22.5 | 99.4 % |
| SIB-Fleurs (2,004) | 77.2 [74.7, 80.0] | 27.6 | 96.5 % |
| SIB-Fleurs clean subset (606) | 74.6 [71.5, 79.0] | 25.2 | n/a |

BanglaMUSE replication check: published 0.687, ours 0.689 [0.675, 0.704], difference +0.002, **within the 0.05 tolerance**. XLS-R: 0.276 against 0.276 (the same as in week 1).
`fullrun_local score` gained `--title` and `--summary` so that week 2 does not overwrite `summary_week1.json`. Reports: `../outputs/m2/p2_full/week2/WEEK2_REPORT.md` (the two week-2 runs) and
`../outputs/m2/p2_full/full/FULL_RUN_REPORT.md` (all six runs, five systems).

**Final P3 (`python -m research.m2.p3 --systems all`, 527 s).** All stop conditions passed; the retrained CNN model was bit-identical. The rows for whisper-large-v3 and rho are added; the figures are redrawn with five systems.

- **Week-1 numbers unchanged** (checked by script against the committed week-1 outputs, row by row): T1 identical as a whole; T2, T3, T3b, T4, T5, T6, T8 and the CNN seed predictions and training log (apart from timing columns)
  identical on every week-1 row; `p3_predictions.csv` identical on every old column. T7: the eight per-system rows identical; the rho rows are new. X1 pools over the non-floor systems, so adding whisper-large-v3
  changes it by design; recomputed over the four week-1 systems it equals the committed week-1 X1 exactly.
- **whisper-large-v3 (CNN rows labelled as the primary CNN, gold sanity passed on both datasets), macro-F1 drop on the primary scopes:** BanglaMUSE char 0.066 [0.051, 0.081], word 0.099 [0.080, 0.120], CNN 0.070 [0.054, 0.085];
  SIB-Fleurs full char 0.224 [0.192, 0.258], word 0.195 [0.158, 0.233], CNN 0.171 [0.136, 0.204]. Truncated hypotheses: 32 of 3,752 and 8 of 2,004. No empty hypothesis.
- **rho** (Spearman, strict WER against drop, four non-floor systems, whisper-base excluded, descriptive, four points, no p-value): 1.0 for char, word and CNN on both primary scopes.
  The WER order and the drop order agree exactly here; turbo (greedy) has the highest WER and the largest drop on both datasets.
- The P3 report records the spec file's SHA-256 (now including amendment 3, which changes no P3 number).

## 6f. A6: which ASR model goes into the app (18 November 2026)

`A6_DECISION.md` (the criteria, the hash-selected test set of 10 reported recordings plus one 119.4 s file, the ranking rule and the limitation) was committed as `ded1c62` before any download or measurement, and amended once as
`c9333d3` (section 8 of that file): criterion 3 passes if usable SRT segments come from the model's own timestamp output **or** from one fixed external step applied identically to both candidates, FFmpeg `silencedetect`
(noise -35 dB, minimum silence 0.5 s, segments merged or split to stay between 1 and 15 s). The amendment was written after the model-timestamp run had started but before any result was read; it is **not post-hoc**.
Code: `a6.py` (selection, audio preparation with provenance checks, checks, ranking, report), `a6_worker.py` (model-timestamp run), `a6_segment.py` and `a6_worker_seg.py` (the silencedetect run); tests `test_a6.py`, `test_a6_checks.py`.
Outputs: `../outputs/m2/a6/` (`A6_RESULTS.md`, `a6_results.json`, `a6_results.csv`, `srt/<source>/<candidate>/`, `raw/` worker outputs and audio manifest).

Measured on the laptop (Ryzen 5 7535HS, 7.2 GB, Windows 11), CPU, float32, 4 threads, offline prefix, a fresh process per candidate and per source; torch 2.12.1+cpu, transformers 4.57.6 (P2 used 5.20.2 on a GPU).

| | BanglaASR | XLS-R 300m Bengali |
| --- | --- | --- |
| Timestamp source that passes | `silencedetect` (the model returns no usable timestamp tokens: one cue per clip, none with an end time on the long file; 9 of 11 files pass the model checks) | `model` (CTC word offsets, 11 of 11) |
| 1. Peak RAM, judged run (limit 3,000 MB) | 1,481 MB, pass | 2,261 MB, pass |
| 2. RTF, 10 short pooled / long file (limit 1.0) | **2.18 / 2.74, fail** (model run: 1.86 / 2.96, also a fail) | 0.45 / 0.70, pass (silencedetect run 0.39 / 0.39) |
| 4. Licence (model / base) | MIT / Apache-2.0, pass | Apache-2.0 / Apache-2.0, pass |
| 5. 2-minute input | fail, because criterion 2 fails (its own long-file checks pass on the silencedetect run) | pass |

Ranking inputs (frozen P2 and P3): pooled strict WER 37.27 % [36.45, 38.08] for BanglaASR against 44.07 % [43.01, 45.07] for XLS-R; mean char drop 0.0422 against 0.0564. They decide nothing here, since only one candidate passes.
**Decision: XLS-R 300m Bengali** (`arijitx/wav2vec2-xls-r-300m-bengali`, revision `45ed7c70`, Apache-2.0, no language model), because it is the only candidate that passes all five. **This is a speed decision, not an accuracy one:**
BanglaASR is the more accurate model on the frozen results and fails only the speed criterion, under the fixed protocol (float32, 4 threads, the transformers pipeline). A faster Whisper runtime (int8, CTranslate2) or a GPU was not tested and is outside the criteria;
trying it would be a new amendment.

Descriptive, not criteria: on the 2-minute file XLS-R's strict WER is 74.0 % through the chunked model path and 47.3 % when the audio is first cut at silences (and its transcripts equal P2's for 7 of 10 short clips on the model path, 3 of 10 after cutting),
so the app should not hand XLS-R a long file as one chunked input without checking quality; BanglaASR's silencedetect run produced a degenerate repetition loop in one 11 s segment of the long file; the 10 short clips are 5 BanglaMUSE and 5 SIB-Fleurs FLEURS-train recordings.
**Limitation:** read speech only; **no spontaneous or code-mixed speech was tested**; no video audio with music or noise; 11 files on one machine; timestamp accuracy was not measured, only structural validity; silence-based cutting was tried only on clean read speech.
The one-time fetch (pinned model snapshots, about 2.3 GB, and the four SIB-Fleurs shards needed, about 1.6 GB) went to the Hugging Face cache outside the repository; the decoded test audio is in the git-ignored `scratch/a6_audio/`. No model, audio or parquet is in git.

## 6g. A7a: confidence, abstention and thresholds (19 November 2026)

**What the shown confidence was** (`nlp/bangla_classifier.py`): the softmax of each of the 3 seed networks per text piece, averaged as probabilities, then the character-length-weighted mean over all pieces
of all segments, the maximum times 100, rounded to 0.1. Nothing calibrated it; no logits existed anywhere. The product commit `559dd95` keeps the per-seed logits, applies a
temperature before the softmax, returns the unrounded confidence and an abstention decision (accept when confidence is at least the threshold), reads an optional `calibration.json`, and sets
`DISABLE_SAFETENSORS_CONVERSION=true` before the XLS-R load (the cause of the unused 1.26 GB download: transformers' `Thread-auto_conversion`; validated online, control 1 call, with the fix 0 calls and nothing new in
the cache; the cache snapshot was deleted on 23 November, see below).

**Method** (`A7_CALIBRATION.md`, frozen before any result; notes 1 to 3). Code: `a7_regenerate.py`, `a7_export.py`, `a7_calibrate.py` (research branch, tests `test_a7*.py`); outputs `../outputs/m2/a7/`.
Regeneration: the app at `262da2331640` in a separate worktree, offline, every recording's original bytes through `extract_audio` and `transcribe_audio(language="bn")` (15,025 s). Fold models: the P3
primary-fold CNNs retrained deterministically (frozen-CSV check: 22,512 of 22,512 BanglaMUSE and 12,024 of 12,024 SIB-Fleurs rows identical). Folds 0 to 2 select the temperature and threshold; folds 3 and 4
evaluate with the threshold fixed; sentiment and topic are fully separate; intervals are 95 % percentile intervals over 5,000 draws of whole sentence groups (seed 20261118). The number the app shows equals
the evaluated number exactly (200 recordings per task through the app's `classify()`, difference 0.0).

| | Sentiment (BanglaMUSE, 2 classes) | Topic (SIB-Fleurs, 7 classes) |
| --- | --- | --- |
| Target precision (owner's product requirement) | 0.90 | 0.70 |
| Temperature fitted on folds 0-2 | 0.631 (the 3-seed average is under-confident) | 0.409 |
| Threshold from folds 0-2 (lowest reaching the target, at least 30 accepted) | 0.585 | 0.487 |
| Folds 3-4: precision of accepted [95 %] | 0.904 [0.876, 0.930] | 0.759 [0.690, 0.825] |
| Folds 3-4: coverage [95 %] | 0.938 [0.920, 0.955] | 0.319 [0.278, 0.363] |
| **Verdict** (lower bound must reach the target) | **target not confirmed** | **target not confirmed** |
| ECE before / after scaling | 0.075 / 0.023 | 0.234 / 0.066 |
| Precision with no abstention | 0.880 | 0.510 |

Reading: **sentiment**: the model is about as accurate as the target already (0.880 with no abstention), so abstention buys little (+2.4 points for dropping 6 %); the lower bound just misses. **Topic**: abstention
helps a lot (0.510 to 0.759) but answers only 32 % of recordings, mostly science/technology (121 accepted, precision 0.653) and travel (79, 0.823); entertainment, geography and health are almost never accepted.
**Synthetic multi-sentence documents** (descriptive, folds 3 and 4, not real-video evidence): averaging over pieces does not accumulate confidence. Sentiment same-label documents keep a median confidence of
0.83 to 0.85 and mixed-label documents fall to about 0.6 (coverage 71 % to 52 %); topic confidence stays near 0.32 to 0.34 for k of 3 or more, so the single-recording threshold lets through only 11 % to 14 % of
same-label documents and 0 % to 10 % of mixed ones: on real multi-sentence videos topic would mostly say "Not sure".

**Findings outside the calibration question.** (1) *Auto language detection misroutes much more than the 1 in 11 first seen*: Whisper `base` (on the app's MP3) detected Bangla in only 81.3 % of BanglaMUSE and 88.7 % of
SIB-Fleurs recordings (others: Hindi, Romanian, Korean, English, Greek, Turkish); the language choice (Bangla) fixes it. (2) *The segmenter fails on very quiet audio*: two BanglaMUSE clips (RMS -50.2 and -47.9 dBFS;
median -24.0, 5th percentile -37.0) are almost entirely under the fixed -35 dB threshold, leaving a speech interval of 4 samples (XLS-R raises "Kernel size can't be greater than actual input size", a confirmed,
deterministic app error) or 402 samples (empty transcript). Reported, not fixed (note 3); evidence for A7b and for a product guard. (3) The app-style transcripts score a strict WER of 29.9 % (BanglaMUSE) and 52.7 %
(SIB-Fleurs) against 27.6 % and 54.3 % for P2's whole-clip decoding.

**Limits (fixed wording).** Thresholds are validated only for the P3 cross-validation models; their transfer to the app's final models (trained on all sentences, no held-out data) is unvalidated. Reliability on
real video (spontaneous, noisy or code-mixed speech) is unmeasured: every labelled recording is read speech. Thirty accepted predictions was only a safeguard; read the intervals. The optional Common Voice transfer
diagnostic (section 13) was not run. Not done: A7b.

**Product side, done 23 November 2026 (owner approved; product commit `d003548`, on top of `559dd95`).** (1) `models/experimental/cnn_banglamuse/calibration.json` and `cnn_sib_fleurs_bn/calibration.json`: temperature, threshold, target, held-out precision with its interval and coverage, verdict (`target_not_confirmed` for both), the two fixed sentences of spec section 3, and the source (`a7_results.json` SHA-256 `531e43ce…`, results commit `3e5dfd1`); a test compares them with the A7 output (and, with `CLIPSARTHI_A7_RESULTS` set, with the real results file). (2) `analyze_bangla` passes each model's calibration to the view. (3) Result view: one plain sentence per task, "Not sure" below the threshold (the label is not revealed), topic only in a collapsed "Experimental: topic" section with its own threshold, technical details collapsed (captions in the batch view, since expanders cannot nest); "Target not met" would show sentiment as "Not sure" and topic as not available. (4) The "Wrong language? Choose it manually above and run again." hint under the language. (5) **Minimum segment guard** (the A7 note 3 defect): segments under 400 samples (25 ms, XLS-R's receptive field, `config.MODEL_MIN_INPUT_SAMPLES`) are dropped and the decoder returns nothing for shorter input; `muse_0792_m2` no longer crashes; segmentation of normal audio is unchanged (the 11 A6 files segment as before, checked against a fixture). The segmentation itself (fixed −35 dB threshold) is not changed; that stays A7b. (6) README updated. Checks: product tests 211 passed with every gated test on (208 passed, 3 skipped without the data paths); English golden comparison against `product/m1-language-foundation` (two LibriSpeech clips) identical in every field except `processing_time`; live app start (`/_stcore/health` ok, page loads); safety scan clean. **Cache cleanup:** the Hugging Face PR snapshot `7c571842…` (`model.safetensors`, blob `75d4a04f…`, 1,262,266,632 bytes) and ref `refs/pr/23` were deleted; the pinned `.bin` snapshot `45ed7c70…` is untouched and loads (the cache fell from 9,892 MB to 8,688 MB). The same limits apply as in the section above: thresholds validated for the research cross-validation models only, transfer to the app models unvalidated, real video unmeasured.

## 7. P3 requirements (owner's, 15 November 2026)

P3 compares downstream classifiers on reference transcripts versus ASR transcripts.
Besides the main tables (per model, per dataset, both views, SIB-Fleurs full and
clean subset, BanglaMUSE published grouping plus the near-duplicate run, bootstrap
CIs over sentence groups, per-class results):

1. **"Entertainment" sensitivity.** Report SIB-Fleurs macro-F1 **with and without the
   "entertainment" class**, for gold and for every ASR system, on the full set and
   on the clean subset. Gold F1 for that class is already 0.46 (char), 0.16 (word),
   so a drop there says little about ASR. *Implementer's default:* train and predict
   exactly as in the main run (all 7 classes, same predictions); "without" means
   macro-F1 averaged over the other six classes, computed from the same confusion
   matrix, so entertainment sentences still count as errors of the classes they are
   predicted as. Say this in the report. Do not retrain on six classes unless the
   owner asks.
2. **Char versus word degradation.** Compare how much each baseline degrades from gold to
   ASR text: for each ASR system, the drop in macro-F1 (gold minus ASR) for the char
   classifier and for the word classifier, and the **difference of the two drops**,
   each with a paired bootstrap CI over sentence groups (same draws for all systems,
   as in `gold_gate.cluster_bootstrap`). Report it with and without "entertainment".
   The word model depends on exact word forms, so it may lose more; report that only
   if the data show it.
3. **whisper-base is a separate failure-floor row** (owner's pre-set rule of 17 November, decision 15 in section 5): kept in the per-system tables, shown as the floor,
   and excluded from every WER-versus-downstream fit, from rankings and from averages over systems. whisper-large-v3-turbo is included but carries the greedy-decoding limitation (section 6c).
4. The classifiers are `gold_gate.make_model("char")` and `make_model("word")`, fixed;
   train on gold transcripts only, test on gold and on ASR text of the same held-out
   recordings, with `asr_dev` excluded from every reported number.

## 8. Exact next step (new session)

Week 2 is done and P3 is final for the owner's review (section 6e). A6 is approved and pushed (section 6f). A7a is approved by the owner (23 November) and pushed, research and product branches (section 6g). `origin/research/m2` held `f7355fd` (A6, which includes the week-2 outputs and the final P3) before that push; the push of 23 November added the A7 commits and this update. **Do not push further work before the owner approves it:** the safety scan (section 9), then a plain `git push` of `research/m2`.

Open items for the owner: week-2 and final-P3 review; whether the experimental CNN app models should ever be wired into the app (a separate step); the custom-dataset track and normaliser v1.1.0 (not started).

## 9. Standing rules

- Use the offline prefix for every `uv run`; a plain `uv run` or `uv sync` changes
  installed packages:
  `UV_OFFLINE=1 UV_NO_SYNC=1 UV_FROZEN=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8`
  (add `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1` for tests).
- Heavy compute (ASR inference, training) runs on Kaggle. The laptop has 8 GB
  RAM; local work is the app, light tests and docs.
- Commit only after checking that nothing staged is audio, an archive,
  model weights or a credential. **No merges without approval.**
- **Push rule (owner's, 17 November 2026).** After each phase the owner has
  approved, and only then: (1) commit that phase's work, (2) run the safety scan
  below, (3) push `research/m2` with a plain `git push` (remote `origin`,
  `rwodh/clipsarthi`, private). Never `--force` or `--force-with-lease`, never a
  merge, never push `main`, tags or other branches, and never push the stash or
  the untracked files listed in the next rule. If the scan finds anything not on
  the known list, **do not push**; report it and wait. Report the pushed commit
  hash after each push. A phase that is not yet approved is not pushed.
- **Safety scan** (tip and the history being pushed: `git log origin/research/m2..HEAD`
  for new commits, plus the staged tree):
  1. No audio or video (`wav mp3 flac ogg m4a aac opus webm mp4 mkv mov avi`), no
     archives (`zip tar gz tgz 7z rar bz2 xz`), no `parquet`.
  2. No model files (`pkl pt pth ckpt onnx safetensors bin h5 npy npz gguf`)
     except `models/content_classifier.pkl` and `models/tfidf_vectorizer.pkl`, and
     **the owner's exception of 18 November 2026: `models/experimental/cnn_*/*.pt`**
     (the experimental CNN app models of `P3_SPEC.md` section 10.8), each **under 1 MB**.
     Check the path and the size of every `.pt` file; any other model file, or a `.pt`
     file outside that path or over 1 MB, is a finding.
  3. No `kaggle.json`, `.env*`, keys or certificates (`pem key p12 pfx`,
     `id_rsa`), and no token patterns in added lines (`ghp_`, `gho_`, `hf_`,
     `AKIA`, `BEGIN ... PRIVATE KEY`, a `KAGGLE_KEY` with a real value).
  4. No personal paths (`C:\Users`, `C:/Users`, `/c/Users`, the owner's login
     name) and no personal email in added lines or commit authors (commits use the
     GitHub noreply address). Names in `README.md` and `HANDOFF_01.md` are
     deliberate.
  5. Report any tracked file over 1 MB that is not a results CSV.
  Known leftovers in the baseline commit `2ab6c60`, accepted by the owner on
  17 November 2026 (option A): the two `.pkl` files above, and the local path in
  `research/outputs/estimator/data_audit.json`. They are not new findings.
- Never stage or change `Claude outputs/`, `docs/handoffs/HANDOFF_02.md` or
  `docs/handoffs/HANDOFF_03.md` (untracked, the owner's).
- Raw data and audio stay under the git-ignored `research/data/`.
- Normaliser changes are documented amendments, made before running models
  (`python -m research.m2.freeze_record --write --note ... --change ...`).
  Nothing is added to number tables, the FIL list or the alias table after
  seeing model output.
- `asr_dev` groups never appear in a reported test result
  (`freeze.is_reported_test`). SIB-Fleurs metrics are reported on the full set
  and on the clean subset. BanglaMUSE uses the published grouping, plus one
  near-duplicate sensitivity run.
- Ask before starting any new phase.
