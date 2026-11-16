# M2 handoff: start here

Last updated 17 November 2026, at the end of the session that installed the Kaggle
CLI and wrote and tested the pilot code locally. Before that: 15 November, normaliser
v1.0.2 frozen and gold gate passed. A new session starts from this file. Read it,
then `PHASE_C_SPEC.md`, `README.md` and `../outputs/m2/p1/model_contamination.md`.

## 1. Current phase

| Step | State |
| --- | --- |
| P0 Kaggle setup | **Blocked**: no Kaggle API token on this machine. CLI installed (`kaggle` 2.2.5, isolated `uv tool`, with `six` added because the package misses it; not in `pyproject.toml` or `uv.lock`). No authenticated command has been run |
| P1 data freeze | Done and committed. Manifest, folds, leakage check, repair log, contamination table |
| Normaliser v1.0.2 (public track) | Frozen. Replaced v1.0.0 by amendments 1 and 2, before any model run |
| Gold gate | **Passed** on v1.0.2, both classifiers, all four sets |
| Notebook 01 on Kaggle | Not run (needs the token) |
| **Pilot code** | **Written and tested locally (17 November)**: clip draw, resumable JSONL, hash guard, scoring, report, notebook 02. No model has run. Section 6a |
| **P2 50-clip pilot** | **Approved by the owner. Not run.** Waiting for the token, username, quota and spot-check. Spec in section 6 |
| P2 full run | Not approved. Needs the owner's review of the pilot |
| Normaliser v1.1.0 (custom track) | Specified in `PHASE_C_SPEC.md` section 3; not implemented, not frozen |
| P3 (downstream on ASR text) | Not started |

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

## 3. Commits on `research/m2` (local only; no remote is configured; nothing pushed)

| Commit | What |
| --- | --- |
| `13eadc1` | P1 data freeze as first reviewed (manifest, folds, repair log, draft normaliser) |
| `18f7803` | Normaliser v1.0.0 frozen; P1 review corrections |
| `3c8da1d` | Normaliser v1.0.1 (amendment 1); gold gate with char and word classifiers; number audit |
| `f9fccc1` | `HANDOFF.md`, README status |
| `6e4f705` | Normaliser v1.0.2 (amendment 2); handoff update for P3 and the pilot defaults |
| `f1106a0` | Hash of v1.0.2 recorded in the handoff |
| see `git log` | 17 November: pilot code (`pilot.py`, `pilot_asr.py`, notebook 02, `pilot_clips.csv`), tests, README and handoff |

The branch was created from `research/h02-asr-bench`. **No merges and no push
without the owner's approval.**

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

Weak class: SIB-Fleurs "entertainment" has gold F1 0.46 (char) and 0.16 (word)
on the full set. An ASR-induced drop cannot be measured well for a class that
is already near the floor on gold text; P3 must report per class and say so.

## 5. Open decisions and blockers

Blockers (the owner's actions):

1. **Kaggle API token.** The owner saves it as `~/.kaggle/kaggle.json`. Never ask
   for it in chat, never print it, never commit it. Check only that the file exists.
2. **Kaggle username**, to replace `KAGGLE_USERNAME` in `notebooks/kernel-metadata.json`.
3. **Kaggle GPU quota** as shown in the owner's account. Official limits could not
   be verified from Kaggle's documentation; do not quote figures from memory.
4. **Spot-check of 20 audio-transcript pairs** by ear
   (`research/data/m2/spotcheck/index.html`, list in `../outputs/m2/p1/spotcheck_pairs.csv`).
   The owner has not reported the result yet.

Open decisions (not blocking the pilot):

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

## 6a. Pilot code written on 17 November (what exists, what is still unknown)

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
`model_contamination.md` (tested against that file); the file must pass "no missing, no duplicated, no
unexpected (model, config, clip)" before anything is scored; one unrecorded warm-up call per model.

**Found while writing it, relevant to the full run:**

- 8 SIB-Fleurs recordings are longer than 30 s (up to 38.5 s). Whisper's single window would cut them. None is
  in `asr_dev` (longest 27.8 s), so the pilot is unaffected; the notebook asserts every pilot clip is at most 30 s.
  The full run needs a decision for these 8 (chunked decoding, or report them separately).
- 20 of the 25 pilot SIB-Fleurs clips are from FLEURS **train**, so the contamination caveat weighs heavily on
  Whisper-family pilot numbers there.

**Still unknown until Kaggle:**

- Whether a failed Kaggle version keeps `/kaggle/working` output, and how a later run sees it. The notebook is
  built for "attach the earlier run's output as an input and find `pilot_results.jsonl` by name"; the README
  says how to test a crash first and fall back to a clean stop. Do not assume.
- That the real models load as written (Whisper `language`/`task` path with a fallback to
  `forced_decoder_ids`; XLS-R with `Wav2Vec2Processor`). Use the `SMOKE = True` CPU run first.
- Timings, VRAM, GPU hours.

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
3. The classifiers are `gold_gate.make_model("char")` and `make_model("word")`, fixed;
   train on gold transcripts only, test on gold and on ASR text of the same held-out
   recordings, with `asr_dev` excluded from every reported number.

## 8. Exact next step (new session)

1. Confirm that `~/.kaggle/kaggle.json` exists, without reading or printing it.
   If it is missing, stop and ask the owner. Ask for the username and GPU quota
   if they are not given. (`kaggle --version` already works; run `kaggle` only
   after the token is in place.)
2. Run `python -m research.m2.freeze_record` and the M2 tests (offline prefix
   below). Both must pass before anything else.
3. Run notebook 01 on Kaggle (README, "Running notebook 01 on Kaggle"). Upload
   the v1.0.2 `m2_common.py` and `m2_numparse.py` to the `clipsarthi-m2-p1`
   dataset, plus `pilot.py`, `pilot_asr.py` and `pilot_clips.csv`. Check that
   `manifest_sha256` in its `materialise_summary.json` equals `125709ed…7b71`.
   If it differs, stop and report. Report the spot-check result from the owner.
4. ~~Write notebook 02 and unit-test the draw and resume logic~~ (done 17 November, section 6a).
   Run the `SMOKE` debug run, then the pilot on Kaggle, including one deliberate
   interruption and resume (README, "Running notebook 02").
5. Report the pilot table, propose decoding settings chosen on `asr_dev` only, estimate
   GPU hours for the full run against the quota, and stop for review.

## 9. Standing rules

- Use the offline prefix for every `uv run`; a plain `uv run` or `uv sync` changes
  installed packages:
  `UV_OFFLINE=1 UV_NO_SYNC=1 UV_FROZEN=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8`
  (add `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1` for tests).
- Heavy compute (ASR inference, training) runs on Kaggle. The laptop has 8 GB
  RAM; local work is the app, light tests and docs.
- Commit locally only after checking that nothing staged is audio, an archive,
  model weights or a credential. **Never push.** No merges without approval.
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
