# M2 handoff: start here

Last updated 15 November 2026, at the end of the session that froze normaliser
v1.0.1 and passed the gold gate. A new session starts from this file. Read it,
then `PHASE_C_SPEC.md`, `README.md` and `../outputs/m2/p1/model_contamination.md`.

## 1. Current phase

| Step | State |
| --- | --- |
| P0 Kaggle setup | **Blocked**: no Kaggle API token on this machine |
| P1 data freeze | Done and committed. Manifest, folds, leakage check, repair log, contamination table |
| Normaliser v1.0.1 (public track) | Frozen. Replaced v1.0.0 by amendment 1, before any model run |
| Gold gate | **Passed** on v1.0.1, both classifiers, all four sets |
| Notebook 01 on Kaggle | Not run (needs the token) |
| **P2 50-clip pilot** | **Approved by the owner. Not started.** Runs in a new session once the token is in place. Spec in section 6 |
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
| Normaliser `research/m2/m2_common.py` | 1.0.1 | `cb7c8cab49e40866fcfee2b4f83e39f9cad2fd79bb284682ddbc9b5e700efa1e` |
| Number parser `research/m2/m2_numparse.py` | 1.0.1 | `f3023ea7fafa07a0b4414da356214cfd84c475267d2fb50548399b2593f1d4db` |
| Numeral test list `research/m2/tests/numeral_cases.tsv` (139 cases) | 1.0.1 | `b31f3211f8d034261184a8bb239237df99e192552c1e470e43f3db5ae0b9cfa7` |
| `research/outputs/m2/p1/manifest.csv` (6,133 recordings) | P1 | `125709ed3cc514d49a4f22d74c2ff9d9eb940934cb81caa2971046379ce97b71` |
| `research/outputs/m2/p1/folds.csv` | P1 | `6d818bc936ed97339f394a166d46a6e3f15bed8765b0bce7a98e2c4f33a52a40` |
| `research/outputs/m2/p1/folds_neardup_sensitivity.csv` | P1 | `c74f73f612894246427533e6524b3bb120856f35909b0cb79d4146aa23800f20` |
| BanglaMUSE archive (Mendeley `5yb4jjzrx3` v1, git-ignored) | source | `8d7ed63385ad1458f45078d10c1145e9a78221d92b98728a198123764477fee6` |
| SIB-Fleurs `WueNLP/sib-fleurs` `ben_Beng` | source | revision `cca3194c3b179faec8b67a05d1a8d4ab47390e7a` |

v1.0.0 (frozen 2026-11-15T14:45:08Z) is kept with its hashes in the
`amendments` list of `FREEZE_RECORD.json`. v1.0.1 was frozen 2026-11-15T16:50:01Z.

Amendment 1 (owner's decision): apostrophes are deleted instead of becoming a
space; a fused counting suffix stays in the number token (`NUM:14|টি`);
standalone নয় and লক্ষ in the references are counted in
`../outputs/m2/p1/number_audit.json`. Effect: SIB-Fleurs converted spans
528 → 531, unchanged spans 189; gold-gate char predictions unchanged (0 of
10,129 differ); manifest and folds byte-identical.

## 3. Commits on `research/m2` (local only; no remote is configured; nothing pushed)

| Commit | What |
| --- | --- |
| `13eadc1` | P1 data freeze as first reviewed (manifest, folds, repair log, draft normaliser) |
| `18f7803` | Normaliser v1.0.0 frozen; P1 review corrections |
| `3c8da1d` | Normaliser v1.0.1 (amendment 1); gold gate with char and word classifiers; number audit |
| the commit that adds this file | `HANDOFF.md`, README status |

The branch was created from `research/h02-asr-bench`. **No merges and no push
without the owner's approval.**

## 4. Results so far

Gold gate (`../outputs/m2/gold_gate/GOLD_GATE.md`), normaliser v1.0.1, strict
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

5. **লক্ষ.** All 3 standalone occurrences in the references mean lakh
   (`লক্ষ লক্ষ গ্যালন`, `কুড়ি লক্ষ বছর`). v1.0.1 does not parse it, so
   `কুড়ি লক্ষ` in a reference does not match `কুড়ি লাখ` in a hypothesis in the
   primary view. Adding it as a multiplier would be amendment 2 and must be made
   before any model run that is reported. Impact: 1 span (`কুড়ি লক্ষ`) in 989
   SIB sentences. The owner has not decided.
6. **নয়.** 24 standalone in SIB-Fleurs: 22 mean "is not", 2 mean nine
   (`নয় সদস্যের`, `নয় মাইল`). Left unconverted as approved.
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

Implementation defaults (the implementer's; state them in the pilot report):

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
  above and `m2_common.py` and `m2_numparse.py` match the v1.0.1 hashes (LF-normalised).
- **Contamination:** every result table carries the contamination column from
  `model_contamination.md`.
- The pilot is not the BanglaMUSE replication check. Replication (published
  WER 0.687 Whisper large-v3, 0.276 XLS-R, ±0.05) is compared on the full
  reported BanglaMUSE set in the strict view, WER and grapheme CER, in the full run.

## 7. Exact next step (new session)

1. Confirm that `~/.kaggle/kaggle.json` exists, without reading or printing it.
   If it is missing, stop and ask the owner. Ask for the username and GPU quota
   if they are not given.
2. Run `python -m research.m2.freeze_record` and the M2 tests (offline prefix
   below). Both must pass before anything else.
3. Run notebook 01 on Kaggle (README, "Running notebook 01 on Kaggle"). Upload
   the v1.0.1 `m2_common.py` and `m2_numparse.py` to the `clipsarthi-m2-p1`
   dataset. Check that `manifest_sha256` in its `materialise_summary.json`
   equals `125709ed…7b71`. Report the result.
4. Write notebook 02 (pilot) to section 6. Unit-test the clip draw and the JSONL
   resume logic locally, with no models. Then run the pilot on Kaggle, including
   one deliberate interruption and resume.
5. Report the pilot table and stop for review.

## 8. Standing rules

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
