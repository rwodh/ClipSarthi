# P2 pilot: review note (17 November 2026)

For the project owner, to decide whether the full P2 run starts. Full tables: `PILOT_REPORT.md`. Method and data: `HANDOFF.md` section 6a.
Everything here is from 50 `asr_dev` clips (25 per dataset), one T4, batch size 1. It is not a reported result.

## What was run

Five models in the approved order, each with the decoding configs below, on the 50 clips drawn by `pilot_clips.csv`
(SHA-256 `9e755cb2…cbd36`). 450 results (9 model/config pairs × 50 clips), checked: 0 missing, 0 duplicated, 0 unexpected.
Kaggle: Python 3.13, torch 2.11, transformers 5.20.2, one Tesla T4 (the notebook pins `CUDA_VISIBLE_DEVICES=0` in a T4 x2 session).

**Whisper decoding is forced to `language="bn"`, `task="transcribe"`** (decision 2). This was verified, not assumed: before every
Whisper config the notebook reads the decoder prompt the model really received and stops unless it starts with
`<|startoftranscript|><|bn|><|transcribe|>`. All eight Whisper-family configs passed. Language detection is never used.

## Results

WER / CER in per cent, pooled; P = primary view, S = strict view; CER = code points. s/clip = mean decoding seconds,
model loading excluded. VRAM = peak `max_memory_allocated`. Script share = Bengali / Latin / other letters in the output.

| Model | Config | s/clip | RTF | Peak VRAM GB | Bengali / Latin / other % | WER P | CER P | WER S | CER S |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| whisper-base | greedy | 0.43 | 0.053 | 0.19 | 0 / 94 / 6 | 133.9 | 145.6 | 133.9 | 146.5 |
| whisper-base | beam5 | 1.02 | 0.128 | 0.30 | 0 / 81 / 19 | 227.8 | 269.5 | 227.8 | 271.5 |
| whisper-large-v3-turbo | greedy | 0.92 | 0.115 | 1.69 | 81 / 10 / 9 | 90.0 | 47.6 | 90.2 | 47.7 |
| whisper-large-v3-turbo | beam5 | 1.52 | 0.190 | 1.87 | 86 / 10 / 4 | 82.0 | 43.4 | 82.2 | 43.4 |
| XLS-R 300m Bengali (no LM) | ctc_greedy | 0.25 | 0.031 | 1.77 | 100 / 0 / 0 | 48.2 | 18.3 | 48.2 | 17.7 |
| BanglaASR (Whisper-small) | greedy | 1.77 | 0.221 | 0.59 | 100 / 0 / 0 | 41.2 | 15.5 | 41.2 | 15.6 |
| BanglaASR (Whisper-small) | beam5 | 2.70 | 0.337 | 0.90 | 100 / 0 / 0 | 38.4 | 14.3 | 38.4 | 14.4 |
| whisper-large-v3 | greedy | 4.25 | 0.530 | 3.44 | 97 / 3 / 0 | 68.2 | 26.1 | 68.2 | 25.5 |
| whisper-large-v3 | beam5 | 8.11 | 1.014 | 4.73 | 99 / 1 / 0 | 65.9 | 24.4 | 65.9 | 23.6 |

The five clean (non-FLEURS-train) SIB-Fleurs clips are scored separately in the report (`sib_fleurs_clean`, decision 4); five clips is
an illustration, not evidence. 20 of the 25 pilot SIB-Fleurs clips are FLEURS train, so Whisper contamination cannot be ruled out there.

### What stands out

- **whisper-base, the app's current model, does not write Bengali here**: 0 % Bengali script (94 % Latin) under forced `bn`, WER above 100 %.
  With beam search it loops (insertions alone are 128 % of the reference words). For P3 its transcripts will carry almost no usable signal;
  that is a result, not a bug (the prompt was verified), but it should be stated plainly in any write-up.
- **BanglaASR (Whisper-small fine-tuned on Common Voice) has the lowest error on this sample**, 100 % Bengali, with modest memory (0.6 to 0.9 GB).
- **Consistency with the published BanglaMUSE figures** (not the replication check, which needs the full set): on the 25 BanglaMUSE clips the strict
  WER is 67.3 (large-v3 greedy; published 68.7) and 27.8 (XLS-R; published 27.6). Close, but 25 clips cannot confirm anything.
- Number parser: references 8 converted / 2 unchanged; hypotheses mostly converted, with `mixed_string` hits from whisper-turbo greedy (8) and whisper-base (3).
- SIB-Fleurs has noisy recordings (spot-check clip 13, transcript correct); a high error on a clip is not always the model's fault.

## Proposed decoding settings (from `asr_dev` only)

Paired bootstrap over clips (5,000 draws), beam5 minus greedy, strict-view WER, `decoding_comparison.json`:

| Model | beam5 − greedy, WER points [95 % interval] | Cost of beam5 |
| --- | --- | --- |
| whisper-base | +93.9 [+17.8, +186.8] (worse: loops) | 2.4× time |
| whisper-large-v3-turbo | −8.0 [−20.2, −0.2] | 1.7× |
| BanglaASR | −2.7 [−4.7, −0.9] | 1.5× |
| whisper-large-v3 | −2.3 [−4.3, −0.4] | 1.9× |

**Proposal:** `whisper-base` greedy; `whisper-large-v3-turbo`, `BanglaASR`, `whisper-large-v3` beam5 (num_beams 5, no sampling); XLS-R greedy CTC
without the language model; language and task forced for all; fp16; batch size 1. CER intervals mostly include zero (only large-v3 excludes it), so the gain
is a word-level one. **I recommend confirming this on the other 319 `asr_dev` recordings (about 1.9 GPU hours) before freezing it**: 50 clips from one run is a thin basis,
and the turbo interval is wide. No repetition controls (`no_repeat_ngram_size`, temperature fallback) were tried; adding them is a further decoding
choice for `asr_dev`, only worth it if the base model matters to you.

## GPU hours

**Used:** the pilot took 0.34 h (Kaggle start 22:18:29 UTC to about 22:38:50); a 5-minute calibration kernel was charged 0.09 h, so Kaggle bills at about 1:1 with wall clock.
`kaggle quota` now shows **1.32 h used, 28.68 h remaining** of 30 h (refreshes 2026-11-21 00:00 UTC). It was 0.25 h before this work: about 0.43 h is the pilot and calibration;
**about 0.64 h is unexplained** by anything I ran (every other kernel was CPU). It may be a GPU session open in your Kaggle editor; please check, because an idle session keeps billing.

**Full P2 run, decode time only** (reported test set: 3,752 BanglaMUSE and 2,004 SIB-Fleurs recordings, 3.83 h + 7.22 h of audio; the 8 recordings over 30 s and all `asr_dev` removed):

| Plan | GPU hours |
| --- | --- |
| All five models, greedy | 10.6 |
| **Proposed** (beam5 for turbo, BanglaASR, large-v3; greedy for base and XLS-R) | **18.1** |
| Both configs for every model | 29.1 (does not fit) |
| `asr_dev` confirmation of both configs on all models | 1.9 |

Add about 0.5 h for model downloads, audio extraction and session start-up across the sessions. **Proposed plan in total: about 20.5 h of the 28.7 h left,** leaving about 8 h in reserve.
whisper-large-v3 beam5 alone is 11.2 h, close to the 12 h session limit, so the full run must be split into several kernels (one per model, large-v3 split by dataset) and chained
through the resumable JSONL. Dropping large-v3 first, as you decided, saves 11.2 h (beam5) or 5.9 h (greedy). These are batch-size-1 timings; batching would be faster but would change what
"seconds per clip" means and is not measured.

## Decisions needed before the full run

1. Approve the decoding proposal, with or without the 1.9 h `asr_dev` confirmation.
2. Approve splitting the full run into per-model kernels.
3. Confirm that the gold side of P3 is recomputed without the 8 excluded recordings (`manifest_notes.md`); the gold gate was computed with them.
4. Check for an open GPU session in the Kaggle editor.
