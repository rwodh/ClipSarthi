# P2 pilot report (50 clips, `asr_dev` only)

Not a reported result. Decoding settings are chosen on `asr_dev`; these clips are never in a reported test number. Scored with the frozen normaliser v1.0.2 (`m2_common.pooled_error_rates`).
WER and CER are percentages, pooled over clips. No confidence intervals: with 25 clips per dataset, differences of a few points between models are within noise.

## Draw

| Dataset | Clips | Groups | Speakers | Containers | FLEURS split | Audio (s) | Longest (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| banglamuse | 25 | 25 | {'f1': 6, 'f2': 6, 'm1': 7, 'm2': 6} | {'mp3': 23, 'ogg': 2} | {'-': 25} | 99.7 | 6.066 |
| sib_fleurs_bn | 25 | 25 | {'fleurs_bn_1': 4, 'fleurs_bn_2': 4, 'fleurs_bn_3': 4, 'fleurs_bn_4': 3, 'fleurs_bn_5': 4, 'fleurs_bn_6': 3, 'fleurs_bn_7': 3} | {'wav': 25} | {'test': 5, 'train': 20} | 300.5 | 25.08 |

## Speed, memory, script share

Seconds per clip: audio in memory to text out, model loading excluded, batch size 1. RTF = decoding seconds / audio seconds. Peak VRAM = `torch.cuda.max_memory_allocated()` (weights included), reset before each model and config. Script share = share of letters in the hypotheses, all 50 clips.

| Model | Config | Contamination | s/clip (mean, median) | RTF | Peak VRAM (GB) | Load (s) | Bengali % | Latin % | Other % | Empty |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | Unknown, cannot be ruled out | 0.43, 0.23 | 0.053 | 0.19 | 14.9 | 0.0 | 93.6 | 6.4 | 0 |
| `openai/whisper-base` | beam5 | Unknown, cannot be ruled out | 1.02, 0.40 | 0.128 | 0.30 | 14.9 | 0.0 | 81.0 | 19.0 | 0 |
| `openai/whisper-large-v3-turbo` | greedy | Unknown, cannot be ruled out | 0.92, 0.68 | 0.115 | 1.69 | 11.8 | 80.9 | 9.8 | 9.3 | 0 |
| `openai/whisper-large-v3-turbo` | beam5 | Unknown, cannot be ruled out | 1.52, 1.08 | 0.190 | 1.87 | 11.8 | 86.2 | 9.6 | 4.1 | 0 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | Flagged (OpenSLR 53), zero overlap measured; no language model | 0.25, 0.11 | 0.031 | 1.77 | 9.5 | 100.0 | 0.0 | 0.0 | 0 |
| `bangla-speech-processing/BanglaASR` | greedy | Clean, zero overlap measured | 1.77, 1.15 | 0.221 | 0.59 | 7.9 | 100.0 | 0.0 | 0.0 | 0 |
| `bangla-speech-processing/BanglaASR` | beam5 | Clean, zero overlap measured | 2.70, 1.82 | 0.337 | 0.90 | 7.9 | 100.0 | 0.0 | 0.0 | 0 |
| `openai/whisper-large-v3` | greedy | Unknown, cannot be ruled out | 4.25, 2.99 | 0.530 | 3.44 | 20.2 | 97.3 | 2.7 | 0.0 | 0 |
| `openai/whisper-large-v3` | beam5 | Unknown, cannot be ruled out | 8.11, 5.63 | 1.014 | 4.73 | 20.2 | 99.2 | 0.8 | 0.0 | 0 |

## WER and CER, both views

CER = code points (primary figure); CER-g = grapheme clusters (secondary). `sib_fleurs_clean` = the SIB-Fleurs clips whose sentence is in FLEURS dev or test, i.e. not in FLEURS train (the clips a Whisper-family model is least likely to have seen); it is a subset of `sib_fleurs_bn` and very small, so read it as an illustration only.

| Model | Config | Scope | Primary WER | Primary CER | Primary CER-g | Strict WER | Strict CER | Strict CER-g |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | all (50) | 133.9 | 145.6 | 216.8 | 133.9 | 146.5 | 219.5 |
| `openai/whisper-base` | greedy | banglamuse (25) | 114.8 | 195.2 | 272.8 | 114.8 | 195.2 | 272.8 |
| `openai/whisper-base` | greedy | sib_fleurs_bn (25) | 140.7 | 130.3 | 198.6 | 140.7 | 131.3 | 201.9 |
| `openai/whisper-base` | greedy | sib_fleurs_clean (5) | 116.0 | 96.2 | 141.6 | 116.0 | 97.3 | 145.8 |
| `openai/whisper-base` | beam5 | all (50) | 227.8 | 269.5 | 400.6 | 227.8 | 271.5 | 405.6 |
| `openai/whisper-base` | beam5 | banglamuse (25) | 236.4 | 247.4 | 352.9 | 236.4 | 247.4 | 352.9 |
| `openai/whisper-base` | beam5 | sib_fleurs_bn (25) | 224.8 | 276.3 | 416.0 | 224.8 | 279.0 | 423.0 |
| `openai/whisper-base` | beam5 | sib_fleurs_clean (5) | 131.9 | 97.7 | 147.3 | 131.9 | 98.8 | 152.0 |
| `openai/whisper-large-v3-turbo` | greedy | all (50) | 90.0 | 47.6 | 56.2 | 90.2 | 47.7 | 56.5 |
| `openai/whisper-large-v3-turbo` | greedy | banglamuse (25) | 80.2 | 44.5 | 49.1 | 80.2 | 44.5 | 49.1 |
| `openai/whisper-large-v3-turbo` | greedy | sib_fleurs_bn (25) | 93.5 | 48.6 | 58.6 | 93.7 | 48.7 | 58.9 |
| `openai/whisper-large-v3-turbo` | greedy | sib_fleurs_clean (5) | 79.8 | 30.7 | 41.3 | 79.8 | 30.1 | 40.5 |
| `openai/whisper-large-v3-turbo` | beam5 | all (50) | 82.0 | 43.4 | 51.4 | 82.2 | 43.4 | 51.8 |
| `openai/whisper-large-v3-turbo` | beam5 | banglamuse (25) | 72.8 | 47.7 | 43.3 | 72.8 | 47.7 | 43.3 |
| `openai/whisper-large-v3-turbo` | beam5 | sib_fleurs_bn (25) | 85.2 | 42.0 | 54.1 | 85.4 | 42.1 | 54.6 |
| `openai/whisper-large-v3-turbo` | beam5 | sib_fleurs_clean (5) | 81.9 | 35.8 | 43.6 | 81.9 | 35.4 | 42.9 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | all (50) | 48.2 | 18.3 | 24.5 | 48.2 | 17.7 | 23.8 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | banglamuse (25) | 27.8 | 9.8 | 12.1 | 27.8 | 9.8 | 12.1 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | sib_fleurs_bn (25) | 55.4 | 20.9 | 28.6 | 55.4 | 20.2 | 27.7 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | sib_fleurs_clean (5) | 39.4 | 9.9 | 16.1 | 39.4 | 9.1 | 15.0 |
| `bangla-speech-processing/BanglaASR` | greedy | all (50) | 41.2 | 15.5 | 19.2 | 41.2 | 15.6 | 19.3 |
| `bangla-speech-processing/BanglaASR` | greedy | banglamuse (25) | 39.5 | 14.0 | 17.9 | 39.5 | 14.0 | 17.9 |
| `bangla-speech-processing/BanglaASR` | greedy | sib_fleurs_bn (25) | 41.7 | 16.0 | 19.6 | 41.7 | 16.1 | 19.7 |
| `bangla-speech-processing/BanglaASR` | greedy | sib_fleurs_clean (5) | 18.1 | 4.0 | 6.0 | 18.1 | 4.0 | 6.2 |
| `bangla-speech-processing/BanglaASR` | beam5 | all (50) | 38.4 | 14.3 | 17.8 | 38.4 | 14.4 | 17.8 |
| `bangla-speech-processing/BanglaASR` | beam5 | banglamuse (25) | 37.0 | 12.8 | 16.9 | 37.0 | 12.8 | 16.9 |
| `bangla-speech-processing/BanglaASR` | beam5 | sib_fleurs_bn (25) | 38.9 | 14.8 | 18.0 | 38.9 | 14.9 | 18.1 |
| `bangla-speech-processing/BanglaASR` | beam5 | sib_fleurs_clean (5) | 19.1 | 4.1 | 6.2 | 19.1 | 4.2 | 6.4 |
| `openai/whisper-large-v3` | greedy | all (50) | 68.2 | 26.1 | 33.9 | 68.2 | 25.5 | 33.2 |
| `openai/whisper-large-v3` | greedy | banglamuse (25) | 67.3 | 27.3 | 35.7 | 67.3 | 26.4 | 34.3 |
| `openai/whisper-large-v3` | greedy | sib_fleurs_bn (25) | 68.5 | 25.8 | 33.4 | 68.5 | 25.2 | 32.8 |
| `openai/whisper-large-v3` | greedy | sib_fleurs_clean (5) | 63.8 | 20.1 | 28.3 | 63.8 | 19.5 | 27.3 |
| `openai/whisper-large-v3` | beam5 | all (50) | 65.9 | 24.4 | 31.4 | 65.9 | 23.6 | 30.2 |
| `openai/whisper-large-v3` | beam5 | banglamuse (25) | 63.0 | 24.2 | 31.0 | 63.0 | 23.5 | 29.9 |
| `openai/whisper-large-v3` | beam5 | sib_fleurs_bn (25) | 67.0 | 24.5 | 31.5 | 67.0 | 23.7 | 30.4 |
| `openai/whisper-large-v3` | beam5 | sib_fleurs_clean (5) | 64.9 | 20.3 | 28.3 | 64.9 | 19.4 | 27.1 |

## Where the word errors come from (strict view, all clips)

Substitutions + deletions + insertions = WER. A WER above 100 % means insertions: the model wrote more words than were spoken (repetition loops, or text in another script).

| Model | Config | Substitutions % | Deletions % | Insertions % | WER % |
| --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | 90.8 | 9.2 | 33.9 | 133.9 |
| `openai/whisper-base` | beam5 | 90.4 | 9.6 | 127.8 | 227.8 |
| `openai/whisper-large-v3-turbo` | greedy | 70.3 | 6.8 | 13.2 | 90.2 |
| `openai/whisper-large-v3-turbo` | beam5 | 66.7 | 6.9 | 8.5 | 82.2 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | 38.9 | 7.1 | 2.3 | 48.2 |
| `bangla-speech-processing/BanglaASR` | greedy | 34.1 | 2.9 | 4.2 | 41.2 |
| `bangla-speech-processing/BanglaASR` | beam5 | 32.2 | 3.1 | 3.2 | 38.4 |
| `openai/whisper-large-v3` | greedy | 58.5 | 1.4 | 8.2 | 68.2 |
| `openai/whisper-large-v3` | beam5 | 55.8 | 1.8 | 8.4 | 65.9 |

## Number-parser log (primary view, all 50 clips)

| Model | Config | References | Hypotheses |
| --- | --- | --- | --- |
| `openai/whisper-base` | greedy | 8 converted, 2 unchanged (year 1, year_like 1) | 0 converted, 4 unchanged (mixed_string 3, range 1) |
| `openai/whisper-base` | beam5 | 8 converted, 2 unchanged (year 1, year_like 1) | 0 converted, 3 unchanged (mixed_string 3) |
| `openai/whisper-large-v3-turbo` | greedy | 8 converted, 2 unchanged (year 1, year_like 1) | 8 converted, 9 unchanged (ambiguous_word 1, mixed_string 8) |
| `openai/whisper-large-v3-turbo` | beam5 | 8 converted, 2 unchanged (year 1, year_like 1) | 7 converted, 1 unchanged (year_like 1) |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | 8 converted, 2 unchanged (year 1, year_like 1) | 4 converted, 3 unchanged (mixed_string 1, year 1, year_like 1) |
| `bangla-speech-processing/BanglaASR` | greedy | 8 converted, 2 unchanged (year 1, year_like 1) | 7 converted, 0 unchanged (none) |
| `bangla-speech-processing/BanglaASR` | beam5 | 8 converted, 2 unchanged (year 1, year_like 1) | 7 converted, 0 unchanged (none) |
| `openai/whisper-large-v3` | greedy | 8 converted, 2 unchanged (year 1, year_like 1) | 10 converted, 1 unchanged (year_like 1) |
| `openai/whisper-large-v3` | beam5 | 8 converted, 2 unchanged (year 1, year_like 1) | 11 converted, 1 unchanged (year_like 1) |

## Decoding

- **Language and task are forced for every Whisper-family research run:** `language="bn"`, `task="transcribe"` (the owner's rule). The model's own language detection is never used, so a result here does not say how a model behaves when it must guess the language; script share still shows whether a forced-Bengali model writes Bengali.
- Configs: `greedy` (1 beam) and `beam5` (5 beams), both without sampling; fp16 on GPU, batch size 1. XLS-R: greedy CTC (argmax), no language model.

Decoder prompt the model actually received on its first step (read from a forward hook before each config; the run stops if it is not `<|startoftranscript|><|bn|><|transcribe|>...`):

- `openai/whisper-base` / greedy: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `openai/whisper-base` / beam5: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `openai/whisper-large-v3-turbo` / greedy: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `openai/whisper-large-v3-turbo` / beam5: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `bangla-speech-processing/BanglaASR` / greedy: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `bangla-speech-processing/BanglaASR` / beam5: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `openai/whisper-large-v3` / greedy: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`
- `openai/whisper-large-v3` / beam5: `<|startoftranscript|><|bn|><|transcribe|><|notimestamps|>`

## Run

- run_id: 3f0320794d24
- device: cuda
- gpu: Tesla T4
- visible_gpus: 1
- whisper_decoding: language=bn, task=transcribe, forced for every run
- transformers: 5.20.2
- torch: 2.11.0+cu130
- resumed_from: None
- records: 450
- session_wall_clock_hours: 0.333
- note_on_gpu_hours: wall clock of this notebook session; the Kaggle quota page is the authority
- smoke: False

## Reading these numbers

- Contamination column is from `model_contamination.md`. Whisper-family results on SIB-Fleurs carry its caveat: FLEURS train text cannot be ruled out of web-scale training data.
- `arijitx/wav2vec2-xls-r-300m-bengali` is decoded greedily, without the n-gram language model.
- Timings come from one GPU session; the first clip of each config is preceded by a warm-up call that is not recorded.
