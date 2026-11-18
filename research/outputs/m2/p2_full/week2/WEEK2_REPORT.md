# P2 full run, week 2: whisper-large-v3 beam5, reported test set

Scored with the frozen normaliser v1.0.2 (`m2_common`). Reported test set: every recording outside `asr_dev`, without the 8 SIB-Fleurs recordings over 30 s. WER and CER are percentages pooled over recordings; intervals are 95 % percentile intervals with whole sentence groups resampled (5,000 draws). CER = code points; CER-g = grapheme clusters (secondary). `sib_fleurs_clean` = SIB-Fleurs recordings whose sentence is in FLEURS dev or test.

## Integrity

| Run | Records | Expected | Missing | Duplicated | Unexpected | `asr_dev` | Excluded | Empty hypotheses | OK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t5_lv3_banglamuse | 3752 | 3752 | 0 | 0 | 0 | 0 | 0 | 0 | yes |
| t5_lv3_sib | 2004 | 2004 | 0 | 0 | 0 | 0 | 0 | 0 | yes |

## WER and CER, both views

| Model | Config | Scope | n | Primary WER [95 %] | Primary CER | Strict WER [95 %] | Strict CER [95 %] | Strict CER-g |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-large-v3` | beam5 | all | 5,756 | 73.9 [72.3, 75.7] | 25.9 | 74.0 [72.4, 75.9] | 25.8 [25.1, 26.5] | 34.4 |
| `openai/whisper-large-v3` | beam5 | banglamuse | 3,752 | 68.9 [67.5, 70.4] | 22.8 | 68.9 [67.5, 70.4] | 22.5 [21.9, 23.2] | 30.1 |
| `openai/whisper-large-v3` | beam5 | sib_fleurs_bn | 2,004 | 76.9 [74.5, 79.8] | 27.7 | 77.2 [74.7, 80.0] | 27.6 [26.7, 28.8] | 36.9 |
| `openai/whisper-large-v3` | beam5 | sib_fleurs_clean | 606 | 74.5 [71.4, 78.9] | 25.3 | 74.6 [71.5, 79.0] | 25.2 [23.8, 26.8] | 34.2 |

## Speed, memory, script share (all recordings of the run)

| Model | Config | Contamination | s/clip (mean, median) | RTF | Peak VRAM (GB) | Load (s) | Bengali % | Latin % | Other % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-large-v3` | beam5 | Unknown, cannot be ruled out | 7.01, 4.58 | 1.014 | 4.73 | 74.6 | 97.6 | 2.4 | 0.0 |

## Where the word errors come from (strict view, all recordings)

| Model | Config | Substitutions % | Deletions % | Insertions % | WER % |
| --- | --- | --- | --- | --- | --- |
| `openai/whisper-large-v3` | beam5 | 61.8 | 1.9 | 10.3 | 74.0 |

## Number-parser log (primary view, all recordings)

| Model | Config | References | Hypotheses |
| --- | --- | --- | --- |
| `openai/whisper-large-v3` | beam5 | 1209 converted, 372 unchanged (ambiguous_word 48, bare_multiplier 29, decimal 18, mixed_string 83, ordinal 13, percentage 20, range 22, year 97, year_like 42) | 1313 converted, 215 unchanged (ambiguous_word 20, bare_multiplier 29, decimal 12, mixed_string 35, percentage 1, range 8, unparsable_sequence 2, year 55, year_like 53) |

## BanglaMUSE replication check (strict view, reported test set)

Published WER, tolerance ±0.05. The check compares strict-view WER; grapheme CER is shown for the record.

| Model | Published WER | Our strict WER [95 %] | Difference | Within tolerance | Our strict CER-g |
| --- | --- | --- | --- | --- | --- |
| `openai/whisper-large-v3` | 0.687 | 0.689 [0.675, 0.704] | +0.002 | yes | 0.301 |

## Software and hardware, per kernel

| Kernel | Python | torch | transformers | CUDA | GPU | Driver | OS | pip set (SHA-256, first 12) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t5_lv3_banglamuse | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |
| t5_lv3_sib | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |

## GPU hours and run notes

| Kernel | Notebook wall clock (h) | Quota delta (h) | Gap (h) | Kaggle final status |
| --- | --- | --- | --- | --- |
| t5_lv3_banglamuse | 4.440 | 4.45 (8.35 to 12.80) | +0.010 | COMPLETE |
| t5_lv3_sib | 6.846 | 6.85 (12.80 to 19.65) | +0.004 | COMPLETE |

- Estimates were 4.25 h and 7.49 h; the kernels took 4.44 h and 6.85 h. Both were gated before the push (17.20 h remaining against 8.49 h needed for the second). Quota was flat on two checks a minute apart after each run; no session was left open.
- Decoding is beam5 for whisper-large-v3, from the confirmation run's decision file. Both datasets ran as separate kernels with the same pip set (SHA-256 61d274f16926), the same model revision (06f233fe) and no change from the pilot or any week-1 kernel (`env-compare`: no change).
- Empty hypotheses: none in either run. The 8 SIB-Fleurs recordings over 30 s were not decoded (longest decoded 29.46 s); `asr_dev` recordings were not decoded.
- The BanglaMUSE replication check is within tolerance. The contamination column stays 'Unknown, cannot be ruled out' for the Whisper checkpoints.
