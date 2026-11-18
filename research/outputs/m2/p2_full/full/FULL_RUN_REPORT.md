# P2 full run, all five systems: reported test set

Scored with the frozen normaliser v1.0.2 (`m2_common`). Reported test set: every recording outside `asr_dev`, without the 8 SIB-Fleurs recordings over 30 s. WER and CER are percentages pooled over recordings; intervals are 95 % percentile intervals with whole sentence groups resampled (5,000 draws). CER = code points; CER-g = grapheme clusters (secondary). `sib_fleurs_clean` = SIB-Fleurs recordings whose sentence is in FLEURS dev or test.

## Integrity

| Run | Records | Expected | Missing | Duplicated | Unexpected | `asr_dev` | Excluded | Empty hypotheses | OK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t1_base | 5756 | 5756 | 0 | 0 | 0 | 0 | 0 | 5 | yes |
| t2_turbo | 5756 | 5756 | 0 | 0 | 0 | 0 | 0 | 2 | yes |
| t3_xlsr | 5756 | 5756 | 0 | 0 | 0 | 0 | 0 | 0 | yes |
| t4_banglaasr | 5756 | 5756 | 0 | 0 | 0 | 0 | 0 | 0 | yes |
| t5_lv3_banglamuse | 3752 | 3752 | 0 | 0 | 0 | 0 | 0 | 0 | yes |
| t5_lv3_sib | 2004 | 2004 | 0 | 0 | 0 | 0 | 0 | 0 | yes |

## WER and CER, both views

| Model | Config | Scope | n | Primary WER [95 %] | Primary CER | Strict WER [95 %] | Strict CER [95 %] | Strict CER-g |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | all | 5,756 | 218.5 [207.8, 229.8] | 173.1 | 218.3 [207.5, 229.5] | 173.2 [166.4, 180.3] | 261.2 |
| `openai/whisper-base` | greedy | banglamuse | 3,752 | 201.5 [185.5, 218.4] | 166.0 | 201.5 [185.5, 218.4] | 166.1 [153.9, 178.4] | 240.5 |
| `openai/whisper-base` | greedy | sib_fleurs_bn | 2,004 | 229.0 [214.1, 244.4] | 177.2 | 228.6 [213.7, 244.0] | 177.3 [168.3, 186.0] | 273.4 |
| `openai/whisper-base` | greedy | sib_fleurs_clean | 606 | 189.2 [165.0, 215.8] | 141.9 | 188.9 [164.8, 215.5] | 141.7 [130.6, 153.5] | 219.8 |
| `openai/whisper-large-v3-turbo` | greedy | all | 5,756 | 100.7 [98.4, 103.0] | 58.4 | 100.7 [98.4, 103.1] | 58.0 [56.0, 60.0] | 60.9 |
| `openai/whisper-large-v3-turbo` | greedy | banglamuse | 3,752 | 101.1 [97.5, 105.1] | 64.3 | 101.1 [97.5, 105.1] | 63.9 [60.1, 67.7] | 59.9 |
| `openai/whisper-large-v3-turbo` | greedy | sib_fleurs_bn | 2,004 | 100.5 [97.7, 103.3] | 55.1 | 100.4 [97.7, 103.3] | 54.6 [52.4, 56.8] | 61.5 |
| `openai/whisper-large-v3-turbo` | greedy | sib_fleurs_clean | 606 | 98.7 [93.5, 104.6] | 49.8 | 98.7 [93.5, 104.7] | 48.6 [45.1, 52.3] | 54.2 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | all | 5,756 | 43.9 [42.9, 44.9] | 14.5 | 44.1 [43.0, 45.1] | 14.1 [13.5, 14.6] | 19.5 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | banglamuse | 3,752 | 27.6 [26.7, 28.5] | 7.4 | 27.6 [26.7, 28.5] | 7.3 [7.0, 7.6] | 10.0 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | sib_fleurs_bn | 2,004 | 54.0 [52.9, 55.2] | 18.4 | 54.3 [53.1, 55.4] | 17.9 [17.2, 18.7] | 25.1 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | sib_fleurs_clean | 606 | 48.4 [46.4, 50.5] | 14.3 | 48.5 [46.5, 50.7] | 13.7 [12.8, 14.6] | 20.7 |
| `bangla-speech-processing/BanglaASR` | greedy | all | 5,756 | 37.0 [36.2, 37.8] | 13.0 | 37.3 [36.5, 38.1] | 13.0 [12.5, 13.5] | 16.1 |
| `bangla-speech-processing/BanglaASR` | greedy | banglamuse | 3,752 | 35.7 [34.6, 36.7] | 10.6 | 35.7 [34.6, 36.7] | 10.5 [10.1, 10.9] | 13.8 |
| `bangla-speech-processing/BanglaASR` | greedy | sib_fleurs_bn | 2,004 | 37.9 [36.8, 39.0] | 14.3 | 38.3 [37.2, 39.4] | 14.4 [13.7, 15.2] | 17.5 |
| `bangla-speech-processing/BanglaASR` | greedy | sib_fleurs_clean | 606 | 32.8 [30.9, 34.8] | 12.2 | 33.1 [31.2, 35.1] | 12.3 [10.9, 13.7] | 15.1 |
| `openai/whisper-large-v3` | beam5 | all | 5,756 | 73.9 [72.3, 75.7] | 25.9 | 74.0 [72.4, 75.9] | 25.8 [25.1, 26.5] | 34.4 |
| `openai/whisper-large-v3` | beam5 | banglamuse | 3,752 | 68.9 [67.5, 70.4] | 22.8 | 68.9 [67.5, 70.4] | 22.5 [21.9, 23.2] | 30.1 |
| `openai/whisper-large-v3` | beam5 | sib_fleurs_bn | 2,004 | 76.9 [74.5, 79.8] | 27.7 | 77.2 [74.7, 80.0] | 27.6 [26.7, 28.8] | 36.9 |
| `openai/whisper-large-v3` | beam5 | sib_fleurs_clean | 606 | 74.5 [71.4, 78.9] | 25.3 | 74.6 [71.5, 79.0] | 25.2 [23.8, 26.8] | 34.2 |

## Speed, memory, script share (all recordings of the run)

| Model | Config | Contamination | s/clip (mean, median) | RTF | Peak VRAM (GB) | Load (s) | Bengali % | Latin % | Other % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | Unknown, cannot be ruled out | 0.45, 0.18 | 0.065 | 0.19 | 17.2 | 0.0 | 86.4 | 13.6 |
| `openai/whisper-large-v3-turbo` | greedy | Unknown, cannot be ruled out | 0.89, 0.59 | 0.129 | 1.69 | 24.1 | 80.6 | 5.4 | 14.0 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | Flagged (OpenSLR 53), zero overlap measured; no language model | 0.12, 0.07 | 0.017 | 1.85 | 23.7 | 100.0 | 0.0 | 0.0 |
| `bangla-speech-processing/BanglaASR` | greedy | Clean, zero overlap measured | 1.43, 0.89 | 0.207 | 0.59 | 21.9 | 100.0 | 0.0 | 0.0 |
| `openai/whisper-large-v3` | beam5 | Unknown, cannot be ruled out | 7.01, 4.58 | 1.014 | 4.73 | 74.6 | 97.6 | 2.4 | 0.0 |

## Where the word errors come from (strict view, all recordings)

| Model | Config | Substitutions % | Deletions % | Insertions % | WER % |
| --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | 93.5 | 6.4 | 118.4 | 218.3 |
| `openai/whisper-large-v3-turbo` | greedy | 73.9 | 7.0 | 19.8 | 100.7 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | 36.1 | 5.5 | 2.5 | 44.1 |
| `bangla-speech-processing/BanglaASR` | greedy | 30.5 | 3.4 | 3.3 | 37.3 |
| `openai/whisper-large-v3` | beam5 | 61.8 | 1.9 | 10.3 | 74.0 |

## Number-parser log (primary view, all recordings)

| Model | Config | References | Hypotheses |
| --- | --- | --- | --- |
| `openai/whisper-base` | greedy | 1209 converted, 372 unchanged (ambiguous_word 48, bare_multiplier 29, decimal 18, mixed_string 83, ordinal 13, percentage 20, range 22, year 97, year_like 42) | 1703 converted, 1691 unchanged (bare_multiplier 1, decimal 155, mixed_string 806, ordinal 186, percentage 49, range 267, year_like 227) |
| `openai/whisper-large-v3-turbo` | greedy | 1209 converted, 372 unchanged (ambiguous_word 48, bare_multiplier 29, decimal 18, mixed_string 83, ordinal 13, percentage 20, range 22, year 97, year_like 42) | 1186 converted, 305 unchanged (ambiguous_word 15, bare_multiplier 27, decimal 11, mixed_string 174, percentage 1, phone_or_code 5, range 28, unparsable_sequence 4, year 10, year_like 30) |
| `arijitx/wav2vec2-xls-r-300m-bengali` | ctc_greedy | 1209 converted, 372 unchanged (ambiguous_word 48, bare_multiplier 29, decimal 18, mixed_string 83, ordinal 13, percentage 20, range 22, year 97, year_like 42) | 889 converted, 406 unchanged (ambiguous_word 35, bare_multiplier 28, decimal 1, mixed_string 240, ordinal 14, percentage 2, phone_or_code 12, unparsable_sequence 1, year 61, year_like 12) |
| `bangla-speech-processing/BanglaASR` | greedy | 1209 converted, 372 unchanged (ambiguous_word 48, bare_multiplier 29, decimal 18, mixed_string 83, ordinal 13, percentage 20, range 22, year 97, year_like 42) | 1038 converted, 75 unchanged (ambiguous_word 23, bare_multiplier 35, decimal 7, percentage 4, unparsable_sequence 4, year 2) |
| `openai/whisper-large-v3` | beam5 | 1209 converted, 372 unchanged (ambiguous_word 48, bare_multiplier 29, decimal 18, mixed_string 83, ordinal 13, percentage 20, range 22, year 97, year_like 42) | 1313 converted, 215 unchanged (ambiguous_word 20, bare_multiplier 29, decimal 12, mixed_string 35, percentage 1, range 8, unparsable_sequence 2, year 55, year_like 53) |

## BanglaMUSE replication check (strict view, reported test set)

Published WER, tolerance ±0.05. The check compares strict-view WER; grapheme CER is shown for the record.

| Model | Published WER | Our strict WER [95 %] | Difference | Within tolerance | Our strict CER-g |
| --- | --- | --- | --- | --- | --- |
| `openai/whisper-large-v3` | 0.687 | 0.689 [0.675, 0.704] | +0.002 | yes | 0.301 |
| `arijitx/wav2vec2-xls-r-300m-bengali` | 0.276 | 0.276 [0.267, 0.285] | +0.000 | yes | 0.100 |

## Software and hardware, per kernel

| Kernel | Python | torch | transformers | CUDA | GPU | Driver | OS | pip set (SHA-256, first 12) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t1_base | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |
| t2_turbo | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |
| t3_xlsr | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |
| t4_banglaasr | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |
| t5_lv3_banglamuse | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |
| t5_lv3_sib | 3.13.16 | 2.11.0+cu130 | 5.20.2 | 13.0 | Tesla T4 | 580.178.04 | Ubuntu 24.04.4 LTS | 61d274f16926 |

