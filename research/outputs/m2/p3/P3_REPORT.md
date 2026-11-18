# P3 report: downstream classification on gold versus ASR transcripts

Specification: `P3_SPEC.md`, frozen at `3a7394c` plus amendment 2 (the character-level CNN, frozen at `bc8df01`; SHA-256 of the file `7e271f680414`). Final report, all five systems.

## Settings and checks

- Classifiers: `gold_gate.make_model("char")`, `make_model("word")` and a character-level CNN trained from scratch (spec section 10), trained on gold transcripts (strict view) with the frozen sentence-grouped 5 folds; `asr_dev` sentences stay in training and are in no test set. The same fold model scores gold and every ASR system.
- Intervals: paired 95 % sentence-group bootstrap, 5,000 draws, seed 20261118, the same draws for gold, every system and every classifier within a scope.
- Reported test recordings: 3,752 BanglaMUSE and 2,004 SIB-Fleurs (606 in the clean subset); `asr_dev` and the 8 recordings over 30 s are excluded.
- Systems and decoding (`decoding_decision.json`): turbo (greedy); XLS-R 300m Bengali (CTC); BanglaASR (greedy); whisper-large-v3 (beam5); whisper-base (greedy).
- Stop conditions of spec section 9: **all passed** (frozen hashes, exactly one hypothesis per reported recording per system, gold predictions identical to the gold gate without the 8 recordings for char and word, no `asr_dev` or excluded recording scored). Amendment 2: torch present, retrained CNN model bit-identical, runtime guard not triggered.
- Invariance: scoring only ['whisper-base', 'whisper-large-v3-turbo'] gives numbers identical to the full run, bit for bit (checked).
- Gold predictions against the gold gate: banglamuse/primary_folds: 0 of 3,752 differ, banglamuse/neardup_merged_folds: 0 of 3,752 differ, sib_fleurs_bn/primary_folds: 0 of 2,004 differ.
- CNN: Kim-style, 32-dim embedding, widths 3/5/7 x 64 filters, dropout 0.5, Adam 1e-3, batch 32, up to 30 epochs with early stopping (patience 5) on an inner group-level validation split of the training folds, seeds [11, 23, 37] averaged. torch 2.12.1+cpu, 4 threads, deterministic algorithms True; peak memory 484.4 MB; 45 models trained in 6.7 min.

Limitations stated with every result (spec section 8):

- **turbo is greedy, not beam5** (decision 14); its numbers are not the model's best decoding.
- **whisper-base is a failure floor** (decision 15): no Bengali script under forced `bn`. It is listed last in each table, and is outside every fit, ranking and average.
- **FLEURS:** training on FLEURS cannot be ruled out for the Whisper checkpoints and for BanglaASR's Whisper-small base; the SIB-Fleurs clean subset is the comparison free of it.
- **BanglaMUSE:** no system can have been trained on it (every revision predates it) and the source has no published split; the origin of the sentences is undocumented, a low residual risk for web-scale Whisper data, stated once here for every BanglaMUSE comparison.
- Training data per system (from the model cards, spec 1a): **whisper-large-v3-turbo**: FLEURS unverified; BanglaMUSE impossible (predates it). **xls-r-300m-bengali**: FLEURS not named; BanglaMUSE impossible (predates it). **BanglaASR**: FLEURS not named, base unverified; BanglaMUSE impossible (predates it). **whisper-large-v3**: FLEURS unverified; BanglaMUSE impossible (predates it). **whisper-base**: FLEURS unverified; BanglaMUSE impossible (predates it).

## T1. Gold baseline (char and word must equal the gold gate without the 8 recordings)

Point values equal the gold gate's to four decimals in every char and word row. The intervals here use 5,000 draws and seed 20261118, so they differ slightly from the gold gate's 10,000-draw intervals. The CNN is not in the gold gate.

| Scope | Classifier | Recordings | Groups | Macro-F1 | Accuracy | Gold gate macro-F1 | Equal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| banglamuse_published | char | 3752 | 938 | 0.9381 [0.922, 0.953] | 0.9382 [0.922, 0.953] | 0.938 | yes |
| banglamuse_published | word | 3752 | 938 | 0.8811 [0.860, 0.901] | 0.8817 [0.861, 0.902] | 0.881 | yes |
| banglamuse_published | cnn | 3752 | 938 | 0.9040 [0.885, 0.922] | 0.9041 [0.885, 0.922] | n/a | n/a |
| banglamuse_neardup | char | 3752 | 896 | 0.9178 [0.899, 0.935] | 0.9179 [0.899, 0.935] | 0.918 | yes |
| banglamuse_neardup | word | 3752 | 896 | 0.8669 [0.844, 0.889] | 0.8678 [0.845, 0.889] | 0.867 | yes |
| banglamuse_neardup | cnn | 3752 | 896 | 0.9051 [0.886, 0.923] | 0.9051 [0.886, 0.923] | n/a | n/a |
| sib_full | char | 2004 | 928 | 0.6984 [0.663, 0.732] | 0.7350 [0.705, 0.765] | 0.698 | yes |
| sib_full | word | 2004 | 928 | 0.5128 [0.476, 0.550] | 0.5753 [0.543, 0.609] | 0.513 | yes |
| sib_full | cnn | 2004 | 928 | 0.4925 [0.455, 0.528] | 0.5504 [0.518, 0.583] | n/a | n/a |
| sib_clean | char | 606 | 230 | 0.7139 [0.642, 0.775] | 0.7673 [0.710, 0.820] | 0.714 | yes |
| sib_clean | word | 606 | 230 | 0.5006 [0.420, 0.565] | 0.5875 [0.522, 0.649] | 0.501 | yes |
| sib_clean | cnn | 606 | 230 | 0.5116 [0.430, 0.579] | 0.5743 [0.508, 0.639] | n/a | n/a |

## T8. CNN gold sanity check (read before any CNN drop)

Passed when the lower bound of the CNN's gold macro-F1 interval is above the upper bound of the majority-class accuracy interval, decided on each dataset's primary scope (spec 10.6). Nothing was retuned.

| Scope | Decides | CNN gold macro-F1 | Majority accuracy | Char gold macro-F1 | Passed | Per seed | Median best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| banglamuse_published | yes | 0.904 [0.885, 0.922] | 0.501 [0.468, 0.534] | 0.938 | yes | 0.8763|0.8955|0.9029 | 11.000 |
| banglamuse_neardup | no | 0.905 [0.886, 0.923] | 0.498 [0.466, 0.530] | 0.918 | yes | 0.887|0.8923|0.8859 | 14.000 |
| sib_full | yes | 0.492 [0.455, 0.528] | 0.264 [0.234, 0.294] | 0.698 | yes | 0.3828|0.4743|0.4397 | 26.000 |
| sib_clean | no | 0.512 [0.430, 0.579] | 0.294 [0.230, 0.355] | 0.714 | yes | 0.427|0.442|0.4527 | 26.000 |

Truncated texts (longer than the fold's maximum length *L*; the same rule for every condition):

| Scope | Condition | Truncated | Recordings | Share |
| --- | --- | --- | --- | --- |
| banglamuse_published | gold | 28 | 3752 | 0.007 |
| banglamuse_published | whisper-large-v3-turbo | 218 | 3752 | 0.058 |
| banglamuse_published | xls-r-300m-bengali | 21 | 3752 | 0.006 |
| banglamuse_published | BanglaASR | 25 | 3752 | 0.007 |
| banglamuse_published | whisper-large-v3 | 32 | 3752 | 0.009 |
| banglamuse_published | whisper-base | 219 | 3752 | 0.058 |
| banglamuse_neardup | gold | 28 | 3752 | 0.007 |
| banglamuse_neardup | whisper-large-v3-turbo | 217 | 3752 | 0.058 |
| banglamuse_neardup | xls-r-300m-bengali | 21 | 3752 | 0.006 |
| banglamuse_neardup | BanglaASR | 25 | 3752 | 0.007 |
| banglamuse_neardup | whisper-large-v3 | 30 | 3752 | 0.008 |
| banglamuse_neardup | whisper-base | 206 | 3752 | 0.055 |
| sib_full | gold | 13 | 2004 | 0.006 |
| sib_full | whisper-large-v3-turbo | 15 | 2004 | 0.007 |
| sib_full | xls-r-300m-bengali | 10 | 2004 | 0.005 |
| sib_full | BanglaASR | 0 | 2004 | 0.000 |
| sib_full | whisper-large-v3 | 8 | 2004 | 0.004 |
| sib_full | whisper-base | 360 | 2004 | 0.180 |
| sib_clean | gold | 6 | 606 | 0.010 |
| sib_clean | whisper-large-v3-turbo | 3 | 606 | 0.005 |
| sib_clean | xls-r-300m-bengali | 6 | 606 | 0.010 |
| sib_clean | BanglaASR | 0 | 606 | 0.000 |
| sib_clean | whisper-large-v3 | 1 | 606 | 0.002 |
| sib_clean | whisper-base | 74 | 606 | 0.122 |

## T2. Main result: macro-F1 drop (gold minus ASR)

A positive drop means the ASR text is classified worse. Intervals are 95 % paired bootstrap intervals. The last rows of each block are the failure floor.

### BanglaMUSE (published grouping)

| System | Classifier | Gold macro-F1 | ASR macro-F1 | Drop [95 %] | Gold acc. | ASR acc. | Empty hyp. | Training data |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| turbo (greedy) | char | 0.938 | 0.763 | +0.175 [+0.154, +0.197] | 0.938 | 0.765 | 2 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| turbo (greedy) | word | 0.881 | 0.656 | +0.225 [+0.198, +0.251] | 0.882 | 0.662 | 2 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| turbo (greedy) | cnn | 0.904 | 0.728 | +0.176 [+0.154, +0.198] | 0.904 | 0.732 | 2 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | char | 0.938 | 0.920 | +0.018 [+0.010, +0.027] | 0.938 | 0.920 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | word | 0.881 | 0.853 | +0.028 [+0.017, +0.039] | 0.882 | 0.854 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | cnn | 0.904 | 0.882 | +0.022 [+0.013, +0.031] | 0.904 | 0.882 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | char | 0.938 | 0.914 | +0.025 [+0.014, +0.035] | 0.938 | 0.914 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | word | 0.881 | 0.841 | +0.040 [+0.027, +0.053] | 0.882 | 0.842 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | cnn | 0.904 | 0.870 | +0.034 [+0.023, +0.044] | 0.904 | 0.870 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | char | 0.938 | 0.872 | +0.066 [+0.051, +0.081] | 0.938 | 0.872 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | word | 0.881 | 0.782 | +0.099 [+0.080, +0.120] | 0.882 | 0.782 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | cnn | 0.904 | 0.835 | +0.070 [+0.053, +0.085] | 0.904 | 0.835 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | char | 0.938 | 0.334 | +0.605 [+0.582, +0.626] | 0.938 | 0.500 | 3 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | word | 0.881 | 0.334 | +0.548 [+0.520, +0.574] | 0.882 | 0.500 | 3 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | cnn | 0.904 | 0.495 | +0.408 [+0.372, +0.444] | 0.904 | 0.500 | 3 | FLEURS unverified; BanglaMUSE impossible (predates it) |

### SIB-Fleurs full

| System | Classifier | Gold macro-F1 | ASR macro-F1 | Drop [95 %] | Gold acc. | ASR acc. | Empty hyp. | Training data |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| turbo (greedy) | char | 0.698 | 0.350 | +0.348 [+0.312, +0.384] | 0.735 | 0.430 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| turbo (greedy) | word | 0.513 | 0.226 | +0.287 [+0.248, +0.325] | 0.575 | 0.337 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| turbo (greedy) | cnn | 0.492 | 0.232 | +0.261 [+0.222, +0.299] | 0.550 | 0.312 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | char | 0.698 | 0.604 | +0.095 [+0.071, +0.119] | 0.735 | 0.651 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | word | 0.513 | 0.377 | +0.136 [+0.106, +0.166] | 0.575 | 0.465 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | cnn | 0.492 | 0.422 | +0.070 [+0.044, +0.097] | 0.550 | 0.498 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | char | 0.698 | 0.638 | +0.060 [+0.040, +0.080] | 0.735 | 0.680 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | word | 0.513 | 0.451 | +0.062 [+0.037, +0.087] | 0.575 | 0.519 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | cnn | 0.492 | 0.426 | +0.066 [+0.040, +0.092] | 0.550 | 0.495 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | char | 0.698 | 0.474 | +0.224 [+0.192, +0.258] | 0.735 | 0.539 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | word | 0.513 | 0.317 | +0.195 [+0.158, +0.233] | 0.575 | 0.412 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | cnn | 0.492 | 0.322 | +0.171 [+0.136, +0.204] | 0.550 | 0.414 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | char | 0.698 | 0.070 | +0.628 [+0.591, +0.662] | 0.735 | 0.265 | 2 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | word | 0.513 | 0.079 | +0.434 [+0.396, +0.472] | 0.575 | 0.252 | 2 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | cnn | 0.492 | 0.117 | +0.376 [+0.335, +0.416] | 0.550 | 0.233 | 2 | FLEURS unverified; BanglaMUSE impossible (predates it) |

### SIB-Fleurs clean subset (FLEURS dev+test) (sensitivity)

| System | Classifier | Gold macro-F1 | ASR macro-F1 | Drop [95 %] | Gold acc. | ASR acc. | Empty hyp. | Training data |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| turbo (greedy) | char | 0.714 | 0.402 | +0.312 [+0.243, +0.377] | 0.767 | 0.487 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| turbo (greedy) | word | 0.501 | 0.251 | +0.249 [+0.176, +0.315] | 0.588 | 0.370 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| turbo (greedy) | cnn | 0.512 | 0.254 | +0.258 [+0.175, +0.334] | 0.574 | 0.335 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | char | 0.714 | 0.621 | +0.092 [+0.049, +0.138] | 0.767 | 0.693 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | word | 0.501 | 0.422 | +0.079 [+0.027, +0.129] | 0.588 | 0.513 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| XLS-R 300m Bengali (CTC) | cnn | 0.512 | 0.487 | +0.024 [-0.023, +0.071] | 0.574 | 0.559 | 0 | FLEURS not named; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | char | 0.714 | 0.666 | +0.047 [+0.011, +0.089] | 0.767 | 0.728 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | word | 0.501 | 0.453 | +0.047 [+0.000, +0.093] | 0.588 | 0.536 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| BanglaASR (greedy) | cnn | 0.512 | 0.470 | +0.042 [-0.009, +0.093] | 0.574 | 0.553 | 0 | FLEURS not named, base unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | char | 0.714 | 0.503 | +0.211 [+0.142, +0.279] | 0.767 | 0.579 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | word | 0.501 | 0.337 | +0.164 [+0.091, +0.233] | 0.588 | 0.441 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-large-v3 (beam5) | cnn | 0.512 | 0.319 | +0.193 [+0.120, +0.260] | 0.574 | 0.417 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | char | 0.714 | 0.072 | +0.642 [+0.569, +0.703] | 0.767 | 0.292 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | word | 0.501 | 0.086 | +0.415 [+0.329, +0.485] | 0.588 | 0.277 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |
| whisper-base (greedy) [failure floor] | cnn | 0.512 | 0.137 | +0.374 [+0.287, +0.452] | 0.574 | 0.277 | 0 | FLEURS unverified; BanglaMUSE impossible (predates it) |

## T3. Char versus word

drop(word) minus drop(char); positive means the word classifier loses more. It is read as "word loses more" only when the interval lies above zero.

| Scope | System | Drop char | Drop word | Word minus char [95 %] | Word loses more | Char loses more |
| --- | --- | --- | --- | --- | --- | --- |
| banglamuse_published | turbo (greedy) | 0.175 | 0.225 | +0.049 [+0.024, +0.074] | yes | no |
| banglamuse_published | XLS-R 300m Bengali (CTC) | 0.018 | 0.028 | +0.010 [-0.003, +0.022] | no | no |
| banglamuse_published | BanglaASR (greedy) | 0.025 | 0.040 | +0.015 [-0.000, +0.031] | no | no |
| banglamuse_published | whisper-large-v3 (beam5) | 0.066 | 0.099 | +0.034 [+0.012, +0.055] | yes | no |
| banglamuse_published | whisper-base (greedy) [failure floor] | 0.605 | 0.548 | -0.057 [-0.075, -0.040] | no | yes |
| sib_full | turbo (greedy) | 0.348 | 0.287 | -0.061 [-0.105, -0.020] | no | yes |
| sib_full | XLS-R 300m Bengali (CTC) | 0.095 | 0.136 | +0.041 [+0.006, +0.076] | yes | no |
| sib_full | BanglaASR (greedy) | 0.060 | 0.062 | +0.002 [-0.027, +0.031] | no | no |
| sib_full | whisper-large-v3 (beam5) | 0.224 | 0.195 | -0.029 [-0.072, +0.013] | no | no |
| sib_full | whisper-base (greedy) [failure floor] | 0.628 | 0.434 | -0.194 [-0.231, -0.154] | no | yes |
| sib_clean | turbo (greedy) | 0.312 | 0.249 | -0.063 [-0.141, +0.010] | no | no |
| sib_clean | XLS-R 300m Bengali (CTC) | 0.092 | 0.079 | -0.014 [-0.079, +0.050] | no | no |
| sib_clean | BanglaASR (greedy) | 0.047 | 0.047 | -0.000 [-0.057, +0.054] | no | no |
| sib_clean | whisper-large-v3 (beam5) | 0.211 | 0.164 | -0.047 [-0.131, +0.031] | no | no |
| sib_clean | whisper-base (greedy) [failure floor] | 0.642 | 0.415 | -0.227 [-0.303, -0.156] | no | yes |

## T3b. CNN versus char TF-IDF

drop(CNN) minus drop(char), the same paired draws; positive means the CNN loses more. Read as a difference only when the interval excludes zero.

| Scope | System | Drop char | Drop CNN | CNN minus char [95 %] | CNN loses more | Char loses more |
| --- | --- | --- | --- | --- | --- | --- |
| banglamuse_published | turbo (greedy) | 0.175 | 0.176 | +0.001 [-0.022, +0.023] | no | no |
| banglamuse_published | XLS-R 300m Bengali (CTC) | 0.018 | 0.022 | +0.004 [-0.007, +0.014] | no | no |
| banglamuse_published | BanglaASR (greedy) | 0.025 | 0.034 | +0.009 [-0.004, +0.022] | no | no |
| banglamuse_published | whisper-large-v3 (beam5) | 0.066 | 0.070 | +0.004 [-0.013, +0.020] | no | no |
| banglamuse_published | whisper-base (greedy) [failure floor] | 0.605 | 0.408 | -0.196 [-0.234, -0.158] | no | yes |
| sib_full | turbo (greedy) | 0.348 | 0.261 | -0.087 [-0.132, -0.044] | no | yes |
| sib_full | XLS-R 300m Bengali (CTC) | 0.095 | 0.070 | -0.025 [-0.059, +0.009] | no | no |
| sib_full | BanglaASR (greedy) | 0.060 | 0.066 | +0.006 [-0.025, +0.036] | no | no |
| sib_full | whisper-large-v3 (beam5) | 0.224 | 0.171 | -0.053 [-0.095, -0.014] | no | yes |
| sib_full | whisper-base (greedy) [failure floor] | 0.628 | 0.376 | -0.252 [-0.294, -0.212] | no | yes |
| sib_clean | turbo (greedy) | 0.312 | 0.258 | -0.054 [-0.144, +0.028] | no | no |
| sib_clean | XLS-R 300m Bengali (CTC) | 0.092 | 0.024 | -0.068 [-0.131, -0.004] | no | yes |
| sib_clean | BanglaASR (greedy) | 0.047 | 0.042 | -0.005 [-0.060, +0.050] | no | no |
| sib_clean | whisper-large-v3 (beam5) | 0.211 | 0.193 | -0.018 [-0.107, +0.066] | no | no |
| sib_clean | whisper-base (greedy) [failure floor] | 0.642 | 0.374 | -0.267 [-0.345, -0.186] | no | yes |

## T4. SIB-Fleurs without the `entertainment` class

No retraining: the 7-class predictions are unchanged. "Without" is the mean F1 of the other six classes from the same confusion matrix. Gold F1 of `entertainment` is already low (0.46 char, 0.16 word on the full set; 0.34 and 0.10 on the clean subset), so a drop there says little about ASR.

### SIB-Fleurs full

| Condition | Classifier | Macro-F1 with | without | Drop with | Drop without |
| --- | --- | --- | --- | --- | --- |
| gold | char | 0.698 [0.663, 0.732] | 0.738 [0.703, 0.770] | - | - |
| gold | word | 0.513 [0.476, 0.550] | 0.572 [0.532, 0.610] | - | - |
| gold | cnn | 0.492 [0.455, 0.528] | 0.540 [0.501, 0.577] | - | - |
| turbo (greedy) | char | 0.350 [0.321, 0.378] | 0.384 [0.352, 0.415] | +0.348 [+0.312, +0.384] | +0.354 [+0.318, +0.390] |
| turbo (greedy) | word | 0.226 [0.202, 0.250] | 0.253 [0.226, 0.280] | +0.287 [+0.248, +0.325] | +0.319 [+0.279, +0.360] |
| turbo (greedy) | cnn | 0.232 [0.209, 0.253] | 0.262 [0.237, 0.286] | +0.261 [+0.222, +0.299] | +0.278 [+0.239, +0.317] |
| XLS-R 300m Bengali (CTC) | char | 0.604 [0.570, 0.636] | 0.643 [0.610, 0.675] | +0.095 [+0.071, +0.119] | +0.094 [+0.069, +0.119] |
| XLS-R 300m Bengali (CTC) | word | 0.377 [0.346, 0.407] | 0.423 [0.389, 0.457] | +0.136 [+0.106, +0.166] | +0.149 [+0.117, +0.181] |
| XLS-R 300m Bengali (CTC) | cnn | 0.422 [0.390, 0.453] | 0.471 [0.436, 0.504] | +0.070 [+0.044, +0.097] | +0.070 [+0.043, +0.097] |
| BanglaASR (greedy) | char | 0.638 [0.604, 0.671] | 0.680 [0.646, 0.712] | +0.060 [+0.040, +0.080] | +0.057 [+0.039, +0.077] |
| BanglaASR (greedy) | word | 0.451 [0.418, 0.484] | 0.503 [0.467, 0.537] | +0.062 [+0.037, +0.087] | +0.069 [+0.042, +0.096] |
| BanglaASR (greedy) | cnn | 0.426 [0.393, 0.459] | 0.479 [0.442, 0.513] | +0.066 [+0.040, +0.092] | +0.061 [+0.034, +0.088] |
| whisper-large-v3 (beam5) | char | 0.474 [0.439, 0.508] | 0.504 [0.468, 0.538] | +0.224 [+0.192, +0.258] | +0.234 [+0.200, +0.268] |
| whisper-large-v3 (beam5) | word | 0.317 [0.287, 0.346] | 0.356 [0.323, 0.388] | +0.195 [+0.158, +0.233] | +0.216 [+0.176, +0.258] |
| whisper-large-v3 (beam5) | cnn | 0.322 [0.295, 0.348] | 0.354 [0.326, 0.380] | +0.171 [+0.136, +0.204] | +0.186 [+0.149, +0.223] |
| whisper-base (greedy) [failure floor] | char | 0.070 [0.061, 0.080] | 0.082 [0.072, 0.094] | +0.628 [+0.591, +0.662] | +0.655 [+0.620, +0.689] |
| whisper-base (greedy) [failure floor] | word | 0.079 [0.067, 0.090] | 0.091 [0.079, 0.105] | +0.434 [+0.396, +0.472] | +0.480 [+0.439, +0.520] |
| whisper-base (greedy) [failure floor] | cnn | 0.117 [0.101, 0.132] | 0.130 [0.113, 0.147] | +0.376 [+0.335, +0.416] | +0.410 [+0.369, +0.451] |

Word minus char, with and without `entertainment`:

| System | With | Without |
| --- | --- | --- |
| turbo (greedy) | -0.061 [-0.105, -0.020] | -0.035 [-0.078, +0.009] |
| XLS-R 300m Bengali (CTC) | +0.041 [+0.006, +0.076] | +0.055 [+0.018, +0.092] |
| BanglaASR (greedy) | +0.002 [-0.027, +0.031] | +0.012 [-0.018, +0.041] |
| whisper-large-v3 (beam5) | -0.029 [-0.072, +0.013] | -0.018 [-0.063, +0.026] |
| whisper-base (greedy) [failure floor] | -0.194 [-0.231, -0.154] | -0.175 [-0.214, -0.136] |

CNN minus char, with and without `entertainment`:

| System | With | Without |
| --- | --- | --- |
| turbo (greedy) | -0.087 [-0.132, -0.044] | -0.076 [-0.123, -0.030] |
| XLS-R 300m Bengali (CTC) | -0.025 [-0.059, +0.009] | -0.025 [-0.059, +0.009] |
| BanglaASR (greedy) | +0.006 [-0.025, +0.036] | +0.004 [-0.027, +0.033] |
| whisper-large-v3 (beam5) | -0.053 [-0.095, -0.014] | -0.047 [-0.091, -0.005] |
| whisper-base (greedy) [failure floor] | -0.252 [-0.294, -0.212] | -0.245 [-0.286, -0.204] |

### SIB-Fleurs clean subset (FLEURS dev+test)

| Condition | Classifier | Macro-F1 with | without | Drop with | Drop without |
| --- | --- | --- | --- | --- | --- |
| gold | char | 0.714 [0.642, 0.775] | 0.776 [0.709, 0.833] | - | - |
| gold | word | 0.501 [0.420, 0.565] | 0.567 [0.480, 0.636] | - | - |
| gold | cnn | 0.512 [0.430, 0.579] | 0.564 [0.482, 0.633] | - | - |
| turbo (greedy) | char | 0.402 [0.344, 0.452] | 0.443 [0.386, 0.494] | +0.312 [+0.243, +0.377] | +0.334 [+0.264, +0.401] |
| turbo (greedy) | word | 0.251 [0.202, 0.296] | 0.288 [0.232, 0.339] | +0.249 [+0.176, +0.315] | +0.279 [+0.197, +0.354] |
| turbo (greedy) | cnn | 0.254 [0.205, 0.299] | 0.292 [0.235, 0.344] | +0.258 [+0.175, +0.334] | +0.271 [+0.186, +0.350] |
| XLS-R 300m Bengali (CTC) | char | 0.621 [0.554, 0.680] | 0.689 [0.619, 0.746] | +0.092 [+0.049, +0.138] | +0.088 [+0.044, +0.135] |
| XLS-R 300m Bengali (CTC) | word | 0.422 [0.349, 0.481] | 0.476 [0.399, 0.541] | +0.079 [+0.027, +0.129] | +0.091 [+0.031, +0.149] |
| XLS-R 300m Bengali (CTC) | cnn | 0.487 [0.416, 0.547] | 0.545 [0.472, 0.607] | +0.024 [-0.023, +0.071] | +0.018 [-0.029, +0.062] |
| BanglaASR (greedy) | char | 0.666 [0.598, 0.724] | 0.739 [0.669, 0.795] | +0.047 [+0.011, +0.089] | +0.037 [+0.003, +0.075] |
| BanglaASR (greedy) | word | 0.453 [0.381, 0.515] | 0.512 [0.436, 0.576] | +0.047 [+0.000, +0.093] | +0.055 [+0.001, +0.108] |
| BanglaASR (greedy) | cnn | 0.470 [0.400, 0.528] | 0.542 [0.462, 0.609] | +0.042 [-0.009, +0.093] | +0.022 [-0.026, +0.073] |
| whisper-large-v3 (beam5) | char | 0.503 [0.430, 0.567] | 0.546 [0.474, 0.610] | +0.211 [+0.142, +0.279] | +0.230 [+0.163, +0.300] |
| whisper-large-v3 (beam5) | word | 0.337 [0.280, 0.389] | 0.387 [0.323, 0.448] | +0.164 [+0.091, +0.233] | +0.180 [+0.096, +0.258] |
| whisper-large-v3 (beam5) | cnn | 0.319 [0.266, 0.368] | 0.361 [0.302, 0.413] | +0.193 [+0.120, +0.260] | +0.203 [+0.124, +0.275] |
| whisper-base (greedy) [failure floor] | char | 0.072 [0.058, 0.088] | 0.084 [0.067, 0.103] | +0.642 [+0.569, +0.703] | +0.692 [+0.625, +0.750] |
| whisper-base (greedy) [failure floor] | word | 0.086 [0.065, 0.109] | 0.100 [0.075, 0.127] | +0.415 [+0.329, +0.485] | +0.467 [+0.376, +0.543] |
| whisper-base (greedy) [failure floor] | cnn | 0.137 [0.105, 0.169] | 0.155 [0.119, 0.190] | +0.374 [+0.287, +0.452] | +0.409 [+0.316, +0.488] |

Word minus char, with and without `entertainment`:

| System | With | Without |
| --- | --- | --- |
| turbo (greedy) | -0.063 [-0.141, +0.010] | -0.054 [-0.135, +0.015] |
| XLS-R 300m Bengali (CTC) | -0.014 [-0.079, +0.050] | +0.003 [-0.069, +0.073] |
| BanglaASR (greedy) | -0.000 [-0.057, +0.054] | +0.018 [-0.043, +0.075] |
| whisper-large-v3 (beam5) | -0.047 [-0.131, +0.031] | -0.050 [-0.136, +0.029] |
| whisper-base (greedy) [failure floor] | -0.227 [-0.303, -0.156] | -0.225 [-0.304, -0.155] |

CNN minus char, with and without `entertainment`:

| System | With | Without |
| --- | --- | --- |
| turbo (greedy) | -0.054 [-0.144, +0.028] | -0.062 [-0.155, +0.023] |
| XLS-R 300m Bengali (CTC) | -0.068 [-0.131, -0.004] | -0.070 [-0.130, -0.011] |
| BanglaASR (greedy) | -0.005 [-0.060, +0.050] | -0.015 [-0.070, +0.039] |
| whisper-large-v3 (beam5) | -0.018 [-0.107, +0.066] | -0.027 [-0.120, +0.058] |
| whisper-base (greedy) [failure floor] | -0.267 [-0.345, -0.186] | -0.283 [-0.370, -0.197] |

## T5. Per-class results

Point values for every scope, classifier, condition and class: `p3_t5_per_class.csv`. Figure F3 shows SIB-Fleurs full.

## T6. BanglaMUSE with near-duplicate sentences merged (sensitivity)

| System | Classifier | Gold macro-F1 | ASR macro-F1 | Drop [95 %] |
| --- | --- | --- | --- | --- |
| turbo (greedy) | char | 0.918 | 0.750 | +0.168 [+0.146, +0.189] |
| turbo (greedy) | word | 0.867 | 0.656 | +0.211 [+0.183, +0.239] |
| turbo (greedy) | cnn | 0.905 | 0.731 | +0.174 [+0.152, +0.195] |
| XLS-R 300m Bengali (CTC) | char | 0.918 | 0.908 | +0.010 [+0.001, +0.019] |
| XLS-R 300m Bengali (CTC) | word | 0.867 | 0.844 | +0.023 [+0.012, +0.035] |
| XLS-R 300m Bengali (CTC) | cnn | 0.905 | 0.879 | +0.026 [+0.017, +0.036] |
| BanglaASR (greedy) | char | 0.918 | 0.900 | +0.018 [+0.007, +0.029] |
| BanglaASR (greedy) | word | 0.867 | 0.832 | +0.035 [+0.021, +0.049] |
| BanglaASR (greedy) | cnn | 0.905 | 0.867 | +0.038 [+0.026, +0.049] |
| whisper-large-v3 (beam5) | char | 0.918 | 0.870 | +0.048 [+0.031, +0.063] |
| whisper-large-v3 (beam5) | word | 0.867 | 0.776 | +0.091 [+0.069, +0.114] |
| whisper-large-v3 (beam5) | cnn | 0.905 | 0.839 | +0.066 [+0.051, +0.081] |
| whisper-base (greedy) [failure floor] | char | 0.918 | 0.334 | +0.584 [+0.560, +0.608] |
| whisper-base (greedy) [failure floor] | word | 0.867 | 0.334 | +0.533 [+0.504, +0.562] |
| whisper-base (greedy) [failure floor] | cnn | 0.905 | 0.496 | +0.409 [+0.372, +0.446] |

## T7. ASR error against drop

One row per system on the primary scopes. The failure floor is the last row of each block and is outside every fit. Strict-view WER and CER of the same recordings.

| Scope | System | WER | CER | Drop char [95 %] | Drop word [95 %] | Drop CNN [95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| banglamuse_published | turbo (greedy) | 1.011 | 0.639 | +0.175 [+0.154, +0.197] | +0.225 [+0.198, +0.251] | +0.176 [+0.154, +0.198] |
| banglamuse_published | XLS-R 300m Bengali (CTC) | 0.276 | 0.073 | +0.018 [+0.010, +0.027] | +0.028 [+0.017, +0.039] | +0.022 [+0.013, +0.031] |
| banglamuse_published | BanglaASR (greedy) | 0.357 | 0.105 | +0.025 [+0.014, +0.035] | +0.040 [+0.027, +0.053] | +0.034 [+0.023, +0.044] |
| banglamuse_published | whisper-large-v3 (beam5) | 0.689 | 0.225 | +0.066 [+0.051, +0.081] | +0.099 [+0.080, +0.120] | +0.070 [+0.053, +0.085] |
| banglamuse_published | whisper-base (greedy) [failure floor] | 2.015 | 1.661 | +0.605 [+0.582, +0.626] | +0.548 [+0.520, +0.574] | +0.408 [+0.372, +0.444] |
| sib_full | turbo (greedy) | 1.004 | 0.546 | +0.348 [+0.312, +0.384] | +0.287 [+0.248, +0.325] | +0.261 [+0.222, +0.299] |
| sib_full | XLS-R 300m Bengali (CTC) | 0.543 | 0.179 | +0.095 [+0.071, +0.119] | +0.136 [+0.106, +0.166] | +0.070 [+0.044, +0.097] |
| sib_full | BanglaASR (greedy) | 0.383 | 0.144 | +0.060 [+0.040, +0.080] | +0.062 [+0.037, +0.087] | +0.066 [+0.040, +0.092] |
| sib_full | whisper-large-v3 (beam5) | 0.772 | 0.276 | +0.224 [+0.192, +0.258] | +0.195 [+0.158, +0.233] | +0.171 [+0.136, +0.204] |
| sib_full | whisper-base (greedy) [failure floor] | 2.286 | 1.773 | +0.628 [+0.591, +0.662] | +0.434 [+0.396, +0.472] | +0.376 [+0.335, +0.416] |

Spearman rho between strict WER and drop, across the four non-floor systems (descriptive; four points; no p-value; whisper-base excluded; the CNN only for a dataset whose gold sanity check passed):

| Scope | Classifier | Points | rho |
| --- | --- | --- | --- |
| banglamuse_published | char | 4 | 1.000 |
| banglamuse_published | word | 4 | 1.000 |
| banglamuse_published | cnn | 4 | 1.000 |
| sib_full | char | 4 | 1.000 |
| sib_full | word | 4 | 1.000 |
| sib_full | cnn | 4 | 1.000 |

## Figures

- `p3_fig1_drop_forest.png` (F1): the drop with 95 % intervals, per system, scope and classifier; the failure floor set apart.
- `p3_fig2_wer_vs_drop.png` (F2): strict WER against the drop, points only (no fitted line); the failure floor drawn as dotted reference lines.
- `p3_fig3_per_class_sib.png` (F3): SIB-Fleurs full, per-class F1, gold and each system, one panel per classifier.
- The CNN uses categorical slot 3 (aqua, 2.7:1 against the surface), so every figure has its table: T2 and T7.

## Exploratory (not a result)

`p3_x1_flip_by_wer.csv` (X1): recording-level view pooled over the non-floor systems, by the recording's own WER bin: the share of recordings whose ASR prediction differs from the gold-text prediction. No intervals. It is exploratory and supports no claim.

## Run

- Python 3.12.13, numpy 2.4.6, scikit-learn 1.9.0, scipy 1.18.0, matplotlib 3.11.0, torch 2.12.1+cpu; normaliser 1.0.2.
- Runtime on CPU: 527 s (load and checks 3 s, model fits and predictions 473 s, bootstrap 4 s, tables and figures 46 s).
