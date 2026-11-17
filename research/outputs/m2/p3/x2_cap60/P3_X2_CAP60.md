# P3 exploratory run X2: CNN with the epoch cap raised from 30 to 60

**post-hoc, after seeing CNN results. Exploratory. Not a result of P3, never used in the conclusions.** Written down in `P3_SPEC.md` section 11 (amendment 3, 18 November 2026) before any cap-60 number existed. The primary CNN (cap 30) is unchanged in every primary table, in rho and in the app models.

Every setting is that of amendment 2 (section 10) except the cap on the number of epochs (60); early stopping patience is still 5. Systems: whisper-base, whisper-large-v3-turbo, xls-r-300m-bengali, BanglaASR. Paired 95 % sentence-group bootstrap, 5,000 draws, seed 20261118, the same draws as the primary P3.

Check passed: the cap-30 CNN of this run reproduced the committed primary predictions exactly (9,508 recordings). Retrained model bit-identical: True. Runtime of both runs: 10.3 min; projected cap-60 CNN time after the first trainings 5.5 min against the 60-minute guard.

A difference is only looked at when its interval excludes zero. No cap is chosen from this table.

## X2a. Gold-text CNN macro-F1 and the gold sanity check (section 10.6 rule, applied to cap 60)

| Scope | Dataset | Decides sanity | CNN gold macro-F1, cap 60 | Majority accuracy | Sanity, cap 60 | Sanity, cap 30 | Median best epoch, cap 30 | Median best epoch, cap 60 | Models at the cap, cap 30 | Models at the cap, cap 60 | Cap-60 best epoch above 30 | Models |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| banglamuse_published | banglamuse | yes | 0.904 | 0.501 | yes | yes | 11.000 | 11.000 | 0 | 0 | 0 | 15 |
| banglamuse_neardup | banglamuse | no | 0.905 | 0.498 | yes | yes | 14.000 | 14.000 | 1 | 0 | 0 | 15 |
| sib_full | sib_fleurs_bn | yes | 0.509 | 0.264 | yes | yes | 26.000 | 26.000 | 8 | 0 | 5 | 15 |
| sib_clean | sib_fleurs_bn | no | 0.539 | 0.294 | yes | yes | 26.000 | 26.000 | 8 | 0 | 5 | 15 |

| Scope | Cap 30 gold macro-F1 [95 %] | Cap 60 gold macro-F1 [95 %] | Cap 60 minus cap 30 [95 %] | Char TF-IDF gold, for reference |
| --- | --- | --- | --- | --- |
| banglamuse_published | 0.904 [0.885, 0.922] | 0.904 [0.885, 0.922] | +0.000 [+0.000, +0.000] | 0.938 |
| banglamuse_neardup | 0.905 [0.886, 0.923] | 0.905 [0.886, 0.923] | +0.000 [+0.000, +0.000] | 0.918 |
| sib_full | 0.492 [0.455, 0.528] | 0.509 [0.471, 0.545] | +0.016 [-0.005, +0.038] | 0.698 |
| sib_clean | 0.512 [0.430, 0.579] | 0.539 [0.459, 0.609] | +0.028 [-0.018, +0.077] | 0.714 |

Per-seed gold macro-F1 (cap 30 | cap 60), decided scopes:

- banglamuse: 0.8763, 0.8955, 0.9029 | 0.8763, 0.8955, 0.9029
- sib_fleurs_bn: 0.3828, 0.4743, 0.4397 | 0.4022, 0.4764, 0.4482

## X2b. Macro-F1 drop (gold minus ASR text), CNN at cap 30 and cap 60

Positive drop: the classifier loses accuracy on ASR text. `Cap 60 minus cap 30` uses the paired draws; `yes` in the last column means its interval excludes zero. whisper-base is the failure floor, listed last in each scope, outside any comparison across systems.

### BanglaMUSE (published grouping)

| System | Char drop | CNN drop, cap 30 [95 %] | CNN drop, cap 60 [95 %] | Cap 60 minus cap 30 [95 %] | Excludes zero | Cap-60 CNN minus char [95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-large-v3-turbo | +0.175 | +0.176 [+0.154, +0.198] | +0.176 [+0.154, +0.198] | +0.000 [+0.000, +0.000] | no | +0.001 [-0.022, +0.023] |
| xls-r-300m-bengali | +0.018 | +0.022 [+0.013, +0.031] | +0.022 [+0.013, +0.031] | +0.000 [+0.000, +0.000] | no | +0.004 [-0.007, +0.014] |
| BanglaASR | +0.025 | +0.034 [+0.023, +0.044] | +0.034 [+0.023, +0.044] | +0.000 [+0.000, +0.000] | no | +0.009 [-0.004, +0.022] |
| whisper-base (failure floor) | +0.605 | +0.408 [+0.372, +0.444] | +0.408 [+0.372, +0.444] | +0.000 [+0.000, +0.000] | no | -0.196 [-0.234, -0.158] |

### BanglaMUSE (near-duplicates merged)

| System | Char drop | CNN drop, cap 30 [95 %] | CNN drop, cap 60 [95 %] | Cap 60 minus cap 30 [95 %] | Excludes zero | Cap-60 CNN minus char [95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-large-v3-turbo | +0.168 | +0.174 [+0.152, +0.195] | +0.174 [+0.152, +0.195] | +0.000 [+0.000, +0.000] | no | +0.006 [-0.019, +0.030] |
| xls-r-300m-bengali | +0.010 | +0.026 [+0.017, +0.036] | +0.026 [+0.017, +0.036] | +0.000 [+0.000, +0.000] | no | +0.016 [+0.005, +0.027] |
| BanglaASR | +0.018 | +0.038 [+0.026, +0.049] | +0.038 [+0.026, +0.049] | +0.000 [+0.000, +0.000] | no | +0.020 [+0.006, +0.033] |
| whisper-base (failure floor) | +0.584 | +0.409 [+0.372, +0.446] | +0.409 [+0.372, +0.446] | +0.000 [+0.000, +0.000] | no | -0.176 [-0.217, -0.135] |

### SIB-Fleurs full

| System | Char drop | CNN drop, cap 30 [95 %] | CNN drop, cap 60 [95 %] | Cap 60 minus cap 30 [95 %] | Excludes zero | Cap-60 CNN minus char [95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-large-v3-turbo | +0.348 | +0.261 [+0.222, +0.299] | +0.275 [+0.235, +0.313] | +0.014 [-0.009, +0.037] | no | -0.073 [-0.119, -0.029] |
| xls-r-300m-bengali | +0.095 | +0.070 [+0.044, +0.097] | +0.077 [+0.050, +0.105] | +0.007 [-0.015, +0.030] | no | -0.017 [-0.051, +0.017] |
| BanglaASR | +0.060 | +0.066 [+0.040, +0.092] | +0.064 [+0.040, +0.090] | -0.002 [-0.023, +0.018] | no | +0.004 [-0.026, +0.034] |
| whisper-base (failure floor) | +0.628 | +0.376 [+0.335, +0.416] | +0.397 [+0.356, +0.436] | +0.021 [-0.003, +0.044] | no | -0.231 [-0.271, -0.192] |

### SIB-Fleurs clean subset (FLEURS dev+test)

| System | Char drop | CNN drop, cap 30 [95 %] | CNN drop, cap 60 [95 %] | Cap 60 minus cap 30 [95 %] | Excludes zero | Cap-60 CNN minus char [95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| whisper-large-v3-turbo | +0.312 | +0.258 [+0.175, +0.334] | +0.289 [+0.205, +0.365] | +0.031 [-0.017, +0.082] | no | -0.023 [-0.114, +0.059] |
| xls-r-300m-bengali | +0.092 | +0.024 [-0.023, +0.071] | +0.054 [+0.002, +0.105] | +0.030 [-0.018, +0.078] | no | -0.039 [-0.102, +0.026] |
| BanglaASR | +0.047 | +0.042 [-0.009, +0.093] | +0.058 [+0.007, +0.108] | +0.015 [-0.028, +0.060] | no | +0.010 [-0.049, +0.068] |
| whisper-base (failure floor) | +0.642 | +0.374 [+0.287, +0.452] | +0.417 [+0.328, +0.493] | +0.043 [-0.005, +0.095] | no | -0.224 [-0.306, -0.141] |

App models: not changed (they keep the cap-30 median best epochs). Files: `p3_x2_cnn_cap60.csv`, `p3_x2_cnn_cap60_training_log.csv`.
