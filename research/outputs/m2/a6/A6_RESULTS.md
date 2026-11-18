# A6: ASR model for the app, results

Criteria, test set and ranking rule: `A6_DECISION.md` (fixed on 18 November 2026, before any measurement; commit `ded1c62`; amendment 1 on criterion 3, commit `c9333d3`, written before any result was read). Measured on the owner's laptop (AMD Ryzen 5 7535HS, 7.2 GB RAM, Windows 11), CPU only, float32, 4 threads, the offline prefix, one fresh process per candidate and per source.

Software: BanglaASR: torch 2.12.1+cpu, transformers 4.57.6, Python 3.12.13; XLS-R 300m Bengali: torch 2.12.1+cpu, transformers 4.57.6, Python 3.12.13.

## Result per candidate

| | BanglaASR | XLS-R 300m Bengali |
| --- | --- | --- |
| Model, revision | `bangla-speech-processing/BanglaASR` `89c3a1b9` | `arijitx/wav2vec2-xls-r-300m-bengali` `45ed7c70` |
| **Timestamp source that passes (criterion 3)** | **silencedetect** | **model** |
| Criteria 1, 2 and 5 judged on the run of source | silencedetect | model |
| Peak RAM, MB (after load / after short set / final), judged run | 470.3 / 1481.0 / 1481.0 | 428.3 / 1925.9 / 2261.4 |
| **1. Peak RAM ≤ 3,000 MB** | pass | pass |
| RTF, judged run: 10 short pooled / long file | 2.1841 / 2.7442 | 0.4471 / 0.7026 |
| **2. RTF ≤ 1.0 (both)** | **FAIL** | pass |
| Source `model`: files passing all checks | 9 of 11 | 11 of 11 |
| Source `silencedetect`: files passing all checks | 11 of 11 | 11 of 11 |
| Cues on the long file (model / silencedetect) | 1 / 14 | 18 / 14 |
| Cue length on the long file, median / maximum s (model / silencedetect) | None / None ; 7.8 / 13.98 | 6.14 / 12.78 ; 7.8 / 13.98 |
| Boundaries of the long file matched within 1 s (of 5, descriptive; model / silencedetect) | 0 / 4 | 4 / 4 |
| **3. Timestamps usable for SRT** | pass | pass |
| Licence: model card / base model card | mit / apache-2.0 (`openai/whisper-small`) | apache-2.0 / apache-2.0 (`facebook/wav2vec2-xls-r-300m`) |
| **4. Licence allows use in the app** | pass | pass |
| Long file, judged run: Bengali letter share / last cue end as share of audio / words against reference | 1.0 / 0.994 / 194 of 169 | 1.0 / 1.0 / 142 of 169 |
| **5. 2-minute input without failure** | **FAIL** | pass |
| **All five** | **FAIL** | **PASS** |

## Both runs, side by side (criteria 1 and 2 shown for each source; only the judged run counts)

| Candidate | Source | Peak RAM final, MB | RTF short / long | Timestamp files passing | Long-file checks all true |
| --- | --- | --- | --- | --- | --- |
| BanglaASR | model | 1582.1 | 1.8576 / 2.9571 | 9 of 11 | False |
| BanglaASR | silencedetect | 1481.0 | 2.1841 / 2.7442 | 11 of 11 | True |
| XLS-R 300m Bengali | model | 2261.4 | 0.4471 / 0.7026 | 11 of 11 | True |
| XLS-R 300m Bengali | silencedetect | 1869.2 | 0.3878 / 0.3856 | 11 of 11 | True |

## Ranking inputs (frozen)

| | Pooled strict WER, all 5,756 recordings [95 %] | P3 char drop, BanglaMUSE / SIB-Fleurs full (mean) | P3 word drop (mean) |
| --- | --- | --- | --- |
| BanglaASR | 37.27 % [36.45, 38.08] | 0.0245 / 0.0599 (0.0422) | 0.0510 |
| XLS-R 300m Bengali | 44.07 % [43.01, 45.07] | 0.0181 / 0.0947 (0.0564) | 0.0820 |

## Decision

**XLS-R 300m Bengali** (`arijitx/wav2vec2-xls-r-300m-bengali`, revision `45ed7c70`), timestamp source **model**: the only candidate that passes all five criteria; no ranking needed.

Failed criteria: BanglaASR: 2_rtf, 5_long_input.

## Limitation

The test set is read speech only (BanglaMUSE sentences read in a studio, FLEURS read sentences). **No spontaneous speech and no code-mixed speech was tested**, nor video audio with music or noise, nor other dialects, speakers or recording chains. Eleven files on one laptop and one run settle the pass or fail of the five criteria, not general quality. The long file is read sentences joined without pauses, which is easier for segmentation than real speech. Timestamp accuracy was not measured, only that the timestamps are structurally usable. The ranking uses the frozen P2 WER, which was measured without timestamps, in float16 on a GPU for BanglaASR and with other library versions; the app's timestamped CPU decoding can differ. The silence-based segmentation was tried only on read speech with clean silences; speech over music or noise, where `silencedetect` at -35 dB finds no pauses, is not covered, and cutting at fixed 15 s parts can cut a word.

## Per file

| Candidate | Source | File | Audio s | Seconds | RTF | Cues | Error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BanglaASR | model | `muse_0392_m2` | 5.733 | 12.4436 | 2.1705 | 1 |  |
| BanglaASR | model | `muse_0111_m2` | 5.196 | 10.4322 | 2.0077 | 1 |  |
| BanglaASR | model | `muse_0026_f1` | 2.952 | 8.9016 | 3.0156 | 1 |  |
| BanglaASR | model | `muse_0987_m1` | 3.213 | 8.4271 | 2.6227 | 1 |  |
| BanglaASR | model | `muse_0055_f1` | 2.116 | 8.9214 | 4.2163 | 1 |  |
| BanglaASR | model | `sib_216_8299192327427251127` | 19.08 | 32.3458 | 1.6953 | 1 |  |
| BanglaASR | model | `sib_1140_14779904443413266911` | 13.32 | 18.6585 | 1.4008 | 1 |  |
| BanglaASR | model | `sib_1576_9603329847636300975` | 16.44 | 27.7455 | 1.6877 | 1 |  |
| BanglaASR | model | `sib_1549_835087613305637801` | 7.62 | 16.4496 | 2.1587 | 1 |  |
| BanglaASR | model | `sib_1111_4855658929333057251` | 16.92 | 27.6731 | 1.6355 | 1 |  |
| BanglaASR | model | `long_2min` | 119.4 | 353.0755 | 2.9571 | 1 |  |
| BanglaASR | silencedetect | `muse_0392_m2` | 5.733 | 12.3075 | 2.1468 | 1 |  |
| BanglaASR | silencedetect | `muse_0111_m2` | 5.196 | 10.4391 | 2.009 | 1 |  |
| BanglaASR | silencedetect | `muse_0026_f1` | 2.952 | 12.2667 | 4.1556 | 1 |  |
| BanglaASR | silencedetect | `muse_0987_m1` | 3.213 | 8.5816 | 2.6708 | 1 |  |
| BanglaASR | silencedetect | `muse_0055_f1` | 2.116 | 9.2059 | 4.3507 | 1 |  |
| BanglaASR | silencedetect | `sib_216_8299192327427251127` | 19.08 | 36.9589 | 1.937 | 2 |  |
| BanglaASR | silencedetect | `sib_1140_14779904443413266911` | 13.32 | 19.3312 | 1.4513 | 1 |  |
| BanglaASR | silencedetect | `sib_1576_9603329847636300975` | 16.44 | 31.9668 | 1.9445 | 3 |  |
| BanglaASR | silencedetect | `sib_1549_835087613305637801` | 7.62 | 21.2417 | 2.7876 | 2 |  |
| BanglaASR | silencedetect | `sib_1111_4855658929333057251` | 16.92 | 39.9277 | 2.3598 | 2 |  |
| BanglaASR | silencedetect | `long_2min` | 119.4 | 327.6544 | 2.7442 | 14 |  |
| XLS-R 300m Bengali | model | `muse_0392_m2` | 5.733 | 2.4629 | 0.4296 | 1 |  |
| XLS-R 300m Bengali | model | `muse_0111_m2` | 5.196 | 2.3279 | 0.448 | 1 |  |
| XLS-R 300m Bengali | model | `muse_0026_f1` | 2.952 | 1.3777 | 0.4667 | 1 |  |
| XLS-R 300m Bengali | model | `muse_0987_m1` | 3.213 | 1.4895 | 0.4636 | 1 |  |
| XLS-R 300m Bengali | model | `muse_0055_f1` | 2.116 | 1.0092 | 0.4769 | 1 |  |
| XLS-R 300m Bengali | model | `sib_216_8299192327427251127` | 19.08 | 8.8664 | 0.4647 | 3 |  |
| XLS-R 300m Bengali | model | `sib_1140_14779904443413266911` | 13.32 | 5.9185 | 0.4443 | 2 |  |
| XLS-R 300m Bengali | model | `sib_1576_9603329847636300975` | 16.44 | 7.2546 | 0.4413 | 2 |  |
| XLS-R 300m Bengali | model | `sib_1549_835087613305637801` | 7.62 | 3.202 | 0.4202 | 2 |  |
| XLS-R 300m Bengali | model | `sib_1111_4855658929333057251` | 16.92 | 7.4838 | 0.4423 | 4 |  |
| XLS-R 300m Bengali | model | `long_2min` | 119.4 | 83.8902 | 0.7026 | 18 |  |
| XLS-R 300m Bengali | silencedetect | `muse_0392_m2` | 5.733 | 2.2537 | 0.3931 | 1 |  |
| XLS-R 300m Bengali | silencedetect | `muse_0111_m2` | 5.196 | 1.4302 | 0.2753 | 1 |  |
| XLS-R 300m Bengali | silencedetect | `muse_0026_f1` | 2.952 | 1.354 | 0.4587 | 1 |  |
| XLS-R 300m Bengali | silencedetect | `muse_0987_m1` | 3.213 | 1.467 | 0.4566 | 1 |  |
| XLS-R 300m Bengali | silencedetect | `muse_0055_f1` | 2.116 | 1.0345 | 0.4889 | 1 |  |
| XLS-R 300m Bengali | silencedetect | `sib_216_8299192327427251127` | 19.08 | 7.5867 | 0.3976 | 2 |  |
| XLS-R 300m Bengali | silencedetect | `sib_1140_14779904443413266911` | 13.32 | 5.3656 | 0.4028 | 1 |  |
| XLS-R 300m Bengali | silencedetect | `sib_1576_9603329847636300975` | 16.44 | 5.3201 | 0.3236 | 3 |  |
| XLS-R 300m Bengali | silencedetect | `sib_1549_835087613305637801` | 7.62 | 2.9363 | 0.3853 | 2 |  |
| XLS-R 300m Bengali | silencedetect | `sib_1111_4855658929333057251` | 16.92 | 7.1587 | 0.4231 | 2 |  |
| XLS-R 300m Bengali | silencedetect | `long_2min` | 119.4 | 46.0423 | 0.3856 | 14 |  |

## Descriptive side checks (not criteria)

| Candidate | Source | Transcripts of the 10 equal to the frozen P2 hypothesis | Strict WER, 10 short (n tiny, no interval) | Strict WER, long file | Model load s | Software |
| --- | --- | --- | --- | --- | --- | --- |
| BanglaASR | model | 3 of 10 | 52.8 % | 34.3 % | 10.32 | torch 2.12.1+cpu, transformers 4.57.6, Python 3.12.13 |
| BanglaASR | silencedetect | 3 of 10 | 53.5 % | 37.9 % | 9.28 | torch 2.12.1+cpu, transformers 4.57.6, Python 3.12.13 |
| XLS-R 300m Bengali | model | 7 of 10 | 56.7 % | 74.0 % | 10.31 | torch 2.12.1+cpu, transformers 4.57.6, Python 3.12.13 |
| XLS-R 300m Bengali | silencedetect | 3 of 10 | 50.4 % | 47.3 % | 9.13 | torch 2.12.1+cpu, transformers 4.57.6, Python 3.12.13 |

The pipelines are not the P2 decoder (P2: whole clip, no timestamps, GPU, other library versions), so equality with the P2 text is not expected for every clip. The five SIB-Fleurs short recordings are FLEURS train-split recordings (A6_DECISION.md section 2).
