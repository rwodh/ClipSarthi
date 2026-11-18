# A7a: confidence, abstention and thresholds for the Bangla sentiment and topic models

Specification: `A7_CALIBRATION.md` (frozen 19 November 2026 before any A7 result; notes 1 and 2). Post-hoc with respect to P3 (untouched), pre-specified for its own numbers. **Thresholds are validated only for the P3 fold models; their transfer to the app's models is not validated. Reliability on real video (spontaneous, noisy or code-mixed speech) has not been measured.**

Inputs: app-style XLS-R hypotheses from the app at `262da2331640` (5,756 of 5,756 verified), scored by the P3 fold models with the app's own `nlp.bangla_classifier` at `559dd952e681`. Folds 0 to 2 select (temperature, threshold); folds 3 and 4 evaluate. Intervals: 95 % percentile, 5,000 draws of whole sentence groups, seed 20261118.

## Sentiment (banglamuse, 2 classes, target precision 0.9)

Recordings: 2,231 for selection (folds 0 to 2), 1,521 for evaluation (folds 3 and 4).

**Temperature** (fitted on folds 0 to 2): 0.631 (mean NLL 0.3082, at T=1 0.3282).

| Variant | Threshold (folds 0-2) | Selection: accepted, precision | Folds 3-4: accepted | Coverage [95 %] | Precision [95 %] | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| calibrated (primary) | 0.5854 | 2090, 0.900 | 1427 of 1521 | 0.938 [0.920, 0.955] | 0.904 [0.876, 0.930] | **target_not_confirmed** |
| uncalibrated (reference) | 0.5600 | 2094, 0.900 | 1419 of 1521 | 0.933 [0.913, 0.951] | 0.906 [0.879, 0.932] | **target_not_confirmed** |

Verdict reason (calibrated): point estimate 0.904 >= target 0.9 but lower bound 0.8763304236792061 < target. Abstention on folds 3 and 4: 94 of 1521 recordings (1 without any text).

**Calibration, folds 3 and 4:** ECE 0.075 [0.057, 0.100] before, 0.023 [0.023, 0.050] after; change -0.052 [-0.060, -0.018]. Mean NLL 0.3115 before, 0.2798 after.

Per true class (calibrated, folds 3 and 4):

| Class | Recordings | Abstained | Abstention rate | Predicted and accepted | Precision of that prediction |
| --- | --- | --- | --- | --- | --- |
| negative | 759 | 50 | 0.066 | 758 | 0.877 |
| positive | 762 | 44 | 0.058 | 669 | 0.934 |

Same temperature and threshold on other inputs (descriptive, folds 3 and 4):

| Input | Accepted | Coverage | Precision |
| --- | --- | --- | --- |
| gold transcript | 1441 of 1521 | 0.947 | 0.922 |
| P2 XLS-R hypothesis (whole clip, GPU) | 1423 of 1521 | 0.936 | 0.907 |

Synthetic multi-sentence documents (descriptive: how averaging changes the confidence distribution; not document-level accuracy on real content, no threshold refitted):

| k | Type | Documents | Median confidence [5th, 95th] | Coverage at threshold | Precision of accepted |
| --- | --- | --- | --- | --- | --- |
| 1 | same_label | 400 | 0.922 [0.565, 0.998] | 0.935 | 0.898 |
| 3 | mixed_label | 400 | 0.640 [0.511, 0.854] | 0.708 | - |
| 3 | same_label | 400 | 0.852 [0.581, 0.980] | 0.948 | 0.976 |
| 6 | mixed_label | 400 | 0.604 [0.511, 0.790] | 0.583 | - |
| 6 | same_label | 400 | 0.841 [0.684, 0.944] | 0.993 | 1.000 |
| 10 | mixed_label | 400 | 0.588 [0.511, 0.757] | 0.517 | - |
| 10 | same_label | 400 | 0.826 [0.710, 0.924] | 1.000 | 1.000 |

**Shown equals evaluated:** 200 recordings scored through the app's `classify()`: identical labels and `confidence_raw` within 0.00e+00: **yes**.

![sentiment](a7_sentiment_reliability_and_coverage.png)

## Topic (sib_fleurs_bn, 7 classes, target precision 0.7)

Recordings: 1,212 for selection (folds 0 to 2), 792 for evaluation (folds 3 and 4).

**Temperature** (fitted on folds 0 to 2): 0.409 (mean NLL 1.4766, at T=1 1.6021).

| Variant | Threshold (folds 0-2) | Selection: accepted, precision | Folds 3-4: accepted | Coverage [95 %] | Precision [95 %] | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| calibrated (primary) | 0.4869 | 357, 0.700 | 253 of 792 | 0.319 [0.278, 0.363] | 0.759 [0.690, 0.825] | **target_not_confirmed** |
| uncalibrated (reference) | 0.2924 | 344, 0.701 | 251 of 792 | 0.317 [0.275, 0.361] | 0.753 [0.680, 0.823] | **target_not_confirmed** |

Verdict reason (calibrated): point estimate 0.759 >= target 0.7 but lower bound 0.6897649607698406 < target. Abstention on folds 3 and 4: 539 of 792 recordings (0 without any text).

**Calibration, folds 3 and 4:** ECE 0.234 [0.190, 0.278] before, 0.066 [0.049, 0.114] after; change -0.168 [-0.176, -0.119]. Mean NLL 1.5417 before, 1.3798 after.

Per true class (calibrated, folds 3 and 4):

| Class | Recordings | Abstained | Abstention rate | Predicted and accepted | Precision of that prediction |
| --- | --- | --- | --- | --- | --- |
| entertainment | 68 | 52 | 0.765 | 2 | 1.000 |
| geography | 72 | 64 | 0.889 | 5 | 1.000 |
| health | 84 | 65 | 0.774 | 6 | 1.000 |
| politics | 128 | 111 | 0.867 | 20 | 0.850 |
| science/technology | 201 | 113 | 0.562 | 121 | 0.653 |
| sports | 97 | 76 | 0.784 | 20 | 0.900 |
| travel | 142 | 58 | 0.408 | 79 | 0.823 |

Same temperature and threshold on other inputs (descriptive, folds 3 and 4):

| Input | Accepted | Coverage | Precision |
| --- | --- | --- | --- |
| gold transcript | 409 of 792 | 0.516 | 0.775 |
| P2 XLS-R hypothesis (whole clip, GPU) | 339 of 792 | 0.428 | 0.723 |

Synthetic multi-sentence documents (descriptive: how averaging changes the confidence distribution; not document-level accuracy on real content, no threshold refitted):

| k | Type | Documents | Median confidence [5th, 95th] | Coverage at threshold | Precision of accepted |
| --- | --- | --- | --- | --- | --- |
| 1 | same_label | 400 | 0.405 [0.223, 0.785] | 0.302 | 0.678 |
| 3 | mixed_label | 400 | 0.341 [0.239, 0.527] | 0.100 | - |
| 3 | same_label | 400 | 0.336 [0.230, 0.561] | 0.138 | 0.927 |
| 6 | mixed_label | 400 | 0.319 [0.232, 0.442] | 0.020 | - |
| 6 | same_label | 400 | 0.336 [0.225, 0.540] | 0.115 | 1.000 |
| 10 | mixed_label | 400 | 0.311 [0.236, 0.406] | 0.000 | - |
| 10 | same_label | 400 | 0.320 [0.234, 0.554] | 0.130 | 1.000 |

**Shown equals evaluated:** 200 recordings scored through the app's `classify()`: identical labels and `confidence_raw` within 0.00e+00: **yes**.

![topic](a7_topic_reliability_and_coverage.png)

## Context (descriptive, not criteria)

**What abstention buys** (calibrated, folds 3 and 4): sentiment: precision 0.880 with no abstention (all 1520 recordings with text) against 0.904 at the threshold, which answers 93.8% of recordings; topic: precision 0.510 with no abstention (all 792 recordings with text) against 0.759 at the threshold, which answers 31.9% of recordings.

**App-style transcripts against P2** (strict word error rate, all reported recordings): banglamuse 29.9 % against 27.6 % (whole clip, GPU); sib_fleurs_bn 52.7 % against 54.3 % (whole clip, GPU).

**What Auto language detection would have done** (Whisper `base`, the app's `detect_language`, on the MP3 the app makes): banglamuse: 3048 of 3751 recordings (81.3%) detected as Bangla, median probability of the detected language 0.77, most common other detections {'hi': 157, 'ro': 70, 'ko': 59, 'en': 43, 'la': 38}; sib_fleurs_bn: 1777 of 2004 recordings (88.7%) detected as Bangla, median probability of the detected language 0.86, most common other detections {'ro': 47, 'el': 34, 'tr': 23, 'hi': 18, 'la': 17}. The rest would not reach the Bangla pathway unless the user chooses Bangla.

**Segments per recording:** banglamuse {'0': 2, '1': 3716, '2': 34}; sib_fleurs_bn {'1': 1056, '2': 648, '3': 191, '4': 77, '5 or more': 32}. The two recordings with zero segments are the two very quiet clips of note 3.

**App step time per recording** (feature step plus decoding, one recording at a time): banglamuse median 0.81 s, total 0.9 h; sib_fleurs_bn median 3.21 s, total 1.9 h.

## What this does and does not show

- The verdicts are for the **P3 cross-validation models** scoring **read speech** decoded by the app's pipeline. They say nothing about the app's final models (trained on all sentences, with no held-out data) or about real video.
- Thirty accepted predictions is only a minimum-sample safeguard; read the intervals and the accepted counts.
- Synthetic documents are a best case for single-label content and are not evidence of real-video reliability.
