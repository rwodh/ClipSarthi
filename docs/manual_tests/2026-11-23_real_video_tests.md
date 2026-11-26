# Manual tests on real videos (2026-11-23)

Two manual tests by the project owner, one video each. These are **observations from a single run each, not measurements**. They are not a benchmark and do not support rates or percentages about the app's accuracy.

## Test 1: pure Bangla video

| Item | Observation |
|---|---|
| Video length | 8 min 12 s |
| Language setting | Auto |
| Detected language | `bn` (Bangla) |
| Transcription time | 3 min 47 s |
| Transcript length | 820 words |
| Transcript quality | Follows the speech, but is rough |
| Sentiment | Positive, 93% |
| Topic | "Not sure" (top score 41.6%, below the 48.7% threshold) |

Notes:

* The sentiment result is likely wrong. The content is about debt, fraud and police, which is not positive. The probable cause is domain shift: the Bangla sentiment model was trained on single read sentences, not on spontaneous video speech. This cause is a guess and was not tested.
* "Not sure" is the intended behaviour when the topic score is under the threshold.

## Test 2: Bangla-English code-mixed vlog

| Item | Observation |
|---|---|
| Video | Public vlog, Bangla and English mixed |
| Video length | 8 min 32 s |
| Language setting: Auto | Routed to English. The Bangla parts were garbled. Category: Education, 44.7% |
| Language setting: forced Bangla | Scrambled Bangla-English text |

Both paths fail on code-mixed speech: Auto treats the video as English, and forcing Bangla does not fix it.

## What these tests support

* Bangla transcripts are rough on spontaneous speech (Test 1).
* Code-mixed Bangla-English speech fails and is not supported (Test 2).

Each is seen in one manual test only. Neither was systematically measured.
