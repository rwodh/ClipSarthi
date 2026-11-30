# B1 routing thresholds on synthetic dev clips (2026-11-30)

Script: `scripts/routing_dev_clips.py` (`build`, `detect`, `tune`). Numbers: `dev_clip_results.json` (same folder). Audio is not in git (`research/data/b1_dev_clips/`).

## What the clips are

20 clips, 42.2 minutes: 14 mixed (4 to 7 turns, alternating Bangla and English, 63 true switch points) and 6 single-language (3 Bangla, 3 English). Every utterance is a FLEURS test utterance (`google/fleurs`, CC-BY-4.0, revision `70bb2e84`, Bengali `bn_in` and English `en_us`), 3 to 20 s long, scaled to the same loudness, separated by 0.7 s of digital silence. A true switch point is the middle of the silence between two turns of different languages. The 12 tuning clips and the 8 held-out clips use disjoint utterances. No M2 recording and none of the check videos was used (owner decision 6).

**What these clips cannot show.** The switches are at silences, between read sentences, in clean audio. Real code-mixed speech often switches inside a sentence, without a pause, with noise. These numbers say the machinery works when the switches are clean; they do not predict accuracy on real code-mixed video.

## Results (Whisper base language detection, `ROUTING_P_HIGH` 0.70, `ROUTING_MIN_RUN_S` 3.0)

A predicted boundary within 2 s of a true switch point counts as that switch.

| | Tuning clips (12) | Held-out clips (8) |
|---|---|---|
| True switch points | 44 | 19 |
| Switches found | 44 (recall 1.00) | 18 (recall 0.947) |
| False switches | 0 (precision 1.00) | 1 (precision 0.947) |
| Boundary error, found switches (median / mean / max) | 0.19 / 0.27 / 0.80 s | 0.24 / 0.29 / 0.83 s |
| Speech time given the right language | 100 % | 99.7 % |
| Clip language (mixed, bn or en) right | — | 8 of 8 |
| Clips that fell back to the file-level path | 0 | 0 |

Whisper's Bangla share (renormalised over Bangla and English), by true language, over all 275 segments: English segments median 0.000 (10th to 90th percentile 0.000 to 0.000, 109 segments); Bangla segments median 0.997 (0.88 to 1.00, 166 segments). The probability mass on Bangla plus English was below 0.20 for 4 % of segments (5th percentile 0.26, minimum 0.06); those segments are called uncertain.

The one held-out error: a 2.3 s Bangla segment (mass 0.085, so uncertain) next to an 11 s English segment was given the longer neighbour's language, so the boundary came out 3.75 s late (139.94 s against a true 136.19 s): one missed switch and one false switch. This is the expected weak spot of the neighbour rule, on a short, low-confidence segment.

## Choosing the thresholds

Grid: `p_high` 0.55, 0.60, 0.70, 0.80, 0.90 against `min_run_s` 2, 3, 4, 5.

* **All 20 settings scored the same on the tuning clips** (F1 1.00, no false switches), so the tuning clips cannot tell the settings apart.
* On the held-out clips every `p_high` scored the same; `min_run_s` of 4 or 5 s lost one more switch (F1 0.889 against 0.947) because a real 3.9 s English turn (`mixed_held_13`) was absorbed into its neighbours.
* The selection rule I wrote before seeing any result (best tuning F1, then fewest false switches, then the least extreme setting) gives **0.55 / 2.0**. I did not use it: with a flat grid it simply picks the loosest setting, which is the riskiest on noisy real audio. I added a second rule after seeing the grid (keep the plan's proposal if it lies inside the plateau). It is inside, so **the defaults stay `ROUTING_P_HIGH = 0.70` and `ROUTING_MIN_RUN_S = 3.0`**, unchanged from the plan. Held-out results of 0.55/2.0 and 0.70/3.0 are identical. The owner can overrule this.

The honest reading: on clean read speech anything reasonable works, and the real thresholds will only be testable on real code-mixed audio, which the owner has so far kept for the final check only.
