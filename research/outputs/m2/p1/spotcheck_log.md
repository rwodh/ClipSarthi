# P1 spot-check log

20 audio-transcript pairs, chosen by seeded hash (`research/m2/spotcheck.py`, list in `spotcheck_pairs.csv`), listened to
by the project owner. Reported on 17 November 2026.

**Result: all 20 OK.** For every pair the transcript matches what is said. No clip failed; nothing was excluded or repaired.

| Clip | Recording | Note |
| --- | --- | --- |
| 13 | `sib_453_17795165823922379007` (SIB-Fleurs, speaker `fleurs_bn_4`, 15.36 s) | Heavy background noise. The transcript matches the speech. Recorded as a note about the audio, **not** a failure. |

Consequence for later work: SIB-Fleurs contains noisy recordings, so a high ASR error rate on a clip is not always the model's fault.
