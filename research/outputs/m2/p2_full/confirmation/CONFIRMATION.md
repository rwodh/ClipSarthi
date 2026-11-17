# P2 decoding confirmation (319 `asr_dev` recordings)

Not a reported result. Written before the confirmation run; part 1 and 2 include the owner's addition of 17 November 2026, also made before any result was seen. Data: the 319 confirmation recordings (asr_dev, not pilot clips), strict-view pooled WER of beam5 minus greedy per Whisper-family model, 95 % percentile interval from 5,000 resamples of whole sentence groups. (1) FINAL CHOICE: beam5 only if the whole interval is below zero; if the interval includes zero (or lies above it) the choice is greedy, which is cheaper and faster. (2) REVERSAL, which stops the run for the owner: the proposal was beam5 and the interval lies entirely above zero (greedy is significantly better), or the proposal was greedy (whisper-base) and the interval lies entirely below zero (beam5 is significantly better). A proposal of beam5 that becomes greedy because the interval includes zero is a change, reported, not a reversal. The sign of the point estimate, the by-dataset figures and the 369-recording pooled figure (pilot + confirmation) are reported and do not change the rule. XLS-R has one config and is not tested.

WER points, strict view, beam5 minus greedy (negative: beam5 is better). Interval: 95 % percentile, whole sentence groups resampled.

| Model | Proposed | Recordings (groups) | Greedy WER | Beam5 WER | Difference [95 % interval] | CER difference [95 %] | Pilot + confirmation | Final | Reversed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | greedy | 319 (119) | 245.7 | 226.6 | -19.0 [-71.8, +41.5] | -23.1 [-51.7, +10.3] | -1.2 [-50.4, +55.0] (369) | **greedy** | **no** |
| `openai/whisper-large-v3-turbo` | beam5 | 319 (119) | 96.6 | 86.9 | -9.7 [-26.6, +2.3] | -5.3 [-14.0, +2.8] | -9.5 [-23.2, +0.9] (369) | **greedy** (changed) | **no** |
| `bangla-speech-processing/BanglaASR` | beam5 | 319 (119) | 37.8 | 37.9 | +0.1 [-0.6, +1.0] | -0.1 [-0.4, +0.2] | -0.4 [-1.0, +0.4] (369) | **greedy** (changed) | **no** |
| `openai/whisper-large-v3` | beam5 | 319 (119) | 91.7 | 68.9 | -22.8 [-54.0, -3.2] | -11.2 [-23.7, -3.4] | -19.5 [-44.8, -3.0] (369) | **beam5** | **no** |

By dataset (information only; the rule uses the pooled figure):

| Model | Dataset | Recordings | Greedy WER | Beam5 WER | Difference [95 %] |
| --- | --- | --- | --- | --- | --- |
| `openai/whisper-base` | banglamuse | 219 | 222.0 | 269.5 | +47.5 [-48.8, +164.8] |
| `openai/whisper-base` | sib_fleurs_bn | 100 | 262.8 | 195.5 | -67.4 [-129.0, -14.3] |
| `openai/whisper-large-v3-turbo` | banglamuse | 219 | 85.7 | 90.4 | +4.7 [-4.6, +18.0] |
| `openai/whisper-large-v3-turbo` | sib_fleurs_bn | 100 | 104.5 | 84.3 | -20.2 [-48.3, -2.7] |
| `bangla-speech-processing/BanglaASR` | banglamuse | 219 | 33.8 | 33.5 | -0.3 [-0.8, +0.3] |
| `bangla-speech-processing/BanglaASR` | sib_fleurs_bn | 100 | 40.6 | 41.0 | +0.4 [-0.7, +1.8] |
| `openai/whisper-large-v3` | banglamuse | 219 | 70.9 | 64.8 | -6.0 [-9.5, -3.1] |
| `openai/whisper-large-v3` | sib_fleurs_bn | 100 | 106.8 | 71.8 | -35.0 [-89.7, -1.6] |

**Outcome: no choice reversed; changed to greedy by the interval rule: openai/whisper-large-v3-turbo, bangla-speech-processing/BanglaASR.**
