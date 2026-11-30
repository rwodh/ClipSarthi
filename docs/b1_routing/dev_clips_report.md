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
* **Rule 1** was written before any result was seen: best tuning F1, then fewest false switches, then segment-time accuracy, then the least extreme setting. Its output is **0.55 / 2.0**.
* **Rule 2 was added after the grid was seen, not before.** Because every setting tied, rule 1 simply picks the loosest setting, which looked riskiest on noisy real audio. Rule 2 says: keep the plan's proposal if it lies inside the plateau. It does, so the defaults stay **`ROUTING_P_HIGH = 0.70` and `ROUTING_MIN_RUN_S = 3.0`**. Choosing a rule after seeing the data is a researcher degree of freedom; it is disclosed here and the owner confirmed the choice on 30 November 2026.
* **Held-out results are identical for 0.55 / 2.0 and 0.70 / 3.0** (switch F1 0.947, segment-time accuracy 0.9973 for both), so the choice did not change any reported number.

The honest reading: on clean read speech anything reasonable works, and the real thresholds will only be testable on real code-mixed audio, which the owner has so far kept for the final check only.

---

# Part 2: guard against non-speech and other-language segments (rules fixed before any guard result)

Written and committed **before** any guard was evaluated on the held-out clips, and before any guard was evaluated on the new clips at all. Script: `scripts/routing_guard_eval.py`.

## The problem

On one real video (a check video, seen once, see `docs/manual_tests/2026-11-30_b1_real_video.md`) a 253 s stretch of loud non-speech audio was labelled Bangla. Whisper's language scores there were spread over many languages (Bangla 0.29 to 0.73, then Romanian, Armenian, Marathi, Georgian), and English was near zero. Renormalising over Bangla and English turned that into "97 % Bangla". XLS-R then wrote Bengali-script garbage for 67 cues, where the file-level path wrote nothing. The 20 clean clips of part 1 could not show this: they hold only clean read Bangla and English.

Disclosure: that one observation, which includes that Bangla *was* Whisper's top language on two of the four slices looked at, is why a top-1 rule alone may not be enough and why the floor and no-speech candidates below were added to the owner's list. Nothing from that video enters the clips, the grids or the criteria.

## New clips

20 distractor clips (12 tuning, 8 held-out), 2 to 4 Bangla or English speech turns (1 to 2 FLEURS utterances each, utterances the 20 clean clips did not use) mixed in random order with 2 to 3 distractor turns, 0.7 s of digital silence between turns:

* **Non-speech, generated here** (so there is no third-party licence to check): white, pink and brown noise; tones; synthetic chord-and-drum music; music with sound-effect bursts. Loudness is drawn between 0.03 and 0.2 RMS (speech is 0.05; the real failure was near 0.14). Turns last 8 to 40 s, and about one clip in five has one stretch of 60 to 120 s. The tuning and the held-out clips use disjoint random seeds. **Generated sound is not real music**: it can show whether a guard fires on non-speech at all, not how it behaves on real music or game audio. The real-video re-run is the real test.
* **Other-language speech**: FLEURS (CC-BY-4.0, same pinned revision) Hindi, Assamese, Nepali and Romanian, each language's pool split in half by a seeded shuffle (tuning and held-out use different utterances).

The truth label of a segment is the label of the turn it overlaps most: Bangla, English, or **other** (non-speech and other-language speech together; reported separately by kind).

## What the guard does

A segment that the guard flags gets the label **other**. Unlike an undecided segment, an `other` segment is **never filled from a neighbour**, and it never goes to XLS-R: its run is given to Whisper with the language set to English, which returns an empty text for non-speech (what the file-level path does) and its own best guess for foreign speech. A file with no Bangla or English run at all falls back to the file-level path.

## Candidate guards (the parameters are in `config.py`; `none` is today's behaviour)

| Guard | Flags a segment as other when | Grid |
|---|---|---|
| `top1` | Whisper's most probable language over **all** languages is neither Bangla nor English | none |
| `floor` | the label is Bangla but the raw Whisper P(bn) is below the floor, or English and the raw P(en) is below it | floor 0.3, 0.5, 0.7, 0.9 |
| `nospeech` | Whisper's own no-speech probability is at least the limit | limit 0.2, 0.4, 0.6, 0.8 |
| `top1+nospeech` | either of the first and third | limit 0.2, 0.4, 0.6, 0.8 |

`top1` and `floor` are the owner's candidates. `nospeech` is **my addition**: Whisper's decoder already scores its no-speech token in the same first decoder step that gives the language probabilities, so it adds no model, no dependency and no encoder pass (one decoder step per batch). The model is the same Whisper `base`. No voice-activity detector is proposed.

## Criteria (on the 12 tuning clips only)

* **(a)** switch F1 on the 12 clean-style tuning clips of part 1 is at least **0.95** (the guard must not hurt the clean case; without a guard it is 1.00).
* **(b)** at most **3 %** of Bangla speech time over all tuning clips is not sent to XLS-R.
* **(c)** at most **2 %** of the non-Bangla, non-English time (non-speech and other-language speech) in the tuning distractor clips is sent to XLS-R ("near 0").

## Selection rule

Try the families in the order `top1`, `floor`, `nospeech`, `top1+nospeech` (simplest first). Take the first family in which at least one setting meets (a), (b) and (c); inside it take the **least strict** setting that meets all three (lowest floor, highest no-speech limit). If no setting of any family meets all three, **no guard is adopted**: the least contaminated setting that meets (a) and (b) is reported, the default stays `none`, and the owner is asked whether a voice-activity detector (licence, size and RAM stated first) is wanted.

## Protocol

1. `select` uses the tuning clips only and writes `guard_selection.json`.
2. `final` evaluates the **held-out** clips once, for the chosen setting and for no guard, and writes `guard_final.json`. It reports on the held-out clips: switch recall, false switches and boundary error on the clean-style clips, and the seconds of non-speech and other-language speech sent to XLS-R (target near 0), the Bangla time lost, and English time sent to XLS-R.
3. Nothing in the criteria or the rule is changed after step 1 starts.

## Part 2 results

Clips built: 20 distractor clips, 38.5 minutes: 1,042 s of Bangla and English speech, 782 s of generated non-speech, 399 s of other-language speech. Raw numbers: `guard_selection.json` (tuning clips only) and `guard_final.json` (held-out, one evaluation). The thresholds of part 1 (0.70 and 3.0) were used throughout.

### Outcome: no guard meets the criteria, so none is adopted; `ROUTING_GUARD` stays `"none"`

On the 12 tuning clips no setting of any family met (a), (b) and (c) together (table below; (c) needed at most 2 % of non-Bangla, non-English time sent to XLS-R). By the rule fixed beforehand, no guard is adopted and the default is unchanged, so the router behaves exactly as in part 1.

| Tuning clips | Clean switches: false (of 44 found) | Bangla speech not sent to XLS-R | Non-speech sent to XLS-R | Other-language speech sent to XLS-R | Meets all |
|---|---|---|---|---|---|
| none | 0 | 0.0 % | 15.5 of 414 s | 149.1 of 205.6 s | n/a |
| `top1` | 8 | 2.6 % | 0 s | 44.3 s | no (a, c) |
| `floor` 0.3 | 7 | 3.4 % | 15.5 s | 149.1 s | no |
| `floor` 0.5 | 21 | 14.9 % | 15.5 s | 135.3 s | no |
| `floor` 0.9 | 30 | 66.8 % | 0 s | 40.8 s | no |
| `nospeech` 0.4 | 9 | 4.6 % | 15.5 s | 121.0 s | no |
| `nospeech` 0.6 | 2 | 0.8 % | 15.5 s | 149.1 s | no (c) |
| `nospeech` 0.8 | 0 | 0.0 % | 15.5 s | 149.1 s | no (c) |
| `top1+nospeech` 0.6 | 10 | 3.4 % | 0 s | 44.3 s | no |

Switch F1 on the clean tuning clips (criterion a, at least 0.95): none 1.00, `top1` 0.917, `nospeech` 0.6 0.978, `nospeech` 0.8 1.00, everything else lower.

### The held-out evaluation (once, as the protocol says)

The protocol evaluates the "least contaminated setting that meets (a) and (b)", which is `nospeech` at 0.6, against no guard. This is **not** a candidate for adoption (it failed (c)); the numbers are reported because they were asked for.

| Held-out clips (8 clean-style + 8 distractor) | No guard | `nospeech` 0.6 |
|---|---|---|
| Switch recall, clean-style clips | 18 of 19 (0.947) | 18 of 19 (0.947) |
| False switches, clean-style clips | 1 | 3 |
| Boundary error, found switches (median / max) | 0.24 / 0.83 s | 0.24 / 0.83 s |
| Non-speech sent to XLS-R | 164.6 of 345.1 s (48 %) | 38.0 s (11 %) |
| Other-language speech sent to XLS-R | 105.5 of 160.2 s (66 %) | 105.5 s (66 %) |
| All non-Bangla, non-English time sent to XLS-R | 270.1 of 505.4 s (53.4 %) | 143.5 s (28.4 %) |
| Bangla speech not sent to XLS-R | 12.2 of 696.2 s (1.8 %) | 25.9 s (3.7 %) |
| English speech sent to XLS-R | 0 s | 0 s |

The target "near 0" is not met by any setting.

### What the clips did and did not show

1. **The generated non-speech did not reproduce the real failure on the tuning clips**: only 15.5 of 414 s was ever labelled Bangla there, so criterion (c) on the tuning clips was driven almost entirely by other-language speech, not by non-speech. On the held-out clips the same generator did get 48 % of its non-speech labelled Bangla, and the no-speech guard removed most of it (164.6 s to 38.0 s). The two splits disagree because they hold different noise kinds and levels, which is a sign the generated sample is too small and too artificial to select a guard on. The held-out numbers were not used to choose anything.
2. **Other-language speech is the hard part, and it is a different problem.** Whisper `base` itself calls Assamese Bangla (top language Bangla in all 5 Assamese tuning segments) and labelled 73 % of Nepali segments Bangla after renormalising. No guard built from Whisper's own scores can separate these, and an XLS-R Bengali decode of Assamese speech is arguably not harmful, unlike a decode of music. Criterion (c) as I wrote it mixes the two; **it should have been two criteria**. I did not change it after seeing the results, because the protocol says not to.
3. **Every guard costs something on clean clips.** `top1` turns 7 of the 110 true Bangla segments in the tuning clips (Whisper's top language was, for example, Marathi, Korean or Hindi) into "other", which splits runs (8 false switches, F1 0.917). The no-speech guard at 0.6 or above costs little on tuning clips but still added 2 false switches on the held-out clean-style clips.
4. `floor` is the worst option: it cannot separate Bangla from the rest, because genuine Bangla segments often have a raw P(bn) well under 0.9 (the median over the tuning clips is 0.81).

### What I did not do

No real-video re-run: no guard was adopted, so the router is the same code and the same numbers as the first look; a second run would only repeat it.
