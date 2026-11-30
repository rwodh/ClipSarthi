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
