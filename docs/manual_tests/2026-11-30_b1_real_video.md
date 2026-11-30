# B1 real-video check of the Mixed (routed) path (2026-11-30)

Observations from single runs, not measurements of accuracy. Driver: `scripts/run_b1_real_video.py` (one fresh process per run, `scripts/check_resources.py --mode real-video`, `CATEGORY_MODEL = "multilingual_v1"` as in C6 run 3). Raw files: `docs/b1_routing/real_video/*.json`. Machine: Ryzen 5 7535HS, 7.7 GB RAM, CPU only, browser and editor open (free RAM at submit 580 to 1,200 MB, listed per run in the files). Close-to-identical conditions were not enforced, so times differ between repeats for reasons that are not the code (see the Bangla baseline below).

Code: `product/b1-b3-routing` (flag `ASR_ROUTING = "segment"` and language "mixed" for the routed runs; Auto and flag off for the others) against `main` at `6c06ff0` (a detached worktree).

**The 2026-11-23 code-mixed vlog was not available.** It is not on disk (the app deletes downloaded videos after 24 hours) and the only vlog-like file found, "A week in my workaholic life", is 15 min 49 s, not 8 min 32 s. It is reported below as an extra file of unknown language mix, not as the vlog. **The code-mixed check the owner asked for is therefore still open**: it needs the original file or URL.

## 1. Flag off: identical to main

| Video | Subtitle file, main `6c06ff0` | Subtitle file, branch with flag off | Result |
|---|---|---|---|
| `c6_en_10min` (Auto) | SHA-256 `a2511ccb…`, 72 cues | `a2511ccb…`, 72 cues | byte-identical |
| `c6_bn_10min` (Auto) | `f7239728…`, 141 cues | `f7239728…`, 141 cues | byte-identical |

## 2. Routed path (language Mixed)

| Video | Language result | Shares of speech | Runs | Cues (file-level) | Transcription step, routed vs file-level | Whole pipeline, routed vs file-level | Peak committed RAM, routed vs file-level | Peak working set |
|---|---|---|---|---|---|---|---|---|
| `c6_en_10min` | mixed | en 58 %, bn 42 % | 3 | 136 (72) | 196 s vs 119 s | 201 s vs 181 s | 4,161 vs 4,537 MB | 2,044 vs 1,513 MB |
| `c6_bn_10min` | bn | bn 100 % | 1 | 141 (141) | 245 s vs 230 s (+6 %) | 252 s vs 238 s | 4,015 vs 4,304 MB | 1,961 vs 2,029 MB |
| extra: "A week in my workaholic life" (949 s) | mixed | en 82 %, bn 18 % | 23 | 267 (246) | 312 s vs 268 s (+16 %) | 342 s vs 398 s | 4,161 vs 4,685 MB | 1,869 vs 1,538 MB |

* The routed Bangla subtitles are **byte-identical** to the file-level ones (same SHA-256), as the design says they should be for a single-language file.
* Peak committed RAM was lower on the routed path in all three (about 300 to 520 MB), because Whisper is released before XLS-R is loaded. All eight runs are under the 6,000 MB limit (C1b). The peak working set is higher where both models were used.
* Time: +6 % and +16 % in the transcription step where the routed result is not distorted (the English video's figure is not comparable, see section 3). The plan's target was at most +15 %; the 949 s file is slightly over it. One run each. The Bangla file-level baseline on `main` took 413 s and on the branch 238 s with the same code, so run-to-run noise on this machine is large (free RAM at submit was 803 MB and 778 MB; the cause was not investigated); read these times as rough.
* No run fell back to the file-level path.

## 3. A failure: non-speech audio is routed to the Bangla model

The English check video came out as "mixed, 42 % Bangla". Its Bangla run is 197 s to 451 s. The file-level (Auto) run produced **no cues at all** between about 197 s and 450 s, and Whisper returns an empty text for that stretch even when forced to English. The audio there is loud (RMS about 0.14 against 0.07 in the speech parts), so it is probably music or game sound, not speech. XLS-R wrote 67 cues of Bengali-script text for it, which is garbage.

Why it happened (checked on four 20 s slices of that stretch): Whisper's language distribution there is spread over unrelated languages (top languages Bangla 0.29 to 0.73, then Romanian, Armenian, Marathi, Georgian, Basque). English is near zero, so renormalising over Bangla and English gives a Bangla share of about 0.97, which passes the 0.70 threshold. The `ROUTING_MIN_MASS` guard of 0.20 does not catch it, because the Bangla probability alone is 0.29 or more. The same pattern is the likely cause of the 12 scattered short Bangla runs in the 949 s file (18 % Bangla in what Auto transcribed as English), but that was not checked.

This is a weakness of the design (a language decision with no "this is not speech" outcome), not of the thresholds. The dev clips could not reveal it: they contain only clean read speech. **Nothing was tuned on this video** (it is a check video). A proposed follow-up is in the report to the owner: add non-speech and other-language segments to the synthetic dev clips and use them to set a guard (for example an absolute floor on the Bangla probability, a requirement that Bangla be Whisper's top language, or skipping segments Whisper finds no speech in).

## What these runs support

* With the flag off the English and Bangla subtitles are unchanged from `main`.
* On a pure Bangla video the routed path gives the same subtitles as the file-level path, with lower peak committed memory and about 6 % more transcription time.
* On a video with long non-speech stretches the routed path can label them Bangla and produce Bengali-script garbage where the file-level path produced nothing. This is why Mixed stays experimental and off by default.
* Whether Mixed helps on real code-mixed speech is **not** shown by these runs.
