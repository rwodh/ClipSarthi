# C6 resource report: `CATEGORY_MODEL = "multilingual_v1"` on the 8 GB laptop

Machine: Windows 11, AMD Ryzen 5 7535HS (6 cores), 7.7 GB RAM, CPU only, Python 3.12. Browser, editor and
other programs were open during every run (about 2 GB free before each run), as in normal use.
Raw numbers: `docs/c6_resources/*.json`. Script: `scripts/check_resources.py`.

**Limits (fixed on 2026-11-28 before any measurement, unchanged):**
peak RAM <= 6,000 MB (the larger of peak working set and peak committed memory) and <= 10 s of content
analysis for a 10-minute video. Run 1 is kept as measured; run 2 uses the same limits for the
conditions the owner asked for on 2026-11-29 and is labelled C1b / C2b.

## Run 1: all models loaded at once (kept, FAIL)

Whisper base, XLS-R 300m Bengali, DistilBART, DistilBERT and the topic encoder in one process,
then a 1,500-word transcript through the topic model. Nothing released, encoder loaded on first use.

| Bundle | C1 peak RAM (limit 6,000 MB) | C2 first analysis, 1,500 words (limit 10 s) |
|---|---|---|
| local 500-per-label (`e5_A_E1_W128`) | 6,647 MB committed (working set 1,391): **FAIL** | 5.7 s: pass (0.9 s warm) |
| provisional (`e5_D_E1_W512`), run 1 | 6,643 MB (working set 1,875): **FAIL** | 23.2 s: **FAIL** (1.3 s warm) |
| provisional (`e5_D_E1_W512`), repeat | 6,645 MB: **FAIL** | 45.3 s: **FAIL** (0.9 s warm) |

The four existing models alone commit about 5,380 MB before the encoder is added.

## Run 2: real 10-minute videos through the whole pipeline, flag on (C1b / C2b)

Changes measured: the speech model (Whisper or XLS-R) is released right after transcription; the topic
encoder is loaded once in a background thread at start-up; the pipeline runs with the real
`run_pipeline` (language auto-detected, English: Whisper, sentiment, keywords, DistilBART summary;
Bangla: XLS-R, Bangla CNN sentiment).

**The videos are real speech looped to exactly 10:00, not original 10-minute videos.** English: two
real clips (3:16 and 4:15) joined (3:16 + 4:15 + 2:29 of the first again); Bangla: a real 8:12 clip plus
its first 1:48 again; black picture. The transcripts are real (1,173 and 962 words). This is
a stand-in for a 10-minute video of continuous speech, nothing more.

| Run | Flag | Peak working set | Peak committed | C1b (<= 6,000 MB) | Analysis, warm | C2b (<= 10 s) | Whole pipeline |
|---|---|---:|---:|---|---:|---|---:|
| English | multilingual_v1 | 1,632 MB | 4,560 MB | **pass** | 12.2 s | **FAIL (outlier)** | 228 s |
| English, repeat 1 | multilingual_v1 | 1,498 MB | 4,569 MB | pass | 1.8 s | pass | 194 s |
| English, repeat 2 | multilingual_v1 | 1,502 MB | 4,534 MB | pass | 1.4 s | pass | 184 s |
| Bangla | multilingual_v1 | 2,329 MB | 4,302 MB | **pass** | 2.4 s | **pass** | 218 s |
| English baseline | legacy_nb | 1,444 MB | 4,161 MB | pass | n/a | n/a | 283 s |
| Bangla baseline | legacy_nb | 1,818 MB | 3,530 MB | pass | n/a | n/a | 246 s |

How to read it:

- **C1b: pass in every run** (4.3 to 4.6 GB committed). The flag adds about 400 MB (English) and 770 MB
  (Bangla) of committed memory over the legacy path.
- **C2b: 3 of 4 runs pass; English run 1 = 12.2 s FAIL (probable paging, unproven).** The other two English runs took 1.8 s and
  1.4 s, the Bangla run 2.4 s. The 12.2 s run started its analysis with a smaller resident working set
  (345 MB against 566 to 602 MB), so the likely cause is Windows having paged out the idle encoder while Whisper
  ran and the PC being short of free RAM; I did not prove it. Treat C2b as "usually about 2 s, with
  occasional multi-second delays on this memory-tight machine".
- **Releasing the speech model matters a little:** one A/B run on English with the release switched off
  peaked at 4,887 MB committed against 4,534 to 4,569 MB with it (about 320 to 350 MB less). One run each; the
  noise between runs is of the same order.
- Peak memory is reached during the English summary (DistilBART), after transcription, so the topic step
  does not set the peak.

## Run 3 (controlled): 5 English + 3 Bangla, flag on, same 10-minute videos as run 2

Limits unchanged (C2b <= 10 s, C1b <= 6,000 MB). Same two videos as run 2 (`c6_en_10min.mp4`, `c6_bn_10min.mp4`, looped real
speech, see above), same `scripts/check_resources.py --mode real-video --category-model multilingual_v1`, one fresh process
per run, driven by `scripts/run_c6_run3.py`. Raw numbers: `docs/c6_resources/run3_*.json` (include the largest other processes).
The run-2 12.2 s line above is unchanged and not relabelled.

**What was and was not controlled.** In every run the background warm start had finished before the video was submitted
(the script waits for it; both timestamps are in the table and the json). Free RAM was logged before each run and at submit.
**I did not close the browser or the editor:** the session runs inside VS Code, and I did not close your other programs. Free RAM
at video submit was 477 to 1,242 MB, which is tighter than in run 2 (about 2 GB free before the run). Nothing else was started
during the 8 runs.
Two earlier launches are not in the table: (a) the driver was first started with the system Python (no streamlit): all 8
launches crashed at import and measured nothing, files deleted; (b) a restart was stopped during its first run because I ran
the test suite at the same time, so that run was not controlled; it was discarded and everything restarted.

| Run | Free RAM at submit | Warm start (submitted - finished, s) | Process working set at analysis start | Page faults in analysis steps | Analysis, warm | C2b (<= 10 s) | Peak committed | Peak working set | Whole pipeline |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|
| EN 1 | 782 MB | 04:07:20 - 04:07:40 (20.0) | 559 MB | 129,724 | 2.15 s | pass | 4,534 MB | 1,466 MB | 210 s |
| EN 2 | 1,166 MB | 04:11:43 - 04:12:04 (20.5) | 574 MB | 109,517 | 1.03 s | pass | 4,532 MB | 1,618 MB | 162 s |
| EN 3 | 1,224 MB | 04:15:00 - 04:15:13 (13.3) | 587 MB | 110,776 | 0.92 s | pass | 4,533 MB | 1,476 MB | 130 s |
| EN 4 | 1,242 MB | 04:17:37 - 04:17:50 (13.6) | 859 MB | 93,687 | 0.71 s | pass | 4,545 MB | 1,758 MB | 141 s |
| EN 5 | 1,105 MB | 04:20:25 - 04:20:40 (14.7) | 562 MB | 113,940 | 0.87 s | pass | 4,567 MB | 1,437 MB | 143 s |
| BN 1 | 779 MB | 04:23:18 - 04:23:32 (14.2) | 585 MB | 57,491 | 1.37 s | pass | 4,305 MB | 1,809 MB | 209 s |
| BN 2 | 810 MB | 04:27:14 - 04:27:27 (12.8) | 341 MB | 59,926 | 1.30 s | pass | 4,297 MB | 1,805 MB | 234 s |
| BN 3 | 477 MB | 04:31:33 - 04:31:47 (13.8) | 469 MB | 54,636 | 2.11 s | pass | 4,301 MB | 2,008 MB | 216 s |

All 8 runs succeeded; no failures. C2b: 8 of 8 pass, worst 2.15 s. C1b: 8 of 8 pass, worst 4,567 MB committed. "Working set" is the
whole process (the encoder cannot be separated from torch/transformers). `psutil` page faults on Windows count soft and hard
faults together, so they do not show disk reads by themselves.

**Does run 3 support the paging explanation? No.** The 12.2 s outlier did not recur in 8 runs, even though free RAM at submit was
lower than in run 2. The run-2 outlier started with a 345 MB working set; BN 2 started at 341 MB and its analysis took 1.30 s.
Across the 8 runs a low starting working set did not predict a slow analysis: the two slowest (EN 1 2.15 s, BN 3 2.11 s) started at
559 and 469 MB, and the highest-WS run (EN 4, 859 MB) was the fastest, but the spread is small (0.7 to 2.2 s) and eight points
cannot show a relationship. The page-fault counts do not separate the slow runs from the fast ones either (EN 1 has the most faults and is the slowest English run;
BN 3 is slow with the fewest). So a small resident encoder is not by itself enough to cause a multi-second delay, and the
paging explanation stays unproven. It is not ruled out: the 12.2 s run may have had heavier memory contention from other programs
than these runs, which I did not reproduce or measure. What run 3 does show is that with the warm start finished, the analysis
normally takes 0.7 to 2.2 s here; one 12.2 s outlier in 12 English/Bangla runs in total (run 2 + run 3) remains unexplained.

## Start-up (reported separately, not judged)

Warm start of the topic encoder in the background, from a fresh process (includes importing torch and
transformers, about 9 s of it):

| Run | Seconds |
|---|---:|
| English (first) | 144 |
| Bangla | 64 |
| English repeat 1 | 51 |
| English repeat 2 | 23 |

It varies a lot with free RAM and disk cache; the first video waits for it only if it is submitted
before the load finishes. After warm start the process holds about 2,430 MB committed (mostly the
torch/transformers libraries), 210 to 820 MB of it in the working set.

## Not covered

- Real 10-minute videos from the web (these runs loop real speech; see above).
- The legacy path was only re-measured as a baseline; its behaviour is unchanged by this work.
- Whisper reloading for the next video (the release step means every video loads its speech model again
  from the local disk cache; the English runs show it inside the "Transcribing" step).
