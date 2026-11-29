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
