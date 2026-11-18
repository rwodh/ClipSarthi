# A6: which ASR model goes into the app

Status: **criteria fixed on 18 November 2026, before any measurement.** Written before the two candidate models were
downloaded for this study, before any audio was decoded for it and before any ASR step was run on this machine. The
owner set the candidates, the must-pass criteria, the test set and the ranking rule; this file turns them into
definitions that can be checked. Nothing in sections 1 to 6 is changed after a measurement exists. A change would be a
dated amendment at the end of this file, written before the affected measurement.

**Amendment 1 (section 8, 18 November 2026, not post-hoc): criterion 3 may also pass from one fixed FFmpeg `silencedetect` segmentation.**

No app code is changed by A6. No model file and no audio is added to git.

## 0. What is already known when this is written (so it cannot be hidden later)

The ranking inputs are the frozen P2 and P3 results, and they exist already:

| | Pooled strict WER, all 5,756 recordings [95 %] | P3 char drop, BanglaMUSE / SIB-Fleurs full |
| --- | --- | --- |
| BanglaASR | 37.27 % [36.45, 38.08] | 0.0245 / 0.0599 |
| XLS-R 300m Bengali | 44.07 % [43.01, 45.07] | 0.0181 / 0.0947 |

So if both candidates pass, BanglaASR ranks first on the first ranking key. **The measurements below can only change the
outcome by making a candidate fail a must-pass criterion.** That is the point of fixing the criteria first.

## 1. Candidates and exclusions

| System | Decision | Reason |
| --- | --- | --- |
| BanglaASR (`bangla-speech-processing/BanglaASR`, Whisper-small, 244 M parameters) | candidate | revision `89c3a1b9585be48d9527cd8964c150fe2eebdbaa` (the revision of the frozen P2 run) |
| XLS-R 300m Bengali (`arijitx/wav2vec2-xls-r-300m-bengali`, CTC) | candidate | revision `45ed7c704f276acb9ed6ef234b66e67a1a2cb864` (the revision of the frozen P2 run); no language model |
| whisper-base | excluded | failure floor on Bengali (strict WER 218 %) |
| whisper-large-v3-turbo | excluded | strict WER 100.7 % (greedy) on the frozen results |
| whisper-large-v3 | excluded | strict WER 74.0 % on the frozen results; also too heavy for CPU (1.55 B parameters, about 6.2 GB in float32, above the 3 GB limit; this is arithmetic, not measured) |

## 2. Test set (fixed by hash, before any ASR output was seen)

Source: the frozen manifest, **reported test recordings** (outside `asr_dev`, without the 8 SIB-Fleurs recordings
over 30 s), the same set as P2 and P3.

- **Short set, 10 recordings.** Per dataset, the 5 reported recordings with the smallest SHA-256 of
  `clipsarthi-m2-a6-v1|<recording_id>` (`research/m2/a6.py`, `pick_short`).
- **Long file, about 2 minutes.** Consecutive reported SIB-Fleurs recordings of the FLEURS **test** split, in manifest
  order from the first, concatenated with no gap: the prefix whose total length is closest to 120 s (`pick_long`).
- **Warm-up (untimed, never a result).** The BanglaMUSE `asr_dev` recording with the smallest hash of the same kind.

| Part | Recordings | Seconds |
| --- | --- | --- |
| BanglaMUSE short | `muse_0392_m2` (5.733), `muse_0111_m2` (5.196), `muse_0026_f1` (2.954), `muse_0987_m1` (3.216), `muse_0055_f1` (2.118) | 19.2 |
| SIB-Fleurs short | `sib_216_8299192327427251127` (19.08), `sib_1140_14779904443413266911` (13.32), `sib_1576_9603329847636300975` (16.44), `sib_1549_835087613305637801` (7.62), `sib_1111_4855658929333057251` (16.92) | 73.4 |
| Long file | `sib_1007_10173214416112429222` (18.54), `sib_1007_1394296299615339342` (17.28), `sib_1007_9969543251790849252` (16.08), `sib_1010_17849035764892238809` (17.58), `sib_1011_8038255511853466933` (23.52), `sib_1011_8664990033458211399` (26.40) | 119.4 |
| Warm-up | `muse_0232_m1` (4.262) | 4.3 |

**Facts about the selection, noted now.** All five SIB-Fleurs short recordings come from the FLEURS **train** split
(the hash chose them; the clean subset of P3 is dev and test only). FLEURS-train training cannot be ruled out for
BanglaASR's Whisper-small base, so a transcript quality number on these five would carry that caveat. No criterion
below depends on transcript quality of the short set, so the selection is kept as the owner defined it.

**Audio provenance.** BanglaMUSE audio from the local Mendeley archive, each file checked against the manifest's source
SHA-256 (as in `materialise.py`). SIB-Fleurs audio from `WueNLP/sib-fleurs` `ben_Beng`, revision `cca3194c3b179faec8b67a05d1a8d4ab47390e7a`
(CC BY-SA 4.0), only the parquet shards that hold these 11 recordings, each decoded length checked against the manifest
duration exactly (as in `materialise.py`). 16 kHz mono float32, the same conversion as P2. The long file is the
concatenation of those arrays; its SHA-256 and constituents are recorded in the results.

## 3. Common protocol

- **Machine:** the owner's laptop, AMD Ryzen 5 7535HS (6 cores, 12 threads), 7.2 GB RAM, Windows 11, CPU only.
  `torch.set_num_threads(4)`, `torch.set_num_interop_threads(1)`, no other process of mine running.
- **Offline:** the models and the SIB-Fleurs shards are fetched once, before measuring, to the Hugging Face cache and
  `research/data/m2/raw/` (git-ignored). Every measurement runs with `UV_OFFLINE=1 UV_NO_SYNC=1 UV_FROZEN=1
  PYTHONUTF8=1 PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1`.
- **Precision:** float32 for both (the CPU default and the P2 CTC setting; P2 ran BanglaASR in float16 on GPU).
- **One fresh process per candidate**, so one candidate's memory cannot touch the other's. Order: warm-up recording
  (untimed), the 10 short recordings one by one, then the long file.
- **The ASR step is the transformers `automatic-speech-recognition` pipeline, the same for both**, with
  `chunk_length_s=30` and `stride_length_s=5` on every input (a no-op for inputs under 30 s) and greedy decoding:
  - BanglaASR: `return_timestamps=True`, `generate_kwargs={"language": "bengali", "task": "transcribe", "num_beams": 1}`;
  - XLS-R: `return_timestamps="word"` (CTC word offsets). If the pipeline itself cannot return CTC word offsets, a
    direct call (`processor.decode(..., output_word_offsets=True)`, frame time = samples / frames / 16000) is
    used instead, and which path ran is recorded.
- **Versions** (torch, transformers, numpy, soundfile, librosa, Python, CPU string) are recorded in the results. They
  differ from the P2 kernels (transformers 5.20.2 on Kaggle, a CUDA torch); this is a stated limitation of any WER
  comparison between this run and P2, not of the criteria.

## 4. The five must-pass criteria

A candidate must pass **all five**. Each is measured on the whole run of that candidate (warm-up excluded from timing
only).

1. **Peak RAM of the ASR step ≤ 3 GB (3,000 MB).** The peak working set of the candidate's process
   (`GetProcessMemoryInfo` `PeakWorkingSetSize`, `p3_cnn.peak_memory_mb`), read after the last transcription, so it covers
   Python and torch imports, model load, warm-up, the 10 short recordings and the long file. Also reported: the peak
   after loading, and after the short set.
2. **Real-time factor ≤ 1.0.** Per recording, RTF = seconds of the ASR step (feature extraction, forward pass or
   generation, decoding to text and timestamps; not model loading, not reading audio) divided by the audio length.
   **Both** the pooled RTF of the 10 short recordings (sum of seconds over sum of audio) **and** the RTF of the long
   file must be ≤ 1.0. A recording whose RTF falls in 0.9 to 1.1 is run three times more and the median of the four
   is used.
3. **Timestamps usable for SRT.** Granularity: **segment level at minimum** for Whisper-type models, taken from the model's own timestamp tokens
   (a model that returns no timestamp tokens, so that every cue is just a 30 s window boundary, fails); **word offsets from CTC** for
   XLS-R. For every one of the 11 files, all of these hold:
   - at least one cue; every `start < end`; `start ≥ 0`; starts non-decreasing; every `end` ≤ audio length + 1.0 s;
   - every cue has non-empty text, and the cue texts joined with single spaces equal the transcript (whitespace-normalised);
   - for the CTC path, one offset pair per transcript word (the count of offsets equals the number of words), with the same
     ordering rules, and the SRT is built by grouping 8 consecutive words into a cue;
   - an SRT file written from the cues (`HH:MM:SS,mmm --> HH:MM:SS,mmm`, indices 1..n) is read back by a strict parser and gives
     the same cues to the millisecond.
   Described but **not** pass/fail: median and maximum cue length; and, on the long file, how many of the 5 known
   boundaries between the concatenated recordings have a cue or word boundary within 1.0 s. Timestamp **accuracy** is not
   measured (there is no reference timing); only structural validity is.
4. **Licence allows use in the app.** The licence stated on the model card at the pinned revision (and on the card of
   the base model it was fine-tuned from) must be a permissive one that allows use inside an application (MIT, Apache-2.0, BSD).
   Non-commercial, research-only, share-alike-on-the-model or unstated fails. This is a read of the cards, not legal
   advice; training-data licences are listed, not assessed.
5. **Handles the 2-minute input without failure.** On the long file: no exception, no out-of-memory; a non-empty transcript;
   at least 90 % of its letters in Bengali script; the last timestamp ends at 0.8 or more of the audio length (a silent drop
   of later windows fails); and at least 50 % as many words as the concatenated references (a collapse of the output fails).
   Criteria 1 and 2 must also hold while it ran.

If a candidate fails only criterion 3 because the model gives no usable timestamps, nothing is added to rescue it in A6
(no forced aligner, no voice-activity segmenter): the report says so and the owner decides.

## 5. Ranking among the candidates that pass

1. **Pooled strict WER across both datasets from the frozen P2 results** (`../outputs/m2/p2_full/full/summary_full.json`, scope `all`,
   strict view, 5,756 recordings; the figures in section 0). The lower point estimate wins when the two 95 % intervals do not overlap.
2. **If they overlap, the P3 drop decides:** the mean of the char TF-IDF macro-F1 drop on the two primary scopes
   (BanglaMUSE published, SIB-Fleurs full), from the final P3 (`p3_t2_drop.csv`); lower wins. The word classifier's drop is
   shown beside it, and the CNN is not used (experimental).
3. If only one candidate passes, it is chosen without ranking. If none passes, **no model is chosen**; the report says which
   criterion failed for which candidate, and no criterion is relaxed afterwards.

## 6. Reported, and what is only described

One table per run with, for each candidate: peak RAM (after load, after the short set, final), RTF (pooled short, long, and
per recording in the CSV), the timestamp checks (each check of criterion 3 pass or fail, and the descriptive figures), the
licence (model and base model, and the training data named on the cards), criterion 5 with its sub-checks, the pooled
WER with its interval and the P3 drops. Then the decision, and its limitation.

Side checks, **descriptive only, not criteria**: how many of the 10 short transcripts equal the frozen P2 hypothesis for
that recording (the pipeline with timestamps and chunking is not the P2 decoder); the strict WER of the 10 short
transcripts and of the long file against their references (n is tiny; no interval is claimed); the model load time.

**Limitation stated in advance:** the test set is read speech only (BanglaMUSE sentences read in a studio; FLEURS read
sentences). **No spontaneous speech and no code-mixed speech was tested**, nor video audio with music or noise, nor other
dialects, speakers or recording chains; 11 files on one machine and one run settle the pass or fail of the five criteria,
not general quality. The long file is read sentences joined without pauses, which is easier for segmentation than real
speech. The ranking uses WER measured without timestamps and in float16 on GPU (BanglaASR) in P2; the app's timestamped
CPU decoding can differ.

## 7. Outputs

`research/outputs/m2/a6/`: `A6_RESULTS.md` (the table, the decision and the limitation), `a6_results.json`, `a6_results.csv`
(one row per candidate and recording), and the SRT files written from the 11 files for each candidate and each timestamp
source (`srt/`). No audio, no model, no parquet.

## 8. Amendment 1 (owner's, 18 November 2026): criterion 3 may pass from a second timestamp source

**Dated 18 November 2026. Not post-hoc.** The model-timestamp measurement of section 3 (the pipeline with
`return_timestamps`) had been started before this amendment was requested. When this amendment was written, no
timestamp result and no other measurement result of any kind had been read: the worker outputs and the run log were not
opened. The run's own automatic analysis step still holds the unamended criterion 3 and writes preliminary result files
(`A6_RESULTS.md`, `a6_results.json`); those are not read before the amended analysis and are overwritten by it. The
amended analysis is written after this commit.

**What changes.** Criterion 3 (section 4) is replaced by: *timestamps pass if usable SRT segments come either from the
model's own timestamp output (source `model`, the checks of section 4, criterion 3) or from one fixed external
segmentation step applied identically to both candidates (source `silencedetect`, below).* This replaces the sentence
"nothing is added to rescue it in A6 (no forced aligner, no voice-activity segmenter)": FFmpeg `silencedetect` is the one
permitted external step; nothing else is.

### 8.1 The external step (fixed; FFmpeg is already a dependency of the app, `ffmpeg-python`)

1. **Silence detection.** `ffmpeg -nostdin -i <file>.wav -af silencedetect=noise=-35dB:d=0.5 -f null -` on the 16 kHz mono
   file (the test array written as 16-bit PCM WAV). **Noise threshold −35 dB, minimum silence duration 0.5 s.** The
   `silence_start` and `silence_end` lines of its log are read; a silence still open at the end of the file ends at the
   audio length.
2. **Speech intervals** are what lies between the silences, within [0, audio length]. A file with no silence found is
   one interval; a file that is all silence has no interval and fails.
3. **Merge (every segment at least 1 s).** While an interval shorter than 1.0 s exists and there is more than one interval:
   take the shortest such interval (the earliest on a tie) and join it to its neighbour across the smaller gap (the
   previous one on a tie). The joined interval runs from the earlier start to the later end, silence between them included.
4. **Split (every segment at most 15 s).** An interval longer than 15.0 s is cut into *n* = ceil(length / 15) equal parts.
5. **Result:** disjoint segments, each between 1.0 and 15.0 s (checked, within 1 µs), in time order. They are the SRT cues' times.
6. **Text.** Each segment's samples are transcribed on their own by the candidate, with the same model, precision, threads,
   language and task as in section 3, greedy, **without** timestamps (BanglaASR: `return_timestamps=False`; XLS-R: plain CTC
   decoding). A segment whose text is empty is not a cue (the number of such segments is reported). The transcript of a file
   is the cue texts joined with single spaces.

### 8.2 Checks for source `silencedetect` (all must hold, for each of the 11 files)

At least one cue; cues disjoint and in order, each 1.0 to 15.0 s long; every `end` ≤ audio length + 1.0 s; every cue text
non-empty; an SRT file written from the cues is read back by the strict parser and gives the same cues to the millisecond.
Described, not pass/fail: cue count, median and maximum cue length, empty segments, and on the long file how many of the 5 known
recording boundaries have a cue edge within 1.0 s.

### 8.3 Which source and which run decide

- **Both pipelines are run for both candidates**, on the same files, in fresh processes, offline, in the same order, so that
  nothing differs between the candidates. The silencedetect run adds the FFmpeg time (the step itself) to its seconds, and its peak RAM is the
  worker process's (FFmpeg is a separate short process, not included; this is stated, not hidden).
- **Source recorded per candidate:** `model` if the model-timestamp checks pass on all 11 files; otherwise `silencedetect` if
  its checks pass on all 11; otherwise `none`, and criterion 3 fails. When both pass, the source is `model` (the model's own
  timing is preferred).
- **Criteria 1, 2 and 5 are judged on the run of the source that passed criterion 3**, because that is the pipeline the app would
  run: the model-timestamp run for `model`, the silencedetect run for `silencedetect`. Both runs are reported in full.
- Ranking (section 5), the test set, the thresholds of criteria 1, 2, 4 and 5 and the limitation (section 6) are unchanged. The
  limitation gains one sentence: the silence-based segmentation was tried only on read speech with clean silences; speech over
  music or noise, where `silencedetect` at −35 dB finds no pauses, is not covered, and cutting at fixed 15 s parts can cut a word.
