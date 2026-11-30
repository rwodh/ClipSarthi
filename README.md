# ClipSarthi

ClipSarthi is a Streamlit app that turns the speech in a video into text. You give it a video file or a YouTube link. It gives you back a transcript and subtitles. For English it also gives a content category, the sentiment, keywords and a short summary. Bangla has its own pathway, which is **Experimental**.

Everything runs on your own computer, on the CPU. No API keys are needed.

**Contents:** [What it does](#what-clipsarthi-does) · [Screenshots](#screenshots) · [Language support](#language-support) · [Bangla pathway](#the-bangla-pathway-experimental) · [Install and run](#install-and-run) · [Tests](#run-the-tests) · [YouTube](#youtube-downloads) · [Known limitations](#known-limitations) · [Troubleshooting](#troubleshooting) · [Project structure](#project-structure) · [Architecture](#architecture) · [Research summary](#research-summary) · [Reports](#reports) · [Licences](#licences-and-credits)

---

## What ClipSarthi does

### Inputs

| Tab | Input |
| --- | --- |
| Process URL | One YouTube link (best effort, see [YouTube downloads](#youtube-downloads)) |
| Upload File | A video file: mp4, mov, avi or mkv |
| Batch Process | Several YouTube links, one per line |

Above the tabs you choose the spoken language: **Auto-detect** (default), **Bangla** or **English**. A manual choice skips detection. Use it when the app gets the language wrong; a wrong manual choice gives poor output.

### Outputs

| Output | English | Bangla | Other languages |
| --- | --- | --- | --- |
| Transcript (.txt), with a **Show timestamps** switch (off by default) | yes | yes | yes, may be unreliable |
| Subtitles (.srt) | yes | yes | yes, may be unreliable |
| Category (top 3 with confidence), keywords, summary (.txt) | yes | no | no |
| Sentiment | yes | yes, Experimental, may say "Not sure" | no |
| Topic (7 topics) | no | yes, Experimental, shown in a collapsed section, may say "Not sure" | no |

You can also download the video and the audio. For a YouTube link you choose the video and audio quality. Files the app makes are saved in `outputs\` and deleted automatically after 2 to 24 hours.

---

## Screenshots

These show the v1 interface (June 2026), before the Bangla pathway was added. The layout is the same today; the language selector and the Bangla results are not shown here.

| Home (dark mode) | Analysis results (dark mode) |
| --- | --- |
| ![ClipSarthi home page in dark mode](docs/images/v1-homepage-dark.png) | ![Analysis results with language, duration, category predictions and keywords](docs/images/v1-results-dark.png) |
| **Analysis results (light mode)** | **Video quality picker** |
| ![Analysis results in light mode](docs/images/v1-results-light.png) | ![Video quality picker with resolutions and approximate size](docs/images/v1-video-quality-picker.png) |

---

## Language support

Status is based on measured results only. **Supported** means the whole feature set is available and the English models behave as documented. **Experimental** means it works but was measured on read speech only, and the app says so on screen. **Unsupported** means it is not offered or not validated.

| Language or case | Transcript and subtitles | Sentiment | Topic or category | Keywords and summary |
| --- | --- | --- | --- | --- |
| English | **Supported** | **Supported** | **Supported** (category) | **Supported** |
| Bangla | **Experimental** | **Experimental** | **Experimental** (topic) | Unsupported |
| Bangla-English code-mixed speech | Unsupported by default. **Experimental** only through the optional Mixed choice (`ASR_ROUTING = "segment"`, off by default): each stretch between pauses goes to the Bangla or the English speech model | Unsupported | Unsupported | Unsupported |
| Any other language | Unsupported (output is provided but may be unreliable) | Unsupported | Unsupported | Unsupported |

**English** uses:

* Transcript: OpenAI Whisper `base`
* Category: a small TF-IDF + Multinomial Naive Bayes classifier (see [Known limitations](#known-limitations))
* Sentiment: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, pinned to revision `714eb0f`
* Keywords: spaCy `en_core_web_sm`
* Summary: `sshleifer/distilbart-cnn-12-6`

---

## The Bangla pathway (Experimental)

When the language is Bangla, Whisper does not write the transcript. Instead:

1. FFmpeg cuts the audio at pauses into pieces of 1 to 15 seconds.
2. Each piece is transcribed by `arijitx/wav2vec2-xls-r-300m-bengali` (XLS-R, Apache-2.0), pinned to revision `45ed7c704f276acb9ed6ef234b66e67a1a2cb864`.
3. Subtitles are built from the word timings, at most 8 words per line.
4. Two small character-level CNNs guess the **sentiment** (positive or negative) and the **topic** (7 topics). Both are marked **Experimental**. When a model is not confident enough, the app says **"Not sure"** and shows no label.

The first Bangla job downloads about 1.3 GB of model files, so it needs internet once. Later jobs work offline.

**How good is it?** Measured on **read speech only** (research branch `research/m2`; sources are listed under [Research summary](#research-summary)):

| Measure | Result |
| --- | --- |
| Word error rate of the speech model, all 5,756 recordings | 44.1% (95% interval 43.0 to 45.1) |
| ...on short studio-read sentences (BanglaMUSE) / longer read FLEURS sentences (SIB-Fleurs) | 27.6% / 54.3% |
| Sentiment model, macro-F1 on clean text (cross-validated) | 0.904 (95% interval 0.885 to 0.922) |
| Topic model, macro-F1 on clean text (cross-validated) | 0.492 (95% interval 0.455 to 0.528); always guessing the most common topic is right 26.4% of the time |
| Sentiment with "Not sure" (held-out check) | precision 0.904 at 93.8% coverage; target 0.9 **not confirmed** |
| Topic with "Not sure" (held-out check) | precision 0.759 at 31.9% coverage; target 0.7 **not confirmed**. The topic says "Not sure" for about 2 recordings in 3 |

The "Not sure" thresholds were validated for the research cross-validation models only; their transfer to the models inside the app is not validated.

**None of this was measured on real video audio, music, noise, spontaneous speech or mixed Bangla-English speech.**

---

## Install and run

All commands are for the Windows Command Prompt (cmd), run from the project folder.

### 1. Install the tools

| Tool | Why | Check it with |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Installs Python and all packages | `uv --version` |
| Python 3.12 | Runs the app. uv installs it for you (pinned in `.python-version`). | `uv run python --version` |
| [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) | Reads and cuts audio. The `ffmpeg` program must be on your PATH, not just the Python package. | `ffmpeg -version` |
| A JavaScript runtime: [Deno](https://deno.com/) 2.3 or newer (preferred) **or** [Node.js](https://nodejs.org/) 22 or newer | YouTube links only (see [YouTube downloads](#youtube-downloads)) | `deno --version` or `node --version` |

ClipSarthi finds Deno or Node on your PATH by itself. If both are installed, Deno is used. After installing a tool, open a new cmd window so the PATH is updated.

### 2. Install the packages

```bat
uv sync
```

This creates the `.venv` folder and installs every package from `uv.lock`, including the test tools and the research packages.

> **App only?** To skip the test and research packages, use `uv sync --no-default-groups`, and start the app with `uv run --no-default-groups streamlit run app.py`. Without the flag on `uv run`, the other packages are installed again.

### 3. Run the app

```bat
uv run streamlit run app.py
```

Then open <http://localhost:8501> in your browser.

### Run the tests

```bat
uv run pytest -q
```

A few tests skip unless you point them at research data through environment variables (for example `CLIPSARTHI_A7_RESULTS`); the skip message names the variable.

---

## YouTube downloads

**Upload first.** Uploading a video file is the reliable way to use ClipSarthi. YouTube links are **best effort**: YouTube changes often and can block or slow down downloads at any time.

ClipSarthi does **not** use cookies, does not log in to YouTube, and does not try to get around blocks. If a YouTube link does not work, get the video in a way you are allowed to, and upload the file.

How it works:

* Downloads use [yt-dlp](https://github.com/yt-dlp/yt-dlp). YouTube asks the downloader to solve a small JavaScript challenge. yt-dlp does this with the JavaScript runtime you installed and the `yt-dlp-ejs` package.
* For processing, the app downloads a small, low-quality video (usually 360p), because only the audio matters.
* In the quality choice, a video without its own sound is joined with the best audio track, so every video download has sound.
* If the quality you chose is no longer offered, the app downloads another one and says so, for example "360p (1080p unavailable)". If nothing can be downloaded, it shows an error.

---

## Known limitations

* **Bangla-English code-mixed speech fails by default.** Code-mixed speech is not supported with Auto, Bangla or English chosen. An optional, experimental **Mixed** choice (off by default, `ASR_ROUTING = "segment"`, see [RUNBOOK](RUNBOOK.md) section 2b) sends each stretch between pauses to the Bangla or the English model. It cannot handle words that switch language inside a sentence, its thresholds were set on synthetic clips of read speech only ([dev clips](docs/b1_routing/dev_clips_report.md)), and on one real video it labelled a long non-speech stretch as Bangla and wrote Bengali-script garbage for it ([real-video check](docs/manual_tests/2026-11-30_b1_real_video.md)). A guard against the non-speech problem was tried on synthetic clips and **not adopted**, because no setting met the criteria ([part 2 of the dev-clip report](docs/b1_routing/dev_clips_report.md)). Its benefit on real code-mixed speech has not been shown. The manual test below was done before this choice existed. We saw this in one manual test, not a systematic measurement: Auto routed the video to English and garbled the Bangla, and forcing Bangla gave scrambled mixed text ([notes](docs/manual_tests/2026-11-23_real_video_tests.md)). The research tested read speech only.
* **Bangla transcripts are rough on spontaneous speech.** Observed in one manual test, not systematically measured: the transcript followed the speech but was rough ([notes](docs/manual_tests/2026-11-23_real_video_tests.md)). The speech model was measured on read speech only. Expect many wrong words on real conversations, noise or music.
* **Bangla is Experimental.** Sentiment and topic were trained on single read sentences. The topic model is weak (macro-F1 0.492 on clean text), which is why it often says "Not sure".
* **Language detection can be wrong for Bangla.** On read speech, Whisper `base` detected Bangla in only 81.3% (BanglaMUSE) and 88.7% (SIB-Fleurs) of recordings. If the result is in the wrong language, choose **Bangla** by hand and run it again.
* **YouTube links are best effort.** Upload the file when you can.
* **The English category classifier is small.** It was trained on 160 of 200 English headlines (5 categories). On the 40 held-out headlines its accuracy was 0.725 (95% interval 0.57 to 0.84).
* **Memory.** The Bangla pathway loads several models. On an 8 GB laptop a Bangla job can be slow while Windows moves data to the page file; keep the page file on. `scripts\check_bangla_memory.py` measures peak memory on your machine.
* **The "n challenge" warning.** A message such as "n challenge solving failed" appears now and then (about 1 run in 6 in our tests). It is a bug in `yt-dlp-ejs`, not in your setup. The download fallback works around it, so the job still completes. Once a `yt-dlp-ejs` release newer than 0.8.0 exists, update with:

  ```bat
  uv lock --upgrade-package yt-dlp --upgrade-package yt-dlp-ejs
  uv sync
  ```

---

## Troubleshooting

**HTTP Error 403: Forbidden** (or "Requested format is not available") when using a YouTube link:

1. Update yt-dlp:

   ```bat
   uv lock --upgrade-package yt-dlp --upgrade-package yt-dlp-ejs
   uv sync
   ```

2. Check that a JavaScript runtime is installed and on your PATH:

   ```bat
   deno --version
   node --version
   ```

   You need Deno 2.3 or newer, or Node 22 or newer. If you just installed one, open a new cmd window.
3. Start the app again.

If it still fails, upload the video file instead.

**Warning "No supported JavaScript runtime could be found"**: install Deno or Node (see [Install](#1-install-the-tools)) and start the app again.

**FFmpeg errors**: run `ffmpeg -version`. If cmd does not know the command, FFmpeg is not on your PATH.

---

## Project structure

The production app and the research work are kept separate.

**Production code** (what the app runs):

```text
app.py                  Streamlit app: tabs, language choice, quality choice, downloads
config.py               Paths, model names, Bangla settings
core/                   Pipeline, language table, file handling
transcription/          Whisper, Bangla speech model, audio segmenter
subtitle/               SRT subtitles
summarization/          English summary
nlp/                    Sentiment, keywords, Bangla classifiers, vendored text normaliser
ml/                     English category classifier
ui/                     Result views and download buttons
utils/                  YouTube download, audio extraction, logging
models/                 English category classifier; experimental Bangla models in models/experimental/
data/                   Dataset for the English category classifier
scripts/                Helper scripts (classifier evaluation, Bangla memory check)
tests/                  Tests
notebooks/              Category classifier notebook
docs/                   Reports (PDF), architecture diagrams, screenshots, handoff and manual test notes
```

**Research** (not used by the app): `research/`. The app does not need anything in it to run. The Bangla text normaliser came out of the research work; the app uses its own frozen copy in `nlp/vendor/normaliser_v1_0_2/`.

The research packages are in their own `research` group in `pyproject.toml`. A plain `uv sync` installs them; `--no-default-groups` and `requirements.txt` do not.

---

## Architecture

Diagrams are in [`docs/architecture/`](docs/architecture/).

| Diagram | Shows | As of |
| --- | --- | --- |
| [System workflow](docs/architecture/2026-11_system-workflow.png) | The end-to-end pipeline, with the proposed research extension (dashed) | Early Nov 2026, before the Bangla pathway (Whisper only, no XLS-R) |
| [ML workflow, detailed](docs/architecture/2026-11_ml-workflow-detailed.png) | Each ML step, and which parts are trained by ClipSarthi versus pretrained | Early Nov 2026, before the Bangla pathway |
| [Earlier processing architecture](docs/architecture/2026-06_earlier-processing-architecture.png) | Acquisition, processing and analysis stages, with the parallel analysis steps and downloads | June 2026, v1 app (Whisper only, English-only analysis) |
| [Original design diagrams](docs/architecture/2026-02_original-design-diagrams.pdf) | ER, use-case, sequence and class diagrams | Feb 2026 design; some parts (history view, backend API) were not built |

An updated architecture diagram that includes the Bangla pathway is planned.

---

## Research summary

A research track (milestone M2) studied Bangla speech recognition and what its errors do to Bangla text classification. The code and reports are on the **`research/m2`** branch (reports under `research/outputs/m2/`); the earlier estimator and feasibility studies are in `research/estimator/` and `research/feasibility/` on this branch. Datasets are never stored in git.

**Models compared.** Five speech models were scored on the same 5,756 read recordings (BanglaMUSE and SIB-Fleurs). Pooled word error rate (strict view):

| Model | Word error rate |
| --- | --- |
| `openai/whisper-base` | 218.3% (failure floor: no Bengali script) |
| `openai/whisper-large-v3-turbo` (greedy) | 100.7% |
| `openai/whisper-large-v3` (beam 5) | 74.0% |
| `arijitx/wav2vec2-xls-r-300m-bengali` (XLS-R) | 44.1% |
| `bangla-speech-processing/BanglaASR` (Whisper-small) | 37.3% |

**XLS-R was chosen for CPU speed.** BanglaASR has the lower error rate, but on a 6-core laptop (CPU, float32) it ran slower than real time and failed the 2-minute input check: real-time factor 2.18 on short recordings and 2.74 on a 2-minute file, against a limit of 1.0. XLS-R passed all five pre-set criteria (memory, speed, usable timestamps, licence, 2-minute input) with a real-time factor of 0.45 and 0.70. Real-time factor is processing time divided by audio length.

**Error-propagation finding.** Replacing the true text with the speech model's text lowers classification quality. With XLS-R text and the CNNs used in the app, macro-F1 dropped by 0.022 (95% interval 0.013 to 0.031) for sentiment on BanglaMUSE and by 0.070 (0.044 to 0.097) for topic on SIB-Fleurs. Sentiment survives the transcription errors much better than topic, and the topic task starts from a weaker baseline. Larger Whisper models lost more (whisper-large-v3: 0.070 and 0.171 with the same CNNs).

Where each figure comes from (all on branch `research/m2`, except the last row):

| Figures | File |
| --- | --- |
| Word error rates, 5,756 recordings | `research/outputs/m2/p2_full/full/FULL_RUN_REPORT.md` |
| Speed, memory, the five criteria, the choice of XLS-R | `research/outputs/m2/a6/A6_RESULTS.md` |
| CNN macro-F1, macro-F1 drops (tables T1 and T2) | `research/outputs/m2/p3/P3_REPORT.md` |
| "Not sure" thresholds, precision and coverage, Whisper `base` language detection | `research/outputs/m2/a7/A7_REPORT.md` |
| English classifier accuracy (0.725, 40 held-out rows) | `docs/handoffs/HANDOFF_01.md` (this branch) |

**What was not measured:** spontaneous speech, code-mixed speech, video audio with music or noise, other dialects and speakers.

---

## Reports

Plans, reviews and engineering records are kept as PDFs in [`docs/reports/`](docs/reports/README.md). A new report is added before each big implementation is designed and after each big implementation is finished.

| Date | Report | Status |
| --- | --- | --- |
| 2026-11-30 | [B1 + B3 plan: language routing and translated subtitles](docs/reports/2026-11-30_b1-b3-routing-plan.pdf) | Current |
| 2026-11-29 | [Stage C3/C4 topic model and C6 integration (v2)](docs/reports/2026-11-29_stage-c3-c4-c6-topic-model-record-v2.pdf) | Current |
| 2026-11-29 | [Stage C3/C4 topic model and C6 integration (v1)](docs/reports/2026-11-29_stage-c3-c4-c6-topic-model-record.pdf) | Superseded |
| 2026-11-27 | [Stage C plan: multilingual category and sentiment (v3)](docs/reports/2026-11-27_stage-c-plan-v3.pdf) | Current |
| 2026-11-27 | [Stage C plan (v2)](docs/reports/2026-11-27_stage-c-plan-v2.pdf) | Superseded |
| 2026-11-26 | [Stage C plan (v1 draft)](docs/reports/2026-11-26_stage-c-plan-v1.pdf) | Superseded |
| 2026-11-23 | [YouTube download fix](docs/reports/2026-11-23_youtube-download-fix.pdf) | Done |
| 2026-11-15 | [M2 team collection guide (Bangla)](docs/reports/2026-11-15_m2-team-collection-guide-bn.pdf) | Template |
| 2026-11-15 | [M2 recording collection pack (Bangla)](docs/reports/2026-11-15_m2-recording-collection-pack-bn.pdf) | Template |
| 2026-11-13 | [Product M1 sign-off: language foundation](docs/reports/2026-11-13_m1-language-foundation-signoff.pdf) | Done |
| 2026-11-04 | [Handoff #1 sign-off: correctness fixes F1-F8](docs/reports/2026-11-04_handoff-01-correctness-signoff.pdf) | Done |
| 2026-11-03 | [Handoff #1 plan (revision 2)](docs/reports/2026-11-03_handoff-01-plan-rev2.pdf) | Implemented |
| 2026-11-02 | [v2 architecture audit and platform proposal](docs/reports/2026-11-02_v2-architecture-audit-platform-proposal.pdf) | Historical |
| before 2026-09-30 | [Project summary: sessions 1-3](docs/reports/pre-2026-09-30_project-summary-sessions-1-3.pdf) | Historical |

The M2 research results (Markdown, on branch `research/m2`) are linked from the [reports index](docs/reports/README.md).

---

## Licences and credits

**Experimental Bangla CNN weights** (`models/experimental/`). Each folder has its own `README.md` with details.

| Folder | Used for | Trained on | Licence of the weights |
| --- | --- | --- | --- |
| `cnn_sib_fleurs_bn/` | Topic | SIB-Fleurs (`ben_Beng`) | **CC BY-SA 4.0** |
| `cnn_banglamuse/` | Sentiment | BanglaMUSE | **CC BY 4.0** |

Each model carries the licence of the dataset it was trained on. They contain no audio and no pretrained weights.

**Other credits.** BanglaMUSE (Nayeem et al., 2025, CC BY 4.0). SIB-Fleurs (Schmidt et al., 2025, CC BY-SA 4.0), built on FLEURS (Conneau et al., 2022, CC BY 4.0) and SIB-200. XLS-R `facebook/wav2vec2-xls-r-300m` fine-tuned on OpenSLR 53 by `arijitx` (Apache-2.0). The app shows these credits next to the Bangla results.

**Project.** This project is for educational and research purposes.

---

## Author

© Developed by Anuruddha Saha | [GitHub Profile](https://github.com/rwodh) | 2026
