# ClipSarthi

ClipSarthi is a Streamlit app that turns the speech in a video into text. You give it a video file or a YouTube link. It makes a transcript and subtitles. For English it also gives a category, the sentiment, keywords and a short summary. Bangla has its own pathway, which is **Experimental**.

Everything runs on your own computer, on the CPU. No API keys are needed.

---

## What ClipSarthi does now

### Three ways to give it a video

| Tab | Input |
| --- | --- |
| Process URL | One YouTube link (best effort, see [YouTube downloads](#youtube-downloads)) |
| Upload File | A video file: mp4, mov, avi or mkv |
| Batch Process | Several YouTube links, one per line |

### What you get for every video

* A **transcript** (.txt). Turn on **Show timestamps** above it (off by default) to see it as `[mm:ss] text` lines, taken from the subtitles.
* **Subtitles** (.srt)
* Downloads of the video, the audio, the transcript, the subtitles and (English only) the summary
* For a YouTube link: a choice of video quality and audio quality to download

### What you get per language

The app detects the spoken language with Whisper `base`. You can also choose it yourself (see below).

| Language | Status | What you get |
| --- | --- | --- |
| English | Supported | Transcript, subtitles, category, sentiment, keywords and summary |
| Bangla | **Experimental** | Transcript and subtitles from a Bangla speech model, plus an experimental sentiment and topic guess. No category, keywords or summary. |
| Any other language | Unsupported | Transcript and subtitles only. They may be unreliable. |

**English** uses these models:

* Transcript: OpenAI Whisper `base`
* Category: a small TF-IDF classifier (see [Known issues](#known-issues))
* Sentiment: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, pinned to revision `714eb0f`
* Keywords: spaCy `en_core_web_sm`
* Summary: `sshleifer/distilbart-cnn-12-6`

**Spoken language choice.** Above the tabs you can pick **Auto-detect** (the default), **Bangla** or **English**. A manual choice skips detection. Use it when the app gets the language wrong. A wrong manual choice gives poor output.

### The Bangla pathway (Experimental)

When the language is Bangla, Whisper does not write the transcript. Instead:

1. FFmpeg cuts the audio at pauses into pieces of 1 to 15 seconds.
2. Each piece is transcribed by `arijitx/wav2vec2-xls-r-300m-bengali` (XLS-R, Apache-2.0), pinned to revision `45ed7c704f276acb9ed6ef234b66e67a1a2cb864`.
3. Subtitles are built from the word timings, at most 8 words per line.
4. Two small models guess the **sentiment** (positive or negative) and the **topic** (7 topics). Both are marked **Experimental**. When the model is not confident enough, the app says **"Not sure"** and does not show a label. The topic is shown only in a collapsed section.

The first Bangla job downloads about 1.3 GB of model files, so it needs internet once. Later jobs work offline.

How good is it? These numbers were measured on **read speech only** (on the `research/m2` branch):

* Word error rate of the Bangla speech model: **44.1%** (95% interval 43.0 to 45.1) over 5,756 recordings. That is 27.6% on short studio sentences and 54.3% on longer FLEURS sentences.
* Sentiment model: macro-F1 0.90 on clean text. Topic model: macro-F1 0.49 on clean text (always guessing the most common topic is right 26% of the time).
* With "Not sure": sentiment precision 0.904 at 93.8% coverage; topic precision 0.759 at 31.9% coverage (so topic says "Not sure" for about 2 recordings in 3).

**None of this was tested on real video audio, music, noise, spontaneous speech or mixed Bangla-English speech.**

Speed and memory on a 6-core laptop with 7.2 GB of RAM (Windows): after a 10 to 15 second model load, a 2-minute file took about 26 seconds. The app uses about 2.5 GB of RAM with all models loaded. Keep the Windows page file on.

Data and model credits: BanglaMUSE (Nayeem et al., 2025, CC BY 4.0); SIB-Fleurs (Schmidt et al., 2025, CC BY-SA 4.0), built on FLEURS (Conneau et al., 2022, CC BY 4.0) and SIB-200; XLS-R `facebook/wav2vec2-xls-r-300m` fine-tuned on OpenSLR 53 by `arijitx`. The app shows these credits next to the Bangla results.

---

## Setup on Windows

All commands below are for the Windows Command Prompt (cmd), run from the project folder.

### 1. Install the tools

| Tool | Why | Check it with |
| --- | --- | --- |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | Installs Python and all packages | `uv --version` |
| Python 3.12 | Runs the app. uv installs it for you (the project pins 3.12 in `.python-version`). | `uv run python --version` |
| [FFmpeg](https://www.gyan.dev/ffmpeg/builds/) | Reads and cuts audio. You need the `ffmpeg` program on your PATH, not just the Python package. | `ffmpeg -version` |
| A JavaScript runtime: [Deno](https://deno.com/) 2.3 or newer (preferred) **or** [Node.js](https://nodejs.org/) 22 or newer | Needed for YouTube links only (see [YouTube downloads](#youtube-downloads)) | `deno --version` or `node --version` |

ClipSarthi finds Deno or Node on your PATH by itself. If both are installed, Deno is used. After installing a tool, open a new cmd window so the PATH is updated.

### 2. Install the packages

```bat
uv sync
```

This creates the `.venv` folder and installs every package from `uv.lock`. It includes the test tools and the research packages (see [Project structure](#project-structure)).

> **App only?** To skip the test and research packages, use `uv sync --no-default-groups`, and start the app with `uv run --no-default-groups streamlit run app.py`. Without the flag on `uv run`, the other packages are installed again.

---

## Running the app

```bat
uv run streamlit run app.py
```

Then open <http://localhost:8501> in your browser.

To run the tests:

```bat
uv run pytest -q
```

Files the app makes are saved in `outputs\` (videos, audios, transcripts, subtitles, summaries). Old files there are deleted automatically after 2 to 24 hours.

---

## Project structure

The production app and the research work are kept separate.

**Production code** (what the app runs):

```text
app.py                  Streamlit app: tabs, quality choice, downloads
config.py               Paths, model names, Bangla settings
core/                   Pipeline, language table, file handling
transcription/          Whisper, Bangla speech model, audio segmenter
subtitle/               SRT subtitles
summarization/          English summary
nlp/                    Sentiment, keywords, Bangla classifiers, vendored text normaliser
ml/                     English category classifier
ui/                     Result views and download buttons
utils/                  YouTube download, audio extraction, logging
models/                 Category classifier; experimental Bangla models in models/experimental/
data/                   Dataset for the category classifier
scripts/                Helper scripts (classifier evaluation, Bangla memory check)
tests/                  Tests
notebooks/              Category classifier notebook
```

**Research** (not used by the app):

```text
research/               Research scripts and their results
```

The app does not need anything in `research/` to run. The Bangla text normaliser came out of the research work; the app uses its own frozen copy in `nlp/vendor/normaliser_v1_0_2/`.

The research packages are in their own `research` group in `pyproject.toml`. They are installed by a plain `uv sync` on any machine, but never with `--no-default-groups` and never through `requirements.txt`.

---

## YouTube downloads

**Upload first.** Uploading a video file is the reliable way to use ClipSarthi. YouTube links are **best effort**: YouTube changes often and can block or slow down downloads at any time.

ClipSarthi does **not** use cookies, does not log in to YouTube, and does not try to get around blocks. If a YouTube link does not work, get the video in a way you are allowed to, and upload the file.

How it works:

* Downloads use [yt-dlp](https://github.com/yt-dlp/yt-dlp). YouTube now asks the downloader to solve a small JavaScript challenge. yt-dlp does this with the JavaScript runtime you installed and the `yt-dlp-ejs` package.
* For processing, the app downloads a small, low-quality video (usually 360p) because only the audio matters.
* In the quality choice, a video without its own sound is joined with the best audio track, so every video download has sound.
* If the quality you chose is no longer offered, the app downloads another one and says so, for example "360p (1080p unavailable)". If nothing can be downloaded, it shows an error.

---

## Known issues

* **"n challenge solving failed".** This warning shows up now and then (about 1 run in 6 in our tests). It is a bug in `yt-dlp-ejs`, not in your setup. The download fallback works around it. Once a `yt-dlp-ejs` release newer than 0.8.0 is out, update with:

  ```bat
  uv lock --upgrade-package yt-dlp --upgrade-package yt-dlp-ejs
  uv sync
  ```

* **720p and 1080p from the quality selector can take about 10 minutes.** In our tests, direct https streams were blocked (HTTP 403) or throttled (~63 KB/s), so the app uses HLS (many small pieces), which is slower but completes. In one test, 720p of an 8.5-minute video took about 10.5 minutes (148 MiB). This may be linked to the occasional n-challenge failures; worth retrying with https preferred after a `yt-dlp-ejs` release newer than 0.8.0.
* **Bangla is Experimental.** It was tested on read speech only. Spontaneous, noisy or mixed Bangla-English speech is not validated.
* **Language detection can be wrong for Bangla.** On read speech, Whisper `base` detected Bangla in only 81.3% (BanglaMUSE) and 88.7% (SIB-Fleurs) of recordings. If the result is in the wrong language, choose **Bangla** by hand and run it again.
* **The English category classifier is small.** It was trained on 160 English headlines. On the 40 held-out headlines its accuracy was 0.725 (95% interval 0.57 to 0.84).
* **Memory.** A Bangla job after an English job in the same session can use up to about 6.3 GB of committed memory for a short time. On an 8 GB laptop it can be slow while Windows moves data to the page file.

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

**Warning "No supported JavaScript runtime could be found"**: install Deno or Node (see [Setup](#1-install-the-tools)) and start the app again.

**FFmpeg errors**: run `ffmpeg -version`. If cmd does not know the command, FFmpeg is not on your PATH.

---

## Research track

Alongside the app there is a research track on Bangla speech recognition and Bangla text classification. It produced the Bangla speech model choice, the frozen text normaliser, the two experimental classifiers and all the numbers in this README. The research code and reports are on the `research/m2` branch (reports in `research/outputs/m2/`, for example `research/outputs/m2/a7/A7_REPORT.md`) and on `research/h02-asr-bench`. This branch keeps the earlier estimator and feasibility studies in `research/estimator/`, `research/feasibility/` and `research/outputs/`. Datasets in `research/data/` are never stored in git.

---

## Author

© Developed by Anuruddha Saha | [GitHub Profile](https://github.com/rwodh) | 2026

## License

This project is for educational and research purposes.
