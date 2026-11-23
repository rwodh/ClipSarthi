# ClipSarthi – AI-Powered Video Processing Assistant

## Overview

ClipSarthi is an AI-powered multimedia assistant built using Python and Streamlit. The application allows users to download YouTube videos/audio, generate transcripts using Whisper AI, create subtitles, summarize content, and export downloadable outputs in multiple formats.

The project focuses on providing a clean, efficient, and scalable workflow for video content processing using modern AI tools and automation pipelines.

---

## Features

### Video & Audio Download

* Download YouTube videos in multiple resolutions
* Download audio-only formats
* Save files to custom destinations
* yt-dlp powered extraction pipeline

### AI Transcription

* Speech-to-text transcription using Whisper AI
* Multilingual transcription via Whisper (quality varies by language; see Known limitations)
* Fast local processing pipeline

### Subtitle Generation

* Automatic subtitle generation
* Export subtitles in `.srt` format
* Timestamp synchronization

### AI Summarization

* Generate concise summaries from transcripts
* Extract important points from long videos
* Improve content accessibility

### Export & Download System

Users can download:

* Video files
* Audio files
* Generated transcripts
* Summaries
* Subtitle files

### Streamlit-Based Interface

* Interactive UI
* Tab-based workflow
* Real-time progress indicators
* User-friendly controls

---

## Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### AI & Machine Learning

* OpenAI Whisper
* NLP-based summarization pipeline
* ML category prediction system

### Media Processing

* yt-dlp
* FFmpeg

### Supporting Libraries

* Pandas
* Torch
* Transformers
* MoviePy (if used)

---

## Current Workflow

1. User pastes a YouTube URL
2. ClipSarthi downloads video/audio
3. Audio is processed using Whisper AI
4. Transcript is generated
5. Summary and subtitles are created
6. User downloads desired outputs

---

## Project Structure

```bash
ClipSarthi/
│
├── core/
│   ├── file_manager.py
│   ├── language.py
│   └── pipeline.py
├── data/
│   └── media_dataset.csv
├── ml/
│   └── predictor.py
├── models/
│   ├── content_classifier.pkl
│   └── tfidf_vectorizer.pkl
├── nlp/
│   ├── keyword_extractor.py
│   └── sentiment_analyzer.py
├── notebooks/
│   └── ml_classifier.ipynb
├── outputs/
│   ├── audios/
│   ├── subtitles/
│   ├── summaries/
│   ├── transcripts/
│   └── videos/
├── scripts/
│   └── evaluate_classifier.py
├── subtitle/
│   └── subtitle_generator.py
├── summarization/
│   └── summarizer.py
├── tests/
│   ├── fixtures/
│   │   └── classifier_predictions.json
│   ├── test_classifier_regression.py
│   ├── test_downloader_formats.py
│   ├── test_language.py
│   ├── test_language_gate.py
│   ├── test_pipeline_resilience.py
│   ├── test_sentiment_config.py
│   ├── test_summary_domain.py
│   └── test_text_chunking.py
├── transcription/
│   └── transcriber.py
├── ui/
│   └── results.py
├── utils/
│   ├── audio_extractor.py
│   ├── downloader.py
│   └── logger.py
│ 
├── app.py
├── config.py
├── pyproject.toml
├── README.md
├── requirements.txt
└── uv.lock
```

---

## Installation / Environment Setup

This project uses [uv](https://docs.astral.sh/uv/) for Python version, dependency, and virtual environment management. Dependencies are pinned in `uv.lock` for full reproducibility — no separate `pip install` step is needed.

### Install uv

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

(macOS/Linux: see [uv's install docs](https://docs.astral.sh/uv/getting-started/installation/).)

### Set up the project environment

From the project root:

```bash
uv python pin 3.12
uv sync
```

This creates `.venv` with Python 3.12 and installs every dependency from `uv.lock`, including the spaCy English model (`en_core_web_sm`) used by `nlp/keyword_extractor.py`.

---

## FFmpeg

ClipSarthi requires the FFmpeg *binary* on your system PATH — this is separate from the `ffmpeg-python` package, which is only a thin wrapper around it.

### Verify Installation

```bash
ffmpeg -version
```

If that's not recognized, install FFmpeg for your OS (e.g. [gyan.dev builds](https://www.gyan.dev/ffmpeg/builds/) on Windows, or your system package manager on macOS/Linux) and ensure it's on PATH.

---

### Running the Application

```bash
uv run streamlit run app.py
```

---

### Running tests

```bash
uv run pytest -q
```

---

## Language support

| State | Languages | What you get |
| --- | --- | --- |
| Supported | English (`en`) | Transcript, subtitles, category, sentiment, keywords and summary |
| Experimental | Bangla (`bn`) | Transcript and subtitles from a dedicated Bangla speech model (word error rate about 44% on read speech, see below); experimental sentiment and topic with their confidence; no category, keywords or summary |
| Unsupported | Every other language | Transcript and subtitles as produced by the speech model, which may be unreliable; no category, sentiment, keywords or summary |

By default the language is the one Whisper detects. Mixed-language (code-mixed) audio is not validated.

**Language choice.** Above the tabs, *Spoken language* offers **Auto-detect** (the default, exactly the behaviour described above), **Bangla** and **English**. A manual choice skips detection: *Bangla* goes straight to the Bangla pathway (Whisper `base` is not even loaded), *English* makes Whisper transcribe the audio as English. Use it when the detector gets the language wrong; in the Bangla smoke test it called one of 11 Bangla recordings Greek. The choice applies to a URL, an upload and a whole batch. A wrong manual choice gives poor output (English chosen for Bangla audio produces nonsense and then runs the English analysis on it).

### Bangla pathway (experimental)

When Whisper `base` detects Bangla, the audio does not go through Whisper's own transcription. Instead:

1. FFmpeg `silencedetect` (noise threshold -35 dB, minimum silence 0.5 s) cuts the audio at pauses; segments are merged or split to stay between 1 and 15 s. A segment shorter than 400 samples (25 ms, the shortest input the speech model accepts) is dropped: it cannot hold speech, and on very quiet audio one such sliver used to crash the model.
2. Each segment is transcribed on CPU by `arijitx/wav2vec2-xls-r-300m-bengali` (Apache-2.0), pinned to revision `45ed7c704f276acb9ed6ef234b66e67a1a2cb864`, with no language model. The first Bangla job downloads about 1.3 GB, so it needs a network connection once; later jobs run offline.
3. Subtitle cues come from the CTC word offsets, at most 8 words per cue.
4. Sentiment (a character-level CNN trained on BanglaMUSE, 2 classes, CC BY 4.0) and topic (a character-level CNN trained on SIB-Fleurs, 7 classes, CC BY-SA 4.0) carry an **Experimental** badge. Sentiment is shown as one plain sentence ("Sentiment (experimental guess): Positive."), or "Sentiment: Not sure." when the calibrated confidence is below the model's threshold; the label is then not revealed. Topic is shown only inside a collapsed *Experimental: topic* section, with its own threshold and the same "Not sure". The confidence, the threshold, the held-out check and the credits are in collapsed technical details (captions in the batch view, where expanders cannot nest). Each speech segment is normalised, split at word boundaries into pieces no longer than the model's input length, and every piece is classified; the result is the character-length-weighted average of the pieces. The weights are in `models/experimental/` (six `.pt` files, each under 1 MB).
5. Summary, keywords and the English category are not available for Bangla.

**What was measured** (research branch `research/m2`; the speech model, read speech only): strict word error rate 44.1% [43.0, 45.1] over 5,756 recordings (27.6% on short studio-read sentences, 54.3% on longer read FLEURS sentences). The sentiment CNN reached macro-F1 0.90 and the topic CNN 0.49 on clean text (always guessing the most common topic is right 26% of the time). **Neither was tested on speech recognition output, video audio with music or noise, spontaneous speech or code-mixed speech.**

**Confidence and "Not sure"** (A7a, `research/outputs/m2/a7/A7_REPORT.md`; each model's `calibration.json` holds the temperature, threshold and numbers): the confidence is temperature-scaled and a label is shown only at or above a threshold chosen on cross-validation folds 0 to 2, then checked on folds 3 and 4 with XLS-R hypotheses of read speech. Sentiment (target precision 0.90): precision 0.904 [0.876, 0.930] at 93.8% coverage. Topic (target 0.70): precision 0.759 [0.690, 0.825] at 31.9% coverage, so topic says "Not sure" for about two recordings in three. **For both, the target is not confirmed** (the lower bound of the interval is below the target). The thresholds are validated only for the research cross-validation models; whether they hold for the models in this app (trained on all sentences, no held-out data) has not been validated. Real-video reliability has not been measured.

Both CNNs read text normalised with the frozen normaliser v1.0.2. Its two files are vendored byte-identical under `nlp/vendor/normaliser_v1_0_2/` (SHA-256 checked at load and in the tests) and loaded by path through `nlp/bangla_normaliser.py`: `m2_common.py` already falls back to `import m2_numparse`, so it works there unchanged and no path was altered. The only new direct dependency is `regex`, which the normaliser imports.

**Speed.** Measured on a 6-core laptop CPU (7.2 GB RAM, Windows): after the one-off model load (10 to 15 s) the Bangla pathway ran at 0.22 to 0.26 times real time (a two-minute file in 26 s).

**Memory.** Resident memory (the working set) is **about 2.5 GB** with Whisper `base`, XLS-R and both Bangla CNNs loaded (2.4 GB in a Bangla-only session, 2.5 GB when an English job had run in the same process first). **Committed memory reaches about 6.3 GB in the worst case**, a Bangla job after an English job in the same session (3.9 GB for Bangla alone), mostly during the one-off load of the 1.3 GB XLS-R checkpoint; it is **backed by the page file** rather than all being resident, because Windows trims idle pages out of the working set. On an 8 GB laptop keep the system-managed page file enabled: with little free RAM, a Bangla job after an English one can be slow while pages move to the page file. Reproduce with `uv run python scripts/check_bangla_memory.py clip.wav [--after-english english.wav]`, which runs everything in one process and prints both figures.

Data and model credits: BanglaMUSE (Nayeem et al., 2025, Mendeley Data, CC BY 4.0); SIB-Fleurs (Schmidt et al., Fleurs-SLU, 2025, CC BY-SA 4.0), built on FLEURS (Conneau et al., 2022, CC BY 4.0) and SIB-200; XLS-R: `facebook/wav2vec2-xls-r-300m` fine-tuned on OpenSLR 53 by `arijitx`. These credits are also shown in the app next to the Bangla results.

---

## Known limitations

* Downstream NLP for English (category, sentiment, keywords, summary) is English-only; Bangla gets only the experimental sentiment and topic
* Whisper `base` is used only to detect the language, and its Bangla detection has not been measured on audio from video (on read speech it detected Bangla in only 81.3% of BanglaMUSE and 88.7% of SIB-Fleurs recordings; the rest were taken for Hindi, Romanian, Korean, English and others; the result view says "Wrong language? Choose it manually above and run again."); Bangla speech that is detected as another language takes the ordinary Whisper path and is unreliable, so choose *Bangla* manually when that happens (see `research/`)
* The Bangla pathway was tested on read speech only; spontaneous, noisy or code-mixed speech is not validated
* The category classifier's vectoriser was fitted on 200 English headlines and the classifier was trained on 160 of them; held-out accuracy 0.725 on the remaining 40 (95% CI 0.57–0.84)

---

## Planned Improvements

### Architecture Improvements

* Modular project structure
* Service-based architecture
* Cleaner separation of concerns

### Performance Optimizations

* Faster Whisper loading
* Reduced memory usage
* Background processing
* Caching system

### UI/UX Enhancements

* Better Streamlit responsiveness
* Improved session state handling
* Modern dashboard design
* Processing queue indicators

### Advanced Features

* Batch video processing
* Multi-language subtitle support
* AI keyword extraction
* Video chapter generation
* Sentiment analysis
* Smart category prediction
* Cloud deployment support

### Reliability Improvements

* Better error handling
* Retry mechanisms
* Download validation
* Logging system

---

## Use Cases

* Educational video summarization
* Podcast transcription
* Subtitle generation
* Lecture note creation
* Research content extraction
* Content repurposing
* YouTube productivity workflows

---

## Challenges Faced

* Managing Streamlit session state
* Preventing duplicate processing
* Optimizing Whisper performance
* Handling large media files
* Maintaining responsive UI during heavy tasks

---

## Learning Outcomes

This project helped explore:

* AI/ML integration
* Multimedia processing
* Streamlit application development
* Asynchronous workflows
* NLP pipelines
* Software architecture design
* Real-world debugging and optimization

---

## Future Vision

ClipSarthi aims to evolve into a complete AI-powered multimedia productivity platform capable of:

* Intelligent video analysis
* Automated content extraction
* Multilingual processing
* Scalable cloud deployment
* Creator productivity automation

---

## Author

© Developed by Anuruddha Saha | [GitHub Profile](https://github.com/rwodh) | 2026

---

## License

This project is for educational and research purposes.
