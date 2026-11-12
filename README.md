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
| Experimental | Bangla (`bn`) | Transcript and subtitles; accuracy has not been validated; no category, sentiment, keywords or summary |
| Unsupported | Every other language | Transcript and subtitles as produced by the speech model, which may be unreliable; no category, sentiment, keywords or summary |

The language is the one Whisper detects. Mixed-language (code-mixed) audio is not validated.

---

## Known limitations

* Downstream NLP (summary, sentiment, keywords) is English-only
* Bangla transcription with Whisper `base` is unreliable and often written in Latin script (see `research/`)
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
