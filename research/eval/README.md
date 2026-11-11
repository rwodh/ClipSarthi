# English ASR evaluation harness (research)

Benchmarks Whisper on clean English so later phases can learn from labelled
errors. Research code only: nothing here is imported by the app.

## Systems

| Key | System | Model source |
| --- | --- | --- |
| A | `openai-whisper` base (CPU, fp32) | `~/.cache/whisper/base.pt` (OpenAI checkpoint) |
| B | `faster-whisper` base, int8 | Hugging Face `Systran/faster-whisper-base` |
| C | `faster-whisper` small, int8 | Hugging Face `Systran/faster-whisper-small` |

## Data

LibriSpeech `test-clean` and `test-other`, from the Hugging Face dataset
`openslr/librispeech_asr`, revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`
(files `clean/test/0000.parquet`, `other/test/0000.parquet`). 100 utterances per
subset, chosen by ascending `sha256(utterance_id)`. The sample, with speaker IDs,
is in `research/outputs/asr_bench/manifest.jsonl`. Audio is never committed; it
stays in the Hugging Face cache.

Licence: LibriSpeech is released under CC BY 4.0 (Panayotov et al., 2015).

## Methodology

| Item | Value |
| --- | --- |
| Decoding | greedy (`beam_size=1`), `temperature=0.0`, `condition_on_previous_text=False`, `language="en"`, `task="transcribe"` |
| CPU threads | 4 for every system |
| Precision | openai-whisper `fp16=False`; faster-whisper `compute_type="int8"` |
| Audio input | pre-decoded float32 mono 16 kHz arrays (decode time not in RTF) |
| RTF | transcribe seconds / audio seconds; model load time reported separately |
| Peak RAM | peak working set of the worker process (`psutil`, `peak_wset`) over both subsets; `ram_before_load_mb` in `results.json` is the working set before model load (baseline; audio is read lazily from an npz file, so it is not included) |
| Isolation | each system runs in its own subprocess, one at a time |
| Normalisation | Whisper `EnglishTextNormalizer` on reference and hypothesis |
| WER/CER | `jiwer`, pooled (total errors / total reference words or characters) |
| Also stored | per-segment `avg_logprob`, `no_speech_prob`, `compression_ratio`; per-utterance WER |

The ClipSarthi app itself uses openai-whisper defaults; this benchmark measures
the models under controlled settings.

## Running

Benchmark runs must be offline (the workers refuse to start otherwise). Models
and data must already be in the local caches.

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"; $env:UV_OFFLINE="1"; $env:UV_NO_SYNC="1"; $env:UV_FROZEN="1"
uv run python -m research.eval.asr_bench --n 200 --out research/outputs/asr_bench/run1
uv run python -m research.eval.asr_bench --n 200 --out research/outputs/asr_bench/run2
uv run python -m research.eval.asr_bench compare research/outputs/asr_bench/run1 research/outputs/asr_bench/run2
uv run pytest research/eval/tests -q
```

`--n` is the total number of utterances, split evenly across the two subsets.
`compare` requires identical hypotheses and identical WER/CER; timing
differences are printed for information only.

## Layout

- `metrics.py` normalisation, pooled WER/CER, RTF
- `data.py` deterministic selection and pinned-revision loader (pyarrow + soundfile)
- `asr_backends.py` the three adapters
- `asr_bench.py` CLI, worker and compare
- `tests/` unit tests (no models, no network)
