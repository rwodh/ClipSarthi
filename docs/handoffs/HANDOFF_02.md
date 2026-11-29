# Handoff #2 — Phase 2: English ASR evaluation harness (research track)

Status: APPROVED by the owner on 6 Nov 2026. G1 (downloads and dependency changes) is the only in-run gate. Phase 3, Bangla work, GitHub remote, push and merge are NOT part of this run.
Base: branch `fix/h01-correctness` at `c13a867` (Handoff #1 signed off). Date drafted: 6 Nov 2026.

## For Claude Code — read this first

- This handoff adds a benchmark under `research/eval/` only. **No production file may change** (`app.py`, `config.py`, `core/`, `ui/`, `nlp/`, `summarization/`, `transcription/`, `subtitle/`, `utils/`, `ml/`, `models/`, `data/`, `notebooks/`).
- `pyproject.toml` and `uv.lock` may change **only** in step S1, **only** after the owner approves gate G1, and **only** by adding packages to the `research` group.
- Report to `%TEMP%\clipsarthi_h02\H02_report.md` using the template in section 7. Keep command output short; never print whole JSONL files.
- Do not start Phase 3 (quality estimator), Bangla work, GitHub, pushes or merges. Do not fork, rewind or use "fix errors" buttons.
- Stop and report on any **G5 condition**: a result outside an expected value, a command needing something not listed, a production file in `git status`, an existing package version changing in `uv.lock`, `research/eval/` already existing, or `en_core_web_sm` failing to load.
- Commits: one per step below, subject lines as given, each ending with the Co-Authored-By trailer from Claude Code's commit rules.

### Environment prefix (default for every command)

Set in the same command, never assume it is inherited:

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"; $env:UV_OFFLINE="1"; $env:UV_NO_SYNC="1"; $env:UV_FROZEN="1"
```

### Download-window prefix (only for the commands listed in the G1-approved plan)

```powershell
$env:HF_HUB_OFFLINE="0"; $env:TRANSFORMERS_OFFLINE="0"; $env:HF_DATASETS_OFFLINE="0"; $env:UV_OFFLINE="0"; $env:UV_FROZEN="0"; $env:UV_NO_SYNC="1"
```

After the downloads, every later command, including both benchmark runs, uses the default offline prefix. A benchmark run that needs the network is a G5 stop.

## 1. Goal and exit criterion

Measure how well Whisper transcribes clean English, so Phase 3 can learn from labelled errors.

- Data: 100 LibriSpeech `test-clean` + 100 `test-other` utterances, chosen deterministically (section 3).
- Systems: (A) `openai-whisper` base, (B) `faster-whisper` base int8, (C) `faster-whisper` small int8.
- Metrics per system and subset: normalised WER, CER, real-time factor (RTF), model load time, peak RAM.
- **Exit criterion:** one results table, produced twice, with identical hypotheses and identical WER/CER.

## 2. Fixed methodology (do not change without asking)

| Item | Value | Why |
| --- | --- | --- |
| Decoding | greedy (`beam_size=1`), `temperature=0.0`, `condition_on_previous_text=False`, `language="en"`, `task="transcribe"` | One setting for all systems, and no random fallback. Note: the app itself uses openai-whisper defaults, so this measures the models under controlled settings. |
| CPU threads | 4 for every system (`torch.set_num_threads(4)`, `cpu_threads=4`) | Fair speed comparison |
| Precision | openai-whisper `fp16=False` (CPU); faster-whisper `compute_type="int8"` | CPU only |
| Audio input | pre-decoded float32 mono 16 kHz arrays (LibriSpeech is already 16 kHz) | Decode cost is not counted in RTF |
| RTF | `transcribe seconds / audio seconds`, model load time reported separately | |
| Peak RAM | peak working set of the process, via `psutil` (`memory_info().peak_wset` on Windows) | |
| Isolation | each system runs in its own subprocess, one at a time | Clean peak RAM on 8 GB, and no cross-contamination |
| Text normalisation | Whisper's `EnglishTextNormalizer` (from the installed `openai-whisper`) applied to reference and hypothesis | Standard for LibriSpeech WER |
| WER/CER | `jiwer` (already in `pyproject.toml`) on the normalised text, pooled over the subset (total errors / total reference words or characters) | Pooled, not per-utterance mean |
| Also stored (not analysed) | per-segment `avg_logprob`, `no_speech_prob`, `compression_ratio`, per-utterance WER | Phase 3 needs these, and re-running ASR later is costly |

Plausibility bands, from the Whisper paper as I remember it (wide on purpose). A system outside its band is a G5 stop, because it most likely means a normaliser or decoding bug:

| System | test-clean WER | test-other WER |
| --- | --- | --- |
| base (A, B) | 3–8 % | 8–18 % |
| small (C) | 2–6 % | 5–13 % |

## 3. Deterministic sample

- For each subset, sort utterances by `sha256(utterance_id)` hex digest ascending and take the first 100.
- Record `utterance_id`, `speaker_id`, `subset`, `duration_s`, `reference` in `research/outputs/asr_bench/manifest.jsonl`. Phase 3 needs the speaker IDs for speaker-disjoint splits.
- Audio files are never committed. Keep them in the Hugging Face cache only.

## 4. Steps

### S0 — Preflight (read-only, no network except the WebFetch/WebSearch tools)

1. `git branch --show-current` is `fix/h01-correctness`, `git rev-parse --short HEAD` is `c13a867`, `git status --short` is empty. Otherwise stop.
2. Create branch `research/h02-asr-bench` from it.
3. Baseline: `uv run pytest -q` (default prefix) → `45 passed`. Record it.
4. Record: the layout of `research/` (names only, two levels), the `research` group in `pyproject.toml`, and whether `research/eval/` exists (if it does: stop).
5. Check these import offline: `jiwer`, `whisper.normalizers.EnglishTextNormalizer`, `psutil`, `faster_whisper`, `soundfile`. List which are missing. Check `spacy.load("en_core_web_sm")` works.
6. Check the Hugging Face cache for `Systran/faster-whisper-base` and `Systran/faster-whisper-small`. List which are missing.
7. **Use WebFetch/WebSearch, not the shell,** to find the current loadable source for LibriSpeech test-clean and test-other: repo id or URL, file names, total download size, licence. Prefer a parquet-based Hugging Face repo that works with the installed `datasets` version. Report the installed `datasets` version.
8. Check free disk space and RAM.

**Gate G1 (owner approval).** Stop and present exactly:
- missing packages, with the `uv add --group research --dry-run` result,
- dataset files to download and their total size,
- model repos to download and their sizes,
- the exact commands that will run in the download window.

Wait for "G1 approved". Do not download anything before that.

### S1 — Dependencies (after G1; commit `chore(research): add benchmark dependencies to research group`)

Only for packages S0 found missing.

```powershell
# download window
uv add --group research <missing packages>      # UV_NO_SYNC=1 keeps it from syncing
uv sync --inexact --group research --dry-run    # must show additions only
uv sync --inexact --group research              # --inexact so en_core_web_sm is not removed
```

Checks:
- `git diff --stat` lists only `pyproject.toml` and `uv.lock`.
- `git diff pyproject.toml` shows additions in the `research` group only.
- `git diff -U0 uv.lock`: no existing package changes version. Otherwise G5.
- `spacy.load("en_core_web_sm")` still works.
- `uv run pytest -q` (default prefix) still reports `45 passed`.

### S2 — Metrics (commit `feat(research): add normalised WER/CER metrics`)

Files: `research/eval/__init__.py`, `research/eval/metrics.py`, `research/eval/tests/test_metrics.py`.

- `normalise(text)`, `pooled_wer_cer(refs, hyps)` returning words/chars errors and totals, and `rtf(proc_s, audio_s)`.
- Unit tests use hand-made strings only, with no model and no network:
  - normaliser: "Mr. Smith" and numbers behave as the Whisper normaliser does,
  - one substitution in a 4-word reference gives WER 0.25,
  - pooled equals total errors over total words (not a mean of means),
  - empty hypothesis gives WER 1.0,
  - RTF arithmetic.

Validation: `uv run pytest research/eval/tests -q` → all pass. Then root `uv run pytest -q`; record the count (45 plus the new tests if pytest collects them).

### S3 — Data (commit `feat(research): add deterministic LibriSpeech sample`)

Files: `research/eval/data.py`, `research/eval/tests/test_data.py`.

- `select_ids(ids, n)` implements the hash ordering in section 3 and is tested with synthetic IDs: same input in any order gives the same output, and different `n` gives a prefix-consistent result.
- `load_subset(subset, n)` loads the approved source (download window, first time only) and returns arrays + metadata. Cache hits must work offline afterwards.
- Fetch both subsets once inside the download window, then write `manifest.jsonl`.

Validation: tests pass; `manifest.jsonl` has 200 lines (100 per subset), unique IDs, and a `speaker_id` on every line; a second `load_subset` call with the offline prefix works.

### S4 — Backends and smoke test (commit `feat(research): add ASR backends and benchmark CLI`)

Files: `research/eval/asr_backends.py`, `research/eval/asr_bench.py`.

- One small adapter per system with the same signature: `load()`, `transcribe(audio) -> {text, segments, ...}`, `close()`. Settings exactly as in section 2.
- `asr_bench.py` CLI:
  - `python -m research.eval.asr_bench --n 200 --out <dir>` runs each system in its own subprocess, writes `<dir>/hypotheses_<system>.jsonl` and `<dir>/results.json`, and prints a Markdown table.
  - `python -m research.eval.asr_bench compare <dirA> <dirB>` checks that hypotheses and WER/CER are identical and prints timing differences for information only.
- Smoke: `--n 4` into a temp directory (default offline prefix), all three systems run, with no network attempt.

### S5 — Full runs (commit `data(research): ASR benchmark results run1 and run2`)

```powershell
uv run python -m research.eval.asr_bench --n 200 --out research/outputs/asr_bench/run1
uv run python -m research.eval.asr_bench --n 200 --out research/outputs/asr_bench/run2
uv run python -m research.eval.asr_bench compare research/outputs/asr_bench/run1 research/outputs/asr_bench/run2
```

- Run them one after the other, with the laptop on mains power and nothing else heavy running.
- `compare` must report identical hypotheses and WER/CER. Timing may differ and is only informational. If the hypotheses differ, G5.
- Add `research/eval/README.md`: how to run, the methodology table, the LibriSpeech licence (CC BY 4.0), and the model sources. Include it in this commit.
- Commit `manifest.jsonl`, the hypotheses and `results.json` for both runs. No audio.

## 5. Final validation

```powershell
git log --oneline -6
git diff --stat c13a867 HEAD
git diff --stat c13a867 HEAD -- app.py config.py core ui nlp summarization transcription subtitle utils ml models data notebooks
git status --short
uv run pytest -q
uv run pytest research/eval/tests -q
```

Expected: 5 new commits on `research/h02-asr-bench`; the production-path diff is empty; the status is empty; both test commands pass; the Hugging Face cache gains only the approved snapshots.

### Acceptance

- [ ] G1 approved before any download; downloads limited to the approved list
- [ ] Only `pyproject.toml` / `uv.lock` research-group additions; no existing package version changed
- [ ] `en_core_web_sm` still loads; the 45 existing tests still pass
- [ ] Production-path diff empty
- [ ] All three systems inside their plausibility bands (or the deviation explained and approved)
- [ ] Run 1 and run 2 identical (hypotheses, WER, CER)
- [ ] Results table in the report; `manifest.jsonl` includes speaker IDs
- [ ] Nothing pushed, merged or published

## 6. Rollback

| Scope | Command |
| --- | --- |
| Everything in this handoff | `git switch fix/h01-correctness` then `git branch -D research/h02-asr-bench` |
| Only the dependency change | `git revert <S1 sha>` then `uv sync --inexact --group research` |
| Downloaded data | Leave in the Hugging Face cache (harmless), or delete the named snapshot folders by hand |
| Smoke and temp artefacts | Delete `%TEMP%\clipsarthi_h02\` |

## 7. Report template and deferred items

Report: S0 findings (layout, missing packages, dataset source with size and licence); G1 request and the owner's reply; each commit sha with its validation output; the results table (WER, CER, RTF, load time, peak RAM per system and subset, plus thread count and package versions); run1 vs run2 compare output; deviations; anything surprising.

Deferred (own handoffs): Phase 3 quality estimator, Bangla/FLEURS evaluation, word-level probabilities, larger samples, integrating faster-whisper into the app, GitHub repo creation and pushing.
