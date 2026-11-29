# Handoff #3 — Product M1: language-support states, gating, reproducibility

Status: APPROVED by the owner on 13 Nov 2026. G1 is the only in-run gate, and it applies only if the spaCy wheel is not available offline. Pushing, merging, remotes, ASR model changes, translation, new UI features and research work are NOT part of this run.
Base: branch `fix/h01-correctness` at `c13a867`. New branch: `product/m1-language-foundation`. Branch `research/h02-asr-bench` must stay untouched.

## For Claude Code — read this first

- Product work only. Do not read, run or edit anything under `research/`, `notebooks/`, `models/`, `data/`.
- Allowed edits: `config.py`, `core/pipeline.py`, `ui/results.py`, `README.md`, `pyproject.toml`, `uv.lock` (only step S1), a new `core/language.py`, and files under `tests/`.
- Everything else must stay byte-identical: `app.py`, `transcription/`, `subtitle/`, `nlp/`, `summarization/`, `ml/`, `utils/`, `core/file_manager.py`.
- Report to `%TEMP%\clipsarthi_m1\M1_report.md`, and ALSO print the full report in your final message (a report file was lost once to a rewind).
- Do not fork, rewind or use "fix errors" buttons. Do not push, merge, add a remote or create a repo.
- Stop and report on any **G5 condition**: a command needing something not listed, an unexpected tracked change in `git status`, an existing package version changing in `uv.lock`, `en_core_web_sm` failing to load, a test that fails for a reason you did not expect, or any need to touch a file outside the allowed list.
- Commits: one per step, subject lines as given, each ending with the Co-Authored-By trailer from Claude Code's commit rules. Each commit must pass `uv run pytest -q`.

### Environment prefix (every command; set it in the same command)

```powershell
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"; $env:HF_DATASETS_OFFLINE="1"; $env:UV_OFFLINE="1"; $env:UV_NO_SYNC="1"; $env:UV_FROZEN="1"
```

Never run a plain `uv sync` or `uv run` without this prefix: it would remove `en_core_web_sm` or sync packages.

## 1. Goal

Make ClipSarthi honest about language. English keeps the full analysis. Other languages still get transcript and subtitles, but the English-only steps (category, sentiment, keywords, summary) are skipped and the user is told why. No new models. No behaviour change for English.

## 2. Design (fixed; ask before deviating)

**Support table** in `config.py`:

```python
LANGUAGE_SUPPORT = {"en": "supported", "bn": "experimental"}   # anything else: "unsupported"
LANGUAGE_NAMES   = {"en": "English", "bn": "Bangla"}
```

**New module `core/language.py`** (must not import streamlit):
- `language_status(code) -> str`: lower-cases and strips the code; returns the table value, or `"unsupported"` for unknown codes, `"unknown"`, empty string or `None`.
- `language_notice(code, status) -> str | None`: `None` for `"supported"`. Otherwise exactly:
  - experimental: `Experimental language ({name}): the transcript and subtitles are provided, but accuracy has not been validated. Category, sentiment, keywords and summary are not available for this language yet. Mixed-language audio is not validated.`
  - unsupported: `Unsupported language ({name_or_CODE}): the transcript and subtitles are provided as produced by the speech model and may be unreliable. Category, sentiment, keywords and summary are not available for this language. Mixed-language audio is not validated.`
  - `{name}` comes from `LANGUAGE_NAMES`; for others use the upper-cased code, or `unknown` if empty.

**Pipeline gate** in `core/pipeline.py`, directly after the transcription result is read:
- Status `supported`: the existing steps run unchanged.
- Otherwise skip category (step 3), sentiment (4), keywords (4b) and summary (6). Subtitles (step 5) still run.
- The result dict keeps every existing key with neutral values: `category` "Unknown", `confidence` 0, `top_predictions` `[]`, `sentiment` `{"label": "Unknown", "score": 0}`, `keywords` `[]`, `summary` "", `summary_error` `None`, `summary_domain` "none".
- Two new keys on every result: `language_status` (string) and `nlp_skipped` (bool). The result has 21 keys (the 19 existing plus these).
- Log one line when the gate skips steps.

**UI** in `ui/results.py` (single results and batch results):
- Read the new keys with `.get(...)` and defaults (`nlp_skipped` False), so older result dicts render exactly as before.
- When `nlp_skipped` is true: show the notice (`language_notice`) with `st.info` for experimental and `st.warning` for unsupported, hide the category, top-3, keywords, sentiment and summary sections, and replace the summary download button with a short caption. Transcript, subtitle and audio/video download controls stay.
- When it is false: no visible change at all.

## 3. Steps and commits

### S0 — Preflight (read-only except the branch)

1. `git branch --show-current` and `git rev-parse --short HEAD`; `git status --short` may list only `Claude outputs/`, `docs/handoffs/HANDOFF_02.md` and `docs/handoffs/HANDOFF_03.md` (untracked, never commit or touch them). Anything else: stop.
2. `git switch -c product/m1-language-foundation fix/h01-correctness`. Check `git rev-parse --short HEAD` is `c13a867`. Note: files that exist only on the research branch (`research/eval`, benchmark outputs) will disappear from the working tree; that is expected, they stay safe in git.
3. Baseline: `uv run pytest -q` → `45 passed`.
4. `spacy.load("en_core_web_sm")` works (print the version).
5. Record: `git diff --stat fix/h01-correctness research/h02-asr-bench -- pyproject.toml uv.lock`, and the package names added to `uv.lock` on the research branch. These packages are still installed in `.venv`, and `uv sync --dry-run` will list them as removals on this branch. That list is expected and harmless; any other package is a G5.
6. Read `core/pipeline.py`, `ui/results.py` and `tests/test_pipeline_resilience.py` fully. In the report list every place in `ui/results.py` that renders category, top predictions, keywords, sentiment, summary and the summary download, for both single and batch views.

### S1 — Declare the spaCy model (commit `chore(deps): declare en_core_web_sm in pyproject`)

The model is already in `.venv`, and its wheel is in the uv cache (installed in Handoff #1 from `https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl`).

1. Try offline first: `uv add --no-sync "en-core-web-sm @ <that URL>"` with the offline prefix (set `UV_FROZEN=0` for this command only, because `uv add` must write the lock).
2. If it fails only because the network is needed: **gate G1.** Stop, show the exact command and the wheel size (about 12 MB), and wait for "G1 approved". Then run the same command with `UV_OFFLINE=0` and `UV_FROZEN=0`, `UV_NO_SYNC=1`, and return to the offline prefix straight after.
3. Checks:
   - `git diff --stat` lists only `pyproject.toml` and `uv.lock`.
   - `git diff pyproject.toml` shows one added dependency line.
   - `git diff -U0 uv.lock` adds `en-core-web-sm` and changes no existing package version (otherwise G5).
   - `uv sync --frozen --offline --dry-run --group research` lists no `en-core-web-sm` removal. It still lists the research-branch-only packages from S0.5.
   - `spacy.load("en_core_web_sm")` still works; `uv run pytest -q` → `45 passed`.

### S2 — Language table and lookup (commit `feat(core): add language-support table and lookup`)

Files: `config.py`, `core/language.py`, `tests/test_language.py`.

Tests: `en`, `EN`, ` en ` → supported; `bn` → experimental; `fr`, `unknown`, `""`, `None` → unsupported; `language_notice` returns `None` for supported and the exact strings above for the other two (including the Bangla name and an upper-cased unknown code). Validation: `uv run pytest tests/test_language.py -q`, then `uv run pytest -q`.

### S3 — Pipeline gate (commit `feat(pipeline): skip English-only analysis for non-supported languages`)

Files: `core/pipeline.py`, `tests/test_language_gate.py`, `tests/test_pipeline_resilience.py` (only the key-set expectation).

Test first:
1. Write a test that runs the existing fake-stage pipeline with language `en` and compares the legacy 17 keys to a hard-coded expected dict. Run it on the unchanged pipeline: it must pass. Record that.
2. Implement the gate.
3. New tests:
   - `en` (and `EN`): the legacy-key values are identical to the hard-coded dict; `language_status` "supported", `nlp_skipped` False.
   - `bn`: category, sentiment, keywords and summary stages are never called (fakes that raise if called); the neutral values above are returned; subtitles are still produced; `language_status` "experimental"; `nlp_skipped` True.
   - `fr` and `unknown`: same as `bn` with "unsupported".
   - A batch with one `en` and one `bn` item through `run_batch_from_urls`: each result carries its own flags.
   - Key set equals the 19 existing keys plus `language_status` and `nlp_skipped` (update `test_result_keys_are_the_legacy_keys_plus_two`; do not weaken any other test).

Validation: `uv run pytest -q` passes.

### S4 — UI (commit `feat(ui): show language notice and hide English-only sections when skipped`)

File: `ui/results.py` only.

- Implement the UI rules from section 2 in both `render_results` and `render_batch_results`.
- Keep each guard minimal. Do not restyle or reorder anything.
- Show me the final `git diff ui/results.py` in the report.
- There is no automated UI test in this milestone. Say so in the report, together with `python -m compileall ui` and an import check (`uv run python -c "import ui.results"`).

### S5 — README (commit `docs: add language-support table and update setup`)

File: `README.md` only.
- Add a table of the three states, with the current entries (English supported, Bangla experimental, everything else unsupported) and one sentence on code-mixed audio being not validated.
- Remove the separate `spacy download` step from the setup section (the model is now in the lock file) and keep the rest of the setup unchanged. Do not invent new commands; change only what is true after S1.

## 4. Final validation

```powershell
git log --oneline -7
git diff --stat fix/h01-correctness HEAD
git diff --stat fix/h01-correctness HEAD -- app.py transcription nlp summarization ml utils subtitle core/file_manager.py research notebooks models data
git status --short
uv run pytest -q
```

Expected: 5 new commits on `product/m1-language-foundation` (S1–S5); the changed files are only `config.py`, `core/language.py`, `core/pipeline.py`, `ui/results.py`, `README.md`, `pyproject.toml`, `uv.lock` and files under `tests/`; the protected-path diff is empty; the status lists only the untracked docs; the test count is 45 plus the new tests, all passing.

## 5. Manual validation (owner, after the report; takes about 10 minutes)

Start: offline prefix, then `uv run streamlit run app.py`.

1. **English clip** through the Upload tab: category, top-3, keywords, sentiment, summary and all downloads appear exactly as before, with no notice. Keywords are non-empty.
2. **Bangla clip.** The uploader only accepts video, so wrap a saved Bangla sample in a video (writes to `%TEMP%`, not the repo; the sample comes from the research branch, so use the copy from `C:\WORKS\PROJECTS\ClipSarthi_backup_2026-11-03\research\data\feasibility_samples\cv_bn_000.wav` if it is not in the working tree):
   ```powershell
   New-Item -ItemType Directory -Force "$env:TEMP\clipsarthi_m1" | Out-Null
   ffmpeg -y -f lavfi -i color=c=black:s=320x240:r=1 -i "<path to cv_bn_000.wav>" -shortest -c:v libx264 -c:a aac "$env:TEMP\clipsarthi_m1\bn_test.mp4"
   ```
   Upload it. If Whisper detects `bn`: the info notice shows, the transcript and SRT download, and no category, keywords, sentiment or summary appears. **If Whisper detects another language (for example `en` or `hi`), note it.** That is a finding for M2, not an M1 failure. Report the detected code.
3. `git status --short` is unchanged after the run, because `outputs/` is ignored.

## 6. Acceptance

- [ ] Branch created from `c13a867`; the research branch untouched
- [ ] Five commits, one per step, each passing `uv run pytest -q`
- [ ] English result values identical before and after (test written and passed on the unchanged pipeline first)
- [ ] `bn`, `fr` and `unknown` skip category, sentiment, keywords and summary, with subtitles still generated
- [ ] 21 result keys; old consumers still work (`.get` with defaults in the UI)
- [ ] `en_core_web_sm` declared; the lock diff adds only that package; no existing version changed
- [ ] Protected paths unchanged; nothing pushed, merged or configured as a remote
- [ ] Manual checks 1–3 done by the owner

## 7. Rollback

| Scope | Command |
| --- | --- |
| One step | `git revert <sha>` on the branch |
| All of M1 | `git switch fix/h01-correctness` then `git branch -D product/m1-language-foundation` |
| Dependency only | `git revert <S1 sha>` |

## 8. Report template and deferred items

Report: S0 findings (branch, baseline count, the research-only package list); G1 request if it happened; each commit sha with files changed, tests added and validation output; the UI inventory from S0.6; the final `git diff ui/results.py`; final validation outputs; deviations; coverage limits (no automated UI test, no batch UI manual test).

Deferred (own handoffs): language detection beyond Whisper's guess (script check, code-mixing), a manual language override, M2 ASR evaluation and model selection, the subtitle engine and translation, language-specific NLP, audio-file upload, core extraction, push and merge.
