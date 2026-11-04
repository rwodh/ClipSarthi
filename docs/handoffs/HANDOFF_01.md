# Handoff #1 — Repository Baseline & Correctness Fixes (Revision 2, APPROVED)

Nov 3, 2026 · Anuruddha Saha · Approved for execution 4 Nov 2026

## For Claude Code — read this first

**Status: APPROVED** by the project owner (Anuruddha Saha) on 4 Nov 2026. Decisions A1–A4 below are approved as recommended.

1. Read this entire document before running any command. §1 (ground rules) overrides everything else.
2. Use PowerShell, from `C:\WORKS\PROJECTS\ClipSarthi`. Follow the **Order of work** in the Summary exactly.
3. **G1 is the only gate inside this run.** At G1, present what §2.5 lists and wait for the owner's explicit reply (for example, "G1 approved") before `git add`. G2, G3 and G4 (GitHub repo, push, merge) are **not** part of this run: do not perform them. G5 applies at all times: on any stop condition, stop and report. Do not work around it.
4. This file is saved at `docs/handoffs/HANDOFF_01.md`. It will appear in the §2.5 staging list. That is expected: it is committed with the baseline. Never edit it.
5. When finished, or when stopped, write the §7 report to `%TEMP%\clipsarthi_h01\H01_report.md` (outside the repository) and print it in full.
6. Do not start Phase 2 or anything in §7 "Deferred".

## Summary

**Revision 2, 3 Nov 2026.** This revision addresses the eight points from your independent review. What changed is listed in §0.

This handoff does two things. It puts ClipSarthi under local Git, after a backup that has been checked against the original. It then makes eight small, separately reverted fixes (F1–F8) on a branch. It adds no features, does no refactor, changes no dependencies, retrains nothing and downloads no packages, models or datasets. Claude Code stops at five approval gates (G1–G5). Nothing leaves your laptop until you approve G2 and G3.

**Order of work.**

1. 2.1–2.2 read-only checks.
2. 2.3 backup and its verification, before any command that changes files.
3. 2.4–2.5 local repository and pre-staging review.
4. G1, then the first commit.
5. V0 offline preflight.
6. V1–V2 baseline and smoke runs.
7. Branch `fix/h01-correctness`, then F1, F2, F3, F6, F4, F5, F7, F8, one commit each.
8. V3–V5 validation, then the report.

G2–G5 come only after the Claude Chat and ChatGPT reviews.

**Decisions (approved 4 Nov 2026)**

| # | Decision | Approved choice | Why |
| --- | --- | --- | --- |
| A1 | Replace the leaked 0.92 accuracy test with (a) a frozen prediction snapshot and (b) an honest held-out check on the notebook's real test split | **Yes** | The current test measures mostly training accuracy (§3). The snapshot catches pickle or sklearn drift exactly |
| A2 | "Technology" category in the summariser: keep today's default settings and make that explicit, or map it to "education" | **Explicit default** (no behaviour change) | Mapping to education would add "This educational content covers:" to product reviews. That is a product decision |
| A3 | Pin the sentiment model to the exact name and revision already in your Hugging Face cache | **Yes** | It removes the unpinned default without any download |
| A4 | Allow smoke runs on one local research clip, in isolated folders under `%TEMP%`, with cleanup disabled: two live runs plus one replay before the fixes, and one live run plus one replay after | **Yes** | It is the only end-to-end check that needs no downloads. Your existing `outputs/` and `temp/` stay untouched, and the harness checks that |

**Approval gates (Claude Code stops and waits)**

| Gate | Before | What Claude Code shows you |
| --- | --- | --- |
| G1 | The first `git add` / `git commit` | The dry-run file list, the credential and file-name scans, file sizes, the provenance questions and pickle hashes (§2.5) |
| G2 | Creating the private GitHub repository | The exact `gh` command and the account it will use |
| G3 | Any `git push` | Remote URL, visibility = PRIVATE, the branches and tags to push |
| G4 | Merging `fix/h01-correctness` into `main` | Only after the Claude Chat and ChatGPT reviews |
| G5 | Anything outside this document | Any download (model, dataset or package), dependency change, retraining, an edit to an unlisted file, a failing baseline test, a failed backup check, or an existing backup or Git file |

## 0. Change log (revision 2)

All eight review points are addressed. Point 3 was checked against the authoritative files and needed no scope change, because `jiwer` is already declared there. Scope is otherwise unchanged.

| # | Review point | What changed | Where |
| --- | --- | --- | --- |
| 1 | Smoke-test safety | The smoke harness disables `cleanup_old_files`, sends every output into a separate folder under `%TEMP%`, and gives the input clip a fixed name in that folder. It records the contents of the project's `outputs/` and `temp/` before and after each run and fails if anything changed. A socket guard also blocks every outbound connection during smoke runs | §6 V2, V5 |
| 2 | V5 comparison | Fields are split into content, file-path, timing and new keys. Generated files are checked separately: they exist, are non-empty, have the right SRT cue count and timing, and their text matches the result. ASR nondeterminism is measured with two live runs. The strict before/after comparison uses a *replay* run, which feeds the captured transcript back in and skips ASR, so the downstream stages see identical input | §6 V2, V5 |
| 3 | `jiwer` in requirements.txt | Checked: `jiwer>=4.0.0` is declared in `pyproject.toml` (line 7, main dependencies, and line 36, research group), and `uv.lock` pins jiwer 4.0.0. Adding it to `requirements.txt` therefore aligns that file with the authoritative ones, not a dependency change. F8 now checks this first and drops the line if either declaration is missing | §5 F8 |
| 4 | Backup safety | Stop if the destination or the zip already exists. Check free disk space. Build the zip with .NET `ZipFile`, which includes hidden files. Verify integrity by extracting the zip and comparing SHA-256 hashes of every file with the source. The backup runs after the read-only checks and before any command that changes files | §2.3 |
| 5 | Classifier evaluation | E2 now builds its pipeline from `sklearn.base.clone()` of the saved vectoriser and classifier, so the settings are identical by construction. Both were verified equal to the defaults the notebook uses (`TfidfVectorizer()`, `MultinomialNB()`). D6 is relabelled as exploratory (n = 8) | §3.4, 3.5, F1 |
| 6 | Git safety | Stop if `.git`, `.gitignore` or `.gitattributes` already exist. The credential scan is broader, runs over exactly the files Git would stage, and prints only redacted matches. Sensitive file names are checked. Dataset provenance, notebook outputs and model-artefact hashes are reviewed at G1 | §2.1, 2.4, 2.5 |
| 7 | Offline validation | Adds `UV_OFFLINE=1`, `UV_NO_SYNC=1` and `HF_DATASETS_OFFLINE=1`. A V0 preflight confirms, without network, that `.venv` matches the lock and that every model is already cached (Whisper `base.pt` checksum, both Hugging Face snapshots, spaCy package) before anything runs | §1, §6 V0 |
| 8 | Result compatibility | `subtitle_path` is typed `str \| None`, always present, and `None` exactly when `subtitle_error` is set. Claude Code must list every consumer and guard each one. F3 batch tests now cover mixed outcomes across items, a download failure, and summary and subtitle failing together. F6 tests specify exact character preservation | §5 F2, F3, F6 |

**Still deferred:** retraining, segment-level sentiment, audio-only downloads, the output-retention policy, the upload temp path, the ".." chunk quirk, the unguarded batch video/audio downloads (S8), the architecture refactor, Phase 2 and Phase 3.

## 1. Ground rules for Claude Code

These rules override anything implied elsewhere in this document. If a step conflicts with a rule, stop and report.

- **Environment:** Windows, PowerShell, Python 3.12 through uv, CPU only, 8 GB RAM. Project root: `C:\WORKS\PROJECTS\ClipSarthi`. Run every command from the project root, and make sure Streamlit is not running.
- **No network for models, datasets or packages.** Set these at the start of **every** shell session, before any `uv` or Python command:

```
$env:HF_HUB_OFFLINE = "1"          # Hugging Face Hub: cache only
$env:TRANSFORMERS_OFFLINE = "1"    # transformers: cache only
$env:HF_DATASETS_OFFLINE = "1"     # datasets: cache only
$env:UV_OFFLINE = "1"              # uv may not touch the network
$env:UV_NO_SYNC = "1"              # uv run uses .venv as it is; never installs or removes packages
$env:UV_FROZEN = "1"               # uv never re-resolves or rewrites uv.lock
```

- **Whisper has no offline switch.** `whisper.load_model` downloads `base.pt` again if the file is missing *or its checksum does not match*. V0 checks both. During smoke runs, the harness's socket guard blocks any connection as a second layer.
- **No dependency changes.** `pyproject.toml` and `uv.lock` must come out byte-identical. Never run `uv add`, `uv remove`, `uv lock`, `uv sync` (other than V0's `--dry-run`) or `pip install`.
- **Files in scope:** only those listed per fix in §5, plus `.gitignore`, `.gitattributes` and new test files. Never touch `models/*.pkl`, `data/`, `notebooks/`, `research/`, `app.py`, `pyproject.toml` or `uv.lock`. Smoke-harness files live in `%TEMP%\clipsarthi_h01\` and are **never** committed.
- **Preserve behaviour.** Every result key the UI reads today keeps its name. The only type change is `subtitle_path: str | None`. New keys: `summary_error: str | None` and `subtitle_error: str | None`, always present.
- **Commit discipline.** One fix per commit on `fix/h01-correctness`, in the form `fix(F#): <what>` with a body explaining why. Tests go in the same commit as their fix. Do not squash.
- **Tests must not touch user data.** Any test that reaches `run_pipeline` or `run_batch_from_urls` must monkeypatch `core.pipeline.cleanup_old_files`, plus every I/O stage, with fakes that write only under pytest's `tmp_path`.
- **No `# type: ignore`, no swallowed exceptions, no skipped tests** to make something pass.
- **Stop conditions (G5).** Stop and report if any of these happen: a baseline test fails; a V0 preflight item fails; uv or a model loader attempts a download; the socket guard fires; the repository or backup state differs from §2; a fix needs an unlisted file; or a validation result differs from its expected output.

## 2. Phase 0 — Repository safety and Git baseline

Phase 0 runs in a fixed order: read-only checks, then a verified backup, then the first command that changes anything. On 3 Nov the project folder had no `.git`, `.gitignore` or `.gitattributes`. A parent folder could still be a repository, so 2.1 checks that.

### 2.1 Current state (read-only)

```
git --version
gh --version
Test-Path .git, .gitignore, .gitattributes      # expected: False False False
git rev-parse --show-toplevel 2>&1              # expected: "fatal: not a git repository"
gh auth status 2>&1                             # record only; do not log in
```

**Stop** in either of two cases. If any `Test-Path` is `True`, show the existing file's contents and do not overwrite it. If `git rev-parse` prints a path, a parent folder such as `C:\WORKS` is already a repository, and you decide how to proceed.

### 2.2 Inventory (read-only)

```
# Files over 1 MB outside the venv
Get-ChildItem -Recurse -File -Force | Where-Object { $_.FullName -notmatch '\\(\.venv|__pycache__|\.pytest_cache)\\' -and $_.Length -gt 1MB } |
  Select-Object FullName, @{n='MB';e={[math]::Round($_.Length/1MB,2)}}

# Sensitive file names anywhere outside the venv
Get-ChildItem -Recurse -File -Force | Where-Object { $_.FullName -notmatch '\\\.venv\\' -and $_.Name -match '^(\.env.*|.*\.(pem|key|pfx|p12|kdbx)|id_(rsa|ed25519|ecdsa).*|credentials.*|.*secret.*)$' } | Select-Object FullName
```

Expected: only `project_tree.txt` (\~5.5 MB) and `uv.lock` (\~0.9 MB) are over 1 MB, and the sensitive-name list is empty. The content credential scan runs in 2.5, over exactly the files Git would stage.

| Category | Item | Version-control? | Reason |
| --- | --- | --- | --- |
| Source | `*.py` in `core ml nlp subtitle summarization transcription ui utils`, `app.py`, `config.py` | Yes | The application |
| Build | `pyproject.toml`, `uv.lock`, `.python-version`, `requirements.txt` | Yes | Reproducible environment |
| Docs | `README.md`, `research/**/*.md` | Yes |  |
| Tests | `tests/` | Yes |  |
| Model artefacts | `models/content_classifier.pkl`, `models/tfidf_vectorizer.pkl` (\~90 KB) | Yes, as binary; hashes recorded at G1 | The app and tests need them. They are verified notebook artefacts (§3) |
| Dataset | `data/media_dataset.csv` (200 rows) | Yes, **if you confirm provenance at G1** | Needed to reproduce the classifier |
| Notebook | `notebooks/ml_classifier.ipynb` | Yes, outputs kept; reviewed at G1 | Training record. Its outputs document the 72.5% result |
| Research code + evidence | `research/**/*.py`, `research/outputs/**` (JSON/JSONL/CSV) | Yes | Small. Contains FLEURS reference sentences (CC BY 4.0, which requires attribution if ever shared) and absolute Windows paths, both acceptable in a private repo |
| Research audio | `research/data/feasibility_samples/*.wav` | No | Media stays out of Git. Rebuilt from the cached FLEURS data |
| Generated | `outputs/`, `temp/`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/` | No | Runtime products |
| Environment | `.venv/` | No | Rebuilt by uv |
| Local tooling | `.vscode/` (unrelated C/C++ settings), `desktop.ini`, `project_tree*.txt`, `.claude/settings.local.json` | No | Personal or machine-specific |
| Credentials | `.env*`, keys, tokens | No | None found. Ignore rules plus the 2.5 scan guard against future ones |

### 2.3 Backup and its verification (before any command that changes files)

This is the first step that writes anything. No `git init`, file creation or edit may happen before it passes. Stop at any `throw`.

```
$src = "C:\WORKS\PROJECTS\ClipSarthi"
$dst = "C:\WORKS\PROJECTS\ClipSarthi_backup_2026-11-03"
$zip = "$dst.zip"
$verify = Join-Path $env:TEMP "ClipSarthi_backup_verify_2026-11-03"
foreach ($p in $dst, $zip, $verify) { if (Test-Path $p) { throw "Exists already: $p - stop and ask" } }

function Get-Manifest($root) {
  Get-ChildItem -LiteralPath $root -Recurse -File -Force |
    Where-Object { $_.FullName -notmatch '\\(\.venv|__pycache__|\.pytest_cache)\\' } |
    ForEach-Object { '{0}|{1}|{2}' -f $_.FullName.Substring($root.Length), $_.Length, (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash } |
    Sort-Object
}
$m1 = Get-Manifest $src
$bytes = ($m1 | ForEach-Object { [int64]($_.Split('|')[1]) } | Measure-Object -Sum).Sum
$free = (Get-PSDrive -Name C).Free
"files: $($m1.Count)  size: {0:N1} MB  free: {1:N0} MB" -f ($bytes/1MB), ($free/1MB)
if ($free -lt (3 * $bytes + 1GB)) { throw "Not enough free disk space - stop" }   # copy + zip + verify extract, with 1 GB headroom

robocopy $src $dst /E /XD .venv __pycache__ .pytest_cache /R:1 /W:1 /NFL /NDL /NP
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with code $LASTEXITCODE" }       # 0-7 = success (robocopy convention)

Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($dst, $zip)                 # includes hidden files, unlike Compress-Archive
[System.IO.Compression.ZipFile]::ExtractToDirectory($zip, $verify)

$m2 = Get-Manifest $verify
"source: $($m1.Count) files   archive: $($m2.Count) files"
if (Compare-Object $m1 $m2) { throw "Backup verification FAILED - stop" } else { "Backup verified: every file identical (path, size, SHA-256)" }
(Get-FileHash $zip -Algorithm SHA256).Hash                                         # record in the report
```

**Acceptance:** no `throw`, "Backup verified" printed, and the zip hash recorded. The verify folder is left for you to delete. Copy the zip to external or cloud storage yourself if you want an off-device copy.

### 2.4 Local repository (after 2.3 passes)

```
git init -b main
git config user.name "Anuruddha Saha"            # repository-local only; global Git config untouched
git config user.email "<your GitHub noreply address>"
```

Create `.gitignore` and `.gitattributes` with exactly the contents below, then run `git status --short --ignored`. Your noreply address is in GitHub → Settings → Emails, in the form `<id>+<username>@users.noreply.github.com`.

```
# .gitignore
# Environments and caches
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.ipynb_checkpoints/

# Local tooling and machine files
.vscode/
.claude/settings.local.json
desktop.ini
project_tree*.txt

# Credentials
.env
.env.*
*.pem
*.key
*.pfx
*.p12

# Generated outputs
outputs/
temp/

# Media and datasets (never in git)
research/data/
*.mp4
*.mkv
*.mov
*.avi
*.webm
*.mp3
*.wav
*.m4a
*.flac
*.parquet

# Archives (backups live outside the repo)
*.zip
*.7z
```

```
# .gitattributes
* text=auto
*.pkl binary
*.parquet binary
*.wav binary
*.mp3 binary
*.mp4 binary
```

`text=auto` stores LF in the repository and leaves your Windows working files as they are. `eol=lf` is deliberately not set, because it would make every CRLF file show as modified.

### 2.5 Pre-staging review, then G1

These checks are read-only. They run over **exactly** the files Git would stage.

```
$cand = git ls-files --others --exclude-standard            # what `git add .` would stage
$cand | Set-Content $env:TEMP\h01_stage_list.txt
$cand.Count

# a) Credential scan: content of every text candidate; prints only a redacted 10-character prefix
$patterns = @(
  'hf_[A-Za-z0-9]{30,}', 'sk-[A-Za-z0-9_\-]{20,}', 'gh[pousr]_[A-Za-z0-9]{30,}', 'github_pat_[A-Za-z0-9_]{40,}',
  'AKIA[0-9A-Z]{16}', 'AIza[0-9A-Za-z_\-]{35}', 'xox[abprs]-[A-Za-z0-9\-]{10,}',
  '-----BEGIN [A-Z ]*PRIVATE KEY-----',
  '(?i)\b(api[_-]?key|secret|passw(or)?d|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*["''][^"'']{8,}["'']',
  'https?://[^/\s:@]+:[^/\s@]+@'
)
$cand | Where-Object { $_ -notmatch '\.(pkl)$' } | ForEach-Object {
  Select-String -LiteralPath $_ -Pattern $patterns -AllMatches } |
  ForEach-Object { '{0}:{1}  {2}...' -f $_.Path, $_.LineNumber, $_.Matches[0].Value.Substring(0, [Math]::Min(10, $_.Matches[0].Value.Length)) }

# b) Sensitive file names among candidates
$cand | Where-Object { $_ -match '(^|/)(\.env.*|.*\.(pem|key|pfx|p12|kdbx)|id_(rsa|ed25519|ecdsa).*|credentials.*)$' }

# c) Size: any candidate over 5 MB
$cand | Where-Object { (Get-Item -LiteralPath $_).Length -gt 5MB }

# d) Personal information: absolute user paths and e-mail addresses
$cand | Where-Object { $_ -notmatch '\.pkl$' } | ForEach-Object { Select-String -LiteralPath $_ -Pattern 'C:\\\\Users\\\\|C:\\Users\\', '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' -List } | Select-Object Path -Unique

# e) Artefact and provenance facts for your review
Get-FileHash models\*.pkl -Algorithm SHA256 | Select-Object Path, Hash
(Import-Csv data\media_dataset.csv | Measure-Object).Count; Import-Csv data\media_dataset.csv | Select-Object -First 5
uv run python -c "import json; nb = json.load(open('notebooks/ml_classifier.ipynb', encoding='utf-8')); print({o.get('output_type') for c in nb['cells'] for o in c.get('outputs', [])}, sum(len(c.get('outputs', [])) for c in nb['cells']))"
```

If `gitleaks` is **already** installed, Claude Code also runs `gitleaks detect --no-git --source . --redact` and reports the result. It must not install it.

Expected: (a), (b) and (c) print nothing. (d) lists only `research/outputs/*` files, which contain paths with your Windows user name and are accepted in a private repo. The `.git`, `.venv` and output folders are absent from the list.

**→ G1. Claude Code presents the following and waits:**

- the staging list (and its count)
- outputs (a)–(e)
- the pickle hashes
- three questions for you:
  1. Is `data/media_dataset.csv` your own work, or otherwise allowed in a private repository?
  2. Are the notebook's outputs acceptable to commit as they are?
  3. Are the FLEURS sentences in `research/outputs` acceptable in a private repository?

### 2.6 First commit (after G1)

```
git add .
git status --short | Measure-Object                     # must equal the 2.5 candidate count
git commit -m "chore: baseline snapshot of ClipSarthi v0.1 before v2 work"
git tag -a v0.1-baseline -m "State before Handoff #1 fixes"
git log --oneline --decorate -n 1
```

**Rollback before any push:** `Remove-Item -Recurse -Force .git, .gitignore, .gitattributes` returns the folder to its pre-Git state. The verified backup is the second safety net.

### 2.7 Private GitHub repository (G2, G3) — after the reviews, not in the first run

```
gh auth login                                                        # HTTPS + browser, as you
gh repo create clipsarthi --private --source . --remote origin       # G2: empty private repository, no push
gh repo view clipsarthi --json visibility,url                        # must show "PRIVATE"
git push -u origin main                                              # G3
git push origin v0.1-baseline                                        # G3
```

`--private` is mandatory, because `gh repo create` without it makes the repository public. After the push, clone it into a temporary folder and run `uv sync --frozen` and `uv run pytest -q`. That clone check needs package downloads, so it is a separately approved step and outside this handoff's offline rule.

## 3. Classifier leakage — re-examined before any change

The finding is confirmed and measured. **32 of the regression test's 40 "held-out" rows were training rows.** That is why the test reports 0.975. On the notebook's real held-out split, the saved model scores 0.725. I reproduced this read-only on 3 Nov: I copied your CSV and both pickles into an isolated sandbox and ran the §3.4 diagnostic with scikit-learn 1.9.1. Your pickles were saved with 1.9.0, and the version warnings did not change any result. Claude Code re-runs it on Windows as its first step.

### 3.1 How the notebook splits and trains (`notebooks/ml_classifier.ipynb`)

1. Loads 200 rows (Education 42, Entertainment 41, Technology 40, News 39, Sports 38).
2. `vectorizer.fit_transform(X)` runs on **all 200 rows** *before* the split, giving a vocabulary of 885 terms.
3. Calls `train_test_split(X_vectorized, y, test_size=0.2, random_state=42)` **without `stratify`**. That uses a plain shuffle: a permutation of the 200 row positions from seed 42, with the first 40 as test and the other 160 as train. The split depends only on n = 200 and the seed, not on the labels. Reproduced in a sandbox, the test positions begin 9, 15, 16, 18, 30, 45, 55, 56, …
4. `MultinomialNB().fit(X_train, y_train)` scores **0.725** on those 40 rows. Per-class support is 11/9/5/5/10, uneven because the split was not stratified.
5. Saves that 160-row classifier and the 200-row vectoriser to `models/*.pkl`.

### 3.2 How the regression test splits (`tests/test_classifier_regression.py`)

1. Loads the two pickles.
2. Calls `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`. Stratified splitting uses a different algorithm (`StratifiedShuffleSplit`), so **the same seed selects a different set of 40 rows**. The docstring's claim that the split "mirrors ml\_classifier.ipynb exactly" is false.
3. Asserts accuracy ≥ 0.92, against a stated baseline of 97.5%.

### 3.3 What that does, and how big it is

| Issue | Status | Effect |
| --- | --- | --- |
| L1 Test rows were training rows | **Verified: 32 of 40 rows** | I simulated 2,000 random row orders with your class counts. On average, 32.3 of the test's 40 rows fall in the notebook's 160 training rows (5th–95th percentile 29–36, observed range 25–39). NB with TF-IDF fits its own training rows almost perfectly, which explains 97.5% |
| L2 Vectoriser fitted on all 200 rows | **Verified** | Vocabulary and IDF weights include the notebook's test rows, so even 0.725 is slightly optimistic |
| L3 Tiny test set | **Verified** | With 40 rows, each row is worth 2.5 points. The 95% Wilson interval around 0.725 (29/40) is about 0.57–0.84 |
| L4 Training text ≠ production input | Known, out of scope | One-line headlines vs full transcripts. Phase 3+ addresses this, not this handoff |

### 3.4 Diagnostic Claude Code runs first (read-only, no files written)

```
@'
import joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
df = pd.read_csv("data/media_dataset.csv"); idx = np.arange(len(df))
nb_tr, nb_te = train_test_split(idx, test_size=0.2, random_state=42)
_, rt_te = train_test_split(idx, test_size=0.2, random_state=42, stratify=df["category"])
clf = joblib.load("models/content_classifier.pkl"); vec = joblib.load("models/tfidf_vectorizer.pkl")
acc = lambda rows: accuracy_score(df["category"].iloc[rows], clf.predict(vec.transform(df["text"].iloc[rows])))
unseen = sorted(set(rt_te) - set(nb_tr))
print("D1 regression-test rows that were notebook training rows:", len(set(rt_te) & set(nb_tr)), "of", len(rt_te))
print("D2 duplicate texts (case/space-insensitive):", int(df["text"].str.strip().str.lower().duplicated().sum()))
print("D3 vocabulary size:", len(vec.vocabulary_), "| rows the classifier was fitted on:", int(clf.class_count_.sum()))
print("D4 accuracy on the current regression-test split:", round(acc(rt_te), 4))
print("D5 accuracy on the notebook held-out split:", round(acc(nb_te), 4))
print("D6 accuracy on regression-test rows the model never saw:", round(acc(unseen), 4), "n =", len(unseen))
from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.naive_bayes import MultinomialNB
print("D7 saved settings equal the notebook's defaults:", vec.get_params() == TfidfVectorizer().get_params(), clf.get_params() == MultinomialNB().get_params())
'@ | uv run python -
```

**Expected:** D1 between 25 and 39. D2 = 0. D3 = 885 and 160. D4 = 0.975. D5 = 0.725. D6 is exploratory only (n = 8): report it, but draw no conclusion from it. D7 True / True.

**Stop rules:** if D3 is not 885 / 160 or D5 is not 0.725, the pickles are not the notebook's artefacts. Stop and report. If D2 > 0, report it, because duplicates across splits are a further leak.

**Measured in the sandbox (3 Nov):**

| Check | Result |
| --- | --- |
| D1 overlap | 32 of 40 |
| D2 duplicates | 0 |
| D3 vocabulary / fitted rows | 885 / 160, so these are the notebook's artefacts |
| D4 current test split | 0.975 |
| D5 notebook held-out split | 0.725 (macro-F1 0.710, Wilson 95% interval 0.572–0.839) |
| D6 the 8 test rows never seen in training | 0.875 (n = 8; exploratory, and not evidence of a real difference from D4: one row = 12.5 points) |
| Accuracy on the 160 training rows | 0.9875 |
| E2 method estimate, 5×10 repeated stratified folds | accuracy 0.729 ± 0.071, macro-F1 0.721 ± 0.071 |

D7 was also checked in the sandbox. The saved vectoriser's and classifier's `get_params()` equal `TfidfVectorizer()` and `MultinomialNB()` defaults (`alpha=1.0`, `fit_prior=True`), which are exactly what the notebook constructs.

The honest numbers agree: about **0.73** for both the saved model and the method. The 0.975 reflects memorised training rows.

### 3.5 Correct evaluation going forward (no retraining)

- **E1 — Accuracy of the saved model:** score the pickles on the notebook's real held-out split (non-stratified, seed 42). Report accuracy, macro-F1 and the Wilson 95% interval. This is the honest number for the *shipped* artefact: 0.725 (0.572–0.839).
- **E2 — Accuracy of the method:** `make_pipeline(clone(saved_vectorizer), clone(saved_classifier))`, evaluated with `RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)` on all 200 rows. `sklearn.base.clone` copies the saved objects' settings without their fitted state, so E2 uses exactly the notebook's configuration by construction, not by retyping it. The vectoriser is refitted inside every fold, which removes L2. Report mean ± SD of accuracy and macro-F1. Sandbox result: 0.729 ± 0.071 and 0.721 ± 0.071. This estimates the recipe, not the saved file.
- **Regression protection (A1):** freeze the saved model's predictions on all 200 rows as a fixture. Any pickle, sklearn or numpy drift then fails the test exactly, with no accuracy threshold involved.
- **Not in this handoff:** retraining with the vectoriser inside a pipeline and saving new pickles. That changes production predictions, so it needs its own approval.

## 4. Phase 1 triage — verified vs suspected

Of the problems re-checked against the current code, eight are verified and get a fix (F1–F8). Seven are only suspected or are product decisions, so they are recorded and left alone. "Verified" means the faulty code path is visible in the source. The validation for each fix reproduces it with a test.

### 4.1 Verified defects, fixed in this handoff

| Fix | Defect | Evidence in code | User-visible effect | Priority |
| --- | --- | --- | --- | --- |
| F1 | Classifier test measures training accuracy (L1, L2), and its docstring is false | §3 | A misleading 97.5% figure in coursework and docs | P1 |
| F2 | A failed subtitle generation is ignored, but the UI opens the file unconditionally | `core/pipeline.py` ignores the return of `generate_srt`. `ui/results.py` calls `open(results["subtitle_path"])` in `render_results` and in batch | `FileNotFoundError` crashes the results page | P1 |
| F3 | A summary failure aborts the whole job | `run_pipeline` returns `summary_result` on failure | The transcript, subtitles and other results are lost because of one optional stage | P1 |
| F6 | `_chunk_text` can return chunks longer than `max_chars` | It splits only on `". "`, so a long run without that separator (Bangla "।" text, or punctuation-free ASR output) becomes one oversized chunk | Oversized input to DistilBART (see S2) | P2 |
| F4 | `SENTIMENT_MODEL` is never used; the model is the unpinned transformers default; no `truncation=True` | `pipeline("sentiment-analysis")` takes no model argument | The model can change with transformers. Long non-Latin text risks exceeding 512 tokens (see S3) | P2 |
| F5 | Category "Technology" has no entry in the summariser's domain map | `_CATEGORY_TO_DOMAIN` has no `technology` key | It silently uses the default settings. Not a crash: the intent is undocumented | P3 |
| F7 | Dead code in `fetch_available_formats` | The first `video_formats = [...]` block is overwritten two statements later | None. It is confusing to read | P3 |
| F8 | Documentation has drifted | README places the test under `temp/`. `requirements.txt` lacks `jiwer` and claims to be a `uv export` | Confusing setup | P3 |

### 4.2 Suspected or product-level, not fixed now

| ID | Observation | Why it is not fixed now |
| --- | --- | --- |
| S1 | The pickles are the notebook's artefacts | Confirmed in the sandbox (D3 = 885 / 160, D5 = 0.725). Claude Code re-checks on Windows |
| S2 | An oversized chunk makes DistilBART fail (1,024-token limit) | Not reproduced, because that would need a model run. F6 removes the oversized chunk regardless |
| S3 | Long Bangla text could exceed 512 tokens in DistilBERT | Not reproduced. Today it would fall back to "Unknown" without crashing. F4's `truncation=True` covers it |
| S4 | Every chunk ends in `". "`, so text that already ends in "." becomes ".." | Cosmetic. Changing it would alter English summaries, so it stays and is documented in a test |
| S5 | `save_uploaded_file` uses a relative `"temp"`, while cleanup uses the absolute `TEMP_DIR` | Only a problem when the app is not launched from the project root |
| S6 | Every run deletes outputs older than 24 h (audio older than 2 h) | Product decision, not a defect. Deferred |
| S7 | The URL path downloads the full video (`format="best"`) with two `YoutubeDL` instances | Changes behaviour and bandwidth. Deferred to the refactor |
| S8 | The batch results view opens video\_path and audio\_path without checking that the files exist | Same pattern as F2, but these files are created before the job can succeed. It would fail only if they are removed later (S6). Deferred to keep F2 minimal |

Also out of scope here (verified in the audit, but either a refactor or a feature): the Streamlit coupling, models staying in memory, English-only NLP, and segment-level sentiment.

## 5. Fix specifications F1–F8

Each fix is one commit, with its tests in the same commit, and each can be undone on its own with `git revert <sha>`. The order is F1, F2, F3, F6, F4, F5, F7, F8. F2 and F3 both touch `core/pipeline.py`, and F5 and F6 both touch `summarizer.py`; they stay separate commits. After every commit, `uv run pytest -q` must pass in full.

**Result contract after this handoff.** Every key that exists today keeps its name. Two new keys are added. Nothing is removed.

| Key | Type | Meaning |
| --- | --- | --- |
| `subtitle_path` | `str \| None` (was `str`) | Path of a written SRT, or `None` if generation failed |
| `subtitle_error` | `str \| None` (new, always present) | Error text when SRT generation failed, otherwise `None` |
| `summary` | `str` (unchanged) | Summary, or "Summary could not be generated." if summarisation failed |
| `summary_error` | `str \| None` (new, always present) | Error text when summarisation failed, otherwise `None` |

Invariants: `(subtitle_path is None) == (subtitle_error is not None)`, and `summary_error is not None` implies the fallback summary text and `summary_domain == "default"`.

### F1 — Honest classifier evaluation (decision A1)

- **Files:** `tests/test_classifier_regression.py` (rewrite), new `tests/fixtures/classifier_predictions.json`, new `scripts/evaluate_classifier.py`.
- **Before editing:** run the §3.4 diagnostic and paste its output into the report. Apply its stop rules.
- **Fixture:** generate it from the *unchanged* pickles: `{"sklearn_version": …, "n_rows": 200, "model_sha256": {…}, "predictions": [200 labels in CSV order]}`. The test docstring gives the exact regeneration command, with a note that it is regenerated only after a deliberate, approved retrain.
- **Tests:**
  - Keep `test_models_load` and `test_predict_category_returns_expected_keys`.
  - Add a helper `notebook_split()`: `train_test_split(idx, test_size=0.2, random_state=42)` with **no** `stratify`, and a comment saying it mirrors the notebook.
  - `test_vectorizer_output_shape` uses that split.
  - New `test_predictions_match_snapshot`: predictions on all 200 rows equal the fixture exactly.
  - New `test_heldout_accuracy_on_notebook_split`: accuracy ≥ 0.70. The docstring gives 0.725, n = 40 and the Wilson interval 0.572–0.839.
  - Remove the stratified split and the 0.92 threshold.
- **Script:** `scripts/evaluate_classifier.py` prints D7 (settings check), E1 and E2 exactly as in §3.5. E2's pipeline is built with `sklearn.base.clone` of the loaded pickles. Paths resolve from `Path(__file__).resolve().parents[1]`. It does not import project modules, writes no files and uses only existing dependencies.
- **Validation:** `uv run pytest tests/test_classifier_regression.py -v` gives 5 passed. `uv run python scripts/evaluate_classifier.py` shows D7 True/True, E1 0.725 (0.572–0.839) and E2 ≈ 0.729 ± 0.071. Report any small difference on Windows.
- **Acceptance:** no test uses `stratify=`. `git diff --stat v0.1-baseline -- models notebooks data` is empty.

### F2 — Subtitle failure handled; every consumer guarded

- **Files:** `core/pipeline.py`, `ui/results.py`, new `tests/test_pipeline_resilience.py`.
- **Find every consumer first (read-only):** `git grep -n "subtitle_path" -- "*.py"`. Expected hits: `core/pipeline.py`, plus `ui/results.py` in `render_results` (col3) and `render_batch_results` (dl3). Put the full list in the report. Each hit that reads the value must handle `None`. **Stop (G5)** if a consumer exists outside these two files.
- **Pipeline:** keep the return of `generate_srt(...)`. On `success == False`, log a warning and set `subtitle_path = None` and `subtitle_error = <error string>`, falling back to `"unknown subtitle error"` if the error is empty. On success, `subtitle_error = None`. The job stays successful.
- **UI:** at both consumers, show the download button only if `isinstance(path, str) and os.path.isfile(path)`. Otherwise show `st.caption("📝 Subtitles unavailable")`. Change nothing else in the UI.
- **Tests:** monkeypatch the names *imported into* `core.pipeline` with fakes that write only under `tmp_path`: `cleanup_old_files` (**mandatory** no-op), `extract_audio`, `transcribe_audio`, `predict_category`, `analyze_sentiment`, `extract_keywords`, `generate_srt`, `generate_summary`, and `OUTPUTS_SUBS` set to `tmp_path`.
  1. Happy path: `subtitle_error is None` and `subtitle_path` is a `str`.
  2. `generate_srt` returns `{"success": False, "error": "disk full"}`: the job still succeeds, `subtitle_path is None`, `subtitle_error == "disk full"`, and the transcript is intact.
  3. Error string empty: the fallback message is used.
  4. Invariant: `(subtitle_path is None) == (subtitle_error is not None)` holds in every case.
- **Validation:** `uv run pytest tests/test_pipeline_resilience.py -v`. The UI branch is checked by code review of the diff and manually in V6.

### F3 — Summary failure no longer aborts the job

- **Files:** `core/pipeline.py`, `tests/test_pipeline_resilience.py`.
- **Pipeline:** on `summary_result["success"] == False`, log an error and continue with `summary = "Summary could not be generated."` (the text the summariser already uses for empty input), `summary_domain = "default"` and `summary_error = <error string>` (fallback `"unknown summary error"`). On success, `summary_error = None`.
- **Tests (same fakes as F2):**
  1. Single job, summary fails: the job succeeds with the fallback text, `summary_error` set and `summary_domain == "default"`, with transcript, subtitles, category, sentiment and keywords unchanged from the happy path.
  2. Summary **and** subtitles both fail: the job succeeds, both error keys are set and `subtitle_path is None`.
  3. **Key schema:** in the happy path, the result's keys equal exactly today's 17 keys plus `summary_error` and `subtitle_error`. Today's keys, hard-coded in the test: `success video_name video_path audio_path transcript summary subtitle_path category confidence top_predictions sentiment language duration word_count processing_time keywords summary_domain`. Claude Code verifies this list against the baseline `run_pipeline` source and reports any difference.
  4. **Batch:** `run_batch_from_urls(["u1", "u2", "u3"])` with `core.pipeline.download_video` faked. u1 downloads but its summary fails; u2 is fully normal; u3's download fails with `"404"`. Expected:
     - the batch succeeds;
     - `results` holds u1 then u2, in order;
     - `failed == [{"url": "u3", "error": "404"}]`;
     - u1 has `summary_error` set and the fallback summary;
     - u2 has `summary_error is None` and its normal summary.
  5. **Batch with subtitle failure on u2:** u2 stays in `results` with `subtitle_path is None`.
- **Validation:** `uv run pytest tests/test_pipeline_resilience.py -v`.

### F6 — Chunks never exceed `max_chars`; Bangla "।" recognised; text preserved exactly

- **Files:** `summarization/summarizer.py` (`_chunk_text` only), new `tests/test_text_chunking.py`.
- **Requirements:**
  1. Keep the signature `_chunk_text(text, max_chars=3000) -> list[str]`, and keep today's `"\n"` → `" "` replacement.
  2. Split on `". "` exactly as today, and also on `"। "` (U+0964 + space). Re-append the separator that ended each piece. The last piece keeps today's `". "` suffix (quirk S4, unchanged).
  3. Keep the packing loop unchanged.
  4. Post-pass: split any packed chunk longer than `max_chars` at the last whitespace at or before `max_chars`. Hard-cut at `max_chars` only when the window has no whitespace. Strip whitespace at the new boundaries, and repeat until every chunk is ≤ `max_chars`.
- **Tests**, with today's function copied into the test as `_legacy_chunk_text`:
  1. **Legacy equivalence:** lists are exactly equal on at least six English inputs:
     - empty string;
     - one sentence without a period;
     - text ending in "." (the ".." quirk);
     - text with `\n`;
     - many sentences with `max_chars=50`, forcing several chunks;
     - a sentence that ends exactly at `max_chars`.
  2. **Exact character preservation** for every input, including Bangla, mixed and no-separator text: `re.sub(r"\s+", "", "".join(chunks)) == re.sub(r"\s+", "", text) + "."`. That is, every non-whitespace character comes out once, in order, plus only today's one trailing ".".
  3. **Separator preservation:** `"".join(chunks).count("।") == text.count("।")`.
  4. **Bounds:** every chunk is non-empty, ≤ `max_chars`, and has no leading or trailing whitespace.
  5. **Hard cut:** `"x" * 10000` with `max_chars=3000` gives chunk lengths exactly `[3000, 3000, 3000, 1001]`.
  6. **Word boundaries:** the single sentence `" ".join(["word"] * 2000)` (9,999 characters, no trailing space) is split only between words: every whitespace-split token is `"word"`, except that the final token is `"word."`.
  7. **Bangla packing:** a Bangla text of 20 sentences joined by `"। "`, each about 200 characters, with `max_chars=1000`, gives more than one chunk. Each chunk ends with "।", except the last, which ends with ".".
- **Validation:** `uv run pytest tests/test_text_chunking.py -v`. No model is loaded.

### F4 — Sentiment model pinned to what is cached; truncation enabled (decision A3)

- **Pre-step (read-only, offline variables set):** run `uv run python -c "from transformers import pipeline; p = pipeline('sentiment-analysis'); print(p.model.name_or_path)"`. Record the model id and revision from its "defaulted to `<model>` and revision `<rev>`" message. Confirm that a matching snapshot folder exists under the Hugging Face cache (`$env:HF_HOME\hub`, or `$env:USERPROFILE\.cache\huggingface\hub`). **Stop (G5)** if it cannot load offline.
- **Files:** `config.py`, `nlp/sentiment_analyzer.py`, new `tests/test_sentiment_config.py`.
- **Requirements:**
  - Set `SENTIMENT_MODEL` to the exact id printed, and add `SENTIMENT_MODEL_REVISION` with the exact revision printed.
  - Call `pipeline("sentiment-analysis", model=SENTIMENT_MODEL, revision=SENTIMENT_MODEL_REVISION)`, and score with `model(text[:max_chars], truncation=True)`.
  - Keep `max_chars=1000`, and state in the docstring that only the first 1,000 characters are scored. The return schema is unchanged.
- **Tests:** monkeypatch `transformers.pipeline` with a recorder, calling `_load_sentiment.clear()` before and after. Assert:
  - the task, model and revision arguments;
  - that the scorer received `truncation=True` and ≤ 1,000 characters;
  - the output `{"success": True, "label": …, "score": round(p * 100, 1)}`.
- **Validation:** before and after the change, run offline `uv run python -c "from nlp.sentiment_analyzer import analyze_sentiment as a; print(a('I love this lecture, it was very clear.'))"`. The two outputs must be identical, and the "No model was supplied" warning must be gone after the change.

### F5 — "Technology" mapping made explicit (decision A2)

- **Files:** `summarization/summarizer.py` (`_CATEGORY_TO_DOMAIN` only), new `tests/test_summary_domain.py`.
- **Requirement (A2 = explicit default):** add `"technology": None` with the comment `# intentionally uses _DEFAULT_CONFIG until a tech profile exists`, and change the type hint to `dict[str, str | None]`.
- **Tests:**
  - Every class in the saved classifier (`clf.classes_`) is a key of `_CATEGORY_TO_DOMAIN`.
  - The expected mapping is education→education, entertainment→entertainment, news→news, sports→entertainment, technology→`None`.
  - `_get_config(None) is _DEFAULT_CONFIG`.
- **Validation:** `uv run pytest tests/test_summary_domain.py -v`.

### F7 — Remove dead code in `fetch_available_formats`

- **Files:** `utils/downloader.py`, new `tests/test_downloader_formats.py`.
- **Order:**
  1. Write the test first, with a fake `yt_dlp.YoutubeDL` context manager monkeypatched onto `utils.downloader.yt_dlp`. Its `extract_info` returns fixed formats:
     - heights 360, 720 and 1080, with duplicate heights at different `tbr`;
     - audio-only formats with different `abr`, one of them with `abr=None`.
  2. Assert the exact returned dict, and run the test on the unchanged code: it must pass.
  3. Delete only the first `video_formats = [...]` block.
  4. Rerun: it must pass again. Report both runs.
- **Validation:** `uv run pytest tests/test_downloader_formats.py -v`. No network.

### F8 — Documentation drift (dependency files untouched)

- **Files:** `README.md`, `requirements.txt`.
- **Dependency precondition (read-only):** `Select-String pyproject.toml -Pattern '"jiwer'` must show it under `[project] dependencies`. On 3 Nov it was at line 7, with line 36 in the research group. `Select-String uv.lock -Pattern '^name = "jiwer"'` must match (jiwer 4.0.0 on 3 Nov). Only if **both** hold, add `jiwer` to `requirements.txt` so the compatibility list matches the authoritative files. If either is missing, do not add it; record it as a deferred item instead. `pyproject.toml` and `uv.lock` are never edited.
- **requirements.txt:** replace the line "To regenerate this file exactly: uv export …" with "Hand-maintained list of top-level dependencies; pyproject.toml + uv.lock are authoritative." Do not run `uv export`.
- **README.md:**
  - Fix the project tree (the test lives in `tests/`; add `scripts/` and `tests/fixtures/`).
  - Change "Accurate multilingual transcription support" to "Multilingual transcription via Whisper (quality varies by language; see Known limitations)".
  - Add **Running tests** (`uv run pytest -q`).
  - Add **Known limitations**: downstream NLP is English-only; Bangla transcription with Whisper `base` is unreliable and often written in Latin script (see `research/`); the category classifier was trained on 200 English headlines, with held-out accuracy 0.725 (n = 40; 95% CI 0.57–0.84).
- **Validation:** `git diff --stat HEAD~1` lists only these two files. `git diff --quiet v0.1-baseline -- pyproject.toml uv.lock; $LASTEXITCODE` prints 0.

## 6. Validation runbook

Behaviour is proven unchanged by a strict before/after comparison of *replay* runs. A replay feeds the same captured transcript back in and skips ASR, so it is deterministic. Live runs with real ASR are compared strictly only if two baseline runs show that Whisper is deterministic on this clip. Every command runs with the §1 variables set.

### V0 — Offline preflight (read-only; stop if any line fails)

```
uv --version
uv sync --frozen --offline --dry-run          # expected: nothing to install, remove or update
uv run python -c "import sys; print(sys.executable)"     # expected: ...\ClipSarthi\.venv\Scripts\python.exe
uv run python -c "import whisper, hashlib, os; u = whisper._MODELS['base']; p = os.path.join(os.path.expanduser('~'), '.cache', 'whisper', 'base.pt'); ok = os.path.isfile(p); print(ok, ok and hashlib.sha256(open(p, 'rb').read()).hexdigest() == u.split('/')[-2])"   # expected: True True
uv run python -c "from huggingface_hub import scan_cache_dir; print(sorted(r.repo_id for r in scan_cache_dir().repos))"   # must include sshleifer/distilbart-cnn-12-6 and an SST-2 DistilBERT
uv run python -c "import spacy; spacy.load('en_core_web_sm'); print('spacy ok')"
ffmpeg -version | Select-Object -First 1
```

Notes:

- If the installed uv does not support `sync --dry-run`, report the uv version and stop. Never run a real `uv sync` in this handoff.
- If `XDG_CACHE_HOME` is set, Whisper's cache lives there instead. Report it.

### V1 — Baseline on `main` at `v0.1-baseline`

```
uv run pytest -q                                   # expected: 4 passed (stop if anything fails)
uv run python -m compileall -q app.py config.py core ml nlp subtitle summarization transcription ui utils   # expected: no output
```

Then run the §3.4 diagnostic (expect the sandbox values) and the F4 pre-step with its sentiment sample. Record all outputs.

### V2 — Smoke harness and baseline smoke runs

Before any fix, Claude Code writes two scripts to `%TEMP%\clipsarthi_h01\`. They are never committed. Their full text and SHA-256 hashes go in the report, and the identical files are reused for V5.

**`h01_smoke.py` must:**

1. Take the arguments `--mode live|replay`, `--tag`, `--input <wav>`, `--replay-from <capture.json>` (replay only) and `--root <runs dir>`.
2. Refuse to run if `<root>\<tag>` exists. Create `input`, `audio`, `transcripts`, `subtitles` and `summaries` under it. Copy the input to `<tag>\input\clip.wav`, so `video_name` is `clip` in every run.
3. Put the project root (the working directory) first on `sys.path`, then import `core.pipeline`.
4. **Block the network:** replace `socket.socket.connect` and `socket.create_connection` with functions that record the attempt and raise. Exit with code 2 if anything tried to connect.
5. **Patch the names in `core.pipeline` only:**
   - `cleanup_old_files`: a no-op that counts its calls; expect 6 calls and 0 deletions.
   - `extract_audio`: `functools.partial(original, output_folder=<tag>\audio)`.
   - `generate_summary`: `partial(original, output_folder=<tag>\summaries)`.
   - `OUTPUTS_SUBS`: `Path(<tag>\subtitles)`.
   - `transcribe_audio`: in live mode, wrap the original with `output_folder=<tag>\transcripts` and save its full return value, including `segments`, to `<tag>\capture.json`. In replay mode, return the dict loaded from `--replay-from` and never load Whisper.

   Before patching, check that `run_pipeline` still refers to each of these names. Stop if it does not.
6. **Protect user data:** record a manifest (relative path, size, `mtime_ns`) of the project's `outputs\` and `temp\` before and after the run. Store `user_outputs_untouched` in the result, and exit with code 3 if it is false.
7. Write `<tag>\result.json`: the `run_pipeline` result plus `elapsed_s`, `harness_sha256`, `git_head`, `cleanup_calls` and `connect_attempts`.

**`h01_compare.py` classifies every result field:**

| Class | Fields | Rule |
| --- | --- | --- |
| Content | `success language duration word_count transcript category confidence top_predictions sentiment keywords summary summary_domain video_name` | Compared for equality where a check requires it |
| File paths | `video_path audio_path subtitle_path` | Never compared as strings; their files are verified instead |
| Timing | `processing_time elapsed_s` | Reported only |
| New keys (after only) | `summary_error subtitle_error` | Must exist and be `None` in these runs |

**File checks for every run:**

- The audio file exists and is not empty.
- The SRT exists and parses. Its cue count equals the number of segments in the capture. Cues are numbered 1…n, with start ≤ end and starts non-decreasing. Each cue's text equals its segment's text, stripped.
- `<tag>\summaries\clip_summary.txt` equals `summary`.
- In live runs, `<tag>\transcripts\clip.txt` equals `transcript`.

**Cross-run checks:**

- **C1, ASR determinism:** `before_live1` vs `before_live2`. Equal transcripts and segments (start, end, text) mean "deterministic: yes".
- **C2, strict:** `before_replay` vs `after_replay`. Every Content field is equal, the SRT bytes are equal and the summary file bytes are equal. **Must pass.**
- **C3, live:** `after_live` vs `before_live1`. Strictly equal Content if C1 = yes. If C1 = no, only structural validity is required (`success` is `True`, the transcript is a non-empty `str`, types match), and differences are listed as information.
- **C4, safety (all five runs):** `user_outputs_untouched` is `True`, there were no connect attempts, and `cleanup_calls == 6` with no deletions.
- **C5, after runs:** `summary_error` and `subtitle_error` are `None`, and `subtitle_path` is a `str` whose file exists.

The script exits non-zero if C2, C3 (in its strict case), C4 or C5 fails.

**Baseline runs** (on `main` at `v0.1-baseline`, before branching):

```
$h = "$env:TEMP\clipsarthi_h01"; $in = "research\data\feasibility_samples\cv_bn_000.wav"
uv run python $h\h01_smoke.py --mode live   --tag before_live1  --input $in --root $h\runs
uv run python $h\h01_smoke.py --mode live   --tag before_live2  --input $in --root $h\runs
uv run python $h\h01_smoke.py --mode replay --tag before_replay --input $in --root $h\runs --replay-from $h\runs\before_live1\capture.json
```

The clip's Bangla content quality is irrelevant here. It is an end-to-end fixture.

### V3 — Per fix

Run the fix's own validation command, then `uv run pytest -q`. All tests must pass before the next fix starts.

### V4 — Scope checks on the finished branch

```
git diff --stat v0.1-baseline..fix/h01-correctness
git diff --quiet v0.1-baseline fix/h01-correctness -- pyproject.toml uv.lock models data notebooks research app.py; $LASTEXITCODE   # expected: 0
git log --oneline v0.1-baseline..fix/h01-correctness                    # expected: 8 commits, F1 to F8
git ls-files | Select-String 'h01_|clipsarthi_h01'                      # expected: nothing (harness never committed)
uv run pytest -q                                                        # expected: all passed; report the count
```

### V5 — Smoke runs after the fixes, and the comparison

```
uv run python $h\h01_smoke.py --mode live   --tag after_live   --input $in --root $h\runs
uv run python $h\h01_smoke.py --mode replay --tag after_replay --input $in --root $h\runs --replay-from $h\runs\before_live1\capture.json
uv run python $h\h01_compare.py --runs $h\runs
```

Expected: C2, C4 and C5 pass. C1 is reported as yes or no, and C3 passes under the matching rule. Any C3 difference while C1 = no is reported, not "fixed".

### V6 — Manual UI check (you)

Run `uv run streamlit run app.py`. Process one short local video through the Upload tab, and check that results, subtitles, transcript and summary downloads all work, with no visible change. This step does write to `outputs/` and run the normal cleanup, as everyday use of the app does. Run it only if you accept that.

### Final acceptance (all must hold)

- [ ] Backup verified (2.3), and the G1 review completed (2.5)
- [ ] V0 preflight passed; V1 baseline recorded; no baseline test failed
- [ ] The §3.4 diagnostic matches the sandbox values, or differences are explained
- [ ] Eight commits, one per fix, each passing `uv run pytest -q`
- [ ] `pyproject.toml`, `uv.lock`, `models/`, `data/`, `notebooks/`, `research/` and `app.py` unchanged
- [ ] No download attempted: offline variables were set throughout, the socket guard recorded no attempts, and the HF cache has no new snapshot folders
- [ ] C2, C4 and C5 pass; C3 passes under its rule
- [ ] V6 passes
- [ ] Nothing pushed, and no GitHub repository created

### Rollback

| Scope | Command |
| --- | --- |
| One fix | `git revert <sha>` on the branch |
| All of Phase 1 | `git switch main` then `git branch -D fix/h01-correctness` (`main` stays at `v0.1-baseline`) |
| Phase 0, before any push | `Remove-Item -Recurse -Force .git, .gitignore, .gitattributes` |
| Total | Restore from `C:\WORKS\PROJECTS\ClipSarthi_backup_2026-11-03` (verified in 2.3), keeping your existing `.venv` |
| Smoke artefacts | Delete `%TEMP%\clipsarthi_h01\` (never part of the project) |

## 7. Deferred items and the report back

**Deferred.** Each of these needs its own approved handoff:

- Retraining the classifier inside a pipeline and replacing the pickles
- Segment-level sentiment
- Audio-only downloads and the single `YoutubeDL` call (S7)
- The output-retention policy (S6)
- Guards for the batch video/audio downloads (S8)
- The upload temp path (S5)
- The ".." chunk quirk (S4)
- The post-push clone check, which needs package downloads
- Streamlit decoupling, the model manager, language routing and faster-whisper
- Phase 2 (English evaluation harness) and Phase 3 (quality estimator)

**Report Claude Code returns.** Paste it into Claude Chat for review, then give it to ChatGPT:

```markdown
# Handoff #1 — Implementation report (revision 2)
## Phase 0
- 2.1 state: <outputs>   2.2 inventory + sensitive names: <outputs>
- 2.3 backup: free space, robocopy code, file counts, "Backup verified" line, zip SHA-256
- 2.5 staging list count + (a)-(e) outputs; gitleaks (if present): <result>
- G1: your answers on dataset provenance / notebook outputs / FLEURS text, time approved
- 2.6 baseline commit SHA, tag, `git status --short` count
## Preflight and baseline
- V0: every line's output
- V1: pytest summary, compileall, §3.4 diagnostic (D1-D7), F4 pre-step (model id, revision, sample output)
- V2: harness SHA-256s + full text of h01_smoke.py and h01_compare.py; before_live1 / before_live2 / before_replay result summaries
## Fixes
| Fix | Commit SHA | Files changed | Tests added | Validation output |
|---|---|---|---|---|
| F1 | | | | |
| ... | | | | |
- F2 consumer list from `git grep subtitle_path`
- F3 legacy key list check against baseline source
- F7 test result before and after the deletion
- F8 jiwer precondition result
## Final
- V4 outputs
- V5: C1 (deterministic yes/no), C2, C3, C4, C5 results; compare-script exit code
## Deviations, surprises, open questions
- <anything that differed from this handoff, with the reason>
```
