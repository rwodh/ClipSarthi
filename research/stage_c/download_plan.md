# Download plan (C1-b part 1: proposal, nothing large downloaded)

Status: **proposal for review.** Every file, size, checksum and URL below is in
[download_manifest.csv](download_manifest.csv) (93 rows; the `action` column says `done`,
`planned`, `skip` or `range-sample`). All local paths are under `research/data/stage_c/`, which
is git-ignored. Data is never committed.

## Safe to approve as written

| Source | What | Bytes | Where from | Checksum source |
|---|---|---:|---|---|
| News Category | `data.json`, JSON lines, 209,527 rows | 87,295,572 | [HF mirror `heegyu/news-category-dataset`](https://huggingface.co/datasets/heegyu/news-category-dataset/resolve/main/data.json) | sha256 `2cfc51fa...a065` (HF LFS oid; the file's ETag matches) |
| Potrika raw, mapped categories | 45 CSV files, skipping the two over 100 MB | 886,939,721 | Mendeley public files (URLs in the manifest) | per-file sha256 in the [Mendeley record](https://data.mendeley.com/public-api/datasets/v362rp78dc) (`files[].content_details.sha256_hash`) |
| BNAD | range-block sample, see below | about 1.9-2.0 GB read, about 0.14 GB kept | Zenodo `11111869` | md5 per file in the [Zenodo record](https://zenodo.org/api/records/11111869); verifies only a full-file stream |
| MN-DS | already on disk (+ `LICENSE_DATA.txt`, 297 B) | 47,598,602 (+297) | Zenodo `7394851` | md5 `cffbf48a...4067` matches the Zenodo record |
| SIB-200 | already on disk (en, bn: 3 splits + labels) | 504,364 | Hub `Davlan/sib200` | git blob SHA-1 = Hub `oid` (all six verified) |

Nothing in this plan has been downloaded beyond what is already on disk (last two rows). The
limit of 100 MB per download was respected: the biggest saved file is MN-DS (47.6 MB).

## Per source

### News Category Dataset (en)

- **File:** `data.json`, 87,295,572 bytes. The size is identical to the author's Kaggle record
  (`totalBytes` 87,295,572), so it is the same file. The Kaggle download needs a credential,
  so the Hub mirror is used. The licence and the author's record are cited in `sources.md`.
- **Local path:** `research/data/stage_c/news_category/data.json`
- **Memory:** read it line by line (`for line in open(...)`; one JSON object per line). Never
  `json.load` the file. Peak memory is a single line.
- **Subset:** none. 87 MB is small. Only the `category` column was read so far, through
  HTTP range requests on the Hub's parquet conversion (37.3 MB transferred, kept in memory,
  not saved), to get the 42-label list and counts.

### Potrika (bn)

- **Use the raw set only.** The `*_40k.csv` "balanced" folder (8 files, 1,306,356,990 bytes) is
  made by NLP augmentation, back-translating through the Google Translate API (paper section 3.3),
  so it is synthetic text. It is skipped.
- **Raw set:** 63 CSV files, 2,976,200,765 bytes, one directory per category. File names carry
  the category and the newspaper (e.g. `jugantor_2018_2020_sports_text.csv`).

| Raw category | Files | Bytes | Plan |
|---|---:|---:|---|
| national | 8 | 1,417,692,470 | skip (DROP, keyword-review only) |
| sports | 8 | 462,613,202 | download 6 of 8: skip Inqilab (129,338,088) and Kaler Kontho (101,504,497), both over 100 MB; 231,770,617 B remain |
| worldnews (International) | 8 | 440,725,989 | skip (DROP, keyword-review only) |
| economy | 8 | 190,539,857 | download |
| politics | 8 | 136,863,748 | download |
| education | 8 | 124,005,617 | download |
| entertainment | 7 | 123,324,402 | download |
| science and technology | 8 | 80,435,480 | download |

  Planned total 886,939,721 bytes (45 files). If the owner later approves a keyword rule for
  National or International, fetch those 16 files (1.858 GB) then.
- **Where from:** `https://data.mendeley.com/public-files/datasets/v362rp78dc/files/<id>/file_downloaded`
  (`id` per file in the manifest; HTTP Range works, verified with a 206 reply). Mendeley rejects
  Python's default client name with 403; send an ordinary client User-Agent.
- **Local path:** `research/data/stage_c/potrika/raw/<file>`
- **Checksums:** verify every file against its sha256 from the Mendeley record before use.
- **Memory:** use the `csv` module row by row (rows hold long quoted articles; raise
  `csv.field_size_limit`; the longest article is about 8,000 words). Never `pd.read_csv` a whole file
  without `chunksize`; the biggest planned file is 76.9 MB, so one file at a time is also fine.
- **Subset:** none needed. The per-category cap (2,000-5,000 rows) is applied after reading.
- **Category spellings** (read from the data): `National`, `International`, `Sports`,
  `Entertainment`, `Economy`, `Education`, `Politics`, `Science_Technology`.

### BNAD (bn): cannot be fetched whole; sample by byte range

- **Files:** 9 JSON-lines files, one per news site, 16,650,268,203 bytes in all (largest
  `ittefaq.jsonl`, 4,342,335,443). Keys per line: `Title`, `Category`, `Time`, `Content`, `Tags`.
  `Category` is the site's own section name, not a unified label. `category.txt` (3,402 B, on disk)
  maps the sections of only 5 of the 9 sites. For Samakal the `Category` was null in all 203
  sampled articles.
- **Where from:** `https://zenodo.org/api/records/11111869/files/<name>/content` (HTTP Range
  works, verified). md5 of each file is in the manifest.
- **Local path:** `research/data/stage_c/bnad/` (only `category.txt` today).
- **Why not the whole thing:** 16.7 GB for a source that supplies 10 of the 16 topics, 7 of them
  common enough to sample and 3 rare (`crime_law`, `health`, `religion`).

**Method A: random-block sampling (no full download).** Read K blocks of about 400 KB at seeded
random byte offsets per file with Range requests, drop the cut first and last line of each
block, parse the lines, keep those whose first `Category` component maps to a wanted topic.
[`bnad_section_sample.py`](bnad_section_sample.py) implements it (21.6 MB for the whole dataset;
the run is reproducible: the second run matched the first exactly). Measured on that sample, the
bytes of reading needed to collect Q = 3,000 articles of a topic, with every topic collected in the
same pass:

| Topic | Estimated articles in BNAD | Sample n | Range-read volume for Q = 3,000 |
|---|---:|---:|---|
| sports | ~254,500 | 288 | 0.20 GB |
| arts_entertainment | ~86,200 | 118 | 0.58 GB |
| economy | ~78,700 | 101 | 0.64 GB |
| politics | ~73,200 | 109 | 0.68 GB |
| science_technology | ~37,500 | 26 | 1.33 GB |
| education_careers | ~27,200 | 28 | 1.83 GB |
| lifestyle_leisure | ~25,300 | 18 | 1.97 GB |
| crime_law | ~5,700 | 6 | 8.7 GB (all of it lives in `BanglaTribune`) |
| health | ~5,200 | 13 | 9.7 GB (four sites) |
| religion | ~1,700 | 4 | cannot reach 3,000: the whole dataset holds about 1,700 |

One pass of about **1.9-2.0 GB of range reads** therefore gives at least 3,000 articles for each of
the seven common topics, and keeps about 21,000 articles (7 topics x 3,000; about 0.14 GB at 6,851 bytes per
article) on disk. For a quota of 1,000 instead of 3,000 it is about a third of that.

**Method B: targeted file scans for the rare topics** (stream the file, keep only matching lines,
store nothing else): `crime_law` lives in `BanglaTribune` (2.2 GB); `religion` in `DailyInqilab`
(0.97 GB); `health` in `ittefaq`, `AjkerPatrika`, `ManabZamin` and `ekattorTv` (7.0 GB). Total transfer
for crime, religion and health: **10.2 GB** (5.9 GB if ittefaq is skipped). Disk use is the few
thousand matching articles only.

**Method C: one full streaming pass** over all nine files, 16.65 GB of transfer, no whole file kept.
It is the only way to get the **complete** list of section names, **exact** per-section counts, and
an md5 check of each file. Time is size divided by throughput: about 28 minutes at 10 MB/s, about
2.3 hours at 2 MB/s.

**What sampling cannot do:** exact counts; sections that the 3,169 sampled articles never showed (the
mapping lists 77 section labels; the true number is higher, especially for AjkerPatrika,
BanglaTribune and DailyInqilab, which have no `category.txt` rows); and the health, crime and
religion estimates, which rest on 13, 6 and 4 sampled articles.

**Recommendation:** run Method A now for the seven common topics; decide on B or C once the
section inventory matters for the rare topics. This is the owner's call.

### MN-DS (en)

- **File:** `MN-DS-news-classification.csv`, 47,598,602 bytes, **already on disk**, md5 matches
  Zenodo. `LICENSE_DATA.txt` (297 B) is planned: read it before the data is used.
- **From:** `https://zenodo.org/records/7394851/files/...?download=1`
- **Local path:** `research/data/stage_c/mnds/`
- **Memory:** `pandas.read_csv(..., usecols=[...])` is fine at this size (about 100-200 MB in memory).
  Read only the columns needed (`data_id`, `content`, `category_level_1`, `category_level_2`).

### SIB-200 (en, bn; evaluation only)

- **Files:** `data/<lang>/{train,dev,test}.tsv` and `labels.txt` for `eng_Latn` and `ben_Beng`,
  504,364 bytes in all, **already on disk**. Verified against the Hub's git blob hashes.
- **Local path:** `research/data/stage_c/sib200/<lang>/`

## Totals

| Scenario | Bytes on disk | Bytes transferred |
|---|---:|---:|
| Already on disk now | 48,106,368 (MN-DS 47,598,602 + SIB-200 504,364 + `category.txt` 3,402) | done |
| **Proposed** (News Category + Potrika mapped, raw + BNAD Method A + the above) | about 1.2 GB (87.3 MB + 887 MB + 0.14 GB + 48 MB) | about 2.9 GB (87.3 MB + 887 MB + about 1.9 GB) |
| Proposed + BNAD Method B for rare topics | about 1.2 GB | about 13 GB |
| Everything, including BNAD whole on disk and all raw Potrika | about 19.8 GB | about 19.7 GB |

This machine has 83 GB free on `C:`, so even the last row fits on disk; it is not recommended.

## RAM (8 GB laptop; Windows reports 7.2 GB usable)

- Never load a whole file. All readers stream: JSON lines line by line; Potrika through the `csv`
  module (or `pandas` with `chunksize`); BNAD blocks of 400 KB; MN-DS and SIB-200 are small enough
  for `pandas` with `usecols`.
- Peak memory is a few hundred MB for any step above. Embedding and training stay on Kaggle,
  per the standing M2 constraint; this step only needs the laptop to read, filter and save.

## Already read or transferred in this step (transient, not saved)

| What | Transferred |
|---|---:|
| News Category `category` column from the Hub parquet (range reads) | 37.3 MB |
| BNAD random blocks, 2 runs (first scratch run, then the committed script) | 2 x 21.6 MB |
| BNAD head (120 KB), Potrika heads (8 x 80 KB + 4 small), one 237 KB Potrika file | about 1 MB |

Saved this step: the SIB-200 files (504,364 bytes) and the BNAD `category.txt` (3,402 bytes) only.
Only counts and section names derived from the reads were kept (`evidence/bnad_section_sample.json`,
`source_counts.csv`); no article text was written anywhere under `research/stage_c/`.

## Part 2 results (2026-11-27)

| Source | Result |
|---|---|
| News Category | `data.json`, 87,295,572 B, sha256 matches the manifest |
| Potrika raw | 45 files, 886,939,721 B, every sha256 matches the Mendeley record |
| MN-DS | `LICENSE_DATA.txt` fetched; the 47.6 MB CSV re-verified (md5) |
| SIB-200 | 8 files re-verified (git blob SHA-1) |
| BNAD method A | **1,184 of 8,322 blocks (2,368 MB, 14.2% of the corpus bytes)** read; stopped at the quota: every common topic has at least 3,000 mapped articles. 322,073 articles seen, 73,441 saved (mapped or not yet mapped). Final per-topic counts in the saved lines at the stop: sports 25,489, arts_entertainment 15,268, economy 9,703, politics 7,171, education_careers 4,972, science_technology 3,707, lifestyle_leisure 3,015; rare topics came along: health 1,046, crime_law 643, religion 104 (before the section names found late were mapped) |

`download_verification.csv` holds one row per verified file (56 rows, all `ok`). On disk now:
Potrika 846 MB, BNAD 359 MB (`sample_lines.jsonl`), the pool 283 MB, News Category 84 MB, MN-DS 46 MB,
SIB-200 0.5 MB (all git-ignored). The proposed totals were about 1.2 GB on disk and 2.9 GB transferred;
actual: about 1.6 GB on disk and about 3.4 GB transferred (BNAD needed 2.4 GB of reads because
`lifestyle_leisure` and `science_technology` were slower to reach the quota than the first estimate).

## Part 2: what was run (2026-11-27)

Scripts: [`fetch_sources.py`](fetch_sources.py) (News Category, Potrika, MN-DS licence text; verifies
every checksum against the manifest and stops on a mismatch; result in
[`download_verification.csv`](download_verification.csv)) and
[`bnad_method_a.py`](bnad_method_a.py) (BNAD method A). Then [`build_pool.py`](build_pool.py).

- **Bandwidth.** The connection delivered about 1 MB/s in total, and four parallel Mendeley streams
  starved new connections to other hosts (a second host got about 1 KB/s while they ran). The
  downloads were therefore run one host after another. Hub and Zenodo connections reset now and then
  (`IncompleteRead`, WinError 10054); every request retries.
- **Python.** Run with `.venv/Scripts/python.exe -I`, not `uv run`: `uv run` re-syncs the environment
  and failed trying to fetch a wheel over the saturated link.
- **Retries and resume.** Hub and Zenodo connections were cut often (`IncompleteRead`, resets). The
  downloader now resumes a `.part` file with a Range request instead of restarting, and BNAD retries a
  block up to 30 times. The first BNAD attempt stopped after 6 failed retries on one block; its
  checkpoint made the resume lossless.
- **BNAD method A parameters:** 2 MB blocks (2,000,000 bytes) in one seeded order (seed 20261127)
  across all nine files, 16 blocks per batch with 4 threads, stop when each of the seven common topics
  (sports, arts_entertainment, economy, politics, science_technology, education_careers,
  lifestyle_leisure) has at least 3,000 mapped articles. Saved: mapped articles and articles whose
  section is not in the mapping yet. Dropped sections are only counted.

## Part 3: BNAD method B results (2026-11-27)

Script: [`bnad_method_b.py`](bnad_method_b.py). Owner-approved scan for `health`, `crime_law` and `religion`,
without `ittefaq`. Five site files streamed whole, **5.86 GB**: BanglaTribune, DailyInqilab, AjkerPatrika,
ManabZamin, ekattorTv. Fetched in 8 MB range segments but consumed in order; the md5 of each whole file was
computed on the scanned bytes and **matches the Zenodo record for all five** (`evidence/bnad_method_b_sections.json`
has the md5, per-section counts and no text). Only mapped articles of the three topics were kept (8,423 new;
1,610 more were already in the method A sample and were not duplicated, matched by file and byte offset).
The three finished files survive an interruption; an unfinished file restarts from byte 0.

| File | Articles scanned | New kept | Already in A |
|---|---:|---:|---:|
| BanglaTribune | 216,077 | 4,376 | 715 |
| DailyInqilab | 84,823 | 1,388 | 206 |
| AjkerPatrika | 179,884 | 1,412 | 215 |
| ManabZamin | 102,163 | 615 | 117 |
| ekattorTv | 67,392 | 632 | 90 |

Not scanned: `ittefaq` (4.3 GB), and `JanaKantha` (3.5 GB), which also carries the health section
`স্বাস্থ্য` (409 articles in the method A sample) but was not in the approved list. So health is complete for
the five scanned sites and a random sample for ittefaq and JanaKantha; crime_law and religion are complete
for the sites where they were found, but other sites may hold sections that are not in the mapping. All
method B articles are every mapped article of those sections, not a random sample, so BNAD proportions of
these three topics are not comparable with the other topics.
