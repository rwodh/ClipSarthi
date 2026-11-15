# BanglaMUSE repair log

Source: "A Multimodal Bangla Text–Audio Dataset for Sentiment Analysis", Mendeley Data `5yb4jjzrx3` v1, CC BY 4.0.
Archive: `Multimodal Dataset.zip`, 424,682,325 bytes, SHA-256 `8d7ed63385ad1458f45078d10c1145e9a78221d92b98728a198123764477fee6` (matches the hash Mendeley publishes).

Every decision below is made by a rule on file names and file bytes in `research/m2/freeze.py` (`repair_banglamuse`). Nothing was decided by listening. The per-file result is in `banglamuse_file_actions.csv` (4,735 rows, one per audio file in the archive).

## Result

| | Count |
| --- | --- |
| Audio files delivered | 4,735 |
| Kept | 3,996 |
| Dropped as byte-identical copies | 737 |
| Excluded as ambiguous | 2 |
| Nominal recordings (1,000 sentences × 4 speakers) | 4,000 |
| Missing from the delivery | 2 |

Kept recordings per speaker: f1 1,000, f2 1,000, m1 998, m2 998. Total 4.08 hours.
These totals equal the ones reported by Raihan et al. (2026) for the same archive: 3,996 usable recordings, 4.08 hours, 998 sentence groups.

## Why the m1 folder holds 1,735 files

The folder holds 998 distinct recordings and 737 extra copies of some of them.

- 736 copies carry an operating-system duplicate suffix: `0004_m1(1).mp3`, `0004_m1(2).mp3`, and so on, up to `(4)`.
- 1 copy has a five-digit identifier: `00100_m1.mp3`, identical to `0100_m1.mp3`.
- Every copy has the same SHA-256 as the plain-named file of the same sentence, so dropping the copies loses no audio.
- The copies cover sentences 3 to 300 only (297 sentences; sentence 174 is absent). Per sentence there are 1 to 4 extra copies: 1 sentence has one, 199 have two, 50 have three, 47 have four.
- No other speaker folder contains copies.

998 + 737 = 1,735.

## Rules applied

1. **Identifiers are read as integers.** `590_m2.mp3`, `0590_m2.mp3` and `00590_m2.mp3` all mean sentence 590. Four m2 files (`590`, `591`, `810`, `895`) are unpadded and are kept.
2. **Identical copies are dropped.** Within one sentence and speaker, files with the same SHA-256 are one recording. The plain name is kept; the rest are logged as `drop_duplicate_copy`.
3. **Same audio under two sentences is excluded.** `0225_m2.mp3` and `0226_m2.mp3` are byte-identical, but sentences 225 and 226 have different text. The file cannot belong to both, and there is no objective way to choose, so both are excluded (`exclude_ambiguous`).
4. **Different audio under one sentence and speaker would be excluded** (`exclude_slot_conflict`). This did not occur.
5. **Audio is decoded by content, not by extension.** 244 files are Ogg/Opus at 16 kHz; 242 of them are named `.mp3`. All 244 belong to speaker f1 and lie between sentences 726 and 996.

## Missing recordings

`0174_m1` and `0942_m1` are not in the archive under any name.

## Spreadsheet (`Text_folder.xlsx`)

- 1,000 sentences, `si_0001` to `si_1000`, 500 positive and 500 negative. Text and labels had stray leading and trailing whitespace, which is trimmed.
- 27 blank rows are ignored.
- 8 rows carry a note in a fourth column ("changed"): sentences 978, 979, 988, 989, 990, 991, 996, 997. The dataset authors do not explain the note. The text is used as delivered; these 8 sentences (32 recordings) are worth a look if a spot-check finds audio that does not match the text.

## Sentence groups

Two pairs of sentences contain exactly the same words in a different order and are merged into one group each, so that they can never sit in different folds: `muse_s0023` with `muse_s0176`, and `muse_s0545` with `muse_s0546`. This gives 998 groups from 1,000 sentences.

58 further pairs share at least 70% of their words (13 of them with opposite labels). They are listed in `leakage_check.json` and are not merged, which is the same policy as the published study.

## Recording conditions differ by speaker

| Speaker | Kept | Format of kept files |
| --- | --- | --- |
| f1 | 1,000 | mixed: MP3 48 kHz, MP3 44.1 kHz, and 244 Ogg/Opus 16 kHz |
| f2 | 1,000 | MP3 48 kHz, stereo |
| m1 | 998 | MP3 44.1 kHz, mono |
| m2 | 998 | MP3 44.1 kHz, mono |

All audio is converted to 16 kHz mono before ASR. The differences matter for interpretation: ASR error rates may differ by speaker for reasons of codec and bandwidth as well as voice, so WER should also be reported per speaker.
