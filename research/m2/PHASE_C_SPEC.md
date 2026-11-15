# Phase C specification: text normalisation and scoring for M2

Approved by the project owner on 15 November 2026. Versions:

| Version | Track | Status |
| --- | --- | --- |
| v1.0.0 | Public datasets (SIB-Fleurs, BanglaMUSE) | Frozen on 15 November 2026; **replaced by v1.0.1** (amendment 1) the same day, before any model run. |
| v1.0.1 | Public datasets | Frozen the same day; **replaced by v1.0.2** (amendment 2), before any model run. |
| v1.0.2 | Public datasets | **Frozen, in force.** v1.0.0 plus amendments 1 and 2 (sections 1a and 1b). See `FREEZE_RECORD.json`. |
| v1.1.0 | Custom dataset | Specified below, **not implemented and not frozen**. Must be frozen before any model runs on custom data. |

Any change after a freeze is a documented amendment made before running models.
The freeze record holds a SHA-256 and a timestamp for the normaliser, the parser,
the FIL list and the alias table; a replaced version stays in its `amendments` list.

Sections 1, 1a, 1b and 3 are the owner's rules. Section 2 lists the
implementation decisions that the rules leave open; they are part of the freeze
and are marked as the implementer's.

## 1. v1.0.0 rules (public track)

Applied identically to references and hypotheses, in this order:

| Step | Rule |
| --- | --- |
| a | Unicode NFC |
| b | Consistent nukta composition (ড় ঢ় য়) |
| c | Remove ZWJ and ZWNJ |
| d | Strip punctuation, including `।`, quotes and hyphens |
| e | NUM canonicalisation (**primary view only**): number spans become `NUM:<value>` through a frozen lookup-table parser |
| f | Lowercase Latin |
| g | Collapse whitespace |

**Views.** Primary = a to g. Strict = the same without e (and, in v1.1.0, without aliases).
Both views are reported for the public track.

**Step e, supported:**
- Bangla or ASCII digits with valid grouping commas.
- Bangla and English number words, including হাজার, লাখ, কোটি, শো, শত, আড়াই, দেড়, and সাড়ে + n (and, from v1.0.2, লক্ষ as a spelling of লাখ).
- Fused suffixes টা, টি, টায়, টার, জন.

**Step e, unsupported:** years, phone numbers, decimals, ranges, ordinals, percentages and mixed strings.
These are left unchanged and logged, and the count is reported per model. The parser never guesses.
The parser is tested on a numeral test list before the freeze.

**CER.** Primary CER is over code points, computed with jiwer. Grapheme-cluster CER is secondary only.

**BanglaMUSE replication.** The published study (Raihan et al., 2026) used symmetric
normalisation with punctuation removal and no number canonicalisation, WER over
whitespace tokens and CER over grapheme clusters. Its figures therefore correspond to
our **strict view**, with **WER** and the **secondary (grapheme-cluster) CER**. The
replication check compares strict-view WER (published 0.687 and 0.276, tolerance
±0.05) and strict-view grapheme CER with the paper. Everywhere else, code-point CER
stays the main CER figure (confirmed by the owner on 15 November 2026).

## 1a. Amendment 1: v1.0.1 (owner's decisions, 15 November 2026, before any model run)

Reviewing the implementation decisions of v1.0.0, the owner accepted decisions 1, 3
and 5 of the review list (step e before d; the 1000–2999 year band; নয় alone and
লক্ষ not converted) and amended two:

| Item | v1.0.0 | v1.0.1 |
| --- | --- | --- |
| Apostrophes (step d) | Became a space, like all punctuation (`don't` → `don t`) | **Deleted, the two sides join** (`don't` → `dont`, `দু'টি` → `দুটি`). All other punctuation still becomes a space. |
| Fused counting suffix (step e) | Detached as its own token (`১৪টি` → `NUM:14 টি`) | **Kept in the same token**, `NUM:<value>\|<suffix>` (`১৪টি` → `NUM:14\|টি`), so the number of words does not change |
| নয় and লক্ষ | Not converted | Still not converted; their standalone occurrences in the references are **counted and logged** (`research/outputs/m2/p1/number_audit.json`) |

Effect on the references (distinct sentences, `number_audit.json`): SIB-Fleurs
converted spans 528 → 531 and clean subset 128 → 129, because `দু'জন` and `দু'টি`
now parse; unchanged spans stay 189, with two moving from `mixed_string` to
`ordinal` (`5'ই`, `20'ই`). BanglaMUSE is unchanged (35 converted, 0 unchanged).
Standalone নয়: 24 in SIB-Fleurs (12 in the clean subset), 22 meaning "is not" and
2 meaning nine. Standalone লক্ষ: 3 in SIB-Fleurs (2 in the clean subset), all
meaning lakh. None of either in BanglaMUSE.

## 1b. Amendment 2: v1.0.2 (owner's decision, 15 November 2026, before any model run)

The owner approved parsing **লক্ষ as lakh**, only after a number and by the same rule
as লাখ, and kept **নয় unchanged**. Rule: লক্ষ is a multiplier of 100,000 in the
number-word table. `কুড়ি লক্ষ`, `৫ লক্ষ` and `সাড়ে তিন লক্ষ` convert, and give the
same token as the same phrase with লাখ. On its own, as in `লক্ষ করা` ("to notice")
or `লক্ষ করুন`, it stays as written and is logged as `bare_multiplier`, exactly as a
bare লাখ is. লক্ষ্য ("aim") is a different word and is not touched. Words that follow
a number are handled by the grammar of decision 8 (a run with no single reading is
left unchanged and logged).

Effect on the references (`number_audit.json`): SIB-Fleurs converted spans stay 531
(`কুড়ি` was already converted by itself; `কুড়ি লক্ষ` is now one span, `NUM:2000000`);
unchanged spans 189 → 190, the new one being `লক্ষ লক্ষ` (`bare_multiplier`
13 → 14); clean subset 51 → 52 unchanged. BanglaMUSE is unchanged. Gold-gate
predictions are identical to v1.0.1 (0 of 10,129 differ for either classifier), because
the classifiers read the strict view, which does not use the number parser.

## 2. Implementation decisions (implementer's, frozen with v1.0.0, updated by amendments 1 and 2)

Code: `m2_common.py` (steps a to d, f, g, metrics) and `m2_numparse.py` (step e).
Tests: `tests/test_m2_common.py`, `tests/test_numparse.py`, `tests/numeral_cases.tsv` (152 cases).

1. **Step b direction.** After NFC, ড + ়, ঢ + ় and য + ় are recomposed to the single code points U+09DC, U+09DD and U+09DF. NFC alone always decomposes them. No other nukta sequence is changed.
2. **Step d definition (v1.0.1).** Apostrophes are deleted: U+0027 `'`, U+2019 `’` (the usual typographic apostrophe) and U+02BC `ʼ`. Every other character in Unicode category P (punctuation) or S (symbol) is replaced by a space, so words separated only by punctuation are not glued together. This covers `।`, all other quote marks (including U+2018 `‘`), hyphens and dashes, brackets, `%`, and currency signs. Combining marks are never changed, so vowel signs stay attached. Because U+2019 is also a closing quote, a closing quote written with no space before the next word joins the two words; this is applied to both sides alike.
   *Placement.* An apostrophe inside a word (letters on both sides, or a digit and a letter) is deleted before step e, so `দু'টি` is parsed like `দুটি` and `5'ই` is recognised as an ordinal. An apostrophe between two digits (`5'10`) is left for step d, so the parser sees it and logs a mixed string instead of reading `510`. The final text is the same as deleting every apostrophe in step d.
3. **Step f scope.** Only Latin-script letters are lowercased.
4. **Step e runs before step d.** The parser must see grouping commas, decimal points, hyphens and percent signs to tell a supported number from an unsupported one. For a supported span the result is the same as the listed order would give. An unsupported span stays as written and then passes through steps d, f and g like any other text, so it is identical in both views.
5. **Output of a converted span (v1.0.1).** One token, `NUM:<value>`. Integers are written in ASCII digits without separators. Half values are written with one decimal (`NUM:2.5`). A fused suffix stays in the token after a vertical bar: `১৪টি` and `চৌদ্দটি` both become `NUM:14|টি`. A suffix written as a separate word stays a separate word: `১৪ টি` becomes `NUM:14 টি`. Fused versus spaced is therefore a word-boundary difference, scored as an error in both views. A number written as several words (`দুই হাজার`) still becomes one token, which is what step e is for.
6. **Valid grouping.** Western (`1,000`, `1,234,567`) and Indian (`1,00,000`, `12,34,567`) grouping, in one digit script. Anything else with commas is a mixed string.
7. **Number-word tables.** Bangla 0 to 99 from a lookup table with common spelling variants (checked against an independent list); fused hundreds such as পাঁচশো, দুশো, দেড়শো; multipliers শো, শত, হাজার, লাখ, লক্ষ (v1.0.2), কোটি; English ones, tens, hundred, thousand, lakh, million, crore, billion. Digits may be the coefficient of a multiplier (`১০ লাখ`). বার is excluded because it also means "times".
8. **Grammar.** A run of number words is converted only if it has exactly one reading with strictly decreasing magnitudes. Punctuation between two tokens ends a run.
9. **How each unsupported class is recognised:**

| Logged reason | Rule |
| --- | --- |
| `year_like` | A bare four-digit number from 1000 to 2999 with no comma |
| `year` | Any number followed by সাল, সালে, সালের, খ্রিস্টাব্দ, বঙ্গাব্দ (and listed forms), or preceded by সাল, সন, খ্রিস্টপূর্ব |
| `phone_or_code` | Seven or more digits with no comma, or a leading zero |
| `decimal` | Digits with a decimal point, or number words joined by দশমিক, পয়েন্ট or "point" |
| `range` | Two numbers joined by a hyphen or dash |
| `ordinal` | Digits with an ordinal ending (ম, য়, র্থ, ষ্ঠ, ই, শে, লা, রা, ঠা, তম, st, nd, rd, th) |
| `percentage` | A number followed by `%`, শতাংশ, পার্সেন্ট or "percent" |
| `mixed_string` | Any other token that contains a digit (letters and digits, both digit scripts, times, dates, invalid grouping) |
| `fraction_word` | A number preceded by সোয়া or পৌনে |
| `ambiguous_word` | নয় standing alone (it also means "is not") |
| `bare_multiplier` | হাজার, লাখ, কোটি, শো, শত, hundred, and so on, with no number before it |
| `mixed_language` | Bangla and English number words in one run |
| `unparsable_sequence` | A run with no single reading (`দুই তিন জন`, `nineteen seventy one`) |

10. **Known costs of "never guess".** A quantity from 1000 to 2999 written without a comma is not unified with the same quantity written with a comma or in words. `একটি` becomes `NUM:1|টি` on both sides. `দুই শো` meaning "two shows" would be read as 200; this is applied to both sides alike. নয় meaning nine is left as a word (count in `number_audit.json`). A bare লক্ষ ("to notice") is logged as `bare_multiplier` like a bare লাখ, which makes the unchanged-span count slightly higher than a count of real numbers.
11. **Idempotence.** A token that is already `NUM:<value>` or `NUM:<value>|<suffix>` passes through unchanged and is not logged.
12. **CER details.** Both CERs count the space between words as one unit. WER is pooled: total errors divided by total reference tokens.

## 3. v1.1.0 rules (custom track; to be implemented and frozen later)

- **Markup syntax** `[[TAG|content]]`, parsed and stripped **before** all other steps.
  - `[[fil|x]]`: the primary view removes tag and content if `x` is in the FIL list; the verbatim view keeps `x` as a token.
  - `[[frag|x]]` and `[[noise]]`: removed in all views.
  - `[[unc]]`: the clip is excluded from primary WER and CER (it stays stored); a secondary report scores it with the span removed.
- **FIL list:** আ, আঁ, উম, উমম. Exact standalone tokens only, removed on both references and hypotheses, in the primary view only. Never strip এ, ইয়ে, মানে. The list is extended only for documented annotation needs, never from model output.
- **Alias table** (primary view only): approved Bangla and Latin variants of listed loanwords, built from the references before any ASR run. Nothing is added after seeing model output.
- **Named entities** live in the `ne_tokens` metadata column. Brand and app names are in Latin.
- Strict view: without step e and without aliases.

v1.1.0 cannot be frozen yet: the alias table is built from the custom-dataset references, which are not complete.
