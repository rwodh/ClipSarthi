# Phase C specification: text normalisation and scoring for M2

Approved by the project owner on 15 November 2026. Two versions:

| Version | Track | Status |
| --- | --- | --- |
| v1.0.0 | Public datasets (SIB-Fleurs, BanglaMUSE) | **Frozen** on 15 November 2026, before P2. See `FREEZE_RECORD.json`. |
| v1.1.0 | Custom dataset | Specified below, **not implemented and not frozen**. Must be frozen before any model runs on custom data. |

Any change after a freeze is a documented amendment made before running models.
The freeze record holds a SHA-256 and a timestamp for the normaliser, the parser,
the FIL list and the alias table.

Section 1 and section 3 are the owner's rules. Section 2 lists the
implementation decisions that the rules leave open; they are part of the v1.0.0
freeze and are marked as the implementer's.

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
- Bangla and English number words, including হাজার, লাখ, কোটি, শো, শত, আড়াই, দেড়, and সাড়ে + n.
- Fused suffixes টা, টি, টায়, টার, জন.

**Step e, unsupported:** years, phone numbers, decimals, ranges, ordinals, percentages and mixed strings.
These are left unchanged and logged, and the count is reported per model. The parser never guesses.
The parser is tested on a numeral test list before the freeze.

**CER.** Primary CER is over code points, computed with jiwer. Grapheme-cluster CER is secondary only.

**BanglaMUSE replication.** The published study (Raihan et al., 2026) used symmetric
normalisation with punctuation removal and no number canonicalisation, WER over
whitespace tokens and CER over grapheme clusters. Its figures therefore correspond to
our **strict view**, with **WER** and the **secondary (grapheme-cluster) CER**. The
replication check compares strict-view WER with the published 0.687 and 0.276.

## 2. v1.0.0 implementation decisions (implementer's, frozen with v1.0.0)

Code: `m2_common.py` (steps a to d, f, g, metrics) and `m2_numparse.py` (step e).
Tests: `tests/test_m2_common.py`, `tests/test_numparse.py`, `tests/numeral_cases.tsv` (134 cases).

1. **Step b direction.** After NFC, ড + ়, ঢ + ় and য + ় are recomposed to the single code points U+09DC, U+09DD and U+09DF. NFC alone always decomposes them. No other nukta sequence is changed.
2. **Step d definition.** Every character in Unicode category P (punctuation) or S (symbol) is replaced by a space, so words separated only by punctuation are not glued together. This covers `।`, all quote marks, apostrophes, hyphens and dashes, brackets, `%`, and currency signs. `don't` therefore becomes `don t`. Combining marks are never changed, so vowel signs stay attached.
3. **Step f scope.** Only Latin-script letters are lowercased.
4. **Step e runs before step d.** The parser must see grouping commas, decimal points, hyphens and percent signs to tell a supported number from an unsupported one. For a supported span the result is the same as the listed order would give. An unsupported span stays as written and then passes through steps d, f and g like any other text, so it is identical in both views.
5. **Output of a converted span.** One token, `NUM:<value>`. Integers are written in ASCII digits without separators. Half values are written with one decimal (`NUM:2.5`). A fused suffix is detached as its own token: `১৪টি`, `১৪ টি` and `চৌদ্দটি` all become `NUM:14 টি`.
6. **Valid grouping.** Western (`1,000`, `1,234,567`) and Indian (`1,00,000`, `12,34,567`) grouping, in one digit script. Anything else with commas is a mixed string.
7. **Number-word tables.** Bangla 0 to 99 from a lookup table with common spelling variants (checked against an independent list); fused hundreds such as পাঁচশো, দুশো, দেড়শো; multipliers শো, শত, হাজার, লাখ, কোটি; English ones, tens, hundred, thousand, lakh, million, crore, billion. Digits may be the coefficient of a multiplier (`১০ লাখ`). লক্ষ is not in the approved list and is not parsed. বার is excluded because it also means "times".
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

10. **Known costs of "never guess".** A quantity from 1000 to 2999 written without a comma is not unified with the same quantity written with a comma or in words. `একটি` becomes two tokens (`NUM:1 টি`) on both sides. `দুই শো` meaning "two shows" would be read as 200; this is applied to both sides alike.
11. **Idempotence.** A token that is already `NUM:<value>` passes through unchanged and is not logged.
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
