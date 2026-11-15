# M2 text normaliser specification

Version: `0.1.0-draft`. Spec hash: `9090530f9491746ee95a0406e4359fd465ae4993042bc53cba4ab0b31a7cca52`.
Code: `research/m2/m2_common.py`. Tests: `research/m2/tests/test_m2_common.py`.

**Status: draft, not frozen.** The approved Phase C document was not available
when this was written (it is not in the repository or the materials folder). The
structure below follows the one-line summary of Phase C: primary WER uses number
canonicalisation and aliases, strict WER uses neither, and filler tags are
removed by exact token match. The items under "Open items" must be filled from
the Phase C text before the version becomes `1.0.0`.

## Why a new normaliser

- The benchmark harness (`research/eval/metrics.py`) uses Whisper's
  `EnglishTextNormalizer`, which is English-only.
- Whisper's `BasicTextNormalizer` replaces every combining mark with a space.
  Bangla vowel signs are combining marks, so `আমি বাংলায় কথা বলি` (4 words)
  becomes 6 fragments. It must not be used for Bangla.

## Rules

The same function is applied to the reference and to the hypothesis.

| Step | Rule | strict | primary |
| --- | --- | --- | --- |
| 1 | Unicode NFC | yes | yes |
| 2 | Remove filler tags: a whitespace-separated token is dropped only if the whole token equals a tag in `fil_tokens` (case-insensitive) | yes | yes |
| 3 | Number canonicalisation: Bangla digits to ASCII digits; thousands separators removed (`1,000` to `1000`); a decimal point between digits is kept (`2.5`) | no | yes |
| 4 | Lowercase (affects Latin only) | yes | yes |
| 5 | Delete apostrophes (`'`, `’`, `‘`, `ʼ`) and format characters (ZWJ, ZWNJ, BOM, soft hyphen) | yes | yes |
| 6 | Replace punctuation, symbols, separators and control characters with a space. This includes the danda `।`. Combining marks are never changed. | yes | yes |
| 7 | Collapse whitespace and trim | yes | yes |
| 8 | Aliases: a token that equals a key in `aliases` is replaced by its value | no | yes |
| 9 | Unicode NFC again | yes | yes |

Consequences worth knowing:

- In `strict`, `2.5` becomes `2 5` and `1,000` becomes `1 000`, because step 3 does not run and step 6 treats `.` and `,` as punctuation.
- `য়`, `ড়`, `ঢ়` and the two-part vowel signs compare equal in their precomposed and decomposed forms (step 1).
- A tag glued to other text (`x[FIL]y`) is not a tag; it is ordinary text.

## Metrics

- **WER**: edit distance over whitespace tokens, pooled (total errors divided by total reference tokens), with substitutions, deletions and insertions reported separately.
- **CER**: edit distance over extended grapheme clusters, pooled. The space between words counts as one unit. One visual unit such as `ক্ষ` or `কি` is one unit, so `কি` against `কী` is one error out of one, not one out of two.
- **Primary and strict** are always reported together. The gap between them shows how much of the error rate comes from number formatting and aliases.
- **Script share**: the share of letters (with their marks) in the Bengali block, in Latin, and in any other script. Digits, punctuation and spaces are ignored.
- Every result records the profile, the normaliser version and the spec hash.

## Open items (need the Phase C text)

| Item | Current draft value | What is needed |
| --- | --- | --- |
| Filler tag spelling | `[FIL]`, `<FIL>` | The exact tag or tags used in the custom-dataset transcripts |
| Alias table | empty | The approved alias pairs and their direction (for example Bangla-script spelling to Latin, or the reverse) |
| Number canonicalisation scope | digit script, thousands separators, decimal point | Whether number words and digits are also unified (for example `২০০৯` against `দুই হাজার নয়`) |
| Other tags | none | Whether tags other than the filler tag exist (noise, unclear speech, foreign words) and how each is scored |
| Base rules | steps 1, 4 to 7 above | Confirmation that Phase C has no conflicting base rule |

## Versioning

The rule tables live in `SPEC` in `m2_common.py`. `SPEC_SHA256` is the hash of
those tables and is pinned in the tests, so a rule change fails the test suite
until the version, this document and the pinned hash are updated together.
