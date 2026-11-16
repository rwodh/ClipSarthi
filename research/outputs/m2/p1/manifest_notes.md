# Notes on `manifest.csv`

`manifest.csv` (SHA-256 `125709ed3cc514d49a4f22d74c2ff9d9eb940934cb81caa2971046379ce97b71`) is frozen and is **not** edited.
Decisions that concern which recordings are used are written here and in `HANDOFF.md`, as lists that code reads next to the manifest.

## Recordings excluded from the full P2 run (owner's decision, 17 November 2026)

**8 SIB-Fleurs recordings are longer than 30 s** (30.66 s to 38.52 s). Whisper's input window is 30 s, so a plain
Whisper pass would cut their ends, and a chunked pass would be a different decoding method for these clips only.
They are **excluded from every condition and every system** in the full run: all five ASR systems, and the gold
(reference-transcript) condition in P3, so that every condition is compared on the same recordings.

List: `excluded_over_30s.csv` (a test checks it equals "duration over 30 s" in the manifest).

| Recording | Duration (s) | FLEURS split | Fold |
| --- | --- | --- | --- |
| `sib_1158_18340769766236638968` | 30.66 | test | 0 |
| `sib_1272_11658927447830616877` | 31.80 | train | 1 |
| `sib_1272_2324526513438005041` | 38.52 | train | 1 |
| `sib_1337_15809932415234744727` | 31.62 | test | 4 |
| `sib_1337_390639021197582383` | 32.58 | test | 4 |
| `sib_1423_8717501219306212161` | 34.56 | train | 3 |
| `sib_1545_3111190722628836731` | 33.84 | test | 0 |
| `sib_563_11570994221243199632` | 32.16 | train | 4 |

Only these recordings are excluded. Their six sentences keep their other (shorter) recordings, and folds and groups are unchanged.
None is in `asr_dev`, so the pilot is unaffected. The SIB-Fleurs recordings that remain number 2,129 of 2,137.

**Not yet applied elsewhere:** the gold gate (`../gold_gate/GOLD_GATE.md`) was computed with these 8 recordings included.
P3 compares gold and ASR text on the same recordings, so its gold numbers must be recomputed without them; the effect on
the gate is expected to be negligible (8 of the 2,012 SIB-Fleurs recordings in the gate is 0.4 %) but it has not been measured.
