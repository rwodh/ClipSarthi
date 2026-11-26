# Label matrix: how each source becomes 1 / 0 / unknown

Status: **proposal for review** (C1-b part 1). Nothing here has been run on data yet.
Source of truth: Stage C plan v3, section 2 ("Partial labels"). Mapping tables:
[mapping/](mapping/). Counts per topic: [coverage.md](coverage.md).

## The matrix

Every training item becomes one row of a matrix over the **16 topics** (`taxonomy_v1.yaml`,
without `other`). Each cell holds one of three values:

| Value | Meaning | Stored as |
|---|---|---|
| **1** | positive: the source says the item has this topic | `1` |
| **0** | negative: the item is known not to have this topic | `0` |
| **?** | unknown: the source says nothing about this topic | `-1` |

Unknown is stored explicitly (`int8`, `-1`). It is never turned into 0, in storage or in any
loss, except in training objective A, which the plan keeps only as a baseline ablation.

`other` has no column: it is exclusive and exists only for in-domain items (C2). No public source
is ever mapped to it (`mapping/*.csv` never contains `other`; a test enforces this).

## Rule: no negatives from any public source

A cell is **0** only in two cases, both outside this step:

1. **C2 dev labels** (and the double-annotated sample): fully annotated items, so every topic
   not chosen is a real 0.
2. **The candidate incompatibility list** (D12, TBD): for an item with positive label A, label B
   may be set to 0 if the owner-approved list says (A, B) rarely co-occur. These are candidate
   constraints, not ground truth. The plan prunes the list on pilot and dev co-occurrence,
   ablates it, and may down-weight them (PREREG section 8).

So for every row built from News Category, MN-DS, Potrika or BNAD, the cells are `1` where
mapped and `?` everywhere else. In particular, a single-label source never gives a 0 for
"the other 15 topics", and MN-DS never gives a 0 for a topic it did not assign: its articles
were drawn to fill level-2 quotas, and "one article was processed by one coder", so a missing
label was never checked.

## Per-source recipe

| Source | Items | Positives (`1`) | Everything else |
|---|---|---|---|
| **News Category** (en) | one headline + short description per row | the row's `category`, looked up in `mapping/news_category.csv` | `?` |
| **Potrika raw** (bn) | one article per row | the `Category` column value (`National`, `Sports`, ..., `Science_Technology`), looked up in `mapping/potrika.csv` | `?` |
| **BNAD** (bn) | one article per JSON line | the **first comma-separated component** of `Category` (NFC-normalised), looked up in `mapping/bnad.csv` | `?` |
| **MN-DS level 1** (en) | one article per `data_id` | **merge the rows of one `data_id`**, map each distinct `category_level_1` through `mapping/mnds_level1.csv`, take the **union**; two level-1 labels that map to the same topic give one `1` | `?` |
| **SIB-200** (en, bn) | one sentence per row | the sentence's `category` through `mapping/sib200.csv`. **Evaluation only**: never in a training matrix | `?` |

### Rule values (`rule` column)

| `rule` | What the pipeline does |
|---|---|
| `exact` | The source label is the topic. Positive, full weight. |
| `partial` | The source label is a near or partial match. Positive, but the cell is tagged `partial` in the provenance table, so objectives can down-weight it and ablations can leave it out. |
| `keyword-review` | The row gets **no label** until a keyword rule is written, reviewed and approved by the owner. If the mapping names a target (e.g. `society_human_interest`), only rows that pass the rule get that `1`. If the target is `DROP` (National, International, labour), rows that pass a rule may get a topic chosen by the rule. Until approval these rows count as DROP. |
| `none` (with `DROP`) | The source label carries no topic information. The row is excluded. |

### DROP means excluded, not negative

An item whose labels all map to `DROP` is **left out of the pool**. It is not an item with all-`?`
cells, because such a row teaches nothing, and it is never treated as "none of the 16 topics"
(that would be a claim about `other`, which only in-domain items may make). The manifest counts
the excluded rows per source and label, so the loss is visible.

An MN-DS article with some mapped and some dropped level-1 labels keeps the mapped `1`s and
leaves the rest `?`.

## Worked examples

| Source row | Mapping | Matrix row (non-`?` cells only) |
|---|---|---|
| News Category, `WELLNESS` | `health`, partial | `health = 1 (partial)` |
| News Category, `FOOD & DRINK` | `food_cooking`, exact | `food_cooking = 1` |
| News Category, `COMEDY` | DROP | row excluded |
| News Category, `QUEER VOICES` | `society_human_interest`, keyword-review | no label until a keyword rule is approved |
| Potrika, `Sports` | `sports`, exact | `sports = 1` |
| Potrika, `National` | DROP, keyword-review | row excluded until a keyword rule is approved |
| BNAD, `Category = "খেলা, ক্রিকেট"` | first component `খেলা` -> `sports`, exact | `sports = 1` |
| BNAD, `Category = "অন্যান্য"` | DROP | row excluded |
| MN-DS, two rows for one `data_id`: `politics` and `religion and belief` | politics exact, religion exact | `politics = 1`, `religion = 1` |
| MN-DS, two rows: `conflict, war and peace` and `politics` | both map to `politics` | `politics = 1` (partial and exact: keep `exact`) |
| MN-DS, one row: `labour` | DROP, keyword-review | row excluded (level-2 split pending) |

When one cell gets several positives with different rules, the strongest rule wins
(`exact` over `partial`).

## Details that matter

- **Unicode.** Bangla labels are matched after NFC normalisation on both sides. The composed and
  decomposed forms of letters like "য়" look identical but differ in bytes. The mapping files keep
  the data's own spelling; the loader must normalise before the lookup.
- **MN-DS keys.** The file repeats an article once per level-2 label (10,917 rows, 10,491 articles).
  Merging by `data_id` is mandatory. Without it the same text appears several times with different
  single labels and can land in both a training and a validation split.
- **Duplicates across sources.** An item whose text matches another item (exact or near
  duplicate, per the plan's MinHash step) is merged: the union of positives, `exact` over
  `partial`. Public items that sit close to an in-domain test item are removed.
- **Item text.** News Category rows are headline plus short description (short). The others are
  full articles. The plan's chunker and aggregation (E1/E2) apply to the long ones.
- **Splits.** Public sources keep any official split they have. None of these five has one, so the
  pool's own training/validation split is a C1-b part 2 decision. Rows from one newspaper or site
  stay together to avoid leaking publisher style.
- **Languages.** `en`: News Category, MN-DS. `bn`: Potrika, BNAD. A topic may have positives in one
  language only; that is exactly what `coverage.md` shows, and cross-lingual transfer through the
  shared encoder is what the plan proposes to measure, not assume.
- **Where `partial` dominates.** Several English topics are mostly `partial` after mapping, for
  example `health` (24,639 of 25,329 positives) and `lifestyle_leisure`. Objective D's primary head
  and the ablations should be run with and without the `partial` cells before relying on them.
