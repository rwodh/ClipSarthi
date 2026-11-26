# Annotation guide v1 (draft)

Guideline version: `1.0-draft`. Taxonomy: [taxonomy_v1.yaml](taxonomy_v1.yaml) version `1.0-draft`.
Source: Stage C plan v3 (27 Nov 2026), sections 1, 2 and 3.

Items marked **provisional** follow the plan's proposal and still need the owner's approval
(D2 topic/format split, D7 item length, D8 pilot gate).

## 1. What you label

For each item (an excerpt of a video, up to 5 minutes, **provisional, D7**) you fill one row
of [annotation_template.csv](annotation_template.csv):

| Field | What | How many |
|---|---|---|
| Topic | What the video is about | 1 primary + 0 to 2 secondary |
| Format | How the video is presented (**provisional, D2**) | exactly 1 |
| Sentiment | The speakers' expressed opinion | exactly 1. On in the pilot; whether it stays on in C2 is decided after the pilot |

Topic and format are separate questions. Never let one decide the other.

## 2. What you may look at

- **Topics and sentiment:** the human reference transcript and the video title. Nothing else.
- **Format only:** if the transcript and title are not enough, you may open the original audio
  or video. Record what you used in `format_evidence`:
  `transcript_title` or `audiovisual`.
- **Never:** an ASR (automatic) transcript, a model prediction, or another annotator's labels.

If you have run ASR or a model on an item, you must not annotate it. Tell the coordinator.

## 3. Topic rules

1. **One label set per video.** Label the item as a whole. Do not label parts of it.
2. **Primary label:** exactly one, the main subject of the video.
3. **Secondary labels:** at most 2 more. Add one only if that topic is a substantial part
   of the video (as a guide, about a fifth of the content or more) or is needed to understand
   it. A passing mention never counts.
4. **Other is exclusive.** Use `other` only when none of the 16 topics applies, and never
   with another label.
5. **Topic, not tone or format.** A funny video about elections is `politics`. "Comedy" goes
   in the format field.
6. **Tie-breaks** for known overlaps:

   | Case | Label |
   |---|---|
   | A politician's corruption case | `crime_law` (primary) + `politics` |
   | Flood coverage | `disasters_accidents` (primary); add `environment_weather` only if causes are discussed |
   | Phone review | `science_technology`. Do not add `lifestyle_leisure` |
   | Cricket team finances | `sports` (primary) + `economy` |
   | Waz or sermon | `religion`. Add `society_human_interest` only for a social-issue theme |
   | Devotional music with a religious text or purpose (kirtan, hamd, na'at, church hymn) | `religion` (primary) + `arts_entertainment` |
   | Secular music or performance | `arts_entertainment` only |
   | Labour and jobs: workers' rights, strikes, working conditions | `society_human_interest` |
   | Labour and jobs: the job market (unemployment, wages, hiring trends) | `economy` |
   | Labour and jobs: personal career advice (CV, interview, skills) | `education_careers` |

7. **Could not tell.** If you cannot decide from the reference, set `topic_could_not_tell = 1`
   and leave the three topic columns empty. Do not guess, and do not use `other` for this.

**Long or drifting content.** A long podcast can touch 5 topics, but you may give at most 3.
Choose the primary as the topic with the most content. Then add up to 2 secondaries, ranked by
how much of the video each takes. Drop anything below about a fifth.

Each label's definition, 3 include and 3 exclude examples, and "see also" pointers are in
[taxonomy_v1.yaml](taxonomy_v1.yaml). Read the definition when two labels seem to fit.
`society_human_interest` is the easiest label to overuse. Use it only when no more specific
topic fits.

**Examples**

- A news report on a garment-factory fire that kills workers, with a long section on unsafe
  working conditions: primary `disasters_accidents`, secondary `society_human_interest`.
  Format `news_report`.
- A comedy sketch mocking an election campaign: primary `politics`. Format `comedy_drama`.
- A 20-minute podcast: 12 minutes on cricket, 5 minutes on the board's sponsorship money,
  1 minute on a new phone: primary `sports`, secondary `economy`. The phone is a passing
  mention, so it gets no label. Format `podcast_talk`.

## 4. Format (provisional, D2)

Choose one of the 10 formats in [taxonomy_v1.yaml](taxonomy_v1.yaml) (`news_report`,
`lecture_tutorial`, `interview_panel`, `podcast_talk`, `vlog`, `review`, `music_performance`,
`comedy_drama`, `speech_sermon`, `other_format`). If you cannot decide even after checking the
audio or video, set `format_could_not_tell = 1` and leave `format` empty.

## 5. Sentiment (D4: expressed opinion, video level)

Sentiment is the speakers' **expressed opinion** about what they discuss: praise, criticism,
approval or disapproval. It is **not**:

- how the speaker sounds or feels (emotion), and
- whether the events described are good or bad news.

Give one label for the whole video: `positive`, `negative`, `neutral`, `mixed` or
`could_not_tell`. Sentiment is annotated in the pilot, so that labelling time and agreement can
be measured. Whether it is also annotated in C2 is decided after the pilot. In any later round
where it is switched off, leave the column empty.

| Example | Label | Why |
|---|---|---|
| A calm news report on a fraud and debt case, no judgement from the presenter | `neutral` | Bad news, but no opinion expressed |
| The presenter condemns the fraudsters and the regulator | `negative` | Clear criticism |
| A phone review: "great camera, terrible battery", both discussed at length | `mixed` | Clear praise and clear criticism, each substantial |
| A sermon urging listeners to pray more, approving of those who do | `positive` | Approval of what is discussed |
| A sarcastic monologue where you cannot tell which side the speaker is on | `could_not_tell` | Direction unclear |

`mixed` is never recorded as `neutral`.

## 6. Ground-truth protocol (summary)

1. **Reference transcript first.** A human transcribes the audio from scratch, without seeing
   any ASR output. Accepted references: A5 hand transcripts; human text of public speech
   datasets; creator captions only if verified as human-made; a new from-scratch transcription
   by the team. A reference is **never** made by correcting an ASR draft.
2. **Label from the reference.** Work alone. You never see ASR transcripts, model predictions
   or other annotators' labels.
3. **Labels are frozen before ASR.** An item's labels are frozen (`labelled_at_utc` recorded)
   before its ASR transcript is generated, or ASR outputs are kept where annotators cannot open
   them.
4. **One label set, two conditions.** The frozen labels score both the reference transcript
   and the ASR transcript of the same item. They are never revised after ASR outputs exist.
5. **Tiers** (column `tier`):
   - `A`: a reference transcript exists. Used for the gold-versus-ASR experiment and product
     evaluation.
   - `B`: no reference. You label by listening to or watching the original audio or video,
     **never** by reading an ASR transcript. Reported separately as "audio-labelled".
   - `excluded`: neither is possible. The item is counted and reported, not labelled.

## 7. Template columns

One row per item, in your own copy of [annotation_template.csv](annotation_template.csv).

| Column | Values |
|---|---|
| `item_id` | Item id from the coordinator |
| `title` | Video title |
| `language` | `en`, `bn` or `code_mixed` |
| `script` | `bengali`, `latin` or `mixed` |
| `duration_sec` | Excerpt length in seconds |
| `tier` | `A`, `B` or `excluded` |
| `reference_source` | `a5_hand`, `public_dataset`, `creator_caption_verified`, `team_transcription`, or `none` (Tier B) |
| `channel_id_hash`, `speaker_id_hash` | Hashed ids from the coordinator; never the real names |
| `annotator_id` | Your annotator id (one value: this file is yours alone) |
| `guideline_version`, `taxonomy_version` | `1.0-draft` |
| `primary_topic`, `secondary_topic_1`, `secondary_topic_2` | Topic ids; secondaries may be empty |
| `topic_could_not_tell` | `0` or `1` |
| `format` | Format id |
| `format_evidence` | `transcript_title` or `audiovisual` |
| `format_could_not_tell` | `0` or `1` |
| `sentiment` | Sentiment id, or empty if sentiment is off this round |
| `labelled_at_utc` | When you finished the item (ISO 8601, UTC) |
| `label_minutes` | Minutes spent on this item (the pilot measures labelling time) |
| `notes` | Anything unclear; useful for adjudication |

### The merged gold file

After double annotation and adjudication, the coordinator builds one merged gold file, one row
per item. It keeps the same columns, with two differences:

- `annotator_id` is replaced by **`annotator_ids`**, a list column holding every annotator who
  labelled the item, in order, then the adjudicator last if there was one. Store it as a JSON
  list in one CSV cell, for example `["a1","a2"]` or `["a1","a2","adj1"]`, and parse it with
  `json.loads`.
- The label columns hold the final, adjudicated values.

Single-annotated dev items have a one-element list, for example `["a1"]`.

## 8. Pilot gate (provisional, D8)

In the C0 pilot (50 items, 2 annotators), a topic label passes if its positive agreement is at
least 0.70 and its Cohen's kappa is at least 0.60, and an adjudication review shows the
remaining disagreements can be fixed by the guide. A rare label with low kappa but high positive
agreement is judged on positive agreement plus that review. The gate applies to the topic labels.
**Format and sentiment agreement are reported, not gated.** Compute the figures with
`python -m research.stage_c.agreement annotator_a.csv annotator_b.csv`.
