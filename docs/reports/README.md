# ClipSarthi reports

Plans, reviews and engineering records, kept as PDFs. Newest first.

| Date | Report | Type | Status |
| --- | --- | --- | --- |
| 2026-11-30 | [B1 + B3 plan: per-segment language routing and translated subtitle file](2026-11-30_b1-b3-routing-plan.pdf) | Plan, before implementation | Current; approved by the owner on 30 Nov with decisions in section 7; Phase 1 (B1) in progress, Phase 2 (B3) needs the translation-model check first |
| 2026-11-29 | [Stage C3/C4 topic model and C6 product integration (v2)](2026-11-29_stage-c3-c4-c6-topic-model-record-v2.pdf) | Record, after implementation | Current (30 Nov: adds run 3, C2b 11 of 12); topic model behind a flag (off by default), not adopted until C2 |
| 2026-11-29 | [Stage C3/C4 topic model and C6 product integration (v1)](2026-11-29_stage-c3-c4-c6-topic-model-record.pdf) | Record, after implementation | Superseded by v2 |
| 2026-11-27 | [Stage C plan: multilingual category and sentiment (v3)](2026-11-27_stage-c-plan-v3.pdf) | Plan, before implementation | Current; includes the owner decisions of 27 Nov (D1, D4, D5, D11); other decisions pending (section 9) |
| 2026-11-27 | [Stage C plan (v2)](2026-11-27_stage-c-plan-v2.pdf) | Plan, before implementation | Superseded by v3 |
| 2026-11-26 | [Stage C plan (v1 draft)](2026-11-26_stage-c-plan-v1.pdf) | Plan, before implementation | Superseded by v2 |
| 2026-11-23 | [YouTube download fix](2026-11-23_youtube-download-fix.pdf) | Engineering record | Done, merged |
| 2026-11-15 | [M2 team collection guide (Bangla)](2026-11-15_m2-team-collection-guide-bn.pdf) | Data-collection material | Template; placeholders unfilled, no participant data |
| 2026-11-15 | [M2 recording collection pack (Bangla)](2026-11-15_m2-recording-collection-pack-bn.pdf) | Data-collection material | Template; placeholders unfilled, no participant data |
| 2026-11-13 | [Product M1 sign-off: language foundation](2026-11-13_m1-language-foundation-signoff.pdf) | Milestone sign-off | Done, merged |
| 2026-11-04 | [Handoff #1 sign-off: correctness fixes F1-F8](2026-11-04_handoff-01-correctness-signoff.pdf) | Milestone sign-off | Done, merged |
| 2026-11-03 | [Handoff #1 plan: repository baseline and correctness fixes (revision 2)](2026-11-03_handoff-01-plan-rev2.pdf) | Plan, before implementation | Implemented (see the 4 Nov sign-off) |
| 2026-11-02 | [ClipSarthi v2 architecture audit and platform proposal](2026-11-02_v2-architecture-audit-platform-proposal.pdf) | Audit and proposal | Historical; later plans refine it |
| before 2026-09-30 | [Project summary: sessions 1-3](pre-2026-09-30_project-summary-sessions-1-3.pdf) | Engineering summary | Historical, undated, before Git |

The Stage C plan v3 supersedes v2, which superseded the v1 draft of 26 Nov; section 8 of v3 lists every change. All historical documents are reproduced unchanged (the architecture audit, the plan v1 and v3 PDFs were only re-compressed, with identical text). Statements in them about pushes, gates, file names or "not yet merged" describe their own date.

## Research reports (Markdown, branch `research/m2`)

The M2 research results are Markdown reports on the `research/m2` branch, next to the code and data manifests that produced them.

| Stage | Report |
| --- | --- |
| P2 pilot | [Pilot report](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p2_pilot/PILOT_REPORT.md) |
| A1 decoding confirmation | [Confirmation](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p2_full/confirmation/CONFIRMATION.md) |
| A2 week-1 runs | [Week 1 report](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p2_full/WEEK1_REPORT.md) |
| A3 week-2 runs | [Week 2 report](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p2_full/week2/WEEK2_REPORT.md) |
| A1-A3 all models | [Full run report](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p2_full/full/FULL_RUN_REPORT.md) |
| A4 error propagation | [P3 report](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p3/P3_REPORT.md), [cap-60 exploratory run](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/p3/x2_cap60/P3_X2_CAP60.md) |
| A6 model choice for the app | [A6 results](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/a6/A6_RESULTS.md), [A6 decision](https://github.com/rwodh/clipsarthi/blob/research/m2/research/m2/A6_DECISION.md) |
| A7a calibration and abstention | [A7 report](https://github.com/rwodh/clipsarthi/blob/research/m2/research/outputs/m2/a7/A7_REPORT.md) |

The earlier estimator pilot is on `main`: [Estimator pilot report (Bangla label gate)](../../research/estimator/ClipSarthi%20Estimator%20Pilot%20Report%20Bangla%20Label%20Gate.md).

## How reports are added

- **When:** a report is added before each big implementation is designed (a plan) and after each big implementation is finished (a record or results report).
- **Name:** `YYYY-MM-DD_short-name.pdf`, with `-v2`, `-v3` for revised versions of the same report; undated historical documents use `pre-YYYY-MM-DD_short-name.pdf`. Older versions stay in the folder and are marked "superseded".
- **Where it is listed:** in the table above and in the Reports section of the main [README](../../README.md).
- **Content rule:** facts, recommendations and open questions are kept apart, and external claims are cited.
