# ClipSarthi reports

Plans, reviews and engineering records, kept as PDFs. Newest first.

| Date | Report | Type | Status |
| --- | --- | --- | --- |
| 2026-11-27 | [Stage C plan: multilingual category and sentiment (v2)](2026-11-27_stage-c-plan-v2.pdf) | Plan, before implementation | Under review; decisions D1-D12 pending |
| 2026-11-23 | [YouTube download fix](2026-11-23_youtube-download-fix.pdf) | Engineering record | Done, merged |
| 2026-11-13 | [Product M1 sign-off: language foundation](2026-11-13_m1-language-foundation-signoff.pdf) | Milestone sign-off | Done, merged |
| 2026-11-04 | [Handoff #1 sign-off: correctness fixes F1-F8](2026-11-04_handoff-01-correctness-signoff.pdf) | Milestone sign-off | Done, merged |

The Stage C plan v2 replaces a v1 draft of 26 Nov. The v1 draft was reviewed but never committed; section 8 of v2 lists every change. The three records are the project notes of their dates, unchanged. Statements in them about pushes, gates or "not yet merged" describe that date.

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
- **Name:** `YYYY-MM-DD_short-name.pdf`, with `-v2`, `-v3` for revised versions of the same report. Older versions stay in the folder and are marked "superseded".
- **Where it is listed:** in the table above and in the Reports section of the main [README](../../README.md).
- **Content rule:** facts, recommendations and open questions are kept apart, and external claims are cited.
