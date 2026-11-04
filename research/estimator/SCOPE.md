# Estimator scope register (research/estimator)

Keeps coursework-demo claims separate from open research questions.
Update this file before the report is written, not after.

## Coursework claims (allowed, if supported by results)
- A lightweight neural network estimates clip-level transcript reliability from
  Whisper confidence signals and transcript properties.
- Evaluated with Accuracy, Precision, Recall, F1 on held-out groups
  (no shared reference sentence across train/val/test), against simple baselines
  on identical features and splits.
- Integrated into ClipSarthi as a non-fatal reliability indicator (after validation).
- Observed limitation: in a 15-clip FLEURS bn_in sample, Whisper `base` (default
  decoding, temperature=0.0) and `small` produced no Bengali-script output.
  This is a small-sample observation, not a general statement about Whisper.

## Not claimed
- That Whisper cannot transcribe Bengali.
- Anything about downstream-task error propagation (summarization, sentiment,
  classification) -- not measured here.
- Generalization to code-switched speech, other datasets, speakers, or ASR models.
- Accuracy of Bangla transcripts produced by ClipSarthi.

## Disclosed deviations from the approved proposal
- Dataset: FLEURS bn_in test (cached) instead of Common Voice / OpenSLR.
- Granularity: clip-level labels (references carry no timestamps), not
  part-level (segment/word) labels.
- Fallback F1 (only if the Bangla label gate fails): method validation on English
  FLEURS plus a Bangla zero-shot check; must be stated as a deviation.

## Deferred research questions
- Does transcript reliability predict downstream NLP degradation?
- Larger or Bengali-fine-tuned ASR; Bangla-English code-switching; part-level labels.
