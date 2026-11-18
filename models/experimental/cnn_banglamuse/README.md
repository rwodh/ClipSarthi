# **Experimental**: ClipSarthi character-level CNN for sentiment (BanglaMUSE)

**Experimental.** This model is a research artefact of the ClipSarthi M2 study. In ClipSarthi it is used only by the experimental Bangla pathway and is always shown to users as Experimental; it has not been evaluated on data it was not trained on. Do not use it for decisions about people.

## What it is

- A small character-level CNN (57 characters, maximum length 64, labels: negative, positive), trained from scratch: no pretrained weights.
- Three seed models (`seed11.pt`, `seed23.pt`, `seed37.pt`); the prediction is the argmax of their averaged softmax probabilities.
- Input: the text normalised with `research.m2.m2_common.normalise(text, "strict")` (normaliser v1.0.2).
- Trained on all 1000 gold sentences of the dataset for 11 epochs (the median best epoch of the cross-validation models). The 61 `asr_dev` sentences are included. There is no held-out test set for this final model.

## Expected quality

Cross-validated on gold text (P3, 5 folds, three seeds averaged), macro-F1 0.904 [0.885, 0.922] on banglamuse published (char TF-IDF: 0.938; majority-class accuracy 0.501). Gold sanity check against the majority baseline: **passed**. This is an estimate for the recipe, not a measurement of this exact model.

Source: `research/outputs/m2/p3/P3_REPORT.md` (T1 and T8) and the specification `research/m2/P3_SPEC.md`, section 10.

## Licence

This model is released under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/), the licence of the dataset it was trained on.

## Data credits (both datasets of the study)

- SIB-Fleurs `ben_Beng` (revision `cca3194c`): Schmidt et al., Fleurs-SLU (2025); built on FLEURS (Conneau et al., 2022, CC BY 4.0) and SIB-200; licence CC BY-SA 4.0. (the other dataset of the same study; not used to train this model)
- BanglaMUSE (Mendeley Data `5yb4jjzrx3`, v1): Nayeem et al. (2025); licence CC BY 4.0. **(the training data of this model)**

Training sentences are the datasets' transcripts. No audio is part of this model.
