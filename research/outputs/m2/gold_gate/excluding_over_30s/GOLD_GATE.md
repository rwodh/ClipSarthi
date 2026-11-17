# Gold gate result

Overall: **PASSED** (decided by the char classifier on the gate sets: BanglaMUSE full and SIB-Fleurs full, primary folds). Word classifier, same rule: **passed**.

Normaliser v1.0.2, strict view as classifier input.

8 recordings are excluded from every set below (the SIB-Fleurs recordings over 30 s; owner's decision of 17 November 2026). Training is unchanged.

| Set | Classifier | Recordings | Groups | Gold macro-F1 [95% CI] | Gold accuracy | Majority accuracy [95% CI] | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| banglamuse/primary_folds/full | char | 3,752 | 938 | 0.938 [0.922, 0.953] | 0.938 | 0.501 [0.468, 0.533] | pass |
| banglamuse/primary_folds/full | word | 3,752 | 938 | 0.881 [0.860, 0.902] | 0.882 | 0.501 [0.468, 0.533] | pass |
| banglamuse/neardup_merged_folds/full | char | 3,752 | 896 | 0.918 [0.899, 0.936] | 0.918 | 0.498 [0.465, 0.531] | pass |
| banglamuse/neardup_merged_folds/full | word | 3,752 | 896 | 0.867 [0.843, 0.889] | 0.868 | 0.498 [0.465, 0.531] | pass |
| sib_fleurs_bn/primary_folds/full | char | 2,004 | 928 | 0.698 [0.663, 0.731] | 0.735 | 0.264 [0.234, 0.293] | pass |
| sib_fleurs_bn/primary_folds/full | word | 2,004 | 928 | 0.513 [0.474, 0.548] | 0.575 | 0.264 [0.234, 0.293] | pass |
| sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test | char | 606 | 230 | 0.714 [0.642, 0.773] | 0.767 | 0.294 [0.233, 0.354] | pass |
| sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test | word | 606 | 230 | 0.501 [0.421, 0.569] | 0.588 | 0.294 [0.233, 0.354] | pass |

Gate rule: the lower bound of the gold macro-F1 interval must be above the upper bound of the
majority-baseline accuracy interval. Intervals are 95% percentile intervals from 10,000
bootstrap draws over sentence groups, the same draws for both classifiers. asr_dev groups
are excluded from every number here.

Classifiers (nothing tuned, no ASR output involved):

- **char** (primary, decides the gate): `TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True)` + `LogisticRegression(C=10, max_iter=2000)`
- **word** (secondary, same gate rule): `TfidfVectorizer(analyzer='word', token_pattern=r'(?u)\S+', ngram_range=(1, 2), sublinear_tf=True)` + `LogisticRegression(C=10, max_iter=2000)`

## Per class

Precision, recall and F1 of each classifier on gold transcripts; support is the number of
reported-test recordings with that label.

### banglamuse/primary_folds/full

| Class | Support | char P | char R | char F1 | word P | word R | word F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| negative | 1,875 | 0.913 | 0.968 | 0.940 | 0.834 | 0.953 | 0.889 |
| positive | 1,877 | 0.966 | 0.908 | 0.936 | 0.945 | 0.810 | 0.873 |

### banglamuse/neardup_merged_folds/full

| Class | Support | char P | char R | char F1 | word P | word R | word F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| negative | 1,875 | 0.893 | 0.949 | 0.920 | 0.815 | 0.951 | 0.878 |
| positive | 1,877 | 0.946 | 0.887 | 0.915 | 0.941 | 0.785 | 0.856 |

### sib_fleurs_bn/primary_folds/full

| Class | Support | char P | char R | char F1 | word P | word R | word F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| entertainment | 178 | 0.838 | 0.320 | 0.463 | 0.640 | 0.090 | 0.158 |
| geography | 174 | 0.877 | 0.534 | 0.664 | 0.899 | 0.356 | 0.510 |
| health | 212 | 0.877 | 0.538 | 0.667 | 0.906 | 0.274 | 0.420 |
| politics | 303 | 0.759 | 0.884 | 0.817 | 0.651 | 0.634 | 0.642 |
| science/technology | 529 | 0.671 | 0.894 | 0.767 | 0.475 | 0.837 | 0.606 |
| sports | 248 | 0.874 | 0.702 | 0.778 | 0.822 | 0.520 | 0.637 |
| travel | 360 | 0.664 | 0.817 | 0.732 | 0.548 | 0.703 | 0.616 |

### sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test

| Class | Support | char P | char R | char F1 | word P | word R | word F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| entertainment | 51 | 0.786 | 0.216 | 0.339 | 0.375 | 0.059 | 0.102 |
| geography | 57 | 0.921 | 0.614 | 0.737 | 0.857 | 0.316 | 0.462 |
| health | 57 | 0.933 | 0.737 | 0.824 | 0.769 | 0.351 | 0.482 |
| politics | 105 | 0.787 | 0.914 | 0.846 | 0.755 | 0.676 | 0.714 |
| science/technology | 178 | 0.741 | 0.933 | 0.826 | 0.516 | 0.888 | 0.653 |
| sports | 70 | 0.786 | 0.629 | 0.698 | 0.771 | 0.386 | 0.514 |
| travel | 88 | 0.664 | 0.807 | 0.728 | 0.509 | 0.670 | 0.578 |
