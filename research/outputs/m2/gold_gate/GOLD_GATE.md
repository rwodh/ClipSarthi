# Gold gate result

Overall: **PASSED** (decided by the char classifier on the gate sets: BanglaMUSE full and SIB-Fleurs full, primary folds). Word classifier, same rule: **passed**.

Normaliser v1.0.2, strict view as classifier input.

| Set | Classifier | Recordings | Groups | Gold macro-F1 [95% CI] | Gold accuracy | Majority accuracy [95% CI] | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| banglamuse/primary_folds/full | char | 3,752 | 938 | 0.938 [0.922, 0.953] | 0.938 | 0.501 [0.468, 0.533] | pass |
| banglamuse/primary_folds/full | word | 3,752 | 938 | 0.881 [0.860, 0.902] | 0.882 | 0.501 [0.468, 0.533] | pass |
| banglamuse/neardup_merged_folds/full | char | 3,752 | 896 | 0.918 [0.899, 0.936] | 0.918 | 0.498 [0.465, 0.531] | pass |
| banglamuse/neardup_merged_folds/full | word | 3,752 | 896 | 0.867 [0.843, 0.889] | 0.868 | 0.498 [0.465, 0.531] | pass |
| sib_fleurs_bn/primary_folds/full | char | 2,012 | 929 | 0.699 [0.662, 0.732] | 0.735 | 0.264 [0.234, 0.294] | pass |
| sib_fleurs_bn/primary_folds/full | word | 2,012 | 929 | 0.514 [0.476, 0.549] | 0.576 | 0.264 [0.234, 0.294] | pass |
| sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test | char | 610 | 230 | 0.713 [0.642, 0.773] | 0.766 | 0.295 [0.234, 0.356] | pass |
| sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test | word | 610 | 230 | 0.502 [0.422, 0.569] | 0.587 | 0.295 [0.234, 0.356] | pass |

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
| geography | 175 | 0.878 | 0.537 | 0.667 | 0.900 | 0.360 | 0.514 |
| health | 213 | 0.878 | 0.540 | 0.669 | 0.908 | 0.277 | 0.424 |
| politics | 305 | 0.756 | 0.885 | 0.816 | 0.649 | 0.636 | 0.642 |
| science/technology | 531 | 0.671 | 0.891 | 0.765 | 0.475 | 0.834 | 0.606 |
| sports | 250 | 0.876 | 0.704 | 0.780 | 0.824 | 0.524 | 0.641 |
| travel | 360 | 0.664 | 0.817 | 0.732 | 0.548 | 0.703 | 0.616 |

### sib_fleurs_bn/primary_folds/clean_subset_fleurs_dev_test

| Class | Support | char P | char R | char F1 | word P | word R | word F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| entertainment | 51 | 0.786 | 0.216 | 0.339 | 0.375 | 0.059 | 0.102 |
| geography | 58 | 0.923 | 0.621 | 0.742 | 0.864 | 0.328 | 0.475 |
| health | 57 | 0.933 | 0.737 | 0.824 | 0.769 | 0.351 | 0.482 |
| politics | 106 | 0.776 | 0.915 | 0.840 | 0.742 | 0.679 | 0.709 |
| science/technology | 180 | 0.741 | 0.922 | 0.822 | 0.516 | 0.878 | 0.650 |
| sports | 70 | 0.786 | 0.629 | 0.698 | 0.771 | 0.386 | 0.514 |
| travel | 88 | 0.664 | 0.807 | 0.728 | 0.509 | 0.670 | 0.578 |
