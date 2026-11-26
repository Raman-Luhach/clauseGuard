# ClauseGuard results

## Terms of Service (`tos`)

Selected for serving: `tos-legal-bert-s13-20261024-033206`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| tfidf | 1 | 0.747 |
| tfidf-os | 1 | 0.730 |
| majority | 1 | 0.000 |
| legal-bert | 1 | 0.765 |
| legal-bert-os | 1 | 0.687 |
| deberta | 3 | 0.756 ± 0.006 |
| deberta-os | 1 | 0.754 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 |
|---|---|---|---|---|---|
| tfidf | 0.747 | 0.739 | 0.837 | 0.791 | 0.958 |
| tfidf-os | 0.743 | 0.718 | 0.855 | 0.758 | 0.958 |
| majority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| legal-bert | 0.770 | 0.762 | 0.872 | 0.781 | 0.976 |

LexGLUE-style (with a 'none' class) for tfidf: micro 0.948, macro 0.773.

LexGLUE-style (with a 'none' class) for tfidf-os: micro 0.942, macro 0.769.

LexGLUE-style (with a 'none' class) for majority: micro 0.889, macro 0.105.

LexGLUE-style (with a 'none' class) for legal-bert: micro 0.951, macro 0.793.

## Privacy Policy (`privacy`)

Selected for serving: `privacy-privbert-s87-20261024-054534`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| tfidf | 1 | 0.776 |
| privbert | 1 | 0.846 |
| privbert-os | 1 | 0.832 |
| majority | 1 | 0.000 |
| deberta | 3 | 0.834 ± 0.004 |
| deberta-os | 1 | 0.830 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 |
|---|---|---|---|---|---|
| tfidf | 0.734 | 0.749 | 0.874 | 0.884 | 0.921 |
| majority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| privbert | 0.769 | 0.780 | 0.935 | 0.912 | 0.934 |

## Contract (`contract`)

Selected for serving: `contract-legal-bert-s87-20261027-155847`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| tfidf | 2 | 0.619 ± 0.057 |
| tfidf-os | 1 | 0.657 |
| majority | 1 | 0.000 |
| legal-bert | 1 | 0.708 |
| legal-bert-r8 | 3 | 0.701 ± 0.006 |
| legal-bert-os-r8 | 1 | 0.698 |
| deberta-r8 | 1 | 0.668 |
| deberta-os-r8 | 1 | 0.659 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 | clause recall |
|---|---|---|---|---|---|---|
| tfidf | 0.553 ± 0.004 | 0.592 ± 0.002 | 0.566 ± 0.038 | 0.680 ± 0.042 | 0.765 ± 0.009 | 0.584 ± 0.032 |
| tfidf-os | 0.563 | 0.603 | 0.584 | 0.683 | 0.768 | 0.601 |
| majority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| legal-bert | 0.625 | 0.658 | 0.664 | 0.703 | 0.820 | 0.680 |

- See also `privacy_cv_tfidf.md`.
- See also `tos_robustness.md`.
- See also `privacy_robustness.md`.
- See also `contract_robustness.md`.
- See also `tos_benchmark.md`.
- See also `privacy_benchmark.md`.
- See also `contract_benchmark.md`.
