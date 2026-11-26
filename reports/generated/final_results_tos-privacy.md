# ClauseGuard results

## Terms of Service (`tos`)

Selected for serving: `tos-legal-bert-s13-20261024-033206`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| legal-bert | 3 | 0.804 ± 0.014 |
| distilbert | 1 | 0.763 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 |
|---|---|---|---|---|---|
| legal-bert | 0.760 ± 0.049 | 0.756 ± 0.031 | 0.766 ± 0.056 | 0.856 ± 0.044 | 0.958 ± 0.030 |

LexGLUE-style (with a 'none' class) for legal-bert: micro 0.954 ± 0.006, macro 0.784 ± 0.044.

## Privacy Policy (`privacy`)

Selected for serving: `privacy-privbert-s87-20261024-054534`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| privbert | 3 | 0.842 ± 0.005 |
| legal-bert | 1 | 0.835 |
| distilbert | 1 | 0.813 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 |
|---|---|---|---|---|---|
| privbert | 0.782 ± 0.014 | 0.793 ± 0.014 | 0.914 ± 0.024 | 0.928 ± 0.023 | 0.929 ± 0.005 |

