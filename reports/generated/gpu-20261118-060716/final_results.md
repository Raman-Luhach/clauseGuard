# ClauseGuard results

## Terms of Service (`tos`)

Selected for serving: `tos-deberta-s13-20261118-023704`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| legal-bert-os | 1 | 0.687 |
| deberta | 3 | 0.756 ± 0.006 |
| deberta-os | 1 | 0.754 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 |
|---|---|---|---|---|---|
| deberta | 0.770 ± 0.011 | 0.748 ± 0.016 | 0.853 ± 0.015 | 0.794 ± 0.013 | 0.968 ± 0.011 |

LexGLUE-style (with a 'none' class) for deberta: micro 0.950 ± 0.003, macro 0.793 ± 0.010.

## Privacy Policy (`privacy`)

Selected for serving: `privacy-deberta-s13-20261118-025638`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| privbert-os | 1 | 0.832 |
| deberta | 3 | 0.834 ± 0.004 |
| deberta-os | 1 | 0.830 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 |
|---|---|---|---|---|---|
| deberta | 0.773 ± 0.015 | 0.794 ± 0.010 | 0.920 ± 0.010 | 0.930 ± 0.004 | 0.930 ± 0.009 |

## Contract (`contract`)

Selected for serving: `contract-legal-bert-r8-s13-20261118-030838`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| legal-bert-r8 | 3 | 0.701 ± 0.006 |
| legal-bert-os-r8 | 1 | 0.698 |
| deberta-r8 | 1 | 0.668 |
| deberta-os-r8 | 1 | 0.659 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 | clause recall |
|---|---|---|---|---|---|---|
| legal-bert-r8 | 0.622 ± 0.002 | 0.660 ± 0.009 | 0.679 ± 0.015 | 0.715 ± 0.020 | 0.818 ± 0.010 | 0.693 ± 0.015 |

