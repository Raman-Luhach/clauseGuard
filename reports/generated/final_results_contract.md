# ClauseGuard results

## Contract (`contract`)

Selected for serving: `contract-legal-bert-s87-20261027-155847`.

### Validation

| model | runs | macro F1 |
|---|---|---|
| legal-bert | 3 | 0.632 ± 0.009 |
| distilbert | 1 | 0.611 |

### Test (evaluated once, at the end)

| model | macro F1 | micro F1 | any-risk recall | any-risk precision | document macro F1 | clause recall |
|---|---|---|---|---|---|---|
| legal-bert | 0.591 ± 0.021 | 0.629 ± 0.012 | 0.614 ± 0.006 | 0.712 ± 0.020 | 0.820 ± 0.011 | 0.654 ± 0.002 |

