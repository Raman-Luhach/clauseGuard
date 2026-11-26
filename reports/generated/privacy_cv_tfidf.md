# 5-fold cross-validation: privacy / tfidf

Train + validation documents (97) in 5 stratified folds; the test split is untouched. Mean ± standard deviation over folds.

| metric | mean ± std |
|---|---|
| micro F1 | 0.747 ± 0.015 |
| macro F1 | 0.728 ± 0.017 |
| macro PR-AUC | 0.817 ± 0.010 |
| any-risk precision | 0.864 ± 0.040 |
| any-risk recall | 0.880 ± 0.049 |
