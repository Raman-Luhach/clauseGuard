# Document-type router

TF-IDF + logistic regression (C=64.0), 5340 training windows. A type is pre-selected only when its probability is at least 0.60; otherwise the user chooses.

## Documents per split

| type | train | validation | test |
|---|---|---|---|
| contract | 367 | 41 | 102 |
| other | 368 | 78 | 78 |
| privacy | 80 | 17 | 18 |
| tos | 30 | 10 | 10 |

## Results

| set | n | accuracy | confident share | accuracy when confident |
|---|---|---|---|---|
| validation | 146 | 1.000 | 1.000 | 1.000 |
| validation excerpts | 438 | 0.982 | 0.986 | 0.991 |
| test | 208 | 1.000 | 1.000 | 1.000 |
| test excerpts | 624 | 0.994 | 0.997 | 0.994 |

Excerpts are 100-200-word windows from random places in each document.

Unrelated text (news paragraphs, 7 texts): 0 got a confident type (highest confidence 0.99).

## Example documents (not in any training set)

| file | expected | suggested | confidence |
|---|---|---|---|
| github-terms-of-service.txt | tos | tos | 0.92 |
| github-privacy-statement.txt | privacy | privacy | 0.89 |
| cuad-test-contract.txt | contract | contract | 0.99 |
