# Joint model vs one model per module

Joint run `joint-legal-bert-base-uncased-s13-20261118-052128` (nlpaueb/legal-bert-base-uncased, 40 labels, training sentences: {'tos': 5532, 'privacy': 7793, 'contract': 24195}). Each module is scored on its own labels and units; thresholds are tuned per label on validation, as for the specialists.

## Validation

| module | units | joint macro F1 | joint any-risk recall | specialist macro F1 | specialist any-risk recall | specialist run |
|---|---|---|---|---|---|---|
| tos | sentences | 0.743 | 0.791 | 0.765 | 0.913 | `tos-legal-bert-s13-20261024-033206` |
| privacy | segments | 0.757 | 0.950 | 0.846 | 0.967 | `privacy-privbert-s87-20261024-054534` |
| contract | sentences | 0.690 | 0.760 | 0.708 | 0.766 | `contract-legal-bert-s87-20261027-155847` |

Privacy at sentence level (joint only): macro F1 0.685.

## Test

| module | units | joint macro F1 | joint any-risk recall | specialist macro F1 | specialist any-risk recall | specialist run |
|---|---|---|---|---|---|---|
| tos | sentences | 0.761 | 0.814 | 0.770 | 0.872 | `tos-legal-bert-s13-20261024-033206` |
| privacy | segments | 0.720 | 0.950 | 0.769 | 0.935 | `privacy-privbert-s87-20261024-054534` |
| contract | sentences | 0.620 | 0.653 | 0.625 | 0.664 | `contract-legal-bert-s87-20261027-155847` |

Privacy at sentence level (joint only): macro F1 0.658.

Specialist numbers come from each module's served run on this machine, with its own thresholds; the privacy specialist classifies whole segments.
