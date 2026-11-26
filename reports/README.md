# Results

Every report here is written by a ClauseGuard command and kept in the repository so the
results can be read without running anything. Re-running a command overwrites its report.
Test sets were evaluated once, at the end; models were chosen on validation data only.

Start with `final_results.md` (classifiers) and `assistant_eval.md` (assistant features).

| Report | What it shows | Written by |
|---|---|---|
| [final_results.md](generated/final_results.md) | Validation and test scores of every model, per document type, and which model is served | `clauseguard final-report` |
| [assistant_eval.md](generated/assistant_eval.md) | Q&A retrieval and citations, document comparison, missing-protection check, latency | `make evaluate-assistant` |
| [assistant_ratings.csv](generated/assistant_ratings.csv) | Sheet for the human ratings of Q&A answers (correctness, faithfulness; not filled in yet) | `make evaluate-assistant` |
| [router.md](generated/router.md) | Accuracy of the document-type router | `clauseguard router train` |
| [joint_results.md](generated/joint_results.md) | One model for all three document types against one model per type | `clauseguard joint report` |
| [tos_robustness.md](generated/tos_robustness.md), [privacy_robustness.md](generated/privacy_robustness.md), [contract_robustness.md](generated/contract_robustness.md) | Behaviour under typos, paraphrases, negations, unrelated text and very long documents | `clauseguard robustness` |
| [tos_benchmark.md](generated/tos_benchmark.md), [privacy_benchmark.md](generated/privacy_benchmark.md), [contract_benchmark.md](generated/contract_benchmark.md) | Analysis time on a CPU | `clauseguard benchmark` |
| [tos_screening.md](generated/tos_screening.md), [contract_screening.md](generated/contract_screening.md) | TF-IDF screening: how many sentences the transformer can skip without losing flags | `clauseguard screening` |
| [privacy_cv_tfidf.md](generated/privacy_cv_tfidf.md) | 5-fold cross-validation of the privacy TF-IDF baseline | `clauseguard cv privacy` |
| `final_results_tos-privacy.md`, `final_results_contract.md` | Results of the first GPU session (Kaggle), before the second one | first GPU session |
| `gpu-20261118-060716/` | Reports written on the GPU machine in the second session (Lambda), as received | `clauseguard results import` |

Each Markdown report has a JSON version with the same numbers next to it.
