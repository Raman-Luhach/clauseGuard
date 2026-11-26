# Assistant evaluation

Answers: no LLM (extractive answers). Retrieval: minilm embeddings + cross-encoder re-ranking.

## Ask the Document

32 questions (26 answerable, 6 not addressed by the document).

| Metric | Value |
| --- | --- |
| Retrieval hit@1 / @3 / @6 | 0.808 / 0.923 / 0.962 |
| Answered (answerable questions) | 1.0 |
| Citation accuracy (a cited clause supports the answer) | 0.923 |
| Strict citation precision (every cited clause is a gold clause) | 0.192 |
| Correct "not in the document" | 0.833 |
| Median latency per question | 646.0 ms |

Questions handled wrongly:

- `privacy-01` Does GitHub sell my personal data? (gold clause not in the top 6; cited C8, C34, C36)
- `contract-04` What happens if one party breaches the agreement? (gold clause at rank 4; cited C98, C65, C63)
- `contract-10` Is there a confidentiality obligation on the parties? (not in the document, but answered)

Human ratings: fill in `assistant_ratings.csv` (correctness and faithfulness, 1-3).

## Document comparison

| Metric | Value |
| --- | --- |
| Pairs / edits | 5 / 12 |
| Edit recall | 1.0 |
| Change precision (reported changes that are real edits) | 1.0 |
| Spurious changes | 0 |
| Risk direction correct | 5/5 |
| Median latency per comparison | 14322.8 ms |

| Pair | Edits found | Spurious | Verdict |
| --- | --- | --- | --- |
| tos-update | 4/4 | 0 | mixed |
| privacy-update | 3/3 | 0 | mixed |
| contract-update | 4/4 | 0 | worse |
| tos-formatting | 0/0 | 0 | unchanged |
| privacy-reorder | 1/1 | 0 | unchanged |

## Missing-protection check

25/25 checklist results match the hand-checked statuses (accuracy 1.0).

## Agent

- **Compare the old and new privacy policy and tell me if anything got worse.** (planner, 478 ms; tools: compare_documents)
  The risk score stayed at 53 out of 100.
  1 risky clause was added (1 high-risk): Sharing with third parties.
  1 clause was changed and became riskier: Data retention.
  1 protective clause was removed: Access, correction and deletion.
  1 risky clause was removed: Data retention.
  Edited or removed clauses no longer contain: How long your data is kept, You can have your data deleted.
  1 clause changed in ways that both add and remove risk.
  - Added high-risk clause (Sharing with third parties). [B:C43]
  - Reworded medium-risk clause (Data retention). No longer contains: How long your data is kept. [B:C41]
  - Removed protection (Access, correction and deletion). No longer contains: You can have your data deleted. [A:C73]
  - Removed medium-risk clause (Data retention). No longer contains: You can have your data deleted. [A:C73]
- **Can GitHub share my data with advertisers?** (planner, 1846 ms; tools: retrieve_clauses)
  These clauses look most relevant to your question:
  - Sharing of Personal Data We may share Personal Data with the following recipients: [C20]
  - * Other Third-party Applications: Upon your instruction, we may share Personal Data with third-party applications available on our Marketplace. You are responsible for the data you instruct us to share with these applic… [C25]
  - * Abuse and Fraud Prevention Entities: We may disclose Personal Data based on a good faith belief it is needed to prevent fraud, abuse, or attacks on our Services, or to protect the safety of GitHub and our users. * Aff… [C21]

## Latency

- Analysis (cold): tos 8.6 s, privacy 9.2 s, contract 4.0 s
- Question: median 646.0 ms, max 4294.7 ms
- Comparison, including analysis of the new version (the old one is cached): median 14322.8 ms
- Agent: 0.5 s, 1.8 s
