# The ClauseGuard assistant

The enhancement turns the one-way risk report into an interactive assistant. Five features sit
on top of the fine-tuned classifiers:

| Feature | Where | Needs an LLM? |
|---|---|---|
| Missing-protection check | every analysis (`protection_check`), web page card | no |
| Ask the Document (Q&A) | `POST /ask`, `clauseguard ask`, "Ask this document" box | no (better with one) |
| Document comparison | `POST /compare`, `clauseguard compare`, `/compare` page | no |
| Action suggestions + three-part explanations | every high-severity finding | no (better with one) |
| Agent | `POST /agent`, `clauseguard agent`, box on `/compare` | no (planner fallback) |

**Design principle.** The classifiers are the source of truth for risk. The LLM rewords,
answers from retrieved clauses and plans tool calls; it never decides on its own whether a
clause is risky. Without an LLM (`CLAUSEGUARD_LLM` unset), every feature still works:
templates, extractive answers and a deterministic planner take over.

## Setup

```bash
make retrieval                       # embedder + re-ranker, pinned and checksum-verified (~180 MB)
export CLAUSEGUARD_LLM=anthropic     # optional: Claude answers, explanations and the agent
export ANTHROPIC_API_KEY=...         # or `ant auth login`
make serve
```

Model: `claude-opus-5-5` (override with `CLAUSEGUARD_LLM_MODEL`), with Anthropic's server-side
refusal fallback. Without the retrieval models, retrieval and matching fall back to TF-IDF.

## How each feature works

### Missing-protection check (`assistant/protections.py`, `configs/protections.yaml`)

A checklist per document type (6 for terms of service, 8 for privacy policies, 8 for
contracts), e.g. notice before the terms change, a data deletion right, a cap on liability. An
item is present when a unit carries one of its classifier labels, or a sentence matches one of
its patterns and none of its negative patterns ("no refunds", "without notice" and "cannot be
deleted" do not count). Conditional items are "not applicable" when the risk they protect
against is absent (an arbitration opt-out only matters when there is arbitration). Each
present item cites the clause that provides it. It checks presence, not adequacy.

### Retrieval (`assistant/index.py`, `assistant/embeddings.py`)

1. Each unit is indexed with its text plus, when flagged, its label names and definitions, so a
   question in everyday words ("can they change the terms?") reaches the clause the classifier
   recognised ("Unilateral change: ..."). The document's dominant proper name ("GitHub") is
   replaced by "the company" in units and question; without this, every unit mentioning the
   company looked similar to every question that did.
2. Candidates: 0.75 × MiniLM cosine (all-MiniLM-L6-v2, ONNX) + 0.25 × TF-IDF cosine; headings
   and fragments are pushed down; the top 40 go on.
3. A cross-encoder (ms-marco-MiniLM-L-6-v2, ONNX) re-ranks them.

On the 26 answerable evaluation questions this took the right clause into the top 3 from 19 to
24, and into the top 6 from 20 to 25 (measured while building it; the pure MiniLM baseline is
the "hybrid" mode).

### Ask the Document (`assistant/qa.py`)

The six best clauses go to Claude with their labels (never the whole document); the JSON answer
cites clause ids. Before answering, ClauseGuard verifies it: cited ids must be among the
retrieved clauses (others are removed), an answer that claims to be found must cite at least
one, and every number in the answer must appear in the question or the cited clauses. A reply
that fails is replaced by the extractive answer. When the best clause scores below the
calibrated threshold, the answer is "not in the document" and the LLM is not called.

### Comparison (`assistant/compare.py`)

Both documents are analysed by the same classifier and split into sentences (privacy
sentences keep their paragraph's clause id). Identical sentences pair first; the rest are
matched by embedding similarity with an optimal one-to-one assignment (similarity >= 0.70 is
the same clause, reworded). Changed sentences of privacy policies are re-classified on their
own, so a removed deletion right counts as a lost protection, not by its paragraph's label.
Each change is worse, better, mixed or neutral from the severities of both versions and the
checklist protections its wording gained or lost; the document verdict and the summary follow
from those and from protections lost or gained in the whole document.

### Suggestions and explanations (`explain/llm.py`, `configs/suggestions.yaml`)

The single explanation request now returns, per clause, what it says and what it means, and for
high-severity clauses two or three questions to ask and one or two points to consider. "Why it
was flagged" comes from the classifier (label, confidence, definition). Everything is length-
and number-checked; templates are the fallback.

### The agent (`assistant/agent.py`)

Claude with seven tools: `route_document`, `analyze_document`, `score_risk`,
`retrieve_clauses`, `check_missing_protections`, `compare_documents`, `explain_clauses`. Strict
tool schemas, at most 8 model turns and 16 tool calls, a 150-second budget. Tool results carry
only clauses, never whole documents. The final answer cites clauses as `[A:C12]`; each citation
must name a clause that exists and that a tool returned in this run, or it is removed and
reported. On any failure (API error, refusal, step limit) the planner runs instead: compare when
there are two documents, retrieve for a question, otherwise an analysis summary with the
missing protections.

## Evaluation

`make evaluate-assistant` writes `reports/generated/assistant_eval.md` (and `.json`, and
`assistant_ratings.csv` for the human ratings). Data in `eval/`:

- `qa_questions.yaml`: 32 questions on the three example documents (26 answerable with gold
  clauses, 6 the document does not address).
- `compare_pairs.yaml`: 5 pairs built from the examples by exact edits (12 real edits; one
  formatting-only pair and one reordered pair that should report nothing or almost nothing).
- `protections_gold.yaml`: hand-checked checklist statuses for the three examples (22 items)
  and the items the comparison edits change (3).

Results without an LLM (MiniLM + re-ranker, 22 Nov 2026, M2 Mac with 8 GB):

| Feature | Metric | Result |
|---|---|---|
| Retrieval | right clause at rank 1 / in top 3 / in top 6 | 81% / 92% / 96% |
| Q&A (extractive) | a cited clause supports the answer | 92% |
| Q&A (extractive) | unanswerable questions answered "not found" | 5/6 |
| Comparison | edits found / spurious changes | 12/12 / 0 |
| Comparison | risk direction of the edits that have one | 5/5 |
| Protection check | matches the hand-checked status | 25/25 |
| Latency | question (document already analysed) | 0.65 s median |
| Latency | analysis, cold (ToS / privacy / contract) | 8.6 / 9.2 / 4.0 s |

Known misses: "Does GitHub sell my personal data?" (the two clauses saying it does not sell
are ranked below more generic data clauses), the breach question on the contract (gold clause
at rank 4), and the confidentiality question on the contract (no such clause, but related
clauses score above the threshold; with Claude, the model sees them and can say not found).

With Claude configured, run the evaluation again for LLM answer accuracy and citation accuracy,
then fill in the rating sheet (correctness and faithfulness, 1 to 3) for the human ratings.

## Privacy and safety

- Documents are never stored; indexes and analyses live in an in-memory cache of recent
  documents only.
- Only retrieved or flagged clauses are sent to the LLM, never the whole document.
- Every output carries the "not legal advice" disclaimer; prompts forbid legal advice and any
  statement on enforceability or whether to sign.
