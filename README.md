# ClauseGuard

ClauseGuard reads terms of service, privacy policies and contracts, flags clauses that could harm the reader, and explains each one in plain language. It is an awareness tool, not legal advice.

Each document type has its own analyzer, trained on its own dataset at that dataset's native level of annotation. A document-type router suggests the type (100% of held-out test documents, 99.4% of 100–200-word excerpts) and the user can always change it; unrelated text (news, articles) is recognised as such instead of being forced into a type:

| Document type | `--type` | Training data | Unit classified | Status |
|---|---|---|---|---|
| Terms of Service | `tos` | UNFAIR-ToS (LexGLUE) + CLAUDETTE document names | sentence | ✅ |
| Privacy Policy | `privacy` | OPP-115 (2-of-3 annotator majority, 3 sub-labels) | paragraph | ✅ |
| Contract | `contract` | CUAD v1 (expert spans → sentences, 19 clause types) | sentence | ✅ |

Every module works end to end on the CPU with its TF-IDF baseline. The transformer models
(DistilBERT, LEGAL-BERT, PrivBERT, DeBERTa-v3) are trained on a GPU
([docs/TRAINING.md](docs/TRAINING.md): Kaggle for the first session, Lambda for the second); the
app serves them through ONNX Runtime. A **browser extension** ([docs/EXTENSION.md](docs/EXTENSION.md))
highlights flagged clauses on any web page. A **joint model** (one encoder for all three
modules) is trained as an experiment and compared with the three specialists.

On top of the classifiers, an **interactive assistant** ([docs/ASSISTANT.md](docs/ASSISTANT.md))
answers questions about a document with cited clauses, checks which expected protections are
missing, compares two documents or versions, suggests questions to ask before agreeing, and
lets an agent (Claude with tool use) plan the analysis. The classifiers stay the source of
truth for risk; every feature also works without an LLM.

All results (classifier scores, robustness, speed, the assistant evaluation) are in
[reports/](reports/README.md).

See [docs/PLAN.md](docs/PLAN.md) for the full plan.

## Setup

```bash
uv sync          # installs Python 3.12 and every dependency (including torch)
make data        # downloads the datasets (SHA-256 verified) and builds unit tables + data cards
make train-cpu   # trains the majority and TF-IDF baselines for all modules and the router (~3 minutes)
make evaluate    # validation reports (per label, document level, clause recall)
make cv          # 5-fold cross-validation of the privacy baseline
make example     # analyses one sample document per type
make check       # lint + tests + smoke runs + GPU session in miniature: run before the GPU
make serve       # web UI + API on http://127.0.0.1:8000 (API docs at /docs)
make retrieval   # retrieval models for Q&A and comparison (~180 MB, checksum-verified)
make evaluate-assistant  # Q&A, comparison, missing-protection and latency evaluation
```

## Web app and API

`make serve` starts the web UI and REST API. The user uploads a PDF or text file (or pastes
text); the router pre-selects the document type, which the user can change; the result is the
highlighted document, the flagged clauses with three-part explanations (and, for high-severity
clauses, questions to ask), the risk score, the protection checklist, and an "Ask this
document" box. `/compare` compares two documents or versions and has an agent box for
requests about both. If the chosen type looks wrong, a warning says so.

The site has seven pages, all served by the same app with a shared header and footer
(`web/static/pages/`, `web/static/partials/`; light and dark themes, works on phones):
`/` (home), `/compare` (document comparison and the agent), `/analyze` (the analyser: risk gauge, severity tiles, risk by group, filters and
search, copy / download / print the report), `/how-it-works` (pipeline and all 40 categories,
from `/taxonomy`), `/models` (test results and live model status), `/extension` (download and
install the browser extension) and `/about` (privacy, limitations, data licences).

```bash
curl -F file=@agreement.pdf http://127.0.0.1:8000/analyze                 # type detected
curl -F document_type=tos -F "text=<terms.txt" http://127.0.0.1:8000/analyze
curl -F "text=<page.txt" http://127.0.0.1:8000/detect                       # just the type
curl -F document_type=privacy -F "text=<policy.txt" -F "question=Do they sell my data?" \
     http://127.0.0.1:8000/ask
curl -F document_type=tos -F "old_text=<old.txt" -F "new_text=<new.txt" http://127.0.0.1:8000/compare
curl -F "message=Did anything get worse?" -F "text=<old.txt" -F "text_b=<new.txt" \
     http://127.0.0.1:8000/agent
```

| Endpoint | Purpose |
|---|---|
| `GET /` | the web site (also `/analyze`, `/how-it-works`, `/models`, `/extension`, `/about`) |
| `POST /ask` | answer a question from the document's clauses, with verified citations |
| `POST /compare` | clauses added, removed and changed between two documents, and the risk direction |
| `POST /agent` | the agent: plans the tools to run for a request about one or two documents |
| `GET /taxonomy` | every category per document type, with severity and risk group |
| `GET /extension.zip` | the browser extension, zipped for "Load unpacked" |
| `GET /health` | which modules have a model (503 if none) |
| `GET /document-types` | the types to choose from |
| `POST /detect` | `file` or `text` → suggested type, confidence, probabilities (incl. "other") |
| `POST /analyze` | `file` or `text`, and `document_type` (`tos`, `privacy`, `contract`, or `auto`: the default) |
| `POST /analyze-combined` | run several analyzers on one document (`document_types=tos,privacy`; default all) |
| `POST /feedback` | `{document_type, model_run, label, agree}`; no document text is stored |

Errors return `{"error": {"code", "message"}}`: 422 for unusable input (empty, too short,
scanned PDF, not English, or `uncertain_document_type` / `unrelated_document` when the type
was left to the router and it isn't sure; these include the router's `detection`), 413 for
files over 20 MB, 503 when the module has no model. Browser extensions may call the API (CORS).

**Speed:** on a laptop CPU (Apple M2) a 5,000-word document takes about 4.5 s (ToS), 5.3 s
(contract) and 11 s (privacy). For ToS and contracts the TF-IDF baseline screens every sentence
first and the transformer reads only those with some chance of a label (35-45% of sentences;
>= 99% of the transformer's flags kept); texts are batched by token length to avoid padding.
Set `CLAUSEGUARD_SCREENING=off` to read every sentence.

**Explanations** come from templates. Set `CLAUSEGUARD_LLM=anthropic` (and an Anthropic API key)
to have Claude write them instead; only flagged clauses are sent, each answer is checked, and
any failure falls back to the template. Settings are in `src/clauseguard/explain/llm.py`.

**Monitoring:** every request is logged as metadata only (`logs/events.jsonl`, never the text);
`clauseguard monitor` summarises volume, errors, latency and feedback, and flags labels firing
much more or less often than on validation data.

## After the GPU session

On the GPU machine, `scripts/train_on_gpu.sh` ends with one archive. On the Mac:

```bash
uv run clauseguard results import clauseguard-results-tos-privacy-contract.tgz
make after-import   # results table, robustness, latency, packaged models in deploy/models
```

`results import` serves, per module, the better of the current model and the session's best
(on validation).

See [docs/TRAINING.md](docs/TRAINING.md) for the session itself (a ready-made Kaggle notebook,
`notebooks/train_on_gpu.ipynb`, runs `scripts/train_on_gpu.sh`) and
[docs/DEPLOY.md](docs/DEPLOY.md) for Docker and Hugging Face Spaces. The serving image has no
PyTorch: transformers run through ONNX Runtime.

## Commands

```bash
clauseguard data download all|tos|privacy|contract   # fetch + verify + extract
clauseguard data prepare tos                         # -> data/processed/tos/units.parquet
clauseguard data card tos                            # -> data/data_cards/tos.md
clauseguard train tos --model tfidf [--seed 42] [--smoke]
clauseguard smoke tos privacy contract               # tiny CPU run of every configured model
clauseguard cv privacy [--folds 5]                   # grouped cross-validation (TF-IDF)
clauseguard evaluate tos [--run ID] [--split test --final]
clauseguard models list tos | models select tos RUN_ID
clauseguard analyze FILE.pdf|FILE.txt [--type tos|privacy|contract|auto|all] [--json]
clauseguard detect FILE.pdf|FILE.txt                 # suggested document type
clauseguard ask FILE "Can they share my data?" [--type privacy] [--json]
clauseguard compare OLD NEW [--type tos] [--all] [--json]
clauseguard agent "Did anything get worse?" OLD [NEW] [--type tos] [--json]
clauseguard retrieval download | retrieval status    # embedder + re-ranker for Q&A/compare
clauseguard evaluate-assistant                       # -> reports/generated/assistant_eval.md
clauseguard router train                             # the document-type router (CPU)
clauseguard retune tos [--target-recall 0.9]         # re-tune a run's thresholds, no training
clauseguard screening tos [--flags-kept 0.99]        # TF-IDF screening for a transformer run
clauseguard joint train [--smoke] [--final] | joint report
clauseguard results pack OUT.tgz | results import FILE.tgz
clauseguard train-gpu tos privacy contract [--smoke]  # the GPU session (resumable)
clauseguard final-report tos privacy contract [--final]
clauseguard export-onnx tos | robustness tos | benchmark tos | llm-compare tos
clauseguard package-models deploy/models | serve | monitor [--hours 24]
```

Prefix commands with `uv run` (or activate `.venv`). Set `CLAUSEGUARD_DEBUG=1` to see full tracebacks.

- **Models:** `majority` and `tfidf` are trained on the CPU. The transformers (`distilbert`, `legal-bert`, `privbert`, `deberta` and their `-os` oversampling / `-r8` variants) are trained on a GPU; `--smoke` checks them on the CPU. `gpu_candidates` in each config lists what the next GPU session trains.
- **Thresholds:** tuned per label on validation. ToS and contracts favour recall (`target_any_recall`: the smallest F-beta reaching the target, keeping any-risk precision >= 0.70).
- **The test split** can only be evaluated with `--final`. Model and threshold choices use validation data only.
- **Which run is served:** the one chosen with `models select`, otherwise the best by validation macro-F1 (never the majority baseline).

## Output

`analyze` returns an `AnalysisResult` (see `src/clauseguard/schema.py`). It contains:

- the document type and the model run used;
- a 0–100 risk score and band;
- the protection checklist (`protection_check`): each expected protection present (with the clause that provides it), missing or not applicable;
- one finding per flagged clause, with its text, character offsets into the cleaned text, page (for PDFs), labels with confidence, risk group, severity, a plain-language explanation (also in three parts: what it says, what it means, why it was flagged) and, for high-severity clauses, suggested questions and points to consider;
- warnings and a disclaimer.

## Layout

```
configs/            tos.yaml, privacy.yaml, contract.yaml (labels, models, modifiers, data settings)
                    taxonomy.yaml (risk groups, severities, definitions, explanation templates)
                    protections.yaml (missing-protection checklist), suggestions.yaml
src/clauseguard/
  ingestion/        PDF extraction, cleaning (offset-preserving), sentence segmentation, language check
  data/             download manifest + downloader, dataset converters, unit tables, data cards
  models/           majority / TF-IDF / transformer, thresholds, training, run registry
  evaluation/       metrics, error analysis, reports
  scoring/          document risk score, severity modifiers and expected statements
  explain/          template explanations and suggestions, optional Claude explanations
  assistant/        protection checklist, retrieval, Q&A, comparison, the agent
  modules/          analyzer: segment -> classify -> findings -> score
  pipeline.py       analyze(document_type, text|path|pdf_bytes) with a result cache
  web/              FastAPI app + static web UI (no build step)
  gpu.py            the GPU training session
  router.py         document-type router (TF-IDF + logistic regression, with an "other" class)
  joint.py          the joint model over all three modules (experiment)
  results.py        pack results on a GPU machine, import them on the Mac
  deploy.py         package served models for the Docker image
  monitoring.py     metadata-only request log, drift summary
  cli.py
eval/               assistant evaluation data: questions, comparison pairs, protection statuses
configs/robustness/ hand-written paraphrase, negation and neutral cases per module
docs/               TRAINING.md (GPU sessions: Lambda, Kaggle), DEPLOY.md (Docker, Hugging Face
                    Spaces), EXTENSION.md (browser extension), ERROR_ANALYSIS.md, ASSISTANT.md
extension/          the browser extension (Chrome, Edge, Brave, Arc; Manifest V3)
notebooks/          train_on_gpu.ipynb (the Kaggle/Colab notebook)
scripts/            train_on_gpu.sh (the whole GPU job on any Linux GPU machine)
data/splits/        document-level split assignments (committed, reused on every rebuild)
data/data_cards/    generated data cards + samples for the manual conversion check (committed)
experiments/log.csv one row per training run (committed)
artifacts/          trained runs (not committed)
examples/           sample documents: GitHub Terms of Service and Privacy Statement (CC0),
                    a CUAD test-split contract (CC BY 4.0)
tests/
```

## Dataset licences

UNFAIR-ToS and CUAD are CC BY 4.0. OPP-115 is licensed for research, teaching and scholarship only. CLAUDETTE is used for research. The router's unrelated-text class uses AG News (research, non-commercial) and WikiText-2 (CC BY-SA 3.0). Raw data is downloaded, never committed.
