"""The ClauseGuard agent: Claude plans which tools to call for a request about one or two
documents, instead of a fixed pipeline.

Tools (all local, all backed by the existing NLP components):
  route_document            document-type router
  analyze_document          the fine-tuned clause classifiers (the source of truth for risk)
  score_risk                risk score, band and counts per severity and risk group
  retrieve_clauses          clause retrieval for a question (embeddings + re-ranker)
  check_missing_protections the missing-protection checklist
  compare_documents         clause matching across two documents
  explain_clauses           explanations and suggestions for specific clauses

Safety and reliability:
  - Fixed tool set with strict input schemas, at most MAX_STEPS model turns and
    MAX_TOOL_CALLS tool calls, and a wall-clock budget.
  - Tool results carry only the clauses a tool returns, never the whole document.
  - Grounding: the final answer cites clauses as [A:C12]. Before answering, every citation is
    checked: it must name a clause that exists and that a tool returned during this run.
    Invalid citations are removed and reported.
  - Fallback: without an LLM, or when it fails, a deterministic planner runs the same tools
    (compare two documents; answer a question; or summarise the analysis).
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from clauseguard.assistant.units import Citation, citation
from clauseguard.errors import InputError
from clauseguard.explain.llm import LLMSettings, make_client, with_fallback
from clauseguard.schema import DISCLAIMER, AnalysisResult

log = logging.getLogger(__name__)

MAX_STEPS = 8  # model turns
MAX_TOOL_CALLS = 16
TIME_BUDGET_S = 150.0
EFFORT = "medium"
MAX_MESSAGE_CHARS = 2000
DOCUMENT_IDS = ("A", "B")

SYSTEM = """You are ClauseGuard, an assistant that helps people understand, compare and act on \
legal documents (terms of service, privacy policies and contracts). The user has given you \
one document (A) or two (A and B; when comparing versions, A is the old one and B the new \
one). You cannot read the documents directly: use the tools.

How to work:
- The clause classifiers behind analyze_document, score_risk, compare_documents and \
check_missing_protections are the source of truth for what is risky. Report their findings; \
do not decide on your own that a clause is or is not risky.
- Use retrieve_clauses to find what a document says about a specific question, and \
explain_clauses for details and suggested questions on specific clauses.
- Call only the tools you need. When several calls are independent, make them together.

Your final answer:
- Plain English for a reader without legal training, at most about 150 words. Start with the \
direct answer; use a short list only when it helps.
- Base every statement about a document on tool results from this conversation, and cite \
the clause after the statement as [A:C12] (document and clause id exactly as the tools gave \
them). Never cite a clause that no tool returned.
- If the tools show the documents do not address the question, say so.
- Do not give legal advice, do not say whether a clause is legal or enforceable, and do not \
tell the user whether to sign. You may mention questions they could ask the other party."""

_CITATION = re.compile(r"\[\s*(?:(A|B)\s*[:\-]\s*)?(C\d+)\s*\]", re.IGNORECASE)


class AgentStep(BaseModel):
    tool: str
    input: dict
    ok: bool = True
    summary: str  # one line on what the tool returned


class AgentResult(BaseModel):
    message: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    steps: list[AgentStep] = Field(default_factory=list)
    source: Literal["llm", "planner"]
    documents: dict[str, str] = Field(default_factory=dict)  # id -> document type
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER


# --------------------------------------------------------------------------- tools


def tool_definitions(doc_ids: list[str]) -> list[dict]:
    doc = {"type": "string", "enum": doc_ids, "description": "Document id."}
    types = {"type": "string", "enum": ["tos", "privacy", "contract", "auto"]}

    def tool(name: str, description: str, properties: dict) -> dict:
        return {
            "name": name,
            "description": description,
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        }

    tools = [
        tool(
            "route_document",
            "Identify the type of a document (terms of service, privacy policy or contract) "
            "with the document-type router. Returns the suggested type and probabilities.",
            {"document": doc},
        ),
        tool(
            "analyze_document",
            "Run the fine-tuned clause classifiers on a document. Returns the risk score "
            "(0-100), counts per severity, the flagged clauses (most severe first) with their "
            "ids, labels and severity, and any warnings. document_type 'auto' lets the router "
            "choose; give a type only to override it.",
            {"document": doc, "document_type": types},
        ),
        tool(
            "score_risk",
            "The document's risk score and band, and the number of flagged clauses per "
            "severity and per risk group (rights and account, legal risk, personal data, money "
            "and commitments).",
            {"document": doc},
        ),
        tool(
            "retrieve_clauses",
            "Find the clauses of a document most relevant to a question or topic, ranked. "
            "Each has an id, text, classifier labels and a relevance score.",
            {
                "document": doc,
                "query": {"type": "string", "description": "A question or topic."},
                "k": {"type": "integer", "description": "How many clauses, 1 to 8."},
            },
        ),
        tool(
            "check_missing_protections",
            "Check the document against a checklist of protections a reader would expect "
            "(e.g. notice before changes, a data deletion right, a cap on liability). Returns "
            "each item as present (with the clause that provides it), missing or not "
            "applicable.",
            {"document": doc},
        ),
        tool(
            "explain_clauses",
            "Plain-language explanations of specific clauses (what they say, what they mean, "
            "why they were flagged) and, for high-severity ones, questions to ask the other "
            "party and points to consider.",
            {
                "document": doc,
                "clause_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Clause ids such as C12 (at most 8).",
                },
            },
        ),
    ]
    if len(doc_ids) > 1:
        tools.append(
            tool(
                "compare_documents",
                "Compare two documents of the same type (old and new version): clauses "
                "added, removed and changed, whether each change adds or removes risk, "
                "protections lost or gained, and the risk scores of both.",
                {"old_document": doc, "new_document": doc},
            )
        )
    return tools


def _clip(text: str, n: int = 400) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


class Session:
    """The documents of one agent run, analysed lazily, and the clauses tools have shown."""

    def __init__(
        self,
        documents: dict[str, str],
        pdfs: dict[str, bytes],
        document_type: str | None,
    ) -> None:
        ids = sorted(set(documents) | set(pdfs))
        if not ids or any(i not in DOCUMENT_IDS for i in ids) or ids[0] != "A":
            raise InputError("missing_input", "Give one document (A) or two (A and B).")
        self.ids = ids
        self.documents = documents
        self.pdfs = pdfs
        self.default_type = document_type or "auto"
        self.results: dict[str, AnalysisResult] = {}
        self.seen: dict[tuple[str, str], Citation] = {}  # (doc, clause id) -> clause

    def _source(self, doc: str) -> dict:
        if doc in self.pdfs:
            return {"pdf_bytes": self.pdfs[doc]}
        return {"text": self.documents[doc]}

    def result(self, doc: str, document_type: str | None = None) -> AnalysisResult:
        from clauseguard import pipeline

        wanted = document_type if document_type not in (None, "auto") else None
        current = self.results.get(doc)
        if current is not None and (wanted is None or current.document_type == wanted):
            return current
        chosen = wanted or self._preferred_type(doc)
        self.results[doc] = pipeline.analyze(chosen, **self._source(doc))
        return self.results[doc]

    def _preferred_type(self, doc: str) -> str:
        """The caller's type; else the type of the other document (comparisons); else auto."""
        if self.default_type != "auto":
            return self.default_type
        other = next((r for d, r in self.results.items() if d != doc), None)
        return other.document_type if other is not None else "auto"

    def index(self, doc: str):
        from clauseguard.assistant.index import get_index

        return get_index(self.result(doc))

    def remember(self, doc: str, cite: Citation) -> dict:
        self.seen[(doc, cite.clause_id)] = cite
        return {
            "id": f"{doc}:{cite.clause_id}",
            "text": _clip(cite.text),
            "labels": cite.labels,
            "severity": cite.severity,
        }

    def clause(self, doc: str, clause_id: str):
        return self.index(doc).unit(clause_id)


def _require(doc: str, session: Session) -> str:
    if doc not in session.ids:
        raise InputError("unknown_document", f"There is no document {doc}.")
    return doc


def run_tool(session: Session, name: str, args: dict) -> tuple[dict, str]:
    """(result for the model, one-line summary). Raises on bad input."""
    from clauseguard import pipeline
    from clauseguard.assistant.compare import compare
    from clauseguard.assistant.qa import MIN_SCORE

    if name == "route_document":
        doc = _require(args["document"], session)
        from clauseguard.ingestion.loader import load_pdf, load_text

        loaded = (
            load_pdf(session.pdfs[doc])
            if doc in session.pdfs
            else load_text(session.documents[doc])
        )
        detection = pipeline.detect(loaded)
        if detection is None:
            return {"available": False}, "router not installed"
        info = detection.as_dict()
        return info, f"{doc}: {info.get('document_type') or 'unsure'}"

    if name == "analyze_document":
        doc = _require(args["document"], session)
        result = session.result(doc, args.get("document_type"))
        findings = []
        weights = {"high": 3, "medium": 2, "low": 1, "protective": 0, "info": -1}
        for finding in sorted(result.findings, key=lambda f: -weights.get(f.severity, -1))[:15]:
            unit = session.index(doc).by_index.get(finding.unit_index)
            if unit is not None:
                findings.append(session.remember(doc, citation(unit)))
        out = {
            "document": doc,
            "document_type": result.document_type,
            "risk_score": result.risk_score,
            "risk_band": result.risk_band,
            "severity_counts": result.severity_counts,
            "flagged_clauses": findings,
            "flagged_total": len(result.findings),
            "warnings": result.warnings,
        }
        return (
            out,
            f"{doc}: {result.document_type_name}, risk {result.risk_score:.0f}/100, "
            f"{len(result.findings)} flagged",
        )

    if name == "score_risk":
        doc = _require(args["document"], session)
        result = session.result(doc)
        groups: dict[str, dict[str, int]] = {}
        for f in result.findings:
            groups.setdefault(f.risk_group_name, {}).setdefault(f.severity, 0)
            groups[f.risk_group_name][f.severity] += 1
        out = {
            "document": doc,
            "risk_score": result.risk_score,
            "risk_band": result.risk_band,
            "severity_counts": result.severity_counts,
            "by_risk_group": groups,
            "note": "0-100; 50 is as risky as a typical document of this type.",
        }
        return out, f"{doc}: {result.risk_score:.0f}/100 ({result.risk_band})"

    if name == "retrieve_clauses":
        doc = _require(args["document"], session)
        query = " ".join(str(args["query"]).split())[:500]
        if not query:
            raise InputError("missing_question", "The query is empty.")
        k = min(max(int(args.get("k") or 5), 1), 8)
        index = session.index(doc)
        hits = index.search(query, k=k)
        threshold = MIN_SCORE[index.kind]
        clauses = []
        for unit, score in hits:
            item = session.remember(doc, citation(unit, score))
            item["relevant"] = score >= threshold
            clauses.append(item)
        out = {"document": doc, "query": query, "clauses": clauses}
        if not any(c["relevant"] for c in clauses):
            out["note"] = "No clause looks relevant: the document may not address this."
        return out, f"{doc}: {len(clauses)} clauses for '{_clip(query, 60)}'"

    if name == "check_missing_protections":
        doc = _require(args["document"], session)
        result = session.result(doc)
        items = []
        for check in result.protection_check:
            item = {
                "protection": check.name,
                "status": check.status,
                "importance": check.importance,
            }
            if check.status == "missing":
                item["why_it_matters"] = check.why
            if check.evidence is not None:
                unit = session.clause(doc, check.evidence.clause_id)
                if unit is not None:
                    item["clause"] = session.remember(doc, citation(unit))["id"]
            items.append(item)
        missing = sum(i["status"] == "missing" for i in items)
        return {"document": doc, "checklist": items}, f"{doc}: {missing} missing"

    if name == "explain_clauses":
        doc = _require(args["document"], session)
        result = session.result(doc)
        by_unit = {}
        for f in result.findings:
            for i in range(f.unit_index, f.unit_index + f.n_units):
                by_unit[i] = f
        out = []
        for raw in list(args.get("clause_ids") or [])[:8]:
            cid = str(raw).split(":")[-1].strip().upper()
            unit = session.clause(doc, cid)
            if unit is None:
                out.append({"id": f"{doc}:{cid}", "error": "no such clause"})
                continue
            item = session.remember(doc, citation(unit))
            finding = by_unit.get(unit.index)
            if finding is None:
                item["flagged"] = False
            else:
                item["flagged"] = True
                parts = finding.explanation_parts
                item["explanation"] = {
                    "says": parts.says if parts else None,
                    "means": parts.means if parts else finding.explanation,
                    "why_flagged": parts.why if parts else None,
                }
                if finding.suggestions is not None:
                    item["questions_to_ask"] = finding.suggestions.questions
                    item["points_to_consider"] = finding.suggestions.points
            out.append(item)
        return {"document": doc, "clauses": out}, f"{doc}: {len(out)} clauses explained"

    if name == "compare_documents":
        old_doc = _require(args["old_document"], session)
        new_doc = _require(args["new_document"], session)
        if old_doc == new_doc:
            raise InputError("same_document", "Choose two different documents.")
        old = session.result(old_doc)
        new = session.result(new_doc, old.document_type)
        analyzer = pipeline.get_analyzer(new.document_type)
        comparison = compare(old, new, analyzer.classify_texts)
        changes = []
        for change in comparison.changes:
            if not change.risk_relevant and change.effect == "neutral":
                continue
            item = {"kind": change.kind, "effect": change.effect, "summary": change.summary}
            if change.old is not None:
                item["old"] = session.remember(old_doc, change.old)
            if change.new is not None:
                item["new"] = session.remember(new_doc, change.new)
            changes.append(item)
            if len(changes) >= 15:
                break
        out = {
            "old_document": old_doc,
            "new_document": new_doc,
            "verdict": comparison.verdict,
            "summary": comparison.summary,
            "counts": comparison.counts,
            "risk_relevant_changes": changes,
            "protections_lost": comparison.protections_lost,
            "protections_gained": comparison.protections_gained,
        }
        return out, f"{old_doc}→{new_doc}: {comparison.verdict}, {len(changes)} risk changes"

    raise InputError("unknown_tool", f"Unknown tool {name}.")


# --------------------------------------------------------------------------- answers


def verify_citations(text: str, session: Session) -> tuple[str, list[Citation], list[str]]:
    """Keep citations of clauses that exist and that a tool returned in this run; drop the
    rest. Bare [C12] means document A when there is only one document."""
    citations: dict[tuple[str, str], Citation] = {}
    invalid: list[str] = []

    def check(m: re.Match) -> str:
        doc = (m.group(1) or ("A" if len(session.ids) == 1 else "")).upper()
        cid = m.group(2).upper()
        key = (doc, cid)
        if doc in session.ids and key in session.seen and session.clause(doc, cid) is not None:
            cite = session.seen[key].model_copy(update={"document": doc})
            citations.setdefault(key, cite)
            return f"[{doc}:{cid}]" if len(session.ids) > 1 else f"[{cid}]"
        invalid.append(f"{doc + ':' if doc else ''}{cid}")
        return ""

    cleaned = _CITATION.sub(check, text)
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    warnings = []
    if invalid:
        warnings.append(
            "Removed citations that could not be verified against the documents: "
            + ", ".join(dict.fromkeys(invalid))
            + "."
        )
    return cleaned, list(citations.values()), warnings


def _looks_like_question(message: str) -> bool:
    first = message.strip().lower().split(" ", 1)[0]
    return "?" in message or first in {
        "can",
        "could",
        "does",
        "do",
        "is",
        "are",
        "will",
        "would",
        "what",
        "when",
        "where",
        "who",
        "why",
        "how",
        "which",
        "should",
        "may",
        "am",
    }


def plan(session: Session, message: str, steps: list[AgentStep]) -> tuple[str, list[str]]:
    """The deterministic fallback: (answer with citations, warnings)."""

    def call(name: str, args: dict) -> dict:
        out, summary = run_tool(session, name, args)
        steps.append(AgentStep(tool=name, input=args, summary=summary))
        return out

    def cite(item: dict) -> str:
        return f"[{item['id']}]" if len(session.ids) > 1 else f"[{item['id'].split(':')[1]}]"

    if len(session.ids) > 1:
        out = call("compare_documents", {"old_document": "A", "new_document": "B"})
        lines = list(out["summary"])
        cited = []
        for change in out["risk_relevant_changes"]:
            if change["effect"] in ("worse", "mixed") and len(cited) < 5:
                side = change.get("new") or change.get("old")
                cited.append(f"- {change['summary']} {cite(side)}")
        return "\n".join(lines + cited), []
    if _looks_like_question(message):
        out = call("retrieve_clauses", {"document": "A", "query": message, "k": 3})
        relevant = [c for c in out["clauses"] if c["relevant"]]
        if not relevant:
            return "The document does not appear to address this question.", []
        lines = ["These clauses look most relevant to your question:"]
        lines += [f"- {_clip(c['text'], 220)} {cite(c)}" for c in relevant]
        return "\n".join(lines), []
    analysis = call("analyze_document", {"document": "A", "document_type": session.default_type})
    protections = call("check_missing_protections", {"document": "A"})
    lines = [
        f"This {analysis['document_type']} document scores {analysis['risk_score']:.0f} out of "
        f"100 for risk ({analysis['risk_band']}), with {analysis['flagged_total']} flagged "
        "clauses."
    ]
    high = [c for c in analysis["flagged_clauses"] if c["severity"] == "high"][:4]
    if high:
        lines.append("The most serious ones:")
        lines += [f"- {c['labels'][0]}: {_clip(c['text'], 160)} {cite(c)}" for c in high]
    missing = [p["protection"] for p in protections["checklist"] if p["status"] == "missing"]
    if missing:
        lines.append("Protections not found: " + "; ".join(missing) + ".")
    return "\n".join(lines), []


class Agent:
    def __init__(self, settings: LLMSettings | None = None, client=None) -> None:
        self.settings = settings or LLMSettings.from_env()
        self._client = client

    def _get_client(self):
        if self._client is None:
            self._client = make_client(self.settings)
        return self._client

    def run(
        self,
        message: str,
        *,
        documents: dict[str, str],
        pdfs: dict[str, bytes] | None = None,
        document_type: str | None = None,
    ) -> AgentResult:
        started = time.perf_counter()
        message = " ".join((message or "").split())[:MAX_MESSAGE_CHARS]
        if len(message) < 3:
            raise InputError("missing_message", "Type what you would like to know.")
        session = Session(documents, pdfs or {}, document_type)
        steps: list[AgentStep] = []
        warnings: list[str] = []
        answer = None
        source = "planner"
        if self.settings.enabled:
            try:
                answer, llm_warnings = self._loop(session, message, steps, started)
                warnings += llm_warnings
                source = "llm"
            except Exception as exc:  # API failure, refusal, step limit: use the planner
                log.warning("agent LLM loop failed (%s: %s)", type(exc).__name__, exc)
                warnings.append(
                    "The AI assistant was unavailable, so a fixed set of checks was run instead."
                )
                steps.append(
                    AgentStep(tool="(fallback)", input={}, ok=False, summary=str(exc)[:200])
                )
        if answer is None:
            answer, plan_warnings = plan(session, message, steps)
            warnings += plan_warnings
        answer, citations, citation_warnings = verify_citations(answer, session)
        warnings += citation_warnings
        if not citations and session.seen and source == "llm":
            warnings.append("This answer does not cite specific clauses; check the document.")
        for doc, result in session.results.items():
            warnings += [f"Document {doc}: {w}" for w in result.warnings]
        return AgentResult(
            message=message,
            answer=answer,
            citations=citations,
            steps=steps,
            source=source,
            documents={d: r.document_type for d, r in session.results.items()},
            warnings=list(dict.fromkeys(warnings)),
            timings_ms={"total": round(1000 * (time.perf_counter() - started), 1)},
        )

    def _params(self, session: Session, messages: list) -> dict:
        documents = ", ".join(session.ids)
        params = {
            "model": self.settings.model,
            "max_tokens": 16000,
            "system": SYSTEM + f"\n\nDocuments available: {documents}.",
            "tools": tool_definitions(session.ids),
            "messages": messages,
            "output_config": {"effort": EFFORT},
        }
        return with_fallback(params, self.settings.model)

    def _loop(
        self, session: Session, message: str, steps: list[AgentStep], started: float
    ) -> tuple[str, list[str]]:
        hint = (
            f"Document type chosen by the user: {session.default_type}."
            if session.default_type != "auto"
            else "The document type was not given; the router chooses it."
        )
        messages: list = [{"role": "user", "content": f"{message}\n\n({hint})"}]
        client = self._get_client()
        calls = 0
        for _ in range(MAX_STEPS):
            if time.perf_counter() - started > TIME_BUDGET_S:
                raise RuntimeError("time budget exceeded")
            response = client.beta.messages.create(**self._params(session, messages))
            if response.stop_reason == "end_turn":
                text = "\n".join(b.text for b in response.content if b.type == "text").strip()
                if not text:
                    raise RuntimeError("empty answer")
                return text, []
            if response.stop_reason != "tool_use":  # refusal, max_tokens, ...
                raise RuntimeError(f"stop_reason={response.stop_reason}")
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                calls += 1
                args = block.input if isinstance(block.input, dict) else {}
                if calls > MAX_TOOL_CALLS:
                    content, ok, summary = "Tool call limit reached; answer now.", False, "limit"
                else:
                    try:
                        out, summary = run_tool(session, block.name, args)
                        content, ok = json.dumps(out, ensure_ascii=False), True
                    except InputError as exc:
                        content, ok, summary = f"Error: {exc.message}", False, exc.message
                    except Exception as exc:
                        log.warning("tool %s failed: %s", block.name, exc)
                        content, ok, summary = "Error: the tool failed.", False, str(exc)[:200]
                steps.append(AgentStep(tool=block.name, input=args, ok=ok, summary=summary))
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                        **({} if ok else {"is_error": True}),
                    }
                )
            messages.append({"role": "user", "content": results})
        raise RuntimeError("step limit reached")
