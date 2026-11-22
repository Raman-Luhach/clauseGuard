"""Ask the Document: answers grounded in retrieved clauses, with verified citations.

1. Retrieve the clauses most similar to the question (``index.py``).
2. If Claude is configured, send only those clauses (with their classifier labels) and ask for
   a JSON answer that cites clause ids, or says the clauses do not answer the question.
3. Verify before answering: every cited id must be one of the retrieved clauses, an answer
   that claims to be found must cite at least one, and every number in the answer must
   appear in the question or the cited clauses. Invalid citations are dropped; an answer
   that fails the checks is replaced by the extractive answer.
4. Without Claude (or when it fails), the extractive answer lists the most relevant clauses,
   or says that nothing relevant was found.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

from clauseguard.assistant.index import DocumentIndex
from clauseguard.assistant.units import Citation, Unit, citation
from clauseguard.explain.llm import (
    LLMSettings,
    make_client,
    run_structured,
    structured_params,
)
from clauseguard.schema import DISCLAIMER

log = logging.getLogger(__name__)

TOP_K = 6  # clauses sent to the model
SHOWN_EXTRACTIVE = 3  # clauses shown by the extractive answer
# A best retrieval score below this means the document has nothing on the question, and the
# model is not asked. Per ranking mode (cross-encoder logits, or cosine similarities); set
# on eval/qa_questions.yaml, where every answerable question scores above it (see
# docs/ASSISTANT.md). Questions just above it still go to the model, which can say not found.
MIN_SCORE = {"rerank": -3.0, "hybrid": 0.35, "tfidf": 0.04}
MAX_QUESTION_CHARS = 500
EFFORT = "low"

SYSTEM = """You answer questions about one legal document (terms of service, a privacy \
policy or a contract) for a reader without legal training.

You receive the reader's question and clauses retrieved from the document. Each clause has an \
id such as C12, its text, and the risk labels a classifier gave it (possibly none).

Rules:
- Use only the clauses you were given. Do not use outside knowledge about the company, the \
law, or what such documents usually say.
- If the clauses do not answer the question, set found to false and say in one sentence that \
the document does not appear to address it. Do not guess.
- Otherwise answer in one to four short sentences of plain English, addressing the reader as \
"you". Put the id of each clause you rely on in square brackets after the statement it \
supports, like [C12], and list those ids in cited_clause_ids.
- Do not add numbers, amounts, periods, names or places that are not in the clauses.
- Do not give legal advice, and do not say whether a clause is legal or enforceable."""

SCHEMA = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "cited_clause_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["found", "answer", "cited_clause_ids"],
    "additionalProperties": False,
}

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_BRACKET_ID = re.compile(r"\s*\[(C\d+)\]", re.IGNORECASE)


class Answer(BaseModel):
    question: str
    answer: str
    found: bool  # False: the document does not appear to address the question
    source: Literal["llm", "extractive"]
    citations: list[Citation] = Field(default_factory=list)  # clauses the answer relies on
    retrieved: list[Citation] = Field(default_factory=list)  # what the retriever returned
    retrieval: str = "rerank"  # "rerank" (MiniLM + TF-IDF, cross-encoder), "hybrid", "tfidf"
    document_type: str
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def clause_payload(units: list[Unit]) -> str:
    return json.dumps(
        [{"id": u.clause_id, "text": u.text, "labels": u.labels} for u in units],
        ensure_ascii=False,
    )


def request_params(settings: LLMSettings, question: str, units: list[Unit]) -> dict:
    content = (
        f"Question: {question}\n\nClauses retrieved from the document:\n{clause_payload(units)}"
    )
    return structured_params(settings, SYSTEM, content, SCHEMA, effort=EFFORT)


def verify(
    reply: dict, question: str, retrieved: list[Unit]
) -> tuple[str, bool, list[Unit], list[str]] | None:
    """(answer, found, cited units, warnings) when the reply passes the checks, else None."""
    by_id = {u.clause_id: u for u in retrieved}
    warnings = []
    answer = " ".join(str(reply.get("answer", "")).split())
    found = bool(reply.get("found"))
    ids = [str(i).strip().upper() for i in reply.get("cited_clause_ids", [])]
    ids += [m.upper() for m in _BRACKET_ID.findall(answer)]
    cited: list[Unit] = []
    for cid in dict.fromkeys(ids):  # unique, in order
        if cid in by_id:
            cited.append(by_id[cid])
        else:
            warnings.append(f"Removed a citation to {cid}, which is not among the clauses found.")

    def keep_valid(m: re.Match) -> str:
        return m.group(0) if m.group(1).upper() in by_id else ""

    answer = _BRACKET_ID.sub(keep_valid, answer).strip()
    if not answer:
        return None
    if not found:
        return answer, False, [], warnings
    if not cited:
        return None  # claims an answer but cites nothing that exists
    allowed = _numbers(question) | set().union(*(_numbers(u.text) for u in cited))
    if not _numbers(_BRACKET_ID.sub(" ", answer)) <= allowed:  # clause ids are not numbers
        return None  # a number that is not in the cited clauses
    return answer, True, cited, warnings


def extractive(question: str, hits: list[tuple[Unit, float]], threshold: float):
    relevant = [(u, s) for u, s in hits if s >= threshold][:SHOWN_EXTRACTIVE]
    if not relevant:
        return (
            "ClauseGuard couldn't find a clause in this document that addresses your question.",
            False,
            [],
        )
    return (
        "These clauses of the document are the most relevant to your question; read them "
        "for the details.",
        True,
        relevant,
    )


class QuestionAnswerer:
    def __init__(self, settings: LLMSettings | None = None, client=None) -> None:
        self.settings = settings or LLMSettings.from_env()
        self._client = client

    def _get_client(self):
        if self._client is None:
            self._client = make_client(self.settings)
        return self._client

    def answer(self, index: DocumentIndex, question: str) -> Answer:
        started = time.perf_counter()
        question = " ".join(question.split())[:MAX_QUESTION_CHARS]
        hits = index.search(question, k=TOP_K)
        retrieved_at = time.perf_counter()
        threshold = MIN_SCORE[index.kind]
        best = hits[0][1] if hits else 0.0
        warnings: list[str] = []
        result = None
        if self.settings.enabled and best >= threshold:
            units = [u for u, _ in hits]
            try:
                reply = run_structured(
                    self._get_client(), request_params(self.settings, question, units)
                )
                result = verify(reply, question, units)
                if result is None:
                    warnings.append(
                        "The generated answer could not be checked against the document, so "
                        "the relevant clauses are shown instead."
                    )
            except Exception as exc:  # network, auth, refusal, bad JSON: extractive answer
                log.warning("LLM answer unavailable (%s: %s)", type(exc).__name__, exc)
                warnings.append("Automatic answers are unavailable right now.")
        scores = {u.clause_id: s for u, s in hits}
        if result is not None:
            text, found, cited, extra = result
            warnings += extra
            source = "llm"
            citations = [citation(u, scores.get(u.clause_id)) for u in cited]
        else:
            text, found, relevant = extractive(question, hits, threshold)
            source = "extractive"
            citations = [citation(u, s) for u, s in relevant]
        return Answer(
            question=question,
            answer=text,
            found=found,
            source=source,
            citations=citations,
            retrieved=[citation(u, s) for u, s in hits],
            retrieval=index.kind,
            document_type=index.result.document_type,
            warnings=warnings,
            timings_ms={
                "retrieval": round(1000 * (retrieved_at - started), 1),
                "total": round(1000 * (time.perf_counter() - started), 1),
            },
        )
