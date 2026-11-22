"""Optional plain-language explanations from Claude, with the templates as the fallback.

Only the flagged clauses are sent (never the whole document), together with the category the
classifier assigned and its definition. The model never decides whether a clause is risky; it
only rewords what the classifier found. One request covers a whole document, and its JSON
output is constrained by a schema. Each clause gets a three-part explanation (what it says,
what it means for the reader; the analyzer adds why it was flagged) and, for high-severity
clauses, questions to ask and points to consider. Everything is checked before use (length,
and no numbers that are not in the clause); anything that fails, and any API error, timeout
or refusal, falls back to the templates.

Configuration (environment variables):
  CLAUSEGUARD_LLM          "anthropic" to enable; anything else (default "none") disables it
  CLAUSEGUARD_LLM_MODEL    default "claude-opus-5-5"
  CLAUSEGUARD_LLM_EFFORT   default "low" (one or two plain sentences need little reasoning)
  CLAUSEGUARD_LLM_TIMEOUT  seconds per request, default 30
  CLAUSEGUARD_LLM_MAX      most clauses explained per document, default 30 (most severe first)
Credentials come from the usual Anthropic sources (ANTHROPIC_API_KEY, `ant auth login`, ...).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import OrderedDict
from dataclasses import dataclass

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
# Models that accept Anthropic's server-side refusal fallback (`fallbacks: "default"`).
SERVER_FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-fable-5-1",
    "claude-sonnet-5-5",
}
MAX_WORDS = 60
CACHE_SIZE = 2048

SYSTEM = """You explain clauses from legal documents (terms of service, privacy policies and \
contracts) to people without legal training.

For each clause you receive its id, its text, the category a classifier assigned, that \
category's definition, and whether to suggest next steps. For every clause write:
- says: one short sentence (at most 30 words) restating what the clause says, in everyday \
English.
- means: one or two short sentences (at most 40 words) on what it means for the reader in \
practice.
- questions and points: only when suggest is true, otherwise empty lists. Two or three \
short, neutral questions the reader could ask the other party about this clause, and one or \
two points to consider before agreeing (each at most 25 words).

Rules:
- Use only what the clause says. Do not add facts, numbers, names, places or time periods that \
are not in the clause.
- Do not give legal advice and do not say whether the clause is legal or enforceable; do not \
tell the reader to sign or not to sign.
- Do not argue with the category; if the clause only loosely matches it, explain what the \
clause actually says.
- Address the reader as "you" and the company or other party as "the company" or "the other \
party", unless the clause names them.
- Return an entry for every id you were given."""

SCHEMA = {
    "type": "object",
    "properties": {
        "explanations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "says": {"type": "string"},
                    "means": {"type": "string"},
                    "questions": {"type": "array", "items": {"type": "string"}},
                    "points": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "says", "means", "questions", "points"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["explanations"],
    "additionalProperties": False,
}
PART_WORDS = (3, 45)  # words in "says" and "means"
SUGGESTION_WORDS = (3, 30)
MAX_SUGGESTIONS = 3


@dataclass(frozen=True)
class LLMSettings:
    provider: str = "none"
    model: str = DEFAULT_MODEL
    effort: str = "low"
    timeout: float = 30.0
    max_clauses: int = 30

    @classmethod
    def from_env(cls) -> LLMSettings:
        return cls(
            provider=os.environ.get("CLAUSEGUARD_LLM", "none").strip().lower(),
            model=os.environ.get("CLAUSEGUARD_LLM_MODEL", DEFAULT_MODEL),
            effort=os.environ.get("CLAUSEGUARD_LLM_EFFORT", "low"),
            timeout=float(os.environ.get("CLAUSEGUARD_LLM_TIMEOUT", "30")),
            max_clauses=int(os.environ.get("CLAUSEGUARD_LLM_MAX", "30")),
        )

    @property
    def enabled(self) -> bool:
        return self.provider == "anthropic"


@dataclass(frozen=True)
class Clause:
    text: str
    category: str
    definition: str
    suggest: bool = False  # ask for questions and points (high-severity clauses)


@dataclass(frozen=True)
class Explanation:
    says: str
    means: str
    questions: tuple[str, ...] = ()
    points: tuple[str, ...] = ()

    @property
    def has_suggestions(self) -> bool:
        return bool(self.questions and self.points)


_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def acceptable(explanation: str, clause: str, words: tuple[int, int] = (3, MAX_WORDS)) -> bool:
    """Within the word limits, and every number it mentions appears in the clause."""
    n = len(explanation.split())
    if not words[0] <= n <= words[1]:
        return False
    clause_numbers = {n.replace(",", "") for n in _NUMBER.findall(clause)}
    return all(n.replace(",", "") in clause_numbers for n in _NUMBER.findall(explanation))


def _clean(text) -> str:
    return " ".join(str(text).split())


def validate(item: dict, clause: Clause) -> Explanation | None:
    """The model's entry for a clause, or None when the explanation fails the checks.
    Invalid suggestions are dropped (the template ones are used instead)."""
    says, means = _clean(item.get("says", "")), _clean(item.get("means", ""))
    if not (
        acceptable(says, clause.text, PART_WORDS) and acceptable(means, clause.text, PART_WORDS)
    ):
        return None
    questions: tuple[str, ...] = ()
    points: tuple[str, ...] = ()
    if clause.suggest:
        q = [_clean(x) for x in item.get("questions", [])][:MAX_SUGGESTIONS]
        p = [_clean(x) for x in item.get("points", [])][:MAX_SUGGESTIONS]
        if q and p and all(acceptable(x, clause.text, SUGGESTION_WORDS) for x in q + p):
            questions, points = tuple(q), tuple(p)
    return Explanation(says, means, questions, points)


def request_params(settings: LLMSettings, clauses: list[Clause]) -> dict:
    """Arguments for ``client.beta.messages.create`` (kept separate so tests can check them)."""
    payload = [
        {
            "id": i,
            "clause": c.text,
            "category": c.category,
            "definition": c.definition,
            "suggest": c.suggest,
        }
        for i, c in enumerate(clauses)
    ]
    params = {
        "model": settings.model,
        "max_tokens": 16000,
        "system": SYSTEM,
        "messages": [
            {
                "role": "user",
                "content": "Explain these clauses:\n" + json.dumps(payload, ensure_ascii=False),
            }
        ],
        "output_config": {
            "effort": settings.effort,
            "format": {"type": "json_schema", "schema": SCHEMA},
        },
    }
    return with_fallback(params, settings.model)


def with_fallback(params: dict, model: str) -> dict:
    """Add Anthropic's server-side refusal fallback where the model supports it: the
    recommended fallback model takes over if a safety classifier declines the request."""
    if model in SERVER_FALLBACK_MODELS:
        params["betas"] = ["server-side-fallback-2026-07-01"]
        params["fallbacks"] = "default"
    return params


def make_client(settings: LLMSettings):
    import anthropic

    return anthropic.Anthropic(timeout=settings.timeout, max_retries=1)


def structured_params(
    settings: LLMSettings, system: str, content: str, schema: dict, *, effort: str | None = None
) -> dict:
    """A single request whose JSON answer is constrained by ``schema``."""
    params = {
        "model": settings.model,
        "max_tokens": 16000,
        "system": system,
        "messages": [{"role": "user", "content": content}],
        "output_config": {
            "effort": effort or settings.effort,
            "format": {"type": "json_schema", "schema": schema},
        },
    }
    return with_fallback(params, settings.model)


def run_structured(client, params: dict) -> dict:
    """Send ``params`` and return the parsed JSON; raises on refusal, truncation or bad JSON."""
    response = client.beta.messages.create(**params)
    if response.stop_reason != "end_turn":  # refusal, max_tokens, ...
        raise RuntimeError(f"stop_reason={response.stop_reason}")
    text = next(block.text for block in response.content if block.type == "text")
    return json.loads(text)


class Explainer:
    def __init__(self, settings: LLMSettings | None = None, client=None) -> None:
        self.settings = settings or LLMSettings.from_env()
        self._client = client
        self._cache: OrderedDict[str, Explanation] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    def _get_client(self):
        if self._client is None:
            self._client = make_client(self.settings)
        return self._client

    def _key(self, clause: Clause) -> str:
        raw = f"{self.settings.model}\x00{clause.category}\x00{clause.suggest}\x00{clause.text}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def explain(self, clauses: list[Clause]) -> list[Explanation | None]:
        """One explanation per clause, or None where the template should be used."""
        results: list[Explanation | None] = [None] * len(clauses)
        if not self.enabled or not clauses:
            return results
        todo = []
        for i, clause in enumerate(clauses[: self.settings.max_clauses]):
            cached = self._cache.get(self._key(clause))
            if cached is not None:
                results[i] = cached
            else:
                todo.append(i)
        if not todo:
            return results
        try:
            answers = self._call([clauses[i] for i in todo])
        except Exception as exc:  # network, auth, rate limit, timeout, bad JSON: use templates
            log.warning(
                "LLM explanations unavailable (%s: %s); using templates", type(exc).__name__, exc
            )
            return results
        for local_id, item in answers.items():
            if not 0 <= local_id < len(todo):
                continue
            i = todo[local_id]
            explanation = validate(item, clauses[i])
            if explanation is not None:
                results[i] = explanation
                self._cache[self._key(clauses[i])] = explanation
                while len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        return results

    def _call(self, clauses: list[Clause]) -> dict[int, dict]:
        reply = run_structured(self._get_client(), request_params(self.settings, clauses))
        return {int(item["id"]): item for item in reply["explanations"]}
