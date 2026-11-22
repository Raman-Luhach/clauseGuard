"""Missing-protection check: which protections a reader would expect are in the document.

The checklist lives in ``configs/protections.yaml`` (one list per document type). An item is
present when a unit carries one of its classifier labels (optionally with a confirming
pattern), or when a sentence matches one of its patterns and none of its negative patterns.
Evidence prefers a classifier label over a pattern. The check runs inside the analyzer, which
knows every label predicted for every unit (including labels the report hides).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clauseguard.config import _read_yaml, load_module_config
from clauseguard.schema import ProtectionCheck, ProtectionEvidence

CONFIG_FILE = "protections.yaml"
_SENTENCE_BREAK = re.compile(r"(?<=[.!?;])\s+|\n+")


class ProtectionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    importance: Literal["high", "medium"]
    why: str
    labels: list[str] = Field(default_factory=list)
    label_patterns: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)
    negative_patterns: list[str] = Field(default_factory=list)
    applies_if_labels: list[str] = Field(default_factory=list)
    applies_if_patterns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> ProtectionSpec:
        if not self.labels and not self.patterns:
            raise ValueError(f"{self.id}: needs labels or patterns")
        for pattern in (
            self.label_patterns + self.patterns + self.negative_patterns + self.applies_if_patterns
        ):
            re.compile(pattern)
        return self


@dataclass(frozen=True)
class _Compiled:
    spec: ProtectionSpec
    labels: frozenset[str]
    label_patterns: tuple[re.Pattern, ...]
    patterns: tuple[re.Pattern, ...]
    negative: tuple[re.Pattern, ...]
    applies_labels: frozenset[str]
    applies_patterns: tuple[re.Pattern, ...]


def _compile(patterns: Iterable[str]) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


@cache
def load_checklist(document_type: str) -> tuple[_Compiled, ...]:
    """The compiled checklist of a document type (empty when the type has none)."""
    raw = _read_yaml(CONFIG_FILE) or {}
    known = set(load_module_config(document_type).label_ids)
    items = []
    seen = set()
    for entry in raw.get(document_type, []):
        spec = ProtectionSpec.model_validate(entry)
        if spec.id in seen:
            raise ValueError(f"{CONFIG_FILE}: duplicate id {spec.id!r} for {document_type}")
        seen.add(spec.id)
        unknown = (set(spec.labels) | set(spec.applies_if_labels)) - known
        if unknown:
            raise ValueError(f"{CONFIG_FILE}: {spec.id} uses unknown labels {sorted(unknown)}")
        items.append(
            _Compiled(
                spec=spec,
                labels=frozenset(spec.labels),
                label_patterns=_compile(spec.label_patterns),
                patterns=_compile(spec.patterns),
                negative=_compile(spec.negative_patterns),
                applies_labels=frozenset(spec.applies_if_labels),
                applies_patterns=_compile(spec.applies_if_patterns),
            )
        )
    return tuple(items)


@dataclass
class CheckUnit:
    index: int
    text: str
    start: int
    end: int
    labels: set[str]
    page: int | None = None


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_BREAK.split(text) if s.strip()]


def _positive_sentence(
    text: str, patterns: tuple[re.Pattern, ...], negative: tuple[re.Pattern, ...]
) -> bool:
    """Some sentence of ``text`` matches a pattern and no negative pattern."""
    for sentence in _sentences(text):
        if any(p.search(sentence) for p in patterns) and not any(
            n.search(sentence) for n in negative
        ):
            return True
    return False


def _evidence(unit: CheckUnit, source: str) -> ProtectionEvidence:
    from clauseguard.assistant.units import clause_id

    return ProtectionEvidence(
        clause_id=clause_id(unit.index),
        text=unit.text,
        char_start=unit.start,
        char_end=unit.end,
        page=unit.page,
        source=source,
    )


def _applies(item: _Compiled, units: list[CheckUnit]) -> bool:
    if not item.applies_labels and not item.applies_patterns:
        return True
    return any(
        unit.labels & item.applies_labels or any(p.search(unit.text) for p in item.applies_patterns)
        for unit in units
    )


def _find(item: _Compiled, units: list[CheckUnit]) -> ProtectionEvidence | None:
    if item.labels:
        for unit in units:
            if not unit.labels & item.labels:
                continue
            if not item.label_patterns or _positive_sentence(
                unit.text, item.label_patterns, item.negative
            ):
                return _evidence(unit, "classifier")
    if item.patterns:
        for unit in units:
            if _positive_sentence(unit.text, item.patterns, item.negative):
                return _evidence(unit, "rule")
    return None


def check_protections(document_type: str, units: list[CheckUnit]) -> list[ProtectionCheck]:
    """Every checklist item of the document type: present (with evidence), missing, or not
    applicable. Missing high-importance items come first, then missing medium ones, then the
    rest in checklist order."""
    results = []
    for item in load_checklist(document_type):
        spec = item.spec
        if not _applies(item, units):
            status, evidence = "not_applicable", None
        else:
            evidence = _find(item, units)
            status = "present" if evidence is not None else "missing"
        results.append(
            ProtectionCheck(
                id=spec.id,
                name=spec.name,
                importance=spec.importance,
                status=status,
                why=spec.why,
                evidence=evidence,
            )
        )
    rank = {("missing", "high"): 0, ("missing", "medium"): 1}
    return sorted(results, key=lambda r: rank.get((r.status, r.importance), 2))


def protections_in(document_type: str, text: str) -> list[str]:
    """Names of the checklist protections whose wording (patterns, not labels) appears in
    ``text``; used to tell whether an edited clause gained or lost a protection."""
    return [
        item.spec.name
        for item in load_checklist(document_type)
        if item.patterns and _positive_sentence(text, item.patterns, item.negative)
    ]


def missing(checks: list[ProtectionCheck]) -> list[ProtectionCheck]:
    return [c for c in checks if c.status == "missing"]
