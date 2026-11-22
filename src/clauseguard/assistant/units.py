"""The units (sentences or paragraphs) of an analysed document, with stable clause ids.

The analyzer segments ``AnalysisResult.text`` deterministically, so the units are rebuilt from
the result instead of being sent with every response. Clause ``C12`` is unit 11 (0-based), the
same numbering as ``Finding.unit_index``; each unit carries the labels and severity of the
finding that covers it, if any.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from clauseguard.config import load_module_config
from clauseguard.ingestion.segment import split_paragraphs, split_sentences
from clauseguard.schema import AnalysisResult

MIN_WORDS = 3  # shorter units (headings, list markers) are not useful as clauses

# Risk direction of a severity, used to compare clauses: protective clauses count against risk.
SEVERITY_WEIGHT = {"high": 3, "medium": 2, "low": 1, "info": 0, None: 0, "protective": -1}
RISKY = ("high", "medium", "low")


@dataclass
class Unit:
    index: int  # 0-based, as Finding.unit_index
    text: str
    start: int  # offsets into AnalysisResult.text
    end: int
    labels: list[str] = field(default_factory=list)  # label names, primary first
    label_ids: list[str] = field(default_factory=list)
    severity: str | None = None
    page: int | None = None
    explanation: str | None = None

    @property
    def clause_id(self) -> str:
        return clause_id(self.index)

    @property
    def risky(self) -> bool:
        return self.severity in RISKY


class Citation(BaseModel):
    """A clause of the document, as shown to the user and checked against the text."""

    clause_id: str
    text: str
    char_start: int
    char_end: int
    page: int | None = None
    labels: list[str] = []
    severity: str | None = None
    score: float | None = None  # retrieval or match score, when there is one
    document: str | None = None  # "A" / "B" when several documents are involved


def clause_id(index: int) -> str:
    return f"C{index + 1}"


_ID = re.compile(r"^C(\d+)$")


def parse_clause_id(value: str) -> int | None:
    """0-based unit index of ``C12``-style ids (also accepts ``c12`` and ``12``), else None."""
    value = value.strip().upper()
    if value.isdigit():
        value = "C" + value
    m = _ID.match(value)
    return int(m.group(1)) - 1 if m and int(m.group(1)) >= 1 else None


def segment_text(text: str, document_type: str):
    cfg = load_module_config(document_type)
    if cfg.unit_type == "paragraph":
        return split_paragraphs(
            text, min_words=cfg.paragraph_min_words, max_words=cfg.paragraph_max_words
        )
    return split_sentences(text)


def document_units(result: AnalysisResult) -> list[Unit]:
    """Every unit of the document with at least MIN_WORDS words, in document order."""
    spans = segment_text(result.text, result.document_type)
    units = {
        i: Unit(index=i, text=s.text, start=s.start, end=s.end)
        for i, s in enumerate(spans)
        if len(s.text.split()) >= MIN_WORDS
    }
    for finding in result.findings:
        for i in range(finding.unit_index, finding.unit_index + finding.n_units):
            unit = units.get(i)
            if unit is None:
                continue
            unit.labels = [lab.name for lab in finding.labels]
            unit.label_ids = [lab.label for lab in finding.labels]
            unit.severity = finding.severity
            unit.page = finding.page
            unit.explanation = finding.explanation
    return list(units.values())


def citation(unit: Unit, score: float | None = None, document: str | None = None) -> Citation:
    return Citation(
        clause_id=unit.clause_id,
        text=unit.text,
        char_start=unit.start,
        char_end=unit.end,
        page=unit.page,
        labels=unit.labels,
        severity=unit.severity,
        score=None if score is None else round(float(score), 4),
        document=document,
    )
