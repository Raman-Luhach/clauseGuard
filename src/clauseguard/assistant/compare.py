"""Document comparison: which clauses were added, removed or changed between two documents
(typically two versions of the same terms or policy), and whether the changes add risk.

Units: sentences for every document type. Privacy policies are classified by paragraph, so
each sentence there carries the clause id of its paragraph; comparing by sentence keeps an
edit to one sentence from showing up as a re-grouping of paragraphs. The sentences that were
added, removed or changed are then classified on their own by the same model (``classify``),
so a removed deletion right is judged as a protection, not by its paragraph's label.

Matching:
1. Units whose normalised text is identical are paired first (unchanged), in order.
2. The rest are matched by sentence-embedding similarity with an optimal one-to-one
   assignment (Hungarian algorithm); a pair at or above the model's threshold is the same
   clause, reworded ("changed"). Unmatched old units were removed, unmatched new ones added.

Both documents are analysed by the same classifier, so every change carries the risk labels
and severity of its old and new version; the comparison judges a change worse or better only
from those (the classifiers stay the source of truth), plus the missing-protection checklist
of each version.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from clauseguard.assistant.embeddings import get_embedder
from clauseguard.assistant.protections import protections_in
from clauseguard.assistant.units import (
    MIN_WORDS,
    RISKY,
    SEVERITY_WEIGHT,
    Citation,
    Unit,
    citation,
    document_units,
)
from clauseguard.config import load_module_config, load_taxonomy
from clauseguard.errors import InputError
from clauseguard.ingestion.segment import split_sentences
from clauseguard.schema import DISCLAIMER, AnalysisResult

# Similarity at or above which two different texts are the same clause, reworded. Set on
# the evaluation pairs (eval/compare_pairs.yaml, see docs/ASSISTANT.md).
SAME_CLAUSE = {"minilm": 0.70, "tfidf": 0.45}
Effect = Literal["worse", "better", "mixed", "neutral"]


class ClauseChange(BaseModel):
    kind: Literal["added", "removed", "changed"]
    old: Citation | None = None
    new: Citation | None = None
    similarity: float | None = None  # changed pairs only
    # From the classifier severities of the old and new version, and the checklist
    # protections whose wording the clause gained or lost.
    effect: Effect
    risk_relevant: bool  # either version was flagged, or a protection's wording changed
    protections_lost: list[str] = Field(default_factory=list)
    protections_gained: list[str] = Field(default_factory=list)
    summary: str


class Comparison(BaseModel):
    document_type: str
    document_type_name: str
    verdict: Literal["worse", "better", "mixed", "unchanged"]
    summary: list[str]
    old_risk_score: float | None
    new_risk_score: float | None
    old_risk_band: str | None
    new_risk_band: str | None
    old_severity_counts: dict[str, int]
    new_severity_counts: dict[str, int]
    counts: dict[str, int]  # added, removed, changed, unchanged
    changes: list[ClauseChange]  # most important first
    protections_lost: list[str] = Field(default_factory=list)
    protections_gained: list[str] = Field(default_factory=list)
    matching: str  # "minilm" or "tfidf"
    warnings: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    disclaimer: str = DISCLAIMER


def comparison_units(result: AnalysisResult) -> list[Unit]:
    """Sentence units of a document; for paragraph-level documents each sentence inherits
    its paragraph's index (clause id), labels and severity."""
    units = document_units(result)
    if load_module_config(result.document_type).unit_type == "sentence":
        return units
    out = []
    paragraphs = iter(units)
    current = next(paragraphs, None)
    for span in split_sentences(result.text):
        while current is not None and span.start >= current.end:
            current = next(paragraphs, None)
        inside = current is not None and current.start <= span.start < current.end
        if not inside or len(span.text.split()) < MIN_WORDS:
            continue  # headings and fragments, as in document_units
        out.append(
            Unit(
                index=current.index,
                text=span.text,
                start=span.start,
                end=span.end,
                labels=list(current.labels),
                label_ids=list(current.label_ids),
                severity=current.severity,
                page=current.page,
            )
        )
    return out


def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w%$€£]+", " ", text.lower()).split())


def _weight(unit: Unit | None) -> int:
    return SEVERITY_WEIGHT.get(unit.severity if unit else None, 0)


def _flagged(unit: Unit | None) -> bool:
    return unit is not None and unit.severity in (*RISKY, "protective")


def _describe(unit: Unit) -> str:
    if unit.severity in RISKY:
        return f"{unit.severity}-risk clause ({unit.labels[0]})"
    if unit.severity == "protective":
        return f"protection ({unit.labels[0]})"
    if unit.labels:
        return f"clause ({unit.labels[0]})"
    return "clause"


def _change(
    kind: str, old: Unit | None, new: Unit | None, sim: float | None, document_type: str
) -> ClauseChange:
    before, after = _weight(old), _weight(new)
    had = protections_in(document_type, old.text) if old else []
    has = protections_in(document_type, new.text) if new else []
    lost = [p for p in had if p not in has]
    gained = [p for p in has if p not in had]
    worse = after > before or bool(lost)
    better = after < before or bool(gained)
    effect: Effect = (
        "mixed" if worse and better else "worse" if worse else "better" if better else "neutral"
    )
    if kind == "added":
        summary = f"Added {_describe(new)}."
    elif kind == "removed":
        summary = f"Removed {_describe(old)}."
    elif old.severity == new.severity and old.labels[:1] == new.labels[:1]:
        summary = f"Reworded {_describe(new)}."
    else:
        summary = f"Changed from {_describe(old)} to {_describe(new)}."
    if lost:
        summary += f" No longer contains: {', '.join(lost)}."
    if gained:
        summary += f" Now contains: {', '.join(gained)}."
    return ClauseChange(
        kind=kind,
        old=citation(old, document="A") if old else None,
        new=citation(new, document="B") if new else None,
        similarity=None if sim is None else round(float(sim), 4),
        effect=effect,
        risk_relevant=_flagged(old) or _flagged(new) or bool(lost or gained),
        protections_lost=lost,
        protections_gained=gained,
        summary=summary,
    )


def match_units(
    old: list[Unit], new: list[Unit]
) -> tuple[list[tuple[int, int]], list[tuple[int, int, float]], str]:
    """(identical pairs, reworded pairs with similarity, embedder kind); indexes into the
    lists. Units in neither are removed (old) or added (new)."""
    from scipy.optimize import linear_sum_assignment

    by_text: dict[str, list[int]] = {}
    for j, unit in enumerate(new):
        by_text.setdefault(normalise(unit.text), []).append(j)
    identical, used_old, used_new = [], set(), set()
    for i, unit in enumerate(old):
        candidates = by_text.get(normalise(unit.text))
        if candidates:
            j = candidates.pop(0)
            identical.append((i, j))
            used_old.add(i)
            used_new.add(j)
    rest_old = [i for i in range(len(old)) if i not in used_old]
    rest_new = [j for j in range(len(new)) if j not in used_new]
    embedder = get_embedder()
    reworded = []
    if rest_old and rest_new:
        vectors = embedder.encode([old[i].text for i in rest_old] + [new[j].text for j in rest_new])
        sim = vectors[: len(rest_old)] @ vectors[len(rest_old) :].T
        rows, cols = linear_sum_assignment(-sim)
        threshold = SAME_CLAUSE[embedder.kind]
        for r, c in zip(rows, cols, strict=True):
            if sim[r, c] >= threshold:
                reworded.append((rest_old[r], rest_new[c], float(sim[r, c])))
    return identical, sorted(reworded), embedder.kind


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _names(changes: list[ClauseChange], side: str, limit: int = 3) -> str:
    names = []
    for change in changes:
        unit = getattr(change, side)
        if unit and unit.labels and unit.labels[0] not in names:
            names.append(unit.labels[0])
    shown = ", ".join(names[:limit]) + (", ..." if len(names) > limit else "")
    return f": {shown}" if shown else ""


def _summary(
    old: AnalysisResult,
    new: AnalysisResult,
    changes: list[ClauseChange],
    lost: list[str],
    gained: list[str],
    counts: dict[str, int],
) -> list[str]:
    lines = []
    if old.risk_score is not None and new.risk_score is not None:
        if round(new.risk_score) != round(old.risk_score):
            direction = "rose" if new.risk_score > old.risk_score else "fell"
            lines.append(
                f"The risk score {direction} from {old.risk_score:.0f} to {new.risk_score:.0f} "
                "(out of 100; higher means more clauses that may work against you)."
            )
        else:
            lines.append(f"The risk score stayed at {new.risk_score:.0f} out of 100.")
    for kind, effect, adjective, verb in (
        ("added", "worse", "risky ", "added"),
        ("changed", "worse", "", "changed and became riskier"),
        ("removed", "worse", "protective ", "removed"),
        ("removed", "better", "risky ", "removed"),
        ("changed", "better", "", "changed and became less risky"),
        ("added", "better", "protective ", "added"),
    ):
        group = [c for c in changes if c.kind == kind and c.effect == effect]
        if not group:
            continue
        n = len(group)
        side = "old" if kind == "removed" else "new"
        high = sum(1 for c in group if getattr(c, side) and getattr(c, side).severity == "high")
        detail = f" ({high} high-risk)" if high and effect == "worse" else ""
        line = f"{n} {adjective}{'clause was' if n == 1 else 'clauses were'} {verb}"
        lines.append(line + detail + _names(group, side) + ".")
    wording_lost = [
        p for p in dict.fromkeys(p for c in changes for p in c.protections_lost) if p not in lost
    ]
    if wording_lost:
        lines.append(
            "Edited or removed clauses no longer contain: " + ", ".join(wording_lost) + "."
        )
    for name in lost:
        lines.append(f"Protection no longer found anywhere in the document: {name}.")
    for name in gained:
        lines.append(f"New protection found: {name}.")
    mixed = [c for c in changes if c.effect == "mixed"]
    if mixed:
        lines.append(
            f"{_plural(len(mixed), 'clause')} changed in ways that both add and remove risk."
        )
    if not counts["added"] and not counts["removed"] and not counts["changed"]:
        lines.append("The two documents contain the same clauses.")
    elif not any(c.effect != "neutral" for c in changes) and not lost and not gained:
        lines.append(
            f"{_plural(counts['added'] + counts['removed'] + counts['changed'], 'clause')} "
            "changed, but none of the changes was flagged as adding or removing risk."
        )
    return lines


Classifier = Callable[[list[str]], list[tuple[list[str], str | None]]]


def _relabel(units: list[Unit], classify: Classifier) -> None:
    labels = load_taxonomy().labels
    for unit, (label_ids, severity) in zip(units, classify([u.text for u in units]), strict=True):
        unit.label_ids = label_ids
        unit.labels = [labels[lab].name for lab in label_ids]
        unit.severity = severity


def compare(
    old: AnalysisResult, new: AnalysisResult, classify: Classifier | None = None
) -> Comparison:
    """Compare two analysed documents of the same type (``old`` = A, ``new`` = B).
    ``classify`` labels single sentences; it is used for paragraph-level documents."""
    started = time.perf_counter()
    if old.document_type != new.document_type:
        raise InputError(
            "different_document_types",
            f"Both documents must be of the same type to compare them; the first is a "
            f"{old.document_type_name} and the second a {new.document_type_name}.",
        )
    old_units, new_units = comparison_units(old), comparison_units(new)
    identical, reworded, kind = match_units(old_units, new_units)
    matched_old = {i for i, _ in identical} | {i for i, _, _ in reworded}
    matched_new = {j for _, j in identical} | {j for _, j, _ in reworded}
    paragraphs = load_module_config(new.document_type).unit_type == "paragraph"
    if paragraphs and classify is not None:
        changed_old = [u for i, u in enumerate(old_units) if i not in {a for a, _ in identical}]
        changed_new = [u for j, u in enumerate(new_units) if j not in {b for _, b in identical}]
        _relabel(changed_old + changed_new, classify)
    doc_type = new.document_type
    changes = [_change("changed", old_units[i], new_units[j], s, doc_type) for i, j, s in reworded]
    changes += [
        _change("removed", u, None, None, doc_type)
        for i, u in enumerate(old_units)
        if i not in matched_old
    ]
    changes += [
        _change("added", None, u, None, doc_type)
        for j, u in enumerate(new_units)
        if j not in matched_new
    ]
    rank = {"worse": 0, "mixed": 1, "better": 2, "neutral": 3}

    def position(c: ClauseChange) -> int:
        return (c.new or c.old).char_start

    def importance(c: ClauseChange) -> tuple:
        severity = max(
            SEVERITY_WEIGHT.get(c.old.severity if c.old else None, 0),
            SEVERITY_WEIGHT.get(c.new.severity if c.new else None, 0),
        )
        return (rank[c.effect], not c.risk_relevant, -severity, position(c))

    changes.sort(key=importance)
    old_checks = {c.id: c for c in old.protection_check}
    new_checks = {c.id: c for c in new.protection_check}
    lost = [
        c.name
        for cid, c in old_checks.items()
        if c.status == "present" and new_checks.get(cid) and new_checks[cid].status == "missing"
    ]
    gained = [
        c.name
        for cid, c in new_checks.items()
        if c.status == "present" and old_checks.get(cid) and old_checks[cid].status == "missing"
    ]
    counts = {
        "added": sum(c.kind == "added" for c in changes),
        "removed": sum(c.kind == "removed" for c in changes),
        "changed": len(reworded),
        "unchanged": len(identical),
    }
    worse = sum(c.effect in ("worse", "mixed") for c in changes) + len(lost)
    better = sum(c.effect in ("better", "mixed") for c in changes) + len(gained)
    verdict = (
        "mixed" if worse and better else "worse" if worse else "better" if better else "unchanged"
    )
    warnings = []
    if kind == "tfidf":
        warnings.append(
            "Clauses were matched by shared words only (the sentence-embedding model is not "
            "installed), so reworded clauses may show as removed and added."
        )
    return Comparison(
        document_type=new.document_type,
        document_type_name=new.document_type_name,
        verdict=verdict,
        summary=_summary(old, new, changes, lost, gained, counts),
        old_risk_score=old.risk_score,
        new_risk_score=new.risk_score,
        old_risk_band=old.risk_band,
        new_risk_band=new.risk_band,
        old_severity_counts=old.severity_counts,
        new_severity_counts=new.severity_counts,
        counts=counts,
        changes=changes,
        protections_lost=lost,
        protections_gained=gained,
        matching=kind,
        warnings=warnings,
        timings_ms={"matching": round(1000 * (time.perf_counter() - started), 1)},
    )


def similarity_matrix(texts_a: list[str], texts_b: list[str]) -> np.ndarray:
    """Cosine similarities between two lists of texts (for evaluation and tests)."""
    vectors = get_embedder().encode([*texts_a, *texts_b])
    return vectors[: len(texts_a)] @ vectors[len(texts_a) :].T
