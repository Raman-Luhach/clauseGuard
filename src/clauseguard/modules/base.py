"""The analyzer: segment a document, classify each unit, build findings, score.

One class serves every module; differences live in ``configs/<module>.yaml``: the unit type
(sentence or paragraph), the text style the model expects, severity modifiers (privacy
sub-labels), statements a document should contain (privacy protections), and whether
adjacent flags with the same label are merged (contracts, whose clauses span sentences).
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

from clauseguard.assistant.protections import CheckUnit, check_protections
from clauseguard.assistant.units import MIN_WORDS as CHECK_MIN_WORDS
from clauseguard.config import load_module_config, load_taxonomy
from clauseguard.explain.llm import Clause, Explainer
from clauseguard.explain.suggestions import template_suggestions
from clauseguard.explain.templates import compose_explanation, template_explanation
from clauseguard.ingestion.loader import Document
from clauseguard.ingestion.normalize import unfair_tos_style
from clauseguard.ingestion.segment import Span, is_classifiable, split_paragraphs, split_sentences
from clauseguard.models.base import load_model, serving_model_dir
from clauseguard.models.runs import read_json, resolve_run
from clauseguard.models.screening import load_screen, screen_scores
from clauseguard.monitoring import BORDERLINE_MARGIN
from clauseguard.schema import (
    AnalysisResult,
    ExplanationParts,
    Finding,
    LabelScore,
    ModelInfo,
    Suggestions,
)
from clauseguard.scoring.risk_score import raw_risk, risk_band, score_from_raw
from clauseguard.scoring.rules import effective_severity, statements

SHOWN_SEVERITIES = ("high", "medium", "low", "protective", "info")


class Analyzer:
    def __init__(
        self,
        module: str,
        run_id: str | None = None,
        device: str = "auto",
        explainer: Explainer | None = None,
    ) -> None:
        self.cfg = load_module_config(module)
        self.explainer = explainer
        self.taxonomy = load_taxonomy()
        self.run_path: Path = resolve_run(module, run_id, self.cfg.selection_metric)
        self.meta = read_json(self.run_path / "meta.json")
        self.model = load_model(serving_model_dir(self.run_path), device=device)
        by_label = read_json(self.run_path / "thresholds.json")
        self.thresholds = np.array([by_label[label] for label in self.cfg.label_ids])
        self.risk_k = float(self.meta.get("risk_score_k") or self.cfg.risk_score_k)
        # TF-IDF screening (models/screening.py): the transformer reads only units that the
        # fast model gives some chance of a label. CLAUSEGUARD_SCREENING=off reads every unit.
        screening_on = os.environ.get("CLAUSEGUARD_SCREENING", "on").lower() != "off"
        self.screen = load_screen(self.run_path) if screening_on else None

    def predict(self, texts: list[str]) -> tuple[np.ndarray, int]:
        """Probabilities for every text, and how many the main model actually read."""
        if self.screen is None or not texts:
            return self.model.predict_proba(texts), len(texts)
        screen_model, min_score = self.screen
        keep = np.flatnonzero(screen_scores(screen_model, texts) >= min_score)
        probs = np.zeros((len(texts), len(self.cfg.label_ids)), dtype=np.float32)
        if len(keep):
            probs[keep] = self.model.predict_proba([texts[i] for i in keep])
        return probs, len(keep)

    def segment(self, doc: Document) -> list[Span]:
        if self.cfg.unit_type == "paragraph":
            return split_paragraphs(
                doc.text,
                min_words=self.cfg.paragraph_min_words,
                max_words=self.cfg.paragraph_max_words,
            )
        return split_sentences(doc.text)

    def model_text(self, text: str) -> str:
        return unfair_tos_style(text) if self.cfg.text_style == "unfair_tos" else text

    def _finding(
        self, index: int, span: Span, scores: np.ndarray, flagged: set[str], doc: Document
    ) -> Finding | None:
        label_ids = self.cfg.label_ids
        weights = self.taxonomy.severity_weights
        shown: dict[str, tuple[str, list[str], float]] = {}
        for label in flagged:
            severity, notes = effective_severity(self.cfg, self.taxonomy, label, flagged)
            if severity in SHOWN_SEVERITIES:
                shown[label] = (severity, notes, float(scores[label_ids.index(label)]))
        if not shown:
            return None
        primary = max(shown, key=lambda lab: (weights.get(shown[lab][0], 0.0), shown[lab][2]))
        ordered = [
            primary,
            *sorted((lab for lab in shown if lab != primary), key=lambda lab: -shown[lab][2]),
        ]
        info = self.taxonomy.labels[primary]
        finding = Finding(
            module=self.cfg.module,
            unit_type=self.cfg.unit_type,
            unit_index=index,
            text=span.text,
            char_start=span.start,
            char_end=span.end,
            page=doc.page_of(span.start),
            labels=[
                LabelScore(
                    label=lab,
                    name=self.taxonomy.labels[lab].name,
                    score=round(shown[lab][2], 4),
                    severity=shown[lab][0],
                )
                for lab in ordered
            ],
            risk_group=info.risk_group,
            risk_group_name=self.taxonomy.risk_groups[info.risk_group].name,
            severity=shown[primary][0],
            explanation=template_explanation(ordered, notes=shown[primary][1]),
            explanation_parts=ExplanationParts(
                means=template_explanation(ordered, notes=shown[primary][1]),
                why=self._why(primary, shown[primary][2]),
            ),
        )
        if finding.severity == "high":
            questions, points = template_suggestions(primary)
            finding.suggestions = Suggestions(questions=questions, points=points)
        finding._notes = shown[primary][1]
        return finding

    def _why(self, label: str, score: float) -> str:
        info = self.taxonomy.labels[label]
        return f"Flagged as {info.name} ({score:.0%} confidence): {info.definition}"

    def classify_texts(self, texts: list[str]) -> list[tuple[list[str], str | None]]:
        """(shown label ids, primary first; severity) for each text classified on its own,
        with the same thresholds and severity rules as a full analysis. Used to label single
        sentences of paragraph-level documents (document comparison)."""
        if not texts:
            return []
        probs, _ = self.predict([self.model_text(t) for t in texts])
        weights = self.taxonomy.severity_weights
        out = []
        for row in probs:
            flagged = {self.cfg.label_ids[j] for j in np.flatnonzero(row >= self.thresholds)}
            shown = {}
            for label in flagged:
                severity, _ = effective_severity(self.cfg, self.taxonomy, label, flagged)
                if severity in SHOWN_SEVERITIES:
                    shown[label] = (severity, float(row[self.cfg.label_ids.index(label)]))
            if not shown:
                out.append(([], None))
                continue
            primary = max(shown, key=lambda lab: (weights.get(shown[lab][0], 0.0), shown[lab][1]))
            others = sorted(
                (lab for lab in shown if lab != primary), key=lambda lab: -shown[lab][1]
            )
            out.append(([primary, *others], shown[primary][0]))
        return out

    def _explain_with_llm(self, findings: list[Finding]) -> None:
        """Replace template explanations (and, for high-severity findings, suggestions) with
        LLM ones where the LLM gives a valid answer."""
        if self.explainer is None or not self.explainer.enabled or not findings:
            return
        weights = self.taxonomy.severity_weights
        order = sorted(
            range(len(findings)), key=lambda i: (-weights.get(findings[i].severity, 0.0), i)
        )
        clauses = []
        for i in order:
            info = self.taxonomy.labels[findings[i].labels[0].label]
            clauses.append(
                Clause(
                    findings[i].text,
                    info.name,
                    info.definition,
                    suggest=findings[i].severity == "high",
                )
            )
        for i, result in zip(order, self.explainer.explain(clauses), strict=True):
            if result is None:
                continue
            finding = findings[i]
            labels = [lab.label for lab in finding.labels]
            finding.explanation = compose_explanation(result.means, labels, finding._notes)
            finding.explanation_source = "llm"
            finding.explanation_parts = ExplanationParts(
                says=result.says,
                means=compose_explanation(result.means, labels, finding._notes),
                why=self._why(labels[0], finding.labels[0].score),
            )
            if finding.severity == "high" and result.has_suggestions:
                finding.suggestions = Suggestions(
                    questions=list(result.questions), points=list(result.points), source="llm"
                )

    def _merge_adjacent(self, findings: list[Finding], doc: Document) -> list[Finding]:
        """Join consecutive units flagged with the same primary label into one finding."""
        merged: list[Finding] = []
        for finding in findings:
            last = merged[-1] if merged else None
            if (
                last is not None
                and finding.unit_index == last.unit_index + last.n_units
                and finding.labels[0].label == last.labels[0].label
            ):
                scores = {lab.label: lab for lab in last.labels}
                for lab in finding.labels:
                    if lab.label not in scores or lab.score > scores[lab.label].score:
                        scores[lab.label] = lab
                labels = [scores[last.labels[0].label]] + sorted(
                    (lab for key, lab in scores.items() if key != last.labels[0].label),
                    key=lambda lab: -lab.score,
                )
                merged[-1] = last.model_copy(
                    update={
                        "text": doc.text[last.char_start : finding.char_end],
                        "char_end": finding.char_end,
                        "labels": labels,
                        "n_units": last.n_units + 1,
                    }
                )
            else:
                merged.append(finding)
        return merged

    def analyze(self, doc: Document) -> AnalysisResult:
        started = time.perf_counter()
        spans = self.segment(doc)
        units = [
            (i, s) for i, s in enumerate(spans) if is_classifiable(s.text, self.cfg.min_unit_words)
        ]
        segmented = time.perf_counter()
        probs, n_read = self.predict([self.model_text(s.text) for _, s in units])
        predicted = time.perf_counter()

        label_ids = self.cfg.label_ids
        present: set[str] = set()
        findings = []
        flag_counts: Counter[str] = Counter()
        borderline = 0
        unit_flags: dict[int, set[str]] = {}
        for (i, span), row in zip(units, probs, strict=True):
            hits = np.flatnonzero(row >= self.thresholds)
            flagged = {label_ids[j] for j in hits}
            unit_flags[i] = flagged
            flag_counts.update(flagged)
            borderline += int((row[hits] < self.thresholds[hits] + BORDERLINE_MARGIN).sum())
            present |= flagged
            finding = self._finding(i, span, row, flagged, doc)
            if finding is not None:
                findings.append(finding)
        if self.cfg.merge_adjacent:
            findings = self._merge_adjacent(findings, doc)
        self._explain_with_llm(findings)
        explained = time.perf_counter()
        found, missing, extra_risk = statements(self.cfg, self.taxonomy, present)
        protection_check = check_protections(
            self.cfg.module,
            [
                CheckUnit(i, s.text, s.start, s.end, unit_flags.get(i, set()), doc.page_of(s.start))
                for i, s in enumerate(spans)
                if len(s.text.split()) >= CHECK_MIN_WORDS
            ],
        )
        items = [(lab.label, lab.severity, lab.score) for f in findings for lab in f.labels]
        score = score_from_raw(raw_risk(items, extra=extra_risk), self.risk_k)
        warnings = list(doc.warnings)
        if not present:
            warnings.append(
                f"No clauses typical of a {self.cfg.display_name} document were found. If this is "
                "a different kind of document, choose another document type."
            )
        return AnalysisResult(
            document_type=self.cfg.module,
            document_type_name=self.cfg.display_name,
            model=ModelInfo(
                run_id=self.meta["run_id"],
                model=self.meta["model"],
                trained_at=self.meta.get("created_at"),
            ),
            n_units=len(spans),
            n_words=doc.n_words,
            n_pages=doc.n_pages,
            risk_score=score,
            risk_band=risk_band(score),
            severity_counts=dict(Counter(f.severity for f in findings)),
            findings=findings,
            protections_found=found,
            protections_missing=missing,
            protection_check=protection_check,
            warnings=warnings,
            timings_ms={
                "segmentation": round(1000 * (segmented - started), 1),
                "classification": round(1000 * (predicted - segmented), 1),
                "findings_and_explanations": round(1000 * (explained - predicted), 1),
                "total": round(1000 * (time.perf_counter() - started), 1),
            },
            text=doc.text,
            diagnostics={
                "classified_units": len(units),
                "units_read_by_model": n_read,  # fewer than classified when screening is on
                "borderline_flags": borderline,
                "flags": dict(flag_counts),
            },
        )
