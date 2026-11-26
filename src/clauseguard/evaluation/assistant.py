"""Evaluation of the assistant features on hand-prepared data in ``eval/``.

- Q&A (eval/qa_questions.yaml): retrieval hit@k, answer and citation accuracy, correct "not in
  the document" answers, and a rating sheet for the human correctness/faithfulness ratings.
- Comparison (eval/compare_pairs.yaml): document pairs built from the examples by exact
  edits, so the true changes are known; edit recall, spurious changes, risk direction.
- Missing protections (eval/protections_gold.yaml): checklist accuracy on hand-checked
  documents.
- Latency of analysis, questions, comparison and (with an LLM) the agent.

Writes ``reports/generated/assistant_eval.{json,md}`` and ``assistant_ratings.csv``.
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import yaml

from clauseguard.assistant.compare import Comparison, normalise
from clauseguard.paths import _CODE_ROOT, reports_dir

EVAL_DIR = _CODE_ROOT / "eval"
SNIPPET = 80  # characters of an edit used to recognise it in a reported change


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _contains_any(text: str, needles: list[str]) -> bool:
    return any(_norm(n) in _norm(text) for n in needles)


def _load(name: str) -> dict:
    return yaml.safe_load((EVAL_DIR / name).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- pairs


def build_pair(pair: dict) -> tuple[str, str]:
    """(old text, new text) of a comparison pair, applying its edits in order."""
    old = (_CODE_ROOT / pair["base"]).read_text(encoding="utf-8")
    new = old
    for edit in pair["edits"]:
        kind = edit["kind"]
        if kind == "noise":
            new = new.replace(edit["find"], edit["replace"])
            continue
        anchor = edit.get("find") or edit.get("after")
        if new.count(anchor) != 1:
            raise ValueError(f"{pair['id']}: {anchor[:60]!r} must occur exactly once")
        if kind == "change":
            new = new.replace(edit["find"], edit["replace"])
        elif kind == "remove":
            new = new.replace(edit["find"], "")
        elif kind == "add":
            new = new.replace(edit["after"], edit["after"] + " " + edit["text"].lstrip(" "))
        elif kind == "move":
            if new.count(edit["after"]) != 1:
                raise ValueError(f"{pair['id']}: move target must occur exactly once")
            new = new.replace(edit["find"], "")
            new = new.replace(edit["after"], edit["after"] + "\n\n" + edit["find"] + "\n\n")
        else:
            raise ValueError(f"unknown edit kind {kind!r}")
    return old, new


def _part_of(fragment: str, whole: str) -> bool:
    """``fragment`` (a reported unit) is part of ``whole`` (an edit), or ``whole`` starts
    inside ``fragment``: either way the edit explains the reported change."""
    fragment, whole = normalise(fragment), normalise(whole)
    return bool(fragment) and (fragment in whole or whole[:SNIPPET] in fragment)


def _explains(edit: dict, change) -> bool:
    """Does a reported change correspond to this edit?"""
    if change.kind not in edit.get("accept", []):
        return False
    old = change.old.text if change.old else ""
    new = change.new.text if change.new else ""
    if edit["kind"] == "change":
        return _part_of(old, edit["find"]) or _part_of(new, edit["replace"])
    if edit["kind"] == "add":
        return _part_of(new, edit["text"])
    if edit["kind"] == "remove":
        return _part_of(old, edit["find"])
    return False


def score_comparison(pair: dict, comparison: Comparison) -> dict:
    edits = [e for e in pair["edits"] if e["kind"] in ("change", "add", "remove")]
    detected, effects = [], []
    explained: set[int] = set()
    for edit in edits:
        hits = [i for i, c in enumerate(comparison.changes) if _explains(edit, c)]
        explained.update(hits)
        detected.append(bool(hits))
        if "effect" in edit and hits:
            effects.append(comparison.changes[hits[0]].effect == edit["effect"])
        elif "effect" in edit:
            effects.append(False)
    spurious = [
        {
            "kind": c.kind,
            "old": c.old.text[:120] if c.old else None,
            "new": c.new.text[:120] if c.new else None,
            "similarity": c.similarity,
        }
        for i, c in enumerate(comparison.changes)
        if i not in explained
    ]
    return {
        "id": pair["id"],
        "edits": len(edits),
        "detected": sum(detected),
        "spurious": len(spurious),
        "spurious_changes": spurious,
        "effect_correct": sum(effects),
        "effect_total": len(effects),
        "reported": len(comparison.changes),
        "verdict": comparison.verdict,
        "summary": comparison.summary,
    }


# --------------------------------------------------------------------------- Q&A


def score_answer(question: dict, answer) -> dict:
    answerable = question.get("answerable", True)
    gold = question.get("gold", [])
    retrieved = [c.text for c in answer.retrieved]
    rank = next((i + 1 for i, t in enumerate(retrieved) if _contains_any(t, gold)), None)
    cited = [c.text for c in answer.citations]
    supported = [_contains_any(t, gold) for t in cited]
    return {
        "id": question["id"],
        "document": question["document"],
        "question": question["question"],
        "answerable": answerable,
        "answer": answer.answer,
        "source": answer.source,
        "found": answer.found,
        "citations": [c.clause_id for c in answer.citations],
        "retrieval_rank": rank,
        "citation_supported": bool(supported) and any(supported) if answerable else None,
        "all_citations_supported": bool(supported) and all(supported) if answerable else None,
        "correct_not_found": (not answer.found) if not answerable else None,
        "warnings": answer.warnings,
        "latency_ms": answer.timings_ms.get("total"),
    }


def _qa_metrics(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["answerable"]]
    neg = [r for r in rows if not r["answerable"]]

    def share(values) -> float | None:
        values = list(values)
        return round(sum(values) / len(values), 3) if values else None

    return {
        "questions": len(rows),
        "answerable": len(pos),
        "unanswerable": len(neg),
        "retrieval_hit@1": share(r["retrieval_rank"] == 1 for r in pos),
        "retrieval_hit@3": share(
            r["retrieval_rank"] is not None and r["retrieval_rank"] <= 3 for r in pos
        ),
        "retrieval_hit@6": share(r["retrieval_rank"] is not None for r in pos),
        "answered": share(r["found"] for r in pos),
        "citation_accuracy": share(r["citation_supported"] for r in pos),
        "citation_precision_strict": share(r["all_citations_supported"] for r in pos),
        "not_found_accuracy": share(r["correct_not_found"] for r in neg),
        "median_latency_ms": statistics.median(r["latency_ms"] for r in rows) if rows else None,
    }


# --------------------------------------------------------------------------- run


def evaluate(log: Callable[[str], None] = print, out_dir: Path | None = None) -> dict:
    from clauseguard import pipeline
    from clauseguard.assistant.embeddings import get_embedder, get_reranker

    out_dir = out_dir or reports_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    qa = _load("qa_questions.yaml")
    pairs = _load("compare_pairs.yaml")["pairs"]
    gold_protections = _load("protections_gold.yaml")
    llm = pipeline.get_explainer().settings.enabled
    report: dict = {
        "llm": llm,
        "embedder": get_embedder().kind,
        "reranker": get_reranker() is not None,
    }

    # Analysis latency (cold cache) and the documents used by the Q&A set
    pipeline.clear_cache()
    analysed, analysis_ms = {}, {}
    for doc_type, path in qa["documents"].items():
        started = time.perf_counter()
        analysed[doc_type] = pipeline.analyze(doc_type, path=_CODE_ROOT / path)
        analysis_ms[doc_type] = round(1000 * (time.perf_counter() - started), 1)
        log(f"analysed {path} in {analysis_ms[doc_type] / 1000:.1f} s")

    # Q&A
    rows = []
    for question in qa["questions"]:
        doc_type = question["document"]
        answer = pipeline.ask(
            doc_type, question["question"], text=None, path=_CODE_ROOT / qa["documents"][doc_type]
        )
        rows.append(score_answer(question, answer))
    report["qa"] = {"metrics": _qa_metrics(rows), "questions": rows}
    log(f"Q&A: {json.dumps(report['qa']['metrics'])}")

    # Comparison
    pair_rows, compare_ms = [], []
    for pair in pairs:
        old_text, new_text = build_pair(pair)
        started = time.perf_counter()
        comparison = pipeline.compare(pair["document_type"], old_text=old_text, new_text=new_text)
        compare_ms.append(1000 * (time.perf_counter() - started))
        row = score_comparison(pair, comparison)
        expected = gold_protections.get("pairs", {}).get(pair["id"], {})
        if expected:
            new_result = pipeline.analyze(pair["document_type"], text=new_text)
            status = {c.id: c.status for c in new_result.protection_check}
            row["protections_expected"] = len(expected)
            row["protections_correct"] = sum(status.get(k) == v for k, v in expected.items())
        pair_rows.append(row)
        log(
            f"compare {pair['id']}: {row['detected']}/{row['edits']} edits, "
            f"{row['spurious']} spurious"
        )
    edits = sum(r["edits"] for r in pair_rows)
    report["compare"] = {
        "metrics": {
            "pairs": len(pair_rows),
            "edits": edits,
            "edit_recall": round(sum(r["detected"] for r in pair_rows) / edits, 3)
            if edits
            else None,
            "spurious_changes": sum(r["spurious"] for r in pair_rows),
            "change_precision": round(
                sum(r["reported"] - r["spurious"] for r in pair_rows)
                / max(1, sum(r["reported"] for r in pair_rows)),
                3,
            ),
            "effect_accuracy": f"{sum(r['effect_correct'] for r in pair_rows)}/"
            f"{sum(r['effect_total'] for r in pair_rows)}",
            "median_latency_ms": round(statistics.median(compare_ms), 1),
        },
        "pairs": pair_rows,
    }
    log(f"compare: {json.dumps(report['compare']['metrics'])}")

    # Missing protections on the hand-checked documents
    prot_rows = []
    for path, spec in gold_protections["documents"].items():
        result = pipeline.analyze(spec["document_type"], path=_CODE_ROOT / path)
        status = {c.id: c.status for c in result.protection_check}
        for item, expected in spec["expected"].items():
            prot_rows.append(
                {"document": path, "item": item, "expected": expected, "got": status.get(item)}
            )
    for row in pair_rows:
        if "protections_expected" in row:
            prot_rows.append(
                {
                    "document": row["id"],
                    "item": "(pair items)",
                    "expected": row["protections_expected"],
                    "got": row["protections_correct"],
                }
            )
    item_rows = [r for r in prot_rows if r["item"] != "(pair items)"]
    correct = sum(r["expected"] == r["got"] for r in item_rows) + sum(
        r["got"] for r in prot_rows if r["item"] == "(pair items)"
    )
    total = len(item_rows) + sum(r["expected"] for r in prot_rows if r["item"] == "(pair items)")
    report["protections"] = {
        "metrics": {"items": total, "correct": correct, "accuracy": round(correct / total, 3)},
        "rows": prot_rows,
    }
    log(f"protections: {correct}/{total} correct")

    # Agent (only with an LLM: without one the deterministic planner runs)
    agent_rows = []
    old_text, new_text = build_pair(pairs[1])
    for message, docs in (
        (
            "Compare the old and new privacy policy and tell me if anything got worse.",
            {"A": old_text, "B": new_text},
        ),
        ("Can GitHub share my data with advertisers?", {"A": new_text}),
    ):
        started = time.perf_counter()
        run = pipeline.run_agent(message, documents=docs, document_type="privacy")
        agent_rows.append(
            {
                "message": message,
                "source": run.source,
                "steps": [s.tool for s in run.steps],
                "citations": [f"{c.document}:{c.clause_id}" for c in run.citations],
                "answer": run.answer,
                "warnings": run.warnings,
                "latency_ms": round(1000 * (time.perf_counter() - started), 1),
            }
        )
    report["agent"] = agent_rows

    ask_ms = [r["latency_ms"] for r in rows if r["latency_ms"] is not None]
    report["latency_ms"] = {
        "analysis_cold": analysis_ms,
        "question_median": round(statistics.median(ask_ms), 1) if ask_ms else None,
        "question_max": round(max(ask_ms), 1) if ask_ms else None,
        "comparison_median": report["compare"]["metrics"]["median_latency_ms"],
        "agent": [r["latency_ms"] for r in agent_rows],
    }

    (out_dir / "assistant_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    _write_rating_sheet(rows, out_dir / "assistant_ratings.csv")
    (out_dir / "assistant_eval.md").write_text(render_markdown(report), encoding="utf-8")
    log(f"wrote {out_dir / 'assistant_eval.md'}")
    return report


def _write_rating_sheet(rows: list[dict], path: Path) -> None:
    """One row per question for the human ratings (1 = wrong/unfaithful, 3 = right/faithful)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")  # LF, as in the rest of the repository
        writer.writerow(
            [
                "id",
                "question",
                "answer",
                "citations",
                "source",
                "correctness_1to3",
                "faithfulness_1to3",
                "notes",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["question"],
                    r["answer"],
                    " ".join(r["citations"]),
                    r["source"],
                    "",
                    "",
                    "",
                ]
            )


def _misses(rows: list[dict]) -> list[str]:
    """Markdown lines listing the questions answered wrongly, for error analysis."""
    wrong = [
        r
        for r in rows
        if (r["answerable"] and not r["citation_supported"])
        or (not r["answerable"] and not r["correct_not_found"])
    ]
    if not wrong:
        return ["Every question was handled correctly.", ""]
    lines = ["Questions handled wrongly:", ""]
    for r in wrong:
        if r["answerable"]:
            rank = r["retrieval_rank"]
            where = f"gold clause at rank {rank}" if rank else "gold clause not in the top 6"
            lines.append(
                f"- `{r['id']}` {r['question']} ({where}; cited {', '.join(r['citations'])})"
            )
        else:
            lines.append(f"- `{r['id']}` {r['question']} (not in the document, but answered)")
    return [*lines, ""]


def render_markdown(report: dict) -> str:
    qa, cmp, prot = (
        report["qa"]["metrics"],
        report["compare"]["metrics"],
        report["protections"]["metrics"],
    )
    mode = "Claude (LLM answers)" if report["llm"] else "no LLM (extractive answers)"
    lines = [
        "# Assistant evaluation",
        "",
        f"Answers: {mode}. Retrieval: {report['embedder']} embeddings"
        f"{' + cross-encoder re-ranking' if report['reranker'] else ''}.",
        "",
        "## Ask the Document",
        "",
        f"{qa['questions']} questions ({qa['answerable']} answerable, {qa['unanswerable']} not "
        "addressed by the document).",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Retrieval hit@1 / @3 / @6 | {qa['retrieval_hit@1']} / {qa['retrieval_hit@3']} / "
        f"{qa['retrieval_hit@6']} |",
        f"| Answered (answerable questions) | {qa['answered']} |",
        f"| Citation accuracy (a cited clause supports the answer) | {qa['citation_accuracy']} |",
        "| Strict citation precision (every cited clause is a gold clause) | "
        f"{qa['citation_precision_strict']} |",
        f'| Correct "not in the document" | {qa["not_found_accuracy"]} |',
        f"| Median latency per question | {qa['median_latency_ms']} ms |",
        "",
        *_misses(report["qa"]["questions"]),
        "Human ratings: fill in `assistant_ratings.csv` (correctness and faithfulness, 1-3).",
        "",
        "## Document comparison",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Pairs / edits | {cmp['pairs']} / {cmp['edits']} |",
        f"| Edit recall | {cmp['edit_recall']} |",
        f"| Change precision (reported changes that are real edits) | {cmp['change_precision']} |",
        f"| Spurious changes | {cmp['spurious_changes']} |",
        f"| Risk direction correct | {cmp['effect_accuracy']} |",
        f"| Median latency per comparison | {cmp['median_latency_ms']} ms |",
        "",
        "| Pair | Edits found | Spurious | Verdict |",
        "| --- | --- | --- | --- |",
    ]
    for r in report["compare"]["pairs"]:
        lines.append(
            f"| {r['id']} | {r['detected']}/{r['edits']} | {r['spurious']} | {r['verdict']} |"
        )
    lines += [
        "",
        "## Missing-protection check",
        "",
        f"{prot['correct']}/{prot['items']} checklist results match the hand-checked statuses "
        f"(accuracy {prot['accuracy']}).",
        "",
        "## Agent",
        "",
    ]
    for r in report["agent"]:
        lines.append(
            f"- **{r['message']}** ({r['source']}, {r['latency_ms']:.0f} ms; tools: "
            f"{', '.join(r['steps']) or 'none'})"
        )
        lines.append("  " + r["answer"].replace("\n", "\n  "))
    lat = report["latency_ms"]
    lines += [
        "",
        "## Latency",
        "",
        "- Analysis (cold): "
        + ", ".join(f"{k} {v / 1000:.1f} s" for k, v in lat["analysis_cold"].items()),
        f"- Question: median {lat['question_median']} ms, max {lat['question_max']} ms",
        f"- Comparison, including analysis of the new version (the old one is cached): "
        f"median {lat['comparison_median']} ms",
        f"- Agent: {', '.join(f'{v / 1000:.1f} s' for v in lat['agent'])}",
        "",
    ]
    return "\n".join(lines)
