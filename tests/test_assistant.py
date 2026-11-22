"""The assistant: missing-protection check, Q&A with citations, comparison, agent, evaluation.

Everything here runs without network access: tiny TF-IDF classifiers (conftest), the TF-IDF
retrieval fallback (no retrieval models under the temporary home), and fake Anthropic clients.
Tests marked slow use the real retrieval models when they are installed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from clauseguard import pipeline
from clauseguard.assistant.agent import Agent, Session, run_tool, verify_citations
from clauseguard.assistant.compare import compare, normalise
from clauseguard.assistant.index import dominant_names, get_index
from clauseguard.assistant.protections import (
    CheckUnit,
    check_protections,
    load_checklist,
    protections_in,
)
from clauseguard.assistant.qa import QuestionAnswerer, verify
from clauseguard.assistant.units import clause_id, document_units, parse_clause_id
from clauseguard.cli import app as cli_app
from clauseguard.errors import InputError
from clauseguard.evaluation.assistant import _load, build_pair, score_comparison
from clauseguard.explain.llm import LLMSettings
from clauseguard.paths import _CODE_ROOT
from clauseguard.web.app import create_app
from tests.test_pipeline import TOS_TEXT

ON = LLMSettings(provider="anthropic")
OFF = LLMSettings(provider="none")


def _units(document_type: str, sentences: list[str], labels=None) -> list[CheckUnit]:
    labels = labels or {}
    units, pos = [], 0
    for i, text in enumerate(sentences):
        units.append(CheckUnit(i, text, pos, pos + len(text), set(labels.get(i, ()))))
        pos += len(text) + 1
    return units


def _status(checks) -> dict[str, str]:
    return {c.id: c.status for c in checks}


# --------------------------------------------------------------------------- protections


@pytest.mark.parametrize("document_type", ["tos", "privacy", "contract"])
def test_checklists_load_and_are_well_formed(document_type):
    items = load_checklist(document_type)
    assert len(items) >= 6
    assert len({i.spec.id for i in items}) == len(items)


@pytest.mark.parametrize(
    ("sentence", "item", "present"),
    [
        (
            "We will notify you by email 30 days before any change to these terms.",
            "notice_of_changes",
            True,
        ),
        ("We may change these terms at any time without notice.", "notice_of_changes", False),
        ("You can cancel your subscription at any time.", "right_to_cancel", True),
        ("You cannot cancel your subscription during the first year.", "right_to_cancel", False),
        ("If you cancel within 14 days you get a full refund.", "refunds", True),
        ("All fees are non-refundable.", "refunds", False),
        ("There will be no refunds for partial months.", "refunds", False),
        ("You can download a copy of your data from the settings page.", "data_export", True),
        ("You may not export your content.", "data_export", False),
    ],
)
def test_tos_patterns_respect_negation(sentence, item, present):
    status = _status(check_protections("tos", _units("tos", [sentence])))
    assert (status[item] == "present") is present


def test_privacy_patterns_and_labels():
    sentences = [
        "You may request deletion of your personal data at any time.",
        "Your data cannot be deleted once it has been submitted.",
        "We do not sell your personal information.",
    ]
    status = _status(check_protections("privacy", _units("privacy", sentences)))
    assert status["data_deletion"] == "present" and status["sale_of_data"] == "present"
    assert status["access_to_data"] == "missing"
    # a classifier label alone is evidence too, and is preferred over a pattern
    checks = check_protections(
        "privacy",
        _units("privacy", ["Some paragraph about choices."], {0: {"privacy:user_choice"}}),
    )
    choice = next(c for c in checks if c.id == "opt_out_choices")
    assert choice.status == "present" and choice.evidence.source == "classifier"
    assert choice.evidence.clause_id == "C1"


def test_conditional_items_and_ordering():
    no_arbitration = _status(check_protections("tos", _units("tos", ["Hello there friend."])))
    assert no_arbitration["arbitration_opt_out"] == "not_applicable"
    checks = check_protections(
        "tos",
        _units("tos", ["Disputes are settled by binding arbitration."], {0: {"tos:arbitration"}}),
    )
    assert _status(checks)["arbitration_opt_out"] == "missing"
    ranks = [(c.status, c.importance) for c in checks]
    first_medium = ranks.index(("missing", "medium"))
    assert all(r == ("missing", "high") for r in ranks[:first_medium])  # important gaps first


def test_protection_check_in_analysis(trained_tos):
    result = pipeline.analyze("tos", text=TOS_TEXT)
    status = _status(result.protection_check)
    assert status["notice_before_termination"] == "missing"  # "...at any time without notice"
    assert status["arbitration_opt_out"] == "missing"  # arbitration, no opt-out
    assert status["right_to_cancel"] == "missing"
    for check in result.protection_check:
        if check.evidence is not None:
            ev = check.evidence
            assert result.text[ev.char_start : ev.char_end] == ev.text


def test_protections_in_text():
    assert "Notice before the terms change" in protections_in(
        "tos", "We will give you 30 days' notice of material changes."
    )
    assert protections_in("tos", "We may modify this agreement at any time, without notice.") == []


# --------------------------------------------------------------------------- units and index


def test_clause_ids_round_trip():
    assert clause_id(0) == "C1" and parse_clause_id("C1") == 0
    assert parse_clause_id("c12") == 11 and parse_clause_id("12") == 11
    assert parse_clause_id("C0") is None and parse_clause_id("X5") is None


def test_document_units_carry_finding_labels(trained_tos):
    result = pipeline.analyze("tos", text=TOS_TEXT)
    units = {u.index: u for u in document_units(result)}
    for finding in result.findings:
        unit = units[finding.unit_index]
        assert unit.text == finding.text and unit.severity == finding.severity
        assert unit.labels[0] == finding.labels[0].name
        assert result.text[unit.start : unit.end] == unit.text


def test_dominant_names_ignore_paths_and_common_words():
    texts = [
        "GitHub may change. See github/site-policy and github.dev or privacy[at]github[dot]com.",
        "GitHub is great.",
        "The Customer pays the customer fee.",
        "When we say so.",
    ] * 5
    assert dominant_names(texts) == ["GitHub"]


def test_tfidf_retrieval_finds_the_clause(trained_tos):
    result = pipeline.analyze("tos", text=TOS_TEXT)
    index = get_index(result)
    assert index.kind == "tfidf"
    unit, score = index.search("Do disputes go to arbitration?", k=3)[0]
    assert "arbitration" in unit.text and score > 0
    assert index.unit("C1") is not None and index.unit("C999") is None
    assert get_index(result) is index  # cached


# --------------------------------------------------------------------------- Q&A


class FakeStructured:
    """Mimics ``client.beta.messages.create`` for JSON answers."""

    def __init__(self, reply, error=None, stop_reason="end_turn"):
        self.reply, self.error, self.stop_reason = reply, error, stop_reason
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.calls.append(params)
        if self.error:
            raise self.error
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="text", text=json.dumps(self.reply(params)))],
        )


def _sent_ids(params) -> list[str]:
    content = params["messages"][0]["content"]
    return [c["id"] for c in json.loads(content.split("from the document:\n", 1)[1])]


@pytest.fixture
def tos_index(trained_tos):
    return get_index(pipeline.analyze("tos", text=TOS_TEXT))


def test_extractive_answer_without_llm(tos_index):
    answer = QuestionAnswerer(OFF).answer(tos_index, "Do disputes go to arbitration?")
    assert answer.source == "extractive" and answer.found
    assert any("arbitration" in c.text for c in answer.citations)
    for c in answer.citations:
        assert tos_index.result.text[c.char_start : c.char_end] == c.text
    nothing = QuestionAnswerer(OFF).answer(tos_index, "zebra quantum spaceship banana")
    assert not nothing.found and nothing.citations == []


def test_llm_answer_is_verified(tos_index):
    def reply(params):
        ids = _sent_ids(params)
        return {
            "found": True,
            "answer": f"Disputes go to arbitration [{ids[0]}] [C99].",
            "cited_clause_ids": [ids[0], "C42"],
        }

    client = FakeStructured(reply)
    answer = QuestionAnswerer(ON, client).answer(tos_index, "Do disputes go to arbitration?")
    assert answer.source == "llm" and answer.found
    assert [c.clause_id for c in answer.citations] == [_sent_ids(client.calls[0])[0]]
    assert "[C99]" not in answer.answer and len(answer.warnings) == 2  # C99 and C42 removed
    params = client.calls[0]
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "ACME TERMS OF SERVICE" not in params["messages"][0]["content"]  # retrieved only
    assert len(_sent_ids(params)) <= 6


@pytest.mark.parametrize(
    "reply",
    [
        {"found": True, "answer": "Yes, you can [C99].", "cited_clause_ids": ["C99"]},  # unknown id
        {"found": True, "answer": "Yes.", "cited_clause_ids": []},  # nothing cited
    ],
)
def test_unverifiable_llm_answers_fall_back(tos_index, reply):
    answer = QuestionAnswerer(ON, FakeStructured(lambda p: reply)).answer(
        tos_index, "Do disputes go to arbitration?"
    )
    assert answer.source == "extractive" and answer.warnings


def test_invented_numbers_are_rejected(tos_index):
    unit = tos_index.search("arbitration", k=1)[0][0]
    reply = {
        "found": True,
        "answer": f"Within 45 days [{unit.clause_id}].",
        "cited_clause_ids": [unit.clause_id],
    }
    assert verify(reply, "When?", [unit]) is None
    ok = {
        "found": True,
        "answer": f"It goes to arbitration [{unit.clause_id}].",
        "cited_clause_ids": [unit.clause_id],
    }
    assert verify(ok, "When?", [unit])[1] is True


def test_llm_not_found_and_errors(tos_index):
    not_found = {"found": False, "answer": "The document does not say.", "cited_clause_ids": []}
    answer = QuestionAnswerer(ON, FakeStructured(lambda p: not_found)).answer(
        tos_index, "Do disputes go to arbitration?"
    )
    assert answer.source == "llm" and not answer.found and answer.citations == []
    failed = QuestionAnswerer(ON, FakeStructured(None, error=TimeoutError())).answer(
        tos_index, "Do disputes go to arbitration?"
    )
    assert failed.source == "extractive" and "unavailable" in failed.warnings[0]
    refused = QuestionAnswerer(ON, FakeStructured(lambda p: not_found, stop_reason="refusal"))
    assert refused.answer(tos_index, "Do disputes go to arbitration?").source == "extractive"


def test_irrelevant_question_skips_the_llm(tos_index):
    client = FakeStructured(lambda p: {"found": True, "answer": "x", "cited_clause_ids": []})
    answer = QuestionAnswerer(ON, client).answer(tos_index, "zebra quantum spaceship banana")
    assert not answer.found and client.calls == []


def test_pipeline_ask_validates_the_question(trained_tos):
    with pytest.raises(InputError):
        pipeline.ask("tos", "  ", text=TOS_TEXT)
    answer = pipeline.ask("tos", "Can they terminate my account?", text=TOS_TEXT)
    assert answer.document_type == "tos" and answer.retrieved


# --------------------------------------------------------------------------- comparison


NEW_TOS = (
    TOS_TEXT.replace("Any dispute will be resolved by binding individual arbitration.\n", "")
    .replace(
        "We may terminate your account at any time without notice.",
        "We may terminate your account at any time, for any reason, without notice.",
    )
    .replace(
        "You can contact our support team by email if you have questions.",
        "You can contact our support team by email if you have questions.\n"
        "We are not liable for any damages arising from your use of the service.",
    )
)


def test_compare_finds_added_removed_and_changed(trained_tos):
    old = pipeline.analyze("tos", text=TOS_TEXT)
    new = pipeline.analyze("tos", text=NEW_TOS)
    result = compare(old, new)
    kinds = {(c.kind, (c.old or c.new).text.split()[0]) for c in result.changes}
    assert result.counts["removed"] == 1 and result.counts["added"] == 1
    assert result.counts["changed"] == 1
    assert ("removed", "Any") in kinds and ("added", "We") in kinds
    removed = next(c for c in result.changes if c.kind == "removed")
    assert removed.effect == "better"  # a high-risk arbitration clause went away
    added = next(c for c in result.changes if c.kind == "added")
    assert "liable" in added.new.text and added.new.document == "B"
    assert result.verdict in ("worse", "better", "mixed")
    assert result.summary and result.matching == "tfidf" and result.warnings


def test_compare_identical_and_different_types(trained_tos, trained_privacy):
    same = compare(pipeline.analyze("tos", text=TOS_TEXT), pipeline.analyze("tos", text=TOS_TEXT))
    assert same.verdict == "unchanged" and same.changes == []
    assert "same clauses" in same.summary[-1]
    privacy_text = "We share your browsing data with advertising networks to show you ads. " * 10
    with pytest.raises(InputError, match="same type"):
        compare(
            pipeline.analyze("tos", text=TOS_TEXT), pipeline.analyze("privacy", text=privacy_text)
        )


def test_pipeline_compare_uses_the_first_type(trained_tos):
    result = pipeline.compare("tos", old_text=TOS_TEXT, new_text=NEW_TOS)
    assert result.document_type == "tos" and result.counts["unchanged"] > 0


def test_normalise_ignores_formatting():
    assert normalise("We’ll  notify\nyou.") == normalise("We'll notify you")


# --------------------------------------------------------------------------- agent


def _blocks(*items):
    out = []
    for i, item in enumerate(items):
        if isinstance(item, str):
            out.append(SimpleNamespace(type="text", text=item))
        else:
            name, args = item
            out.append(SimpleNamespace(type="tool_use", id=f"t{i}", name=name, input=args))
    return out


class FakeAgentClient:
    """Plays scripted turns; ``script`` is a list of callables (params -> (stop, blocks))."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.calls.append(json.loads(json.dumps(params, default=lambda o: o.__dict__)))
        stop, blocks = self.script.pop(0)(params)
        return SimpleNamespace(stop_reason=stop, content=blocks)


def _tool_results(params) -> list[dict]:
    last = params["messages"][-1]["content"]
    return [json.loads(r["content"]) if not r.get("is_error") else r for r in last]


def test_agent_loop_runs_tools_and_verifies_citations(trained_tos):
    seen = {}

    def first(params):
        assert {t["name"] for t in params["tools"]} >= {"retrieve_clauses", "analyze_document"}
        assert all(t["strict"] for t in params["tools"])
        assert "compare_documents" not in {t["name"] for t in params["tools"]}  # one document
        return "tool_use", _blocks(
            ("retrieve_clauses", {"document": "A", "query": "arbitration", "k": 2}),
            ("score_risk", {"document": "A"}),
        )

    def second(params):
        results = _tool_results(params)
        seen["clause"] = results[0]["clauses"][0]["id"]
        assert "risk_score" in results[1]
        return "end_turn", _blocks(f"Disputes go to arbitration [{seen['clause']}] and [A:C77].")

    client = FakeAgentClient([first, second])
    run = Agent(ON, client).run(
        "Do disputes go to arbitration?", documents={"A": TOS_TEXT}, document_type="tos"
    )
    assert run.source == "llm" and [s.tool for s in run.steps] == ["retrieve_clauses", "score_risk"]
    cid = seen["clause"].split(":")[1]
    assert [c.clause_id for c in run.citations] == [cid] and f"[{cid}]" in run.answer
    assert "C77" not in run.answer and any("C77" in w for w in run.warnings)
    assert run.documents == {"A": "tos"}
    sent = json.dumps(client.calls)
    assert "ACME TERMS OF SERVICE" not in sent  # tool results carry clauses, not the document


def test_agent_tool_errors_go_back_to_the_model(trained_tos):
    def first(params):
        return "tool_use", _blocks(("analyze_document", {"document": "B", "document_type": "tos"}))

    def second(params):
        result = params["messages"][-1]["content"][0]
        assert result["is_error"] and "no document B" in result["content"]
        return "end_turn", _blocks("I could only look at document A.")

    run = Agent(ON, FakeAgentClient([first, second])).run(
        "Compare A and B", documents={"A": TOS_TEXT}, document_type="tos"
    )
    assert run.steps[0].ok is False and run.source == "llm"


def test_agent_falls_back_to_the_planner(trained_tos):
    def loop_forever(params):
        return "tool_use", _blocks(("score_risk", {"document": "A"}))

    run = Agent(ON, FakeAgentClient([loop_forever] * 20)).run(
        "Give me an overview", documents={"A": TOS_TEXT}, document_type="tos"
    )
    assert run.source == "planner" and "step limit" in run.steps[8].summary
    assert any("unavailable" in w for w in run.warnings)
    refused = Agent(ON, FakeAgentClient([lambda p: ("refusal", [])])).run(
        "Give me an overview", documents={"A": TOS_TEXT}, document_type="tos"
    )
    assert refused.source == "planner" and refused.answer


def test_planner_paths(trained_tos):
    overview = Agent(OFF).run("Give me an overview", documents={"A": TOS_TEXT}, document_type="tos")
    assert overview.source == "planner"
    assert [s.tool for s in overview.steps] == ["analyze_document", "check_missing_protections"]
    assert "out of 100" in overview.answer and overview.citations
    question = Agent(OFF).run(
        "Can they terminate my account?", documents={"A": TOS_TEXT}, document_type="tos"
    )
    assert [s.tool for s in question.steps] == ["retrieve_clauses"] and question.citations
    both = Agent(OFF).run(
        "What changed?", documents={"A": TOS_TEXT, "B": NEW_TOS}, document_type="tos"
    )
    assert [s.tool for s in both.steps] == ["compare_documents"]
    assert both.citations and all(c.document in ("A", "B") for c in both.citations)
    assert "[A:" in both.answer or "[B:" in both.answer


def test_agent_input_validation(trained_tos):
    with pytest.raises(InputError):
        Agent(OFF).run("hi", documents={"A": TOS_TEXT})
    with pytest.raises(InputError):
        Agent(OFF).run("What changed?", documents={"B": TOS_TEXT})


def test_verify_citations_requires_seen_clauses(trained_tos):
    session = Session({"A": TOS_TEXT}, {}, "tos")
    out, _ = run_tool(
        session, "retrieve_clauses", {"document": "A", "query": "arbitration", "k": 1}
    )
    cid = out["clauses"][0]["id"].split(":")[1]
    text, cites, warnings = verify_citations(f"Yes [{cid}]. Also [C2] and [B:C1].", session)
    assert [c.clause_id for c in cites] == [cid] and f"[{cid}]" in text
    assert "[C2]" not in text and "[B:C1]" not in text and warnings


def test_explain_tool_returns_parts_and_suggestions(trained_tos):
    session = Session({"A": TOS_TEXT}, {}, "tos")
    analysis, _ = run_tool(session, "analyze_document", {"document": "A", "document_type": "tos"})
    high = next(c for c in analysis["flagged_clauses"] if c["severity"] == "high")
    out, _ = run_tool(
        session, "explain_clauses", {"document": "A", "clause_ids": [high["id"], "C999"]}
    )
    first, missing = out["clauses"]
    assert first["flagged"] and first["questions_to_ask"] and first["explanation"]["why_flagged"]
    assert missing["error"] == "no such clause"


# --------------------------------------------------------------------------- evaluation data


def test_every_comparison_pair_builds():
    pairs = _load("compare_pairs.yaml")["pairs"]
    assert len(pairs) >= 5
    for pair in pairs:
        old, new = build_pair(pair)
        if any(e["kind"] != "noise" for e in pair["edits"]):
            assert old != new


def test_question_set_is_well_formed():
    qa = _load("qa_questions.yaml")
    ids = [q["id"] for q in qa["questions"]]
    assert len(ids) == len(set(ids)) >= 25
    for q in qa["questions"]:
        assert q["document"] in qa["documents"]
        assert q.get("answerable", True) == bool(q.get("gold"))


def test_score_comparison_attributes_changes(trained_tos):
    pair = {
        "id": "t",
        "edits": [
            {
                "kind": "remove",
                "find": "Any dispute will be resolved by binding individual arbitration.",
                "accept": ["removed"],
            },
            {
                "kind": "add",
                "after": "x",
                "text": "We are not liable for any damages arising from your use of the service.",
                "accept": ["added"],
                "effect": "worse",
            },
        ],
    }
    result = compare(pipeline.analyze("tos", text=TOS_TEXT), pipeline.analyze("tos", text=NEW_TOS))
    row = score_comparison(pair, result)
    assert row["detected"] == 2 and row["spurious"] == 1  # the reworded termination clause


# --------------------------------------------------------------------------- API and CLI


@pytest.fixture
def client(home):
    return TestClient(create_app())


def test_api_ask_compare_agent(trained_tos, client):
    r = client.post(
        "/ask",
        data={
            "question": "Do disputes go to arbitration?",
            "document_type": "tos",
            "text": TOS_TEXT,
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["citations"] and r.json()["disclaimer"]
    r = client.post(
        "/compare", data={"document_type": "tos", "old_text": TOS_TEXT, "new_text": NEW_TOS}
    )
    assert r.status_code == 200, r.text
    assert r.json()["counts"]["removed"] == 1
    r = client.post(
        "/agent",
        data={
            "message": "What changed?",
            "document_type": "tos",
            "text": TOS_TEXT,
            "text_b": NEW_TOS,
        },
    )
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "planner" and r.json()["steps"][0]["tool"] == "compare_documents"
    r = client.post(
        "/agent", data={"message": "Overview please", "document_type": "tos", "text": TOS_TEXT}
    )
    assert r.status_code == 200 and r.json()["documents"] == {"A": "tos"}
    health = client.get("/health").json()
    assert health["assistant"] == {"retrieval": "tfidf", "llm_answers": False}


def test_api_errors(trained_tos, client):
    r = client.post("/ask", data={"question": "x", "document_type": "tos", "text": TOS_TEXT})
    assert r.status_code == 422 and r.json()["error"]["code"] == "missing_question"
    r = client.post("/compare", data={"document_type": "tos", "old_text": TOS_TEXT})
    assert r.status_code == 422 and "second document" in r.json()["error"]["message"]
    r = client.post(
        "/ask", data={"question": "Is it fair?", "document_type": "privacy", "text": TOS_TEXT}
    )
    assert r.status_code == 503  # no privacy model in this home


def test_compare_page_and_examples(client):
    page = client.get("/compare")
    assert page.status_code == 200 and "Compare two documents" in page.text
    assert 'href="/compare"' in client.get("/").text  # in the navigation
    example = client.get("/examples/compare/tos-update").json()
    assert example["document_type"] == "tos" and example["old"] != example["new"]
    assert client.get("/examples/compare/nope").status_code == 404


def test_cli_ask_compare_agent(trained_tos, tmp_path):
    old, new = tmp_path / "old.txt", tmp_path / "new.txt"
    old.write_text(TOS_TEXT)
    new.write_text(NEW_TOS)
    runner = CliRunner()
    r = runner.invoke(cli_app, ["ask", str(old), "Do disputes go to arbitration?", "--type", "tos"])
    assert r.exit_code == 0, r.output
    assert "arbitration" in r.output
    r = runner.invoke(cli_app, ["compare", str(old), str(new), "--type", "tos", "--json"])
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["counts"]["added"] == 1
    r = runner.invoke(cli_app, ["agent", "What changed?", str(old), str(new), "--type", "tos"])
    assert r.exit_code == 0, r.output
    assert "planner" in r.output
    r = runner.invoke(cli_app, ["retrieval", "status"])
    assert r.exit_code == 0 and "missing" in r.output


# --------------------------------------------------------------------------- real models


REAL = _CODE_ROOT / "artifacts"


@pytest.mark.slow
def test_real_retrieval_models(monkeypatch):
    from clauseguard.assistant import embeddings

    base = REAL / "retrieval"
    if not all(embeddings.installed(m, base) for m in embeddings.MODELS):
        pytest.skip("retrieval models not downloaded (clauseguard retrieval download)")
    embedder = embeddings.OnnxEmbedder(embeddings.model_dir(embeddings.EMBEDDER, base))
    v = embedder.encode(
        [
            "We may share your data with advertisers.",
            "Your information may be disclosed to advertising partners.",
            "The weather is nice today.",
        ]
    )
    assert v.shape == (3, 384) and v[0] @ v[1] > 0.5 > v[0] @ v[2]
    reranker = embeddings.CrossEncoder(embeddings.model_dir(embeddings.RERANKER, base))
    scores = reranker.score(
        "Can I cancel my account?",
        ["You may cancel your account at any time.", "The weather is nice."],
    )
    assert scores[0] > 0 > scores[1]


@pytest.mark.slow
def test_real_documents_end_to_end():
    """With the served models and retrieval models of this checkout (skipped otherwise)."""
    from clauseguard.assistant import embeddings, index

    if not (REAL / "runs/privacy/selected.json").exists() or not embeddings.installed(
        embeddings.EMBEDDER, REAL / "retrieval"
    ):
        pytest.skip("served models or retrieval models missing")
    embeddings.reset()
    index.clear_cache()
    pipeline.get_analyzer.cache_clear()
    pipeline.clear_cache()
    path = _CODE_ROOT / "examples/github-privacy-statement.txt"
    answer = pipeline.ask("privacy", "Can I ask GitHub to delete my data?", path=path)
    assert answer.retrieval == "rerank" and answer.found
    assert any("delet" in c.text.lower() for c in answer.retrieved[:3])
    nothing = pipeline.ask("privacy", "What interest rate is charged on late invoices?", path=path)
    assert not nothing.found
    result = pipeline.analyze("privacy", path=path)
    assert {c.status for c in result.protection_check} == {"present"}
    pair = _load("compare_pairs.yaml")["pairs"][1]
    old, new = build_pair(pair)
    row = score_comparison(pair, pipeline.compare("privacy", old_text=old, new_text=new))
    assert row["detected"] == row["edits"] and row["spurious"] == 0
