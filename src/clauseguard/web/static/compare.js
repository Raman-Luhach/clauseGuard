/* ClauseGuard comparison page. Plain JavaScript, no build step.
 *
 * The pure helpers at the top are also loaded by the tests (tests/js/compare.test.mjs).
 * User text is only ever inserted with textContent / text nodes, never as HTML.
 */
"use strict";

const VERDICT = {
  worse: ["Riskier", "B is riskier than A"],
  better: ["Less risky", "B is less risky than A"],
  mixed: ["Mixed", "Some changes add risk, others remove it"],
  unchanged: ["No risk change", "No change in risk was found"],
};
const KIND = { added: "Added in B", removed: "Removed from A", changed: "Changed" };
const EFFECT = { worse: "Riskier", better: "Less risky", mixed: "Mixed", neutral: "No risk change" };

/** Word-level diff of two texts: [{op: "same" | "del" | "ins", text}] (LCS on words). */
function wordDiff(a, b) {
  const x = a.split(/(\s+)/).filter((t) => t !== "");
  const y = b.split(/(\s+)/).filter((t) => t !== "");
  if (x.length * y.length > 250000) return [{ op: "del", text: a }, { op: "ins", text: b }];
  const dp = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1));
  for (let i = x.length - 1; i >= 0; i -= 1) {
    for (let j = y.length - 1; j >= 0; j -= 1) {
      dp[i][j] = x[i] === y[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const out = [];
  const push = (op, text) => {
    const last = out[out.length - 1];
    if (last && last.op === op) last.text += text;
    else out.push({ op, text });
  };
  let i = 0;
  let j = 0;
  while (i < x.length && j < y.length) {
    if (x[i] === y[j]) { push("same", x[i]); i += 1; j += 1; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) { push("del", x[i]); i += 1; }
    else { push("ins", y[j]); j += 1; }
  }
  while (i < x.length) { push("del", x[i]); i += 1; }
  while (j < y.length) { push("ins", y[j]); j += 1; }
  return out;
}

/** The changes to show: all of them, or only those that affect risk. */
function visibleChanges(changes, onlyRisk) {
  return onlyRisk ? changes.filter((c) => c.risk_relevant || c.effect !== "neutral") : changes;
}

function countsLine(counts) {
  const n = (k, word) => `${counts[k]} ${word}`;
  return [n("added", "added"), n("removed", "removed"), n("changed", "changed"),
    n("unchanged", "unchanged")].join(" · ");
}

if (typeof module !== "undefined") {
  module.exports = { wordDiff, visibleChanges, countsLine, VERDICT };
}

/* ---------------------------------------------------------------- page */

if (typeof document !== "undefined") {
  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const AGENT_QUESTIONS = [
    "Did anything get worse for me?",
    "Which protections were removed?",
    "What should I ask the company about the changes?",
  ];
  const state = { result: null, input: null, busy: false, asking: false };

  const side = (prefix) => ({ text: $(`${prefix}-text`).value, file: $(`${prefix}-file`).files[0] || null });
  const filled = (s) => Boolean(s.file) || s.text.trim().length > 0;
  const chosenType = () => document.querySelector('input[name="cmp-type"]:checked').value;

  function updateButton() {
    $("compare").disabled = state.busy || !(filled(side("old")) && filled(side("new")));
  }

  function setStatus(message, isError = false) {
    $("status").textContent = message;
    $("status").classList.toggle("error", isError);
  }

  function appendSide(form, name, s) {
    if (s.file) form.append(`${name}_file`, s.file);
    else form.append(`${name}_text`, s.text);
  }

  async function loadPair(id) {
    try {
      const response = await fetch(`/examples/compare/${id}`);
      if (!response.ok) throw new Error();
      const pair = await response.json();
      $("old-text").value = pair.old;
      $("new-text").value = pair.new;
      $("old-file").value = "";
      $("new-file").value = "";
      const radio = document.querySelector(`input[name="cmp-type"][value="${pair.document_type}"]`);
      if (radio) radio.checked = true;
      setStatus(`Example loaded: ${pair.description} Press Compare.`);
      updateButton();
    } catch (err) {
      setStatus("Could not load the example.", true);
    }
  }

  async function compare() {
    if (state.busy) return;
    const a = side("old");
    const b = side("new");
    if (!filled(a) || !filled(b)) return;
    const form = new FormData();
    form.append("document_type", chosenType());
    appendSide(form, "old", a);
    appendSide(form, "new", b);
    state.busy = true;
    updateButton();
    setStatus("Analysing both documents and matching their clauses… this can take a little while.");
    try {
      const response = await fetch("/compare", { method: "POST", body: form });
      const body = await response.json();
      if (!response.ok) {
        setStatus(body.error ? body.error.message : "Something went wrong.", true);
        return;
      }
      state.result = body;
      state.input = { a, b, type: body.document_type };
      setStatus("Done.");
      render();
    } catch (err) {
      setStatus("Could not reach the server.", true);
    } finally {
      state.busy = false;
      updateButton();
    }
  }

  function diffNodes(oldText, newText, which) {
    const p = el("p", `text ${which}`);
    for (const part of wordDiff(oldText, newText)) {
      if (part.op === "same") p.append(part.text);
      else if (part.op === "del" && which === "old") p.append(el("del", null, part.text));
      else if (part.op === "ins" && which === "new") p.append(el("ins", null, part.text));
    }
    return p;
  }

  function changeNode(c) {
    const item = el("li", `change effect-${c.effect}`);
    const head = el("div", "head");
    head.append(el("span", "kind", KIND[c.kind]), el("span", `effect ${c.effect}`, EFFECT[c.effect]));
    const labels = (c.new || c.old).labels;
    if (labels && labels.length) head.append(el("strong", null, labels[0]));
    const ids = [c.old && `A:${c.old.clause_id}`, c.new && `B:${c.new.clause_id}`].filter(Boolean);
    head.append(el("span", "ids", ids.join(" → ")));
    item.append(head, el("p", "muted small", c.summary));
    if (c.kind === "changed") {
      item.append(el("div", "side", "Before (A)"), diffNodes(c.old.text, c.new.text, "old"),
        el("div", "side", "After (B)"), diffNodes(c.old.text, c.new.text, "new"));
    } else if (c.kind === "added") {
      const p = el("p", "text");
      p.append(el("ins", null, c.new.text));
      item.append(p);
    } else {
      const p = el("p", "text old");
      p.append(el("del", null, c.old.text));
      item.append(p);
    }
    return item;
  }

  function renderChanges() {
    const r = state.result;
    const shown = visibleChanges(r.changes, $("only-risk").checked);
    $("changes-count").textContent = `${shown.length} of ${r.changes.length} shown`;
    $("changes").replaceChildren(...(shown.length ? shown.map(changeNode)
      : [el("li", "empty-note", r.changes.length ? "No change affects risk. Untick the box to see all changes."
        : "The documents contain the same clauses.")]));
  }

  function render() {
    const r = state.result;
    $("results").hidden = false;
    const [tag, title] = VERDICT[r.verdict];
    $("verdict-tag").className = `verdict-tag ${r.verdict}`;
    $("verdict-tag").textContent = tag;
    $("cmp-title").textContent = title;
    $("cmp-type-name").textContent = `${r.document_type_name} · clauses matched by ${r.matching === "minilm" ? "meaning" : "shared words"}`;
    $("cmp-counts").textContent = countsLine(r.counts);
    $("score-old").textContent = r.old_risk_score == null ? "–" : String(Math.round(r.old_risk_score));
    $("score-new").textContent = r.new_risk_score == null ? "–" : String(Math.round(r.new_risk_score));
    $("cmp-summary").replaceChildren(...r.summary.map((line) => el("li", null, line)));
    $("cmp-warnings").replaceChildren(...r.warnings.map((w) => el("li", null, w)));
    $("agent-log").replaceChildren();
    $("agent-suggest").replaceChildren(...AGENT_QUESTIONS.map((q) => {
      const b = el("button", null, q);
      b.type = "button";
      b.addEventListener("click", () => { $("agent-input").value = q; askAgent(); });
      return b;
    }));
    renderChanges();
    $("results").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  /* ---- the agent ---- */
  function citeChip(c, detailBox) {
    const b = el("button", `cite-chip sev-${c.severity || "none"}`, `${c.document}:${c.clause_id}`);
    b.type = "button";
    b.title = (c.labels || []).join(", ") || "Show the clause";
    b.addEventListener("click", () => {
      const label = `${c.document === "A" ? "Document A" : "Document B"}, clause ${c.clause_id}: `;
      detailBox.replaceChildren(el("b", null, label), c.text);
      detailBox.hidden = false;
    });
    return b;
  }

  function agentNode(run) {
    const bubble = el("div", "bubble answer");
    const detail = el("div", "cite-detail");
    detail.hidden = true;
    const byKey = Object.fromEntries(run.citations.map((c) => [`${c.document}:${c.clause_id}`, c]));
    const re = /\[(?:([AB]):)?(C\d+)\]/g;
    for (const line of run.answer.split("\n")) {
      const p = el("p");
      let pos = 0;
      let m;
      while ((m = re.exec(line)) !== null) {
        p.append(line.slice(pos, m.index));
        const c = byKey[`${m[1] || "A"}:${m[2]}`];
        if (c) p.append(citeChip(c, detail));
        pos = re.lastIndex;
      }
      p.append(line.slice(pos));
      bubble.append(p);
    }
    bubble.append(detail);
    const tools = run.steps.map((s) => s.tool).filter((t) => !t.startsWith("("));
    const steps = el("p", "agent-steps", `${run.source === "llm" ? "Planned by Claude" : "Fixed checks (AI assistant off)"} · tools: `);
    (tools.length ? tools : ["none"]).forEach((t, i) => {
      if (i) steps.append(" → ");
      steps.append(el("code", null, t));
    });
    bubble.append(steps, el("p", "meta", "Not legal advice."));
    for (const w of run.warnings || []) bubble.append(el("p", "warn small", w));
    return bubble;
  }

  async function askAgent() {
    const message = $("agent-input").value.trim();
    if (!message || state.asking || !state.input) return;
    state.asking = true;
    $("agent-send").disabled = true;
    const turn = el("li", "turn");
    turn.append(el("div", "bubble question", message));
    const pending = el("div", "bubble answer pending", "Working on it: running the checks it needs…");
    turn.append(pending);
    $("agent-log").append(turn);
    $("agent-input").value = "";
    const form = new FormData();
    form.append("message", message);
    form.append("document_type", state.input.type);
    if (state.input.a.file) form.append("file", state.input.a.file);
    else form.append("text", state.input.a.text);
    if (state.input.b.file) form.append("file_b", state.input.b.file);
    else form.append("text_b", state.input.b.text);
    try {
      const response = await fetch("/agent", { method: "POST", body: form });
      const body = await response.json();
      pending.replaceWith(response.ok ? agentNode(body)
        : el("div", "bubble answer error", body.error ? body.error.message : "Something went wrong."));
    } catch (err) {
      pending.replaceWith(el("div", "bubble answer error", "Could not reach the server."));
    } finally {
      state.asking = false;
      $("agent-send").disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    for (const id of ["old-text", "new-text", "old-file", "new-file"]) {
      $(id).addEventListener("input", updateButton);
      $(id).addEventListener("change", updateButton);
    }
    $("compare").addEventListener("click", compare);
    $("only-risk").addEventListener("change", renderChanges);
    $("agent-form").addEventListener("submit", (e) => { e.preventDefault(); askAgent(); });
    document.querySelectorAll("#cmp-examples button").forEach((b) => {
      b.addEventListener("click", () => loadPair(b.dataset.pair));
    });
    updateButton();
  });
}
