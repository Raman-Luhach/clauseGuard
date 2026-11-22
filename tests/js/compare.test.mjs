// Node's built-in test runner: node --test tests/js/
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { wordDiff, visibleChanges, countsLine } = require("../../src/clauseguard/web/static/compare.js");

const join = (parts, ops) => parts.filter((p) => ops.includes(p.op)).map((p) => p.text).join("");

test("word diff rebuilds both texts", () => {
  const a = "We will give you 30 days' notice of changes.";
  const b = "We may change this at any time without notice of changes.";
  const parts = wordDiff(a, b);
  assert.equal(join(parts, ["same", "del"]), a);
  assert.equal(join(parts, ["same", "ins"]), b);
  assert.ok(parts.some((p) => p.op === "same" && p.text.includes("notice of changes.")));
});

test("identical texts have no edits", () => {
  assert.deepEqual(wordDiff("same text", "same text"), [{ op: "same", text: "same text" }]);
});

test("very long texts fall back to a whole replacement", () => {
  const a = "word ".repeat(600);
  const b = "other ".repeat(600);
  assert.deepEqual(wordDiff(a, b).map((p) => p.op), ["del", "ins"]);
});

test("risk filter keeps risk-relevant and non-neutral changes", () => {
  const changes = [
    { risk_relevant: true, effect: "neutral" },
    { risk_relevant: false, effect: "worse" },
    { risk_relevant: false, effect: "neutral" },
  ];
  assert.equal(visibleChanges(changes, true).length, 2);
  assert.equal(visibleChanges(changes, false).length, 3);
});

test("counts line", () => {
  assert.equal(countsLine({ added: 1, removed: 2, changed: 3, unchanged: 4 }),
    "1 added · 2 removed · 3 changed · 4 unchanged");
});
