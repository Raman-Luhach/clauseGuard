"""Clause retrieval over one analysed document.

1. Each unit is indexed as its text plus, when the classifier flagged it, the label names and
   definitions ("Unilateral change: the provider can change the terms..."), so a question in
   everyday words finds the clause the classifier recognised. The document's dominant proper
   names (the company, e.g. "GitHub") are replaced by "the company" in the indexed text and in
   the question: otherwise every unit that mentions the company looks similar to every
   question that does.
2. Candidates: a hybrid score of MiniLM cosine similarity (meaning) and TF-IDF cosine (exact
   words such as "arbitration"); headings and fragments are pushed down.
3. The cross-encoder re-ranks the candidates by how well each one answers the question.

Without the retrieval models the TF-IDF score is used alone. Indexes are kept in memory for
recent documents only; nothing is written to disk.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, OrderedDict
from functools import cached_property

import numpy as np

from clauseguard.assistant.embeddings import get_embedder, get_reranker, lexical
from clauseguard.assistant.units import Unit, document_units, parse_clause_id
from clauseguard.config import load_taxonomy
from clauseguard.ingestion.segment import looks_like_heading
from clauseguard.schema import AnalysisResult

DENSE_WEIGHT = 0.75  # the rest is the TF-IDF score
CANDIDATES = 40  # re-ranked per question
MIN_UNIT_WORDS = 5  # shorter units (and headings) are ranked last
NAME_MIN_SHARE = 0.08  # a proper name in at least this share of units is "the company"
CACHE_SIZE = 16

_CAPITALISED = re.compile(r"(?<![\w./@-])[A-Z][A-Za-z]+(?![\w/@-])")
# Lower-case words standing alone (not part of a path, domain or e-mail address).
_LOWER = re.compile(r"(?<![\w./@\[\]-])[a-z][a-z]+(?![\w/@\[\]-])(?!\.\w)")


def _stop_words() -> frozenset[str]:
    from spacy.lang.en.stop_words import STOP_WORDS

    return frozenset(STOP_WORDS)


def dominant_names(texts: list[str]) -> list[str]:
    """Proper names (almost never written in lower case as a word of their own) that appear
    in at least NAME_MIN_SHARE of the units: the company or party names."""
    if not texts:
        return []
    stop = _stop_words()
    in_units: Counter[str] = Counter()
    lower: Counter[str] = Counter()
    for text in texts:
        in_units.update({w for w in _CAPITALISED.findall(text) if len(w) > 2})
        lower.update(_LOWER.findall(text))
    return sorted(
        w
        for w, n in in_units.items()
        if n >= NAME_MIN_SHARE * len(texts)
        and w.lower() not in stop
        and lower[w.lower()] <= 0.05 * n
        and not w.isupper()  # all-capitals words are usually headings, not names
    )


class DocumentIndex:
    def __init__(self, result: AnalysisResult) -> None:
        self.result = result
        self.units: list[Unit] = document_units(result)
        self.by_index = {u.index: u for u in self.units}
        self.embedder = get_embedder()
        self.reranker = get_reranker() if self.embedder.kind != "tfidf" else None
        self.names = dominant_names([u.text for u in self.units])
        self._name_pattern = (
            re.compile(r"\b(" + "|".join(map(re.escape, self.names)) + r")\b", re.IGNORECASE)
            if self.names
            else None
        )
        self._dense: np.ndarray | None = None

    @property
    def kind(self) -> str:
        """How clauses are ranked: "rerank", "hybrid" (no re-ranker) or "tfidf"."""
        if self.embedder.kind == "tfidf":
            return "tfidf"
        return "rerank" if self.reranker is not None else "hybrid"

    def unit(self, clause_id: str) -> Unit | None:
        index = parse_clause_id(clause_id)
        return None if index is None else self.by_index.get(index)

    def neutral(self, text: str) -> str:
        return self._name_pattern.sub("the company", text) if self._name_pattern else text

    @cached_property
    def indexed_texts(self) -> list[str]:
        labels = load_taxonomy().labels
        texts = []
        for unit in self.units:
            text = unit.text
            if unit.label_ids:
                notes = "; ".join(
                    f"{labels[lab].name}: {labels[lab].definition}" for lab in unit.label_ids[:2]
                )
                text = f"{text} ({notes})"
            texts.append(self.neutral(text))
        return texts

    @cached_property
    def _penalty(self) -> np.ndarray:
        return np.array(
            [
                1.0 if len(u.text.split()) < MIN_UNIT_WORDS or looks_like_heading(u.text) else 0.0
                for u in self.units
            ]
        )

    def dense(self) -> np.ndarray:
        """Embeddings of every unit (computed once per document)."""
        if self._dense is None:
            self._dense = self.embedder.encode(self.indexed_texts)
        return self._dense

    def first_stage(self, query: str) -> np.ndarray:
        """Hybrid (or TF-IDF) score of every unit; headings and fragments are pushed down."""
        if not self.units:
            return np.zeros(0)
        lex = lexical([*self.indexed_texts, query])
        scores = lex[:-1] @ lex[-1]
        if self.embedder.kind != "tfidf":
            dense = self.dense() @ self.embedder.encode([query])[0]
            scores = DENSE_WEIGHT * dense + (1 - DENSE_WEIGHT) * scores
        return scores - self._penalty

    def search(self, query: str, k: int = 6) -> list[tuple[Unit, float]]:
        """The ``k`` best units for ``query``, best first, with their scores (cross-encoder
        logits when re-ranking, cosine similarities otherwise)."""
        if not self.units:
            return []
        query = self.neutral(" ".join(query.split()))
        scores = self.first_stage(query)
        order = np.argsort(-scores, kind="stable")
        if self.reranker is None:
            return [(self.units[i], float(scores[i])) for i in order[:k]]
        candidates = [i for i in order[:CANDIDATES] if self._penalty[i] == 0] or list(order[:k])
        relevance = self.reranker.score(query, [self.indexed_texts[i] for i in candidates])
        ranked = np.argsort(-relevance, kind="stable")[:k]
        return [(self.units[candidates[j]], float(relevance[j])) for j in ranked]


_cache: OrderedDict[str, DocumentIndex] = OrderedDict()


def get_index(result: AnalysisResult) -> DocumentIndex:
    embedder = get_embedder()
    key = hashlib.sha256(
        "\x00".join(
            [result.document_type, result.model.run_id, embedder.kind, result.text]
        ).encode()
    ).hexdigest()
    index = _cache.get(key)
    if index is None:
        index = DocumentIndex(result)
        _cache[key] = index
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    else:
        _cache.move_to_end(key)
    return index


def clear_cache() -> None:
    _cache.clear()
