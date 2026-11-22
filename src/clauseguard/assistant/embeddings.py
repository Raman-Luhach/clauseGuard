"""Retrieval models: a sentence embedder and a cross-encoder re-ranker, both served with ONNX
Runtime and fast tokenizers (no PyTorch).

- Embedder: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0), mean-pooled and normalised,
  384 dimensions. Finds candidate clauses for a question and matches clauses across documents.
- Re-ranker: cross-encoder/ms-marco-MiniLM-L-6-v2 (Apache-2.0), which reads the question and a
  clause together and scores how well the clause answers it. Re-orders the candidates.

``clauseguard retrieval download`` fetches both at pinned revisions with checksums (about
180 MB in total) to ``artifacts/retrieval/``. Without them, or with
``CLAUSEGUARD_EMBEDDER=tfidf``, a TF-IDF embedder fitted on the texts of each call takes over
and there is no re-ranking: every feature keeps working, with lexical instead of semantic
similarity.

``encode`` returns L2-normalised rows, so a dot product is the cosine similarity. A TF-IDF
vocabulary depends on the texts it is fitted on, so pass everything that will be compared
(e.g. the document's clauses and the question) in one call.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from clauseguard.paths import root

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteModel:
    name: str  # folder under artifacts/retrieval
    repo: str
    revision: str
    files: dict[str, tuple[str, str]]  # local name -> (path in the repo, sha256)


EMBEDDER = RemoteModel(
    name="embedder",
    repo="sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    files={
        "model.onnx": (
            "onnx/model.onnx",
            "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
        ),
        "tokenizer.json": (
            "tokenizer.json",
            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        ),
    },
)
RERANKER = RemoteModel(
    name="reranker",
    repo="cross-encoder/ms-marco-MiniLM-L-6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    files={
        "model.onnx": (
            "onnx/model.onnx",
            "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
        ),
        "tokenizer.json": (
            "tokenizer.json",
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        ),
    },
)
MODELS = (EMBEDDER, RERANKER)
EMBED_MAX_TOKENS = 256  # the length all-MiniLM-L6-v2 was trained with
RERANK_MAX_TOKENS = 384  # question + clause; privacy paragraphs fit
CACHE_SIZE = 50_000  # embeddings of recently seen texts (in memory only)


def retrieval_dir() -> Path:
    return root() / "artifacts" / "retrieval"


def model_dir(model: RemoteModel, base: Path | None = None) -> Path:
    return (base or retrieval_dir()) / model.name


def installed(model: RemoteModel, base: Path | None = None) -> bool:
    path = model_dir(model, base)
    return all((path / f).is_file() for f in model.files) and (path / "model.json").is_file()


def download(base: Path | None = None, *, force: bool = False) -> list[Path]:
    """Fetch both models at their pinned revisions, verifying checksums."""
    from clauseguard.data.download import _fetch, sha256_of

    paths = []
    for model in MODELS:
        path = model_dir(model, base)
        path.mkdir(parents=True, exist_ok=True)
        for name, (remote, sha) in model.files.items():
            dest = path / name
            if dest.is_file() and not force and sha256_of(dest) == sha:
                continue
            _fetch(
                f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{remote}", dest, sha
            )
        meta = {"repo": model.repo, "revision": model.revision, "license": "Apache-2.0"}
        (path / "model.json").write_text(json.dumps(meta, indent=2))
        paths.append(path)
    return paths


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


def _session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )


def _batches(encodings, batch_size: int):
    """(indices, input_ids, attention_mask, token_type_ids) per batch, sorted by length so
    each batch is padded only to its own longest text."""
    lengths = np.array([len(e.ids) for e in encodings])
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(encodings), batch_size):
        idx = order[start : start + batch_size]
        width = int(lengths[idx].max())
        ids = np.zeros((len(idx), width), dtype=np.int64)
        types = np.zeros_like(ids)
        mask = np.zeros_like(ids)
        for row, i in enumerate(idx):
            n = len(encodings[i].ids)
            ids[row, :n] = encodings[i].ids
            types[row, :n] = encodings[i].type_ids
            mask[row, :n] = 1
        yield idx, ids, mask, types


class OnnxEmbedder:
    """Mean-pooled, normalised MiniLM sentence embeddings."""

    kind = "minilm"

    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(EMBED_MAX_TOKENS)
        self.tokenizer.no_padding()
        self.session = _session(path)
        self.input_names = {i.name for i in self.session.get_inputs()}
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _run(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for idx, ids, mask, types in _batches(self.tokenizer.encode_batch(texts), batch_size):
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = types
            hidden = self.session.run(None, feeds)[0]  # (batch, tokens, 384)
            weights = mask[..., None].astype(np.float32)
            out[idx] = (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1.0)
        return _normalize(out)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        found = {k: self._cache[k] for k in keys if k in self._cache}
        todo = {k: t for k, t in zip(keys, texts, strict=True) if k not in found}
        if todo:
            found.update(zip(todo, self._run(list(todo.values())), strict=True))
        for key in keys:
            self._cache[key] = found[key]
            self._cache.move_to_end(key)
        while len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return np.stack([found[k] for k in keys])


class TfidfEmbedder:
    """Fallback: word 1-2 gram TF-IDF fitted on the texts of each call."""

    kind = "tfidf"

    def encode(self, texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        try:
            matrix = TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, stop_words="english"
            ).fit_transform(texts)
        except ValueError:  # only stop words / empty vocabulary
            return np.zeros((len(texts), 1), dtype=np.float32)
        return _normalize(matrix.toarray())


class CrossEncoder:
    """Relevance of each passage to a query (a logit: higher is more relevant)."""

    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(RERANK_MAX_TOKENS)
        self.tokenizer.no_padding()
        self.session = _session(path)
        self.input_names = {i.name for i in self.session.get_inputs()}

    def score(self, query: str, passages: list[str], batch_size: int = 8) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        encodings = self.tokenizer.encode_batch([(query, p) for p in passages])
        out = np.zeros(len(passages), dtype=np.float32)
        for idx, ids, mask, types in _batches(encodings, batch_size):
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = types
            out[idx] = self.session.run(None, feeds)[0][:, 0]
        return out


def lexical(texts: list[str]) -> np.ndarray:
    """TF-IDF vectors of ``texts`` (used next to the dense model for hybrid retrieval)."""
    return TfidfEmbedder().encode(texts)


def _semantic_enabled() -> bool:
    return os.environ.get("CLAUSEGUARD_EMBEDDER", "auto").strip().lower() != "tfidf"


@lru_cache(maxsize=1)
def get_embedder() -> OnnxEmbedder | TfidfEmbedder:
    if _semantic_enabled() and installed(EMBEDDER):
        try:
            return OnnxEmbedder(model_dir(EMBEDDER))
        except Exception as exc:  # broken download, onnxruntime missing: keep working
            log.warning("embedding model unavailable (%s); using TF-IDF", exc)
    elif _semantic_enabled():
        log.info("retrieval models not installed (clauseguard retrieval download); using TF-IDF")
    return TfidfEmbedder()


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder | None:
    """The re-ranker, or None (TF-IDF mode, or not installed)."""
    if not (_semantic_enabled() and installed(RERANKER)):
        return None
    try:
        return CrossEncoder(model_dir(RERANKER))
    except Exception as exc:
        log.warning("re-ranker unavailable (%s); ranking without it", exc)
        return None


def reset() -> None:
    """Forget the loaded models (tests, or after a download)."""
    get_embedder.cache_clear()
    get_reranker.cache_clear()
