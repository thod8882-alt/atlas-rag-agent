"""Read-only LangChain index for small, locally embedded corpora."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from functools import cached_property, lru_cache
from math import hypot, log, sqrt
from pathlib import Path
from typing import Any
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from numpy.typing import NDArray

from rag_agent.config import (
    BGE_MODEL, BGE_REVISION, LOCAL_EMBEDDING_MODEL, MODEL_DIR, MODEL_REVISION, MY_MODEL, encoder_ready,
)
from rag_agent.retrieval import bge, custom
from rag_agent.ranking.ranker import load_weights
from rag_agent.ranking.ranking_math import BM25, cosine_similarity

logger = logging.getLogger(__name__)
STOP_WORDS = frozenset(
    "a an and are can do does for from how i in is it of on the to what when where why with".split()
)
TRAINING_MODES = (LOCAL_EMBEDDING_MODEL, "local-hybrid", "local-semantic", "local-bm25", "local-trained")
LOCAL_MODELS = (*TRAINING_MODES, BGE_MODEL, MY_MODEL)
# Modes that rank by embedding similarity alone.
DENSE_ONLY = {"local-semantic", BGE_MODEL, MY_MODEL}
# 2: words are NFKC-normalized and casefolded, so cached sparse vectors from version 1 are stale.
CACHE_VERSION = 2
STEM_SUFFIXES = ("s", "ing")


def rewrite_query(query: str) -> str:
    """Normalize common phrasing and split identifiers without losing the original."""
    query = re.sub(
        r"^(?:please\s+)?(?:(?:could|can|would) you\s+)?(?:tell me|explain to me|show me)\s+",
        "", query.strip(), flags=re.I,
    )
    expanded = re.sub(r"(?<=[a-z])(?=[A-Z])|_+", " ", query)
    if expanded != query:
        query += " " + expanded
    return query


def _normal(text: str) -> str:
    """One canonical form for documents and questions alike.

    Without it, text stored decomposed (NFD, common in files from macOS) never matches a typed
    question: \\w+ splits "tiếng" at each combining accent. NFKC also folds compatibility forms
    (full-width digits, ligatures) to their plain letters.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFKC", text).casefold())


def _words(text: str) -> list[str]:
    text = re.sub(r"\]\(https?://[^)\s]+\)", "]", text)
    return [word for word in re.findall(r"\w+", _normal(text)) if word not in STOP_WORDS]


def _stem(word: str, vocabulary: set[str] | dict[str, object]) -> str | None:
    """The shorter indexed form of a plural or -ing word, as _fit merges them in documents."""
    for suffix in STEM_SUFFIXES:
        stem = word.removesuffix(suffix)
        if word.endswith(suffix) and len(stem) >= 4 and stem in vocabulary:
            return stem
    return None


def _unit(vector: dict[str, float]) -> dict[str, float]:
    norm = hypot(*vector.values()) or 1.0
    return {term: weight / norm for term, weight in vector.items()}


def _fit(texts: list[str]) -> tuple[dict[str, str], list[dict[str, float]]]:
    """Sparse TF-IDF with a separate unit of weight for each Markdown heading."""
    tokens = [_words(text) for text in texts]
    words = {word for row in tokens for word in row}
    aliases = {word: stem for word in words if (stem := _stem(word, words)) is not None}
    counts = [Counter(aliases.get(w, w) for w in row) for row in tokens]
    df = Counter(w for row in counts for w in row)
    idf = {w: 1 + log((1 + len(texts)) / (1 + n)) for w, n in df.items()}
    vectors: list[dict[str, float]] = []
    for text, row in zip(texts, counts, strict=True):
        body = _unit({w: (1 + log(n)) * idf[w] for w, n in row.items()})
        for heading in re.findall(r"^#{1,6}[ \t]+(.+)$", text, re.MULTILINE):
            terms = {aliases.get(w, w) for w in _words(heading)}
            for term in terms:
                body[term] = body.get(term, 0.0) + 1 / len(terms)
        vectors.append(_unit(body))
    return aliases, vectors


@lru_cache(maxsize=1)
def _model() -> Any:
    if not encoder_ready():
        raise ValueError("Install requirements-ml.txt and run download_model.py, or choose local-tfidf.")
    from model2vec import StaticModel
    from safetensors.numpy import load_file  # pyright: ignore[reportUnknownVariableType]
    from tokenizers import Tokenizer

    # Keep this path local-only and explicitly close every model configuration file.
    vectors = load_file(str(MODEL_DIR / "model.safetensors"))["embeddings"]
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    config = json.loads((MODEL_DIR / "config.json").read_bytes())
    if len(tokenizer.get_vocab()) != len(vectors):
        raise ValueError("Local vocabulary mismatch. Run download_model.py to repair the encoder.")
    return StaticModel(vectors, tokenizer, config, normalize=True)


def _encode(texts: list[str]) -> NDArray[np.float32]:
    return np.asarray(_model().encode(texts, use_multiprocessing=False), dtype=np.float32)


def encode_texts(texts: list[str]) -> NDArray[np.float32]:
    """Public entry point for other local retrieval stages."""
    return _encode(texts)


def _fingerprint(chunks: list[Document], mode: str) -> str:
    if mode == BGE_MODEL:
        revision = f"{BGE_REVISION}-{bge.ENCODING}"
    elif mode == MY_MODEL:
        # Retraining or changed encoding settings change the key, so stale vectors are never reused.
        details = custom.info()
        revision = f"{details['version']}-{custom.encoding(details['base'])}"
    else:
        revision = MODEL_REVISION
    key = hashlib.sha256(f"{CACHE_VERSION}-{mode}-{revision}".encode())
    for doc in chunks:
        key.update(json.dumps([doc.metadata.get("source"), doc.page_content],
                              ensure_ascii=False).encode())
    return key.hexdigest()


class LocalIndex(VectorStore):
    """Rebuild on content changes and reuse the vector snapshot on disk otherwise."""

    def __init__(
        self, chunks: list[Document], mode: str, cache_file: Path | None = None,
        *, embedding: Embeddings | None = None, weights: NDArray[np.float64] | None = None,
    ) -> None:
        self.docs = chunks
        # Some models encode questions and passages differently (e5 uses "query: " and "passage: ").
        self._encoder = bge.encode if mode == BGE_MODEL else _encode
        self._query_encoder = self._encoder
        self.min_similarity = 0.30
        if mode == MY_MODEL:
            self._encoder, self._query_encoder = custom.encode_passages, custom.encode_queries
            self.min_similarity = float(custom.info()["min_similarity"])
        self._embedding = embedding
        if embedding is not None and cache_file is not None:
            raise ValueError("Only named local models support persistent caching.")
        self.mode = mode
        # Only cache document vectors, so retraining never reuses stale scores.
        self.weights = weights if weights is not None else (load_weights() if mode == "local-trained" else None)
        self.cache_hit = False
        key = _fingerprint(chunks, mode)
        if cache_file and cache_file.is_file():
            try:
                with np.load(cache_file, allow_pickle=False) as snapshot:
                    if str(snapshot["fingerprint"]) == key:
                        self.aliases, self.vectors = json.loads(snapshot["terms"].tobytes())
                        self.dense = snapshot["dense"]
                        self.cache_hit = True
            except (ValueError, OSError, KeyError, EOFError, BadZipFile):
                logger.warning("Rebuilding unreadable index.")
        if not self.cache_hit:
            texts = [doc.page_content for doc in chunks]
            self.aliases, self.vectors = _fit(texts)
            if embedding is not None:
                matrix = np.asarray(embedding.embed_documents(texts), dtype=np.float32)
                self.dense = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
            elif mode not in (LOCAL_EMBEDDING_MODEL, "local-bm25"):
                self.dense = self._encoder(texts)
            else:
                self.dense = np.empty((len(chunks), 0), dtype=np.float32)
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                temp = cache_file.with_suffix(f".{uuid4().hex}.tmp")
                try:
                    with temp.open("wb") as output:
                        sparse = json.dumps([self.aliases, self.vectors], ensure_ascii=False)
                        np.savez(output, fingerprint=key, terms=np.frombuffer(sparse.encode(), dtype=np.uint8),
                                 dense=self.dense)
                    temp.replace(cache_file)
                finally:
                    temp.unlink(missing_ok=True)
        self.vocabulary = {term for vector in self.vectors for term in vector}

    @classmethod
    def from_texts(
        cls, texts: list[str], embedding: Embeddings, metadatas: list[dict[str, Any]] | None = None,
        *, ids: list[str] | None = None, **kwargs: Any,
    ) -> LocalIndex:
        """Support LangChain's constructor for a caller-supplied semantic model."""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Provide nonempty texts.")
        chunks = [
            Document(page_content=text, metadata=metadatas[i] if metadatas else {},
                     id=ids[i] if ids else None)
            for i, text in enumerate(texts)
        ]
        return cls(chunks, "local-semantic", embedding=embedding)

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        return [doc for doc, _ in self.rank(query, k)]

    def search_with_confidence(self, query: str, k: int = 4) -> tuple[list[Document], None]:
        """Expand keyword queries for bilingual chat. Local scores are uncalibrated."""
        if self.mode in {LOCAL_EMBEDDING_MODEL, "local-bm25"}:
            from rag_agent.retrieval.advanced_search import expand_query

            query = f"{query} {expand_query(query)}"
        return self.similarity_search(query, k=k), None

    def _term(self, word: str) -> str:
        """Map a word to its indexed form. Documents merge "limits" into "limit" only when both
        occur; a question saying "limits" must still find a library that only says "limit"."""
        if word in self.aliases:
            return self.aliases[word]
        if word in self.vocabulary:
            return word
        return _stem(word, self.vocabulary) or word

    def _terms(self, text: str) -> list[str]:
        return [self._term(w) for w in _words(text)]

    @cached_property
    def bm25(self) -> BM25:
        return BM25([self._terms(doc.page_content) for doc in self.docs])

    def feature_matrix(self, query: str) -> NDArray[np.float64]:
        """Use exactly the same three features for training and live inference."""
        if not self.dense.shape[1]:
            raise ValueError("Ranking features require local embeddings.")
        tokens = self._terms(rewrite_query(query))
        known = set(tokens).intersection(self.vocabulary)
        query_norm = sqrt(len(known) or 1)
        # Each sparse TF-IDF row already has unit length.
        tfidf = [sum(row[t] for t in sorted(known.intersection(row))) / query_norm
                 for row in self.vectors]
        bm25 = self.bm25.score(tokens)
        semantic = cosine_similarity(self._query_encoder([query])[0], self.dense)
        # Compress unbounded BM25 scores to [0, 1) before learning the mix.
        return np.column_stack((tfidf, bm25 / (1.0 + bm25), semantic))

    def rank(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Rank candidates, then reward term coverage and discard weak duplicates."""
        if not query.strip() or k < 1:
            raise ValueError("Search needs a nonempty question and a positive result limit.")
        if self.mode == "local-trained":
            if self.weights is None:
                raise ValueError("Run python train.py to create ranking weights.")
            features = self.feature_matrix(query)
            scores = features @ self.weights
            # Softmax is for training. At inference keep raw scores and the
            # hybrid evidence floor so unrelated queries can still return [].
            ranked = [(float(score), i) for i, score in enumerate(scores)
                      if score > 0 and (features[i, 1] > 0 or features[i, 2] >= 0.30)]
            return self._select(ranked, k)
        rewritten = rewrite_query(query)
        if self.mode == "local-bm25":
            raw = self.bm25.score(self._terms(rewritten))
            return self._select([(float(score), i) for i, score in enumerate(raw) if score > 0], k)
        return self._select(self._reference_scores(query, rewritten), k)

    def _reference_scores(self, query: str, rewritten: str) -> list[tuple[float, int]]:
        """Preserve the original TF-IDF, semantic and fixed hybrid baselines."""
        terms = {self._term(w) for w in _words(rewritten)} & self.vocabulary
        identifiers = set(re.findall(r"\b[A-Z][a-z]+[A-Z]\w*", rewritten))
        if not terms and self.mode == LOCAL_EMBEDDING_MODEL:
            return []
        if self._embedding is not None:
            vector = np.asarray(self._embedding.embed_query(query), dtype=np.float32)
            semantic = self.dense @ (vector / max(float(np.linalg.norm(vector)), 1e-12))
        elif self.dense.shape[1]:
            semantic = self.dense @ self._query_encoder([query])[0]
        else:
            semantic = np.zeros(len(self.docs))
        if self.mode in DENSE_ONLY:
            # Similarity alone: one vectorized cut instead of a lexical pass over every chunk.
            # Compare in float64, exactly as float(semantic[i]) >= min_similarity did.
            keep = np.flatnonzero(np.asarray(semantic, dtype=np.float64) >= self.min_similarity)
            return [(float(semantic[i]), int(i)) for i in keep]
        ranked: list[tuple[float, int]] = []
        for index, row in enumerate(self.vectors):
            common = terms.intersection(row)
            meaning = float(semantic[index])
            if not common and meaning < 0.30:
                continue
            # Sum in a fixed order: set order varies between runs, and float addition is not associative.
            lexical = sum(row[t] for t in sorted(common)) / sqrt(len(terms) or 1)
            score = lexical
            if self.mode == "local-hybrid":
                score = 0.55 * lexical + 0.45 * meaning
            score += 0.15 * len(common) / (len(terms) or 1)
            if identifiers and any(_normal(name) in common for name in identifiers):
                score += 0.20
            ranked.append((score, index))
        return ranked

    def _select(self, ranked: list[tuple[float, int]], k: int) -> list[tuple[Document, float]]:
        ranked.sort(key=lambda pair: -pair[0])
        selected: list[tuple[Document, float]] = []
        seen: set[tuple[str, str]] = set()
        for score, index in ranked:
            # Keep results within 40% of the best. The ratio only means that for a positive best:
            # with a negative best, best * 0.40 > best and every result would be cut.
            if ranked[0][0] > 0 and score < ranked[0][0] * 0.40:
                break
            doc = self.docs[index]
            identity = (str(doc.metadata.get("source")), " ".join(doc.page_content.split()))
            if identity in seen:
                continue
            seen.add(identity)
            selected.append((doc, score))
            if len(selected) == k:
                break
        return selected
