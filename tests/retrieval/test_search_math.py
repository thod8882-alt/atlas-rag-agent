"""Retrieval maths checked against brute-force references on random corpora (fixed seeds)."""
import math
import random
import unicodedata
import unittest
from collections import Counter

import numpy as np
from langchain_core.documents import Document

from rag_agent.ranking.ranking_math import BM25, cosine_similarity
from rag_agent.retrieval.evidence import _complete_span
from rag_agent.retrieval.search import LocalIndex, _words

VOCAB = ["alpha", "beta", "gamma", "delta", "limit", "limits", "search", "searching", "vector", "token",
         "index", "query", "score", "chunk", "model", "answer", "rank", "cache", "music", "river"]


def corpus(rng: random.Random, size: int) -> list[Document]:
    docs = []
    for i in range(size):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(3, 25))]
        heading = f"## {rng.choice(VOCAB)} {rng.choice(VOCAB)}\n" if rng.random() < 0.5 else ""
        docs.append(Document(page_content=heading + " ".join(words) + ".", metadata={"source": f"d{i}.md"}))
    return docs


def bm25_reference(documents, query, k1, b):
    n = len(documents)
    avgdl = sum(map(len, documents)) / n if sum(map(len, documents)) else 1.0
    out = []
    for doc in documents:
        tf = Counter(doc)
        total = 0.0
        for term in query:  # repeated query terms count again
            df = sum(term in d for d in documents)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            f = tf[term]
            total += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(doc) / avgdl)) if f else 0.0
        out.append(total)
    return out


def tfidf_reference(texts):
    """Dense re-derivation of search._fit: sublinear tf, smoothed idf, unit body, heading bonus."""
    tokens = [_words(t) for t in texts]
    words = {w for row in tokens for w in row}
    alias = {}
    for w in words:
        for suffix in ("s", "ing"):
            stem = w[:-len(suffix)]
            if w.endswith(suffix) and len(stem) >= 4 and stem in words:
                alias[w] = stem
    rows = [Counter(alias.get(w, w) for w in row) for row in tokens]
    n = len(texts)
    df = Counter(w for row in rows for w in row)
    vectors = []
    for text, row in zip(texts, rows):
        body = {w: (1 + math.log(c)) * (1 + math.log((1 + n) / (1 + df[w]))) for w, c in row.items()}
        norm = math.sqrt(sum(v * v for v in body.values())) or 1.0
        body = {w: v / norm for w, v in body.items()}
        for line in text.splitlines():
            if line.startswith("## "):
                terms = {alias.get(w, w) for w in _words(line[3:])}
                for t in terms:
                    body[t] = body.get(t, 0.0) + 1 / len(terms)
        norm = math.sqrt(sum(v * v for v in body.values())) or 1.0
        vectors.append({w: v / norm for w, v in body.items()})
    return vectors


def select_reference(ranked, docs, k):
    order = sorted(ranked, key=lambda p: -p[0])  # stable: ties keep index order
    out, seen = [], set()
    for score, i in order:
        if order[0][0] > 0 and score < 0.4 * order[0][0]:
            break
        key = (docs[i].metadata["source"], " ".join(docs[i].page_content.split()))
        if key not in seen:
            seen.add(key)
            out.append((i, score))
            if len(out) == k:
                break
    return out


class BM25Reference(unittest.TestCase):
    def test_scores_equal_the_formula_on_random_corpora(self):
        rng = random.Random(7)
        for trial in range(30):
            documents = [[rng.choice(VOCAB[:8]) for _ in range(rng.randint(0, 15))] for _ in range(rng.randint(1, 12))]
            query = [rng.choice(VOCAB[:10]) for _ in range(rng.randint(1, 5))]
            k1, b = rng.uniform(0.1, 3.0), rng.choice([0.0, 0.3, 0.75, 1.0])
            got = BM25(documents, k1, b).score(query)
            want = bm25_reference(documents, query, k1, b)
            with self.subTest(trial=trial):
                np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)
                self.assertTrue((got >= 0).all())  # the log1p idf variant is never negative

    def test_more_occurrences_help_and_longer_documents_hurt(self):
        index = BM25([["limit"], ["limit", "limit"], ["limit"] + ["x"] * 9])
        s = index.score(["limit"])
        self.assertGreater(s[1], s[0])
        self.assertGreater(s[0], s[2])


class TfidfReference(unittest.TestCase):
    def test_index_vectors_equal_the_dense_derivation(self):
        rng = random.Random(11)
        for trial in range(15):
            docs = corpus(rng, rng.randint(2, 15))
            index = LocalIndex(docs, "local-tfidf")
            want = tfidf_reference([d.page_content for d in docs])
            with self.subTest(trial=trial):
                for got_row, want_row in zip(index.vectors, want):
                    self.assertEqual(set(got_row), set(want_row))
                    for term, value in want_row.items():
                        self.assertAlmostEqual(got_row[term], value, places=12)
                    self.assertAlmostEqual(math.sqrt(sum(v * v for v in got_row.values())), 1.0, places=12)

    def test_ranking_equals_cosine_plus_coverage_then_selection(self):
        rng = random.Random(13)
        for trial in range(25):
            docs = corpus(rng, rng.randint(3, 15))
            index = LocalIndex(docs, "local-tfidf")
            query = " ".join(rng.choice(VOCAB) for _ in range(rng.randint(1, 4)))
            terms = {index._term(w) for w in _words(query)} & index.vocabulary
            ranked = []
            for i, row in enumerate(index.vectors):
                common = terms & set(row)
                if common:
                    lexical = sum(row[t] for t in sorted(common)) / math.sqrt(len(terms))
                    ranked.append((lexical + 0.15 * len(common) / len(terms), i))
            want = select_reference(ranked, docs, 4)
            got = [(docs.index(doc), score) for doc, score in index.rank(query, 4)]
            with self.subTest(trial=trial, query=query):
                self.assertEqual([i for i, _ in got], [i for i, _ in want])
                np.testing.assert_allclose([s for _, s in got], [s for _, s in want], rtol=0, atol=1e-15)


class SelectionAndNormalization(unittest.TestCase):
    def setUp(self):
        self.docs = [Document(page_content=f"text {i}", metadata={"source": f"{i}.md"}) for i in range(6)]
        self.index = LocalIndex(self.docs, "local-tfidf")

    def test_selection_is_stable_deduplicated_and_cut_at_40_percent(self):
        rng = random.Random(3)
        for trial in range(200):
            scores = [rng.choice([0.1, 0.2, 0.5, 1.0, rng.random()]) for _ in self.docs]
            ranked = [(s, i) for i, s in enumerate(scores)]
            got = [(self.docs.index(d), s) for d, s in self.index._select(list(ranked), 3)]
            with self.subTest(trial=trial):
                self.assertEqual(got, select_reference(ranked, self.docs, 3))

    def test_a_negative_best_score_does_not_empty_the_results(self):
        got = self.index._select([(-0.2, 0), (-0.5, 1)], 4)
        self.assertEqual([self.docs.index(d) for d, _ in got], [0, 1])

    def test_decomposed_text_matches_a_typed_question(self):
        nfd = unicodedata.normalize("NFD", "Tiếng Việt hỗ trợ tìm kiếm.")
        docs = [Document(page_content=nfd, metadata={"source": "vi.md"}),
                Document(page_content="Parking costs five dollars.", metadata={"source": "en.md"})]
        for mode in ("local-tfidf", "local-bm25"):
            with self.subTest(mode=mode):
                hits = [d.metadata["source"] for d, _ in LocalIndex(docs, mode).rank("tiếng việt")]
                self.assertEqual(hits, ["vi.md"])
        self.assertEqual(_words("ＡＢＣ １２３ ﬁle"), ["abc", "123", "file"])  # full-width and ligature forms

    def test_a_plural_question_finds_a_singular_only_library(self):
        docs = [Document(page_content="The upload limit is 20 files per chat.", metadata={"source": "a.md"}),
                Document(page_content="Parking costs five dollars.", metadata={"source": "b.md"})]
        for mode in ("local-tfidf", "local-bm25"):
            with self.subTest(mode=mode):
                hits = [d.metadata["source"] for d, _ in LocalIndex(docs, mode).rank("limits")]
                self.assertEqual(hits, ["a.md"])


class CosineReference(unittest.TestCase):
    def test_cosine_equals_the_definition_at_extreme_scales(self):
        rng = np.random.default_rng(5)
        for scale in (1e-200, 1e-8, 1.0, 1e8, 1e200):
            q, m = rng.normal(size=16), rng.normal(size=(9, 16))
            want = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q))
            with self.subTest(scale=scale):
                np.testing.assert_allclose(cosine_similarity(q * scale, m * scale), want, rtol=1e-12, atol=1e-12)


class QuoteSpans(unittest.TestCase):
    def test_an_overlapping_later_occurrence_can_be_the_complete_one(self):
        self.assertTrue(_complete_span("Mx. x. x.", "x. x."))
        self.assertFalse(_complete_span("Mx. x.", "x. x."))


if __name__ == "__main__":
    unittest.main()
