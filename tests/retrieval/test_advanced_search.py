"""Offline regression tests for the bilingual benchmark and retrieval pipeline."""

from __future__ import annotations

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray

from rag_agent.retrieval.advanced_search import (
    FEATURE_NAMES,
    AdvancedIndex,
    KnowledgeGraph,
    bilingual_embeddings,
    bilingual_terms,
    expand_query,
    maximal_marginal_relevance,
    query_variants,
    reciprocal_rank_fusion,
    semantic_chunk,
)
from rag_agent.ranking.benchmark_data import BENCHMARK_PATH, BenchmarkExample, load_benchmark


def _stub_encoder(texts: list[str]) -> NDArray[np.float32]:
    """Tiny deterministic vectors so tests need neither a network nor a model install."""
    vocab = ["archive", "studio", "database", "open", "audio", "backup", "schedule"]
    return np.array([[text.casefold().count(word) for word in vocab] for text in texts],
                    dtype=np.float32)


def _doc(name: str, text: str) -> Document:
    return Document(page_content=text, metadata={"source": name, "page": 3})


class BenchmarkTest(unittest.TestCase):
    def test_stratified_disjoint_groups(self) -> None:
        docs, splits = load_benchmark()
        self.assertEqual(len(docs), 17)
        self.assertEqual({k: len(v) for k, v in splits.items()},
                         {"train": 300, "validation": 100, "test": 100})
        groups: set[str] = set()
        questions: set[str] = set()
        for rows in splits.values():
            self.assertEqual(sum(not r.relevant for r in rows), len(rows) // 5)
            self.assertTrue(any(len(r.relevant) > 1 for r in rows))
            topics = {r.group for r in rows}
            self.assertTrue(groups.isdisjoint(topics))
            groups.update(topics)
            for group in topics:
                languages = [r.language for r in rows if isinstance(r, BenchmarkExample) and r.group == group]
                self.assertEqual(sorted(languages), ["en"] * 5 + ["vi"] * 5)
            questions.update(r.question for r in rows)
        self.assertEqual(len(groups), 50)
        self.assertEqual(len(questions), 500)

    def test_rejects_bad_labels_leakage_and_filesystem_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.json"
            data = json.loads(BENCHMARK_PATH.read_bytes())
            first = data["examples"][0]
            for change in ({"split": "test"}, {"group": "  "}, {"language": "other"},
                           {"relevant": ["unknown.md"]}, {"relevant": ["api.md", "api.md"]},
                           {"question": data["examples"][1]["question"].upper() + "!"}):
                with self.subTest(change=change):
                    data["examples"][0] = {**first, **change}
                    path.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_benchmark(path)
            data["examples"][0] = first
            data["documents"]["../.env"] = "not a valid label"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_benchmark(path)


class SearchTest(unittest.TestCase):
    def setUp(self) -> None:
        encoder = patch("rag_agent.retrieval.search._encode", side_effect=_stub_encoder)
        encoder.start()
        self.addCleanup(encoder.stop)
        self.docs = [
            _doc("records.md", "The archive is open for visitors."),
            _doc("sound.md", "The recording studio has audio equipment."),
            _doc("data.md", "The database backup schedule."),
        ]

    def test_bilingual_word_boundaries_and_embeddings(self) -> None:
        self.assertEqual(bilingual_terms("phòng thu âm"), ["studio"])
        self.assertEqual(bilingual_terms("phong luu tru"), ["archive"])
        vectors = bilingual_embeddings(["phòng lưu trữ", "archive", "phòng thu âm"])
        np.testing.assert_array_equal(vectors[0], vectors[1])
        self.assertFalse(np.array_equal(vectors[1], vectors[2]))
        index = AdvancedIndex(self.docs)
        self.assertEqual(index.rank("Phòng lưu trữ mở cửa khi nào?")[0][0], self.docs[0])
        self.assertEqual(index.rank("phòng thu âm")[0][0], self.docs[1])

    def test_expansion_and_subqueries(self) -> None:
        self.assertIn("request", expand_query("thời gian chờ"))
        variants = query_variants("archive hours and studio booking")
        self.assertIn("archive hours", variants)
        self.assertIn("studio booking", variants)
        self.assertEqual(len(variants), len(set(variants)))
        self.assertLessEqual(len(query_variants("one question and " * 100)), 5)

    def test_reciprocal_ranks_and_diversity(self) -> None:
        fused = reciprocal_rank_fusion([[3, 3, 2], [4, 2]], k=5)
        self.assertAlmostEqual(fused[2], 2.0 / 7)
        self.assertEqual(next(iter(fused)), 2)
        order = maximal_marginal_relevance([1, .99, .8], [[1, 0], [1, 0], [0, 1]], k=2)
        self.assertEqual(order, [0, 2])
        with self.assertRaises(ValueError):
            maximal_marginal_relevance([1], [[1], [2]])

    def test_graph_propagates_through_shared_entities(self) -> None:
        graph = KnowledgeGraph([["shuttle", "cedar"], ["cedar", "fair"], ["studio"]])
        self.assertIn("fair", graph.neighbors("Cedar"))
        support = graph.propagate({"shuttle"}, np.array([1.0, 0.0, 0.0]))
        self.assertGreater(support[1], 0)
        self.assertEqual(support[2], 0)
        index = AdvancedIndex(self.docs)
        with patch.object(index.graph, "propagate", side_effect=AssertionError("graph disabled")):
            self.assertEqual(index.rank("studio", graph=False)[0][0], self.docs[1])

    def test_features_share_baselines_and_keep_cache_private(self) -> None:
        index = AdvancedIndex(self.docs)
        query = "database backup"
        x = index.features(query)
        self.assertEqual(x.shape, (3, len(FEATURE_NAMES)))
        np.testing.assert_allclose(x[:, :3], index.base.feature_matrix(query))
        x[:] = 42
        self.assertFalse(np.any(index.features(query) == 42))
        with ThreadPoolExecutor(max_workers=4) as workers:
            queries = ["studio", "archive", "database backup", "phòng thu âm"] * 5
            results = list(workers.map(index.features, queries))
        for q, result in zip(queries, results):
            np.testing.assert_array_equal(result, index.features(q))

    def test_semantic_chunks_and_provenance(self) -> None:
        first = "Archive " * 29 + ". "
        second = "Studio " * 31 + "."
        doc = _doc("report.md", first + second)
        chunks = semantic_chunk([doc])
        self.assertEqual([doc.page_content for doc in chunks], [first, second])
        self.assertEqual(chunks[1].metadata, {**doc.metadata, "start_index": len(first)})
        self.assertNotIn("start_index", doc.metadata)
        self.assertEqual(len(semantic_chunk(self.docs)), len(self.docs))
        run = _doc("long.md", "a" * 2507)
        parts = semantic_chunk([run])
        self.assertTrue(all(len(p.page_content) <= 1000 for p in parts))
        self.assertEqual("".join(p.page_content for p in parts), run.page_content)

    def test_filters_and_input_checks(self) -> None:
        index = AdvancedIndex([*self.docs, self.docs[0]])
        self.assertEqual(len(index.rank("archive")), 1)
        self.assertEqual(index.rank("zzqxx"), [])
        for q, k in [("  ", 4), ("studio", 0)]:
            with self.assertRaises(ValueError):
                index.rank(q, k=k)
        with self.assertRaises(ValueError):
            AdvancedIndex([])
