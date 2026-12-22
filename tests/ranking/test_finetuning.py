import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from langchain_core.documents import Document

import finetune
from rag_agent.ranking import finetuning
from rag_agent.config import MY_MODEL
from rag_agent.ranking.finetuning import (
    build_pairs, contrastive_loss, dense_ranker, entry_folds, gold_chunks, primary_chunk, score_rankings, split_pairs,
    train_adapter,
)
from rag_agent.retrieval import custom
from rag_agent.retrieval.search import LocalIndex
from rag_agent.retrieval.sources import json_text


def source(name: str, data: dict) -> Document:
    kind = {"faq": "FAQ", "glossary": "Glossary", "records": "Records"}[data["type"]]
    return Document(page_content=json_text(json.dumps(data)), metadata={"source": name, "kind": kind})


FAQ = source("faq.json", {"type": "faq", "items": [
    {"question": f"Question {i}?", "answer": f"Answer number {i}"} for i in range(6)]})
GLOSSARY = source("terms.json", {"type": "glossary", "items": [
    {"term": "SLA", "aliases": ["service level agreement"], "definition": "a promised response time"}]})
RECORDS = source("rooms.json", {"type": "records", "key": "room", "items": [
    {"room": "B201", "seats": 40, "projector": True}]})


class PairTests(unittest.TestCase):
    def test_aliases_shared_between_entries_never_cross_a_split(self) -> None:
        pairs = build_pairs([FAQ])
        for i, query in enumerate(["  QUESTION  1？", "question 2?"]):
            pairs.append(finetuning.Pair(query, pairs[i].passage, pairs[i].answer, pairs[i].entry))
        for train, check in [split_pairs(pairs, seed=19), *entry_folds(pairs, 4)]:
            for group in (train, check):
                entries = {p.entry for p in group}
                shared = entries.intersection(p.entry for p in pairs[:3])
                self.assertIn(len(shared), {0, 3})

    def test_large_holdout_cannot_leave_an_empty_training_or_validation_fold(self) -> None:
        with self.assertRaisesRegex(ValueError, "held-out"):
            split_pairs(build_pairs([FAQ]), holdout=0.999)

    def test_split_fingerprint_is_order_independent_and_sensitive_to_content(self) -> None:
        train, test = split_pairs(build_pairs([FAQ]))
        key = finetuning.split_fingerprint(train, test)
        self.assertEqual(key, finetuning.split_fingerprint(train[::-1], test[::-1]))
        self.assertNotEqual(key, finetuning.split_fingerprint(test, train))
        changed = finetuning.Pair(train[0].query, train[0].passage, "Corrected.", train[0].entry)
        self.assertNotEqual(key, finetuning.split_fingerprint([changed, *train[1:]], test))

    def test_pairs_from_each_structured_type(self) -> None:
        pairs = build_pairs([FAQ, GLOSSARY, RECORDS, Document(page_content="## Not used\n\nText",
                                                              metadata={"source": "a.md", "kind": "Markdown"})])
        queries = [p.query for p in pairs]
        self.assertIn("Question 0?", queries)
        self.assertIn("What is service level agreement?", queries)
        self.assertIn("What does SLA mean?", queries)
        self.assertIn("seats for B201?", queries)
        self.assertNotIn("Not used", " ".join(queries))
        seats = next(p for p in pairs if p.query == "seats for B201?")
        self.assertEqual(seats.answer, "B201 seats: 40.")
        self.assertEqual(len({p.entry for p in pairs}), 8)

    def test_split_keeps_each_entry_on_one_side(self) -> None:
        pairs = build_pairs([FAQ, GLOSSARY, RECORDS])
        train, test = split_pairs(pairs, 0.25, seed=3)
        self.assertTrue(train and test)
        self.assertFalse({p.entry for p in train} & {p.entry for p in test})
        self.assertEqual((train, test), split_pairs(pairs, 0.25, seed=3))
        with self.assertRaises(ValueError):
            split_pairs(pairs[:2], 0.25)

    def test_folds_check_each_entry_once_and_never_train_on_it(self) -> None:
        pairs = build_pairs([FAQ, GLOSSARY, RECORDS])
        folds = entry_folds(pairs, 4, seed=7)
        checked = [p.entry for _, check in folds for p in check]
        self.assertEqual(sorted(set(checked)), sorted({p.entry for p in pairs}))
        self.assertEqual(sum(len(check) for _, check in folds), len(pairs))
        for train, check in folds:
            self.assertTrue(check)
            self.assertFalse({p.entry for p in train} & {p.entry for p in check})
        with self.assertRaises(ValueError):
            entry_folds(pairs[:2], 4)

    def test_gold_chunks_and_scores(self) -> None:
        pairs = build_pairs([FAQ])
        chunks = [Document(page_content="Answer number 1."), Document(page_content="Answer number 2.")]
        self.assertEqual(gold_chunks(pairs[1], chunks), {0})
        result = score_rankings(pairs[1:3], chunks, lambda q: [1, 0])
        self.assertEqual(result, {"questions": 2, "top1": 0.5, "recall_at_4": 1.0, "mrr": 0.75})

    def test_primary_chunk_prefers_the_chunk_with_the_question(self) -> None:
        pair = build_pairs([FAQ])[1]
        chunks = [Document(page_content="Answer number 1."),  # overlap tail: answer without its question
                  Document(page_content="## Question 1?\n\nAnswer number 1."),
                  Document(page_content="Unrelated.")]
        self.assertEqual(primary_chunk(pair, chunks), 1)
        self.assertEqual(primary_chunk(pair, chunks[:1]), 0)
        self.assertIsNone(primary_chunk(pair, chunks[2:]))


class AdapterTests(unittest.TestCase):
    def test_training_uses_only_labelled_candidates_and_scores_the_whole_index(self) -> None:
        from rag_agent.retrieval.indexing import split_docs
        chunks = split_docs([FAQ])
        pairs = build_pairs([FAQ])
        positions = {doc.page_content: i for i, doc in enumerate(chunks)}
        labelled = [primary_chunk(p, chunks) for p in pairs]
        positions.update({p.query: i for p, i in zip(pairs, labelled)})
        encode = finetune.Cache(lambda texts: np.eye(len(chunks), dtype=np.float32)[[positions[t] for t in texts]])
        base = finetune.Base("toy", "1", encode, encode)
        trained, _ = finetune.fit(pairs[:3], chunks, base, 0.1, steps=10)
        # A held-out passage is neither positive nor negative for the optimizer.
        np.testing.assert_array_equal(trained[labelled[-1]], np.eye(len(chunks))[labelled[-1]])
        rank = dense_ranker(chunks, encode, finetune.adapted(encode, trained))
        self.assertEqual(rank(pairs[-1].query)[0], labelled[-1])
        self.assertEqual(len(rank(pairs[-1].query)), len(chunks))
        with self.assertRaisesRegex(ValueError, "label"):
            finetune.fit(pairs, chunks[:-1], base, 0.1, steps=1)

    def test_quantized_training_queries_are_independent_of_other_questions(self) -> None:
        # Simulate a quantizer whose output varies with padding or other batch items.
        def batch_dependent(texts: list[str]) -> np.ndarray:
            return np.array([[len(t), len(texts)] for t in texts], dtype=np.float32)

        with mock.patch("rag_agent.retrieval.bge.encode", side_effect=batch_dependent):
            base = finetune.installed_bases()[0]
            base.passages(["same", "other"])
            actual = base.queries(["same", "second", "third"])
        np.testing.assert_array_equal(actual, [[4, 1], [6, 1], [5, 1]])

    def test_duplicate_chunks_contribute_fractional_recall_and_missing_labels_fail(self) -> None:
        pair = build_pairs([FAQ])[0]
        chunks = [Document(page_content=pair.answer) for _ in range(2)]
        self.assertEqual(score_rankings([pair], chunks, lambda _: [0])["recall_at_4"], 0.5)
        with self.assertRaisesRegex(ValueError, "label"):
            score_rankings([pair], [], lambda _: [])

    def test_very_unlikely_targets_retain_their_full_loss(self) -> None:
        # An incorrect margin of 2 at temperature 0.01 costs log(1 + exp(200)).
        q = np.array([[1.0, 0.0]])
        loss, _ = contrastive_loss(q, np.vstack([-q, q]), np.array([0]), np.zeros((2, 2)), 0.01, 0.1)
        self.assertAlmostEqual(loss, 200.0)

    def test_thin_training_matches_full_matrix_updates_including_overlaps(self) -> None:
        rng = np.random.default_rng(52)
        for n, m, d in ((3, 5, 16), (4, 9, 6), (8, 4, 6), (5, 6, 3)):
            with self.subTest(questions=n, passages=m, dimensions=d):
                q, c = rng.normal(size=(n, d)), rng.normal(size=(m, d))
                q /= np.linalg.norm(q, axis=1, keepdims=True)
                c /= np.linalg.norm(c, axis=1, keepdims=True)
                pos = np.arange(n) % (m - 1)
                mask = np.zeros((n, m), dtype=bool)
                mask[:, -1] = True
                change = previous = np.zeros((d, d))
                step_size = 1 / (0.2 + (np.linalg.norm(q, 2) * np.linalg.norm(c, 2) / 0.25) ** 2 / n)
                for step in range(1, 10):
                    ahead = change + (step - 2) / (step + 1) * (change - previous)
                    _, grad = contrastive_loss(q, c, pos, ahead, 0.25, 0.1, mask)
                    previous, change = change, ahead - step_size * grad
                expected_loss, _ = contrastive_loss(q, c, pos, change, 0.25, 0.1, mask)
                weights, losses = train_adapter(q, c, pos, penalty=0.1, temperature=0.25, steps=9,
                                                ignore=[{m - 1}] * n)
                np.testing.assert_allclose(weights, np.eye(d) + change, rtol=1e-6, atol=1e-8)
                self.assertAlmostEqual(losses[-1], expected_loss, places=11)

    def test_training_rejects_invalid_temperature_penalty_and_nonfinite_vectors(self) -> None:
        for temp, penalty in ((0, 1), (-1, 1), (float("inf"), 1), (1, float("nan"))):
            with self.subTest(temperature=temp, penalty=penalty), self.assertRaises(ValueError):
                train_adapter(np.eye(2), np.eye(2), [0, 1], penalty=penalty, temperature=temp, steps=1)
        with self.assertRaises(ValueError):
            train_adapter(np.full((2, 2), np.nan), np.eye(2), [0, 1], penalty=1, steps=1)

    def test_gradient_matches_finite_differences(self) -> None:
        rng = np.random.default_rng(0)
        q, c = rng.normal(size=(4, 5)), rng.normal(size=(6, 5))
        positives = np.array([0, 2, 3, 5])
        change = rng.normal(scale=0.1, size=(5, 5))
        _, gradient = contrastive_loss(q, c, positives, change, 0.5, 0.1)
        numeric = np.zeros_like(change)
        for index in np.ndindex(change.shape):
            step = np.zeros_like(change)
            step[index] = 1e-6
            plus = contrastive_loss(q, c, positives, change + step, 0.5, 0.1)[0]
            minus = contrastive_loss(q, c, positives, change - step, 0.5, 0.1)[0]
            numeric[index] = (plus - minus) / 2e-6
        np.testing.assert_allclose(gradient, numeric, rtol=1e-4, atol=1e-7)

    def test_ignored_candidates_are_left_out_entirely(self) -> None:
        rng = np.random.default_rng(5)
        q, c = rng.normal(size=(3, 4)), rng.normal(size=(5, 4))
        positives = np.array([0, 1, 2])
        change = rng.normal(scale=0.1, size=(4, 4))
        ignore = np.zeros((3, 5), dtype=bool)
        ignore[:, 4] = True  # e.g. an overlapping chunk that also holds every answer
        loss, gradient = contrastive_loss(q, c, positives, change, 0.5, 0.1, ignore)
        expected = contrastive_loss(q, c[:4], positives, change, 0.5, 0.1)
        self.assertAlmostEqual(loss, expected[0], places=10)
        np.testing.assert_allclose(gradient, expected[1], atol=1e-12)

    def test_training_ignores_other_gold_chunks_but_never_the_target(self) -> None:
        q = np.eye(3)[:2]
        c = np.eye(3)
        weights, losses = train_adapter(q, c, [0, 1], penalty=0.1, steps=50, ignore=[{0, 2}, {2}])
        self.assertTrue(np.isfinite(losses).all())
        self.assertLess(losses[-1], losses[0])
        with self.assertRaises(ValueError):
            train_adapter(q, c, [0, 1], penalty=0.1, ignore=[{2}])

    def test_training_moves_questions_to_their_passages(self) -> None:
        rng = np.random.default_rng(1)
        passages = np.linalg.qr(rng.normal(size=(16, 16)))[0][:8].astype(np.float32)
        # Each question starts closest to the wrong passage.
        questions = np.roll(passages, 1, axis=0) * 0.9 + passages * 0.3
        positives = list(range(8))
        before = (questions @ passages.T).argmax(axis=1)
        weights, losses = train_adapter(questions, passages, positives, penalty=0.001, steps=500)
        after = (custom.adapt(questions, weights) @ passages.T).argmax(axis=1)
        self.assertLess(losses[-1], losses[0])
        self.assertLess((before == positives).mean(), 0.5)
        self.assertEqual(after.tolist(), positives)

    def test_larger_penalty_stays_closer_to_identity(self) -> None:
        rng = np.random.default_rng(2)
        unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
        q, c = unit(rng.normal(size=(5, 8))), unit(rng.normal(size=(5, 8)))  # BGE vectors have unit length
        distances = []
        for penalty in (0.1, 10.0, 100.0):
            weights, losses = train_adapter(q, c, range(5), penalty=penalty, steps=500)
            self.assertAlmostEqual(losses[-1], losses[-2], places=4)  # converged
            distances.append(float(np.abs(weights - np.eye(8)).max()))
        self.assertEqual(distances, sorted(distances, reverse=True))
        self.assertLess(distances[-1], 0.02)

    def test_untouched_directions_stay_identity(self) -> None:
        # Questions and passages only use the first 3 of 6 dimensions, so the rest must not change.
        rng = np.random.default_rng(4)
        q, c = np.zeros((4, 6)), np.zeros((4, 6))
        q[:, :3], c[:, :3] = rng.normal(size=(4, 3)), rng.normal(size=(4, 3))
        weights, _ = train_adapter(q, c, range(4), penalty=0.01, steps=200)
        np.testing.assert_array_equal(weights[3:, :], np.eye(6)[3:, :])
        np.testing.assert_array_equal(weights[:, 3:], np.eye(6)[:, 3:])

    def test_rejects_mismatched_inputs(self) -> None:
        with self.assertRaises(ValueError):
            train_adapter(np.ones((2, 3)), np.ones((2, 4)), [0, 1], penalty=0.1)
        with self.assertRaises(ValueError):
            train_adapter(np.ones((2, 3)), np.ones((2, 3)), [0, 5], penalty=0.1)

    def test_dense_ranker_orders_by_similarity(self) -> None:
        docs = [Document(page_content="a"), Document(page_content="b")]
        table = {"a": [1.0, 0.0], "b": [0.0, 1.0], "q": [0.2, 0.9]}
        encode = lambda texts: np.array([table[t] for t in texts], dtype=np.float32)  # noqa: E731
        self.assertEqual(dense_ranker(docs, encode, encode)("q"), [1, 0])

    def test_dense_ranker_drops_passages_below_the_floor_like_live_search(self) -> None:
        docs = [Document(page_content="a"), Document(page_content="b")]
        table = {"a": [1.0, 0.0], "b": [0.0, 1.0], "q": [0.2, 0.9]}
        encode = lambda texts: np.array([table[t] for t in texts], dtype=np.float32)  # noqa: E731
        self.assertEqual(dense_ranker(docs, encode, encode, floor=0.5)("q"), [1])


def toy_library(entries: int = 8) -> tuple[Document, list[Document], list[finetuning.Pair], finetune.Base]:
    """Each question scores its answer 0.60 and the next entry 0.59.

    The close distractor gives the contrastive loss something to learn. Questions
    are orthogonal, so an unseen question still scores its answer exactly 0.60.
    """
    from rag_agent.retrieval.indexing import split_docs
    doc = source("faq.json", {"type": "faq", "items": [
        {"question": f"Question {i}?", "answer": f"Answer number {i}"} for i in range(entries)]})
    chunks, pairs = split_docs([doc]), build_pairs([doc])
    eye = np.eye(len(chunks) + len(pairs), dtype=np.float32)
    table = {chunk.page_content: eye[i] for i, chunk in enumerate(chunks)}
    questions = eye[len(chunks):]
    for n, pair in enumerate(pairs):
        i = primary_chunk(pair, chunks)
        table[pair.query] = questions[n]
        table[chunks[i].page_content] = (0.60 * questions[n] + 0.59 * questions[n - 1]
                                         + (1 - 0.60**2 - 0.59**2)**0.5 * eye[i])
    encode = lambda texts: np.array([table[t] for t in texts], dtype=np.float32)  # noqa: E731
    base = finetune.Base("bge-m3", "toy", finetune.Cache(encode), finetune.Cache(encode, queries=True))
    return doc, chunks, pairs, base


def run_trial(doc: Document, base: finetune.Base, *args: str) -> tuple[int, dict]:
    """Run finetune.py on one library document and return its exit code and report."""
    from rag_agent.retrieval.library import Library
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trial"
        with mock.patch.object(finetune, "MY_MODEL_DIR", Path(folder) / "active"), \
                mock.patch.object(finetune, "bge_ready", return_value=True), \
                mock.patch.object(finetune, "installed_bases", return_value=[base]), \
                mock.patch.object(finetune, "benchmark", return_value={}), \
                mock.patch("rag_agent.retrieval.library.Library",
                           return_value=Library(Path(folder) / "test.db", Path(folder))), \
                mock.patch.object(Library, "documents", return_value=[doc]), mock.patch("builtins.print"):
            code = finetune.main(["--candidate-dir", str(path), *args])
        report = json.loads((path / "report.json").read_bytes()) if code == 0 else {}
    return code, report


class FloorTests(unittest.TestCase):
    def test_bad_labels_and_nonfinite_scores_do_not_silently_weaken_the_floor(self) -> None:
        _, chunks, pairs, base = toy_library()
        missing = gold_chunks(pairs[0], chunks)
        incomplete = [chunk for i, chunk in enumerate(chunks) if i not in missing]
        with self.assertRaisesRegex(ValueError, "Missing indexed"):
            finetuning.gold_similarities(pairs, incomplete, base.passages, base.queries)
        for score in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                finetuning.floor_from([score])
        self.assertEqual(finetuning.floor_from([]), 0.30)

    def test_general_benchmark_applies_the_candidate_floor_to_the_same_scores(self) -> None:
        _, chunks, pairs, base = toy_library()
        examples = [mock.Mock(question=p.query, relevant=frozenset({p.source})) for p in pairs]
        weights = np.eye(base.queries([pairs[0].query]).shape[1], dtype=np.float32)
        with mock.patch("rag_agent.ranking.benchmark_data.load_benchmark", return_value=(chunks, {"test": examples})):
            report = finetune.benchmark([base], {base.name: weights},
                                       {base.name: 0.3, "my-model (bge-m3)": 0.65})
        self.assertEqual(report["bge-m3"]["top1"], 1.0)
        self.assertEqual(report["my-model (bge-m3)"]["top1"], 0.0)

    def test_floor_comes_from_questions_the_adapter_never_trained_on(self) -> None:
        _, chunks, pairs, base = toy_library()
        with mock.patch("builtins.print"):
            trials = finetune.cross_validate(pairs, chunks, base, seed=1, steps=300)
        adapter = next(t for t in trials if t["penalty"] == 0.01)
        self.assertAlmostEqual(trials[0]["min_similarity"], 0.55, places=3)
        self.assertAlmostEqual(adapter["min_similarity"], 0.55, places=3)
        # Fitting the floor on the training questions themselves sets it far too high
        # and would hide the answers to new questions.
        weights, _ = finetune.fit(pairs, chunks, base, 0.01, 300)
        seen = finetuning.gold_similarities(pairs, chunks, base.passages, finetune.adapted(base.queries, weights))
        self.assertGreater(finetuning.floor_from(seen), 0.65)

    def test_installed_floor_is_the_validated_one_and_the_gate_applies_it(self) -> None:
        doc, _, _, base = toy_library()
        with mock.patch.object(finetune, "PENALTIES", (0.01,)):  # a strong adapter that fits its questions
            code, report = run_trial(doc, base, "--steps", "300", "--seed", "4")
            self.assertEqual(code, 0)
            self.assertLess(report["min_similarity"], 0.6)
            self.assertEqual(report["encoding"], custom.encoding("bge-m3"))
            # Every held-out answer scores 0.6, above the validated floor, so none are hidden.
            self.assertEqual(report["held_out"][report["candidate"]]["recall_at_4"], 1.0)
            # A floor above 0.6 hides every held-out answer, and the gate must see that.
            with mock.patch.object(finetune, "floor_from", return_value=0.65):
                _, strict = run_trial(doc, base, "--steps", "300", "--seed", "4")
        self.assertEqual(strict["held_out"][strict["candidate"]]["recall_at_4"], 0.0)
        self.assertFalse(strict["eligible"])

    def test_four_entries_train_without_errors(self) -> None:
        doc, _, _, base = toy_library(entries=4)
        self.assertEqual(run_trial(doc, base, "--steps", "2")[0], 0)

class StatisticalGateTests(unittest.TestCase):
    """The install gate needs a gain larger than chance, not just a higher point estimate."""

    @staticmethod
    def rows(ranks: list[float], recall: list[float] | None = None) -> dict[str, list[float]]:
        return {"reciprocal_rank": ranks, "recall_at_k": recall or [1.0] * len(ranks)}

    def benchmark(self, base: list[float], candidate: list[float]) -> dict:
        return {"bge-m3": {"reciprocal_ranks": base}, "my-model (bge-m3)": {"reciprocal_ranks": candidate}}

    def test_a_large_consistent_gain_passes(self) -> None:
        held = {"bge-m3": self.rows([0.5] * 37), "my-model (bge-m3)": self.rows([1.0] * 37)}
        result = finetune.gate("my-model (bge-m3)", held, self.benchmark([1.0] * 80, [1.0] * 80),
                               [f"e{i}" for i in range(37)], seed=0)
        self.assertTrue(result["eligible"], result)
        self.assertEqual(result["held_out_mrr"]["decision"], "better")

    def test_a_one_question_gain_is_not_enough(self) -> None:
        # The old gate installed this: held-out MRR 0.973 >= 0.959, recall equal, benchmark equal.
        base = [1.0] * 35 + [0.5, 0.5]
        held = {"bge-m3": self.rows(base), "my-model (bge-m3)": self.rows([1.0] * 36 + [0.5])}
        result = finetune.gate("my-model (bge-m3)", held, self.benchmark([1.0] * 80, [1.0] * 80),
                               [f"e{i // 2}" for i in range(37)], seed=0)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["reason"], "the gain over BGE-M3 is not statistically supported")

    def test_a_benchmark_loss_blocks_installation(self) -> None:
        held = {"bge-m3": self.rows([0.5] * 37), "my-model (bge-m3)": self.rows([1.0] * 37)}
        result = finetune.gate("my-model (bge-m3)", held, self.benchmark([1.0] * 80, [0.5] * 80),
                               [f"e{i}" for i in range(37)], seed=0)
        self.assertFalse(result["eligible"])
        self.assertEqual(result["benchmark_mrr"]["decision"], "worse")

    def test_missing_benchmark_or_plain_bge_never_installs(self) -> None:
        held = {"bge-m3": self.rows([0.5] * 37), "my-model (bge-m3)": self.rows([1.0] * 37)}
        clusters = [f"e{i}" for i in range(37)]
        self.assertFalse(finetune.gate("my-model (bge-m3)", held, {}, clusters, seed=0)["eligible"])
        self.assertFalse(finetune.gate("bge-m3", held, {}, clusters, seed=0)["eligible"])


class SearchTests(unittest.TestCase):
    def test_my_model_uses_its_question_encoder_and_floor(self) -> None:
        chunks = [Document(page_content="Parking costs $5.", metadata={"source": "p.md"}),
                  Document(page_content="The lobby opens at 8:00.", metadata={"source": "l.md"})]
        passages = lambda texts: np.eye(2, dtype=np.float32)[: len(texts)]  # noqa: E731
        questions = mock.Mock(return_value=np.array([[0.6, 0.8]], dtype=np.float32))
        settings = {"base": "bge-m3", "version": "test", "min_similarity": 0.7}
        with mock.patch.object(custom, "info", return_value=settings), \
                mock.patch.object(custom, "encode_passages", passages), \
                mock.patch.object(custom, "encode_queries", questions):
            index = LocalIndex(chunks, MY_MODEL)
            found = index.similarity_search("When does the lobby open?", k=2)
        questions.assert_called_once()
        # Parking scores 0.6, below this model's 0.7 floor, so only the lobby remains.
        self.assertEqual([d.metadata["source"] for d in found], ["l.md"])

    def test_saved_model_must_name_a_known_base(self) -> None:
        settings = {"base": "other-model", "base_revision": "x", "version": "v", "min_similarity": 0.3}
        custom.reset()
        try:
            with mock.patch.object(custom, "my_model_ready", return_value=True), \
                    mock.patch.object(Path, "read_bytes", return_value=json.dumps(settings).encode()):
                with self.assertRaisesRegex(ValueError, "unknown base"):
                    custom.info()
        finally:
            custom.reset()

    def test_changed_encoding_settings_invalidate_the_model_and_its_index(self) -> None:
        from rag_agent.retrieval import bge, search
        self.assertEqual(bge.ENCODING, f"int8-cls-{bge.MAX_TOKENS}")  # unchanged, so BGE-M3 caches stay valid
        chunks = [Document(page_content="Parking costs $5.", metadata={"source": "p.md"})]
        settings = {"base": "bge-m3", "base_revision": finetune.BGE_REVISION, "version": "v",
                    "min_similarity": 0.3, "encoding": bge.ENCODING}
        with mock.patch.object(custom, "info", return_value=settings):
            before = search._fingerprint(chunks, MY_MODEL)
            with mock.patch.object(bge, "ENCODING", "int8-cls-256"):
                self.assertNotEqual(search._fingerprint(chunks, MY_MODEL), before)
        custom.reset()
        self.addCleanup(custom.reset)
        with mock.patch.object(custom, "my_model_ready", return_value=True), \
                mock.patch.dict(custom.BASES, {"bge-m3": (finetune.BGE_REVISION, lambda: True)}), \
                mock.patch.object(Path, "read_bytes", return_value=json.dumps(settings).encode()):
            self.assertEqual(custom.info()["encoding"], bge.ENCODING)
            custom.reset()
            with mock.patch.object(bge, "ENCODING", "int8-cls-256"), \
                    self.assertRaisesRegex(ValueError, "different .* settings"):
                custom.info()

    def test_qwen_encoding_names_its_instruction(self) -> None:
        from rag_agent.retrieval import qwen
        before = qwen.encoding()
        with mock.patch.object(qwen, "INSTRUCTION", "Query:"):
            self.assertNotEqual(qwen.encoding(), before)

    def test_adapt_returns_unit_vectors(self) -> None:
        vectors = custom.adapt(np.array([[1.0, 0.0]], dtype=np.float32), np.array([[2.0, 0.0], [0.0, 1.0]], dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(vectors[0])), 1.0, places=6)
        with self.assertRaises(ValueError):
            custom.adapt(np.array([[1.0, 0.0]], dtype=np.float32), np.zeros((2, 2), dtype=np.float32))


class ReleaseTests(unittest.TestCase):
    def test_position_trial_keeps_all_outputs_separate(self) -> None:
        import finetune_llm as llm

        with TemporaryDirectory() as folder, mock.patch.object(llm, "WORK", Path(folder)), \
                mock.patch.object(Path, "is_file", return_value=True), mock.patch("subprocess.run") as child, \
                mock.patch.object(llm, "export") as publish, mock.patch.object(llm, "log"):
            llm.main(["--position-trial", "--epochs", "1", "--threads", "3"])
            self.assertEqual(child.call_count, 2)
            for call in child.call_args_list:
                self.assertIn("--position-trial", call.args[0])
            trial = Path(folder) / "position-trial"
            publish.assert_called_once_with(trial / "merged", trial / "onnx", "int4",
                                            metadata=trial / "merged" / "atlas-adapter.json")

    def test_position_trial_requires_a_matching_verified_parent(self) -> None:
        import finetune_llm as llm

        args = mock.Mock(rank=8, alpha=16, dropout=0.05)
        saved = dict(rank=8, alpha=16, dropout=0.05, targets=llm.TARGETS, data_sha256="same",
                     adapter_sha256="verified")
        with mock.patch.object(llm, "checked_adapter", return_value=saved) as checked:
            self.assertEqual(llm.position_parent(args, "same"), "verified")
            checked.assert_called_once_with(llm.WORK / "adapter")
            with self.assertRaisesRegex(ValueError, "data"):
                llm.position_parent(args, "different")
            args.rank = 4
            with self.assertRaisesRegex(ValueError, "LoRA"):
                llm.position_parent(args, "same")

    def test_local_training_exits_each_heavy_process_before_the_next_one(self) -> None:
        import finetune_llm as llm

        stages = []

        def child(cmd, *, check):
            self.assertTrue(check)
            self.assertIn("--threads", cmd)
            self.assertEqual(cmd[cmd.index("--threads") + 1], "3")
            if "--adapter-only" in cmd:
                self.assertIn("--fp32", cmd)
                self.assertEqual(cmd[cmd.index("--epochs") + 1], "2")
                stages.append("train")
            else:
                self.assertIn("--merge-only", cmd)
                stages.append("merge")

        def publish(source, destination, precision, *, metadata):
            self.assertEqual((source, destination, precision), (llm.WORK / "merged", llm.LOCAL_LLM_DIR, "int8"))
            self.assertEqual(metadata, source / "atlas-adapter.json")
            stages.append("export")

        with TemporaryDirectory() as folder, mock.patch.object(llm, "WORK", Path(folder)), \
                mock.patch.object(Path, "is_file", return_value=True), mock.patch.dict("sys.modules", {"torch": None}), \
                mock.patch("subprocess.run", side_effect=child), mock.patch.object(llm, "export", side_effect=publish):
            llm.main(["--epochs", "2", "--fp32", "--precision", "int8", "--threads", "3"])
        self.assertEqual(stages, ["train", "merge", "export"])

    def test_a_failed_fit_never_merges_or_publishes_an_older_checkpoint(self) -> None:
        import finetune_llm as llm

        with TemporaryDirectory() as folder, mock.patch.object(llm, "WORK", Path(folder)), \
                mock.patch.object(Path, "is_file", return_value=True), mock.patch.dict("sys.modules", {"torch": None}), \
                mock.patch("subprocess.run", side_effect=OSError("fit failed")) as child, \
                mock.patch.object(llm, "export") as publish:
            with self.assertRaisesRegex(OSError, "fit failed"):
                llm.main([])
            self.assertEqual(child.call_count, 1)
            publish.assert_not_called()

    def test_local_merge_checks_weights_settings_and_base_revision_before_loading_torch(self) -> None:
        import finetune_llm as llm

        with TemporaryDirectory() as folder:
            adapter = Path(folder)
            files = [adapter / "adapter_config.json", adapter / "adapter_model.safetensors"]
            for file in files:
                file.write_bytes(b"original")
            metadata = {"base_revision": llm.LLM_BASE_REVISION, "adapter_sha256": llm.sha256(files)}
            record = adapter / "atlas-adapter.json"
            record.write_text(json.dumps(metadata))
            self.assertEqual(llm.checked_adapter(adapter), metadata)
            for file in files:
                file.write_bytes(b"changed")
                with self.subTest(name=file.name), self.assertRaisesRegex(ValueError, "adapter"):
                    llm.checked_adapter(adapter)
                file.write_bytes(b"original")
            record.write_text(json.dumps({**metadata, "base_revision": "other"}))
            with self.assertRaisesRegex(ValueError, "revision"):
                llm.checked_adapter(adapter)

    def test_local_llm_export_cannot_destroy_the_serving_model_on_failure(self) -> None:
        import finetune_llm

        with TemporaryDirectory() as folder:
            root = Path(folder)
            current = root / "local-llm"
            current.mkdir()
            (current / "model.onnx").write_bytes(b"original")
            with mock.patch.object(finetune_llm, "WORK", root), mock.patch.object(finetune_llm, "log"), \
                    mock.patch("subprocess.run", side_effect=OSError("builder failed")), \
                    self.assertRaisesRegex(OSError, "builder failed"):
                finetune_llm.export(root / "merged", current, "int4")
            self.assertEqual((current / "model.onnx").read_bytes(), b"original")

    def test_local_llm_export_publishes_weights_tokenizer_and_metadata_together(self) -> None:
        import finetune_llm

        with TemporaryDirectory() as folder:
            root = Path(folder)
            current = root / "local-llm"
            source = root / "merged"
            source.mkdir()
            (source / "tokenizer.json").write_text("{}")
            metadata = root / "atlas-adapter.json"
            metadata.write_text('{"best_epoch": 2}')

            def build(command, *, check):
                self.assertTrue(check)
                stage = Path(command[command.index("-o") + 1])
                self.assertNotEqual(stage, current)
                stage.mkdir(exist_ok=True)
                (stage / "model.onnx").write_bytes(b"network")
                (stage / "model.onnx.data").write_bytes(b"weights")
                (stage / "genai_config.json").write_text('{"model":{"decoder":{"filename":"model.onnx"}}}')

            with mock.patch.object(finetune_llm, "WORK", root), mock.patch.object(finetune_llm, "log"), \
                    mock.patch("subprocess.run", side_effect=build):
                finetune_llm.export(source, current, "int4", metadata=metadata)
            self.assertEqual((current / "model.onnx.data").read_bytes(), b"weights")
            self.assertEqual((current / metadata.name).read_bytes(), metadata.read_bytes())
            self.assertTrue((current / "tokenizer.json").is_file())
            config = json.loads((current / "genai_config.json").read_bytes())
            self.assertEqual(config["model"]["decoder"]["session_options"]["intra_op_num_threads"], 8)
            from rag_agent.llm.local import runtime_info

            info = runtime_info(current)
            self.assertEqual(info["precision"], "int4")
            for name in ("genai_config.json", "model.onnx", "model.onnx.data", "tokenizer.json", "atlas-adapter.json"):
                path = current / name
                original = path.read_bytes()
                self.assertEqual(info["sha256"][name], finetune_llm.sha256([path]))
                path.write_bytes(b"unexpected change")
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "export"):
                    runtime_info(current)
                path.write_bytes(original)

    def test_comparison_writes_a_reproducible_report_without_replacing_live_files(self) -> None:
        from rag_agent.retrieval.indexing import split_docs
        docs = [FAQ]
        chunks = split_docs(docs)
        pairs = build_pairs(docs)
        labels = {doc.page_content: i for i, doc in enumerate(chunks)}
        labels.update({p.query: primary_chunk(p, chunks) for p in pairs})

        def encode(texts: list[str]) -> np.ndarray:
            return np.eye(len(chunks), dtype=np.float32)[[labels[t] for t in texts]]

        base = finetune.Base("bge-m3", "toy", finetune.Cache(encode), finetune.Cache(encode, queries=True))
        unused = mock.Mock(side_effect=AssertionError("BGE-only training loaded the Qwen encoder"))
        qwen = finetune.Base("qwen3-embedding", "unused", finetune.Cache(unused), finetune.Cache(unused, queries=True))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trial"
            with mock.patch.object(finetune, "MY_MODEL_DIR", Path(folder) / "active"), \
                    mock.patch.object(finetune, "REPORT", Path(folder) / "live.json"), \
                    mock.patch.object(finetune, "bge_ready", return_value=True), \
                    mock.patch.object(finetune, "installed_bases", return_value=[base, qwen]), \
                    mock.patch.object(finetune, "benchmark", return_value={}), \
                    mock.patch("rag_agent.retrieval.library.Library") as library, mock.patch("builtins.print"):
                library.return_value.documents.return_value = docs
                result = finetune.main(["--candidate-dir", str(path), "--steps", "2", "--seed", "123",
                                        "--base", "bge-m3"])
            self.assertEqual(result, 0)
            self.assertFalse((Path(folder) / "active").exists())
            self.assertFalse((Path(folder) / "live.json").exists())
            report = json.loads((path / "report.json").read_bytes())
            self.assertEqual(report["chosen"], "bge-m3")
            self.assertFalse(report["installed"])
            self.assertEqual(report["split_fingerprint"],
                             finetuning.split_fingerprint(*split_pairs(pairs, seed=123)))
            self.assertIn("bge-m3", report["losses"])

    def test_install_recovers_previous_adapter_after_a_failed_swap(self) -> None:
        with TemporaryDirectory() as folder:
            current = Path(folder) / "my-model"
            current.mkdir()
            (current / "original").write_text("existing model")
            original_rename = Path.rename

            def fail_staged(path: Path, target: Path) -> Path:
                if target == current and (path / "adapter.npz").is_file():
                    raise OSError("Simulated busy directory")
                return original_rename(path, target)

            with mock.patch.object(finetune, "MY_MODEL_DIR", current), mock.patch.object(Path, "rename", fail_staged):
                with self.assertRaisesRegex(OSError, "busy"):
                    finetune.install(np.eye(2), {"version": "candidate"})
            self.assertTrue((current / "original").exists())

    def test_saving_a_candidate_never_changes_an_existing_directory(self) -> None:
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            previous = directory / "adapter.npz"
            previous.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                finetune.write_candidate(directory, np.eye(2), {"version": "candidate"})
            self.assertEqual(previous.read_bytes(), b"original")

    def test_version_matches_fitted_weights_after_export(self) -> None:
        with TemporaryDirectory() as folder:
            current = Path(folder) / "my-model"
            details = {"base": "bge-m3", "base_revision": finetune.BGE_REVISION, "version": "wrong",
                       "min_similarity": 0.3, "format": 3}
            with mock.patch.object(finetune, "MY_MODEL_DIR", current), \
                    mock.patch.object(custom, "MY_MODEL_DIR", current), \
                    mock.patch.object(custom, "my_model_ready", return_value=True), \
                    mock.patch.dict(custom.BASES, {"bge-m3": (finetune.BGE_REVISION, lambda: True)}):
                custom.reset()
                self.addCleanup(custom.reset)
                finetune.install(np.eye(custom.DIMENSIONS, dtype=np.float32), details)
                with self.assertRaisesRegex(ValueError, "version"):
                    custom.adapter()


if __name__ == "__main__":
    unittest.main()
