"""Cross-encoder scoring, passage reranking and offline sentence choice, with a mocked model."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np
from langchain_core.documents import Document

import calibrate_cross_encoder
from rag_agent.assistant import coordinator
from rag_agent.retrieval import cross_encoder, reranking
from rag_agent.retrieval.evidence import Passage


class FakeTokenizer:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def encode(self, query: str, text: str) -> SimpleNamespace:
        self.pairs.append((query, text))
        return SimpleNamespace(ids=[0, len(text), 2], attention_mask=[1, 1, 1])


class FakeSession:
    def __init__(self) -> None:
        self.batches: list[int] = []

    def run(self, _names: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.batches.append(len(inputs["input_ids"]))
        # The logit is the text length minus 5, so longer texts score higher.
        return [np.array([[float(inputs["input_ids"][0][1]) - 5.0]], dtype=np.float32)]


class ScoreTests(unittest.TestCase):
    def test_scores_are_sigmoid_relevance_one_pair_at_a_time(self) -> None:
        tokenizer, session = FakeTokenizer(), FakeSession()
        with mock.patch.object(cross_encoder, "_load", return_value=(tokenizer, session)):
            scores = cross_encoder.score("q", ["abcde", "abcdefghij", ""])
        np.testing.assert_allclose(scores, 1 / (1 + np.exp(-np.array([0.0, 5.0, -5.0]))), rtol=1e-6)
        self.assertEqual(scores.shape, (3,))
        self.assertEqual(session.batches, [1, 1, 1])  # batch-independent scores
        self.assertEqual(tokenizer.pairs[0], ("q", "abcde"))

    def test_threshold_reads_calibration_and_falls_back(self) -> None:
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            with mock.patch.object(cross_encoder, "RERANKER_DIR", directory):
                cross_encoder.reset()
                self.assertEqual(cross_encoder.threshold(), cross_encoder.DEFAULT_THRESHOLD)
                (directory / cross_encoder.THRESHOLD_FILE).write_text(json.dumps({"threshold": 0.42}))
                cross_encoder.reset()
                self.assertEqual(cross_encoder.threshold(), 0.42)
                (directory / cross_encoder.THRESHOLD_FILE).write_text(json.dumps({"threshold": 7}))
                cross_encoder.reset()
                self.assertEqual(cross_encoder.threshold(), cross_encoder.DEFAULT_THRESHOLD)
        cross_encoder.reset()

    def test_environment_switch_turns_it_off(self) -> None:
        with mock.patch.object(cross_encoder, "reranker_ready", return_value=True):
            with mock.patch.dict("os.environ", {"ATLAS_CROSS_ENCODER": "false"}):
                self.assertFalse(cross_encoder.enabled())
            with mock.patch.dict("os.environ", {"ATLAS_CROSS_ENCODER": "true"}):
                self.assertTrue(cross_encoder.enabled())
        with mock.patch.object(cross_encoder, "reranker_ready", return_value=False), \
                mock.patch.dict("os.environ", {"ATLAS_CROSS_ENCODER": "true"}):
            self.assertFalse(cross_encoder.enabled())

    def test_invalid_boolean_threshold_does_not_disable_abstention(self) -> None:
        self.addCleanup(cross_encoder.reset)
        cross_encoder.reset()
        with mock.patch.object(Path, "read_bytes", return_value=b'{"threshold": false}'):
            self.assertEqual(cross_encoder.threshold(), cross_encoder.DEFAULT_THRESHOLD)


DOCS = [Document(page_content=f"Passage {name} about the archive opening hours.", metadata={"source": f"{name}.md"})
        for name in ("a", "b", "c")]


class RerankTests(unittest.TestCase):
    def test_cross_encoder_rejects_missing_sources_and_skips_unused_lexical_work(self) -> None:
        pool = [Document(page_content="Unattributed answer."), *DOCS]
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "score", side_effect=lambda q, texts: np.arange(len(texts))), \
                mock.patch.object(reranking, "_support", side_effect=AssertionError("Redundant lexical pass")):
            self.assertEqual(reranking.rerank("Archive?", pool, 4), DOCS[::-1])

    def test_invalid_pool_setting_uses_the_default_instead_of_disabling_the_model(self) -> None:
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "score", return_value=np.array([0.0, 0.1, 0.8])), \
                mock.patch.dict("os.environ", {"ATLAS_CROSS_CANDIDATES": "garbled"}):
            self.assertEqual(reranking.rerank("Archive?", DOCS, 1), [DOCS[2]])

    def test_passages_follow_cross_encoder_scores_and_ties_keep_order(self) -> None:
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "score", return_value=np.array([0.2, 0.9, 0.2])):
            ranked = reranking.rerank("When is the archive open?", DOCS, 3)
        self.assertEqual([d.metadata["source"] for d in ranked], ["b.md", "a.md", "c.md"])

    def test_only_the_first_retrieved_passages_are_rescored(self) -> None:
        docs = [Document(page_content=f"Passage {i} about the archive opening hours.", metadata={"source": f"{i}.md"})
                for i in range(8)]
        seen: list[int] = []

        def score(_query: str, texts: list[str]) -> np.ndarray:
            seen.append(len(texts))
            return np.linspace(0.1, 0.9, len(texts))

        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "score", side_effect=score), \
                mock.patch.dict("os.environ", {"ATLAS_CROSS_CANDIDATES": "3"}):
            ranked = reranking.rerank("When is the archive open?", docs, 2)
        self.assertEqual(seen, [3])  # never fewer than k, never more than the pool
        self.assertEqual([d.metadata["source"] for d in ranked], ["2.md", "1.md"])

    def test_pool_size_follows_the_search_method(self) -> None:
        with mock.patch.dict("os.environ", {"ATLAS_CROSS_CANDIDATES": "", "EMBEDDING_MODEL": "bge-m3"}):
            self.assertEqual(reranking.cross_candidates(4), reranking.DENSE_CROSS_CANDIDATES)
            self.assertEqual(reranking.cross_candidates(6), 6)
        with mock.patch.dict("os.environ", {"ATLAS_CROSS_CANDIDATES": "", "EMBEDDING_MODEL": "local-tfidf"}):
            self.assertEqual(reranking.cross_candidates(4), reranking.CROSS_CANDIDATES)
        with mock.patch.dict("os.environ", {"ATLAS_CROSS_CANDIDATES": "abc", "EMBEDDING_MODEL": "local-tfidf"}):
            self.assertEqual(reranking.cross_candidates(4), reranking.CROSS_CANDIDATES)
        # The store that retrieved the passages decides, not the default in .env.
        with mock.patch.dict("os.environ", {"ATLAS_CROSS_CANDIDATES": "", "EMBEDDING_MODEL": "bge-m3"}):
            self.assertEqual(reranking.cross_candidates(4, "local-tfidf"), reranking.CROSS_CANDIDATES)

    def test_broken_model_falls_back_to_lexical_reranking(self) -> None:
        expected = reranking.rerank("When is the archive open?", DOCS, 2)
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "score", side_effect=ValueError("damaged")):
            self.assertEqual(reranking.rerank("When is the archive open?", DOCS, 2), expected)


FAQ = Passage("faq.json", "## How do I start the server?\n\nRun serve.py from the project folder. "
                          "The server listens on localhost.")


def by_text(scores: dict[str, float]):
    return lambda _query, texts: np.array([next(v for k, v in scores.items() if k in t) for t in texts])


class SentenceTests(unittest.TestCase):
    def part(self) -> coordinator.Part:
        return coordinator.Part(1, "How do I start the server?", "How do I start the server?", candidates=[FAQ])

    def test_best_sentence_is_scored_with_its_heading(self) -> None:
        seen: list[str] = []

        def score(_query: str, texts: list[str]) -> np.ndarray:
            seen.extend(texts)
            return by_text({"Run serve.py": 0.9, "listens": 0.3})(_query, texts)

        part = self.part()
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "threshold", return_value=0.5), \
                mock.patch.object(cross_encoder, "score", side_effect=score):
            quotes = coordinator.local_quotes(part)
        self.assertEqual([q.text for q in quotes], ["Run serve.py from the project folder."])
        self.assertIn("How do I start the server?\nRun serve.py from the project folder.", seen)
        self.assertTrue(part.cross_checked)
        # Lexical review must not swap the chosen sentence for a word-overlap match.
        part.quotes = quotes
        coordinator.review_quotes(part)
        self.assertEqual(part.quotes, quotes)

    def test_declines_when_the_best_sentence_is_below_the_threshold(self) -> None:
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "threshold", return_value=0.95), \
                mock.patch.object(cross_encoder, "score", side_effect=by_text({"Run": 0.9, "listens": 0.3})):
            self.assertEqual(coordinator.local_quotes(self.part()), [])

    def test_uncalibrated_trial_does_not_guess_an_answer(self) -> None:
        part = self.part()
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "threshold", side_effect=ValueError("unmatched")), \
                mock.patch.object(cross_encoder, "score") as score:
            self.assertEqual(coordinator.local_quotes(part), [])
        score.assert_not_called()
        self.assertTrue(part.cross_checked)

    def test_disabled_or_broken_cross_encoder_keeps_the_lexical_choice(self) -> None:
        expected = coordinator.local_quotes(self.part())
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "score", side_effect=ValueError("damaged")):
            part = self.part()
            self.assertEqual(coordinator.local_quotes(part), expected)
            self.assertFalse(part.cross_checked)

    def test_native_model_errors_fall_back_to_literal_evidence(self) -> None:
        for fault in ("load", "tokenizer", "inference"):
            with self.subTest(fault=fault), mock.patch.object(cross_encoder, "enabled", return_value=True), \
                    mock.patch.object(cross_encoder, "_load") as load:
                tokenizer, session = FakeTokenizer(), FakeSession()
                load.return_value = (tokenizer, session)
                if fault == "load":
                    load.side_effect = RuntimeError("Could not open the model")
                elif fault == "tokenizer":
                    tokenizer.encode = mock.Mock(side_effect=Exception("Truncation error"))
                else:
                    session.run = mock.Mock(side_effect=RuntimeError("Native session failed"))
                question = "Which port does the server use?"
                sentence = Passage("setup.md", "The server uses port 8080.")
                part = coordinator.Part(1, question, question, candidates=[sentence])
                self.assertEqual(coordinator.local_quotes(part), [sentence])
                self.assertFalse(part.cross_checked)

    def test_corroboration_needs_a_near_best_score_from_another_source(self) -> None:
        other = Passage("help.md", "## Starting\n\nStart Atlas by running serve.py.")
        part = coordinator.Part(1, "How do I start the server?", "How do I start the server?", candidates=[FAQ, other])
        scores = by_text({"Run serve.py": 0.9, "listens": 0.2, "Start Atlas": 0.8})
        with mock.patch.object(cross_encoder, "enabled", return_value=True), \
                mock.patch.object(cross_encoder, "threshold", return_value=0.5), \
                mock.patch.object(cross_encoder, "score", side_effect=scores):
            quotes = coordinator.local_quotes(part)
        self.assertEqual([q.source for q in quotes], ["faq.json", "help.md"])


GLOSSARY = Passage("terms.json", "## Chunk\n\nChunk: a short section of a document that is indexed on its own.\n"
                                  "Chunk is also called passage.\n\n## Embedding\n\nEmbedding is also called vector.")


class AliasTests(unittest.TestCase):
    def test_alias_line_is_context_for_the_definition_not_a_quote(self) -> None:
        seen: list[str] = []

        def score(_query: str, texts: list[str]) -> np.ndarray:
            seen.extend(texts)
            return np.full(len(texts), 0.9)

        with mock.patch.object(cross_encoder, "score", side_effect=score):
            ranked = coordinator.sentence_scores("What is a passage?", [GLOSSARY])
        quoted = [s.text for s, _ in ranked]
        self.assertIn("Chunk: a short section of a document that is indexed on its own.", quoted)
        self.assertNotIn("Chunk is also called passage.", quoted)
        self.assertIn("Chunk\nChunk: a short section of a document that is indexed on its own.\n"
                      "Chunk is also called passage.", seen)
        # Without its definition in the passage, an alias line is still quotable.
        self.assertIn("Embedding is also called vector.", quoted)


class FieldRuleTests(unittest.TestCase):
    def test_requested_time_distinguishes_opening_from_closing(self) -> None:
        from rag_agent.retrieval.evidence import answers_field, applicable
        opening = ("When does the room open?", "What is the opening time?", "Phòng mở cửa lúc mấy giờ?")
        closing = ("When does the room close?", "What is the closing time?", "Mấy giờ phòng đóng cửa?")
        starts = ("The room opens at ten.", "Phòng mở cửa lúc mười giờ.")
        ends = ("The room closes at six.", "Phòng đóng cửa lúc 18:00.")
        for questions, yes, no in [(opening, starts, ends), (closing, ends, starts)]:
            for question in questions:
                for evidence in (*yes, "Open from 10:00 to 18:00.", "Giờ hoạt động từ 10:00 đến 18:00."):
                    with self.subTest(question=question, evidence=evidence):
                        self.assertTrue(applicable(question, evidence))
                        self.assertTrue(answers_field(question, evidence))
                for evidence in no:
                    with self.subTest(question=question, evidence=evidence):
                        self.assertFalse(answers_field(question, evidence))
        self.assertTrue(answers_field("Is the archive open today?", "The archive is closed today."))

    def test_weekday_evidence_covers_the_requested_day_across_languages(self) -> None:
        from rag_agent.retrieval.evidence import answers_field
        for question, hours, supported in [
            ("Is the studio open on Sunday?", "Phòng thu đóng cửa vào Chủ nhật.", True),
            ("Is the studio open on Sunday?", "Phòng thu đóng cửa vào thứ bảy.", False),
            ("Phòng thu mở cửa chủ nhật không?", "The studio closes on Sundays.", True),
            ("Phòng thu mở cửa chủ nhật không?", "The studio hosts meetings on Sundays.", False),
            ("Is the studio open on Wednesday?", "Phòng thu mở cửa thứ tư lúc 09:00.", True),
            ("Is the studio open on Sunday?", "The studio is open on weekends.", True),
            ("Is the studio open on Wednesday?", "The studio is open on weekends.", False),
            ("Is the studio open on Wednesday?", "Open Monday–Friday, 10:00 to 17:00.", True),
            ("Phòng thu mở cửa thứ năm không?", "Open Friday through Tuesday, 10:00–17:00.", False),
            ("Phòng thu mở cửa cuối tuần không?", "Open Monday to Friday, 10:00–17:00.", False),
            ("Phòng thu mở cửa chủ nhật không?", "Open daily from 10:00.", True),
            ("Is the studio open on weekdays?", "Open Saturday and Sunday, 10:00–17:00.", False),
        ]:
            with self.subTest(question=question, hours=hours):
                self.assertEqual(answers_field(question, hours), supported)

    def test_length_questions_accept_length_units(self) -> None:
        from rag_agent.retrieval.evidence import answers_field
        self.assertTrue(answers_field("How long can a question be?", "The box accepts up to 2,000 characters."))
        self.assertTrue(answers_field("How long is the timeout?", "The timeout is 12 seconds."))
        self.assertFalse(answers_field("How long is the timeout?", "The timeout is configurable."))

    def test_open_as_a_verb_is_not_an_opening_hours_question(self) -> None:
        from rag_agent.retrieval.evidence import answers_field
        self.assertTrue(answers_field("Can Atlas open a website I paste?", "Atlas never fetches a web address."))
        self.assertTrue(answers_field("Which passages land close together?", "Similar texts get similar vectors."))
        self.assertFalse(answers_field("When is the archive open?", "The archive stores old records."))
        self.assertFalse(answers_field("Is the studio open on Saturday?", "The studio has two rooms."))

    def test_how_much_needs_price_evidence_only_for_price_questions(self) -> None:
        from rag_agent.retrieval.evidence import answers_field
        self.assertTrue(answers_field("How much shared content do chunks keep?", "Chunks overlap by 200 characters."))
        self.assertFalse(answers_field("How much does parking cost?", "Parking is behind the building."))
        self.assertFalse(answers_field("How much is a ticket?", "Tickets are sold at the door."))


class CalibrationTests(unittest.TestCase):
    def test_calibration_of_an_uninstalled_adapter_stays_in_the_trial_folder(self) -> None:
        import os
        from rag_agent.retrieval import custom

        trial = Path("test-trial")
        with mock.patch.object(calibrate_cross_encoder, "reranker_ready", return_value=True), \
                mock.patch.dict(os.environ, {"ATLAS_CROSS_ENCODER": "false", "EMBEDDING_MODEL": "local-tfidf"}), \
                mock.patch.object(calibrate_cross_encoder, "calibrate") as calibrate:
            def run(method: str, report: Path) -> int:
                self.assertEqual(custom.MY_MODEL_DIR, trial)
                self.assertEqual(os.environ["EMBEDDING_MODEL"], "my-model")
                self.assertEqual(os.environ["ATLAS_CROSS_ENCODER"], "true")
                self.assertEqual((method, report), ("my-model", trial / "calibration.json"))
                return 0

            calibrate.side_effect = run
            self.assertEqual(calibrate_cross_encoder.main(["--candidate-dir", str(trial)]), 0)
            calibrate.assert_called_once()
            self.assertEqual(os.environ["EMBEDDING_MODEL"], "local-tfidf")
            self.assertEqual(os.environ["ATLAS_CROSS_ENCODER"], "false")

    def test_threshold_keeps_small_but_distinct_scores_separate(self) -> None:
        threshold, accuracy = calibrate_cross_encoder.choose([0.000041], [0.000039])
        self.assertTrue(0.000039 < threshold <= 0.000041)
        self.assertEqual(accuracy, 1.0)
        with self.assertRaises(ValueError):
            calibrate_cross_encoder.choose([0.4], [float("nan")])

    def test_calibration_rejects_empty_and_wrong_source_predictions(self) -> None:
        from rag_agent.ranking.finetuning import Pair
        positive = Pair("What?", "Entry\nThe library is open today.", "The library is open today.", "a.md#Entry")
        source = Passage("a.md", positive.answer)
        wrong = Passage("b.md", positive.answer)
        for prediction in (None, wrong, Passage("a.md", "")):
            self.assertFalse(calibrate_cross_encoder.correct_sentence(positive, prediction))
        self.assertTrue(calibrate_cross_encoder.correct_sentence(positive, source))

    def test_negative_questions_are_unique_and_exclude_evaluation_and_tuning_sets(self) -> None:
        from evaluate import UNANSWERABLE as evaluation
        from rag_agent.ranking.gemini_tuning import NEGATIVES
        calibration = [q.strip().casefold() for q in calibrate_cross_encoder.UNANSWERABLE]
        self.assertEqual(len(set(calibration)), len(calibration))
        self.assertTrue(set(calibration).isdisjoint(q.strip().casefold() for q in evaluation + NEGATIVES))

    def test_threshold_balances_the_weaker_rate_not_the_average(self) -> None:
        # A cut at 0.35 keeps every answerable question but declines only half the others
        # (mean 0.75, weaker 0.5); a cut at 0.8 keeps and declines 70% each (weaker 0.7).
        positives = [0.9] * 7 + [0.6] * 3
        negatives = [0.1] * 5 + [0.7] * 2 + [0.95] * 3
        threshold, accuracy = calibrate_cross_encoder.choose(positives, negatives)
        self.assertTrue(0.7 < threshold <= 0.9)
        self.assertAlmostEqual(accuracy, 0.7)

    def test_threshold_separates_answerable_from_unanswerable(self) -> None:
        threshold, accuracy = calibrate_cross_encoder.choose([0.8, 0.9, 0.7], [0.1, 0.2, 0.3])
        self.assertTrue(0.3 < threshold <= 0.7)
        self.assertEqual(accuracy, 1.0)
        with self.assertRaises(ValueError):
            calibrate_cross_encoder.choose([], [0.1])


if __name__ == "__main__":
    unittest.main()
