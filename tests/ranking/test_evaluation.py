import hashlib
import json
import os
import unittest
from pathlib import Path
from unittest import mock

import requests
from langchain_core.documents import Document

import evaluate
from rag_agent.ranking.finetuning import Pair, split_fingerprint, split_pairs
from rag_agent.ranking.evaluation import (
    abstained, contains_expected, faithful, latency, mean, quotes, retrieval_scores,
)

TEXTS = {"a.md": "Parking costs $5 per day.\n\nThe lobby opens at 8:00.", "b.md": "The lobby opens at 8:00."}


class AnswerCheckTests(unittest.TestCase):
    def test_initial_numbers_and_inline_arrows_are_part_of_the_quote(self) -> None:
        for text in ("1.25 seconds per request.", "2026.12 is the current release.", "A (input) → B (output)."):
            with self.subTest(text=text):
                self.assertEqual(quotes(text + " (a.md)", ["a.md"]), [(text, ["a.md"])])
                self.assertTrue(faithful(text + " (a.md)", ["a.md"], {"a.md": text}))
        self.assertFalse(faithful("1.25 seconds per request. (a.md)", ["a.md"], {"a.md": "25 seconds per request."}))

    def test_word_overlap_cannot_cancel_a_sign_or_percent_unit(self) -> None:
        self.assertFalse(contains_expected("The change was -10 points.", "The change was 10 points."))
        self.assertFalse(contains_expected("The probability was 1%.", "The probability was 1."))
        self.assertTrue(contains_expected("The change was -1.5%.", "The change was -1.5%."))

    def test_quotes_are_split_from_the_cited_answer_format(self) -> None:
        answer = "The lobby opens at 8:00. (a.md, b.md)\n\nParking costs $5 per day. (a.md) → 5 dollars"
        self.assertEqual(quotes(answer, ["a.md", "b.md"]),
                         [("The lobby opens at 8:00.", ["a.md", "b.md"]), ("Parking costs $5 per day.", ["a.md"])])
        self.assertEqual(quotes("1. Parking (fees) cost $5. (a.md)", ["a.md"]), [("Parking (fees) cost $5.", ["a.md"])])

    def test_a_declined_part_does_not_hide_the_cited_parts(self) -> None:
        from rag_agent.assistant import NO_EVIDENCE_EN
        answer = f"1. The download is 586 MB. (a.md)\n\n2. {NO_EVIDENCE_EN}"
        self.assertEqual(quotes(answer, ["a.md"]), [("The download is 586 MB.", ["a.md"])])
        self.assertIsNone(quotes(NO_EVIDENCE_EN, ["a.md"]))  # nothing cited at all

    def test_unreadable_or_uncited_blocks_are_not_guessed(self) -> None:
        self.assertIsNone(quotes("No citation here.", ["a.md"]))
        self.assertIsNone(quotes("The lobby opens at 8:00. (c.md)", ["a.md"]))  # c.md is not a returned source
        self.assertIsNone(faithful("No citation here.", ["a.md"], TEXTS))

    def test_faithful_needs_every_quote_verbatim_in_every_cited_file(self) -> None:
        self.assertTrue(faithful("The lobby opens at 8:00. (a.md, b.md)", ["a.md", "b.md"], TEXTS))
        self.assertTrue(faithful("Parking costs $5\nper day. (a.md)", ["a.md"], TEXTS))  # whitespace differs only
        self.assertFalse(faithful("Parking costs $6 per day. (a.md)", ["a.md"], TEXTS))
        self.assertFalse(faithful("Parking costs $5 per day. (a.md, b.md)", ["a.md", "b.md"], TEXTS))

    def test_abstention_is_detected(self) -> None:
        self.assertTrue(abstained({"answer": "I couldn't verify this from the selected documents.", "sources": []}))
        self.assertTrue(abstained({"answer": "Tài liệu hiện có không đủ thông tin để trả lời.", "sources": ["a.md"]}))
        self.assertTrue(abstained({"answer": "Some text", "sources": []}))
        self.assertFalse(abstained({"answer": "The lobby opens at 8:00. (a.md)", "sources": ["a.md"]}))

    def test_expected_answer_by_substring_or_overlap(self) -> None:
        self.assertTrue(contains_expected("The lobby opens at 8:00.", "The lobby opens at 8:00. (a.md)"))
        self.assertTrue(contains_expected("The lobby opens at 8:00 daily.", "the LOBBY opens at 8:00 (a.md)"))
        self.assertFalse(contains_expected("Parking costs $5 per day.", "The lobby opens at 8:00. (a.md)"))

    def test_conflicting_numbers_and_negations_are_not_correct_by_word_overlap(self) -> None:
        self.assertFalse(contains_expected("Parking costs $5 per day.", "Parking costs $50 per day. (a.md)"))
        self.assertFalse(contains_expected("Access is allowed in the lounge.", "Access is not allowed in the lounge."))
        self.assertFalse(contains_expected("Được phép vào thư viện.", "Không được phép vào thư viện."))
        self.assertFalse(contains_expected("", "An empty target is invalid."))

    def test_faithfulness_handles_filenames_with_parentheses_and_commas(self) -> None:
        name = "Guides (2026)/Opening, times.md"
        self.assertTrue(faithful(f"Open at ten. ({name}, b.md)", [name, "b.md"],
                                 {name: "Open at ten.", "b.md": "Open at ten."}))


class MetricTests(unittest.TestCase):
    def test_a_trial_model_directory_is_scoped_to_one_evaluation_even_on_error(self) -> None:
        from rag_agent import config
        from rag_agent.ranking.evaluation import candidate_model
        from rag_agent.retrieval import custom
        live = config.MY_MODEL_DIR
        path = Path("trial")
        with mock.patch.object(custom, "reset") as reset:
            with self.assertRaises(RuntimeError), candidate_model(path):
                self.assertEqual((custom.MY_MODEL_DIR, config.MY_MODEL_DIR), (path, path))
                raise RuntimeError("interrupt")
        self.assertEqual((custom.MY_MODEL_DIR, config.MY_MODEL_DIR), (live, live))
        self.assertEqual(reset.call_count, 2)

    def test_calibration_must_use_the_same_labels_and_trial_adapter(self) -> None:
        import json
        from rag_agent.config import RERANKER_REVISION
        from rag_agent.retrieval.reranking import cross_candidates
        path = Path("threshold.json")
        settings = {"embedding": "my-model", "threshold": 0.25, "model_revision": RERANKER_REVISION,
                    "cross_candidates": cross_candidates(4, "my-model"),
                    "split_fingerprint": "held", "adapter_version": "v1"}
        with mock.patch.object(Path, "read_bytes", return_value=json.dumps(settings).encode()), \
                mock.patch("rag_agent.retrieval.custom.info", return_value={"version": "v1"}):
            self.assertEqual(evaluate.calibrated_threshold(path, "my-model", "held"), 0.25)
            with mock.patch("rag_agent.retrieval.custom.info", return_value={"version": "v1", "min_similarity": 0.6}), \
                    self.assertRaisesRegex(ValueError, "adapter"):
                evaluate.calibrated_threshold(path, "my-model", "held")
            with self.assertRaisesRegex(ValueError, "split"):
                evaluate.calibrated_threshold(path, "my-model", "different")
            with mock.patch("rag_agent.retrieval.custom.info", return_value={"version": "v2"}), \
                    self.assertRaisesRegex(ValueError, "adapter"):
                evaluate.calibrated_threshold(path, "my-model", "held")

    def test_a_broken_optional_adapter_does_not_block_the_bge_benchmark(self) -> None:
        with mock.patch.object(evaluate, "my_model_ready", return_value=True), \
                mock.patch.object(evaluate, "bge_ready", return_value=True), \
                mock.patch("rag_agent.retrieval.custom.info", side_effect=ValueError("damaged metadata")), \
                mock.patch("builtins.print"):
            methods, answer = evaluate.methods_for("bge-m3", "verified")
            self.assertNotIn("my-model", methods)
            self.assertEqual(answer, "bge-m3")
            with self.assertRaisesRegex(ValueError, "damaged metadata"):
                evaluate.methods_for("my-model", "verified")

    def test_only_an_adapter_with_a_matching_holdout_is_scored(self) -> None:
        pairs = [Pair(f"Q{i}", f"H{i}\nA{i}", f"A{i}", f"t.json#H{i}") for i in range(12)]
        train, test = split_pairs(pairs, seed=5)
        fingerprint = split_fingerprint(train, test)
        with mock.patch.object(evaluate, "my_model_ready", return_value=True), \
                mock.patch.object(evaluate, "bge_ready", return_value=True), \
                mock.patch("rag_agent.retrieval.custom.info", return_value={"split_fingerprint": fingerprint}), \
                mock.patch.dict("os.environ", {"EMBEDDING_MODEL": "my-model"}):
            methods, answer = evaluate.methods_for(None, fingerprint)
            self.assertIn("my-model", methods)
            self.assertEqual(answer, "my-model")
            for unverified in (None, split_fingerprint(*split_pairs(pairs, seed=2))):
                methods, answer = evaluate.methods_for(None, unverified)
                self.assertNotIn("my-model", methods)
                self.assertEqual(answer, "bge-m3")
                with self.assertRaisesRegex(ValueError, "split"):
                    evaluate.methods_for("my-model", unverified)

    def test_calibration_file_must_match_the_reranker_and_search_model(self) -> None:
        import json
        from rag_agent.config import RERANKER_REVISION
        from rag_agent.retrieval.reranking import cross_candidates
        settings = {"embedding": "bge-m3", "threshold": 0.25, "model_revision": RERANKER_REVISION,
                    "cross_candidates": cross_candidates(4, "bge-m3")}
        with mock.patch.object(Path, "read_bytes", return_value=json.dumps(settings).encode()):
            self.assertEqual(evaluate.calibrated_threshold(Path("candidate.json"), "bge-m3"), 0.25)
        for change in ({"embedding": "my-model"}, {"threshold": True}, {"threshold": -1},
                       {"model_revision": "old"}, {"cross_candidates": 0}):
            with self.subTest(change=change), \
                    mock.patch.object(Path, "read_bytes", return_value=json.dumps({**settings, **change}).encode()), \
                    self.assertRaises(ValueError):
                evaluate.calibrated_threshold(Path("candidate.json"), "bge-m3")

    def test_retrieval_scores_and_means(self) -> None:
        first = retrieval_scores([3, 1, 2, 0], {1, 7}, k=4)
        self.assertEqual(first, {"hit_at_1": 0.0, "hit_at_k": 1.0, "recall_at_k": 0.5,
                                 "precision_at_k": 0.25, "reciprocal_rank": 0.5})
        missing = retrieval_scores([3, 2], {1}, k=4)
        self.assertEqual(missing["reciprocal_rank"], 0.0)
        self.assertEqual(mean([first, missing])["hit_at_k"], 0.5)
        self.assertEqual(mean([]), {})

    def test_latency_percentiles(self) -> None:
        self.assertEqual(latency([10.0, 20.0, 30.0]), {"p50_ms": 20.0, "p95_ms": 29.0})
        self.assertEqual(latency([]), {"p50_ms": 0.0, "p95_ms": 0.0})


class OfflineTests(unittest.TestCase):
    def test_local_selector_cannot_claim_held_out_scores_after_seeing_a_test_passage(self) -> None:
        from rag_agent.llm.local import Example
        test = Pair("What is the code?", "Workshop\nThe code is violet.", "The code is violet.", "a.md#Workshop")
        example = Example("Select", json.dumps([{"question": "Is there a meeting?", "part": 1,
                                                 "passages": ["## Workshop\n\nThe code  is violet."]}]), "[]")
        digest = hashlib.sha256(b"trainingvalidation").hexdigest()
        details = json.dumps({"data_sha256": digest}).encode()
        for examples in (([example], []), ([], [example])):
            with mock.patch("rag_agent.llm.local.read_splits", return_value=examples), \
                    mock.patch.object(Path, "read_bytes", side_effect=[details, b"training", b"validation"]), \
                    self.assertRaisesRegex(ValueError, "passage"):
                evaluate.local_run_info([test])

    def test_local_selector_checks_data_digest_and_held_out_questions(self) -> None:
        from rag_agent.llm.local import Example
        train = Example("Select", '[{"question":"Additional sample?"}]', "[]")
        test = Pair("New question?", "Entry", "Answer", "a.md#Entry")
        digest = hashlib.sha256(b"trainingvalidation").hexdigest()
        details = json.dumps({"data_sha256": digest, "best_epoch": 2}).encode()
        with mock.patch("rag_agent.llm.local.read_splits", return_value=([train], [])), \
                mock.patch.object(Path, "read_bytes", side_effect=[details, b"training", b"validation"]):
            self.assertEqual(evaluate.local_run_info([test])["best_epoch"], 2)
        with mock.patch.object(Path, "read_bytes", side_effect=[details, b"changed", b"validation"]), \
                self.assertRaisesRegex(ValueError, "training files"):
            evaluate.local_run_info([test])
        overlap = Example("Select", '[{"question":"NEW   question！"}]', "[]")
        with mock.patch("rag_agent.llm.local.read_splits", return_value=([train], [overlap])), \
                mock.patch.object(Path, "read_bytes", side_effect=[details, b"training", b"validation"]), \
                self.assertRaisesRegex(ValueError, "overlap"):
            evaluate.local_run_info([test])
        with mock.patch("rag_agent.llm.local.read_splits", return_value=([train], [])), \
                mock.patch.object(Path, "read_bytes", side_effect=[details, b"training", b"validation"]), \
                self.assertRaisesRegex(ValueError, "overlap"):
            evaluate.local_run_info([test], extra_questions=("Additional sample?",))

    def test_local_model_evaluation_never_calls_remote_providers_or_changes_the_environment(self) -> None:
        doc = Document(page_content="## When does the lobby open?\n\nThe lobby opens at 8:00.",
                       metadata={"source": "hours.json", "kind": "FAQ"})
        pair = Pair("When does the lobby open?", "When does the lobby open?", "The lobby opens at 8:00.",
                    "hours.json#When does the lobby open?")
        raw = '[{"part": 1, "passage": 0, "quote": "The lobby opens at 8:00."}]'
        with (mock.patch("rag_agent.retrieval.library.Library") as library,
              mock.patch.dict(os.environ, {"ANSWER_LLM": "gemini", "GEMINI_API_KEY": "unused"}),
              mock.patch("rag_agent.llm.local.ready", return_value=True),
              mock.patch("rag_agent.llm.local.generate", return_value=raw) as call,
              mock.patch.object(evaluate, "local_run_info", return_value={"best_epoch": 1}),
              mock.patch.object(evaluate, "split_pairs", return_value=([], [pair])),
              mock.patch.object(evaluate, "methods_for", return_value=(["local-tfidf"], "local-tfidf")),
              mock.patch.object(evaluate, "UNANSWERABLE", []),
              mock.patch.object(evaluate, "save_json") as save, mock.patch("builtins.print")):
            library.return_value.documents.return_value = [doc]
            self.assertEqual(evaluate.main(["--local-llm", "--no-cross-encoder"]), 0)
            self.assertEqual(os.environ["ANSWER_LLM"], "gemini")
        call.assert_called_once()
        report = save.call_args.args[1]
        self.assertEqual(report["selector"], "local-llm")
        self.assertEqual(report["answers"]["exact_answer"], 1.0)
        self.assertEqual(report["answers"]["fallbacks"], 0)
        self.assertFalse(report["gemini"])

    def test_retrieval_and_answers_share_one_in_memory_index(self) -> None:
        from rag_agent.retrieval.search import LocalIndex

        doc = Document(page_content="## When does the lobby open?\n\nThe lobby opens at 8:00.",
                       metadata={"source": "hours.json", "kind": "FAQ"})
        with mock.patch("rag_agent.retrieval.library.Library.documents", return_value=[doc]), \
                mock.patch("rag_agent.retrieval.search.LocalIndex.__init__", autospec=True,
                           side_effect=LocalIndex.__init__) as init, \
                mock.patch.object(evaluate, "methods_for", return_value=(["local-tfidf"], "local-tfidf")), \
                mock.patch.object(evaluate, "UNANSWERABLE", []), mock.patch.object(evaluate, "save_json") as save, \
                mock.patch("builtins.print"):
            self.assertEqual(evaluate.main(["--all", "--no-cross-encoder"]), 0)
        self.assertEqual(init.call_count, 1)
        report = save.call_args.args[1]
        self.assertEqual(report["answers"]["faithful"], 1.0)
        self.assertEqual(report["retrieval"]["local-tfidf"]["hit_at_1"], 1.0)

    def test_negative_errors_and_uncited_inventions_are_not_refusals(self) -> None:
        docs = [Document(page_content="The cafe opens at ten.", metadata={"source": "a.md"})]
        positives = [Pair("When?", "When?\nThe cafe opens at ten.", "The cafe opens at ten.", "a.md#When?")]
        refusal = "I couldn't verify this from the selected documents."
        with mock.patch.object(evaluate, "UNANSWERABLE", ["?", "How?", "What?"]), \
                mock.patch("rag_agent.assistant.coordinator.respond", side_effect=[
                    {"answer": "The cafe opens at ten. (a.md)", "sources": ["a.md"]},
                    ValueError("Invalid input"), {"answer": "Invented.", "sources": []},
                    {"answer": refusal, "sources": []},
                ]):
            result = evaluate.score_answers("local-tfidf", docs, docs, positives, online=False)
        self.assertEqual(result["abstained"], 0.3333)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(len(result["answered_unanswerable"]), 1)
        self.assertEqual(result["exact_answer"], 1.0)

    def test_only_credit_a_matching_quote_at_the_expected_source(self) -> None:
        source = "info#2.json"
        docs = [Document(page_content="The lobby is closed.", metadata={"source": source}),
                Document(page_content="The cafe is open.", metadata={"source": "cafe.md"})]
        pair = Pair("Is the cafe open?", "Event #3\nThe cafe is open.", "The cafe is open.", source + "#Event #3")
        with mock.patch.object(evaluate, "UNANSWERABLE", ["Unknown?"]), \
                mock.patch("rag_agent.assistant.coordinator.respond", side_effect=[
                    {"answer": "The lobby is closed. (info#2.json)\n\nThe cafe is open. (cafe.md)",
                     "sources": [source, "cafe.md"]},
                    {"answer": "Tài liệu hiện có không đủ thông tin để trả lời.", "sources": []},
                ]):
            result = evaluate.score_answers("local-tfidf", docs, docs, [pair], online=False)
        self.assertEqual(result["right_source"], 1.0)
        self.assertEqual(result["faithful"], 1.0)
        self.assertEqual(result["expected_answer"], 0.0)
        self.assertEqual(result["exact_answer"], 0.0)
        self.assertEqual(result["abstained"], 1.0)

    def test_missing_labels_are_not_silently_removed_from_the_denominator(self) -> None:
        docs = [Document(page_content="A new fact.", metadata={"source": "a.md"})]
        pair = Pair("When?", "Entry\nGone.", "Gone.", "a.md#Entry")
        with self.assertRaisesRegex(ValueError, "label"):
            evaluate.score_retrieval("local-tfidf", docs, [pair])

    def test_offline_guard_blocks_gemini_and_network(self) -> None:
        from rag_agent.assistant import gemini
        guards = evaluate.offline_guard()
        for guard in guards:
            guard.start()
        try:
            with self.assertRaises(AssertionError):
                gemini.generate("hello")
            with self.assertRaises(AssertionError):
                requests.get("https://example.com", timeout=1)
        finally:
            for guard in guards:
                guard.stop()

    def test_offline_answers_never_call_gemini(self) -> None:
        docs = [Document(page_content="## When does the lobby open?\n\nThe lobby opens at 8:00.",
                         metadata={"source": "a.md"})]
        pair = Pair("When does the lobby open?", "x", "The lobby opens at 8:00.", "a.md#When does the lobby open?")
        with mock.patch("rag_agent.assistant.gemini.generate", side_effect=AssertionError("Gemini called")) as call, \
                mock.patch.object(evaluate, "UNANSWERABLE", ["What is the Wi-Fi password?"]):
            result = evaluate.score_answers("local-tfidf", docs, docs, [pair], online=False)
        call.assert_not_called()
        self.assertEqual(result["questions"], 1)
        self.assertEqual(result["right_source"], 1.0)
        self.assertEqual(result["faithful"], 1.0)
        self.assertEqual(result["abstained"], 1.0)



class IntervalReportingTests(unittest.TestCase):
    def test_answer_intervals_respect_conditional_denominators_and_pairing_order(self):
        from rag_agent.assistant import NO_EVIDENCE_EN
        doc = Document(page_content="The cafe opens at noon.", metadata={"source": "hours.md"})
        first = Pair("When?", "Hours", doc.page_content, "hours.md#Hours")
        second = Pair("At what time?", "Hours", doc.page_content, first.entry)
        skipped = {"answer": NO_EVIDENCE_EN, "sources": []}
        answer = {"answer": "The cafe opens at noon. (hours.md)", "sources": ["hours.md"]}
        with mock.patch.object(evaluate, "UNANSWERABLE", ["Who?", "Why?"]), \
                mock.patch("rag_agent.assistant.coordinator.respond", side_effect=[answer, skipped, skipped, answer]):
            out = evaluate.score_answers("test", [doc], [], [first, second], False, store=object())
        self.assertEqual(out["intervals"]["faithful"]["n"], 1)
        self.assertEqual(out["intervals"]["exact_answer"]["n"], 2)
        self.assertEqual(out["intervals"]["abstained"]["n"], 2)
        self.assertEqual(out["intervals"]["abstained"]["method"], "wilson")
        self.assertEqual(out["intervals"]["exact_answer"]["method"], "cluster-bootstrap")
        self.assertEqual(out["entry_groups"], [0, 0])
        self.assertEqual([r["exact_answer"] for r in out["rows"]], [1, 0])
        self.assertEqual(out["refusals"], [1, 0])
        self.assertNotEqual(out["order_sha256"], evaluate.pair_order([second, first], ["Who?", "Why?"]))
        self.assertNotEqual(out["order_sha256"], evaluate.pair_order([first, second], ["Why?", "Who?"]))

    def test_intervals_are_added_without_changing_means(self) -> None:
        from rag_agent.ranking.evaluation import intervals
        rows = [{"hit_at_1": float(i % 4 != 0), "reciprocal_rank": 1 / (1 + i % 3)} for i in range(37)]
        before = mean(rows)
        out = intervals(rows)
        self.assertEqual(mean(rows), before)
        self.assertEqual(out["hit_at_1"]["method"], "wilson")
        self.assertEqual(out["reciprocal_rank"]["method"], "bootstrap")
        for key, value in out.items():
            self.assertLessEqual(value["low"], before[key])
            self.assertGreaterEqual(value["high"], before[key])

    def test_rate_interval_for_a_stored_fraction(self) -> None:
        from rag_agent.ranking.evaluation import rate_interval
        out = rate_interval(0.9189, 37)       # 34 of 37
        self.assertEqual(out["successes"], 34)
        self.assertLess(out["low"], 0.80)     # 37 questions leave a wide range
        self.assertGreater(out["high"], 0.97)


if __name__ == "__main__":
    unittest.main()
