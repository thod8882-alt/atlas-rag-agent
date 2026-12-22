"""Independent offline checks use synthetic examples and do not read the benchmark."""
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import requests
from langchain_core.documents import Document

import qa_check
from rag_agent.assistant import NO_EVIDENCE_EN
from rag_agent.ranking.finetuning import Pair
from rag_agent.retrieval.knowledge import _render
from rag_agent.retrieval.sources import json_text


class LabelChecks(unittest.TestCase):
    def item(self, entry: str, contains: str) -> dict:
        return {"id": "desk", "answerable": True, "parts": [{"any_of": [
            {"source": "guide", "entry": entry, "contains": contains}]}]}

    def expected(self, item: dict, text: str, quote: str, *, excerpt: str = "") -> bool:
        result = {"answer": f"{quote} (guide)", "sources": ["guide"]}
        if excerpt:
            result["excerpts"] = {"guide": [excerpt]}
        scores = qa_check.score_answerable(item, result, {"guide": text})
        self.assertTrue(scores["faithful"])
        return scores["expected_answer"]

    def test_numeric_substrings_are_neither_answers_nor_live_labels(self):
        for contains, other in [("Desk 1", "Desk 12"), ("1 seat", "21 seats"), ("1", "1.25"),
                                ("1", "0,1"), ("1", "10:01"), ("1", "-1")]:
            with self.subTest(contains=contains, other=other):
                item = self.item("Workshop", contains)
                stale = f"## Workshop\n\nUse {other}."
                self.assertFalse(qa_check.usable(item, {"guide": stale}))
                self.assertIn("desk", qa_check.stale_labels([item], {"guide": stale}))
                current = f"{stale} Confirmed: {contains}."
                self.assertFalse(self.expected(item, current, f"Use {other}."))
                self.assertTrue(self.expected(item, current, f"Confirmed: {contains}."))

    def test_another_entry_in_the_same_file_cannot_supply_the_quote(self):
        text = json_text(json.dumps({"type": "records", "title": "Rooms", "items": [
            {"name": "Red room", "desk": 1}, {"name": "Green room", "desk": 1}]}))
        item = self.item("Red room", "desk: 1")
        self.assertFalse(self.expected(item, text, "Green room desk: 1."))
        self.assertTrue(self.expected(item, text, "Red room desk: 1."))
        moved = text.replace("Red room desk: 1.", "Red room desk: 2.")
        self.assertFalse(qa_check.usable(item, {"guide": moved}))
        self.assertIn("desk", qa_check.stale_labels([item], {"guide": moved}))

    def test_identical_faq_answers_respect_the_selected_excerpt_heading(self):
        text = json_text(json.dumps({"type": "faq", "items": [
            {"question": "When is the pool open?", "answer": "At noon."},
            {"question": "When is the gym open?", "answer": "At noon."}]}))
        item = self.item("When is the pool open?", "noon")
        for venue, expected in [("pool", True), ("gym", False)]:
            excerpt = f"## When is the {venue} open?\n\nAt noon."
            self.assertEqual(self.expected(item, text, "At noon.", excerpt=excerpt), expected)

    def test_heading_mentions_and_similar_titles_do_not_keep_a_label_live(self):
        text = "# Bakery\n\nWe used to have cakes.\n\n## Bakery Annex\n\nFresh muffins."
        item = self.item("Bakery", "muffins")
        self.assertFalse(qa_check.usable(item, {"guide": text}))
        item["parts"][0]["any_of"].append({"source": "guide", "entry": "bakery annex", "contains": "muffin"})
        self.assertTrue(qa_check.usable(item, {"guide": text}))
        self.assertEqual(len(qa_check.stale_labels([item], {"guide": text})["desk"]), 1)
        self.assertTrue(self.expected(item, text, "Fresh muffins."))

    def test_wikidata_url_id_and_bilingual_labels_select_the_same_entry(self):
        rows = {
            "Q121": {"labels": {"en": {"value": "Lotus"}, "vi": {"value": "Sen"}},
                     "descriptions": {"en": {"value": "a flower"}, "vi": {"value": "một loài hoa"}}},
            "Q122": {"labels": {"en": {"value": "Daisy"}}, "descriptions": {"en": {"value": "a flower"}}},
        }
        text = _render("Plants/Garden", list(rows), rows).decode()
        for entry in ("https://www.wikidata.org/wiki/Q121", "Q121", "Lotus", "Sen"):
            with self.subTest(entry=entry):
                item = self.item(entry, "a flower")
                self.assertTrue(self.expected(item, text, "Lotus — a flower."))
                self.assertFalse(self.expected(item, text, "Daisy — a flower."))
        self.assertFalse(qa_check.usable(self.item("Q12", "flower"), {"guide": text}))

    def test_unstructured_sources_require_a_shared_paragraph(self):
        text = "Workshop\nIt opens at ten.\n\nKitchen\nIt opens at noon."
        item = self.item("Workshop", "opens at")
        self.assertTrue(self.expected(item, text, "It opens at ten."))
        self.assertFalse(self.expected(item, text, "It opens at noon."))
        self.assertFalse(qa_check.usable(self.item("Workshop", "noon"), {"guide": text}))


class IndependentChecks(unittest.TestCase):
    def test_both_independent_question_sets_are_protected_from_future_training(self):
        from rag_agent.config import ROOT
        from rag_agent.ranking.splits import independent_questions, question_key

        reserved = independent_questions(ROOT / "evals")
        self.assertEqual(len(reserved), 111)
        self.assertEqual(len(set(map(question_key, reserved))), 111)
        for name in ("test-v2.json", "guide-questions.json"):
            questions = {i["question"] for i in qa_check.load_set(ROOT / "evals" / name)}
            self.assertTrue(questions.issubset(reserved))

    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.test_set = folder / "questions.json"
        self.report = folder / "report.json"
        self.items = [
            {"id": "one", "question": "When is the workshop?", "answerable": True,
             "categories": ["schedule"], "parts": [{"any_of": [
                 {"source": "lab.md", "entry": "Workshop", "contains": "opens at ten"}]}]},
            {"id": "two", "question": "Is lunch included?", "answerable": False},
        ]
        self.test_set.write_text(json.dumps({"items": self.items}))
        self.args = ["--set", str(self.test_set), "--report", str(self.report), "--embedding", "local-tfidf"]
        self.enterContext(patch.dict(os.environ, {"ANSWER_LLM": "off", "ATLAS_CROSS_ENCODER_DIR": ""}))
        self.enterContext(patch("dotenv.load_dotenv"))
        # Constructing the real Library would initialize the user's database.
        library = self.enterContext(patch("rag_agent.retrieval.library.Library"))
        library.return_value.documents.return_value = [
            Document(page_content="Workshop\nIt opens at ten.", metadata={"source": "lab.md"})]
        self.enterContext(patch("rag_agent.ranking.finetuning.build_pairs", return_value=[
            Pair(f"Q{i}", f"H{i}\nA{i}", f"A{i}", f"lab.md#H{i}") for i in range(8)]))
        self.enterContext(patch("rag_agent.retrieval.indexing.build_vector_store"))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    def test_local_selector_is_offline_and_records_fallbacks_and_fingerprints(self):
        def answer(store, question, **kwargs):
            self.assertFalse(kwargs["offline"])
            self.assertEqual(os.environ["ANSWER_LLM"], "local")
            with self.assertRaisesRegex(AssertionError, "offline"):
                requests.get("https://example.invalid/")
            if question == self.items[0]["question"]:
                return {"answer": "It opens at ten. (lab.md)", "sources": ["lab.md"], "mode": "fallback"}
            return {"answer": NO_EVIDENCE_EN, "sources": [], "mode": "verified"}

        with patch("rag_agent.llm.local.ready", return_value=True), \
                patch("evaluate.local_run_info", return_value={"best_epoch": 2}) as run_info, \
                patch("rag_agent.assistant.coordinator.respond", side_effect=answer):
            self.assertEqual(qa_check.main([*self.args, "--local-llm", "--no-cross-encoder"]), 0)
        self.assertEqual(os.environ["ANSWER_LLM"], "off")
        self.assertEqual(set(run_info.call_args.kwargs["extra_questions"]), {r["question"] for r in self.items})
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["selector"], "local-llm")
        self.assertEqual(report["local_run"]["best_epoch"], 2)
        self.assertEqual(len(report["split_fingerprint"]), 64)
        self.assertEqual(report["summary"]["expected_answer"], 1)
        self.assertEqual(report["summary"]["declined_unanswerable"], 1)
        self.assertEqual(report["summary"]["fallbacks"], 1)
        self.assertEqual(report["intervals"]["expected_answer"]["n"], 1)
        self.assertEqual(report["intervals"]["declined_unanswerable"]["method"], "wilson")
        self.assertEqual(report["summary"]["errors"], 0)

    def test_invalid_calibration_and_missing_selector_stop_before_inference(self):
        with patch("rag_agent.assistant.coordinator.respond") as respond, \
                patch("rag_agent.llm.local.ready", return_value=False):
            self.assertEqual(qa_check.main([*self.args, "--local-llm"]), 1)
            self.assertEqual(qa_check.main([*self.args, "--calibration", str(self.report)]), 1)
        respond.assert_not_called()
        self.assertFalse(self.report.exists())

    def test_bundled_only_checks_never_open_the_users_library(self):
        docs = [Document(page_content="Workshop\nIt opens at ten.", metadata={"source": "lab.md"})]
        with patch("rag_agent.ranking.finetuning.bundled_documents", return_value=docs) as bundled, \
                patch("rag_agent.retrieval.library.Library") as library, \
                patch("rag_agent.assistant.coordinator.respond", return_value={"answer": NO_EVIDENCE_EN, "sources": []}):
            self.assertEqual(qa_check.main([*self.args, "--bundled-only", "--no-cross-encoder"]), 0)
        library.assert_not_called()
        bundled.assert_called_once_with()
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["bundled_only"])
        self.assertEqual(report["documents"], 1)
        self.assertEqual(len(report["rows"]), 2)

    def test_failed_question_writes_diagnostics_and_returns_failure(self):
        with patch("rag_agent.assistant.coordinator.respond", side_effect=RuntimeError("local inference failed")):
            self.assertEqual(qa_check.main([*self.args, "--no-cross-encoder"]), 1)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["summary"]["errors"], 2)
        self.assertNotIn("faithful", report["intervals"])
        self.assertEqual(report["intervals"]["declined_unanswerable"]["n"], 1)
        self.assertEqual(report["summary"]["declined_unanswerable"], 0)
        self.assertEqual(len(report["failures"]), 2)

    def test_an_entirely_stale_test_set_cannot_pass(self):
        self.items[0]["parts"][0]["any_of"][0]["source"] = "missing.md"
        self.test_set.write_text(json.dumps({"items": self.items[:1]}))
        with patch("rag_agent.assistant.coordinator.respond") as respond:
            self.assertEqual(qa_check.main([*self.args, "--no-cross-encoder"]), 1)
        respond.assert_not_called()
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["skipped_stale"], ["one"])
        self.assertEqual(report["rows"], [])
        self.assertEqual(report["intervals"], {})

    def test_test_file_cannot_be_overwritten_with_a_report(self):
        with patch("rag_agent.assistant.coordinator.respond", return_value={"answer": "", "sources": []}):
            self.assertEqual(qa_check.main([*self.args, "--report", str(self.test_set)]), 1)
        self.assertEqual(json.loads(self.test_set.read_bytes())["items"], self.items)

    def test_invalid_examples_fail_before_measuring(self):
        for bad in ({}, {"items": ["not an object"]},
                    {"items": [{"question": "missing id", "answerable": False}]},
                    {"items": [{"question": "bad", "id": "1", "answerable": True, "parts": [{"any_of": [42]}]}]}):
            self.test_set.write_text(json.dumps(bad))
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                qa_check.load_set(self.test_set)

