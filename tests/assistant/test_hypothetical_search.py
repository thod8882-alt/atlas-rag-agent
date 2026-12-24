"""A generated search document must never become evidence."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from langchain_core.documents import Document

from rag_agent.assistant.chat import answer_question
from rag_agent.assistant.coordinator import respond
from rag_agent.retrieval.hierarchy import AgentIndex, AgentSource, hierarchy
from rag_agent.retrieval.library import Library


class HypotheticalSearch(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ANSWER_LLM": "gemini", "GEMINI_API_KEY": "dummy",
                                                 "ATLAS_CROSS_ENCODER": "false"}, clear=True))
        self.generator = self.enterContext(patch("rag_agent.assistant.gemini.generate"))
        home = Path(self.enterContext(TemporaryDirectory()))
        self.library = Library(home / "library.db", home)
        self.fact = "The Storm Lantern requires three moonstones and one copper wire."
        self.question = "What does the Storm Lantern require?"
        self.hint = "The Storm Lantern requires ten fake stones."
        self.library.upload("guide.md", self.fact.encode())
        parents, children = hierarchy([Document(page_content=self.fact, metadata={"source": "guide.md"})])
        self.mock = Mock(mode="local-semantic")
        self.mock.search_with_confidence.return_value = children, None
        self.index = AgentIndex(parents, self.mock)
        self.enterContext(patch("rag_agent.assistant.chat.build_vector_store", return_value=self.index))

    def ask(self, passage, chosen):
        self.generator.side_effect = [passage, json.dumps([{"part": 1, "passage": 0, "quote": chosen}])]
        return answer_question(self.library, "/hyde " + self.question, "local", search_mode="local-semantic")

    def test_generated_passage_only_reaches_search(self):
        answer = self.ask(json.dumps({"passage": self.hint}), self.fact)
        self.assertEqual(self.generator.call_count, 2)
        self.assertEqual(json.loads(self.generator.call_args_list[0].args[0]), {"question": self.question})
        self.assertNotIn(self.hint, self.generator.call_args_list[1].args[0])
        self.assertEqual(self.mock.search_with_confidence.call_args.args[0], self.hint)
        self.assertEqual(answer["agent"]["model_calls"], 2)
        self.assertIn("hyde", answer["agent"]["parts"][0]["steps"])
        self.assertIn(self.fact, answer["answer"])
        self.assertNotIn(self.hint, json.dumps(answer))
        self.assertNotIn(self.hint, str(self.library.history(answer["chat_id"])))

    def test_model_cannot_quote_its_own_hypothetical_passage(self):
        result = self.ask(json.dumps({"passage": self.hint}), self.hint)
        self.assertFalse(result["sources"])
        self.assertNotIn(self.hint, result["answer"])
        self.assertEqual(result["agent"]["model_calls"], 2)

    def test_bad_hint_returns_to_original_query(self):
        for hint in ["{}", "no json", RuntimeError("unavailable"),
                     '{"passage":"A completely unrelated document."}', '{"passage":"Storm /untrusted/file"}']:
            with self.subTest(hint=hint):
                result = self.ask(hint, self.fact)
                self.assertEqual(self.mock.search_with_confidence.call_args.args[0], self.question.rstrip("?"))
                self.assertIn(self.fact, result["answer"])
                self.assertIn("hyde_fallback", result["agent"]["parts"][0]["steps"])
                self.assertEqual(result["agent"]["model_calls"], 2)

    def test_no_unrequested_provider_calls(self):
        with self.assertRaisesRegex(ValueError, "dense"):
            answer_question(self.library, "/hyde " + self.question, "local", search_mode="local-tfidf")
        with patch.dict(os.environ, {"ANSWER_LLM": "off"}), self.assertRaisesRegex(ValueError, "Gemini"):
            answer_question(self.library, "/hyde " + self.question, "local", search_mode="local-semantic")
        source = AgentSource(lambda: self.index, hypothetical=True)
        result = respond(source, self.question, offline=True)
        self.assertIn(self.fact, result["answer"])
        self.generator.assert_not_called()
