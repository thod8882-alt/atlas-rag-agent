"""The personal /reference command uses only the published snapshot."""
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rag_agent.assistant.chat import answer_question
from rag_agent.assistant.commands import command_reply
from rag_agent.retrieval.library import Library


class ReferenceCommandTests(TestCase):
    def setUp(self):
        self.store = Mock(spec=Library)
        self.store.list_chats.return_value = [{"id": "previous", "source": "local"}]
        self.store.save_numbered_turn.return_value = ("previous", 2)
        self.store.history.side_effect = self.store.documents.side_effect = AssertionError("Personal data read")
        self.factory = Mock()
        self.index = self.factory.return_value
        stub = SimpleNamespace(public_index=self.factory)
        self.enterContext(patch.dict(sys.modules, {"rag_agent.retrieval.reference": stub}))
        for name in ("requests.sessions.Session.request", "rag_agent.assistant.chat.respond",
                     "rag_agent.assistant.chat.memory_context", "rag_agent.assistant.gemini.generate",
                     "rag_agent.assistant.gemini.converse", "rag_agent.integrations.cache.configured",
                     "rag_agent.retrieval.cross_encoder.enabled"):
            self.enterContext(patch(name, side_effect=AssertionError(name)))

    def test_offline_attribution_survives_chat_replay(self):
        item = {"title": "Test entry", "source": "Example archive", "url": "https://example.org/test",
                "license": "Example licence", "license_url": "https://example.org/terms", "quote": "Sample text."}
        raw = {"answer": item["quote"], "sources": [item["url"]], "citations": [item],
               "agent": {"model_calls": 0, "parts": []}}
        self.index.answer.return_value = raw
        command = "/REFERENCE    What is Jupiter?"
        result = answer_question(self.store, command, "local", "previous", search_mode="local-advanced")
        self.index.answer.assert_called_once_with("What is Jupiter?")
        self.assertEqual(result["mode"], "reference")
        self.assertEqual(result["search"], "local-reference")
        self.assertEqual(result["sources"], [item["url"]])
        self.assertEqual(result["citations"], [item])
        self.assertEqual(result["agent"], raw["agent"])
        for text in item.values():
            self.assertIn(text, result["answer"])
        self.assertEqual(raw["answer"], item["quote"])
        self.store.save_numbered_turn.assert_called_once_with(
            "previous", command, result["answer"], [item["url"]], "local")

    def test_one_shot_command_preserves_abstention(self):
        self.index.answer.return_value = {"answer": "No evidence.", "sources": [], "citations": [],
                                          "agent": {"model_calls": 0, "parts": []}}
        result = command_reply("/reference missing item", "local")
        self.assertEqual(result["answer"], "No evidence.")
        self.assertFalse(result["sources"])
        self.index.answer.assert_called_once_with("missing item")

    def test_requires_question_and_my_files(self):
        for source in ("web", "general"):
            result = answer_question(self.store, "/reference Example", source)
            self.assertIn("My files", result["answer"])
        for cmd in ("/reference", "/help"):
            self.assertIn("/reference What is Jupiter?", command_reply(cmd, "local")["answer"])
        self.factory.assert_not_called()

    def test_missing_snapshot_fails_without_alternate_retrieval(self):
        self.factory.side_effect = FileNotFoundError("sensitive path")
        with self.assertRaisesRegex(ValueError, "public reference snapshot") as error:
            answer_question(self.store, "/reference Jupiter", "local")
        self.assertNotIn("sensitive path", str(error.exception))
        self.store.save_numbered_turn.assert_not_called()
