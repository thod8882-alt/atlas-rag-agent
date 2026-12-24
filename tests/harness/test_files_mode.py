"""My files answers normally when Chat may read files, and falls back to checked quotes."""
import os
from unittest.mock import patch

from rag_agent.assistant.chat import answer_question
from tests.harness.test_harness import HarnessCase, call, calls, text


class FilesModeTests(HarnessCase):
    def test_general_question_gets_a_normal_answer_after_searching(self) -> None:
        self.replies = [calls(call("search_files", {"question": "Who invented the telephone?"})),
                        text("Alexander Graham Bell. This is not from your files.")]
        reply = answer_question(self.library, "Who invented the telephone?", "local")
        self.assertIn("Bell", reply["answer"])
        self.assertIn("<mode>", self.sent[0]["systemInstruction"]["parts"][0]["text"])
        self.assertEqual(self.library.history(reply["chat_id"])[-1]["content"], reply["answer"])

    def test_writing_needs_no_search(self) -> None:
        self.replies = [text("Dear team, …")]
        self.assertEqual(answer_question(self.library, "Write a short email to my team", "local")["answer"], "Dear team, …")

    def test_provider_failure_uses_checked_quotes(self) -> None:
        for status in (400, 500):
            with self.subTest(status=status):
                self.replies = [(status, {})]
                reply = answer_question(self.library, "When does the office open?", "local")
                self.assertIn("8:00", reply["answer"])
                self.assertEqual(reply["sources"], ["office.md"])

    def test_strict_mode_and_filtered_search_make_no_chat_request(self) -> None:
        answer_question(self.library, "/find file=office.md :: When does the office open?", "local")
        for name, value in (("ATLAS_CHAT_TOOLS", "on"), ("ATLAS_CHAT_TOOLS", "off"), ("ANSWER_LLM", "off")):
            with self.subTest(value=value), patch.dict(os.environ, {name: value}):
                self.assertIn("couldn't verify", answer_question(
                    self.library, "Who invented the telephone?", "local")["answer"])
        self.assertEqual(self.sent, [])
