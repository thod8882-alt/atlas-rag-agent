import os
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import patch

import check_chat


class ReasoningCheckTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(self.output))
        self.load = self.enterContext(patch.object(check_chat, "load_dotenv"))
        self.reply = self.enterContext(patch.object(check_chat.chat, "general_reply"))

    def test_default_is_offline(self):
        self.assertEqual(check_chat.main([]), 0)
        self.load.assert_not_called()
        self.reply.assert_not_called()

    def test_live_limit_and_trimmed_exact_match(self):
        row = check_chat.questions()[0]
        self.reply.return_value = {"answer": f" {row['answer']}\n"}
        self.assertEqual(check_chat.main(["--live", "--limit", "1"]), 0)
        self.reply.assert_called_once_with(row["question"], [])
        self.assertEqual(os.environ["GEMINI_THINKING_LEVEL"], "medium")
        self.reply.return_value = {"answer": row["answer"] + " extra"}
        self.assertEqual(check_chat.main(["--live", "--limit", "1", "--effort", "default"]), 1)
        self.assertEqual(os.environ["GEMINI_THINKING_LEVEL"], "default")
        self.assertNotIn("extra", self.output.getvalue())

    def test_failure_stops_without_logging_details(self):
        self.reply.side_effect = ValueError("sensitive details")
        self.assertEqual(check_chat.main(["--live"]), 2)
        self.assertEqual(self.reply.call_count, 1)
        self.assertNotIn("sensitive", self.output.getvalue())
