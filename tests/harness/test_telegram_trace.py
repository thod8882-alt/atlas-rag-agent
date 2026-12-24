"""The Telegram client can describe a Chat turn that used tools."""
from unittest import TestCase

from rag_agent.integrations.telegram import trace_summary


class TraceTests(TestCase):
    def test_tool_and_plain_turns(self) -> None:
        used = {"agent": {"model_calls": 2, "tools": [{"tool": "calculate", "status": "done"}]}}
        self.assertEqual(trace_summary(used), "Answer model calls 2\ncalculate · done")
        self.assertIn("No tools used", trace_summary({"agent": {"model_calls": 1, "tools": []}}))
