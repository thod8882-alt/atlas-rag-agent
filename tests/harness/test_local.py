"""The backup model on this PC takes over when Gemini fails. Ollama is simulated."""
import os
from typing import Any
from unittest.mock import patch

from rag_agent.harness import local, loop
from tests.harness.test_harness import KEY, HarnessCase, call, calls, text


class LocalModelTests(HarnessCase):
    def setUp(self) -> None:
        super().setUp()
        self.enterContext(patch.dict(os.environ, {"ATLAS_LOCAL_MODEL": "qwen3.5:4b"}))
        self.local_sent: list[dict[str, Any]] = []
        self.local_replies: list[Any] = []
        self.enterContext(patch("requests.Session.post", side_effect=self.ollama))
        self.free = self.enterContext(patch.object(local, "_free_gb", return_value=None))

    def ollama(self, url: str, **options: Any) -> Any:
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.local_sent.append(options["json"])
        message = self.local_replies.pop(0)
        return type("Response", (), {"status_code": 200, "json": lambda _self: {"message": message}})()

    def test_continues_the_same_question_with_earlier_results(self) -> None:
        self.local_replies = [{"content": "The total is 58.5."}]
        stages: list[str] = []
        reply = self.run_loop("3 lamps at 19.5?", calls(call("calculate", {"expression": "3 * 19.5"})), (500, {}),
                              progress=stages.append)
        self.assertEqual((reply["answer"], reply["agent"]["local"]), ("The total is 58.5.", True))
        self.assertIn("local", stages)
        roles = [m["role"] for m in self.local_sent[0]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])
        self.assertEqual(self.local_sent[0]["messages"][-1]["content"], "3 * 19.5 = 58.5")

    def test_uses_tools_and_stays_local_for_the_question(self) -> None:
        self.local_replies = [{"content": "", "tool_calls": [{"function": {"name": "calculate",
                                                                          "arguments": {"expression": "2 + 2"}}}]},
                              {"content": "4"}]
        with patch.object(loop, "sleep"):
            reply = self.run_loop("2 + 2 with a tool", (429, {}))
        self.assertEqual((reply["answer"], reply["agent"]["tools"][0]["status"]), ("4", "done"))
        self.assertEqual(len(self.sent), 1)
        schema = self.local_sent[0]["tools"][0]["function"]["parameters"]
        self.assertEqual(schema["type"], "object")

    def test_gemini_success_never_calls_it(self) -> None:
        self.assertNotIn("local", self.run_loop("Hi", text("Hello"))["agent"])
        self.assertEqual(self.local_sent, [])

    def test_original_error_when_both_fail_or_none_is_set(self) -> None:
        self.local_replies = [{"content": ""}]
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            self.run_loop("Hi", (500, {}))
        with patch.dict(os.environ, {"ATLAS_LOCAL_MODEL": ""}), self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            self.run_loop("Hi", (500, {}))

    def test_low_memory_or_missing_model_does_not_load_it(self) -> None:
        def status(loaded: list, installed: list) -> Any:
            return lambda url, **_: type("R", (), {"json": lambda _s: {"models": loaded if url.endswith("ps") else installed}})()

        model = {"name": "qwen3.5:4b", "size": 3 * 1024 ** 3}
        for free, loaded, installed, works in ((3, [], [model], False), (9, [], [model], True), (9, [], [], False),
                                               (1, [model], [model], True)):
            self.free.return_value = free
            self.local_replies = [{"content": "Hello"}]
            with self.subTest(free=free), patch("requests.Session.get", side_effect=status(loaded, installed)):
                if works:
                    self.assertEqual(self.run_loop("Hi", (500, {}))["answer"], "Hello")
                else:
                    with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                        self.run_loop("Hi", (500, {}))

    def test_rejects_hosted_models_and_credentials(self) -> None:
        for value in ("glm-5.4:cloud", "qwen3.5:397b-cloud", "http://example.com", "a b"):
            with self.subTest(value=value), patch.dict(os.environ, {"ATLAS_LOCAL_MODEL": value}), \
                    self.assertRaises(ValueError):
                local.name()
        with self.assertRaises(ValueError):
            local.request([{"role": "user", "parts": [{"text": KEY}]}], "", [], final=False)
        self.assertEqual(self.local_sent, [])
