"""Gemini integration tests use a mock transport and an isolated local library."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

from rag_agent.assistant import gemini
from rag_agent.retrieval.evidence import safe_text
from rag_agent.retrieval.library import Library
from rag_agent.web.monitor import Monitor
from rag_agent.web.server import create_app


@patch.dict(os.environ, {"GEMINI_API_KEY": "example", "GEMINI_MODEL": "gemini-test"}, clear=True)
class ProviderBoundaryTests(TestCase):
    def test_quoted_credentials_are_excluded_from_candidate_passages(self) -> None:
        for key in ("password", "api_key", "clientSecret", "mật khẩu", "refresh-token"):
            with self.subTest(key=key):
                example = json.dumps({key: "example-only"}, ensure_ascii=False)
                self.assertFalse(safe_text("Configuration example\n" + example))
        self.assertFalse(safe_text("{'access_token': 'example-only'}"))
        self.assertTrue(safe_text('The "password" column is optional.'))
        self.assertTrue(safe_text('{"topic":"How to change a password"}'))

    def test_quoted_credentials_never_reach_chat_or_document_requests(self) -> None:
        sample = '{"password": "example-only"}'
        payload = json.dumps([{"part": 1, "question": "Settings?", "passages": [sample]}])
        with patch.object(requests, "post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"candidates": [{
                "finishReason": "STOP", "content": {"parts": [{"text": "[]"}]},
            }]}
            with self.assertRaisesRegex(ValueError, "credentials"):
                gemini.converse("Parse " + sample, [])
            with self.assertRaisesRegex(ValueError, "credentials"):
                gemini.converse("Explain that", [{"role": "user", "content": sample}])
            with self.assertRaisesRegex(ValueError, "credentials"):
                gemini.generate(payload, system="Select quotes")
            with self.assertRaisesRegex(ValueError, "credentials"):
                gemini.generate("Sample", system=sample)
            post.assert_not_called()

    def test_local_quotes_do_not_hide_billed_gemini_usage(self) -> None:
        monitor = Monitor()
        settings = {"ANSWER_LLM": "local", "ATLAS_INPUT_USD_PER_MILLION": "1",
                    "ATLAS_OUTPUT_USD_PER_MILLION": "2"}
        with (patch.dict(os.environ, settings), patch.object(requests, "post") as post,
              patch("rag_agent.llm.local.ready", return_value=True),
              patch("rag_agent.llm.local.generate", return_value="[]")):
            post.return_value.status_code = 200
            post.return_value.json.return_value = {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Hello"}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 16, "thoughtsTokenCount": 4},
            }
            with monitor.measure():
                gemini.converse("Hello", [])
            with monitor.measure():
                gemini.generate("Sample", system="Select quotes")
            metrics = monitor.snapshot()
            self.assertEqual(metrics["estimated_usd"], 0.00014)
            self.assertEqual((metrics["input_tokens"], metrics["output_tokens"]), (100, 20))
            self.assertEqual(metrics["model_calls"], 2)
            self.assertEqual((metrics["remote_model_calls"], metrics["local_model_calls"]), (1, 1))
            # An actual missing provider usage record must still suppress the estimate.
            del post.return_value.json.return_value["usageMetadata"]
            with monitor.measure():
                gemini.converse("Again", [])
            self.assertIsNone(monitor.snapshot()["estimated_usd"])

    def test_local_only_requests_have_zero_provider_cost_without_rates(self) -> None:
        monitor = Monitor()
        with (patch.dict(os.environ, {"ANSWER_LLM": "local"}), patch.object(requests, "post") as post,
              patch("rag_agent.llm.local.ready", return_value=True),
              patch("rag_agent.llm.local.generate", return_value="[]"), monitor.measure()):
            gemini.generate("Sample", system="Select quotes")
        post.assert_not_called()
        self.assertEqual(monitor.snapshot()["estimated_usd"], 0.0)


@patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-test", "ATLAS_PASSWORD": ""})
class GeminiTests(TestCase):
    def test_document_selection_and_chat_have_independent_settings(self) -> None:
        with patch.dict(os.environ, {"ANSWER_LLM": "local", "GEMINI_API_KEY": ""}), \
                patch("rag_agent.llm.local.ready", return_value=True):
            self.assertTrue(gemini.configured())
            self.assertFalse(gemini.general_configured())
            self.assertEqual(gemini.document_model(), "qwen")
        with patch.dict(os.environ, {"ANSWER_LLM": "off"}), patch.object(requests, "post") as post:
            self.assertTrue(gemini.general_configured())
            self.assertFalse(gemini.configured())
            with self.assertRaisesRegex(ValueError, "disabled"):
                gemini.generate("local document", system="select")
            post.assert_not_called()
        with patch.dict(os.environ, {"ANSWER_LLM": "locl"}), self.assertRaisesRegex(ValueError, "ANSWER_LLM"):
            gemini.configured()

    @patch.dict(os.environ, {"GEMINI_MODEL": "gemini-3.5-flash-lite", "GEMINI_THINKING_LEVEL": "medium"})
    def test_thinking_is_only_requested_for_supported_general_chat(self) -> None:
        with patch.object(requests, "post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"candidates": [{
                "finishReason": "STOP", "content": {"parts": [{"text": "ok"}]},
            }]}
            gemini.converse("Hello", [])
            config = post.call_args.kwargs["json"]["generationConfig"]
            self.assertEqual(config["thinkingConfig"], {"thinkingLevel": "MEDIUM"})
            self.assertEqual(config["maxOutputTokens"], 8192)
            post.assert_called_once()
            gemini.generate("evidence", system="select quotes")
            self.assertNotIn("thinkingConfig", post.call_args.kwargs["json"]["generationConfig"])
            for settings in ({"GEMINI_MODEL": "gemini-test"}, {"GEMINI_THINKING_LEVEL": "default"}):
                with patch.dict(os.environ, settings):
                    gemini.converse("Hello", [])
                    self.assertNotIn("thinkingConfig", post.call_args.kwargs["json"]["generationConfig"])
            with patch.dict(os.environ, {"GEMINI_THINKING_LEVEL": "unknown"}), self.assertRaises(ValueError):
                gemini.converse("Hello", [])
            self.assertEqual(post.call_count, 4)

    def test_truncated_response_has_actionable_error_and_no_partial_text(self) -> None:
        with patch.object(requests, "post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"candidates": [{
                "finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "incomplete"}]},
            }]}
            with self.assertRaisesRegex(ValueError, "shorter answer") as error:
                gemini.converse("Hello", [])
            self.assertNotIn("incomplete", str(error.exception))

    def test_json_request_uses_header_and_omits_thoughts(self) -> None:
        with patch.object(requests, "post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"thought": True, "text": "internal"}, {"text": "[]"}]},
            }]}
            self.assertEqual(gemini.generate("sample", system="select quotes"), "[]")
            args, kwargs = post.call_args
            self.assertEqual(args, ("https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent",))
            self.assertEqual(kwargs["headers"], {"x-goog-api-key": "test-key"})
            self.assertFalse(kwargs["allow_redirects"])
            self.assertNotIn("test-key", str(kwargs["json"]))
            self.assertEqual(kwargs["json"]["generationConfig"]["responseMimeType"], "application/json")
            self.assertEqual(kwargs["json"]["systemInstruction"]["parts"][0]["text"], "select quotes")

    def test_no_request_for_missing_key_invalid_model_or_secret(self) -> None:
        example = "AIza" + "x" * 35
        self.assertFalse(safe_text(example))
        with patch.object(requests, "post") as post:
            for settings, content in (({"GEMINI_API_KEY": ""}, "sample"),
                                      ({"GEMINI_MODEL": "gemini-test/../redirect"}, "sample"),
                                      ({}, example)):
                with patch.dict(os.environ, settings), self.assertRaises(ValueError):
                    gemini.generate(content)
            post.assert_not_called()

    def test_errors_never_expose_provider_details(self) -> None:
        with patch.object(requests, "post") as post:
            for status, body in [(403, {"error": "test-key"}), (200, {"candidates": []}),
                                 (200, {"candidates": [{"finishReason": "SAFETY"}]})]:
                post.return_value.status_code = status
                post.return_value.json.return_value = body
                with self.assertRaises(RuntimeError) as error:
                    gemini.generate("sample")
                self.assertNotIn("test-key", str(error.exception))
            post.side_effect = requests.Timeout("test-key")
            with self.assertRaises(RuntimeError) as error:
                gemini.generate("sample")
            self.assertNotIn("test-key", str(error.exception))

    def test_missing_vertex_sdk_returns_a_configuration_error(self) -> None:
        settings = {"GEMINI_VERTEX_PROJECT": "atlas-test", "GEMINI_VERTEX_LOCATION": "us-central1",
                    "GEMINI_VERTEX_ENDPOINT": "1234"}
        with patch.dict(os.environ, settings), patch.dict("sys.modules", {"google.genai": None}):
            with self.assertRaisesRegex(ValueError, "google-genai"):
                gemini.generate("sample", system="select quotes")

    def test_browser_fallback_and_offline_search_need_no_encoder(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch.object(requests, "post") as post:
            root = Path(folder)
            (root / "demo.md").write_text("The archive room opens at 09:00.", encoding="utf-8")
            library = Library(root / "demo.db", root)
            post.return_value.status_code = 429
            with TestClient(create_app(library), base_url="http://localhost") as client:
                state = client.get("/api/state").json()
                self.assertTrue(state["ready"])
                self.assertNotIn("test-key", str(state))
                client.headers["X-CSRF-Token"] = state["csrf"]
                payload = {"question": "Phòng lưu trữ mở cửa lúc nào?", "source": "local", "trained": False}
                for key, mode in [("test-key", "fallback"), ("", "extractive")]:
                    with patch.dict(os.environ, {"GEMINI_API_KEY": key, "EMBEDDING_MODEL": "local-tfidf"}):
                        result = client.post("/api/ask", json=payload).json()
                    self.assertEqual(result["mode"], mode)
                    self.assertEqual(result["sources"], ["demo.md"])
                    self.assertIn("09:00", result["answer"])
                payload["question"] = "AIza" + "x" * 35
                self.assertEqual(client.post("/api/ask", json=payload).status_code, 400)
                self.assertEqual(len(library.list_chats()), 2)
                post.assert_called_once()
