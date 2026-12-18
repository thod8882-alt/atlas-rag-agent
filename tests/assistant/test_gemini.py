"""Gemini integration tests use a mock transport and an isolated local library."""
from __future__ import annotations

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
from rag_agent.web.server import create_app


@patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-test", "ATLAS_PASSWORD": ""})
class GeminiTests(TestCase):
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

    def test_browser_fallback_and_offline_search_need_no_encoder(self) -> None:
        with tempfile.TemporaryDirectory() as folder, patch.object(requests, "post") as post:
            root = Path(folder)
            (root / "demo.md").write_text("The game guide says the archive room opens at 09:00.", encoding="utf-8")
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
