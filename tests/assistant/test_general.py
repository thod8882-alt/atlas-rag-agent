"""Exercise the public chat API with a temporary library and a mock provider."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.config import DOC_PATHS, DOCS_BASE
from rag_agent.retrieval.library import Library
from rag_agent.web.server import create_app


class ChatTests(TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Library(root / "test.sqlite3", root)
        self.enterContext(patch.dict(os.environ, {
            "GEMINI_API_KEY": "", "ATLAS_PASSWORD": "", "EMBEDDING_MODEL": "local-tfidf",
        }))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
        self.client = self.enterContext(TestClient(create_app(self.store), base_url="http://localhost"))
        self.client.headers["X-CSRF-Token"] = self.client.get("/api/state").json()["csrf"]

    def ask(self, text: str, chat: str | None = None, source: str = "general") -> dict:
        result = self.client.post("/api/ask", json={"question": text, "source": source, "chat_id": chat})
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()

    def test_general_conversation_uses_plain_text_and_keeps_context_separate(self) -> None:
        self.store.upload("private.md", b"Private file contents.")
        self.client.post("/api/memory", json={"source": "local", "text": "Private note."})
        other = self.store.save_turn(None, "Private question", "Other conversation", [], "general")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}), patch("requests.post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"candidates": [{
                "finishReason": "STOP", "content": {"parts": [{"text": "Hello there!"}]}
            }]}
            first = self.ask("Write a greeting.")
            self.assertEqual(first["mode"], "general")
            self.assertEqual(first["answer"], "Hello there!")
            self.assertEqual(first["sources"], [])
            self.assertNotEqual(first["chat_id"], other)
            self.ask("/help", first["chat_id"])
            self.ask("Dịch sang tiếng Việt.", first["chat_id"])
            payload = post.call_args.kwargs["json"]
            self.assertNotIn("responseMimeType", payload["generationConfig"])
            self.assertNotIn("Private", str(payload))
            self.assertEqual([(m["role"], m["parts"][0]["text"]) for m in payload["contents"]], [
                ("user", "Write a greeting."), ("model", "Hello there!"), ("user", "Dịch sang tiếng Việt."),
            ])
            for i in range(4):
                self.ask(f"Follow-up {i}", first["chat_id"])
            self.assertEqual(len(post.call_args.kwargs["json"]["contents"]), 7)
            self.assertEqual(post.call_count, 6)

    def test_no_implicit_switch_from_library_to_general_chat(self) -> None:
        chat = self.store.save_turn(None, "Question", "Private answer", [], "local")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}), patch("requests.post") as post:
            for question, chat_id in [("Tell me more", chat), ("password=secret", None)]:
                result = self.client.post("/api/ask", json={
                    "question": question, "chat_id": chat_id, "source": "general",
                })
                self.assertEqual(result.status_code, 400)
            post.assert_not_called()

    def test_general_chat_offline_and_failed_provider(self) -> None:
        result = self.ask("Calculate 20 + 15")
        self.assertIn("35", result["answer"])
        self.assertEqual(result["sources"], [])
        self.assertEqual(self.client.get("/api/chats/" + result["chat_id"]).json()["source"], "general")
        self.assertEqual(self.client.get("/api/review").json()["choices"]["general"], [])
        prompt = {"source": "general", "question": "Explain gravity"}
        response = self.client.post("/api/ask", json=prompt)
        self.assertIn("GEMINI_API_KEY", response.json()["detail"])
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake"}), patch("requests.post") as post:
            post.return_value.status_code = 429
            response = self.client.post("/api/ask", json=prompt)
            self.assertIn("Try again", response.json()["detail"])
        self.assertEqual(len(self.store.list_chats()), 1)

    @patch.dict(os.environ, {"ANSWER_LLM": "local"})
    def test_local_quote_selector_does_not_enable_general_chat(self) -> None:
        self.store.upload("garden.md", b"Plant tulips in autumn.")
        with patch("rag_agent.llm.local.ready", return_value=True), \
                patch("rag_agent.llm.local.generate", return_value='[{"part":1,"passage":0,"quote":"Plant tulips in autumn."}]') as select, \
                patch("rag_agent.assistant.gemini.converse") as converse:
            state = self.client.get("/api/state").json()
            self.assertFalse(state["ready"])
            self.assertEqual(state["document_model"], "qwen")
            failed = self.client.post("/api/ask", json={"source": "general", "question": "Explain gravity"})
            self.assertEqual(failed.status_code, 400)
            converse.assert_not_called()
            self.assertEqual(self.ask("Calculate 2 + 7")["mode"], "calculator")
            answer = self.ask("When should I plant tulips?", source="local")
            self.assertEqual(answer["mode"], "verified")
            self.assertEqual(answer["sources"], ["garden.md"])
            select.assert_called_once()

    @patch.dict(os.environ, {"GEMINI_API_KEY": "fake"})
    def test_local_and_off_stay_private_when_a_general_chat_key_exists(self) -> None:
        self.store.upload("garden.md", b"Plant tulips in autumn.")
        with patch("rag_agent.llm.local.ready", return_value=False), patch("requests.post") as remote:
            for selector, expected in [("local", "local-missing"), ("off", "extractive")]:
                with self.subTest(selector=selector), patch.dict(os.environ, {"ANSWER_LLM": selector}):
                    state = self.client.get("/api/state").json()
                    self.assertTrue(state["ready"])
                    self.assertEqual(state["document_model"], expected)
                    answer = self.ask("When should I plant tulips?", source="local")
                    self.assertEqual(answer["mode"], "extractive")
                    self.assertEqual(answer["sources"], ["garden.md"])
            remote.assert_not_called()

    def test_ordinary_uploads_are_searchable_without_special_headings(self) -> None:
        for name, sentence, question in [
            ("support.txt", "Mã phiếu hỗ trợ VNPT là DEMO-123.", "Mã phiếu hỗ trợ VNPT là gì?"),
            ("garden.md", "Plant tulips in autumn.", "When should I plant tulips?"),
        ]:
            upload = self.client.post("/api/documents", files={"file": (name, sentence.encode())})
            self.assertTrue(upload.is_success)
            result = self.ask(question, source="local")
            self.assertEqual(result["sources"], [name])
            self.assertIn(sentence, result["answer"])
        missing = self.ask("Who is the CEO?", source="local")
        self.assertEqual(missing["sources"], [])
        self.assertIn("selected documents", missing["answer"])

    def test_web_mode_fetches_only_configured_pages(self) -> None:
        with patch("rag_agent.retrieval.indexing.requests.get") as get:
            get.return_value.is_redirect = False
            get.return_value.text = "---\nauthor: Test\n---\n\nSubagents handle delegated tasks."
            result = self.ask("What do subagents handle?", source="web")
        urls = [f"{DOCS_BASE}/{path}" for path in DOC_PATHS]
        self.assertEqual([call.args[0] for call in get.call_args_list], [url + ".md" for url in urls])
        self.assertIn(result["sources"][0], urls)
        self.assertIn("delegated tasks", result["answer"])
