"""Player-facing behavior using a fresh library and no network or provider."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.config import DOC_PATHS, DOCS_BASE
from rag_agent.retrieval.library import Library
from rag_agent.web.server import create_app


class GameChatTests(TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(TemporaryDirectory())
        self.library = Library(Path(folder) / "test.sqlite3")
        self.enterContext(patch.dict(os.environ, {
            "GEMINI_API_KEY": "", "ATLAS_PASSWORD": "", "EMBEDDING_MODEL": "local-tfidf",
        }))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
        self.client = self.enterContext(TestClient(create_app(self.library), base_url="http://localhost"))
        self.client.headers["X-CSRF-Token"] = self.client.get("/api/state").json()["csrf"]

    def ask(self, text: str, chat: str | None = None, source: str = "local") -> dict:
        response = self.client.post("/api/ask", json={"question": text, "source": source, "chat_id": chat})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_starter_questions_return_verbatim_guide_text(self) -> None:
        for question, file, fact in [
            ("How do I craft a bed in Minecraft?", "minecraft.md", "three wool blocks"),
            ("Làm sao để chế tạo giường trong Minecraft?", "minecraft.md", "three wool blocks"),
            ("How do I make a Work Bench in Terraria?", "terraria.md", "10 Wood"),
            ("How long do parsnips take to grow in Stardew Valley?", "stardew_valley.md", "four days"),
        ]:
            with self.subTest(question=question):
                result = self.ask(question)
                self.assertEqual(result["sources"], [file])
                self.assertIn(fact, result["answer"])
                self.assertIn(result["answer"].removesuffix(f" ({file})"), self.library.document_text(file))

    def test_clarify_and_switch_games(self) -> None:
        first = self.ask("How do I make torches?")
        self.assertFalse(first["sources"])
        self.assertIn("Which game", first["answer"])
        chat = first["chat_id"]
        minecraft = self.ask("Minecraft", chat)
        self.assertEqual(minecraft["sources"], ["minecraft.md"])
        self.assertIn("coal", minecraft["answer"])
        terraria = self.ask("How do I craft torches in Terraria?", chat)
        self.assertEqual(terraria["sources"], ["terraria.md"])
        self.assertIn("Gel", terraria["answer"])
        self.assertNotIn("coal", terraria["answer"])

    def test_unsupported_subjects_and_unrelated_uploads_stay_local(self) -> None:
        self.library.upload("office.md", b"The archive room code is SAMPLE-742.")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test"}), patch("rag_agent.assistant.gemini.generate") as model:
            for question in ("What is the archive room code?", "Calculate 20 + 15", "How do I cook pasta?",
                             "How do I craft a bed in Terraria?", "How do I craft a lightsaber in Minecraft?"):
                result = self.ask(question)
                self.assertFalse(result["sources"])
                self.assertIn("video game guides", result["answer"])
            model.assert_not_called()

    def test_missing_recipe_and_partial_question(self) -> None:
        result = self.ask("How do I craft a furnace in Minecraft? How do I craft a diamond pickaxe?")
        self.assertIn("eight cobblestone", result["answer"])
        self.assertNotIn("wooden pickaxe", result["answer"])
        self.assertIn("couldn't verify", result["answer"])
        self.assertEqual(result["checks"]["accepted"], 1)

    def test_add_a_new_game(self) -> None:
        self.library.upload("tides.md", b"# Game guide for Moon Tides\n\nThe pearl key opens the coral gate.")
        result = self.ask("What opens the coral gate?")
        self.assertEqual(result["sources"], ["tides.md"])
        self.assertIn("pearl key", result["answer"])

    def test_web_chat_uses_only_configured_minecraft_guides(self) -> None:
        with patch("rag_agent.retrieval.indexing.requests.get") as get:
            get.return_value.is_redirect = False
            get.return_value.text = "---\nauthor: Example\n---\n\nA behavior pack is a folder of game rules."
            result = self.ask("What is a behavior pack?", source="web")
        urls = [f"{DOCS_BASE}/{path}" for path in DOC_PATHS]
        self.assertEqual([call.args[0] for call in get.call_args_list], urls)
        self.assertIn(result["sources"][0], urls)
        self.assertIn("folder of game rules", result["answer"])
