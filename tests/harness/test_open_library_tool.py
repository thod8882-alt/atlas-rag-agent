"""Chat searches the installed Open Library index directly, and only when file access is on."""
import os
from unittest.mock import patch

from rag_agent.harness import tools
from tests.assistant.test_open_library import OpenLibraryTests as Fixture


class OpenLibraryToolTests(Fixture):
    def offered(self, mode: str, **settings: str) -> dict[str, tools.Tool]:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake", "ANSWER_LLM": "gemini", "GEMINI_VERTEX_PROJECT": "",
                                     "GEMINI_VERTEX_LOCATION": "", "GEMINI_VERTEX_ENDPOINT": "",
                                     "ATLAS_CHAT_TOOLS": mode, **settings}):
            return tools.catalogue(self.store)

    def test_returns_a_verified_passage_and_its_file(self) -> None:
        tool = self.offered("files")["search_open_library"]
        name = self.path.relative_to(self.directory).as_posix()
        result = tools.execute(tool, {"query": "Hanoi"})
        self.assertIn("capital of Vietnam", result.text)
        self.assertEqual(result.sources, [name])
        self.assertIn("No article", tools.execute(tool, {"query": "Minecraft"}).text)
        self.path.write_text("Changed.", encoding="utf8")
        self.assertEqual(tools.execute(tool, {"query": "Hanoi"}).sources, [])

    def test_follows_the_file_setting_and_needs_the_collection(self) -> None:
        self.assertNotIn("search_open_library", self.offered("on"))
        self.assertNotIn("search_open_library", self.offered("files", ANSWER_LLM="off"))
        (self.meta / "collection.json").unlink()
        self.assertNotIn("search_open_library", self.offered("files"))


del Fixture  # Otherwise unittest would collect it a second time from this file.
