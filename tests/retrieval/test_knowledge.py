"""Offline tests for the managed import and folder-backed document catalog."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

from rag_agent.retrieval.indexing import load_local_docs, split_docs
from rag_agent.retrieval.knowledge import API, sync
from rag_agent.retrieval.library import Library
from rag_agent.web.server import create_app


class KnowledgeTests(TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.root / "data"
        self.config = self.root / "knowledge.json"
        self.config.write_text(json.dumps({"topics": {"Science/Space": ["Q2", "Q405"]}}))
        self.library = Library(self.root / "test.db", self.data)
        self.get = self.enterContext(patch("rag_agent.retrieval.knowledge.requests.get"))
        self.get.return_value.json.return_value = {"entities": {
            "Q2": {"labels": {"en": {"value": "Earth"}, "vi": {"value": "Trái Đất"}},
                   "descriptions": {"en": {"value": "third planet from the Sun"},
                                    "vi": {"value": "hành tinh thứ ba từ Mặt Trời"}}},
            "Q405": {"labels": {"en": {"value": "Moon"}},
                     "descriptions": {"en": {"value": "natural satellite of Earth"}}},
        }}

    def test_refresh_interval_and_cited_sections(self) -> None:
        result = sync(self.data, self.config)
        self.assertEqual((result["changed"], result["items"]), (1, 2))
        self.assertEqual(self.get.call_args.args[0], API)
        self.assertEqual(self.get.call_args.kwargs["params"]["ids"], "Q2|Q405")
        self.assertFalse(self.get.call_args.kwargs["allow_redirects"])
        self.assertEqual(sync(self.data, self.config)["status"], "current")
        self.get.assert_called_once()
        self.assertEqual(sync(self.data, self.config, force=True)["changed"], 0)
        chunks = split_docs(self.library.documents())
        self.assertEqual(len(chunks), 2)
        self.assertIn("Trái Đất", chunks[0].page_content)
        self.assertNotIn("Moon", chunks[0].page_content)
        self.assertIn("Moon", chunks[1].page_content)
        self.assertEqual(chunks[1].metadata["source"], "Knowledge/Science/Space.md")
        self.assertIn("https://www.wikidata.org/wiki/Q405", self.library.document_text(chunks[1].metadata["source"]))

    def test_minute_feed_measures_from_start_and_skips_overlapping_runs(self) -> None:
        self.config.write_text(json.dumps({"topics": {"Science/Space": ["Q2"]}, "refresh_minutes": 1}))
        with patch("rag_agent.retrieval.knowledge.time.time", side_effect=[100, 110]):
            first = sync(self.data, self.config)
        self.assertEqual(first["next_refresh"], 160)
        with patch("rag_agent.retrieval.knowledge.time.time", return_value=159.9):
            self.assertEqual(sync(self.data, self.config)["status"], "current")
        self.get.assert_called_once()
        with patch("rag_agent.retrieval.knowledge.time.time", side_effect=[160, 228]):
            second = sync(self.data, self.config)
        self.assertEqual(self.get.call_count, 2)
        self.assertEqual(second["changed"], 0)
        self.assertEqual(second["next_refresh"], 280)

    def test_disabled_and_invalid_minute_intervals(self) -> None:
        for interval in [0, -1, 1.5, True, "60"]:
            self.config.write_text(json.dumps({"topics": {"Science/Space": ["Q2"]}, "refresh_minutes": interval}))
            if interval == 0:
                self.assertEqual(sync(self.data, self.config)["status"], "disabled")
            else:
                with self.assertRaises(ValueError):
                    sync(self.data, self.config)
        self.get.assert_not_called()

    def test_download_failure_and_local_edits_preserve_files(self) -> None:
        sync(self.data, self.config)
        file = self.data / "Knowledge/Science/Space.md"
        saved = file.read_bytes()
        self.get.side_effect = requests.Timeout()
        with self.assertRaises(requests.Timeout):
            sync(self.data, self.config, force=True)
        self.assertEqual(file.read_bytes(), saved)
        self.get.side_effect = None
        self.get.return_value.json.return_value = {"entities": {}}
        with self.assertRaisesRegex(ValueError, "Missing"):
            sync(self.data, self.config, force=True)
        self.assertEqual(file.read_bytes(), saved)
        self.get.return_value.json.return_value = {"entities": {
            k: {"labels": {"en": {"value": k}}, "descriptions": {"en": {"value": "updated"}}}
            for k in ("Q2", "Q405")}}
        file.write_text("local changes")
        with self.assertRaisesRegex(ValueError, "Preserving"):
            sync(self.data, self.config, force=True)
        self.assertEqual(file.read_text(), "local changes")

    def test_invalid_or_disabled_config_never_fetches(self) -> None:
        for topic in ("../secret", "nested/../name", "C:/windows", "Science/.hidden"):
            self.config.write_text(json.dumps({"topics": {topic: ["Q2"]}}))
            with self.assertRaises(ValueError):
                sync(self.data, self.config)
        self.config.write_text(json.dumps({"topics": {"Geo/World": ["Q2"]}, "refresh_days": 0}))
        self.assertEqual(sync(self.data, self.config)["status"], "disabled")
        self.get.assert_not_called()

    def test_rejects_ambiguous_folder_names_and_duplicate_or_non_ascii_ids_before_fetch(self) -> None:
        for topics in ({"Science /Space": ["Q2"]}, {"Science/NUL": ["Q2"]}, {"CON/Space": ["Q2"]},
                       {"Science/Space": ["Q2", "Q2"]}, {"Science/Space": ["Q2３"]}):
            self.config.write_text(json.dumps({"topics": topics}))
            with self.subTest(topics=topics), self.assertRaises(ValueError):
                sync(self.data, self.config)
        self.get.assert_not_called()

    def test_damaged_refresh_state_preserves_files_without_fetching(self) -> None:
        sync(self.data, self.config)
        self.get.reset_mock()
        state = self.data / "Knowledge/.sync.json"
        topic = self.data / "Knowledge/Science/Space.md"
        old = topic.read_bytes()
        saved = json.loads(state.read_bytes())
        for bad in ([], {**saved, "next_refresh": "next week"}, {**saved, "hashes": []}):
            state.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "sync state"):
                sync(self.data, self.config)
            self.assertEqual(topic.read_bytes(), old)
        self.get.assert_not_called()

    def test_listing_caches_only_file_types_and_refreshes_after_changes(self) -> None:
        self.data.mkdir(exist_ok=True)
        path = self.data / "items.json"
        path.write_text('{"type":"faq","items":[{"question":"When?","answer":"Noon."}]}')
        with patch.object(self.library, "_read", wraps=self.library._read) as read:
            self.assertEqual(self.library.list_documents()[0]["kind"], "FAQ")
            self.assertEqual(self.library.list_documents()[0]["kind"], "FAQ")
            self.assertEqual(read.call_count, 1)
            path.write_text("unreadable")
            self.assertEqual(self.library.list_documents()[0]["kind"], "Unreadable")
            path.write_text('{"type":"glossary","items":[{"term":"Desk","definition":"Counter."}]}')
            self.assertEqual(self.library.list_documents()[0]["kind"], "Glossary")
            self.assertEqual(read.call_count, 3)
        self.assertIn("Counter.", self.library.document_text("items.json"))
        path.unlink()
        self.assertEqual(self.library.list_documents(), [])

    def test_nested_files_and_edits_reach_the_chat_and_preview(self) -> None:
        for folder, text in [("Atlas", "The studio opens at 09:00."), ("Office/Travel", "The bus is blue."),
                             (".hidden", "Private file.")]:
            path = self.data / folder / "guide.md"
            path.parent.mkdir(parents=True)
            path.write_text(text)
        self.assertEqual([doc.metadata["source"] for doc in load_local_docs(self.data)],
                         ["Atlas/guide.md", "Office/Travel/guide.md"])
        self.assertIn("09:00", self.library.document_text("guide.md"))
        with self.assertRaises(ValueError):
            self.library.upload("Office/Travel/guide.md", b"another")
        self.enterContext(patch.dict(os.environ, {
            "ATLAS_PASSWORD": "", "GEMINI_API_KEY": "", "EMBEDDING_MODEL": "local-tfidf",
        }))
        client = self.enterContext(TestClient(create_app(self.library), base_url="http://localhost"))
        client.headers["X-CSRF-Token"] = client.get("/api/state").json()["csrf"]
        name = "Office/Travel/guide.md"
        for color in ["blue", "yellow"]:
            (self.data / name).write_text(f"The bus is {color}.")
            reply = client.post("/api/ask", json={"source": "local", "question": "What color is the bus?"})
            self.assertEqual(reply.json()["sources"], [name])
            self.assertIn(color, reply.json()["answer"])
            self.assertIn(color, client.get("/api/source", params={"name": name}).json()["text"])
        for invalid in ["../knowledge.json", "Atlas/../guide.md", ".hidden/guide.md", r"C:\guide.md"]:
            self.assertEqual(client.get("/api/source", params={"name": invalid}).status_code, 400)
        self.get.assert_not_called()
