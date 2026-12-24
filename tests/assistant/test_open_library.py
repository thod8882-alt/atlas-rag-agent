"""Offline tests for public documents. No personal library, provider or HTTP client."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import sqlite3

from rag_agent.assistant.chat import answer_question
from rag_agent.assistant.commands import command_reply
from rag_agent.retrieval import open_library
from rag_agent.retrieval.library import Library, _catalog


class OpenLibraryTests(TestCase):
    def setUp(self):
        for target in ("requests.sessions.Session.request", "rag_agent.assistant.gemini.generate",
                       "rag_agent.assistant.gemini.converse", "rag_agent.assistant.chat.load_web_docs"):
            self.enterContext(patch(target, side_effect=AssertionError(target)))
        folder = self.enterContext(TemporaryDirectory())
        self.directory = Path(folder)
        self.root = self.directory / open_library.FOLDER
        self.meta = self.root / ".atlas"
        self.meta.mkdir(parents=True)
        (self.meta / "collection.json").write_text('{"format":1}', encoding="utf8")
        self.store = Mock(spec=Library)
        self.store.data_dir = self.directory
        self.store.documents.side_effect = AssertionError("personal documents")
        self.store.save_numbered_turn.return_value = ("test", 1)
        self.path = self.root / "Cities" / "E-H" / "Hanoi.txt"
        self.path.parent.mkdir(parents=True)
        text = "Hanoi is the capital of Vietnam.\n\n" + "A fixture paragraph. " * 50 + "Unique final paragraph."
        self.path.write_bytes(text.encode())
        item = {"id": "enwiki-1", "title": "Hanoi", "path": self.path.relative_to(self.root).as_posix(),
                "url": "https://en.wikipedia.org/w/index.php?oldid=1", "source": "English Wikipedia contributors", "revision": "1",
                "license": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
                "sha256": sha256(text.encode()).hexdigest(), "body_sha256": sha256(text.encode()).hexdigest()}
        db = sqlite3.connect(self.root / open_library.INDEX)
        try:
            db.executescript("""
                CREATE TABLE documents(meta TEXT);
                CREATE TABLE names(name TEXT,doc INTEGER);
                CREATE VIRTUAL TABLE words USING fts5(title,body);
                INSERT INTO names VALUES('ha noi',1),('hanoi',1);
            """)
            db.execute("INSERT INTO documents VALUES(?)", (json.dumps(item),))
            db.execute("INSERT INTO words VALUES(?,?)", ("Hanoi", text))
            db.commit()
        finally:
            db.close()

    def test_local_command_cites_a_verified_file_without_personal_access(self):
        answer = answer_question(self.store, "/knowledge Where is Hà Nội?", "local")
        self.assertEqual(answer["mode"], "knowledge")
        self.assertEqual(answer["sources"], [self.path.relative_to(self.directory).as_posix()])
        self.assertEqual(len(answer["citations"]), 1)
        item = answer["citations"][0]
        for field in ("quote", "source", "url", "license_url", "license"):
            self.assertIn(item[field], answer["answer"])
        self.assertIn(item["quote"], self.path.read_text("utf8"))
        self.store.documents.assert_not_called()

    def test_full_text_search_reaches_the_end(self):
        results = open_library.search(self.root, "unique final paragraph")
        self.assertIn("Unique final paragraph.", results[0]["quote"])
        self.assertIn(results[0]["quote"], self.path.read_text("utf8"))

    def test_request_wording_does_not_hide_an_article(self):
        for q in ("Summarise the Hanoi article", "summarize Hanoi", "Give me a summary of Hanoi",
                  "What was Hanoi?", "Find Hanoi in my open library", "What does the article about Hanoi say?",
                  "What do my files say about Hanoi?"):
            with self.subTest(q=q):
                self.assertEqual([r["title"] for r in open_library.search(self.root, q)], ["Hanoi"])
        # The rest of the question must still match.
        for q in ("Summarise the Minecraft article", "Find Hanoi football results in my library", "my open library files"):
            with self.subTest(q=q):
                self.assertFalse(open_library.search(self.root, q))

    def test_stale_or_missing_file_cannot_be_cited(self):
        self.path.write_text("Unrelated replacement.", encoding="utf8")
        self.assertFalse(open_library.search(self.root, "Hanoi"))
        self.path.rename(self.path.with_suffix(".backup"))
        self.assertFalse(open_library.search(self.root, "Hanoi"))

    def test_unrelated_search_and_other_modes_do_not_fall_back(self):
        self.assertFalse(open_library.search(self.root, "where is Minecraft"))
        self.assertFalse(open_library.search(self.root, "unrelated nonexistent strings"))
        self.assertFalse(command_reply("/knowledge Hanoi", "web", self.store)["sources"])
        self.assertFalse(command_reply("/knowledge Hanoi", "general", self.store)["sources"])
        self.assertFalse(open_library.lookup(self.directory / "other", "Hanoi")["sources"])

    def test_ordinary_retrieval_keeps_other_folders_and_bounds_open_candidates(self):
        other = self.directory / "other.txt"
        other.write_text("Another test document.", encoding="utf8")
        self.assertEqual(len(_catalog(self.directory)), 2)
        self.assertEqual(list(_catalog(self.directory, omit=self.root).values()), [other])
        self.store.documents.side_effect = None
        self.store.documents.side_effect = lambda **kwargs: []
        self.assertFalse(open_library.candidates(self.store))
        results = open_library.candidates(self.store, "Hanoi")
        self.store.documents.assert_called_with(omit=self.root)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].metadata["open_reference"]["title"], "Hanoi")

    def test_unhealthy_index_keeps_managed_files_out_of_warmup(self):
        self.store.documents.side_effect = lambda **kwargs: []
        (self.meta / "collection.json").write_text("{}", encoding="utf8")
        self.assertEqual(open_library.candidates(self.store, "Hanoi"), [])
        self.store.documents.assert_called_once_with(omit=self.root)
        self.assertFalse(open_library.lookup(self.directory, "Hanoi")["sources"])
