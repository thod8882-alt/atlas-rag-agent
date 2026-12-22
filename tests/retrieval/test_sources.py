import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from rag_agent.retrieval.indexing import build_vector_store, load_local_docs, split_docs
from rag_agent.retrieval.library import Library
from rag_agent.retrieval.sources import html_text, json_text, kind_of


def dump(data: object) -> bytes:
    return json.dumps(data).encode()


class SourceTypeTests(unittest.TestCase):
    def test_faq_entries_become_headings_with_answers(self) -> None:
        text = json_text(json.dumps({"type": "faq", "title": "Desk", "items": [
            {"question": "When is the desk open?", "answer": "From 9:00 to 17:00"}]}))
        self.assertIn("# Desk", text)
        self.assertIn("## When is the desk open?\n\nFrom 9:00 to 17:00.", text)

    def test_glossary_names_aliases(self) -> None:
        text = json_text(json.dumps({"type": "glossary", "items": [
            {"term": "SLA", "aliases": ["service level agreement"], "definition": "a promised response time"}]}))
        self.assertIn("SLA: a promised response time.", text)
        self.assertIn("SLA is also called service level agreement.", text)

    def test_records_repeat_the_key_in_every_fact(self) -> None:
        text = json_text(json.dumps({"type": "records", "key": "room", "items": [
            {"room": "B201", "seats": 40, "projector": True, "tags": ["quiet", "lab"], "notes": None}]}))
        self.assertIn("## B201", text)
        self.assertIn("B201 seats: 40.", text)
        self.assertIn("B201 projector: yes.", text)
        self.assertIn("B201 tags: quiet, lab.", text)
        self.assertNotIn("notes", text)

    def test_invalid_json_sources_are_rejected_with_guidance(self) -> None:
        for raw in ("[", "[1]", '{"type": "unknown", "items": [1]}', '{"type": "faq", "items": []}',
                    '{"type": "faq", "items": [{"question": "Q"}]}',
                    '{"type": "records", "items": [{"name": {"nested": 1}}]}',
                    '{"type": "records", "key": "room", "items": [{"name": "x"}]}',
                    "[" * 100_000):
            with self.subTest(raw=raw[:40]), self.assertRaises(ValueError):
                json_text(raw)

    def test_html_keeps_visible_structure_and_drops_scripts(self) -> None:
        text = html_text("<html><head><title>Guide</title><script>steal()</script></head><body>"
                         "<nav>Home | About</nav><h2>Setup</h2><p>Install &amp; run.</p>"
                         "<ul><li>First</li><li>Second</li></ul>"
                         "<table><tr><td>Port</td><td>8765</td></tr></table>"
                         "<style>p{}</style><footer>Copyright</footer></body></html>")
        self.assertTrue(text.startswith("# Guide\n"))
        self.assertIn("## Setup\n\nInstall & run.", text)
        self.assertIn("- First\n- Second", text)
        self.assertIn("Port | 8765", text)
        for hidden in ("steal", "Home", "p{}", "Copyright"):
            self.assertNotIn(hidden, text)

    def test_html_without_a_closing_head_keeps_its_body(self) -> None:
        text = html_text("<html><head><title>Guide</title><meta charset='utf-8'>"
                         "<body><p>Parking costs $5.</p></body></html>")
        self.assertTrue(text.startswith("# Guide\n"))
        self.assertIn("Parking costs $5.", text)
        self.assertIn("Visible text.", html_text("<head><title>T</title><p>Visible text.</p>"))

    def test_svg_titles_never_join_the_page_title(self) -> None:
        text = html_text("<html><head><title>Guide</title></head><body>"
                         "<svg><title>icon</title></svg><p>Body text.</p></body></html>")
        self.assertTrue(text.startswith("# Guide\n"))
        self.assertNotIn("icon", text)
        self.assertNotIn("icon", html_text("<body><svg><title>icon</title></svg><p>Body text.</p></body>"))

    def test_records_never_render_secret_fields(self) -> None:
        text = json_text(json.dumps({"type": "records", "key": "service", "items": [
            {"service": "Router", "api_key": "sk-abc123", "password": "hunter2", "Access Token": "ghp_abc",
             "wifi_passcode": "1234", "owner": "IT desk"}]}))
        self.assertIn("Router owner: IT desk.", text)
        for hidden in ("sk-abc123", "hunter2", "ghp_abc", "1234", "api key", "password", "Token"):
            self.assertNotIn(hidden, text)

    def test_rendered_json_is_capped_while_it_is_built(self) -> None:
        import tracemalloc
        from rag_agent.retrieval import library, sources
        self.assertEqual(sources.MAX_RENDERED_CHARS, library.MAX_TEXT_CHARS)
        # A long key repeated in every field renders 200 x 29 x 5,000 = 29 million characters.
        items = [{"name": "x" * 5000, **{f"f{i}": 1 for i in range(29)}} for _ in range(200)]
        raw = json.dumps({"type": "records", "items": items})
        tracemalloc.start()
        try:
            with self.assertRaisesRegex(ValueError, "at most"):
                json_text(raw)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 4 * len(raw) + 2_000_000)

    def test_kind_labels(self) -> None:
        self.assertEqual(kind_of("notes.md"), "Markdown")
        self.assertEqual(kind_of("page.HTM"), "Web page")
        self.assertEqual(kind_of("data.csv"), "Table")
        self.assertEqual(kind_of("faq.json", '{"type": "faq"}'), "FAQ")
        self.assertEqual(kind_of("broken.json", "{"), "JSON")


class LibrarySourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        (self.data / "guide.md").write_text("# Guide\n\nThe lobby opens at 8:00.", encoding="utf-8")
        (self.data / "rooms.json").write_bytes(dump({"type": "records", "key": "room", "items": [
            {"room": "B201", "seats": 40}]}))
        (self.data / "page.html").write_text("<h1>Parking</h1><p>Parking costs $5 per day.</p>",
                                             encoding="utf-8")
        (self.data / "sales.csv").write_text("day,total\n1,2\n", encoding="utf-8")
        self.library = Library(self.root / "library.sqlite3", self.data)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_every_type_is_searchable_and_labelled(self) -> None:
        self.library.upload("terms.json", dump({"type": "glossary", "items": [
            {"term": "Hot desk", "definition": "a desk anyone can book for the day"}]}))
        kinds = {d.metadata["source"]: d.metadata["kind"] for d in self.library.documents()}
        self.assertEqual(kinds, {"guide.md": "Markdown", "rooms.json": "Records",
                                 "page.html": "Web page", "terms.json": "Glossary"})
        listed = {row["name"]: row["kind"] for row in self.library.list_documents()}
        self.assertEqual(listed["sales.csv"], "Table")
        self.assertEqual(listed["terms.json"], "Glossary")
        store = build_vector_store(split_docs(self.library.documents()), model="local-tfidf")
        found = store.similarity_search("How many seats does B201 have?", k=1)
        self.assertEqual(found[0].metadata["source"], "rooms.json")
        self.assertIn("B201 seats: 40.", self.library.document_text("rooms.json"))

    def test_invalid_upload_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.library.upload("bad.json", b'{"type": "faq", "items": "none"}')
        self.assertNotIn("bad.json", [row["name"] for row in self.library.list_documents()])

    def test_one_broken_builtin_does_not_break_the_list(self) -> None:
        (self.data / "broken.json").write_text("{", encoding="utf-8")
        listed = {row["name"]: row["kind"] for row in self.library.list_documents()}
        self.assertEqual(listed["broken.json"], "Unreadable")

    def test_existing_library_gains_kind_column(self) -> None:
        db_path = self.root / "old.sqlite3"
        with sqlite3.connect(db_path) as db:
            db.execute("CREATE TABLE uploads (id TEXT PRIMARY KEY, name TEXT NOT NULL, "
                       "name_key TEXT NOT NULL UNIQUE, size INTEGER NOT NULL, body TEXT NOT NULL)")
            db.execute("INSERT INTO uploads VALUES ('1', 'old.md', 'old.md', 5, 'Old text')")
        db.close()
        library = Library(db_path, self.root / "missing")
        self.assertEqual(library.list_documents()[0]["kind"], "Markdown")

    def test_offline_loader_reads_all_searchable_types(self) -> None:
        (self.data / "broken.json").write_text("{", encoding="utf-8")
        with self.assertLogs("rag_agent.retrieval.library", "WARNING"):
            names = [d.metadata["source"] for d in load_local_docs(self.data)]
        self.assertEqual(names, ["guide.md", "page.html", "rooms.json"])


if __name__ == "__main__":
    unittest.main()
