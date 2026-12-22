"""Exercise PC indexing and private chat against synthetic drive folders."""
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from rag_agent.retrieval.library import Library
from rag_agent.retrieval.pc import PCIndex, _private_fields
from rag_agent.web.server import create_app


class SpreadsheetPrivacyTests(TestCase):
    def test_private_headers_after_a_title_or_previous_sheet_are_rejected(self) -> None:
        for suffix, content in [
            (".xlsx", "Sales team\n\nuser | password\n\nexample | demo"),
            (".xlsx", "product | units\n\nlamp | 10\n\nname | API Key\n\nexample | demo"),
            (".csv", 'Sales team\nname;"refresh_token"\nexample;demo'),
            (".tsv", "Sales team\nname\tclient secret\nexample\tdemo"),
        ]:
            with self.subTest(suffix=suffix, content=content):
                self.assertTrue(_private_fields(content, suffix))
        self.assertFalse(_private_fields("topic | count\n\nReset a password | 2", ".xlsx"))
        self.assertFalse(_private_fields('topic,count\n"Password, reset instructions",3', ".csv"))
        self.assertFalse(_private_fields("A guide to API keys and passwords.", ".txt"))


class PCTests(TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.roots = [self.root / drive for drive in ("C", "D")]
        for folder in self.roots:
            folder.mkdir()
        self.pc = PCIndex(self.roots, self.root / "index.sqlite3")
        self.enterContext(patch("rag_agent.retrieval.pc.bge_ready", return_value=False))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
        self.enterContext(patch.dict(os.environ, {"GEMINI_API_KEY": "mock", "ATLAS_PASSWORD": ""}))

    def test_incremental_content_search_and_deletions(self) -> None:
        a, b = [folder / "guide.txt" for folder in self.roots]
        a.write_text("The lunar workshop opens at 10:00.")
        b.write_text("A bicycle has two wheels.")
        self.pc.scan()
        self.assertEqual(self.pc.status["indexed"], 2)
        self.assertEqual(self.pc.search("bicycle")[0].metadata["source"], str(b))
        with patch("rag_agent.retrieval.pc._read", side_effect=AssertionError()) as read:
            self.pc.scan()
            read.assert_not_called()
        a.write_text("The updated lesson starts at noon.")
        b.unlink()
        self.assertFalse(self.pc.search("lunar bicycle"))
        self.pc.scan()
        self.assertFalse(self.pc.search("lunar bicycle"))
        self.assertTrue(self.pc.search("lesson"))
        self.assertEqual(self.pc.status["indexed"], 1)

    def test_sensitive_content_and_non_documents(self) -> None:
        for label in ["AppData/demo.txt", ".hidden/abc.txt", "credentials.json",
                      "passwords.csv", "Windows/data.txt", "image.png", ".env"]:
            path = self.roots[0] / label
            path.parent.mkdir(exist_ok=True)
            path.write_text("privateexample")
        (self.roots[1] / "notes.txt").write_text("privateexample api_key=test")
        self.pc.scan()
        self.assertFalse(self.pc.search("privateexample"))
        self.assertEqual(self.pc.status["indexed"], 0)

    def test_a_temporary_file_lock_is_retried_even_when_the_file_did_not_change(self) -> None:
        file = self.roots[0] / "manual.txt"
        file.write_text("The accordion workshop starts at noon.")
        with patch("rag_agent.retrieval.pc._read", side_effect=PermissionError("busy")):
            self.pc.scan()
        self.assertEqual(self.pc.status["skipped"], 1)
        self.pc.scan()
        self.assertEqual(self.pc.status["indexed"], 1)
        self.assertEqual(self.pc.search("accordion")[0].metadata["source"], str(file))

    def test_structured_credentials_are_skipped_without_rejecting_ordinary_data(self) -> None:
        docs = {
            "settings.json": '{"name": "privatemarker", "api_key": "fake-example"}',
            "users.csv": 'name,"password"\nprivatemarker,example',
            "staff.tsv": "employee\taccess_token\nprivatemarker\tdemo",
            "guide.txt": "The guide explains how to change a password.",
            "resources.csv": "material,count\naccordion,3",
        }
        for name, content in docs.items():
            (self.roots[0] / name).write_text(content)
        self.pc.scan()
        self.assertFalse(self.pc.search("privatemarker"))
        self.assertEqual(self.pc.status["indexed"], 2)
        self.assertTrue(self.pc.search("accordion"))

    def test_invalid_shared_string_indices_cannot_select_a_different_cell(self) -> None:
        with ZipFile(self.roots[0] / "bad.xlsx", "w") as archive:
            archive.writestr("xl/sharedStrings.xml", "<sst><si><t>Orchid</t></si></sst>")
            archive.writestr("xl/worksheets/sheet1.xml",
                             '<worksheet><row><c t="s"><v>-1</v></c></row></worksheet>')
        self.pc.scan()
        self.assertEqual(self.pc.status["skipped"], 1)
        self.assertFalse(self.pc.search("orchid"))

    def test_office_text(self) -> None:
        with ZipFile(self.roots[0] / "sheet.xlsx", "w") as archive:
            archive.writestr("xl/sharedStrings.xml", "<sst><si><t>Orchid</t></si></sst>")
            archive.writestr("xl/worksheets/sheet1.xml",
                             '<worksheet><row><c t="s"><v>0</v></c><c><v>12</v></c></row></worksheet>')
        with ZipFile(self.roots[1] / "slides.pptx", "w") as archive:
            archive.writestr("ppt/slides/slide1.xml", "<slide><p><t>Jasmine</t></p></slide>")
        self.pc.scan()
        self.assertIn("Orchid | 12", self.pc.search("orchid")[0].page_content)
        self.assertEqual(self.pc.search("jasmine")[0].page_content, "Jasmine")

    def test_private_session_is_required_and_never_saved(self) -> None:
        (self.roots[1] / "desk.txt").write_text("The orchid desk opens at 10:00.")
        self.pc.scan()
        library = Library(self.root / "test.db", self.root / "public")
        client = self.enterContext(TestClient(create_app(library, pc=self.pc), base_url="http://localhost"))
        client.headers["X-CSRF-Token"] = client.get("/api/state").json()["csrf"]
        question = {"question": "When does the orchid desk open?"}
        self.assertEqual(client.post("/api/pc/ask", json=question).status_code, 403)
        self.assertEqual(client.get("/api/pc/status").status_code, 403)
        ticket = secrets.token_urlsafe(32)
        self.pc.db.with_suffix(".ticket").write_bytes(ticket.encode())
        headers = {"X-Atlas-Ticket": ticket}
        result = client.post("/api/pc/unlock", json={}, headers=headers)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(client.post("/api/pc/unlock", json={}, headers=headers).status_code, 403)
        client.headers["X-Atlas-PC"] = result.json()["session"]
        self.assertEqual(client.get("/api/pc/status").json()["indexed"], 1)
        with patch("rag_agent.assistant.gemini.generate") as model:
            reply = client.post("/api/pc/ask", json=question).json()
            model.assert_not_called()
        self.assertIn("10:00", reply["answer"])
        self.assertIn("10:00", reply["excerpts"][reply["sources"][0]][0])
        self.assertFalse(library.list_chats())
        self.assertFalse(library.documents())
        self.assertNotIn("orchid", client.get("/api/state").text)
        self.assertEqual(client.get("/api/source", params={"name": reply["sources"][0]}).status_code, 400)
