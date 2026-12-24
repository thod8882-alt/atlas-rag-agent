"""Exercise the real public snapshot with no live network, credentials or private library."""
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from deploy import online
from rag_agent.assistant.chat import answer_question
from rag_agent.ingestion.schema import MAX_RECORDS, meaningful, validate
from rag_agent.ingestion.store import FILES, PACK, ROOT, package, read, validate_passages
from rag_agent.integrations.telegram import Conversation
from rag_agent.retrieval.library import Library
from rag_agent.retrieval.reference import public_index


class PublishedEvidence(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ATLAS_CROSS_ENCODER": "false"}, clear=True))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("external request")))
        self.enterContext(patch("rag_agent.assistant.gemini.generate", side_effect=AssertionError("external model")))
        self.enterContext(patch.object(online, "_counts", {}))
        self.client = self.enterContext(TestClient(online.app))

    def ask(self, question, scope=""):
        result = self.client.post("/api/ask", json={"question": question, "scope": scope})
        self.assertEqual(result.status_code, 200)
        reply = result.json()
        self.assertEqual(reply["agent"]["model_calls"], 0)
        return reply

    def test_snapshot_types_and_package_round_trip(self):
        rows = read()
        self.assertLessEqual(len(rows), MAX_RECORDS)
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        self.assertEqual(len(rows), len({r["url"] for r in rows}))
        self.assertTrue(all(r["text"].strip() and r["text"] != r["title"] for r in rows))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in FILES:
                (root / name).write_bytes((ROOT / name).read_bytes())
            (root / "private-upload.md").write_text("personal fixture")
            (root / ".env").write_text("UNRELATED=private")
            encoded = package(root)
            (root / PACK).write_text(encoded, encoding="ascii")
            self.assertEqual(rows, read(root))
            import base64
            raw = gzip.decompress(base64.b64decode(encoded))
            self.assertNotIn(b"personal fixture", raw)
            self.assertNotIn(b"UNRELATED=private", raw)

    def test_modified_and_empty_records_fail_closed(self):
        for label, body in [("Only a title", ""), ("Q123", "unrelated but fairly long sentence"),
                            ("A feature label", "A feature label"), ("Game", "video game genre")]:
            self.assertFalse(meaningful(label, body))
        for file, verify in zip(FILES, [validate, validate_passages]):
            first = (ROOT / file).read_bytes().splitlines()[0]
            with self.assertRaises(ValueError):
                verify(first + b"\n" + first)
            for field in ("title", "text", "url", "source", "license", "license_url", "sha256"):
                row = json.loads(first)
                row[field] = ""
                with self.subTest(file=file, field=field), self.assertRaises(ValueError):
                    verify(json.dumps(row).encode())

    def test_verified_answers_preserve_every_citation_field(self):
        index = public_index()
        for q, expected, is_passage in [
            ("What is Jupiter?", "Jupiter", True),
            ("What is machine learning?", "Machine learning", True),
            ("What is the capital of France?", "Paris", False),
            ("What is the capital of Vietnam?", "Hanoi", False),
            ("Q319", "Jupiter", False),
            ("What is Python (programming language)?", "Python", False),
        ]:
            with self.subTest(q=q):
                result = self.ask(q)
                self.assertEqual(len(result["citations"]), 1)
                ref = result["citations"][0]
                self.assertEqual(ref["title"], expected)
                self.assertEqual("revision" in ref, is_passage)
                self.assertEqual([ref["url"]], result["sources"])
                self.assertEqual(ref["text"], ref["quote"])
                self.assertIn(ref["quote"], result["answer"])
                row = next(r for r in index.docs if r["id"] == ref["id"])
                self.assertEqual(ref, {**row, "quote": row["text"]})
                self.assertEqual(index.answer(ref["id"])["sources"], [ref["url"]])

    def test_cannot_substitute_a_wrong_fact_or_topic(self):
        for q, scope in [
            ("What is the capital of Atlantis?", ""), ("What is the population of Jupiter?", ""),
            ("What is Jupiter?", "Technology"), ("How do I make a bed in Terraria?", ""),
            ("What is machine learning?", "Minecraft"), ("What is the capital of France?", "Science"),
        ]:
            with self.subTest(q=q):
                result = self.ask(q, scope)
                self.assertFalse(result["sources"])
                self.assertFalse(result.get("citations"))
                self.assertIn("abstain", result["agent"]["parts"][0]["steps"])

    def test_mixed_turn_preserves_order_and_evidence(self):
        result = self.ask("What is Jupiter? How do I craft a bed in Minecraft?")
        self.assertIn("Jupiter", result["answer"])
        self.assertIn("three wool", result["answer"])
        self.assertEqual(result["sources"][-1], "Minecraft")
        self.assertEqual([p["part"] for p in result["agent"]["parts"]], [1, 2])

    def test_listing_and_lookup_are_scoped_and_paginated(self):
        page = self.client.get("/api/library", params={"limit": 5}).json()
        health = self.client.get("/api/health").json()
        self.assertEqual(page["total"], health["descriptions"] + health["passages"])
        self.assertEqual(page["total"] + 4, health["total"])
        self.assertEqual(page["total"], sum(x["count"] for x in page["topics"]))
        second = self.client.get("/api/library?limit=5&offset=5").json()
        self.assertEqual(len({d["id"] for d in page["documents"] + second["documents"]}), 10)
        result = self.client.get("/api/library?q=Jupiter&scope=Space").json()
        self.assertTrue(result["documents"])
        self.assertTrue(all(r["topic"] == "Space" for r in result["documents"]))
        self.assertEqual(result["documents"][0]["title"], "Jupiter")
        self.assertEqual(self.client.get("/api/library?scope=private").status_code, 400)
        self.assertEqual(self.client.get("/api/library?limit=10000").status_code, 422)

    def test_local_reference_and_telegram_route_use_the_same_snapshot(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            store = Library(root / "local.db", root)
            store.upload("example.md", b"Jupiter is a private test fixture.")
            with patch.object(store, "documents", side_effect=AssertionError("personal library")):
                local = answer_question(store, "/reference What is Jupiter?", "local")
                public = self.ask("What is Jupiter?")
                self.assertEqual(local["sources"], public["sources"])
                self.assertIn(public["answer"], local["answer"])
                self.assertIn(public["citations"][0]["license_url"], local["answer"])
                self.assertNotIn("private test fixture", local["answer"])
                client = Mock()
                client.ask.return_value = local
                self.assertEqual(Conversation().answer("/reference What is Jupiter?", client), local["answer"])
                client.ask.assert_called_once_with("/reference What is Jupiter?", "local", None)
