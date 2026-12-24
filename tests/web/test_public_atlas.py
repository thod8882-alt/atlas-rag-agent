"""Behavior of the public deployment using only its bundled guides."""
import os
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from deploy import online


class PublicAtlasTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch("rag_agent.assistant.gemini.generate", side_effect=AssertionError("model")))
        self.enterContext(patch.object(online, "_counts", {}))
        self.client = self.enterContext(TestClient(online.app))

    def ask(self, question, **options):
        response = self.client.post("/api/ask", json={"question": question, **options})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["agent"]["model_calls"], 0)
        return data

    def test_only_reviewed_resources_are_reachable(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        health = self.client.get("/api/health").json()
        self.assertFalse(health["external_models"])
        self.assertEqual(len(health["guides"]), 4)
        for url in ("/.env", "/app.py", "/api/state", "/api/documents", "/docs", "/openapi.json"):
            self.assertEqual(self.client.get(url).status_code, 404)
        for payload, status in [
            ({"question": "/find file=inventory.csv :: Torch"}, 400),
            ({"question": "Torch", "scope": "../folder"}, 400),
            ({"question": "Torch", "source": "local"}, 422),
            ({"question": "a" * 751}, 422),
            ({"question": "a" * 25000}, 413),
        ]:
            self.assertEqual(self.client.post("/api/ask", json=payload).status_code, status)

    def test_multiple_games_and_scoped_abstention(self):
        for q in ("How do I craft a bed in Terraria?", "How do I make a furnace in Terraria?",
                  "How do I craft a diamond sword in Minecraft?", "Where is Atlantis?"):
            with self.subTest(q=q):
                answer = self.ask(q)
                self.assertFalse(answer["sources"])
                self.assertIn("abstain", answer["agent"]["parts"][0]["steps"])
        self.assertFalse(self.ask("How do I craft a bed in Minecraft?", scope="Terraria")["sources"])
        answer = self.ask("How do I craft a bed in Minecraft? When does Tidegate open in Emberfall?")
        self.assertEqual(answer["sources"], ["Minecraft", "Emberfall"])
        self.assertIn("three wool", answer["answer"])
        self.assertIn("10:00", answer["answer"])
        self.assertEqual([i["part"] for i in answer["agent"]["parts"]], [1, 2])

    def test_ambiguity_is_resolved_in_supplied_history_only(self):
        q = "How do I craft torches?"
        first = self.ask(q)
        self.assertIn("Which game", first["answer"])
        self.assertFalse(first["sources"])
        for game, material in [("Minecraft", "coal"), ("Terraria", "Gel")]:
            second = self.ask(game, history=[{"question": q, "answer": first["answer"]}])
            self.assertEqual(second["sources"], [game])
            self.assertIn(material, second["answer"])
        self.assertEqual(self.ask(q), first)

    def test_named_locations_and_verbatim_citations(self):
        for game, q, expected in [
            ("Minecraft", "How do I craft a bed in Minecraft?", "three wool"),
            ("Emberfall", "What is the Moonkeep access code in Emberfall?", "MOSS-19"),
            ("Stardew Valley", "How long do parsnips take to grow?", "four days"),
            ("Terraria", "How do I craft torches in Terraria?", "Gel"),
        ]:
            with self.subTest(game=game):
                result = self.ask(q)
                self.assertEqual(result["sources"], [game])
                self.assertIn(expected, result["answer"])
                self.assertIn(result["answer"].removesuffix(f" ({game})"), online.GUIDES[game])
                self.assertIn("verify", result["agent"]["parts"][0]["steps"])

    def test_warm_instance_limit(self):
        from starlette.requests import Request
        request = Request({"type": "http", "headers": []})
        with patch.object(online.time, "monotonic", return_value=1200):
            for _ in range(30):
                self.assertTrue(online.allowed(request))
            self.assertFalse(online.allowed(request))
