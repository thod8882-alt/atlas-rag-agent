"""Public question routing through the synchronous web handler and local command.

Use real public records without an HTTP client, personal library, or model.
"""
from unittest import TestCase
from unittest.mock import patch

from deploy import online
from rag_agent.assistant.commands import command_reply
from rag_agent.retrieval.reference import ReferenceIndex, public_index


class ReferenceIntentTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = {doc["id"]: doc for doc in public_index().docs}

    def setUp(self):
        for name in ("requests.sessions.Session.request", "rag_agent.assistant.gemini.generate",
                     "rag_agent.assistant.gemini.converse", "rag_agent.assistant.commands.load_web_docs"):
            self.enterContext(patch(name, side_effect=AssertionError(name)))

    def ask(self, query, scope=""):
        result = online.ask(online.Ask(question=query, scope=scope))
        self.assertEqual(result["agent"]["model_calls"], 0)
        return result

    def check_evidence(self, result, *ids):
        citations = result["citations"]
        self.assertEqual([doc["id"] for doc in citations], list(ids))
        self.assertEqual(result["sources"], [self.snapshot[key]["url"] for key in ids])
        self.assertEqual(sum(p["retained"] for p in result["agent"]["parts"]), len(ids))
        for citation in citations:
            original = self.snapshot[citation["id"]]
            quote = citation["quote"]
            self.assertTrue(quote.strip())
            self.assertIn(quote, original["text"])
            self.assertIn(quote, result["answer"])
            self.assertEqual(citation, {**original, "quote": quote})

    def test_hanoi_aliases_and_location(self):
        for q in ("where is Hanoi", "Where is Hà Nội located?", "WHERE'S HA NOI?",
                  "Where is Ha-Noi?", "What is Ha\u0300 No\u0323\u0302i?", "Which country is Hanoi in?"):
            with self.subTest(q=q):
                result = self.ask(q)
                self.check_evidence(result, "Q1858")
                self.assertIn("capital of Vietnam", result["answer"])
        self.check_evidence(self.ask("Where is Paris?", "Geography"), "Q90")
        self.check_evidence(self.ask("What is the capital of Việt Nam?"), "Q1858")

    def test_library_search_keeps_scope_and_resolves_accents(self):
        for term in ("Ha Noi", "Hà Nội", "Hanoi"):
            result = online.library(term, "Geography", 0, 5)
            self.assertEqual(result["documents"][0]["id"], "Q1858")
            self.assertEqual(online.library(term, "Technology", 0, 5)["count"], 0)

    def test_learning_request_with_only_a_description(self):
        for q in ("teach me python", "Please teach me about Python programming",
                  "Can you teach me Python (programming language)?", "I want to learn Python"):
            with self.subTest(q=q):
                result = self.ask(q)
                self.check_evidence(result, "Q28865")
                self.assertIn("general-purpose programming language", result["answer"])
                self.assertIn("definition", result["answer"])
                self.assertIn("lesson", result["answer"])
        self.assertNotIn("lesson", self.ask("What is Python?")["answer"])

    def test_server_examples_quote_browser_and_web_passages(self):
        for q in ("teach me about servers", "Teach me about a server", "What is a web server?",
                  "Explain web servers"):
            with self.subTest(q=q):
                result = self.ask(q)
                self.check_evidence(result, "enwiki-33173", "enwiki-33139")
                self.assertIn("web server", result["answer"].lower())
                self.assertIn("browser retrieves", result["answer"])
                self.assertIn("tutorial", result["answer"])
                for doc in result["citations"]:
                    self.assertLess(len(doc["quote"]), len(doc["text"]))
                    self.assertIn("web server", doc["quote"].lower())

    def test_declines_wrong_relation_scope_or_missing_instruction(self):
        for q, scope in [
            ("Where is Python?", ""), ("Where is Hanoi?", "Technology"),
            ("Where is Hanoi airport?", ""), ("Where is Atlantis?", ""),
            ("teach me python", "Geography"), ("teach me about servers", "Space"),
            ("teach me about database servers", ""), ("teach me Python loops", ""),
            ("teach me how to configure a Linux server", ""),
        ]:
            with self.subTest(q=q, scope=scope):
                result = self.ask(q, scope)
                self.assertFalse(result["sources"])
                self.assertFalse(result.get("citations"))
                self.assertEqual(result["agent"]["parts"][0]["steps"][-1], "abstain")
                if q.startswith("teach"):
                    self.assertIn("lesson", result["answer"])

    def test_no_evidence_means_no_answer_even_with_recognized_names(self):
        # A matching label and the word "server" alone cannot establish either relationship.
        rows = [{**self.snapshot["Q1858"], "text": "historic settlement"},
                {**self.snapshot["enwiki-33173"], "text": "A product has the name Web Server."}]
        for q in ("Where is Hanoi?", "teach me about servers", "teach me Python"):
            with self.subTest(q=q):
                result = ReferenceIndex(rows).answer(q)
                self.assertFalse(result["sources"])
                self.assertFalse(result["citations"])
                self.assertEqual(result["agent"]["parts"][0]["retained"], 0)

    def test_local_command_matches_public_handler_and_keeps_attribution(self):
        for query in ("where is Hanoi", "teach me python", "teach me about servers"):
            with self.subTest(query=query):
                public = self.ask(query)
                local = command_reply("/reference " + query, "local")
                self.assertTrue(local["sources"])
                self.assertEqual(local["sources"], public["sources"])
                self.assertEqual(local["citations"], public["citations"])
                self.assertIn(public["answer"], local["answer"])
                for item in local["citations"]:
                    for field in ("source", "url", "license", "license_url"):
                        self.assertIn(item[field], local["answer"])

    def test_mixed_questions_preserve_order_and_game_routing(self):
        result = self.ask("Where is Hà Nội? Teach me Python? How do I craft a bed in Minecraft?")
        self.assertEqual([p["part"] for p in result["agent"]["parts"]], [1, 2, 3])
        self.assertEqual(result["sources"], [self.snapshot["Q1858"]["url"],
                                             self.snapshot["Q28865"]["url"], "Minecraft"])
        self.assertIn("three wool", result["answer"])
        self.assertFalse(self.ask("How do I make a bed in Terraria?")["sources"])
        self.assertIn("Which game", self.ask("How do I craft torches?")["answer"])

    def test_game_name_or_recipe_is_not_location_evidence(self):
        for q, scope in [
            ("Where is Minecraft?", ""), ("Where is Minecraft?", "Minecraft"),
            ("Where is Terraria?", ""), ("Where is Stardew Valley?", ""),
            ("Where is Emberfall?", ""), ("Where is the Tidegate?", ""),
            ("Where's Moonkeep in Emberfall?", "Emberfall"),
            ("Where is the bed in Minecraft?", ""), ("Where are beds in Minecraft?", ""),
            ("Where can I find a bed in Minecraft?", "Minecraft"),
            ("Where do I craft a bed in Minecraft?", ""),
            ("Where can I get a torch in Terraria?", "Terraria"),
            ("Why Minecraft?", ""), ("When is Minecraft?", ""), ("Who is Minecraft?", ""),
            ("What is a bed in Minecraft?", ""),
        ]:
            with self.subTest(q=q, scope=scope):
                result = self.ask(q, scope)
                self.assertEqual(result["sources"], [])
                self.assertFalse(result.get("citations"))
                self.assertNotIn("three wool", result["answer"])
                trace = result["agent"]["parts"][0]
                self.assertEqual(trace["retained"], 0)
                self.assertEqual(trace["steps"][-1], "abstain")

    def test_supported_game_action_location_and_definition(self):
        for q, scope, source, phrase in [
            ("How do I craft a bed in Minecraft?", "", "Minecraft", "three wool"),
            ("How do I craft a bed?", "Minecraft", "Minecraft", "three wool"),
            ("Where can I refill my watering can in Stardew Valley?", "", "Stardew Valley", "pond or river"),
            ("Where do I place a Work Bench in Terraria?", "", "Terraria", "on flat ground"),
            ("Where can I craft a torch in Minecraft?", "", "Minecraft", "inventory crafting grid"),
            ("What is the Tidegate access code?", "", "Emberfall", "CORAL-72"),
        ]:
            with self.subTest(q=q):
                result = self.ask(q, scope)
                self.assertEqual(result["sources"], [source])
                self.assertIn(phrase, result["answer"])
                self.assertIn(result["answer"].removesuffix(f" ({source})"), online.GUIDES[source])
        self.check_evidence(self.ask("What is Minecraft?"), "enwiki-27815578")

    def test_mixed_location_and_recipe_are_graded_separately(self):
        for scope in ("", "Minecraft"):
            with self.subTest(scope=scope):
                result = self.ask("Where is Minecraft? How do I craft a bed in Minecraft?", scope)
                self.assertEqual(result["sources"], ["Minecraft"])
                self.assertEqual([p["retained"] for p in result["agent"]["parts"]], [0, 1])
                self.assertEqual(result["agent"]["parts"][0]["steps"][-1], "abstain")
                self.assertIn("2. To craft a bed", result["answer"])
