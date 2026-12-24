"""Game-specific verification in the public runtime without optional model weights."""
import os
from unittest import TestCase
from unittest.mock import patch

from deploy.online import GUIDES, guide_index
from rag_agent.assistant import NO_EVIDENCE_EN
from rag_agent.assistant.coordinator import respond
from rag_agent.retrieval.game_checks import check_game_answer


class GameChecks(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ATLAS_CROSS_ENCODER": "false"}, clear=True))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("network")))

    def ask(self, question, scope):
        raw = respond(guide_index(scope), question, history=[], offline=True)
        return check_game_answer(question, raw)

    def test_rejects_related_words_wrong_items_and_recipes(self):
        for scope, q in [
            ("Terraria", "How do I make a bed?"),
            ("Terraria", "How do I craft a sword?"),
            ("Terraria", "How do I craft a bow?"),  # Arrows for a bow are a different output.
            ("Terraria", "How do I craft wood?"),  # Wood is only an ingredient.
            ("Terraria", "How do I make a campfire?"),  # Described, no recipe.
            ("Minecraft", "How do I craft a diamond pickaxe?"),
            ("Minecraft", "How do I make wool?"),
            ("Terraria", "How do I get wood?"),
            ("Minecraft", "Where do I get silver wool?"),
            ("Stardew Valley", "How do I make a basic sprinkler?"),
            ("Emberfall", "How do I get the Moon Lantern blueprint?"),
        ]:
            with self.subTest(question=q):
                answer = self.ask(q, scope)
                self.assertEqual(answer["answer"], NO_EVIDENCE_EN)
                self.assertEqual(answer["sources"], [])
                self.assertEqual(answer["agent"]["parts"][0]["steps"][-1], "abstain")

    def test_verbatim_supported_recipes_and_non_recipe_actions(self):
        for scope, q, expected in [
            ("Terraria", "How do I make a torch?", "one Gel"),
            ("Terraria", "How do I build an NPC house?", "enclose a room"),
            ("Terraria", "How do I make sure my NPC can move in?", "solid block"),
            ("Minecraft", "What is the recipe for a furnace?", "eight cobblestone"),
            ("Minecraft", "How do I make a crafting table?", "four slots"),
            ("Minecraft", "How do I make a bed?", "three wool"),
            ("Stardew Valley", "Do I need to water plants in the rain?", "outdoor crops"),
            ("Emberfall", "What do I need to build a Storm Lantern?", "moonstones"),
        ]:
            with self.subTest(question=q):
                answer = self.ask(q, scope)
                self.assertEqual(answer["sources"], [scope])
                self.assertIn(expected, answer["answer"])
                self.assertIn(answer["answer"].removesuffix(f" ({scope})"), GUIDES[scope])

    def test_followup_and_same_source_partial_results(self):
        result = self.ask("How do I craft arrows? How do I make a bed?", "Terraria")
        self.assertEqual(result["sources"], ["Terraria"])
        self.assertIn("1. To craft arrows", result["answer"])
        self.assertIn("2. " + NO_EVIDENCE_EN, result["answer"])
        result = self.ask("What is the code for Tidegate? When does it open?", "Emberfall")
        self.assertIn("CORAL-72", result["answer"])
        self.assertIn("10:00", result["answer"])

    def test_unsupported_quote_does_not_keep_its_citation_or_mutate_input(self):
        answer = {"answer": "To craft a wooden shield, combine iron and wood. (Guide)",
                  "sources": ["Guide"], "agent": {"parts": [{"part": 1, "steps": ["verify"]}]}}
        filtered = check_game_answer("How do I craft an iron shield?", answer)
        self.assertFalse(filtered["sources"])
        self.assertEqual(answer["sources"], ["Guide"])
