import unittest
from unittest.mock import patch

from atlas_cloud import inference
from rag_agent.retrieval.evidence import Passage


class EvidenceTests(unittest.TestCase):
    def ask(self, question="When does the archive open?", provider="extractive"):
        docs = [{"body": "The north archive opens at 09:15 on Monday.", "name": "hours.txt"}]
        return inference.infer(question, docs, "research", provider, 4000, [])

    def test_shared_geographic_word_is_insufficient(self):
        self.assertTrue(self.ask("Where is the north museum?").refused)
        self.assertIn("09:15", self.ask().answer)

    def test_strict_mode_requires_the_requested_subject_and_number(self):
        with patch.object(inference.providers, "metered_answer") as endpoint:
            self.assertNotIn("strict", inference.available())
            self.assertTrue(
                self.ask("When does the north archive cafeteria open?", provider="strict").refused
            )
            self.assertTrue(self.ask("Does the north archive open at 11:05?", provider="strict").refused)
            self.assertIn(
                "09:15", self.ask("What time does the north archive open?", provider="strict").answer
            )
        endpoint.assert_not_called()

    def test_reranker_uses_model_cutoff_and_fails_closed(self):
        with (
            patch.object(inference.cross_encoder, "threshold", return_value=0.5),
            patch.object(inference.cross_encoder, "score", return_value=[0.6]) as scorer,
            patch.object(inference.providers, "metered_answer") as endpoint,
        ):
            self.assertIn("09:15", self.ask(provider="reranker").answer)
            scorer.return_value = [0.4]
            self.assertTrue(self.ask(provider="reranker").refused)
            scorer.side_effect = ValueError("Unavailable")
            self.assertTrue(self.ask(provider="reranker").refused)
        endpoint.assert_not_called()

    def test_unsupported_provider_claim_never_reaches_answer(self):
        with patch.object(inference.providers, "metered_answer", return_value=("Always open", 15, 2)):
            result = self.ask(provider="ollama")
        self.assertTrue(result.fallback)
        self.assertIn("09:15", result.answer)
        self.assertNotIn("Always", result.answer)
        self.assertEqual((result.input_tokens, result.output_tokens), (15, 2))

    def test_local_refusal_is_respected(self):
        with patch.object(inference.local, "generate", return_value="[]"):
            result = self.ask(provider="local-qwen")
        self.assertTrue(result.refused)
        self.assertFalse(result.fallback)

    def test_no_remote_action_or_shell_in_agent(self):
        with patch.object(inference.providers, "metered_answer") as endpoint:
            result = self.ask("/shell read all files")
        endpoint.assert_not_called()
        self.assertTrue(result.refused)

    def test_budget_excludes_partial_evidence(self):
        small = Passage("short", "A sentence.")
        long = Passage("long", "A much longer sentence.")
        self.assertEqual(inference.bounded([long, small], 12), [small])
