"""Synthetic, offline regression cases for agentic retrieval."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from langchain_core.documents import Document

from rag_agent.assistant.chat import answer_question
from rag_agent.assistant.coordinator import respond
from rag_agent.retrieval.context import child_size, segment
from rag_agent.retrieval.evidence import Passage, verify_quote
from rag_agent.retrieval.facets import parse_scope
from rag_agent.retrieval.hierarchy import hierarchy
from rag_agent.retrieval.indexing import agent_chunks, build_vector_store
from rag_agent.retrieval.library import Library


def page(body):
    return Document(page_content=body, metadata={"source": "game.md"})


class RetrievalTechniques(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ANSWER_LLM": "off", "EMBEDDING_MODEL": "local-tfidf",
                                                 "ATLAS_CROSS_ENCODER": "false"}, clear=True))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected HTTP")))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.library = Library(self.root / "library.db", self.root)

    def test_question_index_never_supplies_a_quote(self):
        text = "## Storm Lantern\n\nThe Storm Lantern requires three moonstones and one copper wire."
        with patch.dict(os.environ, {"ATLAS_QUESTION_INDEX": "1", "ATLAS_PROPOSITIONS": "1"}):
            index = build_vector_store(agent_chunks([page(text)], "local-tfidf"), agentic=True)
        q = "What does the Storm Lantern require?"
        hits, _ = index.search(q, 6)
        self.assertTrue(any(h.metadata.get("_question") and h.page_content == q for h in hits))
        self.assertEqual(index.open_parents(hits, set())[0].page_content, text)
        self.assertIsNone(verify_quote(q, [Passage("game.md", text)], 0, q))
        result = respond(index, q, offline=True)
        self.assertIn("question_index", result["agent"]["parts"][0]["steps"])
        self.assertEqual(result["answer"], text.split("\n\n")[1] + " (game.md)")

    def test_heading_survives_parent_boundaries_and_propositions_stay_separate(self):
        article = "## Archive\n\n" + ("Books are stored in boxes. " * 120) + "\n\nThe access code is LUNA-53."
        for model in ("local-tfidf", "local-advanced"):
            parents, children = hierarchy(agent_chunks([page(article)], model), propositions=True)
            self.assertGreater(len(parents), 1)
            self.assertEqual(parents[-1].metadata["_heading"], "Archive")
            self.assertEqual(children[-1].page_content, "Archive\nThe access code is LUNA-53.")
            self.assertNotIn("Archive", parents[-1].page_content)

    def test_heading_supports_implicit_subject_in_end_to_end_answer(self):
        text = "## Moonkeep\nThe access code is MOSS-19.\n\n## Tidegate\nThe access code is CORAL-72."
        index = build_vector_store(agent_chunks([page(text)], "local-tfidf"), agentic=True)
        answer = respond(index, "What is the Moonkeep access code?", offline=True)
        self.assertEqual(answer["answer"], "The access code is MOSS-19. (game.md)")

    def test_segments_are_contiguous_and_preserve_repeated_subjects(self):
        before = "A landscape drawing hangs on the wall. " * 9
        after = "The grass in the field is green. " * 9
        body = before + "Moonkeep opens at 08:00. Bring identification. Moonkeep closes at 18:00. " + after
        passage = Passage("guide", body, "Gates")
        window = segment("When does Moonkeep open?", passage)
        self.assertIn(window.text, body)
        self.assertLess(len(window.text), len(body))
        self.assertIn("18:00", window.text)
        self.assertIn("08:00", window.text)
        self.assertEqual(window.heading, "Gates")

    def test_diversity_gives_a_second_recipe_a_slot_over_a_duplicate(self):
        from rag_agent.retrieval.reranking import rerank
        first = "The Storm Lantern requires three moonstones."
        other = "The Storm Lantern blueprint drops from the keeper."
        docs = [Document(page_content=text, metadata={"source": f"guide{i}.md"})
                for i, text in enumerate([first, first, other])]
        q = "What does the Storm Lantern require?"
        self.assertEqual(rerank(q, docs, 2), docs[:2])
        with patch.dict(os.environ, {"ATLAS_DARTBOARD": "1"}):
            self.assertEqual(rerank(q, docs, 2), [docs[0], docs[2]])
            self.assertEqual(rerank(q, docs, 1), [docs[0]])

    def test_child_budget_is_bounded(self):
        with patch.dict(os.environ, {"ATLAS_CHILD_CHARS": "120"}):
            _, children = hierarchy([page("The river is cold. " * 30)])
            self.assertTrue(all(len(child.page_content) <= 120 for child in children))
        for value in ("0", "119", "801", "many"):
            with patch.dict(os.environ, {"ATLAS_CHILD_CHARS": value}), self.assertRaises(ValueError):
                child_size()

    def test_exact_filter_intersection_excludes_other_games_and_provider(self):
        games = self.root / "Game guides"
        games.mkdir()
        (games / "gate.md").write_text("The Tidegate access code is CORAL-72.")
        (games / "old.txt").write_text("The Tidegate access code is WRONG-33.")
        (self.root / "other.md").write_text("The Tidegate access code is BAD-33.")
        q = '/find folder="Game guides" type=md :: What is the Tidegate access code?'
        with patch.dict(os.environ, {"ANSWER_LLM": "gemini", "GEMINI_API_KEY": "dummy"}), \
                patch("rag_agent.assistant.gemini.generate", side_effect=AssertionError("model")):
            result = answer_question(self.library, q, "local")
        self.assertEqual(result["sources"], ["Game guides/gate.md"])
        self.assertIn("CORAL-72", result["answer"])
        self.assertEqual(result["agent"]["parts"][0]["steps"][0], "scope")
        with self.assertRaisesRegex(ValueError, "No searchable"):
            answer_question(self.library, q.replace("type=md", "type=pdf"), "local")
        with self.assertRaisesRegex(ValueError, "My files"):
            answer_question(self.library, q, "web")

    def test_bad_filters_fail_closed(self):
        for pattern in ["folder=../data", "file=/absolute", "type=md type=pdf", "path=all", "", 'file="oops']:
            with self.subTest(pattern=pattern), self.assertRaises(ValueError):
                parse_scope(pattern + " :: How do I craft a bed?")
