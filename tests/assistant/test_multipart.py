"""A message split into parts: one quote can answer several parts, and each quote is shown once."""
import unittest
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document

from rag_agent.assistant import NO_EVIDENCE_EN
from rag_agent.assistant.coordinator import Part, covered, decompose, respond
from rag_agent.ranking.evaluation import quotes
from rag_agent.retrieval import cross_encoder
from rag_agent.retrieval.evidence import Passage

SIZE = "The tokenizer and model total about 586 MB, and the installer checks both against pinned SHA-256 hashes."
FAQ = Document(page_content=f"## How big is the download?\n\n{SIZE}", metadata={"source": "faq.json"})
OTHER = Document(page_content="## How do I stop the server?\n\nPress Ctrl+C in the terminal.",
                 metadata={"source": "help.md"})


class Store:
    """Returns the FAQ for the size question, and an unrelated passage for anything else."""

    def search_with_confidence(self, query: str, k: int = 4) -> tuple[list[Document], float | None]:
        return ([FAQ] if "big" in query or self.same else [OTHER]), 0.9

    def __init__(self, same: bool = False) -> None:
        self.same = same


def score(query: str, texts: list[str]) -> np.ndarray:
    """The size question matches the FAQ. The verify question matches the bare sentence only:
    with the size heading in front, the cross-encoder no longer sees it as an answer."""
    values = []
    for text in texts:
        if "big" in query:
            values.append(0.9 if "hashes" in text else 0.01)
        elif "verify" in query:
            values.append(0.9 if text.startswith("The tokenizer") else 0.01)
        else:
            values.append(0.01)
    return np.asarray(values)


class MultiPartTests(unittest.TestCase):
    def ask(self, question: str, store: Store | None = None) -> dict:
        with patch.object(cross_encoder, "enabled", return_value=True), \
                patch.object(cross_encoder, "threshold", return_value=0.5), \
                patch.object(cross_encoder, "score", side_effect=score):
            return respond(store or Store(), question, offline=True)

    def test_a_part_answered_by_an_earlier_quote_is_not_declined(self) -> None:
        result = self.ask("How big is the download, and how does the installer verify the files?")
        self.assertEqual(result["answer"], f"{SIZE} (faq.json)")
        self.assertIsNotNone(quotes(result["answer"], result["sources"]))
        self.assertEqual(result["checks"]["parts"], 2)

    def test_the_same_quote_for_two_parts_is_shown_once(self) -> None:
        result = self.ask("How big is the download, and how big is the model?", Store(same=True))
        self.assertEqual(result["answer"], f"{SIZE} (faq.json)")

    def test_an_unanswered_part_is_still_declined(self) -> None:
        result = self.ask("How big is the download, and what is the Wi-Fi password?")
        self.assertEqual(result["answer"], f"1. {SIZE} (faq.json)\n\n2. {NO_EVIDENCE_EN}")

    def test_without_the_cross_encoder_every_concept_must_be_in_the_quote(self) -> None:
        shown = [(Part(1, "q1", "q1"), Passage("faq.json", SIZE))]
        with patch.object(cross_encoder, "enabled", return_value=False):
            self.assertTrue(covered(Part(2, "installer hashes", "installer hashes"), shown))
            self.assertFalse(covered(Part(2, "installer signature", "installer signature"), shown))

    def test_a_comma_and_a_yes_no_question_start_a_new_part(self) -> None:
        self.assertEqual(decompose("How many pages can Atlas read, and can it read scanned PDFs?"),
                         ["How many pages can Atlas read", "can it read scanned PDFs"])
        self.assertEqual(decompose("Can Atlas work offline and does it need a key?"),
                         ["Can Atlas work offline and does it need a key"])


if __name__ == "__main__":
    unittest.main()
