from unittest import TestCase

from langchain_core.documents import Document

from rag_agent.ranking.finetuning import Pair, gold_chunks


class GoldLabelsTests(TestCase):
    def setUp(self):
        self.source = "info#2.json"
        self.answer = "One shared answer. " * 6
        self.pair = Pair("Which?", "Item #1\n" + self.answer, self.answer, self.source + "#Item #1")

    def test_repeated_answers_and_preamble_cannot_earn_credit(self):
        chunks = [
            Document(page_content=self.answer, metadata={"source": self.source}),
            Document(page_content=self.answer, metadata={"source": self.source, "entry": self.source + "#Item #2"}),
            Document(page_content=self.answer, metadata={"source": "wrong.json", "entry": self.pair.entry}),
            Document(page_content=self.answer),
            Document(page_content=self.answer[:80], metadata={"source": self.source, "entry": self.pair.entry}),
        ]
        self.assertEqual(gold_chunks(self.pair, chunks), {4})
        self.assertEqual(gold_chunks(self.pair, chunks[:-1]), set())

    def test_legacy_source_only_and_unlabelled_chunks(self):
        chunks = [
            Document(page_content=self.answer, metadata={"source": "other.json"}),
            Document(page_content=self.answer, metadata={"source": self.source}),
            Document(page_content=self.answer),
        ]
        self.assertEqual(gold_chunks(self.pair, chunks), {1})
        self.assertEqual(gold_chunks(self.pair, chunks[-1:]), {0})
