from unittest import TestCase

from langchain_core.documents import Document

from rag_agent.ranking.finetuning import build_pairs, gold_chunks, split_pairs
from rag_agent.retrieval.indexing import split_docs


class EntryChunkTests(TestCase):
    def test_training_and_held_out_entries_have_disjoint_positive_passages(self) -> None:
        text = "# Help\n\n" + "".join(f"## Question {i}?\n\nAnswer {i}.\n\n" for i in range(6))
        doc = Document(page_content=text, metadata={"source": "help.json", "kind": "FAQ"})
        train, held = split_pairs(build_pairs([doc]))
        chunks = split_docs([doc])
        self.assertEqual(chunks[0].page_content, "# Help")
        self.assertEqual(chunks[0].metadata, doc.metadata)
        for pair in train + held:
            positives = gold_chunks(pair, chunks)
            self.assertEqual(len(positives), 1)
            self.assertEqual(chunks[next(iter(positives))].metadata["entry"], pair.entry)
        train_ids = set().union(*(gold_chunks(pair, chunks) for pair in train))
        held_ids = set().union(*(gold_chunks(pair, chunks) for pair in held))
        self.assertTrue(train_ids.isdisjoint(held_ids))

    def test_long_entries_keep_their_identity_across_chunks(self) -> None:
        text = "## North\n\n" + "Long description. " * 150 + "\n\n## South\n\nShort description."
        for kind in ("Records", "Glossary"):
            doc = Document(page_content=text, metadata={"source": "places.json", "kind": kind})
            chunks = split_docs([doc])
            self.assertGreater(len(chunks), 2)
            self.assertEqual({c.metadata["entry"] for c in chunks[:-1]}, {"places.json#North"})
            self.assertEqual(chunks[-1].metadata["entry"], "places.json#South")

    def test_regular_markdown_keeps_neighboring_headings(self) -> None:
        text = "## North\n\nAbove\n\n## South\n\nBelow"
        doc = Document(page_content=text, metadata={"source": "places.md", "kind": "Markdown"})
        self.assertEqual(split_docs([doc]), [doc])
