from unittest import TestCase

from check_retrieval import dataset
from rag_agent.ranking.finetuning import Pair, gold_chunks


class RetrievalChallengeTests(TestCase):
    def test_shared_aliases_and_equivalent_question_variants_stay_out_of_training(self):
        from check_retrieval import training_pairs

        pairs = [Pair(query, "Entry", "Answer", key) for key, query in (
            ("a", "Definition of the archive?"), ("a", "Shared alias?"),
            ("b", " SHARED   alias！"), ("b", "Other alias"),
            ("c", "Other alias?"), ("d", "Unrelated question?"))]
        challenge = [Pair("What does archive mean?", "Entry", "Answer", "a")]
        self.assertEqual(training_pairs(pairs, challenge), [pairs[-1]])

    def test_held_out_answers_do_not_supply_training_labels(self):
        chunks, train, test = dataset()
        self.assertEqual(len(test), 12)
        self.assertTrue({p.entry for p in train}.isdisjoint(p.entry for p in test))
        self.assertTrue({p.query for p in train}.isdisjoint(p.query for p in test))
        training = {i for pair in train for i in gold_chunks(pair, chunks)}
        for pair in test:
            matches = gold_chunks(pair, chunks)
            self.assertEqual(len(matches), 1)
            self.assertTrue(matches.isdisjoint(training))
        self.assertTrue(any(p.query.startswith("Độ đo nào") for p in train))
