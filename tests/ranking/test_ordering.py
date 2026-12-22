"""Synthetic passage lists only. No model, corpus or saved examples."""
import json
import random
import unittest
from collections import Counter

from rag_agent.llm.local import Example
from rag_agent.llm.ordering import ordered_training, rotated


def example(n: int, row: int, *, negative: bool = False) -> Example:
    texts = [f"Nguồn {row}.{i}\nGiá {i} đồng." for i in range(n)]
    parts = [{"part": 3, "question": f"Giá mã {row}?", "passages": texts}]
    index = row % n
    targets = [] if negative else [{"part": 3, "passage": index, "quote": f"Giá {index} đồng."}]
    return Example("Select quotes.", json.dumps(parts, ensure_ascii=False), json.dumps(targets, ensure_ascii=False))


class OrderingTests(unittest.TestCase):
    def test_balances_each_size_and_preserves_every_input(self) -> None:
        rows = [example(n, i) for i in range(29) for n in range(1, 7)]
        result = ordered_training(rows, 42)
        counts = {n: Counter() for n in range(1, 7)}
        for original, moved in zip(rows, result, strict=True):
            before, after = json.loads(original.user)[0], json.loads(moved.user)[0]
            old, new = json.loads(original.target)[0], json.loads(moved.target)[0]
            self.assertEqual(original.system, moved.system)
            self.assertEqual(before["question"], after["question"])
            self.assertCountEqual(before["passages"], after["passages"])
            self.assertEqual(new, {**old, "passage": new["passage"]})
            self.assertEqual(before["passages"][old["passage"]], after["passages"][new["passage"]])
            counts[len(after["passages"])][new["passage"]] += 1
        self.assertEqual(counts[1], {0: 29})
        for n in range(2, 7):
            ends = [counts[n][0], counts[n][n - 1]]
            middle = [counts[n][i] for i in range(1, n - 1)]
            if middle:
                self.assertLessEqual(max(middle) - min(middle), 1)
                ends.append(sum(middle))
            self.assertLessEqual(max(ends) - min(ends), 1)

    def test_seeded_shuffle_changes_distractors_and_negative_lists(self) -> None:
        rows = [example(5, 0), example(5, 1, negative=True)] * 12
        state = random.getstate()
        moved = ordered_training(rows, 7)
        self.assertEqual(state, random.getstate())
        self.assertEqual(moved, ordered_training(rows, 7))
        self.assertNotEqual(moved, ordered_training(rows, 9))
        for offset in (0, 1):
            originals = json.loads(rows[offset].user)[0]["passages"]
            orders = set()
            for item in moved[offset::2]:
                candidates = json.loads(item.user)[0]["passages"]
                self.assertCountEqual(candidates, originals)
                if offset:
                    self.assertEqual(json.loads(item.target), [])
                else:
                    candidates.remove(originals[0])
                orders.add(tuple(candidates))
            self.assertGreater(len(orders), 1)

    def test_multiple_parts_and_duplicate_passages_keep_distinct_indices(self) -> None:
        parts = [{"part": 7, "question": "Which?", "passages": ["A", "B", "A"]},
                 {"part": 2, "question": "Where?", "passages": ["C", "D"]}]
        targets = [{"part": 7, "passage": 0, "quote": "A"}, {"part": 2, "passage": 1, "quote": "D"},
                   {"part": 7, "passage": 2, "quote": "A"}]
        row = Example("Read.", json.dumps(parts), json.dumps(targets))
        rotation = rotated(row)
        self.assertEqual([t["passage"] for t in json.loads(rotation.target)], [2, 0, 1])
        for item in [rotation, *ordered_training([row] * 6, 33)]:
            texts = {p["part"]: p["passages"] for p in json.loads(item.user)}
            labels = json.loads(item.target)
            self.assertNotEqual(labels[0]["passage"], labels[2]["passage"])
            for before, after in zip(targets, labels, strict=True):
                self.assertEqual(texts[before["part"]][after["passage"]], before["quote"])
                self.assertEqual(after, {**before, "passage": after["passage"]})
