import json
import tempfile
import unittest
from pathlib import Path

import qa_check

FAQ = "Atlas/faq.json"
TEXTS = {FAQ: "# FAQ\n\n## How do I stop it?\n\nPress Ctrl+C in the terminal.\n\n## Size?\n\nAt most 5 MiB.",
         "Other.md": "# Other\n\nPress Ctrl+C in the terminal."}


def item(**extra):
    base = {"id": "a", "question": "how to stop", "answerable": True,
            "parts": [{"any_of": [{"source": FAQ, "entry": "How do I stop it?", "contains": "press ctrl+c"}]}]}
    return {**base, **extra}


class ScoringTests(unittest.TestCase):
    def test_expected_answer_needs_quote_citing_gold_source(self):
        good = {"answer": "Press Ctrl+C in the terminal. (Atlas/faq.json)", "sources": [FAQ]}
        wrong_source = {"answer": "Press Ctrl+C in the terminal. (Other.md)", "sources": ["Other.md"]}
        self.assertEqual(qa_check.score_answerable(item(), good, TEXTS),
                         {"answered": True, "right_source": True, "faithful": True,
                          "unreadable": False, "expected_answer": True})
        row = qa_check.score_answerable(item(), wrong_source, TEXTS)
        self.assertTrue(row["faithful"])
        self.assertFalse(row["right_source"])
        self.assertFalse(row["expected_answer"])

    def test_unfaithful_quote_never_counts_as_expected(self):
        made_up = {"answer": "Press Ctrl+C twice. (Atlas/faq.json)", "sources": [FAQ]}
        row = qa_check.score_answerable(item(parts=[{"any_of": [
            {"source": FAQ, "entry": "How do I stop it?", "contains": "press ctrl+c"}]}]), made_up, TEXTS)
        self.assertFalse(row["faithful"])
        self.assertFalse(row["expected_answer"])

    def test_every_part_must_be_met(self):
        two = item(parts=[{"any_of": [{"source": FAQ, "entry": "How do I stop it?", "contains": "Ctrl+C"}]},
                          {"any_of": [{"source": FAQ, "entry": "Size?", "contains": "5 MiB"}]}])
        one = {"answer": "Press Ctrl+C in the terminal. (Atlas/faq.json)", "sources": [FAQ]}
        both = {"answer": "Press Ctrl+C in the terminal. (Atlas/faq.json)\n\nAt most 5 MiB. (Atlas/faq.json)",
                "sources": [FAQ]}
        self.assertFalse(qa_check.score_answerable(two, one, TEXTS)["expected_answer"])
        self.assertTrue(qa_check.score_answerable(two, both, TEXTS)["expected_answer"])

    def test_refusal_is_not_answered(self):
        result = {"answer": "I couldn't verify this from the selected documents.", "sources": []}
        row = qa_check.score_answerable(item(), result, TEXTS)
        self.assertFalse(row["answered"])
        self.assertFalse(row["expected_answer"])

    def test_stale_labels_and_usable(self):
        stale = item(parts=[{"any_of": [{"source": FAQ, "entry": "How do I stop it?", "contains": "gone text"},
                                        {"source": FAQ, "entry": "How do I stop it?", "contains": "Ctrl+C"}]}])
        self.assertEqual(list(qa_check.stale_labels([stale], TEXTS)), ["a"])
        self.assertTrue(qa_check.usable(stale, TEXTS))  # One alternative still holds.
        missing = item(parts=[{"any_of": [{"source": "Gone.md", "entry": "x", "contains": "y"}]}])
        self.assertFalse(qa_check.usable(missing, TEXTS))

    def test_split_of(self):
        entry = f"{FAQ}#How do I stop it?"
        self.assertEqual(qa_check.split_of(item(), {entry}, set()), "entry-in-training-split")
        self.assertEqual(qa_check.split_of(item(), set(), {entry}), "entry-held-out")
        self.assertEqual(qa_check.split_of(item(), set(), set()), "entry-never-trained")

    def test_summary_faithfulness_counts_answered_only(self):
        rows = [{"answerable": True, "answered": True, "right_source": True, "faithful": True,
                 "expected_answer": True, "ms": 10.0},
                {"answerable": True, "answered": False, "right_source": False, "faithful": False,
                 "expected_answer": False, "ms": 20.0},
                {"answerable": False, "declined": True, "ms": 30.0}]
        summary = qa_check.summarize(rows)
        self.assertEqual(summary["faithful"], 1.0)
        self.assertEqual(summary["expected_answer"], 0.5)
        self.assertEqual(summary["declined_unanswerable"], 1.0)

    def test_load_set_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "set.json"
            path.write_text(json.dumps({"items": [{"id": "x", "question": "q", "answerable": True, "parts": []}]}),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                qa_check.load_set(path)
            path.write_text(json.dumps({"items": [item(), item()]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                qa_check.load_set(path)

    def test_compare_pairs_rows_by_id_and_sets_aside_exposed_ids(self):
        def report(expected, declined, sha="s"):
            rows = [{"id": f"p{i}", "answerable": True, "expected_answer": e, "right_source": e, "answered": True}
                    for i, e in enumerate(expected)]
            rows += [{"id": f"n{i}", "answerable": False, "declined": d} for i, d in enumerate(declined)]
            return {"test_set_sha256": sha, "rows": rows}

        first = report([1] * 10, [0] * 8)
        second = report([1] * 10, [1] * 8)
        second["rows"].reverse()   # pairing is by id, not by position
        result = qa_check.compare_reports(first, second)
        declined = result["metrics"]["declined"]
        self.assertEqual((declined["questions"], declined["first"], declined["second"]), (8, 0.0, 1.0))
        self.assertAlmostEqual(declined["mcnemar_p"], 2 / 2 ** 8, places=4)
        self.assertEqual(declined["decision"], "better")
        self.assertEqual(len(declined["only_second"]), 8)
        self.assertEqual(result["metrics"]["expected_answer"]["mcnemar_p"], 1.0)
        trimmed = qa_check.compare_reports(first, second, {"n0", "n1", "n2"})
        self.assertEqual(trimmed["metrics"]["declined"]["questions"], 5)
        with self.assertRaises(ValueError):
            qa_check.compare_reports(first, report([1] * 10, [1] * 8, sha="other"))

    def test_exposed_ids_file(self):
        ids = qa_check.exposed_ids(qa_check.ROOT / "evals" / "test-v2-exposed.json")
        self.assertEqual(len(ids), 26)
        self.assertLessEqual(ids, {i["id"] for i in qa_check.load_set()})

    def test_shipped_set_is_valid_and_outside_library(self):
        items = qa_check.load_set()
        self.assertGreaterEqual(len(items), 60)
        self.assertGreaterEqual(sum(not i["answerable"] for i in items), 15)
        self.assertNotIn("data", qa_check.TEST_SET.relative_to(qa_check.ROOT).parts)


if __name__ == "__main__":
    unittest.main()
