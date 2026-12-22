"""Keep regression and independently authored document scores comparable."""

import unittest

from atlas_cloud.benchmark import parse_fixture, scores_by_language


class FixtureTests(unittest.TestCase):
    def test_unusable_labels_stop_the_run(self):
        for source, span in [("two.txt", "three"), ("one.txt", "four"), (None, "three"), ("one.txt", "")]:
            with self.subTest(source=source, span=span), self.assertRaises(ValueError):
                parse_fixture(
                    {
                        "documents": {"one.txt": "one two three"},
                        "cases": [dict(lang="en", question="Which?", source=source, evidence=span)],
                    }
                )

    def test_evidence_and_refusals_have_separate_denominators(self):
        questions, langs = parse_fixture(
            {
                "documents": {"one.txt": "one two three"},
                "cases": [
                    dict(lang="en", question="Which?", source="one.txt", evidence="two"),
                    dict(lang="vi", question="Ai?", source=None, evidence=None),
                    dict(lang="vi", question="Ở đâu?", source=None, evidence=None),
                ],
            }
        )
        stats = scores_by_language(questions, langs, [True, True, False])
        self.assertEqual(stats["en"]["expected"]["rate"], 1.0)
        self.assertIsNone(stats["en"]["refused"]["rate"])
        self.assertEqual(stats["vi"]["refused"]["rate"], 0.5)
