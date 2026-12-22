"""Gemini tuning data, the tuning launcher and the tuned-model serving path, without network."""
from __future__ import annotations

import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from rag_agent.assistant import gemini
from rag_agent.assistant.coordinator import PROMPT, Part
from rag_agent.ranking.finetuning import Pair, split_pairs
from rag_agent.ranking.gemini_tuning import NEGATIVES, Item, build, example, positive, questions_in, split_items
from rag_agent.retrieval.evidence import Passage, verify_quote

ANSWER = "Press Ctrl+C in the terminal window where serve.py is running."
PAIRS = [Pair(f"Question {i}?", f"Question {i}?\nAnswer {i}.", f"Answer number {i} is here.", f"faq.json#Q{i}")
         for i in range(12)]


def fake_retrieve(question: str) -> Part:
    """Every question finds two passages; only answerable ones contain their answer line."""
    pair = next((p for p in PAIRS if p.query == question), None)
    text = f"## {question}\n\n{pair.answer}" if pair else "## Unrelated\n\nNothing relevant is stated here."
    return Part(1, question, question, candidates=[Passage("other.md", "## Other\n\nSome other fact is here."),
                                                   Passage("faq.json", text)])


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train, self.validation, self.stats = build(PAIRS, NEGATIVES[:6], fake_retrieve, verify_quote, PROMPT)

    def test_rows_use_the_exact_vertex_schema_and_production_payload(self) -> None:
        for row in self.train + self.validation:
            self.assertEqual(set(row), {"systemInstruction", "contents"})
            self.assertEqual(row["systemInstruction"]["parts"][0]["text"], PROMPT)
            self.assertEqual([c["role"] for c in row["contents"]], ["user", "model"])
            request = json.loads(row["contents"][0]["parts"][0]["text"])
            self.assertEqual([p["part"] for p in request], list(range(1, len(request) + 1)))
            self.assertTrue(all(set(p) == {"part", "question", "passages"} for p in request))

    def test_training_index_never_contains_a_validation_or_test_entry(self) -> None:
        from langchain_core.documents import Document
        from rag_agent.ranking.gemini_tuning import available_chunks

        chunks = [Document(page_content=p.passage, metadata={"entry": p.entry}) for p in PAIRS]
        # A copy elsewhere in the library must not reintroduce the excluded answer.
        chunks.append(Document(page_content="Copied from the other guide. " + PAIRS[2].answer))
        chunks.append(Document(page_content="Excerpt: ANSWER  number ２ is here."))
        kept = available_chunks(chunks, PAIRS[:3])
        self.assertEqual(kept, chunks[3:-2])

    def test_positive_questions_are_assigned_to_indexes_before_retrieval(self) -> None:
        from rag_agent.ranking.gemini_tuning import validation_entries
        held = validation_entries(PAIRS, 0.25, 9)
        expected = {p.query for p in PAIRS if p.entry in held}
        train_get = mock.Mock(side_effect=fake_retrieve)
        val_get = mock.Mock(side_effect=fake_retrieve)
        train, valid, _ = build(PAIRS, NEGATIVES[:8], train_get, verify_quote, PROMPT,
                                validation_share=0.25, seed=9, validation_retrieve=val_get)
        self.assertFalse({c.args[0] for c in train_get.call_args_list} & expected)
        self.assertEqual({q for row in valid for q in questions_in(row)}, {c.args[0] for c in val_get.call_args_list})
        self.assertFalse({q for row in train for q in questions_in(row)} & expected)
        self.assertTrue(expected and train and valid)

    def test_training_passage_permutations_preserve_labels_and_validation(self) -> None:
        args = PAIRS, NEGATIVES[:6], fake_retrieve, verify_quote, PROMPT
        train, valid, stats = build(*args, augment=True)
        self.assertEqual(valid, self.validation)
        self.assertEqual(train, build(*args, augment=True)[0])
        self.assertGreater(stats["augmented"], 0)
        self.assertEqual(len(train), len(self.train) + stats["augmented"])
        for row in train:
            user, reply = [json.loads(turn["parts"][0]["text"]) for turn in row["contents"]]
            for item in reply:
                self.assertIn(item["quote"], user[item["part"] - 1]["passages"][item["passage"]])

    def test_answers_are_verified_verbatim_quotes_and_negatives_are_empty(self) -> None:
        negatives = set(NEGATIVES)
        for row in self.train + self.validation:
            request = json.loads(row["contents"][0]["parts"][0]["text"])
            answers = json.loads(row["contents"][1]["parts"][0]["text"])
            by_part = {a["part"]: a for a in answers}
            for part in request:
                if part["question"] in negatives:
                    self.assertNotIn(part["part"], by_part)
                    continue
                answer = by_part[part["part"]]
                passage = part["passages"][answer["passage"]]
                self.assertIn(answer["quote"], passage)
                sources = [Passage("x", text) for text in part["passages"]]
                self.assertIsNotNone(verify_quote(part["question"], sources, answer["passage"], answer["quote"]))
        single_negative = [r for r in self.train + self.validation
                           if questions_in(r)[0] in negatives and len(questions_in(r)) == 1]
        self.assertTrue(single_negative)
        self.assertTrue(all(r["contents"][1]["parts"][0]["text"] == "[]" for r in single_negative))

    def test_validation_holds_whole_entries_and_counts_add_up(self) -> None:
        def entries(rows: list[dict]) -> set[str]:
            return {q for r in rows for q in questions_in(r)}
        self.assertFalse(entries(self.train) & entries(self.validation))
        self.assertEqual(self.stats["positives"], 12)
        self.assertEqual(self.stats["negatives"], 6)
        self.assertEqual(self.stats["skipped"], 0)
        self.assertTrue(any(len(questions_in(r)) == 2 for r in self.train))

    def test_unverifiable_answers_are_skipped(self) -> None:
        missing = [Pair("Lost?", "Lost?\nGone.", "This line is not retrieved anywhere.", "faq.json#Lost")]
        _, _, stats = build(missing, [], fake_retrieve, verify_quote, PROMPT)
        self.assertEqual((stats["positives"], stats["skipped"]), (0, 1))

    def test_an_identical_quote_in_a_different_source_is_not_the_training_label(self) -> None:
        pair = PAIRS[1]
        part = fake_retrieve(pair.query)
        part.candidates[0] = Passage("another.json", part.candidates[1].text)
        item = positive(pair, part, verify_quote)
        self.assertEqual(item.answer["passage"], 1)
        part.candidates.pop()
        self.assertIsNone(positive(pair, part, verify_quote))

    def test_validation_groups_shared_aliases_even_across_distinct_entries(self) -> None:
        items = [Item(fake_retrieve(question), None, entry) for question, entry in (
            ("First?", "a"), ("Atlas Guide", "a"), (" ATLAS  guide？", "b"),
            ("Second?", "b"), ("Third?", "c"))]
        for seed in range(6):
            train, valid = split_items(items, 0.5, seed)
            self.assertTrue(train and valid)
            for group in (train, valid):
                self.assertEqual(items[0] in group, items[3] in group)

    def test_refuses_invalid_shares_and_ambiguous_labels_before_retrieval(self) -> None:
        retrieve = mock.Mock(side_effect=AssertionError("no expensive retrieval for invalid input"))
        for share in (-1, 0, 1, 1.2, float("nan")):
            with self.subTest(share=share), self.assertRaisesRegex(ValueError, "share"):
                build(PAIRS, [], retrieve, verify_quote, PROMPT, validation_share=share)
        with self.assertRaisesRegex(ValueError, "answerable"):
            build(PAIRS, ["QUESTION  1!"], retrieve, verify_quote, PROMPT)

    def test_dropped_credentials_cannot_reappear_in_stats_or_multipart_examples(self) -> None:
        secret = "api_key: example-test-value"

        def retrieve(question: str) -> Part:
            self.assertNotIn(secret, question)
            part = fake_retrieve(question)
            if question == PAIRS[0].query:
                part.candidates.append(Passage("other.md", secret))
            return part

        train, valid, stats = build(PAIRS, [*NEGATIVES[:6], secret], retrieve, verify_quote, PROMPT)
        self.assertEqual(stats["dropped_for_credentials"], 2)
        self.assertEqual(stats["positives"], 11)
        self.assertEqual(stats["negatives"], 6)
        self.assertEqual((stats["train_examples"], stats["validation_examples"]), (len(train), len(valid)))
        self.assertNotIn(secret, json.dumps([train, valid, stats]))

    def test_only_training_questions_and_tuning_negatives_appear(self) -> None:
        from calibrate_cross_encoder import UNANSWERABLE as CALIBRATION
        from evaluate import UNANSWERABLE as TEST
        self.assertFalse(set(NEGATIVES) & set(TEST))
        self.assertFalse(set(NEGATIVES) & set(CALIBRATION))
        train_pairs, test_pairs = split_pairs(PAIRS, 0.25, 42)
        rows = build(train_pairs, NEGATIVES, fake_retrieve, verify_quote, PROMPT)
        asked = {q for r in rows[0] + rows[1] for q in questions_in(r)}
        self.assertFalse(asked & {p.query for p in test_pairs})
        self.assertLessEqual(asked, {p.query for p in train_pairs} | set(NEGATIVES))

    def test_example_renumbers_parts_like_production(self) -> None:
        first = fake_retrieve("Question 1?")
        item = SimpleNamespace(part=first, answer={"part": 1, "passage": 1, "quote": PAIRS[1].answer}, entry="e")
        row = example(PROMPT, [SimpleNamespace(part=fake_retrieve(NEGATIVES[0]), answer=None, entry="n"), item])
        self.assertEqual(json.loads(row["contents"][1]["parts"][0]["text"]),
                         [{"part": 2, "passage": 1, "quote": PAIRS[1].answer}])


class LauncherTests(unittest.TestCase):
    ARGS = ["--project", "my-project", "--train-uri", "gs://bucket/train.jsonl",
            "--validation-uri", "gs://bucket/validation.jsonl"]

    def test_refuses_without_explicit_upload_consent(self) -> None:
        import tune_gemini
        with mock.patch.object(tune_gemini, "client", side_effect=AssertionError("no API call")), \
                mock.patch("builtins.print") as output:
            self.assertEqual(tune_gemini.main(self.ARGS), 2)
        preview = output.call_args_list[0].args[0]
        self.assertIn("gs://bucket/train.jsonl", preview)
        self.assertIn("gs://bucket/validation.jsonl", preview)
        self.assertNotIn("local build", preview)

    def test_invalid_learning_rate_is_rejected_before_contacting_the_provider(self) -> None:
        import tune_gemini
        with mock.patch.object(tune_gemini, "client", side_effect=AssertionError("no API call")), \
                mock.patch("sys.stderr"), mock.patch("builtins.print"):
            for value in ("nan", "inf", "0", "-1"):
                with self.subTest(value=value), self.assertRaises(SystemExit):
                    tune_gemini.main([*self.ARGS, "--learning-rate-multiplier", value])

    def test_status_prints_the_input_project_id_even_for_a_numeric_endpoint(self) -> None:
        import tune_gemini

        endpoint = "projects/123456/locations/us-central1/endpoints/456"
        job = SimpleNamespace(name="jobs/1", state="JOB_STATE_SUCCEEDED",
                              tuned_model=SimpleNamespace(endpoint=endpoint), error=None)
        fake = mock.Mock()
        fake.tunings.get.return_value = job
        with mock.patch.object(tune_gemini, "client", return_value=fake), mock.patch("builtins.print") as output:
            self.assertEqual(tune_gemini.main(["--project", "my-project", "--status", "jobs/1"]), 0)
        settings = next(c.args[0] for c in output.call_args_list if c.args[0].strip().startswith("GEMINI_VERTEX_PROJECT="))
        values = dict(line.strip().split("=", 1) for line in settings.splitlines())
        with mock.patch.dict(os.environ, values):
            self.assertEqual(gemini.vertex_settings(), ("my-project", "us-central1", endpoint))

    def test_starts_a_job_with_the_given_datasets_only_when_confirmed(self) -> None:
        import tune_gemini
        fake = mock.Mock()
        fake.tunings.tune.return_value = SimpleNamespace(name="jobs/1", state="JOB_STATE_PENDING",
                                                         tuned_model=None, error=None)
        with mock.patch.object(tune_gemini, "client", return_value=fake), mock.patch("builtins.print"):
            self.assertEqual(tune_gemini.main(self.ARGS + ["--i-understand-data-is-uploaded", "--epochs", "3"]), 0)
        kwargs = fake.tunings.tune.call_args.kwargs
        self.assertEqual(kwargs["base_model"], "gemini-3.5-flash")
        self.assertEqual(kwargs["training_dataset"].gcs_uri, "gs://bucket/train.jsonl")
        self.assertEqual(kwargs["config"].validation_dataset.gcs_uri, "gs://bucket/validation.jsonl")
        self.assertEqual(kwargs["config"].epoch_count, 3)

    def test_rejects_local_paths(self) -> None:
        import tune_gemini
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            tune_gemini.parse(["--project", "my-project", "--train-uri", "C:/train.jsonl",
                               "--validation-uri", "gs://bucket/validation.jsonl"])


VERTEX = {"GEMINI_VERTEX_PROJECT": "my-project", "GEMINI_VERTEX_LOCATION": "us-central1",
          "GEMINI_VERTEX_ENDPOINT": "123456"}


class VertexServingTests(unittest.TestCase):
    def response(self, text: str = '[{"part": 1, "passage": 0, "quote": "x"}]') -> SimpleNamespace:
        return SimpleNamespace(
            usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0),
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="STOP"),
                                        content=SimpleNamespace(parts=[SimpleNamespace(text=text, thought=None)]))])

    @mock.patch.dict(os.environ, {**VERTEX, "GEMINI_API_KEY": ""})
    def test_tuned_endpoint_gets_the_same_system_prompt_and_json_mode(self) -> None:
        fake = mock.Mock()
        fake.models.generate_content.return_value = self.response()
        with mock.patch.object(gemini, "_vertex_client", return_value=fake), \
                mock.patch("requests.post", side_effect=AssertionError("REST must not be used")):
            self.assertTrue(gemini.configured())
            self.assertIn("123456", gemini.model_name())
            text = gemini.generate('[{"part": 1}]', system=PROMPT)
        self.assertEqual(text, '[{"part": 1, "passage": 0, "quote": "x"}]')
        kwargs = fake.models.generate_content.call_args.kwargs
        self.assertEqual(kwargs["model"], "projects/my-project/locations/us-central1/endpoints/123456")
        self.assertEqual(kwargs["config"].system_instruction, PROMPT)
        self.assertEqual(kwargs["config"].response_mime_type, "application/json")
        self.assertEqual(kwargs["contents"][0].parts[0].text, '[{"part": 1}]')

    @mock.patch.dict(os.environ, {**VERTEX, "GEMINI_API_KEY": ""})
    def test_provider_errors_are_not_exposed_and_secrets_never_sent(self) -> None:
        fake = mock.Mock()
        fake.models.generate_content.side_effect = Exception("403 secret project details")
        with mock.patch.object(gemini, "_vertex_client", return_value=fake):
            with self.assertRaises(RuntimeError) as caught:
                gemini.generate("question", system=PROMPT)
            self.assertNotIn("secret project", str(caught.exception))
            with self.assertRaises(ValueError):
                gemini.generate("api_key: abcdefghijklmnop1234567890", system=PROMPT)

    @mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-test",
                                  "GEMINI_VERTEX_PROJECT": "", "GEMINI_VERTEX_LOCATION": "",
                                  "GEMINI_VERTEX_ENDPOINT": ""})
    def test_rest_path_is_unchanged_without_vertex_settings(self) -> None:
        reply = mock.Mock(status_code=200)
        reply.json.return_value = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "[]"}]}}]}
        with mock.patch.object(gemini, "_vertex_client", side_effect=AssertionError("Vertex must not be used")), \
                mock.patch("requests.post", return_value=reply) as post:
            self.assertEqual(gemini.generate("q", system=PROMPT), "[]")
        self.assertIn("generativelanguage.googleapis.com", post.call_args.args[0])

    @mock.patch.dict(os.environ, {"GEMINI_VERTEX_PROJECT": "my-project", "GEMINI_VERTEX_LOCATION": "",
                                  "GEMINI_VERTEX_ENDPOINT": ""})
    def test_partial_vertex_settings_are_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "together"):
            gemini.vertex_settings()


if __name__ == "__main__":
    unittest.main()
