"""Exercise local quote scoring without loading the optional model runtime."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest import TestCase

from rag_agent.llm import local
from rag_agent.llm.local import Example, score


def sample(answerable: bool = True) -> Example:
    payload = [{"part": 1, "question": "What opens?", "passages": ["The library opens at ten."]}]
    target = [{"part": 1, "passage": 0, "quote": "The library opens at ten."}] if answerable else []
    return Example("Quote the answer.", json.dumps(payload), json.dumps(target))


def serialized(example: Example) -> str:
    def turn(role: str, text: str) -> dict:
        return {"role": role, "parts": [{"text": text}]}
    return json.dumps({"systemInstruction": turn("system", example.system),
                       "contents": [turn("user", example.user), turn("model", example.target)]})


class TrainingInputTests(TestCase):
    def test_an_incomplete_export_is_not_ready(self) -> None:
        with mock.patch.object(local, "find_spec", return_value=object()), \
                mock.patch.object(Path, "is_file", autospec=True, side_effect=lambda path: path.name == "genai_config.json"), \
                mock.patch.object(Path, "stat", return_value=SimpleNamespace(st_size=500)):
            self.assertFalse(local.ready(Path("partial")))

    def test_a_truncated_weight_file_is_not_ready(self) -> None:
        def metadata(path):
            return SimpleNamespace(st_size=0 if path.name == "model.onnx.data" else 500)
        with mock.patch.object(local, "find_spec", return_value=object()), \
                mock.patch.object(Path, "is_file", return_value=True), \
                mock.patch.object(Path, "stat", autospec=True, side_effect=metadata):
            self.assertFalse(local.ready(Path("incomplete")))

    def test_invalid_references_report_the_file_and_line_without_printing_private_passages(self) -> None:
        good = sample()
        for change in ({"quote": "private text"}, {"passage": -1}, {"part": True}, {"part": 3}):
            target = json.dumps([{**json.loads(good.target)[0], **change}])
            bad = Example(good.system, good.user, target)
            rows = serialized(good) + "\n\n" + serialized(bad)
            with self.subTest(change=change), mock.patch.object(Path, "read_text", return_value=rows):
                with self.assertRaisesRegex(ValueError, r"train.jsonl:3") as caught:
                    local.read_examples(Path("train.jsonl"))
                self.assertNotIn("private text", str(caught.exception))

    def test_rejects_empty_or_malformed_examples_before_training(self) -> None:
        for data in (" \n", "{}", "[", serialized(Example("System", "[]", "[]"))):
            with self.subTest(data=data), mock.patch.object(Path, "read_text", return_value=data), \
                    self.assertRaisesRegex(ValueError, "train.jsonl"):
                local.read_examples(Path("train.jsonl"))

    def test_training_and_validation_must_be_disjoint_even_after_manual_edits(self) -> None:
        train = sample()
        valid = Example(train.system, train.user.replace("What opens?", "WHAT   opens！"), "[]")
        with mock.patch.object(Path, "read_text", side_effect=[serialized(train), serialized(valid)]), \
                self.assertRaisesRegex(ValueError, "overlap"):
            local.read_splits(Path("train.jsonl"), Path("validation.jsonl"))

    def test_validation_answer_hidden_in_a_training_distractor_is_rejected(self) -> None:
        valid = sample()
        train = Example(valid.system, valid.user.replace("What opens?", "Where is the lake?")
                        .replace("at ten", "AT   ten"), "[]")
        with mock.patch.object(Path, "read_text", side_effect=[serialized(train), serialized(valid)]), \
                self.assertRaisesRegex(ValueError, "validation answer"):
            local.read_splits(Path("train.jsonl"), Path("validation.jsonl"))

    def test_position_trial_is_opt_in_for_both_warmup_and_generation(self) -> None:
        with mock.patch.dict("os.environ", {"ATLAS_LOCAL_SELECTOR": "standard"}):
            self.assertEqual(local.active_directory(), local.LOCAL_LLM_DIR)
        trial = local.LOCAL_LLM_DIR.parents[1] / "local-llm" / "position-trial" / "onnx"
        with mock.patch.dict("os.environ", {"ATLAS_LOCAL_SELECTOR": "position-trial"}), \
                mock.patch.dict("sys.modules", {"onnxruntime_genai": mock.Mock()}), \
                mock.patch.object(local, "_load", side_effect=RuntimeError("mock load")) as loader:
            self.assertEqual(local.active_directory(), trial)
            for call in (local.warm, lambda: local.generate("system", "user")):
                with self.assertRaisesRegex(RuntimeError, "mock load"):
                    call()
                loader.assert_called_with(str(trial), local.THREADS)
            with self.assertRaisesRegex(RuntimeError, "mock load"):
                local.generate("system", "user", directory=Path("explicit"))
            loader.assert_called_with("explicit", local.THREADS)

    def test_startup_warms_the_same_cached_model_without_generating_an_answer(self) -> None:
        def load(directory: str, threads: int):
            self.assertTrue(local._lock.locked())
            self.assertEqual((directory, threads), (str(local.LOCAL_LLM_DIR), local.THREADS))
            return object(), object()

        with mock.patch.object(local, "_load", side_effect=load) as loader, \
                mock.patch.object(local, "generate") as generate:
            local.warm()
        loader.assert_called_once()
        generate.assert_not_called()
        self.assertFalse(local._lock.locked())

    def test_local_inference_serializes_initialization_and_tokenization(self) -> None:
        def check_locked(*args):
            self.assertTrue(local._lock.locked())
            return object(), SimpleNamespace(encode=lambda _: range(local.MAX_PROMPT_TOKENS + 1))

        with mock.patch.dict("sys.modules", {"onnxruntime_genai": mock.Mock()}), \
                mock.patch.object(local, "_load", side_effect=check_locked):
            with self.assertRaisesRegex(ValueError, "too long"):
                local.generate("system", "text", threads=1)
        self.assertFalse(local._lock.locked())


class QuoteMetricTests(TestCase):
    def test_reordered_validation_adjusts_only_the_corresponding_passage_numbers(self) -> None:
        from rag_agent.llm.evaluate import rotate

        parts = [{"part": 1, "question": "When?", "passages": ["At ten.", "Here.", "At noon."]},
                 {"part": 2, "question": "Where?", "passages": ["Paris."]},
                 {"part": 3, "question": "Who?", "passages": ["Blue.", "Green."]}]
        labels = [{"part": 1, "passage": 0, "quote": "At ten."}, {"part": 1, "passage": 2, "quote": "At noon."},
                  {"part": 2, "passage": 0, "quote": "Paris."}]
        original = Example("Choose.", json.dumps(parts), json.dumps(labels))
        shuffled = rotate(original)
        moved = json.loads(shuffled.user)
        self.assertEqual(moved[0]["passages"], ["Here.", "At noon.", "At ten."])
        self.assertEqual(moved[2]["passages"], ["Green.", "Blue."])
        self.assertEqual([i["passage"] for i in json.loads(shuffled.target)], [2, 1, 0])
        self.assertEqual(json.loads(original.user), parts)
        self.assertEqual(score([shuffled], [shuffled.target])["verbatim_quotes"], 1.0)
        self.assertEqual(score([shuffled], [original.target])["exact_match"], 0.0)

    def test_a_different_complete_quote_can_verify_without_matching_the_target(self) -> None:
        passage = "The gallery opens at noon. Visitors may enter from noon."
        user = json.dumps([{"part": 1, "question": "When may visitors enter?", "passages": [passage]}])
        target = json.dumps([{"part": 1, "passage": 0, "quote": "The gallery opens at noon."}])
        other = json.dumps([{"part": 1, "passage": 0, "quote": "Visitors may enter from noon."}])
        metrics = score([Example("Select quotes.", user, target)], [other])
        self.assertEqual(metrics["exact_match"], 0.0)
        self.assertEqual(metrics["gold_quote_recall"], 0.0)
        self.assertEqual(metrics["verifiable_quotes"], 1.0)

    def test_thought_marker_inside_quoted_evidence_is_preserved(self) -> None:
        sentence = "A closing marker is written as </think>."
        payload = [{"part": 1, "question": "Which marker ends the block?", "passages": [sentence]}]
        target = json.dumps([{"part": 1, "passage": 0, "quote": sentence}])
        example = Example("Select quotes.", json.dumps(payload), target)
        wrapped = f"<think>checking</think>\n```json\n{target}\n```"
        self.assertEqual(score([example], [wrapped])["exact_match"], 1.0)

    def test_verifiable_quotes_require_complete_spans_and_the_requested_field(self) -> None:
        for question, passage, correct, wrong in [
            ("Can visitors enter?", "It is false that visitors may enter.",
             "It is false that visitors may enter.", "visitors may enter."),
            ("Phòng thu mở cửa thứ sáu không?", "Open on Monday. Closed on Friday.",
             "Closed on Friday.", "Open on Monday."),
        ]:
            with self.subTest(question=question):
                user = json.dumps([{"part": 1, "question": question, "passages": [passage]}])
                target = json.dumps([{"part": 1, "passage": 0, "quote": correct}])
                rejected = json.dumps([{"part": 1, "passage": 0, "quote": wrong}])
                example = Example("Select quotes.", user, target)
                metrics = score([example, example], [target, rejected])
                self.assertEqual(metrics["exact_match"], 0.5)
                self.assertEqual(metrics["verbatim_quotes"], 1.0)
                self.assertEqual(metrics["part_decisions_right"], 0.5)
                self.assertEqual(metrics["answered_answerable"], 0.5)
                self.assertEqual(metrics["verifiable_quotes"], 0.5)

    def test_invalid_output_counts_as_missing_its_gold_quote(self) -> None:
        example = sample()
        metrics = score([example, example], [example.target, "{incomplete"])
        self.assertEqual(metrics["valid_json"], 0.5)
        self.assertEqual(metrics["exact_match"], 0.5)
        self.assertEqual(metrics["gold_quote_recall"], 0.5)

    def test_unknown_parts_empty_quotes_and_invalid_passages_do_not_count_as_answers(self) -> None:
        example = sample()
        for change in ({"part": 0}, {"passage": -1}, {"quote": ""}, {"quote": "The cafe opens."}):
            raw = json.dumps([{**json.loads(example.target)[0], **change}])
            with self.subTest(change=change):
                metrics = score([example], [raw])
                self.assertEqual(metrics["answered_answerable"], 0.0)
                self.assertEqual(metrics["part_decisions_right"], 0.0)
                self.assertEqual(metrics["verbatim_quotes"], 0.0)
                self.assertEqual(metrics["gold_quote_recall"], 0.0)

    def test_only_an_empty_list_is_a_correct_negative(self) -> None:
        negative = sample(False)
        metrics = score([negative] * 3, ["[]", "oops", sample().target])
        self.assertEqual(metrics["declined_unanswerable"], 0.3333)
        self.assertEqual(metrics["part_decisions_right"], 0.3333)
