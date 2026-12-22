"""Safety and measurement checks for the optional local reranker. No model downloads."""
import hashlib
import json
import os
import unittest
from contextlib import ExitStack, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.documents import Document

import evaluate
import finetune_reranker as cli
from rag_agent.assistant import coordinator
from rag_agent.config import RERANKER_DIR, RERANKER_REVISION, ROOT
from rag_agent.ranking import reranker_tuning as rt
from rag_agent.ranking.finetuning import Pair
from rag_agent.retrieval import cross_encoder, reranking
from rag_agent.retrieval.evidence import Passage


def example(question="When?", label=1, split="train", text="It opens at ten."):
    return rt.Example(question, text, label, "sentence", "bge-m3|sentence|" + rt.key(question), split)


class LabelTests(unittest.TestCase):
    def test_skip_ambiguous_labels_and_duplicate_text(self):
        p = Pair("When?", "When?\nIt opens at ten.", "It opens at ten.", "faq.json#When?")
        self.assertEqual(rt.label_passage(p, 2, {2}, "It opens at ten."), 1)
        self.assertIsNone(rt.label_passage(p, 5, {2}, "It opens at ten on Tuesdays."))
        self.assertIsNone(rt.label_sentence(p, "copy.md", "It opens at ten."))
        self.assertEqual(rt.label_sentence(p, p.source, "It opens at ten."), 1)
        self.assertEqual(rt.dedupe([example(), example()]), [example()])
        self.assertEqual(rt.dedupe([example(), example(label=0)]), [])

    def test_invalid_examples_do_not_get_silent_labels(self):
        for overrides in ({"question": ""}, {"text": "  "}, {"label": True}, {"label": -1}):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                example(**overrides)

    def test_duplicate_questions_cannot_cross_splits(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            rt.dedupe([example(), example(question=" WHEN！", text="Different.", split="validation")])
        with self.assertRaisesRegex(ValueError, "test questions"):
            rt.check_disjoint(["What is a date?"], ["WHAT  IS A DATE！"])

    def test_ranking_and_threshold_treat_ties_conservatively(self):
        self.assertEqual(rt.ranking([(0.7, 1), (0.7, 0)]), {"hit@1": 0.0, "mrr": 0.5})
        self.assertEqual(rt.auroc([0.7], [0.7]), 0.5)
        self.assertEqual(rt.decide([(0.9, True), (0.8, True)], [0.1, 0.3])["balanced"], 1.0)
        for bad in (float("nan"), float("inf"), -0.01, 1.1):
            with self.subTest(score=bad), self.assertRaisesRegex(ValueError, "probab"):
                rt.decide([(bad, True)], [0.3])

    def test_tied_sentence_scores_do_not_use_the_answer_label_as_a_tiebreaker(self):
        items = [example(label=0, split="validation"), example(label=1, split="validation", text="Ten."),
                 example("Unknown?", 0, "validation")]
        meta = {"validation": [{"question": "When?", "answerable": True},
                               {"question": "Unknown?", "answerable": False}]}
        metrics = cli.validation_report({0: 0.8, 1: 0.8, 2: 0.1}, items, meta)
        self.assertEqual(metrics["decision_answered_correctly"], 0.0)

    def test_invalid_command_options_do_not_start_expensive_work(self):
        with patch.object(cli, "train") as train, redirect_stderr(StringIO()):
            for args in (["--rank", "0"], ["--lr", "nan"], ["--epochs", "-1"],
                         ["--threads", "0"], ["--max-group", "0"], ["--eval-every", "0"],
                         ["--accumulate", "-1"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    cli.main(["train", *args])
        train.assert_not_called()


class CaptureTests(unittest.TestCase):
    def test_threshold_replays_validation_questions_with_current_candidates(self):
        question = "When does the room open?"
        pair = Pair(question, "Hours\nThe room opens at ten.", "The room opens at ten.", "lab.md#Hours")
        result = Passage("lab.md", pair.answer)
        passage = Document(page_content=pair.passage)
        positive = ([([pair.passage], np.array([0.99]))], [(result, "Hours\n" + result.text)])
        negative = ([], [(result, result.text)])
        with patch.object(cli, "capture", side_effect=[positive, negative]) as replay, \
                patch("rag_agent.ranking.finetuning.gold_chunks", return_value={0}), \
                patch.object(cross_encoder, "score", side_effect=[np.array([0.82]), np.array([0.12])]) as scorer:
            report = cli.measure(None, [passage], [pair], ["Who is the owner?"], limit=None)
        self.assertEqual(replay.call_count, 2)
        self.assertEqual([call.args[0] for call in scorer.call_args_list], ["When does the room open", "Who is the owner"])
        self.assertAlmostEqual(report["decision_threshold"], 0.47)
        self.assertEqual(report["decision_balanced"], 1.0)
        self.assertEqual(report["passage_hit@1"], 1.0)

    def test_calibration_refuses_a_training_or_test_question(self):
        pair = Pair("When?", "Hours\nTen.", "Ten.", "lab.md#Hours")
        items = [example("When?", split="validation"), example("Unknown?", 0, "validation"),
                 example("Another?", 0, "train")]
        rows = [{"question": "When?", "answerable": True}, {"question": "Unknown?", "answerable": False}]
        self.assertEqual(cli.validation_questions(rows, items, [pair]), ([pair], ["Unknown?"]))
        for bad in ("Another?", "Frozen test?"):
            changed = [rows[0], {"question": bad, "answerable": False}]
            with self.subTest(question=bad), self.assertRaisesRegex(ValueError, "validation"):
                cli.validation_questions(changed, items, [pair])

    @staticmethod
    def lookup(part, store):
        texts = ["The room opens at ten.", "It closes at six."]
        cross_encoder.score(part.query, texts)
        part.candidates = [Passage("lab.md", texts[0])]
        return part

    def test_passage_scores_are_retained_and_sentences_stay_in_input_order(self):
        scorer = Mock(return_value=np.array([0.9, 0.2]))
        with patch.object(coordinator, "lookup", self.lookup):
            passages, sentences = cli.capture("When does the room open?", None, scorer)
        scorer.assert_called_once()
        for question in ("When does the room open?", "When does the room open？", "When does the room open"):
            self.assertEqual(cli.scoring_query(question), scorer.call_args.args[0])
        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0][0], scorer.call_args.args[1])
        np.testing.assert_array_equal(passages[0][1], [0.9, 0.2])
        self.assertEqual([(s.text, t) for s, t in sentences],
                         [("The room opens at ten.", "The room opens at ten.")])

    def test_failed_model_cannot_receive_credit_for_lexical_search_during_evaluation(self):
        with patch.object(cross_encoder, "enabled", return_value=True), \
                patch.object(cross_encoder, "model_dir", return_value=RERANKER_DIR), \
                patch.object(cross_encoder, "score", side_effect=ValueError("inference failed")) as scorer:
            with ExitStack() as stack:
                evaluate.prepare_reranker(stack, "bge-m3", "split")
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    cross_encoder.score("When", ["Open at 10."])
            self.assertIs(cross_encoder.score, scorer)

    def test_collection_does_not_hide_model_failures_behind_lexical_search(self):
        def fallback(part, store):
            try:
                return self.lookup(part, store)
            except ValueError:
                return part
        with patch.object(coordinator, "lookup", fallback), self.assertRaisesRegex(RuntimeError, "failed"):
            cli.capture("When does the room open?", None, Mock(side_effect=ValueError("failed")))

    def test_shared_passage_text_cannot_be_mislabeled_by_document_order(self):
        chunks = [Document(page_content=t) for t in ("same", " same ", "unique")]
        self.assertEqual(cli.unique_index(chunks), {"same": None, "unique": 2})


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"ATLAS_CROSS_ENCODER": "true", "ATLAS_CROSS_ENCODER_DIR": ""}))

    def test_candidate_weights_and_threshold_are_scoped_to_one_model(self):
        self.assertEqual(cross_encoder.model_dir(), RERANKER_DIR)
        self.assertEqual(cross_encoder.model_revision(), RERANKER_REVISION)
        for name, limit in [("a", 0.3), ("b", 0.7)]:
            directory = self.root / name
            directory.mkdir()
            (directory / "model_int8.onnx").write_bytes(name.encode())
            (directory / "tokenizer.json").write_text("{}")
            digest = hashlib.sha256(name.encode()).hexdigest()
            settings = {"version": digest, "split_fingerprint": "same"}
            (directory / "atlas-model.json").write_text(json.dumps(settings))
            (directory / "atlas-threshold.json").write_text(json.dumps({"threshold": limit, "model_revision": digest}))
            with patch.dict(os.environ, {"ATLAS_CROSS_ENCODER_DIR": str(directory)}):
                self.assertEqual(cross_encoder.model_dir(), directory)
                self.assertEqual(cross_encoder.model_revision("same"), digest)
                self.assertEqual(cross_encoder.threshold(), limit)
                with self.assertRaisesRegex(ValueError, "split"):
                    cross_encoder.model_revision("different")
        self.assertEqual(cross_encoder.model_dir(), RERANKER_DIR)

    def test_missing_candidate_does_not_fall_back_to_installed_model(self):
        with patch.dict(os.environ, {"ATLAS_CROSS_ENCODER_DIR": "output/missing-atlas-weights"}):
            self.assertEqual(cross_encoder.model_dir(), ROOT / "output" / "missing-atlas-weights")
            self.assertFalse(cross_encoder.enabled())
            with self.assertRaisesRegex(ValueError, "reranker"):
                cross_encoder.model_revision()

    def test_training_rejects_a_modified_example_file(self):
        with patch.object(cli, "WORK", self.root):
            file = self.root / "pairs.jsonl"
            digest = rt.write_examples(file, [example(), example("Other?", 0, "validation")])
            (self.root / "data.json").write_text(json.dumps({"pairs_sha256": digest}))
            self.assertEqual(len(cli.training_data()[0]), 2)
            file.write_bytes(file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                cli.training_data()

    def test_candidate_check_requires_a_match_with_training_fingerprint(self):
        with patch.object(cli, "WORK", self.root):
            (self.root / "data.json").write_text(json.dumps({"split_fingerprint": "first"}))
            with self.assertRaisesRegex(ValueError, "split"):
                cli.require_split("different")

    def test_verified_base_checks_bytes_before_training(self):
        spec = self.root / "pin.json"
        expected = {"files": {"weights": {"bytes": 2, "sha256": hashlib.sha256(b"ok").hexdigest()}}}
        spec.write_text(json.dumps(expected))
        with patch.object(cli, "BASE_HF", self.root), patch.object(cli, "RERANKER_TRAIN_SPEC", spec):
            (self.root / "weights").write_bytes(b"ok")
            self.assertEqual(cli.verified_base(), expected)
            (self.root / "weights").write_bytes(b"no")
            with self.assertRaisesRegex(ValueError, "bge-reranker-train"):
                cli.verified_base()

    def test_an_export_rejects_data_changed_since_training(self):
        with patch.object(cli, "WORK", self.root):
            (self.root / "train.json").write_text(json.dumps({"pairs_sha256": "original"}))
            with self.assertRaisesRegex(ValueError, "training"):
                cli.trained_run({"pairs_sha256": "other"})

    def test_trial_checks_require_a_threshold_for_the_exact_export(self):
        manifest = {"version": hashlib.sha256(b"model").hexdigest(), "split_fingerprint": "ok"}
        (self.root / "model_int8.onnx").write_bytes(b"model")
        (self.root / "tokenizer.json").write_text("{}")
        (self.root / "atlas-model.json").write_text(json.dumps(manifest))
        (self.root / "atlas-threshold.json").write_text(json.dumps({"threshold": 0.12, "model_revision": "old"}))
        with self.assertRaisesRegex(ValueError, "threshold"):
            cli.checked_threshold(self.root, "ok")

    def test_check_accepts_a_separate_threshold_without_touching_the_live_file(self):
        calibration = self.root / "base-trial.json"
        calibration.write_text(json.dumps({
            "threshold": 0.37, "model_revision": RERANKER_REVISION, "embedding": "bge-m3",
            "cross_candidates": reranking.cross_candidates(4, "bge-m3"), "split_fingerprint": "right",
        }))
        with patch.object(cross_encoder, "enabled", return_value=True):
            self.assertEqual(cli.checked_threshold(RERANKER_DIR, "right", calibration), 0.37)
            with self.assertRaisesRegex(ValueError, "threshold"):
                cli.checked_threshold(RERANKER_DIR, "wrong", calibration)
        with patch.object(cli, "check", return_value=0) as check:
            self.assertEqual(cli.main(["check", "--base-calibration", str(calibration)]), 0)
        self.assertEqual(check.call_args.args[0].base_calibration, calibration)

    def test_trial_cannot_inherit_an_unrelated_sentence_threshold(self):
        manifest = {"version": hashlib.sha256(b"model").hexdigest(), "split_fingerprint": "right"}
        (self.root / "model_int8.onnx").write_bytes(b"model")
        (self.root / "tokenizer.json").write_text("{}")
        (self.root / "atlas-model.json").write_text(json.dumps(manifest))
        cli.use_model(self.root)
        self.addCleanup(cross_encoder.reset)
        calibration = self.root / cross_encoder.THRESHOLD_FILE
        for bad in (None, {}, {"threshold": 0.17, "model_revision": "old"},
                    {"threshold": 0.2, "model_revision": manifest["version"], "split_fingerprint": "different"}):
            if bad is not None:
                calibration.write_text(json.dumps(bad))
            cross_encoder.reset()
            with self.subTest(settings=bad), self.assertRaisesRegex(ValueError, "threshold"):
                cross_encoder.threshold()

    def test_scoring_a_trial_requires_the_selected_search_and_a_matching_split(self):
        cli.use_model(self.root)
        self.addCleanup(cross_encoder.reset)
        digest = hashlib.sha256(b"model").hexdigest()
        (self.root / "model_int8.onnx").write_bytes(b"model")
        (self.root / "tokenizer.json").write_text("{}")
        (self.root / "atlas-model.json").write_text(json.dumps({"version": digest, "split_fingerprint": "ok"}))
        (self.root / cross_encoder.THRESHOLD_FILE).write_text(json.dumps({
            "model_revision": digest, "threshold": 0.3, "split_fingerprint": "ok",
            "embedding": "bge-m3", "cross_candidates": reranking.cross_candidates(4, "bge-m3"),
        }))
        with ExitStack() as stack, patch.object(cross_encoder, "enabled", return_value=True):
            self.assertEqual(evaluate.prepare_reranker(stack, "bge-m3", "ok"), digest)
            self.assertEqual(cross_encoder.threshold(), 0.3)
            for method, split in [("local-bm25", "ok"), ("bge-m3", "different"), ("bge-m3", None)]:
                with self.subTest(method=method, split=split), self.assertRaises(ValueError):
                    evaluate.prepare_reranker(stack, method, split)

