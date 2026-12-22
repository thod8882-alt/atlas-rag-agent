"""Exercise timing boundaries without installing a model, GenAI or a network client."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json

from atlas_cloud import generation_benchmark as bench


class FakeGenerator:
    def __init__(self, model, params):
        self.remaining = model
        self.generated = []

    def append_tokens(self, ids):
        self.ids = ids

    def generate_next_token(self):
        self.generated.append(9)
        self.remaining -= 1

    def is_done(self):
        return self.remaining == 0

    def get_sequence(self, index):
        return self.ids + self.generated


class GenerationTests(TestCase):
    def setUp(self):
        self.og = SimpleNamespace(Generator=FakeGenerator, GeneratorParams=Mock(), __version__="mock")

    def test_prefill_and_first_token_excluded_from_decode_rate(self):
        sample = bench.measure(self.og, 4, [1, 2], clock=iter([0, 0.25, 0.75]).__next__)
        self.og.GeneratorParams.return_value.set_search_options.assert_called_once_with(
            do_sample=False, max_length=2 + bench.TOKEN_LIMIT
        )
        result = bench.aggregate([sample])
        self.assertEqual(result["time_to_first_token_ms"]["p50"], 250)
        self.assertEqual(result["generation_ms"]["p50"], 750)
        self.assertEqual(result["decode_tokens_per_second"]["p50"], 6)
        self.assertEqual((result["input_tokens"], result["generated_tokens"]), (2, 4))

    def test_single_token_excludes_unmeasurable_throughput_and_empty_output_fails(self):
        sample = bench.measure(self.og, 1, [1], clock=iter([0, 0.25, 0.26]).__next__)
        self.assertIsNone(bench.aggregate([sample])["decode_tokens_per_second"]["p50"])
        with self.assertRaises(ValueError):
            bench.measure(self.og, 0, [1])

    def test_summary_uses_median_and_nearest_rank_tail(self):
        self.assertEqual(bench.percentiles([6, 4, 2, 8]), {"p50": 5, "p95": 8})

    def test_missing_local_export_fails_without_loading_genai_or_writing_output(self):
        with patch.object(bench.local, "ready", return_value=False), patch.object(bench, "save_json") as save:
            with self.assertRaisesRegex(SystemExit, "int4"):
                bench.main([])
            save.assert_not_called()

    def test_aggregate_counts_exclude_warmup_and_do_not_contain_fixture_text(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [2, 3]
        info = {"precision": "int4", "sha256": {"model.onnx.data": "0" * 64}}
        samples = [bench.Sample(2, 8, 1, 2)] + [bench.Sample(2, 3, 0.2, 0.3)] * 5
        with (
            patch.object(bench, "load", return_value=(self.og, 3, tokenizer, info)),
            patch.object(bench, "measure", side_effect=samples),
        ):
            report = bench.benchmark()
        self.assertEqual(report["count"], 5)
        self.assertEqual(report["generated_tokens"], 15)
        self.assertEqual(report["time_to_first_token_ms"]["p95"], 200)
        self.assertEqual(report["model"]["sha256"], info["sha256"])
        self.assertNotIn("archive", json.dumps(report))
        tokenizer.decode.assert_not_called()
