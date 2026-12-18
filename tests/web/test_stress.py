"""Exercise the bounded offline workload without replacing an existing benchmark."""

import json
from unittest import TestCase
from unittest.mock import patch

from rag_agent.web import stress


class StressTests(TestCase):
    def test_offline_workload_reports_timing_and_write_controls(self) -> None:
        with patch.object(stress, "save_json") as save:
            report = stress.stress()
        save.assert_called_once_with(stress.ROOT / "output" / "stress.json", report)
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertTrue(report["ok"])
        self.assertTrue(all(report["checks"].values()))
        for name in ("search", "health", "state"):
            group = report[name]
            self.assertGreater(group["requests"], 0)
            self.assertEqual(group["failures"], 0)
            self.assertLessEqual(group["p50_ms"], group["p95_ms"])
            self.assertGreater(group["requests_per_second"], 0)

    def test_measure_records_wrong_results(self) -> None:
        result = stress._measure(6, lambda i: i % 2 == 0)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(result["failures"], 3)

    def test_unexpected_temporary_path_stops_before_library_creation(self) -> None:
        with patch.object(stress, "TemporaryDirectory") as temp, patch.object(stress, "_run") as run:
            temp.return_value.__enter__.return_value = str(stress.ROOT)
            with self.assertRaises(ValueError):
                stress.stress()
            run.assert_not_called()
