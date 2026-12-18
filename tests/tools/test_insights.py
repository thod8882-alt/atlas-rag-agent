"""Synthetic, equally spaced observations only."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from rag_agent.knowledge.library import Library
from rag_agent.tools.insights import analyze, csv_series, forecast


class InsightsTests(TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.library = Library(root / "test.sqlite3", root)

    def run_command(self, command: str) -> str:
        result = analyze(command, self.library)
        assert result is not None
        return result

    def test_commands_are_explicit(self) -> None:
        for ordinary in ("", "forecast sales", "how to /simulate a trend?", "/forecasting"):
            self.assertIsNone(analyze(ordinary))
        self.assertIn("sales.csv", self.run_command("/forecast"))
        self.assertIn("stock=", self.run_command("/simulate"))

    def test_linear_and_seasonal_models(self) -> None:
        series = self.run_command("/forecast 10, 12, 14, 16, 18, 20 steps=3")
        self.assertIn("Selected linear", series)
        self.assertIn("+3 | 26 | [26, 26]", series)
        self.assertIn("zero width", series)
        seasonal = forecast([1, 4, 9] * 4, steps=5, period=3)
        self.assertEqual(seasonal.model, "seasonal(3)")
        self.assertEqual(seasonal.values, [1, 4, 9, 1, 4])
        self.assertEqual(seasonal.mae[seasonal.model], 0.0)
        self.assertEqual(forecast([7.0] * 300).origins, 60)

    def test_backtest_excludes_future_observations_and_scales_sparse_bands(self) -> None:
        result = forecast([2, 4, 6, 8, 100, 100], steps=3)
        self.assertEqual(result.origins, 3)
        self.assertAlmostEqual(result.mae["last"], (2 + 92 + 0) / 3)
        self.assertAlmostEqual(result.mae["linear"], (0 + 90 + 16) / 3)
        self.assertEqual(result.model, "last")
        self.assertEqual(result.widths[0], 92.0)
        self.assertAlmostEqual(result.widths[2], 92.0 * math.sqrt(3))
        # At least five errors are available at each horizon, so use its own empirical width.
        longer = forecast([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], steps=3)
        self.assertEqual(longer.model, "last")
        self.assertEqual(longer.widths, [1.0, 1.0, 1.0])

    def test_csv_upload_and_document_lookup(self) -> None:
        self.library.upload("toy sales.csv", b"month,unit count,notes\n" + b"".join(
            f'{i},{3*i},"one, two"\n'.encode() for i in range(1, 10)
        ))
        reply = self.run_command('/forecast "toy sales.csv" column="Unit Count" steps=1')
        self.assertIn("toy sales.csv • column Unit Count", reply)
        self.assertIn("+1 | 30 | [30, 30]", reply)
        self.assertIn("Choose a CSV column", self.run_command('/forecast "toy sales.csv"'))
        self.assertIn("missing", self.run_command('/forecast "toy sales.csv" column=wrong'))
        self.assertEqual(csv_series("\ufeffdate,value\r\nfirst,1\r\nsecond,-2\r\n"), [1, -2])
        with patch.object(self.library, "document_text") as lookup:
            for invalid in ("../private.csv", r"C:\private.csv", "https://example.org/a.csv", ".hidden.csv"):
                response = self.run_command("/forecast " + invalid)
                self.assertNotIn("Rolling backtest", response)
                self.assertNotIn(invalid, response)
            lookup.assert_not_called()

    def test_refuse_corrupt_series_instead_of_dropping_observations(self) -> None:
        for raw in ("1\n2\n3\n", "a,a\n1,2", "a\n\n1", "a\nnan", 'a\n"2', "a\n1\nno", "a\n" + "1\n"*10_001):
            with self.subTest(raw=raw[:12]), self.assertRaises(ValueError):
                csv_series(raw)
        for invalid in (
            "1,2,3", "1,2,3,,4,5,6", "1,2,3,4,5,6 steps=25", "1,2,3,4,5,6 steps=0",
            "1,2,3,4,5,6 period=4", "1,2,3,4,5,6 steps=2 steps=3", "1,2,3,4,5,inf",
            "1,2,3,4,5,1e99", "1,2,3,4,5,6 fake=true", "missing.csv", '"unfinished.csv',
        ):
            with self.subTest(invalid=invalid):
                self.assertNotIn("Rolling backtest", self.run_command("/forecast " + invalid))

    def test_scheduled_changes_preserve_the_baseline(self) -> None:
        forecast_run = self.run_command("/simulate 10 12 14 16 18 20 change=-10% start=2 end=2")
        self.assertIn("+2 | 24 | 21.6 | -2.4", forecast_run)
        self.assertIn("+3 | 26 | 26 | +0", forecast_run)
        stock_run = self.run_command(
            "/simulate stock=100 inflow=20 outflow=15 target=outflow change=+5 steps=4 start=2 end=3"
        )
        self.assertIn("+1 | 105 | 105 | +0", stock_run)
        self.assertIn("+4 | 120 | 110 | -10", stock_run)
        clipped = self.run_command("/simulate stock=1 inflow=2 outflow=4 target=inflow change=+100%")
        self.assertIn("+1 | 0 | 1 | +1", clipped)

    def test_invalid_scenarios(self) -> None:
        for invalid in (
            "target=price change=+1", "change=+1 end=1 start=2", "change=-200%", "change=-10",
            "change=nan", "change=4% steps=0", "", "1,2,3,4,5,6 change=1", "change=4% typo=1",
        ):
            with self.subTest(invalid=invalid):
                result = self.run_command("/simulate stock=3 inflow=4 outflow=1 " + invalid)
                self.assertNotIn("Baseline", result)
