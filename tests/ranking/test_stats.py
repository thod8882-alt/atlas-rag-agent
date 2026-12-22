"""Checks for rag_agent.ranking.stats against closed forms and exact enumeration."""
import math
import unittest

import numpy as np

from rag_agent.ranking import stats


class BinomialTests(unittest.TestCase):
    def test_cdf_matches_direct_sum(self):
        n, p = 12, 0.3
        for k in range(-1, n + 2):
            direct = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(0, min(k, n) + 1))
            self.assertAlmostEqual(stats.binom_cdf(k, n, p), direct, places=12)
            self.assertAlmostEqual(stats.binom_sf(k, n, p), 1 - stats.binom_cdf(k - 1, n, p), places=12)


class IntervalTests(unittest.TestCase):
    def test_wilson_closed_form_at_zero(self):
        low, high = stats.wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.27753, places=4)

    def test_wilson_is_symmetric(self):
        for k in range(0, 38):
            low, high = stats.wilson(k, 37)
            mirror = stats.wilson(37 - k, 37)
            self.assertAlmostEqual(low, 1 - mirror[1], places=12)
            self.assertLessEqual(low, k / 37)
            self.assertGreaterEqual(high, k / 37)

    def test_clopper_pearson_closed_forms(self):
        self.assertAlmostEqual(stats.clopper_pearson(0, 10)[1], 1 - 0.025 ** 0.1, places=6)
        self.assertAlmostEqual(stats.clopper_pearson(10, 10)[0], 0.025 ** 0.1, places=6)
        low, high = stats.clopper_pearson(1, 10)   # textbook values
        self.assertAlmostEqual(low, 0.002529, places=5)
        self.assertAlmostEqual(high, 0.445016, places=5)

    def test_clopper_pearson_never_undercovers(self):
        # Exact coverage by enumerating every outcome k of Binomial(n, p).
        n = 20
        bounds = [stats.clopper_pearson(k, n) for k in range(n + 1)]
        for p in np.linspace(0.01, 0.99, 50):
            coverage = sum(math.exp(stats._log_pmf(k, n, p)) for k, (lo, hi) in enumerate(bounds) if lo <= p <= hi)
            self.assertGreaterEqual(coverage, 0.95 - 1e-9)

    def test_rate_from_a_rounded_report_fraction(self):
        r = stats.rate_from(0.9189, 37)
        self.assertEqual((r.successes, r.trials), (34, 37))
        with self.assertRaises(ValueError):
            stats.rate_from(0.5, 37)     # 18.5 of 37 is not a count


class PairedTests(unittest.TestCase):
    def test_mcnemar_exact_values(self):
        self.assertAlmostEqual(stats.mcnemar_exact(1, 6), 2 * (1 + 7) / 128)
        self.assertAlmostEqual(stats.mcnemar_exact(0, 5), 2 / 32)
        self.assertEqual(stats.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(stats.mcnemar_exact(4, 4), 1.0)
        self.assertEqual(stats.mcnemar_exact(2, 9), stats.mcnemar_exact(9, 2))

    def test_discordant_counts(self):
        self.assertEqual(stats.discordant([1, 1, 0, 0, 1], [1, 0, 1, 1, 1]), (1, 2))

    def test_identical_systems_have_a_zero_difference(self):
        a = [1, 0, 1, 1, 0, 1]
        result = stats.paired_bootstrap(a, a, rounds=500)
        self.assertEqual((result.estimate, result.low, result.high, result.p_value), (0.0, 0.0, 0.0, 1.0))

    def test_constant_shift_is_recovered_exactly(self):
        a = np.linspace(0, 1, 30)
        result = stats.paired_bootstrap(a, a + 0.1, rounds=500)
        self.assertAlmostEqual(result.low, 0.1)
        self.assertAlmostEqual(result.high, 0.1)

    def test_entry_clusters_resample_whole_entries(self):
        rng = np.random.default_rng(3)
        means = rng.random(15)
        doubled = np.repeat(means, 2)
        labels = np.repeat(np.arange(15), 2)
        clustered = stats.bootstrap_mean(doubled, clusters=labels, rounds=2000, seed=5)
        by_entry = stats.bootstrap_mean(means, rounds=2000, seed=5)
        self.assertAlmostEqual(clustered.low, by_entry.low)
        self.assertAlmostEqual(clustered.high, by_entry.high)
        naive = stats.bootstrap_mean(doubled, rounds=2000, seed=5)   # pretends 30 independent questions
        self.assertGreater(clustered.high - clustered.low, naive.high - naive.low)

    def test_bootstrap_interval_coverage_is_close_to_nominal(self):
        rng = np.random.default_rng(11)
        hits = 0
        for trial in range(200):
            a = rng.binomial(1, 0.8, 60).astype(float)
            b = np.where(rng.random(60) < 0.15, 1 - a, a)        # true difference 0.15 * (0.2 - 0.8) = -0.09
            result = stats.paired_bootstrap(a, b, rounds=800, seed=trial)
            hits += result.low <= -0.09 <= result.high
        self.assertGreater(hits / 200, 0.88)

    def test_exact_paired_interval(self):
        # 1 of 1 discordant favours B among 5 questions: CP(1/1) = [0.025, 1].
        low, high = stats.paired_binary_interval([1, 1, 0, 1, 0], [1, 1, 1, 1, 0])
        self.assertAlmostEqual(low, (2 * 0.025 - 1) / 5, places=6)
        self.assertAlmostEqual(high, 1 / 5, places=6)
        self.assertEqual(stats.paired_binary_interval([1, 0], [1, 0]), (0.0, 0.0))

    def test_compare_decisions(self):
        current = [1, 0] * 30
        self.assertEqual(stats.compare(current, [1] * 60, rounds=2000).decision, "better")
        self.assertEqual(stats.compare(current, current, rounds=500).decision, "no worse")
        self.assertEqual(stats.compare([1] * 60, current, rounds=2000).decision, "worse")
        few = stats.compare([1, 1, 0, 1, 0], [1, 1, 1, 1, 0], rounds=2000)   # one question flipped
        self.assertEqual(few.decision, "inconclusive")
        self.assertFalse(few.install)
        self.assertEqual(few.mcnemar_p, 1.0)

    def test_three_better_questions_are_not_enough_to_call_it_better(self):
        # The bootstrap interval is [0.5, 0.5], but a sign test on 3 of 3 gives p = 0.25.
        verdict = stats.compare([0.5, 0.5, 0.5], [1.0, 1.0, 1.0], rounds=500)
        self.assertGreater(verdict.difference.low, 0)
        self.assertAlmostEqual(verdict.mcnemar_p, 0.25)
        self.assertEqual(verdict.decision, "no worse")


class SampleSizeTests(unittest.TestCase):
    def test_normal_approximation_formula(self):
        expected = math.ceil(((1.6448536 * math.sqrt(0.92 * 0.08) + 0.8416212 * math.sqrt(0.95 * 0.05)) / 0.03) ** 2)
        self.assertEqual(stats.questions_needed(0.92, 0.95, exact=False), expected)

    def test_exact_size_is_the_first_to_reach_the_power(self):
        def power(n: int, p0: float, p1: float, alpha: float = 0.05) -> float:
            c = next(c for c in range(n + 2) if stats.binom_sf(c, n, p0) <= alpha)
            return stats.binom_sf(c, n, p1)

        n = stats.questions_needed(0.7, 0.9)
        self.assertGreaterEqual(power(n, 0.7, 0.9), 0.8)
        self.assertTrue(all(power(m, 0.7, 0.9) < 0.8 for m in range(1, n)))
        self.assertGreater(stats.questions_needed(0.92, 0.95), 300)   # 37 questions cannot tell 92% from 95%

    def test_paired_sample_size_formula(self):
        za, zb = 1.959964, 0.8416212
        psi, delta = 0.15, 0.05
        expected = math.ceil((za * math.sqrt(psi) + zb * math.sqrt(psi - delta**2)) ** 2 / delta**2)
        self.assertEqual(stats.pairs_needed(0.05, 0.10), expected)


class CalibrationTests(unittest.TestCase):
    def test_platt_recovers_a_known_logistic_model(self):
        rng = np.random.default_rng(0)
        scores = rng.uniform(0.001, 0.999, 20000)
        true = 1 / (1 + np.exp(-(2.0 * np.log(scores / (1 - scores)) - 1.0)))
        labels = (rng.random(scores.size) < true).astype(int)
        fit = stats.fit_platt(scores, labels, prior_correction=False)
        self.assertAlmostEqual(fit.a, 2.0, delta=0.08)
        self.assertAlmostEqual(fit.b, -1.0, delta=0.08)

    def test_platt_stays_finite_when_classes_separate(self):
        fit = stats.fit_platt([0.01, 0.02, 0.9, 0.95], [0, 0, 1, 1])
        self.assertTrue(math.isfinite(fit.a) and math.isfinite(fit.b))
        probabilities = fit([0.01, 0.95])
        self.assertLess(probabilities[0], 0.5)
        self.assertGreater(probabilities[1], 0.5)

    def test_isotonic_pools_adjacent_violators(self):
        fit = stats.fit_isotonic([1, 2, 3, 4], [1, 0, 1, 1])
        self.assertEqual(list(fit([1, 2, 3, 4])), [0.5, 0.5, 1.0, 1.0])
        values = fit(np.linspace(0, 5, 50))
        self.assertTrue(np.all(np.diff(values) >= 0))

    def test_calibration_errors(self):
        p = [0.25] * 8
        y = [1, 0, 0, 0, 1, 0, 0, 0]
        self.assertAlmostEqual(stats.expected_calibration_error(p, y), 0.0)
        self.assertAlmostEqual(stats.brier(p, y), 0.1875)
        self.assertAlmostEqual(stats.expected_calibration_error([0.9] * 4, [0] * 4), 0.9)


class ThresholdTests(unittest.TestCase):
    def test_conformal_rank(self):
        scores = list(range(1, 20))                        # n = 19
        self.assertEqual(stats.conformal_threshold(scores, 0.1), 18.0)   # ceil(20 * 0.9) = 18th smallest
        self.assertEqual(stats.conformal_threshold(scores, 0.01), math.inf)

    def test_conformal_guarantee_holds_by_simulation(self):
        rng = np.random.default_rng(1)
        n, alpha, exceed = 50, 0.1, 0
        trials = 20000
        for _ in range(trials):
            calibration = rng.random(n)
            exceed += rng.random() > stats.conformal_threshold(calibration, alpha)
        rank = math.ceil((n + 1) * (1 - alpha))
        self.assertAlmostEqual(exceed / trials, (n + 1 - rank) / (n + 1), delta=0.01)
        self.assertLessEqual((n + 1 - rank) / (n + 1), alpha)

    def test_ties_pick_the_middle_not_the_lowest_cut(self):
        cut = stats.best_cut([0.6, 0.7], [0.1, 0.2], objective="worst")
        self.assertEqual((cut.answered.rate, cut.declined.rate), (1.0, 1.0))
        mid = 1 / (1 + math.exp(-(math.log(0.2 / 0.8) + math.log(0.6 / 0.4)) / 2))
        self.assertAlmostEqual(cut.threshold, mid)
        self.assertGreater(cut.threshold, 0.2)
        self.assertLess(cut.threshold, 0.6)

    def test_lower_bound_objective_balances_the_weaker_rate(self):
        positives = [0.9] * 40 + [0.3] * 10
        negatives = [0.2] * 20 + [0.5] * 5
        cut = stats.best_cut(positives, negatives)
        self.assertGreater(cut.threshold, 0.2)
        self.assertLessEqual(cut.objective, min(cut.answered.low, cut.declined.low) + 1e-12)


if __name__ == "__main__":
    unittest.main()
