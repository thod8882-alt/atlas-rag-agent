"""Statistics for Atlas's evaluations: intervals, paired comparisons, sample sizes and calibration.

Atlas's test sets are small (37 held-out questions, 30 unanswerable ones), so a
point estimate such as "91.9%" hides a wide range of plausible true rates. These
helpers say how wide, and whether a difference between two runs is larger than
chance would produce.

Assumptions, stated once:
- Questions are exchangeable draws from the kind of questions users ask. That
  is an idealisation: test questions are written by people and grouped by
  library entry, so the intervals describe "questions like these".
- Several questions can share one library entry (paraphrases, translations).
  Their outcomes are correlated, so bootstrap helpers accept a ``clusters``
  label per question and resample whole entries. Without it, intervals are
  too narrow when paraphrases are common.
- A paired comparison needs both systems scored on the same questions in the
  same order. Unpaired rates (different test sets) can only be compared loosely.

Only the standard library and numpy are used; exact binomial methods replace
scipy. Everything is deterministic for a given seed.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()


# ---------------------------------------------------------------- binomial tools

def _log_pmf(i: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if i == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if i == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p))


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed exactly in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return min(1.0, sum(math.exp(_log_pmf(i, n, p)) for i in range(k + 1)))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(math.exp(_log_pmf(i, n, p)) for i in range(k, n + 1)))


def _solve(f: Callable[[float], float], target: float, increasing: bool) -> float:
    """Bisection for f(p) = target on [0, 1], f monotone in p."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if (f(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _check(k: int, n: int, confidence: float) -> None:
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"Need 0 <= successes <= trials and trials > 0, got {k}/{n}.")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")


# ---------------------------------------------------------------- intervals for one rate

def wilson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval: the default for a single rate. Good coverage even at n = 30."""
    _check(k, n, confidence)
    z = _NORMAL.inv_cdf(1 - (1 - confidence) / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval: never undercovers, so it is conservative."""
    _check(k, n, confidence)
    alpha = 1 - confidence
    lower = 0.0 if k == 0 else _solve(lambda p: binom_sf(k, n, p), alpha / 2, increasing=True)
    upper = 1.0 if k == n else _solve(lambda p: binom_cdf(k, n, p), alpha / 2, increasing=False)
    return lower, upper


@dataclass(frozen=True)
class Rate:
    successes: int
    trials: int
    rate: float
    low: float
    high: float
    method: str = "wilson"

    def as_dict(self) -> dict[str, float | int | str]:
        return {"successes": self.successes, "trials": self.trials, "rate": round(self.rate, 4),
                "low": round(self.low, 4), "high": round(self.high, 4), "method": self.method}


def rate(k: int, n: int, confidence: float = 0.95, method: str = "wilson") -> Rate:
    bounds = {"wilson": wilson, "clopper-pearson": clopper_pearson}[method](k, n, confidence)
    return Rate(k, n, k / n, *bounds, method=method)


def rate_from(fraction: float, n: int, confidence: float = 0.95, method: str = "wilson") -> Rate:
    """An interval for a rate a report stored as a rounded fraction (e.g. 0.9189 of 37)."""
    k = round(fraction * n)
    if abs(k / n - fraction) > 5e-5 + 1e-9:     # reports round rates to 4 decimals
        raise ValueError(f"{fraction} is not a count out of {n}.")
    return rate(k, n, confidence, method)


# ---------------------------------------------------------------- paired comparisons

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for paired yes/no outcomes.

    b = questions only system A got right, c = only system B got right.
    Questions both got right or both got wrong carry no information about
    which system is better, so only the b + c discordant questions count.
    """
    if b < 0 or c < 0:
        raise ValueError("Counts must be non-negative.")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), n, 0.5))


def discordant(a: Sequence[float], b: Sequence[float]) -> tuple[int, int]:
    """(only A right, only B right) for paired 0/1 outcomes."""
    if len(a) != len(b):
        raise ValueError("Paired outcomes need the same questions in the same order.")
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return only_a, only_b


def _cluster_index(n: int, clusters: Sequence[Hashable] | None) -> np.ndarray:
    if clusters is None:
        return np.arange(n)
    if len(clusters) != n:
        raise ValueError("Give one cluster label per question.")
    labels: dict[Hashable, int] = {}
    return np.array([labels.setdefault(label, len(labels)) for label in clusters])


def _resampled_means(values: np.ndarray, groups: np.ndarray, rounds: int,
                     rng: np.random.Generator) -> np.ndarray:
    """Means of `values` (shape (series, n)) over bootstrap resamples of whole groups."""
    count = int(groups.max()) + 1
    sums = np.zeros((values.shape[0], count))
    for row in range(values.shape[0]):
        sums[row] = np.bincount(groups, weights=values[row], minlength=count)
    sizes = np.bincount(groups, minlength=count).astype(float)
    picks = rng.integers(0, count, size=(rounds, count))
    weights = np.zeros((rounds, count))
    np.add.at(weights, (np.repeat(np.arange(rounds), count), picks.ravel()), 1.0)
    return (weights @ sums.T) / (weights @ sizes)[:, None]   # (rounds, series)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    p_value: float | None = None
    rounds: int = 0
    clustered: bool = False

    def as_dict(self) -> dict[str, float | int | bool | None]:
        return {"estimate": round(self.estimate, 4), "low": round(self.low, 4),
                "high": round(self.high, 4),
                "p_value": None if self.p_value is None else round(self.p_value, 4),
                "rounds": self.rounds, "clustered": self.clustered}


def bootstrap_mean(values: Sequence[float], *, clusters: Sequence[Hashable] | None = None,
                   confidence: float = 0.95, rounds: int = 10_000, seed: int = 0) -> Interval:
    """Percentile bootstrap interval for a mean metric (MRR, Hit@1, a rate...)."""
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        raise ValueError("No values.")
    groups = _cluster_index(data.size, clusters)
    means = _resampled_means(data[None, :], groups, rounds, np.random.default_rng(seed))[:, 0]
    tail = (1 - confidence) / 2
    return Interval(float(data.mean()), float(np.quantile(means, tail)),
                    float(np.quantile(means, 1 - tail)), None, rounds, clusters is not None)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], *,
                     clusters: Sequence[Hashable] | None = None, confidence: float = 0.95,
                     rounds: int = 10_000, seed: int = 0) -> Interval:
    """Interval for mean(b) - mean(a) on the same questions, resampling questions (or entries).

    p_value is two-sided: twice the smaller share of resampled differences on
    either side of zero (a simple bootstrap test; use McNemar for 0/1 outcomes).
    """
    first, second = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if first.shape != second.shape or first.ndim != 1 or first.size == 0:
        raise ValueError("Paired metrics need the same non-empty list of questions.")
    groups = _cluster_index(first.size, clusters)
    means = _resampled_means(np.vstack([first, second]), groups, rounds, np.random.default_rng(seed))
    diffs = means[:, 1] - means[:, 0]
    tail = (1 - confidence) / 2
    observed = float(second.mean() - first.mean())
    if np.allclose(diffs, 0.0):
        p_value = 1.0
    else:
        p_value = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return Interval(observed, float(np.quantile(diffs, tail)), float(np.quantile(diffs, 1 - tail)),
                    p_value, rounds, clusters is not None)


def paired_binary_interval(a: Sequence[float], b: Sequence[float],
                           confidence: float = 0.95) -> tuple[float, float]:
    """Exact-conditional interval for mean(b) - mean(a) with 0/1 outcomes.

    Given m discordant questions, of which c favour B, the difference is
    (2 * c/m - 1) * m/n. A Clopper-Pearson interval for c/m maps to an interval
    for the difference. Unlike the percentile bootstrap, it stays honest on tiny
    samples: one flipped question out of five cannot show B is "no worse".
    """
    only_a, only_b = discordant(a, b)
    n, m = len(a), only_a + only_b
    if n == 0:
        raise ValueError("No questions.")
    if m == 0:
        return 0.0, 0.0
    low, high = clopper_pearson(only_b, m, confidence)
    return (2 * low - 1) * m / n, (2 * high - 1) * m / n


# ---------------------------------------------------------------- decisions

@dataclass(frozen=True)
class Verdict:
    """Outcome of comparing a candidate (B) with the current system (A) on the same questions."""
    decision: str          # "better", "no worse", "worse" or "inconclusive"
    difference: Interval
    margin: float
    mcnemar_p: float | None

    @property
    def install(self) -> bool:
        return self.decision == "better"

    def as_dict(self) -> dict[str, object]:
        return {"decision": self.decision, "difference": self.difference.as_dict(),
                "margin": self.margin,
                "mcnemar_p": None if self.mcnemar_p is None else round(self.mcnemar_p, 4)}


def compare(current: Sequence[float], candidate: Sequence[float], *,
            clusters: Sequence[Hashable] | None = None, margin: float = 0.02,
            confidence: float = 0.95, rounds: int = 10_000, seed: int = 0) -> Verdict:
    """Decide with uncertainty instead of comparing point estimates.

    better:       the whole interval for candidate - current is above 0
    no worse:     the interval's lower end is above -margin (non-inferiority)
    worse:        the interval's upper end is below 0
    inconclusive: anything else, typically too few questions to tell
    For 0/1 outcomes the interval is the wider of the (clustered) bootstrap and
    the exact-conditional interval. "better" and "worse" also need the exact
    sign test to agree (p < 1 - confidence): McNemar's test on 0/1 outcomes, and
    for graded metrics such as reciprocal rank the same test on the questions
    where one system scored strictly higher. That guards against the percentile
    bootstrap's overconfidence on small samples.
    """
    if len(current) != len(candidate):
        raise ValueError("Paired metrics need the same questions in the same order.")
    diff = paired_bootstrap(current, candidate, clusters=clusters, confidence=confidence,
                            rounds=rounds, seed=seed)
    binary = all(v in (0, 1, 0.0, 1.0, True, False) for v in [*current, *candidate])
    worse_count = sum(1 for x, y in zip(current, candidate) if y < x)
    better_count = sum(1 for x, y in zip(current, candidate) if y > x)
    p = mcnemar_exact(worse_count, better_count)
    if binary:
        low, high = paired_binary_interval(current, candidate, confidence)
        diff = Interval(diff.estimate, min(diff.low, low), max(diff.high, high), diff.p_value,
                        diff.rounds, diff.clustered)
    alpha = 1 - confidence
    if diff.low > 0 and p < alpha:
        decision = "better"
    elif diff.high < 0 and p < alpha:
        decision = "worse"
    elif diff.low > -margin:
        decision = "no worse"
    else:
        decision = "inconclusive"
    return Verdict(decision, diff, margin, p)


# ---------------------------------------------------------------- sample sizes

def questions_needed(p0: float, p1: float, *, alpha: float = 0.05, power: float = 0.8,
                     exact: bool = True, limit: int = 20_000) -> int:
    """Smallest test size n where a one-sided test of "rate = p0" detects a true rate p1.

    Example: questions_needed(0.92, 0.95) is how many questions it takes to show a
    system really answers 95% rather than 92%. The exact version searches the
    binomial test directly; its power is saw-toothed in n, so the smallest n
    reaching the target power is returned (a slightly larger n can dip below).
    """
    if not 0 < p0 < 1 or not 0 < p1 < 1 or p0 == p1:
        raise ValueError("Need two different rates strictly between 0 and 1.")
    za, zb = _NORMAL.inv_cdf(1 - alpha), _NORMAL.inv_cdf(power)
    approx = math.ceil(((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2)
    if not exact:
        return approx
    upward = p1 > p0
    for n in range(1, limit + 1):
        if upward:   # reject when successes >= c
            c = next(c for c in range(n + 2) if binom_sf(c, n, p0) <= alpha)
            achieved = binom_sf(c, n, p1)
        else:        # reject when successes <= c
            c = next(c for c in range(n, -2, -1) if binom_cdf(c, n, p0) <= alpha)
            achieved = binom_cdf(c, n, p1)
        if achieved >= power:
            return n
    raise ValueError(f"More than {limit} questions needed.")


def pairs_needed(only_current: float, only_candidate: float, *, alpha: float = 0.05,
                 power: float = 0.8) -> int:
    """Questions needed for a paired (McNemar) comparison, from expected discordance rates.

    only_current / only_candidate: expected share of questions that only one system
    gets right (Connor 1987 normal approximation, two-sided alpha).
    """
    psi, delta = only_current + only_candidate, only_candidate - only_current
    if delta == 0 or psi <= 0 or psi > 1:
        raise ValueError("Discordance rates must differ and sum to at most 1.")
    za, zb = _NORMAL.inv_cdf(1 - alpha / 2), _NORMAL.inv_cdf(power)
    return math.ceil((za * math.sqrt(psi) + zb * math.sqrt(psi - delta * delta)) ** 2 / (delta * delta))


# ---------------------------------------------------------------- probability calibration

def brier(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error of predicted probabilities against 0/1 outcomes (lower is better)."""
    p, y = np.asarray(probabilities, float), np.asarray(labels, float)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probabilities: Sequence[float], labels: Sequence[int],
                               bins: int = 10) -> float:
    """ECE with equal-width bins: average gap between stated confidence and observed frequency."""
    p, y = np.asarray(probabilities, float), np.asarray(labels, float)
    which = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(z / 2))     # no overflow for large |z|


def _log_loss(z: np.ndarray, y: np.ndarray) -> float:
    # -[y log s(z) + (1 - y) log(1 - s(z))] = log(1 + e^z) - y z, computed stably.
    return float(np.sum(np.logaddexp(0.0, z) - y * z))


@dataclass(frozen=True)
class Platt:
    """P(answerable | score) = sigmoid(a * logit(score) + b), fitted by Newton's method."""
    a: float
    b: float

    def __call__(self, scores: Sequence[float]) -> np.ndarray:
        return _sigmoid(self.a * _logit(np.asarray(scores, float)) + self.b)


def fit_platt(scores: Sequence[float], labels: Sequence[int], *, prior_correction: bool = True,
              iterations: int = 100) -> Platt:
    """Logistic regression on the score's logit, with Platt's (1999) smoothed targets.

    The smoothed targets (n+ + 1)/(n+ + 2) and 1/(n- + 2) keep the fit finite
    when the classes separate perfectly, which is common on small calibration sets.
    """
    x, y = _logit(np.asarray(scores, float)), np.asarray(labels, float)
    if prior_correction:
        positives, negatives = y.sum(), (1 - y).sum()
        y = np.where(y > 0.5, (positives + 1) / (positives + 2), 1 / (negatives + 2))
    a, b = 1.0, 0.0
    loss = _log_loss(a * x + b, y)
    for _ in range(iterations):
        p = _sigmoid(a * x + b)
        g = np.array([np.sum((p - y) * x), np.sum(p - y)])
        w = p * (1 - p) + 1e-12
        h = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        scale = 1.0
        while scale > 1e-8:       # backtracking: Newton can overshoot on nearly separable data
            trial = _log_loss((a - scale * step[0]) * x + (b - scale * step[1]), y)
            if trial <= loss:
                break
            scale /= 2
        a, b, loss = a - scale * step[0], b - scale * step[1], min(loss, trial)
        if scale * np.max(np.abs(step)) < 1e-10:
            break
    return Platt(float(a), float(b))


@dataclass(frozen=True)
class Isotonic:
    """A non-decreasing step function from score to probability (pool-adjacent-violators)."""
    edges: tuple[float, ...]     # right end (score) of each block, increasing
    values: tuple[float, ...]    # fitted probability per block, non-decreasing

    def __call__(self, scores: Sequence[float]) -> np.ndarray:
        s = np.asarray(scores, float)
        index = np.searchsorted(np.asarray(self.edges), s, side="left")
        return np.asarray(self.values)[np.minimum(index, len(self.values) - 1)]


def fit_isotonic(scores: Sequence[float], labels: Sequence[int]) -> Isotonic:
    order = np.argsort(np.asarray(scores, float), kind="stable")
    s, y = np.asarray(scores, float)[order], np.asarray(labels, float)[order]
    blocks: list[list[float]] = []   # [sum, count, right edge]
    for score, label in zip(s, y):
        blocks.append([label, 1.0, score])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            total, count, edge = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
            blocks[-1][2] = edge
    return Isotonic(tuple(b[2] for b in blocks), tuple(b[0] / b[1] for b in blocks))


# ---------------------------------------------------------------- abstention thresholds

def conformal_threshold(negative_scores: Sequence[float], max_false_answer: float) -> float:
    """Split-conformal cut: answer only when the top score is ABOVE the returned value.

    With n calibration unanswerable questions exchangeable with future ones, the
    chance a new unanswerable question scores above the cut is at most
    max_false_answer (and at least max_false_answer - 1/(n + 1)). The cut is the
    ceil((n + 1)(1 - alpha))-th smallest negative score; if that rank exceeds n,
    no finite cut gives the guarantee and +inf (always decline) is returned.
    """
    s = np.sort(np.asarray(negative_scores, float))
    if s.size == 0 or not 0 < max_false_answer < 1:
        raise ValueError("Need negative scores and 0 < max_false_answer < 1.")
    rank = math.ceil((s.size + 1) * (1 - max_false_answer))
    return math.inf if rank > s.size else float(s[rank - 1])


@dataclass(frozen=True)
class Cut:
    threshold: float
    answered: Rate      # answerable questions with score > threshold
    declined: Rate      # unanswerable questions with score <= threshold
    objective: float
    interval: tuple[float, float]   # the run of equally good cuts the threshold sits in

    def as_dict(self) -> dict[str, object]:
        return {"threshold": round(self.threshold, 6), "answered": self.answered.as_dict(),
                "declined": self.declined.as_dict(), "objective": round(self.objective, 4),
                "interval": [round(self.interval[0], 6), round(self.interval[1], 6)]}


def _midpoint(low: float, high: float) -> float:
    """Middle of a score range; for probabilities, the middle on the log-odds scale.

    Cross-encoder scores crowd near 0 (Atlas's cut is about 0.05), so the plain
    average of 0.01 and 0.30 (0.155) would sit far from the low end on the
    model's own scale; the log-odds midpoint (about 0.06) does not.
    """
    if 0 < low < high < 1:
        mid = (math.log(low / (1 - low)) + math.log(high / (1 - high))) / 2
        return 1 / (1 + math.exp(-mid))
    return (low + high) / 2


def best_cut(positive_scores: Sequence[float], negative_scores: Sequence[float], *,
             objective: str = "lower-bound", confidence: float = 0.95) -> Cut:
    """Pick the decline threshold that is best for the weaker of the two rates.

    objective="worst":       maximise min(answered rate, declined rate)
    objective="lower-bound": maximise min of their Wilson lower bounds, so a rate
                             measured on fewer questions counts for less
    Among equally good cuts (common on small sets, where many cuts tie), the
    threshold is the midpoint of the tied run of scores, i.e. the largest margin
    from both classes, instead of the lowest cut.
    """
    pos, neg = np.asarray(positive_scores, float), np.asarray(negative_scores, float)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Need answerable and unanswerable scores.")
    points = np.unique(np.concatenate([pos, neg]))
    # Candidate cuts: below every score, between consecutive scores, and at each score.
    candidates = np.concatenate([[points[0] - 1e-9], points])

    def score(cut: float) -> tuple[float, Rate, Rate]:
        answered = rate(int((pos > cut).sum()), pos.size, confidence)
        declined = rate(int((neg <= cut).sum()), neg.size, confidence)
        value = (min(answered.low, declined.low) if objective == "lower-bound"
                 else min(answered.rate, declined.rate))
        return value, answered, declined

    values = [score(c)[0] for c in candidates]
    top = max(values)
    best = [i for i, v in enumerate(values) if math.isclose(v, top, abs_tol=1e-12)]
    # The tied run from the first to the last best candidate (contiguous in practice).
    first, last = best[0], best[-1]
    low = float(candidates[first])
    # The run extends up to (not including) the next score after the last tied cut.
    high = float(points[np.searchsorted(points, candidates[last], side="right")]) \
        if np.searchsorted(points, candidates[last], side="right") < points.size else float(candidates[last])
    threshold = _midpoint(low, high) if high > low else low
    value, answered, declined = score(threshold)
    if not math.isclose(value, top, abs_tol=1e-12):   # non-contiguous ties: fall back to a tied cut
        threshold = float(candidates[best[len(best) // 2]])
        value, answered, declined = score(threshold)
    return Cut(threshold, answered, declined, value, (low, high))
