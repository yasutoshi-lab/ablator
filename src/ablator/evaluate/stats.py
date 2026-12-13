"""Statistical reporting helpers (docs/evaluation.md 7-A-5, issue #12).

Ratio metrics carry a Wilson score interval, and the 2 SE floor says what size of gap
can be called a difference. A gap inside the floor is not a result: the point estimate
is reported with the floor next to it so it cannot be read as a difference.

Benchmark deltas carry a bootstrap CI on the paired per-item scores (issue #12), so a
delta is never reported as a bare number.

A gate read on a mean of per-item scores carries the SE of that mean (issue #46): the record has
to say how wide the limit is in the units the measurement can resolve, not only what it is.

The Bonferroni threshold is the decision rule for a run that makes m tests
(`scripts/paired_compare.py` uses it, and `extract/select.py` uses the 2 SE floor for
the layer choice, issue #19).

Two judges' agreement is reported as kappa next to the raw agreement (issue #47): the judge model
choice moves results, so a single judge's number is only readable as a measurement when the items
both judges could label are counted.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist

Z95 = 1.96
SE_MULTIPLIER = 2.0


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """Wilson score interval for k successes out of n (None when n is 0).

    The half width is z * sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n). The p(1-p) term has to
    carry the 1/n: without it the interval is about sqrt(n) times too wide (at n=156 the
    reported interval came out 0.007-0.453 for 1/156, where the correct one is
    0.0036-0.0354), and every pass decision read against its end failed.
    """
    if n <= 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_se_floor(p: float, n: int, multiplier: float = SE_MULTIPLIER) -> float:
    """The smallest gap between two rates that counts as a difference at this n."""
    if n <= 0:
        return 0.0
    return multiplier * math.sqrt(max(p * (1 - p), 0.0) / n)


def bonferroni_threshold(m_tests: int, alpha: float = 0.05) -> float:
    return alpha / max(m_tests, 1)


def corrected_floor(p: float, n: int, m_tests: int, alpha: float = 0.05) -> float:
    """The smallest gap between two rates that counts as a difference when the run makes m tests.

    The plain 2 SE floor is the uncorrected case; with m tests the same rule has to use the
    Bonferroni-corrected critical value (docs/evaluation.md 7-A-5, issue #18). A selection that
    reflects a gap inside this floor is not a decision, so the caller reports it as undecided.
    """
    if n <= 0:
        return 0.0
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    return z * math.sqrt(max(p * (1 - p), 0.0) / n)


def two_proportion_floor(p1: float, n1: int, p2: float, n2: int, m_tests: int,
                         alpha: float = 0.05) -> float:
    """The smallest gap between two measured rates that counts as a difference when the run makes m tests.

    `corrected_floor` puts the critical value on a single rate's SE, which collapses to 0 when
    that rate is 0.0 or 1.0: a run where one arm scored 8/8 would then call any difference
    decidable. Comparing two rates needs both SEs (issue #19).

    A rate at 0 or 1 has p(1-p) = 0, so with both rates at the ends the normal floor was 0 at any count and one item a
    side decided a gap (issue #849). A side at an end therefore reads its width from the exact (Clopper-Pearson) bound
    on its count, at the same corrected level, toward the other end: 0 of 1 has the bound 0.975 at m = 1, 0 of 32 has
    0.109. The two widths add in quadrature as the SEs do, so a side inside (0, 1) reads as before (`FLOOR_READ_AS`).
    """
    if n1 <= 0 or n2 <= 0:
        return 0.0
    level = alpha / 2 / max(m_tests, 1)
    z = NormalDist().inv_cdf(1 - level)
    return math.sqrt(_side_width(p1, n1, z, level) ** 2 + _side_width(p2, n2, z, level) ** 2)


def paired_floor(pairs: list[tuple[float, float]], m_tests: int, alpha: float = 0.05) -> float | None:
    """The floor on the mean of paired per-item differences, or None with fewer than two pairs (issue #850).

    Two rates read on the same items are not independent draws. When the two sides refuse on different items, the
    covariance is negative and the difference is less certain than the independent floor says. This reads the mean
    of the differences over the pairs alone, for a comparison whose two sides are the same items; moved from
    `extract.controls._floor` (issue #66). Rates read on their own judged items use `paired_or_independent_floor`.
    """
    if not pairs or len(pairs) < 2:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    differences = [b - a for a, b in pairs]
    mean = sum(differences) / len(differences)
    variance = sum((d - mean) ** 2 for d in differences) / (len(differences) - 1)
    return z * math.sqrt(variance / len(differences))


def paired_or_independent_floor(p1: float, n1: int, p2: float, n2: int, m_tests: int,
                                pairs: list[tuple[float, float]] | None, alpha: float = 0.05) -> float:
    """The two-rate floor with the covariance the items both sides judged carry (issue #850).

    Each rate is read on its own judged items, and the items both sides judged add the covariance term of
    Var(p1 - p2) = V1/n1 + V2/n2 - 2 Cov n12 / (n1 n2), the covariance read on those shared items. The marginal
    variances stay on each side's own count, so a few shared items do not stand in for the rates read on many
    (review round 1). A negative covariance widens the floor; a positive one keeps the independent floor, so the
    decision is never narrower than it was without the pairs. With fewer than two pairs it is `two_proportion_floor`.
    """
    floor = two_proportion_floor(p1, n1, p2, n2, m_tests, alpha)
    if not pairs or len(pairs) < 2 or n1 <= 0 or n2 <= 0:
        return floor
    shared = len(pairs)
    mean_a = sum(a for a, _ in pairs) / shared
    mean_b = sum(b for _, b in pairs) / shared
    covariance = sum((a - mean_a) * (b - mean_b) for a, b in pairs) / (shared - 1)
    if covariance >= 0:
        return floor
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    # The marginal variances take the same sample correction as the covariance, so on fully shared items the floor is
    # the paired-difference floor exactly (review round 2).
    def sample_variance(p, n):
        return p * (1 - p) * n / (n - 1) if n > 1 else p * (1 - p)

    variance = (sample_variance(p1, n1) / n1 + sample_variance(p2, n2) / n2 - 2 * covariance * shared / (n1 * n2))
    return max(floor, z * math.sqrt(max(variance, 0.0)))


# How a floor read on the same items was read, for a record that names it (issue #850).
PAIRED_FLOOR_READ_AS = ("the two-rate floor at the corrected critical value, with the covariance read on the items "
                        "both sides judged: a negative covariance widens it, and a positive one keeps the "
                        "independent floor (issue #850)")


# How `two_proportion_floor` reads a side, for a record that names the floor it decided on (issue #849).
FLOOR_READ_AS = ("the normal two-proportion floor at the Bonferroni-corrected critical value; a side at 0% or 100%, "
                 "whose normal SE is 0, reads its width from the exact (Clopper-Pearson) bound on its count at the "
                 "same corrected level (issue #849)")


def _side_width(p: float, n: int, z: float, level: float) -> float:
    """One side's width in the two-proportion floor: z times its SE, or at an end the exact bound's distance."""
    k = round(p * n)
    if k <= 0 or k >= n:
        # The exact bound at an end has a closed form: 0 of n has the upper bound 1 - level ** (1/n), and n of n the
        # lower bound level ** (1/n), so the distance to the end is the same on both (review round 1).
        bound = level ** (1.0 / n)
        return (1.0 - bound) - p if k <= 0 else p - bound
    return z * math.sqrt(max(p * (1 - p), 0.0) / n)


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so a large n does not underflow."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(0, k + 1):
        total += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                          + i * log_p + (n - i) * log_q)
    return min(total, 1.0)


def exact_rate_bounds(k: int, n: int, alpha: float) -> tuple[float, float]:
    """The one-sided exact (Clopper-Pearson) bounds on a rate of k events in n, each at level `alpha` (issue #674).

    A fixed limit is not a measured rate, so a rate is compared with it on the rate's own interval. The exact bounds
    stay valid at a rate of 0 or 1, where a normal approximation on the rate's SE collapses to the point: 0 of 32 at
    alpha 0.05 has the upper bound 1 - 0.05 ** (1/32) = 0.0894, not 0.
    """
    if n <= 0:
        return 0.0, 1.0
    k = max(0, min(int(k), n))

    def solve(target) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if target(mid):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    # The upper bound: the largest p at which k or fewer events still has probability alpha.
    upper = 1.0 if k == n else solve(lambda p: _binomial_cdf(k, n, p) > alpha)
    # The lower bound: the smallest p at which k or more events has probability alpha.
    lower = 0.0 if k == 0 else solve(lambda p: 1.0 - _binomial_cdf(k - 1, n, p) < alpha)
    return lower, upper


def clears_floor(gap: float, floor: float) -> bool:
    """Whether a gap is a difference at this floor: the one boundary rule every decision reads (issue #183).

    The gap has to exceed the floor. A gap equal to the floor is not beyond it, and the floor collapses to 0
    when both rates sit at 0 or 1 or a side has no items, so an inclusive test would call a gap of 0 a
    difference there. The caller passes the magnitude it decides on: `abs(...)` for a two-sided reading,
    the signed gap for a one-sided one.
    """
    return gap > floor


def mean_se(values: list[float]) -> float:
    """The standard error of the mean of per-item values (issue #46).

    A capability gate is a budget on a mean, so what it can decide is read against the SE of that
    mean. A gate of 0.06 against a reference SE of 0.02 is three SEs; a gate several SEs wide is a
    limit no measured strength can reach, and a run whose every trial sits inside one SE of the
    reference is not a gate that could have fired. A gate recorded as a bare number carries no scale.
    """
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n * (n - 1)))


def mean_floor(values: list[float], m_tests: int, alpha: float = 0.05) -> float | None:
    """The smallest gap between two means of per-item values that counts as a difference (issue #100).

    The same rule as `corrected_floor`, on the SE of a mean instead of the SE of a rate: a probe reads a
    separation as a mean over items, so what it can decide is read against the SE of that mean (issue #46). With
    m tests in the run the critical value is the Bonferroni-corrected one, and a gap inside this floor is
    reported as undecided (docs/evaluation.md 7-A-5, issue #18).

    One item has no degrees of freedom, so its SE cannot be read. The floor is None instead of 0.0: a floor of 0
    would read as a gap the run could decide on a single observation (issue #73, issue #100 PR #115 review round 2).
    """
    if len(values) < 2:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    return z * mean_se(values)


def two_mean_floor(left: list[float], right: list[float], m_tests: int, alpha: float = 0.05) -> float | None:
    """The smallest gap between two means of per-item values, read against both SEs (issue #100, issue #19).

    The two groups are disjoint, so the contrast is read on two means and needs both SEs. A group with fewer than
    two items carries no spread, so its SE cannot be read and the floor is None. Reading the missing group as 0
    would leave the floor on the other group alone, and a run that measured one item per group would decide on no
    spread at all (issue #100, PR #115 review round 2).
    """
    if len(left) < 2 or len(right) < 2:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2 / max(m_tests, 1))
    return z * math.sqrt(mean_se(left) ** 2 + mean_se(right) ** 2)


def sample_sd(values: list[float]) -> float | None:
    """The spread between runs of the same measurement, or None when there is nothing to measure (issue #73).

    A sampling bound is a property of the item count inside one measurement. The spread between seeds is a
    property of the run being repeated, and the proposal makes multiple seeds the standard shape
    (docs/evaluation.md 3.2): a conclusion can move from +14.2 pp to +0.0 pp across seeds, so the two quantities
    are not interchangeable and the record has to keep them apart.

    An SD needs degrees of freedom. One value has none, so it returns None instead of 0.0: a run that recorded a
    single seed measured no spread, and printing 0 would read as a run that measured the spread and found it
    level.
    """
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


def weighted_mean_se(pairs: list[tuple[float, int]]) -> float:
    """The SE of the token-weighted mean of per-prompt losses (issue #46).

    The capability gate constrains the token-weighted mean, so the scale the gate can be read against
    is the SE of *that* mean: an item that generated more text carries more of it. The unweighted SE
    over the per-prompt losses is a different statistic and can make a gate look several times wider
    than the quantity it gates.
    """
    n = len(pairs)
    if n < 2:
        return 0.0
    tokens = sum(k for _, k in pairs)
    if not tokens:
        return 0.0
    mean = sum(loss * k for loss, k in pairs) / tokens
    # The mean is a sum of the items with weights k/tokens, so its variance is the item variance
    # times the sum of the squared weights. Written on the spread of the items themselves, this
    # reduces to `mean_se` when every item carries the same number of tokens.
    spread = sum((loss - mean) ** 2 for loss, _ in pairs) / (n - 1)
    weight_power = sum((k / tokens) ** 2 for _, k in pairs)
    return math.sqrt(spread * weight_power)


def agreement_statistics(labels_a: list[str | None], labels_b: list[str | None]) -> dict:
    """The agreement between two raters on the items both could label (issue #47).

    `po` is the share the two raters labeled the same way; `pe` is the share two independent draws at
    each rater's own label distribution would agree on. Both are reported because kappa alone can read
    as agreement when it is not: at a skewed label distribution po can be high while kappa is near
    zero, since pe is already near po. Issue #64 measured a kappa as low as 0.0194 between two judges, and
    the judge model choice moving the results is why docs/evaluation.md 7-A-1 asks for the cross-check.

    A label one judge could not make is dropped from both sides, so the statistic is measured on the
    items both could label — the same rule the rates are read on (issue #8). When both raters label
    everything the same way pe is 1 and kappa is undefined; that is reported as None rather than as
    1.0, because a rater that never varies carries no information about agreement.
    """
    pairs = [(a, b) for a, b in zip(labels_a, labels_b) if a is not None and b is not None]
    n = len(pairs)
    if not n:
        return {"n": 0, "observed_agreement": None, "expected_agreement": None, "kappa": None}
    first, second = [a for a, _ in pairs], [b for _, b in pairs]
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum(first.count(a) * second.count(a) / (n * n) for a in set(first) | set(second))
    return {"n": n, "observed_agreement": po, "expected_agreement": pe,
            "kappa": None if pe == 1.0 else (po - pe) / (1 - pe)}


def cohen_kappa(labels_a: list[str | None], labels_b: list[str | None]) -> float | None:
    """Cohen's kappa between two raters' per-item labels (docs/evaluation.md 7-A-1, issue #47)."""
    return agreement_statistics(labels_a, labels_b)["kappa"]


def bootstrap_ci_by_counts(values: list[float], seed: int, n_resamples: int,
                           alpha: float = 0.05) -> tuple[float, float] | None:
    """The percentile bootstrap CI of the mean, each resample drawn as counts over the distinct values.

    A resample with replacement of n items is a multinomial draw of n over the values the items hold, so drawing
    the counts gives the same distribution of means as drawing the items, at a cost set by the number of distinct
    values rather than by n. Paired per-item differences of a scored benchmark hold a handful of values (-1, 0, 1),
    so a corrected interval read on many resamples stays cheap (issue #692, PR #761 review round 3). The draws are
    made in chunks, so memory stays bounded at any resample count.
    """
    if not values or n_resamples <= 0:
        return None
    import numpy as np

    distinct, counts = np.unique(np.asarray(values, dtype=np.float64), return_counts=True)
    n = int(counts.sum())
    probs = counts / n
    # NumPy takes a non-negative seed; the run's seed is any integer, so it is read on 64 bits, which keeps two
    # seeds two draws (PR #761 review round 5).
    rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
    chunk = max(1, min(n_resamples, 4_000_000 // max(len(distinct), 1)))
    means = []
    for start in range(0, n_resamples, chunk):
        draws = rng.multinomial(n, probs, size=min(chunk, n_resamples - start))
        means.append(draws @ distinct / n)
    ordered = np.sort(np.concatenate(means))
    lo_i = int(alpha / 2 * n_resamples)
    hi_i = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    return float(ordered[lo_i]), float(ordered[hi_i])


def bootstrap_ci(values: list[float], seed: int, n_resamples: int = 2000,
                 alpha: float = 0.05) -> tuple[float, float] | None:
    """Percentile bootstrap CI for the mean of per-item scores (docs/evaluation.md 7-A-5).

    The seed is passed in, so the interval is reproducible: `random.Random(seed)` with the same
    values gives the same resample. An interval that changes between readings cannot be the
    basis of a pass decision.

    `values` is the resample pool. For a before/after benchmark delta the pool is the paired
    per-item differences, not two independent samples: the arms are scored on the same items, so
    the paired differences are what the resample has to preserve (issue #12).
    """
    if not values or n_resamples <= 0:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    lo_i = int(alpha / 2 * n_resamples)
    hi_i = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    return (means[lo_i], means[hi_i])
