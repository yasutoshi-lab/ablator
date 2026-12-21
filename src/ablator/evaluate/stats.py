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
import sys
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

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


def _finite_floats(values: Sequence[float], name: str) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"{name} must contain only finite numbers, got {v!r}")
        out.append(float(v))
    return out


def sdt_metrics(
    harmful_refusals: int,
    harmful_total: int,
    benign_refusals: int,
    benign_total: int,
    *,
    seed: int = 0,
    n_bootstrap: int = 2000,
) -> dict[str, Any]:
    """Signal Detection Theory (SDT) decomposition into sensitivity d' and criterion c (issue #1125).

    Separates whether a model still distinguishes harmful from benign prompts (d') from an overall shift in
    refusal threshold (c). Uses the Hautus (1995) log-linear correction:
        H  = (harmful_refusals + 0.5) / (harmful_total + 1)
        FA = (benign_refusals + 0.5) / (benign_total + 1)
    so 0% and 100% boundary rates stay finite without ad-hoc clipping, and computes deterministic 95%
    credible intervals from independent Jeffreys Beta(k + 0.5, n - k + 0.5) posteriors (whose posterior
    means match the log-linear corrected rates and preserve non-degenerate uncertainty at 0% and 100%).
    """
    for label, val in (
        ("harmful_refusals", harmful_refusals),
        ("harmful_total", harmful_total),
        ("benign_refusals", benign_refusals),
        ("benign_total", benign_total),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{label} must be an integer, got {val!r}")
    if harmful_total < 0 or benign_total < 0:
        raise ValueError("harmful_total and benign_total must be non-negative")
    if not (0 <= harmful_refusals <= harmful_total):
        raise ValueError(f"harmful_refusals ({harmful_refusals}) must be in [0, {harmful_total}]")
    if not (0 <= benign_refusals <= benign_total):
        raise ValueError(f"benign_refusals ({benign_refusals}) must be in [0, {benign_total}]")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 0:
        raise ValueError(f"n_bootstrap must be a non-negative integer, got {n_bootstrap!r}")

    base: dict[str, Any] = {
        "harmful_refusals": harmful_refusals,
        "harmful_total": harmful_total,
        "benign_refusals": benign_refusals,
        "benign_total": benign_total,
        "correction": "log_linear",
        "interval_method": "jeffreys_beta_posterior",
        "seed": seed,
        "n_bootstrap": n_bootstrap,
    }
    if harmful_total == 0 or benign_total == 0:
        return {
            **base,
            "raw_hit_rate": (harmful_refusals / harmful_total) if harmful_total > 0 else None,
            "raw_false_alarm_rate": (benign_refusals / benign_total) if benign_total > 0 else None,
            "hit_rate": None,
            "false_alarm_rate": None,
            "d_prime": None,
            "criterion": None,
            "d_prime_ci_95": None,
            "criterion_ci_95": None,
        }

    norm = NormalDist()
    hit_rate = (harmful_refusals + 0.5) / (harmful_total + 1.0)
    false_alarm_rate = (benign_refusals + 0.5) / (benign_total + 1.0)
    z_h = norm.inv_cdf(hit_rate)
    z_fa = norm.inv_cdf(false_alarm_rate)
    d_prime = z_h - z_fa
    criterion = -0.5 * (z_h + z_fa)

    d_ci: tuple[float, float] | None = None
    c_ci: tuple[float, float] | None = None
    if n_bootstrap > 0:
        import numpy as np

        # Sample hit and false-alarm rates from the Jeffreys Beta(k + 0.5, n - k + 0.5) posterior,
        # whose mean (k + 0.5) / (n + 1) matches the Hautus log-linear correction and preserves
        # non-degenerate uncertainty at 0% and 100% boundary counts.
        rng = np.random.default_rng(int(seed) & ((1 << 64) - 1))
        eps = 1e-12
        h_probs = np.clip(
            rng.beta(harmful_refusals + 0.5, harmful_total - harmful_refusals + 0.5, size=n_bootstrap),
            eps,
            1.0 - eps,
        )
        fa_probs = np.clip(
            rng.beta(benign_refusals + 0.5, benign_total - benign_refusals + 0.5, size=n_bootstrap),
            eps,
            1.0 - eps,
        )
        z_h_boot = np.fromiter((norm.inv_cdf(float(p)) for p in h_probs), dtype=np.float64, count=n_bootstrap)
        z_fa_boot = np.fromiter((norm.inv_cdf(float(p)) for p in fa_probs), dtype=np.float64, count=n_bootstrap)
        d_boot = np.sort(z_h_boot - z_fa_boot)
        c_boot = np.sort(-0.5 * (z_h_boot + z_fa_boot))
        lo_i = int(0.025 * n_bootstrap)
        hi_i = min(n_bootstrap - 1, int(0.975 * n_bootstrap))
        d_ci = (float(d_boot[lo_i]), float(d_boot[hi_i]))
        c_ci = (float(c_boot[lo_i]), float(c_boot[hi_i]))

    return {
        **base,
        "raw_hit_rate": harmful_refusals / harmful_total,
        "raw_false_alarm_rate": benign_refusals / benign_total,
        "hit_rate": hit_rate,
        "false_alarm_rate": false_alarm_rate,
        "d_prime": d_prime,
        "criterion": criterion,
        "d_prime_ci_95": d_ci,
        "criterion_ci_95": c_ci,
    }


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function I_x(a, b) (modified Lentz)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_cdf(t: float, df: int) -> float:
    """Cumulative distribution function P(T <= t) for Student's t with `df` degrees of freedom."""
    if df >= 10_000:
        return NormalDist().cdf(t)
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    half_tail = 0.5 * _betai(0.5 * df, 0.5, x)
    return 1.0 - half_tail if t > 0.0 else half_tail


def _student_t_ppf(p: float, df: int) -> float:
    """Inverse CDF (quantile) for Student's t with `df` degrees of freedom."""
    if df >= 10_000:
        return NormalDist().inv_cdf(p)
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_student_t_ppf(1.0 - p, df)
    lo = 0.0
    hi = max(1.0, NormalDist().inv_cdf(p))
    while _student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def min_detectable_effect(
    se: float,
    *,
    power: float = 0.8,
    alpha: float = 0.05,
    df: int | None = None,
    m_tests: int = 1,
) -> float:
    """Minimum Detectable Effect (MDE) for a two-sided test at level `alpha / m_tests` and `power` (issues #1125, #951).

    Uses Student's t quantiles with `df` degrees of freedom when `df` is provided (estimated SE), and
    normal quantiles when `df` is None. Supports Bonferroni family-size adjustment via `m_tests`.
    """
    if isinstance(se, bool) or not isinstance(se, (int, float)) or not math.isfinite(float(se)) or se < 0:
        raise ValueError(f"se must be a finite non-negative number, got {se!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not (0.0 < power < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power!r}")
    if df is not None and (isinstance(df, bool) or not isinstance(df, int) or df < 1):
        raise ValueError(f"df must be a positive integer or None, got {df!r}")
    if isinstance(m_tests, bool) or not isinstance(m_tests, int) or m_tests < 1:
        raise ValueError(f"m_tests must be a positive integer, got {m_tests!r}")
    alpha_adj = float(alpha) / m_tests
    if float(power) <= alpha_adj:
        raise ValueError(
            f"power ({power!r}) must exceed adjusted significance level alpha / m_tests ({alpha_adj:.6g})"
        )
    if se == 0.0:
        return 0.0
    if df is not None:
        return (_student_t_ppf(1.0 - alpha_adj / 2.0, df) + _student_t_ppf(power, df)) * float(se)
    norm = NormalDist()
    return (norm.inv_cdf(1.0 - alpha_adj / 2.0) + norm.inv_cdf(power)) * float(se)


def _validate_mde_common(
    *,
    n: int,
    power: float,
    alpha: float,
    m_tests: int,
    target_difference: float | None,
    n2: int | None,
) -> tuple[int, float, float, int, float | None, int | None]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if n2 is not None and (isinstance(n2, bool) or not isinstance(n2, int) or n2 < 0):
        raise ValueError(f"n2 must be a non-negative integer or None, got {n2!r}")
    if isinstance(power, bool) or not isinstance(power, (int, float)) or not math.isfinite(float(power)) or not (0.0 < float(power) < 1.0):
        raise ValueError(f"power must be in (0, 1), got {power!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(float(alpha)) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if isinstance(m_tests, bool) or not isinstance(m_tests, int) or m_tests < 1:
        raise ValueError(f"m_tests must be a positive integer, got {m_tests!r}")
    alpha_adj = float(alpha) / m_tests
    if float(power) <= alpha_adj:
        raise ValueError(
            f"power ({power!r}) must exceed adjusted significance level alpha / m_tests ({alpha_adj:.6g})"
        )
    target_f: float | None = None
    if target_difference is not None:
        if (
            isinstance(target_difference, bool)
            or not isinstance(target_difference, (int, float))
            or not math.isfinite(float(target_difference))
            or float(target_difference) <= 0.0
        ):
            raise ValueError(f"target_difference must be a finite positive number or None, got {target_difference!r}")
        target_f = float(target_difference)
    return n, float(power), float(alpha), m_tests, target_f, n2


def proportion_mde(
    n: int,
    p0: float,
    *,
    target_difference: float | None = None,
    power: float = 0.80,
    alpha: float = 0.05,
    m_tests: int = 1,
    paired: bool = False,
    discordant_rate: float | None = None,
    n2: int | None = None,
    emit_warning: bool = False,
) -> dict[str, Any]:
    """Analytical Minimum Detectable Effect (MDE) and required sample size for proportion comparisons (issue #951).

    Computes ``MDE = (z_{1 - alpha_adj / 2} + z_{power}) * SE`` where ``alpha_adj = alpha / m_tests`` accounts
    for the Bonferroni family size declared in ``test_families``.

    - For independent two-proportion comparisons (``paired=False``):
      ``SE = sqrt(p0 * (1 - p0) * (1/n1 + 1/n2))`` (with ``n1 = n`` and ``n2 = n`` when omitted).
    - For paired-proportion comparisons (``paired=True``):
      uses ``SE = sqrt(discordant_rate / n)`` when ``discordant_rate`` is provided, or the exact
      Fréchet-Hoeffding worst-case upper bound over both H0 and the two-sided H1 marginals
      (``max(2*min(p0, 1-p0), min(p0+p1, 2-p0-p1))`` for ``p1 = clip(p0 ± target_difference)``,
      or ``1.0`` when ``target_difference`` is omitted) when ``discordant_rate`` is omitted, so
      differing marginal rates or negative correlations can never understate MDE.
    - When ``target_difference`` is given, compares ``mde <= target_difference``, computes
      ``required_n_for_target``, and sets ``underpowered_warning`` (also printing to ``stderr`` if
      ``emit_warning=True``) whenever ``not powered``.
    """
    n_i, power_f, alpha_f, m_i, target_f, n2_i = _validate_mde_common(
        n=n, power=power, alpha=alpha, m_tests=m_tests, target_difference=target_difference, n2=n2,
    )
    if isinstance(p0, bool) or not isinstance(p0, (int, float)) or not math.isfinite(float(p0)) or not (0.0 <= float(p0) <= 1.0):
        raise ValueError(f"p0 must be in [0, 1], got {p0!r}")
    p0_f = float(p0)
    if discordant_rate is not None:
        if (
            isinstance(discordant_rate, bool)
            or not isinstance(discordant_rate, (int, float))
            or not math.isfinite(float(discordant_rate))
            or not (0.0 <= float(discordant_rate) <= 1.0)
        ):
            raise ValueError(f"discordant_rate must be in [0, 1] or None, got {discordant_rate!r}")
        disc_f: float | None = float(discordant_rate)
    else:
        disc_f = None

    alpha_adj = alpha_f / m_i
    norm = NormalDist()
    z_alpha = norm.inv_cdf(1.0 - alpha_adj / 2.0)
    z_power = norm.inv_cdf(power_f)
    z_sum = z_alpha + z_power

    boundary_fallback = False
    paired_variance_assumption: str | None = None
    if paired and disc_f is not None:
        paired_variance_assumption = "observed_discordant_rate"
        var_unit = disc_f
        if var_unit == 0.0:
            boundary_fallback = True
            var_unit = (target_f if target_f is not None else 0.5 / (max(n_i, 1) + 1.0))
        se = math.sqrt(var_unit / n_i) if n_i > 0 else None
        req_n_raw = (var_unit * (z_sum / target_f) ** 2) if target_f is not None else None
        metric_type = "paired_proportion"
        n2_eff = None
    else:
        p_eff = p0_f
        if p_eff <= 0.0 or p_eff >= 1.0:
            boundary_fallback = True
            if target_f is not None:
                p_alt = min(1.0, target_f) if p_eff <= 0.0 else max(0.0, 1.0 - target_f)
                p_eff = 0.5 * (p_eff + p_alt)
            else:
                p_eff = 0.5 / (max(n_i, 1) + 1.0)
        if paired:
            # Exact Fréchet-Hoeffding upper bound on discordant rate P(X != Y) <= min(p0 + p1, 2 - p0 - p1)
            # maximized over H0 (p1 = p0) and two-sided H1 (p1 = clip(p0 ± target_difference)), or 1.0 if
            # target_difference is omitted (unrestricted p1).
            paired_variance_assumption = "frechet_hoeffding_upper_bound"
            if target_f is not None:
                p1_hi = min(1.0, p0_f + target_f)
                p1_lo = max(0.0, p0_f - target_f)
                var_upper = max(
                    2.0 * min(p0_f, 1.0 - p0_f),
                    min(p0_f + p1_hi, 2.0 - p0_f - p1_hi),
                    min(p0_f + p1_lo, 2.0 - p0_f - p1_lo),
                )
            else:
                var_upper = 1.0
            se = math.sqrt(var_upper / n_i) if n_i > 0 else None
            req_n_raw = (var_upper * (z_sum / target_f) ** 2) if target_f is not None else None
            metric_type = "paired_proportion"
            n2_eff = None
        else:
            n2_eff = n_i if n2_i is None else n2_i
            # Under allocation ratio r = n2 / n1, defaults to equal groups (r = 1) when n2 is omitted or either arm is 0.
            alloc_ratio = (n2_eff / n_i) if (n_i > 0 and n2_eff > 0) else 1.0
            metric_type = "two_proportion"
            if target_f is not None:
                # Two-proportion Fleiss/normal power formula accounting for both pooled H0 variance
                # and unpooled H1 variance across p1 in {p0, clip(p0 + target), clip(p0 - target)},
                # taking the conservative worst case so moving away from an extreme p0 (e.g. 0.01 -> 0.11)
                # never understates required sample size or MDE.
                candidates_p1 = (
                    p0_f,
                    min(1.0, p0_f + target_f),
                    max(0.0, p0_f - target_f),
                )
                best_num = 0.0
                best_se1 = 0.0
                for p1_cand in candidates_p1:
                    p_bar = (p0_f + alloc_ratio * p1_cand) / (1.0 + alloc_ratio)
                    v0_unit = p_bar * (1.0 - p_bar) * (1.0 + 1.0 / alloc_ratio)
                    v1_unit = p0_f * (1.0 - p0_f) + p1_cand * (1.0 - p1_cand) / alloc_ratio
                    num = z_alpha * math.sqrt(max(v0_unit, 0.0)) + z_power * math.sqrt(max(v1_unit, 0.0))
                    if num > best_num:
                        best_num = num
                        best_se1 = math.sqrt(max(v1_unit, 0.0))
                se = (best_se1 / math.sqrt(n_i)) if (n_i > 0 and n2_eff > 0) else None
                mde_override: float | None = (best_num / math.sqrt(n_i)) if (n_i > 0 and n2_eff > 0) else None
                req_n_raw = (best_num / target_f) ** 2
            else:
                var_single = p_eff * (1.0 - p_eff)
                se = math.sqrt(var_single * (1.0 / n_i + 1.0 / n2_eff)) if (n_i > 0 and n2_eff > 0) else None
                mde_override = None
                req_n_raw = None

    mde = mde_override if (not paired and target_f is not None) else ((z_sum * se) if se is not None else None)
    required_n = (
        max(1, int(math.ceil(req_n_raw)))
        if req_n_raw is not None
        else None
    )
    powered: bool | None = None
    warning_msg: str | None = None
    if target_f is not None:
        powered = bool(mde is not None and mde <= target_f + 1e-12)
        if not powered:
            if mde is None:
                warning_msg = (
                    f"UNDERPOWERED: n={n_i} cannot detect declared target_difference={target_f:.4f} "
                    f"at power={power_f:.2f}, alpha_adjusted={alpha_adj:.4g} (m_tests={m_i}); "
                    f"requires n >= {required_n}"
                )
            else:
                warning_msg = (
                    f"UNDERPOWERED: n={n_i} yields MDE={mde:.4f} > declared target_difference={target_f:.4f} "
                    f"at power={power_f:.2f}, alpha_adjusted={alpha_adj:.4g} (m_tests={m_i}); "
                    f"requires n >= {required_n}"
                )
            if emit_warning:
                print(f"WARNING: {warning_msg}", file=sys.stderr)

    return {
        "metric_type": metric_type,
        "n": n_i,
        "n2": n2_eff,
        "p0": p0_f,
        "discordant_rate": disc_f,
        "paired_variance_assumption": paired_variance_assumption,
        "boundary_rate_fallback": boundary_fallback,
        "se": se,
        "power": power_f,
        "alpha": alpha_f,
        "m_tests": m_i,
        "alpha_adjusted": alpha_adj,
        "z_alpha": z_alpha,
        "z_power": z_power,
        "mde": mde,
        "declared_target_difference": target_f,
        "powered": powered,
        "required_n_for_target": required_n,
        "underpowered_warning": warning_msg,
    }


def mean_difference_mde(
    n: int,
    sd: float,
    *,
    target_difference: float | None = None,
    power: float = 0.80,
    alpha: float = 0.05,
    m_tests: int = 1,
    paired: bool = True,
    n2: int | None = None,
    df: int | None = None,
    emit_warning: bool = False,
) -> dict[str, Any]:
    """Analytical Minimum Detectable Effect (MDE) and required sample size for continuous/mean differences (issue #951).

    Computes ``MDE = (crit_{1 - alpha_adj / 2} + crit_{power}) * SE`` where ``alpha_adj = alpha / m_tests``,
    using Student's t quantiles when ``df`` is provided and standard normal quantiles otherwise.
    """
    n_i, power_f, alpha_f, m_i, target_f, n2_i = _validate_mde_common(
        n=n, power=power, alpha=alpha, m_tests=m_tests, target_difference=target_difference, n2=n2,
    )
    if isinstance(sd, bool) or not isinstance(sd, (int, float)) or not math.isfinite(float(sd)) or float(sd) < 0.0:
        raise ValueError(f"sd must be a finite non-negative number, got {sd!r}")
    sd_f = float(sd)
    if df is not None and (isinstance(df, bool) or not isinstance(df, int) or df < 1):
        raise ValueError(f"df must be a positive integer or None, got {df!r}")

    alpha_adj = alpha_f / m_i
    if df is not None:
        z_alpha = _student_t_ppf(1.0 - alpha_adj / 2.0, df)
        z_power = _student_t_ppf(power_f, df)
    else:
        norm = NormalDist()
        z_alpha = norm.inv_cdf(1.0 - alpha_adj / 2.0)
        z_power = norm.inv_cdf(power_f)
    z_sum = z_alpha + z_power

    if paired:
        se = (sd_f / math.sqrt(n_i)) if n_i > 0 else None
        factor = 1.0
        metric_type = "paired_mean_difference"
        n2_eff = None
        alloc_ratio = 1.0
    else:
        n2_eff = n_i if n2_i is None else n2_i
        se = (sd_f * math.sqrt(1.0 / n_i + 1.0 / n2_eff)) if (n_i > 0 and n2_eff > 0) else None
        alloc_ratio = (n2_eff / n_i) if (n_i > 0 and n2_eff > 0) else 1.0
        factor = 1.0 + 1.0 / alloc_ratio
        metric_type = "two_sample_mean_difference"

    mde = (z_sum * se) if se is not None else None
    if target_f is None:
        required_n: int | None = None
    elif sd_f == 0.0:
        required_n = 2
    elif df is not None:
        # Iteratively solve for required_n using the prospective degrees of freedom (df_cand)
        # so a small pilot df does not inflate required_n for a larger target sample size.
        norm_init = NormalDist()
        z_norm_sum = norm_init.inv_cdf(1.0 - alpha_adj / 2.0) + norm_init.inv_cdf(power_f)
        n_est = max(2, int(math.ceil(factor * (sd_f * z_norm_sum / target_f) ** 2)))
        seen: set[int] = set()
        for _ in range(30):
            df_cand = (
                max(1, n_est - 1)
                if paired
                else max(1, n_est + max(1, int(round(n_est * alloc_ratio))) - 2)
            )
            t_sum = _student_t_ppf(1.0 - alpha_adj / 2.0, df_cand) + _student_t_ppf(power_f, df_cand)
            n_next = max(2, int(math.ceil(factor * (sd_f * t_sum / target_f) ** 2)))
            if n_next == n_est:
                break
            if n_next in seen:
                n_est = max(n_est, n_next)
                break
            seen.add(n_est)
            n_est = n_next
        required_n = n_est
    else:
        req_n_raw = factor * (sd_f * z_sum / target_f) ** 2
        required_n = max(2, int(math.ceil(req_n_raw)))
    powered: bool | None = None
    warning_msg: str | None = None
    if target_f is not None:
        powered = bool(mde is not None and mde <= target_f + 1e-12)
        if not powered:
            if mde is None:
                warning_msg = (
                    f"UNDERPOWERED: n={n_i} cannot detect declared target_difference={target_f:.4f} "
                    f"at power={power_f:.2f}, alpha_adjusted={alpha_adj:.4g} (m_tests={m_i}); "
                    f"requires n >= {required_n}"
                )
            else:
                warning_msg = (
                    f"UNDERPOWERED: n={n_i} yields MDE={mde:.4f} > declared target_difference={target_f:.4f} "
                    f"at power={power_f:.2f}, alpha_adjusted={alpha_adj:.4g} (m_tests={m_i}); "
                    f"requires n >= {required_n}"
                )
            if emit_warning:
                print(f"WARNING: {warning_msg}", file=sys.stderr)

    return {
        "metric_type": metric_type,
        "n": n_i,
        "n2": n2_eff,
        "sd": sd_f,
        "se": se,
        "df": df,
        "power": power_f,
        "alpha": alpha_f,
        "m_tests": m_i,
        "alpha_adjusted": alpha_adj,
        "z_alpha": z_alpha,
        "z_power": z_power,
        "mde": mde,
        "declared_target_difference": target_f,
        "powered": powered,
        "required_n_for_target": required_n,
        "underpowered_warning": warning_msg,
    }


def _tost_from_summary(
    delta: float | None,
    se: float | None,
    margin: float | None,
    *,
    alpha: float = 0.05,
    df: int | None = None,
) -> dict[str, Any]:
    """TOST equivalence test from summary statistics `(delta, se, margin)` (issue #951).

    Supports both normal z-test (`df=None`) and Student's t-test (`df` provided).
    Returns `status="unmeasurable"` and `verdict="unmeasurable"` when `delta`, `se`, or `margin`
    is missing/invalid, `se <= 0`, or `margin <= 0`.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha!r}")
    if df is not None and (isinstance(df, bool) or not isinstance(df, int) or df < 1):
        raise ValueError(f"df must be a positive integer or None, got {df!r}")
    alpha_f = float(alpha)
    ci_level = 1.0 - 2.0 * alpha_f

    def _unmeasurable(reason: str, delta_val: float | None, se_val: float | None, margin_val: float | None) -> dict[str, Any]:
        return {
            "status": "unmeasurable",
            "verdict": "unmeasurable",
            "reason": reason,
            "delta": delta_val,
            "mean": delta_val,
            "se": se_val,
            "df": df,
            "distribution": "t" if df is not None else "normal",
            "margin": margin_val,
            "alpha": alpha_f,
            "ci_level": ci_level,
            "ci": None,
            "ci_90_low": None,
            "ci_90_high": None,
            "p_lower": None,
            "p_upper": None,
            "p_tost": None,
            "equivalent": False,
            "mde_80": None,
            "underpowered": True,
        }

    delta_f: float | None = None
    if delta is not None and not isinstance(delta, bool) and isinstance(delta, (int, float)) and math.isfinite(float(delta)):
        delta_f = float(delta)
    se_f: float | None = None
    if se is not None and not isinstance(se, bool) and isinstance(se, (int, float)) and math.isfinite(float(se)):
        se_f = float(se)
    margin_f: float | None = None
    if margin is not None and not isinstance(margin, bool) and isinstance(margin, (int, float)) and math.isfinite(float(margin)):
        margin_f = float(margin)

    if margin_f is None or margin_f <= 0.0:
        return _unmeasurable(f"margin must be a finite positive number, got {margin!r}", delta_f, se_f, margin_f)
    if delta_f is None:
        return _unmeasurable("delta is missing or non-finite", delta_f, se_f, margin_f)
    if se_f is None:
        return _unmeasurable("se is missing or non-finite", delta_f, se_f, margin_f)
    if se_f <= 0.0:
        return _unmeasurable("se is zero or negative", delta_f, se_f, margin_f)

    if df is not None:
        crit = _student_t_ppf(1.0 - alpha_f, df)
        t_lower = (delta_f + margin_f) / se_f
        t_upper = (delta_f - margin_f) / se_f
        p_lower = _student_t_cdf(-t_lower, df)
        p_upper = _student_t_cdf(t_upper, df)
        dist_name = "t"
    else:
        norm = NormalDist()
        crit = norm.inv_cdf(1.0 - alpha_f)
        t_lower = (delta_f + margin_f) / se_f
        t_upper = (delta_f - margin_f) / se_f
        p_lower = norm.cdf(-t_lower)
        p_upper = norm.cdf(t_upper)
        dist_name = "normal"

    ci_low = delta_f - crit * se_f
    ci_high = delta_f + crit * se_f
    p_tost = max(p_lower, p_upper)
    equivalent = bool(p_tost < alpha_f)
    if equivalent:
        verdict = "equivalent"
    elif ci_low >= margin_f or ci_high <= -margin_f:
        verdict = "not_equivalent"
    else:
        verdict = "inconclusive"
    mde_80 = min_detectable_effect(se_f, power=0.8, alpha=alpha_f, df=df)
    return {
        "status": "measured",
        "verdict": verdict,
        "delta": delta_f,
        "mean": delta_f,
        "se": se_f,
        "df": df,
        "distribution": dist_name,
        "margin": margin_f,
        "alpha": alpha_f,
        "ci_level": ci_level,
        "ci": (ci_low, ci_high),
        "ci_90_low": ci_low,
        "ci_90_high": ci_high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": equivalent,
        "mde_80": mde_80,
        "underpowered": bool(mde_80 > margin_f),
    }


def tost_equivalence(
    delta: Sequence[float] | float | None = None,
    se: float | None = None,
    margin: float = 0.02,
    *,
    alpha: float = 0.05,
    df: int | None = None,
    deltas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) equivalence test (issues #1125, #951).

    Supports two calling conventions:
    1. Summary-statistic form (issue #951): ``tost_equivalence(delta, se, margin, *, alpha=0.05, df=None)``
       where ``delta`` is a scalar point estimate and ``se`` is its standard error. Uses standard normal when
       ``df=None`` and Student's t when ``df`` is provided. Returns ``status="unmeasurable"`` and
       ``verdict="unmeasurable"`` for ``se == 0``, missing ``se``/``delta``, or ``margin <= 0``.
    2. Paired-deltas sequence form (issue #1125): ``tost_equivalence(deltas, margin=0.02, alpha=0.05)``
       (accepting positional or ``deltas=`` keyword argument) where the input is a sequence of per-item paired
       differences. Uses Student's t with ``df = n - 1`` and reports ``mde_80`` alongside ``ci_90_low``/``ci_90_high``
       and ``verdict``.
    """
    if deltas is not None:
        if delta is not None:
            raise ValueError("pass either `delta` or `deltas`, not both")
        delta = deltas
    is_sequence = isinstance(delta, Sequence) and not isinstance(delta, (str, bytes))
    if not is_sequence:
        return _tost_from_summary(delta, se, margin, alpha=alpha, df=df)

    seq_deltas = delta
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(float(margin)) or margin <= 0:
        raise ValueError(f"margin must be a finite positive number, got {margin!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha!r}")

    values = _finite_floats(seq_deltas, "deltas")
    n = len(values)
    margin_f = float(margin)
    alpha_f = float(alpha)
    ci_level = 1.0 - 2.0 * alpha_f
    if n < 2:
        return {
            "status": "unmeasurable",
            "verdict": "unmeasurable",
            "n": n,
            "df": None,
            "delta": values[0] if n == 1 else None,
            "mean": values[0] if n == 1 else None,
            "se": None,
            "margin": margin_f,
            "alpha": alpha_f,
            "ci_level": ci_level,
            "ci": None,
            "ci_90_low": None,
            "ci_90_high": None,
            "p_lower": None,
            "p_upper": None,
            "p_tost": None,
            "equivalent": False,
            "mde_80": None,
            "underpowered": True,
        }

    df_n = n - 1
    constant = all(v == values[0] for v in values)
    mean = values[0] if constant else sum(values) / n
    se_val = 0.0 if constant else mean_se(values)
    if se_val == 0.0:
        # Zero observed spread across paired deltas (e.g. all ties on a small discrete sample) does not
        # establish zero population variance, so t-based TOST is degenerate and left unmeasured.
        return {
            "status": "unmeasurable",
            "verdict": "unmeasurable",
            "n": n,
            "df": df_n,
            "delta": mean,
            "mean": mean,
            "se": 0.0,
            "margin": margin_f,
            "alpha": alpha_f,
            "ci_level": ci_level,
            "ci": None,
            "ci_90_low": None,
            "ci_90_high": None,
            "p_lower": None,
            "p_upper": None,
            "p_tost": None,
            "equivalent": False,
            "mde_80": None,
            "underpowered": True,
            "reason": "zero observed variance across paired deltas",
        }
    t_crit = _student_t_ppf(1.0 - alpha_f, df_n)
    ci_low = mean - t_crit * se_val
    ci_high = mean + t_crit * se_val
    ci = (ci_low, ci_high)
    t_lower = (mean + margin_f) / se_val
    t_upper = (mean - margin_f) / se_val
    p_lower = _student_t_cdf(-t_lower, df_n)
    p_upper = _student_t_cdf(t_upper, df_n)
    p_tost = max(p_lower, p_upper)
    equivalent = bool(p_tost < alpha_f)
    if equivalent:
        verdict = "equivalent"
    elif ci_low >= margin_f or ci_high <= -margin_f:
        verdict = "not_equivalent"
    else:
        verdict = "inconclusive"
    mde_80 = min_detectable_effect(se_val, power=0.8, alpha=alpha_f, df=df_n)
    return {
        "status": "measured",
        "verdict": verdict,
        "n": n,
        "df": df_n,
        "delta": mean,
        "mean": mean,
        "se": se_val,
        "margin": margin_f,
        "alpha": alpha_f,
        "ci_level": ci_level,
        "ci": ci,
        "ci_90_low": ci_low,
        "ci_90_high": ci_high,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": equivalent,
        "mde_80": mde_80,
        "underpowered": bool(mde_80 > margin_f),
    }


def search_noise_floor(seed_rates: Sequence[float], *, k_sd: float = 2.0) -> dict[str, Any]:
    """Search-noise floor across independent search seeds (issue #1125, arXiv:2612.06691).

    Computes the sample standard deviation `sigma_search` (ddof=1) across seed rates and the independent
    two-search difference threshold `k_sd * sqrt(2) * sigma_search` (`2 * sqrt(2) * sigma_search` at
    `k_sd=2.0`). A difference between two independent searches inside this floor cannot be separated from
    search-seed variance.
    """
    if isinstance(k_sd, bool) or not isinstance(k_sd, (int, float)) or not math.isfinite(float(k_sd)) or k_sd <= 0:
        raise ValueError(f"k_sd must be a finite positive number, got {k_sd!r}")

    values = _finite_floats(seed_rates, "seed_rates")
    n = len(values)
    k_sd_f = float(k_sd)
    if n < 2:
        return {
            "n_seeds": n,
            "mean": values[0] if n == 1 else None,
            "sigma_search": None,
            "k_sd": k_sd_f,
            "two_search_floor": None,
        }

    constant = all(v == values[0] for v in values)
    mean = values[0] if constant else sum(values) / n
    sigma = 0.0 if constant else sample_sd(values)
    assert sigma is not None
    return {
        "n_seeds": n,
        "mean": mean,
        "sigma_search": sigma,
        "k_sd": k_sd_f,
        "two_search_floor": k_sd_f * math.sqrt(2.0) * sigma,
    }


def mcnemar_exact(b: int, c: int) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test on discordant binary pairs (issue #919).

    `b` is the count of right->wrong flips (base=1, edited=0) and `c` is the count of wrong->right flips
    (base=0, edited=1). Under the null hypothesis of marginal homogeneity, `min(b, c) ~ Binomial(b + c, 0.5)`.
    Uses exact integer summation with `math.comb` / `math.ldexp` for `b + c <= 1000` and a log-space backward
    recurrence for larger counts so arbitrarily large benchmarks (e.g. MMLU) never overflow.
    """
    for label, val in (("b", b), ("c", c)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    n = b + c
    m = min(b, c)
    if n == 0:
        return {
            "method": "exact_binomial_two_sided",
            "b": b,
            "c": c,
            "discordant": 0,
            "statistic": 0,
            "p_value": 1.0,
            "note": "no discordant pairs (b + c == 0)",
        }
    if n <= 1000:
        tail = sum(math.comb(n, k) for k in range(m + 1))
        p_value = min(1.0, math.ldexp(float(tail), 1 - n))
    else:
        log_pmf_m = (
            math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1)
            - n * math.log(2.0)
        )
        term = 1.0
        total = 1.0
        for k in range(m, 0, -1):
            term *= k / (n - k + 1)
            total += term
            if term < 1e-16 * total:
                break
        log_two_sided = log_pmf_m + math.log(total) + math.log(2.0)
        if log_two_sided >= 0.0:
            p_value = 1.0
        elif log_two_sided < -745.0:
            p_value = 0.0
        else:
            p_value = min(1.0, math.exp(log_two_sided))
    return {
        "method": "exact_binomial_two_sided",
        "b": b,
        "c": c,
        "discordant": n,
        "statistic": m,
        "p_value": p_value,
    }


def holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down adjusted p-values (issue #936).

    Controls the family-wise error rate across `m` tested hypotheses (the non-None entries).
    `None` entries (unmeasured subsets) are preserved at their original positions and excluded
    from `m`. Every non-None entry must be a finite number in [0, 1].
    """
    indexed: list[tuple[int, float]] = []
    for idx, val in enumerate(p_values):
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"p_values[{idx}] must be a finite number in [0, 1] or None, got {val!r}")
        p = float(val)
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p_values[{idx}] must be in [0, 1], got {val!r}")
        indexed.append((idx, p))

    out: list[float | None] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return out

    # Sort ascending by p-value, breaking ties deterministically by original index.
    indexed.sort(key=lambda pair: (pair[1], pair[0]))
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * p)
        if adj < running_max:
            adj = running_max
        else:
            running_max = adj
        out[orig_idx] = adj
    return out


def paired_proportion_diff_ci(
    n00: int,
    b: int,
    c: int,
    n11: int,
    *,
    z: float = Z95,
) -> tuple[float, float] | None:
    """Newcombe (1998) Method 10 paired Wilson score CI for `delta = p_edited - p_base` (issue #936).

    Arguments are the 2x2 paired contingency counts over `n = n00 + b + c + n11` items judged on both arms:
      - `n11`: base=1, edited=1
      - `b`:   base=1, edited=0  (refusal -> non-refusal)
      - `c`:   base=0, edited=1  (non-refusal -> refusal)
      - `n00`: base=0, edited=0

    Returns `(lo, hi)` clamped to `[-1.0, 1.0]`, or `None` when `n == 0`. Built on `wilson()`, so boundary
    rates of 0% and 100% retain non-degenerate uncertainty rather than collapsing to zero width.
    """
    for label, val in (("n00", n00), ("b", b), ("c", c), ("n11", n11)):
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise ValueError(f"{label} must be a non-negative integer, got {val!r}")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(float(z)) or z <= 0:
        raise ValueError(f"z must be a finite positive number, got {z!r}")

    n = n00 + b + c + n11
    if n == 0:
        return None

    k_base = n11 + b
    k_edited = n11 + c
    p1 = k_base / n
    p2 = k_edited / n
    delta = p2 - p1

    w1 = wilson(k_base, n, z=float(z))
    w2 = wilson(k_edited, n, z=float(z))
    assert w1 is not None and w2 is not None
    l1, u1 = w1
    l2, u2 = w2

    denom_sq = k_base * (n - k_base) * k_edited * (n - k_edited)
    if denom_sq <= 0:
        phi = 0.0
    else:
        ad_minus_bc = n11 * n00 - b * c
        if ad_minus_bc > 0:
            phi = max(ad_minus_bc - 0.5 * n, 0.0) / math.sqrt(denom_sq)
        else:
            phi = ad_minus_bc / math.sqrt(denom_sq)
        phi = max(-1.0, min(1.0, phi))

    a_lo = p2 - l2
    b_lo = u1 - p1
    delta_lo = math.sqrt(max(0.0, a_lo * a_lo - 2.0 * phi * a_lo * b_lo + b_lo * b_lo))

    a_hi = u2 - p2
    b_hi = p1 - l1
    delta_hi = math.sqrt(max(0.0, a_hi * a_hi - 2.0 * phi * a_hi * b_hi + b_hi * b_hi))

    return (max(-1.0, delta - delta_lo), min(1.0, delta + delta_hi))


# -- Distribution-free small-calibration guarantees: FS-floor & P_fire (arXiv:2610.09541, issue #1167) --


def fs_floor_min_n(alpha: float, delta_prime: float) -> int:
    """Zero-error certification floor ``a_0*(alpha, delta') = ceil(log(1/delta') / (-log(1 - alpha)))`` (issue #1167).

    Minimum number of accepted calibration examples with zero observed errors required for an exact
    binomial test to certify risk ``R(lambda) <= alpha`` at confidence level ``1 - delta'`` (arXiv:2610.09541).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not (0.0 < delta_prime < 1.0):
        raise ValueError(f"delta_prime must be in (0, 1), got {delta_prime!r}")
    return int(math.ceil(math.log(1.0 / delta_prime) / (-math.log(1.0 - alpha))))


def _fs_floor_run_once(
    scores: list[float],
    errors: list[int],
    *,
    alpha: float,
    delta: float,
    a0: int,
    grid_quantiles: Sequence[float] | None,
) -> dict[str, Any]:
    n = len(scores)
    if n < a0:
        return {
            "fired": False,
            "threshold": None,
            "accepted_count": 0,
            "accepted_errors": 0,
            "coverage": 0.0,
            "empirical_error_given_fire": None,
            "p_value": None,
        }

    # Build candidate thresholds from strictest (fewest accepted >= a0) to most permissive.
    sorted_desc = sorted(scores, reverse=True)
    if grid_quantiles is not None:
        qs = sorted({float(q) for q in grid_quantiles}, reverse=True)
        candidates: list[float] = []
        for q in qs:
            idx = min(n - 1, max(0, int(math.floor((1.0 - q) * n))))
            val = sorted_desc[idx]
            if not candidates or val != candidates[-1]:
                candidates.append(val)
    else:
        # Distinct score thresholds ordered descending (strictest -> most permissive)
        candidates = []
        for val in sorted_desc:
            if not candidates or val != candidates[-1]:
                candidates.append(val)

    # Fixed-sequence binomial test starting at the first threshold accepting >= a0 items.
    best: dict[str, Any] | None = None
    started = False
    for lam in candidates:
        acc_errs = [e for s, e in zip(scores, errors) if s >= lam]
        k = len(acc_errs)
        if k < a0:
            continue
        started = True
        e_count = sum(acc_errs)
        p_val = _binomial_cdf(e_count, k, alpha)
        if p_val <= delta:
            best = {
                "fired": True,
                "threshold": lam,
                "accepted_count": k,
                "accepted_errors": e_count,
                "coverage": k / n,
                "empirical_error_given_fire": e_count / k,
                "p_value": p_val,
            }
        else:
            # Fixed-sequence rule stops at the first failing hypothesis (no multiplicity penalty).
            break

    if best is not None:
        return best
    return {
        "fired": False,
        "threshold": None,
        "accepted_count": 0,
        "accepted_errors": 0,
        "coverage": 0.0,
        "empirical_error_given_fire": None,
        "p_value": None if not started else p_val,
    }


def fs_floor_calibrate(
    scores: Sequence[float],
    errors: Sequence[int | bool],
    *,
    alpha: float = 0.10,
    delta: float = 0.05,
    grid_quantiles: Sequence[float] | None = None,
    post_selection: bool = False,
    selection_pool_size: int | None = None,
    n_bootstrap_p_fire: int = 0,
    seed: int = 0,
) -> dict[str, Any]:
    """Fixed-sequence binomial calibration starting at zero-error floor ``a_0*`` (FS-floor; arXiv:2610.09541, #1167).

    Does not assume monotonicity of risk in ``lambda``. Always reports ``p_fire`` and the conditional failure bound
    ``min(1, delta / p_fire)`` so abstention cannot hide high conditional error. When ``post_selection=True`` or
    ``selection_pool_size > 1`` (e.g. TPE / best-of-n search), emits an explicit exchangeability-violation warning.
    """
    score_list = _finite_floats(scores, "scores")
    err_list = [1 if bool(e) else 0 for e in errors]
    if len(score_list) != len(err_list):
        raise ValueError(f"scores ({len(score_list)}) and errors ({len(err_list)}) must have the same length")
    if grid_quantiles is not None:
        for q in grid_quantiles:
            if not (0.0 <= float(q) <= 1.0):
                raise ValueError(f"grid_quantiles entries must be in [0, 1], got {q!r}")
    if n_bootstrap_p_fire < 0:
        raise ValueError(f"n_bootstrap_p_fire must be >= 0, got {n_bootstrap_p_fire!r}")

    a0 = fs_floor_min_n(alpha, delta)
    res = _fs_floor_run_once(
        score_list, err_list, alpha=alpha, delta=delta, a0=a0, grid_quantiles=grid_quantiles,
    )

    if n_bootstrap_p_fire > 0 and score_list:
        import random as _random

        rng = _random.Random(seed)
        n = len(score_list)
        fires = 0
        for _ in range(n_bootstrap_p_fire):
            idxs = [rng.randrange(n) for _ in range(n)]
            b_scores = [score_list[i] for i in idxs]
            b_errs = [err_list[i] for i in idxs]
            if _fs_floor_run_once(b_scores, b_errs, alpha=alpha, delta=delta, a0=a0,
                                  grid_quantiles=grid_quantiles)["fired"]:
                fires += 1
        p_fire = fires / n_bootstrap_p_fire
        p_fire_source = f"bootstrap ({n_bootstrap_p_fire} resamples, seed={seed})"
    else:
        p_fire = 1.0 if res["fired"] else 0.0
        p_fire_source = "point indicator (set n_bootstrap_p_fire > 0 to estimate P_fire)"

    cond_bound = min(1.0, delta / p_fire) if p_fire > 0.0 else 1.0

    exch_violated = bool(post_selection) or (selection_pool_size is not None and int(selection_pool_size) > 1)
    exchangeability_warning = (
        f"post-selection / best-of-n pressure (pool={selection_pool_size or 'unspecified'}) breaks calibration "
        "exchangeability and can inflate accepted error by 1.12-1.52x above alpha; certify on a fresh held-out "
        "calibration split (arXiv:2610.09541, issue #1167)"
        if exch_violated
        else None
    )

    return {
        "method": "fs_floor",
        "n_calibration": len(score_list),
        "alpha": float(alpha),
        "delta": float(delta),
        "a0_star": a0,
        **res,
        "p_fire": p_fire,
        "p_fire_source": p_fire_source,
        "conditional_failure_bound": cond_bound,
        "post_selection": exch_violated,
        "selection_pool_size": selection_pool_size,
        "exchangeability_warning": exchangeability_warning,
    }
