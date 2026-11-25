"""Statistical reporting helpers (docs/proposal.md 7-A-5, issue #12).

Ratio metrics carry a Wilson score interval, and the 2 SE floor says what size of gap
can be called a difference. A gap inside the floor is not a result: the point estimate
is reported with the floor next to it so it cannot be read as a difference.

The Bonferroni threshold is the decision rule for a run that makes m tests
(`scripts/paired_compare.py` uses it, and `extract/select.py` uses the 2 SE floor for
the layer choice, issue #19).
"""

from __future__ import annotations

import math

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
