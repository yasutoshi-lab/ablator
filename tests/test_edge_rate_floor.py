"""Two rates at the ends (0% and 100%) keep an uncertainty that follows their counts: one item a side, or exact
bounds that overlap after the correction, is not a decided difference (issue #849). CPU only."""

import pytest

from ablator.evaluate.stats import FLOOR_READ_AS, clears_floor, exact_rate_bounds, two_proportion_floor
from ablator.extract.controls import _floor


@pytest.mark.parametrize("p1,n1,p2,n2,m", [(0.0, 1, 1.0, 1, 1), (0.0, 3, 1.0, 3, 51), (1.0, 3, 0.0, 3, 51)])
def test_rates_at_the_ends_on_few_items_are_not_decided(p1, n1, p2, n2, m):
    assert not clears_floor(abs(p2 - p1), two_proportion_floor(p1, n1, p2, n2, m))
    assert not clears_floor(abs(p2 - p1), _floor(p1, n1, p2, n2, m, 0.05))


def test_rates_at_the_ends_on_enough_items_are_decided():
    assert clears_floor(1.0, two_proportion_floor(0.0, 32, 1.0, 32, 1))
    assert clears_floor(1.0, _floor(0.0, 32, 1.0, 32, 1, 0.05))


def test_a_side_at_an_end_reads_its_exact_bound():
    level = 0.05 / 2
    upper = exact_rate_bounds(0, 32, level)[1]
    assert two_proportion_floor(0.0, 32, 0.0, 32, 1) == pytest.approx(upper * 2 ** 0.5)
    assert two_proportion_floor(0.0, 32, 0.0, 32, 1) > 0
    assert "exact" in FLOOR_READ_AS


def test_rates_inside_the_ends_read_the_normal_floor():
    from statistics import NormalDist

    z = NormalDist().inv_cdf(1 - 0.05 / 2)
    expected = z * ((0.3 * 0.7) / 100 + (0.5 * 0.5) / 100) ** 0.5
    assert two_proportion_floor(0.3, 100, 0.5, 100, 1) == pytest.approx(expected)


@pytest.mark.parametrize("k,n", [(0, 1), (0, 32), (32, 32), (3, 3)])
def test_the_closed_form_matches_the_exact_bound(k, n):
    """Review round 1: the width at an end is read in closed form, and it is the exact bound's distance."""
    from ablator.evaluate.stats import _side_width

    level = 0.05 / 2 / 7
    lower, upper = exact_rate_bounds(k, n, level)
    expected = upper if k == 0 else 1.0 - lower
    assert _side_width(k / n, n, 0.0, level) == pytest.approx(expected, abs=1e-9)
