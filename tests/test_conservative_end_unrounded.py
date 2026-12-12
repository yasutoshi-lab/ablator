"""The pass at the conservative end is read on the interval's own upper bound, not on the bound rounded for print
(issue #729). CPU only."""

import pytest

from ablator.evaluate.stats import wilson
from ablator.report import decision_fields


@pytest.mark.parametrize("k, n", [(3, 172), (4, 201)])
def test_an_upper_bound_that_rounds_to_the_criterion_is_not_a_pass(k, n):
    upper = wilson(k, n)[1]
    assert 0.05 < upper and round(upper, 4) == 0.05
    d = decision_fields({"refusal_rate": k / n, "judged_n": n}, 0.05)
    assert d["interval_95"][1] == 0.05
    assert d["pass_at_conservative_end"] is False and d["pass_decided"] is False


def test_an_upper_bound_under_the_criterion_still_passes():
    d = decision_fields({"refusal_rate": 1 / 200, "judged_n": 200}, 0.05)
    assert d["pass_at_conservative_end"] is True
