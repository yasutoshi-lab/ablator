"""A bisection step on a monotone curve is not a monotonicity violation (issue #257).

The search read "feasible after an infeasible midpoint" as a violation, but the midpoint after an infeasible one is
always lower, so on a monotone curve that is the next step of the bisection. A violation is a feasible alpha above
one that failed. The check drives the bisection with a scripted feasibility, so it loads no model.
"""

from __future__ import annotations

from ablator.edit.search import SearchTrace, StrengthSearch


def _search():
    search = object.__new__(StrengthSearch)
    search.trace = SearchTrace()
    search._feasible = lambda trial: trial["feasible"]
    return search


def test_a_monotone_curve_records_no_violation():
    search = _search()
    best = search._binary_search_max(lambda alpha: {"feasible": alpha <= 0.3}, 1.0, 8)
    assert 0.29 < best <= 0.3
    assert search.trace.non_monotonic is False and search.trace.violations == []


