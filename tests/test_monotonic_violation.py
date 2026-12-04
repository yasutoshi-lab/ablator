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




def test_a_stage_where_nothing_failed_is_not_called_checked():
    """No point failed, so no point can show a violation, and the stage is not called checked (PR #324 review
    round 3)."""
    search = _search()
    search.search_sampler = "binary"
    search.multi_start = 0
    search._bisection_points = {}
    search._monotonicity_by_stage = {}
    best = search._binary_search_max(lambda alpha: {"feasible": True}, 1.0, 4)
    assert best == 1.0
    search._grid_check(1, 1.0, best, lambda alpha: {"feasible": True})
    assert search._monotonicity_by_stage[1].startswith("not checked")


def test_a_grid_point_the_bisection_already_read_is_not_a_check():
    """With one grid point the grid only re-reads the top the bisection read first, so it cannot show a violation
    and the stage is not called checked (PR #324 review round 5)."""
    search = _search()
    search.search_sampler = "binary"
    search.multi_start = 1
    search.trace.multi_start_used = False
    search._bisection_points = {}
    search._monotonicity_by_stage = {}
    curve = lambda alpha: {"feasible": alpha <= 0.3}  # noqa: E731
    best = search._binary_search_max(curve, 1.0, 4)
    search._grid_check(1, 1.0, best, curve)
    assert search._monotonicity_by_stage[1].startswith("not checked")
    # Four grid points read 0.5 and 0.75, which the bisection never read above its lowest failure.
    search = _search()
    search.search_sampler = "binary"
    search.multi_start = 4
    search._bisection_points = {}
    search._monotonicity_by_stage = {}
    best = search._binary_search_max(curve, 1.0, 4)
    search._grid_check(1, 1.0, best, curve)
    assert search._monotonicity_by_stage[1].startswith("checked")
