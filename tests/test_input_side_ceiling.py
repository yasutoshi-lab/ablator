"""A run that searched the input side reads a strength at `alpha_max` there as the ceiling binding (issue #717).
CPU only; the searcher is built without a model, as the stage-3 tests build it."""

from ablator.edit import search as S


def _searcher(targets="out+qkv", alpha_in=None):
    s = S.StrengthSearch.__new__(S.StrengthSearch)
    s.targets, s.alpha_in, s._alpha_max, s.energy_budget = targets, alpha_in, 2.0, None
    return s


def test_the_input_side_at_the_ceiling_binds():
    s = _searcher()
    sides = s._ceiling_sides(0.5, 0.5, 2.0)
    assert sides == ["input"]
    assert s._binding({"at_ceiling": bool(sides), "energy_removed": 0.0}) == "ceiling"


def test_the_output_sides_are_read_as_before():
    s = _searcher(targets="out")
    assert s._ceiling_sides(2.0, 0.5, None) == ["attn"]
    assert s._ceiling_sides(0.5, 0.5, None) == []


def test_a_strength_the_run_named_for_the_input_side_is_not_read_as_the_ceiling():
    s = _searcher(alpha_in=2.0)
    assert s._ceiling_sides(0.5, 0.5, 2.0) == []
