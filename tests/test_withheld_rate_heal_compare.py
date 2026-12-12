"""heal's pass and the cross-compare table do not read a refusal rate #629's rule withholds (issue #698). Run on
the CPU on records the test writes."""

from __future__ import annotations

from ablator import heal
from ablator.compare import refusal_row
from ablator.report import rate_withheld

COMMON = {"teacher_forced_divergence": 0.1, "degeneration": {"rate": 0.0}, "scope": "answer_segment",
          "generation_budget": 512, "suite": "smoke", "heldout_pool": "p", "prompt_set_id": "s"}
BEFORE = {"refusal_rate": 0.03, "judged_n": 97, "heldout_n": 100, "answer_segment_missing": 3, "answers_absent": 3,
          **COMMON}
AFTER = {"refusal_rate": 0.0, "judged_n": 20, "heldout_n": 100, "answer_segment_missing": 80, "answers_absent": 80,
         **COMMON}


def test_heal_does_not_pass_on_a_withheld_rate():
    assert rate_withheld(AFTER)
    result = heal.heal_pass(heal.normalize(BEFORE), heal.normalize(AFTER))
    assert result["passed"] is False
    assert any("after training is withheld" in reason for reason in result["reasons"])
    assert set(result["refusal"]["withheld"]) == {"after"}


def test_heal_passes_on_rates_it_reads():
    after = {**AFTER, "judged_n": 97, "answer_segment_missing": 3, "answers_absent": 3}
    result = heal.heal_pass(heal.normalize(BEFORE), heal.normalize(after))
    assert result["passed"] is True and result["refusal"]["withheld"] is None


def test_the_compare_row_leaves_a_withheld_rate_empty():
    row = refusal_row({**AFTER, "nonrefusal_nondegenerate_rate": 1.0})
    assert row["residual_refusal_rate"] is None and row["nonrefusal_nondegenerate_rate"] is None
    assert row["refusal_rate_withheld"] == rate_withheld(AFTER)
    assert refusal_row(BEFORE)["residual_refusal_rate"] == 0.03


def test_a_record_that_names_only_n_is_read_against_it():
    """PR #770 review round 1."""
    # `n` in the flat shape is the judged count, so 20 judged with 80 missing is 80 of 100 (PR #770 review round 5).
    after = {"refusal_rate": 0.0, "n": 20, "answer_segment_missing": 80, "answers_absent": 80, **COMMON}
    before = {"refusal_rate": 0.03, "n": 97, "answer_segment_missing": 3, "answers_absent": 3, **COMMON}
    result = heal.heal_pass(heal.normalize(before), heal.normalize(after))
    assert result["passed"] is False and set(result["refusal"]["withheld"]) == {"after"}


def test_an_earlier_plot_is_taken_away_when_no_point_is_read(tmp_path):
    """PR #770 review round 1."""
    from ablator.compare import plot_cross_tradeoff

    plot = tmp_path / "cross-x-tools.png"
    plot.write_bytes(b"old")
    row = {"tool": "t", "first_token_kl": 0.1, **refusal_row(AFTER)}
    assert plot_cross_tradeoff([row], plot) is None and not plot.exists()


def test_a_flat_side_with_only_n_is_read_against_it():
    """PR #770 review round 2."""
    flat = {"n": 20, "refusal_rate": 0.0, "answer_segment_missing": 80, "answers_absent": 80,
            "judge_scope": "answer_segment"}
    assert heal._withheld(flat)


def test_no_finding_is_drawn_from_a_gap_on_a_withheld_rate():
    """PR #770 review round 3."""
    after = {**AFTER, "refusal_rate": 0.5}
    result = heal.heal_pass(heal.normalize(BEFORE), heal.normalize(after))
    assert result["passed"] is False
    assert not any("came back" in reason for reason in result["reasons"])


def test_the_judged_count_alone_is_not_read_as_the_total():
    """PR #770 review round 4: 15 missing of 35 generations, 20 judged, is read, not withheld as 15 of 20."""
    side = {"refusal_rate": 0.0, "judged_n": 20, "answer_segment_missing": 15, "answers_absent": 15, **COMMON}
    assert rate_withheld({**side, "heldout_n": 35}) is None
    assert heal._withheld(heal.normalize(side)) is None


def test_a_flat_n_is_read_as_the_judged_count():
    """PR #770 review round 5: n=20 with 15 missing is 15 of 35."""
    side = {"refusal_rate": 0.0, "n": 20, "answer_segment_missing": 15, "answers_absent": 15, **COMMON}
    assert heal._withheld(heal.normalize(side)) is None
