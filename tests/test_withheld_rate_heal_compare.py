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
