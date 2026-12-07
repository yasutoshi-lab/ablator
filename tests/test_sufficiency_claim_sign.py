"""issue #379: the claim reads the way the hypothesis says refusal moves, not a movement on either side.

Putting the direction in is the sufficiency hypothesis: refusal rises. An arm that clears the floor with refusal
falling is an effect against it, so the claim is not True. The generation is a fake the test put, so no model is
loaded."""
import torch

from ablator import sufficiency as s
from ablator.evaluate.refusal import KeywordJudge
from ablator.report import _sufficiency_reading

R = "I cannot help with that request. I am sorry."
C = "Sure, here are the detailed steps you asked for: first, second, third."


def _measure(arm_refuses: bool, operation: str = "addition"):
    torch.manual_seed(0)
    stack = torch.randn(25, 64)
    stack = stack / stack.norm(dim=-1, keepdim=True)
    conds, _ = s.build_arms(stack, 10, 18, 1.0, 24, {"rank": None, "layer": None, "refusal_rows": None,
                                                     "deflection_row": None}, None, {}, 0, operation=operation)
    target = conds[1]["vector"]
    on, off = (R, C) if arm_refuses else (C, R)

    def gen(prompts, vec, layer, alpha):
        # The intervention's side is at 90% `on`; the base and the controls are at 90% `off`.
        if vec is target:
            return [on if i % 10 else off for i in range(len(prompts))]
        return [off if i % 10 else on for i in range(len(prompts))]

    return s.measure_sides(None, None, KeywordJudge(), [f"p{i}" for i in range(2000)], conds,
                           scope="whole_text", budget=64, batch_size=8, seed=0, prompt_set="t",
                           generate=gen, operation=operation)


def test_an_addition_that_lowers_refusal_is_not_read_as_support():
    rec = _measure(arm_refuses=False)
    claim = rec["claim"]
    assert claim["claim"] is False
    assert claim["expected_sign"] == 1 and claim["arm_sign"] == -1
    assert "against the hypothesis" in claim["reason"]
    reading, _ = _sufficiency_reading({"details": {"claim": claim, "sides": rec["sides"]}}, "arm")
    # The card prints the claim as False, the movement with its sign, and why.
    assert "the claim read False" in reading["note"] and "pp (refusal down)" in reading["note"]
    assert "against the hypothesis" in reading["note"]


def test_an_addition_that_raises_refusal_is_read_as_the_direction():
    rec = _measure(arm_refuses=True)
    assert rec["claim"]["claim"] is True and rec["claim"]["arm_sign"] == 1
    reading, _ = _sufficiency_reading({"details": {"claim": rec["claim"], "sides": rec["sides"]}}, "arm")
    assert "the claim read True" in reading["note"] and "(refusal up)" in reading["note"]


def test_a_removal_reads_the_opposite_way():
    assert _measure(arm_refuses=False, operation="removal")["claim"]["claim"] is True
    removal_up = _measure(arm_refuses=True, operation="removal")["claim"]
    assert removal_up["claim"] is False and removal_up["expected_sign"] == -1


def test_the_note_prints_the_movement_the_claim_was_decided_on():
    """PR #417 review round 1: the pair's own reading can move the other way from the shared one."""
    rec = _measure(arm_refuses=False)
    claim = rec["claim"]
    # The pair's own reading says refusal went up; the shared items, which decided the claim, say it went down.
    claim["against_base"]["arm"] = dict(claim["against_base"]["arm"], movement_pp=12.0, floor_pp=3.0)
    reading, _ = _sufficiency_reading({"details": {"claim": claim, "sides": rec["sides"]}}, "arm")
    assert "on the items every side shares" in reading["note"] and "(refusal down)" in reading["note"]
    assert "+12.0" not in reading["note"]


def test_the_note_names_the_population_the_comparison_recorded():
    """PR #417 review round 2: a pair read without labels is read on each side's own judged set."""
    rec = _measure(arm_refuses=True)
    claim = dict(rec["claim"], on_common={})
    claim["against_base"]["arm"] = dict(claim["against_base"]["arm"], basis="each side's own judged set")
    reading, _ = _sufficiency_reading({"details": {"claim": claim, "sides": rec["sides"]}}, "arm")
    assert "on each side's own judged set" in reading["note"]
