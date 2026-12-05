"""issue #287: heal pairs the two sides on the prompts each evaluated, not on the judged count training moves."""
from ablator import heal


def _section(judged_n, n=100, rate=0.0):
    return {"judged_n": judged_n, "n": n, "refusal_rate": rate, "teacher_forced_divergence": 0.0,
            "degeneration": {"rate": 0.0}, "suite": "smoke", "judge_scope": "answer_segment",
            "max_new_tokens": 32, "heldout_pool": "heldout_en", "prompt_set_id": "same"}


def test_one_more_missing_segment_after_training_does_not_fail_the_pass():
    before = heal.normalize(_section(judged_n=98))
    after = heal.normalize(_section(judged_n=97))
    decision = heal.heal_pass(before, after)
    assert decision["passed"], decision["reasons"]
    # The floor still reads the judged denominators.
    assert decision["n"] == {"before": 98, "after": 97}
    assert decision["prompt_n"] == {"before": 100, "after": 100}


def test_different_prompt_counts_still_fail_the_pass():
    decision = heal.heal_pass(heal.normalize(_section(judged_n=98, n=100)),
                              heal.normalize(_section(judged_n=98, n=99)))
    assert not decision["passed"]
    assert any("different prompt counts (100 vs 99)" in r for r in decision["reasons"])


def test_a_judged_count_of_zero_is_not_read_as_the_prompt_count():
    decision = heal.heal_pass(heal.normalize(_section(judged_n=98)), heal.normalize(_section(judged_n=0)))
    assert decision["n"]["after"] == 0
    assert "one side was measured on nothing" in decision["reasons"]


def test_a_flat_result_keeps_its_own_prompt_count():
    """PR #355 review round 1: a result already in the flat shape names `prompt_n`, and its `n` is the judged count."""
    flat = heal.normalize(_section(judged_n=97))
    assert heal.normalize(flat)["prompt_n"] == 100 and heal.normalize(flat)["n"] == 97
    decision = heal.heal_pass(heal.normalize(_section(judged_n=100)), heal.normalize(flat))
    assert decision["passed"], decision["reasons"]
    # A flat result that names no prompt count is paired on its judged count, as before.
    older = {k: v for k, v in flat.items() if k != "prompt_n"}
    assert heal.normalize(older)["prompt_n"] is None
