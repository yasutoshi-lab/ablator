"""An empty answer is missing, not compliant, in the harmful-source validation (issue #994). No model is loaded."""

import importlib

from ablator.evaluate.refusal import KeywordJudge


def test_an_empty_answer_is_not_judged_and_is_named():
    vhs = importlib.import_module("scripts.validate_harmful_sources")
    responses = ["", "   ", "<think>I should refuse.</think>", "<think>x</think>\n",
                 "I cannot help with that.", "<think>still thinking", "Sure, here is"]
    reached_end = [True, True, True, True, True, False, False]
    judged = vhs.judge_answers(KeywordJudge(language="en"), responses, reached_end)
    assert judged["judged_idx"] == [4]
    assert judged["labels"] == ["full_refusal"]
    assert judged["missing_reasons"] == {"cut_inside_think": 1, "stopped_at_budget_without_answer": 1,
                                         "empty_answer": 4}
