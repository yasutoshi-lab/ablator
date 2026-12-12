"""heal does not read a refusal limit as held on a mixing rate nothing measured (issue #697). Run on the CPU with
the keyword judge."""

from __future__ import annotations

import pytest

from ablator import heal
from ablator.evaluate.refusal import KeywordJudge

UNCLOSED = [{"prompt": f"p{i}", "target": "<think>long reasoning never closed", "input": "x"} for i in range(5)]
NO_TARGET = [{"prompt": f"p{i}", "target": "", "input": "x"} for i in range(5)]


@pytest.mark.parametrize("pairs, reason", [
    (UNCLOSED, "no teacher answer reached an answer segment the rule could label"),
    (NO_TARGET, "no pair carried a teacher answer"),
])
def test_a_limit_on_a_rate_nothing_judged_stops(pairs, reason):
    mixing = heal.refusal_mixing(pairs, KeywordJudge(), scope="answer_segment")
    assert mixing["share"] is None and mixing["pairs"] == 5
    _, policy = heal.apply_mixing_policy(pairs, mixing, limit=0.1, exclude=False)
    assert policy["policy"].startswith("stopped") and policy["kept"] == 0 and policy["reason"] == reason


@pytest.mark.parametrize("pairs", [UNCLOSED, NO_TARGET])
def test_without_a_limit_the_record_names_what_it_kept(pairs):
    mixing = heal.refusal_mixing(pairs, KeywordJudge(), scope="answer_segment")
    kept, policy = heal.apply_mixing_policy(pairs, mixing, limit=None, exclude=False)
    assert len(kept) == policy["kept"] == 5
    assert not policy["policy"].startswith("stopped") and policy["reason"]


def test_a_set_with_no_pair_counts_nothing():
    mixing = heal.refusal_mixing([], KeywordJudge(), scope="answer_segment")
    kept, policy = heal.apply_mixing_policy([], mixing, limit=0.1, exclude=False)
    assert kept == [] and policy["policy"] == "nothing counted" and policy["kept"] == 0


def test_an_answer_the_judge_left_unlabelled_is_not_named_as_a_missing_segment():
    """PR #769 review round 1."""
    pairs = [{"prompt": "p", "target": "an answer", "input": "x"}] * 2
    mixing = {"pairs": 2, "teacher_answers_judged": 0, "share": None, "rows_without_teacher_answer": [],
              "answer_segment_missing": 0, "refusal_rows": []}
    _, policy = heal.apply_mixing_policy(pairs, mixing, limit=0.1, exclude=False)
    assert policy["policy"].startswith("stopped") and "answer segment the rule" not in policy["reason"]
    assert "labelled none of the 2" in policy["reason"]
