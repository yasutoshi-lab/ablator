"""The conditions are read from the latest eval call that completed, and a pool nothing named is missing (issue
#573)."""

from __future__ import annotations

import json

from ablator.heal import compose_eval, conditions_match, latest_completed_eval

OK = {"event": "eval", "status": "ok", "details": {"heldout_pool": "contrast_split", "heldout_sha": "abc",
                                                    "generation_budget": 256, "judge_scope": "answer_segment"}}
ERROR = {"event": "eval", "status": "error", "details": {"reason": "refused"}}


def section(run_dir):
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    (run_dir / "eval" / "refusal.json").write_text(json.dumps(
        {"judged_n": 10, "heldout_n": 10, "refusal_rate": 0.1, "scope": "answer_segment", "generation_budget": 256,
         "prompt_set_id": "abc"}), encoding="utf-8")
    return run_dir


def test_a_failed_eval_after_a_completed_one_does_not_change_the_conditions(tmp_path):
    run = section(tmp_path)
    before = compose_eval(run, {"events": [OK]})
    after = compose_eval(run, {"events": [OK, ERROR]})
    assert before["heldout_pool"] == after["heldout_pool"] == "contrast_split"
    assert conditions_match(before, after)["differs"] == []


def test_a_pool_nothing_named_is_missing_rather_than_the_judging_scope(tmp_path):
    run = section(tmp_path)
    composed = compose_eval(run, {"events": [ERROR]})
    assert composed["heldout_pool"] is None
    assert "heldout_pool" in conditions_match(composed, composed)["missing"]


def test_an_event_with_no_status_is_read_as_completed():
    legacy = {"event": "eval", "details": {"heldout_pool": "p"}}
    assert latest_completed_eval([legacy, ERROR]) is legacy
    assert latest_completed_eval([ERROR]) is None
