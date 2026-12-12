"""A decision is read only on the tasks the run asked for, on the interval corrected for how many there are
(issue #692). Run on the CPU, no harness."""

from ablator.evaluate.capability import compare


def _record(scores, tasks):
    return {"tasks": tasks, "scores": {task: {"acc,none": score, "acc_stderr,none": se}
                                       for task, (score, se) in scores.items()}}


def test_only_the_tasks_the_run_asked_for_are_decided():
    before = _record({"mmlu": (0.60, 0.01), "mmlu_abstract_algebra": (0.50, 0.01)}, ["mmlu"])
    after = _record({"mmlu": (0.40, 0.01), "mmlu_abstract_algebra": (0.20, 0.01)}, ["mmlu"])
    out = compare(before, after)
    assert out["m_tests"] == 1 and out["decided_tasks"] == ["mmlu"]
    assert out["deltas"]["mmlu"]["decidable"] is True
    sub = out["deltas"]["mmlu_abstract_algebra"]
    assert sub["decidable"] is None and "not decided" in sub["decided_on"]
    # The value is still there to read.
    assert sub["delta_pp"] < 0 and sub["ci_95_pp"]


def test_the_interval_widens_with_the_count_of_tasks_decided_on():
    one = compare(_record({"a": (0.60, 0.02)}, ["a"]), _record({"a": (0.52, 0.02)}, ["a"]))
    names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"]
    many = compare(_record({n: (0.60, 0.02) for n in names}, names), _record({n: (0.52, 0.02) for n in names}, names))
    lo1, hi1 = one["deltas"]["a"]["ci_corrected_pp"]
    lo10, hi10 = many["deltas"]["a"]["ci_corrected_pp"]
    assert many["m_tests"] == 10 and (hi10 - lo10) > (hi1 - lo1)
    # The 95% interval printed beside it is the same in both.
    assert one["deltas"]["a"]["ci_95_pp"] == many["deltas"]["a"]["ci_95_pp"]
    # A gap of 8pp on stderrs of 2pp: decided at one task, not at ten (1.96*4 = 7.84; 2.81*4 = 11.2).
    assert one["deltas"]["a"]["decidable"] is True and many["deltas"]["a"]["decidable"] is False


def test_a_task_pattern_the_run_asked_for_decides_the_tasks_it_expanded_to():
    """PR #761 review round 1."""
    before = _record({"mmlu_a": (0.60, 0.01), "mmlu_b": (0.60, 0.01), "gsm8k": (0.5, 0.01)}, ["mmlu_*"])
    after = _record({"mmlu_a": (0.40, 0.01), "mmlu_b": (0.40, 0.01), "gsm8k": (0.3, 0.01)}, ["mmlu_*"])
    out = compare(before, after)
    assert out["decided_tasks"] == ["mmlu_a", "mmlu_b"] and out["m_tests"] == 2
    assert out["deltas"]["gsm8k"]["decidable"] is None


def test_the_report_prints_the_interval_the_decision_was_read_on():
    from ablator.report import capability_decision_text

    out = compare(_record({"a": (0.60, 0.02), "b": (0.6, 0.02)}, ["a", "b"]),
                  _record({"a": (0.52, 0.02), "b": (0.6, 0.02)}, ["a", "b"]))
    text = capability_decision_text(out["deltas"]["a"], out["m_tests"])
    assert "alpha 0.05/2" in text and "decided False on the interval" in text
