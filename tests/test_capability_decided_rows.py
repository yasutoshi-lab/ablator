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
