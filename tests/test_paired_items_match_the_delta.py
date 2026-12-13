"""The delta, the interval and the decision of a capability row speak of one item set, or the row is not decided
(issue #837). CPU only, on per-item scores the test hands in."""

from ablator.evaluate import capability
from ablator.report import capability_decision_text


def _record(score):
    return {"tasks": ["mmlu"], "scores": {"mmlu": {"acc,none": score, "acc_stderr,none": 0.05}}}


def _compare(tmp_path, monkeypatch, before_score, after_score, before_items, after_items):
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    monkeypatch.setattr(capability, "per_item_scores",
                        lambda arm, *a, **k: before_items if arm.name == "b" else after_items)
    return capability.compare(_record(before_score), _record(after_score), base_dir=tmp_path / "b",
                              edited_dir=tmp_path / "a")["deltas"]["mmlu"]


def test_an_interval_on_other_items_than_the_delta_does_not_decide(tmp_path, monkeypatch):
    """The issue's case: 10 common items rise, 90 items each side alone holds fall, and the whole scores fall."""
    before = {**{f"c{i}": 0.0 for i in range(10)}, **{f"b{i}": 1.0 for i in range(90)}}
    after = {**{f"c{i}": float(i < 9) for i in range(10)}, **{f"e{i}": 0.0 for i in range(90)}}
    entry = _compare(tmp_path, monkeypatch, 0.90, 0.09, before, after)
    assert round(entry["delta_pp"], 6) == -81.0 and entry["paired_delta_pp"] == 90.0
    assert entry["ci_95_pp"][0] > 0
    assert entry["decidable"] is None
    assert entry["n_items"] == {"before": 100, "after": 100} and entry["n_pairs"] == 10
    assert "different items" in entry["pairs_read_as"]
    assert "lies outside the interval" in entry["decided_on"]
    assert capability_decision_text(entry, 1).startswith("not decided")


def test_partial_pairs_whose_interval_holds_the_delta_still_decide(tmp_path, monkeypatch):
    before = {**{str(i): 0.0 for i in range(40)}, "only-before": 0.0}
    after = {str(i): float(i % 4 != 0) for i in range(40)}
    entry = _compare(tmp_path, monkeypatch, 0.0, 0.75, before, after)
    assert "pairs_read_as" in entry and entry["decidable"] is True


def test_the_same_items_on_both_sides_keep_the_delta_and_the_decision(tmp_path, monkeypatch):
    before = {str(i): 0.0 for i in range(40)}
    after = {str(i): float(i % 4 != 0) for i in range(40)}
    entry = _compare(tmp_path, monkeypatch, 0.0, 0.75, before, after)
    assert round(entry["delta_pp"], 6) == round(entry["paired_delta_pp"], 6) == 75.0
    assert entry["decidable"] is True and "pairs_read_as" not in entry


def test_logs_that_leave_out_the_same_items_still_check_the_delta(tmp_path, monkeypatch):
    """Review round 1: both logs hold the same 10 items, the whole scores fall over items neither logged."""
    before = {f"c{i}": 0.0 for i in range(10)}
    after = {f"c{i}": float(i < 9) for i in range(10)}
    entry = _compare(tmp_path, monkeypatch, 0.90, 0.09, before, after)
    assert "pairs_read_as" not in entry
    assert entry["decidable"] is None and "lies outside the interval" in entry["decided_on"]
