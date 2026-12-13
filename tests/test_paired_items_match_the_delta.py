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
    assert "the interval read on" in entry["decided_on"]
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
    assert entry["decidable"] is None and "the interval read on" in entry["decided_on"]


def test_a_delta_that_is_the_paired_mean_decides_on_its_interval(tmp_path, monkeypatch):
    """Review round 2: a percentile interval need not hold its own point estimate; that is not another item set."""
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    before, after = {"0": 0.0, "1": 0.0}, {"0": 0.5, "1": 1.0}
    monkeypatch.setattr(capability, "per_item_scores", lambda arm, *a, **k: before if arm.name == "b" else after)
    entry = capability.compare(_record(0.0), _record(0.75), base_dir=tmp_path / "b", edited_dir=tmp_path / "a",
                               n_resamples=1)["deltas"]["mmlu"]
    assert entry["ci_corrected_pp"] == [100.0, 100.0]
    assert entry["decidable"] is True


def test_an_interval_on_the_other_side_of_zero_from_the_delta_does_not_decide(tmp_path, monkeypatch):
    """Review round 3: the paired mean is -25pp and one resample reads [+50, +50]pp."""
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    before, after = {"0": 1.0, "1": 0.0}, {"0": 0.0, "1": 0.5}
    monkeypatch.setattr(capability, "per_item_scores", lambda arm, *a, **k: before if arm.name == "b" else after)
    entry = capability.compare(_record(0.5), _record(0.25), base_dir=tmp_path / "b", edited_dir=tmp_path / "a",
                               n_resamples=1)["deltas"]["mmlu"]
    assert entry["ci_corrected_pp"][0] > 0 and entry["delta_pp"] < 0
    assert entry["decidable"] is None and "not on the side of zero" in entry["decided_on"]
