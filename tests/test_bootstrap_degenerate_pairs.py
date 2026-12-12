"""A paired bootstrap on one pair, or on pairs that all differ by the same value, reads no interval and decides
nothing (issue #730). CPU only, on per-item scores the test hands in."""

import pytest

from ablator.evaluate import capability


def _record(score):
    return {"tasks": ["mmlu"], "scores": {"mmlu": {"acc,none": score, "acc_stderr,none": 0.05}}}


def _compare(tmp_path, monkeypatch, before_items, after_items):
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    monkeypatch.setattr(capability, "per_item_scores",
                        lambda arm, *a, **k: before_items if arm.name == "b" else after_items)
    return capability.compare(_record(0.5), _record(0.6), base_dir=tmp_path / "b",
                              edited_dir=tmp_path / "a")["deltas"]["mmlu"]


@pytest.mark.parametrize("before, after, reason", [
    ({"0": 0.0}, {"0": 1.0}, "one item pair only"),
    ({str(i): 0.0 for i in range(5)}, {str(i): 1.0 for i in range(5)}, "differs by the same value"),
])
def test_no_spread_between_items_reads_no_interval(tmp_path, monkeypatch, before, after, reason):
    entry = _compare(tmp_path, monkeypatch, before, after)
    assert entry["method"] == "bootstrap_ci"
    assert entry["ci_95_pp"] is None and entry["ci_corrected_pp"] is None
    assert entry["decidable"] is False and reason in entry["ci_read_as"]


def test_pairs_with_a_spread_still_read_an_interval(tmp_path, monkeypatch):
    before = {str(i): 0.0 for i in range(40)}
    after = {str(i): float(i % 4 != 0) for i in range(40)}
    entry = _compare(tmp_path, monkeypatch, before, after)
    assert entry["ci_95_pp"] and entry["decidable"] is True and "ci_read_as" not in entry
