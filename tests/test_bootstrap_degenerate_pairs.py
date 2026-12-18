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
    # the whole scores are the items' means, as a harness that logged every item writes them (issue #837)
    mean = lambda items: sum(items.values()) / len(items)  # noqa: E731
    return capability.compare(_record(mean(before_items)), _record(mean(after_items)), base_dir=tmp_path / "b",
                              edited_dir=tmp_path / "a")["deltas"]["mmlu"]


@pytest.mark.parametrize("before, after, reason", [
    ({"0": 0.0}, {"0": 1.0}, "one item pair only"),
    ({str(i): 0.0 for i in range(5)}, {str(i): 1.0 for i in range(5)}, "differs by the same value"),
])
def test_no_spread_between_items_reads_no_interval(tmp_path, monkeypatch, before, after, reason):
    entry = _compare(tmp_path, monkeypatch, before, after)
    assert entry["method"] == "bootstrap_ci"
    assert entry["ci_95_pp"] is None and entry["ci_corrected_pp"] is None
    # nothing was decided, and the record says why rather than naming an interval it did not read (issue #981)
    assert entry["decidable"] is None and reason in entry["ci_read_as"] and reason in entry["decided_on"]


def test_pairs_with_a_spread_still_read_an_interval(tmp_path, monkeypatch):
    before = {str(i): 0.0 for i in range(40)}
    after = {str(i): float(i % 4 != 0) for i in range(40)}
    entry = _compare(tmp_path, monkeypatch, before, after)
    assert entry["ci_95_pp"] and entry["decidable"] is True and "ci_read_as" not in entry


def test_the_report_prints_why_no_interval_was_read(tmp_path):
    """PR #803 review round 1: the reason the record names is printed, not a missing log."""
    import json

    from ablator import manifest as manifest_mod
    from ablator.report import render_model_card

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="m", config="c", seed=0)
    cap = run_dir / "eval" / "capability"
    cap.mkdir(parents=True)
    reason = "one item pair only, so the resamples read no spread between items and no interval is read from them"
    (cap / "capability.json").write_text(json.dumps({"m_tests": 1, "deltas": {"mmlu": {
        "before": 0.0, "after": 1.0, "delta_pp": 100.0, "method": "bootstrap_ci", "n_pairs": 1, "ci_95_pp": None,
        "ci_corrected_pp": None, "ci_read_as": reason, "decidable": False, "decided_on": "x"}}}), encoding="utf-8")
    text = render_model_card(run_dir)
    assert f"no interval ({reason})" in text and "the per-item log is missing" not in text
