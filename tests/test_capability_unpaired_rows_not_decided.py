"""A capability row whose sides did not read the same items, or read their scores on different keys, is named as not
decided rather than decided False, reads no interval method, and is not counted in the correction (issue #852). CPU
only, no harness."""

from pathlib import Path

import ablator.evaluate.capability as capability
from ablator.report import capability_decision_text


def _record(scores, key="exact_match,strict-match"):
    stderr = key.replace(",", "_stderr,", 1)
    return {"tasks": list(scores), "scores": {t: {key: s, stderr: 0.01} for t, s in scores.items()}}


def _share_on_the_base_only(monkeypatch, task):
    monkeypatch.setattr(capability, "run_sample",
                        lambda d, t, *a, **k: {"limit": 50, "shuffle": {t: False}} if "base" in str(d) and t == task
                        else None)
    monkeypatch.setattr(capability, "per_item_scores", lambda *a, **k: {})
    monkeypatch.setattr(capability, "item_entries", lambda *a, **k: {})


def test_a_row_read_on_different_shares_is_not_decided(monkeypatch):
    _share_on_the_base_only(monkeypatch, "gsm8k")
    out = capability.compare(_record({"gsm8k": 0.50}), _record({"gsm8k": 0.40}),
                             base_dir=Path("base"), edited_dir=Path("edited"))
    entry = out["deltas"]["gsm8k"]
    assert entry["decidable"] is None and entry["decided_on"].startswith("not decided:")
    assert entry["method"] is None
    assert "decided False" not in capability_decision_text(entry, out["m_tests"])
    assert out["decided_tasks"] == [] and out["not_decided_tasks"] == ["gsm8k"]


def test_the_correction_counts_only_the_rows_it_decides(monkeypatch):
    _share_on_the_base_only(monkeypatch, "gsm8k")
    out = capability.compare(_record({"gsm8k": 0.50, "arc": 0.60}), _record({"gsm8k": 0.40, "arc": 0.30}),
                             base_dir=Path("base"), edited_dir=Path("edited"))
    assert out["m_tests"] == 1 and out["decided_tasks"] == ["arc"]
    assert out["deltas"]["arc"]["decidable"] is True and out["deltas"]["arc"]["method"] == "harness_stderr"


def test_a_row_read_on_different_keys_is_not_decided():
    before = _record({"arc": 0.60}, key="acc_norm,none")
    after = _record({"arc": 0.30}, key="acc,none")
    out = capability.compare(before, after)
    entry = out["deltas"]["arc"]
    assert entry["decidable"] is None and "different keys" in entry["decided_on"]
    assert entry["method"] is None and out["not_decided_tasks"] == ["arc"]


def test_evalscope_rows_on_different_metrics_name_no_method():
    """Review round 1: the method is read on the score keys, which differ, not on the stderr keys, which both lack."""
    before = {"scores": {"scicode": {"metrics": [{"name": "main_problem_pass_rate", "score": 0.4}]}}}
    after = {"scores": {"scicode": {"metrics": [{"name": "subproblem_pass_rate", "score": 0.6}]}}}
    entry = capability.compare(before, after)["deltas"]["scicode"]
    assert entry["method"] is None and entry["decidable"] is None
