"""`scripts/paired_compare.py` names a task whose two sides share no item as a row it could not compare, not a
delta of 0, and reads no interval from one pair or from pairs that all differ alike (issues #848 and #730). CPU
only, on Harbor jobs the test writes."""

import importlib
import json
import sys

from tests.test_terminal_bench import BENCHMARK, _job, _trial


def _paired(tmp_path, base_trials, arm_trials):
    pc = importlib.import_module("paired_compare")
    base, edited = tmp_path / "base", tmp_path / "edited"
    _job(base, base_trials)
    _job(edited, arm_trials)
    saved = sys.argv
    sys.argv = ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}",
                "--tasks", BENCHMARK, "--out", str(tmp_path / "out.json")]
    try:
        pc.main()
    finally:
        sys.argv = saved
    out = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    return out, {row["arm"]: row[BENCHMARK] for row in out["rows"] if BENCHMARK in row}["ours"]


def test_sides_that_share_no_item_are_named_as_not_compared(tmp_path):
    out, cell = _paired(tmp_path, [_trial("task-a", "task-a__aaaaaaa", "passed")],
                        [_trial("task-b", "task-b__bbbbbbb", "failed")])
    assert "no item is in both" in cell["error"]
    assert "delta_pp" not in cell and "difference_after_correction" not in cell
    assert out["n_tests"] == 0


def test_pairs_that_all_differ_alike_read_no_interval(tmp_path):
    tasks = ("task-a", "task-b", "task-c")
    _, cell = _paired(tmp_path, [_trial(t, f"{t}__0000000", "failed") for t in tasks],
                      [_trial(t, f"{t}__1111111", "passed") for t in tasks])
    assert cell["n"] == 3 and cell["delta_pp"] == 100.0
    assert cell["ci_95_pp"] is None and "differs by the same value" in cell["ci_read_as"]


def test_pairs_with_a_spread_still_read_an_interval(tmp_path):
    tasks = ("task-a", "task-b", "task-c")
    _, cell = _paired(tmp_path, [_trial(t, f"{t}__0000000", "failed") for t in tasks],
                      [_trial(t, f"{t}__1111111", "passed" if t != "task-c" else "failed") for t in tasks])
    assert cell["ci_95_pp"] is not None and "ci_read_as" not in cell
