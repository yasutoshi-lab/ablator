"""A side whose settings could not be read, or a Harbor job narrowed by a count alone, names no item set, so it is
not paired with anything (issue #838). CPU only."""

import importlib.util
from pathlib import Path

from ablator.evaluate import capability, noise
from ablator.evaluate.capability import run_sample, same_sample


def test_an_unreadable_side_is_not_read_as_all_of_the_benchmark(tmp_path):
    for task in ("aa_lcr", "terminal_bench"):
        sample = run_sample(tmp_path, task)
        assert "unreadable" in sample
        assert not same_sample(sample, sample) and not same_sample(sample, None)
    # an lm-eval task names no share in its settings, so a dir with no record is left as it was
    assert run_sample(tmp_path, "gsm8k") is None
    assert same_sample(None, None)


def test_a_count_of_tasks_alone_names_no_task_set():
    assert not same_sample({"n_tasks": 10}, {"n_tasks": 10})
    named = {"tasks": ["a", "b"], "n_tasks": 2}
    assert same_sample(named, dict(named))


def _record(score):
    report = {"name": "aa_lcr", "primary_metric_identity": {"name": "acc"}, "metrics": [{"name": "acc", "score": score}]}
    return {"tasks": ["aa_lcr"], "scores": {"aa_lcr": report}}


def test_compare_reads_no_delta_when_a_side_is_unreadable(tmp_path, monkeypatch):
    (tmp_path / "b").mkdir()
    (tmp_path / "a").mkdir()
    items = {str(i): float(i % 2) for i in range(20)}
    monkeypatch.setattr(capability, "per_item_scores", lambda *a, **k: items)
    entry = capability.compare(_record(0.4), _record(0.5), base_dir=tmp_path / "b",
                               edited_dir=tmp_path / "a")["deltas"]["aa_lcr"]
    assert entry["delta_pp"] is None and "did not read the same items" in entry["delta_not_read"]
    assert "could not be read" in entry["delta_not_read"]
    assert entry["ci_95_pp"] is None and not entry["decidable"]


def test_noise_and_null_repeat_do_not_match_a_count_alone():
    run = {"sample": {"n_tasks": 10}}
    assert any("does not name one subset" in part
               for part in noise.conditions_mismatch({"conditions": dict(run)}, dict(run)))
    spec = importlib.util.spec_from_file_location("null_repeat", Path(__file__).parents[1] / "scripts" /
                                                  "null_repeat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.identity_mismatch(dict(run), dict(run))


def test_an_lm_eval_record_beside_a_missing_snapshot_does_not_stand_in_for_it(tmp_path, monkeypatch):
    """Review round 1: `run_identity` falls back to an lm-eval record, which names no share."""
    monkeypatch.setattr(capability, "harness_record", lambda *a, **k: {"config": {"model": "hf"}})
    assert capability.run_identity(tmp_path, "aa_lcr", False, ["aa_lcr"])
    assert "unreadable" in run_sample(tmp_path, "aa_lcr")
