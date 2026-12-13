"""A run can read a share of a benchmark instead of all of it (issue #831): named for every benchmark the call submits
(`0.1`) or for one (`scicode=0.2`). The items are drawn with the run's seed, the record names the share, what was
drawn and the full benchmark's time as an estimate, and a share is a condition of its own."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest
from tests.test_terminal_bench import AGENT, DATASET, _config_root

TASKS = [f"task-{i:02d}" for i in range(20)]


@pytest.mark.parametrize(("spec", "benchmarks", "shares"), [
    ("0.1", ["scicode", "aa_lcr"], {"scicode": 0.1, "aa_lcr": 0.1}),
    ("scicode=0.2", ["scicode", "aa_lcr"], {"scicode": 0.2}),
    ("0.1,scicode=0.2", ["scicode", "aa_lcr"], {"scicode": 0.2, "aa_lcr": 0.1}),
    ("1.0", ["scicode"], {}),
    ("0.5,scicode=1", ["scicode", "aa_lcr"], {"aa_lcr": 0.5}),
    (None, ["scicode"], {}),
])
def test_a_share_is_named_for_every_benchmark_or_for_one(spec, benchmarks, shares):
    assert capability.parse_sample_fraction(spec, benchmarks) == shares


@pytest.mark.parametrize(("spec", "message"), [
    ("gpqa=0.1", "does not submit"),
    ("0", "above 0 and at most 1"),
    ("1.5", "above 0 and at most 1"),
    ("nan", "above 0 and at most 1"),
    ("scicode=a", "not a number"),
])
def test_a_share_that_cannot_be_read_is_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        capability.parse_sample_fraction(spec, ["scicode"])


def test_the_draw_is_the_seeds_and_keeps_at_least_one_task():
    drawn = capability.draw_tasks(TASKS, 0.1, 0, "terminal_bench")
    assert len(drawn) == 2 and drawn == sorted(drawn) and set(drawn) <= set(TASKS)
    # the same seed draws the same tasks whatever order they are listed in
    assert capability.draw_tasks(list(reversed(TASKS)), 0.1, 0, "terminal_bench") == drawn
    assert capability.draw_tasks(TASKS, 0.1, 1, "terminal_bench") != drawn
    assert len(capability.draw_tasks(TASKS, 0.01, 0, "terminal_bench")) == 1


def _harbor(calls):
    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[:2] == ["harbor", "download"]:
            out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
            for name in TASKS:
                (out / name).mkdir(parents=True, exist_ok=True)
                (out / name / "task.toml").write_text("", encoding="utf-8")
        elif cmd[:2] == ["harbor", "run"]:
            # the job runs the tasks it was handed, as harbor does (issue #841)
            from tests.test_terminal_bench import _ran

            _ran(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return fake_run


def test_terminal_bench_runs_the_tasks_drawn_and_the_record_names_them(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _harbor(calls))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--seed", "0",
                 "--sample-fraction", "0.1"])
    assert code == 0
    assert calls[0][:3] == ["harbor", "download", DATASET]
    drawn = capability.draw_tasks(TASKS, 0.1, 0, "terminal_bench")
    launched = calls[1]
    named = [launched[i + 1] for i, arg in enumerate(launched) if arg == "--include-task-name"]
    assert launched[:2] == ["harbor", "run"] and named == drawn
    # the listing is not left in the jobs dir the reader resolves runs from
    assert not (run_dir / "agentic" / ".harbor-task-listing").exists()
    details = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]["details"]
    sample = details["sample"]
    assert sample["fractions"] == {"terminal_bench": 0.1} and sample["seed"] == 0
    assert sample["drawn"] == {"terminal_bench": drawn} and sample["population"] == {"terminal_bench": len(TASKS)}
    assert sample["full_seconds_estimate"] is not None and "estimate" in sample["full_seconds_estimate_read_as"]
    assert details["sample_fraction"] == "0.1"
    # the event names what the harness was handed apart from what the call was handed (issue #836)
    assert "dataset_args_handed" in details


def test_a_share_with_no_seed_is_refused_before_anything_runs(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _harbor(calls))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker",
                 "--sample-fraction", "terminal_bench=0.1"])
    assert code == 1 and calls == []


def _evalscope(tmp_path, monkeypatch, shares, tasks, seed=0, extra_args=None):
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(capability, "resolve_run_dir", lambda out, applied: {
        "run_dir": out, "chosen_from": "test", "other_runs": []})
    monkeypatch.setattr(capability, "command_version", lambda runner: {"version": "1.15.1", "command": runner,
                                                                         "read_from": "test"})
    monkeypatch.setattr(capability, "evalscope_eval_type", lambda run_dir: None)
    result = capability.run_agentic("evalscope", "http://127.0.0.1:8000/v1", tmp_path / "out", tasks=tasks,
                                    model_name="m", sandbox={"enabled": True, "engine": "docker"},
                                    judge={"models": []}, seed=seed, sample_fractions=shares, run=fake_run,
                                    extra_args=extra_args)
    return calls, result


def test_evalscope_shuffles_with_the_seed_and_keeps_the_share(tmp_path, monkeypatch):
    calls, result = _evalscope(tmp_path, monkeypatch, {"scicode": 0.2}, ["scicode"])
    cmd = calls[0]
    assert cmd[cmd.index("--limit") + 1] == "0.2" and cmd[cmd.index("--seed") + 1] == "0"
    assert json.loads(cmd[cmd.index("--dataset-args") + 1])["scicode"]["shuffle"] is True
    assert result["sample"]["fractions"] == {"scicode": 0.2}
    # the shuffle the share added is in what the result names as handed to the harness, which the event records
    # as `dataset_args_handed` (issue #836)
    assert result["dataset_args"]["scicode"]["shuffle"] is True


def test_evalscope_benchmarks_at_different_shares_are_not_one_call(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="calls of their own"):
        _evalscope(tmp_path, monkeypatch, {"scicode": 0.2}, ["scicode", "aa_lcr"])


def test_a_share_is_a_condition_of_its_own():
    from ablator.evaluate.noise import CONDITION_FIELDS

    assert "sample" in CONDITION_FIELDS


def test_the_job_config_names_the_tasks_it_was_narrowed_to(tmp_path):
    from tests.test_terminal_bench import REF, STAMP

    def job(task_names):
        out = tmp_path / str(len(task_names or []))
        (out / STAMP).mkdir(parents=True)
        config = {"job_name": STAMP, "n_samples": 5, "agents": [{"name": AGENT}], "environment": {"type": "docker"},
                  "datasets": [{"name": DATASET, "ref": REF, "task_names": task_names}]}
        (out / STAMP / "config.json").write_text(json.dumps(config), encoding="utf-8")
        return capability.harbor_settings(out, "terminal_bench")["sample"]

    assert job(None) is None
    assert job(["b", "a"]) == {"tasks": ["a", "b"]}


def test_the_evalscope_snapshot_names_the_share_it_kept():
    settings = capability.evalscope_settings({"limit": 0.2, "seed": 0,
                                              "dataset_args": {"scicode": {"shuffle": True}}},
                                             ["scicode"])
    assert settings["sample"] == {"limit": 0.2, "shuffle": {"scicode": True}, "seed": 0}
    # the same share kept from the dataset's own order is another subset
    unshuffled = capability.evalscope_settings({"limit": 0.2, "dataset_args": {}}, ["scicode"])
    assert unshuffled["sample"] == {"limit": 0.2, "shuffle": {"scicode": False}}
    assert capability.evalscope_settings({}, ["scicode"])["sample"] is None


@pytest.mark.parametrize("flag", ["--limit", "--seed=1", "--dataset-args"])
def test_a_harness_argument_that_decides_the_items_is_refused_with_a_share(tmp_path, monkeypatch, flag):
    with pytest.raises(RuntimeError, match="decides the items"):
        _evalscope(tmp_path, monkeypatch, {"scicode": 0.2}, ["scicode"], extra_args=[flag, "5"])


def test_a_share_for_a_runner_with_no_way_to_read_one_is_refused(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", _harbor(calls))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "bfcl", "--seed", "0",
                 "--sample-fraction", "0.1"])
    assert code == 1 and calls == []


def test_paired_compare_hands_the_lookup_the_share_the_run_read(tmp_path, monkeypatch):
    import argparse
    import importlib.util

    spec = importlib.util.spec_from_file_location("paired_compare", Path(__file__).parents[1] / "scripts" /
                                                  "paired_compare.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sample = {"tasks": ["a", "b"]}
    monkeypatch.setattr(module, "resolve_run_dir", lambda arm, flag: {"run_dir": arm})
    monkeypatch.setattr(module, "run_identity", lambda *a, **k: {"sample": sample})
    conditions = module.run_conditions(argparse.Namespace(), None, ["terminal_bench"], arm_dir=tmp_path)
    assert conditions["sample"] == sample


def test_a_null_repeat_is_not_made_from_two_runs_over_different_shares():
    import importlib.util

    spec = importlib.util.spec_from_file_location("null_repeat", Path(__file__).parents[1] / "scripts" /
                                                  "null_repeat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first = {"seed": 0, "sample": {"tasks": ["a", "b"]}}
    assert module.identity_mismatch(first, {"seed": 0, "sample": {"tasks": ["a", "c"]}})
    assert module.identity_mismatch(first, {"seed": 0})
    assert module.identity_mismatch(first, dict(first)) == []


def test_the_estimate_scales_by_the_share_of_tasks_actually_drawn(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    monkeypatch.setattr(subprocess, "run", _harbor([]))
    ticks = iter([100.0, 110.0])
    monkeypatch.setattr("time.monotonic", lambda: next(ticks, 110.0))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--seed", "0",
                 "--sample-fraction", "0.001"])
    assert code == 0
    sample = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]["details"]["sample"]
    # one task of twenty ran, so the full benchmark is twenty times the time, not a thousand
    assert sample["fractions_read"] == {"terminal_bench": 1 / len(TASKS)}
    assert sample["full_seconds_estimate"] == 10.0 * len(TASKS)


def _narrowed(out_dir: Path, names: list[str] | None) -> None:
    """A Terminal-Bench job whose config names the tasks it was narrowed to, as `--include-task-name` writes it."""
    from tests.test_terminal_bench import _job, _trial

    job = _job(out_dir, [_trial("task-a", "task-a__aaaaaaa", "passed"), _trial("task-a", "task-a__bbbbbbb", "failed")])
    config = json.loads((job / "config.json").read_text(encoding="utf-8"))
    config["datasets"][0]["task_names"] = names
    (job / "config.json").write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.parametrize(("base_names", "edited_names", "paired"), [
    (["task-a"], ["task-a"], True),
    (["task-a"], None, False),
    (["task-a"], ["task-a", "task-b"], False),
])
def test_the_two_sides_are_paired_only_on_the_same_share(tmp_path, monkeypatch, base_names, edited_names, paired):
    import importlib
    import sys

    base, edited = tmp_path / "base", tmp_path / "edited"
    _narrowed(base, base_names)
    _narrowed(edited, edited_names)

    pc = importlib.import_module("paired_compare")
    monkeypatch.setattr(sys, "argv", ["paired_compare.py", "--base-dir", str(base), "--arm", f"ours={edited}",
                                      "--tasks", "terminal_bench", "--out", str(tmp_path / "out.json")])
    pc.main()
    cell = {row["arm"]: row["terminal_bench"] for row in json.loads((tmp_path / "out.json").read_text())["rows"]
            if "terminal_bench" in row}["ours"]
    assert ("error" not in cell) is paired
    assert "_sample" not in cell

    report = {"tasks": ["terminal_bench"],
              "scores": {"terminal_bench": capability.harbor_report(base, "terminal_bench")}}
    entry = capability.compare(report, {"tasks": ["terminal_bench"],
                                        "scores": {"terminal_bench": capability.harbor_report(edited,
                                                                                              "terminal_bench")}},
                               base_dir=base, edited_dir=edited, seed=0, n_resamples=50)["deltas"]["terminal_bench"]
    assert (entry["delta_pp"] is not None) is paired


def test_a_shuffled_share_is_the_same_subset_only_under_a_named_seed():
    shuffled = {"limit": 0.2, "shuffle": {"scicode": True}}
    assert capability.same_sample(dict(shuffled, seed=0), dict(shuffled, seed=0))
    assert not capability.same_sample(dict(shuffled, seed=0), dict(shuffled, seed=1))
    assert not capability.same_sample(dict(shuffled, seed=None), dict(shuffled, seed=None))
    assert capability.same_sample(None, None)
    assert capability.same_sample({"tasks": ["a"]}, {"tasks": ["a"]})


def test_a_comparison_over_different_shares_reads_no_interval_from_the_harness_stderr(tmp_path, monkeypatch):
    samples = {"base": {"tasks": ["a"]}, "edited": None}
    monkeypatch.setattr(capability, "run_identity", lambda where, *a, **k: {"sample": samples[Path(where).name]})
    monkeypatch.setattr(capability, "per_item_scores", lambda *a, **k: {"x": 1.0})
    monkeypatch.setattr(capability, "item_entries", lambda *a, **k: {})
    report = {"tasks": ["hellaswag"], "scores": {"hellaswag": {"acc,none": 0.5, "acc_stderr,none": 0.05}}}
    entry = capability.compare(report, report, base_dir=tmp_path / "base", edited_dir=tmp_path / "edited",
                               seed=0, n_resamples=50)["deltas"]["hellaswag"]
    assert entry["delta_pp"] is None and entry.get("ci_95_pp") is None
    assert "same items" in entry["delta_not_read"]


def test_a_shuffled_share_with_no_seed_makes_no_repeat_and_matches_no_record():
    import importlib.util

    from ablator.evaluate.noise import conditions_mismatch

    spec = importlib.util.spec_from_file_location("null_repeat", Path(__file__).parents[1] / "scripts" /
                                                  "null_repeat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    unseeded = {"limit": 0.2, "shuffle": {"scicode": True}, "seed": None}
    assert module.identity_mismatch({"sample": unseeded}, {"sample": dict(unseeded)})
    assert conditions_mismatch({"conditions": {"sample": unseeded}}, {"sample": dict(unseeded)})
    seeded = dict(unseeded, seed=0)
    assert conditions_mismatch({"conditions": {"sample": seeded}}, {"sample": dict(seeded)}) == []


def test_the_tasks_a_job_left_out_are_part_of_its_share(tmp_path):
    from tests.test_terminal_bench import REF, STAMP

    out = tmp_path / "job"
    (out / STAMP).mkdir(parents=True)
    config = {"job_name": STAMP, "n_samples": 5, "agents": [{"name": AGENT}], "environment": {"type": "docker"},
              "datasets": [{"name": DATASET, "ref": REF, "exclude_task_names": ["b", "a"]}]}
    (out / STAMP / "config.json").write_text(json.dumps(config), encoding="utf-8")
    assert capability.harbor_settings(out, "terminal_bench")["sample"] == {"excluded": ["a", "b"]}


def test_a_concurrent_harbor_run_is_scaled_by_its_rounds_of_trials():
    """Issue #866: nine of ninety tasks eight at a time are two rounds, all of them twelve, so the estimate is six
    times the time, not ten; attempts count as trials, and a run whose concurrency is not known says it was scaled by
    the share."""
    drawn, population = {"terminal_bench": [f"t{i}" for i in range(9)]}, {"terminal_bench": 90}
    read = {"terminal_bench": 9 / 90}
    est = capability.full_time_estimate(200.0, read, drawn, population, runner="harbor", n_concurrent=8)
    assert est["full_seconds_estimate"] == 200.0 / 2 * 12
    assert "2 rounds here and 12 for all of it" in est["full_seconds_estimate_read_as"]
    # three attempts each: 27 trials are 4 rounds, 270 are 34
    est = capability.full_time_estimate(200.0, read, drawn, population, runner="harbor", n_attempts=3, n_concurrent=8)
    assert est["full_seconds_estimate"] == round(200.0 / 4 * 34, 1)
    # one at a time is the share again
    est = capability.full_time_estimate(200.0, read, drawn, population, runner="harbor", n_concurrent=1)
    assert est["full_seconds_estimate"] == 2000.0
    est = capability.full_time_estimate(200.0, read, drawn, population, runner="harbor")
    assert est["full_seconds_estimate"] == 2000.0
    assert "concurrency was not named" in est["full_seconds_estimate_read_as"]
    est = capability.full_time_estimate(200.0, {"aa_lcr": 0.1}, {}, {}, runner="evalscope", eval_batch_size=4)
    assert est["full_seconds_estimate"] == 2000.0 and "4 at a time" in est["full_seconds_estimate_read_as"]
    est = capability.full_time_estimate(200.0, {"a": 0.1, "b": 0.2}, {}, {}, runner="evalscope")
    assert est["full_seconds_estimate"] is None
    # review round 1: a concurrency or trial count named again in the harness arguments is not the one read
    for again in (["--n-concurrent", "1"], ["--n-concurrent=1"], ["-k", "3"], ["-k3"], ["--n-samples", "3"]):
        est = capability.full_time_estimate(200.0, read, drawn, population, runner="harbor", n_concurrent=8,
                                            extra_args=["--debug", *again])
        assert est["full_seconds_estimate"] == 2000.0
        assert "--harness-args names" in est["full_seconds_estimate_read_as"]


def test_the_cli_run_scales_the_estimate_by_the_concurrency_it_handed_harbor(tmp_path, monkeypatch):
    """Issue #866, end to end: the concurrency the call hands harbor is the one the estimate reads."""
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls = []
    monkeypatch.setattr(subprocess, "run", _harbor(calls))
    ticks = iter([100.0, 110.0])
    monkeypatch.setattr("time.monotonic", lambda: next(ticks, 110.0))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--seed", "0",
                 "--sample-fraction", "0.1", "--n-concurrent", "2"])
    assert code == 0
    assert any("--n-concurrent" in c and c[c.index("--n-concurrent") + 1] == "2" for c in calls)
    sample = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]["details"]["sample"]
    # two of twenty tasks two at a time are one round, all twenty are ten
    assert sample["full_seconds_estimate"] == 10.0 * 10
