"""A Harbor job is read as the run it was asked to be: it ran a trial, the drawn tasks and no other, and each task
the trials the run named; otherwise the call stops as an error and writes no record (issue #841). CPU only;
`subprocess.run` is patched."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest
from tests.test_agentic_sample_fraction import TASKS
from tests.test_terminal_bench import AGENT, _config_root, _job, _trial


def _call(tmp_path, monkeypatch, write, extra=()):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["harbor", "download"]:
            out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
            for name in TASKS:
                (out / name).mkdir(parents=True, exist_ok=True)
                (out / name / "task.toml").write_text("", encoding="utf-8")
        elif cmd[:2] == ["harbor", "run"]:
            named = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include-task-name"]
            write(Path(cmd[cmd.index("--jobs-dir") + 1]), named)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--seed", "0",
                 "--sample-fraction", "0.2", "--trials-per-task", "2", *extra])
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    return code, event, run_dir


def _trials(tasks, k=2):
    return [_trial(task, f"{task}__{i}") for task in tasks for i in range(k)]


def test_a_job_that_ran_every_drawn_task_is_recorded(tmp_path, monkeypatch):
    code, event, run_dir = _call(tmp_path, monkeypatch, lambda out, named: _job(out, _trials(named)))
    assert code == 0 and event["status"] == "ok"
    record = json.loads((run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8"))
    # the listing named 20 tasks against the 90 the benchmark's record names, and the gap is written down
    assert "named 20 tasks" in record["sample"]["population_read_as"]


def test_a_job_that_left_a_drawn_task_out_stops(tmp_path, monkeypatch):
    code, event, run_dir = _call(tmp_path, monkeypatch, lambda out, named: _job(out, _trials(named[:-1])))
    assert code == 1 and event["status"] == "error" and "not run:" in event["details"]["error"]
    assert not (run_dir / "agentic" / "agentic_harbor.json").exists()


def test_a_job_that_ran_a_task_not_drawn_stops(tmp_path, monkeypatch):
    extra = next(task for task in TASKS if task not in capability.draw_tasks(TASKS, 0.2, 0, "terminal_bench"))
    code, event, _ = _call(tmp_path, monkeypatch, lambda out, named: _job(out, _trials([*named, extra])))
    assert code == 1 and f"not drawn: {extra}" in event["details"]["error"]


def test_a_task_read_fewer_times_than_asked_stops(tmp_path, monkeypatch):
    code, event, _ = _call(tmp_path, monkeypatch,
                           lambda out, named: _job(out, _trials(named[:1], 1) + _trials(named[1:])))
    assert code == 1 and "2 trials per task" in event["details"]["error"]


def test_a_job_with_no_trial_stops(tmp_path, monkeypatch):
    code, event, _ = _call(tmp_path, monkeypatch, lambda out, named: _job(out, []))
    assert code == 1 and "ran no trial" in event["details"]["error"]


def test_with_no_count_named_the_jobs_own_count_is_the_one_read(tmp_path):
    """Review round 1: the count the job's config names stands in for one the call did not name."""
    _job(tmp_path, _trials(["a"], 1) + _trials(["b"], 3), config={"job_name": "j", "n_samples": 1})
    out = tmp_path.parent / (tmp_path.name + "-none")
    assert "read 1 trials per task" in capability.harbor_job_problem(
        next(tmp_path.iterdir()), "terminal_bench", None, None)
    _job(out, _trials(["a"], 1) + _trials(["b"], 3), config={"job_name": "j"})
    assert "names no trial count" in capability.harbor_job_problem(next(out.iterdir()), "terminal_bench", None, None)
