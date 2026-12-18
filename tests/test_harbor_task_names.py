"""The tasks a share is drawn from are named as Harbor names them: the ``[task] name`` of each ``task.toml``, else the
task's dir (issue #902). A package dataset names its tasks ``org/name``; a draw named by dir matched none of them.
CPU only; `subprocess.run` is patched."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest
from tests.test_agentic_sample_fraction import TASKS
from tests.test_terminal_bench import AGENT, _config_root, _job, _trial

ORG = "terminal-bench"


def _download(cmd, named=True):
    out = Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1"
    for name in TASKS:
        (out / name).mkdir(parents=True, exist_ok=True)
        body = f'schema_version = "1.1"\n\n[task]\nname = "{ORG}/{name}"\n' if named else ""
        (out / name / "task.toml").write_text(body, encoding="utf-8")


def _listing(tmp_path, named):
    def fake_run(cmd, **kwargs):
        _download(cmd, named)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
    return capability.harbor_task_names("terminal-bench/terminal-bench-2-1", tmp_path, fake_run)


def test_the_listing_reads_the_name_the_task_gives(tmp_path):
    assert _listing(tmp_path, named=True) == [f"{ORG}/{name}" for name in TASKS]


def test_a_task_that_gives_no_name_is_named_by_its_dir(tmp_path):
    assert _listing(tmp_path, named=False) == TASKS


def test_the_same_seed_draws_the_same_tasks_under_either_name():
    plain = capability.draw_tasks(TASKS, 0.2, 0, "terminal_bench")
    named = capability.draw_tasks([f"{ORG}/{name}" for name in TASKS], 0.2, 0, "terminal_bench")
    assert named == [f"{ORG}/{name}" for name in plain]


def test_a_task_toml_that_cannot_be_read_stops_the_listing(tmp_path):
    def fake_run(cmd, **kwargs):
        _download(cmd)
        (Path(cmd[cmd.index("-o") + 1]) / "terminal-bench-2-1" / TASKS[0] / "task.toml").write_text(
            "[task\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="cannot be read"):
        capability.harbor_task_names("terminal-bench/terminal-bench-2-1", tmp_path, fake_run)


def test_harbor_is_handed_the_names_it_matches_and_the_trials_it_writes_are_read(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    handed: list[str] = []

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["harbor", "download"]:
            _download(cmd)
        elif cmd[:2] == ["harbor", "run"]:
            handed.extend(cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include-task-name")
            # harbor writes each trial's task_name as the task's own name, the one it matched the filter against,
            # and names the trial's dir after the part past the org
            names = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include-task-name"]
            _job(Path(cmd[cmd.index("--jobs-dir") + 1]),
                 [_trial(task, f"{task.split('/')[-1]}__000000{i}") for task in names for i in range(2)])
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", "--seed", "0",
                 "--sample-fraction", "0.2", "--trials-per-task", "2"])
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    assert code == 0 and event["status"] == "ok", event
    drawn = [f"{ORG}/{name}" for name in capability.draw_tasks(TASKS, 0.2, 0, "terminal_bench")]
    assert handed == drawn
    record = json.loads((run_dir / "agentic" / "agentic_harbor.json").read_text(encoding="utf-8"))
    assert record["sample"]["drawn"]["terminal_bench"] == drawn


def test_the_listing_is_downloaded_into_a_dir_of_its_own_and_removed(tmp_path):
    """Issue #972: two calls listing the tasks in one dir do not remove each other's download."""
    seen = []

    def run(argv, **kwargs):
        target = Path(argv[argv.index("-o") + 1])
        seen.append(target)
        (target / "task-a").mkdir(parents=True)
        (target / "task-a" / "task.toml").write_text('[task]\nname = "task-a"\n', encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0, "", "")

    assert capability.harbor_task_names("d", tmp_path, run) == ["task-a"]
    assert capability.harbor_task_names("d", tmp_path, run) == ["task-a"]
    assert seen[0] != seen[1] and all(path.parent == tmp_path and not path.exists() for path in seen)
