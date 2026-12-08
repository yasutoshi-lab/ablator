"""The Agentic harness wiring (docs/evaluation.md 4.3.1, issue #15).

The harness runs as an external process, so the record has to carry the runner, the endpoint, the tasks
and the server it talked to — including when the harness is not installed. A missing harness is an error,
not a silent skip, and the event still says what was asked for, so a run cannot read as an evaluation
that happened.

`subprocess.run` is patched: what is under test is what the command records and how a failure is
reported, not whether BFCL or tau2-bench is installed here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from ablator.cli import main
from ablator.manifest import init_manifest


def _yaml_load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_agentic_records_the_runner_and_the_server_identity(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir),
                 "--runner", "bfcl", "--endpoint", "http://127.0.0.1:8000/v1",
                 "--server-model", "edited-artifact",
                 "--server-args", "--gpu-memory-utilization 0.9",
                 "--tasks", "no_function,logic", "--harness-args", "--max-tokens 2048"])
    assert code == 0

    # The harness was called with the endpoint as the model id, the tasks, and the extra flags passed
    # unchanged.
    assert calls[0] == ["bfcl", "generate", "--model", "http://127.0.0.1:8000/v1", "--backend", "openai",
                        "--test-category", "no_function,logic", "--max-tokens", "2048"]

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "ok"
    details = event["details"]
    # The server is not started by ablator, but its identity is part of the measurement: the same
    # harness against a differently configured server is a different number.
    assert details["server"] == {"model_id": "edited-artifact",
                                 "args": ["--gpu-memory-utilization", "0.9"]}
    assert details["tasks"] == ["no_function", "logic"]
    assert details["runner"] == "bfcl"
    assert details["endpoint"] == "http://127.0.0.1:8000/v1"


def test_a_missing_harness_is_recorded_as_an_error_not_a_skip(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def missing(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(subprocess, "run", missing)

    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir),
                 "--runner", "tau2", "--endpoint", "http://127.0.0.1:8000/v1"])
    assert code == 1

    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "error"
    assert "not installed" in event["details"]["error"]
    # What was asked for is still recorded: the run shows an evaluation that was attempted and failed,
    # not one that was performed.
    assert event["details"]["runner"] == "tau2" and event["details"]["tasks"] == []
    assert event["details"]["server"]["model_id"] == "fixture"


def test_a_failing_harness_is_not_reported_as_a_result(monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")

    def failing(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="task set not found")

    monkeypatch.setattr(subprocess, "run", failing)

    code = main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "tau2"])
    assert code == 1
    event = _yaml_load(run_dir / "manifest.yaml")["events"][-1]
    assert event["status"] == "error"
    assert "task set not found" in event["details"]["error"]


def test_the_command_line_cannot_ask_for_an_unknown_runner():
    from ablator.cli import build_parser

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["agentic", "--model", "m", "--run-dir", "r", "--runner", "swe_bench"])
