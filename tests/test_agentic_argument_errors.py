"""A `--judge`, `--agent-kwarg` or `--harness-args` the run cannot read is refused with the flag and the value named,
and the refusal is an `agentic` error event in the manifest, not a traceback before any event (issue #851). CPU only;
no harness starts."""
from __future__ import annotations

import subprocess

import pytest
import yaml

from ablator.cli import main
from ablator.manifest import init_manifest
from tests.test_terminal_bench import AGENT, _config_root


@pytest.mark.parametrize("flags,named", [(["--judge", "{bad"], "--judge"),
                                         (["--judge", "{}x"], "--judge"),
                                         (["--agent-kwarg", "invalid"], "--agent-kwarg"),
                                         (["--agent-kwarg", "=value"], "--agent-kwarg"),
                                         (["--harness-args", '"unclosed'], "--harness-args")])
def test_an_unreadable_argument_is_recorded_as_an_error(tmp_path, monkeypatch, capsys, flags, named):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker", *flags])
    assert code == 1 and calls == []
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "error"
    assert named in event["details"]["error"] and "#851" in event["details"]["error"]
    assert "Traceback" not in capsys.readouterr().err


def test_a_value_after_the_first_equals_sign_stays_the_value(tmp_path, monkeypatch):
    from ablator.evaluate import capability

    seen = {}

    def fake(runner, endpoint, out, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stopped by the test")

    monkeypatch.setattr(capability, "run_agentic", fake)
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor", "--config-root",
          str(root), "--agent", AGENT, "--environment", "docker", "--agent-kwarg", "expr=a=b",
          "--harness-args", "--max-retries 2"])
    assert seen["agent_kwargs"] == {"expr": "a=b"} and seen["extra_args"] == ["--max-retries", "2"]
