"""The flags that decide which model Harbor asks, and where, are the run's own: `--harness-args` cannot name them
again, and a record whose job config names another model than the side's server is not put on the card
(issue #839). CPU only; `subprocess.run` is patched."""
from __future__ import annotations

import json
import subprocess

import pytest
import yaml

from ablator.cli import main
from ablator.evaluate import capability
from ablator.manifest import init_manifest
from tests.test_terminal_bench import AGENT, _config_root


@pytest.mark.parametrize("args", [["--model", "other"], ["-m", "other"], ["-mother"], ["--model=other"],
                                  ["--base-url", "http://127.0.0.1:9000/v1"], ["--base-url=http://x/v1"],
                                  ["--api-format", "openai_responses"], ["--sm"],
                                  ["--skip-model-parsing-and-provider-mapping"], ["-c", "job.yaml"]])
def test_harness_arguments_cannot_name_harbors_model_or_endpoint_again(tmp_path, monkeypatch, args):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    with pytest.raises(RuntimeError, match="--harness-args"):
        capability.run_agentic("harbor", "http://127.0.0.1:8000/v1", tmp_path, tasks=["terminal_bench"],
                               model_name="local-model", extra_args=args, agent={"name": "terminus-2"},
                               environment={"type": "docker"})
    assert calls == []


def test_other_harness_arguments_still_reach_harbor():
    assert capability.flags_named(["--max-retries", "2", "--ak", "temperature=0", "--n-concurrent", "4"],
                                  capability.HARBOR_MODEL_FLAGS) == []


def test_the_refused_call_is_recorded_as_an_error(tmp_path, monkeypatch):
    root = _config_root(tmp_path, {"agent_environment": {"enabled": True, "benchmark": "terminal_bench"}})
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    code = main(["agentic", "--model", "edited", "--run-dir", str(run_dir), "--runner", "harbor",
                 "--config-root", str(root), "--agent", AGENT, "--environment", "docker",
                 "--harness-args", "--model other --base-url http://127.0.0.1:9000/v1"])
    assert code == 1 and calls == []
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text())["events"][-1]
    assert event["event"] == "agentic" and event["status"] == "error"
    assert "--base-url, --model" in event["details"]["error"]


def test_a_record_whose_job_asked_another_model_is_left_off_the_card(tmp_path):
    from ablator import publish
    from tests.test_hub_card import agentic_side, recorded, run

    tmp_path.mkdir(parents=True, exist_ok=True)
    events = recorded("edit", "save", "eval", "capability") + [
        agentic_side(tmp_path, "base", "test/fixture-base", 0.40),
        agentic_side(tmp_path, "edited", str(tmp_path / "artifacts"), 0.35)]
    path = tmp_path / "agentic" / "edited" / "agentic_harbor.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["settings"]["model"] = "other-model"
    path.write_text(json.dumps(record), encoding="utf-8")
    result, _, _ = run(tmp_path, events=events)
    assert result["base_card"]["evidence"]["agentic"]["read_as"]["harbor"] == \
        "a side's harness asked for another model than the server's it names"
    assert "| Terminal-Bench 2.1 |" not in (tmp_path / publish.CARD_NAME).read_text(encoding="utf-8")
