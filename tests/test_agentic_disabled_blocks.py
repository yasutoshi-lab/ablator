"""A run with no --tasks reads its judge, sandbox and context cap from the blocks of the tasks it submits only
(issue #707). `subprocess.run` is patched, so the command is read as it would be handed to the harness."""

from __future__ import annotations

import subprocess

import yaml

from ablator.cli import main
from ablator.manifest import init_manifest


def test_a_block_left_off_hands_nothing_to_the_command_or_the_record(tmp_path, monkeypatch):
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": {
        "instruction_following": {"enabled": True, "benchmark": "ifbench"},
        "long_context": {"enabled": False, "benchmark": "aa_lcr", "judge_model": "judge-a", "max_context": 4096},
        "code_generation": {"enabled": False, "benchmark": "scicode", "sandbox": "docker"},
    }}), encoding="utf-8")
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="fixture", config="agentic")
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    main(["agentic", "--model", "fixture", "--run-dir", str(run_dir), "--runner", "evalscope",
          "--config-root", str(root)])
    assert calls and calls[0][calls[0].index("--datasets") + 1] == "ifbench"
    assert "--judge" not in calls[0] and "--sandbox" not in calls[0]
    details = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]["details"]
    assert details.get("judge") is None and details.get("sandbox") is None and details.get("max_context") is None
