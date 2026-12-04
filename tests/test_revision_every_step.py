"""A run that names a revision reads the same commit at every step (issue #280).

The sweep built its extract, edit and eval calls without `--revision`, so each seed loaded the head of the branch.
The capability path scored the base arm with `pretrained=<model>` and no revision, so an edit made from commit X
was compared with a base read at the branch head. The checks stand in for the harness and the steps, so they need
no card, no model and no lm-eval install.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ablator import backend
from ablator.evaluate import capability


def test_the_sweep_hands_the_revision_to_every_step(tmp_path, monkeypatch):
    from ablator import cli

    steps: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: steps.append(cmd) or 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1", "--revision", "abc123",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    cli.cmd_sweep(args)
    assert [c[0] for c in steps] == ["extract", "edit", "eval", "extract", "edit", "eval"]
    for cmd in steps:
        assert cmd[cmd.index("--revision") + 1] == "abc123"


def test_the_harness_loads_the_base_at_the_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(capability, "_lm_eval_version", lambda: "0.4.13")
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        out = Path(cmd[cmd.index("--output_path") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "lm_eval_results.json").write_text(json.dumps({"results": {}}), encoding="utf-8")

        class Proc:
            returncode = 0
            stderr = ""

        return Proc()

    monkeypatch.setattr(capability.subprocess, "run", fake_run)
    record = capability.run_lm_eval("org/model", tmp_path / "hf", revision="abc123", device="cpu")
    cmd = commands[-1]
    assert cmd[cmd.index("--model_args") + 1] == "pretrained=org/model,dtype=bfloat16,revision=abc123"
    assert cmd[cmd.index("--device") + 1] == "cpu" and record["revision"] == "abc123"
    args, name = backend.harness_args({"backend": "vllm", "chosen": {"max_num_seqs": 4}}, "org/model", "abc123")
    assert name == "vllm" and "revision=abc123" in args.split(",")
    capability.run_lm_eval("org/model", tmp_path / "vllm", model_args=args, model_backend=name, device="cpu")
    # The vLLM path does not read the HF loader's device flag.
    assert "--device" not in commands[-1]


def test_capability_scores_the_base_at_the_commit_the_edit_was_made_from(tmp_path, monkeypatch):
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    (run_dir / "artifacts").mkdir()
    seen: list[dict] = []

    def fake_lm_eval(model, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        seen.append({"model": model, **kwargs})
        return {"lm_eval_version": "0.4.13", "scores": {}, "model": model}

    monkeypatch.setattr(capability, "run_lm_eval", fake_lm_eval)
    monkeypatch.setattr(capability, "compare", lambda *a, **k: {"deltas": {}})
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "abc123"}, "abc123"))
    args = cli.build_parser().parse_args(["capability", "--model", "org/model", "--run-dir", str(run_dir),
                                          "--revision", "abc123", "--device", "cpu"])
    assert cli.cmd_capability(args) == 0
    assert seen[0]["model"] == "org/model" and seen[0]["revision"] == "abc123"
    assert seen[1].get("revision") is None
    written = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert written["base"]["resolved_revision"] == "abc123"
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    assert [e for e in events if e["event"] == "capability"][-1]["details"]["resolved_revision"] == "abc123"
