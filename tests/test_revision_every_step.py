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
    # The branch is resolved once, so a branch that moves during the sweep does not move a later step's base (PR
    # #347 review round 2).
    lookups = iter(["abc123", "moved999"])
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: next(lookups))
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1", "--revision", "main",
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
    args, name = backend.harness_args(
        {"backend": "vllm", "chosen": {"max_num_seqs": 4, "enable_prefix_caching": False}}, "org/model", "abc123",
    )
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


def _capability_run(tmp_path, monkeypatch, edit_block: dict | None, *flags: str):
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    if edit_block is not None:
        manifest = manifest_mod.load(run_dir)
        manifest_mod.update(manifest, edit=edit_block)
        manifest_mod.write(run_dir, manifest)
    (run_dir / "artifacts").mkdir()
    seen: list[dict] = []

    def fake_lm_eval(model, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        seen.append({"model": model, **kwargs})
        return {"lm_eval_version": "0.4.13", "scores": {}, "model": model}

    monkeypatch.setattr(capability, "run_lm_eval", fake_lm_eval)
    monkeypatch.setattr(capability, "compare", lambda *a, **k: {"deltas": {}})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "moved999")
    args = cli.build_parser().parse_args(["capability", "--model", "org/model", "--run-dir", str(run_dir),
                                          "--device", "cpu", *flags])
    return cli.cmd_capability(args), seen, run_dir


def test_a_call_without_a_revision_reads_the_commit_the_edit_was_made_from(tmp_path, monkeypatch):
    """The branch head has moved since the edit, so resolving it again would score another base (PR #347 review
    round 1)."""
    code, seen, _ = _capability_run(tmp_path, monkeypatch,
                                    {"model": "org/model", "resolved_revision": "made111"})
    assert code == 0 and seen[0]["revision"] == "made111"


def test_a_base_at_another_commit_than_the_edits_is_refused(tmp_path, monkeypatch):
    code, seen, run_dir = _capability_run(tmp_path, monkeypatch,
                                          {"model": "org/model", "resolved_revision": "made111"},
                                          "--revision", "main")
    assert code == 1 and not seen
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"]
    refused = [e for e in events if e["event"] == "capability"][-1]
    assert refused["status"] == "refused" and "made111" in refused["details"]["reason"]


def test_an_edited_checkpoint_outside_the_run_is_not_read_against_the_runs_record(tmp_path, monkeypatch):
    """The run's record does not describe weights named from elsewhere, so a requested base is not refused for
    disagreeing with it, and the record says the attribution was not read (PR #347 review round 2)."""
    from ablator import cli
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, edit={"model": "org/model", "resolved_revision": "made111"})
    manifest_mod.write(run_dir, manifest)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    seen: list[dict] = []

    def fake_lm_eval(model, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        seen.append({"model": model, **kwargs})
        return {"lm_eval_version": "0.4.13", "scores": {}, "model": model}

    monkeypatch.setattr(capability, "run_lm_eval", fake_lm_eval)
    monkeypatch.setattr(capability, "compare", lambda *a, **k: {"deltas": {}})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "other222")
    args = cli.build_parser().parse_args(["capability", "--model", "org/model", "--run-dir", str(run_dir),
                                          "--device", "cpu", "--revision", "main", "--edited-path", str(outside)])
    assert cli.cmd_capability(args) == 0 and seen[0]["revision"] == "other222"
    written = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert written["base"]["edited_weights_attributed"].startswith("not read")


def test_automatic_placement_is_handed_as_parallelize(tmp_path, monkeypatch):
    """`auto` is not a torch device, so the HF harness is handed automatic placement instead (PR #347 review round
    3)."""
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
    capability.run_lm_eval("org/model", tmp_path / "auto", device="auto")
    cmd = commands[-1]
    assert "--device" not in cmd and cmd[cmd.index("--model_args") + 1].endswith(",parallelize=True")


def test_a_sweep_whose_revision_cannot_be_pinned_does_not_start(tmp_path, monkeypatch):
    from ablator import cli

    steps: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: steps.append(cmd) or 0)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1", "--revision", "main",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    assert cli.cmd_sweep(args) == 1 and not steps


def test_a_sweep_without_a_revision_pins_the_default_branch_once(tmp_path, monkeypatch):
    """The default branch moves as a named one does, so it is resolved once too (PR #347 review round 4)."""
    from ablator import cli

    steps: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: steps.append(cmd) or 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    lookups = iter(["head111", "moved999"])
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: next(lookups))
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1",
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    cli.cmd_sweep(args)
    assert len(steps) == 6 and all(cmd[cmd.index("--revision") + 1] == "head111" for cmd in steps)


def test_a_streamed_artifact_is_not_read_against_the_runs_provenance(tmp_path, monkeypatch):
    """A streamed export names the directory it read and no commit, so the run's provenance is not put in its
    place and a requested base is not refused for disagreeing with it (PR #347 review round 5)."""
    from ablator import manifest as manifest_mod

    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="org/model", config="capability", seed=0)
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, provenance={"source": "org/model", "revision": "prov000"})
    manifest_mod.write(run_dir, manifest)
    manifest_mod.append_event(run_dir, manifest, "export", status="ok", loaded_by_this_call=False,
                              read_from="/elsewhere/snapshot")
    from ablator import cli

    (run_dir / "artifacts").mkdir()
    seen = []

    def fake_lm_eval(model, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        seen.append({"model": model, **kwargs})
        return {"lm_eval_version": "0.4.13", "scores": {}, "model": model}

    monkeypatch.setattr(capability, "run_lm_eval", fake_lm_eval)
    monkeypatch.setattr(capability, "compare", lambda *a, **k: {"deltas": {}})
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "other222")
    args = cli.build_parser().parse_args(["capability", "--model", "org/model", "--run-dir", str(run_dir),
                                          "--device", "cpu", "--revision", "main"])
    assert cli.cmd_capability(args) == 0 and seen[0]["revision"] == "other222"
    written = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    assert "/elsewhere/snapshot" in written["base"]["edited_weights_attributed"]


def test_an_offline_sweep_reads_a_full_commit_hash_as_pinned(tmp_path, monkeypatch):
    from ablator import cli

    steps: list[list[str]] = []
    monkeypatch.setattr(cli, "main", lambda cmd: steps.append(cmd) or 0)
    monkeypatch.setattr("ablator.report.plot_seed_variation", lambda *a, **k: None)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: None)
    commit = "0123456789abcdef0123456789abcdef01234567"
    args = cli.build_parser().parse_args(["sweep", "--model", "m", "--seeds", "0,1", "--revision", commit,
                                          "--runs-root", str(tmp_path / "runs"),
                                          "--reports-dir", str(tmp_path / "reports"), "--device", "cpu"])
    cli.cmd_sweep(args)
    assert len(steps) == 6 and all(cmd[cmd.index("--revision") + 1] == commit for cmd in steps)
