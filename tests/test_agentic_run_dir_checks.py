"""issue #669: `agentic` names the step to run first when the run dir has no manifest, and refuses a --config-root
that holds no eval/default.yaml instead of reading the defaults. `subprocess.run` is patched so no harness runs."""

import subprocess

import pytest
import yaml

from ablator.cli import main
from ablator.manifest import init_manifest


@pytest.fixture
def no_harness(monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    return calls


def _root(tmp_path):
    root = tmp_path / "configs"
    (root / "eval").mkdir(parents=True)
    (root / "eval" / "default.yaml").write_text(yaml.safe_dump({"capability": {}}), encoding="utf-8")
    return root


def test_a_run_dir_with_no_manifest_names_the_provenance_step(tmp_path, no_harness, capsys):
    code = main(["agentic", "--model", "m", "--run-dir", str(tmp_path / "run"), "--runner", "evalscope",
                 "--config-root", str(_root(tmp_path))])
    assert code == 1 and no_harness == []
    assert "ablator provenance" in capsys.readouterr().err


@pytest.mark.parametrize("side", [None, "base"])
def test_a_config_root_one_level_too_high_is_refused(tmp_path, no_harness, capsys, side):
    """The parent of the configs dir, as the old help text read (issue #669)."""
    _root(tmp_path)
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="m", config="agentic")
    code = main(["agentic", "--model", "m", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--config-root", str(tmp_path)] + (["--side", side] if side else []))
    assert code == 1 and no_harness == []
    assert "holds no eval/default.yaml" in capsys.readouterr().err
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["status"] == "error" and "eval/default.yaml" in event["details"]["error"]
    # A failed retry on a side supersedes that side's earlier result (issue #669 review round 2).
    assert event["details"]["side"] == side


def test_a_cited_run_is_refused_by_its_guard_before_the_config_root_is_recorded(tmp_path, no_harness, monkeypatch):
    """The retention guard reads first, so a failed retry on a cited run does not stand as its latest call (issue
    #669 review round 3)."""
    from ablator import cli

    _root(tmp_path)
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="m", config="agentic")
    monkeypatch.setattr(cli, "_retention_guard", lambda *a, **k: "the run is cited")
    code = main(["agentic", "--model", "m", "--run-dir", str(run_dir), "--runner", "evalscope", "--side", "base",
                 "--config-root", str(tmp_path)])
    assert code != 0 and no_harness == []
    events = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8")).get("events") or []
    assert not any("eval/default.yaml" in str((e.get("details") or {}).get("error")) for e in events)


def test_a_config_root_whose_eval_default_is_a_dir_is_refused_and_recorded(tmp_path, no_harness, capsys):
    """issue #669 review round 4: a dir named eval/default.yaml is no file, so the run stops on the check."""
    root = tmp_path / "configs"
    (root / "eval" / "default.yaml").mkdir(parents=True)
    run_dir = tmp_path / "run"
    init_manifest(run_dir, model="m", config="agentic")
    code = main(["agentic", "--model", "m", "--run-dir", str(run_dir), "--runner", "evalscope",
                 "--config-root", str(root)])
    assert code == 1 and no_harness == []
    assert "holds no eval/default.yaml" in capsys.readouterr().err
