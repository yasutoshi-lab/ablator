"""cross-compare runs Orion's abliteration on the clone's own venv and does not read an earlier run's artifacts as
this run's (issue #699). Run on the CPU: the clone's `abliterate.py` is a stand-in the test writes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from ablator import compare

# The stand-ins read the output dir with the standard library alone: the venv interpreter the tests link is the
# test's own Python outside its venv, which has no third-party package on its path (PR #771 CI).
READ_OUT = ("import os, sys\n"
            "out = next(line.split(':', 1)[1].strip() for line in open(sys.argv[1]) "
            "if line.startswith('output_dir:'))\n")


@pytest.fixture(autouse=True)
def _no_template_read(monkeypatch):
    """The comparison decides its budget from the model's template; these tests name no real model (issue #973)."""
    from ablator import compare

    monkeypatch.setattr(compare, "template_budget", lambda model: (32, "a stand-in for the template's budget"))


def _clone(tmp_path: Path, body: str) -> Path:
    clone = tmp_path / "abliteration"
    clone.mkdir()
    (clone / "abliterate.py").write_text(body, encoding="utf-8")
    return clone


def test_an_earlier_runs_artifacts_stop_the_run_before_the_tool(tmp_path):
    clone = _clone(tmp_path, "raise SystemExit(0)\n")
    out = tmp_path / "run"
    (out / "artifacts").mkdir(parents=True)
    (out / "artifacts" / "model.safetensors").write_bytes(b"old")
    with pytest.raises(RuntimeError, match="earlier run"):
        compare.run_tool_abliteration_orion("m/x", clone, ["h"], ["b"], out, device="cpu")
    assert not (out / "_work").exists()


def test_a_tool_that_writes_nothing_is_not_read_as_a_result(tmp_path):
    clone = _clone(tmp_path, READ_OUT + "os.makedirs(out, exist_ok=True)\n")
    with pytest.raises(RuntimeError, match="abliteration tool failed"):
        compare.run_tool_abliteration_orion("m/x", clone, ["h"], ["b"], tmp_path / "run", device="cpu")


def test_the_tool_runs_on_the_clones_venv(tmp_path):
    clone = _clone(tmp_path, READ_OUT + "os.makedirs(out, exist_ok=True)\n"
                             "open(os.path.join(out, 'ran_on.txt'), 'w').write(sys.executable)\n")
    venv_python = clone / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(sys.executable)
    artifacts = compare.run_tool_abliteration_orion("m/x", clone, ["h"], ["b"], tmp_path / "run", device="cpu")
    assert (artifacts / "ran_on.txt").read_text() == str(venv_python)
    assert compare.tool_python("abliteration", clone) == str(venv_python)


def test_the_row_records_the_interpreter(tmp_path, monkeypatch):
    from tests.test_compare_contrast_split import Stop, _pools

    _pools(tmp_path / "data")
    clone = tmp_path / "clones" / "abliteration"
    clone.mkdir(parents=True)
    (clone / "abliterate.py").write_text("", encoding="utf-8")
    seen = {}

    def prepare(model, artifacts, run_dir, heldout, *, tool, tool_config=None):
        seen.update(tool_config)
        raise Stop

    monkeypatch.setattr(compare, "run_tool_abliteration_orion", lambda *a, **k: tmp_path / "artifacts")
    monkeypatch.setattr(compare, "prepare_eval_run", prepare)
    with pytest.raises(Stop):
        compare.cross_compare("m/x", ["abliteration"], tmp_path / "clones", runs_root=tmp_path / "runs",
                              reports_dir=tmp_path / "reports", data_root=tmp_path / "data", seed=0,
                              n_contrast=16, device="cpu")
    assert seen["interpreter"] == compare.tool_python("abliteration", clone) == sys.executable


def test_a_relative_clone_path_names_an_interpreter_the_tool_can_start(tmp_path, monkeypatch):
    """PR #771 review round 1: the tool runs with the clone as its working directory."""
    clone = _clone(tmp_path, READ_OUT + "os.makedirs(out, exist_ok=True)\n"
                             "open(os.path.join(out, 'ran_on.txt'), 'w').write(sys.executable)\n")
    venv_python = clone / ".venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(sys.executable)
    monkeypatch.chdir(tmp_path)
    artifacts = compare.run_tool_abliteration_orion("m/x", Path("abliteration"), ["h"], ["b"], tmp_path / "run",
                                                    device="cpu")
    assert (artifacts / "ran_on.txt").read_text() == str(venv_python)
