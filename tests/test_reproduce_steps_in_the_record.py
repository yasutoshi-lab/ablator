"""A reproduce run restores the edit's save, runs only the steps the record holds, and writes its event when a step
raises (issue #990). The steps are named by the test, so nothing loads a model."""

import pytest

from ablator import environment
from ablator import manifest as manifest_mod
from ablator import reproduce as reproduce_mod
from ablator.cli import main


def _original(tmp_path, *steps, save=False):
    manifest = manifest_mod.init_manifest(tmp_path / "original", model="test-model", config="test-config", seed=7,
                                          environment={"torch": "test-named"})
    for step in steps:
        manifest_mod.append_event(tmp_path / "original", manifest, step)
        if step == "edit" and save:
            manifest_mod.append_event(tmp_path / "original", manifest, "save")
    return tmp_path / "original"


def _steps(monkeypatch, calls, raises=None):
    monkeypatch.setattr(environment, "collect", lambda: {"torch": "test-named"})

    def fn(step):
        def run(ns):
            calls.append((step, getattr(ns, "save", None)))
            if step == raises:
                raise RuntimeError("the test's eval failed")
            return 0
        return run

    for step in reproduce_mod.PIPELINE_STEPS:
        monkeypatch.setattr(f"ablator.cli.cmd_{step}", fn(step))


@pytest.mark.parametrize("save", [True, False])
def test_the_edit_saves_when_the_original_run_saved_it(tmp_path, monkeypatch, save):
    original = _original(tmp_path, "provenance", "extract", "edit", "eval", save=save)
    calls: list = []
    _steps(monkeypatch, calls)
    assert main(["reproduce", "--run-dir", str(original), "--into", str(tmp_path / "second")]) == 0
    assert dict(calls)["edit"] is save
    steps = {s["step"]: s for s in manifest_mod.load(tmp_path / "second")["events"][-1]["details"]["steps"]}
    assert ("save" in steps["edit"]) is save


def test_a_save_before_the_edit_does_not_count():
    manifest = {"events": [{"event": "edit", "status": "ok"}, {"event": "save", "status": "ok"},
                           {"event": "edit", "status": "ok"}]}
    assert reproduce_mod.saved_after_the_edit(manifest) is False
    manifest["events"].append({"event": "save", "status": "error"})
    assert reproduce_mod.saved_after_the_edit(manifest) is False
    manifest["events"].append({"event": "save", "status": "ok"})
    assert reproduce_mod.saved_after_the_edit(manifest) is True


def test_an_export_the_record_does_not_hold_is_not_run(tmp_path, monkeypatch):
    original = _original(tmp_path, "provenance", "extract", "edit", "eval")
    calls: list = []
    _steps(monkeypatch, calls)
    assert main(["reproduce", "--run-dir", str(original), "--into", str(tmp_path / "second")]) == 0
    assert "export" not in dict(calls)
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    export = [s for s in event["details"]["steps"] if s["step"] == "export"][0]
    assert export["status"] == "not_in_the_record" and event["status"] == "ok"


def test_a_step_that_raised_is_recorded_as_stopped_before_the_error_goes_on(tmp_path, monkeypatch):
    original = _original(tmp_path, "provenance", "extract", "edit", "eval", "export")
    calls: list = []
    _steps(monkeypatch, calls, raises="eval")
    with pytest.raises(RuntimeError, match="the test's eval failed"):
        main(["reproduce", "--run-dir", str(original), "--into", str(tmp_path / "second")])
    event = manifest_mod.load(tmp_path / "second")["events"][-1]
    assert event["event"] == "reproduce" and event["status"] == "stopped"
    assert event["details"]["stopped_at"] == "eval"
    eval_step = [s for s in event["details"]["steps"] if s["step"] == "eval"][0]
    assert "RuntimeError" in eval_step["reason"] and "export" not in dict(calls)


def test_a_save_after_the_recorded_eval_does_not_count():
    """PR review round 1: the eval ran on rebuilt weights, and a later call saved them."""
    manifest = {"events": [{"event": "edit", "status": "ok"},
                           {"event": "eval", "status": "ok", "details": {"weights_source": "reconstruction"}},
                           {"event": "save", "status": "ok"}]}
    assert reproduce_mod.saved_after_the_edit(manifest) is False
    manifest["events"].insert(1, {"event": "save", "status": "ok"})
    manifest["events"][2]["details"]["weights_source"] = "artifact"
    assert reproduce_mod.saved_after_the_edit(manifest) is True
    manifest["events"][2]["details"]["weights_source"] = "reconstruction"
    assert reproduce_mod.saved_after_the_edit(manifest) is False
