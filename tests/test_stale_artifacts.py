"""issue #386: an edit that did not save leaves an earlier call's artifact, and a reader does not take it as the
edit the record describes. The run dirs are a record and a few files the test put, so no model is loaded."""
from pathlib import Path

from ablator import manifest as manifest_mod
from ablator.artifacts import (
    artifact_hashes,
    edit_after_artifact,
    stale_artifact_reason,
)
from ablator.cli import main


def _run(tmp_path: Path, events_after_save: list[dict]) -> Path:
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="test", seed=0)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir()
    (artifacts / "config.json").write_text("{}")
    (artifacts / "model.safetensors").write_bytes(b"A-weights")
    sizes = {p.name: p.stat().st_size for p in artifacts.iterdir()}
    manifest["events"] = [
        {"event": "edit", "status": "ok", "time": "t0", "details": {"arm": "A"}},
        {"event": "save", "status": "ok", "time": "t1",
         "details": {"arm": "A", "sizes": sizes, "hashes": artifact_hashes(artifacts)}},
        *events_after_save,
    ]
    last = [e for e in manifest["events"] if e["event"] == "edit"][-1]
    manifest_mod.update(manifest, edit={"arm": last["details"]["arm"]})
    manifest_mod.write(run_dir, manifest)
    return run_dir


def test_an_edit_after_the_save_makes_the_artifact_stale(tmp_path):
    run_dir = _run(tmp_path, [{"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "B"}}])
    manifest = manifest_mod.load(run_dir)
    assert edit_after_artifact(manifest)["details"]["arm"] == "B"
    assert "not the edit the record describes" in stale_artifact_reason(manifest)


def test_an_edit_that_applied_nothing_does_not_make_it_stale(tmp_path):
    run_dir = _run(tmp_path, [{"event": "edit", "status": "not applied", "time": "t2", "details": {"arm": "B"}}])
    assert stale_artifact_reason(manifest_mod.load(run_dir)) is None
    assert stale_artifact_reason(manifest_mod.load(_run(tmp_path / "fresh", []))) is None


def test_the_export_does_not_write_an_earlier_edit_under_the_latest_record(tmp_path):
    run_dir = _run(tmp_path, [{"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "B"}}])
    assert main(["export", "--run-dir", str(run_dir), "--model", "test-model"]) == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "export" and event["status"] == "refused"
    assert "not the edit the record describes" in event["details"]["reason"]
    # The same directory with no later edit is read as it stands.
    fresh = _run(tmp_path / "fresh", [])
    assert main(["export", "--run-dir", str(fresh), "--model", "test-model"]) == 0


def test_capability_does_not_score_an_earlier_edit_as_the_latest(tmp_path, capsys):
    run_dir = _run(tmp_path, [{"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "B"}}])
    assert main(["capability", "--run-dir", str(run_dir), "--model", "test-model"]) == 1
    assert "not the edit the record describes" in capsys.readouterr().err


def test_the_writer_is_read_by_order_whether_or_not_it_recorded_sizes(tmp_path):
    """PR #426 review round 1: a save that recorded no sizes or hashes still wrote the weights on disk."""
    later_save = {"event": "save", "status": "ok", "time": "t3", "details": {"arm": "B"}}
    edit_b = {"event": "edit", "status": "ok", "time": "t2", "details": {"arm": "B"}}
    # A newer save without sizes, after the edit, makes the artifact the latest edit's.
    assert stale_artifact_reason(manifest_mod.load(_run(tmp_path / "a", [edit_b, later_save]))) is None
    # A save without sizes followed by an unsaved edit is still stale.
    edit_c = {"event": "edit", "status": "ok", "time": "t4", "details": {"arm": "C"}}
    assert stale_artifact_reason(manifest_mod.load(_run(tmp_path / "b", [edit_b, later_save, edit_c])))
