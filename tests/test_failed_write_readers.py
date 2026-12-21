"""issue #579: an artifact a save or export failed into is not read by eval, heal or capability as the artifact the
record names. The run dirs are a record and a few files the test put, and the loaders are replaced so a reader that
went on to load would fail the test."""
from pathlib import Path

import pytest

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.artifacts import artifact_hashes
from ablator.cli import main

FAILED_EXPORT = {"event": "export", "status": "error", "time": "t2",
                 "details": {"method": "shard by shard", "sizes": {"model.safetensors": 9},
                             "reason": "the shard path could not put back rows the record named"}}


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
    manifest_mod.update(manifest, edit={"arm": "A"})
    manifest_mod.write(run_dir, manifest)
    return run_dir


@pytest.fixture
def no_load(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a model was loaded from an artifact a write failed into")

    for name in ("load_model_and_tokenizer", "load_artifact_model"):
        if hasattr(cli, name):
            monkeypatch.setattr(cli, name, refuse)


def test_capability_does_not_score_an_artifact_a_write_failed_into(tmp_path, capsys, no_load):
    run_dir = _run(tmp_path, [FAILED_EXPORT])
    assert main(["capability", "--run-dir", str(run_dir), "--model", "test-model"]) == 1
    assert "is not the artifact the record names" in capsys.readouterr().err


def test_eval_does_not_read_an_artifact_a_write_failed_into(tmp_path, capsys, no_load):
    run_dir = _run(tmp_path, [FAILED_EXPORT])
    assert main(["eval", "--run-dir", str(run_dir), "--model", "test-model"]) == 1
    assert "is not the artifact the record names" in capsys.readouterr().err
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "eval" and event["status"] == "error"
    assert event["details"]["refuses"] == "export"


def test_heal_does_not_train_on_an_artifact_a_write_failed_into(tmp_path, capsys, monkeypatch, no_load):
    from ablator import heal

    run_dir = _run(tmp_path, [FAILED_EXPORT])
    # The run reaches the training step: a candidate with a training set, so what stops it is the artifact.
    monkeypatch.setattr(heal, "compose_eval", lambda run_dir, manifest: {})
    monkeypatch.setattr(heal, "trigger", lambda before, **kw: {"candidate": True, "fired": [], "checked": {},
                                                               "thresholds": {}})
    monkeypatch.setattr(heal, "pairs_from_file", lambda path, **kw: [{"prompt": "p"}])
    (run_dir / "eval" / "paired").mkdir(parents=True)
    (run_dir / "eval" / "paired" / "pairs.jsonl").write_text('{"prompt": "p", "base": "a", "edited": "b"}\n',
                                                              encoding="utf-8")
    code = main(["heal", "--model", "test-model", "--run-dir", str(run_dir), "--train"])
    assert code == 1
    assert "is not the artifact the record names" in capsys.readouterr().err
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "heal" and event["status"] == "refused"
