"""`heal --train` on a run with no artifact is refused with a heal event, and the tokenizer is read on the commit the
edit was made from (issue #709). Run on the CPU on a record the test writes; the loaders are stubs."""

import pytest

from ablator import cli, heal
from ablator import manifest as manifest_mod
from ablator.cli import main


class Stop(Exception):
    pass


def _run(tmp_path, monkeypatch, with_artifact):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="test", seed=0)
    manifest["events"] = [{"event": "edit", "status": "ok", "time": "t0", "details": {"arm": "A"}}]
    manifest_mod.update(manifest, edit={"arm": "A", "model": "test-model", "resolved_revision": "sha-edit"},
                        provenance={"source": "test-model", "revision": "sha-edit"})
    manifest_mod.write(run_dir, manifest)
    if with_artifact:
        (run_dir / "artifacts").mkdir()
        (run_dir / "artifacts" / "config.json").write_text("{}")
        _weights(run_dir / "artifacts")
    monkeypatch.setattr(heal, "compose_eval", lambda run_dir, manifest: {})
    monkeypatch.setattr(heal, "trigger", lambda before, **kw: {"candidate": True, "fired": [], "checked": {},
                                                               "thresholds": {}})
    monkeypatch.setattr(heal, "pairs_from_file", lambda path, **kw: [{"prompt": "p"}])
    (run_dir / "eval" / "paired").mkdir(parents=True)
    (run_dir / "eval" / "paired" / "pairs.jsonl").write_text('{"prompt": "p", "base": "a", "edited": "b"}\n',
                                                              encoding="utf-8")
    return run_dir


def test_a_run_with_no_artifact_is_refused_with_a_heal_event(tmp_path, monkeypatch, capsys):
    run_dir = _run(tmp_path, monkeypatch, with_artifact=False)
    monkeypatch.setattr(cli, "load_artifact_model", lambda *a, **k: pytest.fail("a missing artifact was loaded"))
    assert main(["heal", "--model", "test-model", "--run-dir", str(run_dir), "--train"]) == 1
    assert "holds no artifact" in capsys.readouterr().err
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "heal" and event["status"] == "refused" and event["details"]["trained"] is False


def test_the_tokenizer_is_read_on_the_commit_the_artifact_was_made_from(tmp_path, monkeypatch):
    import transformers

    run_dir = _run(tmp_path, monkeypatch, with_artifact=True)
    monkeypatch.setattr(cli, "load_artifact_model", lambda path, **k: (object(), k.get("max_memory")))
    monkeypatch.setattr(cli, "largest_shard_file", lambda *a, **k: None)
    read_at = []

    def tokenizer(name, revision=None, **kwargs):
        read_at.append(revision)
        raise Stop

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    with pytest.raises(Stop):
        main(["heal", "--model", "test-model", "--run-dir", str(run_dir), "--train"])
    assert read_at == ["sha-edit"]


def test_an_artifact_that_holds_a_tokenizer_is_read_as_it_is(tmp_path):
    """PR #782 review round 1."""
    import argparse

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "tokenizer_config.json").write_text("{}")
    args = argparse.Namespace(model="test-model", revision=None)
    # A config without the vocabulary is not a tokenizer the artifact holds (PR #782 review round 4).
    assert cli.heal_tokenizer_source(args, {"events": []}, artifacts)[0][0] == "test-model"
    (artifacts / "tokenizer.json").write_text("{}")
    assert cli.heal_tokenizer_source(args, {"events": []}, artifacts) == ((str(artifacts), None), None)


def test_a_call_on_another_commit_or_model_than_the_producer_is_refused(tmp_path, monkeypatch):
    """PR #782 review round 1. The commit lookup is a stub, so no hub is asked."""
    import argparse

    from ablator import provenance

    monkeypatch.setattr(provenance, "resolved_commit", lambda model, revision: revision)

    manifest = {"events": [{"event": "export", "status": "ok",
                            "details": {"model": "test-model", "resolved_revision": "sha-export"}}],
                "edit": {"model": "test-model", "resolved_revision": "sha-edit"}}
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    source, refusal = cli.heal_tokenizer_source(argparse.Namespace(model="test-model", revision=None), manifest,
                                                artifacts)
    assert source == ("test-model", "sha-export") and refusal is None
    _, refusal = cli.heal_tokenizer_source(argparse.Namespace(model="other-model", revision=None), manifest,
                                           artifacts)
    assert refusal and "other-model" in refusal
    _, refusal = cli.heal_tokenizer_source(argparse.Namespace(model="test-model", revision="sha-other"), manifest,
                                           artifacts)
    assert refusal and "sha-export" in refusal


def test_two_spellings_of_one_local_directory_are_the_same_model(tmp_path, monkeypatch):
    """PR #782 review round 2."""
    import argparse

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    manifest = {"events": [{"event": "save", "status": "ok",
                            "details": {"model": str(model_dir), "resolved_revision": "local"}}]}
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    _, refusal = cli.heal_tokenizer_source(argparse.Namespace(model="./model", revision=None), manifest, artifacts)
    assert refusal is None


def test_a_refused_tokenizer_source_stops_before_the_load(tmp_path, monkeypatch):
    """PR #782 review round 2."""
    run_dir = _run(tmp_path, monkeypatch, with_artifact=True)
    monkeypatch.setattr(cli, "load_artifact_model", lambda *a, **k: pytest.fail("the artifact was loaded"))
    assert main(["heal", "--model", "other-model", "--run-dir", str(run_dir), "--train"]) == 1
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] == "refused" and "other-model" in event["details"]["error"]


def test_an_artifact_with_no_weights_is_refused_before_the_load(tmp_path, monkeypatch, capsys):
    """PR #782 review round 3: a config alone is not an artifact the loader can read."""
    run_dir = _run(tmp_path, monkeypatch, with_artifact=False)
    (run_dir / "artifacts").mkdir()
    (run_dir / "artifacts" / "config.json").write_text("{}")
    monkeypatch.setattr(cli, "load_artifact_model", lambda *a, **k: pytest.fail("the artifact was loaded"))
    assert main(["heal", "--model", "test-model", "--run-dir", str(run_dir), "--train"]) == 1
    assert "artifact incomplete" in capsys.readouterr().err
    assert manifest_mod.load(run_dir)["events"][-1]["status"] == "refused"


def test_a_hub_snapshot_of_the_recorded_commit_is_the_recorded_model(tmp_path):
    """PR #782 review round 3: a streaming export records the repository and commit a snapshot path names."""
    import argparse

    snapshot = tmp_path / "models--org--m" / "snapshots" / "sha-x"
    snapshot.mkdir(parents=True)
    manifest = {"events": [{"event": "export", "status": "ok",
                            "details": {"model": "org/m", "resolved_revision": "sha-x"}}]}
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    args = argparse.Namespace(model=str(snapshot), revision=None)
    assert cli.heal_tokenizer_source(args, manifest, artifacts) == ((str(snapshot), None), None)
    other = tmp_path / "models--org--m" / "snapshots" / "sha-y"
    other.mkdir()
    _, refusal = cli.heal_tokenizer_source(argparse.Namespace(model=str(other), revision=None), manifest, artifacts)
    assert refusal


def _weights(artifacts):
    """A weights file the artifact check reads as complete; the loader itself is a stub (issue #709)."""
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.zeros(1)}, str(artifacts / "model.safetensors"))
