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


def test_the_tokenizer_is_read_on_the_commit_the_edit_was_made_from(tmp_path, monkeypatch):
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
