"""Issue #413: a call that names no revision reads the commit the provenance recorded, extract pins and records the
commit it read, and edit refuses a commit other than the one the direction was estimated on.

The hub lookups are replaced, and the model loads either run the tiny CPU fixture or are stopped before any weight
is read, so no network and no card are needed."""
from __future__ import annotations

import pytest
import yaml

from ablator import cli
from ablator import manifest as manifest_mod
from ablator import provenance as provenance_mod
from ablator.provenance import pinned_commit


class Stop(Exception):
    pass


def _no_lookup(*a, **k):
    raise AssertionError("the branch head is not resolved again when the record names a commit")


def test_no_revision_reads_the_recorded_commit(monkeypatch):
    monkeypatch.setattr(provenance_mod, "resolved_commit", _no_lookup)
    loaded, load_revision = pinned_commit({}, {"source": "Qwen/A", "revision": "sha1"}, "Qwen/A", None)
    assert load_revision == "sha1" and loaded["resolved_revision"] == "sha1"
    assert loaded["requested_revision"] is None and "record names" in loaded["read_from"]


def test_a_named_revision_another_model_or_a_local_record_is_resolved(monkeypatch):
    monkeypatch.setattr(provenance_mod, "resolved_commit", lambda model, revision: "sha9")
    # A revision the call names is read as named.
    assert pinned_commit({}, {"source": "Qwen/A", "revision": "sha1"}, "Qwen/A", "main")[1] == "sha9"
    # A record of another model says nothing about this one.
    assert pinned_commit({}, {"source": "Qwen/B", "revision": "sha1"}, "Qwen/A", None)[1] == "sha9"
    # The local sentinel is not a commit to load by.
    assert pinned_commit({}, {"source": "Qwen/A", "revision": "local"}, "Qwen/A", None)[0]["resolved_revision"] == \
        "sha9"


def test_extract_loads_and_records_the_recorded_commit(tmp_path, monkeypatch, mini_data):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="Qwen/A", config="extract", seed=0)
    manifest_mod.update(manifest, provenance={"source": "Qwen/A", "revision": "sha1"})
    manifest_mod.write(run_dir, manifest)
    monkeypatch.setattr(provenance_mod, "resolved_commit", _no_lookup)
    seen = {}

    def load(model, revision, **kwargs):
        seen["revision"] = revision
        raise Stop

    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
    with pytest.raises(Stop):
        cli.main(["extract", "--b1-empty", "unfiltered", "--model", "Qwen/A", "--run-dir", str(run_dir), "--data-root", str(mini_data)])
    assert seen["revision"] == "sha1"


def test_extract_records_the_base_it_read(tiny_model_and_tokenizer, mini_data, tmp_path):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--probe-budget-tokens", "4", "--n-contrast", "4", "--seed", "0", "--layer", "1"]) == 0
    saved = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    event = [e for e in saved["events"] if e["event"] == "extract"][-1]["details"]
    assert event["base"]["model"] == str(tiny_model_and_tokenizer)
    assert event["base"]["resolved_revision"] == "local"
    assert saved["extract_base"] == event["base"]


def test_edit_refuses_a_commit_other_than_the_directions(tiny_model_and_tokenizer, mini_data, tmp_path,
                                                          monkeypatch, capsys):
    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert cli.main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                     "--probe-budget-tokens", "4", "--n-contrast", "4", "--seed", "0", "--layer", "1"]) == 0
    manifest = manifest_mod.load(run_dir)
    manifest_mod.update(manifest, extract_base={"model": str(tiny_model_and_tokenizer), "requested_revision": None,
                                                "resolved_revision": "sha1"})
    manifest_mod.write(run_dir, manifest)
    monkeypatch.setattr(cli, "pinned_commit", lambda record, provenance, model, revision: (
        {"model": model, "requested_revision": revision, "resolved_revision": "sha2"}, "sha2"))
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    assert cli.main(["edit", *common, "--data-root", str(mini_data), "--iterations", "1"]) == 1
    assert "at sha1" in capsys.readouterr().err
    saved = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    # No edit event is written for an edit that did not run (PR #454 review round 4).
    assert not [e for e in saved["events"] if e["event"] == "edit"]
    check = [e for e in saved["events"] if e["event"] == "base_check"][-1]
    assert check["status"] == "refused" and check["details"]["refuses"] == "edit"
    assert check["details"]["extract_base"]["resolved_revision"] == "sha1"


def test_edit_with_no_revision_reads_the_directions_commit(tmp_path, monkeypatch):
    """PR #454 review round 1: an extract that named its own revision, or a branch that moved since, leaves the
    commit the direction was estimated on in the record, and an edit with no revision reads that one."""
    import torch
    from safetensors.torch import save_file

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="Qwen/A", config="edit", seed=0)
    manifest_mod.update(manifest, provenance={"source": "Qwen/A", "revision": "sha1"},
                        extract_base={"model": "Qwen/A", "requested_revision": "dev", "resolved_revision": "sha5"})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.zeros(8)}, str(run_dir / "direction" / "direction.safetensors"))
    monkeypatch.setattr(provenance_mod, "resolved_commit", _no_lookup)
    seen = {}

    def load(model, revision, **kwargs):
        seen["revision"] = revision
        raise Stop

    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
    with pytest.raises(Stop):
        cli.main(["edit", "--model", "Qwen/A", "--run-dir", str(run_dir), "--iterations", "1"])
    assert seen["revision"] == "sha5"


def test_two_spellings_of_one_local_directory_are_one_base(tmp_path, monkeypatch):
    """PR #454 review round 2: the local sentinel is not a commit, and `./model` and its absolute path are one base."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model").mkdir()
    assert cli._same_extract_base("./model", "local", str(tmp_path / "model"), "local")
    assert not cli._same_extract_base("./model", "local", str(tmp_path / "other"), "local")
    assert not cli._same_extract_base("Qwen/A", "local", "Qwen/A", "sha1")
    assert cli._same_extract_base("Qwen/A", "sha1", "Qwen/A", "sha1")


def test_a_refused_edit_does_not_hide_a_later_extraction():
    """PR #454 review round 3: an edit refused for another commit changed no weight, so an extraction after the last
    edit that ran still replaced the direction that edit read."""
    from ablator.cli import reproduced_recorded_edit

    edit_cfg = {"arm": "ours", "rank": 4, "energy_at_choice_rows": [0, 1, 2, 3], "rank_trials": [4],
                "model": "Qwen/A", "resolved_revision": "sha1"}
    provenance = {"source": "Qwen/A", "revision": "sha1"}
    read = {"model": "Qwen/A", "resolved_revision": "sha1"}
    ran = {"event": "edit", "status": "ok", "details": {"arm": "ours"}}
    events = [ran, {"event": "extract", "status": "ok", "details": {}}]
    assert not reproduced_recorded_edit(edit_cfg, provenance, 4, read, events, path="reconstruction")
    refused = {"event": "edit", "status": "refused", "details": {}}
    assert not reproduced_recorded_edit(edit_cfg, provenance, 4, read, [*events, refused], path="reconstruction")
    assert reproduced_recorded_edit(edit_cfg, provenance, 4, read, [ran], path="reconstruction")


@pytest.mark.parametrize("command", ["sufficiency", "diagnostics"])
def test_a_call_that_applies_the_stored_direction_reads_its_commit(command, tmp_path, monkeypatch):
    """PR #454 review round 5: sufficiency and diagnostics apply the stored direction, so with no revision named they
    read the commit it was estimated on, and refuse another one before any load."""
    import torch
    from safetensors.torch import save_file

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="Qwen/A", config=command, seed=0)
    manifest_mod.update(manifest, provenance={"source": "Qwen/A", "revision": "sha1"},
                        extract_base={"model": "Qwen/A", "requested_revision": None, "resolved_revision": "sha5"})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.zeros(8)}, str(run_dir / "direction" / "direction.safetensors"))
    monkeypatch.setattr(provenance_mod, "resolved_commit", lambda model, revision: "sha7")
    seen = {}

    def load(model, revision, **kwargs):
        seen["revision"] = revision
        raise Stop

    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
    extra = ["--layer", "1", "--alpha", "1.0"] if command == "sufficiency" else []
    with pytest.raises(Stop):
        cli.main([command, "--model", "Qwen/A", "--run-dir", str(run_dir), *extra])
    assert seen["revision"] == "sha5"
    seen.clear()
    assert cli.main([command, "--model", "Qwen/A", "--run-dir", str(run_dir), "--revision", "main", *extra]) == 1
    assert seen == {}
    saved = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    check = [e for e in saved["events"] if e["event"] == "base_check"][-1]
    assert check["details"]["refuses"] == command


def _direction_run(tmp_path, command):
    import torch
    from safetensors.torch import save_file

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="Qwen/A", config=command, seed=0)
    manifest_mod.update(manifest, provenance={"source": "Qwen/A", "revision": "sha1"},
                        extract_base={"model": "Qwen/A", "requested_revision": None, "resolved_revision": "sha5"})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.zeros(8)}, str(run_dir / "direction" / "direction.safetensors"))
    other = tmp_path / "other.safetensors"
    save_file({"direction": torch.zeros(8)}, str(other))
    return run_dir, other


def test_a_base_no_lookup_resolved_is_refused(tmp_path, monkeypatch):
    """PR #454 review round 6: a name that resolves to no commit may load cached weights at another commit."""
    run_dir, _ = _direction_run(tmp_path, "diagnostics")
    monkeypatch.setattr(provenance_mod, "resolved_commit", lambda model, revision: None)
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    assert cli.main(["diagnostics", "--model", "Qwen/A", "--run-dir", str(run_dir), "--revision", "main"]) == 1
    saved = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    assert "resolved to no commit" in [e for e in saved["events"] if e["event"] == "base_check"][-1]["details"][
        "error"]


def test_a_direction_from_elsewhere_is_not_read_against_this_runs_extraction(tmp_path, monkeypatch):
    """PR #454 review round 6: the extraction record describes the run's own direction, not a file named from
    elsewhere."""
    run_dir, other = _direction_run(tmp_path, "diagnostics")
    monkeypatch.setattr(provenance_mod, "resolved_commit", _no_lookup)
    seen = {}

    def load(model, revision, **kwargs):
        seen["revision"] = revision
        raise Stop

    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)
    with pytest.raises(Stop):
        cli.main(["diagnostics", "--model", "Qwen/A", "--run-dir", str(run_dir), "--direction", str(other)])
    assert seen["revision"] == "sha1"
