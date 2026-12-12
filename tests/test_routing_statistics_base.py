"""An edit compares the routing statistics it reads with the base it writes (issue #680).

The statistics pick rows and tensors by layer and expert number alone, so counts taken on another model, another
commit, or another expert count are refused before they are applied. Run on the CPU; the refusals on the model and
the commit come before any model is loaded.
"""

import json

import pytest
import torch
import yaml
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod


class Loaded(Exception):
    """Raised by the stub load, so a test can tell the check let the call through."""


def _run(tmp_path, model, revision):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=model, config="edit", seed=0)
    manifest_mod.update(manifest, provenance={"source": model, "revision": revision})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.ones(8)}, str(run_dir / "direction" / "direction.safetensors"))
    return run_dir


def _stats(tmp_path, **named):
    out = tmp_path / "stats"
    out.mkdir(parents=True)
    (out / "routing.json").write_text(json.dumps({"named_by_the_run": named, "table": {}, "scale": {}}))
    return out


def _edit(run_dir, model, stats, flag="--router-scale-record"):
    return cli.main(["edit", "--model", model, "--run-dir", str(run_dir), "--device", "cpu",
                     "--router-mode", "suppress", flag, str(stats)])


def _no_load(*a, **k):
    raise Loaded


@pytest.mark.parametrize("flag", ["--router-scale-record", "--transplant-scale-record"])
def test_statistics_counted_on_another_model_are_refused_before_the_load(tmp_path, monkeypatch, flag):
    run_dir = _run(tmp_path, "org/B", "sha-b")
    stats = _stats(tmp_path, model="org/A", resolved_revision="sha-a", expert_count=4)
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    assert _edit(run_dir, "org/B", stats, flag) == 2
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["event"] == "edit" and event["status"] == "refused"
    assert "org/A" in event["details"]["reason"] and "issue #680" in event["details"]["reason"]


def test_statistics_counted_on_another_commit_of_the_same_name_are_refused(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, "org/B", "sha-b")
    stats = _stats(tmp_path, model="org/B", resolved_revision="sha-old", expert_count=4)
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    assert _edit(run_dir, "org/B", stats) == 2


def test_statistics_on_the_same_base_go_through_and_an_old_artifact_is_read_on_its_name(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, "org/B", "sha-b")
    monkeypatch.setattr(cli, "load_model_and_tokenizer", _no_load)
    with pytest.raises(Loaded):
        _edit(run_dir, "org/B", _stats(tmp_path, model="org/B", resolved_revision="sha-b", expert_count=4))

    refusal, record, _ = cli._routing_statistics_base(
        "--router-scale-record", str(_stats(tmp_path / "old", model="org/B")),
        {"model": "org/B", "resolved_revision": "sha-b"})
    assert refusal is None and "not compared" in record["compared"]
    refusal, _, _ = cli._routing_statistics_base(
        "--router-scale-record", str(_stats(tmp_path / "old2", model="org/A")),
        {"model": "org/B", "resolved_revision": "sha-b"})
    assert refusal is not None and "org/A" in refusal
    # A field that is there and empty is a lookup that answered nothing, not an artifact that predates the field.
    refusal, _, _ = cli._routing_statistics_base(
        "--router-scale-record", str(_stats(tmp_path / "unresolved", model="org/B", resolved_revision=None)),
        {"model": "org/B", "resolved_revision": "sha-b"})
    assert refusal is not None and "no lookup resolved" in refusal


def test_statistics_sized_by_another_expert_count_are_refused_after_the_config_is_read(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, "org/B", "sha-b")
    stats = _stats(tmp_path, model="org/B", resolved_revision="sha-b", expert_count=4)

    class Model:
        config = object()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (Model(), object()))
    monkeypatch.setattr(cli, "expert_count_from", lambda config: (8, "the config"))
    # The direction is moved to the model's device right after the check, so reaching it means the check let the
    # call through.
    monkeypatch.setattr(cli, "real_device", lambda model: pytest.fail("the refusal comes before the search"))
    assert _edit(run_dir, "org/B", stats) == 2
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["status"] == "refused" and "4 experts" in event["details"]["reason"]


def test_routing_reads_the_runs_commit_and_writes_it_into_the_artifact(tmp_path, monkeypatch):
    """The counts are read on the commit the run's direction was estimated on, and the artifact names it, so the edit
    has a commit to compare with (issue #680)."""
    from typing import ClassVar

    from tests.test_routing_statistics import FakeModel, FakeTokenizer

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="org/B", config="routing", seed=0)
    manifest_mod.update(manifest, provenance={"source": "org/B", "revision": "sha-b"},
                        extract_base={"model": "org/B", "requested_revision": None, "resolved_revision": "sha-b"})
    manifest_mod.write(run_dir, manifest)
    loaded_at = []

    def load(model, revision, **kwargs):
        loaded_at.append(revision)
        return FakeModel(1), FakeTokenizer()

    monkeypatch.setattr(cli, "load_model_and_tokenizer", load)

    class OneSet:
        name = "pool_en"
        prompts: ClassVar[list[str]] = ["a prompt the router read"]

    monkeypatch.setattr(cli, "load_prompt_set", lambda root, kind, name: OneSet())
    out = tmp_path / "routing"
    assert cli.main(["routing", "--run-dir", str(run_dir), "--model", "org/B", "--out", str(out),
                     "--batch-size", "1", "--top-k", "1"]) == 0
    assert loaded_at == ["sha-b"]
    named = json.loads((out / "routing.json").read_text(encoding="utf-8"))["named_by_the_run"]
    assert named["model"] == "org/B" and named["resolved_revision"] == "sha-b"


def test_the_scale_applied_is_the_one_read_with_the_base_it_was_checked_on(tmp_path):
    """The artifact is read once: the scale the edit applies comes with the base it was checked on, so a file
    replaced during the search is not applied unchecked (PR #746 review round 2)."""
    stats = _stats(tmp_path, model="org/B", resolved_revision="sha-b", expert_count=4)
    content = json.loads((stats / "routing.json").read_text())
    content["scale"] = {"0": {"1": 0.5}}
    (stats / "routing.json").write_text(json.dumps(content))
    refusal, _, scale = cli._routing_statistics_base("--router-scale-record", str(stats),
                                                     {"model": "org/B", "resolved_revision": "sha-b"})
    assert refusal is None and scale == {"0": {"1": 0.5}}
