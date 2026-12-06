"""Issue #411: the adapter a heal trains is not rebuilt from the manifest and the direction, so a cited adapter
that is gone is named by the read-back check. No model is loaded: the files are written here."""

from __future__ import annotations

from ablator.retention import check_readback, reconstructible_inputs, record_part

ADAPTER = "runs/m/heal-seed0/heal/adapter/adapter_model.safetensors"


def _run(tmp_path):
    repo = tmp_path / "repo"
    run = repo / "runs" / "m" / "heal-seed0"
    (run / "direction").mkdir(parents=True)
    (repo / "reports").mkdir()
    (run / "manifest.yaml").write_text("events: []\n", encoding="utf-8")
    (run / "direction" / "direction.safetensors").touch()
    return repo, run


def test_the_heal_adapter_is_its_own_record_part():
    assert record_part("heal/adapter/adapter_model.safetensors") == "heal_adapter"
    # The edited weights stay the part the manifest and the direction rebuild.
    assert record_part("artifacts/model.safetensors") == "weight_artifact"
    assert record_part("direction/direction.safetensors") == "direction_record"
    # A run named `heal` still holds edited weights the direction rebuilds (PR #451 review round 1).
    assert record_part("runs/m/heal/artifacts/model.safetensors") == "weight_artifact"
    assert record_part("runs/heal/heal/adapter/adapter_model.safetensors") == "heal_adapter"
    # A runs root or a model id holding `heal/adapter` does not make the run's edited weights an adapter (round 2).
    assert record_part("runs/heal/adapter/seed0/artifacts/model.safetensors") == "weight_artifact"


def test_a_cited_adapter_that_is_gone_is_named(tmp_path):
    repo, run = _run(tmp_path)
    (repo / "reports" / "r.md").write_text(f"adapter: `{ADAPTER}`\n", encoding="utf-8")
    assert not reconstructible_inputs(ADAPTER, repo, run)
    message = check_readback(run, repo / "reports")
    assert message is not None and ADAPTER in message


def test_a_cited_adapter_that_is_there_passes(tmp_path):
    repo, run = _run(tmp_path)
    adapter = run / "heal" / "adapter" / "adapter_model.safetensors"
    adapter.parent.mkdir(parents=True)
    adapter.write_bytes(b"\0")
    (repo / "reports" / "r.md").write_text(f"adapter: `{ADAPTER}`\n", encoding="utf-8")
    assert check_readback(run, repo / "reports") is None
