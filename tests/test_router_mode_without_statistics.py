"""The router arm picks its experts from the routing statistics, so a layer it picked none on is not recorded as
written, and an edit that names a mode without the statistics is refused before any load (issue #715). CPU only."""

import pytest
import torch
import yaml
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.edit.router import edit_router


@pytest.mark.parametrize("mode", ["suppress", "reflect"])
def test_a_layer_with_no_expert_picked_is_not_recorded_as_written(mode):
    rows, bias = torch.randn(4, 8), torch.randn(4)
    arm = edit_router(rows, bias, mode, 2, 1.0, direction=torch.ones(8), layer=0, scale_record={})
    assert arm["applied"] is False and arm["targets"] == []
    assert "statistics read no layer 0" in arm["read_as"] and "issue #715" in arm["read_as"]
    assert torch.equal(arm["hook_rows"], rows) and torch.equal(arm["hook_bias"], bias)


def test_an_edit_naming_a_mode_without_statistics_is_refused_before_the_load(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="org/A", config="edit", seed=0)
    manifest_mod.update(manifest, provenance={"source": "org/A", "revision": "sha-a"})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.ones(8)}, str(run_dir / "direction" / "direction.safetensors"))
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    assert cli.main(["edit", "--model", "org/A", "--run-dir", str(run_dir), "--device", "cpu",
                     "--router-mode", "suppress"]) == 2
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["event"] == "edit" and event["status"] == "refused"
    assert "--router-scale-record" in event["details"]["reason"]
