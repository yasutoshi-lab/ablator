"""eval that reads the edited side by reconstruction is refused before any load when the run holds no edit block or
no direction (issue #710). Run on the CPU on a record the test writes; the loader fails the test if reached."""

import pytest
import torch
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.cli import main


@pytest.mark.parametrize("with_direction", [True, False])
def test_a_run_with_no_edit_block_is_refused_before_the_load(tmp_path, monkeypatch, capsys, with_direction):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="test-model", config="test", seed=0)
    manifest["events"] = [{"event": "edit", "status": "refused", "time": "t0", "details": {}}]
    manifest_mod.update(manifest, provenance={"source": "test-model", "revision": "sha"})
    manifest_mod.write(run_dir, manifest)
    if with_direction:
        (run_dir / "direction").mkdir()
        save_file({"direction": torch.ones(8)}, str(run_dir / "direction" / "direction.safetensors"))
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: pytest.fail("a model was loaded"))
    assert main(["eval", "--run-dir", str(run_dir), "--model", "test-model", "--device", "cpu"]) == 2
    assert "issue #710" in capsys.readouterr().err
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "eval" and event["status"] == "refused"
    assert ("direction.safetensors" in event["details"]["reason"]) is (not with_direction)
