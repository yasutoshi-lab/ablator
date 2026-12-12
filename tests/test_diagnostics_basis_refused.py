"""`ablator diagnostics` on a direction stored as a basis of several rows (issue #678).

run.sh stores rank 4, and ω, η and β are defined on one direction, so the call is refused with the reason before
any model is loaded. A single row stored as (1, hidden) is read as that direction. Run on the CPU, no model.
"""

import pytest
import torch
import yaml
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod


def _run(tmp_path, direction):
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="Qwen/A", config="diagnostics", seed=0)
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": direction}, str(run_dir / "direction" / "direction.safetensors"))
    return run_dir


def test_a_basis_of_several_rows_is_refused_before_the_model_is_loaded(tmp_path, monkeypatch, capsys):
    run_dir = _run(tmp_path, torch.randn(4, 8))
    monkeypatch.setattr(cli, "load_model_and_tokenizer",
                        lambda *a, **k: pytest.fail("the refusal comes before any model is loaded"))
    monkeypatch.setattr(cli, "_pin_to_extract_base",
                        lambda *a, **k: pytest.fail("the refusal comes before the base is read"))
    assert cli.main(["diagnostics", "--model", "Qwen/A", "--run-dir", str(run_dir)]) == 1
    event = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))["events"][-1]
    assert event["event"] == "diagnostics" and event["status"] == "error"
    assert "[4, 8]" in event["details"]["reason"] and "issue #678" in event["details"]["reason"]
    assert "NOT READ" in capsys.readouterr().out


def test_a_single_row_basis_is_read_as_the_direction(tmp_path, monkeypatch):
    run_dir = _run(tmp_path, torch.randn(1, 8))
    seen = []

    def stop_at_the_base(args, manifest, run_dir, event, direction_path):
        seen.append(event)
        return None

    monkeypatch.setattr(cli, "_pin_to_extract_base", stop_at_the_base)
    assert cli.main(["diagnostics", "--model", "Qwen/A", "--run-dir", str(run_dir)]) == 1
    # The call went past the shape check to the base check, so a (1, hidden) row is not refused.
    assert seen == ["diagnostics"]
