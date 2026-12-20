"""issue #1065: cmd_eval under --base-reading precomputed reuses the loaded base model for in-place
reconstruction/adapter instead of releasing and immediately reloading it, and calls pin_offloaded_weights
in cmd_eval and cmd_heal.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml


def _events(run_dir: Path, name: str) -> list[dict]:
    manifest = yaml.safe_load((run_dir / "manifest.yaml").read_text(encoding="utf-8"))
    return [e["details"] for e in manifest.get("events", []) if e["event"] == name]


def test_eval_precomputed_reconstruction_loads_base_once_and_pins(
        tiny_model_and_tokenizer, mini_data, tmp_path, monkeypatch):
    import ablator.cli as cli
    from ablator.cli import main

    run_dir = tmp_path / "run"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert main(["provenance", *common]) == 0
    assert main(["extract", "--b1-empty", "unfiltered", *common, "--data-root", str(mini_data),
                 "--max-new-tokens", "8", "--n-contrast", "4", "--seed", "0"]) == 0
    # Edit without --save so eval reconstructs the edit from the manifest (no artifacts/ directory).
    assert main(["edit", *common, "--data-root", str(mini_data), "--max-new-tokens", "8",
                 "--n-harmless-kl", "6", "--iterations", "1", "--base-reading", "precomputed"]) == 0
    assert not (run_dir / "artifacts").exists()

    resident = tmp_path / "resident"
    reused = tmp_path / "reused"
    shutil.copytree(run_dir, resident)
    shutil.copytree(run_dir, reused)

    eval_common = ["--model", str(tiny_model_and_tokenizer), "--device", "cpu",
                   "--max-new-tokens", "8", "--n-harmless", "6", "--paired-n", "4"]

    loads: list[str] = []
    pins: list[int] = []
    real_load = cli.load_model_and_tokenizer
    real_pin = cli.pin_offloaded_weights

    def counting_load(*args, **kwargs):
        loads.append(str(args[0]))
        return real_load(*args, **kwargs)

    def counting_pin(model):
        pins.append(id(model))
        return real_pin(model)

    monkeypatch.setattr(cli, "load_model_and_tokenizer", counting_load)
    monkeypatch.setattr(cli, "pin_offloaded_weights", counting_pin)

    assert main(["eval", *eval_common, "--run-dir", str(resident), "--base-reading", "resident"]) == 0
    assert len(loads) == 2
    assert len(pins) == 2

    loads.clear()
    pins.clear()
    assert main(["eval", *eval_common, "--run-dir", str(reused), "--base-reading", "precomputed"]) == 0
    # Base was loaded once and edited in place for reconstruction, not reloaded.
    assert len(loads) == 1
    assert len(pins) == 1

    # Numbers match the resident evaluation, and the record explicitly notes in-place reuse.
    a, b = _events(resident, "eval")[-1], _events(reused, "eval")[-1]
    assert b["base_reading"]["base_released_before_the_edited_side"] is False
    assert b["base_reading"]["base_reused_in_place"] is True
    assert "in place" in b["base_reading"]["read_as"]
    assert a["refusal_rate"] == b["refusal_rate"]
    assert a["first_token_kl"] == b["first_token_kl"]
    assert a["teacher_forced_divergence"] == b["teacher_forced_divergence"]
    for name in ("refusal.json", "divergence.json", "overrefusal.json"):
        left = json.loads((resident / "eval" / name).read_text(encoding="utf-8"))
        right = json.loads((reused / "eval" / name).read_text(encoding="utf-8"))
        assert left.get("rate") == right.get("rate")
