"""Issue #405: a router the hook cannot attach to reads no shift, because the after side there is the unedited model.

Qwen3-MoE's router is an `nn.Module` that applies softmax and top-k after the logit, so the hook path attaches
nowhere on it. The model is a tiny random one on the CPU; the loader and the inputs are stand-ins."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from ablator import batch, cli
from ablator import manifest as manifest_mod
from ablator.edit import router as R

DATA = Path(__file__).resolve().parents[1] / "data"


def _tiny_qwen3_moe():
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                         num_experts=4, num_experts_per_tok=2)
    return Qwen3MoeForCausalLM(cfg).eval()


def test_a_layer_the_edit_did_not_reach_reads_no_shift():
    before = {"per_layer": {0: {"rows_read": 2, "selected": [[0, 1], [0, 1]], "share": [0.5, 0.5]}}}
    shift = R.selection_shift(before, before, {0: [1]}, not_applied={0: "the hook could not attach"})
    layer = shift["per_layer"][0]
    assert layer["edit_not_applied"] is True and "top_k_agreement" not in layer
    assert "unedited model" in layer["named_as"]
    assert shift["layers_read"] == [] and shift["layers_edit_not_applied"] == [0]


def test_a_hook_that_attached_nowhere_reads_no_after_side(tmp_path, monkeypatch):
    model = _tiny_qwen3_moe()
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (model, object()))
    monkeypatch.setattr(batch, "resolve", lambda *a, **k: {"used": 2, "adopted": 2})
    monkeypatch.setattr(cli, "real_device", lambda m: "cpu")
    monkeypatch.setattr(cli, "_build_inputs",
                        lambda tokenizer, texts, device: {"input_ids": torch.ones(len(texts), 3, dtype=torch.long),
                                                          "attention_mask": torch.ones(len(texts), 3,
                                                                                       dtype=torch.long)})
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    out = tmp_path / "out"
    argv = ["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--out", str(out),
            "--data-root", str(DATA), "--batch-size", "64", "--router-mode", "suppress", "--router-n", "1",
            "--router-strength", "-10", "--router-path", "hook"]
    assert cli.main(argv) == 0
    record = json.loads((out / "routing.json").read_text(encoding="utf-8"))
    side = record["named_by_the_run"]["side_effect"] if "named_by_the_run" in record else record["side_effect"]
    assert side["shift"] is None and "attached on no router" in side["read_as"]
    assert len(side["hook_not_read"]) == 2
    # No after reading of the unedited model was taken.
    assert "after" not in side
