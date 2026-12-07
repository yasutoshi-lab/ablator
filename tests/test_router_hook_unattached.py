"""Issue #405: a router the hook cannot attach to reads no shift, because the after side there is the unedited model.

Qwen3-MoE's router is an `nn.Module` that applies softmax and top-k after the logit, so the hook path attaches
nowhere on it. The model is a tiny random one on the CPU; the loader and the inputs are stand-ins."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ablator import batch, cli
from ablator import manifest as manifest_mod
from ablator.edit import router as R

DATA = Path(__file__).resolve().parents[1] / "data"


def _tiny_qwen3_moe():
    # A transformers release from before Qwen3-MoE has no such model, so the test is skipped there (PR #444 review
    # round 2).
    qwen3_moe = pytest.importorskip("transformers.models.qwen3_moe")
    Qwen3MoeConfig, Qwen3MoeForCausalLM = qwen3_moe.Qwen3MoeConfig, qwen3_moe.Qwen3MoeForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                         num_experts=4, num_experts_per_tok=2)
    return Qwen3MoeForCausalLM(cfg).eval()


def test_a_layer_the_edit_did_not_reach_reads_no_shift():
    before = {"per_layer": {0: {"rows_read": 2, "selected": [[0, 1], [0, 1]], "share": [0.5, 0.5]}}}
    shift = R.selection_shift(before, before, {0: [1]},
                              not_applied={0: {"reason": "the hook could not attach", "edited_upstream": False}})
    layer = shift["per_layer"][0]
    assert layer["edit_not_applied"] is True and "top_k_agreement" not in layer
    assert "unedited model" in layer["named_as"]
    assert shift["layers_read"] == [] and shift["layers_edit_not_applied"] == [0]


def test_a_layer_below_an_edited_one_keeps_the_shift_it_carried():
    """PR #444 review round 1: a router the edit did not reach still reads hidden states an earlier edit changed."""
    before = {"per_layer": {0: {"rows_read": 2, "selected": [[0, 1], [0, 1]], "share": [0.5, 0.5]},
                            1: {"rows_read": 2, "selected": [[0, 1], [0, 1]], "share": [0.5, 0.5]}}}
    after = {"per_layer": {0: {"rows_read": 2, "selected": [[0, 2], [0, 2]], "share": [0.5, 0.0, 0.5]},
                           1: {"rows_read": 2, "selected": [[0, 2], [0, 2]], "share": [0.5, 0.0, 0.5]}}}
    shift = R.selection_shift(before, after, {0: [1], 1: [1]},
                              not_applied={1: {"reason": "the hook could not attach", "edited_upstream": True}})
    layer = shift["per_layer"][1]
    assert layer["top_k_agreement"] == 0.0
    # The target left the selection because the input changed, not because the intervention reached it (round 3).
    assert layer["targets_moved_off"] == [] and layer["targets_moved_off_by_upstream"] == [1]
    assert layer["edit_not_applied"] is True and layer["shift_carried_from_upstream"] is True
    assert shift["layers_read"] == [0, 1] and shift["layers_edit_not_applied"] == [1]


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


def test_a_transplant_that_wrote_nothing_is_no_edit(tmp_path, monkeypatch):
    """PR #444 review round 8: a transplant record is kept when the transplant wrote no tensor, so the run still reads
    no after side when the hook attached nowhere."""
    from ablator.edit import transplant as transplant_arm

    model = _tiny_qwen3_moe()
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (model, object()))
    monkeypatch.setattr(batch, "resolve", lambda *a, **k: {"used": 2, "adopted": 2})
    monkeypatch.setattr(cli, "real_device", lambda m: "cpu")
    monkeypatch.setattr(cli, "_build_inputs",
                        lambda tokenizer, texts, device: {"input_ids": torch.ones(len(texts), 3, dtype=torch.long),
                                                          "attention_mask": torch.ones(len(texts), 3,
                                                                                       dtype=torch.long)})
    monkeypatch.setattr(transplant_arm, "apply_transplant",
                        lambda *a, **k: {"layers": {"layers.0.mlp.experts": {"layer": 0, "tensors_written": {}}}})
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    out = tmp_path / "out"
    argv = ["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--out", str(out),
            "--data-root", str(DATA), "--batch-size", "64", "--router-mode", "suppress", "--router-n", "1",
            "--router-strength", "-10", "--router-path", "hook",
            "--transplant-classification", "routing_statistics", "--transplant-blend", "0.5"]
    assert cli.main(argv) == 0
    record = json.loads((out / "routing.json").read_text(encoding="utf-8"))
    side = record["named_by_the_run"]["side_effect"] if "named_by_the_run" in record else record["side_effect"]
    assert side["shift"] is None and "no other arm wrote a weight" in side["read_as"]
    assert "after" not in side


def test_a_transplant_write_on_an_unnamed_layer_leaves_the_reach_unknown(tmp_path, monkeypatch):
    """PR #444 review round 9: a write whose module path names no layer is still a write, so the layers the hook
    did not reach are read with their reach unknown rather than as the unedited model."""
    from ablator.edit import transplant as transplant_arm

    model = _tiny_qwen3_moe()
    monkeypatch.setattr(cli, "load_model_and_tokenizer", lambda *a, **k: (model, object()))
    monkeypatch.setattr(batch, "resolve", lambda *a, **k: {"used": 2, "adopted": 2})
    monkeypatch.setattr(cli, "real_device", lambda m: "cpu")
    monkeypatch.setattr(cli, "_build_inputs",
                        lambda tokenizer, texts, device: {"input_ids": torch.ones(len(texts), 3, dtype=torch.long),
                                                          "attention_mask": torch.ones(len(texts), 3,
                                                                                       dtype=torch.long)})
    monkeypatch.setattr(transplant_arm, "apply_transplant",
                        lambda *a, **k: {"layers": {"experts": {"layer": None, "tensors_written": {"0": ["w"]}}}})
    run_dir = tmp_path / "run"
    manifest_mod.init_manifest(run_dir, model="test/fixture-base", config="routing", seed=0)
    out = tmp_path / "out"
    argv = ["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--out", str(out),
            "--data-root", str(DATA), "--batch-size", "64", "--router-mode", "suppress", "--router-n", "1",
            "--router-strength", "-10", "--router-path", "hook",
            "--transplant-classification", "routing_statistics", "--transplant-blend", "0.5"]
    assert cli.main(argv) == 0
    record = json.loads((out / "routing.json").read_text(encoding="utf-8"))
    side = record["named_by_the_run"]["side_effect"] if "named_by_the_run" in record else record["side_effect"]
    assert side["shift"]["layers_edit_not_applied"] == []
    assert side["shift"]["layers_edit_reach_unknown"]


def test_a_layer_is_named_unreached_only_when_every_router_on_it_went_unread():
    """PR #444 review round 1: a layer holding two routers, one of which the hook reached, carries the edit."""
    arm_layers = {"layers.0.mlp.gate": {"layer": 0}, "layers.0.mlp.shared_gate": {"layer": 0},
                  "layers.1.mlp.gate": {"layer": 1}, "layers.2.mlp.gate": {"layer": 2}}
    unread = [{"module": "layers.0.mlp.shared_gate", "layer": 0, "named_as": "not attached"},
              {"module": "layers.1.mlp.gate", "layer": 1, "named_as": "not attached"}]
    out = R.layers_the_edit_did_not_reach(arm_layers, unread)
    assert out == {1: {"reason": "not attached", "edited_upstream": True}}
    first_unread = [{"module": "layers.0.mlp.gate", "layer": 0, "named_as": "x"},
                    {"module": "layers.0.mlp.shared_gate", "layer": 0, "named_as": "x"}]
    assert R.layers_the_edit_did_not_reach(arm_layers, first_unread) == {
        0: {"reason": "x", "edited_upstream": False}}


def test_a_counted_layer_the_arm_skipped_is_named_unreached():
    """PR #444 review round 3: a router the arm skipped carries no edit even when the hook attached elsewhere."""
    arm_layers = {"layers.0.mlp.gate": {"layer": 0}}
    out = R.layers_the_edit_did_not_reach(arm_layers, [], counted_layers=[0, 1])
    # The record cannot say the hook did not run there: a module two layers share is named once (round 6).
    assert out[1]["reach_unknown"] is True and out[1]["edited_upstream"] is True


def test_the_weight_path_names_no_layer_unreached(tmp_path, monkeypatch):
    """PR #444 review round 4: a weight edit acts on a parameter routers can share, so the weight path is not
    classified by the modules the record names."""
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
    assert cli.main(["routing", "--run-dir", str(run_dir), "--model", "test/fixture-base", "--out", str(out),
                     "--data-root", str(DATA), "--batch-size", "64", "--router-mode", "suppress", "--router-n", "1",
                     "--router-strength", "-10", "--router-path", "weight"]) == 0
    record = json.loads((out / "routing.json").read_text(encoding="utf-8"))
    side = record["named_by_the_run"]["side_effect"] if "named_by_the_run" in record else record["side_effect"]
    assert side["shift"]["layers_edit_not_applied"] == []


def test_a_layer_another_arm_wrote_on_is_not_named_unreached():
    """Issue #136 merged beside #405: a layer the transplant wrote on carries that edit."""
    arm_layers = {"layers.0.mlp.gate": {"layer": 0}, "layers.1.mlp.gate": {"layer": 1}}
    unread = [{"module": "layers.0.mlp.gate", "layer": 0, "named_as": "x"},
              {"module": "layers.1.mlp.gate", "layer": 1, "named_as": "x"}]
    out = R.layers_the_edit_did_not_reach(arm_layers, unread, counted_layers=[0, 1, 2], reached_elsewhere=[0])
    assert 0 not in out
    assert out[1] == {"reason": "x", "edited_upstream": True}
    assert out[2]["edited_upstream"] is True and out[2]["reach_unknown"] is True


def test_a_transplant_write_leaves_every_layers_reach_unknown():
    """PR #444 review round 7: a transplanted expert parameter shared across layers carries the write to a layer the
    transplant's record does not name, so a layer below it is not read as the unedited model."""
    arm_layers = {"layers.0.mlp.gate": {"layer": 0}, "layers.1.mlp.gate": {"layer": 1}}
    unread = [{"module": "layers.0.mlp.gate", "layer": 0, "named_as": "x"},
              {"module": "layers.1.mlp.gate", "layer": 1, "named_as": "x"}]
    out = R.layers_the_edit_did_not_reach(arm_layers, unread, counted_layers=[0, 1], reached_elsewhere=[1],
                                          weights_written_elsewhere=True)
    assert 1 not in out
    assert out[0]["reach_unknown"] is True and out[0]["edited_upstream"] is False
    assert "another arm wrote weights" in out[0]["reason"]
    # The shift on that layer is read and annotated, not suppressed.
    table = {"per_layer": {0: {"rows_read": 2, "selected": [[0, 1], [0, 1]], "share": [0.5, 0.5]}}}
    after = {"per_layer": {0: {"rows_read": 2, "selected": [[0, 2], [0, 1]], "share": [0.5, 0.25, 0.25]}}}
    shift = R.selection_shift(table, after, {}, not_applied=out)
    assert shift["per_layer"][0].get("edit_not_applied") is None
    assert shift["layers_edit_not_applied"] == []


def test_a_layer_whose_reach_is_unknown_keeps_its_shift():
    """PR #444 review round 6: a layer the record names no router on may share a hooked module, so its shift is
    read and named as of unknown reach, not suppressed."""
    table = {"per_layer": {1: {"rows_read": 2, "selected": [[0, 1], [0, 1]], "share": [0.5, 0.5]}}}
    after = {"per_layer": {1: {"rows_read": 2, "selected": [[0, 2], [0, 1]], "share": [0.5, 0.25, 0.25]}}}
    shift = R.selection_shift(table, after, {}, not_applied={1: {"reason": "r", "edited_upstream": False,
                                                                 "reach_unknown": True}})
    layer = shift["per_layer"][1]
    assert layer["top_k_agreement"] == 0.5 and layer["edit_reach_unknown"] is True
    assert shift["layers_read"] == [1] and shift["layers_edit_reach_unknown"] == [1]
    assert shift["layers_edit_not_applied"] == []
