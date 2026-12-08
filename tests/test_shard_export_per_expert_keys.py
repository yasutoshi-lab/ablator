"""issue #515: the shard export puts a fused parameter's transplant slices on the checkpoint's per-expert keys.

transformers 5.x holds a Qwen2-MoE's routed experts as one fused parameter in memory and writes one key per expert
with `save_pretrained`. A two-layer Qwen2-MoE with four experts (hidden 16, expert width 8), saved in BF16 on the
CPU.
"""
from __future__ import annotations

import torch
from safetensors.torch import load_file, save_file

from ablator import manifest as manifest_mod
from ablator.shard_export import per_expert_transplant


def _run_with_transplant(tmp_path):
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    from ablator.edit import transplant as transplant_arm

    torch.manual_seed(0)
    cfg = Qwen2MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=16, moe_intermediate_size=8,
                         shared_expert_intermediate_size=8, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=2, num_experts=4, num_experts_per_tok=2)
    base = tmp_path / "base"
    model = Qwen2MoeForCausalLM(cfg).to(torch.bfloat16).eval()
    model.save_pretrained(base)
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base), config="export", seed=0)
    scale = {"mapping": "difference", "per_layer": {i: {"scale": [0.4, -0.3, 0.2, -0.1], "excluded": []}
                                                    for i in range(2)}}
    record = transplant_arm.keep_tensors(transplant_arm.apply_transplant(model, 0.5, "routing_statistics",
                                                                         scale_record=scale), run_dir)
    assert record["blended"]
    manifest_mod.update(manifest, provenance={"source": str(base), "revision": "local"},
                        edit={"arm": "test-arm", "alpha_attn": 0.0, "alpha_mlp": 0.0, "kernel": {},
                              "norm_mode": "none", "rank": 1, "transplant_arm": record})
    manifest_mod.write(run_dir, manifest)
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.ones(16)}, run_dir / "direction" / "direction.safetensors")
    return base, run_dir, model


def test_the_fused_slices_go_to_the_per_expert_keys(tmp_path):
    from ablator.cli import main

    base, run_dir, model = _run_with_transplant(tmp_path)
    stored = load_file(base / "model.safetensors")
    assert "model.layers.0.mlp.experts.0.down_proj.weight" in stored
    assert "model.layers.0.mlp.experts.down_proj" not in stored

    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    after = load_file(run_dir / "artifacts" / "model.safetensors")
    for layer in range(2):
        fused = model.get_parameter(f"model.layers.{layer}.mlp.experts.down_proj").detach()
        for expert in range(4):
            key = f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"
            assert torch.equal(after[key], fused[expert]), key
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["status"] != "refused"


def test_a_fused_name_is_kept_when_the_keys_or_the_shape_are_missing():
    block = {"axis": 0, "axis_named_by": "the shape", "experts": {0: torch.zeros(6), 1: torch.zeros(6)},
             "slice_shapes": {0: [2, 3], 1: [2, 3]}}
    name = "model.layers.0.mlp.experts.down_proj"
    keys = {f"model.layers.0.mlp.experts.{e}.down_proj.weight": "model.safetensors" for e in range(2)}
    read = per_expert_transplant({name: block}, keys)
    assert set(read) == set(keys) and read[next(iter(keys))]["fused_parameter"] == name
    # One expert's key missing: the fused name stays, so the export names it as not put back.
    assert set(per_expert_transplant({name: block}, dict(list(keys.items())[:1]))) == {name}
    # A record that puts no slice shape cannot say which orientation the key holds.
    assert set(per_expert_transplant({name: {**block, "slice_shapes": {}}}, keys)) == {name}
    # A checkpoint that carries the fused name is read on it.
    assert set(per_expert_transplant({name: block}, {name: "model.safetensors"})) == {name}


def test_a_key_that_holds_the_slice_transposed_takes_it_transposed(tmp_path):
    from ablator.cli import main

    base, run_dir, model = _run_with_transplant(tmp_path)
    stored = load_file(base / "model.safetensors")
    for key in [k for k in stored if ".mlp.experts." in k and k.endswith("down_proj.weight")]:
        stored[key] = stored[key].T.contiguous()
    save_file(stored, base / "model.safetensors", metadata={"format": "pt"})

    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    after = load_file(run_dir / "artifacts" / "model.safetensors")
    fused = model.get_parameter("model.layers.1.mlp.experts.down_proj").detach()
    assert torch.equal(after["model.layers.1.mlp.experts.2.down_proj.weight"], fused[2].T)
    written = manifest_mod.load(run_dir)["events"][-1]["details"]["transplant_written"]
    assert written["model.layers.1.mlp.experts.2.down_proj.weight"]["orientation"].startswith("the slice transposed")


def test_a_square_slice_is_not_put_back(tmp_path):
    """review round 1: a square slice fits the per-expert key both ways, so the export names it as skipped."""
    from ablator.shard_export import export_by_shard

    name = "model.layers.0.mlp.experts.down_proj"
    base = tmp_path / "base"
    base.mkdir()
    save_file({f"model.layers.0.mlp.experts.{e}.down_proj.weight": torch.zeros(2, 2, dtype=torch.bfloat16)
               for e in range(2)}, base / "model.safetensors", metadata={"format": "pt"})
    block = {"axis": 0, "axis_named_by": "the shape",
             "experts": {e: torch.ones(4, dtype=torch.bfloat16) for e in range(2)},
             "slice_shapes": {e: [2, 2] for e in range(2)}}
    info = export_by_shard(base, tmp_path / "out", torch.ones(2), {}, {}, "none", "qwen2_moe",
                           transplant_tensors={name: block})
    assert not info.get("transplant_written")
    assert {s["expert"] for s in info["transplant_skipped"]} == {0, 1}
    assert all("square" in s["named_as"] for s in info["transplant_skipped"])
