"""Apply the recorded edit one shard at a time, and name what the run read from where (issue #151).

The point of the shard path is that a large model is not put in memory. What has to stay true is that the same
record writes the same weights, so the tests read the two paths against each other on a small model. The record
also has to keep a copy apart from a read: a shard the run copied is not a shard whose content it verified.

Nothing here loads a model bigger than the fixture, so the suite stays inside the five-minute rule (docs/proposal.md
7-C-1, issues #94 and #128).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from ablator import manifest as manifest_mod
from ablator.edit.weights import apply_edit, find_edit_modules
from ablator.shard_export import export_by_shard, gain_name, kind_of, shard_map

ALPHAS = {"attn": 1.0, "mlp": 0.5}
DIRECTION = torch.arange(1, 33, dtype=torch.float32)


def write_artifact(dir: Path, files: dict[str, str]) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (dir / name).write_text(content, encoding="utf-8")
    return dir


def whole_path(model, direction, attn_alphas, mlp_alphas, norm_mode="none") -> dict[str, torch.Tensor]:
    """The weights the whole-model path writes, read by tensor name."""
    modules = find_edit_modules(model)
    apply_edit(model, direction, attn_alphas=attn_alphas, mlp_alphas=mlp_alphas,
               attn_modules=modules["attn"], mlp_modules=modules["mlp"], norm_mode=norm_mode)
    # A checkpoint names a tensor as `<module>.weight`, so the two paths are read on the same names.
    return {f"{name}.weight": model.get_submodule(name).weight.detach().clone() for name in
            sorted(set(modules["attn"]) | set(modules["mlp"]))}


def small_saved_model(dir: Path):
    """A tiny model saved as one shard, so both paths read the same bytes (issue #151)."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=4, intermediate_size=6,
                                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                         max_position_embeddings=64))
    # The saved artifact is BF16, so both paths read the same dtype (issue #151).
    model.to(torch.bfloat16)
    model.save_pretrained(dir)
    return model


def test_the_shard_path_writes_the_same_weights_as_the_whole_model_path(tmp_path):
    import torch

    base = tmp_path / "base"
    model = small_saved_model(base)
    direction = torch.arange(1, 5, dtype=torch.float32)
    attn = {0: 1.0, 1: 0.5}
    mlp = {0: 1.0, 1: 0.5}
    whole = whole_path(model, direction, attn, mlp)

    out = tmp_path / "sharded"
    info = export_by_shard(base, out, direction, attn, mlp, "none", "llama")
    assert info["streamed"]
    wrote = load_file(out / "model.safetensors")
    for name, expected in whole.items():
        assert torch.equal(wrote[name], expected), name
        assert wrote[name].dtype == torch.bfloat16

    for mode in ("pre", "full"):
        model = small_saved_model(tmp_path / f"base-{mode}")
        whole = whole_path(model, direction, attn, mlp, mode)
        out = tmp_path / f"sharded-{mode}"
        info = export_by_shard(tmp_path / f"base-{mode}", out, direction, attn, mlp, mode, "llama")
        wrote = load_file(out / "model.safetensors")
        for name, expected in whole.items():
            assert torch.equal(wrote[name], expected), (mode, name)


def test_a_shard_that_holds_no_target_is_copied_and_not_read_as_content(tmp_path):
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)},
              base / "model-00001-of-00002.safetensors")
    save_file({"model.layers.1.input_layernorm.weight": torch.ones(2, dtype=torch.bfloat16)},
              base / "model-00002-of-00002.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.self_attn.o_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.1.input_layernorm.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": '{"model_type": "llama", "num_hidden_layers": 2}'})

    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 1.0, 1: 0.0}, {0: 0.0, 1: 0.5},
                           "none", "llama")
    # The second shard holds no tensor the edit lands on, so it is copied. Its content was not read, so the record
    # cannot say the run verified it.
    assert info["shards_copied_without_read"] == ["model-00002-of-00002.safetensors"]
    assert info["shards_read"] == ["model-00001-of-00002.safetensors"]
    assert info["tensors_changed"] == {"model-00001-of-00002.safetensors":
                                       ["model.layers.0.self_attn.o_proj.weight"]}

    # A shard that holds a target with no alpha is read, but writes nothing, and is named that way.
    changed = load_file(out / "model-00001-of-00002.safetensors")
    r = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    W = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    assert torch.equal(changed["model.layers.0.self_attn.o_proj.weight"],
                       (W - torch.outer(r, r @ W)).to(torch.bfloat16))
    assert torch.equal(load_file(out / "model-00002-of-00002.safetensors")["model.layers.1.input_layernorm.weight"],
                       torch.ones(2, dtype=torch.bfloat16))


def test_a_target_with_no_alpha_is_read_and_writes_nothing(tmp_path):
    import torch

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16),
               "model.layers.1.mlp.down_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model.safetensors")
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.arange(2, dtype=torch.float32), {0: 0.0}, {1: 0.0}, "none", "llama")
    assert info["shards_read"] == ["model.safetensors"]
    assert info["shards_read_but_wrote_nothing"] == ["model.safetensors"]
    assert info["shards_copied_without_read"] == []
    assert info["tensors_changed"] == {}


def test_the_post_norm_gain_is_read_from_the_shard_that_holds_it(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    target_shard = {"model.layers.0.mlp.down_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)}
    gain_shard = {"model.layers.0.post_feedforward_layernorm.weight": torch.full((2,), 2.0, dtype=torch.bfloat16)}
    save_file(target_shard, base / "model-00001-of-00002.safetensors")
    save_file(gain_shard, base / "model-00002-of-00002.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.mlp.down_proj.weight": "model-00001-of-00002.safetensors",
        "model.layers.0.post_feedforward_layernorm.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": '{"model_type": "gemma2", "num_hidden_layers": 1}'})

    mapping = shard_map(base)[0]
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.tensor([1.0, 0.0], dtype=torch.float32), {0: 0.0}, {0: 1.0},
                           "none", "gemma2")
    assert info["post_norm_correction"]
    # The gain is named from the tensors the checkpoint holds, not from a module the run did not load.
    assert gain_name("model.layers.0.mlp.down_proj.weight", set(mapping)) == (
        "model.layers.0.post_feedforward_layernorm.weight")
    assert info["gains_read_from"] == {"model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors"}
    # The gain was read before the projection, so the two shards are named apart: one was read for the gain, the
    # other for the weight.
    assert sorted(info["shards_read"]) == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert info["shards_copied_without_read"] == []

    r = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
    W = target_shard["model.layers.0.mlp.down_proj.weight"]
    gain = gain_shard["model.layers.0.post_feedforward_layernorm.weight"]
    dW = gain.unsqueeze(-1) * W
    expected = (dW - torch.outer(r, r @ dW)) / gain.unsqueeze(-1)
    assert torch.equal(load_file(out / "model-00001-of-00002.safetensors")[
        "model.layers.0.mlp.down_proj.weight"], expected.to(torch.bfloat16))


def test_a_gain_the_checkpoint_does_not_hold_is_named_as_not_read(tmp_path):
    """A post-norm architecture whose checkpoint names no gain for a layer applies no correction, and the record
    says which tensors it could not correct rather than writing a correction it did not read (issue #151).
    """
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.mlp.down_proj.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)},
              base / "model-00001-of-00002.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "gemma2", "num_hidden_layers": 1}'})
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.tensor([1.0, 0.0], dtype=torch.float32), {0: 0.0}, {0: 1.0},
                           "none", "gemma2")
    assert info["gains_not_named_by_the_checkpoint"] == ["model.layers.0.mlp.down_proj.weight"]
    assert info["gains_read_from"] == {}
    W = torch.arange(4, dtype=torch.bfloat16).reshape(2, 2)
    r = torch.tensor([1.0, 0.0], dtype=torch.bfloat16)
    wrote = load_file(out / "model-00001-of-00002.safetensors")
    assert torch.equal(wrote["model.layers.0.mlp.down_proj.weight"], (W - torch.outer(r, r @ W)).to(
        torch.bfloat16))


def test_routed_experts_are_left_untouched_by_the_shard_path(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.mlp.experts.3.down_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16),
               "model.layers.0.mlp.shared_expert.down_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model-00001-of-00002.safetensors")
    out = tmp_path / "out"
    info = export_by_shard(base, out, torch.tensor([1.0, 0.0], dtype=torch.float32), {0: 0.0}, {0: 1.0},
                           "none", "llama")
    assert kind_of("model.layers.0.mlp.experts.3.down_proj.weight") is None
    assert kind_of("model.layers.0.mlp.shared_expert.down_proj.weight") == "mlp"
    assert info["tensors_changed"] == {"model-00001-of-00002.safetensors":
                                       ["model.layers.0.mlp.shared_expert.down_proj.weight"]}
    stayed = load_file(out / "model-00001-of-00002.safetensors")
    assert torch.equal(stayed["model.layers.0.mlp.experts.3.down_proj.weight"],
                       torch.ones(2, 2, dtype=torch.bfloat16))


def test_the_single_shard_case_follows_the_loader_and_not_the_index(tmp_path):
    """A directory that holds both a single weight file and an index is read by the single file, because that is
    the order the loader picks (issue #154, issue #151).
    """
    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model.safetensors")
    write_artifact(base, {"model.safetensors.index.json": json.dumps({"weight_map": {
        "model.layers.0.self_attn.o_proj.weight": "model-00002-of-00002.safetensors"}}),
        "config.json": "{}"})
    mapping, index = shard_map(base)
    assert mapping == {"model.layers.0.self_attn.o_proj.weight": "model.safetensors"}
    assert index is None

    # The pickled checkpoint is read whole, so the shard path names that as the case it could not run.
    bin_base = tmp_path / "bin"
    bin_base.mkdir()
    (bin_base / "pytorch_model.bin").write_text("x", encoding="utf-8")
    mapping, index = shard_map(bin_base)
    assert mapping is None and index is None


def test_the_export_event_names_the_files_it_wrote_and_not_a_load_it_did_not_make(tmp_path, monkeypatch):
    """The shard path loads no model, so its event cannot name a load. It names the files it read and the files it
    copied, and the sizes and hashes stay in the same shape as the save path (issue #151, issue #26).
    """
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(tmp_path / "base"), config="export", seed=0)
    manifest_mod.update(manifest, edit={"arm": "test-arm", "alpha_attn": 1.0, "alpha_mlp": 0.0,
                                        "kernel": {}, "norm_mode": "none", "rank": 1})
    manifest_mod.write(run_dir, manifest)

    base = tmp_path / "base"
    base.mkdir()
    save_file({"model.layers.0.self_attn.o_proj.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
              base / "model.safetensors")
    write_artifact(base, {"config.json": '{"model_type": "llama", "num_hidden_layers": 1}'})
    (run_dir / "direction").mkdir()
    save_file({"direction": torch.tensor([1.0, 0.0], dtype=torch.float32)}, run_dir / "direction" /
              "direction.safetensors")

    from ablator.cli import main
    assert main(["export", "--run-dir", str(run_dir), "--model", str(base), "--streaming"]) == 0
    event = manifest_mod.load(run_dir)["events"][-1]
    assert event["event"] == "export"
    details = event["details"]
    assert details["method"] == "shard by shard"
    assert details["loaded_by_this_call"] is False
    assert details["read_from"] == str(base)
    assert details["hashes"] and details["sizes"]
    assert details["shards_read"] == ["model.safetensors"]

    # A base that names a repository instead of files is not streamed, and the record says which it named.
    assert main(["export", "--run-dir", str(run_dir), "--model", "Qwen/Qwen3.8-27B", "--streaming"]) == 1
    refused = manifest_mod.load(run_dir)["events"][-1]["details"]
    assert refused["loaded_by_this_call"] is False
    assert "not a directory" in refused["reason"]
