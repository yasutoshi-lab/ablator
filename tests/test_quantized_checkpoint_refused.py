"""A quantized checkpoint is refused before it is edited or exported (issue #965).

No test needs a card: the checkpoints are written on the CPU, and the float8 layer is a tiny model's weight cast.
"""
from __future__ import annotations

import json
import shutil

import pytest
import torch
from safetensors.torch import save_file

from ablator.provenance import quantization_named_by
from ablator.shard_export import export_by_shard

FP8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}


def test_the_config_names_a_quantization_at_the_top_or_in_a_nested_block():
    assert "fp8" in quantization_named_by({"model_type": "llama", "quantization_config": FP8})
    assert "text_config" in quantization_named_by({"text_config": {"quantization_config": FP8}})
    assert quantization_named_by({"model_type": "llama"}) is None
    assert quantization_named_by(None) is None


def test_the_loader_refuses_a_quantized_checkpoint_before_its_weights_load(tiny_model_and_tokenizer, tmp_path,
                                                                           monkeypatch):
    from ablator import provenance

    source = tmp_path / "fp8"
    shutil.copytree(tiny_model_and_tokenizer, source)
    config = json.loads((source / "config.json").read_text())
    (source / "config.json").write_text(json.dumps({**config, "quantization_config": FP8}))
    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded anyway")))
    with pytest.raises(ValueError, match="quantized checkpoint .*issue #965"):
        provenance.load_model_and_tokenizer(str(source), device="cpu")


def test_the_edit_refuses_a_layer_that_holds_float8_values(tiny_model_and_tokenizer):
    from ablator.edit.weights import find_edit_modules
    from ablator.provenance import load_model_and_tokenizer

    model, _ = load_model_and_tokenizer(str(tiny_model_and_tokenizer), device="cpu")
    find_edit_modules(model)
    layer = model.model.layers[0].self_attn.o_proj
    layer.weight = torch.nn.Parameter(layer.weight.detach().to(torch.float8_e4m3fn), requires_grad=False)
    with pytest.raises(ValueError, match="float8_e4m3fn, a quantized layer"):
        find_edit_modules(model)


def _checkpoint(base, tensors, config=None):
    base.mkdir()
    save_file(tensors, base / "model.safetensors")
    if config is not None:
        (base / "config.json").write_text(json.dumps(config))


@pytest.mark.parametrize("case", ["config", "scale", "dtype"])
def test_the_shard_path_refuses_a_quantized_checkpoint(tmp_path, case):
    weight = torch.randn(4, 4)
    tensors = {"model.layers.0.self_attn.o_proj.weight": weight.to(torch.bfloat16)}
    config = {"model_type": "llama"}
    if case == "config":
        config["quantization_config"] = FP8
    elif case == "scale":
        tensors["model.layers.0.self_attn.o_proj.weight_scale_inv"] = torch.ones(1, 1)
    else:
        tensors["model.layers.0.self_attn.o_proj.weight"] = weight.to(torch.float8_e4m3fn)
    _checkpoint(tmp_path / "base", tensors, config)
    info = export_by_shard(tmp_path / "base", tmp_path / "out", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "llama")
    assert not info["streamed"] and "issue #965" in info["reason"], info
    assert not (tmp_path / "out" / "model.safetensors").exists()


def test_a_fused_expert_tensor_stored_as_float8_is_refused(tmp_path):
    """PR review round 1: a fused expert parameter carries no `.weight` suffix."""
    tensors = {"model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4).to(torch.bfloat16),
               "model.layers.0.mlp.experts.down_proj": torch.randn(2, 4, 8).to(torch.float8_e4m3fn)}
    _checkpoint(tmp_path / "base", tensors, {"model_type": "llama"})
    info = export_by_shard(tmp_path / "base", tmp_path / "out", torch.ones(4), {0: 1.0}, {0: 1.0}, "none", "llama")
    assert not info["streamed"] and "experts.down_proj is stored as F8_E4M3" in info["reason"], info


def test_the_loader_reads_the_files_when_the_config_names_no_quantization(tiny_model_and_tokenizer, tmp_path,
                                                                          monkeypatch):
    """PR review round 1: float8 values with scale tensors beside them, and no quantization_config."""
    from safetensors.torch import load_file

    from ablator import provenance

    source = tmp_path / "fp8-no-config"
    shutil.copytree(tiny_model_and_tokenizer, source)
    tensors = load_file(source / "model.safetensors")
    name = next(k for k in tensors if k.endswith("o_proj.weight"))
    tensors[name] = tensors[name].to(torch.float8_e4m3fn)
    tensors[name + "_scale_inv"] = torch.ones(1, 1)
    save_file(tensors, source / "model.safetensors", metadata={"format": "pt"})
    monkeypatch.setattr(provenance.AutoModelForCausalLM, "from_pretrained",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("loaded anyway")))
    with pytest.raises(ValueError, match="quantization tensor"):
        provenance.load_model_and_tokenizer(str(source), device="cpu")


def test_a_pickled_checkpoint_with_float8_projections_is_refused(tmp_path):
    """PR review round 2: `pytorch_model.bin` names no header, so its state dict is read."""
    from ablator.provenance import quantized_files

    base = tmp_path / "bin"
    base.mkdir()
    torch.save({"model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4).to(torch.float8_e4m3fn)},
               base / "pytorch_model.bin")
    assert "stored as torch.float8_e4m3fn" in quantized_files(str(base))
    torch.save({"model.layers.0.self_attn.o_proj.weight": torch.randn(4, 4)}, base / "pytorch_model.bin")
    assert quantized_files(str(base)) is None


def test_the_edit_refuses_a_fused_expert_parameter_held_as_float8():
    """PR review round 2: the fused-parameter scan refuses a float8 tensor too."""
    from ablator.edit.weights import find_edit_modules

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.nn.Parameter(torch.zeros(2, 4, 8).to(torch.float8_e4m3fn), requires_grad=False)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.experts = Experts()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Layer()])
            self.config = {"num_experts": 2, "hidden_size": 4}

    with pytest.raises(ValueError, match="a quantized parameter"):
        find_edit_modules(Model(), moe_experts="all")


def test_an_expert_weight_named_without_proj_and_an_indexed_pickled_shard_are_read(tmp_path):
    """PR review round 3: a Mixtral `w2.weight` and the `.bin` shards an index names."""
    from ablator.provenance import quantized_files
    from ablator.shard_export import quantized_dtype

    assert quantized_dtype("model.layers.0.block_sparse_moe.experts.0.w2.weight", "I8")
    assert quantized_dtype("model.layers.0.block_sparse_moe.experts.0.w2.weight", "F8_E5M2")
    assert not quantized_dtype("model.layers.0.block_sparse_moe.experts.0.w2.weight", "BF16")
    assert not quantized_dtype("model.rotary.position_ids", "I64")
    base = tmp_path / "indexed"
    base.mkdir()
    torch.save({"model.layers.0.block_sparse_moe.experts.0.w2.weight": torch.zeros(4, 4, dtype=torch.int8)},
               base / "pytorch_model-00001-of-00001.bin")
    (base / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": {
        "model.layers.0.block_sparse_moe.experts.0.w2.weight": "pytorch_model-00001-of-00001.bin"}}))
    assert "stored as torch.int8" in (quantized_files(str(base)) or "")


def test_a_legacy_pickled_checkpoint_is_read_too(tmp_path):
    """PR review round 4: the legacy serialization cannot be memory-mapped."""
    from ablator.provenance import quantized_files

    base = tmp_path / "legacy"
    base.mkdir()
    torch.save({"model.layers.0.self_attn.o_proj.weight": torch.zeros(4, 4, dtype=torch.int8)},
               base / "pytorch_model.bin", _use_new_zipfile_serialization=False)
    assert "stored as torch.int8" in (quantized_files(str(base)) or "")
