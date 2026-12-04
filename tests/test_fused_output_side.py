"""A fused expert stored as `(E, intermediate, hidden)` is projected on its hidden side (issue #261).

GPT-OSS, Llama4 and Aria hold each expert's down_proj as `(intermediate, hidden)` and compute `x @ W`, so the output
side of a slice is its last axis. The models are built from a config on CPU (GPT-OSS with hidden = intermediate =
16, Llama4 text with hidden 8 and intermediate 12), so no card and no download are weighed.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import load_file

from ablator.edit.weights import apply_edit, find_edit_modules


def _tiny_gpt_oss():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "GptOssForCausalLM"):
        pytest.skip("the installed Transformers predates GPT-OSS")
    torch.manual_seed(0)
    config = transformers.GptOssConfig(vocab_size=64, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                       num_local_experts=4, num_experts_per_tok=2, sliding_window=8)
    return transformers.GptOssForCausalLM(config).eval()


def _tiny_llama4_text():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Llama4ForCausalLM"):
        pytest.skip("the installed Transformers predates Llama4")
    torch.manual_seed(0)
    config = transformers.Llama4TextConfig(vocab_size=64, hidden_size=8, intermediate_size=12,
                                           intermediate_size_mlp=12, num_hidden_layers=2, num_attention_heads=2,
                                           num_key_value_heads=1, head_dim=4, num_local_experts=4,
                                           interleave_moe_layer_step=1)
    return transformers.Llama4ForCausalLM(config).eval()


def _edit_fused(model, direction):
    modules = find_edit_modules(model, "all")
    assert modules["fused"], "the model holds fused down_proj parameters"
    alphas = {i: 1.0 for i in range(model.config.num_hidden_layers)}
    stats = apply_edit(model, direction, attn_alphas={}, mlp_alphas=alphas, attn_modules=[], mlp_modules=[],
                       fused_modules=modules["fused"])
    return modules, stats


@pytest.mark.parametrize("build", [_tiny_gpt_oss, _tiny_llama4_text])
def test_every_expert_writes_no_component_along_the_direction(build):
    model = build()
    hidden = model.config.hidden_size
    direction = torch.randn(hidden)
    r = direction / direction.norm()
    modules, stats = _edit_fused(model, direction)
    for entry in modules["fused"]:
        assert entry.get("output_side") == "last"
        read = stats["fused"][entry["parameter"]]
        assert read["applied"], read
        param = model.get_parameter(entry["parameter"]).detach().float()
        experts = torch.moveaxis(param, entry["axis"], 0)
        for i in range(experts.shape[0]):
            # x @ W: the output along r is x @ (W r), so the edit leaves W r at zero.
            assert (experts[i] @ r).abs().max() < 1e-5, (entry["parameter"], i)


def test_the_family_names_the_side_and_the_shape_has_to_agree():
    from ablator.edit.weights import fused_output_side, fused_slice_output_mismatch

    assert fused_output_side(["gpt_oss"])[0] == "last"
    assert fused_output_side(["qwen3_moe"])[0] == "first"
    assert fused_slice_output_mismatch([12, 8], 8, "last") is None
    assert "not the hidden size" in fused_slice_output_mismatch([12, 8], 8, "first")


def test_the_shard_path_writes_the_same_experts_as_the_whole_model_path(tmp_path):
    from ablator.shard_export import export_by_shard

    model = _tiny_gpt_oss().to(torch.bfloat16)
    base = tmp_path / "base"
    model.save_pretrained(base)
    direction = torch.randn(model.config.hidden_size)
    modules, _ = _edit_fused(model, direction)
    alphas = {i: 1.0 for i in range(model.config.num_hidden_layers)}
    info = export_by_shard(base, tmp_path / "out", direction, {}, alphas, "none", "gpt_oss", "all", 4,
                           "the key num_local_experts on the config")
    assert info["streamed"], info
    wrote = load_file(tmp_path / "out" / "model.safetensors")
    for entry in modules["fused"]:
        name = entry["parameter"]
        assert info["fused_tensors_read"][name].get("output_side") == "last"
        assert torch.equal(wrote[name], model.get_parameter(name).detach()), name
