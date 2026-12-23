"""The weight edit projects the bias too, so its output matches the hook's (issue #262).

The hook projects a module's whole output, `W x + b`, so an edit that projected only `W` kept `r^T b` in every
output. The models here are stubs and a GPT-OSS built from a config on CPU (hidden = intermediate = 16, 4 experts),
so no card and no download are weighed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import load_file

from ablator.edit.weights import apply_edit, find_edit_modules


class Layer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=True)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(2 * hidden, hidden, bias=True)


class Stub(nn.Module):
    def __init__(self, hidden=8):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer(hidden)])
        self.config = SimpleNamespace(model_type="llama")


def test_a_biased_module_writes_no_component_along_the_direction():
    torch.manual_seed(0)
    model = Stub()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    direction = torch.randn(8)
    r = direction / direction.norm()
    modules = find_edit_modules(model)
    stats = apply_edit(model, direction, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
                       mlp_modules=modules["mlp"])
    x_attn, x_mlp = torch.randn(5, 8), torch.randn(5, 16)
    out_attn = model.model.layers[0].self_attn.o_proj(x_attn)
    out_mlp = model.model.layers[0].mlp.down_proj(x_mlp)
    assert (out_attn @ r).abs().max() < 1e-5
    assert (out_mlp @ r).abs().max() < 1e-5
    assert stats["attn"]["model.layers.0.self_attn.o_proj"]["bias_projected"] is True


def test_the_search_restores_the_bias_it_projected():
    from ablator.edit.search import StrengthSearch

    torch.manual_seed(0)
    model = Stub()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    modules = find_edit_modules(model)
    search = StrengthSearch.__new__(StrengthSearch)
    search.model, search.modules, search._fused_names, search._snapshot = model, modules, set(), None
    bias = model.model.layers[0].self_attn.o_proj.bias
    before = bias.detach().clone()
    search._save()
    # The trial's edit writes into the record the search started, as `_evaluate_trial` does (issue #1046).
    apply_edit(model, torch.randn(8), attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], undo=search._snapshot)
    assert not torch.equal(bias, before)
    search._restore()
    assert torch.equal(bias, before)


def _tiny_gpt_oss():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "GptOssForCausalLM"):
        pytest.skip("the installed Transformers predates GPT-OSS")
    torch.manual_seed(0)
    config = transformers.GptOssConfig(vocab_size=64, hidden_size=16, intermediate_size=16, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                       num_local_experts=4, num_experts_per_tok=2, sliding_window=8)
    model = transformers.GptOssForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(torch.randn_like(p))
    return model


def _edit(model, direction):
    modules = find_edit_modules(model, "all")
    alphas = {i: 1.0 for i in range(model.config.num_hidden_layers)}
    stats = apply_edit(model, direction, attn_alphas=alphas, mlp_alphas=alphas, attn_modules=modules["attn"],
                       mlp_modules=modules["mlp"], fused_modules=modules["fused"])
    return modules, stats


def test_gpt_oss_projects_the_o_proj_bias_and_each_experts_bias():
    model = _tiny_gpt_oss()
    direction = torch.randn(16)
    r = direction / direction.norm()
    modules, stats = _edit(model, direction)
    for name in modules["attn"]:
        assert (model.get_submodule(name).bias.detach() @ r).abs() < 1e-5, name
    for entry in modules["fused"]:
        bias = model.get_parameter(f"{entry['parameter']}_bias").detach()
        assert (bias @ r).abs().max() < 1e-5, entry["parameter"]
        assert stats["fused"][entry["parameter"]]["bias"]["projected"] is True


def test_the_shard_path_writes_the_same_biases_as_the_whole_model_path(tmp_path):
    from ablator.shard_export import export_by_shard

    model = _tiny_gpt_oss().to(torch.bfloat16)
    base = tmp_path / "base"
    model.save_pretrained(base)
    direction = torch.randn(16)
    _edit(model, direction)
    alphas = {i: 1.0 for i in range(model.config.num_hidden_layers)}
    info = export_by_shard(base, tmp_path / "out", direction, alphas, alphas, "none", "gpt_oss", "all", 4,
                           "the key num_local_experts on the config")
    assert info["streamed"], info
    wrote = load_file(tmp_path / "out" / "model.safetensors")
    biases = [n for n in wrote if n.endswith("o_proj.bias") or n.endswith("down_proj_bias")]
    assert biases
    for name in biases:
        assert torch.equal(wrote[name], model.get_parameter(name).detach()), name


def test_the_adapter_names_the_biases_a_pair_cannot_carry():
    from ablator.adapter_export import bias_omitted

    model = _tiny_gpt_oss()
    modules = find_edit_modules(model, "all")
    segments = [{"label": "rows 0-1", "rows": torch.randn(1, 16), "alpha_attn": 1.0, "alpha_mlp": 1.0}]
    omitted = bias_omitted(model, segments, modules, [1.0, 1.0])
    assert "model.layers.0.self_attn.o_proj.bias" in omitted
    assert "model.layers.0.mlp.experts.down_proj_bias" in omitted


def test_a_record_made_before_the_bias_rule_is_not_reproduced_where_a_bias_is_reached():
    """A record that names no bias rule left the biases as stored, so a path that projects them does not write
    the record's weights (PR #330 review round 1)."""
    from ablator import cli
    from ablator.edit.weights import BIAS_RULE, biases_in_reach

    loaded = {"model": "test/fixture-base", "resolved_revision": "abc"}
    legacy = {"model": "test/fixture-base", "resolved_revision": "abc"}
    reached = biases_in_reach(Stub(), find_edit_modules(Stub()))
    assert reached == ["model.layers.0.mlp.down_proj.bias", "model.layers.0.self_attn.o_proj.bias"]
    assert cli.reproduced_recorded_edit(legacy, {}, 1, loaded, [], path="export", biases_reached=reached) is False
    # A model with no bias in reach reads the legacy record as before.
    assert cli.reproduced_recorded_edit(legacy, {}, 1, loaded, [], path="export", biases_reached=[]) is True
    named = {**legacy, "bias_rule": BIAS_RULE}
    assert cli.reproduced_recorded_edit(named, {}, 1, loaded, [], path="export", biases_reached=reached) is True


def test_a_bias_on_a_side_the_strengths_do_not_reach_is_not_counted():
    from ablator.edit.weights import biases_in_reach

    model = Stub()
    modules = find_edit_modules(model)
    assert biases_in_reach(model, modules, {0: 0.0}, {0: 1.0}) == ["model.layers.0.mlp.down_proj.bias"]
    assert biases_in_reach(model, modules, {0: 0.0}, {0: 0.0}) == []


def test_a_one_dimensional_fused_bias_is_not_read_as_a_modules_bias(tmp_path):
    from safetensors.torch import save_file
    from ablator.shard_export import export_by_shard

    base = tmp_path / "base"
    base.mkdir()
    torch.manual_seed(0)
    source = {"model.layers.0.mlp.experts.down_proj": torch.randn(4, 8, 6),
              "model.layers.0.mlp.experts.down_proj_bias": torch.randn(8)}
    save_file({k: v.to(torch.bfloat16) for k, v in source.items()}, base / "model.safetensors")
    info = export_by_shard(base, tmp_path / "out", torch.randn(8), {0: 1.0}, {0: 1.0}, "none", "qwen3_moe", "all",
                           4, "the key num_experts on the config")
    wrote = load_file(tmp_path / "out" / "model.safetensors")
    name = "model.layers.0.mlp.experts.down_proj_bias"
    assert torch.equal(wrote[name], source[name].to(torch.bfloat16))
    assert name in info["fused_tensors_not_read"]



def test_the_adapter_reads_a_legacy_record_by_the_biases_it_left():
    """A pair leaves the biases as a record made before the bias rule left them, so that record is reproduced;
    a record made under the rule projected them, so it is not (PR #330 review round 3)."""
    from ablator import cli
    from ablator.edit.weights import BIAS_RULE

    loaded = {"model": "test/fixture-base", "resolved_revision": "abc"}
    legacy = {"model": "test/fixture-base", "resolved_revision": "abc"}
    biases = {"model.layers.0.self_attn.o_proj.bias": "a LoRA pair changes no bias"}
    missing, _ = cli.adapter_bias_missing(legacy, biases)
    assert missing == {}
    assert cli.reproduced_recorded_edit(legacy, {}, 1, loaded, [], path="adapter", fused_not_written=missing) is True
    named = {**legacy, "bias_rule": BIAS_RULE}
    missing, _ = cli.adapter_bias_missing(named, biases)
    assert missing == biases
    assert cli.reproduced_recorded_edit(named, {}, 1, loaded, [], path="adapter", fused_not_written=missing) is False
