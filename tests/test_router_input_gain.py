"""Issue #394: `reflect` reads the router's rows against the direction times the gain the router's input carries."""

import pytest
import torch
from torch import nn

from ablator.edit.router import apply_router_arm, edit_router


def _scale_record(experts, layers):
    return {"per_layer": {layer: {"scale": [1.0] + [0.0] * (experts - 1), "excluded": []}
                          for layer in range(layers)}}


def test_factor_zero_takes_out_the_component_the_router_reads():
    """The issue's numbers: with the gain handed over, `row . (gain * r)` goes to zero, not up."""
    torch.manual_seed(0)
    experts, hidden = 8, 64
    rows = torch.randn(experts, hidden)
    r = torch.randn(hidden)
    r /= r.norm()
    gain = torch.rand(hidden) * 3 + 0.05
    arm = edit_router(rows, None, "reflect", 1, 1.0, direction=r, layer=0, scale_record=_scale_record(experts, 1),
                      input_gain=gain, input_gain_read_from="the test")
    assert arm["factor"] == 0.0 and arm["input_gain"]["applied"] is True
    assert abs(float(arm["hook_rows"][0] @ (gain * r))) < 1e-5
    # The rows the intervention did not pick are left as they were.
    assert torch.equal(arm["hook_rows"][1:], rows[1:])
    # Without the gain the record names that the router's input gain was not read.
    plain = edit_router(rows, None, "reflect", 1, 1.0, direction=r, layer=0, scale_record=_scale_record(experts, 1))
    assert plain["input_gain"]["applied"] is False


def test_a_qwen3_moe_router_reads_the_gain_of_the_mlp_input_norm():
    # The transformers range the project allows reaches versions without Qwen3-MoE (PR #433 review round 1).
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3MoeForCausalLM"):
        pytest.skip("this transformers has no Qwen3-MoE")
    Qwen3MoeConfig, Qwen3MoeForCausalLM = transformers.Qwen3MoeConfig, transformers.Qwen3MoeForCausalLM
    torch.manual_seed(0)
    config = Qwen3MoeConfig(hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2,
                            num_attention_heads=4, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
                            vocab_size=50, head_dim=8)
    model = Qwen3MoeForCausalLM(config).eval()
    for layer in model.model.layers:
        layer.post_attention_layernorm.weight.data = torch.rand(32) * 3 + 0.05
    r = torch.randn(32)
    r /= r.norm()
    record = apply_router_arm(model, "reflect", 1, 1.0, direction=r, scale_record=_scale_record(4, 2))
    assert record["layers"], record["modules_skipped"]
    for key, entry in record["layers"].items():
        assert entry["input_gain"]["applied"] is True
        assert "post_attention_layernorm" in entry["input_gain"]["read_from"]
        layer = model.get_submodule(key.split(".mlp.")[0])
        gain = layer.post_attention_layernorm.weight.detach()
        rows = model.get_submodule(entry["wrote_on"]).weight.detach()
        assert abs(float(rows[0] @ (gain * r))) < 1e-4


def test_a_router_with_its_own_scale_reads_that_scale():
    """Gemma4 multiplies the router's input by `router.scale` after a norm with no gain of its own."""
    model = nn.Module()
    model.config = {"num_experts": 4}
    layer = nn.Module()
    router = nn.Module()
    router.norm = nn.Module()
    router.proj = nn.Linear(6, 4, bias=False)
    router.scale = nn.Parameter(torch.rand(6) * 3 + 0.05)
    router.per_expert_scale = nn.Parameter(torch.ones(4))
    layer.router = router
    model.layers = nn.ModuleList([layer])
    r = torch.randn(6)
    r /= r.norm()
    record = apply_router_arm(model, "reflect", 1, 1.0, direction=r, scale_record=_scale_record(4, 1))
    entry = record["layers"]["layers.0.router.proj"]
    assert entry["input_gain"]["read_from"] == "layers.0.router.scale (the router's own scale)"
    assert abs(float(router.proj.weight[0].detach() @ (router.scale.detach() * r))) < 1e-5


def test_a_router_outside_an_mlp_block_names_the_gain_as_not_read():
    model = nn.Module()
    model.config = {"num_experts": 4}
    layer = nn.Module()
    layer.router = nn.Linear(3, 4)
    model.layers = nn.ModuleList([layer])
    record = apply_router_arm(model, "reflect", 1, 1.0, direction=torch.tensor([1.0, 0.0, 0.0]),
                              scale_record=_scale_record(4, 1))
    gain = record["layers"]["layers.0.router"]["input_gain"]
    assert gain["applied"] is False and "does not sit in a layer's MLP block" in gain["read_as"]
