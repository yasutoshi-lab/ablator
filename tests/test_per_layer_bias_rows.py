"""Under a per-layer stack, a bias is projected on its layer's own row, as its weight is (issue #713).

The stack is not orthonormal, so projecting the bias on every row of it is another intervention than the weight's.
The models are a two-layer stub and a GPT-OSS built from a config on CPU, so no card and no download are weighed.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator.edit.weights import apply_edit, find_edit_modules

from test_bias_projection import Layer, Stub, _tiny_gpt_oss


def _stack(hidden):
    """Two unit rows that are not orthogonal: the second leans on the first."""
    a = torch.randn(hidden)
    b = a + torch.randn(hidden)
    return torch.stack([a / a.norm(), b / b.norm()])


def _change_off_row(before, after, row):
    """The part of the bias change that does not lie along the row."""
    delta = (after - before).float()
    return (delta - (delta @ row) * row).abs().max()


def test_a_modules_bias_is_projected_on_its_layers_row():
    torch.manual_seed(0)
    model = Stub()
    model.model.layers = nn.ModuleList([Layer(8), Layer(8)])
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p))
    stack = _stack(8)
    modules = find_edit_modules(model)
    before = {n: model.get_submodule(n).bias.detach().clone() for n in modules["attn"] + modules["mlp"]}
    stats = apply_edit(model, stack, attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
                       attn_modules=modules["attn"], mlp_modules=modules["mlp"], rows_by_layer={0: 0, 1: 1})
    for name, b0 in before.items():
        layer = int(name.split(".")[2])
        row = stack[layer]
        after = model.get_submodule(name).bias.detach()
        assert _change_off_row(b0, after, row) < 1e-5, name
        assert (after @ row).abs() < 1e-5, name
        kind = "attn" if "self_attn" in name else "mlp"
        assert stats[kind][name]["bias_rows"] == [layer]
        assert len(stats[kind][name]["bias_removed_energy_by_row"]) == 1


def test_a_fused_bias_is_projected_on_its_layers_row():
    model = _tiny_gpt_oss()
    stack = _stack(16)
    modules = find_edit_modules(model, "all")
    names = [f"{entry['parameter']}_bias" for entry in modules["fused"]]
    before = {n: model.get_parameter(n).detach().clone() for n in names}
    alphas = {0: 1.0, 1: 1.0}
    stats = apply_edit(model, stack, attn_alphas=alphas, mlp_alphas=alphas, attn_modules=modules["attn"],
                       mlp_modules=modules["mlp"], fused_modules=modules["fused"], rows_by_layer={0: 0, 1: 1})
    assert names
    for entry in modules["fused"]:
        name = f"{entry['parameter']}_bias"
        layer = int(name.split(".")[2])
        row = stack[layer]
        after = model.get_parameter(name).detach()
        for e in range(after.shape[0]):
            assert _change_off_row(before[name][e], after[e], row) < 1e-5, (name, e)
        read = stats["fused"][entry["parameter"]]["bias"]
        assert read["rows"] == [layer] and len(read["removed_energy_by_row"]) == 1


def test_a_per_layer_record_made_before_the_rule_is_not_reproduced_where_a_bias_is_reached():
    """PR #786 review round 1: such a record projected the biases on every row of the stack."""
    from ablator.edit.weights import BIAS_ROWS_RULE, BIAS_RULE, bias_rule_cannot_be_read

    reached = ["model.layers.0.self_attn.o_proj.bias"]
    older = {"bias_rule": BIAS_RULE, "direction_acquisition": {"mode": "per_layer"}}
    assert "issue #713" in bias_rule_cannot_be_read(older, reached)
    assert bias_rule_cannot_be_read({**older, "bias_rows_rule": BIAS_ROWS_RULE}, reached) is None
    # A record that read the rows as one basis is not touched by the rule, and nothing is said without a bias.
    assert bias_rule_cannot_be_read({"bias_rule": BIAS_RULE, "direction_acquisition": {"mode": "single_layer"}},
                                    reached) is None
    assert bias_rule_cannot_be_read(older, []) is None
