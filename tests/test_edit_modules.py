"""Edit-module coverage: hybrid models mix full-attention and linear-attention blocks."""

import torch.nn as nn

from ablator.edit.weights import find_edit_modules, module_breakdown


def _hybrid_fixture(n_layers=4):
    model = nn.Module()
    model.layers = nn.ModuleList()
    for i in range(n_layers):
        layer = nn.Module()
        if i % 2 == 0:  # gated delta rule block: output projection is out_proj
            block = nn.Module()
            block.out_proj = nn.Linear(4, 4)
            layer.linear_attn = block
        else:
            block = nn.Module()
            block.o_proj = nn.Linear(4, 4)
            layer.self_attn = block
        mlp = nn.Module()
        mlp.down_proj = nn.Linear(4, 4)
        layer.mlp = mlp
        model.layers.append(layer)
    return model


def test_linear_attention_blocks_are_reached():
    model = _hybrid_fixture()
    modules = find_edit_modules(model)
    names = modules["attn"]
    assert len(names) == 4, names  # 2 o_proj + 2 out_proj
    assert any(n.endswith("out_proj") for n in names), names
    assert any(n.endswith("o_proj") for n in names), names
    assert len(modules["mlp"]) == 4


def test_breakdown_records_which_blocks_are_reached():
    counts = module_breakdown(_hybrid_fixture())
    assert counts == {"out_proj": 2, "o_proj": 2, "down_proj": 4}
