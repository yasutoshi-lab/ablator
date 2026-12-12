"""A fused parameter the edit does not write is not counted as a removal (issue #263).

A MoE whose only MLP-side target is a fused down_proj with no expert axis the shape can name leaves the MLP side
as stored. The trial must not read `alpha_mlp^2` as removed there. The model is a stub on CPU, so no card and no
download are weighed.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from ablator.data import PromptSet
from ablator.edit.search import StrengthSearch
from ablator.edit.weights import find_edit_modules


class Experts(nn.Module):
    def __init__(self, hidden=8, inter=6, experts=4):
        super().__init__()
        self.down_proj = nn.Parameter(torch.randn(experts, hidden, inter))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.experts = Experts()


class Stub(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Layer()])
        self.config = config


def _search(model):
    empty = PromptSet("e", [])
    search = StrengthSearch(model, None, kernel_weights=torch.ones(1), harmful_dev=empty, harmless=empty,
                            benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=8, batch_size=1,
                            moe_experts="all")
    # The removal is read as a share of the subspace energy the weights carry (issue #688); the rows these tests
    # hand in are read against a total of 1 per kind.
    search._subspace_energy = lambda: {"attn": 1.0, "mlp": 1.0}
    return search


def test_an_undecided_fused_parameter_counts_no_mlp_removal():
    # No expert count is put, so the shape names no expert axis and the edit leaves the parameter as stored.
    model = Stub(SimpleNamespace(num_hidden_layers=1, model_type="qwen3_moe", hidden_size=8))
    entry = find_edit_modules(model, "all")["fused"][0]
    assert entry["axis"] is None
    search = _search(model)
    search._rank_in_use = 1
    energy = search._trial_energy(0.0, 1.0, {"attn": [0.0], "mlp": [0.0]})
    assert energy["mlp"] == 0.0 and energy["mean"] == 0.0
    assert search._editable_names() == ["model.layers.0.self_attn.o_proj"]


def test_a_decided_fused_parameter_still_counts():
    model = Stub(SimpleNamespace(num_hidden_layers=1, model_type="qwen3_moe", hidden_size=8, num_experts=4))
    search = _search(model)
    search._rank_in_use = 1
    energy = search._trial_energy(0.0, 1.0, {"attn": [0.0], "mlp": [1.0]})
    assert energy["mlp"] == 1.0
    assert "model.layers.0.mlp.experts.down_proj" in search._editable_names()


def test_a_slice_whose_output_side_is_not_the_hidden_size_counts_no_removal():
    # A family that computes x @ W reads the last axis as the output side, which holds 6 here, not the hidden 8.
    model = Stub(SimpleNamespace(num_hidden_layers=1, model_type="gpt_oss", hidden_size=8, num_experts=4))
    entry = find_edit_modules(model, "all")["fused"][0]
    assert entry["axis"] == 0
    search = _search(model)
    search.direction = torch.ones(8)
    search._read_fused_names()
    search._rank_in_use = 1
    assert search._trial_energy(0.0, 1.0, {"attn": [0.0], "mlp": [0.0]})["mlp"] == 0.0


def test_the_width_is_the_directions_not_the_wrappers_config():
    """A wrapper's top block can put another hidden size than its text decoder; the edit checks the direction's
    width, so the search reads the same width (PR #331 review round 1)."""
    model = Stub(SimpleNamespace(num_hidden_layers=1, model_type="qwen3_moe", hidden_size=4096, num_experts=4))
    search = _search(model)
    search.direction = torch.ones(8)
    search._read_fused_names()
    assert "model.layers.0.mlp.experts.down_proj" in search._editable_names()
