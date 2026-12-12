"""The static classification scores each router row as the router reads the direction: through the gain of the
norm its input goes through (issue #714). The model is a CPU stub from the transplant tests."""

import torch
from torch import nn

from ablator.edit.transplant import apply_transplant, classify_experts

from tests.test_expert_transplant import model_with_experts


def test_the_gain_reorders_the_experts_the_static_reading_picks():
    rows = {0: torch.tensor([2.0, 0.0]), 1: torch.tensor([0.0, 1.0])}
    direction = torch.tensor([1.0, 1.0]) / 2 ** 0.5
    plain = classify_experts({}, 2, direction, "static_projection", tensors={}, rows=rows, safety_count=1)
    assert plain["safety"] == [0] and plain["input_gain"]["applied"] is False
    gained = classify_experts({}, 2, direction, "static_projection", tensors={}, rows=rows, safety_count=1,
                              input_gain=torch.tensor([0.1, 5.0]), input_gain_read_from="the norm")
    assert gained["safety"] == [1]
    assert gained["input_gain"] == {"read_from": "the norm", "applied": True,
                                    "read_as": gained["input_gain"]["read_as"]}
    assert "times the router's input gain" in gained["scored_on"]


def test_the_model_reading_takes_the_gain_of_the_norm_the_router_reads_through():
    model = model_with_experts(3, 4)
    direction = torch.tensor([1.0, 1.0, 0.0, 0.0]) / 2 ** 0.5
    with torch.no_grad():
        model.layers[0].mlp.router.weight.zero_()
        model.layers[0].mlp.router.weight[0] = torch.tensor([3.0, 0.0, 0.0, 0.0])
        model.layers[0].mlp.router.weight[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    plain = apply_transplant(model, 0.5, "static_projection", direction=direction, write_weights=False)
    assert plain["layers"]["0"]["classified_by"]["safety"] == [0]
    model.layers[0].post_attention_layernorm = nn.RMSNorm(4, eps=1e-6)
    with torch.no_grad():
        model.layers[0].post_attention_layernorm.weight.copy_(torch.tensor([0.1, 10.0, 1.0, 1.0]))
    gained = apply_transplant(model, 0.5, "static_projection", direction=direction, write_weights=False)
    read = gained["layers"]["0"]["classified_by"]
    assert read["safety"] == [1], read
    assert read["input_gain"]["applied"] is True
    assert "post_attention_layernorm" in read["input_gain"]["read_from"]


def test_the_gain_is_the_one_of_the_chooser_whose_rows_are_scored(monkeypatch):
    """PR #787 review round 1: a later chooser on the layer puts the rows, so it puts the gain too."""
    from ablator.edit import router

    model = model_with_experts(3, 4)
    model.layers[0].mlp.gate = nn.Linear(4, 3, bias=False)
    with torch.no_grad():
        model.layers[0].mlp.router.weight.zero_()
        model.layers[0].mlp.gate.weight.zero_()
        model.layers[0].mlp.gate.weight[0] = torch.tensor([3.0, 0.0, 0.0, 0.0])
        model.layers[0].mlp.gate.weight[1] = torch.tensor([0.0, 1.0, 0.0, 0.0])
    order = [name for name, _ in model.named_modules() if name.split(".")[-1] in ("router", "gate")]
    gains = {order[0]: torch.tensor([1.0, 1.0, 1.0, 1.0]), order[-1]: torch.tensor([0.1, 10.0, 1.0, 1.0])}
    monkeypatch.setattr(router, "router_input_gain", lambda m, name, module, hidden: (gains[name], name))
    direction = torch.tensor([1.0, 1.0, 0.0, 0.0]) / 2 ** 0.5
    read = apply_transplant(model, 0.5, "static_projection", direction=direction, write_weights=False)
    classified = read["layers"]["0"]["classified_by"]
    assert classified["input_gain"]["read_from"] == order[-1]
    # The gate sits after the router, so its rows and its gain are the ones read: under the router's flat gain
    # expert 0 would score highest.
    assert order[-1].endswith("gate")
    assert classified["safety"] == [1], classified
