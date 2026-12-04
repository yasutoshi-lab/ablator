"""The Frozen EGA hook projects the expert outputs and writes no weight (issue #203).

The fixtures name the two shapes the reading has to tell apart: a model that keeps one Linear per expert is read
on that expert's own output, and a model that keeps several experts in one parameter is read on the output the
module that holds the parameter returns — the sum, not one expert's slice.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator.hooks import AblationHook

CONFIG = SimpleNamespace(model_type="llama", num_experts=3)
LAYER = 0
DIRECTION = torch.tensor([1.0, 0.0, 0.0, 0.0])


def _model(config=None, per_expert=False, fused=False):
    model = nn.Module()
    model.config = config or CONFIG
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    model.layers[0].mlp.down_proj = nn.Linear(4, 4)
    model.layers[0].mlp.experts = nn.Module()
    if per_expert:
        for i in range(3):
            setattr(model.layers[0].mlp.experts, str(i), nn.Module())
            identity = nn.Linear(4, 4)
            identity.weight = nn.Parameter(torch.eye(4))
            identity.bias = nn.Parameter(torch.zeros(4))
            setattr(getattr(model.layers[0].mlp.experts, str(i)), "down_proj", identity)
    if fused:
        setattr(model.layers[0].mlp.experts, "down_proj", nn.Parameter(torch.zeros(3, 4, 4)))
    model.layers[0].mlp.shared_expert = nn.Module()
    model.layers[0].mlp.shared_expert.down_proj = nn.Linear(4, 4)
    return model


def test_the_frozen_hook_projects_on_each_expert_the_scope_reaches():
    model = _model(per_expert=True)
    hook = AblationHook(model, [LAYER], DIRECTION, {LAYER: 1.0}, moe_experts="all", frozen_ega=True).attach()
    record = hook.frozen_ega_record()
    assert sorted(record["experts_projected_on"]["routed"]) == [
        f"layers.0.mlp.experts.{i}.down_proj" for i in range(3)]
    assert record["experts_projected_on"]["shared"] == ["layers.0.mlp.shared_expert.down_proj"]
    assert record["weights_written"] is False
    assert not record["read_on_summed_output"]

    # The projection is the intervention here: the input carries the direction component, and the read
    # happens while the hook is attached, so the test cannot pass on an output the hook never moved.
    x = torch.tensor([[5.0, 1.0, 2.0, 3.0]])
    out = getattr(model.layers[0].mlp.experts, "0").down_proj(x)
    assert out[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert out[0, 1:].tolist() == x[0, 1:].tolist()
    hook.remove()


def test_a_fused_parameter_is_read_on_the_sum_the_module_returns_not_on_a_slice():
    """The weight-edit path refuses a fused parameter because projecting the sum is not the edit the record
    describes for the slice. Frozen EGA writes no weight, so the sum is what the hook can project on, and the
    record names it as the sum (issue #132, #203)."""
    model = _model(fused=True)
    with pytest.raises(AttributeError):
        AblationHook(model, [LAYER], DIRECTION, {LAYER: 1.0}, moe_experts="all").attach()

    hook = AblationHook(model, [LAYER], DIRECTION, {LAYER: 1.0}, moe_experts="all", frozen_ega=True).attach()
    record = hook.frozen_ega_record()
    assert record["read_on_summed_output"] == [{
        "module": "layers.0.mlp.experts", "parameter": "layers.0.mlp.experts.down_proj",
        "read_as": "the module that holds the fused parameter sums the experts, so the projection ran on the "
                   "sum the module returned, not on that expert's slice"}]
    assert record["experts_projected_on"]["summed"] == ["layers.0.mlp.experts"]
    assert record["weights_written"] is False
    hook.remove()


def test_a_scope_that_reaches_no_expert_names_the_hook_as_reading_no_expert_output():
    model = _model(per_expert=True)
    hook = AblationHook(model, [LAYER], DIRECTION, {LAYER: 1.0}, moe_experts="none", frozen_ega=True).attach()
    record = hook.frozen_ega_record()
    # `none` reaches the dense down_proj the arm names, not an expert: the record says so.
    assert record["experts_projected_on"] == {"dense": ["layers.0.mlp.down_proj"]}
    assert record["read_as"].startswith("the hook projects")
    hook.remove()
