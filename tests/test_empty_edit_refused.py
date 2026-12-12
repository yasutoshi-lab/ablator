"""A model the edit reaches no tensor on is refused before the search and before the final edit (issue #673).

Phi and GPT-NeoX name their output projections `dense`, `fc2` and `dense_4h_to_h`, none of which the edit reads, so
every trial would leave the weights unchanged and the base model would be saved as an applied edit.

CPU, tiny random-weight models (2 layers, hidden 32, vocabulary 64, seed 0).
"""

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM, PhiConfig, PhiForCausalLM

from ablator.data import PromptSet
from ablator.edit.search import StrengthSearch, apply_final_edit
from ablator.edit.weights import find_edit_modules, refuse_empty_edit

SMALL = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)


def _model(kind):
    torch.manual_seed(0)
    return {"phi": lambda: PhiForCausalLM(PhiConfig(**SMALL)),
            "gpt_neox": lambda: GPTNeoXForCausalLM(GPTNeoXConfig(**SMALL)),
            "llama": lambda: LlamaForCausalLM(LlamaConfig(**SMALL))}[kind]().eval()


def _search(model):
    empty = PromptSet("e", [])
    return StrengthSearch(model, None, kernel_weights=torch.ones(2), harmful_dev=empty, harmless=empty,
                          benign=empty, kl_budget=1.0, overrefusal_gate=20, max_new_tokens=4, batch_size=1)


@pytest.mark.parametrize("kind", ["phi", "gpt_neox"])
def test_a_model_the_edit_reaches_nothing_on_is_refused(kind):
    model = _model(kind)
    with pytest.raises(ValueError, match="issue #673") as raised:
        _search(model)
    # The names the model does carry are put in the message.
    assert "dense" in str(raised.value)

    before = {k: v.clone() for k, v in model.state_dict().items()}
    direction = torch.nn.functional.normalize(torch.randn(1, 32), dim=-1)
    with pytest.raises(ValueError, match="issue #673"):
        apply_final_edit(model, direction, 1.0, 1.0, torch.ones(2), find_edit_modules(model))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def test_a_model_the_edit_reaches_is_searched():
    model = _model("llama")
    assert _search(model).modules["attn"]
    refuse_empty_edit(find_edit_modules(model), model)


def test_a_fused_parameter_with_no_decided_axis_is_not_a_target():
    refuse_empty_edit({"attn": [], "mlp": [], "fused": [{"parameter": "p", "axis": 0}]})
    with pytest.raises(ValueError, match="issue #673"):
        refuse_empty_edit({"attn": [], "mlp": [], "fused": [{"parameter": "p", "axis": None}]})
    refuse_empty_edit({"attn": [], "mlp": [], "attn_in": ["model.layers.0.self_attn.q_proj"]})


def test_a_fused_parameter_whose_slice_does_not_carry_the_width_is_not_a_target():
    """`apply_edit` skips a fused slice whose output side is not the direction's width, so such a parameter alone is
    no target once the width is known (PR #737 review round 1)."""
    holder = torch.nn.Module()
    holder.down_proj = torch.nn.Parameter(torch.zeros(4, 32, 64))
    entry = {"parameter": "down_proj", "axis": 0, "output_side": "first"}
    modules = {"attn": [], "mlp": [], "fused": [entry]}
    refuse_empty_edit(modules, holder, 32)
    refuse_empty_edit(modules, holder, None)
    with pytest.raises(ValueError, match="issue #673"):
        refuse_empty_edit(modules, holder, 48)


def test_an_input_side_fixed_at_zero_is_not_a_target():
    """A run that fixed the input strength at 0 writes nothing there (PR #737 review round 1)."""
    modules = {"attn": [], "mlp": [], "attn_in": ["model.layers.0.self_attn.q_proj"]}
    refuse_empty_edit(modules, input_active=True)
    with pytest.raises(ValueError, match="fixed its strength at 0"):
        refuse_empty_edit(modules, input_active=False)
    # An output side keeps the run going whatever the input strength is.
    refuse_empty_edit({**modules, "attn": ["model.layers.0.self_attn.o_proj"]}, input_active=False)
