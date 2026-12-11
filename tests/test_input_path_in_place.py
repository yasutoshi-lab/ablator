"""A norm output changed in place before the projection reads it is not read as the norm's answer (issue #586). The
model is a random-weight one-layer Llama built here, so nothing is downloaded."""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit.input_gain import input_gain_record

Q = "model.layers.0.self_attn.q_proj"


def _model():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=2)
    return LlamaForCausalLM(cfg).eval()


def _entry(model):
    return input_gain_record(model, [Q], 16)["per_module"][Q]


def test_the_norm_s_own_answer_is_read_as_the_gain():
    entry = _entry(_model())
    assert entry["reading"] == "rms_gain" and entry["applied"] is True


@pytest.mark.parametrize("in_place", [True, False])
def test_a_change_between_the_norm_and_the_projection_is_refused(in_place):
    model = _model()

    def changed_in_place(_module, args):
        args[0][..., 0].add_(5.0)

    def changed_into_a_new_tensor(_module, args):
        y = args[0].clone()
        y[..., 0] += 5.0
        return (y,)

    model.get_submodule(Q).register_forward_pre_hook(changed_in_place if in_place else changed_into_a_new_tensor)
    entry = _entry(model)
    assert entry["reading"] == "unreadable" and entry["applied"] is False
    if in_place:
        assert "changed in place" in entry["path_read_as"]


@pytest.mark.parametrize("prepend", [True, False])
def test_a_hook_in_either_order_is_seen(prepend):
    """The input is read at the call to the module's own forward, after every pre-hook whatever its place in the
    order, so a hook put first or last is read the same way (issue #586, review round 1)."""
    model = _model()
    module = model.get_submodule(Q)
    module.register_forward_pre_hook(lambda _m, args: None)
    module.register_forward_pre_hook(lambda _m, args: args[0][..., 0].add_(5.0), prepend=prepend)
    assert _entry(model)["reading"] == "unreadable"


def test_an_equal_copy_is_not_the_norm_s_tensor():
    """A hook that hands the projection a copy with the same values is not a direct path: the object the forward was
    called with is the one compared (issue #586, review round 1)."""
    model = _model()
    model.get_submodule(Q).register_forward_pre_hook(lambda _m, args: (args[0].clone(),))
    entry = _entry(model)
    assert entry["reading"] == "unreadable"
    assert "not the tensor" in entry["path_read_as"]


def test_a_projection_that_changes_its_input_after_reading_it_is_still_direct():
    """The values are read when the forward is called, so what the projection does to its own argument afterwards is
    not read as a change on the path (issue #586, review round 1)."""
    model = _model()
    module = model.get_submodule(Q)
    linear_forward = module.forward

    def forward_that_changes_its_input(x):
        y = linear_forward(x)
        x.mul_(0.0)
        return y

    module.forward = forward_that_changes_its_input
    entry = _entry(model)
    assert entry["reading"] == "rms_gain" and entry["applied"] is True
    # The module's own forward is put back after the check.
    assert module.forward is forward_that_changes_its_input


def test_two_names_for_one_module_leave_the_model_as_it_was():
    """Two names that resolve to one module put two wrappers on it, and both are taken off (issue #586, review round
    2)."""
    model = _model()
    attn = model.model.layers[0].self_attn
    attn.q_alias = attn.q_proj
    before = attn.q_proj.__dict__.get("forward")
    input_gain_record(model, [Q, "model.layers.0.self_attn.q_alias"], 16)
    assert attn.q_proj.__dict__.get("forward") is before is None


def test_an_activation_moved_to_another_device_is_named_and_does_not_stop_the_check():
    """A copy on another device between the norm and the projection is not the norm's tensor, and its values are not
    compared across devices (issue #586, review round 3). The other device is `meta`, so no card is needed."""
    model = _model()
    seen = {}

    def moved(_m, args):
        seen["moved"] = True
        return (args[0].to("meta"),)

    module = model.get_submodule(Q)
    module.register_forward_pre_hook(moved)
    # The projection answers on the CPU whatever device its input is on, so the forward runs to the end and the two
    # sides are compared.
    module.forward = lambda x: torch.zeros(*x.shape[:-1], module.out_features)
    entry = _entry(model)
    assert seen.get("moved")
    assert "not the tensor" in entry["path_read_as"]
    assert entry["reading"] == "unreadable" and entry["applied"] is False


def test_a_path_whose_values_are_meta_is_named_as_not_read():
    """A tensor on `meta` holds no values, so the comparison is not read: the path is named as not read rather than
    stopping the check (issue #586, review round 4)."""
    model = _model()
    norm = model.model.layers[0].input_layernorm
    # In the probe's forward (a batch of positions) the norm answers a meta tensor and the projection reads it as it
    # is, answering on the CPU so the forward ends. The gain is still read on the norm's own answer to a vector.
    norm_forward = norm.forward
    norm.forward = lambda x: torch.empty(x.shape, device="meta") if x.dim() == 3 else norm_forward(x)
    attn = model.model.layers[0].self_attn
    def answers_on_the_cpu(proj):
        return lambda x: torch.zeros(*x.shape[:-1], proj.out_features)

    for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
        proj.forward = answers_on_the_cpu(proj)
    entry = _entry(model)
    assert entry["applied"] is False
    assert "holds no values" in entry["path_read_as"]
