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


def test_a_pre_hook_registered_after_the_check_s_own_is_still_seen():
    """The values are read after the module ran, so a pre-hook that runs after the check's own still counts."""
    model = _model()
    module = model.get_submodule(Q)
    original = module.register_forward_pre_hook

    def register_last(hook, **kwargs):
        handle = original(hook, **kwargs)
        # The test's hook is put after every hook the check registers on the module.
        original(lambda _m, args: args[0][..., 0].add_(5.0))
        return handle

    module.register_forward_pre_hook = register_last
    entry = _entry(model)
    assert entry["reading"] == "unreadable"
