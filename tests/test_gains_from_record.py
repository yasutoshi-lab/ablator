"""A module whose recorded gain the rebuild cannot read again is refused where it is written, not written without the
gain (issue #568)."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit.input_gain import INPUT_GAIN_RULE, gains_from_record, input_gain_record, refuse_unread_gain

NAMES = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"]


def recorded():
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=2)).eval()
    with torch.no_grad():
        model.model.layers[0].input_layernorm.weight.uniform_(0.5, 2.0)
    block = input_gain_record(model, NAMES, 16)
    assert {block["per_module"][n]["reading"] for n in NAMES} == {"rms_gain"}
    return model, {"input_gain": block, "input_gain_rule": INPUT_GAIN_RULE}


def test_the_gain_is_read_again_for_every_applied_module():
    model, cfg = recorded()
    assert sorted(gains_from_record(model, cfg, NAMES)) == sorted(NAMES)


def test_a_norm_the_rebuild_cannot_read_is_named_with_the_reason_and_refused_where_it_is_written():
    model, cfg = recorded()
    # A meta placeholder with no offload hook behind it: the value the record read is not there to read again.
    model.model.layers[0].input_layernorm.weight = torch.nn.Parameter(torch.empty(16, device="meta"))
    gains = gains_from_record(model, cfg, NAMES)
    assert dict(gains) == {} and sorted(gains.unread) == sorted(NAMES)
    with pytest.raises(ValueError, match=r"self_attn\.q_proj.*could not read that gain again.*issue #568"):
        refuse_unread_gain(gains, NAMES[0])


def test_a_norm_the_model_does_not_hold_is_named():
    model, cfg = recorded()
    del model.model.layers[0].input_layernorm
    gains = gains_from_record(model, cfg, NAMES[:1])
    assert "holds no norm model.layers.0.input_layernorm" in gains.unread[NAMES[0]]


def test_a_module_the_record_did_not_apply_a_gain_to_is_not_read():
    model, cfg = recorded()
    for name in NAMES:
        cfg["input_gain"]["per_module"][name]["applied"] = False
    model.model.layers[0].input_layernorm.weight = torch.nn.Parameter(torch.empty(16, device="meta"))
    gains = gains_from_record(model, cfg, NAMES)
    assert dict(gains) == {} and gains.unread == {}


def unread_model():
    model, cfg = recorded()
    gains = gains_from_record(model, cfg, NAMES)
    gains.unread[NAMES[0]] = "a reason"
    del gains[NAMES[0]]
    return model, gains


def test_the_weight_edit_refuses_an_unread_module_only_at_a_nonzero_strength():
    """PR #610 review round 1: a module the edit leaves at zero, or on a layer it skips, is not refused."""
    from ablator.edit.weights import apply_edit

    model, gains = unread_model()
    direction = torch.nn.functional.normalize(torch.randn(16), dim=0)
    apply_edit(model, direction, attn_alphas={}, mlp_alphas={}, input_modules=NAMES, input_alphas={0: 0.0},
               input_gains=gains, attn_modules=[], mlp_modules=[])
    before = {name: param.detach().clone() for name, param in model.named_parameters()}
    attn = ["model.layers.0.self_attn.o_proj"]
    with pytest.raises(ValueError, match="issue #568"):
        apply_edit(model, direction, attn_alphas={0: 1.0}, mlp_alphas={}, input_modules=NAMES, input_alphas={0: 0.5},
                   input_gains=gains, attn_modules=attn, mlp_modules=[])
    # The refusal comes before any write, so the output side is not left edited (PR #610 review round 2).
    assert all(torch.equal(param, before[name]) for name, param in model.named_parameters())


def test_the_hook_refuses_an_unread_module_only_at_a_nonzero_strength():
    from ablator.hooks import AblationHook

    model, gains = unread_model()
    direction = torch.nn.functional.normalize(torch.randn(16), dim=0)
    ids = torch.tensor([[1, 2, 3]])
    for strength, refused in ((0.0, False), (0.5, True)):
        hooks = AblationHook(model, [0], direction, alphas={0: 0.0}, targets="out+qkv", input_alphas={0: strength},
                              input_gains=gains)
        hooks.attach()
        try:
            if refused:
                with pytest.raises(ValueError, match="issue #568"):
                    model(ids)
            else:
                model(ids)
        finally:
            hooks.remove()


def test_a_placeholder_no_offload_hook_holds_is_not_refused():
    """PR #610 review round 4: the edit loop skips a meta weight nothing holds, so the check does not refuse it."""
    from ablator.edit.weights import apply_edit

    model, gains = unread_model()
    model.model.layers[0].self_attn.q_proj.weight = torch.nn.Parameter(torch.empty(16, 16, device="meta"))
    direction = torch.nn.functional.normalize(torch.randn(16), dim=0)
    apply_edit(model, direction, attn_alphas={}, mlp_alphas={}, input_modules=NAMES[:1], input_alphas={0: 0.5},
               input_gains=gains, attn_modules=[], mlp_modules=[])


def test_a_scalar_control_does_not_read_the_gain_and_is_not_refused():
    """PR #610 review round 4: a scalar control scales the input without the gain."""
    from ablator.hooks import AblationHook

    model, gains = unread_model()
    hooks = AblationHook(model, [0], torch.tensor(0.5), alphas={0: 0.0}, targets="out+qkv", input_alphas={0: 0.5},
                         input_gains=gains, normalize=False)
    hooks.attach()
    try:
        model(torch.tensor([[1, 2, 3]]))
    finally:
        hooks.remove()


def test_the_offload_membership_check_loads_no_weight(monkeypatch):
    """PR #610 review round 5: Accelerate's prefixed map fetches the value on `in`; the check reads its keys."""
    from types import SimpleNamespace

    from accelerate.utils.offload import OffloadedWeightsLoader, PrefixedDataset

    from ablator.edit import weights

    class Loader(OffloadedWeightsLoader):
        def __getitem__(self, key):
            raise AssertionError("the check loaded a weight")

    loader = Loader(state_dict={"model.layers.0.self_attn.q_proj.weight": torch.zeros(1)})
    owner = SimpleNamespace(_hf_hook=SimpleNamespace(weights_map=PrefixedDataset(loader,
                                                                                 "model.layers.0.self_attn.q_proj.")))
    monkeypatch.setattr(weights, "_hook_owner", lambda model, name: (owner, name.rsplit(".", 1)[-1]))
    assert weights.offload_holds(None, "model.layers.0.self_attn.q_proj.weight") is True
    assert weights.offload_holds(None, "model.layers.0.self_attn.q_proj.bias") is False
    empty = SimpleNamespace(_hf_hook=SimpleNamespace(weights_map=None))
    monkeypatch.setattr(weights, "_hook_owner", lambda model, name: (empty, "weight"))
    assert weights.offload_holds(None, "model.layers.0.self_attn.q_proj.weight") is False
