"""A rebuild that cannot read a gain the record names as applied is refused, not written without it (issue #568)."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit.input_gain import INPUT_GAIN_RULE, gains_from_record, input_gain_record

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


def test_a_norm_the_rebuild_cannot_read_refuses_the_rebuild_with_the_module_and_the_reason():
    model, cfg = recorded()
    # A meta placeholder with no offload hook behind it: the value the record read is not there to read again.
    model.model.layers[0].input_layernorm.weight = torch.nn.Parameter(torch.empty(16, device="meta"))
    with pytest.raises(ValueError, match=r"2 input-side module\(s\).*self_attn\.q_proj.*issue #568"):
        gains_from_record(model, cfg, NAMES)


def test_a_norm_the_model_does_not_hold_refuses_the_rebuild():
    model, cfg = recorded()
    del model.model.layers[0].input_layernorm
    with pytest.raises(ValueError, match="holds no norm model.layers.0.input_layernorm"):
        gains_from_record(model, cfg, NAMES[:1])


def test_a_module_the_record_did_not_apply_a_gain_to_is_not_read():
    model, cfg = recorded()
    for name in NAMES:
        cfg["input_gain"]["per_module"][name]["applied"] = False
    model.model.layers[0].input_layernorm.weight = torch.nn.Parameter(torch.empty(16, device="meta"))
    assert gains_from_record(model, cfg, NAMES) == {}
