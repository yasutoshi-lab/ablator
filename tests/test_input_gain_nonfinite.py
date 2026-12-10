"""A gain with a NaN or an infinity is refused wherever the entry sits (issue #569)."""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from ablator.edit.input_gain import (
    classify_input_path_from_names,
    condition_refusal,
    gain_condition,
    input_gain_record,
)

NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("values", [[1.0, NAN, 2.0], [NAN, 1.0, 2.0], [1.0, 2.0, NAN], [1.0, INF], [-INF, 1.0]])
def test_a_nonfinite_entry_is_refused_wherever_it_sits(values):
    gain = torch.tensor(values)
    condition, smallest = gain_condition(gain)
    assert condition == INF
    assert "not finite" in condition_refusal(gain, "test")


def test_a_finite_gain_is_read_as_before():
    assert gain_condition(torch.tensor([1.0, -2.0])) == (2.0, 1.0)
    assert condition_refusal(torch.tensor([1.0, 2.0]), "test") is None


def test_a_norm_with_a_nan_entry_is_refused_on_both_paths():
    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=2)).eval()
    with torch.no_grad():
        model.model.layers[0].input_layernorm.weight[1] = NAN
    name = "model.layers.0.self_attn.q_proj"
    module = input_gain_record(model, [name], 16)["per_module"][name]
    assert module["reading"] == "unreadable" and module["applied"] is False
    assert "not finite" in module["read_as"]
    weight = model.model.layers[0].input_layernorm.weight.detach().to(torch.bfloat16)
    shard = classify_input_path_from_names("llama", "model.layers.0", "input_layernorm", weight, 16, "table", "held")
    assert shard["reading"] == "unreadable" and shard["applied"] is False
    assert "not finite" in shard["read_as"]
