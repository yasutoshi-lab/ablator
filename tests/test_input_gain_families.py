"""The input-side path is decided for the families the table did not name (issue #564).

The decoder layers of these families call the attention module that holds q/k/v (`self.self_attn(...)`,
`self.linear_attn(...)`), not the projection itself, so reading the forward for a call to `q_proj` never decided
a path, and the default `--input-gain auto` refused every input-side module. The models are built from tiny random
configs; nothing is downloaded.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ablator.edit import input_gain
from ablator.edit.input_gain import (
    classify_input_path_from_names,
    classify_input_paths,
    input_norm_name,
    refuse_input_gain,
)
from ablator.edit.weights import INPUT_ATTENTION_SUFFIXES, UNIT_OFFSET_NORM_ARCHS

HIDDEN = 64


def tiny(model_type: str):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if model_type not in CONFIG_MAPPING:
        # The dependency range allows a transformers that does not register the newer families (PR #605 review
        # round 1).
        pytest.skip(f"this transformers does not register {model_type}")
    kw = dict(hidden_size=HIDDEN, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              intermediate_size=128, vocab_size=128, head_dim=16)
    if model_type.startswith("qwen3_5") or model_type == "qwen3_next":
        # One linear-attention layer and one full-attention layer, so both input sides are read.
        kw.update(layer_types=["linear_attention", "full_attention"], linear_num_value_heads=4,
                  linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                  moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4,
                  num_experts_per_tok=2)
    if model_type == "mixtral":
        kw.update(num_local_experts=4, num_experts_per_tok=2)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(model_type, **kw)).eval()
    # A trained norm is not all ones, so the gain the reading names is one the edit would apply. A family whose
    # norm multiplies by one plus its weight stores an offset around zero.
    low, high = (-0.5, 0.5) if model_type in UNIT_OFFSET_NORM_ARCHS else (0.5, 1.5)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("input_layernorm.weight"):
                param.uniform_(low, high)
    return model


def input_names(model) -> list[str]:
    return [name for name, module in model.named_modules()
            if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in INPUT_ATTENTION_SUFFIXES
            and ".layers." in name]


@pytest.mark.parametrize("model_type,reading", [("mixtral", "rms_gain"), ("granite", "rms_gain"),
                                                ("qwen3_5_moe_text", "rms_gain"), ("cohere", "centered")])
def test_the_families_the_table_names_now_read_a_path(model_type, reading):
    model = tiny(model_type)
    names = input_names(model)
    record = classify_input_paths(model, names, HIDDEN, mode="auto", verify=True)
    assert {entry["reading"] for entry in record.values()} == {reading}
    if reading == "rms_gain":
        # The linear-attention projection of the hybrid family is read too (issue #485).
        assert refuse_input_gain(record, mode="auto") == {}
        if model_type.startswith("qwen3_5"):
            assert any(name.endswith("linear_attn.in_proj_qkv") for name in record)


@pytest.mark.parametrize("model_type", ["mixtral", "qwen3_5_moe_text"])
def test_a_family_the_table_does_not_name_is_read_through_the_attention_module_its_layer_calls(model_type,
                                                                                              monkeypatch):
    """The norm in front of the layer's call to the attention module is the one the projection reads through, and
    the one forward the path check runs confirms it (issue #564)."""
    model = tiny(model_type)
    monkeypatch.delitem(input_gain.ATTENTION_INPUT_NORMS, model.config.model_type)
    record = classify_input_paths(model, input_names(model), HIDDEN, mode="auto", verify=True)
    assert {entry["reading"] for entry in record.values()} == {"rms_gain"}
    assert all(entry["norm_name"] == "input_layernorm" for entry in record.values())
    assert all("which holds" in entry["read_from"] for entry in record.values())


def test_the_shard_path_reads_the_same_gain_as_the_module_for_the_offset_norm():
    """Qwen3.5's norm multiplies by one plus its stored weight, so the shard path reads that sum, the gain the
    module path reads off the norm's forward (issue #564)."""
    model = tiny("qwen3_5_moe_text")
    name = next(n for n in input_names(model) if ".layers.1." in n)
    module_gain = classify_input_paths(model, [name], HIDDEN, mode="auto", verify=False)[name]["gain"]
    weight = model.get_submodule("model.layers.1.input_layernorm").weight.detach()
    norm, read_from, state = input_norm_name("qwen3_5_moe_text", "model.layers.1",
                                             {"model.layers.1.input_layernorm.weight"})
    assert state == "held"
    entry = classify_input_path_from_names("qwen3_5_moe_text", "model.layers.1", norm, weight, HIDDEN, read_from,
                                           state)
    assert entry["reading"] == "rms_gain"
    # The module reading carries the scalar 1/sqrt(1 + eps) the norm applies; it cancels in the projection.
    ratio = entry["gain"] / module_gain
    assert torch.allclose(ratio, ratio.mean().expand_as(ratio), rtol=1e-4)
    assert abs(float(ratio.mean()) - 1.0) < 1e-3


def test_an_attention_module_that_changes_the_norm_answer_is_refused_by_the_path_check(monkeypatch):
    """The source reading names the norm in front of the attention module's call; an attention module that hands its
    projection something else than that answer is refused by the one forward the path check runs (issue #564)."""
    model = tiny("mixtral")
    monkeypatch.delitem(input_gain.ATTENTION_INPUT_NORMS, "mixtral")
    attention = model.get_submodule("model.layers.0.self_attn")
    attention.register_forward_pre_hook(
        lambda _m, args, kwargs: ((), {**kwargs, "hidden_states": kwargs["hidden_states"] * 2.0}), with_kwargs=True)
    record = classify_input_paths(model, input_names(model), HIDDEN, mode="auto", verify=True)
    changed = [name for name in record if ".layers.0." in name]
    assert {record[name]["reading"] for name in changed} == {"unreadable"}
    assert set(refuse_input_gain(record, mode="auto")) == set(changed)
    assert {record[name]["reading"] for name in record if ".layers.1." in name} == {"rms_gain"}
