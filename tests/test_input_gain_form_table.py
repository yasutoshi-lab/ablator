"""The shard path's form table reads each family's input norm as the module path does (issue #567).

The module path runs the norm and reads its form; the shard path holds no module and reads the form from
`ATTENTION_INPUT_NORM_FORMS`. A family the table names wrongly gets the gain formula written on the shard path for a
norm the module path refuses. The models are tiny random configs; nothing is downloaded.
"""

from __future__ import annotations

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ablator.edit.input_gain import classify_input_path_from_names, classify_input_paths, input_norm_name

HIDDEN = 64
FAMILIES = ["llama", "mistral", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "qwen3_5_moe_text", "gemma",
            "gemma2", "gemma3_text", "granite", "gpt_oss", "cohere", "starcoder2", "exaone4", "olmo2"]


def tiny(model_type: str):
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if model_type not in CONFIG_MAPPING:
        pytest.skip(f"this transformers does not register {model_type}")
    kw = dict(hidden_size=HIDDEN, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
              intermediate_size=128, vocab_size=128, head_dim=16)
    if model_type.startswith("qwen3_5"):
        kw.update(layer_types=["linear_attention", "full_attention"], linear_num_value_heads=4,
                  linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                  moe_intermediate_size=32, shared_expert_intermediate_size=32, num_experts=4,
                  num_experts_per_tok=2)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(model_type, **kw)).eval()
    with torch.no_grad():
        # A trained norm is not its initial value, so the gain the two paths read is not a constant.
        for name, param in model.named_parameters():
            if name.endswith("input_layernorm.weight"):
                param.add_(torch.rand_like(param) * 0.3)
    return model


@pytest.mark.parametrize("model_type", FAMILIES)
def test_the_shard_path_reads_the_form_the_module_path_reads(model_type):
    model = tiny(model_type)
    family = model.config.model_type
    layer = "model.layers.1"
    name = f"{layer}.self_attn.q_proj"
    module = classify_input_paths(model, [name], HIDDEN, mode="auto", verify=True)[name]
    held = {param for param, _ in model.named_parameters()}
    norm, read_from, state = input_norm_name(family, layer, held)
    weight = model.get_submodule(f"{layer}.{norm}").weight.detach().to(torch.bfloat16) if norm else None
    shard = classify_input_path_from_names(family, layer, norm, weight, HIDDEN, read_from, state)
    assert shard["reading"] == module["reading"], (module.get("read_as"), shard.get("read_as"))
    assert shard["applied"] == module["applied"]
    if module["reading"] == "rms_gain":
        # The module reading carries the scalar 1/sqrt(1 + eps) and the shard path reads the bf16 weight, so the two
        # gains agree up to one constant factor and bf16 rounding.
        ratio = shard["gain"] / module["gain"]
        assert float(ratio.max() - ratio.min()) < 2e-2


def test_starcoder2_is_refused_on_the_shard_path_as_a_norm_that_subtracts_the_mean():
    model = tiny("starcoder2")
    assert isinstance(model.model.layers[0].input_layernorm, torch.nn.LayerNorm)
    weight = model.model.layers[0].input_layernorm.weight.detach().to(torch.bfloat16)
    norm, read_from, state = input_norm_name("starcoder2", "model.layers.0", {"model.layers.0.input_layernorm.weight"})
    entry = classify_input_path_from_names("starcoder2", "model.layers.0", norm, weight, HIDDEN, read_from, state)
    assert entry["reading"] == "centered" and entry["applied"] is False
