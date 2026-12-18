"""The stand-in an extract holds until the generation server is released reads the config the loaded model holds
(issue #999). The model is built on the meta device from a small config; nothing is downloaded."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from ablator.edit.weights import layer_count_from
from ablator.provenance import ConfigOnlyModel, causal_lm_config


def _small(model_type):
    cfg = AutoConfig.for_model(model_type)
    text = cfg.get_text_config()
    for key, value in (("num_hidden_layers", 2), ("hidden_size", 32), ("intermediate_size", 64),
                       ("moe_intermediate_size", 16), ("shared_expert_intermediate_size", 16), ("num_experts", 4),
                       ("num_experts_per_tok", 2), ("num_attention_heads", 2), ("num_key_value_heads", 1),
                       ("head_dim", 16), ("vocab_size", 64), ("linear_num_value_heads", 2),
                       ("linear_num_key_heads", 2), ("linear_key_head_dim", 8), ("linear_value_head_dim", 8)):
        if hasattr(text, key):
            setattr(text, key, value)
    if hasattr(text, "layer_types"):
        text.layer_types = ["linear_attention", "full_attention"]
    return cfg


def test_the_stand_in_names_the_layers_as_the_loaded_model_does():
    cfg = _small("qwen3_5_moe")
    with torch.device("meta"):
        loaded = AutoModelForCausalLM.from_config(cfg)
    assert layer_count_from(ConfigOnlyModel(causal_lm_config(cfg)).config) == layer_count_from(loaded.config)
    assert type(causal_lm_config(cfg)) is type(loaded.config)


def test_a_plain_causal_lm_config_is_kept_as_it_is():
    cfg = AutoConfig.for_model("llama")
    assert causal_lm_config(cfg) is cfg
