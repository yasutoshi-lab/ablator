"""A vision-language model read through `AutoModelForCausalLM` edits its text decoder only (issue #259).

Gemma3 loads as `Gemma3ForConditionalGeneration`: the text decoder sits under `model.language_model` and a SigLIP
vision tower with its own `layers.N.self_attn.out_proj` sits beside it. The model is built here from a config on
CPU (a text decoder of 2 layers, hidden 32, and a vision tower of 2 layers, hidden 24), so no card and no
download are weighed.
"""

from types import SimpleNamespace

import pytest
import torch

transformers = pytest.importorskip("transformers")


def _tiny_gemma3_vlm():
    # The dependency range admits Transformers releases that predate Gemma 3, where these classes do not exist
    # (PR #327 review round 1).
    gemma3 = pytest.importorskip("transformers.models.gemma3")
    Gemma3Config, Gemma3ForConditionalGeneration = gemma3.Gemma3Config, gemma3.Gemma3ForConditionalGeneration
    Gemma3TextConfig = gemma3.Gemma3TextConfig
    from transformers.models.siglip.configuration_siglip import SiglipVisionConfig

    torch.manual_seed(0)
    text = Gemma3TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                            num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=8)
    vision = SiglipVisionConfig(hidden_size=24, intermediate_size=48, num_hidden_layers=2, num_attention_heads=2,
                                image_size=28, patch_size=14)
    config = Gemma3Config(text_config=text.to_dict(), vision_config=vision.to_dict(), mm_tokens_per_image=4)
    return Gemma3ForConditionalGeneration(config).eval()


def test_the_edit_reaches_no_vision_tower_module():
    from ablator.edit.weights import find_edit_modules, text_decoder_layers

    model = _tiny_gemma3_vlm()
    path, layers = text_decoder_layers(model)
    # Transformers 4.x keeps the decoder under `language_model.model.layers`, later releases under
    # `model.language_model.layers`; either is the text decoder (PR #327 review round 2).
    assert path in ("model.language_model.layers", "language_model.model.layers")
    assert len(layers) == 2
    modules = find_edit_modules(model)
    names = modules["attn"] + modules["mlp"]
    assert names, "the text decoder's o_proj and down_proj are found"
    assert all(name.startswith(f"{path}.") for name in names), names
    assert not any("vision" in name for name in names)
    assert len(modules["attn"]) == 2 and len(modules["mlp"]) == 2


def test_the_gains_and_the_edit_read_the_text_decoder():
    from ablator.edit.weights import apply_edit, find_edit_modules, resolve_gammas

    model = _tiny_gemma3_vlm()
    modules = find_edit_modules(model)
    gammas = resolve_gammas(model, modules)
    assert set(gammas["attn"]) == {0, 1} and set(gammas["mlp"]) == {0, 1}
    vision_before = {n: p.detach().clone() for n, p in model.named_parameters() if "vision" in n}
    direction = torch.randn(32)
    apply_edit(model, direction, attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 1.0, 1: 1.0},
               attn_modules=modules["attn"], mlp_modules=modules["mlp"], gammas=gammas)
    for name, before in vision_before.items():
        assert torch.equal(dict(model.named_parameters())[name], before), name


def test_a_model_with_no_layer_list_is_named_not_read():
    from ablator.edit.weights import _decoder_layer_list, text_decoder_layers

    assert text_decoder_layers(SimpleNamespace()) == (None, [])
    with pytest.raises(ValueError, match="issue #259"):
        _decoder_layer_list(SimpleNamespace())
