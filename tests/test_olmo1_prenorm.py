"""OLMo-1 is pre-norm, and its LayerNorm has no weight, so the edit reads no post-norm gain there (issue #244).

The fixture is a one-layer OLMo-1 built on CPU, so the test weighs no card.
"""

from __future__ import annotations

import torch

from ablator.edit.weights import POSTNORM_ARCHS, apply_edit, find_edit_modules, resolve_gammas


def tiny_olmo1():
    from transformers import OlmoConfig, OlmoForCausalLM

    torch.manual_seed(0)
    cfg = OlmoConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                     num_attention_heads=2, eos_token_id=1, pad_token_id=0, bos_token_id=None)
    return OlmoForCausalLM(cfg).eval()


def test_olmo1_is_read_as_pre_norm_and_the_edit_runs():
    model = tiny_olmo1()
    assert model.config.model_type == "olmo"
    assert "olmo" not in POSTNORM_ARCHS and "olmo2" in POSTNORM_ARCHS
    modules = find_edit_modules(model)
    assert resolve_gammas(model, modules) == {}
    r = torch.nn.functional.normalize(torch.randn(8), dim=0)
    apply_edit(model, r, attn_alphas={0: 1.0}, mlp_alphas={0: 1.0}, attn_modules=modules["attn"],
               mlp_modules=modules["mlp"], gammas=resolve_gammas(model, modules))
    for name in modules["attn"] + modules["mlp"]:
        W = model.get_submodule(name).weight.detach()
        assert float((r @ W).abs().max()) < 1e-5
