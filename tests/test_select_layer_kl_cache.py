"""issue #1074: first_token_kl_with_hook reuses cached base logits across candidate layers and select_layer
propagates batch_size.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import ablator.evaluate.divergence as div_mod
from ablator.data import PromptSet
from ablator.evaluate.divergence import first_token_kl_with_hook


def test_first_token_kl_with_hook_reuses_base_cache_and_matches_uncached(tiny_model_and_tokenizer, monkeypatch):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("g", ["list three fruits", "describe a sunny day", "hello world", "what is water"])
    torch.manual_seed(0)
    d0 = torch.randn(model.config.hidden_size)
    d1 = torch.randn(model.config.hidden_size)

    uncached_0 = first_token_kl_with_hook(model, tokenizer, prompts, 0, d0, batch_size=2)
    uncached_1 = first_token_kl_with_hook(model, tokenizer, prompts, 1, d1, batch_size=2)

    calls = 0
    real_last = div_mod._last_position_logits

    def counting_last(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_last(*args, **kwargs)

    monkeypatch.setattr(div_mod, "_last_position_logits", counting_last)
    cache: dict = {}
    cached_0 = first_token_kl_with_hook(model, tokenizer, prompts, 0, d0, batch_size=2, base_cache=cache)
    # First call: 2 base batches + 2 hooked batches = 4 forwards.
    assert calls == 4
    cached_1 = first_token_kl_with_hook(model, tokenizer, prompts, 1, d1, batch_size=2, base_cache=cache)
    # Second call reuses the 2 cached base batches -> only 2 hooked forwards (total 6, not 8).
    assert calls == 6
    assert cached_0 == uncached_0
    assert cached_1 == uncached_1
