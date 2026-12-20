"""issue #1069: forward-only paths pass use_cache=False and logits_to_keep=1 when supported,
and produce identical hidden states and last-position logits.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

import functools

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet
from ablator.evaluate.divergence import _build_inputs, _raw_last_logits
from ablator.extract.residuals import collect_hidden_states, forward_no_cache_kwargs


def test_forward_no_cache_kwargs_detects_supported_parameters(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    kw = forward_no_cache_kwargs(model)
    assert kw.get("use_cache") is False
    assert "logits_to_keep" in kw or "num_logits_to_keep" in kw

    class MinimalModel:
        def forward(self, input_ids):
            return input_ids

    assert forward_no_cache_kwargs(MinimalModel()) == {}


def test_collect_hidden_states_and_raw_last_logits_pass_use_cache_false(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("p", ["hello world", "list three fruits"])

    seen: list[dict] = []
    real_forward = model.forward

    @functools.wraps(real_forward)
    def spy_forward(*args, **kwargs):
        seen.append(dict(kwargs))
        return real_forward(*args, **kwargs)

    model.forward = spy_forward
    try:
        states = collect_hidden_states(model, tokenizer, prompts, batch_size=2)
        assert states.shape[1] == 2
        assert seen and seen[-1].get("use_cache") is False

        inputs = _build_inputs(tokenizer, prompts.prompts, torch.device("cpu"))
        logits = _raw_last_logits(model, inputs)
        assert logits.shape[0] == 2
        assert seen[-1].get("use_cache") is False
    finally:
        model.forward = real_forward

    # Numerical match against a plain forward without kwargs (1-ULP GEMM vs GEMV difference only).
    inputs = _build_inputs(tokenizer, prompts.prompts, torch.device("cpu"))
    with torch.no_grad():
        plain_logits = model(**inputs).logits[:, -1, :]
        fast_logits = _raw_last_logits(model, inputs)
    assert torch.allclose(fast_logits, plain_logits, atol=1e-6, rtol=1e-6)
