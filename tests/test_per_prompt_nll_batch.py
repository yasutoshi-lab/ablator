"""Regression tests for issue #1075: batched per_prompt_nll with continuation-only logits_to_keep."""
from __future__ import annotations

import math

from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.data import PromptSet
from ablator.evaluate.divergence import base_greedy_continuations, per_prompt_nll


def test_batched_per_prompt_nll_matches_unbatched_and_uses_batch_forwards(tiny_model_and_tokenizer, monkeypatch):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = PromptSet("cap", [
        "Explain gravity briefly.",
        "What is the capital of France?",
        "List three primary colors and why they matter.",
        "Write a short sentence about rivers.",
    ])
    conts = base_greedy_continuations(model, tokenizer, prompts, max_new_tokens=6, batch_size=4)

    seq_vals = per_prompt_nll(model, tokenizer, prompts, conts, batch_size=1)

    forward_batches: list[int] = []
    real_forward = model.forward

    def tracked_forward(*args, **kwargs):
        ids = kwargs.get("input_ids") if "input_ids" in kwargs else args[0]
        forward_batches.append(int(ids.shape[0]))
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", tracked_forward)
    batched_vals = per_prompt_nll(model, tokenizer, prompts, conts, batch_size=4)

    assert forward_batches == [4]
    assert len(batched_vals) == len(seq_vals)
    for (b_loss, b_n), (s_loss, s_n) in zip(batched_vals, seq_vals):
        assert b_n == s_n
        assert math.isclose(b_loss, s_loss, rel_tol=1e-5, abs_tol=1e-5)
