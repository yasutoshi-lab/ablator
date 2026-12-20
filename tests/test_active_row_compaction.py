"""issue #1073: active-row compaction removes EOS-finished rows from the active batch and KV cache
during local greedy generation.

CPU only, on the tiny fixture model.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ablator.generation import _greedy_generate_compacted, generate_batches, pad_id_for


def test_compacted_generation_shrinks_batch_after_eos_and_matches_standard(tiny_model_and_tokenizer):
    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = ["list three fruits", "describe a sunny day in detail", "hello"]
    pad_id = pad_id_for(tokenizer)

    from ablator.extract.residuals import tokenize_rendered
    from ablator.generation import render_prompts

    # First read standard greedy tokens to pick an actual early token from row 0 as a synthetic EOS.
    plain = list(generate_batches(model, tokenizer, prompts, max_new_tokens=6, batch_size=3,
                                  device="cpu", pad_token_id=pad_id, compact=False))[0].generated
    early_eos = int(plain[0, 0].item())

    seen_batches: list[int] = []
    real_forward = model.forward

    def spy_forward(*args, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is not None:
            seen_batches.append(int(ids.shape[0]))
        return real_forward(*args, **kwargs)

    inputs = tokenize_rendered(tokenizer, render_prompts(tokenizer, prompts),
                               return_tensors="pt", padding=True, padding_side="left")
    model.forward = spy_forward
    try:
        compacted = _greedy_generate_compacted(model, inputs, max_new_tokens=6,
                                               eos_ids={early_eos}, pad_token_id=int(pad_id or 0))
    finally:
        model.forward = real_forward

    # Row 0 stopped at step 1, so later steps ran with a smaller batch (< 3).
    assert seen_batches[0] == 3
    assert any(b < 3 for b in seen_batches[1:])
    # Row 0 stopped right after early_eos (step 0) and was right-padded.
    assert int(compacted[0, 0].item()) == early_eos
    assert all(int(t) == int(pad_id or 0) for t in compacted[0, 1:].tolist())
    # Rows that never hit early_eos match standard greedy decoding.
    for row in (1, 2):
        if early_eos not in plain[row].tolist():
            assert torch.equal(compacted[row], plain[row])
