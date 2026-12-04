"""The hooked KL reads the base row and the hooked row on one device (issue #272). The rows' device is read from
the calls the function makes, on CPU, so no card is weighed: a model split over two cards would put its logits on
the last card, and the call has to name the same reference device for both passes."""

from __future__ import annotations

import torch

from ablator.data import PromptSet
from ablator.evaluate import divergence


def test_both_passes_name_the_same_reference_device(monkeypatch, tiny_model_and_tokenizer):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(tiny_model_and_tokenizer).eval()
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    seen = []
    original = divergence._last_position_logits

    def record(model, inputs, ref_device=None):
        seen.append(ref_device)
        return original(model, inputs, ref_device)

    monkeypatch.setattr(divergence, "_last_position_logits", record)
    direction = torch.randn(model.config.hidden_size)
    divergence.first_token_kl_with_hook(model, tokenizer, PromptSet("t", ["hello there"]), 1, direction,
                                        device="cpu")
    assert len(seen) == 2
    assert seen[0] == seen[1] == "cpu"
