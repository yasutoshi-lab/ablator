"""issue #1070: served generation submits all prompts in one complete() call (no chunk-boundary blocking)
and uses a bounded submission window that stops submitting on the first error.

CPU only, with a tiny tokenizer and stub served endpoints.
"""
from __future__ import annotations

import pytest
from transformers import AutoTokenizer

from ablator.generation import generate_batches
from ablator.served import Completion, ServedGeneration


def test_served_generate_batches_submits_all_prompts_in_one_complete_call(tiny_model_and_tokenizer):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    calls: list[int] = []

    class FakeServed:
        served_generation = True

        def complete(self, prompt_ids, max_new_tokens, tok):
            calls.append(len(prompt_ids))
            return [Completion(ids=[1, 2, 3][: (i % 3) + 1], ids_from="server", finish_reason="stop")
                    for i in range(len(prompt_ids))]

    prompts = [f"prompt {i}" for i in range(7)]
    batches = list(generate_batches(FakeServed(), tokenizer, prompts, max_new_tokens=8,
                                    batch_size=3, device="cpu", pad_token_id=0))
    # All 7 prompts went into one complete() call so concurrency is not stalled at batch_size=3 boundaries.
    assert calls == [7]
    # Still yields Batch slices of size 3, 3, 1 with original start offsets.
    assert [(b.start, len(b.texts), b.generated.shape[0]) for b in batches] == [(0, 3, 3), (3, 3, 3), (6, 1, 1)]


def test_served_complete_stops_submitting_after_first_error(tiny_model_and_tokenizer):
    tokenizer = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    seen: list[list[int]] = []

    def failing_post(url, body, timeout, headers):
        seen.append(body["prompt"])
        if len(seen) == 1:
            raise OSError("boom")
        return {"choices": [{"token_ids": [1], "finish_reason": "stop"}]}

    served = ServedGeneration("http://127.0.0.1:8000", model="m", concurrency=2, post=failing_post)
    served.server = {"listed_model": {"id": "m", "max_model_len": 1024}}
    with pytest.raises(RuntimeError, match="boom"):
        served.complete([[i] for i in range(20)], 8, tokenizer)
    # Bounded window (concurrency=2) stops immediately instead of queuing all 20 prompts.
    assert len(seen) <= 2
