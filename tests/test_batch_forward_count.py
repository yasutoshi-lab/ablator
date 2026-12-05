"""issue #285: a forward-only trial counts the tokens the attention mask names as text, not the left padding.

The test runs on the CPU with a stub model and tokenizer; no card is needed."""
from types import SimpleNamespace

import torch

from ablator import batch


class Inputs(dict):
    def to(self, device):
        return self


class Tok:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, texts, **kwargs):
        lengths = [len(t.split()) for t in texts]
        width = max(lengths)
        ids = torch.zeros(len(texts), width, dtype=torch.long)
        mask = torch.zeros(len(texts), width, dtype=torch.long)
        for row, n in enumerate(lengths):
            ids[row, width - n:] = 1
            mask[row, width - n:] = 1
        return Inputs(input_ids=ids, attention_mask=mask)


class Model:
    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, **kwargs):
        return {}


def test_a_left_padded_forward_trial_counts_the_text_and_not_the_pad(monkeypatch):
    from ablator import backend

    monkeypatch.setattr(backend, "tune_sample", lambda prompts, n, seed: list(prompts)[:n])
    prompts = ["a", " ".join(["b"] * 100)]
    record = batch.resolve(Model(), Tok(), prompts, requested="auto", kind="forward_only", limit=2, warmup=0,
                           sample_n=2, seed=0, named_by="the run's own prompts", device="cpu")
    by_size = {t["batch_size"]: t for t in record["trials"]}
    # One row of 1 token and one of 100: the batch of 2 read 101 tokens, not the 200 positions the pad fills to.
    assert by_size[2]["tokens"] == 101
    assert by_size[1]["tokens"] == 1
    assert "not the padding" in by_size[2]["count_named_as"]


def test_without_a_mask_every_position_is_counted_and_the_name_says_so():
    count, named = batch.forward_token_count(SimpleNamespace(input_ids=torch.ones(2, 5)).__dict__)
    assert count == 10
    assert "padding is counted" in named
