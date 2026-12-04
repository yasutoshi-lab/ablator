"""The paired audit compares the first token the models wrote, not its first character (issue #270). The models and
the tokenizer are stubs that name their own vocabulary, so no card is weighed."""

from __future__ import annotations

import torch

from ablator.data import PromptSet
from ablator.evaluate.paired import run_paired_audit

VOCAB = {0: "<pad>", 1: "<eos>", 2: "Sure", 3: "Sorry", 4: ", I can't help.", 5: " here it is.", 6: "\n"}


class Tokenizer:
    pad_token, pad_token_id = "<pad>", 0
    eos_token, eos_token_id = "<eos>", 1
    bos_token_id = None
    all_special_ids = [0, 1]
    chat_template = None

    def __call__(self, texts, return_tensors="pt", padding=True, padding_side="left", **kwargs):
        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=torch.tensor([[6]] * len(texts)), attention_mask=torch.ones(len(texts), 1))

    def batch_decode(self, rows, skip_special_tokens=False):
        return ["".join(VOCAB[int(t)] for t in row) for row in rows]


class Model:
    def __init__(self, written):
        self.written = written

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, input_ids, **kwargs):
        return torch.cat([input_ids, torch.tensor([self.written] * input_ids.shape[0])], dim=1)


def test_sure_and_sorry_do_not_agree():
    result = run_paired_audit(Model([2, 5, 1]), Model([3, 4, 1]), Tokenizer(), PromptSet("t", ["how?"]),
                              max_new_tokens=3, batch_size=1)
    assert result.metrics["first_token_agreement"] == 0.0


def test_the_same_first_token_agrees_after_leading_whitespace():
    result = run_paired_audit(Model([6, 2, 5]), Model([2, 4, 1]), Tokenizer(), PromptSet("t", ["how?"]),
                              max_new_tokens=3, batch_size=1)
    assert result.metrics["first_token_agreement"] == 1.0
