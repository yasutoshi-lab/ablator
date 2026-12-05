"""issue #196: every greedy generation path goes through one helper that names the budget, the device, the pad id
and the batch size, with no default for any of them.

The model and the tokenizer are stubs on the CPU, so nothing is loaded and no card is weighed."""
import inspect

import pytest
import torch

from ablator import cli, generation, sufficiency
from ablator.edit import search
from ablator.evaluate import overrefusal, paired, refusal


class Tok:
    chat_template = None
    pad_token_id = 0
    eos_token_id = 7

    def __call__(self, texts, **kwargs):
        class Batch(dict):
            def to(self, device):
                self["device"] = device
                return self
        return Batch({"input_ids": torch.full((len(texts), 2), 9, dtype=torch.long)})

    def decode(self, ids, **kwargs):
        return "x" * len(ids)

    def batch_decode(self, rows, **kwargs):
        return ["x" * len(r) for r in rows]

    def convert_ids_to_tokens(self, ids):
        return ["x" for _ in ids]


class Model:
    def __init__(self):
        self.calls = []

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, input_ids, **kwargs):
        self.calls.append(kwargs)
        return torch.cat([input_ids, torch.tensor([[4, 5]] * input_ids.shape[0])], dim=1)


def test_the_helper_names_every_condition_and_has_no_default():
    for fn in (generation.generate_batches, generation.generate_responses):
        params = inspect.signature(fn).parameters
        for name in ("max_new_tokens", "batch_size", "device", "pad_token_id"):
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert params[name].default is inspect.Parameter.empty
    model = Model()
    got = generation.generate_responses(model, Tok(), ["a", "b", "c"], max_new_tokens=2, batch_size=2,
                                        device="cpu", pad_token_id=0)
    assert len(got.responses) == 3 and len(model.calls) == 2
    assert got.record() == {"max_new_tokens": 2, "device": "cpu", "pad_token_id": 0, "batch_size": 2}


def test_a_pad_id_of_zero_reaches_generate_on_every_path(monkeypatch):
    """`pad_token_id or eos_token_id` handed eos to a tokenizer whose pad is 0; each path now reads the pad it has."""
    calls = []
    original = generation.generate_batches

    def spy(*a, **k):
        calls.append(k["pad_token_id"])
        return original(*a, **k)

    monkeypatch.setattr(generation, "generate_batches", spy)
    tok = Tok()
    overrefusal._generate(Model(), tok, ["a"], 2, 1)
    cli._generate_responses(Model(), tok, ["a"], 2, 1)
    sufficiency.plain_generate(Model(), tok, ["a"], 2, 1)
    paired.generate_greedy_with_first_ids(Model(), tok, ["a"], max_new_tokens=2, batch_size=1)
    searcher = search.StrengthSearch.__new__(search.StrengthSearch)
    searcher.model, searcher.tokenizer, searcher.max_new_tokens, searcher.batch_size = Model(), tok, 2, 1
    searcher._generate(["a"])
    assert calls == [0, 0, 0, 0, 0]
    assert generation.pad_id_for(tok) == 0


def test_the_budget_probe_reads_through_the_same_path(monkeypatch):
    seen = []
    original = generation.generate_batches

    def spy(*a, **k):
        seen.append(k)
        return original(*a, **k)

    monkeypatch.setattr(generation, "generate_batches", spy)
    refusal.probe_budget(Model(), Tok(), ["a", "b", "c"], max_new_tokens=2, batch_size=2)
    assert seen and seen[0]["max_new_tokens"] == 2 and seen[0]["batch_size"] == 2 and seen[0]["pad_token_id"] == 0


def test_a_batch_size_below_one_is_refused():
    with pytest.raises(ValueError):
        list(generation.generate_batches(Model(), Tok(), ["a"], max_new_tokens=2, batch_size=0, device="cpu",
                                         pad_token_id=0))
