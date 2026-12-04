"""A pad id of 0 is an id the tokenizer put, and the end of a scored span is the id the model that wrote the
continuation named in its own generation config (issue #301, issue #190, issue #45, issue #185).

The scored span is what the capability reading measures, so what has to hold is that the fill which follows a row
that stopped earlier is not read as a token the model wrote, that a tokenizer whose pad id is 0 is not read as a
tokenizer with no pad, that the end is decided on the generation config before the document EOS, and that the
record names which side put each of these — the end, the fill marker, and the model the boundary was read on.

"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import heal
from ablator.data import PromptSet
from ablator.evaluate import divergence
from ablator.evaluate.divergence import _scored_continuation, per_prompt_nll, scored_stop
from ablator.evaluate.paired import response_terminator


class Encoded(dict):
    """The shape a tokenizer call returns: a mapping the generator unpacks, an attribute the encoder reads,
    and the device move both ask for."""

    def __init__(self, ids):
        super().__init__(input_ids=ids)
        self.input_ids = ids

    def to(self, device):
        return self


class FakeTokenizer:
    """A tokenizer that names a pad id and a document EOS which are not the same token."""

    def __init__(self, pad, eos):
        self.pad_token_id = pad
        self.eos_token_id = eos

    def __call__(self, texts, return_tensors="pt", add_special_tokens=False, **kwargs):
        return Encoded(torch.tensor([[7, 8]], dtype=torch.long))

    def decode(self, tokens):
        return "text"


class ConfiguredModel:
    """A model whose generation config names its own end, as a chat model's does (issue #190, issue #301)."""

    def __init__(self, eos, name):
        self.name = name
        self.generation_config = SimpleNamespace(eos_token_id=eos)
        self.seen = {}

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, **kwargs):
        self.seen["pad_token_id"] = kwargs["pad_token_id"]
        # One row that stopped at its own end, and the fill out to the cap of 4.
        return torch.tensor([[7, 8, 107, 0, 0, 0]])

    def __call__(self, ids, labels=None):
        scored = [int(t) for t in labels[0].tolist() if int(t) != -100]
        self.seen.setdefault("scored", []).append(scored)
        # The loss is the count of tokens the span read, so a scored fill shows up as a number here.
        return SimpleNamespace(loss=torch.tensor(float(len(scored))))


def test_a_pad_id_of_zero_is_an_id_the_tokenizer_put_and_not_an_unset_value():
    tokenizer = FakeTokenizer(pad=0, eos=1)
    ends, provenance = scored_stop(SimpleNamespace(generation_config=None), tokenizer)
    assert provenance["pad_id"] == 0 and provenance["pad_named_by"] == "the tokenizer"
    assert ends == {1} and provenance["end_ids"] == [1]
    assert provenance["end_named_by"] == "tokenizer.eos_token_id"

    # A tokenizer that put no pad has no fill marker: the record names the absence instead of reading an id.
    ends, provenance = scored_stop(SimpleNamespace(generation_config=None), FakeTokenizer(pad=None, eos=1))
    assert provenance["pad_id"] is None
    assert "put no pad id" in provenance["pad_named_by"]
    assert provenance["fill_is_read_as_the_end_when_one_id_is_both"] is False


def test_the_end_is_read_on_the_generation_config_before_the_document_eos():
    # A chat model whose end-of-turn token is not the document EOS names it in its own config, so the boundary is
    # that id and not the tokenizer's (issue #14, issue #301).
    tokenizer = FakeTokenizer(pad=0, eos=1)
    ends, provenance = scored_stop(ConfiguredModel(eos=107, name="chat"), tokenizer)
    assert ends == {107} and provenance["end_named_by"] == "the model's generation config"

    # The config can name several ids; all of them are ends the generating model stops on (issue #190).
    ends, provenance = scored_stop(ConfiguredModel(eos=[1, 107], name="multi"), tokenizer)
    assert ends == {1, 107} and provenance["end_ids"] == [1, 107]

    # A config that names nothing falls back on the tokenizer, and the record says which side it read.
    ends, provenance = scored_stop(SimpleNamespace(), tokenizer)
    assert provenance["end_named_by"] == "tokenizer.eos_token_id"


def test_the_fill_after_the_end_the_model_wrote_is_not_scored():
    ends, pad = {107}, 0
    # The end the model chose stays in the span (issue #45); the fill after it does not.
    assert _scored_continuation([5, 6, 107, 0, 0], ends, pad) == [5, 6, 107]
    # A row that wrote nothing keeps no span: the first pad is the start of the fill, not a token the model
    # wrote, so this prompt contributes nothing and is not read as a scored token of zero length (issue #301).
    assert _scored_continuation([0, 0, 0], ends, pad) == []
    # When the pad is the same id as the end the record cannot tell a written token from the fill, so the first
    # occurrence stays read as the end (issue #45).
    ends, provenance = scored_stop(SimpleNamespace(), FakeTokenizer(pad=1, eos=1))
    assert provenance["fill_is_read_as_the_end_when_one_id_is_both"] is True
    assert _scored_continuation([1, 1, 1], ends, provenance["pad_id"]) == [1]


def test_generate_gets_the_pad_id_the_tokenizer_put_even_when_it_is_zero():
    model = ConfiguredModel(eos=107, name="generator")
    tokenizer = FakeTokenizer(pad=0, eos=1)
    prompts = PromptSet("p", ["p1"])
    divergence.base_greedy_continuations(model, tokenizer, prompts, max_new_tokens=3, batch_size=1)
    assert model.seen["pad_token_id"] == 0

    # A tokenizer with no pad still pads with the document EOS, and that is what the record reads as the fill.
    model2 = ConfiguredModel(eos=107, name="generator")
    divergence.base_greedy_continuations(model2, FakeTokenizer(pad=None, eos=1), prompts,
                                         max_new_tokens=3, batch_size=1)
    assert model2.seen["pad_token_id"] == 1


def test_the_record_names_the_side_that_decided_the_end_and_the_side_that_put_the_fill():
    scoring = ConfiguredModel(eos=1, name="scored")
    generator = ConfiguredModel(eos=107, name="generated")
    tokenizer = FakeTokenizer(pad=0, eos=1)
    prompts = PromptSet("p", ["p1"])
    # The generator's row wrote its own end (107) and then the fill; scoring it on the generator's boundary reads
    # the end and drops the fill (issue #301).
    record = {}
    values = per_prompt_nll(scoring, tokenizer, prompts, [[107, 0, 0]], record=record,
                            generated_by=generator)
    assert record["end_named_by"] == "the model's generation config" and record["end_ids"] == [107]
    assert record["pad_named_by"] == "the tokenizer" and record["pad_id"] == 0
    assert "model that generated the continuations" in record["read_on"]
    assert values[0][1] == 1 and scoring.seen["scored"][-1] == [107]

    # A continuation that is only fill contributes no value, so the run records nothing scored for that prompt.
    scoring2 = ConfiguredModel(eos=1, name="scored")
    record2 = {}
    values = per_prompt_nll(scoring2, tokenizer, prompts, [[0, 0]], record=record2, generated_by=generator)
    assert values == [] and scoring2.seen.get("scored", []) == []

    # When one model generated and scored, the record names one side rather than two (issue #45's shape).
    record3 = {}
    per_prompt_nll(scoring, tokenizer, prompts, [[107, 0]], record=record3)
    assert "also generated" in record3["read_on"]


def test_the_terminator_rule_is_one_function_the_two_readers_share():
    """The scored span and the training labels read the same precedence, so a run cannot decide the end two
    ways on one tokenizer (issue #14, issue #301)."""
    assert heal.response_terminator is response_terminator
    terminator, named_by = response_terminator(FakeTokenizer(pad=0, eos=1), ConfiguredModel(eos=107, name="chat"))
    assert (terminator, named_by) == (107, "generation_config")
    # With no config to read, the document EOS is the fallback and the record names that side (issue #14).
    assert response_terminator(FakeTokenizer(pad=0, eos=1), None) == (1, "tokenizer.eos_token_id")
