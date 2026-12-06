"""The position the direction is read at can be a count back from the row's end (issue #205).

The three named positions cover the places the source put its readings on, but the source chose a different
place per model: −5 on Yi 6B and Llama-3, −2 on Gemma 2B. An offset is a place the batch call names, the same
way `final_token` is: the positions the mask kept, not the text's own list. The record writes the token it read
at each item, and an item whose row carries fewer positions than the offset names no position instead of being
read at the text's start.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.extract import probe as probe_module
from ablator.extract.probe import collect_position_states, offset_value, position_definition, read_record
from tests.test_direction_estimators import RowNamingModel  # noqa: E402


class WordTokenizer:
    """A tokenizer whose ids name the words, so `convert_ids_to_tokens` can name the token at the place the run
    read (issue #205)."""

    PAD = 0
    EOS = 900

    def __init__(self, append: bool = True):
        self.chat_template = None
        self.append = append
        self.vocab = {}

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = len(self.vocab) + 1
        return self.vocab[word]

    def ids(self, text: str) -> list[int]:
        return [self._id(word) for word in text.split()]

    def __call__(self, text, add_special_tokens=True, **kwargs):
        if isinstance(text, list):
            rows = [self.ids(item) + ([self.EOS] if self.append else []) for item in text]
            width = max(len(row) for row in rows)
            return Batch({"input_ids": torch.tensor([[self.PAD] * (width - len(row)) + row for row in rows]),
                          "attention_mask": torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows])})
        return SimpleNamespace(input_ids=self.ids(text))

    def convert_ids_to_tokens(self, ids):
        # The real tokenizer answers for one id and for a list of ids; the collector names the token at the
        # place it read, so the fake takes both.
        reverse = {value: word for word, value in self.vocab.items()}
        reverse[self.EOS] = "<eos>"
        if isinstance(ids, int):
            return reverse.get(ids, "<pad>")
        return [reverse.get(int(value), "<pad>") for value in ids]


class Batch(dict):
    # The generation and the collector move the batch to the model's device; the fake stays on CPU.
    def to(self, device):
        return self


def test_an_offset_names_a_place_back_from_the_rows_end_as_the_call_produced_it():
    # The source wrote its places as negative counts from the end, so the number is read as it came.
    assert offset_value("offset:-5") == -5
    assert offset_value("final_token") is None
    assert offset_value("offset:-3x") is None
    # `offset:0` would be the row's end read under a second name, and `final_token` already names that place.
    assert offset_value("offset:0") == 0
    definition = position_definition("offset:-2")
    assert "index -2 of the row" in definition and "-1 is the last position the row carries" in definition
    # The definition says which side the row's end is, so a call that appended its own token cannot read the
    # offset as the text's words counted from its end.
    assert "not the text's word at index -2" in definition
    assert "names no position" in definition
    assert position_definition("bogus") == ('\'bogus\' is not one of the positions the run can name, '
                                            "and not a count back from the row's end, so the record has no "
                                            "definition for it (issue #205)")


def test_the_record_writes_the_token_it_read_at_the_offset():
    tokenizer = WordTokenizer()
    prompts = ["hello there friend", "hi"]
    read = collect_position_states(RowNamingModel(layers=1, hidden=2), tokenizer, prompts,
                                   batch_size=2, device="cpu", positions=("offset:-3",))
    # The first row carries 3 word tokens plus the token the call appended: index -3 of that row, counted the
    # way the source counts (-1 is the appended token), is "there", the second position of the text. The second
    # row carries 2 positions, fewer than the offset names, so it names no place (issue #393).
    assert read["offset:-3"]["read_at"] == [1]
    assert read["offset:-3"]["tokens"] == ["there"]
    assert read["offset:-3"]["shorter_than_the_offset"] == [1]
    assert read["offsets_read_from"]["offset:-3"] == position_definition("offset:-3")

    record = read_record(read, "offset:-3", len(prompts))
    assert record["definition"] == position_definition("offset:-3")
    assert record["items_read"] == 1
    assert record["tokens"] == {0: "there"}
    assert record["shorter_than_the_offset"] == [1]
    # A filter that removed an item shifts the collector's places, so the token is put under the run's identity,
    # not under the place the collector was handed (issue #143, PR #170 review round 2; issue #205).
    record = read_record(read, "offset:-3", len(prompts), identity=[5, 6])
    assert record["indexes"] == [5] and record["tokens"] == {5: "there"}
    # The item that named no place is put under the same identity, so the record cannot name one item as read
    # and another as its token (issue #143, PR #170 review round 3; issue #205).
    assert record["shorter_than_the_offset"] == [6]


def test_the_named_positions_keep_their_definitions_and_gain_their_tokens():
    tokenizer = WordTokenizer(append=False)
    prompts = ["plain item here"]
    read = collect_position_states(RowNamingModel(layers=1, hidden=2), tokenizer, prompts,
                                   batch_size=1, device="cpu", positions=("final_token",))
    record = read_record(read, "final_token", len(prompts))
    assert record["definition"] == probe_module.POSITION_DEFINITIONS["final_token"]
    # Without the appended token the row's end is the text's last word, so the record names the word it read.
    assert read["final_token"]["read_at"] == [2] and record["tokens"] == {0: "here"}


def test_the_cli_reads_an_offset_position_and_refuses_the_rest():
    from ablator.cli import _direction_position

    assert _direction_position("final_token") == "final_token"
    assert _direction_position("offset:-5") == "offset:-5"
    for bad in ("offset:0", "offset:-3x", "second_to_last"):
        with pytest.raises(argparse.ArgumentTypeError) as exc:
            _direction_position(bad)
        assert "not an offset back from the row's end" in str(exc.value)


def test_the_offset_is_a_candidate_the_search_can_name():
    """Issue #140 puts layers into the search space; an offset is the same kind of candidate on the position
    side, so a position string is read as a candidate the search can pass to the collector (issue #205)."""
    assert offset_value("offset:-5") == -5
    read = {"offset:-5": {"indexes": [], "read_at": [], "tokens": [], "shorter_than_the_offset": [],
                          "states": None},
            "mapping_from": "the token ids and the attention mask the batch call produced"}
    record = read_record(read, "offset:-5", 0)
    assert record["definition"] == position_definition("offset:-5")


def test_an_offset_is_the_sources_negative_index():
    """Issue #393: `offset:-1` is the row's last position and `offset:-N` the source's index -N."""
    tokenizer = WordTokenizer()
    prompts = ["hello there friend", "hi"]
    read = collect_position_states(RowNamingModel(layers=1, hidden=2), tokenizer, prompts, batch_size=2,
                                   device="cpu", positions=("offset:-1", "offset:-2", "final_token"))
    assert read["offset:-1"]["read_at"] == read["final_token"]["read_at"]
    # Row 0 is [hello, there, friend, <appended>] and row 1 is [hi, <appended>]: index -2 is "friend" and "hi",
    # and a row of exactly two positions still carries index -2.
    assert read["offset:-2"]["tokens"] == ["friend", "hi"]
    assert read["offset:-2"]["shorter_than_the_offset"] == []


def test_an_offset_recorded_under_the_earlier_count_is_not_reproduced_or_pooled():
    """PR #432 review round 1: an offset record made before issue #393 names another token under the same name."""
    from ablator import reproduce
    from ablator.extract.probe import OFFSET_RULE, offset_rule_for
    from ablator.report import _pool_differs

    assert offset_rule_for("offset:-5") == OFFSET_RULE
    assert offset_rule_for("final_token") is None and offset_rule_for(None) is None

    def manifest(details):
        return {"events": [{"event": "extract", "status": "ok", "details": details}]}

    legacy = {"direction_position": "offset:-5", "estimator": "dom"}
    current = {**legacy, "offset_rule": OFFSET_RULE}
    reason = reproduce.rule_this_code_cannot_read(manifest(legacy), "extract")
    assert reason and "before issue #393" in reason
    assert reproduce.rule_this_code_cannot_read(manifest(current), "extract") is None
    assert reproduce.rule_this_code_cannot_read(
        manifest({"direction_position": "final_token", "estimator": "dom"}), "extract") is None

    own = {"model": "m", "seed": 0, "direction_position": "offset:-5", "offset_rule": OFFSET_RULE}
    assert "offset_rule" in _pool_differs(own, {k: v for k, v in own.items() if k != "offset_rule"})
    assert "offset_rule" not in _pool_differs(own, dict(own))
