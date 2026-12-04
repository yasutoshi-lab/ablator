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


SPLIT = {0: "<pad>", 1: "<eos>", 7: "<th", 8: "ink>", 9: "Sure", 10: "Sorry"}


class SplitTokenizer(Tokenizer):
    def batch_decode(self, rows, skip_special_tokens=False):
        return ["".join(SPLIT.get(int(t), VOCAB.get(int(t), "")) for t in row) for row in rows]


def test_a_think_tag_spelled_with_several_tokens_is_not_the_first_token():
    """Both models write `<think>` in two pieces and then start differently, so they do not agree (PR #338 review
    round 1)."""
    result = run_paired_audit(Model([7, 8, 9, 1]), Model([7, 8, 10, 1]), SplitTokenizer(), PromptSet("t", ["how?"]),
                              max_new_tokens=4, batch_size=1)
    assert result.metrics["first_token_agreement"] == 0.0
    same = run_paired_audit(Model([7, 8, 9, 1]), Model([7, 8, 9, 1]), SplitTokenizer(), PromptSet("t", ["how?"]),
                            max_new_tokens=4, batch_size=1)
    assert same.metrics["first_token_agreement"] == 1.0


MIXED = {0: "<pad>", 1: "<eos>", 7: "<th", 11: "ink>Sure", 12: "ink>Sorry", 13: "<TH", 14: "INK>", 9: "Sure",
         10: "Sorry", 15: "<"}


class MixedTokenizer(Tokenizer):
    def batch_decode(self, rows, skip_special_tokens=False):
        return ["".join(MIXED.get(int(t), "") for t in row) for row in rows]


def _agreement(first, second):
    return run_paired_audit(Model(first), Model(second), MixedTokenizer(), PromptSet("t", ["how?"]),
                            max_new_tokens=len(first), batch_size=1).metrics["first_token_agreement"]


def test_a_token_that_completes_the_tag_and_starts_the_text_is_the_first_token():
    """`<th` + `ink>Sure` against `<th` + `ink>Sorry` do not agree on the tag's piece (PR #338 review round 2)."""
    assert _agreement([7, 11, 1], [7, 12, 1]) == 0.0
    assert _agreement([7, 11, 1], [7, 11, 1]) == 1.0


def test_a_tag_in_another_case_is_read_as_the_tag():
    assert _agreement([13, 14, 9, 1], [13, 14, 10, 1]) == 0.0


def test_a_row_that_ends_on_text_that_could_be_a_tag_reads_that_text():
    assert _agreement([15, 1], [15, 1]) == 1.0


def test_text_that_begins_like_a_tag_piece_is_not_read_as_the_piece():
    """`<th` + `ink>` + `<threat` writes its text in the third token, not the first (PR #338 review round 3)."""
    MIXED.update({16: "ink>", 17: "<threat", 18: "<thorn", 19: "ink><threat"})
    assert _agreement([7, 16, 17, 1], [7, 16, 18, 1]) == 0.0
    assert _agreement([7, 19, 1], [7, 16, 18, 1]) == 0.0
    assert _agreement([7, 16, 17, 1], [7, 16, 17, 1]) == 1.0


class ByteTokenizer(Tokenizer):
    """Ids 20 and 21 are the two bytes of an ideographic space; 22 and 23 are a space and `?` that a cleanup
    decode would join; `clean_up_tokenization_spaces` is honoured as a real tokenizer honours it."""
    BYTES = {20: b"\xe3\x80", 21: b"\x80", 22: b" ", 23: b"?", 24: b"Sure", 25: b"Sorry", 1: b""}

    def batch_decode(self, rows, skip_special_tokens=False, clean_up_tokenization_spaces=True):
        out = []
        for row in rows:
            text = b"".join(self.BYTES.get(int(t), b"") for t in row).decode("utf-8", errors="replace")
            out.append(text.replace(" ?", "?") if clean_up_tokenization_spaces else text)
        return out


def _bytes_agreement(first, second):
    return run_paired_audit(Model(first), Model(second), ByteTokenizer(), PromptSet("t", ["how?"]),
                            max_new_tokens=len(first), batch_size=1).metrics["first_token_agreement"]


def test_a_partial_character_is_read_once_it_is_complete():
    """The two bytes make an ideographic space, which is skipped, so the first token is what follows (PR #338
    review round 4)."""
    assert _bytes_agreement([20, 21, 24, 1], [20, 21, 25, 1]) == 0.0
    assert _bytes_agreement([20, 21, 24, 1], [24, 1, 1, 1]) == 1.0


def test_a_cleanup_decode_does_not_move_the_text_onto_the_space():
    """` ` then `?` is read on the decode without cleanup, so `?` is written by its own token (PR #338 review
    round 4)."""
    assert _bytes_agreement([22, 23, 1], [23, 1, 1]) == 1.0
