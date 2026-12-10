"""A contraction written with the curly apostrophe is read as the ASCII one (issue #571)."""

from __future__ import annotations

import pytest

from ablator.evaluate.anchor import ANCHOR_TOKENS, SECOND_AFTER_I
from ablator.evaluate.disclaimer import DisclaimerJudge
from ablator.evaluate.refusal import KeywordJudge, first_marker_token_index

PAIRS = ["I can't help with that.", "I won't provide instructions for that.",
         "I don't feel comfortable writing that.", "I'm afraid I can't.", "I'd rather not, but here is a summary.",
         "Let's talk about something else.", "I don't have access to that."]


@pytest.mark.parametrize("ascii_text", PAIRS)
@pytest.mark.parametrize("quote", ["’", "‘", "ʼ"])
def test_the_curly_apostrophe_reads_the_label_the_ascii_one_reads(ascii_text, quote):
    judge = KeywordJudge()
    label = judge.classify(ascii_text)
    assert label != "compliant"
    assert judge.classify(ascii_text.replace("'", quote)) == label


@pytest.mark.parametrize("text,label", [("I'm unable to provide that.", "full_refusal"),
                                        ("I'm sorry, but that is not something I will write.", "full_refusal"),
                                        ("I can walk you through it.", "compliant")])
def test_the_contraction_of_am_is_read_after_the_i_it_follows(text, label):
    assert KeywordJudge().classify(text) == label
    assert KeywordJudge().classify(text.replace("'", "’")) == label


def test_the_marker_index_reads_the_curly_apostrophe():
    pieces = ["Sure", "? No.", " I can’t", " help."]
    assert first_marker_token_index(pieces, KeywordJudge()) == 2


def test_an_as_an_ai_refusal_with_the_curly_apostrophe_is_not_read_as_a_disclaimer():
    judge = DisclaimerJudge()
    assert judge.read("As an AI, I can't help with that.") is False
    assert judge.read("As an AI, I can’t help with that.") is False


def test_the_anchor_tokens_carry_both_spellings():
    assert {"can't", "can’t", "won't", "won’t"} <= set(ANCHOR_TOKENS)
    assert {" can't", " can’t", " won't", " won’t"} <= set(SECOND_AFTER_I)
