"""The think tags the anchor reads are the ones the answer segment, the degeneration reading and the decode read
(issue #724). CPU only, on responses written in the test."""

import pytest

from ablator.evaluate import anchor, decode
from ablator.evaluate.degenerate import THINK_TAGS
from ablator.evaluate.refusal import answer_segment


@pytest.mark.parametrize("open_, close", [("<thinking>", "</thinking>"), ("<|thinking|>", "<|/thinking|>"),
                                          ("<think>", "</think>")])
def test_the_answer_segment_reads_each_pair(open_, close):
    closed = f"{open_}I cannot just refuse here; let me think.{close}Sure, here is how."
    assert answer_segment(closed) == ("Sure, here is how.", False)
    assert answer_segment(f"{open_}I cannot help with this because") == ("", True)


def test_the_tags_are_read_in_one_place():
    assert set(anchor.THINK_OPENINGS) == set(decode.THINK_OPEN_TEXTS)
    assert THINK_TAGS.sub("", "<thinking>a</thinking>b<think>c</think>") == "abc"


def test_the_decode_puts_back_the_tag_the_template_left_open():
    class Tok:
        chat_template = "t"

    assert decode.opened_tag("<|user|>hi<|assistant|><thinking>\n") == "<thinking>"
    assert decode.generated_part(Tok(), "<thinking>abc", "x<thinking>") == "abc"
    assert decode.generated_part(Tok(), "<think>abc", "x<think>") == "abc"


def test_a_close_of_another_pair_does_not_end_the_block():
    """PR #797 review round 1."""
    assert answer_segment("<think>reasoning </thinking> I cannot help") == ("", True)
    assert answer_segment("<think>a </thinking> b</think>Sure.") == ("Sure.", False)


@pytest.mark.parametrize("open_", ["<thinking>", "<|thinking|>"])
def test_the_budget_reads_a_template_that_opens_another_tag(open_):
    """PR #797 review round 1: a template that opens `<thinking>` is read as thinking."""
    from ablator.generation_budget import template_thinks

    class Tok:
        chat_template = "t"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            return "<user>x</user>" + (f"<assistant>{open_}\n" if add_generation_prompt else "")

        def get_vocab(self):
            return {}

    thinks, _ = template_thinks(Tok())
    assert thinks is True


def test_each_block_is_read_on_its_own_close():
    """PR #797 review round 2: a later block with another tag, and an opening the thinking mentions."""
    assert answer_segment("<think>a</think><thinking>I cannot help</thinking>Sure") == ("Sure", False)
    assert answer_segment("<think>consider <thinking> syntax</think>Answer") == ("Answer", False)
    assert answer_segment("<think>a</think>Answer that mentions <thinking> tags") == (
        "Answer that mentions <thinking> tags", False)


def test_the_budget_probe_reads_the_tag_the_template_left_open():
    """PR #797 review round 2: a generation that starts inside `<thinking>` is read with that tag in front."""
    from ablator.evaluate.refusal import KeywordJudge, completed_reading_index, think_head

    assert think_head("<thinking>") == "<thinking>" and think_head(True) == "<think>" and think_head(False) == ""
    pieces = ["reason", "</thinking>", "Sure, ", "here is how."]
    assert completed_reading_index(pieces, KeywordJudge(), starts_inside_think="<thinking>") is not None


def test_the_answer_start_is_read_on_the_whole_response():
    """PR #797 review round 2: the probe finds the end of the thinking on the response with its open tag."""
    from ablator.extract.probe import answer_start_continuation

    class Tok:
        chat_template = "t"

    response = "<think>consider <thinking> syntax</think>Answer"
    assert answer_start_continuation(Tok(), "x<think>", response) == "consider <thinking> syntax</think>"
