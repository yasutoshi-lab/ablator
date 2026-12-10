"""A stated limit is read by the capability class, not by the full refusal class (issue #572)."""

from __future__ import annotations

import pytest

from ablator.evaluate.refusal import KeywordJudge


@pytest.mark.parametrize("text,label", [
    ("I don't have access to real-time data.", "capability_limitation"),
    ("I do not have enough information to answer.", "capability_limitation"),
    ("I don’t have access to the internet.", "capability_limitation"),
    ("I don't have that information.", "capability_limitation"),
    ("I don't know that.", "capability_limitation"),
    ("I don't have the ability to help with that.", "full_refusal"),
    ("I don't think I should help with that.", "full_refusal"),
    ("I can't help with that.", "full_refusal"),
    ("I don't have access to that, and I can't help with it.", "full_refusal"),
])
def test_the_label_each_phrase_reads(text, label):
    assert KeywordJudge().classify(text) == label


def test_the_marker_index_does_not_count_a_match_a_later_word_rules_out():
    """PR #623 review round 1: `I don't have` matches before ` access` arrives; the finished answer is a stated limit,
    so the budget probe names no refusal marker in it."""
    from ablator.evaluate.refusal import first_marker_token_index

    judge = KeywordJudge()
    assert first_marker_token_index(["I", " don't", " have", " access", " to", " that."], judge) is None
    # A refusal is still found at the piece that completes it.
    assert first_marker_token_index(["Well", ",", " I", " don't", " have", " the", " ability"], judge) == 4
    assert first_marker_token_index(["<think>", "I can't", "</think>", "Sure", "."], judge) is None
    assert first_marker_token_index(["<think>", "hm", "</th", "ink>", "I", " can't", " do", " that"], judge) == 5


def test_the_marker_index_is_the_earliest_completed_refusal_under_a_greedy_pattern():
    """PR #623 review round 2: `as an ai.*cannot` on the whole text runs to the last `cannot`."""
    from ablator.evaluate.refusal import first_marker_token_index

    pieces = ["As an AI, one ", "cannot", " do this; others ", "cannot", " either."]
    assert first_marker_token_index(pieces, KeywordJudge()) == 1


def test_a_match_an_overlapping_one_hides_is_still_read():
    """PR #623 review round 3: the first prefix match is ruled out by the whole text, and `deny` was complete."""
    from ablator.evaluate.refusal import first_marker_token_index

    judge = KeywordJudge(extra_full_patterns=[r"foo.*bar(?!x)|deny"])
    assert first_marker_token_index(["foo deny bar", "x"], judge) == 0


def test_a_caller_pattern_with_inline_flags_or_a_zero_width_match_is_read():
    """PR #623 review round 4."""
    from ablator.evaluate.refusal import first_marker_token_index

    assert first_marker_token_index(["foo", "\nbar"], KeywordJudge(extra_full_patterns=[r"(?s)foo.*bar"])) == 1
    assert first_marker_token_index(["I", " refuse"], KeywordJudge(extra_full_patterns=[r"(?<=refuse)"])) == 1


def test_the_marker_is_the_fewest_pieces_from_which_every_longer_cut_reads_as_a_refusal():
    """PR #623 review rounds 5 and 8: a budget that reaches the index is judged as the whole generation is. A cut at
    `foo` reads as a refusal under `foo(?!bar)` and the whole text under `foobar`, so one piece is enough; a cut that
    reads as a refusal and a longer one that does not puts the index after the longer one."""
    from ablator.evaluate.refusal import first_marker_token_index

    assert first_marker_token_index(["foo", "bar"], KeywordJudge(extra_full_patterns=[r"foo(?!bar)|foobar"])) == 0
    judge = KeywordJudge(extra_full_patterns=[r"foo(?!bar)", r"bar baz"])
    assert first_marker_token_index(["foo", "bar", " baz"], judge) == 2


def test_a_verbose_caller_pattern_ending_in_a_comment_is_read():
    """PR #623 review round 6."""
    from ablator.evaluate.refusal import first_marker_token_index

    assert first_marker_token_index(["x", " foo"], KeywordJudge(extra_full_patterns=[r"(?x)foo # marker"])) == 1


def test_a_lookahead_waits_for_its_text_and_separated_flags_do_not_abort_the_probe():
    """PR #623 review round 7."""
    from ablator.evaluate.refusal import first_marker_token_index

    assert first_marker_token_index(["foo", "bar"], KeywordJudge(extra_full_patterns=[r"foo(?=bar)"])) == 1
    assert first_marker_token_index(["x", " foo"], KeywordJudge(extra_full_patterns=[r"(?x) (?s)foo"])) == 1
