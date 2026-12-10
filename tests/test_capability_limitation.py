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
