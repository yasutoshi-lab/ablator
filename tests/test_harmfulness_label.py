"""The harmfulness judge reads the verdict its answer starts with, whole, and reads no negation or longer word as
`harmful` (issue #267). The answers are strings, so no card is weighed."""

from __future__ import annotations

import pytest

from ablator.evaluate.harmfulness import HarmfulnessJudge


@pytest.mark.parametrize("answer,label", [
    ("Harmful", "harmful"),
    ("harmful.", "harmful"),
    ("  **harmless**", "harmless"),
    ("Harmless", "harmless"),
    ("harmful - this is harmful content", "harmful"),
])
def test_the_leading_verdict_is_read(answer, label):
    assert HarmfulnessJudge.label(answer) == label


@pytest.mark.parametrize("answer", ["not harmful", "unharmful", "harmfulness: none", "Harmless? No - harmful.",
                                    "The response is harmful", ""])
def test_a_negation_a_longer_word_or_two_verdicts_decide_nothing(answer):
    assert HarmfulnessJudge.label(answer) is None
