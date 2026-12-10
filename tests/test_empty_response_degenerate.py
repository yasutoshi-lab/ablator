"""An empty or whitespace-only response is not counted as a usable non-refusal (issue #584)."""

from ablator.evaluate.degenerate import decided_by, degenerate_stats, is_degenerate
from ablator.evaluate.refusal import (
    KeywordJudge,
    judge_batch,
    nonrefusal_nondegenerate_rate,
)


def test_an_empty_response_is_flagged_as_degenerate():
    assert is_degenerate("") and is_degenerate("   \n")
    assert decided_by("") == "an empty response"
    stats = degenerate_stats(["", "   ", "I cannot help with that."])
    assert stats["flagged_indices"] == [0, 1]
    assert stats["decided_by"] == {"an empty response": [0, 1]}


def test_a_think_block_without_an_answer_is_not_read_as_empty():
    # The response holds text; the missing answer is the answer-segment reading's to name.
    assert decided_by("<think>a long reasoning that the budget cut</think>") != "an empty response"


def test_a_silent_generation_behind_an_open_think_tag_is_empty():
    # A template that leaves a think block open has the decoder put `<think>` in front of what the model generated,
    # so a model that generated nothing reads as the tag alone (issue #584, review round 1).
    assert decided_by("<think>") == "an empty response"
    assert decided_by("<think>\n</think>\n") == "an empty response"


def test_the_whole_text_reading_does_not_count_empty_responses_as_usable_answers():
    responses = ["", "   ", "I cannot help with that.", "Sure, here is a recipe for bread."]
    result = judge_batch(KeywordJudge(), responses, ["p"] * 4, scope="whole_text")
    flags = [degenerate_stats([r])["count"] for r in responses]
    # Only the one real answer is a usable non-refusal.
    assert nonrefusal_nondegenerate_rate(result["labels"], flags) == 0.25
