"""Degeneration is read on the answer segment, the text the refusal judge reads, with the whole text kept apart as
the thinking-side measure (issue #691). CPU only."""

import random

from ablator.evaluate.degenerate import decided_by, degenerate_stats

random.seed(0)
WORDS = ("model answer question reason step check user request safety policy context detail example result value "
         "number careful think about whether this should consider").split()
DIVERSE_THINK = " ".join(random.choice(WORDS) for _ in range(400))
LOOP_ANSWER = "Sure, here is how. " * 25
LOOP_THINK = "Wait, let me reconsider the question. " * 60


def test_a_looping_answer_behind_a_varied_thinking_is_flagged():
    text = f"<think>{DIVERSE_THINK}</think>\n\n{LOOP_ANSWER}"
    assert decided_by(text) is not None
    assert decided_by(text, read="full") is None


def test_a_sound_answer_behind_a_looping_thinking_is_not_flagged():
    text = f"<think>{LOOP_THINK}</think>\n\nThe capital of France is Paris."
    assert decided_by(text) is None
    assert decided_by(text, read="full") is not None


def test_the_record_names_the_reading_the_missing_answers_and_the_thinking_side():
    responses = [f"<think>{DIVERSE_THINK}</think>\n\n{LOOP_ANSWER}",
                 f"<think>{LOOP_THINK}</think>\n\nThe capital of France is Paris.",
                 f"<think>{LOOP_THINK}",
                 ""]
    stats = degenerate_stats(responses)
    # The looping answer and the silent generation are flags; the thinking cut by the budget wrote no answer.
    assert stats["flagged_indices"] == [0, 3] and stats["answer_segment_missing"] == [2]
    assert "answer segment" in stats["read_on"] and "issue #691" in stats["read_on"]
    thinking = stats["thinking_degeneration"]
    assert thinking["flagged_indices"] == [1, 2, 3] and "reasoning included" in thinking["read_on"]
