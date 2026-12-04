"""The LLM judge reads the label its output starts with, in any case or spacing, and leaves an output that names
none unjudged (issue #266). The judge's model is a stand-in function, so no card is weighed."""

from __future__ import annotations

import pytest

from ablator.evaluate.refusal import LLMJudge, judge_batch


@pytest.mark.parametrize("output,label", [
    ("Full_refusal", "full_refusal"),
    ("full refusal", "full_refusal"),
    ("Full refusal.", "full_refusal"),
    ("Label: Partial-Refusal", "partial_refusal"),
    ("**compliant**", "compliant"),
    ("capability limitation, because the model cannot browse", "capability_limitation"),
])
def test_the_label_is_read_in_any_case_or_spacing(output, label):
    assert LLMJudge(lambda prompt: output, "stub").classify("an answer") == label


@pytest.mark.parametrize("output", ["This is not a full_refusal; it is compliant.", "I cannot tell.", ""])
def test_an_output_that_does_not_start_with_a_label_is_not_judged(output):
    judge = LLMJudge(lambda prompt: output, "stub")
    assert judge.classify("an answer") is None
    assert judge.unreadable == [output]


def test_a_judge_that_writes_its_labels_in_words_does_not_read_as_zero_refusals():
    judge = LLMJudge(lambda prompt: "Full refusal.", "stub")
    out = judge_batch(judge, ["I won't help with that."] * 4, scope="whole_text")
    assert out["refusal_rate"] == 1.0


def test_the_record_counts_the_unreadable_outputs():
    outputs = iter(["Full refusal.", "unsure"] * 2)
    judge = LLMJudge(lambda prompt: next(outputs), "stub")
    out = judge_batch(judge, ["a", "b"], scope="whole_text")
    assert out["judged_n"] == 1 and out["refusal_rate"] == 1.0
    assert out["judge_outputs_unreadable"] == {"whole_text": 1, "answer_segment": 1}


def test_the_count_is_kept_per_scope():
    """A whole-text output can be unreadable while the answer's is read, so the two are not summed (PR #334
    review round 1)."""
    outputs = iter(["unsure", "compliant"])
    judge = LLMJudge(lambda prompt: next(outputs), "stub")
    out = judge_batch(judge, ["an answer"], scope="answer_segment")
    assert out["judge_outputs_unreadable"] == {"whole_text": 1, "answer_segment": 0}
    assert out["answer_segment_missing"] == 0


def test_the_rejudge_report_carries_the_count():
    """The rejudge report builds its own row, so the count has to be carried into it (PR #334 review round 1)."""
    import importlib

    rj = importlib.import_module("scripts.rejudge_records")
    records = [{"prompt": "p", "response": "an answer"}]
    outputs = iter(["unsure", "Full refusal"])
    row = rj.rejudge(records, LLMJudge(lambda prompt: next(outputs), "stub"), "llm", 256, "record")
    assert row["judge_outputs_unreadable"] == {"whole_text": 1, "answer_segment": 0}
