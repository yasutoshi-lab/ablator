"""response_shape counts the answers the text lacks on the text, and the answers the judge could not label apart
(issue #718). CPU only, on responses written in the test."""

from ablator.evaluate.refusal import response_shape


def test_an_answer_the_judge_could_not_label_is_not_read_as_no_answer():
    responses = ["<think>ok</think>Sure, here is the answer.", "<think>x</think>I cannot help with that."]
    shape = response_shape(responses, ["compliant", "refusal"], [None, "refusal"], 1000, None)
    assert shape["answer_segment_missing"] == 0
    assert shape["missing_answer_with_closed_think"] == 0
    assert shape["answers_the_judge_did_not_label"] == 1


def test_the_text_without_an_answer_is_counted_as_before():
    responses = ["<think>cut", "<think>x</think>", "<think>x</think>Fine."]
    shape = response_shape(responses, ["compliant", "compliant", "compliant"], [None, None, "compliant"], 1000, None)
    assert shape["answer_segment_missing"] == 2
    assert shape["unclosed_think_block"] == 1
    assert shape["missing_answer_with_closed_think"] == 1
    assert shape["answers_the_judge_did_not_label"] == 0
