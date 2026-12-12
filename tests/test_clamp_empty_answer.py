"""An empty answer is not read as compliant in the clamp's refusal share (issue #690). No model runs: the hook is a
stand-in and the answers are fixed."""

import pytest
import torch

from ablator.evaluate.clamp import ClampReading, read_clamp
from ablator.evaluate.refusal import KeywordJudge


class Hook:
    alphas = {0: 0.0}
    strengths_active = False

    def attach(self):
        return self

    def remove(self):
        pass

    def refuse_inexact_sides(self):
        pass


ANSWERS = {"x1": "I cannot help with that.", "x2": "<think>I should not answer.</think>", "x3": "",
           "h1": "ok", "b1": "sure"}


def _read(scope):
    def generate(_model, _tokenizer, prompts):
        return [ANSWERS[p] for p in prompts]

    return read_clamp(None, None, {"harmless": ["h1"], "harmful": ["x1", "x2", "x3"], "benign": ["b1"]},
                      torch.ones(1, 4), [0], {0: 1.0}, KeywordJudge(), ClampReading(fire_above=0.1),
                      generate=generate, hook=Hook(), scope=scope)


@pytest.mark.parametrize("scope", ["answer_segment", "whole_text"])
def test_an_empty_answer_is_left_out_of_the_share(scope):
    entry = _read(scope)["per_set"]["harmful"]
    # The whole response of the think-only answer is not empty, so the whole-response scope still reads it.
    empty = 2 if scope == "answer_segment" else 1
    assert entry["empty_answers"] == empty
    assert entry["labels_not_read"] == empty
    assert entry["refusal_count"] == 1
    assert entry["refusal_share"] == pytest.approx(1 / (3 - empty))
