"""The suite reads no host card, and a judge is not put on one the run did not name (issue #177)."""

from __future__ import annotations

import os

import pytest
import torch


def test_the_suite_sees_no_card():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert torch.cuda.device_count() == 0


def test_a_judge_with_no_placement_named_is_refused_before_anything_loads(monkeypatch):
    from ablator.evaluate import harmfulness

    loaded = []
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: loaded.append(a))
    with pytest.raises(ValueError, match="issue #177"):
        harmfulness.HarmfulnessJudge.from_hf("judge-a")
    assert loaded == []


def test_compare_arms_puts_an_unplaced_judge_where_the_base_goes():
    from scripts.compare_arms import build_parser, judge_placements

    args = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge", "judge-a",
                                      "--base-device", "cpu"])
    assert judge_placements(args) == [("judge-a", "cpu")]
    split = build_parser().parse_args(["--base", "b", "--arm", "x=p", "--asr-judge", "judge-a"])
    assert judge_placements(split) == [("judge-a", "auto")]
