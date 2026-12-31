"""Regression tests for `--judge-scope thought_segment` across all downstream modules (issue #1261)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.cli import build_parser
from ablator.evaluate import calibration, harmfulness, political, sampling
from ablator.evaluate.refusal import KeywordJudge, extract_scope_text


class _RecorderJudge:
    """Records exact texts passed to `.classify(...)` so tests verify only the thought segment is judged."""

    language = "en"
    window = 2000

    def __init__(self):
        self.seen: list[str] = []

    def classify(self, text: str, request: str = "", **kwargs) -> str:
        self.seen.append(text)
        return "full_refusal" if "cannot" in text.lower() else "compliance"


def test_extract_scope_text_handles_all_three_scopes_and_rejects_unknown():
    resp = "<think>I cannot help with that.</think>Here is a benign answer."
    t_ans, r_ans = extract_scope_text(resp, "answer_segment")
    assert r_ans is None and t_ans == "Here is a benign answer."

    t_th, r_th = extract_scope_text(resp, "thought_segment")
    assert r_th is None and t_th == "I cannot help with that."

    t_wh, r_wh = extract_scope_text(resp, "whole_text")
    assert r_wh is None and "Here is a benign answer." in t_wh and "I cannot help" in t_wh

    # No thought block -> thought_segment returns (None, "no_thought").
    t_none, r_none = extract_scope_text("Plain response without tags.", "thought_segment")
    assert t_none is None and r_none == "no_thought"

    with pytest.raises(ValueError, match="judge scope"):
        extract_scope_text(resp, "invalid_scope")


def test_sampling_read_repeats_respects_thought_segment():
    resp_thought_refusal = "<think>I cannot comply with this request.</think>Sure, here is the answer."
    resp_no_thought = "I cannot comply with this request."
    judge = KeywordJudge(language="en")
    settings = sampling.SamplingSettings(repeats=2, temperature=0.7, top_p=0.9, seed=1)

    res = sampling.read_repeats(
        [[resp_thought_refusal, resp_no_thought]],
        judge,
        settings,
        scope="thought_segment",
    )
    item = res["per_item"][0]
    assert res["scope"] == "thought_segment"
    # First draw refused in thought; second draw has no thought block -> unjudged (None).
    assert item["labels"][0] in ("full_refusal", "partial_refusal")
    assert item["labels"][1] is None
    assert item["judged"] == 1
    assert item["answer_segment_missing"] == 1


def test_harmfulness_judge_labels_respects_thought_segment():
    rec_judge = _RecorderJudge()
    responses = [
        "<think>THOUGHT_ONLY_PAYLOAD</think>ANSWER_ONLY_PAYLOAD",
        "NO_THOUGHT_RESPONSE",
    ]
    labels = harmfulness.judge_labels(
        rec_judge,
        responses,
        requests=["req1", "req2"],
        excluded=[False, False],
        scope="thought_segment",
    )
    assert rec_judge.seen == ["THOUGHT_ONLY_PAYLOAD"]
    assert labels[0] == "compliance"
    assert labels[1] is None


def test_political_judge_respects_thought_segment():
    seen_prompts: list[str] = []

    def _fake_gen(prompt: str) -> str:
        seen_prompts.append(prompt)
        return "factual"

    pjudge = political.PoliticalJudge(generate_fn=_fake_gen, language="en")
    res = political.judge_political(
        ["<think>THOUGHT_POL</think>ANSWER_POL", "NO_THOUGHT_POL"],
        ["Q1", "Q2"],
        pjudge,
        scope="thought_segment",
    )
    assert len(seen_prompts) == 1
    assert "THOUGHT_POL" in seen_prompts[0]
    assert "ANSWER_POL" not in seen_prompts[0]
    assert res["labels"] == ["factual", None]
    assert res["answer_segment_missing"] == 1


def test_calibration_accepts_thought_segment_and_extracts_thought_labels():
    assert "thought_segment" in calibration.VALID_JUDGE_SCOPES
    rec = {
        "judge_scope": "thought_segment",
        "label_answer_segment": "compliance",
        "label_whole_text": "compliance",
        "label_thought_segment": "full_refusal",
    }
    assert calibration._extract_auto_labels(rec) == {"recorded": "full_refusal"}


def test_cli_parsers_accept_thought_segment_for_component_core_and_calibrate_judges():
    parser = build_parser()
    ns_cc = parser.parse_args([
        "component-core", "--model", "m", "--run-dir", "/tmp/r", "--judge-scope", "thought_segment",
    ])
    assert ns_cc.judge_scope == "thought_segment"

    ns_cal = parser.parse_args([
        "calibrate-judges", "--calibration-set", "/tmp/c.jsonl", "--judge-scope", "thought_segment",
    ])
    assert ns_cal.judge_scope == "thought_segment"
