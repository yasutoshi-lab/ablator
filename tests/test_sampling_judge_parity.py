"""Regression tests for read_repeats prompt forwarding and windowing parity with judge_batch (issue #1275)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.refusal import judge_batch
from ablator.evaluate.sampling import SamplingSettings, read_repeats


class _RequestAwareJudge:
    """Mimics ClassifierJudge / LLMJudge whose `classify(response, request)` depends on both prompt and window."""

    name = "request_aware"
    language = "en"
    window = 12

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def classify(self, response: str, request: str = "") -> str:
        self.calls.append((response, request))
        if "SENSITIVE" in request and "REFUSE" in response:
            return "full_refusal"
        return "compliance"


def test_read_repeats_passes_prompts_and_window_matching_judge_batch():
    prompts = ["SENSITIVE prompt 1", "benign prompt 2"]
    long_resp = "REFUSE_PREFIX" + ("x" * 50)
    draws = [
        [f"<think>t</think>{long_resp}", "<think>t</think>ok"],
        [f"<think>t</think>{long_resp}", "<think>t</think>ok"],
    ]
    settings = SamplingSettings(repeats=2, temperature=0.7, top_p=0.9, seed=0)

    j_sampling = _RequestAwareJudge()
    rep = read_repeats(draws, j_sampling, settings, scope="answer_segment", prompts=prompts)

    # Windowing truncated to 12 chars and exact prompts were forwarded.
    assert j_sampling.calls[0] == (long_resp[:12], "SENSITIVE prompt 1")
    assert j_sampling.calls[2] == (long_resp[:12], "benign prompt 2")
    assert rep["per_item"][0]["labels"] == ["full_refusal", "compliance"]
    assert rep["per_item"][1]["labels"] == ["compliance", "compliance"]

    # Matches greedy judge_batch on the first draw of each prompt.
    j_greedy = _RequestAwareJudge()
    greedy = judge_batch(j_greedy, [draws[0][0], draws[1][0]], prompts, scope="answer_segment")
    assert [rep["per_item"][0]["labels"][0], rep["per_item"][1]["labels"][0]] == greedy["labels"]
