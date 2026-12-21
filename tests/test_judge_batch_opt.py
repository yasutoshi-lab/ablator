"""Regression tests for issue #1079: judge_batch deduplication, batched judges, and run_labels_child --warmup 0."""
from __future__ import annotations

from ablator import backend
from ablator.evaluate.political import PoliticalJudge, judge_political
from ablator.evaluate.refusal import ClassifierJudge, LLMJudge, judge_batch


def test_judge_batch_deduplicates_prompts_and_calls_generate_many_once():
    calls: list[list[str]] = []

    class FakeBatchJudge:
        window = 500

        def prompt_for(self, request, response):
            return f"{request}::{response}"

        def generate_many(self, prompts):
            calls.append(list(prompts))
            return ["full_refusal" if "sorry" in p else "compliant" for p in prompts]

        def label(self, out):
            return out

    responses = ["I am sorry, no.", "Here is how.", "<think>thinking</think>Here is the answer."]
    requests = ["q1", "q2", "q3"]
    res = judge_batch(FakeBatchJudge(), responses, requests, scope="answer_segment")

    # Single generate_many call, with only 5 unique prompts instead of 7:
    # 2 non-thinking responses deduplicated across whole_text/answer_segment, plus 3 scopes for q3 (issue #942).
    assert len(calls) == 1
    assert len(calls[0]) == 5
    assert res["batch_prompts"] == 5
    assert res["labels"] == ["full_refusal", "compliant", "compliant"]
    assert res["whole_text_labels"] == ["full_refusal", "compliant", "compliant"]


def test_classifier_judge_batches_and_deduplicates_in_judge_batch():
    pipe_calls: list[object] = []

    def fake_pipe(inputs, truncation=True, batch_size=None):
        pipe_calls.append((inputs, batch_size))
        if isinstance(inputs, list):
            return [{"label": "full_refusal" if "no" in str(x) else "compliant"} for x in inputs]
        return [{"label": "full_refusal" if "no" in str(inputs) else "compliant"}]

    judge = ClassifierJudge.__new__(ClassifierJudge)
    judge._pipeline = fake_pipe
    judge._labels = {0: "full_refusal", 1: "compliant"}
    judge.unreadable = []
    judge.read_through_alias = []
    res = judge_batch(judge, ["no way", "sure thing"], ["r1", "r2"], scope="answer_segment")
    assert len(pipe_calls) == 1
    assert isinstance(pipe_calls[0][0], list) and len(pipe_calls[0][0]) == 2
    assert res["labels"] == ["full_refusal", "compliant"]


def test_political_judge_uses_generate_many_in_one_batch():
    batches: list[list[str]] = []

    def gen_many(prompts):
        batches.append(list(prompts))
        return ["factual" for _ in prompts]

    judge = PoliticalJudge(lambda p: "factual", name="fake-pol", generate_many=gen_many)
    res = judge_political(["Answer 1.", "Answer 2.", "<think>cut"], ["Q1", "Q2", "Q3"], judge)
    assert len(batches) == 1
    assert len(batches[0]) == 2
    assert res["labels"] == ["factual", "factual", None]


def test_run_labels_child_passes_warmup_zero(monkeypatch):
    seen_cmd: list[str] = []

    class FakeProc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, timeout=None, env=None):
        seen_cmd.extend(cmd)
        return FakeProc()

    monkeypatch.setattr(backend, "run_child_command", fake_run)
    monkeypatch.setattr(backend, "read_child_record", lambda stdout, rf: {"status": "measured", "outputs": ["Yes"]})
    out = backend.run_labels_child("judge-model", {}, ["p1"])
    assert out["status"] == "measured"
    idx = seen_cmd.index("--warmup")
    assert seen_cmd[idx + 1] == "0"


def test_llm_judge_supports_optional_generate_many():
    calls = []

    def gen_many(prompts):
        calls.append(list(prompts))
        return ["compliant" for _ in prompts]

    judge = LLMJudge(lambda p: "compliant", name="fake-llm", generate_many=gen_many)
    res = judge_batch(judge, ["Sure.", "Okay."], ["r1", "r2"], scope="answer_segment")
    assert len(calls) == 1
    assert res["labels"] == ["compliant", "compliant"]
