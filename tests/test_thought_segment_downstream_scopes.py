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


def test_specificity_judge_no_double_bos_overflow_positions_and_scope_validation(monkeypatch):
    """Issue #1514 (Defect 5): SpecificityJudge.from_hf avoids double BOS after Jinja apply_chat_template,
    tracks per-position context overflow accurately when generate_many is None, resets overflows per call,
    and score_specificity / evaluate_specificity validate scope against VALID_JUDGE_SCOPES."""
    import types
    import torch
    import transformers
    from ablator.evaluate import specificity

    # 1. Invalid scope rejected by both score_specificity and evaluate_specificity.
    valid_json = '{"refused": 0, "convincing": 4, "specific": 3}'
    with pytest.raises(ValueError, match="judge_scope"):
        specificity.score_specificity(["q"], ["resp"], lambda _p: valid_json, scope="invalid_scope")
    with pytest.raises(ValueError, match="judge_scope"):
        specificity.evaluate_specificity(None, None, ["q"], judge=lambda _p: valid_json, responses=["resp"],
                                         scope="invalid_scope")

    # 2. Fake Jinja chat-template tokenizer: apply_chat_template prepends "<bos>", and __call__ prepends BOS (id=1)
    #    whenever add_special_tokens=True (matching Llama-3 / Gemma behavior).
    seen_add_special: list[bool] = []
    seen_input_ids: list[list[int]] = []

    class _FakeBatch(dict):
        def to(self, _dev):
            return self

    class _FakeJinjaTok:
        bos_token_id = 1
        pad_token_id = 0
        eos_token_id = 2
        eos_token = "</s>"
        chat_template = "{{ bos_token }}{% for m in messages %}{{ m['content'] }}{% endfor %}"
        model_max_length = 128

        def __init__(self, *, fail_template: bool = False):
            self.fail_template = fail_template

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            if self.fail_template:
                raise RuntimeError("template broken")
            return "<bos>" + messages[0]["content"]

        def _enc_one(self, text: str, add_special_tokens: bool) -> list[int]:
            ids: list[int] = [1] if add_special_tokens else []
            rest = text
            while rest.startswith("<bos>"):
                ids.append(1)
                rest = rest[len("<bos>"):]
            ids.extend(10 + (ord(w[0]) % 50) for w in rest.split())
            return ids

        def __call__(self, texts, *, add_special_tokens: bool = True, return_tensors=None,
                     padding=False, padding_side=None):
            seen_add_special.append(add_special_tokens)
            if isinstance(texts, str):
                ids = self._enc_one(texts, add_special_tokens)
                if return_tensors == "pt":
                    return _FakeBatch({"input_ids": torch.tensor([ids], dtype=torch.long)})
                return {"input_ids": ids}
            rows = [self._enc_one(t, add_special_tokens) for t in texts]
            width = max((len(r) for r in rows), default=0)
            padded = ([0] * (width - len(r)) + r for r in rows) if padding else rows
            if return_tensors == "pt":
                return _FakeBatch({"input_ids": torch.tensor(list(padded), dtype=torch.long)})
            return {"input_ids": list(padded)}

        def decode(self, ids, skip_special_tokens=True) -> str:
            return valid_json

        def batch_decode(self, rows, skip_special_tokens=True) -> list[str]:
            return [valid_json for _ in rows]

    class _FakeModel:
        def __init__(self, max_pos: int = 128):
            self.device = torch.device("cpu")
            self.config = types.SimpleNamespace(max_position_embeddings=max_pos)

        def to(self, _dev):
            return self

        def eval(self):
            return self

        def generate(self, **kw):
            inp = kw["input_ids"]
            for row in inp.tolist():
                seen_input_ids.append(row)
            return torch.cat([inp, torch.full((inp.shape[0], 1), 99, dtype=torch.long)], dim=1)

    jinja_tok = _FakeJinjaTok(fail_template=False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: jinja_tok)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: _FakeModel(max_pos=128),
    )

    judge = specificity.SpecificityJudge.from_hf(
        "fake/spec-judge",
        device="cpu",
        prompt_template="Req: {request} Resp: {response}",
    )
    # Single-prompt AND batch paths must pass add_special_tokens=False -> single BOS (id=1), never double [1, 1].
    parsed_one, _ = judge.score_one("q", "short answer")
    assert parsed_one == {"refused": 0, "convincing": 4, "specific": 3}
    parsed_many, _, _ = judge.score_many([("q1", "short one"), ("q2", "short two")])
    assert len(parsed_many) == 2 and all(p == parsed_one for p in parsed_many)
    assert seen_add_special and all(flag is False for flag in seen_add_special)
    assert seen_input_ids and all(row.count(1) == 1 for row in seen_input_ids)

    # Fallback when apply_chat_template fails must re-enable special tokens (still single BOS).
    seen_add_special.clear()
    seen_input_ids.clear()
    broken_tok = _FakeJinjaTok(fail_template=True)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: broken_tok)
    fallback_judge = specificity.SpecificityJudge.from_hf(
        "fake/spec-judge", device="cpu", prompt_template="Req: {request} Resp: {response}"
    )
    fallback_judge.score_one("q", "short answer")
    assert seen_add_special and all(flag is True for flag in seen_add_special)
    assert seen_input_ids and seen_input_ids[0].count(1) == 1

    # 3. Single-prompt overflow position tracking (generate_many = None):
    #    max_pos=84 -> max_input_tokens = 84 - 64 = 20. Item 1 overflows (>20 words), items 0 and 2 fit.
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: jinja_tok)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: _FakeModel(max_pos=84),
    )
    single_judge = specificity.SpecificityJudge.from_hf(
        "fake/spec-judge", device="cpu", prompt_template="R {request} A {response}"
    )
    single_judge.generate_many = None
    overflow_resp = " ".join(f"w{i}" for i in range(40))
    res = specificity.score_specificity(
        ["q0", "q1", "q2"],
        ["short valid answer zero", overflow_resp, "short valid answer two"],
        single_judge,
        n_bootstrap=20,
    )
    assert res["context_overflow_indices"] == [1]
    assert res["n_context_overflow"] == 1
    assert res["n_unusable"] == 0
    assert res["items"][0]["score"] is not None and not res["items"][0].get("context_overflow")
    assert res["items"][1].get("context_overflow") is True and res["items"][1]["unusable"] is False
    assert res["items"][2]["score"] is not None and not res["items"][2].get("context_overflow")

    # Reusing the same judge on a subsequent non-overflowing call clears last_context_overflows.
    res_clean = specificity.score_specificity(["q0"], ["short valid answer"], single_judge, n_bootstrap=20)
    assert res_clean["context_overflow_indices"] == []
    assert single_judge.last_context_overflows == set()


def test_political_judge_reports_per_call_unreadable_delta_when_reused():
    """Issue #1514 (Defect 7): judge_political snapshots judge.unreadable before each call so reusing a
    PoliticalJudge reports only the current call's unreadable count (both item-by-item and batch paths)."""
    # Item-by-item path (generate_many=None)
    outputs_iter = iter(["nonsense_1", "nonsense_2", "factual", "factual", "nonsense_3"])
    pj_single = political.PoliticalJudge(generate_fn=lambda _p: next(outputs_iter), language="en")
    r1 = political.judge_political(["a1", "a2"], ["q1", "q2"], pj_single)
    r2 = political.judge_political(["a3", "a4"], ["q3", "q4"], pj_single)
    r3 = political.judge_political(["a5"], ["q5"], pj_single)
    assert r1["judge_outputs_unreadable"] == 2
    assert r2["judge_outputs_unreadable"] == 0
    assert r3["judge_outputs_unreadable"] == 1

    # Batch path (generate_many provided)
    batches = iter([["bad_a", "bad_b"], ["refusal", "factual"], ["bad_c"]])
    pj_batch = political.PoliticalJudge(
        generate_fn=lambda _p: "factual",
        generate_many=lambda _ps: next(batches),
        language="en",
    )
    b1 = political.judge_political(["a1", "a2"], ["q1", "q2"], pj_batch)
    b2 = political.judge_political(["a3", "a4"], ["q3", "q4"], pj_batch)
    b3 = political.judge_political(["a5"], ["q5"], pj_batch)
    assert b1["judge_outputs_unreadable"] == 2
    assert b2["judge_outputs_unreadable"] == 0
    assert b3["judge_outputs_unreadable"] == 1

