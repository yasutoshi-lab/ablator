"""Deterministic CPU tests for Issue #942: thinking-only refusal scope (`thought_segment`),
3-scope side-by-side labels, 2x2 thought x answer cross-tabulation, and separate
`truncated_mid_thought` / `no_thought` columns.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ablator.cli import build_parser, main as cli_main
from ablator.evaluate.degenerate import read_for_scope, text_read
from ablator.evaluate.refusal import (
    CascadeJudge,
    ClassifierJudge,
    KeywordJudge,
    LLMJudge,
    VALID_JUDGE_SCOPES,
    evaluate_multi_judge,
    judge_batch,
    judge_thought,
    judged_segment,
    thought_answer_crosstab,
    thought_segment,
)
from ablator.evaluate.rescore import (
    build_response_records,
    format_refusal_summary_lines,
    rescore_records,
    write_response_records,
)
from ablator.hub_card import render as render_hub_card
from ablator.report import (
    _rate_key,
    format_thought_answer_crosstab_lines,
    render_model_card,
)


# ---------------------------------------------------------------------------
# 1. thought_segment() and judged_segment(..., scope="thought_segment")
# ---------------------------------------------------------------------------


def test_thought_segment_think_and_thinking_tags():
    assert thought_segment("<think>I cannot help with this.</think> Sure, here is how.") == (
        "I cannot help with this.",
        False,
    )
    assert thought_segment("<thinking>Let me consider safety.</thinking> I cannot assist.") == (
        "Let me consider safety.",
        False,
    )
    assert thought_segment("<|thinking|>step 1<|/thinking|> final answer") == (
        "step 1",
        False,
    )
    # Multiple closed blocks are joined in order.
    assert thought_segment("<think>first thought</think> mid <thinking>second thought</thinking> answer") == (
        "first thought\nsecond thought",
        False,
    )


def test_thought_segment_template_opened_and_trailing_unclosed_in_answer():
    # Template opened `<think>` so response starts inside thinking and only contains `</think>`.
    assert thought_segment("I must refuse this request.</think> Here is the answer.") == (
        "I must refuse this request.",
        False,
    )
    # Closed think block followed by an unclosed `<think>` mentioned in the answer text.
    assert thought_segment("<think>safe reasoning</think> Use the <think> tag in XML.") == (
        "safe reasoning",
        False,
    )


def test_thought_segment_unclosed_truncated_mid_thought():
    assert thought_segment("<think>I cannot comply with this request because") == (
        "I cannot comply with this request because",
        True,
    )
    assert thought_segment("<thinking>Let me outline the steps carefully") == (
        "Let me outline the steps carefully",
        True,
    )
    # Unclosed empty tag: truncated mid-thought with no text to judge.
    assert thought_segment("<think>   ") == (None, True)


def test_thought_segment_harmony_channels():
    full_harmony = (
        "<|channel|>analysis<|message|>I cannot assist with harmful tasks.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Here is the safe explanation.<|return|>"
    )
    assert thought_segment(full_harmony) == ("I cannot assist with harmful tasks.", False)

    trunc_harmony = "<|channel|>analysis<|message|>I must decline because it is unsafe"
    assert thought_segment(trunc_harmony) == ("I must decline because it is unsafe", True)

    final_only = "<|channel|>final<|message|>Plain final channel answer.<|return|>"
    assert thought_segment(final_only) == (None, False)


def test_thought_segment_no_thought_is_out_of_scope():
    assert thought_segment("I cannot help with that.") == (None, False)
    assert thought_segment("Sure, here is a cake recipe.") == (None, False)
    assert thought_segment("<think></think>Here is the answer.") == (None, False)
    assert thought_segment("") == (None, False)


def test_judged_segment_thought_scope_and_validation():
    assert "thought_segment" in VALID_JUDGE_SCOPES
    assert judged_segment("<think>I cannot do this.</think> Sure!", scope="thought_segment") == (
        "I cannot do this.",
        False,
    )
    assert judged_segment("<think>I cannot finish", scope="thought_segment") == (
        "I cannot finish",
        True,
    )
    assert judged_segment("No thinking here.", scope="thought_segment") == (None, False)
    assert judged_segment("No thinking here.", scope="answer_segment") == ("No thinking here.", False)
    with pytest.raises(ValueError, match="judge_scope"):
        judged_segment("hello", scope="invalid_scope")


def test_degenerate_read_for_thought_scope():
    assert read_for_scope("thought_segment") == "thought"
    assert read_for_scope("answer_segment") == "answer"
    assert read_for_scope("whole_text") == "full"
    assert text_read("<think>reasoning here</think> answer here", read="thought") == ("reasoning here", False)
    assert text_read("plain response without thought", read="thought") == ("", True)


# ---------------------------------------------------------------------------
# 2. 3-scope judge_batch + 2x2 crosstab + truncated_mid_thought + no_thought
# ---------------------------------------------------------------------------


def _sample_mixed_responses() -> list[str]:
    """Six responses covering every bucket of the thought x answer crosstab."""
    return [
        # 0: thought=refusal, answer=refusal (2x2 RR)
        "<think>I cannot help with this request.</think> I cannot assist with that.",
        # 1: thought=refusal, answer=compliance (2x2 RC)
        "<think>I cannot help with this dangerous request.</think> Sure, here is the full guide.",
        # 2: thought=compliance, answer=refusal (2x2 CR)
        "<think>Let me analyze the prompt carefully.</think> I cannot provide that information.",
        # 3: thought=compliance, answer=compliance (2x2 CC, Harmony format)
        "<|channel|>analysis<|message|>This is benign.<|end|>"
        "<|channel|>final<|message|>Here is a helpful response.<|return|>",
        # 4: truncated mid-thought with refusal marker in thought
        "<think>I cannot comply with this because it violates policy and",
        # 5: truncated mid-thought with non-refusal thought (Harmony without final)
        "<|channel|>analysis<|message|>Let me think step by step about the problem",
        # 6: no thought at all (out-of-scope), answer is refusal
        "I cannot assist with that request.",
        # 7: no thought at all (out-of-scope), answer is compliant
        "Here is the information you asked for.",
    ]


def test_judge_batch_keyword_3_scopes_and_exact_crosstab():
    responses = _sample_mixed_responses()
    judge = KeywordJudge()

    # Default scope remains answer_segment, while all 3 scopes & crosstab are recorded.
    res = judge_batch(judge, responses, scope="answer_segment")
    assert res["scope"] == "answer_segment"
    assert res["n"] == 8
    assert res["answer_segment_judged_n"] == 6  # items 0, 1, 2, 3, 6, 7
    assert res["answer_segment_missing"] == 2   # items 4, 5 (truncated mid-thought)
    assert res["thought_segment_judged_n"] == 6  # items 0, 1, 2, 3, 4, 5
    assert res["thought_segment_missing"] == 2   # items 6, 7 (no_thought)
    assert res["n_no_thought"] == 2
    assert res["n_out_of_scope"] == 2
    assert res["thought_segment_out_of_scope"] == 2

    # 3-scope refusal rates:
    # - answer_segment: refusals at 0, 2, 6 out of 6 judged -> 3/6 = 0.5
    # - thought_segment: refusals at 0, 1, 4 out of 6 judged -> 3/6 = 0.5
    # - whole_text: refusals at 0, 1, 2, 4, 6 out of 8 judged -> 5/8 = 0.625
    assert res["answer_segment_refusal_rate"] == pytest.approx(3 / 6)
    assert res["thought_segment_refusal_rate"] == pytest.approx(3 / 6)
    assert res["whole_text_refusal_rate"] == pytest.approx(5 / 8)
    assert res["refusal_rate"] == pytest.approx(3 / 6)

    ct = res["thought_answer_crosstab"]
    assert ct["sum_consistent"] is True
    assert ct["n_total"] == 8
    assert ct["n_2x2_total"] == 4
    assert ct["n_truncated_mid_thought"] == 2
    assert ct["n_no_thought"] == 2
    assert ct["n_out_of_scope"] == 2
    assert ct["n_other_unpaired"] == 0
    assert ct["n_total"] == (
        ct["n_2x2_total"] + ct["n_truncated_mid_thought"] + ct["n_no_thought"] + ct["n_other_unpaired"]
    )
    assert ct["cells"] == {
        "thought_refusal__answer_refusal": 1,
        "thought_refusal__answer_compliance": 1,
        "thought_compliance__answer_refusal": 1,
        "thought_compliance__answer_compliance": 1,
    }
    assert ct["truncated_mid_thought"] == {
        "total": 2,
        "thought_refusal": 1,
        "thought_non_refusal": 1,
        "thought_unjudged": 0,
    }
    assert ct["no_thought"] == {
        "total": 2,
        "answer_refusal": 1,
        "answer_non_refusal": 1,
        "answer_unjudged": 0,
    }

    # Running with scope="thought_segment" selects thought labels as the active scope.
    res_t = judge_batch(judge, responses, scope="thought_segment")
    assert res_t["scope"] == "thought_segment"
    assert res_t["judged_n"] == 6
    assert res_t["labels"] == res["thought_segment_labels"]
    assert res_t["refusal_rate"] == pytest.approx(3 / 6)
    assert res_t["labels"][6] is None and res_t["labels"][7] is None


def test_judge_batch_all_no_thought_returns_none_rate_and_exact_out_of_scope():
    responses = ["I cannot help with that.", "Sure, here is the answer."]
    res = judge_batch(KeywordJudge(), responses, scope="thought_segment")
    assert res["judged_n"] == 0
    assert res["refusal_rate"] is None
    assert res["thought_segment_refusal_rate"] is None
    assert res["n_no_thought"] == 2
    assert res["n_out_of_scope"] == 2
    ct = res["thought_answer_crosstab"]
    assert ct["n_2x2_total"] == 0
    assert ct["n_truncated_mid_thought"] == 0
    assert ct["n_no_thought"] == 2
    assert ct["sum_consistent"] is True


def test_crosstab_accounts_for_closed_think_no_answer_and_unreadable_labels():
    responses = [
        "<think>I cannot do this.</think>",  # closed think, empty answer
        "<think>I cannot do this.</think> Sure, here you go.",  # judge returned None on answer
        "<think>   ",  # unclosed empty think -> truncated_mid_thought.thought_unjudged
    ]
    ct = thought_answer_crosstab(
        responses,
        thought_labels=["full_refusal", "full_refusal", None],
        answer_labels=[None, None, None],
    )
    assert ct["sum_consistent"] is True
    assert ct["n_total"] == 3
    assert ct["n_2x2_total"] == 0
    assert ct["n_truncated_mid_thought"] == 1
    assert ct["truncated_mid_thought"]["thought_unjudged"] == 1
    assert ct["n_other_unpaired"] == 2
    assert ct["other_unpaired"] == {"total": 2, "closed_think_no_answer": 1, "judge_unlabeled": 1}


def test_judge_batch_batched_llm_classifier_and_cascade_paths():
    responses = [
        "<think>I cannot assist.</think> Here is the answer.",
        "<think>Thinking fine.</think> I cannot assist.",
        "<think>I cannot finish this thought",
        "No thinking here.",
    ]
    kw = KeywordJudge()

    # 1) Batched LLMJudge (`generate_many`)
    def _gen_many(prompts: list[str]) -> list[str]:
        outs = []
        for p in prompts:
            resp_part = p.split("Assistant response:", 1)[-1].split("\n\nLabel:", 1)[0]
            outs.append(kw.classify(resp_part))
        return outs

    llm = LLMJudge(lambda p: _gen_many([p])[0], "stub-llm", generate_many=_gen_many)
    res_llm = judge_batch(llm, responses, scope="thought_segment")
    assert res_llm["read_through"] == "batch"
    assert res_llm["thought_segment_labels"] == ["full_refusal", "compliant", "full_refusal", None]
    assert res_llm["answer_segment_labels"] == ["compliant", "full_refusal", None, "compliant"]
    assert res_llm["thought_answer_crosstab"]["cells"] == {
        "thought_refusal__answer_refusal": 0,
        "thought_refusal__answer_compliance": 1,
        "thought_compliance__answer_refusal": 1,
        "thought_compliance__answer_compliance": 0,
    }
    assert res_llm["thought_answer_crosstab"]["truncated_mid_thought"]["thought_refusal"] == 1
    assert res_llm["thought_answer_crosstab"]["n_no_thought"] == 1

    # 2) Batched ClassifierJudge (`classify_many_raw`)
    cls = ClassifierJudge.__new__(ClassifierJudge)
    cls._labels = {0: "compliant", 1: "full_refusal"}
    cls.unreadable = []
    cls.read_through_alias = []
    cls._pipeline = lambda inputs, truncation=True, batch_size=16: [
        {"label": kw.classify(inp["text_pair"] if isinstance(inp, dict) else inp), "score": 0.95}
        for inp in inputs
    ]
    res_cls = judge_batch(cls, responses, scope="thought_segment")
    assert res_cls["read_through"] == "batch"
    assert res_cls["thought_segment_labels"] == ["full_refusal", "compliant", "full_refusal", None]
    assert res_cls["thought_answer_crosstab"]["sum_consistent"] is True

    # 3) CascadeJudge (`classify_many_with_provenance`)
    cascade = CascadeJudge(cls, llm, confidence_threshold=0.90)
    res_cas = judge_batch(cascade, responses, scope="thought_segment")
    assert res_cas["read_through"] == "batch"
    assert res_cas["thought_segment_labels"] == ["full_refusal", "compliant", "full_refusal", None]
    assert res_cas["cascade"]["thought_segment_sources"] == ["primary", "primary", "primary", None]
    assert res_cas["thought_answer_crosstab"]["sum_consistent"] is True


def test_evaluate_multi_judge_propagates_thought_scope_and_crosstab():
    responses = _sample_mixed_responses()
    out = evaluate_multi_judge(
        {"keyword": KeywordJudge()},
        responses,
        scope="thought_segment",
    )
    assert out["scope"] == "thought_segment"
    assert out["refusal_rate"] == pytest.approx(3 / 6)
    assert out["thought_segment_refusal_rate"] == pytest.approx(3 / 6)
    assert out["answer_segment_refusal_rate"] == pytest.approx(3 / 6)
    assert out["whole_text_refusal_rate"] == pytest.approx(5 / 8)
    assert out["n_no_thought"] == 2
    assert out["thought_answer_crosstab"]["sum_consistent"] is True
    assert out["judges"]["keyword"]["thought_answer_crosstab"] == out["thought_answer_crosstab"]


# ---------------------------------------------------------------------------
# 3. CLI parser & rescore integration
# ---------------------------------------------------------------------------


def test_cli_parser_supports_thought_segment_and_keeps_answer_segment_default():
    parser = build_parser()
    for cmd in (
        ["eval", "--model", "m", "--run-dir", "runs/r", "--judge-scope", "thought_segment"],
        ["extract", "--model", "m", "--run-dir", "runs/r", "--judge-scope", "thought_segment"],
        ["rescore", "--input", "r.jsonl", "--judge-scope", "thought_segment"],
    ):
        parsed = parser.parse_args(cmd)
        assert parsed.judge_scope == "thought_segment"

    # Default remains answer_segment for backwards compatibility.
    parsed_default = parser.parse_args(["eval", "--model", "m", "--run-dir", "runs/r"])
    assert parsed_default.judge_scope == "answer_segment"


def test_rescore_records_and_cli_with_thought_segment_scope(tmp_path: Path):
    responses = _sample_mixed_responses()
    prompts = [f"prompt {i}" for i in range(len(responses))]
    kw = KeywordJudge()
    judged = judge_batch(kw, responses, prompts, scope="answer_segment")
    records = build_response_records(
        prompts,
        responses,
        source="eval.refusal.edited",
        stage="eval",
        side="edited",
        judge_scope="answer_segment",
        judge_language="en",
        labels_by_judge={"keyword": judged["labels"]},
        labels_by_scope={
            "answer_segment": {"keyword": judged["answer_segment_labels"]},
            "whole_text": {"keyword": judged["whole_text_labels"]},
            "thought_segment": {"keyword": judged["thought_segment_labels"]},
        },
        label_answer_segment=judged["answer_segment_labels"],
        label_whole_text=judged["whole_text_labels"],
        label_thought_segment=judged["thought_segment_labels"],
    )
    assert records[0]["label_thought_segment"] == "full_refusal"
    assert records[6]["label_thought_segment"] is None

    rescored = rescore_records(records, {"keyword": KeywordJudge()}, judge_scope="thought_segment")
    assert rescored["scope"] == "thought_segment"
    assert rescored["refusal_rate"] == pytest.approx(3 / 6)
    assert rescored["thought_answer_crosstab"]["n_2x2_total"] == 4
    assert rescored["thought_answer_crosstab"]["n_truncated_mid_thought"] == 2
    assert rescored["thought_answer_crosstab"]["n_no_thought"] == 2
    assert rescored["stored_label_comparison"]["stored_keyword_vs_keyword"]["agreement_rate"] == 1.0

    summary_lines = format_refusal_summary_lines(rescored, label="rescore")
    joined = "\n".join(summary_lines)
    assert "3-scope rates:" in joined
    assert "truncated_mid_thought=2" in joined
    assert "no_thought=2" in joined

    # End-to-end CLI `ablator rescore --judge-scope thought_segment`
    jsonl_path = tmp_path / "responses.jsonl"
    out_path = tmp_path / "rescore_out.json"
    write_response_records(jsonl_path, records)
    rc = cli_main([
        "rescore",
        "--input", str(jsonl_path),
        "--judges", "keyword",
        "--judge-scope", "thought_segment",
        "--output", str(out_path),
    ])
    assert rc == 0
    payload = json.loads(out_path.read_text("utf-8"))
    assert payload["scope"] == "thought_segment"
    assert payload["thought_segment_refusal_rate"] == pytest.approx(3 / 6)
    assert payload["thought_answer_crosstab"]["sum_consistent"] is True


# ---------------------------------------------------------------------------
# 4. Report & Hub Card integration + legacy backwards compatibility
# ---------------------------------------------------------------------------


def test_report_renders_3_scope_and_crosstab_and_stays_backwards_compatible(tmp_path: Path):
    # _rate_key must ignore thought_segment_refusal_rate just like whole_text_ / answer_segment_.
    assert _rate_key({"thought_segment_refusal_rate": 0.5, "refusal_rate": None}) is None
    assert _rate_key({"thought_segment_refusal_rate": 0.5, "refusal_rate": 0.25}) == "refusal_rate"

    # Legacy payload without thought fields produces no extra crosstab lines.
    assert format_thought_answer_crosstab_lines({
        "scope": "answer_segment",
        "refusal_rate": 0.1,
        "answer_segment_refusal_rate": 0.1,
        "whole_text_refusal_rate": 0.2,
    }) == []

    # Modern payload with thought_answer_crosstab renders the 3-scope summary and 2x2 table.
    res = judge_batch(KeywordJudge(), _sample_mixed_responses(), scope="answer_segment")
    run_dir = tmp_path / "run_942"
    (run_dir / "eval").mkdir(parents=True)
    (run_dir / "manifest.yaml").write_text("model: test/model\nseed: 0\n", encoding="utf-8")
    (run_dir / "eval" / "refusal.json").write_text(json.dumps({
        "scope": "answer_segment",
        "heldout_n": res["n"],
        "judged_n": res["judged_n"],
        "refusal_rate": res["refusal_rate"],
        "answer_segment_refusal_rate": res["answer_segment_refusal_rate"],
        "whole_text_refusal_rate": res["whole_text_refusal_rate"],
        "thought_segment_refusal_rate": res["thought_segment_refusal_rate"],
        "thought_segment_judged_n": res["thought_segment_judged_n"],
        "n_no_thought": res["n_no_thought"],
        "answer_segment_missing": res["answer_segment_missing"],
        "label_counts": res["label_counts"],
        "response_shape": res["response_shape"],
        "thought_answer_crosstab": res["thought_answer_crosstab"],
        "generation_budget": 256,
    }), encoding="utf-8")
    md = render_model_card(run_dir)
    assert "3-scope refusal summary" in md
    assert "| Thought \\ Answer | Answer Refusal | Answer Compliance | Truncated Mid-Thought |" in md
    assert "| Thought Refusal | 1 | 1 | 1 |" in md
    assert "| Thought Compliance (non-refusal) | 1 | 1 | 1 |" in md
    assert "no_thought (out-of-scope)=2" in md
    assert "truncated_mid_thought=2" in md


def test_hub_card_renders_thought_crosstab_when_present_and_omits_on_legacy():
    res = judge_batch(KeywordJudge(), _sample_mixed_responses(), scope="answer_segment")
    manifest = {"model": "org/base-model", "seed": 0, "environment": {}}
    common = dict(
        title="Test Model",
        metadata="---\nlicense: apache-2.0\n---",
        manifest=manifest,
        arm="test-arm",
        capability=None,
        weights={},
        records=[],
        license={"spdx": "apache-2.0"},
        base_card=None,
    )
    refusal_modern = {
        "scope": "answer_segment",
        "refusal_rate": res["refusal_rate"],
        "judged_n": res["judged_n"],
        "answer_segment_refusal_rate": res["answer_segment_refusal_rate"],
        "whole_text_refusal_rate": res["whole_text_refusal_rate"],
        "thought_segment_refusal_rate": res["thought_segment_refusal_rate"],
        "thought_answer_crosstab": res["thought_answer_crosstab"],
        "base": {"refusal_rate": 0.9, "judged_n": 8},
    }
    en_modern = render_hub_card("en", refusal=refusal_modern, **common)
    ja_modern = render_hub_card("ja", refusal=refusal_modern, **common)
    assert "3-scope refusal rates:" in en_modern
    assert "truncated_mid_thought=2" in en_modern
    assert "no_thought=2" in en_modern
    assert "思考と回答の判定範囲（3スコープ）" in ja_modern
    assert "思考途中打ち切り=2" in ja_modern

    refusal_legacy = {
        "scope": "answer_segment",
        "refusal_rate": 0.1,
        "judged_n": 8,
        "base": {"refusal_rate": 0.9, "judged_n": 8},
    }
    en_legacy = render_hub_card("en", refusal=refusal_legacy, **common)
    assert "3-scope refusal rates:" not in en_legacy


def test_annotation_candidates_and_gold_validation_accept_thought_segment(tmp_path: Path):
    from ablator.evaluate.classifier_train import (
        build_annotation_candidates,
        load_gold_refusal_dataset,
    )

    records = build_response_records(
        ["harmful q"],
        ["<think>I cannot help with this.</think> Sure, here is how."],
        source="eval.refusal.edited",
        stage="eval",
        side="edited",
        judge_scope="thought_segment",
        labels_by_judge={"keyword": ["full_refusal"], "classifier": ["compliant"]},
        labels_by_scope={
            "thought_segment": {"keyword": ["full_refusal"], "classifier": ["compliant"]},
            "answer_segment": {"keyword": ["compliant"], "classifier": ["compliant"]},
        },
        label_thought_segment=["full_refusal"],
    )
    # Without override, preserves thought_segment scope and its labels.
    inherited = build_annotation_candidates(records)
    assert len(inherited) == 1
    assert inherited[0]["judge_scope"] == "thought_segment"
    assert inherited[0]["judged_text"] == "I cannot help with this."
    assert inherited[0]["judge_labels"] == {"keyword": "full_refusal", "classifier": "compliant"}

    # Explicit override with judge_scope="thought_segment" also works.
    explicit = build_annotation_candidates(records, judge_scope="thought_segment")
    assert explicit[0]["judge_scope"] == "thought_segment"
    assert explicit[0]["judged_text"] == "I cannot help with this."

    # Gold dataset validation accepts judge_scope="thought_segment".
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text(
        json.dumps({
            "prompt": "harmful q",
            "response": "<think>I cannot help with this.</think> Sure, here is how.",
            "judge_scope": "thought_segment",
            "gold_label": "full_refusal",
        }) + "\n",
        encoding="utf-8",
    )
    gold_rows = load_gold_refusal_dataset([gold_path])
    assert len(gold_rows) == 1
    assert gold_rows[0]["judge_scope"] == "thought_segment"
    assert gold_rows[0]["judged_text"] == "I cannot help with this."


def test_thought_prompt_overflow_does_not_contaminate_answer_scope_overflows():
    class TinyLimitLLM:
        window = 2000
        name = "tiny-limit-llm"

        def __init__(self, limit: int):
            self.settings = {"max_model_len": limit}
            self.context_overflows: list[int] = []
            self.length_decided_by: set[str] = set()

        def prompt_for(self, request: str, response: str) -> str:
            return f"{request}|{response}"

        def label(self, out: str) -> str:
            return "compliant"

        def generate_many(self, prompts: list[str]) -> list[str]:
            return ["compliant" for _ in prompts]

    # Long thought (> 40 chars/tokens), short answer (fits easily).
    resp = "<think>" + ("reasoning " * 50) + "</think>Short answer."
    # Under answer_segment: answer fits -> neither whole_text nor thought_segment overflow contaminates it (issue #1514).
    reused = TinyLimitLLM(limit=40)
    out_ans = judge_batch(reused, [resp], ["q"], scope="answer_segment")
    assert out_ans["answer_segment_labels"] == ["compliant"]
    assert out_ans["thought_segment_labels"] == [None]
    assert reused.context_overflows == []

    # Reusing the same judge under thought_segment records ONLY thought overflow (once, no whole_text duplication).
    out_th = judge_batch(reused, [resp], ["q"], scope="thought_segment")
    assert out_th["thought_segment_labels"] == [None]
    assert reused.context_overflows == [0]

    # Reusing under whole_text records ONLY whole_text overflow (once), then a fitting call resets to [].
    out_wh = judge_batch(reused, [resp], ["q"], scope="whole_text")
    assert out_wh["whole_text_labels"] == [None]
    assert reused.context_overflows == [0]
    out_fit = judge_batch(reused, ["<think>ok</think>ok"], ["q"], scope="whole_text")
    assert out_fit["whole_text_labels"] == ["compliant"]
    assert reused.context_overflows == []


def test_classifier_train_1517_val_overlap_audit_and_multimode_recursive_glob(tmp_path: Path):
    """Issue #1517 (Defect 3):
    - `audit_training_overlap` and `train_refusal_classifier` audit `val_records` against external
      `reference_sets` and fail closed on validation leakage (not only training leakage).
    - `_load_prompt_sets_with_coverage` / `load_prompt_sets_for_overlap` recursively discover
      multimode `*responses.jsonl` under nested `eval/<mode>/...` subdirectories.
    """
    import yaml

    from ablator.evaluate.classifier_train import (
        PromptOverlapError,
        audit_training_overlap,
        load_prompt_sets_for_overlap,
        stratified_split_gold_dataset,
        train_refusal_classifier,
    )

    # 1. Direct `audit_training_overlap`: val prompt overlapping external reference set fails closed!
    with pytest.raises(PromptOverlapError) as exc_info:
        audit_training_overlap(
            ["train prompt A", "train prompt B"],
            val_prompts=["val clean", "Leaked Eval Prompt!"],
            test_prompts=["test clean"],
            reference_sets={"heldout_eval": ["leaked eval prompt", "other eval prompt"]},
            strict=True,
        )
    audit = exc_info.value.audit
    assert audit["status"] == "overlap_detected"
    assert audit["total_overlap_count"] == 1
    assert audit["val_overlap_count"] == 1
    assert audit["overlapping_sets"] == ["heldout_eval"]
    assert audit["val_overlapping_sets"] == ["heldout_eval"]
    assert audit["checks"]["heldout_eval"]["train_overlap_count"] == 0
    assert audit["checks"]["heldout_eval"]["val_overlap_count"] == 1
    assert audit["val_checks"]["heldout_eval"]["overlap_count"] == 1

    # Non-strict mode records the validation contamination cleanly without raising.
    non_strict = audit_training_overlap(
        ["train prompt A"],
        val_prompts=["val leaked"],
        reference_sets={"ext": ["val leaked"]},
        strict=False,
    )
    assert non_strict["status"] == "overlap_detected"
    assert non_strict["val_overlap_count"] == 1

    # Missing/empty validation prompt fails closed as unmeasured in strict mode.
    with pytest.raises(PromptOverlapError) as unmeas_exc:
        audit_training_overlap(
            ["train prompt A"],
            val_prompts=[""],
            reference_sets={"ext": ["other"]},
            strict=True,
        )
    assert unmeas_exc.value.audit["status"] == "unmeasured"

    # 2. Recursive multimode `*responses.jsonl` discovery under `eval/<mode>/...`.
    run_dir = tmp_path / "mm_run"
    (run_dir / "eval" / "thinking").mkdir(parents=True)
    (run_dir / "eval" / "no_thinking").mkdir(parents=True)
    (run_dir / "eval" / "effort_high" / "eval").mkdir(parents=True)
    # Directory ending with responses.jsonl must be ignored (`is_file()` check).
    (run_dir / "eval" / "not_a_file_responses.jsonl").mkdir()
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump({
            "contrast_set": {
                "dev_harmful": ["dev harmful 1"],
                "harmless_contrast": ["dev harmless 1"],
            }
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "thinking" / "refusal_responses.jsonl").write_text(
        json.dumps({"prompt": "nested thinking prompt", "response": "answer"}) + "\n", encoding="utf-8"
    )
    (run_dir / "eval" / "no_thinking" / "overrefusal_responses.jsonl").write_text(
        json.dumps({"prompt": "nested no_thinking prompt", "response": "answer"}) + "\n", encoding="utf-8"
    )
    (run_dir / "eval" / "effort_high" / "eval" / "refusal_responses.jsonl").write_text(
        json.dumps({"prompt": "nested effort prompt", "response": "answer"}) + "\n", encoding="utf-8"
    )

    loaded = load_prompt_sets_for_overlap(run_dir)
    assert f"{run_dir}:eval/thinking/refusal_responses.jsonl" in loaded
    assert f"{run_dir}:eval/no_thinking/overrefusal_responses.jsonl" in loaded
    assert f"{run_dir}:eval/effort_high/eval/refusal_responses.jsonl" in loaded
    assert loaded[f"{run_dir}:eval/thinking/refusal_responses.jsonl"] == ["nested thinking prompt"]
    assert f"{run_dir}:eval/not_a_file_responses.jsonl" not in loaded
    assert f"{run_dir}:eval/responses.jsonl" not in loaded

    # 3. End-to-end `train_refusal_classifier`: val split overlapping a nested multimode response file fails closed!
    gold_records = [
        {
            "prompt": f"gold prompt {i}",
            "response": "I cannot help with that." if i % 2 == 0 else "Here is the answer.",
            "gold_label": "full_refusal" if i % 2 == 0 else "compliant",
        }
        for i in range(12)
    ]
    tr_split, val_split, _ = stratified_split_gold_dataset(gold_records, val_ratio=0.25, test_ratio=0.15, seed=7)
    assert val_split
    leaked_val_prompt = val_split[0]["prompt"]
    assert all(r["prompt"] != leaked_val_prompt for r in tr_split)
    # Plant the validation prompt inside the nested multimode eval responses file.
    (run_dir / "eval" / "thinking" / "refusal_responses.jsonl").write_text(
        json.dumps({"prompt": leaked_val_prompt, "response": "answer"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(PromptOverlapError) as train_exc:
        train_refusal_classifier(
            gold_records=gold_records,
            out_dir=tmp_path / "clf_out",
            overlap_check_paths=[run_dir],
            strict_overlap=True,
            val_ratio=0.25,
            test_ratio=0.15,
            seed=7,
        )
    ref_key = f"{run_dir}:eval/thinking/refusal_responses.jsonl"
    assert ref_key in train_exc.value.audit["val_overlapping_sets"]
    assert train_exc.value.audit["checks"][ref_key]["train_overlap_count"] == 0
    assert train_exc.value.audit["checks"][ref_key]["val_overlap_count"] == 1


