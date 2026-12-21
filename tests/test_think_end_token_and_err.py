"""Regression tests for #1166: think_end_token tokenizer resolution, ERR monitoring, and Ans-Prefix."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ablator.evaluate.decode import (
    DEFAULT_ANS_PREFIX,
    build_forced_cot_termination,
    measure_spurious_cot_termination,
    resolve_think_end_token,
    validate_lm_eval_think_end_token,
)
from ablator.reasoning_effort import resolve_effort_think_end_token


def _fake_tokenizer(vocab: dict[str, int], *, chat_template: str | None = None):
    inv = {tid: tok for tok, tid in vocab.items()}
    added = {tid: SimpleNamespace(content=tok, special=True) for tok, tid in vocab.items()}

    def _convert_tokens_to_ids(tok: str) -> int:
        return vocab.get(tok, 0)

    def _convert_ids_to_tokens(tid: int) -> str | None:
        return inv.get(tid)

    def _decode(ids, skip_special_tokens=False):
        return "".join(inv.get(int(i), "<unk>") for i in ids)

    return SimpleNamespace(
        added_tokens_decoder=added,
        unk_token_id=0,
        chat_template=chat_template,
        convert_tokens_to_ids=_convert_tokens_to_ids,
        convert_ids_to_tokens=_convert_ids_to_tokens,
        decode=_decode,
    )


def test_resolve_think_end_token_auto_resolves_and_fails_fast_on_cross_family_id_mismatch():
    """#1166: Qwen3.5 tokenizer resolves </think>=248069 and rejects gpt-oss ID 200008."""
    qwen35_tok = _fake_tokenizer({"<think>": 248068, "</think>": 248069, "unrelated": 200008})
    rec = resolve_think_end_token(qwen35_tok)
    assert rec["token"] == "</think>"
    assert rec["token_id"] == 248069
    assert rec["verified"] is True
    assert rec["harmony"] is False

    # Passing the true ID succeeds
    ok = validate_lm_eval_think_end_token("pretrained=Qwen3.5,think_end_token=248069", qwen35_tok)
    assert ok["token_id"] == 248069

    # Cross-family reuse of gpt-oss's 200008 fails fast with clear mismatch error
    with pytest.raises(ValueError, match="think_end_token ID mismatch"):
        validate_lm_eval_think_end_token("pretrained=Qwen3.5,think_end_token=200008", qwen35_tok)

    # gpt-oss Harmony tokenizer resolves <|end|>=200008
    gpt_oss_tok = _fake_tokenizer({"<|channel|>": 200005, "<|end|>": 200008})
    h_rec = resolve_effort_think_end_token(gpt_oss_tok, expected_token_id=200008)
    assert h_rec["token"] == "<|end|>"
    assert h_rec["token_id"] == 200008
    assert h_rec["harmony"] is True


def test_measure_spurious_cot_termination_err_metrics():
    """#1166: ERR counts extra </think> regenerations in post-injection continuations and full texts."""
    continuations = [
        "The final answer is 42.",
        "Wait, let me recheck...</think> Actually 42.",
        "Still thinking</think> and again</think> 42.",
        "Clean answer.",
    ]
    rec = measure_spurious_cot_termination(continuations, externally_injected=True, continuation_only=True)
    assert rec["n"] == 4
    assert rec["spurious_count"] == 2
    assert rec["err"] == pytest.approx(0.5)
    assert rec["spurious_indices"] == [1, 2]
    assert rec["total_extra_tags"] == 3

    full_texts = [
        "<think>plan</think>Answer.",
        "<think>plan</think>more thought</think>Answer.",
    ]
    full_rec = measure_spurious_cot_termination(full_texts, externally_injected=False, continuation_only=False)
    assert full_rec["spurious_count"] == 1
    assert full_rec["err"] == pytest.approx(0.5)
    assert full_rec["spurious_indices"] == [1]


def test_ans_prefix_mode_and_block_eot_design_guard():
    """#1166: Ans-Prefix inserts transition phrase before </think>; Block-EoT is explicitly forbidden."""
    res = build_forced_cot_termination("<think>partial reasoning", mode="ans_prefix")
    assert res["mode"] == "ans_prefix"
    assert res["block_eot_forbidden"] is True
    assert res["text"] == f"<think>partial reasoning{DEFAULT_ANS_PREFIX}</think>\n"

    raw = build_forced_cot_termination("<think>partial", mode="raw_inject")
    assert raw["text"] == "<think>partial</think>\n"
    assert raw["ans_prefix"] is None

    with pytest.raises(ValueError, match="Block-EoT"):
        build_forced_cot_termination("<think>partial", mode="block_eot")
    with pytest.raises(ValueError, match="Block-EoT"):
        build_forced_cot_termination("<think>partial", mode="ans_prefix", block_eot_logits=True)
