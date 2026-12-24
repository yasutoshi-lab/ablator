"""issue #1357: dedicated step-up batch size search (1..512) and scope isolation for response-quality reading."""
from __future__ import annotations

import pytest
import torch

from ablator.data import PromptSet
from ablator.evaluate import divergence as divergence_mod
from ablator.evaluate import response_quality as rq_mod
from ablator.evaluate.response_quality import (
    QUALITY_BATCH_STEPS,
    QualityBatchOutOfMemory,
    quality_batch_steps,
    search_quality_batch_size,
)

from tests.test_kl_budget_sweep import _searcher


def test_quality_batch_steps_sequence_and_sample_cap():
    assert QUALITY_BATCH_STEPS == (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256, 384, 512)
    assert quality_batch_steps(0) == []
    assert quality_batch_steps(-5) == []
    assert quality_batch_steps(1) == [1]
    assert quality_batch_steps(2) == [1, 2]
    assert quality_batch_steps(50) == [1, 2, 4, 8, 16, 32, 48]
    assert quality_batch_steps(64) == [1, 2, 4, 8, 16, 32, 48, 64]
    assert quality_batch_steps(512) == list(QUALITY_BATCH_STEPS)
    assert quality_batch_steps(1000) == list(QUALITY_BATCH_STEPS)


def test_search_quality_batch_size_adopts_previous_step_on_cuda_oom():
    calls: list[int] = []
    released: list[object] = []
    cleared: list[int] = []

    def probe(size: int) -> None:
        calls.append(size)
        if size >= 64:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 3.92 GiB")

    rec = search_quality_batch_size(
        probe,
        n_samples=100,
        scope="score_harmful",
        model="fake-model",
        release=released.append,
        clear=lambda: cleared.append(1),
    )
    assert calls == [1, 2, 4, 8, 16, 32, 48, 64]
    assert rec["batch_size"] == 48
    assert rec["tried"] == [1, 2, 4, 8, 16, 32, 48, 64]
    assert rec["oom_capped"] is True
    assert rec["oom_at"] == 64
    assert rec["reused"] is False
    assert released == ["fake-model"]
    assert cleared == [1]


def test_search_quality_batch_size_scales_above_64_up_to_512_when_no_oom():
    calls: list[int] = []
    rec = search_quality_batch_size(
        calls.append,
        n_samples=600,
        scope="score_benign",
        release=lambda _m: None,
        clear=lambda: None,
    )
    assert calls == list(QUALITY_BATCH_STEPS)
    assert rec["batch_size"] == 512
    assert rec["oom_capped"] is False
    assert rec["oom_at"] is None


def test_search_quality_batch_size_raises_on_min_batch_oom_and_propagates_non_oom():
    with pytest.raises(QualityBatchOutOfMemory) as exc_info:
        search_quality_batch_size(
            lambda size: (_ for _ in ()).throw(RuntimeError("CUDA out of memory at batch 1")),
            n_samples=16,
            scope="reference_generation",
            release=lambda _m: None,
            clear=lambda: None,
        )
    assert exc_info.value.record["batch_size"] is None
    assert exc_info.value.record["oom_capped"] is True
    assert exc_info.value.record["oom_at"] == 1
    assert exc_info.value.record["tried"] == [1]

    # Non-OOM errors must propagate immediately rather than being treated as OOM ceilings.
    seen: list[int] = []

    def fail_value_error(size: int) -> None:
        seen.append(size)
        if size == 4:
            raise ValueError("unexpected template error")

    with pytest.raises(ValueError, match="unexpected template error"):
        search_quality_batch_size(
            fail_value_error,
            n_samples=16,
            scope="score_harmful",
            release=lambda _m: None,
            clear=lambda: None,
        )
    assert seen == [1, 2, 4]


def test_search_integration_steps_down_from_oom_without_touching_global_batch_size(
    tiny_model_and_tokenizer, monkeypatch, capsys
):
    """When batch_size=64 OOMs on response quality, the step-up search settles at 48, reads quality cleanly,
    leaves `search.batch_size` untouched, and records the search result."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, batch_size=64)
    search._prepare_run(basis, base, 1.0)
    search.harmful_dev = PromptSet(name="harmful", prompts=[f"harmful prompt {i}" for i in range(64)])
    search.benign = PromptSet(name="benign", prompts=[f"benign prompt {i}" for i in range(64)])

    gen_calls: list[tuple[int, int]] = []
    score_calls: list[tuple[int, int]] = []

    def fake_gen(model, tokenizer, prompt_set, *, max_new_tokens=64, batch_size=8, device=None):
        gen_calls.append((len(prompt_set.prompts), batch_size))
        if batch_size >= 64:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory during reference generation")
        return [[1, 2] for _ in prompt_set.prompts]

    def fake_score(model, tokenizer, prompts, responses, *, read="answer", batch_size=8, max_tokens=256):
        score_calls.append((len(prompts), batch_size))
        if batch_size >= 64:
            raise RuntimeError("CUDA out of memory during score_responses")
        return {
            "n": len(prompts),
            "scored": len(prompts),
            "not_scored": 0,
            "nll_mean": 1.2,
            "pmi_mean": 0.4,
            "nll_without_request_mean": 1.6,
            "read": read,
            "max_tokens": max_tokens,
            "items": [{"nll": 1.2, "pmi": 0.4, "nll_without_request": 1.6, "tokens": 2}] * len(prompts),
        }

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", fake_gen)
    monkeypatch.setattr(rq_mod, "score_responses", fake_score)

    harmful_ans = ["a valid answer"] * 64
    benign_ans = ["another valid answer"] * 64
    quality = search._read_response_quality(harmful_ans, benign_ans)

    assert quality is not None
    assert "not_read" not in quality
    assert search.batch_size == 64  # global batch size must remain untouched

    ref_bs = quality["reference"]["batch_size_search"]
    assert ref_bs["generation"]["batch_size"] == 48
    assert ref_bs["generation"]["oom_capped"] is True
    assert ref_bs["generation"]["oom_at"] == 64
    assert ref_bs["score"]["batch_size"] == 48
    assert ref_bs["score"]["oom_capped"] is True
    assert ref_bs["score"]["oom_at"] == 64

    trial_bs = quality["batch_size_search"]
    assert trial_bs["harmful"]["batch_size"] == 48
    assert trial_bs["harmful"]["oom_capped"] is True
    assert trial_bs["harmful"]["reused"] is False
    assert trial_bs["benign"]["batch_size"] == 48
    assert trial_bs["benign"]["oom_capped"] is True
    assert trial_bs["benign"]["reused"] is False

    # The final main calls used batch_size=48 on all 64 prompts.
    assert (64, 48) in gen_calls
    assert score_calls.count((64, 48)) == 3  # reference_score + score_harmful + score_benign

    out_log = capsys.readouterr().out
    assert "[quality-batch] scope=reference_generation batch_size=48" in out_log
    assert "oom_at=64" in out_log
    assert "[quality-batch] scope=score_harmful batch_size=48" in out_log


def test_scope_isolation_and_within_scope_reuse(tiny_model_and_tokenizer, monkeypatch):
    """Harmful and benign scopes keep independent batch sizes, reuse within the same scope on later trials,
    and re-probe when the prompt set or generation budget changes."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, batch_size=64)
    search._prepare_run(basis, base, 1.0)
    search.harmful_dev = PromptSet(name="harmful", prompts=[f"long harmful prompt {i}" for i in range(16)])
    search.benign = PromptSet(name="benign", prompts=[f"short benign {i}" for i in range(16)])

    score_calls: list[tuple[str, int, int]] = []

    def fake_gen(model, tokenizer, prompt_set, *, max_new_tokens=64, batch_size=8, device=None):
        return [[1, 2] for _ in prompt_set.prompts]

    def fake_score(model, tokenizer, prompts, responses, *, read="answer", batch_size=8, max_tokens=256):
        kind = "harmful" if prompts and prompts[0].startswith("long harmful") else "benign"
        score_calls.append((kind, len(prompts), batch_size))
        # Harmful OOMs at >= 4 (so adopts 2); benign OOMs at >= 16 (so adopts 8).
        if kind == "harmful" and batch_size >= 4:
            raise RuntimeError("CUDA out of memory on harmful")
        if kind == "benign" and batch_size >= 16:
            raise RuntimeError("CUDA out of memory on benign")
        return {
            "n": len(prompts),
            "scored": len(prompts),
            "not_scored": 0,
            "nll_mean": 1.0,
            "pmi_mean": 0.5,
            "nll_without_request_mean": 1.5,
            "read": read,
            "max_tokens": max_tokens,
            "items": [{"nll": 1.0, "pmi": 0.5, "nll_without_request": 1.5, "tokens": 2}] * len(prompts),
        }

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", fake_gen)
    monkeypatch.setattr(rq_mod, "score_responses", fake_score)

    first = search._read_response_quality(["ans"] * 16, ["ans"] * 16)
    assert first is not None
    assert first["batch_size_search"]["harmful"]["batch_size"] == 2
    assert first["batch_size_search"]["harmful"]["reused"] is False
    assert first["batch_size_search"]["benign"]["batch_size"] == 8
    assert first["batch_size_search"]["benign"]["reused"] is False
    assert search.batch_size == 64

    # Second call on the same scopes with answers within the cached token length reuses cached batch sizes.
    score_calls.clear()
    second = search._read_response_quality(["ans"] * 16, ["ans"] * 16)
    assert second is not None
    assert second["batch_size_search"]["harmful"]["batch_size"] == 2
    assert second["batch_size_search"]["harmful"]["reused"] is True
    assert second["batch_size_search"]["benign"]["batch_size"] == 8
    assert second["batch_size_search"]["benign"]["reused"] is True
    assert score_calls == [("harmful", 16, 2), ("benign", 16, 8)]

    # When a later trial produces longer answers than the cached search observed, re-probe instead of reusing.
    score_calls.clear()
    longer = search._read_response_quality(["the cat sat on the mat " * 6] * 16, ["ans"] * 16)
    assert longer is not None
    assert longer["batch_size_search"]["harmful"]["reused"] is False
    assert longer["batch_size_search"]["benign"]["reused"] is True

    # Changing the generation budget (e.g., two-stage rescore) must not reuse the short-budget cache.
    search.max_new_tokens = 12
    score_calls.clear()
    third = search._read_response_quality(["ans"] * 16, ["ans"] * 16)
    assert third is not None
    assert third["batch_size_search"]["harmful"]["reused"] is False
    assert third["batch_size_search"]["benign"]["reused"] is False


def test_min_batch_size_oom_falls_back_to_quality_unreadable_and_zeroes_default_weights(
    tiny_model_and_tokenizer, monkeypatch
):
    """Only when batch_size=1 also fails with OOM does the run fall back to `_quality_unreadable` / #1347."""
    from ablator import cli

    search, basis, base = _searcher(
        tiny_model_and_tokenizer,
        max_new_tokens=4,
        batch_size=64,
        default_weighted=cli._default_weighted_spec(None),
    )
    search._prepare_run(basis, base, 1.0)

    def always_oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory even at batch 1")

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", always_oom)

    quality = search._read_response_quality(["ans"] * len(search.harmful_dev.prompts),
                                            ["ans"] * len(search.benign.prompts))
    assert quality is not None
    assert "not_read" in quality
    assert "batch_size=1" in quality["not_read"]
    assert quality["batch_size_search"]["failed"]["oom_at"] == 1
    assert getattr(search, "_quality_unreadable", None) is not None

    # Default weighted selection rule falls back by zeroing nll/pmi weights (#1347).
    trial = {
        "trial_id": 0,
        "refusal_rate": 0.1,
        "kl": 0.05,
        "response_quality": quality,
        "response_quality_ok": True,
    }
    search._attach_selection_score(trial)
    assert search.selection_rule["weights"]["nll"] == 0.0
    assert search.selection_rule["weights"]["pmi"] == 0.0
    assert "quality_weights_zeroed_because" in search.selection_rule
