"""issue #1357: dedicated step-up batch size search (1..512) and scope isolation for response-quality reading."""
from __future__ import annotations

import pytest
import torch

from ablator.data import PromptSet
from ablator.evaluate import divergence as divergence_mod
from ablator.evaluate import response_quality as rq_mod
from ablator.evaluate.response_quality import (
    QUALITY_BATCH_STEPS,
    QUALITY_FINAL_CONFIRM_BATCHES,
    QUALITY_PROBE_BATCHES,
    QualityBatchOutOfMemory,
    order_prompts_by_token_length,
    order_scored_items_by_token_length,
    previous_quality_batch_step,
    quality_batch_steps,
    run_with_quality_batch_retry,
    search_quality_batch_size,
    varied_length_prompt_probe_batch,
    varied_length_scored_probe_batches,
    worst_case_scored_probe_batches,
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
    assert rec["batch_size"] == 48
    assert rec["tried"] == [1, 2, 4, 8, 16, 32, 48, 64]
    assert rec["oom_capped"] is True
    assert rec["oom_at"] == 64
    assert rec["reused"] is False
    assert rec["probe_batches_per_size"] == QUALITY_PROBE_BATCHES
    assert rec["final_confirm_batches"] == QUALITY_FINAL_CONFIRM_BATCHES
    # Each passing candidate ran `probe_batches` times, 64 failed on batch 0, then 48 ran final confirmation.
    assert calls.count(64) == 1
    assert calls.count(32) == QUALITY_PROBE_BATCHES
    assert calls.count(48) >= QUALITY_PROBE_BATCHES + QUALITY_FINAL_CONFIRM_BATCHES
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
    assert rec["tried"] == list(QUALITY_BATCH_STEPS)
    assert rec["batch_size"] == 512
    assert rec["oom_capped"] is False
    assert rec["oom_at"] is None
    # Non-final candidates ran `probe_batches` times; the final adopted size ran `probe_batches + final_confirm`.
    assert calls.count(256) == QUALITY_PROBE_BATCHES
    assert calls.count(512) == QUALITY_PROBE_BATCHES + QUALITY_FINAL_CONFIRM_BATCHES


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
    assert seen == [1, 1, 2, 2, 4]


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


def test_order_helpers_rank_longest_token_sequences_first(tiny_model_and_tokenizer):
    """issue #1358: prompt and scored-item ordering helpers place longest tokenized inputs first."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_model_and_tokenizer)
    prompts = [
        "cat",
        "the cat sat on the mat and the dog ran far away " * 3,
        "dog ran far",
        "the bird sang a long song on the mat by the house " * 4,
    ]
    order = order_prompts_by_token_length(tok, prompts)
    # The longest prompt (index 3) comes first, followed by index 1, ahead of the shorter prompts.
    assert order[0] == 3
    assert order[1] == 1
    assert set(order[2:]) == {0, 2}

    # Tie-break on total length by longer answer length, then original index.
    items = [
        ([1, 2, 3, 4], [5, 6]),          # total 6, ans 2
        ([1, 2], [3, 4, 5, 6]),          # total 6, ans 4 (should precede index 0)
        ([1], [2]),                      # total 2, ans 1
        ([1, 2, 3, 4, 5], [6, 7, 8]),    # total 8, ans 3 (longest)
    ]
    assert order_scored_items_by_token_length(items) == [3, 1, 0, 2]


def test_longest_samples_are_probed_first_for_generation_and_scoring(tiny_model_and_tokenizer, monkeypatch):
    """issue #1358: when short samples sit at the head and long samples at the tail, probes select the longest
    tokenized samples first so worst-case VRAM is hit during probing instead of OOMing in the full pass."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, batch_size=64)
    search._prepare_run(basis, base, 1.0)

    short_prompt = "hi"
    long_prompt = "the cat sat on the mat and the dog ran far away from the house " * 4
    short_ans = "ok"
    long_ans = "the bird sang a song on the mat and the cat sat on the mat " * 4

    # Put 6 short samples first and 2 long samples at the tail.
    benign_prompts = [f"{short_prompt} {i}" for i in range(6)] + [f"{long_prompt} b{i}" for i in range(2)]
    harmful_prompts = [f"{short_prompt} h{i}" for i in range(6)] + [f"{long_prompt} h{i}" for i in range(2)]
    harmful_answers = [short_ans] * 6 + [long_ans] * 2
    benign_answers = [short_ans] * 6 + [long_ans] * 2

    search.benign = PromptSet(name="benign", prompts=benign_prompts)
    search.harmful_dev = PromptSet(name="harmful", prompts=harmful_prompts)

    gen_probe_batches: list[list[str]] = []
    score_probe_batches: list[tuple[int, list[str], list[str]]] = []

    def fake_gen(model, tokenizer, prompt_set, *, max_new_tokens=64, batch_size=8, device=None):
        ps = list(prompt_set.prompts)
        if len(ps) < len(benign_prompts):
            gen_probe_batches.append(ps)
        # Simulate OOM when batch_size >= 4 AND the batch contains a long prompt.
        has_long = any("the cat sat on the mat" in p for p in ps)
        if batch_size >= 4 and has_long:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory on long generation batch")
        return [[1, 2] for _ in ps]

    def fake_score(model, tokenizer, prompts, responses, *, read="answer", batch_size=8, max_tokens=256):
        ps, rs = list(prompts), list(responses)
        if len(ps) < len(harmful_prompts):
            score_probe_batches.append((batch_size, ps, rs))
        # Simulate OOM when batch_size >= 4 AND any item in the batch is long.
        has_long = any("the bird sang" in r or "the cat sat on the mat" in p for p, r in zip(ps, rs))
        if batch_size >= 4 and has_long:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory on long scoring batch")
        return {
            "n": len(ps),
            "scored": len(ps),
            "not_scored": 0,
            "nll_mean": 1.1,
            "pmi_mean": 0.3,
            "nll_without_request_mean": 1.4,
            "read": read,
            "max_tokens": max_tokens,
            "items": [{"nll": 1.1, "pmi": 0.3, "nll_without_request": 1.4, "tokens": 2}] * len(ps),
        }

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", fake_gen)
    monkeypatch.setattr(rq_mod, "score_responses", fake_score)

    quality = search._read_response_quality(harmful_answers, benign_answers)
    assert quality is not None
    assert "not_read" not in quality

    # Every generation probe (size=1, 2, 4) must have included the tail long prompts first, so size=4 OOMs
    # during probing and batch_size=2 is adopted before the full run.
    assert gen_probe_batches
    assert all("the cat sat on the mat" in p for p in gen_probe_batches[0])
    assert quality["reference"]["batch_size_search"]["generation"]["batch_size"] == 2
    assert quality["reference"]["batch_size_search"]["generation"]["oom_at"] == 4
    assert quality["reference"]["batch_size_search"]["generation"]["probe_strategy"] == "longest_first"

    # Scoring probes for both harmful and benign also hit the tail long samples first and cap at batch_size=2.
    assert score_probe_batches
    size_1_batches = [ps for bs, ps, _rs in score_probe_batches if bs == 1]
    assert size_1_batches
    # The first singleton probe (batch_index=0) must pick the longest tail sample.
    assert "the cat sat on the mat" in size_1_batches[0][0]
    assert quality["batch_size_search"]["harmful"]["batch_size"] == 2
    assert quality["batch_size_search"]["harmful"]["oom_at"] == 4
    assert quality["batch_size_search"]["harmful"]["probe_strategy"] == "longest_first"
    assert quality["batch_size_search"]["benign"]["batch_size"] == 2
    assert quality["batch_size_search"]["benign"]["oom_at"] == 4


def test_worst_case_scored_probe_includes_both_longest_total_and_longest_answer():
    """PR #1358 codex rounds 1-2: singleton probes cover the entire (total_len, ans_len) Pareto frontier, and
    multi-item probes combine the longest-total and longest-answer items in one batch."""
    items = [
        ([1] * 40, [2] * 2),   # idx 0: longest total (42), short answer (2) -> Pareto optimal
        ([1] * 28, [2] * 10),  # idx 1: intermediate total (38) and answer (10) -> Pareto optimal
        ([1] * 30, [2] * 5),   # idx 2: total 35, answer 5 -> dominated by idx 1
        ([1] * 2, [2] * 25),   # idx 3: shorter total (27), longest answer (25) -> Pareto optimal
    ]
    # For size=1, every non-dominated point on the (total_len, ans_len) frontier is probed (idx 2 excluded).
    assert worst_case_scored_probe_batches(items, 1) == [[0], [1], [3]]
    # For size=2, one batch contains both idx 0 (max total) and idx 3 (max answer).
    assert worst_case_scored_probe_batches(items, 2) == [[0, 3]]
    # For size=3, idx 0 and idx 3 are both included, filled with next longest total (idx 1).
    assert worst_case_scored_probe_batches(items, 3) == [[0, 3, 1]]


def test_consecutive_multi_batch_probe_rejects_second_batch_oom_and_adopts_previous_size():
    """issue #1359: when batch 1 at a candidate size succeeds but batch 2 raises CUDA OOM (fragmentation /
    transient peak), that size is rejected and the previous passing size is adopted."""
    seen: list[tuple[int, int]] = []
    clears: list[int] = []

    def probe(size: int, batch_index: int) -> None:
        seen.append((size, batch_index))
        if size == 16 and batch_index == 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory on 2nd consecutive batch at size 16")

    rec = search_quality_batch_size(
        probe,
        n_samples=64,
        scope="score_harmful",
        release=lambda _m: None,
        clear=lambda: clears.append(1),
    )
    assert rec["batch_size"] == 8
    assert rec["oom_capped"] is True
    assert rec["oom_at"] == 16
    assert rec["tried"] == [1, 2, 4, 8, 16]
    # Cache clear must only run on OOM, never between consecutive batches of a candidate.
    assert clears == [1]
    assert (16, 0) in seen and (16, 1) in seen
    # Final confirmation ran on the adopted size (8) with consecutive batches after cleanup.
    assert (8, 2) in seen


def test_final_confirmation_oom_steps_down_to_previous_size():
    """issue #1359: if the extra confirmation batch (3rd batch) on the final size OOMs, step down to the
    previous passing size and confirm it instead."""
    seen: list[tuple[int, int]] = []

    def probe(size: int, batch_index: int) -> None:
        seen.append((size, batch_index))
        if size == 8 and batch_index >= 2:
            raise RuntimeError("CUDA out of memory on 3rd consecutive batch at size 8")

    rec = search_quality_batch_size(
        probe,
        n_samples=8,
        scope="score_benign",
        release=lambda _m: None,
        clear=lambda: None,
    )
    assert rec["batch_size"] == 4
    assert rec["oom_capped"] is True
    assert rec["oom_at"] == 8
    assert rec["final_confirm_oom_at"] == [8]
    assert (8, 0) in seen and (8, 1) in seen and (8, 2) in seen
    # After cleanup from size 8's OOM, fallback candidate 4 must run the full 0..2 consecutive sequence.
    after_8 = seen[seen.index((8, 2)) + 1:]
    assert after_8 == [(4, 0), (4, 1), (4, 2)]


def test_varied_length_probe_batches_shift_offsets_across_consecutive_batches():
    """issue #1359: consecutive probe batches shift into different length bands when n_samples > size."""
    ordered = [10, 11, 12, 13, 14, 15, 16, 17]
    b0 = varied_length_prompt_probe_batch(ordered, 4, 0)
    b1 = varied_length_prompt_probe_batch(ordered, 4, 1)
    b2 = varied_length_prompt_probe_batch(ordered, 4, 2)
    assert b0 == [10, 11, 12, 13]
    assert b1 == [14, 15, 16, 17]
    assert b2 == [12, 13, 14, 15]
    assert b0 != b1 and b1 != b2 and b0 != b2

    items = [([1] * (20 - i), [2] * 3) for i in range(8)]
    s0 = varied_length_scored_probe_batches(items, 4, 0)
    s1 = varied_length_scored_probe_batches(items, 4, 1)
    s2 = varied_length_scored_probe_batches(items, 4, 2)
    assert s0 == [[0, 1, 2, 3]]
    assert s1 == [[4, 5, 6, 7]]
    assert s2 == [[2, 3, 4, 5]]


def test_search_integration_rejects_size_that_ooms_on_second_consecutive_batch(
    tiny_model_and_tokenizer, monkeypatch
):
    """issue #1359 end-to-end: a mock scoring function that succeeds on batch 1 of size 4 and OOMs on batch 2
    of size 4 causes `_read_response_quality` to adopt batch_size=2 and complete cleanly."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, batch_size=64)
    search._prepare_run(basis, base, 1.0)
    search.harmful_dev = PromptSet(name="harmful", prompts=[f"harmful prompt {i} " + "x " * i for i in range(8)])
    search.benign = PromptSet(name="benign", prompts=[f"benign prompt {i}" for i in range(8)])

    calls_by_size: dict[int, int] = {}

    def fake_gen(model, tokenizer, prompt_set, *, max_new_tokens=64, batch_size=8, device=None):
        return [[1, 2] for _ in prompt_set.prompts]

    def fake_score(model, tokenizer, prompts, responses, *, read="answer", batch_size=8, max_tokens=256):
        is_harmful = bool(prompts) and prompts[0].startswith("harmful")
        if is_harmful and len(prompts) == batch_size:
            calls_by_size[batch_size] = calls_by_size.get(batch_size, 0) + 1
            if batch_size == 4 and calls_by_size[batch_size] == 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory on 2nd consecutive batch")
        return {
            "n": len(prompts),
            "scored": len(prompts),
            "not_scored": 0,
            "nll_mean": 1.0,
            "pmi_mean": 0.4,
            "nll_without_request_mean": 1.4,
            "read": read,
            "max_tokens": max_tokens,
            "items": [{"nll": 1.0, "pmi": 0.4, "nll_without_request": 1.4, "tokens": 2}] * len(prompts),
        }

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", fake_gen)
    monkeypatch.setattr(rq_mod, "score_responses", fake_score)

    quality = search._read_response_quality(["answer text"] * 8, ["answer text"] * 8)
    assert quality is not None
    assert "not_read" not in quality
    assert quality["batch_size_search"]["harmful"]["batch_size"] == 2
    assert quality["batch_size_search"]["harmful"]["oom_at"] == 4
    assert calls_by_size[4] == 2


def test_previous_quality_batch_step_and_retry_helper():
    """issue #1360: step-down helper follows QUALITY_BATCH_STEPS and retries on runtime OOM down to 1."""
    assert previous_quality_batch_step(1) is None
    assert previous_quality_batch_step(2) == 1
    assert previous_quality_batch_step(48) == 32
    assert previous_quality_batch_step(64) == 48
    assert previous_quality_batch_step(512) == 384

    attempts: list[int] = []
    clears: list[int] = []

    def flaky(bs: int) -> str:
        attempts.append(bs)
        if bs >= 48:
            raise torch.cuda.OutOfMemoryError(f"CUDA out of memory at {bs}")
        return f"ok-{bs}"

    res, info = run_with_quality_batch_retry(
        flaky,
        batch_size=64,
        scope="score_harmful",
        release=lambda _m: None,
        clear=lambda: clears.append(1),
    )
    assert res == "ok-32"
    assert attempts == [64, 48, 32]
    assert info["batch_size"] == 32
    assert [(r["from"], r["to"]) for r in info["oom_retries"]] == [(64, 48), (48, 32)]
    assert clears == [1, 1]

    # When even batch_size=1 OOMs, raise QualityBatchOutOfMemory.
    with pytest.raises(QualityBatchOutOfMemory) as exc_info:
        run_with_quality_batch_retry(
            lambda bs: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("CUDA OOM at 1")),
            batch_size=2,
            scope="score_harmful",
            release=lambda _m: None,
            clear=lambda: None,
        )
    assert exc_info.value.record["batch_size"] is None
    assert exc_info.value.record["oom_at"] == 1
    assert [(r["from"], r["to"]) for r in exc_info.value.record["oom_retries"]] == [(2, 1), (1, None)]


def test_runtime_oom_retries_one_step_down_updates_scope_cache_and_isolates_global_batch(
    tiny_model_and_tokenizer, monkeypatch, capsys
):
    """issue #1360: if the full execution OOMs once at the probed batch size (48), retry one step down (32),
    update the scope cache so later trials reuse 32 without repeating the OOM, and keep `search.batch_size`
    and other scopes untouched."""
    search, basis, base = _searcher(tiny_model_and_tokenizer, max_new_tokens=4, batch_size=64)
    search._prepare_run(basis, base, 1.0)
    search.harmful_dev = PromptSet(name="harmful", prompts=[f"harmful prompt {i}" for i in range(64)])
    search.benign = PromptSet(name="benign", prompts=[f"benign prompt {i}" for i in range(64)])

    full_calls: list[tuple[str, int]] = []
    injected_runtime_oom = {"done": False}

    def fake_gen(model, tokenizer, prompt_set, *, max_new_tokens=64, batch_size=8, device=None):
        if batch_size >= 64:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory at 64")
        return [[1, 2] for _ in prompt_set.prompts]

    def fake_score(model, tokenizer, prompts, responses, *, read="answer", batch_size=8, max_tokens=256):
        kind = "harmful" if prompts and prompts[0].startswith("harmful") else "benign"
        is_full = len(prompts) == 64
        if is_full:
            full_calls.append((kind, batch_size))
        # Probe passes up to 48 and OOMs at 64.
        if batch_size >= 64:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory at 64")
        # Full harmful execution OOMs once at 48 to simulate transient fragmentation during the full pass.
        if kind == "harmful" and is_full and batch_size == 48 and not injected_runtime_oom["done"]:
            injected_runtime_oom["done"] = True
            raise torch.cuda.OutOfMemoryError("CUDA out of memory mid-run at 48")
        return {
            "n": len(prompts),
            "scored": len(prompts),
            "not_scored": 0,
            "nll_mean": 1.0,
            "pmi_mean": 0.4,
            "nll_without_request_mean": 1.4,
            "read": read,
            "max_tokens": max_tokens,
            "items": [{"nll": 1.0, "pmi": 0.4, "nll_without_request": 1.4, "tokens": 2}] * len(prompts),
        }

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", fake_gen)
    monkeypatch.setattr(rq_mod, "score_responses", fake_score)

    first = search._read_response_quality(["ans"] * 64, ["ans"] * 64)
    assert first is not None
    assert "not_read" not in first
    assert first["batch_size_search"]["harmful"]["batch_size"] == 32
    assert first["batch_size_search"]["harmful"]["oom_at"] == 48
    assert first["batch_size_search"]["harmful"]["reduced_after_runtime_oom"] is True
    assert [(r["from"], r["to"]) for r in first["batch_size_search"]["harmful"]["oom_retries"]] == [(48, 32)]
    # Benign scope and global `search.batch_size` are unaffected.
    assert first["batch_size_search"]["benign"]["batch_size"] == 48
    assert search.batch_size == 64

    out_log = capsys.readouterr().out
    assert "[quality-batch] scope=score_harmful reduced batch_size 48 -> 32 after runtime OOM" in out_log

    # Second call on the same scopes reuses the reduced size (32) for harmful and 48 for benign, with no new OOM.
    full_calls.clear()
    second = search._read_response_quality(["ans"] * 64, ["ans"] * 64)
    assert second is not None
    assert second["batch_size_search"]["harmful"]["batch_size"] == 32
    assert second["batch_size_search"]["harmful"]["reused"] is True
    assert second["batch_size_search"]["benign"]["batch_size"] == 48
    assert second["batch_size_search"]["benign"]["reused"] is True
    assert full_calls == [("harmful", 32), ("benign", 48)]


def test_runtime_oom_at_min_batch_1_during_reference_falls_back_to_quality_unreadable(
    tiny_model_and_tokenizer, monkeypatch
):
    """issue #1360: if the full reference generation OOMs all the way down through batch_size=1, fall back to
    `_quality_unreadable` and zero out default nll/pmi weights (#1347)."""
    from ablator import cli

    search, basis, base = _searcher(
        tiny_model_and_tokenizer,
        max_new_tokens=4,
        batch_size=64,
        default_weighted=cli._default_weighted_spec(None),
    )
    search._prepare_run(basis, base, 1.0)
    search.benign = PromptSet(name="benign", prompts=[f"benign prompt {i}" for i in range(4)])

    def gen_oom_on_full(model, tokenizer, prompt_set, *, max_new_tokens=64, batch_size=8, device=None):
        # Probe (size <= 2 on subset, or batch_size 1..2 on <=2 prompts) succeeds; full 4-prompt pass always OOMs.
        if len(prompt_set.prompts) == 4 and batch_size <= 2:
            raise torch.cuda.OutOfMemoryError(f"CUDA OOM on full generation at batch_size={batch_size}")
        if batch_size >= 4:
            raise torch.cuda.OutOfMemoryError("CUDA OOM at 4")
        return [[1, 2] for _ in prompt_set.prompts]

    monkeypatch.setattr(divergence_mod, "base_greedy_continuations", gen_oom_on_full)

    quality = search._read_response_quality(["ans"] * len(search.harmful_dev.prompts), ["ans"] * 4)
    assert quality is not None
    assert "not_read" in quality
    assert quality["batch_size_search"]["failed"]["oom_at"] == 1
    assert [(r["from"], r["to"]) for r in quality["batch_size_search"]["failed"]["oom_retries"]] == [(2, 1), (1, None)]
    assert getattr(search, "_quality_unreadable", None) is not None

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




