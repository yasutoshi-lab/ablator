"""Comprehensive unit, mathematical exactness, guard, capability, and manifest tests for issue #1418:
Ocyroe LSE-decomposed tree verification, CalTree 29-param LR + allocator, QuotaAccept 1-D root-finding,
Self-Sampling GVR exact Top-K, OVERTONE/Qwen3.6/Qwen4/CalTree/DMTP/FuseSpec guards, and manifest audits.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch

from ablator import backend, serve
from ablator import manifest as manifest_mod
from ablator.artifacts import artifact_hashes
from ablator.speculative_decode import (
    CALTREE_HARD_DISABLE_BATCH,
    CALTREE_NUM_PARAMETERS,
    CALTREE_RECOMMENDED_MAX_BATCH,
    GDN_IDENTITY_ROLLBACK_CONTRACT,
    CalTreeCalibrator,
    CalTreeCandidate,
    allocate_caltree_budget,
    allocate_frequency_ratio_budget,
    build_speculative_audit_record,
    build_tree_attention_mask,
    dense_reference_tree_attention,
    evaluate_speculative_decoding_policy,
    greedy_k_seq_acceptance_prob,
    gvr_exact_topk,
    is_kimi_k3_model,
    is_qwen4_model,
    is_qwen36_model,
    k_seq_acceptance_prob,
    ocyroe_decomposed_tree_attention,
    ocyroe_merge_lse,
    quota_accept_marginal_distribution,
    quota_accept_solve_lambda,
    quota_accept_verify_step,
    record_speculative_audit_to_manifest,
    run_speculative_verification_audit,
    verify_gdn_identity_transition,
    verify_gvr_exact_topk_parity,
    verify_ocyroe_tree_parity,
)

REV_A = "a" * 40


# ---------------------------------------------------------------------------
# 1. Ocyroe Log-Sum-Exp Decomposed Tree Verification (arXiv:2612.26162)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,parents",
    [
        ("single_node", [-1]),
        ("chain_6", [-1, 0, 1, 2, 3, 4]),
        ("wide_tree", [-1, 0, 0, 0, 0, 0, 0]),
        ("deep_branching", [-1, 0, 0, 1, 1, 2, 3, 3, 5, 6, 8, 9]),
        ("multi_root_forest", [-1, 0, 1, -1, 3, 3, -1]),
    ],
)
@pytest.mark.parametrize("prefix_len", [0, 1, 64, 512])
def test_ocyroe_lse_decomposed_matches_dense_reference_across_topologies_and_prefixes(name, parents, prefix_len):
    """Ocyroe decomposed tree attention matches dense [prefix | tree] reference in FP32 and BF16."""
    gen = torch.Generator().manual_seed(1418 + prefix_len + len(parents))
    b, h_q, h_kv, l_t, d_k, d_v = 2, 4, 2, len(parents), 16, 20
    vocab = 64

    q = torch.randn((b, h_q, l_t, d_k), generator=gen)
    kp = torch.randn((b, h_kv, prefix_len, d_k), generator=gen)
    vp = torch.randn((b, h_kv, prefix_len, d_v), generator=gen)
    ks = torch.randn((b, h_kv, l_t, d_k), generator=gen)
    vs = torch.randn((b, h_kv, l_t, d_v), generator=gen)
    lm_head = torch.randn((vocab, h_q * d_v), generator=gen) * 0.5
    tree_mask = build_tree_attention_mask(parents)

    parity = verify_ocyroe_tree_parity(
        q, kp, vp, ks, vs, tree_mask, lm_head_weight=lm_head, prefix_chunk_size=128
    )
    assert parity["fp32_exact_within_tol"] is True, f"{name} prefix={prefix_len}: {parity}"
    assert parity["fp32_max_abs_diff"] < 1e-5
    assert parity["fp32_lse_max_abs_diff"] < 1e-5
    assert parity["bf16_within_tol"] is True
    assert parity["bf16_kernel_within_tol"] is True
    assert parity["bf16_dec_greedy_exact_match"] is True
    assert parity["bf16_kernel_greedy_exact_match"] is True
    assert parity["bf16_greedy_exact_match"] is True
    assert parity["bf16_max_abs_logit_diff"] is not None
    assert parity["bf16_kernel_max_abs_logit_diff"] is not None
    assert parity["bf16_max_abs_logit_diff"] < 1e-2
    assert parity["exact_match"] is True
    assert parity["projection_mode"] == "lm_head_logits"


def test_ocyroe_kernel_rounded_greedy_mismatch_is_caught():
    """verify_ocyroe_tree_parity projects BOTH o_dec_bf16 and o_kernel_bf16 and catches kernel-branch greedy flips."""
    # Exact BF16 round-to-even construction:
    # o_p = (1.0078125 + 1.0078125 + 1.015625)/3 = 1.0104167 -> rounds to 1.0078125 in BF16.
    # Dense / FP32 merge: (1.0078125*2 + 1.015625*2)/4 = 1.01171875 -> rounds to 1.015625 in BF16 (tok1 > tok0).
    # Kernel BF16-rounded merge: (3*1.0078125 + 1.015625)/4 = 1.009765625 -> rounds to 1.0078125 (tie -> tok0).
    q = torch.zeros((1, 1, 1, 2), dtype=torch.bfloat16)
    kp = torch.zeros((1, 1, 3, 2), dtype=torch.bfloat16)
    ks = torch.zeros((1, 1, 1, 2), dtype=torch.bfloat16)
    mask = torch.ones((1, 1), dtype=torch.bool)
    vp = torch.tensor([[[[1.0078125, 1.0], [1.0078125, 1.0], [1.015625, 1.0]]]], dtype=torch.bfloat16)
    vs = torch.tensor([[[[1.015625, 1.0]]]], dtype=torch.bfloat16)
    lm_head = torch.tensor([[0.0, 1.0078125], [1.0, 0.0]], dtype=torch.bfloat16)
    parity = verify_ocyroe_tree_parity(q, kp, vp, ks, vs, mask, lm_head_weight=lm_head)
    assert parity["bf16_kernel_within_tol"] is True
    assert parity["bf16_dec_greedy_exact_match"] is True
    assert parity["bf16_kernel_greedy_exact_match"] is False
    assert parity["bf16_greedy_exact_match"] is False
    assert parity["exact_match"] is False


def test_ocyroe_long_prefix_chunked_streaming_3d_shape_and_large_v_scale():
    """Chunked prefix online LSE matches dense reference on 3D tensors and large-magnitude BF16 V values."""
    gen = torch.Generator().manual_seed(2026)
    h_q, h_kv, l_p, l_t, d = 4, 4, 2048, 10, 32
    parents = [-1, 0, 0, 1, 2, 2, 3, 4, 5, 7]
    tree_mask = build_tree_attention_mask(parents)

    q = torch.randn((h_q, l_t, d), generator=gen)
    kp = torch.randn((h_kv, l_p, d), generator=gen)
    vp = torch.randn((h_kv, l_p, d), generator=gen) * 64.0  # Large |O| exercises FP32/BF16 relative tolerance
    ks = torch.randn((h_kv, l_t, d), generator=gen)
    vs = torch.randn((h_kv, l_t, d), generator=gen) * 64.0

    o_chunk, lse_chunk = ocyroe_decomposed_tree_attention(
        q, kp, vp, ks, vs, tree_mask, prefix_chunk_size=256
    )
    o_single, _lse_single = ocyroe_decomposed_tree_attention(
        q, kp, vp, ks, vs, tree_mask, prefix_chunk_size=None
    )
    o_ref, lse_ref = dense_reference_tree_attention(q, kp, vp, ks, vs, tree_mask)

    assert o_chunk.shape == (h_q, l_t, d)
    assert lse_chunk.shape == (h_q, l_t)
    assert torch.allclose(o_chunk, o_ref, atol=1e-5, rtol=1e-5)
    assert float((lse_chunk - lse_ref).abs().max().item()) < 1e-5
    assert torch.allclose(o_chunk, o_single, atol=1e-5, rtol=1e-5)

    # Without lm_head_weight, greedy token match is reported as None (not mislabelled from hidden argmax)
    parity = verify_ocyroe_tree_parity(q, kp, vp, ks, vs, tree_mask, prefix_chunk_size=256)
    assert parity["exact_match"] is True
    assert parity["bf16_within_tol"] is True
    assert parity["bf16_kernel_within_tol"] is True
    assert parity["bf16_greedy_exact_match"] is None
    assert parity["bf16_hidden_argmax_match"] is True
    assert parity["projection_mode"] == "attention_output_only"


def test_ocyroe_disconnected_all_masked_rows_and_extreme_logits_no_nan():
    """All-masked suffix rows, empty prefix + all-masked rows, and large logits stay exact with zero NaN."""
    gen = torch.Generator().manual_seed(99)
    b, h, l_t, d = 1, 2, 5, 8
    tree_mask = build_tree_attention_mask([-1, 0, 1, 0, 3])
    tree_mask[2, :] = False
    tree_mask[4, :] = False

    q = torch.randn((b, h, l_t, d), generator=gen) * 8.0
    ks = torch.randn((b, h, l_t, d), generator=gen) * 8.0
    vs = torch.randn((b, h, l_t, d), generator=gen)

    # Case A: non-empty prefix -> disconnected suffix rows fall back cleanly to prefix attention
    kp = torch.randn((b, h, 32, d), generator=gen) * 8.0
    vp = torch.randn((b, h, 32, d), generator=gen)
    parity_with_prefix = verify_ocyroe_tree_parity(q, kp, vp, ks, vs, tree_mask)
    assert parity_with_prefix["exact_match"] is True
    assert parity_with_prefix["fp32_max_abs_diff"] < 1e-5

    # Case B: empty prefix + all-masked suffix rows -> exact 0 output and -inf LSE, zero NaNs
    kp_empty = torch.empty((b, h, 0, d))
    vp_empty = torch.empty((b, h, 0, d))
    o_dec, lse_dec = ocyroe_decomposed_tree_attention(q, kp_empty, vp_empty, ks, vs, tree_mask)
    o_ref, lse_ref = dense_reference_tree_attention(q, kp_empty, vp_empty, ks, vs, tree_mask)

    assert not torch.isnan(o_dec).any()
    assert not torch.isnan(lse_dec).any()
    assert torch.all(o_dec[:, :, 2, :] == 0.0)
    assert torch.all(torch.isneginf(lse_dec[:, :, 2]))
    assert torch.all(torch.isneginf(lse_dec[:, :, 4]))
    assert torch.equal(torch.isneginf(lse_dec), torch.isneginf(lse_ref))
    assert float((o_dec - o_ref).abs().max().item()) < 1e-5

    # Direct ocyroe_merge_lse NaN immunity even if a -inf branch carries garbage NaN in O
    o_nan = torch.full((1, 2, 3, 4), float("nan"))
    lse_neginf = torch.full((1, 2, 3), float("-inf"))
    o_valid = torch.ones((1, 2, 3, 4)) * 2.5
    lse_valid = torch.full((1, 2, 3), 1.25)
    merged_o, merged_lse = ocyroe_merge_lse(o_nan, lse_neginf, o_valid, lse_valid)
    assert not torch.isnan(merged_o).any()
    assert torch.allclose(merged_o, o_valid)
    assert torch.allclose(merged_lse, lse_valid)


def test_ocyroe_mask_and_input_validation():
    """Invalid tree masks (cycles, self-loops, non-bool dtype) raise clear ValueErrors."""
    with pytest.raises(ValueError, match="own parent"):
        build_tree_attention_mask([0])
    with pytest.raises(ValueError, match="cycle"):
        build_tree_attention_mask([1, 0])
    with pytest.raises(ValueError, match="out of range"):
        build_tree_attention_mask([-1, 5])

    q = torch.randn((1, 2, 3, 4))
    float_mask = torch.ones((3, 3), dtype=torch.float32)
    with pytest.raises(ValueError, match="torch.bool"):
        ocyroe_decomposed_tree_attention(q, q, q, q, q, float_mask)


# ---------------------------------------------------------------------------
# 2A. CalTree 29-Parameter Calibrator & Optimal Tree Budget Allocator
# ---------------------------------------------------------------------------


def test_caltree_29_param_calibrator_fit_and_calibration():
    """CalTreeCalibrator fits all 29 logistic regression parameters deterministically and improves calibration."""
    assert CALTREE_NUM_PARAMETERS == 29
    rng = np.random.default_rng(1418)
    n_samples = 1500
    x = rng.normal(0.0, 0.7, size=(n_samples, CALTREE_NUM_PARAMETERS))
    x[:, 0] = 1.0  # intercept feature

    true_w = rng.normal(0.0, 0.6, size=CALTREE_NUM_PARAMETERS)
    true_w[0] = -0.3
    true_p = 1.0 / (1.0 + np.exp(-np.clip(x @ true_w, -30.0, 30.0)))
    y = (rng.random(n_samples) < true_p).astype(np.float64)

    cal = CalTreeCalibrator()
    uncal_metrics = cal.calibration_metrics(x, y)
    fit_res = cal.fit(x, y, l2_reg=1e-4)

    assert fit_res["converged"] is True
    assert cal.weights.shape == (29,)
    assert fit_res["nll"] < uncal_metrics["nll"]
    assert fit_res["brier_score"] < uncal_metrics["brier_score"]
    assert fit_res["ece"] < 0.05

    # Exact determinism across fits
    cal2 = CalTreeCalibrator()
    cal2.fit(x, y, l2_reg=1e-4)
    assert np.allclose(cal.weights, cal2.weights, atol=1e-12)

    with pytest.raises(ValueError, match="29 weights"):
        CalTreeCalibrator(weights=np.zeros(28))


def test_caltree_sibling_mutual_exclusivity_normalization_bounds_expected_tokens():
    """Sibling conditional acceptance probabilities sharing a parent sum to <= 1.0 (depth-1 tree E[acc] <= 1.0)."""
    # 8 high-confidence depth-1 siblings under the same prefix (mutually exclusive next-token outcomes)
    siblings = [
        CalTreeCandidate(
            node_id=i,
            parent_id=-1,
            token_id=200 + i,
            depth=1,
            match_len=64,
            freq_count=50.0,
            total_sibling_freq=400.0,
            recency_distance=1,
            num_siblings=8,
            sibling_rank=i,
            unique_continuations=1,
            sibling_entropy=0.05,
            is_exact_longest_match=True,
            is_in_recent_window=True,
            is_code_or_structured_token=True,
        )
        for i in range(8)
    ]
    res = allocate_caltree_budget(siblings, budget=8, batch_size=1)
    assert len(res["selected_node_ids"]) == 8
    # Depth-1 tree can accept AT MOST 1.0 token in expectation!
    assert sum(res["conditional_accept_probs"].values()) <= 1.0 + 1e-12
    assert res["expected_accepted_tokens"] <= 1.0 + 1e-12


def test_caltree_allocator_beats_naive_1_over_k_frequency_ratio():
    """CalTree fixes the 1/K frequency-ratio suboptimality by allocating budget to high-acceptance continuations."""
    # Construct K = 8 candidate branches of depth 8 each (64 nodes total), budget M = 10.
    # Branch 0: recent, long exact suffix match, low entropy -> high true acceptance (0.90 at root, 0.92 along chain).
    # Branches 1..7: stale, short match, high entropy -> low true acceptance (0.01 each at root, 0.05 along chain),
    #                but identical raw freq_count = 10 so naive frequency-ratio splits budget 1/8 each!
    k_branches = 8
    chain_len = 8
    budget = 10

    candidates: list[CalTreeCandidate] = []
    true_cond_probs: dict[int, float] = {}
    nid = 0
    for b_idx in range(k_branches):
        is_good = b_idx == 0
        prev_id = -1
        for step in range(1, chain_len + 1):
            cand = CalTreeCandidate(
                node_id=nid,
                parent_id=prev_id,
                token_id=100 + nid,
                depth=step,
                match_len=32 if is_good else 1,
                freq_count=10.0,
                total_sibling_freq=80.0 if step == 1 else 10.0,
                recency_distance=2 if is_good else 4000,
                num_siblings=k_branches if step == 1 else 1,
                sibling_rank=0 if is_good else b_idx,
                unique_continuations=1 if is_good else 32,
                sibling_entropy=0.1 if is_good else 3.2,
                is_exact_longest_match=is_good,
                is_in_recent_window=is_good,
                is_code_or_structured_token=is_good,
                context_len=4096,
                generated_len=128,
                post_edit=True,
            )
            candidates.append(cand)
            if step == 1:
                true_cond_probs[nid] = 0.90 if is_good else 0.01
            else:
                true_cond_probs[nid] = 0.92 if is_good else 0.05
            prev_id = nid
            nid += 1

    cal = CalTreeCalibrator()
    cal_res = allocate_caltree_budget(candidates, budget=budget, calibrator=cal, batch_size=4)
    freq_res = allocate_frequency_ratio_budget(
        candidates, budget=budget, true_conditional_probs=true_cond_probs, calibrator=cal
    )

    assert cal_res["disabled_by_batch_guard"] is False
    assert cal_res["require_bf16_parity_audit"] is True
    assert len(cal_res["selected_node_ids"]) == budget
    assert cal_res["tree_mask"].shape == (budget, budget)
    assert cal_res["tree_mask"].dtype == torch.bool

    # Verify prefix-closure: every selected non-root node has its parent selected
    by_id = {c.node_id: c for c in candidates}
    selected_set = set(cal_res["selected_node_ids"])
    for sel_id in cal_res["selected_node_ids"]:
        p_id = by_id[sel_id].parent_id
        if p_id != -1:
            assert p_id in selected_set

    # Evaluate true expected accepted tokens under true_cond_probs (roots sum to 0.97 <= 1.0)
    def _true_expected(selected_ids: list[int]) -> float:
        path_p: dict[int, float] = {}
        for c in candidates:
            path_p[c.node_id] = (1.0 if c.parent_id == -1 else path_p[c.parent_id]) * true_cond_probs[c.node_id]
        return sum(path_p[i] for i in selected_ids)

    cal_true_exp = _true_expected(cal_res["selected_node_ids"])
    freq_true_exp = _true_expected(freq_res["selected_node_ids"])
    assert cal_true_exp > 2.5 * freq_true_exp

    # Deep chain > recursion limit (iterative subtree sizing must not hit RecursionError)
    deep_chain = [CalTreeCandidate(node_id=i, parent_id=i - 1, token_id=i, depth=i + 1) for i in range(1500)]
    deep_freq = allocate_frequency_ratio_budget(deep_chain, budget=16)
    assert len(deep_freq["selected_node_ids"]) == 16

    # Plug CalTree's generated tree_mask directly into Ocyroe attention seamlessly
    q = torch.randn((1, 2, budget, 8))
    kp = torch.randn((1, 2, 16, 8))
    parity = verify_ocyroe_tree_parity(q, kp, kp, q, q, cal_res["tree_mask"])
    assert parity["exact_match"] is True


def test_caltree_large_batch_auto_disable_and_bf16_audit_guards():
    """CalTree enforces B >= 16 disable/refuse guard, warns for 8 < B < 16, and flags BF16 parity audit."""
    cands = [CalTreeCandidate(node_id=0, parent_id=-1, token_id=42)]

    # B == 16 auto-disables cleanly in default mode
    disabled = allocate_caltree_budget(cands, budget=4, batch_size=CALTREE_HARD_DISABLE_BATCH)
    assert disabled["disabled_by_batch_guard"] is True
    assert disabled["selected_node_ids"] == []
    assert disabled["recommended_method"] == "ar"
    assert disabled["require_bf16_parity_audit"] is True

    # B == 32 raises ValueError in strict raise mode
    with pytest.raises(ValueError, match="B >= 16"):
        allocate_caltree_budget(cands, budget=4, batch_size=32, batch_guard_mode="raise")

    # 8 < B < 16 succeeds with post-edit warning
    warned = allocate_caltree_budget(cands, budget=4, batch_size=CALTREE_RECOMMENDED_MAX_BATCH + 4)
    assert warned["disabled_by_batch_guard"] is False
    assert any("B <= 8" in w for w in warned["warnings"])

    # bf16_parity_verified=False refuses CalTree even at B == 1
    with pytest.raises(ValueError, match="bf16_parity_verified=False"):
        allocate_caltree_budget(cands, budget=4, batch_size=1, bf16_parity_verified=False)


# ---------------------------------------------------------------------------
# 2B. QuotaAccept: 1-D Root-Finder & Exact Target Distribution Preservation
# ---------------------------------------------------------------------------


def test_quota_accept_closed_form_counterexamples_beat_both_spectr_and_greedy_k_seq():
    """Hand-verified 2-token examples prove QuotaAccept beats BOTH SpecTr Alg. 3 K-SEQ and greedy K-SEQ."""
    # Example 1: p = (0.8, 0.2), q = (0.2, 0.8), K = 2
    # Greedy K-SEQ = 0.5200; SpecTr Alg. 3 K-SEQ = 0.536205; QuotaAccept = 0.5600 (exact OT bound!)
    p1 = np.array([0.8, 0.2])
    q1 = np.array([0.2, 0.8])
    plan1 = quota_accept_solve_lambda(p1, q1, k=2)
    spectr1 = k_seq_acceptance_prob(p1, q1, k=2)
    greedy1 = greedy_k_seq_acceptance_prob(p1, q1, k=2)
    marg1 = quota_accept_marginal_distribution(plan1, q1)

    assert plan1.converged is True
    assert abs(greedy1["acceptance_prob"] - 0.52) < 1e-12
    assert abs(spectr1["acceptance_prob"] - 0.536204993518133) < 1e-9
    assert abs(plan1.acceptance_prob - 0.56) < 1e-10
    assert plan1.acceptance_prob > spectr1["acceptance_prob"] > greedy1["acceptance_prob"]
    assert float(np.max(np.abs(marg1 - p1))) < 1e-12

    # Example 2: p = (0.15, 0.85), q = (0.1, 0.9), K = 2 -> QuotaAccept = 1.000 vs SpecTr = 0.9679 vs greedy = 0.955
    p2 = np.array([0.15, 0.85])
    q2 = np.array([0.10, 0.90])
    plan2 = quota_accept_solve_lambda(p2, q2, k=2)
    spectr2 = k_seq_acceptance_prob(p2, q2, k=2)
    greedy2 = greedy_k_seq_acceptance_prob(p2, q2, k=2)
    marg2 = quota_accept_marginal_distribution(plan2, q2)

    assert abs(greedy2["acceptance_prob"] - 0.955) < 1e-12
    assert abs(plan2.acceptance_prob - 1.0) < 1e-10
    assert plan2.acceptance_prob > spectr2["acceptance_prob"] + 0.03
    assert float(np.max(np.abs(marg2 - p2))) < 1e-12


def test_quota_accept_analytical_exact_distribution_and_dominance_over_spectr_k_seq():
    """Across random, skewed, partial-zero, and degenerate distributions, QuotaAccept preserves p to < 1e-12
    and always matches or beats SpecTr Alg. 3 K-SEQ (and greedy K-SEQ) acceptance probability."""
    rng = np.random.default_rng(202612)
    test_cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("identical", np.array([0.5, 0.3, 0.2]), np.array([0.5, 0.3, 0.2])),
        ("disjoint", np.array([0.6, 0.4, 0.0, 0.0]), np.array([0.0, 0.0, 0.7, 0.3])),
        ("one_hot_target", np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.25, 0.25, 0.25, 0.25])),
        ("one_hot_draft", np.array([0.3, 0.4, 0.2, 0.1]), np.array([1.0, 0.0, 0.0, 0.0])),
        ("partial_zeros", np.array([0.7, 0.2, 0.1, 0.0, 0.0]), np.array([0.1, 0.0, 0.4, 0.5, 0.0])),
        ("skewed_zipf", np.array([0.65, 0.20, 0.08, 0.04, 0.02, 0.01]), np.array([0.05, 0.35, 0.30, 0.15, 0.10, 0.05])),
    ]
    for i in range(25):
        v = int(rng.integers(4, 32))
        p = rng.dirichlet(np.full(v, 0.4))
        q = rng.dirichlet(np.full(v, 0.4))
        test_cases.append((f"dirichlet_{i}", p, q))

    strict_wins_vs_spectr = 0
    for name, p, q in test_cases:
        for k in (1, 2, 3, 5):
            plan = quota_accept_solve_lambda(p, q, k=k)
            kseq = k_seq_acceptance_prob(p, q, k=k)
            marg = quota_accept_marginal_distribution(plan, q)

            max_err = float(np.max(np.abs(marg - p)))
            assert max_err < 1e-12, f"{name} k={k}: marginal distribution err={max_err}"
            assert np.all(plan.step_accept_probs >= 0.0)
            assert np.all(plan.step_accept_probs <= 1.0)
            assert plan.acceptance_prob >= kseq["acceptance_prob"] - 1e-11, (
                f"{name} k={k}: quota={plan.acceptance_prob} < spectr_kseq={kseq['acceptance_prob']}"
            )
            assert plan.acceptance_prob >= kseq["greedy_acceptance_prob"] - 1e-11
            if k >= 2 and plan.acceptance_prob > kseq["acceptance_prob"] + 1e-6:
                strict_wins_vs_spectr += 1

    # Must strictly beat even optimal-rho SpecTr K-SEQ across a majority of multi-candidate test cases
    assert strict_wins_vs_spectr >= 40


def test_quota_accept_verify_step_monte_carlo_and_scope_guards():
    """QuotaAccept runtime verifier matches exact target distribution empirically and enforces B == 1 / greedy rules."""
    p = np.array([0.55, 0.25, 0.15, 0.05])
    q = np.array([0.15, 0.45, 0.25, 0.15])
    k = 3
    plan = quota_accept_solve_lambda(p, q, k=k)

    rng = np.random.default_rng(777)
    # First verify internal plan solving path (plan=None) on a single step
    single_step = quota_accept_verify_step(p, q, [0, 1, 2], rng=rng, temperature=1.0, batch_size=1)
    assert single_step["plan"] is not None
    assert abs(single_step["plan"].acceptance_prob - plan.acceptance_prob) < 1e-12

    # Then run fast 30,000-trial Monte Carlo reusing the pre-solved plan
    n_trials = 30_000
    counts = np.zeros(len(p), dtype=np.int64)
    accepted_count = 0
    for _ in range(n_trials):
        cands = rng.choice(len(p), size=k, replace=True, p=q).tolist()
        step = quota_accept_verify_step(p, q, cands, rng=rng, temperature=1.0, batch_size=1, plan=plan)
        counts[step["emitted_token"]] += 1
        if step["accepted"]:
            accepted_count += 1

    emp_p = counts / float(n_trials)
    tv_dist = 0.5 * float(np.sum(np.abs(emp_p - p)))
    emp_acc = accepted_count / float(n_trials)
    assert tv_dist < 0.015
    assert abs(emp_acc - plan.acceptance_prob) < 0.015

    # Deterministic greedy exact match at temperature == 0.0
    logits = np.array([-1.0, 4.2, 2.5, 0.1])
    hit = quota_accept_verify_step(None, None, [0, 1, 2], temperature=0.0, target_logits=logits)
    assert hit["mode"] == "greedy_exact_match"
    assert hit["accepted"] is True
    assert hit["accepted_index"] == 1
    assert hit["emitted_token"] == 1

    miss = quota_accept_verify_step(None, None, [0, 2, 3], temperature=0.0, target_logits=logits)
    assert miss["accepted"] is False
    assert miss["emitted_token"] == 1

    # Ambiguous p + target_logits refused
    with pytest.raises(ValueError, match="not both"):
        quota_accept_verify_step(p, q, [0, 1], temperature=1.0, target_logits=logits)

    # Stale / mismatched precomputed plan refused (cannot silently violate exact target distribution)
    p_other = np.array([0.10, 0.10, 0.10, 0.70])
    with pytest.raises(ValueError, match="different target/draft distributions"):
        quota_accept_verify_step(p_other, q, [0, 1, 2], rng=rng, temperature=1.0, plan=plan)
    with pytest.raises(ValueError, match="different target/draft distributions"):
        quota_accept_verify_step(None, q, [0, 1, 2], rng=rng, temperature=0.7, target_logits=logits, plan=plan)

    # Validated scope guard: batch_size > 1 refused by default
    with pytest.raises(ValueError, match="batch_size == 1"):
        quota_accept_verify_step(p, q, [0, 1], temperature=1.0, batch_size=2)
    with pytest.raises(ValueError, match="temperature"):
        quota_accept_verify_step(p, q, [0, 1], temperature=-0.1, batch_size=1)


# ---------------------------------------------------------------------------
# 3. Self-Sampling GVR Exact Top-K & Backend Runtime Capability Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_gvr_exact_topk_parity_random_and_ties(dtype):
    """Self-Sampling GVR exact Top-K matches canonical reference Top-K on FP32, BF16, and FP64."""
    gen = torch.Generator().manual_seed(38217)
    scores = torch.randn((2, 3, 4096), generator=gen).to(dtype)
    parity = verify_gvr_exact_topk_parity(scores, k=256)
    assert parity["exact_match"] is True
    assert parity["exact_value_match"] is True
    assert parity["exact_index_match"] is True
    assert parity["exact_set_match"] is True
    assert parity["stateless_deterministic"] is True

    tied = torch.randint(0, 8, (2, 2048), generator=gen).to(dtype)
    tied_parity = verify_gvr_exact_topk_parity(tied, k=512)
    assert tied_parity["exact_match"] is True
    assert tied_parity["max_ties_at_threshold"] > 50


def test_gvr_exact_topk_float64_precision_and_edge_cases():
    """GVR exact Top-K preserves float64 & int64 ordering precision and handles k=0, n=0, periodic spikes."""
    # Float64 near-tie that float32 truncation would collapse (1.0 vs 1.00000001)
    f64_near = torch.tensor([1.0, 1.00000001], dtype=torch.float64)
    vals64, idx64 = gvr_exact_topk(f64_near, k=1)
    assert int(idx64[0].item()) == 1
    assert float(vals64[0].item()) == 1.00000001
    assert verify_gvr_exact_topk_parity(f64_near, k=1)["exact_match"] is True

    # Large int64 precision beyond float32 mantissa
    i64_near = torch.tensor([2**53, 2**53 + 1, 2**53 - 1], dtype=torch.int64)
    assert verify_gvr_exact_topk_parity(i64_near, k=2)["exact_match"] is True

    # All-equal scores
    eq = torch.full((1024,), 3.5, dtype=torch.bfloat16)
    vals, idx = gvr_exact_topk(eq, k=64)
    assert torch.equal(idx, torch.arange(64, dtype=torch.long))
    assert torch.all(vals == 3.5)

    # Adversarial periodic spikes hidden off the stride grid + -inf entries
    adv = torch.full((4096,), -10.0, dtype=torch.float32)
    adv[100:200] = float("-inf")
    spike_indices = torch.arange(3, 4096, 19)
    adv[spike_indices] = 50.0 + (spike_indices.float() * 1e-4)
    assert verify_gvr_exact_topk_parity(adv, k=128)["exact_match"] is True

    # k == 0, n == 0, and k == N (including verify_gvr_exact_topk_parity with k == 0 / n == 0)
    v0, i0 = gvr_exact_topk(adv, k=0)
    assert v0.shape == (0,) and i0.shape == (0,)
    assert verify_gvr_exact_topk_parity(adv, k=0)["exact_match"] is True
    empty_2d = torch.empty((2, 0), dtype=torch.float32)
    ve, ie = gvr_exact_topk(empty_2d, k=0)
    assert ve.shape == (2, 0) and ie.shape == (2, 0)
    assert verify_gvr_exact_topk_parity(empty_2d, k=0)["exact_match"] is True
    assert verify_gvr_exact_topk_parity(adv[:32], k=32)["exact_match"] is True

    # Validation errors
    with pytest.raises(ValueError, match="NaN"):
        gvr_exact_topk(torch.tensor([1.0, float("nan"), 2.0]), k=1)
    with pytest.raises(ValueError, match="0 <= k"):
        gvr_exact_topk(torch.tensor([1.0, 2.0]), k=3)


def test_backend_capability_detection_zero_import_and_exception_safety(monkeypatch, tmp_path):
    """backend.py capability probes return None/False/True cleanly, never import parent packages, and survive crashes."""
    real_find_spec = backend.importlib.util.find_spec
    for mod_key in list(sys.modules):
        if mod_key.split(".")[0] in ("vllm", "sglang"):
            monkeypatch.delitem(sys.modules, mod_key, raising=False)

    # 1. Missing engines -> None
    monkeypatch.setattr(
        backend.importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name.split(".")[0] in ("vllm", "sglang") else real_find_spec(name, *a, **kw),
    )
    assert backend.vllm_supports_gvr_topk() is None
    assert backend.sglang_supports_gvr_topk() is None
    assert backend.vllm_supports_qsa_gdn_rollback() is None
    assert backend.sglang_supports_qsa_gdn_rollback() is None
    assert backend.vllm_supports_kimi_k3_projected_input() is None
    assert backend.sglang_supports_kimi_k3_projected_input() is None
    caps_none = backend.detect_serving_speculative_capabilities()
    assert caps_none["vllm"]["installed"] is False
    assert caps_none["sglang"]["installed"] is False
    assert caps_none["gdn_rollback_design_contract"]["overtone_runtime_enabled"] is False

    # 2. Fake on-disk vllm package whose __init__.py raises RuntimeError if imported!
    #    Probing MUST resolve files via submodule_search_locations WITHOUT importing vllm!
    fake_vllm_root = tmp_path / "site_pkgs" / "vllm"
    (fake_vllm_root / "engine").mkdir(parents=True)
    (fake_vllm_root / "model_executor" / "models").mkdir(parents=True)
    (fake_vllm_root / "__init__.py").write_text("raise RuntimeError('must never be imported during probe!')\n", encoding="utf-8")
    (fake_vllm_root / "engine" / "arg_utils.py").write_text(
        "class EngineArgs:\n    enable_gvr_topk: bool = False\n    enable_gdn_spec_rollback: bool = False\n",
        encoding="utf-8",
    )
    (fake_vllm_root / "model_executor" / "models" / "kimi_k3.py").write_text(
        "class KimiK3ForCausalLM:\n    def reconstruct_projected_input(self): pass\n",
        encoding="utf-8",
    )

    fake_sglang_root = tmp_path / "site_pkgs" / "sglang"
    (fake_sglang_root / "srt").mkdir(parents=True)
    (fake_sglang_root / "__init__.py").write_text("raise RuntimeError('broken sglang init')\n", encoding="utf-8")
    (fake_sglang_root / "srt" / "server_args.py").write_text("class ServerArgs:\n    model_path: str = ''\n", encoding="utf-8")

    def _disk_find_spec(name, *a, **kw):
        if name == "vllm":
            return types.SimpleNamespace(
                origin=str(fake_vllm_root / "__init__.py"),
                submodule_search_locations=[str(fake_vllm_root)],
            )
        if name == "sglang":
            return types.SimpleNamespace(
                origin=str(fake_sglang_root / "__init__.py"),
                submodule_search_locations=[str(fake_sglang_root)],
            )
        if name.split(".")[0] in ("vllm", "sglang"):
            raise AssertionError(f"probe must never call find_spec on dotted submodule {name!r}")
        return real_find_spec(name, *a, **kw)

    monkeypatch.setattr(backend.importlib.util, "find_spec", _disk_find_spec)

    assert backend.vllm_supports_gvr_topk() is True
    assert backend.vllm_supports_qsa_gdn_rollback() is True
    assert backend.vllm_supports_kimi_k3_projected_input() is True
    assert backend.sglang_supports_gvr_topk() is False
    assert backend.sglang_supports_qsa_gdn_rollback() is False
    assert backend.sglang_supports_kimi_k3_projected_input() is False
    # Zero side effects: neither vllm nor sglang was imported into sys.modules!
    assert "vllm" not in sys.modules
    assert "sglang" not in sys.modules

    # 3. RuntimeError raised by find_spec -> caught safely, returns None instead of crashing
    def _exploding_find_spec(name, *a, **kw):
        if name == "sglang":
            raise RuntimeError("corrupted sglang finder")
        return _disk_find_spec(name, *a, **kw)

    monkeypatch.setattr(backend.importlib.util, "find_spec", _exploding_find_spec)
    assert backend.sglang_supports_gvr_topk() is None
    assert backend.sglang_supports_qsa_gdn_rollback() is None
    assert backend.sglang_supports_kimi_k3_projected_input() is None

    # 4. Loaded sys.modules dataclass inspection works cleanly
    @dataclass
    class _LoadedServerArgs:
        enable_gvr_topk: bool = True
        gdn_transactional_rollback: bool = True
        kimi_k3_projected_input: bool = True

    sglang_pkg = types.ModuleType("sglang")
    sglang_args = types.ModuleType("sglang.srt.server_args")
    sglang_args.ServerArgs = _LoadedServerArgs
    monkeypatch.setitem(sys.modules, "sglang", sglang_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", sglang_args)
    assert backend.sglang_supports_gvr_topk() is True
    assert backend.sglang_supports_qsa_gdn_rollback() is True
    assert backend.sglang_supports_kimi_k3_projected_input() is True


def test_gdn_identity_transition_prop1_reference_contract():
    """OVERTONE Prop. 1 GDN identity transition (k,v,gamma,beta)=0 preserves recurrent state bitwise."""
    state_fp32 = torch.randn((2, 4, 8, 8), dtype=torch.float32)
    res_fp32 = verify_gdn_identity_transition(state_fp32)
    assert res_fp32["exact_bitwise"] is True
    assert res_fp32["max_abs_diff"] == 0.0
    assert res_fp32["contract"]["overtone_runtime_enabled"] is False
    assert res_fp32["contract"]["identity_transition"] == {"k": 0.0, "v": 0.0, "gamma": 0.0, "beta": 0.0}

    state_bf16 = state_fp32.to(torch.bfloat16)
    res_bf16 = verify_gdn_identity_transition(state_bf16)
    assert res_bf16["exact_bitwise"] is True
    assert res_bf16["max_abs_diff"] == 0.0


# ---------------------------------------------------------------------------
# 4. Counterexample & Regression Guards (OVERTONE / Qwen3.6 / Qwen4 / CalTree / DMTP / FuseSpec)
# ---------------------------------------------------------------------------


def test_model_family_detectors_no_false_positives_and_qwen36_detection():
    """Qwen3.6 (detected via repo model_name or optional _name_or_path alongside model_type=qwen3_5_moe), Qwen4, Kimi K3."""
    # Real Hub Qwen3.6-35B-A3B config.json uses model_type="qwen3_5_moe" without _name_or_path, so model_name /
    # manifest base model drives Qwen3.6 identification (with _name_or_path also supported when present).
    assert is_qwen36_model({"model_type": "qwen3_5_moe", "num_experts": 256}, model_name="Qwen/Qwen3.6-35B-A3B")[0] is True
    assert is_qwen36_model({"model_type": "qwen3_5_moe", "_name_or_path": "Qwen/Qwen3.6-35B-A3B"})[0] is True
    assert is_qwen36_model({"model_type": "qwen3_5_moe"}, model_name="Qwen/Qwen3.5-35B-A3B")[0] is False
    assert is_qwen36_model(model_name="Qwen/Qwen3-8B")[0] is False

    assert is_qwen4_model(model_name="Qwen/Qwen4-35B-A3B")[0] is True
    assert is_qwen4_model({"model_type": "qwen4_moe"})[0] is True
    assert is_qwen4_model(model_name="Qwen/Qwen3-4B")[0] is False

    assert is_kimi_k3_model(model_name="moonshotai/Kimi-K3-Instruct")[0] is True
    assert is_kimi_k3_model({"projected_input_reconstruction": True})[0] is True
    assert is_kimi_k3_model(model_name="moonshotai/Kimi-K2-Instruct")[0] is False


def test_counterexample_guards_and_fail_closed_unknown_batch_and_arch():
    """All issue #1418 counterexample & fail-closed unknown-batch/unknown-arch guards fire accurately."""
    # 1. OVERTONE on Qwen3.6-35B-A3B (using realistic qwen3_5_moe config): blocked (0.48-0.67x AR slowdown)
    q36 = evaluate_speculative_decoding_policy(
        "overtone",
        model_name="Qwen/Qwen3.6-35B-A3B",
        config={"model_type": "qwen3_5_moe", "num_experts": 256, "mamba_d_state": 16},
        concurrency=1,
    )
    assert q36["allowed"] is False
    assert q36["is_qwen36"] is True
    assert "overtone_qwen36_regression" in q36["guard_codes"]
    assert q36["recommended_method"] == "ar"
    assert q36["gdn_rollback_design_contract"] == GDN_IDENTITY_ROLLBACK_CONTRACT
    with pytest.raises(ValueError, match="0.48-0.67x AR"):
        evaluate_speculative_decoding_policy(
            "overtone", model_name="Qwen/Qwen3.6-35B-A3B", concurrency=1, strict=True
        )

    # 2. OVERTONE on Qwen4-35B-A3B at concurrency c >= 2: blocked -> Native MTP-3 wins
    q4_c2 = evaluate_speculative_decoding_policy(
        "overtone",
        model_name="Qwen/Qwen4-35B-A3B",
        config={"model_type": "qwen4_moe", "num_experts": 128},
        concurrency=2,
    )
    assert q4_c2["allowed"] is False
    assert "overtone_qwen4_mtp3_preferred" in q4_c2["guard_codes"]
    assert q4_c2["recommended_method"] == "mtp"
    assert q4_c2["recommended_num_speculative_tokens"] == 3
    with pytest.raises(ValueError, match="Native MTP-3"):
        evaluate_speculative_decoding_policy(
            "overtone", model_name="Qwen/Qwen4-35B-A3B", concurrency=4, strict=True
        )

    # 3. OVERTONE on Qwen4 at c == 1 or unknown concurrency: still deferred (Prop. 1 reference only)
    q4_c1 = evaluate_speculative_decoding_policy("overtone", model_name="Qwen/Qwen4-35B-A3B", concurrency=1)
    assert q4_c1["allowed"] is False
    assert "overtone_adoption_deferred" in q4_c1["guard_codes"]
    assert q4_c1["gdn_rollback_design_contract"]["overtone_runtime_enabled"] is False
    q4_unk = evaluate_speculative_decoding_policy("overtone", model_name="Qwen/Qwen4-35B-A3B")
    assert q4_unk["allowed"] is False
    assert q4_unk["batch_size"] is None
    assert q4_unk["concurrency"] is None

    # 4. CalTree guards: unknown batch fails closed (batch_size=None), B >= 16 blocked, B == 12 warned, B == 4 allowed
    ct_unk = evaluate_speculative_decoding_policy("caltree")
    assert ct_unk["allowed"] is False
    assert ct_unk["batch_size"] is None
    assert "caltree_batch_size_unknown" in ct_unk["guard_codes"]

    ct_16 = evaluate_speculative_decoding_policy("caltree", batch_size=16)
    assert ct_16["allowed"] is False
    assert "caltree_large_batch_regression" in ct_16["guard_codes"]
    assert ct_16["recommended_method"] == "ar"

    ct_12 = evaluate_speculative_decoding_policy("caltree", batch_size=12)
    assert ct_12["allowed"] is True
    assert "caltree_post_edit_batch_warning" in ct_12["guard_codes"]
    assert ct_12["require_bf16_parity_audit"] is True

    ct_4 = evaluate_speculative_decoding_policy("caltree", batch_size=4)
    assert ct_4["allowed"] is True
    assert ct_4["require_bf16_parity_audit"] is True

    # 5. DMTP & FuseSpec watch-only guards
    for watch_method in ("dmtp", "fusespec"):
        res = evaluate_speculative_decoding_policy(watch_method, batch_size=4)
        assert res["allowed"] is False
        assert res["status"] == "watch_only"
        assert f"{watch_method}_watch_only" in res["guard_codes"]
        with pytest.raises(ValueError, match="watch-only"):
            evaluate_speculative_decoding_policy(watch_method, strict=True)

    # 6. Ocyroe Dense-only scope guard (also fails closed when config/model_kind is missing!)
    oc_unk = evaluate_speculative_decoding_policy("ocyroe", model_name="Qwen/Qwen3-30B-A3B")
    assert oc_unk["allowed"] is False
    assert "ocyroe_architecture_unverified" in oc_unk["guard_codes"]

    oc_dense = evaluate_speculative_decoding_policy("ocyroe", config={"model_type": "qwen3"})
    assert oc_dense["allowed"] is True
    oc_moe = evaluate_speculative_decoding_policy("ocyroe", config={"model_type": "qwen3_moe", "num_experts": 128})
    assert oc_moe["allowed"] is False
    assert "ocyroe_non_dense_unverified" in oc_moe["guard_codes"]
    oc_moe_override = evaluate_speculative_decoding_policy(
        "ocyroe",
        config={"model_type": "qwen3_moe", "num_experts": 128},
        allow_unverified_architecture=True,
        bf16_parity_verified=True,
    )
    assert oc_moe_override["allowed"] is True
    assert "ocyroe_non_dense_override" in oc_moe_override["guard_codes"]

    # 7. QuotaAccept scope guard (fails closed on unknown batch_size and B > 1)
    qa_unk = evaluate_speculative_decoding_policy("quota_accept", temperature=1.0)
    assert qa_unk["allowed"] is False
    assert qa_unk["batch_size"] is None
    assert "quota_accept_batch_size_unknown" in qa_unk["guard_codes"]

    qa_b2 = evaluate_speculative_decoding_policy("quota_accept", batch_size=2, temperature=1.0)
    assert qa_b2["allowed"] is False
    assert "quota_accept_batch_unverified" in qa_b2["guard_codes"]
    qa_greedy = evaluate_speculative_decoding_policy("quota_accept", batch_size=1, temperature=0.0)
    assert qa_greedy["allowed"] is True
    assert qa_greedy["mode_detail"] == "greedy_exact_match"
    qa_t07 = evaluate_speculative_decoding_policy("quota_accept", batch_size=1, temperature=0.7)
    assert qa_t07["allowed"] is True
    assert "quota_accept_non_unit_temperature_warning" in qa_t07["guard_codes"]


def test_backend_resolve_speculative_config_enforces_guards_and_never_emits_fake_vllm_configs():
    """backend.resolve_speculative_config enforces issue #1418 guards and never emits invalid vLLM configs."""
    # Counterexample / scope guard refusals report exact guard errors
    with pytest.raises(ValueError, match="0.48-0.67x AR"):
        backend.resolve_speculative_config("overtone", model="Qwen/Qwen3.6-35B-A3B", concurrency=1)
    with pytest.raises(ValueError, match="Native MTP-3"):
        backend.resolve_speculative_config("overtone", model="Qwen/Qwen4-35B-A3B", concurrency=2)
    with pytest.raises(ValueError, match="watch-only"):
        backend.resolve_speculative_config("dmtp")
    with pytest.raises(ValueError, match="watch-only"):
        backend.resolve_speculative_config("fusespec")
    with pytest.raises(ValueError, match="B >= 16"):
        backend.resolve_speculative_config("caltree", batch_size=16)
    with pytest.raises(ValueError, match="explicit batch_size"):
        backend.resolve_speculative_config("caltree")
    with pytest.raises(ValueError, match="batch_size == 1"):
        backend.resolve_speculative_config("quota_accept", batch_size=4, temperature=1.0)
    with pytest.raises(ValueError, match="Dense architectures"):
        backend.resolve_speculative_config("ocyroe", config={"model_type": "qwen3_moe", "num_experts": 64})
    with pytest.raises(ValueError, match="could not be verified"):
        backend.resolve_speculative_config("ocyroe", model="Qwen/Qwen3-30B-A3B")

    # Even when policy allows a reference-only algorithm, resolve_speculative_config MUST NOT emit a fake
    # vLLM `--speculative-config` dict that crashes vLLM at runtime.
    with pytest.raises(ValueError, match="not a native vLLM --speculative-config method"):
        backend.resolve_speculative_config("caltree", batch_size=4)
    with pytest.raises(ValueError, match="not a native vLLM --speculative-config method"):
        backend.resolve_speculative_config("ocyroe", config={"model_type": "qwen3"})
    with pytest.raises(ValueError, match="not a native vLLM --speculative-config method"):
        backend.resolve_speculative_config("quota_accept", batch_size=1, temperature=1.0)
    with pytest.raises(ValueError, match="not a native vLLM --speculative-config method"):
        backend.resolve_speculative_config("gvr", config={"model_type": "qwen4_moe"})

    # Native vLLM MTP still resolves cleanly with Qwen4 c >= 2 MTP-3 advisory note
    mtp_cfg, mtp_why = backend.resolve_speculative_config(
        "mtp", num_speculative_tokens=1, model="Qwen/Qwen4-35B-A3B", concurrency=2
    )
    assert mtp_cfg == {"method": "mtp", "num_speculative_tokens": 1}
    assert "Native MTP-3" in mtp_why


# ---------------------------------------------------------------------------
# 5. serve.py Integration & Manifest Audit Recording
# ---------------------------------------------------------------------------


def _make_serve_run_dir(
    tmp_path: Path,
    *,
    model: str = "Qwen/Qwen3.6-35B-A3B",
    config: dict | None = None,
) -> Path:
    run_dir = tmp_path / "run"
    m = manifest_mod.init_manifest(run_dir, model=model, config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": model, "revision": REV_A})
    manifest_mod.write(run_dir, m)

    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    cfg = config if config is not None else {
        "model_type": "qwen3_5_moe",
        "num_experts": 256,
        "mamba_d_state": 16,
        "torch_dtype": "bfloat16",
    }
    (artifacts / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"fake-bf16-weights")
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    hashes = artifact_hashes(artifacts)
    manifest_mod.append_event(
        run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes, hashes=hashes,
        model=model, resolved_revision=REV_A,
    )
    return run_dir


def test_serve_build_plan_preserves_vllm_methods_enforces_guards_and_syncs_argv(tmp_path):
    """serve.build_plan preserves valid vLLM methods, enforces #1418 guards fail-closed, and syncs argv."""
    q36_run = _make_serve_run_dir(tmp_path / "q36", model="Qwen/Qwen3.6-35B-A3B")
    dense_run = _make_serve_run_dir(
        tmp_path / "dense",
        model="Qwen/Qwen3-8B",
        config={"model_type": "qwen3", "torch_dtype": "bfloat16"},
    )

    # 1. Previously supported vLLM speculative methods pass through untouched (zero regression!)
    for passthrough_cfg in (
        '{"method": "eagle3", "model": "org/draft", "num_speculative_tokens": 3}',
        '{"method": "draft_model", "model": "org/draft"}',
        '{"method": "qwen3_next_mtp", "num_speculative_tokens": 2}',
        '{"method": "suffix"}',
    ):
        pt_plan = serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--speculative-config", passthrough_cfg],
            require_vllm=False,
        )
        assert pt_plan.speculative_policy_guard is not None
        assert pt_plan.speculative_policy_guard["status"] == "unevaluated"
        assert pt_plan.speculative_policy_guard["allowed"] is True
        assert "--speculative-config" in pt_plan.argv

    # Raw CLI passthrough ngram on MoE records an honest non-enforced advisory (never 'blocked' while launching!)
    moe_ngram_plan = serve.build_plan(
        q36_run,
        "edited",
        extra_args=["--speculative-config", '{"method": "ngram"}'],
        require_vllm=False,
    )
    assert moe_ngram_plan.speculative_policy_guard is not None
    assert moe_ngram_plan.speculative_policy_guard["status"] == "advisory"
    assert moe_ngram_plan.speculative_policy_guard["allowed"] is True
    assert moe_ngram_plan.speculative_policy_guard["enforced"] is False
    assert moe_ngram_plan.speculative_policy_guard["blocking_reasons"] == []
    assert moe_ngram_plan.speculative_policy_guard["advisory_reasons"]
    assert "moe_ngram_disabled" in moe_ngram_plan.speculative_policy_guard["guard_codes"]

    # bf16_parity_verified=False refuses EVEN passthrough and methodless vLLM speculative flags
    for spec_extra in (
        ["--speculative-config", '{"method": "eagle3", "model": "org/draft"}'],
        ["--speculative-config", '{"model": "org/draft", "num_speculative_tokens": 5}'],
        ["--speculative-model", "org/draft"],
        ["--speculative-config.model=org/draft"],
    ):
        with pytest.raises(ValueError, match="bf16_parity_verified=False"):
            serve.build_plan(
                dense_run,
                "edited",
                extra_args=spec_extra,
                bf16_parity_verified=False,
                require_vllm=False,
            )

    # Methodless CLI speculative config records an unevaluated audit entry (never None)
    methodless_plan = serve.build_plan(
        dense_run,
        "edited",
        extra_args=["--speculative-config", '{"model": "org/draft", "num_speculative_tokens": 5}'],
        require_vllm=False,
    )
    assert methodless_plan.speculative_policy_guard is not None
    assert methodless_plan.speculative_policy_guard["method"] == "inferred_by_vllm"
    assert methodless_plan.speculative_policy_guard["status"] == "unevaluated"

    # Incomplete or dotted CLI speculative flags combined with speculative_method refuse instead of duplicating
    for conflict_extra in (
        ["--speculative-config", '{"num_speculative_tokens": 4}'],
        ["--speculative-config.model=org/draft"],
    ):
        with pytest.raises(ValueError, match="conflicting speculative decoding flags"):
            serve.build_plan(
                dense_run,
                "edited",
                extra_args=conflict_extra,
                speculative_method="mtp",
                require_vllm=False,
            )

    # Orphan speculative_batch_size without any speculative method/flag raises ValueError
    with pytest.raises(ValueError, match="speculative_batch_size requires"):
        serve.build_plan(dense_run, "edited", speculative_batch_size=4, require_vllm=False)

    # Auto-injected prefix-cache cap + speculative_batch_size tightens cleanly without spurious conflict
    tight_plan = serve.build_plan(
        dense_run,
        "edited",
        extra_args=["--max-model-len", "1024"],
        prefix_cache_kv_tokens=10240,
        speculative_method="mtp",
        speculative_batch_size=4,
        require_vllm=False,
    )
    assert tight_plan.speculative_policy_guard["batch_size"] == 4
    seqs_idx = tight_plan.server_args.index("--max-num-seqs")
    assert tight_plan.server_args[seqs_idx + 1] == "4"

    # 2. Issue #1418 counterexamples and fail-closed batch guards refuse launch cleanly
    with pytest.raises(ValueError, match="0.48-0.67x AR"):
        serve.build_plan(
            q36_run,
            "edited",
            extra_args=["--speculative-config", '{"method": "overtone"}'],
            require_vllm=False,
        )
    with pytest.raises(ValueError, match="watch-only"):
        serve.build_plan(
            q36_run,
            "edited",
            extra_args=["--speculative-config.method=dmtp"],
            require_vllm=False,
        )
    # Fail-closed when --max-num-seqs is omitted for CalTree / QuotaAccept (vLLM default is large!)
    with pytest.raises(ValueError, match="explicit batch_size"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--speculative-config", '{"method": "caltree"}'],
            require_vllm=False,
        )
    with pytest.raises(ValueError, match="explicit batch_size == 1"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--speculative-config", '{"method": "quota_accept"}'],
            require_vllm=False,
        )
    with pytest.raises(ValueError, match="B >= 16"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--max-num-seqs", "16", "--speculative-config", '{"method": "caltree"}'],
            require_vllm=False,
        )
    with pytest.raises(ValueError, match="--deterministic-audit disables speculative decoding"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--speculative-config.method=caltree"],
            deterministic_audit=True,
            require_vllm=False,
        )

    # 3. Python API speculative_method='mtp' synthesizes --speculative-config + --max-num-seqs into argv!
    mtp_plan = serve.build_plan(
        dense_run,
        "edited",
        speculative_method="mtp",
        speculative_num_tokens=3,
        speculative_batch_size=4,
        require_vllm=False,
    )
    assert "--speculative-config" in mtp_plan.server_args
    assert "--speculative-config" in mtp_plan.argv
    assert "--max-num-seqs" in mtp_plan.server_args
    spec_idx = mtp_plan.server_args.index("--speculative-config")
    assert json.loads(mtp_plan.server_args[spec_idx + 1]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert mtp_plan.speculative_policy_guard["batch_size"] == 4

    # Python API speculative_method='caltree' without explicit CLI flag refuses (never claims enabled without argv!)
    with pytest.raises(ValueError, match="cannot be synthesized into vLLM launch arguments"):
        serve.build_plan(
            dense_run,
            "edited",
            speculative_method="caltree",
            speculative_batch_size=4,
            require_vllm=False,
        )

    # Explicit CLI --speculative-config '{"method": "caltree"}' with explicit --max-num-seqs 4 succeeds
    plan = serve.build_plan(
        dense_run,
        "edited",
        extra_args=["--max-num-seqs", "4", "--speculative-config", '{"method": "caltree"}'],
        require_vllm=False,
    )
    assert plan.speculative_policy_guard is not None
    assert plan.speculative_policy_guard["allowed"] is True
    assert plan.speculative_policy_guard["method"] == "caltree"
    assert plan.speculative_policy_guard["batch_size"] == 4
    rec = plan.record()
    assert rec["speculative_policy_guard"]["method"] == "caltree"
    assert rec["speculative_policy_guard"]["require_bf16_parity_audit"] is True


def test_serve_import_does_not_eagerly_import_torch():
    """Importing ablator.serve and ablator.speculative_decode stays lightweight without eagerly importing torch."""
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": f"{repo_root / 'src'}:{repo_root / 'plugin'}"}
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ablator.serve, ablator.speculative_decode; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert proc.stdout.strip() == "False"


def test_manifest_speculative_audit_and_reference_selftest_separation(tmp_path):
    """BF16 parity, per-batch tok/s, guard decisions, and synthetic reference self-tests persist honestly to manifest.yaml."""
    run_dir = tmp_path / "audit-run"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-8B", config="edit", seed=0)

    # 1. Synthetic reference self-test NEVER spoofs checkpoint bf16_greedy_parity or bf16_parity_verified!
    oc_selftest = run_speculative_verification_audit(
        run_dir,
        "ocyroe",
        model_name="Qwen/Qwen3-8B",
        config={"model_type": "qwen3"},
        batch_size=1,
        batch_throughput={1: 182.4, 4: 410.0},
        ar_baseline_by_batch={1: 62.0, 4: 195.0},
        notes=["32K reasoning prefix LSE-decomposed verification"],
    )
    assert oc_selftest["reference_self_test"]["source"] == "synthetic_reference_selftest"
    assert oc_selftest["reference_self_test"]["passed"] is True
    assert oc_selftest["reference_self_test"]["bf16_kernel_greedy_exact_match"] is True
    assert oc_selftest["bf16_greedy_parity"] is None
    assert oc_selftest["summary"]["bf16_parity_passed"] is None
    assert oc_selftest["summary"]["reference_self_test_passed"] is True
    assert oc_selftest["guard_decision"]["bf16_parity_verified"] is None

    # CalTree reference self-test actually runs allocate_caltree_budget and compares vs frequency-ratio baseline
    ct_selftest = run_speculative_verification_audit(
        run_dir,
        "caltree",
        model_name="Qwen/Qwen3-8B",
        config={"model_type": "qwen3"},
        batch_size=4,
    )
    assert ct_selftest["reference_self_test"]["algorithm"] == "caltree_29param_allocator"
    assert ct_selftest["reference_self_test"]["beats_frequency_ratio"] is True
    assert ct_selftest["reference_self_test"]["sibling_sum_bounded"] is True
    assert ct_selftest["reference_self_test"]["passed"] is True
    assert ct_selftest["bf16_greedy_parity"] is None
    assert ct_selftest["summary"]["bf16_parity_passed"] is None

    # QuotaAccept reference self-test honestly reports float64 (NOT bfloat16!) and real caller parity when supplied
    qa_auto = run_speculative_verification_audit(
        run_dir,
        "quota_accept",
        model_name="Qwen/Qwen3-8B",
        config={"model_type": "qwen3"},
        batch_size=1,
        temperature=1.0,
        bf16_greedy_parity={"exact_match": True, "max_abs_logit_diff": 0.0, "tokens_compared": 512},
        bf16_sampling_parity={"exact_match": True, "distribution_tv_distance": 1.2e-14, "temperature": 1.0},
        bf16_parity_verified=True,
        batch_throughput={1: 98.5},
        ar_baseline_by_batch={1: 62.0},
    )
    assert qa_auto["reference_self_test"]["dtype"] == "float64"
    assert qa_auto["reference_self_test"]["passed"] is True
    assert qa_auto["bf16_sampling_parity"]["distribution_tv_distance"] < 1e-12
    assert qa_auto["summary"]["bf16_parity_passed"] is True
    assert qa_auto["guard_decision"]["bf16_parity_verified"] is True

    # 2. Record CalTree checkpoint audit via serve.record_speculative_decode_audit (B=16 regression vs B=1..8 gains)
    caltree_guard = evaluate_speculative_decoding_policy("caltree", model_name="Qwen/Qwen3-8B", batch_size=4)
    serve.record_speculative_decode_audit(
        run_dir,
        method="caltree",
        model_name="Qwen/Qwen3-8B",
        bf16_greedy_parity={"exact_match": True, "max_abs_logit_diff": 0.0, "tokens_compared": 1024},
        batch_throughput=[
            {"batch_size": 1, "tokens_per_s": 96.0, "ar_baseline_tokens_per_s": 62.0},
            {"batch_size": 8, "tokens_per_s": 340.0, "ar_baseline_tokens_per_s": 310.0},
            {"batch_size": 16, "tokens_per_s": 420.0, "ar_baseline_tokens_per_s": 500.0},
        ],
        guard_decision=caltree_guard,
    )

    # 3. Record blocked OVERTONE counterexample on Qwen3.6-35B-A3B
    overtone_guard = evaluate_speculative_decoding_policy("overtone", model_name="Qwen/Qwen3.6-35B-A3B", concurrency=1)
    overtone_rec = build_speculative_audit_record(
        "overtone",
        model_name="Qwen/Qwen3.6-35B-A3B",
        bf16_greedy_parity={"exact_match": True, "max_abs_logit_diff": 0.0},
        batch_throughput={1: 31.0},
        ar_baseline_by_batch={1: 54.0},
        guard_decision=overtone_guard,
    )
    record_speculative_audit_to_manifest(run_dir, overtone_rec)

    # Validation checks on audit record inputs (no raw KeyError, reject non-BF16 dtype & guard/parity contradictions)
    with pytest.raises(ValueError, match="missing required key 'tokens_per_s'"):
        build_speculative_audit_record("caltree", batch_throughput={1: {"ar_baseline_tokens_per_s": 50.0}})
    with pytest.raises(ValueError, match="must be 'bfloat16'"):
        build_speculative_audit_record("caltree", bf16_greedy_parity={"dtype": "float16", "exact_match": True})
    with pytest.raises(ValueError, match="inconsistent audit record"):
        build_speculative_audit_record(
            "caltree",
            bf16_greedy_parity={"exact_match": False, "max_abs_logit_diff": 0.5},
            guard_decision={"allowed": True, "bf16_parity_verified": True},
        )

    # Reload manifest.yaml cleanly from disk and validate all persisted fields
    loaded = manifest_mod.load(run_dir)
    section = loaded["speculative_decoding_audit"]
    assert set(section["methods"].keys()) == {"ocyroe", "quota_accept", "caltree", "overtone"}
    assert section["latest_method"] == "overtone"

    oc_saved = section["methods"]["ocyroe"]
    assert oc_saved["bf16_greedy_parity"] is None
    assert oc_saved["reference_self_test"]["passed"] is True
    assert oc_saved["throughput_by_batch"] == {"1": 182.4, "4": 410.0}
    assert oc_saved["speedup_by_batch"]["1"] == pytest.approx(182.4 / 62.0, rel=1e-5)
    assert oc_saved["summary"]["bf16_parity_passed"] is None
    assert oc_saved["summary"]["any_regression_vs_ar"] is False

    ct_saved = section["methods"]["caltree"]
    assert ct_saved["bf16_greedy_parity"]["exact_match"] is True
    assert ct_saved["summary"]["batch_sizes_measured"] == [1, 8, 16]
    assert ct_saved["summary"]["any_regression_vs_ar"] is True
    assert ct_saved["speedup_by_batch"]["16"] == pytest.approx(0.84, rel=1e-5)

    ov_saved = section["methods"]["overtone"]
    assert ov_saved["guard_decision"]["allowed"] is False
    assert "overtone_qwen36_regression" in ov_saved["guard_decision"]["guard_codes"]

    audit_events = [e for e in loaded["events"] if e["event"] == "speculative_decode_audit"]
    assert len(audit_events) == 5
    latest_status_by_method = {e["details"]["method"]: e["status"] for e in audit_events}
    assert latest_status_by_method == {"ocyroe": "ok", "quota_accept": "ok", "caltree": "ok", "overtone": "blocked"}


def test_serve_vllm_035_speculative_aliases_and_edge_cases(tmp_path):
    """vLLM 0.35 short/alias speculative flags (-sc, -sc.*, --spec-method/model/tokens) never bypass guards (#1418)."""
    q36_run = _make_serve_run_dir(tmp_path / "q36_035", model="Qwen/Qwen3.6-35B-A3B")
    dense_run = _make_serve_run_dir(
        tmp_path / "dense_035",
        model="Qwen/Qwen3-8B",
        config={"model_type": "qwen3", "torch_dtype": "bfloat16"},
    )

    # 1. bf16_parity_verified=False refuses ALL vLLM 0.35 short/alias/underscore speculative flags
    for alias_args in (
        ["-sc", '{"method": "mtp"}'],
        ['-sc={"method":"mtp"}'],
        ["-sc.method", "mtp"],
        ["-sc.method=mtp"],
        ["-sc.model=org/draft"],
        ["--spec-method", "mtp"],
        ["--spec-method=mtp"],
        ["--spec_method", "mtp"],
        ["--spec_method=mtp"],
        ["--spec-model", "org/draft", "--spec-tokens", "5"],
        ["--spec_model=org/draft", "--spec_tokens=5"],
        ["--spec-tokens", "5"],
    ):
        with pytest.raises(ValueError, match="bf16_parity_verified=False"):
            serve.build_plan(
                dense_run,
                "edited",
                extra_args=alias_args,
                bf16_parity_verified=False,
                require_vllm=False,
            )

    # 2. Counterexample & batch-size guards enforce through -sc, -sc.*, and --spec-method / --spec_method
    for ov_args in (
        ["-sc", '{"method": "overtone"}'],
        ['-sc={"method":"overtone"}'],
        ["-sc.method=overtone"],
        ["--spec-method", "overtone"],
        ["--spec_method=overtone"],
    ):
        with pytest.raises(ValueError, match="0.48-0.67x AR"):
            serve.build_plan(q36_run, "edited", extra_args=ov_args, require_vllm=False)

    for ct_args in (
        ["--max-num-seqs", "64", "--spec-method=caltree"],
        ["--max-num-seqs", "64", "--spec_method", "caltree"],
        ["--max-num-seqs", "64", "-sc", '{"method": "caltree"}'],
        ["--max-num-seqs", "64", "-sc.method=caltree"],
    ):
        with pytest.raises(ValueError, match="B >= 16"):
            serve.build_plan(dense_run, "edited", extra_args=ct_args, require_vllm=False)

    # 3. API speculative_method conflicts with methodless CLI aliases (--spec-model, -sc.model, --spec-tokens)
    for cli_args in (
        ["--spec-model", "org/draft"],
        ["--spec_model=org/draft", "--spec_tokens=5"],
        ["-sc.model=org/draft"],
        ["-sc", '{"model": "org/draft"}'],
        ["--spec-tokens", "5"],
    ):
        with pytest.raises(ValueError, match="conflicting speculative decoding flags"):
            serve.build_plan(
                dense_run,
                "edited",
                extra_args=cli_args,
                speculative_method="mtp",
                require_vllm=False,
            )

    # 4. --deterministic-audit refuses ALL vLLM 0.35 short/alias/underscore speculative flags
    for audit_args in (
        ["-sc", '{"method": "mtp"}'],
        ['-sc={"method":"mtp"}'],
        ["-sc.method=mtp"],
        ["--spec-method", "ngram"],
        ["--spec_method=ngram"],
        ["--spec-model", "org/draft"],
        ["--spec-tokens", "4"],
        ["--speculative_config.model=org/draft"],
    ):
        with pytest.raises(ValueError, match="--deterministic-audit disables speculative decoding"):
            serve.build_plan(
                dense_run,
                "edited",
                extra_args=audit_args,
                deterministic_audit=True,
                require_vllm=False,
            )

    # 5. Methodless --spec-model + --spec-tokens succeeds when parity is not False and records policy fields
    spec_model_plan = serve.build_plan(
        dense_run,
        "edited",
        extra_args=["--spec-model", "org/draft", "--spec-tokens", "5"],
        speculative_num_tokens=5,
        speculative_temperature=0.6,
        require_vllm=False,
    )
    assert spec_model_plan.speculative_policy_guard is not None
    assert spec_model_plan.speculative_policy_guard["status"] == "unevaluated"
    assert spec_model_plan.speculative_policy_guard["method"] == "inferred_by_vllm"
    assert spec_model_plan.speculative_policy_guard["num_speculative_tokens"] == 5
    assert spec_model_plan.speculative_policy_guard["temperature"] == pytest.approx(0.6)

    # 6. vLLM optional_type(json.loads) disable sentinels (null, None, "", {}) do not crash normal launches
    for disable_args in (
        ["--speculative-config", "null"],
        ["--speculative-config", "None"],
        ["--speculative-config", ""],
        ["--speculative-config", "{}"],
        ["-sc", "null"],
        ["--spec-tokens", "0"],
    ):
        off_plan = serve.build_plan(dense_run, "edited", extra_args=disable_args, require_vllm=False)
        assert off_plan.speculative_policy_guard is None

    # 7. Repeated --speculative-config follows argparse last-wins semantics (does not misattribute superseded method)
    override_plan = serve.build_plan(
        dense_run,
        "edited",
        extra_args=[
            "--speculative-config", '{"method": "caltree"}',
            "--speculative-config", '{"model": "org/draft"}',
        ],
        require_vllm=False,
    )
    assert override_plan.speculative_policy_guard is not None
    assert override_plan.speculative_policy_guard["method"] == "inferred_by_vllm"
    assert override_plan.speculative_policy_guard["status"] == "unevaluated"
    with pytest.raises(ValueError, match="bf16_parity_verified=False"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=[
                "--speculative-config", '{"method": "caltree"}',
                "--speculative-config", '{"model": "org/draft"}',
            ],
            bf16_parity_verified=False,
            require_vllm=False,
        )

    # 8. Standalone --spec-* mutually exclusive with same key inside --speculative-config (matching vLLM 0.35)
    with pytest.raises(ValueError, match="mutually exclusive"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["-sc", '{"method": "mtp"}', "--spec-method", "ngram"],
            require_vllm=False,
        )

    # 9. Orphan speculative_num_tokens / speculative_temperature without active speculative config are rejected
    with pytest.raises(ValueError, match="speculative_num_tokens requires"):
        serve.build_plan(dense_run, "edited", speculative_num_tokens=3, require_vllm=False)
    with pytest.raises(ValueError, match="speculative_temperature requires"):
        serve.build_plan(dense_run, "edited", speculative_temperature=0.7, require_vllm=False)
    with pytest.raises(ValueError, match="cannot be combined with CLI speculative flags that omit"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--spec-model", "org/draft"],
            speculative_num_tokens=3,
            require_vllm=False,
        )
