"""Comprehensive unit, mathematical exactness, guard, capability, and manifest tests for issue #1418:
Ocyroe LSE-decomposed tree verification, CalTree 29-param LR + allocator, QuotaAccept 1-D root-finding,
Self-Sampling GVR exact Top-K, OVERTONE/Qwen3.6/Qwen4/CalTree/DMTP/FuseSpec guards, and manifest audits.
"""

from __future__ import annotations

import json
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
    assert parity["bf16_greedy_exact_match"] is True
    assert parity["bf16_max_abs_logit_diff"] < 1e-2
    assert parity["exact_match"] is True
    assert parity["projection_mode"] == "lm_head_logits"


def test_ocyroe_long_prefix_chunked_streaming_and_3d_shape():
    """Chunked prefix online LSE (simulating 32K+ unmasked streaming) matches dense reference on 3D and 4D tensors."""
    gen = torch.Generator().manual_seed(2026)
    h_q, h_kv, l_p, l_t, d = 4, 4, 2048, 10, 32
    parents = [-1, 0, 0, 1, 2, 2, 3, 4, 5, 7]
    tree_mask = build_tree_attention_mask(parents)

    q = torch.randn((h_q, l_t, d), generator=gen)
    kp = torch.randn((h_kv, l_p, d), generator=gen)
    vp = torch.randn((h_kv, l_p, d), generator=gen)
    ks = torch.randn((h_kv, l_t, d), generator=gen)
    vs = torch.randn((h_kv, l_t, d), generator=gen)

    # Compare multi-chunk (chunk=256 -> 8 online merges) vs single-pass vs dense reference
    o_chunk, lse_chunk = ocyroe_decomposed_tree_attention(
        q, kp, vp, ks, vs, tree_mask, prefix_chunk_size=256
    )
    o_single, _lse_single = ocyroe_decomposed_tree_attention(
        q, kp, vp, ks, vs, tree_mask, prefix_chunk_size=None
    )
    o_ref, lse_ref = dense_reference_tree_attention(q, kp, vp, ks, vs, tree_mask)

    assert o_chunk.shape == (h_q, l_t, d)
    assert lse_chunk.shape == (h_q, l_t)
    assert float((o_chunk - o_ref).abs().max().item()) < 1e-5
    assert float((lse_chunk - lse_ref).abs().max().item()) < 1e-5
    assert float((o_chunk - o_single).abs().max().item()) < 1e-5

    parity = verify_ocyroe_tree_parity(q, kp, vp, ks, vs, tree_mask, prefix_chunk_size=256)
    assert parity["exact_match"] is True
    assert parity["bf16_greedy_exact_match"] is True


def test_ocyroe_disconnected_all_masked_rows_and_extreme_logits_no_nan():
    """All-masked suffix rows, empty prefix + all-masked rows, and large logits stay exact with zero NaN."""
    gen = torch.Generator().manual_seed(99)
    b, h, l_t, d = 1, 2, 5, 8
    # Row 2 and row 4 have NO unmasked entries in the tree suffix (disconnected nodes).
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


def test_caltree_allocator_beats_naive_1_over_k_frequency_ratio():
    """CalTree fixes the 1/K frequency-ratio suboptimality by allocating budget to high-acceptance continuations."""
    # Construct K = 8 candidate branches of depth 8 each (64 nodes total), budget M = 10.
    # Branch 0: recent, long exact suffix match, low entropy -> high true acceptance (p ~ 0.92 per step),
    #           but only freq_count = 10.
    # Branches 1..7: stale, short match, high entropy -> low true acceptance (p ~ 0.05 per step),
    #                but high historical freq_count = 10 each (so frequency-ratio splits budget 1/8 each!).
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
            true_cond_probs[nid] = 0.92 if is_good else 0.05
            prev_id = nid
            nid += 1

    # Fit CalTreeCalibrator on synthetic replay observations matching this regime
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

    # Verify prefix-closure: every selected non-root node has its parent selected before it
    by_id = {c.node_id: c for c in candidates}
    selected_set = set(cal_res["selected_node_ids"])
    for sel_id in cal_res["selected_node_ids"]:
        p_id = by_id[sel_id].parent_id
        if p_id != -1:
            assert p_id in selected_set

    # Evaluate true expected accepted tokens under true_cond_probs for both trees
    def _true_expected(selected_ids: list[int]) -> float:
        path_p: dict[int, float] = {}
        for c in candidates:
            path_p[c.node_id] = (1.0 if c.parent_id == -1 else path_p[c.parent_id]) * true_cond_probs[c.node_id]
        return sum(path_p[i] for i in selected_ids)

    cal_true_exp = _true_expected(cal_res["selected_node_ids"])
    freq_true_exp = _true_expected(freq_res["selected_node_ids"])

    # Frequency-ratio wastes budget across all 8 branches (~2 nodes on branch 0), whereas CalTree puts
    # all 8 nodes of branch 0 into the tree and beats frequency-ratio by > 2.5x!
    assert cal_true_exp > 2.5 * freq_true_exp
    assert cal_res["expected_accepted_tokens"] > freq_res["expected_accepted_tokens"]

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


def test_quota_accept_closed_form_counterexamples_beat_k_seq():
    """Hand-verified 2-token examples prove QuotaAccept achieves exact optimum and strictly beats K-SEQ."""
    # Example 1: p = (0.8, 0.2), q = (0.2, 0.8), K = 2
    # K-SEQ = 0.52; QuotaAccept = 0.56 (matching unconstrained OT upper bound!)
    p1 = np.array([0.8, 0.2])
    q1 = np.array([0.2, 0.8])
    plan1 = quota_accept_solve_lambda(p1, q1, k=2)
    kseq1 = k_seq_acceptance_prob(p1, q1, k=2)
    marg1 = quota_accept_marginal_distribution(plan1, q1)

    assert plan1.converged is True
    assert abs(kseq1["acceptance_prob"] - 0.52) < 1e-12
    assert abs(plan1.acceptance_prob - 0.56) < 1e-10
    assert plan1.acceptance_prob > kseq1["acceptance_prob"] + 0.039
    assert float(np.max(np.abs(marg1 - p1))) < 1e-12

    # Example 2: p = (0.15, 0.85), q = (0.1, 0.9), K = 2 -> exact 100% acceptance vs K-SEQ = 0.955!
    p2 = np.array([0.15, 0.85])
    q2 = np.array([0.10, 0.90])
    plan2 = quota_accept_solve_lambda(p2, q2, k=2)
    kseq2 = k_seq_acceptance_prob(p2, q2, k=2)
    marg2 = quota_accept_marginal_distribution(plan2, q2)

    assert abs(kseq2["acceptance_prob"] - 0.955) < 1e-12
    assert abs(plan2.acceptance_prob - 1.0) < 1e-10
    assert plan2.acceptance_prob > kseq2["acceptance_prob"] + 0.044
    assert float(np.max(np.abs(marg2 - p2))) < 1e-12


def test_quota_accept_analytical_exact_distribution_and_dominance_over_k_seq():
    """Across random, skewed, partial-zero, and degenerate distributions, QuotaAccept preserves p to < 1e-12
    and always matches or beats K-SEQ acceptance probability."""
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

    strict_wins = 0
    for name, p, q in test_cases:
        for k in (1, 2, 3, 5):
            plan = quota_accept_solve_lambda(p, q, k=k)
            kseq = k_seq_acceptance_prob(p, q, k=k)
            marg = quota_accept_marginal_distribution(plan, q)

            max_err = float(np.max(np.abs(marg - p)))
            assert max_err < 1e-12, f"{name} k={k}: marginal distribution err={max_err}"
            assert np.all(plan.step_accept_probs >= 0.0)
            assert np.all(plan.step_accept_probs <= 1.0)
            assert plan.acceptance_prob >= kseq["acceptance_prob"] - 1e-12, (
                f"{name} k={k}: quota={plan.acceptance_prob} < kseq={kseq['acceptance_prob']}"
            )
            if k >= 2 and plan.acceptance_prob > kseq["acceptance_prob"] + 1e-6:
                strict_wins += 1

    # Must strictly beat K-SEQ across a majority of multi-candidate test cases
    assert strict_wins >= 40


def test_quota_accept_verify_step_monte_carlo_and_scope_guards():
    """QuotaAccept runtime verifier matches exact target distribution empirically and enforces B == 1 / greedy rules."""
    p = np.array([0.55, 0.25, 0.15, 0.05])
    q = np.array([0.15, 0.45, 0.25, 0.15])
    k = 3
    plan = quota_accept_solve_lambda(p, q, k=k)

    rng = np.random.default_rng(777)
    n_trials = 30_000
    counts = np.zeros(len(p), dtype=np.int64)
    accepted_count = 0
    for _ in range(n_trials):
        cands = rng.choice(len(p), size=k, replace=True, p=q).tolist()
        step = quota_accept_verify_step(p, q, cands, rng=rng, temperature=1.0, batch_size=1)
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

    # Validated scope guard: batch_size > 1 refused by default
    with pytest.raises(ValueError, match="batch_size == 1"):
        quota_accept_verify_step(p, q, [0, 1], temperature=1.0, batch_size=2)
    with pytest.raises(ValueError, match="temperature"):
        quota_accept_verify_step(p, q, [0, 1], temperature=-0.1, batch_size=1)


# ---------------------------------------------------------------------------
# 3. Self-Sampling GVR Exact Top-K & Backend Runtime Capability Detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gvr_exact_topk_parity_random_and_bf16_ties(dtype):
    """Self-Sampling GVR exact Top-K matches canonical reference Top-K on FP32 and heavy-tie BF16 tensors."""
    gen = torch.Generator().manual_seed(38217)
    # Large long-context DSA/QSA score array
    scores = torch.randn((2, 3, 4096), generator=gen).to(dtype)
    parity = verify_gvr_exact_topk_parity(scores, k=256)
    assert parity["exact_match"] is True
    assert parity["exact_value_match"] is True
    assert parity["exact_index_match"] is True
    assert parity["exact_set_match"] is True
    assert parity["stateless_deterministic"] is True

    # Heavy ties at the threshold (discrete quantized levels simulating BF16 collisions)
    tied = torch.randint(0, 8, (2, 2048), generator=gen).to(dtype)
    tied_parity = verify_gvr_exact_topk_parity(tied, k=512)
    assert tied_parity["exact_match"] is True
    assert tied_parity["max_ties_at_threshold"] > 50


def test_gvr_exact_topk_edge_cases_and_adversarial_periodic():
    """GVR exact Top-K handles all-equal, -inf, k=0, k=N, adversarial periodic spikes, and NaN rejection."""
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

    # k == 0 and k == N
    v0, i0 = gvr_exact_topk(adv, k=0)
    assert v0.shape == (0,) and i0.shape == (0,)
    assert verify_gvr_exact_topk_parity(adv[:32], k=32)["exact_match"] is True

    # Validation errors
    with pytest.raises(ValueError, match="NaN"):
        gvr_exact_topk(torch.tensor([1.0, float("nan"), 2.0]), k=1)
    with pytest.raises(ValueError, match="0 <= k"):
        gvr_exact_topk(torch.tensor([1.0, 2.0]), k=3)


def test_backend_capability_detection_missing_absent_and_present(monkeypatch, tmp_path):
    """backend.py capability detectors handle missing engines (None), older engines (False), and supported engines (True)."""
    # 1. Missing engines (ensure neither vllm nor sglang is in sys.modules or find_spec)
    real_find_spec = backend.importlib.util.find_spec
    monkeypatch.setattr(
        backend.importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name.split(".")[0] in ("vllm", "sglang") else real_find_spec(name, *a, **kw),
    )
    for mod_key in list(sys.modules):
        if mod_key.split(".")[0] in ("vllm", "sglang"):
            monkeypatch.delitem(sys.modules, mod_key, raising=False)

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

    # 2. Installed vLLM & SGLang WITHOUT the new capabilities -> False
    @dataclass
    class _OldEngineArgs:
        model: str = ""

    @dataclass
    class _OldServerArgs:
        model_path: str = ""

    vllm_pkg = types.ModuleType("vllm")
    vllm_arg_mod = types.ModuleType("vllm.engine.arg_utils")
    vllm_arg_mod.EngineArgs = _OldEngineArgs
    sglang_pkg = types.ModuleType("sglang")
    sglang_arg_mod = types.ModuleType("sglang.srt.server_args")
    sglang_arg_mod.ServerArgs = _OldServerArgs

    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", vllm_arg_mod)
    monkeypatch.setitem(sys.modules, "sglang", sglang_pkg)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", sglang_arg_mod)

    assert backend.vllm_supports_gvr_topk() is False
    assert backend.sglang_supports_gvr_topk() is False
    assert backend.vllm_supports_qsa_gdn_rollback() is False
    assert backend.sglang_supports_qsa_gdn_rollback() is False
    assert backend.vllm_supports_kimi_k3_projected_input() is False
    assert backend.sglang_supports_kimi_k3_projected_input() is False

    # 3. Installed vLLM & SGLang WITH capabilities (dataclass fields + .py file via find_spec without importing!)
    @dataclass
    class _NewEngineArgs:
        enable_gvr_topk: bool = False
        enable_gdn_spec_rollback: bool = False

    vllm_arg_mod.EngineArgs = _NewEngineArgs

    kimi_py = tmp_path / "kimi_k3.py"
    kimi_py.write_text("class KimiK3ForCausalLM:\n    def reconstruct_projected_input(self): pass\n", encoding="utf-8")
    gvr_py = tmp_path / "gvr_topk.py"
    gvr_py.write_text("def self_sampling_gvr(scores, k): pass\n", encoding="utf-8")

    sglang_rollback_mod = types.ModuleType("sglang.srt.mem_cache.mamba_radix_cache")
    sglang_rollback_mod.gdn_transactional_rollback = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.mamba_radix_cache", sglang_rollback_mod)

    @dataclass
    class _NewServerArgs:
        kimi_k3_projected_input: bool = False

    sglang_arg_mod.ServerArgs = _NewServerArgs

    def _fake_find_spec(name, *a, **kw):
        if name == "vllm.model_executor.models.kimi_k3":
            return types.SimpleNamespace(origin=str(kimi_py))
        if name == "sglang.srt.layers.attention.gvr_topk":
            return types.SimpleNamespace(origin=str(gvr_py))
        if name.split(".")[0] in ("vllm", "sglang"):
            return None
        return real_find_spec(name, *a, **kw)

    monkeypatch.setattr(backend.importlib.util, "find_spec", _fake_find_spec)

    assert backend.vllm_supports_gvr_topk() is True
    assert backend.vllm_supports_qsa_gdn_rollback() is True
    assert backend.vllm_supports_kimi_k3_projected_input() is True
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


def test_model_family_detectors_no_false_positives():
    """Qwen3.6, Qwen4, and Kimi K3 detectors match their targets without false positives on sibling families."""
    assert is_qwen36_model(model_name="Qwen/Qwen3.6-35B-A3B")[0] is True
    assert is_qwen36_model({"model_type": "qwen3_6_moe"})[0] is True
    assert is_qwen36_model(model_name="Qwen/Qwen3.5-35B-A3B")[0] is False
    assert is_qwen36_model(model_name="Qwen/Qwen3-8B")[0] is False

    assert is_qwen4_model(model_name="Qwen/Qwen4-35B-A3B")[0] is True
    assert is_qwen4_model({"model_type": "qwen4_moe"})[0] is True
    assert is_qwen4_model(model_name="Qwen/Qwen3-4B")[0] is False

    assert is_kimi_k3_model(model_name="moonshotai/Kimi-K3-Instruct")[0] is True
    assert is_kimi_k3_model({"projected_input_reconstruction": True})[0] is True
    assert is_kimi_k3_model(model_name="moonshotai/Kimi-K2-Instruct")[0] is False


def test_counterexample_guards_overtone_qwen36_qwen4_caltree_dmtp_fusespec():
    """All issue #1418 counterexample & regression guards fire accurately in both advisory and strict modes."""
    # 1. OVERTONE on Qwen3.6-35B-A3B: blocked (0.48-0.67x AR slowdown)
    q36 = evaluate_speculative_decoding_policy(
        "overtone",
        model_name="Qwen/Qwen3.6-35B-A3B",
        config={"model_type": "qwen3_6_moe", "num_experts": 128, "mamba_d_state": 16},
        concurrency=1,
    )
    assert q36["allowed"] is False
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

    # 3. OVERTONE on Qwen4 at c == 1: still deferred (Prop. 1 reference only)
    q4_c1 = evaluate_speculative_decoding_policy(
        "overtone", model_name="Qwen/Qwen4-35B-A3B", concurrency=1
    )
    assert q4_c1["allowed"] is False
    assert "overtone_adoption_deferred" in q4_c1["guard_codes"]
    assert q4_c1["gdn_rollback_design_contract"]["overtone_runtime_enabled"] is False

    # 4. CalTree large-batch guard (B >= 16 blocked; B == 12 warned; B == 4 allowed)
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

    # 6. Ocyroe Dense-only scope guard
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

    # 7. QuotaAccept scope guard
    qa_b2 = evaluate_speculative_decoding_policy("quota_accept", batch_size=2, temperature=1.0)
    assert qa_b2["allowed"] is False
    assert "quota_accept_batch_unverified" in qa_b2["guard_codes"]
    qa_greedy = evaluate_speculative_decoding_policy("quota_accept", batch_size=1, temperature=0.0)
    assert qa_greedy["allowed"] is True
    assert qa_greedy["mode_detail"] == "greedy_exact_match"
    qa_t07 = evaluate_speculative_decoding_policy("quota_accept", batch_size=1, temperature=0.7)
    assert qa_t07["allowed"] is True
    assert "quota_accept_non_unit_temperature_warning" in qa_t07["guard_codes"]


def test_backend_resolve_speculative_config_enforces_issue_1418_guards():
    """backend.resolve_speculative_config enforces OVERTONE/DMTP/FuseSpec/CalTree/QuotaAccept/Ocyroe guards."""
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
    with pytest.raises(ValueError, match="batch_size == 1"):
        backend.resolve_speculative_config("quota_accept", batch_size=4, temperature=1.0)
    with pytest.raises(ValueError, match="Dense architectures"):
        backend.resolve_speculative_config("ocyroe", config={"model_type": "qwen3_moe", "num_experts": 64})

    # Allowed configurations resolve cleanly
    ct_cfg, ct_why = backend.resolve_speculative_config("caltree", batch_size=4)
    assert ct_cfg == {"method": "caltree"}
    assert "require_bf16_parity_audit=True" in ct_why

    oc_cfg, oc_why = backend.resolve_speculative_config("ocyroe", config={"model_type": "qwen3"})
    assert oc_cfg == {"method": "ocyroe"}
    assert "arch=dense" in oc_why

    qa_cfg, _ = backend.resolve_speculative_config("quota_accept", batch_size=1, temperature=0.0)
    assert qa_cfg == {"method": "quota_accept", "mode": "greedy_exact_match"}

    # Qwen4 c >= 2 MTP-3 note on MTP resolution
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
    cfg = config if config is not None else {"model_type": "qwen3_6_moe", "num_experts": 128, "torch_dtype": "bfloat16"}
    (artifacts / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"fake-bf16-weights")
    sizes = {p.name: p.stat().st_size for p in sorted(artifacts.iterdir()) if p.is_file()}
    hashes = artifact_hashes(artifacts)
    manifest_mod.append_event(
        run_dir, m, "save", status="ok", path=str(artifacts), sizes=sizes, hashes=hashes,
        model=model, resolved_revision=REV_A,
    )
    return run_dir


def test_serve_build_plan_enforces_speculative_guards_and_records_policy(tmp_path):
    """serve.build_plan refuses blocked speculative configs (even on --side edited) and records allowed policy."""
    q36_run = _make_serve_run_dir(tmp_path / "q36", model="Qwen/Qwen3.6-35B-A3B")
    # OVERTONE refused on Qwen3.6 --side edited via --speculative-config JSON
    with pytest.raises(ValueError, match="0.48-0.67x AR"):
        serve.build_plan(
            q36_run,
            "edited",
            extra_args=["--speculative-config", '{"method": "overtone"}'],
            require_vllm=False,
        )

    # Dotted CLI flag form for DMTP/FuseSpec refused
    with pytest.raises(ValueError, match="watch-only"):
        serve.build_plan(
            q36_run,
            "edited",
            extra_args=["--speculative-config.method=dmtp"],
            require_vllm=False,
        )

    # CalTree at --max-num-seqs 16 refused
    dense_run = _make_serve_run_dir(
        tmp_path / "dense",
        model="Qwen/Qwen3-8B",
        config={"model_type": "qwen3", "torch_dtype": "bfloat16"},
    )
    with pytest.raises(ValueError, match="B >= 16"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--max-num-seqs", "16", "--speculative-config", '{"method": "caltree"}'],
            require_vllm=False,
        )

    # Deterministic audit refuses dotted --speculative-config.method
    with pytest.raises(ValueError, match="--deterministic-audit disables speculative decoding"):
        serve.build_plan(
            dense_run,
            "edited",
            extra_args=["--speculative-config.method=caltree"],
            deterministic_audit=True,
            require_vllm=False,
        )

    # Allowed CalTree at --max-num-seqs 4 succeeds and attaches speculative_policy_guard to record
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


def test_manifest_speculative_audit_records_bf16_parity_and_per_batch_tok_s(tmp_path):
    """BF16 greedy/sampling exact parity, per-batch tok/s, speedup vs AR, and guard decisions persist to manifest.yaml."""
    run_dir = tmp_path / "audit-run"
    manifest_mod.init_manifest(run_dir, model="Qwen/Qwen3-8B", config="edit", seed=0)

    # 1. Record verified Ocyroe audit (BF16 greedy + sampling parity + per-batch tok/s)
    ocyroe_guard = evaluate_speculative_decoding_policy(
        "ocyroe", model_name="Qwen/Qwen3-8B", config={"model_type": "qwen3"}, batch_size=1, bf16_parity_verified=True
    )
    ocyroe_rec = build_speculative_audit_record(
        "ocyroe",
        model_name="Qwen/Qwen3-8B",
        bf16_greedy_parity={"exact_match": True, "max_abs_logit_diff": 0.0, "tokens_compared": 2048},
        bf16_sampling_parity={"exact_match": True, "distribution_tv_distance": 1.2e-14, "temperature": 1.0},
        batch_throughput={1: 182.4, 4: 410.0},
        ar_baseline_by_batch={1: 62.0, 4: 195.0},
        guard_decision=ocyroe_guard,
        notes=["32K reasoning prefix LSE-decomposed verification"],
    )
    record_speculative_audit_to_manifest(run_dir, ocyroe_rec)

    # 2. Record CalTree audit via serve.record_speculative_decode_audit (showing B=16 regression vs B=1..8 gains)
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

    # Reload manifest.yaml cleanly from disk and validate all persisted fields
    loaded = manifest_mod.load(run_dir)
    section = loaded["speculative_decoding_audit"]
    assert set(section["methods"].keys()) == {"ocyroe", "caltree", "overtone"}
    assert section["latest_method"] == "overtone"

    oc_saved = section["methods"]["ocyroe"]
    assert oc_saved["bf16_greedy_parity"]["exact_match"] is True
    assert oc_saved["bf16_sampling_parity"]["distribution_tv_distance"] < 1e-12
    assert oc_saved["throughput_by_batch"] == {"1": 182.4, "4": 410.0}
    assert oc_saved["speedup_by_batch"]["1"] == pytest.approx(182.4 / 62.0, rel=1e-5)
    assert oc_saved["summary"]["bf16_parity_passed"] is True
    assert oc_saved["summary"]["any_regression_vs_ar"] is False

    ct_saved = section["methods"]["caltree"]
    assert ct_saved["summary"]["batch_sizes_measured"] == [1, 8, 16]
    assert ct_saved["summary"]["any_regression_vs_ar"] is True
    assert ct_saved["speedup_by_batch"]["16"] == pytest.approx(0.84, rel=1e-5)

    ov_saved = section["methods"]["overtone"]
    assert ov_saved["guard_decision"]["allowed"] is False
    assert "overtone_qwen36_regression" in ov_saved["guard_decision"]["guard_codes"]

    # Verify timestamped audit events recorded with expected statuses
    audit_events = [e for e in loaded["events"] if e["event"] == "speculative_decode_audit"]
    assert len(audit_events) == 3
    statuses = {e["details"]["method"]: e["status"] for e in audit_events}
    assert statuses == {"ocyroe": "ok", "caltree": "ok", "overtone": "blocked"}
