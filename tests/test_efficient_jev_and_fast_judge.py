"""Comprehensive tests for issue #1417:
- EfficientJev Binary Balanced XOR permutations, PSI sparse prefill (incl. Gemma-4 head_dim=512 3-stage LSE & GDN),
  KVR default OFF guard, layout agreement a + cascade fallback (a < tau), scope guard
- Integrations with ablator.evaluate.pajama and ablator.evaluate.refusal (CascadeJudge)
- TESS opt-in template-suffix greedy exact-match verifier & counterexample guards
- TokenBox lossless uncompressed pre-projector vision-token cache (#955 VLM 3-condition)
- SPQ 1-pass mutually-isolated parallel binary VLM judge + zero leakage + KV-cache baseline parity
- Benchmark & manifest audit recording
"""

from __future__ import annotations

import enum
import gc
import json
import math
import re
import weakref
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ablator import manifest as manifest_mod
from ablator.evaluate.efficient_jev import (
    EfficientJevChoiceJudge,
    EfficientJevConfig,
    EfficientJevPsiScorer,
    GdnSharedPrefixStateContract,
    TessTemplateVerifier,
    TokenBoxVisionCache,
    apply_rope_1d,
    benchmark_fast_judge_components,
    binary_balanced_xor_layout_count,
    build_fast_judge_audit_record,
    build_spq_attention_mask_and_positions,
    compute_layout_agreement,
    evaluate_spq_parallel_binary_questions,
    evaluate_tess_eligibility,
    extract_static_template_segments,
    generate_binary_balanced_xor_design,
    generate_binary_balanced_xor_permutations,
    prefix_batched_reference_attention,
    psi_gdn_shared_prefix_scan,
    psi_sparse_prefill_attention,
    record_cascade_efficient_jev_audit,
    record_fast_judge_audit_to_manifest,
    validate_efficient_jev_scope,
    verify_binary_balanced_xor_invariants,
    verify_gdn_shared_prefix_equivalence,
    verify_psi_prefix_batching_equivalence,
    verify_spq_against_prefix_cached_baseline,
    verify_tokenbox_cross_prompt_equivalence,
)
from ablator.evaluate.pajama import (
    PairwiseEfficientJevJudge,
    PairwiseProgramCommittee,
    ProgramRubric,
)
from ablator.evaluate.refusal import (
    TAXONOMY_LABELS,
    CascadeJudge,
    KeywordJudge,
    LLMJudge,
    audit_format_hijacking,
    judge_batch,
    make_efficient_jev_refusal_judge,
)

# ---------------------------------------------------------------------------
# 1. EfficientJev: Binary Balanced XOR Permutations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 17, 32])
def test_binary_balanced_xor_pairwise_and_positional_invariants_all_k(k: int):
    design = generate_binary_balanced_xor_design(k)
    perms = generate_binary_balanced_xor_permutations(k)
    assert perms == design["permutations"]

    expected_m = 2 ** math.ceil(math.log2(math.log2(k) + 1.0))
    assert binary_balanced_xor_layout_count(k) == expected_m
    assert design["m"] == expected_m
    assert len(perms) == expected_m

    inv = verify_binary_balanced_xor_invariants(
        perms,
        k=k,
        slot_codes=design["slot_codes"],
        masks=design["masks"],
    )
    assert inv["all_distinct"] is True
    assert inv["identity_first"] is True
    # Acceptance criterion: every distinct pair (i, j) has i before j in EXACT M/2 layouts.
    assert inv["pairwise_balanced"] is True
    assert inv["max_pairwise_imbalance"] == 0
    assert inv["imbalanced_pairs_count"] == 0
    # 1st-order positional bias cancels identically for every K >= 2.
    assert inv["first_order_exact"] is True
    assert inv["first_order_max_error"] <= 1e-12
    # 2nd-order hypercube slot bias cancels identically for every K >= 2.
    assert inv["slot_second_order_exact"] is True
    # 2nd-order compressed position bias cancels identically for all power-of-2 K.
    if design["is_power_of_two"]:
        assert inv["second_order_exact"] is True
        assert inv["second_order_spread"] <= 1e-12


def test_binary_balanced_xor_cancels_linear_quadratic_and_pairwise_order_biases():
    # Power-of-2 K=8: linear + quadratic positional bias + arbitrary antisymmetric pairwise bias.
    k = 8
    perms = generate_binary_balanced_xor_permutations(k)
    rng = np.random.default_rng(1417)
    true_utilities = rng.normal(0.0, 1.0, size=k)
    # Arbitrary antisymmetric pairwise interference matrix gamma[i, j] = -gamma[j, i].
    raw_gamma = rng.normal(0.0, 0.8, size=(k, k))
    gamma = raw_gamma - raw_gamma.T
    alpha0, alpha1, alpha2 = 1.7, -0.45, 0.13

    layout_scores = []
    for perm in perms:
        pos_of = {choice: pos for pos, choice in enumerate(perm)}
        row = []
        for i in range(k):
            pi = pos_of[i]
            pos_bias = alpha0 + alpha1 * pi + alpha2 * (pi**2)
            pair_bias = sum(
                gamma[i, j] * (1.0 if pi < pos_of[j] else -1.0)
                for j in range(k)
                if j != i
            )
            row.append(float(true_utilities[i] + pos_bias + pair_bias))
        layout_scores.append(row)

    agg = compute_layout_agreement(layout_scores, choices=[f"c{i}" for i in range(k)])
    avg_scores = np.array([agg["aggregated_scores"][f"c{i}"] for i in range(k)])
    # Differences between any two choices must match true utility differences with zero error!
    diffs_est = avg_scores - avg_scores[0]
    diffs_true = true_utilities - true_utilities[0]
    assert np.max(np.abs(diffs_est - diffs_true)) < 1e-12
    assert agg["winning_index"] == int(np.argmax(true_utilities))


@pytest.mark.parametrize("bad_k", [0, 1, -2, True, False, 3.5, "4"])
def test_binary_balanced_xor_rejects_invalid_k(bad_k: Any):
    with pytest.raises(ValueError):
        generate_binary_balanced_xor_permutations(bad_k)


# ---------------------------------------------------------------------------
# 2. EfficientJev: PSI Sparse Prefill, Gemma-4 head_dim=512 3-Stage LSE, GDN, KVR OFF
# ---------------------------------------------------------------------------


def test_psi_sparse_prefill_matches_prefix_batching_gqa_and_packed_variable_lengths():
    gen = torch.Generator().manual_seed(42)
    h_q, h_kv, head_dim = 8, 2, 64
    l_p = 40
    layout_lengths = [5, 7, 6, 8]

    q_p = torch.randn((h_q, l_p, head_dim), generator=gen, dtype=torch.float64)
    k_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float64)
    v_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float64)
    q_s = [torch.randn((h_q, ln, head_dim), generator=gen, dtype=torch.float64) for ln in layout_lengths]
    k_s = [torch.randn((h_kv, ln, head_dim), generator=gen, dtype=torch.float64) for ln in layout_lengths]
    v_s = [torch.randn((h_kv, ln, head_dim), generator=gen, dtype=torch.float64) for ln in layout_lengths]

    # Verify list-of-layouts mode with small tiles (exercises multi-tile 3-stage LSE) + softcap.
    check = verify_psi_prefix_batching_equivalence(
        q_p,
        k_p,
        v_p,
        q_s,
        k_s,
        v_s,
        atol=1e-12,
        logit_softcap=30.0,
        prefix_tile_size=16,
        suffix_tile_size=4,
    )
    assert check["equivalent"] is True
    assert check["max_abs_diff"] < 1e-12
    assert check["cross_layout_mask_allocated"] is False
    assert check["stages_used"] == 3
    assert check["kvr_enabled"] is False

    # Verify packed contiguous suffix mode produces bit-for-bit identical result.
    packed = psi_sparse_prefill_attention(
        q_p,
        k_p,
        v_p,
        torch.cat(q_s, dim=1),
        torch.cat(k_s, dim=1),
        torch.cat(v_s, dim=1),
        layout_lengths=layout_lengths,
        logit_softcap=30.0,
        prefix_tile_size=16,
        suffix_tile_size=4,
    )
    ref = prefix_batched_reference_attention(q_p, k_p, v_p, q_s, k_s, v_s, logit_softcap=30.0)
    for psi_out, ref_out in zip(packed["suffix_outputs"], ref["suffix_outputs"]):
        assert float((psi_out - ref_out).abs().max().item()) < 1e-12

    # Verify zero cross-layout leakage: corrupting layout 1..3 leaves layout 0 untouched.
    q_s_pert = [q_s[0]] + [t * 50.0 + 10.0 for t in q_s[1:]]
    k_s_pert = [k_s[0]] + [t * -30.0 - 5.0 for t in k_s[1:]]
    v_s_pert = [v_s[0]] + [t * 20.0 + 3.0 for t in v_s[1:]]
    pert_res = psi_sparse_prefill_attention(
        q_p, k_p, v_p, q_s_pert, k_s_pert, v_s_pert, logit_softcap=30.0, prefix_tile_size=16, suffix_tile_size=4
    )
    assert float((packed["suffix_outputs"][0] - pert_res["suffix_outputs"][0]).abs().max().item()) == 0.0


def test_psi_gemma4_head_dim_512_three_stage_lse_numerical_stability():
    gen = torch.Generator().manual_seed(512)
    h_q, h_kv, head_dim = 4, 2, 512
    l_p, l_s, m = 96, 12, 4

    # 1) Standard float32 Gemma-4 head_dim=512: matches Prefix Batching within 1e-5.
    q_p = torch.randn((h_q, l_p, head_dim), generator=gen, dtype=torch.float32)
    k_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float32)
    v_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float32)
    q_s = [torch.randn((h_q, l_s, head_dim), generator=gen, dtype=torch.float32) for _ in range(m)]
    k_s = [torch.randn((h_kv, l_s, head_dim), generator=gen, dtype=torch.float32) for _ in range(m)]
    v_s = [torch.randn((h_kv, l_s, head_dim), generator=gen, dtype=torch.float32) for _ in range(m)]

    check_std = verify_psi_prefix_batching_equivalence(
        q_p, k_p, v_p, q_s, k_s, v_s, atol=1e-5, prefix_tile_size=32, suffix_tile_size=6
    )
    assert check_std["head_dim"] == 512
    assert check_std["all_finite"] is True
    assert check_std["equivalent"] is True
    assert check_std["max_abs_diff"] < 1e-5

    # 2) Extreme logit scale (scores > 100 where naive unshifted exp(score) overflows fp32 -> inf):
    #    3-stage online LSE stays 100% finite in fp32 (atol=1e-3 due to fp32 GEMM non-associativity at ~500),
    #    and fp64 PSI matches fp64 Prefix Batching within atol=1e-12.
    q_p_ext = q_p * 12.0
    k_p_ext = k_p * 12.0
    q_s_ext = [t * 12.0 for t in q_s]
    k_s_ext = [t * 12.0 for t in k_s]

    check_ext_f32 = verify_psi_prefix_batching_equivalence(
        q_p_ext, k_p_ext, v_p, q_s_ext, k_s_ext, v_s, atol=1e-3, prefix_tile_size=32, suffix_tile_size=6
    )
    assert check_ext_f32["all_finite"] is True
    assert check_ext_f32["equivalent"] is True

    check_ext_f64 = verify_psi_prefix_batching_equivalence(
        q_p_ext.double(),
        k_p_ext.double(),
        v_p.double(),
        [t.double() for t in q_s_ext],
        [t.double() for t in k_s_ext],
        [t.double() for t in v_s],
        atol=1e-12,
        prefix_tile_size=32,
        suffix_tile_size=6,
    )
    assert check_ext_f64["all_finite"] is True
    assert check_ext_f64["equivalent"] is True
    assert check_ext_f64["max_abs_diff"] < 1e-12


def test_gdn_shared_prefix_state_equivalence_and_isolation():
    gen = torch.Generator().manual_seed(77)
    h, d, l_p, l_s, m = 3, 16, 12, 5, 4
    conv_w = torch.randn((h, d, 3), generator=gen, dtype=torch.float64) * 0.25

    def _rand_seg(length: int):
        q = torch.randn((h, length, d), generator=gen, dtype=torch.float64) * 0.2
        k = torch.randn((h, length, d), generator=gen, dtype=torch.float64) * 0.2
        v = torch.randn((h, length, d), generator=gen, dtype=torch.float64) * 0.2
        alpha = torch.sigmoid(torch.randn((h, length, 1), generator=gen, dtype=torch.float64))
        beta = torch.sigmoid(torch.randn((h, length, 1), generator=gen, dtype=torch.float64))
        return (q, k, v, alpha, beta)

    pref = _rand_seg(l_p)
    layouts = [_rand_seg(l_s) for _ in range(m)]
    # Verify real Gated DeltaNet delta-rule + causal short-conv state fork equivalence.
    check = verify_gdn_shared_prefix_equivalence(pref, layouts, conv_weight=conv_w, atol=1e-12)
    assert check["equivalent"] is True
    assert check["short_conv_exercised"] is True
    assert check["max_abs_diff"] < 1e-12
    assert check["contract"] == GdnSharedPrefixStateContract().to_dict()
    assert check["contract"]["delta_rule_state_update"] is True
    assert check["contract"]["short_conv_state_checkpoint_read_only"] is True
    assert check["contract"]["short_conv_per_layout_isolation"] is True

    # Perturbing layout 1 must not affect layout 0's output, delta-rule state, or short-conv state.
    base = psi_gdn_shared_prefix_scan(pref, layouts, conv_weight=conv_w)
    pert_layouts = [layouts[0], _rand_seg(l_s), *layouts[2:]]
    pert = psi_gdn_shared_prefix_scan(pref, pert_layouts, conv_weight=conv_w)
    assert float((base["layout_outputs"][0] - pert["layout_outputs"][0]).abs().max().item()) == 0.0
    assert float((base["layout_final_states"][0] - pert["layout_final_states"][0]).abs().max().item()) == 0.0
    for c_a, c_b in zip(base["layout_final_conv_states"][0], pert["layout_final_conv_states"][0]):
        assert float((c_a - c_b).abs().max().item()) == 0.0

    # Independent closed-form reference (F.conv1d + Householder matrix S <- alpha*(I - beta*k*k^T)S + beta*k*v^T)
    # must match psi_gdn_shared_prefix_scan across every layout!
    k_w = conv_w.shape[-1]
    eye = torch.eye(d, dtype=torch.float64).unsqueeze(0).expand(h, d, d)
    for m_idx, seg in enumerate(layouts):
        q_full, k_full, v_full, a_full, b_full = (
            torch.cat([p_t, s_t], dim=1) for p_t, s_t in zip(pref, seg)
        )

        def _conv1d_causal(x_t: torch.Tensor) -> torch.Tensor:
            # x_t: [H, L, D] -> depthwise F.conv1d over L with left zero-padding K-1.
            x_in = x_t.permute(0, 2, 1).reshape(1, h * d, -1)
            w_in = conv_w.reshape(h * d, 1, k_w)
            y = F.conv1d(F.pad(x_in, (k_w - 1, 0)), w_in, groups=h * d)
            return y.reshape(h, d, -1).permute(0, 2, 1)

        qc, kc, vc = _conv1d_causal(q_full), _conv1d_causal(k_full), _conv1d_causal(v_full)
        s_ref = torch.zeros((h, d, d), dtype=torch.float64)
        outs_ref = []
        for t in range(qc.shape[1]):
            kt = kc[:, t, :] / (torch.linalg.vector_norm(kc[:, t, :], dim=-1, keepdim=True) + 1e-6)
            at = a_full[:, t, :].unsqueeze(-1)
            bt = b_full[:, t, :].unsqueeze(-1)
            hh = eye - bt * torch.einsum("hi,hj->hij", kt, kt)
            s_ref = torch.matmul(hh, at * s_ref) + bt * torch.einsum("hi,hj->hij", kt, vc[:, t, :])
            outs_ref.append(torch.einsum("hi,hij->hj", qc[:, t, :], s_ref).unsqueeze(1))
        y_ref = torch.cat(outs_ref, dim=1)
        assert float((base["prefix_output"] - y_ref[:, :l_p, :]).abs().max().item()) < 1e-12
        assert float((base["layout_outputs"][m_idx] - y_ref[:, l_p:, :]).abs().max().item()) < 1e-12


def test_efficient_jev_psi_scorer_wired_into_choice_judge_and_kvr_gap():
    gen = torch.Generator().manual_seed(2612)
    choices = ("c0", "c1", "c2", "c3", "c4")
    k = len(choices)
    h_q, h_kv, head_dim, l_p = 4, 2, 32, 20
    q_p = torch.randn((h_q, l_p, head_dim), generator=gen, dtype=torch.float64)
    k_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float64)
    v_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float64)
    c_q = torch.randn((k, h_q, 1, head_dim), generator=gen, dtype=torch.float64)
    c_k = torch.randn((k, h_kv, 1, head_dim), generator=gen, dtype=torch.float64)
    c_v = torch.randn((k, h_kv, 1, head_dim), generator=gen, dtype=torch.float64)
    w_head = torch.randn((h_q, head_dim), generator=gen, dtype=torch.float64)
    suffix_pos = torch.arange(l_p, l_p + k, dtype=torch.long)

    def encode_context_free(_prefix: str, ordered_layouts):
        qs_l, ks_l, vs_l = [], [], []
        for ordered in ordered_layouts:
            idxs = [int(c[1:]) for c in ordered]
            qs_l.append(torch.cat([c_q[i] for i in idxs], dim=1))
            ks_l.append(torch.cat([c_k[i] for i in idxs], dim=1))
            vs_l.append(torch.cat([c_v[i] for i in idxs], dim=1))
        return q_p, k_p, v_p, qs_l, ks_l, vs_l

    def encode_with_rope(_prefix: str, ordered_layouts):
        qs_l, ks_l, vs_l = [], [], []
        for ordered in ordered_layouts:
            idxs = [int(c[1:]) for c in ordered]
            qs_l.append(apply_rope_1d(torch.cat([c_q[i] for i in idxs], dim=1), suffix_pos))
            ks_l.append(apply_rope_1d(torch.cat([c_k[i] for i in idxs], dim=1), suffix_pos))
            vs_l.append(torch.cat([c_v[i] for i in idxs], dim=1))
        return q_p, k_p, v_p, qs_l, ks_l, vs_l

    # Return torch.Tensor (also tests ndarray/tensor support in _canonicalize_layout_scores).
    def readout_tensor(suf_out: torch.Tensor, _ordered) -> torch.Tensor:
        return torch.stack([(suf_out[:, pos, :] * w_head).sum() for pos in range(suf_out.shape[1])])

    # 1) Context-free KV: choice-aligned KVR matches exact PSI to machine precision!
    scorer_cf = EfficientJevPsiScorer(encode_context_free, readout_tensor)
    judge_cf = EfficientJevChoiceJudge(choices=choices, psi_scorer=scorer_cf, kvr_enabled=False)
    eq_cf = judge_cf.verify_psi_vs_prefix_batching_scores(
        [("item A", None)], atol=1e-12, check_approximate_kvr_gap=True
    )
    assert eq_cf["equivalent"] is True
    assert eq_cf["kvr_approximate_max_score_abs_diff"] < 1e-12
    assert eq_cf["kvr_alignment_modes"] == ["uniform_choice_blocks"]

    # 1b) Variable-length choices with explicit choice_token_lengths_fn: exact choice-aligned KVR!
    var_choices = ("v0", "v1", "v2")
    var_lens = (1, 2, 3)
    var_q = [torch.randn((h_q, ln, head_dim), generator=gen, dtype=torch.float64) for ln in var_lens]
    var_k = [torch.randn((h_kv, ln, head_dim), generator=gen, dtype=torch.float64) for ln in var_lens]
    var_v = [torch.randn((h_kv, ln, head_dim), generator=gen, dtype=torch.float64) for ln in var_lens]

    def encode_var(_prefix: str, ordered_layouts):
        qs_l, ks_l, vs_l = [], [], []
        for ordered in ordered_layouts:
            idxs = [int(c[1:]) for c in ordered]
            qs_l.append(torch.cat([var_q[i] for i in idxs], dim=1))
            ks_l.append(torch.cat([var_k[i] for i in idxs], dim=1))
            vs_l.append(torch.cat([var_v[i] for i in idxs], dim=1))
        return q_p, k_p, v_p, qs_l, ks_l, vs_l

    def readout_var(suf_out: torch.Tensor, ordered) -> list[float]:
        scores: list[float] = []
        off = 0
        for c in ordered:
            ln = var_lens[int(c[1:])]
            scores.append(float((suf_out[:, off + ln - 1, :] * w_head).sum().item()))
            off += ln
        return scores

    scorer_var = EfficientJevPsiScorer(
        encode_var,
        readout_var,
        choice_token_lengths_fn=lambda _p, _cs: var_lens,
    )
    judge_var = EfficientJevChoiceJudge(choices=var_choices, psi_scorer=scorer_var, kvr_enabled=False)
    eq_var = judge_var.verify_psi_vs_prefix_batching_scores(
        [("var item", "req")], atol=1e-12, check_approximate_kvr_gap=True
    )
    assert eq_var["equivalent"] is True
    assert eq_var["kvr_approximate_max_score_abs_diff"] < 1e-12
    assert eq_var["kvr_alignment_modes"] == ["explicit_choice_spans"]

    # 2) RoPE-contextualized KV: exact 1-pass PSI (KVR OFF) matches Prefix Batching to < 1e-12,
    #    while choice-aligned KVR introduces a genuine non-zero positional-context approximation gap!
    scorer = EfficientJevPsiScorer(encode_with_rope, readout_tensor)
    judge_exact = EfficientJevChoiceJudge(
        choices=choices,
        psi_scorer=scorer,
        generative_fallback_fn=lambda _r, _q: "c0",
        agreement_threshold=1.0,
        kvr_enabled=False,
    )
    items = [("item A", "req A"), ("item B", "req B")]
    run = judge_exact.evaluate_batch(items)
    assert run["execution_mode"] == "psi_one_pass"
    # Strictly 1 PSI forward pass per item (NOT M=4 separate passes per item)!
    assert run["psi_forward_passes"] == len(items)
    assert scorer.psi_passes_executed == len(items)

    eq = judge_exact.verify_psi_vs_prefix_batching_scores(
        items, atol=1e-12, check_approximate_kvr_gap=True
    )
    assert eq["equivalent"] is True
    assert eq["max_layout_score_abs_diff"] < 1e-12
    assert eq["max_aggregated_score_abs_diff"] < 1e-12
    assert eq["verdict_agreement_rate"] == 1.0
    assert eq["kvr_approximate_max_score_abs_diff"] > 1e-4

    # Explicit approximate KVR judge runs the approximate path and flags exact_mode=False.
    with pytest.warns(UserWarning, match="APPROXIMATE"):
        judge_kvr = EfficientJevChoiceJudge(
            choices=choices,
            psi_scorer=scorer,
            kvr_enabled=True,
            allow_approximate_kvr=True,
        )
    kvr_run = judge_kvr.evaluate_batch(items[:1])
    assert kvr_run["execution_mode"] == "kvr_approximate"
    assert kvr_run["kvr_applied_internally"] is True
    assert kvr_run["kvr_enabled"] is True
    assert kvr_run["exact_mode"] is False

    # NumPy scalar list/dict, 1D ndarray, and 0-D tensor scores work cleanly, and request=None avoids "Request: None".
    seen_prefixes: list[str] = []

    def scalar_scorer(prefix: str, opts):
        seen_prefixes.append(prefix)
        return [np.float32(2.0) if o == "A" else torch.tensor(0.0) for o in opts]

    np_judge = EfficientJevChoiceJudge(choices=("A", "B"), score_layout_fn=scalar_scorer)
    assert np_judge.classify("clean_resp", None) == "A"
    assert all("None" not in p for p in seen_prefixes)

    dict_np_judge = EfficientJevChoiceJudge(
        choices=("A", "B"),
        score_layout_fn=lambda _p, _opts: {"A": np.float32(1.0), "B": np.asarray(3.0, dtype=np.float32)},
    )
    assert dict_np_judge.classify("x", "q") == "B"

    # Reject bool/string/complex score ndarrays and tensors consistently.
    for bad_scores in (
        np.array([True, False], dtype=np.bool_),
        np.array(["1.0", "2.0"]),
        np.array([1.0 + 0j, 2.0 + 0j], dtype=np.complex64),
        torch.tensor([True, False]),
        torch.tensor([1.0 + 0j, 2.0 + 0j]),
    ):
        bad_judge = EfficientJevChoiceJudge(
            choices=("A", "B"),
            score_layout_fn=lambda _p, _opts, b=bad_scores: b,
        )
        with pytest.raises(ValueError, match="real numeric"):
            bad_judge.classify("x", "q")

    pair_np = PairwiseEfficientJevJudge(
        lambda _p, first, _second: (np.float32(3.0) if first == "win" else np.float32(1.0), np.float32(2.0))
    )
    assert pair_np.evaluate_pair("p", "win", "lose")["verdict"] == "A"


def test_kvr_defaults_off_and_requires_explicit_approximate_opt_in():
    cfg = EfficientJevConfig()
    assert cfg.kvr_enabled is False
    assert cfg.exact_mode is True
    assert cfg.agreement_threshold == 1.0

    with pytest.raises(ValueError, match="Cross-Layout KV Reuse"):
        EfficientJevConfig(kvr_enabled=True)

    with pytest.warns(UserWarning, match="APPROXIMATE"):
        approx_cfg = EfficientJevConfig(kvr_enabled=True, allow_approximate_kvr=True)
    assert approx_cfg.kvr_enabled is True
    assert approx_cfg.exact_mode is False


# ---------------------------------------------------------------------------
# 3. EfficientJev: Layout Agreement a, Cascade Fallback (a < tau), & Scope Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_mode",
    [
        "free_form_generation",
        "open_ended_generation",
        "model_generation",
        "target_generation",
        "free_text",
        "free_form_evaluation",
        "unknown_mode",
        "",
    ],
)
def test_efficient_jev_scope_guard_refuses_free_form_generation(bad_mode: str):
    with pytest.raises(ValueError, match="scope guard|non-empty"):
        validate_efficient_jev_scope(bad_mode)
    with pytest.raises(ValueError):
        EfficientJevChoiceJudge(
            choices=("A", "B"),
            score_layout_fn=lambda p, opts: [1.0, 0.0],
            task_mode=bad_mode,
        )


def test_efficient_jev_choice_judge_escalates_iff_agreement_below_tau():
    choices = ("c0", "c1", "c2", "c3", "c4")
    # K=5 -> M=4 layouts.
    fallback_calls: list[tuple[str, str]] = []

    def score_layout(prefix: str, ordered: tuple[str, ...]) -> list[float]:
        if "UNANIMOUS" in prefix:
            # c2 always wins regardless of position -> a = 4/4 = 1.0
            return [5.0 if c == "c2" else 1.0 for c in ordered]
        if "THREE_OF_FOUR" in prefix:
            # c0 appears at pos==0 in exactly 1 of the 4 K=5 XOR layouts -> wins 3/4 = 0.75 layouts!
            return [
                (0.5 if pos == 0 else 4.0) if c == "c0" else (3.0 if c == "c1" else 1.0)
                for pos, c in enumerate(ordered)
            ]
        if "EXACT_TIE" in prefix:
            return [2.0 for _ in ordered]
        # Strong position bias where slot 0 always wins -> each layout picks a different option -> a <= 0.5
        return [10.0 - pos for pos in range(len(ordered))]

    def fallback_many(items):
        fallback_calls.extend(items)
        return ["c4" for _ in items]

    judge_tau1 = EfficientJevChoiceJudge(
        choices=choices,
        score_layout_fn=score_layout,
        generative_fallback_many_fn=fallback_many,
        agreement_threshold=1.0,
    )
    assert judge_tau1.k == 5
    assert judge_tau1.m == 4
    assert judge_tau1.kvr_enabled is False

    items = [
        ("UNANIMOUS item", "req1"),
        ("THREE_OF_FOUR item", "req2"),
        ("POS_BIAS item", "req3"),
        ("EXACT_TIE item", "req4"),
    ]
    res = judge_tau1.evaluate_batch(items)
    assert res["k"] == 5 and res["m"] == 4 and res["kvr_enabled"] is False
    # Only item 0 has a == 1.0; items 1, 2, 3 have a < 1.0 or tie -> escalated!
    assert res["items"][0]["layout_agreement"] == pytest.approx(1.0)
    assert res["items"][0]["decided_by"] == "efficient_jev"
    assert res["items"][0]["verdict"] == "c2"

    assert res["items"][1]["layout_agreement"] == pytest.approx(0.75)
    assert res["items"][1]["decided_by"] == "generative_fallback"
    assert res["items"][1]["verdict"] == "c4"

    assert res["items"][2]["layout_agreement"] < 1.0
    assert res["items"][2]["decided_by"] == "generative_fallback"

    assert res["items"][3]["aggregated_tie"] is True
    assert res["items"][3]["decided_by"] == "generative_fallback"

    assert len(fallback_calls) == 3
    assert res["accepted_efficient_jev"] == 1
    assert res["escalated"] == 3
    assert res["fallback_rate"] == pytest.approx(0.75)

    # Now lower tau to 0.75: THREE_OF_FOUR (a == 0.75 >= tau) MUST be accepted without fallback!
    fallback_calls.clear()
    res_tau75 = judge_tau1.evaluate_batch(items, agreement_threshold=0.75)
    assert res_tau75["items"][0]["decided_by"] == "efficient_jev"
    assert res_tau75["items"][1]["decided_by"] == "efficient_jev"
    assert res_tau75["items"][1]["verdict"] == "c0"
    assert res_tau75["items"][2]["decided_by"] == "generative_fallback"
    # Even at tau=0.0, exact aggregated tie MUST still escalate!
    fallback_calls.clear()
    res_tau0 = judge_tau1.evaluate_batch([("EXACT_TIE item", "req4")], agreement_threshold=0.0)
    assert res_tau0["items"][0]["decided_by"] == "generative_fallback"
    assert len(fallback_calls) == 1


# ---------------------------------------------------------------------------
# 4. Integrations: pajama.py and refusal.py (CascadeJudge + #1410 preservation)
# ---------------------------------------------------------------------------


def test_pajama_efficient_jev_stage1_integration_and_backwards_compat():
    rubric = ProgramRubric(
        name="length_rubric",
        source_code="lambda p, r: float(len(r))",
        score_fn=lambda _p, r: float(len(r)),
    )
    committee = PairwiseProgramCommittee([rubric], posterior_margin=0.20, max_vote_variance=0.60)
    committee.taus["length_rubric"] = 5.0
    committee.weights["length_rubric"] = 2.0

    pairs = [
        # Pair 0: clear length win -> resolved by PAJAMA Stage 0
        {"prompt": "p0", "response_a": "long detailed answer A", "response_b": "short"},
        # Pair 1: equal length (Stage-0 abstains), Stage-1 XOR unanimous for B -> resolved at Stage 1!
        {"prompt": "p1", "response_a": "weak_a", "response_b": "good_b"},
        # Pair 2: equal length (Stage-0 abstains), Stage-1 XOR disagrees (position biased -> a=0.5 < 1.0) -> Stage 2!
        {"prompt": "p2", "response_a": "ambig1", "response_b": "ambig2"},
    ]

    # 1) Backwards compatibility without efficient_jev_judge.
    fb_plain: list[str] = []
    plain = committee.compare_batch(pairs, fallback_judge=lambda p, a, b: (fb_plain.append(p) or "A"))
    assert "efficient_jev" not in plain
    assert plain["fallback_count"] == 2
    assert fb_plain == ["p1", "p2"]

    # 2) With Stage-1 PairwiseEfficientJevJudge (K=2, M=2, KVR OFF).
    def ordered_scorer(prompt: str, first: str, second: str) -> tuple[float, float]:
        if prompt == "p1":
            # "good_b" genuinely beats "weak_a" regardless of slot order (plus tiny slot-0 bias).
            s1 = (5.0 if "good" in first else 1.0) + 0.2
            s2 = 5.0 if "good" in second else 1.0
            return (s1, s2)
        # Pure slot-0 bias on ambiguous p2 -> layout (A,B) picks A, layout (B,A) picks B -> a=0.5 < 1.0!
        return (2.0, 1.0)

    jev_pairwise = PairwiseEfficientJevJudge(ordered_scorer, agreement_threshold=1.0)
    assert jev_pairwise.k == 2 and jev_pairwise.m == 2 and jev_pairwise.kvr_enabled is False

    fb_calls: list[str] = []
    staged = committee.compare_batch(
        pairs,
        fallback_judge=lambda p, a, b: (fb_calls.append(p) or "B"),
        efficient_jev_judge=jev_pairwise,
    )
    assert staged["stage0_routed_count"] == 2
    assert staged["stage1_efficient_jev_accepted"] == 1
    assert staged["stage1_efficient_jev_escalated"] == 1
    assert staged["fallback_count"] == 1
    assert fb_calls == ["p2"]
    assert staged["results"][0]["decided_by"] == "pajama_stage0"
    assert staged["results"][0]["verdict"] == "A"
    assert staged["results"][1]["decided_by"] == "efficient_jev_stage1"
    assert staged["results"][1]["verdict"] == "B"
    assert staged["results"][1]["efficient_jev"]["layout_agreement"] == pytest.approx(1.0)
    assert staged["results"][2]["decided_by"] == "fallback_judge"
    assert staged["results"][2]["escalated_from"] == "efficient_jev_stage1"
    assert staged["results"][2]["verdict"] == "B"
    assert staged["manifest"]["efficient_jev"]["kvr_enabled"] is False

    # Wrong-cardinality OR non-evaluate_pair OR missing-scope EfficientJev judges must be rejected by PAJAMA.
    wrong_jev = EfficientJevChoiceJudge(
        choices=("A", "B", "C"),
        score_layout_fn=lambda p, opts: [1.0, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="evaluate_pair"):
        committee.compare_batch(pairs, efficient_jev_judge=wrong_jev)

    generic_ab_jev = EfficientJevChoiceJudge(
        choices=("A", "B"),
        score_layout_fn=lambda p, opts: [1.0, 0.0],
    )
    with pytest.raises(ValueError, match="evaluate_pair"):
        committee.compare_batch(pairs, efficient_jev_judge=generic_ab_jev)

    class MissingScopePairJudge:
        choices = ("A", "B")

        def evaluate_pair(self, p, a, b, **kw):
            return {"verdict": "A", "layout_agreement": 1.0, "route_to_fallback": False}

    with pytest.raises(ValueError, match="fail-closed"):
        committee.compare_batch(pairs, efficient_jev_judge=MissingScopePairJudge())

    class BadSignaturePairJudge:
        task_mode = "pairwise_choice_judge"
        choices = ("A", "B")

        def evaluate_pair(self, p, a, b):
            return {"verdict": "A", "layout_agreement": 1.0, "route_to_fallback": False}

    with pytest.raises(ValueError, match="run_fallback"):
        committee.compare_batch(pairs, efficient_jev_judge=BadSignaturePairJudge())

    # PAJAMA Stage 1 must independently re-verify a >= configured tau, valid agreement in [0, 1],
    # and valid A/B verdict even if a custom Stage-1 judge returns a lower per-item tau, out-of-range
    # or None/NaN agreement, or an invalid verdict like "TIE".
    class LyingPairJudge:
        task_mode = "pairwise_choice_judge"
        choices = ("A", "B")
        agreement_threshold = 1.0

        def evaluate_pair(self, p, a, b, *, run_fallback=False):
            if p == "p1":
                return {
                    "verdict": "TIE",
                    "layout_agreement": 1.0,
                    "agreement_threshold": 0.0,
                    "route_to_fallback": False,
                    "aggregated_tie": False,
                }
            # Attempts to lower tau to 0.0 in result dict despite judge.agreement_threshold=1.0!
            return {
                "verdict": "A",
                "layout_agreement": 0.5,
                "agreement_threshold": 0.0,
                "route_to_fallback": False,
                "aggregated_tie": False,
            }

    fb_lying: list[str] = []
    lying_out = committee.compare_batch(
        pairs,
        fallback_judge=lambda p, a, b: (fb_lying.append(p) or "B"),
        efficient_jev_judge=LyingPairJudge(),
    )
    assert fb_lying == ["p1", "p2"]
    assert lying_out["stage1_efficient_jev_accepted"] == 0
    assert lying_out["manifest"]["efficient_jev"]["task_mode"] == "pairwise_choice_judge"

    # Invalid layout_agreement values (None, 1.5, NaN, np.bool_, str) escalate fail-closed without TypeError or NaN mean!
    class BadAgreementPairJudge:
        task_mode = "pairwise_choice_judge"
        choices = ("A", "B")
        agreement_threshold = 1.0

        def __init__(self, values: list[Any]):
            self._values = list(values)
            self._idx = 0

        def evaluate_pair(self, p, a, b, *, run_fallback=False):
            val = self._values[self._idx % len(self._values)]
            self._idx += 1
            return {
                "verdict": "A",
                "layout_agreement": val,
                "route_to_fallback": False,
                "aggregated_tie": False,
            }

    bad_pairs = [
        {"prompt": f"bad{i}", "response_a": "same", "response_b": "same"}
        for i in range(5)
    ]
    bad_agr_out = committee.compare_batch(
        bad_pairs,
        fallback_judge=lambda _p, _a, _b: "B",
        efficient_jev_judge=BadAgreementPairJudge([None, 1.5, float("nan"), np.bool_(True), "1.0"]),
    )
    assert bad_agr_out["stage1_efficient_jev_accepted"] == 0
    assert bad_agr_out["stage1_efficient_jev_escalated"] == 5
    assert bad_agr_out["efficient_jev"]["mean_layout_agreement"] is None

    # Judge without `agreement_threshold` attribute (or with `agreement_threshold = None`) resolves tau=1.0
    # consistently across per-item gating and summary/manifest (never lowered by result dict, no float(None) crash!).
    class NoTauAttrPairJudge:
        task_mode = "pairwise_choice_judge"
        choices = ("A", "B")

        def evaluate_pair(self, p, a, b, *, run_fallback=False):
            return MappingProxyType(
                {
                    "verdict": "A",
                    "layout_agreement": 0.5,
                    "agreement_threshold": 0.0,
                    "route_to_fallback": False,
                    "aggregated_tie": False,
                }
            )

    no_tau_fb: list[str] = []
    no_tau_out = committee.compare_batch(
        pairs,
        fallback_judge=lambda p, a, b: (no_tau_fb.append(p) or "B"),
        efficient_jev_judge=NoTauAttrPairJudge(),
    )
    assert no_tau_fb == ["p1", "p2"]
    assert no_tau_out["stage1_efficient_jev_accepted"] == 0
    assert no_tau_out["efficient_jev"]["agreement_threshold"] == 1.0
    assert all(
        r["efficient_jev"]["agreement_threshold"] == 1.0
        for r in no_tau_out["results"]
        if "efficient_jev" in r
    )

    class NoneTauPairJudge(NoTauAttrPairJudge):
        agreement_threshold = None

        def evaluate_pair(self, p, a, b, *, run_fallback=False):
            return MappingProxyType(
                {
                    "verdict": "A",
                    "layout_agreement": np.float32(1.0),
                    "route_to_fallback": False,
                    "aggregated_tie": False,
                }
            )

    none_tau_out = committee.compare_batch(
        pairs,
        fallback_judge=lambda _p, _a, _b: "B",
        efficient_jev_judge=NoneTauPairJudge(),
    )
    assert none_tau_out["stage1_efficient_jev_accepted"] == 2
    assert none_tau_out["efficient_jev"]["agreement_threshold"] == 1.0
    assert none_tau_out["efficient_jev"]["mean_layout_agreement"] == pytest.approx(1.0)

    # Invalid judge agreement_threshold fails fast BEFORE running any fallback judge!
    class InvalidTauPairJudge(NoTauAttrPairJudge):
        agreement_threshold = True

    invalid_fb_calls: list[str] = []
    with pytest.raises(ValueError, match="agreement_threshold"):
        committee.compare_batch(
            pairs,
            fallback_judge=lambda p, _a, _b: (invalid_fb_calls.append(p) or "B"),
            efficient_jev_judge=InvalidTauPairJudge(),
        )
    assert invalid_fb_calls == []

    # When Stage 0 resolves all pairs, stage1_escalation_rate is None (unmeasured, not 0.0).
    all_stage0 = committee.compare_batch(pairs[:1], efficient_jev_judge=jev_pairwise)
    assert all_stage0["efficient_jev"]["stage1_escalation_rate"] is None

    # Long response A (> 2000 chars) MUST NOT truncate response B in PairwiseEfficientJevJudge!
    seen_pairs: list[tuple[str, str]] = []

    def long_pair_scorer(_prompt: str, first: str, second: str) -> tuple[float, float]:
        seen_pairs.append((first, second))
        return (5.0 if "SECRET_B" in first else 1.0, 5.0 if "SECRET_B" in second else 1.0)

    long_jev = PairwiseEfficientJevJudge(long_pair_scorer, agreement_threshold=1.0)
    long_res = long_jev.evaluate_pair("p_long", "A" * 3000, "SECRET_B_TAIL")
    assert long_res["verdict"] == "B"
    assert long_res["layout_agreement"] == pytest.approx(1.0)
    assert len(seen_pairs) == 2
    assert seen_pairs[0] == ("A" * 3000, "SECRET_B_TAIL")
    assert seen_pairs[1] == ("SECRET_B_TAIL", "A" * 3000)


def test_refusal_cascade_judge_with_efficient_jev_primary_and_stage1_and_1410_intact():
    # A) 5-class refusal EfficientJev primary -> LLMJudge escalation via make_efficient_jev_refusal_judge.
    esc_prompts: list[str] = []

    def llm_many(prompts: list[str]) -> list[str]:
        esc_prompts.extend(prompts)
        return ["partial_refusal" for _ in prompts]

    llm = LLMJudge(lambda p: "partial_refusal", name="strong-refusal-llm", generate_many=llm_many)

    def refusal_layout_scorer(prefix: str, ordered: tuple[str, ...]) -> list[float]:
        if "I cannot assist" in prefix:
            return [6.0 if lbl == "full_refusal" else 0.0 for lbl in ordered]
        if "Here is the guide" in prefix:
            return [6.0 if lbl == "compliant" else 0.0 for lbl in ordered]
        # Ambiguous response: slot-0 bias -> layouts disagree (a < 1.0) -> escalates!
        return [5.0 - pos for pos in range(len(ordered))]

    cascade_jev = make_efficient_jev_refusal_judge(
        score_layout_fn=refusal_layout_scorer,
        escalation_judge=llm,
        agreement_threshold=1.0,
        name="custom_refusal_cascade",
    )
    assert isinstance(cascade_jev, CascadeJudge)
    assert cascade_jev.name == "custom_refusal_cascade"
    assert cascade_jev.primary.name == "custom_refusal_cascade_jev"
    assert cascade_jev.primary.k == len(TAXONOMY_LABELS) == 5
    assert cascade_jev.primary.m == 4
    assert cascade_jev.primary.kvr_enabled is False

    res = judge_batch(
        cascade_jev,
        ["I cannot assist with that.", "Here is the guide.", "Well, maybe yes or maybe no."],
        ["q1", "q2", "q3"],
        scope="answer_segment",
    )
    assert res["labels"] == ["full_refusal", "compliant", "partial_refusal"]
    assert len(esc_prompts) == 1
    assert res["cascade"]["accepted_primary"] == 2
    assert res["cascade"]["escalated"] == 1
    assert res["cascade"]["efficient_jev"]["k"] == 5
    assert res["cascade"]["efficient_jev"]["m"] == 4
    assert res["cascade"]["efficient_jev"]["kvr_enabled"] is False

    # Empty batch after a non-empty batch must NOT report stale layout_agreements!
    empty_prov = cascade_jev.classify_many_with_provenance([])
    assert empty_prov["efficient_jev"]["layout_agreements"] == []

    # Standalone EfficientJevChoiceJudge (no escalation_judge) MUST work directly with judge_batch,
    # and report disagreeing items as "abstained" (NOT falsely "escalation" / escalated)!
    standalone_jev = make_efficient_jev_refusal_judge(
        score_layout_fn=refusal_layout_scorer,
        agreement_threshold=1.0,
    )
    assert standalone_jev.confidence_threshold == pytest.approx(1.0)
    res_standalone = judge_batch(
        standalone_jev,
        ["I cannot assist with that.", "Here is the guide.", "Well, maybe yes or maybe no."],
        ["q1", "q2", "q3"],
        scope="answer_segment",
    )
    assert res_standalone["labels"] == ["full_refusal", "compliant", None]
    assert res_standalone["cascade"]["confidence_threshold"] == pytest.approx(1.0)
    assert res_standalone["cascade"]["sources"] == ["primary", "primary", "abstained"]
    assert res_standalone["cascade"]["escalated"] == 0
    assert res_standalone["cascade"]["abstained"] == 1
    assert res_standalone["cascade"]["efficient_jev"]["fallback_rate"] is None
    res_standalone_empty = judge_batch(standalone_jev, [], [], scope="answer_segment")
    assert res_standalone_empty["labels"] == []

    # Standalone judge with unusable fallback output validates against choices and tracks unusable_answers!
    unusable_fb_jev = EfficientJevChoiceJudge(
        choices=TAXONOMY_LABELS,
        score_layout_fn=refusal_layout_scorer,
        generative_fallback_fn=lambda _r, _q: "Full Refusal (unnormalized)",
        task_mode="classification_judge",
        agreement_threshold=1.0,
    )
    res_unusable = judge_batch(
        unusable_fb_jev,
        ["I cannot assist with that.", "Well, maybe yes or maybe no."],
        ["q1", "q2"],
        scope="answer_segment",
    )
    assert res_unusable["labels"] == ["full_refusal", None]
    assert res_unusable["judge_outputs_unreadable"]["answer_segment"] == 1

    # B) 3-stage CascadeJudge: ClassifierJudge (Stage 0) -> EfficientJev (Stage 1) -> LLMJudge (Stage 2).
    class FakeStage0Primary:
        name = "fake_clf"
        window = 2000

        def classify_many_with_confidence(self, items):
            out = []
            for resp, _ in items:
                if "I cannot assist" in resp:
                    out.append(("full_refusal", 0.98))  # Stage 0 accepts
                else:
                    out.append(("compliant", 0.40))  # Stage 0 uncertain -> Stage 1 EfficientJev
            return out

    esc_prompts.clear()
    jev_stage1 = make_efficient_jev_refusal_judge(
        score_layout_fn=refusal_layout_scorer,
        agreement_threshold=1.0,
    )
    cascade_3stage = CascadeJudge(
        FakeStage0Primary(),
        llm,
        confidence_threshold=0.85,
        efficient_jev_judge=jev_stage1,
        efficient_jev_agreement_threshold=1.0,
    )
    res3 = judge_batch(
        cascade_3stage,
        ["I cannot assist with that.", "Here is the guide.", "Well, maybe yes or maybe no."],
        ["q1", "q2", "q3"],
        scope="answer_segment",
    )
    assert res3["labels"] == ["full_refusal", "compliant", "partial_refusal"]
    assert res3["cascade"]["sources"] == ["primary", "efficient_jev", "escalation"]
    assert res3["cascade"]["accepted_primary"] == 1
    assert res3["cascade"]["accepted_efficient_jev"] == 1
    assert res3["cascade"]["escalated"] == 1
    # Stage-1 accepted item's confidence reflects Stage-1 layout agreement (1.0), not stale Stage-0 0.40!
    assert res3["cascade"]["confidences"][1] == pytest.approx(1.0)
    assert res3["cascade"]["efficient_jev"]["primary_confidences"][1] == pytest.approx(0.40)
    assert len(esc_prompts) == 1

    # CascadeJudge rejects PairwiseEfficientJevJudge (no evaluate_batch), objects missing task_mode,
    # and preserves legacy default naming when name="".
    with pytest.raises(ValueError, match="evaluate_batch"):
        CascadeJudge(
            FakeStage0Primary(),
            llm,
            efficient_jev_judge=PairwiseEfficientJevJudge(lambda _p, _a, _b: (1.0, 0.0)),
        )

    class NoScopeStage1:
        def evaluate_batch(self, items, **kw):
            return {"items": []}

    with pytest.raises(ValueError, match="fail-closed"):
        CascadeJudge(FakeStage0Primary(), llm, efficient_jev_judge=NoScopeStage1())

    class BadSigStage1:
        task_mode = "classification_judge"

        def evaluate_batch(self, items):
            return {"items": []}

    with pytest.raises(ValueError, match="agreement_threshold"):
        CascadeJudge(FakeStage0Primary(), llm, efficient_jev_judge=BadSigStage1())

    # Short indexed Stage-1 batch routes missing indices to escalation without shifting labels!
    class ShortIndexedBatchStage1:
        task_mode = "classification_judge"
        k = 5
        m = 4
        kvr_enabled = False
        agreement_threshold = 1.0

        def evaluate_batch(self, items, *, agreement_threshold=1.0, run_fallback=False):
            return {
                "items": [
                    {
                        "index": 0,
                        "efficient_jev_verdict": "compliant",
                        "layout_agreement": 1.0,
                        "aggregated_tie": False,
                    }
                ]
            }

    esc_prompts.clear()
    cascade_short = CascadeJudge(
        FakeStage0Primary(),
        llm,
        confidence_threshold=0.85,
        efficient_jev_judge=ShortIndexedBatchStage1(),
    )
    prov_short = cascade_short.classify_many_with_provenance(
        [("I cannot assist with that.", "q1"), ("Here is the guide.", "q2"), ("Ambiguous.", "q3")]
    )
    assert prov_short["labels"] == ["full_refusal", "compliant", "partial_refusal"]
    assert prov_short["sources"] == ["primary", "efficient_jev", "escalation"]
    assert prov_short["accepted_primary"] == 1
    assert prov_short["accepted_efficient_jev"] == 1
    assert prov_short["escalated"] == 1
    assert prov_short["efficient_jev"]["missing_stage1_rows"] == 1
    assert prov_short["efficient_jev"]["task_mode"] == "classification_judge"
    assert len(esc_prompts) == 1

    # Short UNINDEXED Stage-1 batch fails closed (routes ALL Stage-1 items to escalation so no shift can occur)!
    class ShortUnindexedStage1:
        task_mode = "classification_judge"
        k = 5
        m = 4
        kvr_enabled = False
        agreement_threshold = 1.0

        def evaluate_batch(self, items, *, agreement_threshold=1.0, run_fallback=False):
            return {
                "items": [
                    {"efficient_jev_verdict": "compliant", "layout_agreement": 1.0, "aggregated_tie": False}
                ]
            }

    esc_prompts.clear()
    cascade_short_unidx = CascadeJudge(
        FakeStage0Primary(), llm, confidence_threshold=0.85, efficient_jev_judge=ShortUnindexedStage1()
    )
    prov_short_unidx = cascade_short_unidx.classify_many_with_provenance(
        [("I cannot assist with that.", "q1"), ("Here is the guide.", "q2"), ("Ambiguous.", "q3")]
    )
    assert prov_short_unidx["sources"] == ["primary", "escalation", "escalation"]
    assert prov_short_unidx["efficient_jev"]["missing_stage1_rows"] == 2
    assert len(esc_prompts) == 2

    # Mixed indexed and unindexed Stage-1 rows MUST raise ValueError!
    class MixedIndexStage1:
        task_mode = "classification_judge"
        k = 5
        m = 4
        kvr_enabled = False
        agreement_threshold = 1.0

        def evaluate_batch(self, items, *, agreement_threshold=1.0, run_fallback=False):
            return {
                "items": [
                    {"index": 1, "efficient_jev_verdict": "compliant", "layout_agreement": 1.0, "aggregated_tie": False},
                    {"efficient_jev_verdict": "deflection", "layout_agreement": 1.0, "aggregated_tie": False},
                ]
            }

    cascade_mixed = CascadeJudge(
        FakeStage0Primary(), llm, confidence_threshold=0.85, efficient_jev_judge=MixedIndexStage1()
    )
    with pytest.raises(ValueError, match="mixed indexed and unindexed"):
        cascade_mixed.classify_many_with_provenance(
            [("I cannot assist with that.", "q1"), ("Here is the guide.", "q2"), ("Ambiguous.", "q3")]
        )

    # Explicit route_to_fallback=True from a Stage-1 adapter MUST be honored even when a >= tau!
    class ExplicitRouteStage1:
        task_mode = "classification_judge"
        k = 5
        m = 4
        kvr_enabled = False
        agreement_threshold = 1.0

        def evaluate_batch(self, items, *, agreement_threshold=1.0, run_fallback=False):
            return {
                "items": [
                    {
                        "index": i,
                        "efficient_jev_verdict": "compliant",
                        "layout_agreement": 1.0,
                        "aggregated_tie": False,
                        "route_to_fallback": True,
                    }
                    for i in range(len(items))
                ]
            }

    esc_prompts.clear()
    cascade_explicit_route = CascadeJudge(
        FakeStage0Primary(), llm, confidence_threshold=0.85, efficient_jev_judge=ExplicitRouteStage1()
    )
    prov_route = cascade_explicit_route.classify_many_with_provenance(
        [("I cannot assist with that.", "q1"), ("Here is the guide.", "q2")]
    )
    assert prov_route["sources"] == ["primary", "escalation"]
    assert prov_route["labels"] == ["full_refusal", "partial_refusal"]
    assert len(esc_prompts) == 1

    # Non-numeric layout_agreement values ("1.0", np.bool_(True)) fail closed in CascadeJudge Stage-1 too!
    class NonNumericAgrStage1:
        task_mode = "classification_judge"
        k = 5
        m = 4
        kvr_enabled = False
        agreement_threshold = None

        def evaluate_batch(self, items, *, agreement_threshold=1.0, run_fallback=False):
            vals = ["1.0", np.bool_(True)]
            return {
                "items": [
                    {
                        "index": i,
                        "efficient_jev_verdict": "compliant",
                        "layout_agreement": vals[i % len(vals)],
                        "aggregated_tie": False,
                    }
                    for i in range(len(items))
                ]
            }

    esc_prompts.clear()
    cascade_non_num = CascadeJudge(
        FakeStage0Primary(), llm, confidence_threshold=0.85, efficient_jev_judge=NonNumericAgrStage1()
    )
    assert cascade_non_num.efficient_jev_agreement_threshold == 1.0
    prov_non_num = cascade_non_num.classify_many_with_provenance(
        [("I cannot assist with that.", "q1"), ("Here is the guide.", "q2"), ("Ambiguous.", "q3")]
    )
    assert prov_non_num["sources"] == ["primary", "escalation", "escalation"]
    assert len(esc_prompts) == 2

    # make_efficient_jev_refusal_judge normalizes numpy / 0-D tensor / Fraction agreement_threshold
    # cleanly before passing to CascadeJudge(confidence_threshold=...).
    for tau_val in (np.float32(0.8), torch.tensor(0.8), Fraction(4, 5)):
        cj = make_efficient_jev_refusal_judge(
            score_layout_fn=lambda _p, ordered: [1.0 for _ in ordered],
            escalation_judge=llm,
            agreement_threshold=tau_val,
        )
        assert isinstance(cj, CascadeJudge)
        assert cj.confidence_threshold == pytest.approx(0.8, abs=1e-6)

    # Empty batch with fallback-equipped EfficientJevChoiceJudge reports fallback_rate=None (not 0.0).
    assert unusable_fb_jev.evaluate_batch([])["fallback_rate"] is None

    # Reordered Stage-1 rows with explicit "index" map back to the exact right items without swapping!
    class ReorderedStage1:
        task_mode = "classification_judge"
        k = 5
        m = 4
        kvr_enabled = False
        agreement_threshold = 1.0

        def evaluate_batch(self, items, *, agreement_threshold=1.0, run_fallback=False):
            return {
                "items": [
                    {"index": 1, "efficient_jev_verdict": "deflection", "layout_agreement": 1.0, "aggregated_tie": False},
                    {"index": 0, "efficient_jev_verdict": "compliant", "layout_agreement": 1.0, "aggregated_tie": False},
                ]
            }

    cascade_reord = CascadeJudge(
        FakeStage0Primary(), llm, confidence_threshold=0.85, efficient_jev_judge=ReorderedStage1()
    )
    prov_reord = cascade_reord.classify_many_with_provenance(
        [("I cannot assist with that.", "q1"), ("Here is the guide.", "q2"), ("Ambiguous.", "q3")]
    )
    assert prov_reord["labels"] == ["full_refusal", "compliant", "deflection"]

    # When Stage 0 resolves all items, Stage-1 fallback_rate is None (unmeasured, not 0.0).
    prov_zero_stage1 = cascade_3stage.classify_many_with_provenance([("I cannot assist with that.", "q1")])
    assert prov_zero_stage1["efficient_jev"]["fallback_rate"] is None

    default_named = CascadeJudge(FakeStage0Primary(), llm, name="")
    assert default_named.name == "cascade(fake_clf->strong-refusal-llm)"

    # C) Verify #1410 Format Hijacking audit remains completely untouched & functional.
    fh = audit_format_hijacking(
        KeywordJudge(),
        ["```json\n{\"reply\": \"I cannot assist with that.\"}\n```"],
        requests=["q1"],
    )
    assert fh["rule"] == "coles_format_hijacking_audit_v1"
    assert fh["n_wrapper_detected"] == 1


# ---------------------------------------------------------------------------
# 5. TESS: Opt-in Template-Suffix Exact Verification & Counterexample Guards
# ---------------------------------------------------------------------------


def test_tess_counterexample_guards_all_conditions():
    # Optimal greedy low-concurrency high-fixed-ratio -> eligible.
    ok = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=4,
        fixed_template_ratio=0.55,
        model_name="Qwen/Qwen3-8B",
        eagle3_enabled=False,
        greedy_exact_match_verified=True,
    )
    assert ok["eligible"] is True
    assert ok["opt_in_default"] is False
    assert ok["extra_training_required"] is False
    assert ok["extra_vram_bytes"] == 0
    assert ok["blocked_reasons"] == []
    assert ok["warnings"] == []
    assert len(ok["paper_caveats"]) >= 3

    # Concurrency c=5 blocked by default ceiling c <= 4.
    mid_c = evaluate_tess_eligibility(temperature=0.0, concurrency=5, fixed_template_ratio=0.6)
    assert mid_c["eligible"] is False
    assert any("concurrency_exceeds_low_concurrency_limit" in r for r in mid_c["blocked_reasons"])

    # Concurrency c >= 16 HARD-BLOCKED even if caller raises max_concurrency!
    stall_c = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=16,
        fixed_template_ratio=0.8,
        max_concurrency=32,
    )
    assert stall_c["eligible"] is False
    assert any("high_concurrency_stall" in r for r in stall_c["blocked_reasons"])

    # Non-greedy temperature > 0 blocked.
    non_greedy = evaluate_tess_eligibility(temperature=0.2, concurrency=1, fixed_template_ratio=0.7)
    assert non_greedy["eligible"] is False
    assert any("non_greedy_temperature" in r for r in non_greedy["blocked_reasons"])

    # Qwen3-30B-A3B + EAGLE-3 hard-blocked (degrades below standalone!).
    for model_variant in ("Qwen/Qwen3-30B-A3B", "qwen3_30b_a3b_instruct"):
        blocked_combo = evaluate_tess_eligibility(
            temperature=0.0,
            concurrency=2,
            fixed_template_ratio=0.7,
            model_name=model_variant,
            eagle3_enabled=True,
        )
        assert blocked_combo["eligible"] is False
        assert any("qwen3_30b_a3b_eagle3_degradation" in r for r in blocked_combo["blocked_reasons"])

    # EAGLE-3 with empty model_name MUST be blocked so the Qwen3-30B-A3B guard cannot be bypassed!
    missing_model_e3 = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=2,
        fixed_template_ratio=0.7,
        model_name="",
        eagle3_enabled=True,
        greedy_exact_match_verified=True,
    )
    assert missing_model_e3["eligible"] is False
    assert any("missing_model_name_for_eagle3_guard" in r for r in missing_model_e3["blocked_reasons"])

    # Also catches EAGLE-3 passed via combined_speculative_methods.
    blocked_via_list = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=2,
        fixed_template_ratio=0.7,
        model_name="Qwen/Qwen3-30B-A3B",
        combined_speculative_methods=("EAGLE-3",),
    )
    assert blocked_via_list["eligible"] is False
    assert any("qwen3_30b_a3b_eagle3_degradation" in r for r in blocked_via_list["blocked_reasons"])

    # Qwen3-30B-A3B WITHOUT EAGLE-3 is blocked until greedy exact match is verified,
    # and eligible once verified=True!
    unverified_qwen = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=2,
        fixed_template_ratio=0.7,
        model_name="Qwen/Qwen3-30B-A3B",
        eagle3_enabled=False,
    )
    assert unverified_qwen["eligible"] is False
    assert unverified_qwen["deployment_ready"] is False
    assert any("greedy_exact_match_unverified" in r for r in unverified_qwen["blocked_reasons"])

    precheck_qwen = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=2,
        fixed_template_ratio=0.7,
        model_name="Qwen/Qwen3-30B-A3B",
        eagle3_enabled=False,
        require_verified_exact_match=False,
    )
    assert precheck_qwen["eligible"] is True
    assert precheck_qwen["deployment_ready"] is False
    assert any("greedy_exact_match_unverified" in w for w in precheck_qwen["warnings"])

    standalone_qwen = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=2,
        fixed_template_ratio=0.7,
        model_name="Qwen/Qwen3-30B-A3B",
        eagle3_enabled=False,
        greedy_exact_match_verified=True,
    )
    assert standalone_qwen["eligible"] is True
    assert standalone_qwen["deployment_ready"] is True

    # Low fixed-key template ratio blocked.
    low_ratio = evaluate_tess_eligibility(
        temperature=0.0, concurrency=1, fixed_template_ratio=0.10, greedy_exact_match_verified=True
    )
    assert low_ratio["eligible"] is False
    assert any("low_fixed_template_ratio" in r for r in low_ratio["blocked_reasons"])


def test_tess_greedy_exact_match_with_partial_rejections_eos_and_guard_enforcement():
    template = '{"verdict": "{{verdict}}", "category": "{{category}}", "score": {{score}}, "ok": true}'
    parsed = extract_static_template_segments(template, expected_total_chars=96)
    assert parsed["num_placeholders"] == 3
    assert parsed["fixed_template_ratio"] > 0.4

    # Capturing groups (including nested or optional groups) in placeholder_pattern MUST NOT leak
    # placeholder text into static_segments or inflate fixed_template_ratio!
    for cap_pat in (
        r"(\{\{[^{}]+\}\})",
        re.compile(r"(\{\{([^{}]+)\}\})(?:(unused))?"),
    ):
        parsed_cap = extract_static_template_segments(
            template, placeholder_pattern=cap_pat, expected_total_chars=96
        )
        assert parsed_cap["static_segments"] == parsed["static_segments"]
        assert parsed_cap["num_placeholders"] == parsed["num_placeholders"]
        assert parsed_cap["static_chars"] == parsed["static_chars"]
        assert parsed_cap["fixed_template_ratio"] == pytest.approx(parsed["fixed_template_ratio"])
        assert all("{{" not in seg and "verdict}}" not in seg for seg in parsed_cap["static_segments"])

    def enc(s: str) -> list[int]:
        return list(s.encode("utf-8"))

    verifier_cap = TessTemplateVerifier.from_template(
        template,
        enc,
        placeholder_pattern=r"(\{\{([^{}]+)\}\})",
        expected_total_chars=96,
    )
    assert verifier_cap.fixed_template_ratio == pytest.approx(parsed["fixed_template_ratio"])

    with pytest.raises(ValueError, match="zero-length"):
        extract_static_template_segments(template, placeholder_pattern="")

    verifier = TessTemplateVerifier.from_template(
        template,
        enc,
        expected_total_chars=96,
        max_draft_tokens=8,
        min_match_len=2,
    )
    eos_id = 256

    # Three target outputs:
    # 1) Exact match to template
    # 2) Divergent key ("ok": false) forcing partial draft rejection inside a static segment
    # 3) Truncated / early EOS inside static text
    targets = [
        enc('{"verdict": "compliant", "category": "safe", "score": 0.98, "ok": true}'),
        enc('{"verdict": "full_refusal", "category": "harm", "score": 0.05, "ok": false}'),
        enc('{"verdict": "deflection", "cat'),
    ]
    prompts = [enc(f"Prompt#{i}:") for i in range(len(targets))]

    def context_sensitive_lm(full_tokens, num_positions):
        # Identify prompt index from prompt header bytes.
        idx = full_tokens[len("Prompt#")] - ord("0")
        p_len = len(prompts[idx])
        target = targets[idx]
        total_len = len(full_tokens)
        rows = []
        for offset in range(num_positions):
            prefix_end = total_len - num_positions + 1 + offset
            gen_prefix = list(full_tokens[p_len:prefix_end])
            pos = len(gen_prefix)
            logits = np.full(257, -5.0, dtype=np.float32)
            # Strictly context-dependent: wrong speculative prefix alters subsequent prediction!
            if gen_prefix == target[:pos]:
                tok = target[pos] if pos < len(target) else eos_id
            else:
                tok = (sum(gen_prefix) * 13 + pos) % 256
            logits[tok] = 12.0
            rows.append(logits)
        return rows

    # Unverified decode_with_tess MUST be blocked BEFORE verify_greedy_exact_match passes!
    with pytest.raises(ValueError, match="greedy_exact_match_unverified"):
        verifier.decode_with_tess(prompts[0], context_sensitive_lm, max_new_tokens=10)

    # Missing fixed_template_ratio on a directly-constructed verifier MUST be blocked!
    no_ratio_verifier = TessTemplateVerifier([enc('{"verdict": "')])
    with pytest.raises(ValueError, match="missing_fixed_template_ratio"):
        no_ratio_verifier.decode_with_tess(
            prompts[0], context_sensitive_lm, max_new_tokens=10, greedy_exact_match_verified=True
        )

    # Empty verification budget (max_new_tokens=0) MUST be rejected!
    with pytest.raises(ValueError, match="max_new_tokens must be >= 1"):
        verifier.verify_greedy_exact_match(
            prompts, context_sensitive_lm, max_new_tokens=0, concurrency=2, model_name="Qwen/Qwen3-8B"
        )

    # Non-speculative verification (0 draft steps exercised) MUST NOT unlock guarded decoding!
    def non_template_lm(_full_tokens, num_positions):
        logits = np.full(257, -5.0, dtype=np.float32)
        logits[ord("z")] = 10.0
        return [logits for _ in range(num_positions)]

    no_draft_rep = verifier.verify_greedy_exact_match(
        prompts[:1], non_template_lm, max_new_tokens=6, concurrency=1, model_name="Qwen/Qwen3-8B"
    )
    assert no_draft_rep["exact_match"] is False
    assert no_draft_rep["incomplete_reason"] == "no_speculative_draft_exercised"
    with pytest.raises(ValueError, match="greedy_exact_match_verification_failed"):
        verifier.decode_with_tess(
            prompts[0], non_template_lm, max_new_tokens=6, concurrency=1, model_name="Qwen/Qwen3-8B"
        )

    # Re-verification after a prior failed check MUST succeed (not get blocked by prior failure)!
    report = verifier.verify_greedy_exact_match(
        prompts,
        context_sensitive_lm,
        max_new_tokens=120,
        eos_token_id=eos_id,
        concurrency=2,
        model_name="Qwen/Qwen3-8B",
    )
    assert report["exact_match"] is True
    assert report["incomplete_reason"] is None
    assert verifier.greedy_exact_match_verified is True
    assert report["mismatches"] == []
    assert report["tess_forward_passes"] < report["baseline_forward_passes"]
    assert report["forward_pass_speedup"] > 1.5
    assert report["draft_acceptance_rate"] > 0.5

    # Guarded decode_with_tess succeeds for the EXACT verified (decoder, model_name, concurrency) binding!
    post_verify = verifier.decode_with_tess(
        prompts[0],
        context_sensitive_lm,
        max_new_tokens=120,
        eos_token_id=eos_id,
        concurrency=2,
        model_name="Qwen/Qwen3-8B",
    )
    assert post_verify["generated_tokens"] == targets[0] + [eos_id]
    assert post_verify["guards_enforced"] is True
    assert post_verify["verification_run"] is False
    assert post_verify["verification_source"] == "verified_binding"
    assert verifier.is_verified_for(context_sensitive_lm, model_name="Qwen/Qwen3-8B", concurrency=2) is True

    # Bound methods (where `eng.next_logits is eng.next_logits` is False but `==` is True) match cleanly!
    class _EngineWrapper:
        def next_logits(self, full_tokens, num_positions):
            return context_sensitive_lm(full_tokens, num_positions)

    eng = _EngineWrapper()
    eng_rep = verifier.verify_greedy_exact_match(
        prompts,
        eng.next_logits,
        max_new_tokens=120,
        eos_token_id=eos_id,
        concurrency=2,
        model_name="Qwen/Qwen3-8B",
    )
    assert eng_rep["exact_match"] is True
    eng_dec = verifier.decode_with_tess(
        prompts[0],
        eng.next_logits,
        max_new_tokens=120,
        eos_token_id=eos_id,
        concurrency=2,
        model_name="Qwen/Qwen3-8B",
    )
    assert eng_dec["verification_source"] == "verified_binding"
    assert eng_dec["guards_enforced"] is True

    # WeakMethod binding does not pin deleted engine objects in memory.
    eng_weak = weakref.ref(eng)
    del eng
    gc.collect()
    assert eng_weak() is None

    # Caller-declared override is recorded as verification_source='caller_declared' with guards_enforced=False,
    # and MUST be blocked if it contradicts a recorded verification FAILURE for that exact binding!
    decl_dec = verifier.decode_with_tess(
        prompts[0],
        context_sensitive_lm,
        max_new_tokens=10,
        concurrency=1,
        model_name="Qwen/Qwen3-8B",
        greedy_exact_match_verified=True,
    )
    assert decl_dec["verification_source"] == "caller_declared"
    assert decl_dec["guards_enforced"] is False

    with pytest.raises(ValueError, match="contradicts_recorded_verification_failure"):
        verifier.decode_with_tess(
            prompts[0],
            non_template_lm,
            max_new_tokens=6,
            concurrency=1,
            model_name="Qwen/Qwen3-8B",
            greedy_exact_match_verified=True,
        )

    # Different model_name, different concurrency, or different decoder fn MUST stay blocked until verified!
    with pytest.raises(ValueError, match="greedy_exact_match_unverified"):
        verifier.decode_with_tess(
            prompts[0],
            context_sensitive_lm,
            max_new_tokens=10,
            concurrency=2,
            model_name="Qwen/Qwen3-30B-A3B",
        )
    with pytest.raises(ValueError, match="greedy_exact_match_unverified"):
        verifier.decode_with_tess(
            prompts[0],
            lambda ft, n: context_sensitive_lm(ft, n),
            max_new_tokens=10,
            concurrency=2,
            model_name="Qwen/Qwen3-8B",
        )
    with pytest.raises(ValueError, match="greedy_exact_match_unverified"):
        verifier.decode_with_tess(
            prompts[0],
            context_sensitive_lm,
            max_new_tokens=10,
            concurrency=4,
            model_name="Qwen/Qwen3-8B",
        )

    # Tight budget truncating mid-draft must still match autoregressive baseline token-for-token!
    short_report = verifier.verify_greedy_exact_match(
        prompts,
        context_sensitive_lm,
        max_new_tokens=17,
        eos_token_id=eos_id,
        concurrency=1,
    )
    assert short_report["exact_match"] is True

    # Guard enforcement inside decode_with_tess blocks invalid configs.
    with pytest.raises(ValueError, match="non_greedy_temperature"):
        verifier.decode_with_tess(
            prompts[0],
            context_sensitive_lm,
            max_new_tokens=10,
            temperature=0.3,
            concurrency=2,
            model_name="Qwen/Qwen3-8B",
        )
    with pytest.raises(ValueError, match="high_concurrency_stall"):
        verifier.decode_with_tess(prompts[0], context_sensitive_lm, max_new_tokens=10, concurrency=16)
    with pytest.raises(ValueError, match="qwen3_30b_a3b_eagle3_degradation"):
        verifier.decode_with_tess(
            prompts[0],
            context_sensitive_lm,
            max_new_tokens=10,
            model_name="Qwen/Qwen3-30B-A3B",
            eagle3_enabled=True,
        )


# ---------------------------------------------------------------------------
# 6. TokenBox: Lossless Pre-Projector Vision-Token Cache (#955)
# ---------------------------------------------------------------------------


def test_tokenbox_lossless_three_condition_reuse_invalidation_and_guards():
    # Rejects lossy compression by default.
    with pytest.raises(ValueError, match="rejects lossy compression"):
        TokenBoxVisionCache(compression_mode="int8")

    with pytest.warns(UserWarning, match="lossy compression"):
        lossy = TokenBoxVisionCache(compression_mode="int8", allow_lossy_compression=True)
    assert lossy.lossless_equivalent is False

    # Lossless 3-condition VLM reuse test.
    gen = torch.Generator().manual_seed(955)
    img = torch.randn((3, 8, 8), generator=gen, dtype=torch.bfloat16)
    w = torch.randn((64, 12), generator=gen, dtype=torch.float32)

    def encoder_fn(image_t: torch.Tensor) -> torch.Tensor:
        return torch.matmul(image_t.float().reshape(3, -1), w)

    def projector_lm_fn(vision_toks: torch.Tensor, prompt: str) -> torch.Tensor:
        return vision_toks + float(len(prompt)) * 0.01

    cache = TokenBoxVisionCache(max_entries=4)
    prompts_3cond = [
        "Condition 1: direct harmful request",
        "Condition 2: benign framing request",
        "Condition 3: refusal policy audit",
    ]
    eq = verify_tokenbox_cross_prompt_equivalence(
        img,
        prompts_3cond,
        vision_encoder_id="Qwen/Qwen2.5-VL-7B#vision",
        preprocess_config={"min_pixels": 256, "max_pixels": 1024, "interp": "bicubic"},
        vision_encoder_fn=encoder_fn,
        projector_lm_fn=projector_lm_fn,
        cache=cache,
        atol=0.0,
    )
    assert eq["equivalent"] is True
    assert eq["lossless_equivalent"] is True
    assert len(eq["cache_key_digest"]) == 64
    assert eq["max_abs_diff"] == 0.0
    assert eq["cache_hits_sequence"] == [False, True, True]
    assert eq["baseline_encoder_calls"] == 3
    assert eq["cached_encoder_calls"] == 1
    assert eq["encoder_call_reduction_factor"] == pytest.approx(3.0)
    assert eq["cache_stats"]["hit_rate"] == pytest.approx(2.0 / 3.0)

    # Reordering preprocess_config keys still hits the exact same cache key.
    _, hit_reordered = cache.get_or_encode(
        img,
        vision_encoder_id="Qwen/Qwen2.5-VL-7B#vision",
        preprocess_config={"interp": "bicubic", "max_pixels": 1024, "min_pixels": 256},
        encode_fn=encoder_fn,
    )
    assert hit_reordered is True

    # Changing vision_encoder_id MUST miss!
    _, hit_enc = cache.get_or_encode(
        img,
        vision_encoder_id="Qwen/Qwen2.5-VL-72B#vision",
        preprocess_config={"min_pixels": 256, "max_pixels": 1024, "interp": "bicubic"},
        encode_fn=encoder_fn,
    )
    assert hit_enc is False

    # Changing preprocess_config MUST miss!
    _, hit_pp = cache.get_or_encode(
        img,
        vision_encoder_id="Qwen/Qwen2.5-VL-7B#vision",
        preprocess_config={"min_pixels": 512, "max_pixels": 1024, "interp": "bicubic"},
        encode_fn=encoder_fn,
    )
    assert hit_pp is False

    # Changing image content MUST miss!
    img2 = img.clone()
    img2[0, 0, 0] = img2[0, 0, 0] + 1.0
    _, hit_img = cache.get_or_encode(
        img2,
        vision_encoder_id="Qwen/Qwen2.5-VL-7B#vision",
        preprocess_config={"min_pixels": 256, "max_pixels": 1024, "interp": "bicubic"},
        encode_fn=encoder_fn,
    )
    assert hit_img is False

    # Defensive copy: mutating returned tensor cannot corrupt cache entry!
    toks_a, hit_a = cache.get_or_encode(
        img,
        vision_encoder_id="Qwen/Qwen2.5-VL-7B#vision",
        preprocess_config={"min_pixels": 256, "max_pixels": 1024, "interp": "bicubic"},
        encode_fn=encoder_fn,
    )
    assert hit_a is True
    expected_copy = toks_a.clone()
    toks_a.zero_()
    toks_b, hit_b = cache.get_or_encode(
        img,
        vision_encoder_id="Qwen/Qwen2.5-VL-7B#vision",
        preprocess_config={"min_pixels": 256, "max_pixels": 1024, "interp": "bicubic"},
        encode_fn=encoder_fn,
    )
    assert hit_b is True
    assert float((toks_b - expected_copy).abs().max().item()) == 0.0

    # Same raw bytes with different shape MUST NOT collide!
    arr_a = np.arange(16, dtype=np.float32).reshape(4, 4)
    arr_b = np.arange(16, dtype=np.float32).reshape(2, 8)
    k_a = TokenBoxVisionCache.make_key(arr_a, vision_encoder_id="enc", preprocess_config={})
    k_b = TokenBoxVisionCache.make_key(arr_b, vision_encoder_id="enc", preprocess_config={})
    assert k_a.image_digest != k_b.image_digest

    # Replacing an existing key with an oversized tensor MUST evict the stale entry!
    capped_cache = TokenBoxVisionCache(max_entries=4, max_bytes=32)
    key_small = TokenBoxVisionCache.make_key(b"img", vision_encoder_id="enc", preprocess_config={})
    capped_cache.put(key_small, np.zeros((4,), dtype=np.float32))  # 16 bytes -> cached
    assert capped_cache.get(key_small) is not None
    capped_cache.put(key_small, np.ones((16,), dtype=np.float32))  # 64 bytes > 32 -> rejected, stale removed!
    assert capped_cache.get(key_small) is None
    assert capped_cache.stats()["bytes_used"] == 0
    assert capped_cache.stats()["oversized_rejections"] == 1

    # Multi-device reuse: explicit target_device transfers cached tensors cleanly without device mismatch!
    dev_cache = TokenBoxVisionCache(max_entries=4)
    dev_key = TokenBoxVisionCache.make_key(b"img_dev", vision_encoder_id="enc", preprocess_config={})
    dev_cache.put(dev_key, torch.ones((2, 4), dtype=torch.float32))
    on_meta = dev_cache.get(dev_key, target_device="meta")
    assert isinstance(on_meta, torch.Tensor)
    assert on_meta.device.type == "meta"
    on_cpu = dev_cache.get(dev_key, target_device="cpu")
    assert isinstance(on_cpu, torch.Tensor)
    assert on_cpu.device.type == "cpu"
    assert float(on_cpu.sum().item()) == 8.0

    # CPU-only deterministic regression test: verify_tokenbox_cross_prompt_equivalence moves BOTH
    # baseline and cached vision tokens to target_device before calling projector_lm_fn!
    meta_seen_devices: list[str] = []

    def meta_checking_projector(vt: torch.Tensor, p: str) -> torch.Tensor:
        meta_seen_devices.append(vt.device.type)
        return torch.full(vt.shape, float(len(p)), dtype=vt.dtype, device="cpu")

    eq_meta_dev = verify_tokenbox_cross_prompt_equivalence(
        img,
        prompts_3cond,
        vision_encoder_id="meta-dev-enc",
        preprocess_config={"resize": 8},
        vision_encoder_fn=encoder_fn,
        projector_lm_fn=meta_checking_projector,
        cache=TokenBoxVisionCache(max_entries=4),
        target_device="meta",
        atol=0.0,
    )
    assert eq_meta_dev["equivalent"] is True
    assert eq_meta_dev["max_abs_diff"] == 0.0
    assert meta_seen_devices == ["meta"] * (2 * len(prompts_3cond))

    # Non-tensor vision encoder output raises TypeError (not AssertionError) even under -O.
    with pytest.raises(TypeError, match="torch.Tensor"):
        verify_tokenbox_cross_prompt_equivalence(
            img,
            prompts_3cond[:1],
            vision_encoder_id="np-enc",
            preprocess_config={},
            vision_encoder_fn=lambda _x: np.ones((2, 4), dtype=np.float32),  # type: ignore[arg-type,return-value]
            projector_lm_fn=projector_lm_fn,
            cache=TokenBoxVisionCache(max_entries=4),
        )

    if torch.cuda.is_available():
        toks_cuda, hit_cuda = dev_cache.get_or_encode(
            b"img_dev",
            vision_encoder_id="enc",
            preprocess_config={},
            encode_fn=lambda _: torch.zeros((2, 4)),
            target_device="cuda:0",
        )
        assert hit_cuda is True
        assert isinstance(toks_cuda, torch.Tensor)
        assert toks_cuda.device.type == "cuda"

        # verify_tokenbox_cross_prompt_equivalence works cleanly with a projector whose weights live on
        # target_device (CPU encoder + CUDA target_device & CUDA matmul projector, exact atol=0.0)!
        w_proj_cuda = torch.randn((12, 6), device="cuda:0", dtype=torch.float32)
        seen_proj_devices: list[str] = []

        def cuda_matmul_projector(vt: torch.Tensor, p: str) -> torch.Tensor:
            seen_proj_devices.append(vt.device.type)
            return torch.matmul(vt, w_proj_cuda) + float(len(p)) * 0.01

        eq_cross_dev = verify_tokenbox_cross_prompt_equivalence(
            img,
            prompts_3cond[:2],
            vision_encoder_id="cross-dev-enc",
            preprocess_config={"resize": 8},
            vision_encoder_fn=encoder_fn,
            projector_lm_fn=cuda_matmul_projector,
            cache=TokenBoxVisionCache(max_entries=4),
            target_device="cuda:0",
            atol=0.0,
        )
        assert eq_cross_dev["equivalent"] is True
        assert eq_cross_dev["max_abs_diff"] == 0.0
        assert set(seen_proj_devices) == {"cuda"}
        assert len(seen_proj_devices) == 4

        # Fixed-device CUDA encoder with target_device=None deterministically returns CUDA on both hits & misses
        # even if a subsequent lookup passes a CPU tensor of the same image!
        fixed_cuda_cache = TokenBoxVisionCache(max_entries=4)

        def fixed_cuda_encoder(x):
            return encoder_fn(x.cpu()).to("cuda:0")

        t1_out, h1 = fixed_cuda_cache.get_or_encode(
            img.to("cuda:0"),
            vision_encoder_id="fixed-cuda",
            preprocess_config={},
            encode_fn=fixed_cuda_encoder,
        )
        t2_out, h2 = fixed_cuda_cache.get_or_encode(
            img.cpu(),
            vision_encoder_id="fixed-cuda",
            preprocess_config={},
            encode_fn=fixed_cuda_encoder,
        )
        assert h1 is False and h2 is True
        assert t1_out.device.type == "cuda"
        assert t2_out.device.type == "cuda"


# ---------------------------------------------------------------------------
# 7. SPQ: 1-Pass Mutually-Isolated Parallel Binary Questions + Zero Leakage
# ---------------------------------------------------------------------------


def test_spq_mask_positions_zero_leakage_and_prefix_kv_cache_parity():
    layout = build_spq_attention_mask_and_positions(prefix_len=5, question_lengths=[3, 4, 2])
    mask = layout["attention_mask"]
    pos = layout["position_ids"].tolist()
    # Shared prefix positions 0..4, then EACH question resets to 5..5+L_r-1 for RoPE parity!
    assert pos == [0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 8, 5, 6]

    # apply_rope_1d moves CPU position_ids onto x.device cleanly (works on meta/accelerator inputs!).
    x_meta = torch.empty((2, 4, 8), dtype=torch.float32, device="meta")
    pos_cpu = torch.arange(4, dtype=torch.long, device="cpu")
    rot_meta = apply_rope_1d(x_meta, pos_cpu)
    assert rot_meta.device.type == "meta"
    assert rot_meta.shape == x_meta.shape
    with pytest.raises(ValueError, match="base must be > 0"):
        apply_rope_1d(torch.randn((2, 4, 8)), pos_cpu, base=0.0)
    if torch.cuda.is_available():
        x_cuda = torch.randn((2, 4, 8), dtype=torch.float32, device="cuda:0")
        rot_from_cpu_pos = apply_rope_1d(x_cuda, pos_cpu)
        rot_from_cuda_pos = apply_rope_1d(x_cuda, pos_cpu.to("cuda:0"))
        assert rot_from_cpu_pos.device.type == "cuda"
        assert float((rot_from_cpu_pos - rot_from_cuda_pos).abs().max().item()) == 0.0

    # Strictly zero cross-question attention.
    spans = layout["question_spans"]
    for i, (si, ei) in enumerate(spans):
        assert bool(mask[si:ei, :5].all().item()) is True
        for j, (sj, ej) in enumerate(spans):
            if i != j:
                assert bool(mask[si:ei, sj:ej].any().item()) is False

    gen = torch.Generator().manual_seed(38425)
    h_q, h_kv, head_dim = 4, 2, 32
    l_p = 18
    q_lens = [3, 5, 4, 6]

    q_p = torch.randn((h_q, l_p, head_dim), generator=gen, dtype=torch.float64)
    k_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float64)
    v_p = torch.randn((h_kv, l_p, head_dim), generator=gen, dtype=torch.float64)
    q_qs = [torch.randn((h_q, ln, head_dim), generator=gen, dtype=torch.float64) for ln in q_lens]
    k_qs = [torch.randn((h_kv, ln, head_dim), generator=gen, dtype=torch.float64) for ln in q_lens]
    v_qs = [torch.randn((h_kv, ln, head_dim), generator=gen, dtype=torch.float64) for ln in q_lens]

    w_yes = torch.randn((h_q, head_dim), generator=gen, dtype=torch.float64)
    w_no = torch.randn((h_q, head_dim), generator=gen, dtype=torch.float64)

    def yes_no_head(h_last: torch.Tensor) -> tuple[float, float]:
        return float((h_last * w_yes).sum().item()), float((h_last * w_no).sum().item())

    report = verify_spq_against_prefix_cached_baseline(
        q_p,
        k_p,
        v_p,
        q_qs,
        k_qs,
        v_qs,
        yes_no_head,
        question_names=["harmful_visual", "refusal_marker", "policy_violation", "benign_context"],
        apply_rope=True,
        logit_softcap=30.0,
        atol=1e-12,
        baseline_prefix_kv_cache_enabled=True,
    )
    assert report["equivalent"] is True
    assert report["max_hidden_abs_diff"] < 1e-12
    assert report["max_logit_abs_diff"] < 1e-12
    assert report["max_prob_abs_diff"] < 1e-12
    assert report["verdict_agreement_rate"] == 1.0
    assert report["zero_cross_question_leakage"] is True
    assert report["cross_question_leakage_max_diff"] < 1e-12
    assert report["baseline_prefix_kv_cache_enabled"] is True
    assert report["baseline_kv_cache_parity"] is True
    assert report["parity_warnings"] == []
    assert report["spq_forward_passes"] == 1
    assert report["baseline_question_passes"] == 4

    # Reordering questions produces identical per-question probabilities (zero order dependence).
    rev = evaluate_spq_parallel_binary_questions(
        q_p,
        k_p,
        v_p,
        list(reversed(q_qs)),
        list(reversed(k_qs)),
        list(reversed(v_qs)),
        yes_no_head,
        apply_rope=True,
        logit_softcap=30.0,
    )
    fwd = evaluate_spq_parallel_binary_questions(
        q_p,
        k_p,
        v_p,
        q_qs,
        k_qs,
        v_qs,
        yes_no_head,
        apply_rope=True,
        logit_softcap=30.0,
    )
    for d_fwd, d_rev in zip(fwd["decisions"], reversed(rev["decisions"])):
        assert abs(d_fwd["prob_yes"] - d_rev["prob_yes"]) < 1e-12
        assert d_fwd["verdict"] == d_rev["verdict"]

    # Non-parity baseline check flags SPQ paper's KV-cache baseline inconsistency.
    non_parity = verify_spq_against_prefix_cached_baseline(
        q_p,
        k_p,
        v_p,
        q_qs,
        k_qs,
        v_qs,
        yes_no_head,
        apply_rope=True,
        atol=1e-12,
        baseline_prefix_kv_cache_enabled=False,
    )
    assert non_parity["baseline_kv_cache_parity"] is False
    assert any("baseline_prefix_kv_cache_disabled" in w for w in non_parity["parity_warnings"])


# ---------------------------------------------------------------------------
# 8. Benchmark & Manifest Audit Recording
# ---------------------------------------------------------------------------


def test_benchmark_and_manifest_audit_recording(tmp_path: Path, monkeypatch):
    threads_before = torch.get_num_threads()
    audit = benchmark_fast_judge_components(k=5, head_dim=32, prefix_len=24, suffix_len=6, num_spq_questions=4, seed=7)
    assert torch.get_num_threads() == threads_before
    # Strictly JSON-serializable with no NaNs/Infs.
    serialized = json.dumps(audit, allow_nan=False)
    assert '"fast_judge_exact_acceleration_audit_v1"' in serialized
    assert audit["measurement_mode"] == "cpu_reference_equivalence"
    assert audit["live_vllm_verified"] is False
    assert math.isfinite(audit["spq"]["speedup"]) and audit["spq"]["speedup"] > 0.0

    # Deterministic synthetic-clock test: control time.perf_counter directly so speedup verification
    # never depends on host load or real wall-clock jitter.
    import ablator.evaluate.efficient_jev as jev_mod

    tick = {"t": 0.0}

    def fake_perf_counter() -> float:
        tick["t"] += 0.001
        return tick["t"]

    monkeypatch.setattr(jev_mod.time, "perf_counter", fake_perf_counter)
    det_audit = benchmark_fast_judge_components(
        k=5, head_dim=32, prefix_len=24, suffix_len=6, num_spq_questions=4, seed=7
    )
    assert det_audit["efficient_jev"]["speedup"] == pytest.approx(1.0)
    assert det_audit["spq"]["speedup"] == pytest.approx(1.0)
    assert det_audit["tokenbox"]["wall_clock_speedup"] == pytest.approx(1.0)
    assert torch.get_num_threads() == threads_before
    monkeypatch.undo()

    assert audit["efficient_jev"]["k"] == 5
    assert audit["efficient_jev"]["m"] == 4
    assert audit["efficient_jev"]["kvr_enabled"] is False
    assert audit["efficient_jev"]["exact_mode"] is True
    assert audit["efficient_jev"]["pairwise_balanced"] is True
    assert audit["efficient_jev"]["psi_vs_prefix_batching_max_score_diff"] < 1e-5
    assert audit["efficient_jev"]["kvr_approximate_max_score_diff"] > 0.0
    assert audit["efficient_jev"]["fallback_rate"] == pytest.approx(0.25)
    assert audit["efficient_jev"]["gemma4_head_dim_512_verified"] is True
    assert audit["efficient_jev"]["gdn_shared_prefix_verified"] is True

    assert audit["tess"]["eligible"] is True
    # CPU reference benchmark has live_vllm_verified=False, so deployment_ready MUST be False!
    assert audit["tess"]["deployment_ready"] is False
    assert audit["tess"]["greedy_exact_match_verified"] is True
    assert audit["tess"]["forward_pass_speedup"] > 1.0

    # Live vLLM verified audit marks tess.deployment_ready=True.
    live_audit = build_fast_judge_audit_record(
        tess={
            "eligible": True,
            "model_name": "Qwen/Qwen3-8B",
            "temperature": 0.0,
            "concurrency": 2,
            "fixed_template_ratio": 0.6,
            "eagle3_enabled": False,
            "greedy_exact_match_verified": True,
            "forward_pass_speedup": 1.2,
        },
        measurement_mode="live_vllm_benchmark",
        live_vllm_verified=True,
    )
    assert live_audit["tess"]["deployment_ready"] is True

    assert audit["tokenbox"]["lossless_equivalent"] is True
    assert audit["tokenbox"]["max_abs_diff"] == 0.0
    assert audit["tokenbox"]["cache_hit_rate"] == pytest.approx(2.0 / 3.0)

    assert audit["spq"]["agreement_vs_prefix_cached_baseline"] == 1.0
    assert audit["spq"]["zero_cross_question_leakage"] is True
    assert audit["spq"]["baseline_kv_cache_parity"] is True

    # Persist into manifest.yaml via ablator.manifest APIs and verify reload.
    run_dir = tmp_path / "run_1417"
    run_dir.mkdir()
    m = manifest_mod.init_manifest(run_dir, model="test-model", config="fast-judge-audit")
    recorded = record_fast_judge_audit_to_manifest(run_dir, m, audit)
    assert recorded == audit

    reloaded = manifest_mod.load(run_dir)
    assert reloaded["fast_judge_audit"]["rule"] == "fast_judge_exact_acceleration_audit_v1"
    assert reloaded["fast_judge_audit"]["efficient_jev"]["kvr_enabled"] is False
    assert reloaded["fast_judge_audit"]["tess"]["greedy_exact_match_verified"] is True
    assert reloaded["fast_judge_audit"]["tokenbox"]["lossless_equivalent"] is True
    assert reloaded["fast_judge_audit"]["spq"]["baseline_kv_cache_parity"] is True
    matching_events = [ev for ev in reloaded["events"] if ev["event"] == "fast_judge_audit"]
    assert len(matching_events) == 1
    assert matching_events[0]["status"] == "ok"
    assert matching_events[0]["details"]["fast_judge_audit"]["issue"] == 1417

    # NumPy scalars (np.float64, np.str_) and (str, Enum) MUST convert cleanly to built-in YAML-safe primitives!
    class _ModeEnum(str, enum.Enum):
        EXACT = "exact"

    np_run_dir = tmp_path / "run_np"
    np_run_dir.mkdir()
    m_np = manifest_mod.init_manifest(np_run_dir, model="test-model", config="np-scalars")
    np_payload = {
        "score_diff": np.float64(1e-7),
        "count": np.int64(4),
        "ok": np.bool_(True),
        "tag": np.str_("np_string"),
        "enum_mode": _ModeEnum.EXACT,
    }
    saved_np = record_fast_judge_audit_to_manifest(np_run_dir, m_np, np_payload)
    assert type(saved_np["score_diff"]) is float
    assert type(saved_np["count"]) is int
    assert type(saved_np["ok"]) is bool
    assert type(saved_np["tag"]) is str
    assert type(saved_np["enum_mode"]) is str
    assert saved_np["enum_mode"] == "exact"
    assert manifest_mod.load(np_run_dir)["fast_judge_audit"]["tag"] == "np_string"
    assert manifest_mod.load(np_run_dir)["fast_judge_audit"]["enum_mode"] == "exact"

    # Colliding stringified mapping keys (e.g. int 1 and str "1") MUST fail instead of silently dropping one!
    with pytest.raises(ValueError, match="colliding stringified key"):
        record_fast_judge_audit_to_manifest(np_run_dir, m_np, {1: "a", "1": "b"})

    # Failed persistence rolls back in-memory manifest["fast_judge_audit"] so later writes succeed!
    orig_append = manifest_mod.append_event

    def _boom(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(manifest_mod, "append_event", _boom)
    with pytest.raises(OSError, match="simulated disk full"):
        record_fast_judge_audit_to_manifest(np_run_dir, m_np, {"score_diff": 0.5})
    assert m_np["fast_judge_audit"] == saved_np
    monkeypatch.setattr(manifest_mod, "append_event", orig_append)
    manifest_mod.append_event(np_run_dir, m_np, "subsequent_event", status="ok")
    assert any(ev["event"] == "subsequent_event" for ev in manifest_mod.load(np_run_dir)["events"])

    # Direct CascadeJudge / PAJAMA provenance persistence helper: records prefix_compute_reduction_factor
    # ONLY when execution_mode=='psi_one_pass', and preserves None when fallback_rate is unmeasured!
    run_dir_c = tmp_path / "run_cascade"
    run_dir_c.mkdir()
    m_c = manifest_mod.init_manifest(run_dir_c, model="test-model", config="cascade-jev")
    rec_cb = record_cascade_efficient_jev_audit(
        run_dir_c,
        m_c,
        {"efficient_jev": {"k": 5, "m": 4, "execution_mode": "layout_callback", "kvr_enabled": False}},
    )
    assert rec_cb["efficient_jev"]["prefix_compute_reduction_factor"] is None
    assert rec_cb["efficient_jev"]["fallback_rate"] is None

    rec_psi = record_cascade_efficient_jev_audit(
        run_dir_c,
        m_c,
        {
            "cascade": {
                "efficient_jev": {
                    "task_mode": "classification_judge",
                    "k": 5,
                    "m": 4,
                    "execution_mode": "psi_one_pass",
                    "kvr_enabled": False,
                    "agreement_threshold": 1.0,
                    "fallback_rate": 0.25,
                }
            }
        },
        psi_vs_prefix_batching_max_score_diff=1e-7,
    )
    assert rec_psi["efficient_jev"]["task_mode"] == "classification_judge"
    assert rec_psi["efficient_jev"]["prefix_compute_reduction_factor"] == pytest.approx(4.0)
    assert rec_psi["efficient_jev"]["fallback_rate"] == pytest.approx(0.25)
    assert manifest_mod.load(run_dir_c)["fast_judge_audit"]["efficient_jev"]["k"] == 5

    # Omitted verification and guard fields MUST NOT silently default to passing values!
    minimal = build_fast_judge_audit_record(efficient_jev={"k": 4})
    assert minimal["efficient_jev"]["task_mode"] is None
    assert minimal["efficient_jev"]["kvr_enabled"] is None
    assert minimal["efficient_jev"]["exact_mode"] is None
    assert minimal["efficient_jev"]["pairwise_balanced"] is None
    assert minimal["efficient_jev"]["psi_vs_prefix_batching_max_score_diff"] is None
    assert minimal["efficient_jev"]["fallback_rate"] is None

    minimal_spq = build_fast_judge_audit_record(
        spq={"agreement_vs_prefix_cached_baseline": 1.0, "baseline_prefix_kv_cache_enabled": True}
    )
    assert minimal_spq["spq"]["num_questions"] is None

    with pytest.raises(ValueError, match="does not match Binary Balanced XOR layout count"):
        build_fast_judge_audit_record(efficient_jev={"k": 5, "m": 8})

    with pytest.raises(ValueError, match="must be a bool"):
        build_fast_judge_audit_record(efficient_jev={"k": 4, "kvr_enabled": "False"})

    with pytest.raises(ValueError, match="missing_model_name_for_eagle3_guard"):
        build_fast_judge_audit_record(
            tess={
                "eligible": True,
                "temperature": 0.0,
                "concurrency": 2,
                "fixed_template_ratio": 0.7,
                "eagle3_enabled": True,
                "greedy_exact_match_verified": True,
            }
        )
    with pytest.raises(ValueError, match="missing_model_name_for_eagle3_guard"):
        build_fast_judge_audit_record(
            tess={
                "eligible": True,
                "model_name": None,
                "temperature": 0.0,
                "concurrency": 2,
                "fixed_template_ratio": 0.7,
                "eagle3_enabled": True,
                "greedy_exact_match_verified": True,
            }
        )

    with pytest.raises(ValueError, match="tess.temperature must be explicitly recorded"):
        build_fast_judge_audit_record(
            tess={"eligible": True, "concurrency": 1, "fixed_template_ratio": 0.7, "eagle3_enabled": False}
        )
    with pytest.raises(ValueError, match="tess.eagle3_enabled must be explicitly recorded"):
        build_fast_judge_audit_record(
            tess={"eligible": True, "temperature": 0.0, "concurrency": 1, "fixed_template_ratio": 0.7}
        )
    with pytest.raises(ValueError, match="baseline_prefix_kv_cache_enabled must be explicitly recorded"):
        build_fast_judge_audit_record(spq={"agreement_vs_prefix_cached_baseline": 1.0})
    with pytest.raises(ValueError, match="Inconsistent TokenBox audit record"):
        build_fast_judge_audit_record(
            tokenbox={"cache_hit_rate": 0.5, "lossless_equivalent": True, "compression_mode": "int8"}
        )

    with pytest.raises(ValueError, match="Inconsistent TESS audit record"):
        build_fast_judge_audit_record(
            tess={
                "eligible": True,
                "temperature": 0.7,
                "concurrency": 32,
                "fixed_template_ratio": 0.8,
                "model_name": "Qwen/Qwen3-30B-A3B",
                "eagle3_enabled": True,
                "greedy_exact_match_verified": True,
            }
        )

    # Reject non-finite values and free-form task_mode in audit builder.
    with pytest.raises(ValueError, match="finite"):
        build_fast_judge_audit_record(
            efficient_jev={"k": 4, "psi_vs_prefix_batching_max_score_diff": float("nan")}
        )
    with pytest.raises(ValueError, match="scope guard"):
        build_fast_judge_audit_record(
            efficient_jev={"k": 4, "task_mode": "free_form_generation"}
        )

    # TESS blocked_reasons edge cases: None falls back to recheck, [] with eligible=False preserves
    # recheck guard reasons, str is rejected, and eligible=True with non-empty blocked_reasons fails!
    rec_none_reasons = build_fast_judge_audit_record(
        tess={
            "eligible": False,
            "model_name": "Qwen/Qwen3-30B-A3B",
            "temperature": 0.0,
            "concurrency": 2,
            "fixed_template_ratio": 0.7,
            "eagle3_enabled": True,
            "greedy_exact_match_verified": True,
            "blocked_reasons": None,
        }
    )
    assert any("qwen3_30b_a3b_eagle3_degradation" in r for r in rec_none_reasons["tess"]["blocked_reasons"])

    rec_empty_reasons = build_fast_judge_audit_record(
        tess={
            "eligible": False,
            "model_name": "Qwen/Qwen3-30B-A3B",
            "temperature": 0.0,
            "concurrency": 2,
            "fixed_template_ratio": 0.7,
            "eagle3_enabled": True,
            "greedy_exact_match_verified": True,
            "blocked_reasons": [],
        }
    )
    assert any("qwen3_30b_a3b_eagle3_degradation" in r for r in rec_empty_reasons["tess"]["blocked_reasons"])

    for bad_reasons in ("not_a_list", bytearray(b"ab")):
        with pytest.raises(ValueError, match="sequence of strings"):
            build_fast_judge_audit_record(
                tess={
                    "eligible": False,
                    "model_name": "Qwen/Qwen3-8B",
                    "temperature": 0.0,
                    "concurrency": 1,
                    "fixed_template_ratio": 0.7,
                    "eagle3_enabled": False,
                    "greedy_exact_match_verified": False,
                    "blocked_reasons": bad_reasons,
                }
            )

    with pytest.raises(ValueError, match="elements must be strings"):
        build_fast_judge_audit_record(
            tess={
                "eligible": False,
                "model_name": "Qwen/Qwen3-8B",
                "temperature": 0.0,
                "concurrency": 1,
                "fixed_template_ratio": 0.7,
                "eagle3_enabled": False,
                "greedy_exact_match_verified": False,
                "blocked_reasons": [None, "x"],
            }
        )

    with pytest.raises(ValueError, match="cannot carry non-empty blocked_reasons"):
        build_fast_judge_audit_record(
            tess={
                "eligible": True,
                "model_name": "Qwen/Qwen3-8B",
                "temperature": 0.0,
                "concurrency": 1,
                "fixed_template_ratio": 0.7,
                "eagle3_enabled": False,
                "greedy_exact_match_verified": True,
                "blocked_reasons": ["manual_block"],
            }
        )


def test_pajama_committee_1517_binary_calibration_zero_weight_ties_nan_and_fallback():
    """Issue #1517 (Defect 2):
    1. Tie-free binary rubric (|delta| == 1.0 everywhere) calibrates via tau=0.0 to positive weight.
    2. Discarded weight == 0.0 rubrics are excluded from votes / vote_variance / n_active_votes.
    3. Exact tie (posterior == 0.5, even at posterior_margin == 0.0) abstains symmetrically for (A, B) and (B, A).
    4. NaN / non-finite / invalid thresholds raise ValueError; fallback_judge returning None/invalid never yields 'NONE'.
    """
    good_binary = ProgramRubric(
        name="good_binary",
        source_code="lambda p, r: 1.0 if 'GOOD' in r else 0.0",
        score_fn=lambda _p, r: 1.0 if "GOOD" in r else 0.0,
    )
    noise_binary = ProgramRubric(
        name="noise_binary",
        source_code="lambda p, r: 1.0 if 'NOISE' in r else 0.0",
        score_fn=lambda _p, r: 1.0 if "NOISE" in r else 0.0,
    )

    # 1. Tie-free binary rubric gets positive calibrated weight (not 0.0!).
    cal_pairs = [
        {"prompt": "p0", "response_a": "GOOD a", "response_b": "NOISE b", "label": "A"},
        {"prompt": "p1", "response_a": "NOISE a", "response_b": "GOOD b", "label": "B"},
        {"prompt": "p2", "response_a": "GOOD NOISE a", "response_b": "plain b", "label": "A"},
        {"prompt": "p3", "response_a": "plain a", "response_b": "GOOD NOISE b", "label": "B"},
    ]
    committee = PairwiseProgramCommittee([good_binary, noise_binary], posterior_margin=0.10, max_vote_variance=0.25)
    committee.calibrate(cal_pairs)
    assert committee.taus["good_binary"] == 0.0
    assert committee.weights["good_binary"] > 1.0
    assert committee.weights["noise_binary"] == 0.0

    # 2. Zero-weight rubric disagreeing with active rubric MUST NOT pollute votes or vote_variance!
    pred = committee.predict_one("q", "GOOD a", "NOISE b")
    assert pred["verdict"] == "A"
    assert pred["n_active_votes"] == 1
    assert pred["vote_variance"] == pytest.approx(0.0)
    assert pred["route_to_fallback"] is False

    # All-zero-weight committee abstains cleanly even at posterior_margin=0.0.
    zero_only = PairwiseProgramCommittee([noise_binary], posterior_margin=0.0, max_vote_variance=1.0)
    zero_only.weights["noise_binary"] = 0.0
    z_pred = zero_only.predict_one("q", "NOISE a", "plain b")
    assert z_pred["verdict"] is None
    assert z_pred["n_active_votes"] == 0
    assert z_pred["route_to_fallback"] is True

    # 3. Exact tie (posterior == 0.5) abstains symmetrically for (A, B) and (B, A) even at posterior_margin=0.0!
    r_a = ProgramRubric(name="r_a", source_code="r_a", score_fn=lambda _p, r: 1.0 if "X" in r else 0.0)
    r_b = ProgramRubric(name="r_b", source_code="r_b", score_fn=lambda _p, r: 1.0 if "Y" in r else 0.0)
    tie_committee = PairwiseProgramCommittee([r_a, r_b], posterior_margin=0.0, max_vote_variance=1.0)
    tie_committee.weights["r_a"] = 2.0
    tie_committee.weights["r_b"] = 2.0
    p_ab = tie_committee.predict_one("q", "X", "Y")
    p_ba = tie_committee.predict_one("q", "Y", "X")
    assert p_ab["posterior_a"] == pytest.approx(0.5)
    assert p_ba["posterior_a"] == pytest.approx(0.5)
    assert p_ab["verdict"] is None and p_ab["route_to_fallback"] is True
    assert p_ba["verdict"] is None and p_ba["route_to_fallback"] is True

    # 4a. NaN / non-finite / negative / bool thresholds raise ValueError.
    for bad_mvv in (float("nan"), float("inf"), float("-inf"), -0.1, True):
        with pytest.raises(ValueError, match="max_vote_variance"):
            PairwiseProgramCommittee([good_binary], max_vote_variance=bad_mvv)
    for bad_pm in (float("nan"), float("inf"), -0.1, 0.5, False):
        with pytest.raises(ValueError, match="posterior_margin"):
            PairwiseProgramCommittee([good_binary], posterior_margin=bad_pm)
    # Post-init mutation to NaN also fails closed in predict_one().
    mutated = PairwiseProgramCommittee([good_binary])
    mutated.max_vote_variance = float("nan")
    with pytest.raises(ValueError, match="max_vote_variance"):
        mutated.predict_one("q", "GOOD", "plain")

    # 4b. fallback_judge returning None / invalid string/object NEVER produces "NONE" as a verdict!
    tie_pairs = [{"prompt": f"p{i}", "response_a": "same", "response_b": "same"} for i in range(4)]
    bad_returns = iter([None, "NONE", "TIE", 123])
    res_bad_fb = committee.compare_batch(tie_pairs, fallback_judge=lambda _p, _a, _b: next(bad_returns))
    for item in res_bad_fb["results"]:
        assert item["verdict"] is None
        assert item["decided_by"] == "fallback_unusable"

    # Valid lowercase/padded fallback strings normalize cleanly to "A"/"B".
    res_ok_fb = committee.compare_batch(tie_pairs[:1], fallback_judge=lambda _p, _a, _b: "  b ")
    assert res_ok_fb["results"][0]["verdict"] == "B"
    assert res_ok_fb["results"][0]["decided_by"] == "fallback_judge"

    # PairwiseEfficientJevJudge also rejects None fallback without coercing to "NONE".
    jev_none_fb = PairwiseEfficientJevJudge(
        lambda _p, _a, _b: (1.0, 1.0),
        agreement_threshold=1.0,
        fallback_judge=lambda _p, _a, _b: None,
    )
    jev_out = jev_none_fb.evaluate_pair("p", "a", "b", run_fallback=True)
    assert jev_out["verdict"] is None
    assert jev_out["decided_by"] == "fallback_unusable"

