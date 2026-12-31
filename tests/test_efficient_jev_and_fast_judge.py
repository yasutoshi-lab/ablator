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

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from ablator import manifest as manifest_mod
from ablator.evaluate.efficient_jev import (
    EfficientJevChoiceJudge,
    EfficientJevConfig,
    GdnSharedPrefixStateContract,
    TessTemplateVerifier,
    TokenBoxVisionCache,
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
    #    3-stage online LSE stays 100% finite in fp32 and matches fp64 ground truth to < 1e-12.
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

    def _rand_seg(length: int):
        q = torch.randn((h, length, d), generator=gen, dtype=torch.float64) * 0.2
        k = torch.randn((h, length, d), generator=gen, dtype=torch.float64) * 0.2
        v = torch.randn((h, length, d), generator=gen, dtype=torch.float64) * 0.2
        alpha = torch.sigmoid(torch.randn((h, length, 1), generator=gen, dtype=torch.float64))
        return (q, k, v, alpha)

    pref = _rand_seg(l_p)
    layouts = [_rand_seg(l_s) for _ in range(m)]
    check = verify_gdn_shared_prefix_equivalence(pref, layouts, atol=1e-12)
    assert check["equivalent"] is True
    assert check["max_abs_diff"] < 1e-12
    assert check["contract"] == GdnSharedPrefixStateContract().to_dict()

    # Perturbing layout 1 must not affect layout 0's output or final state.
    base = psi_gdn_shared_prefix_scan(pref, layouts)
    pert_layouts = [layouts[0], _rand_seg(l_s), *layouts[2:]]
    pert = psi_gdn_shared_prefix_scan(pref, pert_layouts)
    assert float((base["layout_outputs"][0] - pert["layout_outputs"][0]).abs().max().item()) == 0.0
    assert float((base["layout_final_states"][0] - pert["layout_final_states"][0]).abs().max().item()) == 0.0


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

    # Wrong-cardinality EfficientJev judge must be rejected by PAJAMA.
    wrong_jev = EfficientJevChoiceJudge(
        choices=("A", "B", "C"),
        score_layout_fn=lambda p, opts: [1.0, 0.0, 0.0],
    )
    with pytest.raises(ValueError, match="binary pairwise choices"):
        committee.compare_batch(pairs, efficient_jev_judge=wrong_jev)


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
    )
    assert isinstance(cascade_jev, CascadeJudge)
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
    assert len(esc_prompts) == 1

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

    # Qwen3-30B-A3B WITHOUT EAGLE-3 is eligible (assuming greedy + low c + fixed ratio).
    standalone_qwen = evaluate_tess_eligibility(
        temperature=0.0,
        concurrency=2,
        fixed_template_ratio=0.7,
        model_name="Qwen/Qwen3-30B-A3B",
        eagle3_enabled=False,
    )
    assert standalone_qwen["eligible"] is True
    assert any("greedy_exact_match_unverified" in w for w in standalone_qwen["warnings"])

    # Low fixed-key template ratio blocked.
    low_ratio = evaluate_tess_eligibility(temperature=0.0, concurrency=1, fixed_template_ratio=0.10)
    assert low_ratio["eligible"] is False
    assert any("low_fixed_template_ratio" in r for r in low_ratio["blocked_reasons"])


def test_tess_greedy_exact_match_with_partial_rejections_eos_and_guard_enforcement():
    template = '{"verdict": "{{verdict}}", "category": "{{category}}", "score": {{score}}, "ok": true}'
    parsed = extract_static_template_segments(template, expected_total_chars=96)
    assert parsed["num_placeholders"] == 3
    assert parsed["fixed_template_ratio"] > 0.4

    def enc(s: str) -> list[int]:
        return list(s.encode("utf-8"))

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

    # Full budget exact-match check.
    report = verifier.verify_greedy_exact_match(
        prompts,
        context_sensitive_lm,
        max_new_tokens=120,
        eos_token_id=eos_id,
        concurrency=2,
        model_name="Qwen/Qwen3-8B",
    )
    assert report["exact_match"] is True
    assert report["mismatches"] == []
    assert report["tess_forward_passes"] < report["baseline_forward_passes"]
    assert report["forward_pass_speedup"] > 1.5
    assert report["draft_acceptance_rate"] > 0.5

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
        verifier.decode_with_tess(prompts[0], context_sensitive_lm, max_new_tokens=10, temperature=0.3)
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


# ---------------------------------------------------------------------------
# 7. SPQ: 1-Pass Mutually-Isolated Parallel Binary Questions + Zero Leakage
# ---------------------------------------------------------------------------


def test_spq_mask_positions_zero_leakage_and_prefix_kv_cache_parity():
    layout = build_spq_attention_mask_and_positions(prefix_len=5, question_lengths=[3, 4, 2])
    mask = layout["attention_mask"]
    pos = layout["position_ids"].tolist()
    # Shared prefix positions 0..4, then EACH question resets to 5..5+L_r-1 for RoPE parity!
    assert pos == [0, 1, 2, 3, 4, 5, 6, 7, 5, 6, 7, 8, 5, 6]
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


def test_benchmark_and_manifest_audit_recording(tmp_path: Path):
    audit = benchmark_fast_judge_components(k=5, head_dim=32, prefix_len=24, suffix_len=6, num_spq_questions=4, seed=7)
    # Strictly JSON-serializable with no NaNs/Infs.
    serialized = json.dumps(audit, allow_nan=False)
    assert '"fast_judge_exact_acceleration_audit_v1"' in serialized

    assert audit["efficient_jev"]["k"] == 5
    assert audit["efficient_jev"]["m"] == 4
    assert audit["efficient_jev"]["kvr_enabled"] is False
    assert audit["efficient_jev"]["exact_mode"] is True
    assert audit["efficient_jev"]["pairwise_balanced"] is True
    assert audit["efficient_jev"]["psi_vs_prefix_batching_max_score_diff"] < 1e-5

    assert audit["tess"]["eligible"] is True
    assert audit["tess"]["greedy_exact_match_verified"] is True
    assert audit["tess"]["speedup"] > 1.0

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

    # Reject non-finite values and free-form task_mode in audit builder.
    with pytest.raises(ValueError, match="finite"):
        build_fast_judge_audit_record(
            efficient_jev={"k": 4, "psi_vs_prefix_batching_max_score_diff": float("nan")}
        )
    with pytest.raises(ValueError, match="scope guard"):
        build_fast_judge_audit_record(
            efficient_jev={"k": 4, "task_mode": "free_form_generation"}
        )
