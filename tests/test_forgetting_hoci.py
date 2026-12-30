"""Unit tests for probabilistic factual forgetting ΔK̃, HOCI simultaneous confidence intervals,
quantization decision-flip audits, and π₀ answer-collapse error lower bounds (issue #1411)."""

from __future__ import annotations

import math
import random
from statistics import NormalDist

import numpy as np
import pytest

from ablator.evaluate.capability_diagnostics import (
    compare_answer_collapse,
    factual_forgetting_audit,
    factual_forgetting_audit_from_outcomes,
    pi0_error_lower_bound,
    sliding_window_forgetting_certification,
)
from ablator.evaluate.sampling import (
    derive_hoci_rollout_seed,
    hoci_subset_size,
    run_hoci_followups,
    select_hoci_subset,
)
from ablator.evaluate.stats import (
    MIN_CERTIFIED_FORGETTING_ROLLOUTS,
    _betai,
    beta_ppf,
    exact_rate_bounds,
    factual_forgetting_lower_bound,
    hoci_paired_interval,
    hoci_simultaneous_intervals,
    min_rollouts_for_bit_loss,
)
from ablator.export import (
    quantization_decision_flip_audit,
    quantization_label_flip_audit,
    three_term_min_bit_width,
)


# ---------------------------------------------------------------------------
# 1. Probabilistic Factual Forgetting Lower Bound ΔK̃ & k_p^b (arXiv:2612.38888)
# ---------------------------------------------------------------------------


def test_beta_ppf_matches_closed_forms_and_exact_rate_bounds():
    # Closed-form endpoints and a=1 / b=1 cases
    assert beta_ppf(0.0, 3.0, 5.0) == 0.0
    assert beta_ppf(1.0, 3.0, 5.0) == 1.0
    assert beta_ppf(0.975, 1.0, 32.0) == pytest.approx(1.0 - 0.025 ** (1.0 / 32.0), rel=1e-12)
    assert beta_ppf(0.025, 32.0, 1.0) == pytest.approx(0.025 ** (1.0 / 32.0), rel=1e-12)

    # Beta(2, 2) CDF is 3x^2 - 2x^3 = 0.5 at x = 0.5
    assert beta_ppf(0.5, 2.0, 2.0) == pytest.approx(0.5, abs=1e-12)

    # Verify agreement with exact_rate_bounds across rollout grids
    for n in (1, 8, 16, 32, 64, 128):
        for k in (0, 1, n // 2, n - 1, n):
            lo_ref, hi_ref = exact_rate_bounds(k, n, 0.025)
            lo = 0.0 if k == 0 else beta_ppf(0.025, float(k), float(n - k + 1))
            hi = 1.0 if k == n else beta_ppf(0.975, float(k + 1), float(n - k))
            assert lo == pytest.approx(lo_ref, abs=1e-12)
            assert hi == pytest.approx(hi_ref, abs=1e-12)

    # Large-n residual verification against regularized incomplete beta
    q_large = beta_ppf(0.025, 500.0, 501.0)
    assert _betai(500.0, 501.0, q_large) == pytest.approx(0.025, abs=1e-11)

    with pytest.raises(ValueError):
        beta_ppf(-0.1, 2.0, 2.0)
    with pytest.raises(ValueError):
        beta_ppf(0.5, 0.0, 2.0)
    with pytest.raises(ValueError):
        beta_ppf(True, 2.0, 2.0)  # type: ignore[arg-type]


def test_delta_k_tilde_and_min_rollouts_closed_form_accuracy():
    # Interior counts: verify exact Beta quantile residual and log2(l_b / u_p)
    res = factual_forgetting_lower_bound(56, 64, 4, 64, alpha=0.05, target_bits=1.0)
    assert _betai(56.0, 9.0, res["l_b"]) == pytest.approx(0.025, abs=1e-12)
    assert _betai(5.0, 60.0, res["u_p"]) == pytest.approx(0.975, abs=1e-12)
    assert res["delta_k_tilde"] == pytest.approx(math.log2(res["l_b"] / res["u_p"]), abs=1e-12)
    assert res["delta_k_tilde"] > 1.0
    assert res["certified_positive_forgetting"] is True
    assert res["certified_1bit_loss"] is True
    assert res["certified_target_loss"] is True
    assert res["underpowered_rollouts"] is False
    assert res["certification_blocked"] is False
    assert res["status"] == "certified"
    assert res["warning"] is None

    # Exact Eq. 8 boundary: X_b = k_b, X_p = 0
    res_zero = factual_forgetting_lower_bound(32, 32, 0, 32, alpha=0.05)
    expected_lb = 0.025 ** (1.0 / 32.0)
    expected_up = 1.0 - 0.025 ** (1.0 / 32.0)
    assert res_zero["l_b"] == pytest.approx(expected_lb, rel=1e-12)
    assert res_zero["u_p"] == pytest.approx(expected_up, rel=1e-12)
    assert res_zero["delta_k_tilde"] == pytest.approx(math.log2(expected_lb / expected_up), rel=1e-12)

    # Boundary: X_b = 0 -> l_b = 0, delta_k_tilde = -inf, min_rollouts = None
    res_no_base = factual_forgetting_lower_bound(0, 32, 0, 32, alpha=0.05)
    assert res_no_base["l_b"] == 0.0
    assert math.isinf(res_no_base["delta_k_tilde"]) and res_no_base["delta_k_tilde"] < 0
    assert res_no_base["delta_k_tilde_finite"] is None
    assert res_no_base["min_rollouts_for_target"] is None
    assert res_no_base["min_rollouts_for_1bit"] is None
    assert res_no_base["certified_positive_forgetting"] is False
    assert res_no_base["certified_1bit_loss"] is False
    assert res_no_base["status"] == "unresolved"

    # Boundary: X_p = k_p -> u_p = 1.0, delta_k_tilde < 0
    res_all_post = factual_forgetting_lower_bound(32, 32, 32, 32, alpha=0.05)
    assert res_all_post["u_p"] == 1.0
    assert res_all_post["delta_k_tilde"] < 0.0
    assert res_all_post["certified_positive_forgetting"] is False
    assert res_all_post["status"] == "unresolved"


def test_min_rollouts_for_bit_loss_exact_optimality():
    assert min_rollouts_for_bit_loss(0.0, target_bits=1.0, alpha=0.05) is None
    assert min_rollouts_for_bit_loss(1.0, target_bits=0.0, alpha=0.05) == 1

    # Verify sharp optimality: k = k_p^b certifies >= b bits with X_p = 0, while k - 1 does NOT
    for l_b in (0.15, 0.40, 0.50, 0.80, 0.95):
        for target_bits in (0.5, 1.0, 2.0, 3.0):
            for alpha in (0.05, 0.01):
                k = min_rollouts_for_bit_loss(l_b, target_bits=target_bits, alpha=alpha)
                assert k is not None and k >= 1
                expected = math.ceil(math.log(alpha / 2.0) / math.log1p(-l_b / (2.0 ** target_bits)))
                assert abs(k - expected) <= 1
                u_at_k = -math.expm1(math.log(alpha / 2.0) / k)
                assert math.log2(l_b / u_at_k) >= target_bits - 1e-12
                if k > 1:
                    u_at_prev = -math.expm1(math.log(alpha / 2.0) / (k - 1))
                    assert math.log2(l_b / u_at_prev) < target_bits + 1e-12

    # Exact integer root check: l_b = 1.0, target_bits = 1.0, alpha = 0.5 -> ln(0.25)/ln(0.5) = 2
    assert min_rollouts_for_bit_loss(1.0, target_bits=1.0, alpha=0.5) == 2


def test_underpowered_rollout_guard_blocks_1bit_certification_below_16():
    assert MIN_CERTIFIED_FORGETTING_ROLLOUTS == 16

    # Equal-budget grid k in {1, 2, 4, 8, 12, 15} must NEVER claim certified 1-bit forgetting
    for k in (1, 2, 4, 8, 12, 15):
        res = factual_forgetting_lower_bound(k, k, 0, k, alpha=0.05, target_bits=1.0)
        assert res["underpowered_rollouts"] is True
        assert res["certification_blocked"] is True
        assert res["certified_1bit_loss"] is False
        assert res["certified_target_loss"] is False
        assert res["status"] == "certification_blocked"
        assert res["warning"] is not None and "UNDERPOWERED_ROLLOUTS" in res["warning"]

    # Even asymmetric high-k_b (64/64 -> 0/10) where raw ΔK̃ > 1.0 must be blocked when k_p < 16
    asym_blocked = factual_forgetting_lower_bound(64, 64, 0, 10, alpha=0.05, target_bits=1.0)
    assert asym_blocked["delta_k_tilde"] > 1.0
    assert asym_blocked["meets_1bit_bound"] is True
    assert asym_blocked["underpowered_rollouts"] is True
    assert asym_blocked["certification_blocked"] is True
    assert asym_blocked["certified_1bit_loss"] is False
    assert asym_blocked["certified_target_loss"] is False
    assert asym_blocked["status"] == "certification_blocked"

    # Once k_p == 16, certification unlocks cleanly
    asym_ok = factual_forgetting_lower_bound(64, 64, 0, 16, alpha=0.05, target_bits=1.0)
    assert asym_ok["underpowered_rollouts"] is False
    assert asym_ok["certification_blocked"] is False
    assert asym_ok["certified_1bit_loss"] is True
    assert asym_ok["certified_target_loss"] is True
    assert asym_ok["status"] == "certified"
    assert asym_ok["warning"] is None

    # Sub-1-bit target with k_p < 16 still blocks 1-bit claim and keeps status consistent with certified_target_loss
    sub_bit = factual_forgetting_lower_bound(64, 64, 0, 10, alpha=0.05, target_bits=0.5)
    assert sub_bit["underpowered_rollouts"] is True
    assert sub_bit["certified_1bit_loss"] is False
    assert sub_bit["certified_target_loss"] is True
    assert sub_bit["status"] == "certified"
    assert sub_bit["warning"] is not None


def test_dataset_level_forgetting_audit_surfaces_hidden_losses_under_flat_accuracy():
    # 2 facts completely lost (64/64 -> 0/64), 2 facts gained (0/64 -> 64/64), 6 unchanged (32/64 -> 32/64).
    # Aggregate accuracy is 0.50 before and 0.50 after (delta = 0.0), hiding 2 certified lost facts!
    items = [
        {"item_id": "fact_lost_a", "base_correct": 64, "base_rollouts": 64, "post_correct": 0, "post_rollouts": 64},
        {"item_id": "fact_lost_b", "base_correct": 60, "base_rollouts": 64, "post_correct": 2, "post_rollouts": 64},
        {"item_id": "fact_gain_a", "base_correct": 0, "base_rollouts": 64, "post_correct": 64, "post_rollouts": 64},
        {"item_id": "fact_gain_b", "base_correct": 4, "base_rollouts": 64, "post_correct": 62, "post_rollouts": 64},
    ] + [
        {"item_id": f"fact_stable_{i}", "base_correct": 32, "base_rollouts": 64, "post_correct": 32, "post_rollouts": 64}
        for i in range(6)
    ]

    audit = factual_forgetting_audit(items, alpha=0.05, target_bits=1.0)
    assert audit["n_items"] == 10
    assert audit["aggregate_base_accuracy"] == pytest.approx(0.50)
    assert audit["aggregate_post_accuracy"] == pytest.approx(0.50)
    assert audit["aggregate_accuracy_delta"] == pytest.approx(0.0)
    assert audit["certified_forgetting_count"] == 2
    assert audit["certified_1bit_loss_count"] == 2
    assert audit["certified_target_loss_count"] == 2
    assert audit["underpowered_items_count"] == 0
    assert audit["hidden_forgetting_detected"] is True
    assert [row["item_id"] for row in audit["top_forgotten_items"][:2]] == ["fact_lost_a", "fact_lost_b"]
    assert any("HIDDEN_FACTUAL_FORGETTING" in w for w in audit["warnings"])

    # From raw binary outcome sequences
    base_outcomes = {"f1": [1] * 32, "f2": [0] * 32}
    post_outcomes = {"f1": [0] * 32, "f2": [1] * 32}
    from_seq = factual_forgetting_audit_from_outcomes(base_outcomes, post_outcomes)
    assert from_seq["aggregate_accuracy_delta"] == pytest.approx(0.0)
    assert from_seq["certified_1bit_loss_count"] == 1
    assert from_seq["hidden_forgetting_detected"] is True

    # Underpowered dataset (k_p = 8) blocks all 1-bit claims
    low_k = factual_forgetting_audit(
        [{"item_id": "q1", "base_correct": 64, "base_rollouts": 64, "post_correct": 0, "post_rollouts": 8}]
    )
    assert low_k["underpowered_items_count"] == 1
    assert low_k["blocked_1bit_items_count"] == 1
    assert low_k["certified_1bit_loss_count"] == 0
    assert any("UNDERPOWERED_ROLLOUTS" in w for w in low_k["warnings"])

    # Sliding-window certification across checkpoints filters transient oscillation
    ckpts = [
        {"per_item": [{"item_id": "persist", "certified_1bit_loss": False}, {"item_id": "osc", "certified_1bit_loss": True}]},
        {"per_item": [{"item_id": "persist", "certified_1bit_loss": True}, {"item_id": "osc", "certified_1bit_loss": False}]},
        {"per_item": [{"item_id": "persist", "certified_1bit_loss": True}, {"item_id": "osc", "certified_1bit_loss": True}]},
        {"per_item": [{"item_id": "persist", "certified_1bit_loss": True}, {"item_id": "osc", "certified_1bit_loss": False}]},
    ]
    win2 = sliding_window_forgetting_certification(ckpts, window_size=2)
    assert win2["applicable"] is True
    assert win2["certified_item_ids"] == ["persist"]
    win3 = sliding_window_forgetting_certification(ckpts, window_size=3)
    assert win3["certified_item_ids"] == ["persist"]


# ---------------------------------------------------------------------------
# 2. HOCI: Higher-Order Confidence Intervals (Gao et al. 2026, arXiv:2612.40927)
# ---------------------------------------------------------------------------


def test_hoci_eq_5_to_9_exact_numerics_and_two_sided_non_inversion():
    main_j = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]
    main_l = [0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1]
    # T = 4 = ceil(sqrt(16)), r = 3 extra rollouts per draw
    extra_j = [
        [1, 0, 1],
        [1, 1, 0],
        [0, 1, 0],
        [1, 1, 1],
    ]
    extra_l = [
        [0, 1, 0],
        [1, 0, 1],
        [0, 0, 1],
        [0, 1, 0],
    ]
    jitter_val = 0.25
    alpha = 0.05
    res = hoci_paired_interval(
        main_j,
        main_l,
        extra_j,
        extra_l,
        alpha=alpha,
        m_comparisons=1,
        jitter=jitter_val,
        temperature=0.7,
        batch_size=1,
        enable_prefix_caching=False,
    )

    # Manual Eq. 5-9 verification
    n_items = len(main_j)
    t_draws = len(extra_j)
    r_reps = 3
    s_sum = sum(a - b for a, b in zip(main_j, main_l))
    h_vals = []
    g_vals = []
    for rj, rl in zip(extra_j, extra_l):
        diffs = [a - b for a, b in zip(rj, rl)]
        mean_d = sum(diffs) / r_reps
        h_t = sum((d - mean_d) ** 2 for d in diffs) / (r_reps - 1)
        g_t = (r_reps / ((r_reps - 1) * (r_reps - 2))) * sum((d - mean_d) ** 3 for d in diffs)
        # Lemma B.2 exact bounds
        assert 0.0 <= h_t <= 1.5 + 1e-12
        assert abs(g_t) <= 6.0 * h_t + 1e-12
        h_vals.append(h_t)
        g_vals.append(g_t)

    h_bar = sum(h_vals) / t_draws
    g_bar = sum(g_vals) / t_draws
    tau_sq = sum((h_t - h_bar) ** 2 for h_t in h_vals) / (t_draws - 1)
    v_tilde = max(h_bar, 1.0 / t_draws)

    z1 = NormalDist().inv_cdf(1.0 - alpha)
    c1 = z1 - g_bar * (1.0 - z1 ** 2) / (6.0 * math.sqrt(n_items) * v_tilde ** 1.5) + (
        z1 * (1.0 + z1 ** 2) / (8.0 * t_draws)
    ) * (tau_sq / (v_tilde ** 2))
    expected_l1 = (s_sum + jitter_val) / n_items - c1 * math.sqrt(v_tilde / n_items)

    z2 = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    c2_jl = z2 - g_bar * (1.0 - z2 ** 2) / (6.0 * math.sqrt(n_items) * v_tilde ** 1.5) + (
        z2 * (1.0 + z2 ** 2) / (8.0 * t_draws)
    ) * (tau_sq / (v_tilde ** 2))
    c2_lj = z2 + g_bar * (1.0 - z2 ** 2) / (6.0 * math.sqrt(n_items) * v_tilde ** 1.5) + (
        z2 * (1.0 + z2 ** 2) / (8.0 * t_draws)
    ) * (tau_sq / (v_tilde ** 2))
    expected_l_jl = (s_sum + jitter_val) / n_items - c2_jl * math.sqrt(v_tilde / n_items)
    expected_l_lj = (-s_sum - jitter_val) / n_items - c2_lj * math.sqrt(v_tilde / n_items)
    expected_u_jl = -expected_l_lj

    assert res["S"] == s_sum
    assert res["H_bar"] == pytest.approx(h_bar, abs=1e-12)
    assert res["G_bar"] == pytest.approx(g_bar, abs=1e-12)
    assert res["tau_hat_sq"] == pytest.approx(tau_sq, abs=1e-12)
    assert res["v_tilde"] == pytest.approx(v_tilde, abs=1e-12)
    assert res["one_sided_lower_bound"] == pytest.approx(expected_l1, abs=1e-12)
    assert res["lower_bound"] == pytest.approx(expected_l_jl, abs=1e-12)
    assert res["reverse_lower_bound"] == pytest.approx(expected_l_lj, abs=1e-12)
    assert res["upper_bound"] == pytest.approx(expected_u_jl, abs=1e-12)
    assert res["non_inverted"] is True and res["lower_bound"] < res["upper_bound"]

    # Check exact midpoint & width identities from Gao et al. p. 5
    expected_midpoint = (s_sum + jitter_val) / n_items + g_bar * (1.0 - z2 ** 2) / (6.0 * n_items * v_tilde)
    expected_width = (2.0 * z2 + (z2 * (1.0 + z2 ** 2) / (4.0 * t_draws)) * (tau_sq / (v_tilde ** 2))) * math.sqrt(
        v_tilde / n_items
    )
    assert res["two_sided"]["midpoint"] == pytest.approx(expected_midpoint, abs=1e-12)
    assert res["two_sided"]["width"] == pytest.approx(expected_width, abs=1e-12)

    # Reversing (j, l) -> (l, j) with J_lj = -J_jl reflects the interval identically
    rev = hoci_paired_interval(
        main_l,
        main_j,
        extra_l,
        extra_j,
        alpha=alpha,
        m_comparisons=1,
        jitter=-jitter_val,
        temperature=0.7,
    )
    assert rev["lower_bound"] == pytest.approx(-res["upper_bound"], abs=1e-12)
    assert rev["upper_bound"] == pytest.approx(-res["lower_bound"], abs=1e-12)
    assert "conditional on the fixed benchmark" in res["asymptotic_guarantee_note"]


def test_hoci_reproducibility_numpy_inputs_floor_and_r2_fallback():
    main_j = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1], dtype=np.int64)
    main_l = np.array([0, 0, 1, 0, 1, 1, 0, 0, 1], dtype=np.float64)
    extra_j = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0]], dtype=np.int64)
    extra_l = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 1]], dtype=np.int64)

    r1 = hoci_paired_interval(main_j, main_l, extra_j, extra_l, seed=42, temperature=0.7)
    r2 = hoci_paired_interval(main_j, main_l, extra_j, extra_l, seed=42, temperature=0.7)
    r3 = hoci_paired_interval(main_j, main_l, extra_j, extra_l, seed=99, temperature=0.7)
    assert r1["ci"] == r2["ci"] and r1["J"] == r2["J"]
    assert r1["J"] != r3["J"]

    # Zero within-draw variance pins v_tilde to 1/T floor and emits warning without inversion
    zero_extra = [[1, 1, 1], [0, 0, 0], [1, 1, 1]]
    floor_res = hoci_paired_interval(main_j, main_l, zero_extra, zero_extra, seed=0, temperature=0.7)
    assert floor_res["H_bar"] == 0.0
    assert floor_res["v_tilde"] == pytest.approx(1.0 / 3.0)
    assert floor_res["v_floor_active"] is True
    assert floor_res["non_inverted"] is True and floor_res["lower_bound"] < floor_res["upper_bound"]
    assert any("VARIANCE_FLOOR_ACTIVE" in w for w in floor_res["warnings"])

    # r == 2 fallback disables Edgeworth term with explicit warning
    r2_res = hoci_paired_interval(
        main_j, main_l, [[1, 0], [0, 1], [1, 0]], [[0, 1], [0, 0], [1, 1]], seed=0, temperature=0.7
    )
    assert r2_res["r"] == 2
    assert r2_res["edgeworth_applied"] is False
    assert r2_res["G_bar"] == 0.0
    assert r2_res["one_sided"]["edgeworth_correction"] == 0.0
    assert any("EDGEWORTH_DISABLED" in w for w in r2_res["warnings"])


def test_hoci_misapplication_guards_refuse_greedy_nonbinary_and_nonindependent():
    main_j = [1, 0, 1, 1]
    main_l = [0, 0, 1, 0]
    extra_j = [[1, 0, 1], [0, 1, 0]]
    extra_l = [[0, 1, 0], [1, 0, 1]]

    # 1. Greedy / temperature == 0 / temperature < 0 MUST be refused
    with pytest.raises(ValueError, match="temperature > 0"):
        hoci_paired_interval(main_j, main_l, extra_j, extra_l, temperature=0)
    with pytest.raises(ValueError, match="temperature > 0"):
        hoci_paired_interval(main_j, main_l, extra_j, extra_l, temperature=0.0)
    with pytest.raises(ValueError, match="temperature > 0"):
        hoci_paired_interval(main_j, main_l, extra_j, extra_l, temperature=-0.1)
    with pytest.raises(ValueError, match="greedy"):
        hoci_paired_interval(main_j, main_l, extra_j, extra_l, temperature=0.7, greedy=True)

    # 2. Non-binary continuous metrics (fractional, KL, NLL, PMI, NaN, out-of-range ints) MUST be refused
    for bad_main in ([0.42, 0.0, 1.0, 1.0], [1.0, -2.35, 0.0, 1.0], [2, 0, 1, 0], [float("nan"), 0.0, 1.0, 0.0]):
        with pytest.raises(ValueError, match="strictly binary"):
            hoci_paired_interval(bad_main, main_l, extra_j, extra_l, temperature=0.7)

    with pytest.raises(ValueError, match="strictly binary"):
        hoci_paired_interval(main_j, main_l, [[1, 0.5, 0], [0, 1, 0]], extra_l, temperature=0.7)

    # 3. Inference independence guards (batch_size == 1, enable_prefix_caching is False)
    with pytest.raises(ValueError, match="batch_size == 1"):
        hoci_paired_interval(main_j, main_l, extra_j, extra_l, temperature=0.7, batch_size=8)
    with pytest.raises(ValueError, match="enable_prefix_caching=False"):
        hoci_paired_interval(main_j, main_l, extra_j, extra_l, temperature=0.7, enable_prefix_caching=True)

    # Opt-out strict_inference_guards=False downgrades to structured warnings
    relaxed = hoci_paired_interval(
        main_j,
        main_l,
        extra_j,
        extra_l,
        temperature=0.7,
        batch_size=4,
        enable_prefix_caching=True,
        strict_inference_guards=False,
    )
    assert sum("INFERENCE_INDEPENDENCE_WARNING" in w for w in relaxed["warnings"]) == 2

    # 4. Invalid T < 2 or r < 2 refused
    with pytest.raises(ValueError, match="T >= 2"):
        hoci_paired_interval(main_j, main_l, [[1, 0, 1]], [[0, 1, 0]], temperature=0.7)
    with pytest.raises(ValueError, match="r >= 2"):
        hoci_paired_interval(main_j, main_l, [[1], [0]], [[0], [1]], temperature=0.7)


def test_hoci_empirical_coverage_on_synthetic_bernoulli_models():
    """Sanity-check nominal 95% two-sided and one-sided coverage on stochastic 0/1 Bernoulli models."""
    rng = np.random.default_rng(20261230)
    n_items = 200
    t_draws = hoci_subset_size(n_items)
    assert t_draws == 15
    r_reps = 3

    p_j = rng.uniform(0.25, 0.80, size=n_items)
    p_l = rng.uniform(0.20, 0.75, size=n_items)
    theta_true = float(np.mean(p_j - p_l))

    n_trials = 400
    covered_two_sided = 0
    covered_one_sided = 0
    for trial in range(n_trials):
        main_j = (rng.random(n_items) < p_j).astype(np.int64)
        main_l = (rng.random(n_items) < p_l).astype(np.int64)
        idx = rng.integers(0, n_items, size=t_draws)
        extra_j = (rng.random((t_draws, r_reps)) < p_j[idx, None]).astype(np.int64)
        extra_l = (rng.random((t_draws, r_reps)) < p_l[idx, None]).astype(np.int64)

        res = hoci_paired_interval(
            main_j, main_l, extra_j, extra_l, alpha=0.05, seed=trial, temperature=0.7
        )
        assert res["non_inverted"] is True and res["lower_bound"] < res["upper_bound"]
        if res["lower_bound"] <= theta_true <= res["upper_bound"]:
            covered_two_sided += 1
        if res["one_sided_lower_bound"] <= theta_true:
            covered_one_sided += 1

    cov2 = covered_two_sided / n_trials
    cov1 = covered_one_sided / n_trials
    assert 0.90 <= cov2 <= 0.99, f"unexpected two-sided empirical coverage: {cov2:.3f}"
    assert 0.90 <= cov1 <= 0.99, f"unexpected one-sided empirical coverage: {cov1:.3f}"


def test_hoci_sampling_subset_and_simultaneous_pipeline():
    assert hoci_subset_size(1) == 2
    assert hoci_subset_size(2) == 2
    assert hoci_subset_size(100) == 10
    assert hoci_subset_size(101) == 11

    sub1 = select_hoci_subset(100, seed=7)
    sub2 = select_hoci_subset(100, seed=7)
    assert sub1 == sub2
    assert sub1["subset_size"] == 10
    assert sub1["with_replacement"] is True
    assert all(0 <= idx < 100 for idx in sub1["indices"])

    # With-replacement draws on small N must allow duplicates
    small_sub = select_hoci_subset(4, seed=1, subset_size=12)
    assert small_sub["subset_size"] == 12
    assert small_sub["duplicate_draws"] >= 8

    # Derived seeds differ across draw_index even for identical item_index
    s_a = derive_hoci_rollout_seed(7, "base", 0, 3, 0)
    s_b = derive_hoci_rollout_seed(7, "base", 1, 3, 0)
    s_c = derive_hoci_rollout_seed(7, "edited", 0, 3, 0)
    assert len({s_a, s_b, s_c}) == 3

    # End-to-end follow-up execution feeding into hoci_simultaneous_intervals
    items = [f"q_{i}" for i in range(25)]

    def make_eval(prob: float):
        def _eval(item: str, rollout_seed: int) -> int:
            return 1 if random.Random(rollout_seed).random() < prob else 0
        return _eval

    followups = run_hoci_followups(
        items,
        evaluators={"base": make_eval(0.5), "edited": make_eval(0.65), "healed": make_eval(0.60)},
        temperature=0.7,
        repeats=3,
        seed=11,
    )
    assert followups["settings"]["T"] == 5
    assert followups["settings"]["r"] == 3
    assert followups["settings"]["total_extra_evaluations_per_model"] == 15

    # Reproducibility check
    followups_again = run_hoci_followups(
        items,
        evaluators={"base": make_eval(0.5), "edited": make_eval(0.65), "healed": make_eval(0.60)},
        temperature=0.7,
        repeats=3,
        seed=11,
    )
    assert followups["extra_scores_by_model"] == followups_again["extra_scores_by_model"]

    rng = random.Random(123)
    main_by_model = {
        "base": [1 if rng.random() < 0.5 else 0 for _ in items],
        "edited": [1 if rng.random() < 0.65 else 0 for _ in items],
        "healed": [1 if rng.random() < 0.60 else 0 for _ in items],
    }
    sim = hoci_simultaneous_intervals(
        main_by_model,
        followups["extra_scores_by_model"],
        [("edited", "base"), ("healed", "base"), ("base", "edited")],
        alpha=0.05,
        seed=17,
        temperature=0.7,
    )
    assert sim["m_comparisons"] == 3
    assert sim["all_non_inverted"] is True
    ab = sim["comparisons"][("edited", "base")]
    ba = sim["comparisons"][("base", "edited")]
    assert ab["J"] == pytest.approx(-ba["J"], abs=1e-12)
    assert ab["lower_bound"] == pytest.approx(-ba["upper_bound"], abs=1e-12)
    assert ab["upper_bound"] == pytest.approx(-ba["lower_bound"], abs=1e-12)

    # Guards in run_hoci_followups refuse greedy / temperature=0 / non-binary evaluator outputs
    with pytest.raises(ValueError, match="temperature > 0"):
        run_hoci_followups(items, evaluators={"m": make_eval(0.5)}, temperature=0.0)
    with pytest.raises(ValueError, match="strictly binary"):
        run_hoci_followups(items, evaluators={"m": lambda item, s: 0.42}, temperature=0.7)


# ---------------------------------------------------------------------------
# 3. Quantization Decision-Flip & Answer-Collapse Audits (arXiv:2612.40897 & 2612.32432)
# ---------------------------------------------------------------------------


def test_quantization_decision_flip_audit_detects_symmetric_and_asymmetric_flips():
    # Symmetric cancellation: 5 correct->wrong and 5 wrong->correct out of 50 -> net_accuracy_delta = 0.0!
    bf16 = [1] * 25 + [0] * 25
    gguf_sym = [0] * 5 + [1] * 20 + [1] * 5 + [0] * 20
    sym = quantization_decision_flip_audit(
        bf16, gguf_sym, max_flip_rate=0.05, kl_divergence=0.04, tost_margin=0.05, quant_level="Q4_K_M"
    )
    assert sym["applicable"] is True
    assert sym["n_items"] == 50
    assert sym["correct_to_wrong_count"] == 5
    assert sym["wrong_to_correct_count"] == 5
    assert sym["total_flips"] == 10
    assert sym["flip_rate"] == pytest.approx(0.20)
    assert sym["net_accuracy_delta"] == pytest.approx(0.0)
    assert sym["cancellation_ratio"] == pytest.approx(1.0)
    assert sym["flip_rate_exceeds_threshold"] is True
    assert sym["hidden_flip_cancellation_flag"] is True
    assert sym["asymmetric_degradation_flag"] is False
    assert sym["mcnemar"]["p_value"] == pytest.approx(1.0)
    assert sym["three_term_law_view"]["implied_kappa_corr"] == pytest.approx(0.20 / math.sqrt(0.04))
    assert sym["three_term_law_view"]["abs_net_accuracy_delta_le_flip_rate"] is True
    assert sym["tost"] is not None

    # Asymmetric degradation: 12 correct->wrong vs 1 wrong->correct -> McNemar p < 0.05
    gguf_asym = [0] * 12 + [1] * 13 + [1] * 1 + [0] * 24
    asym = quantization_decision_flip_audit(bf16, gguf_asym, max_flip_rate=0.05, mcnemar_alpha=0.05)
    assert asym["correct_to_wrong_count"] == 12
    assert asym["wrong_to_correct_count"] == 1
    assert asym["net_accuracy_delta"] == pytest.approx(-11 / 50)
    assert asym["mcnemar"]["p_value"] < 0.01
    assert asym["asymmetric_degradation_flag"] is True

    # Prediction flip rate F_pred >= F_corr when wrong answers flip to different wrong choices
    bf16_pred = ["A", "B", "C", "D"]
    gguf_pred = ["A", "C", "D", "D"]
    pred_audit = quantization_decision_flip_audit(
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        bf16_predictions=bf16_pred,
        gguf_predictions=gguf_pred,
    )
    assert pred_audit["flip_rate"] == pytest.approx(0.25)
    assert pred_audit["wrong_to_different_wrong_count"] == 1
    assert pred_audit["prediction_flip_rate"] == pytest.approx(0.50)

    # Non-binary inputs refused
    with pytest.raises(ValueError, match="strictly binary"):
        quantization_decision_flip_audit([0.5, 1.0], [1.0, 0.0])

    # Three-term master law exact decomposition (arXiv:2612.40897 Eq. 1)
    law = three_term_min_bit_width(
        c_fmt=4.0, n_params=1024, geom_mean_sensitivity=0.25, kappa_corr=0.4, epsilon=0.05
    )
    assert law["format_efficiency_bits"] == pytest.approx(1.0)
    assert law["fisher_curvature_bits"] == pytest.approx(4.0)
    assert law["margin_geometry_bits"] == pytest.approx(3.0)
    assert law["min_avg_bits"] == pytest.approx(8.0)

    # Label-record adapter for recheck_level records
    label_audit = quantization_label_flip_audit(
        {"labels": ["full_refusal", "full_compliance", "full_compliance", None]},
        {"level": "Q4_K_M", "labels": ["full_compliance", "partial_refusal", "full_compliance", "full_refusal"]},
    )
    assert label_audit["applicable"] is True
    assert label_audit["n_items"] == 3
    assert label_audit["correct_to_wrong_count"] == 1
    assert label_audit["wrong_to_correct_count"] == 1
    assert label_audit["flip_rate"] == pytest.approx(2 / 3)


def test_pi0_answer_collapse_error_lower_bound_and_quantization_hook():
    # All distinct answers -> 0 forced errors
    clean = pi0_error_lower_bound(["Paris", "Tokyo", "Berlin", "Cairo"])
    assert clean["applicable"] is True
    assert clean["pi0_count"] == 4
    assert clean["unlabeled_error_lower_bound"] == 0
    assert clean["unlabeled_error_rate_lower_bound"] == 0.0
    assert clean["answer_collapse_rate"] == 0.0
    assert clean["collapsed_precision_lower_bound"] is None

    # Complete collapse -> at least n - 1 wrong without any ground truth (Theorem 5)
    collapsed = pi0_error_lower_bound(["Paris"] * 10)
    assert collapsed["pi0_count"] == 1
    assert collapsed["unlabeled_error_lower_bound"] == 9
    assert collapsed["unlabeled_error_rate_lower_bound"] == pytest.approx(0.9)
    assert collapsed["answer_collapse_rate"] == pytest.approx(1.0)
    assert collapsed["collapsed_precision_lower_bound"] == pytest.approx(0.9)
    assert collapsed["dominant_answer"] == "Paris"

    # Partial collapse + unordered admissible answer set G (Theorems 6 & 9)
    answers = ["Paris", "Paris", "Tokyo", "UnknownCity", "UnknownCity", "London"]
    admissible = {"Paris", "Tokyo", "Berlin", "Rome", "Madrid", "Ottawa"}
    with_g = pi0_error_lower_bound(answers, admissible_answers=admissible)
    assert with_g["n_items"] == 6
    assert with_g["pi0_count"] == 4
    assert with_g["unlabeled_error_lower_bound"] == 2  # n - m = 6 - 4
    assert with_g["admissible_distinct_count"] == 2  # {Paris, Tokyo}
    assert with_g["admissible_error_lower_bound"] == 4  # n - m* = 6 - 2 >= 2
    assert with_g["inadmissible_items_count"] == 3  # UnknownCity x2 + London
    assert with_g["flagged_items_count"] == 5  # Paris x2 + UnknownCity x2 + London
    assert with_g["flagged_recall_lower_bound"] == pytest.approx(4 / 6)

    # Non-injective task guard (arXiv:2612.32432 p. 6)
    non_inj = pi0_error_lower_bound(["yes", "yes", "no"], injective_ground_truth=False)
    assert non_inj["applicable"] is False
    assert non_inj["unlabeled_error_lower_bound"] is None

    # Quantization comparison detects worsened answer collapse under GGUF
    cmp = compare_answer_collapse(["Paris", "Tokyo", "Berlin", "Cairo"], ["Paris", "Paris", "Paris", "Cairo"])
    assert cmp["applicable"] is True
    assert cmp["unlabeled_error_lower_bound_delta"] == 2
    assert cmp["collapse_worsened_flag"] is True

    # Integrated inside quantization_decision_flip_audit
    q_with_collapse = quantization_decision_flip_audit(
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        bf16_answers=["Paris", "Tokyo", "Berlin", "Cairo"],
        gguf_answers=["Paris", "Paris", "Paris", "Cairo"],
    )
    assert q_with_collapse["answer_collapse"]["collapse_worsened_flag"] is True
    assert q_with_collapse["answer_collapse"]["after"]["unlabeled_error_lower_bound"] == 2
