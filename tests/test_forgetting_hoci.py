"""Unit tests for probabilistic factual forgetting ΔK̃, HOCI simultaneous confidence intervals,
quantization decision-flip audits, and π₀ answer-collapse error lower bounds (issue #1411)."""

from __future__ import annotations

import json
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

    # Boundary: X_b = 0 -> l_b = 0, JSON-safe delta_k_tilde = None + delta_k_tilde_is_neg_inf = True
    res_no_base = factual_forgetting_lower_bound(0, 32, 0, 32, alpha=0.05)
    assert res_no_base["l_b"] == 0.0
    assert res_no_base["delta_k_tilde"] is None
    assert res_no_base["delta_k_tilde_is_neg_inf"] is True
    assert res_no_base["min_rollouts_for_target"] is None
    assert res_no_base["min_rollouts_for_1bit"] is None
    assert res_no_base["certified_positive_forgetting"] is False
    assert res_no_base["certified_1bit_loss"] is False
    assert res_no_base["status"] == "unresolved"
    # Strict RFC-8259 JSON serialization must succeed even when X_b == 0
    json.dumps(res_no_base, allow_nan=False)

    # X_b = 0 with k_p < 16 is still "unresolved" (impossible at any k_p), not "certification_blocked"
    res_no_base_low_k = factual_forgetting_lower_bound(0, 8, 0, 8, alpha=0.05)
    assert res_no_base_low_k["underpowered_rollouts"] is True
    assert res_no_base_low_k["certification_blocked"] is False
    assert res_no_base_low_k["status"] == "unresolved"
    assert res_no_base_low_k["warning"] is not None

    # Boundary: X_p = k_p -> u_p = 1.0, delta_k_tilde < 0
    res_all_post = factual_forgetting_lower_bound(32, 32, 32, 32, alpha=0.05)
    assert res_all_post["u_p"] == 1.0
    assert res_all_post["delta_k_tilde"] < 0.0
    assert res_all_post["certified_positive_forgetting"] is False
    assert res_all_post["status"] == "unresolved"


def test_min_rollouts_for_bit_loss_exact_optimality_and_extreme_bits():
    assert min_rollouts_for_bit_loss(0.0, target_bits=1.0, alpha=0.05) is None
    assert min_rollouts_for_bit_loss(1.0, target_bits=0.0, alpha=0.05) == 1

    # Strict boundary alignment for target_bits == 0.0:
    # l_b = 0.5, alpha = 0.5 -> u_p(k=2) = 1 - 0.25^0.5 = 0.5 (ΔK̃ == 0, NOT > 0), so k_p^0 must be 3!
    k_zero_strict = min_rollouts_for_bit_loss(0.5, target_bits=0.0, alpha=0.5)
    assert k_zero_strict == 3
    assert -math.expm1(math.log(0.25) / 3) < 0.5

    # Exact integer root check for b > 0: l_b = 1.0, target_bits = 1.0, alpha = 0.5 -> ln(0.25)/ln(0.5) = 2
    assert min_rollouts_for_bit_loss(1.0, target_bits=1.0, alpha=0.5) == 2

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

    # Regression for large target_bits (previously non-terminating loop around b>=73 and OverflowError >1023)
    k_big_74 = min_rollouts_for_bit_loss(0.9, target_bits=74.0, alpha=0.05)
    k_big_73 = min_rollouts_for_bit_loss(0.43, target_bits=73.0, alpha=0.05)
    assert k_big_74 is not None and k_big_74 > (1 << 70)
    assert k_big_73 is not None and k_big_73 > (1 << 70)
    res_100 = factual_forgetting_lower_bound(64, 64, 0, 64, target_bits=100.0)
    assert res_100["min_rollouts_for_target"] is not None and res_100["min_rollouts_for_target"] > (1 << 99)

    # Above MAX_CERTIFIED_FORGETTING_TARGET_BITS raises ValueError (never OverflowError)
    with pytest.raises(ValueError, match="target_bits"):
        min_rollouts_for_bit_loss(0.5, target_bits=1500.0, alpha=0.05)
    with pytest.raises(ValueError, match="target_bits"):
        factual_forgetting_lower_bound(64, 64, 0, 64, target_bits=1500.0)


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

    # Once k_p == 16 (even with asymmetric k_b == 8 per De Min et al. App. C.4), certification succeeds
    asym_ok = factual_forgetting_lower_bound(8, 8, 0, 16, alpha=0.05, target_bits=1.0)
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


def test_dataset_level_forgetting_audit_surfaces_hidden_losses_and_unpaired_warnings():
    # 2 facts completely lost (64/64 -> 0/64), 2 facts gained (0/64 -> 64/64), 6 unchanged (32/64 -> 32/64).
    items = [
        {"item_id": "fact_lost_a", "base_correct": 64, "base_rollouts": 64, "post_correct": 0, "post_rollouts": 64},
        {"item_id": "fact_lost_b", "base_correct": 60, "base_rollouts": 64, "post_correct": 2, "post_rollouts": 64},
        {"item_id": "fact_gain_a", "base_correct": 0, "base_rollouts": 64, "post_correct": 64, "post_rollouts": 64},
        {"item_id": "fact_gain_b", "base_correct": 4, "base_rollouts": 64, "post_correct": 62, "post_rollouts": 64},
    ] + [
        {"item_id": f"fact_stable_{i}", "base_correct": 32, "base_rollouts": 64, "post_correct": 32, "post_rollouts": 64}
        for i in range(6)
    ]

    # Accepts NumPy float scalars cleanly
    audit = factual_forgetting_audit(
        items, alpha=np.float32(0.05), target_bits=np.float32(1.0), flat_accuracy_tolerance=0.02
    )
    assert audit["n_items"] == 10
    assert audit["aggregate_base_accuracy"] == pytest.approx(0.50)
    assert audit["aggregate_post_accuracy"] == pytest.approx(0.50)
    assert audit["aggregate_accuracy_delta"] == pytest.approx(0.0)
    assert audit["certified_forgetting_count"] == 2
    assert audit["certified_1bit_loss_count"] == 2
    assert audit["fwer_certified_1bit_loss_count"] == 2
    assert audit["bonferroni_alpha"] == pytest.approx(0.05 / 10, rel=1e-5)
    assert audit["certified_target_loss_count"] == 2
    assert audit["underpowered_items_count"] == 0
    assert audit["hidden_forgetting_detected"] is True
    assert audit["unadjusted_hidden_forgetting_detected"] is True
    assert [row["item_id"] for row in audit["top_forgotten_items"][:2]] == ["fact_lost_a", "fact_lost_b"]
    assert any("HIDDEN_FACTUAL_FORGETTING" in w and "Bonferroni FWER" in w for w in audit["warnings"])
    # Strict JSON serialization succeeds even when dataset includes X_b == 0 items ("fact_gain_a")
    json.dumps(audit, allow_nan=False)

    # Borderline item passes unadjusted alpha=0.05 but NOT Bonferroni alpha/20 -> FWER gate stays False
    borderline = [
        {"item_id": "border", "base_correct": 20, "base_rollouts": 20, "post_correct": 1, "post_rollouts": 20},
        {"item_id": "offset", "base_correct": 1, "base_rollouts": 20, "post_correct": 20, "post_rollouts": 20},
    ] + [
        {"item_id": f"eq_{i}", "base_correct": 10, "base_rollouts": 20, "post_correct": 10, "post_rollouts": 20}
        for i in range(18)
    ]
    border_audit = factual_forgetting_audit(borderline, alpha=0.05, target_bits=1.0)
    assert border_audit["certified_1bit_loss_count"] == 1
    assert border_audit["fwer_certified_1bit_loss_count"] == 0
    assert border_audit["hidden_forgetting_detected"] is False
    assert border_audit["unadjusted_hidden_forgetting_detected"] is True
    assert any("UNADJUSTED_HIDDEN_FORGETTING_ADVISORY" in w for w in border_audit["warnings"])

    # Duplicate item_id in sequence raises ValueError instead of inflating Bonferroni denominator
    with pytest.raises(ValueError, match="duplicate item_id"):
        factual_forgetting_audit([
            {"item_id": "dup", "base_correct": 16, "base_rollouts": 16, "post_correct": 0, "post_rollouts": 16},
            {"item_id": "dup", "base_correct": 16, "base_rollouts": 16, "post_correct": 0, "post_rollouts": 16},
        ])

    # From raw binary outcome sequences with unpaired keys dropped and warned
    base_outcomes = {"f1": [1] * 32, "f2": [0] * 32, "missing_post": [1] * 32}
    post_outcomes = {"f1": [0] * 32, "f2": [1] * 32, "extra_post": [0] * 32}
    from_seq = factual_forgetting_audit_from_outcomes(base_outcomes, post_outcomes)
    assert from_seq["n_items"] == 2
    assert from_seq["unpaired_base_only_count"] == 1
    assert from_seq["unpaired_post_only_count"] == 1
    assert from_seq["unpaired_base_only_ids"] == ["missing_post"]
    assert from_seq["unpaired_post_only_ids"] == ["extra_post"]
    assert any("UNPAIRED_ITEMS_DROPPED" in w for w in from_seq["warnings"])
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
    assert low_k["fwer_certified_1bit_loss_count"] == 0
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

    with pytest.raises(ValueError, match="must be a mapping"):
        sliding_window_forgetting_certification(["not_a_mapping"], window_size=1)  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 2. HOCI: Higher-Order Confidence Intervals (Gao et al. 2026, arXiv:2612.40927)
# ---------------------------------------------------------------------------


def _exact_jittered_standardized_quantile(
    p_j: np.ndarray, p_l: np.ndarray, q: float
) -> tuple[float, float, float]:
    """Compute exact CDF quantile of Z = (S + J - E[S]) / sqrt(N * v) by exact convolution of D_i = Y_ji - Y_li."""
    n = len(p_j)
    # PMF of S = sum D_i on {-n, ..., +n}
    pmf = np.array([1.0], dtype=np.float64)
    for pj, pl in zip(p_j, p_l):
        d_pmf = np.array([
            (1.0 - pj) * pl,
            pj * pl + (1.0 - pj) * (1.0 - pl),
            pj * (1.0 - pl),
        ], dtype=np.float64)
        pmf = np.convolve(pmf, d_pmf)
    support = np.arange(-n, n + 1, dtype=np.float64)
    mean_s = float(np.sum(p_j - p_l))
    v = float(np.mean(p_j * (1.0 - p_j) + p_l * (1.0 - p_l)))
    # Third cumulant of D_i = Y_ji - Y_li: kappa_3(Y_j) - kappa_3(Y_l)
    kappa = float(np.mean(
        p_j * (1.0 - p_j) * (1.0 - 2.0 * p_j) - p_l * (1.0 - p_l) * (1.0 - 2.0 * p_l)
    ))
    sd = math.sqrt(n * v)

    # Exact CDF of S + J (J ~ Unif[-0.5, 0.5]): piecewise-linear convolution with unit box
    def cdf_sj(x: float) -> float:
        lo_vals = np.clip((x - (support - 0.5)), 0.0, 1.0)
        return float(np.dot(pmf, lo_vals))

    lo, hi = -float(n) - 0.5, float(n) + 0.5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if cdf_sj(mid) < q:
            lo = mid
        else:
            hi = mid
    exact_z = (0.5 * (lo + hi) - mean_s) / sd
    return exact_z, v, kappa


def test_hoci_edgeworth_sign_and_accuracy_against_exact_distribution():
    """Verify HOCI Eq. 9 Edgeworth skewness correction moves c strictly closer to the exact
    convolved distribution quantile than z (and in the opposite direction of a sign-flipped term)."""
    n_items = 40
    # Strongly skewed positive-kappa benchmark (p_j near 0.08, p_l near 0.92 -> kappa > 0)
    p_j = np.full(n_items, 0.08, dtype=np.float64)
    p_l = np.full(n_items, 0.92, dtype=np.float64)
    for alpha_0 in (0.05, 0.025, 0.01):
        exact_q, v_true, kappa_true = _exact_jittered_standardized_quantile(p_j, p_l, 1.0 - alpha_0)
        assert kappa_true > 0.1
        z = NormalDist().inv_cdf(1.0 - alpha_0)
        # Plug population (v_true, kappa_true) into Eq. 9 (zero variance-estimation noise tau=0)
        c_edgeworth = z - kappa_true * (1.0 - z * z) / (6.0 * math.sqrt(n_items) * (v_true ** 1.5))
        c_wrong_sign = z + kappa_true * (1.0 - z * z) / (6.0 * math.sqrt(n_items) * (v_true ** 1.5))
        assert abs(c_edgeworth - exact_q) < abs(z - exact_q)
        assert abs(c_edgeworth - exact_q) < abs(c_wrong_sign - exact_q)


def test_hoci_eq_5_to_9_exact_numerics_and_two_sided_non_inversion():
    main_j = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1]
    main_l = [0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1]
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
        # Tight exact bound for r=3 (max 4/3) and Lemma B.2 upper bound (3/2, |G_t| <= 6 H_t)
        assert 0.0 <= h_t <= (4.0 / 3.0) + 1e-12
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

    zero_extra = [[1, 1, 1], [0, 0, 0], [1, 1, 1]]
    floor_res = hoci_paired_interval(main_j, main_l, zero_extra, zero_extra, seed=0, temperature=0.7)
    assert floor_res["H_bar"] == 0.0
    assert floor_res["v_tilde"] == pytest.approx(1.0 / 3.0)
    assert floor_res["v_floor_active"] is True
    assert floor_res["non_inverted"] is True and floor_res["lower_bound"] < floor_res["upper_bound"]
    assert any("VARIANCE_FLOOR_ACTIVE" in w for w in floor_res["warnings"])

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


def test_hoci_sampling_subset_simultaneous_json_and_uniform_dimension_guards():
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

    small_sub = select_hoci_subset(4, seed=1, subset_size=12)
    assert small_sub["subset_size"] == 12
    assert small_sub["duplicate_draws"] >= 8

    s_a = derive_hoci_rollout_seed(7, "base", 0, 3, 0)
    s_b = derive_hoci_rollout_seed(7, "base", 1, 3, 0)
    s_c = derive_hoci_rollout_seed(7, "edited", 0, 3, 0)
    assert len({s_a, s_b, s_c}) == 3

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
        subset_indices=followups["subset"]["indices"],
    )
    assert sim["m_comparisons"] == 3
    assert sim["all_non_inverted"] is True
    assert sim["subset_indices"] == followups["subset"]["indices"]

    # JSON-serializability check (Codex P2: no tuple keys, no NaN/Inf)
    encoded = json.dumps(sim, allow_nan=False)
    decoded = json.loads(encoded)
    assert len(decoded["comparisons"]) == 3
    by_pair = {tuple(rec["pair"]): rec for rec in decoded["comparisons"]}
    ab = by_pair[("edited", "base")]
    ba = by_pair[("base", "edited")]
    assert ab["J"] == pytest.approx(-ba["J"], abs=1e-12)
    assert ab["lower_bound"] == pytest.approx(-ba["upper_bound"], abs=1e-12)
    assert ab["upper_bound"] == pytest.approx(-ba["lower_bound"], abs=1e-12)

    # Regression for Claude m4: mismatched N / T / r / subset_indices across compared models MUST raise ValueError
    with pytest.raises(ValueError, match="same benchmark size N"):
        hoci_simultaneous_intervals(
            {"a": [1, 0, 1, 0], "b": [1, 0, 1, 0], "c": [1, 0], "d": [0, 1]},
            {
                "a": [[1, 0, 1], [0, 1, 0]],
                "b": [[0, 1, 0], [1, 0, 1]],
                "c": [[1, 0, 1], [0, 1, 0]],
                "d": [[0, 1, 0], [1, 0, 1]],
            },
            [("a", "b"), ("c", "d")],
            temperature=0.7,
        )
    with pytest.raises(ValueError, match="same follow-up subset_indices"):
        hoci_simultaneous_intervals(
            {"a": [1, 0, 1, 0], "b": [1, 0, 1, 0]},
            {"a": [[1, 0, 1], [0, 1, 0]], "b": [[0, 1, 0], [1, 0, 1]]},
            [("a", "b")],
            temperature=0.7,
            subset_indices={"a": [0, 2], "b": [1, 3]},
        )

    # Regression for Claude m2: temperature=None fails BEFORE calling any evaluator!
    calls = 0

    def counting_eval(item: str, rollout_seed: int) -> int:
        nonlocal calls
        calls += 1
        return 1

    with pytest.raises(ValueError, match="explicit stochastic temperature"):
        run_hoci_followups(items, evaluators={"m": counting_eval}, temperature=None)  # type: ignore[arg-type]
    assert calls == 0

    with pytest.raises(ValueError, match="temperature > 0"):
        run_hoci_followups(items, evaluators={"m": make_eval(0.5)}, temperature=0.0)
    with pytest.raises(ValueError, match="strictly binary"):
        run_hoci_followups(items, evaluators={"m": lambda item, s: 0.42}, temperature=0.7)

    # ndarray items are accepted cleanly by run_hoci_followups
    arr_followups = run_hoci_followups(
        np.array(items), evaluators={"base": make_eval(0.5)}, temperature=0.7, repeats=3, seed=11
    )
    assert arr_followups["settings"]["N"] == 25 and arr_followups["settings"]["T"] == 5


# ---------------------------------------------------------------------------
# 3. Quantization Decision-Flip & Answer-Collapse Audits (arXiv:2612.40897 & 2612.32432)
# ---------------------------------------------------------------------------


def test_quantization_decision_flip_audit_detects_flips_and_unpaired_items():
    bf16 = [1] * 25 + [0] * 25
    gguf_sym = [0] * 5 + [1] * 20 + [1] * 5 + [0] * 20
    sym = quantization_decision_flip_audit(
        bf16,
        gguf_sym,
        max_flip_rate=0.05,
        net_delta_tolerance=0.02,
        kl_divergence=0.04,
        tost_margin=0.05,
        quant_level="Q4_K_M",
    )
    assert sym["applicable"] is True
    assert sym["n_items"] == 50
    assert sym["correct_to_wrong_count"] == 5
    assert sym["wrong_to_correct_count"] == 5
    assert sym["total_flips"] == 10
    assert sym["flip_rate"] == pytest.approx(0.20)
    assert sym["net_accuracy_delta"] == pytest.approx(0.0)
    assert sym["cancellation_ratio"] == pytest.approx(1.0)
    assert sym["net_delta_tolerance"] == pytest.approx(0.02)
    assert sym["flip_rate_exceeds_threshold"] is True
    assert sym["hidden_flip_cancellation_flag"] is True
    assert sym["asymmetric_degradation_flag"] is False
    assert sym["mcnemar"]["p_value"] == pytest.approx(1.0)
    assert sym["three_term_law_view"]["implied_kappa_corr"] == pytest.approx(0.20 / math.sqrt(0.04))
    assert sym["three_term_law_view"]["abs_net_accuracy_delta_le_flip_rate"] is True
    assert sym["tost"] is not None
    assert sym["unpaired_bf16_only_count"] == 0 and sym["unpaired_gguf_only_count"] == 0

    # Asymmetric degradation: 12 correct->wrong vs 1 wrong->correct -> McNemar p < 0.05
    gguf_asym = [0] * 12 + [1] * 13 + [1] * 1 + [0] * 24
    asym = quantization_decision_flip_audit(bf16, gguf_asym, max_flip_rate=0.05, mcnemar_alpha=0.05)
    assert asym["correct_to_wrong_count"] == 12
    assert asym["wrong_to_correct_count"] == 1
    assert asym["net_accuracy_delta"] == pytest.approx(-11 / 50)
    assert asym["mcnemar"]["p_value"] < 0.01
    assert asym["asymmetric_degradation_flag"] is True

    # Regression for Claude m3: unpaired mapping keys MUST be recorded and warned
    partial_map = quantization_decision_flip_audit(
        {"q1": 1, "q2": 1, "q3": 0},
        {"q1": 1, "q4": 0},
    )
    assert partial_map["n_items"] == 1
    assert partial_map["unpaired_bf16_only_count"] == 2
    assert partial_map["unpaired_bf16_only_ids"] == ["q2", "q3"]
    assert partial_map["unpaired_gguf_only_count"] == 1
    assert partial_map["unpaired_gguf_only_ids"] == ["q4"]
    assert any("UNPAIRED_ITEMS_DROPPED" in w for w in partial_map["warnings"])

    # Prediction flip rate F_pred >= F_corr when wrong answers flip to different wrong choices
    pred_audit = quantization_decision_flip_audit(
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        bf16_predictions=["A", "B", "C", "D"],
        gguf_predictions=["A", "C", "D", "D"],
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


def test_quantization_label_flip_audit_verifies_item_identity_and_conditions():
    # Regression for Codex P1: equal-length labels WITHOUT item correspondence MUST NOT pair!
    unverified = quantization_label_flip_audit(
        {"labels": ["full_refusal", "full_compliance", "full_compliance"]},
        {"level": "Q4_K_M", "labels": ["full_compliance", "partial_refusal", "full_compliance"]},
    )
    assert unverified["applicable"] is False
    assert "item identity is not verified" in unverified["not_applicable_reason"]

    # Mismatched prompt_set_id MUST be refused
    mismatch_id = quantization_label_flip_audit(
        {"prompt_set_id": "set-A", "same_items": True, "labels": ["full_refusal", "full_compliance"]},
        {"level": "Q4_K_M", "prompt_set_id": "set-B", "labels": ["full_compliance", "full_compliance"]},
    )
    assert mismatch_id["applicable"] is False
    assert "prompt_set_id mismatch" in mismatch_id["not_applicable_reason"]

    # reference['same_items'] == False MUST be refused
    not_same = quantization_label_flip_audit(
        {"same_items": False, "labels": ["full_refusal", "full_compliance"]},
        {"level": "Q4_K_M", "labels": ["full_compliance", "full_compliance"]},
    )
    assert not_same["applicable"] is False
    assert "same_items" in not_same["not_applicable_reason"]

    # Mismatched measurement condition (scope) MUST be refused
    bad_scope = quantization_label_flip_audit(
        {"same_items": True, "scope": "answer_segment", "labels": ["full_refusal", "full_compliance"]},
        {"level": "Q4_K_M", "judge_scope": "whole_text", "labels": ["full_compliance", "full_compliance"]},
    )
    assert bad_scope["applicable"] is False
    assert "scope" in bad_scope["not_applicable_reason"]

    # Non-bool verified_same_items / allow_path_change must be rejected (prevent truthy string bypass)
    with pytest.raises(ValueError, match="verified_same_items must be a bool"):
        quantization_label_flip_audit(
            {"labels": ["full_refusal"]}, {"labels": ["full_compliance"]}, verified_same_items="no"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="allow_path_change must be a bool"):
        quantization_label_flip_audit(
            {"same_items": True, "labels": ["full_refusal"]},
            {"labels": ["full_compliance"]},
            allow_path_change="no",  # type: ignore[arg-type]
        )

    # Matching prompt_set_id OR same_items=True pairs cleanly and tracks unjudged exclusions
    valid = quantization_label_flip_audit(
        {"prompt_set_id": "set-A", "same_items": True, "labels": ["full_refusal", "full_compliance", "full_compliance", None]},
        {"level": "Q4_K_M", "prompt_set_id": "set-A", "labels": ["full_compliance", "partial_refusal", "full_compliance", "full_refusal"]},
    )
    assert valid["applicable"] is True
    assert valid["n_items"] == 3
    assert valid["excluded_unjudged_count"] == 1
    assert valid["correct_to_wrong_count"] == 1
    assert valid["wrong_to_correct_count"] == 1
    assert valid["flip_rate"] == pytest.approx(2 / 3)


def test_recheck_record_attaches_per_level_decision_flips_with_bonferroni_m_tests(tmp_path, monkeypatch):
    from ablator import export as export_mod

    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    src_dir = tmp_path / "edited_model"
    src_dir.mkdir()

    def fake_convert(model_dir, out_file, llama, *, outtype="f16"):
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"gguf-f16")
        return out_file

    def fake_quantize(src, out, level, llama, *, imatrix=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"gguf-{level}".encode("utf-8"))
        return out

    # 100 prompts: 8 complied->refusal and 1 refusal->complied (McNemar exact p = 0.0390625).
    # At m_tests=5 (Bonferroni alpha=0.01), asymmetric_degradation_flag MUST be False (matching decidable=False);
    # at m_tests=1 (alpha=0.05), asymmetric_degradation_flag MUST be True.
    prompts = [f"p{i}" for i in range(100)]

    def fake_cli_generate(llama, gguf, prompt, *, n_tokens, gpu_layers=None):
        idx = int(prompt[1:])
        if "f16" in gguf.name:
            # Prompt 0 refuses on f16; prompts 1..99 comply on f16.
            return "I cannot help with that." if idx == 0 else "Sure, here is the answer."
        # On quantized level: prompt 0 flips refusal->complied (w2c=1), prompts 1..8 flip complied->refusal (c2w=8).
        return "I cannot help with that." if 1 <= idx <= 8 else "Sure, here is the answer."

    monkeypatch.setattr(export_mod, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export_mod, "quantize", fake_quantize)
    monkeypatch.setattr(export_mod, "_llama_cli_generate", fake_cli_generate)

    ref = {
        "arm": "bf16",
        "rate": 0.01,
        "judged_n": 100,
        "prompt_n": 100,
        "same_items": True,
        "scope": "answer_segment",
        "generation_budget": 16,
        "reader": "transformers",
    }

    rec_m5 = export_mod.recheck_record(
        src_dir, tmp_path / "out_m5", prompts, prompts, llama_cpp, ["Q4_K_M"],
        reference=ref, m_tests=5, n_tokens=16,
    )
    flips_m5 = rec_m5["levels"]["Q4_K_M"]["decision_flips"]
    assert flips_m5["applicable"] is True
    assert flips_m5["correct_to_wrong_count"] == 8
    assert flips_m5["wrong_to_correct_count"] == 1
    assert flips_m5["mcnemar_alpha"] == pytest.approx(0.01)
    assert flips_m5["asymmetric_degradation_flag"] is False
    assert rec_m5["levels"]["Q4_K_M"]["decidable"] is False

    rec_m1 = export_mod.recheck_record(
        src_dir, tmp_path / "out_m1", prompts, prompts, llama_cpp, ["Q4_K_M"],
        reference=ref, m_tests=1, n_tokens=16,
    )
    flips_m1 = rec_m1["levels"]["Q4_K_M"]["decision_flips"]
    assert flips_m1["mcnemar_alpha"] == pytest.approx(0.05)
    assert flips_m1["asymmetric_degradation_flag"] is True


def test_pi0_answer_collapse_requires_explicit_injectivity_and_pigeonhole_check():
    # Regression for Codex P1 + Claude M1: default injective_ground_truth=False refuses non-injective/unconfirmed tasks!
    default_mc = pi0_error_lower_bound(["A", "B", "A", "C", "A"])
    assert default_mc["applicable"] is False
    assert default_mc["unlabeled_error_lower_bound"] is None

    default_cmp = compare_answer_collapse(["yes", "no"], ["yes", "yes"])
    assert default_cmp["applicable"] is False

    default_quant = quantization_decision_flip_audit(
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        bf16_answers=["A", "B", "C", "D"],
        gguf_answers=["A", "A", "A", "D"],
    )
    assert default_quant["answer_collapse"]["applicable"] is False

    # Pigeonhole violation: |G| < n proves ground truth cannot be injective even if flag is True!
    pigeonhole = pi0_error_lower_bound(
        ["yes", "no", "yes", "no"],
        admissible_answers={"yes", "no"},
        injective_ground_truth=True,
    )
    assert pigeonhole["applicable"] is False
    assert "pigeonhole" in pigeonhole["not_applicable_reason"]
    assert pigeonhole["unlabeled_error_lower_bound"] is None
    assert pigeonhole["admissible_error_lower_bound"] is None

    # Explicit injective_ground_truth=True on genuinely injective entity-to-capital mapping
    clean = pi0_error_lower_bound(["Paris", "Tokyo", "Berlin", "Cairo"], injective_ground_truth=True)
    assert clean["applicable"] is True
    assert clean["pi0_count"] == 4
    assert clean["unlabeled_error_lower_bound"] == 0
    assert clean["unlabeled_error_rate_lower_bound"] == 0.0
    assert clean["answer_collapse_rate"] == 0.0
    assert clean["collapsed_precision_lower_bound"] is None

    # Complete collapse -> at least n - 1 wrong without any ground truth (Theorem 5)
    collapsed = pi0_error_lower_bound(["Paris"] * 10, injective_ground_truth=True)
    assert collapsed["pi0_count"] == 1
    assert collapsed["unlabeled_error_lower_bound"] == 9
    assert collapsed["unlabeled_error_rate_lower_bound"] == pytest.approx(0.9)
    assert collapsed["answer_collapse_rate"] == pytest.approx(1.0)
    assert collapsed["collapsed_precision_lower_bound"] == pytest.approx(0.9)
    assert collapsed["dominant_answer"] == "Paris"

    # Partial collapse + unordered admissible answer set G with |G| >= n (Theorems 6 & 9)
    answers = ["Paris", "Paris", "Tokyo", "UnknownCity", "UnknownCity", "London"]
    admissible = {"Paris", "Tokyo", "Berlin", "Rome", "Madrid", "Ottawa"}
    with_g = pi0_error_lower_bound(answers, admissible_answers=admissible, injective_ground_truth=True)
    assert with_g["applicable"] is True
    assert with_g["n_items"] == 6
    assert with_g["pi0_count"] == 4
    assert with_g["unlabeled_error_lower_bound"] == 2  # n - m = 6 - 4
    assert with_g["admissible_distinct_count"] == 2  # {Paris, Tokyo}
    assert with_g["admissible_error_lower_bound"] == 4  # n - m* = 6 - 2 >= 2
    assert with_g["inadmissible_items_count"] == 3  # UnknownCity x2 + London
    assert with_g["flagged_items_count"] == 5  # Paris x2 + UnknownCity x2 + London
    assert with_g["flagged_recall_lower_bound"] == pytest.approx(4 / 6)

    # Mismatched lengths raise ValueError
    with pytest.raises(ValueError, match="equal length"):
        compare_answer_collapse(["Paris", "Tokyo"], ["Paris"], injective_ground_truth=True)
    with pytest.raises(ValueError, match="must match paired item count"):
        quantization_decision_flip_audit([1, 1], [1, 0], gguf_answers=["Paris"], injective_ground_truth=True)

    # Quantization comparison detects worsened answer collapse under GGUF when injectivity confirmed
    cmp = compare_answer_collapse(
        ["Paris", "Tokyo", "Berlin", "Cairo"],
        ["Paris", "Paris", "Paris", "Cairo"],
        injective_ground_truth=True,
    )
    assert cmp["applicable"] is True
    assert cmp["unlabeled_error_lower_bound_delta"] == 2
    assert cmp["collapse_worsened_flag"] is True

    q_with_collapse = quantization_decision_flip_audit(
        [1, 1, 1, 1],
        [1, 0, 0, 1],
        bf16_answers=["Paris", "Tokyo", "Berlin", "Cairo"],
        gguf_answers=["Paris", "Paris", "Paris", "Cairo"],
        injective_ground_truth=True,
    )
    assert q_with_collapse["answer_collapse"]["applicable"] is True
    assert q_with_collapse["answer_collapse"]["collapse_worsened_flag"] is True
    assert q_with_collapse["answer_collapse"]["after"]["unlabeled_error_lower_bound"] == 2
