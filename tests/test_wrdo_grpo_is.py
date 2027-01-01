"""Regression tests for WRDO GRPO-IS clipped gradient and KL budget feasibility (issue #1273)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.edit.wrdo import _gaussian_log_prob, _grpo_is_grad_mu, optimize_wrdo_grpo_is


def test_grpo_is_grad_matches_autograd_for_both_advantage_signs_and_zeros_clipped_region():
    """Issue #1273: _grpo_is_grad_mu matches autograd of min(r*A, clip(r, 1-eps, 1+eps)*A) for A>0 and A<0,
    and produces exact zero gradient when every sample is clipped."""
    torch.manual_seed(0)
    sigma = 0.2
    clip_eps = 0.2
    samples = torch.randn(6, 4, dtype=torch.float64)
    old_mu = torch.zeros(4, dtype=torch.float64)
    old_lp = _gaussian_log_prob(samples, old_mu, sigma)

    # Shift mu so some ratios are > 1+eps and some are < 1-eps.
    mu = torch.tensor([0.15, -0.1, 0.05, -0.05], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([1.5, -1.5, 0.8, -0.8, 2.0, -2.0], dtype=torch.float64)

    new_lp = _gaussian_log_prob(samples, mu, sigma)
    ratio = torch.exp((new_lp - old_lp).clamp(min=-20.0, max=20.0))
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surrogate = torch.minimum(ratio * adv, clipped * adv).mean()
    (autograd_mu,) = torch.autograd.grad(surrogate, mu)

    analytic_mu = _grpo_is_grad_mu(samples, mu.detach(), old_lp, adv, sigma, clip_eps)
    assert torch.allclose(analytic_mu, autograd_mu, atol=1e-10, rtol=1e-10)

    # Negative advantage with ratio < 1 - clip_eps MUST have strictly zero gradient (clipped trust region).
    far_mu = torch.full((4,), 10.0, dtype=torch.float64)
    neg_adv = torch.full((6,), -1.0, dtype=torch.float64)
    grad_clipped_neg = _grpo_is_grad_mu(samples, far_mu, old_lp, neg_adv, sigma, clip_eps)
    assert torch.all(grad_clipped_neg == 0.0)

    # Positive advantage with ratio > 1 + clip_eps MUST also have strictly zero gradient.
    # Choose old_lp much lower than new_lp so ratio >> 1 + clip_eps.
    grad_clipped_pos = _grpo_is_grad_mu(samples, old_mu, old_lp - 5.0, torch.ones(6, dtype=torch.float64), sigma, clip_eps)
    assert torch.all(grad_clipped_pos == 0.0)


def test_wrdo_kl_budget_violation_fallback_reports_feasible_false():
    """Issue #1273: when no sample satisfies kl_budget, optimize_wrdo_grpo_is marks feasible=False."""
    torch.manual_seed(1)
    bank = torch.randn(3, 2, 8)
    bank = bank / bank.norm(dim=-1, keepdim=True)

    res_infeasible = optimize_wrdo_grpo_is(
        bank,
        evaluate_fn=lambda dirs: (0.8, 0.25),  # always exceeds kl_budget=0.1
        beta_kl=10.0,
        steps=2,
        group_size=3,
        kl_budget=0.1,
    )
    assert res_infeasible["feasible"] is False
    assert res_infeasible["best_kl"] > 0.1

    res_feasible = optimize_wrdo_grpo_is(
        bank,
        evaluate_fn=lambda dirs: (0.8, 0.05),  # within kl_budget=0.1
        beta_kl=10.0,
        steps=2,
        group_size=3,
        kl_budget=0.1,
    )
    assert res_feasible["feasible"] is True
    assert res_feasible["best_kl"] <= 0.1


def test_wrdo_rejects_non_finite_hyperparams_and_scores_without_poisoning_mu():
    """Issue #1501: non-finite hyperparameters raise ValueError, and non-finite evaluate_fn outputs never poison
    `mu` / `best_weights` to NaN."""
    import pytest

    torch.manual_seed(2)
    bank = torch.randn(3, 2, 8)
    bank = bank / bank.norm(dim=-1, keepdim=True)

    for kw in (
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"sigma": float("nan")},
        {"sigma": float("inf")},
        {"clip_eps": float("nan")},
        {"clip_eps": float("inf")},
        {"beta_kl": float("nan")},
        {"kl_budget": float("nan")},
    ):
        with pytest.raises(ValueError):
            optimize_wrdo_grpo_is(bank, evaluate_fn=lambda d: (0.5, 0.01), steps=1, group_size=2, **kw)

    bad_bank = bank.clone()
    bad_bank[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        optimize_wrdo_grpo_is(bad_bank, evaluate_fn=lambda d: (0.5, 0.01), steps=1, group_size=2)

    # Mixed NaN/inf and finite samples within a group must not poison mu or best_weights.
    call = {"n": 0}

    def mixed_eval(dirs: torch.Tensor) -> tuple[float, float]:
        call["n"] += 1
        if call["n"] % 3 == 1:
            return (float("nan"), 0.01)
        if call["n"] % 3 == 2:
            return (0.9, float("inf"))
        return (0.7 + 0.01 * float(dirs.sum().item()), 0.02)

    res_mixed = optimize_wrdo_grpo_is(bank, evaluate_fn=mixed_eval, beta_kl=5.0, steps=3, group_size=6, seed=0)
    assert res_mixed["feasible"] is True
    assert torch.isfinite(res_mixed["best_weights"]).all()
    assert torch.isfinite(res_mixed["best_directions"]).all()
    assert all(h["non_finite_rejected"] > 0 for h in res_mixed["history"])

    # All-NaN evaluations keep finite weights and report feasible=False.
    res_all_nan = optimize_wrdo_grpo_is(
        bank, evaluate_fn=lambda d: (float("nan"), float("nan")), beta_kl=5.0, steps=2, group_size=3, seed=0
    )
    assert res_all_nan["feasible"] is False
    assert torch.isfinite(res_all_nan["best_weights"]).all()
    assert torch.isfinite(res_all_nan["best_directions"]).all()
