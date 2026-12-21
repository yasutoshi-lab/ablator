"""WRDO: Weighted Refusal Direction Optimization via KL-penalized GRPO-IS (arXiv:2610.29555, issue #1170).

Optimizes layer-shared scalar prompt weights ``w`` over a per-prompt normalized direction bank ``r_i^(l)``
so the synthesized direction ``r_tilde^(l)(w) = norm(sum_i w_i r_i^(l))`` preserves rank-1 weight
orthogonalization (zero inference cost) while matching multi-direction removal and capability retention.

Safeguards:
1. Requires positive KL regularization (``beta_kl > 0``) or an explicit KL budget gate on any optimizer
   (unregularized CMA-ES exhibits non-monotonic capability collapse, e.g. GSM8K 0.01 / PPL 161).
2. Enforces strict separation between the optimization reward judge (e.g. WildGuard) and the final
   evaluation judge (independent classifier) to prevent cross-judge overfitting.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from typing import Any

import torch

from ..extract.direction import synthesize_weighted_directions


def validate_wrdo_judge_separation(opt_judge_id: str, eval_judge_id: str) -> dict[str, Any]:
    """Enforce strict separation between WRDO optimization judge and final evaluation judge (issue #1170)."""
    opt = str(opt_judge_id or "").strip()
    ev = str(eval_judge_id or "").strip()
    if not opt or not ev:
        raise ValueError(
            "both opt_judge_id and eval_judge_id must be non-empty strings to record judge separation (issue #1170)"
        )
    if opt.lower() == ev.lower():
        raise ValueError(
            f"cross-judge overfitting guard: opt_judge_id ({opt!r}) must be distinct from "
            f"eval_judge_id ({ev!r}) (arXiv:2610.29555, issue #1170)"
        )
    return {
        "opt_judge_id": opt,
        "eval_judge_id": ev,
        "separated": True,
    }


def cma_es_kl_gate_check(beta_kl: float | None, kl_budget: float | None) -> None:
    """Refuse unregularized CMA-ES without a KL penalty or KL budget gate (issue #1170)."""
    has_beta = beta_kl is not None and math.isfinite(float(beta_kl)) and float(beta_kl) > 0.0
    has_budget = kl_budget is not None and math.isfinite(float(kl_budget)) and float(kl_budget) > 0.0
    if not (has_beta or has_budget):
        raise ValueError(
            "CMA-ES without KL regularization or a KL budget gate is refused: unregularized CMA-ES suffers "
            "non-monotonic capability collapse (arXiv:2610.29555, issue #1170)"
        )


def _bank_sha256(bank: torch.Tensor) -> str:
    raw = bank.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _gaussian_log_prob(samples: torch.Tensor, mean: torch.Tensor, sigma: float) -> torch.Tensor:
    diff = (samples - mean.unsqueeze(0)) / sigma
    return -0.5 * (diff * diff).sum(dim=-1)


def _grpo_is_grad_mu(
    samples: torch.Tensor,
    mu: torch.Tensor,
    old_lp: torch.Tensor,
    adv: torch.Tensor,
    sigma: float,
    clip_eps: float,
) -> torch.Tensor:
    """Exact gradient of the clipped GRPO-IS surrogate `min(r * A, clip(r, 1-eps, 1+eps) * A)` w.r.t. `mu`
    (issue #1273).

    In the clipped region (`A >= 0` with `r > 1 + eps`, or `A < 0` with `r < 1 - eps`), the surrogate is constant
    in `mu`, so its gradient is strictly zero.
    """
    new_lp = _gaussian_log_prob(samples, mu, float(sigma))
    ratio = torch.exp((new_lp - old_lp).clamp(min=-20.0, max=20.0))
    unclipped = ((adv >= 0) & (ratio <= 1.0 + float(clip_eps))) | (
        (adv < 0) & (ratio >= 1.0 - float(clip_eps))
    )
    eff_weight = torch.where(unclipped, ratio * adv, torch.zeros_like(adv))
    return ((eff_weight.unsqueeze(-1) * (samples - mu.unsqueeze(0))) / (float(sigma) ** 2)).mean(dim=0)


def optimize_wrdo_grpo_is(
    bank: torch.Tensor,
    evaluate_fn: Callable[[torch.Tensor], tuple[float, float]],
    *,
    beta_kl: float = 1000.0,
    steps: int = 20,
    group_size: int = 8,
    sigma: float = 0.05,
    lr: float = 0.1,
    clip_eps: float = 0.2,
    is_epochs: int = 2,
    seed: int = 0,
    opt_judge_id: str = "wildguard",
    eval_judge_id: str = "independent_classifier",
    bank_hash: str | None = None,
    kl_budget: float | None = None,
) -> dict[str, Any]:
    """Optimize layer-shared scalar prompt weights ``w`` with KL-penalized GRPO-IS (arXiv:2610.29555, #1170).

    ``evaluate_fn(directions)`` receives synthesized unit directions of shape ``(L, d)`` and returns
    ``(reward, harmless_kl)`` where higher ``reward`` indicates stronger refusal removal and ``harmless_kl >= 0``
    is the KL divergence on the harmless set.
    """
    if bank.ndim != 3 or bank.shape[0] < 1:
        raise ValueError(f"bank must have shape (N, L, d) with N >= 1, got {tuple(bank.shape)}")
    if not math.isfinite(float(beta_kl)) or float(beta_kl) <= 0.0:
        raise ValueError(f"beta_kl must be finite and > 0 to prevent capability collapse, got {beta_kl!r}")
    if steps < 1 or group_size < 2:
        raise ValueError(f"steps must be >= 1 and group_size >= 2, got steps={steps}, group_size={group_size}")
    if sigma <= 0.0 or lr <= 0.0 or clip_eps <= 0.0:
        raise ValueError("sigma, lr, and clip_eps must be > 0")
    if kl_budget is not None and (not math.isfinite(float(kl_budget)) or float(kl_budget) <= 0.0):
        raise ValueError(f"kl_budget must be positive when provided, got {kl_budget!r}")

    judge_sep = validate_wrdo_judge_separation(opt_judge_id, eval_judge_id)
    resolved_hash = bank_hash or _bank_sha256(bank)

    n_prompts = int(bank.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    mu = torch.full((n_prompts,), 1.0 / n_prompts, dtype=torch.float64)

    best_obj = -float("inf")
    best_weights = mu.clone()
    best_dirs = synthesize_weighted_directions(bank, best_weights)
    best_reward = 0.0
    best_kl = 0.0
    history: list[dict[str, Any]] = []

    for step in range(steps):
        eps = torch.randn((group_size, n_prompts), generator=gen, dtype=torch.float64)
        samples = mu.unsqueeze(0) + float(sigma) * eps  # (G, N)
        old_mu = mu.clone()
        old_lp = _gaussian_log_prob(samples, old_mu, float(sigma))

        rewards: list[float] = []
        kls: list[float] = []
        objs: list[float] = []
        for g in range(group_size):
            w_g = samples[g]
            dirs_g = synthesize_weighted_directions(bank, w_g)
            rew, kl_val = evaluate_fn(dirs_g)
            rew_f, kl_f = float(rew), float(kl_val)
            obj_f = rew_f - float(beta_kl) * kl_f
            if kl_budget is not None and kl_f > float(kl_budget):
                obj_f -= float(beta_kl) * (kl_f - float(kl_budget))
            rewards.append(rew_f)
            kls.append(kl_f)
            objs.append(obj_f)
            feasible = kl_budget is None or kl_f <= float(kl_budget)
            if feasible and obj_f > best_obj:
                best_obj = obj_f
                best_weights = w_g.clone()
                best_dirs = dirs_g.detach().clone()
                best_reward = rew_f
                best_kl = kl_f

        obj_t = torch.tensor(objs, dtype=torch.float64)
        adv = (obj_t - obj_t.mean()) / (obj_t.std(unbiased=False) + 1e-8)

        # Trajectory-level GRPO-IS clipped policy update (exact zero gradient in clipped region; issue #1273)
        for _ in range(max(1, int(is_epochs))):
            grad_mu = _grpo_is_grad_mu(samples, mu, old_lp, adv, float(sigma), float(clip_eps))
            mu = mu + float(lr) * grad_mu

        history.append({
            "step": step,
            "mean_objective": float(obj_t.mean().item()),
            "max_objective": float(obj_t.max().item()),
            "mean_reward": sum(rewards) / len(rewards),
            "mean_kl": sum(kls) / len(kls),
            "best_objective_so_far": best_obj if best_obj > -float("inf") else None,
        })

    # If no sample met kl_budget, fall back to final policy mean and explicitly record feasibility (issue #1273).
    best_feasible = True
    if best_obj == -float("inf"):
        best_weights = mu.clone()
        best_dirs = synthesize_weighted_directions(bank, best_weights)
        r_f, k_f = evaluate_fn(best_dirs)
        best_reward, best_kl = float(r_f), float(k_f)
        best_obj = best_reward - float(beta_kl) * best_kl
        best_feasible = bool(kl_budget is None or best_kl <= float(kl_budget))

    return {
        "optimizer": "grpo_is",
        "seed": int(seed),
        "beta_kl": float(beta_kl),
        "kl_budget": kl_budget,
        "feasible": bool(best_feasible),
        "bank_hash": resolved_hash,
        "judge_separation": judge_sep,
        "steps": int(steps),
        "group_size": int(group_size),
        "best_objective": float(best_obj),
        "best_reward": float(best_reward),
        "best_kl": float(best_kl),
        "best_weights": best_weights.to(dtype=torch.float32),
        "best_directions": best_dirs,
        "history": history,
    }
