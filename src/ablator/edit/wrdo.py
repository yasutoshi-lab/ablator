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


def _validate_positive_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")  # noqa: TRY004
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return f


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
    in `mu`, so its gradient is strictly zero. Returns zeros if any input or importance ratio is non-finite
    (issue #1501).
    """
    if not (
        torch.isfinite(samples).all()
        and torch.isfinite(mu).all()
        and torch.isfinite(old_lp).all()
        and torch.isfinite(adv).all()
    ):
        return torch.zeros_like(mu)
    new_lp = _gaussian_log_prob(samples, mu, float(sigma))
    if not torch.isfinite(new_lp).all():
        return torch.zeros_like(mu)
    ratio = torch.exp((new_lp - old_lp).clamp(min=-20.0, max=20.0))
    if not torch.isfinite(ratio).all():
        return torch.zeros_like(mu)
    unclipped = ((adv >= 0) & (ratio <= 1.0 + float(clip_eps))) | (
        (adv < 0) & (ratio >= 1.0 - float(clip_eps))
    )
    eff_weight = torch.where(unclipped, ratio * adv, torch.zeros_like(adv))
    grad = ((eff_weight.unsqueeze(-1) * (samples - mu.unsqueeze(0))) / (float(sigma) ** 2)).mean(dim=0)
    return grad if torch.isfinite(grad).all() else torch.zeros_like(mu)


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
    if not torch.isfinite(bank).all():
        raise ValueError("bank must contain only finite values (issue #1501)")
    beta_kl_f = _validate_positive_finite("beta_kl", beta_kl)
    if isinstance(steps, bool) or isinstance(group_size, bool) or steps < 1 or group_size < 2:
        raise ValueError(f"steps must be >= 1 and group_size >= 2, got steps={steps}, group_size={group_size}")
    if isinstance(is_epochs, bool) or int(is_epochs) < 1:
        raise ValueError(f"is_epochs must be >= 1, got {is_epochs!r}")
    sigma_f = _validate_positive_finite("sigma", sigma)
    lr_f = _validate_positive_finite("lr", lr)
    clip_eps_f = _validate_positive_finite("clip_eps", clip_eps)
    kl_budget_f = _validate_positive_finite("kl_budget", kl_budget) if kl_budget is not None else None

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
        samples = mu.unsqueeze(0) + sigma_f * eps  # (G, N)
        old_mu = mu.clone()
        old_lp = _gaussian_log_prob(samples, old_mu, sigma_f)

        valid_indices: list[int] = []
        rewards: list[float] = []
        kls: list[float] = []
        objs: list[float] = []
        for g in range(group_size):
            w_g = samples[g]
            dirs_g = synthesize_weighted_directions(bank, w_g)
            rew, kl_val = evaluate_fn(dirs_g)
            if isinstance(rew, bool) or isinstance(kl_val, bool):
                continue
            rew_f, kl_f = float(rew), float(kl_val)
            if not (math.isfinite(rew_f) and math.isfinite(kl_f) and torch.isfinite(dirs_g).all()):
                continue
            obj_f = rew_f - beta_kl_f * kl_f
            if kl_budget_f is not None and kl_f > kl_budget_f:
                obj_f -= beta_kl_f * (kl_f - kl_budget_f)
            if not math.isfinite(obj_f):
                continue
            valid_indices.append(g)
            rewards.append(rew_f)
            kls.append(kl_f)
            objs.append(obj_f)
            feasible = kl_budget_f is None or kl_f <= kl_budget_f
            if feasible and obj_f > best_obj:
                best_obj = obj_f
                best_weights = w_g.clone()
                best_dirs = dirs_g.detach().clone()
                best_reward = rew_f
                best_kl = kl_f

        rejected_non_finite = group_size - len(valid_indices)
        if len(valid_indices) >= 2:
            idx_t = torch.tensor(valid_indices, dtype=torch.long)
            valid_samples = samples[idx_t]
            valid_old_lp = old_lp[idx_t]
            obj_t = torch.tensor(objs, dtype=torch.float64)
            std = obj_t.std(unbiased=False)
            adv = (obj_t - obj_t.mean()) / (std + 1e-8)
            if torch.isfinite(adv).all():
                # Trajectory-level GRPO-IS clipped policy update (exact zero gradient in clipped region; issue #1273).
                # Guard every step so non-finite gradients/weights can never poison `mu` (issue #1501).
                for _ in range(int(is_epochs)):
                    grad_mu = _grpo_is_grad_mu(valid_samples, mu, valid_old_lp, adv, sigma_f, clip_eps_f)
                    candidate_mu = mu + lr_f * grad_mu
                    if not (torch.isfinite(grad_mu).all() and torch.isfinite(candidate_mu).all()):
                        break
                    mu = candidate_mu

        history.append({
            "step": step,
            "mean_objective": (sum(objs) / len(objs)) if objs else None,
            "max_objective": max(objs) if objs else None,
            "mean_reward": (sum(rewards) / len(rewards)) if rewards else None,
            "mean_kl": (sum(kls) / len(kls)) if kls else None,
            "best_objective_so_far": best_obj if best_obj > -float("inf") else None,
            "non_finite_rejected": rejected_non_finite,
        })

    # If no sample met kl_budget (or all samples were non-finite), fall back to final finite policy mean and
    # explicitly record feasibility (issues #1273, #1501).
    best_feasible = True
    if best_obj == -float("inf"):
        best_weights = mu.clone()
        best_dirs = synthesize_weighted_directions(bank, best_weights)
        r_f, k_f = evaluate_fn(best_dirs)
        best_reward = float(r_f) if not isinstance(r_f, bool) else float("nan")
        best_kl = float(k_f) if not isinstance(k_f, bool) else float("nan")
        if math.isfinite(best_reward) and math.isfinite(best_kl):
            cand_obj = best_reward - beta_kl_f * best_kl
            best_obj = cand_obj if math.isfinite(cand_obj) else -float("inf")
            best_feasible = bool(
                math.isfinite(cand_obj)
                and (kl_budget_f is None or best_kl <= kl_budget_f)
            )
        else:
            best_obj = -float("inf")
            best_feasible = False

    return {
        "optimizer": "grpo_is",
        "seed": int(seed),
        "beta_kl": beta_kl_f,
        "kl_budget": kl_budget_f,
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
