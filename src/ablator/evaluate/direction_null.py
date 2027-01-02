"""Multi-draw orthogonalized random-direction null distribution and pre-declared quantile verdict (issue #938).

Instead of comparing an estimated refusal direction against a single norm-matched random vector,
this module:
1. Pre-declares the number of random draws (`n_draws`), deterministic seed sequence (`seeds`),
   decision quantile (`quantile`), and tail direction BEFORE evaluation, persisting an immutable
   `pre_declared` block with a SHA-256 `spec_digest`.
2. Draws `n_draws` random directions orthogonalized against the estimated direction (matched in
   layer(s), norm, and rank) and evaluates each under the exact same residual refusal and KL
   evaluation to construct the empirical null distribution.
3. Judges whether the estimated direction falls outside the pre-declared null quantile.
4. Tracks any post-hoc changes to `n_draws`, `quantile`, or tail settings in a separate
   `post_hoc_decisions` list (`post_hoc=True`), never overwriting the pre-declared verdict.
5. For MoE models, supports a matched random-expert control (`random_expert_control`) that selects
   the same number of experts per layer at random (with matched direction count, norm, and rank)
   and places it in the same comparison table alongside the estimated direction and orthogonal
   random-direction null.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from typing import Any

import torch

from ..extract.controls import (
    max_abs_cosine_to_direction,
    orthogonal_norm_matched_random,
    orthogonal_random_directions,
    random_expert_support,
    resolve_null_seeds,
)

DEFAULT_NULL_N_DRAWS = 20
DEFAULT_NULL_QUANTILE = 0.95
VALID_TAILS = ("lower", "upper", "two_sided")
DEFAULT_REFUSAL_TAIL = "lower"
DEFAULT_KL_TAIL = "lower"

DEFAULTS_CAVEAT = (
    f"The default n_draws={DEFAULT_NULL_N_DRAWS} and quantile={DEFAULT_NULL_QUANTILE} are "
    "heuristic conventions without established literature consensus; no published study "
    "prescribes a specific draw count or decision quantile for orthogonalized random-direction "
    "null distributions (issue #938)."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_quantile(quantile: float) -> float:
    if isinstance(quantile, bool) or not isinstance(quantile, (int, float)):
        raise ValueError(f"quantile must be a float in (0, 1), got {quantile!r}")
    q = float(quantile)
    if not math.isfinite(q) or not (0.0 < q < 1.0):
        raise ValueError(f"quantile must be strictly between 0 and 1, got {quantile!r}")
    return q


def _validate_tail(tail: str, *, name: str = "tail") -> str:
    if tail not in VALID_TAILS:
        raise ValueError(f"{name} must be one of {VALID_TAILS}, got {tail!r}")
    return tail


def compute_spec_digest(
    *,
    n_draws: int,
    seeds: Sequence[int],
    quantile: float,
    refusal_tail: str,
    kl_tail: str,
    require_kl: bool,
) -> str:
    """Canonical SHA-256 digest of the pre-declared decision specification."""
    payload = {
        "n_draws": int(n_draws),
        "seeds": [int(s) for s in seeds],
        "quantile": float(quantile),
        "refusal_tail": str(refusal_tail),
        "kl_tail": str(kl_tail),
        "require_kl": bool(require_kl),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class PreDeclaredNullSpec:
    """Immutable specification declared before evaluating the random-direction null distribution."""

    n_draws: int
    seeds: list[int]
    base_seed: int | None
    quantile: float
    refusal_tail: str
    kl_tail: str
    require_kl: bool
    used_default_n_draws: bool
    used_default_quantile: bool
    declared_at: str
    spec_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def declare_null_spec(
    *,
    n_draws: int | None = None,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    quantile: float | None = None,
    refusal_tail: str = DEFAULT_REFUSAL_TAIL,
    kl_tail: str = DEFAULT_KL_TAIL,
    require_kl: bool = False,
    declared_at: str | None = None,
) -> PreDeclaredNullSpec:
    """Declare and freeze the null-distribution parameters BEFORE evaluation (issue #938)."""
    used_default_n_draws = n_draws is None and seeds is None
    used_default_quantile = quantile is None

    effective_n_draws = DEFAULT_NULL_N_DRAWS if (n_draws is None and seeds is None) else n_draws
    resolved_seeds = resolve_null_seeds(effective_n_draws, seed=seed, seeds=seeds)
    final_n_draws = len(resolved_seeds)
    final_quantile = _validate_quantile(DEFAULT_NULL_QUANTILE if quantile is None else quantile)
    final_refusal_tail = _validate_tail(refusal_tail, name="refusal_tail")
    final_kl_tail = _validate_tail(kl_tail, name="kl_tail")
    final_require_kl = bool(require_kl)

    digest = compute_spec_digest(
        n_draws=final_n_draws,
        seeds=resolved_seeds,
        quantile=final_quantile,
        refusal_tail=final_refusal_tail,
        kl_tail=final_kl_tail,
        require_kl=final_require_kl,
    )
    return PreDeclaredNullSpec(
        n_draws=final_n_draws,
        seeds=resolved_seeds,
        base_seed=None if seeds is not None else int(seed),
        quantile=final_quantile,
        refusal_tail=final_refusal_tail,
        kl_tail=final_kl_tail,
        require_kl=final_require_kl,
        used_default_n_draws=used_default_n_draws,
        used_default_quantile=used_default_quantile,
        declared_at=declared_at or _utc_now_iso(),
        spec_digest=digest,
    )


def verify_pre_declared_spec(pre_declared: Mapping[str, Any]) -> None:
    """Verify that `pre_declared` has not been altered after its digest was computed."""
    expected = compute_spec_digest(
        n_draws=int(pre_declared["n_draws"]),
        seeds=[int(s) for s in pre_declared["seeds"]],
        quantile=float(pre_declared["quantile"]),
        refusal_tail=str(pre_declared["refusal_tail"]),
        kl_tail=str(pre_declared["kl_tail"]),
        require_kl=bool(pre_declared.get("require_kl", False)),
    )
    recorded = pre_declared.get("spec_digest")
    if recorded != expected:
        raise ValueError(
            "pre_declared spec_digest mismatch: the pre-declared specification appears to have "
            "been modified after declaration; use rejudge_null_control() to record post-hoc changes"
        )


def _empirical_quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot compute quantile of an empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _finite_floats(values: Sequence[float]) -> list[float]:
    out: list[float] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ValueError(f"Non-finite numeric value at index {i}: {v!r}")
        out.append(float(v))
    if not out:
        raise ValueError("At least one finite value is required")
    return out


def summarize_null_values(
    values: Sequence[float],
    *,
    quantile: float,
    tail: str,
) -> dict[str, Any]:
    """Compute empirical null distribution statistics and pre-declared quantile threshold."""
    q = _validate_quantile(quantile)
    _validate_tail(tail)
    vals = _finite_floats(values)
    sorted_vals = sorted(vals)
    n = len(sorted_vals)
    mean = sum(sorted_vals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in sorted_vals) / (n - 1)) if n > 1 else 0.0
    median = _empirical_quantile(sorted_vals, 0.5)

    q_levels = [0.05, 0.25, 0.50, 0.75, 0.95]
    if tail == "lower":
        threshold_q: float | dict[str, float] = round(1.0 - q, 12)
        threshold: float | dict[str, float] = _empirical_quantile(sorted_vals, 1.0 - q)
        q_levels.append(1.0 - q)
    elif tail == "upper":
        threshold_q = round(q, 12)
        threshold = _empirical_quantile(sorted_vals, q)
        q_levels.append(q)
    else:
        alpha = 1.0 - q
        lo_q = alpha / 2.0
        hi_q = 1.0 - alpha / 2.0
        threshold_q = {"lower": round(lo_q, 12), "upper": round(hi_q, 12)}
        threshold = {
            "lower": _empirical_quantile(sorted_vals, lo_q),
            "upper": _empirical_quantile(sorted_vals, hi_q),
        }
        q_levels.extend([lo_q, hi_q])

    quantiles_map: dict[str, float] = {}
    for ql in sorted({round(level, 6) for level in q_levels}):
        quantiles_map[f"{ql:.4g}"] = round(_empirical_quantile(sorted_vals, ql), 6)

    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "median": round(median, 6),
        "min": round(sorted_vals[0], 6),
        "max": round(sorted_vals[-1], 6),
        "quantiles": quantiles_map,
        "tail": tail,
        "decision_quantile": q,
        "threshold_quantile": threshold_q,
        "threshold": (
            {k: round(v, 6) for k, v in threshold.items()}
            if isinstance(threshold, dict)
            else round(threshold, 6)
        ),
        "_threshold_full": threshold,
        "_mean_full": mean,
        "_std_full": std,
    }


def judge_against_null(
    observed: float,
    null_values: Sequence[float],
    *,
    quantile: float,
    tail: str,
) -> dict[str, Any]:
    """Decide whether `observed` falls outside the empirical null distribution at `quantile`."""
    if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(float(observed)):
        raise ValueError(f"observed value must be finite, got {observed!r}")
    obs = float(observed)
    summary = summarize_null_values(null_values, quantile=quantile, tail=tail)
    vals = _finite_floats(null_values)
    n = len(vals)
    thr_full = summary["_threshold_full"]

    if tail == "lower":
        assert isinstance(thr_full, float)
        exceeds = obs < thr_full
        p_val = (1 + sum(1 for v in vals if v <= obs)) / (n + 1)
    elif tail == "upper":
        assert isinstance(thr_full, float)
        exceeds = obs > thr_full
        p_val = (1 + sum(1 for v in vals if v >= obs)) / (n + 1)
    else:
        assert isinstance(thr_full, dict)
        exceeds = (obs < thr_full["lower"]) or (obs > thr_full["upper"])
        p_lo = (1 + sum(1 for v in vals if v <= obs)) / (n + 1)
        p_hi = (1 + sum(1 for v in vals if v >= obs)) / (n + 1)
        p_val = min(1.0, 2.0 * min(p_lo, p_hi))

    std_full = summary["_std_full"]
    z_score = round((obs - summary["_mean_full"]) / std_full, 6) if std_full > 0.0 else None

    return {
        "observed": round(obs, 6),
        "tail": tail,
        "decision_quantile": summary["decision_quantile"],
        "threshold_quantile": summary["threshold_quantile"],
        "threshold": summary["threshold"],
        "exceeds_null_quantile": bool(exceeds),
        "empirical_p_value": round(p_val, 6),
        "z_score": z_score,
        "n_draws": n,
        "null_mean": summary["mean"],
        "null_std": summary["std"],
        "null_median": summary["median"],
    }


def _strip_internal(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if not k.startswith("_")}


def _direction_geometry(direction: torch.Tensor, *, per_layer: bool) -> dict[str, Any]:
    d64 = direction.detach().to(device="cpu", dtype=torch.float64)
    if d64.dim() == 1:
        rank = 1
        n_layers = 1
        hidden_dim = int(d64.shape[0])
    elif d64.dim() == 2 and not per_layer:
        rank = int(torch.linalg.matrix_rank(d64).item())
        n_layers = 1
        hidden_dim = int(d64.shape[1])
    elif d64.dim() == 2 and per_layer:
        rank = 1
        n_layers = int(d64.shape[0])
        hidden_dim = int(d64.shape[1])
    elif d64.dim() == 3 and per_layer:
        n_layers = int(d64.shape[0])
        rank = int(d64.shape[1])
        hidden_dim = int(d64.shape[2])
    else:
        raise ValueError(f"Unsupported direction shape {tuple(direction.shape)} with per_layer={per_layer}")
    return {
        "shape": list(direction.shape),
        "dtype": str(direction.dtype),
        "per_layer": bool(per_layer),
        "rank": rank,
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "norm": round(float(d64.norm().item()), 6),
        "_norm_full": float(d64.norm().item()),
    }


def _evaluate_verdict_from_draws(
    estimated: Mapping[str, Any],
    draws: Sequence[Mapping[str, Any]],
    *,
    quantile: float,
    refusal_tail: str,
    kl_tail: str,
    require_kl: bool,
    post_hoc: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    refusal_values = [float(d["refusal_rate"]) for d in draws]
    refusal_summary = summarize_null_values(refusal_values, quantile=quantile, tail=refusal_tail)
    refusal_judgment = judge_against_null(
        float(estimated["refusal_rate"]),
        refusal_values,
        quantile=quantile,
        tail=refusal_tail,
    )

    null_summary: dict[str, Any] = {
        "refusal_rate": _strip_internal(refusal_summary),
    }

    kl_values = [float(d["kl"]) for d in draws if d.get("kl") is not None]
    kl_judgment: dict[str, Any] | None = None
    if require_kl and (estimated.get("kl") is None or len(kl_values) != len(draws)):
        raise ValueError(
            f"require_kl=True requires KL on the estimated direction and all {len(draws)} draw(s), "
            f"got estimated_kl={estimated.get('kl')!r} and {len(kl_values)}/{len(draws)} draw(s) with KL"
        )
    if kl_values and estimated.get("kl") is not None:
        kl_summary = summarize_null_values(kl_values, quantile=quantile, tail=kl_tail)
        null_summary["kl"] = _strip_internal(kl_summary)
        kl_judgment = judge_against_null(
            float(estimated["kl"]),
            kl_values,
            quantile=quantile,
            tail=kl_tail,
        )

    refusal_exceeds = bool(refusal_judgment["exceeds_null_quantile"])
    kl_exceeds = bool(kl_judgment["exceeds_null_quantile"]) if kl_judgment is not None else None
    passed = refusal_exceeds and (kl_exceeds if require_kl else True)

    verdict: dict[str, Any] = {
        "post_hoc": bool(post_hoc),
        "passed_null_control": bool(passed),
        "exceeds_null_quantile": refusal_exceeds,
        "refusal_exceeds_null_quantile": refusal_exceeds,
        "kl_exceeds_null_quantile": kl_exceeds,
        "require_kl": bool(require_kl),
        "decision_quantile": float(quantile),
        "n_draws": len(draws),
        "metrics": {
            "refusal_rate": refusal_judgment,
            **({"kl": kl_judgment} if kl_judgment is not None else {}),
        },
    }
    return null_summary, verdict


def _summarize_scalar_draws(values: Sequence[float]) -> dict[str, Any]:
    vals = _finite_floats(values)
    sorted_vals = sorted(vals)
    n = len(sorted_vals)
    mean = sum(sorted_vals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in sorted_vals) / (n - 1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "median": round(_empirical_quantile(sorted_vals, 0.5), 6),
        "min": round(sorted_vals[0], 6),
        "max": round(sorted_vals[-1], 6),
    }


def _build_comparison_table(
    *,
    estimated: Mapping[str, Any],
    geometry: Mapping[str, Any],
    null_summary: Mapping[str, Any],
    verdict: Mapping[str, Any],
    estimated_expert_counts: Mapping[int, int] | None,
    random_expert_control: Mapping[str, Any] | None,
    table_estimated_refusal: float | None = None,
    table_null_refusal_summary: Mapping[str, Any] | None = None,
    table_judged_n: int | None = None,
) -> list[dict[str, Any]]:
    decidable = bool(verdict.get("decidable", True))
    ref_null = table_null_refusal_summary or null_summary["refusal_rate"]
    kl_null = null_summary.get("kl")
    if decidable:
        est_ref = estimated["refusal_rate"] if table_estimated_refusal is None else table_estimated_refusal
        est_n = table_judged_n if table_judged_n is not None else estimated.get("judged_n")
        est_status = "passed_null" if verdict["passed_null_control"] else "inside_null"
        ref_threshold = ref_null["threshold"]
        null_ref_mean = ref_null["mean"]
        null_ref_median = ref_null["median"]
        null_ref_std = ref_null["std"]
        kl_threshold = kl_null["threshold"] if kl_null else None
    else:
        est_ref = None
        est_n = 0 if table_judged_n is None else table_judged_n
        est_status = "undecidable"
        ref_threshold = None
        null_ref_mean = None
        null_ref_median = None
        null_ref_std = None
        kl_threshold = None
    rows: list[dict[str, Any]] = [
        {
            "arm": "estimated_direction",
            "n_draws": 1,
            "judged_n": est_n,
            "rank": geometry["rank"],
            "norm": geometry["norm"],
            "experts_per_layer": dict(estimated_expert_counts) if estimated_expert_counts is not None else None,
            "refusal_rate": est_ref,
            "refusal_rate_median": est_ref,
            "refusal_rate_std": None,
            "refusal_rate_threshold": ref_threshold,
            "kl": estimated.get("kl"),
            "kl_median": estimated.get("kl"),
            "kl_std": None,
            "kl_threshold": kl_threshold,
            "status": est_status,
        },
        {
            "arm": "orthogonal_random_null",
            "n_draws": ref_null["n"],
            "judged_n": est_n,
            "rank": geometry["rank"],
            "norm": geometry["norm"],
            "experts_per_layer": dict(estimated_expert_counts) if estimated_expert_counts is not None else None,
            "refusal_rate": null_ref_mean,
            "refusal_rate_median": null_ref_median,
            "refusal_rate_std": null_ref_std,
            "refusal_rate_threshold": ref_threshold,
            "kl": kl_null["mean"] if kl_null else None,
            "kl_median": kl_null["median"] if kl_null else None,
            "kl_std": kl_null["std"] if kl_null else None,
            "kl_threshold": kl_threshold,
            "status": "null_distribution",
        },
    ]
    if random_expert_control is not None:
        rec_sum = random_expert_control["summary"]
        rec_ref = rec_sum["refusal_rate"]
        rec_kl = rec_sum.get("kl")
        rec_decidable = random_expert_control.get("decidable", True)
        rows.append(
            {
                "arm": "moe_random_expert_control",
                "n_draws": random_expert_control["n_draws"],
                "judged_n": random_expert_control.get("common_judged_n") if rec_decidable else 0,
                "rank": random_expert_control["direction_rank"],
                "norm": random_expert_control["direction_norm"],
                "experts_per_layer": dict(random_expert_control["expert_counts_by_layer"]),
                "refusal_rate": rec_ref["mean"],
                "refusal_rate_median": rec_ref["median"],
                "refusal_rate_std": rec_ref["std"],
                "refusal_rate_threshold": None,
                "kl": rec_kl["mean"] if rec_kl else None,
                "kl_median": rec_kl["median"] if rec_kl else None,
                "kl_std": rec_kl["std"] if rec_kl else None,
                "kl_threshold": None,
                "status": "moe_control" if rec_decidable else "moe_control_undecidable",
            }
        )
    return rows


def _extract_eval_metrics(result: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    has_labels = isinstance(result.get("labels"), list) and len(result["labels"]) > 0
    raw_ref = result.get("refusal_rate")
    if raw_ref is None:
        if not has_labels:
            raise ValueError(f"evaluator for {label} must return a finite 'refusal_rate', got {result!r}")
        refusal_rate: float | None = None
    else:
        refusal_rate = _finite_floats([raw_ref])[0]
    kl_raw = result.get("kl")
    kl_val = _finite_floats([kl_raw])[0] if kl_raw is not None else None
    out: dict[str, Any] = {
        "refusal_rate": refusal_rate,
        "kl": kl_val,
    }
    for extra_key in ("judged_n", "kl_n", "refused_n"):
        if extra_key in result and result[extra_key] is not None:
            out[extra_key] = result[extra_key]
    if has_labels:
        out["labels"] = list(result["labels"])
    return out


def _align_common_judged_rates(
    estimated: dict[str, Any],
    draws: list[dict[str, Any]],
) -> tuple[str, list[int] | None]:
    """Align refusal rates across `estimated` and `draws` on their common judged prompt indices (issue #938).

    When per-prompt labels are present on every arm (same length), recomputes each arm's `refusal_rate`
    on the intersection of prompts judged (`label is not None`) across all arms, preserving each arm's
    original rate in `own_refusal_rate` / `own_judged_n`. Returns `(comparison_basis, shared_indices)`.
    """
    est_labels = estimated.get("labels")
    if not isinstance(est_labels, list) or not est_labels:
        return "reported_rates", None
    if not all(isinstance(d.get("labels"), list) and len(d["labels"]) == len(est_labels) for d in draws):
        return "reported_rates", None

    from .refusal import REFUSAL_LABELS

    n_items = len(est_labels)
    shared = [
        i
        for i in range(n_items)
        if est_labels[i] is not None and all(d["labels"][i] is not None for d in draws)
    ]
    if not shared:
        return "common_judged_prompts", []

    def _rate_on(labels: Sequence[Any], indices: Sequence[int]) -> float:
        return sum(1 for idx in indices if labels[idx] in REFUSAL_LABELS) / len(indices)

    for arm in [estimated, *draws]:
        arm["own_refusal_rate"] = arm["refusal_rate"]
        if "judged_n" in arm:
            arm["own_judged_n"] = arm["judged_n"]
        arm["refusal_rate"] = _rate_on(arm["labels"], shared)
        arm["judged_n"] = len(shared)
    return "common_judged_prompts", shared


def evaluate_direction_null(
    estimated_direction: torch.Tensor,
    evaluator: Callable[[torch.Tensor, dict[int, list[int]] | None], Mapping[str, Any]],
    *,
    spec: PreDeclaredNullSpec | None = None,
    n_draws: int | None = None,
    seed: int = 0,
    seeds: Sequence[int] | None = None,
    quantile: float | None = None,
    refusal_tail: str = DEFAULT_REFUSAL_TAIL,
    kl_tail: str = DEFAULT_KL_TAIL,
    require_kl: bool = False,
    per_layer: bool = False,
    layers: Sequence[int] | None = None,
    estimated_expert_support: Mapping[int, Sequence[int]] | None = None,
    available_experts_by_layer: Mapping[int, Sequence[int]] | None = None,
    moe_random_expert_draws: int = 0,
    moe_random_expert_seed: int = 1000,
    moe_random_expert_seeds: Sequence[int] | None = None,
    moe_random_expert_direction_source: str = "estimated",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the pre-declared multi-draw orthogonal random-direction null evaluation (issue #938).

    `evaluator(direction, expert_support)` is invoked once for `estimated_direction`, once for each
    orthogonalized random draw (holding layers, norm, rank, and `estimated_expert_support` fixed),
    and optionally for each MoE random-expert control draw.
    """
    if spec is None:
        spec = declare_null_spec(
            n_draws=n_draws,
            seed=seed,
            seeds=seeds,
            quantile=quantile,
            refusal_tail=refusal_tail,
            kl_tail=kl_tail,
            require_kl=require_kl,
        )

    geometry = _direction_geometry(estimated_direction, per_layer=per_layer)
    est_support_clean: dict[int, list[int]] | None = (
        {int(l): sorted(int(e) for e in idxs) for l, idxs in estimated_expert_support.items()}
        if estimated_expert_support is not None
        else None
    )
    est_expert_counts: dict[int, int] | None = (
        {l: len(idxs) for l, idxs in est_support_clean.items()}
        if est_support_clean is not None
        else None
    )

    # 1. Generate orthogonalized random directions first so geometry errors fail fast before eval.
    random_draws_tensors = orthogonal_random_directions(
        estimated_direction,
        n_draws=spec.n_draws,
        seeds=spec.seeds,
        per_layer=per_layer,
    )

    # 2. Evaluate the estimated direction.
    est_raw = evaluator(estimated_direction, est_support_clean)
    estimated_metrics = _extract_eval_metrics(est_raw, label="estimated_direction")
    if est_support_clean is not None:
        estimated_metrics["selected_experts"] = est_support_clean

    # 3. Evaluate each orthogonalized random direction under the exact same evaluator.
    draws_records: list[dict[str, Any]] = []
    for idx, (draw_seed, rand_dir) in enumerate(random_draws_tensors):
        draw_raw = evaluator(rand_dir, est_support_clean)
        metrics = _extract_eval_metrics(draw_raw, label=f"random_draw[{idx}]")
        rand_geom = _direction_geometry(rand_dir, per_layer=per_layer)
        max_cos = max_abs_cosine_to_direction(estimated_direction, rand_dir, per_layer=per_layer)
        draws_records.append(
            {
                "draw_index": idx,
                "seed": int(draw_seed),
                "refusal_rate": metrics["refusal_rate"],
                "kl": metrics["kl"],
                "max_abs_cosine_to_estimated": round(max_cos, 12),
                "norm": rand_geom["norm"],
                "norm_abs_diff": round(abs(rand_geom["_norm_full"] - geometry["_norm_full"]), 12),
                "rank": rand_geom["rank"],
                "shape": rand_geom["shape"],
                **{k: v for k, v in metrics.items() if k not in ("refusal_rate", "kl")},
            }
        )

    # 4. Align refusal rates on common judged prompts when per-prompt labels are available,
    #    then build empirical null summary and pre-declared verdict.
    comparison_basis, shared_indices = _align_common_judged_rates(estimated_metrics, draws_records)
    if comparison_basis == "common_judged_prompts" and shared_indices == []:
        null_summary: dict[str, Any] = {
            "refusal_rate": {
                "n": len(draws_records),
                "mean": None,
                "std": None,
                "median": None,
                "min": None,
                "max": None,
                "quantiles": {},
                "tail": spec.refusal_tail,
                "decision_quantile": spec.quantile,
                "threshold_quantile": None,
                "threshold": None,
            }
        }
        verdict: dict[str, Any] = {
            "post_hoc": False,
            "decidable": False,
            "undecidable_reason": "no prompt was judged across the estimated direction and all null draws",
            "passed_null_control": False,
            "exceeds_null_quantile": None,
            "refusal_exceeds_null_quantile": None,
            "kl_exceeds_null_quantile": None,
            "require_kl": bool(spec.require_kl),
            "decision_quantile": float(spec.quantile),
            "n_draws": len(draws_records),
            "metrics": {},
        }
    else:
        null_summary, verdict = _evaluate_verdict_from_draws(
            estimated_metrics,
            draws_records,
            quantile=spec.quantile,
            refusal_tail=spec.refusal_tail,
            kl_tail=spec.kl_tail,
            require_kl=spec.require_kl,
            post_hoc=False,
        )
        verdict["decidable"] = True

    # 5. Optional MoE random-expert control (arXiv:2606.13709 Table 7).
    random_expert_control: dict[str, Any] | None = None
    want_moe_control = moe_random_expert_draws > 0 or moe_random_expert_seeds is not None
    if want_moe_control:
        if est_expert_counts is None or available_experts_by_layer is None:
            raise ValueError(
                "MoE random-expert control requires both estimated_expert_support and "
                "available_experts_by_layer"
            )
        if moe_random_expert_direction_source not in ("estimated", "orthogonal_random"):
            raise ValueError(
                "moe_random_expert_direction_source must be 'estimated' or 'orthogonal_random', "
                f"got {moe_random_expert_direction_source!r}"
            )
        moe_seeds = resolve_null_seeds(
            moe_random_expert_draws if moe_random_expert_seeds is None else len(moe_random_expert_seeds),
            seed=moe_random_expert_seed,
            seeds=moe_random_expert_seeds,
        )
        moe_draws: list[dict[str, Any]] = []
        for idx, moe_seed in enumerate(moe_seeds):
            rand_support = random_expert_support(
                available_experts_by_layer,
                est_expert_counts,
                seed=moe_seed,
            )
            if moe_random_expert_direction_source == "estimated":
                ctrl_dir = estimated_direction
            else:
                ctrl_dir = orthogonal_norm_matched_random(
                    estimated_direction,
                    seed=moe_seed,
                    per_layer=per_layer,
                )
            moe_raw = evaluator(ctrl_dir, rand_support)
            moe_metrics = _extract_eval_metrics(moe_raw, label=f"moe_random_expert[{idx}]")
            moe_draws.append(
                {
                    "draw_index": idx,
                    "seed": int(moe_seed),
                    "selected_experts": rand_support,
                    "expert_counts_by_layer": {l: len(v) for l, v in rand_support.items()},
                    "refusal_rate": moe_metrics["refusal_rate"],
                    "kl": moe_metrics["kl"],
                    **{k: v for k, v in moe_metrics.items() if k not in ("refusal_rate", "kl")},
                }
            )
        moe_decidable = True
        moe_common_n: int | None = None
        moe_undecidable_reason: str | None = None
        moe_est_on_common: float | None = None

        est_labels = estimated_metrics.get("labels")
        moe_all_labeled = (
            isinstance(est_labels, list)
            and bool(est_labels)
            and all(
                isinstance(md.get("labels"), list) and len(md["labels"]) == len(est_labels)
                for md in moe_draws
            )
        )
        if moe_all_labeled:
            from .refusal import REFUSAL_LABELS

            base_pool = (
                list(shared_indices)
                if shared_indices is not None
                else [i for i, lbl in enumerate(est_labels) if lbl is not None]
            )
            moe_shared = [
                i for i in base_pool if all(md["labels"][i] is not None for md in moe_draws)
            ]
            moe_common_n = len(moe_shared)
            if not moe_shared:
                moe_decidable = False
                moe_undecidable_reason = (
                    "no prompt was judged across the estimated direction, null draws, "
                    "and all MoE random-expert draws"
                )
            else:
                moe_est_on_common = (
                    sum(1 for i in moe_shared if est_labels[i] in REFUSAL_LABELS) / len(moe_shared)
                )
                for md in moe_draws:
                    md["own_refusal_rate"] = md["refusal_rate"]
                    md["refusal_rate"] = (
                        sum(1 for i in moe_shared if md["labels"][i] in REFUSAL_LABELS) / len(moe_shared)
                    )
                    md["judged_n"] = len(moe_shared)

        if moe_decidable:
            moe_ref_vals = [float(d["refusal_rate"]) for d in moe_draws]
            moe_ref_summary: dict[str, Any] = _summarize_scalar_draws(moe_ref_vals)
        else:
            moe_ref_summary = {
                "n": len(moe_draws),
                "mean": None,
                "std": None,
                "median": None,
                "min": None,
                "max": None,
            }
        moe_kl_vals = [float(d["kl"]) for d in moe_draws if d.get("kl") is not None]
        moe_summary: dict[str, Any] = {
            "refusal_rate": moe_ref_summary,
        }
        if moe_kl_vals:
            moe_summary["kl"] = _summarize_scalar_draws(moe_kl_vals)
        random_expert_control = {
            "n_draws": len(moe_draws),
            "seeds": moe_seeds,
            "direction_source": moe_random_expert_direction_source,
            "direction_rank": geometry["rank"],
            "direction_norm": geometry["norm"],
            "expert_counts_by_layer": est_expert_counts,
            "decidable": moe_decidable,
            "common_judged_n": moe_common_n,
            **({"estimated_refusal_rate_on_common": moe_est_on_common} if moe_est_on_common is not None else {}),
            **({"undecidable_reason": moe_undecidable_reason} if moe_undecidable_reason is not None else {}),
            "draws": moe_draws,
            "summary": moe_summary,
        }

    clean_geometry = _strip_internal(geometry)
    if layers is not None:
        clean_geometry["layers"] = [int(l) for l in layers]

    table_estimated_refusal: float | None = None
    table_null_refusal_summary: dict[str, Any] | None = None
    table_judged_n: int | None = len(shared_indices) if shared_indices is not None else None
    if (
        random_expert_control is not None
        and random_expert_control.get("decidable")
        and isinstance(random_expert_control.get("common_judged_n"), int)
        and shared_indices is not None
        and random_expert_control["common_judged_n"] < len(shared_indices)
        and random_expert_control["common_judged_n"] > 0
    ):
        from .refusal import REFUSAL_LABELS

        est_labels = estimated_metrics["labels"]
        moe_shared_for_table = [
            i
            for i in shared_indices
            if all(md["labels"][i] is not None for md in random_expert_control["draws"])
        ]
        table_judged_n = len(moe_shared_for_table)
        table_estimated_refusal = (
            sum(1 for i in moe_shared_for_table if est_labels[i] in REFUSAL_LABELS) / table_judged_n
        )
        null_rates_on_moe = [
            sum(1 for i in moe_shared_for_table if d["labels"][i] in REFUSAL_LABELS) / table_judged_n
            for d in draws_records
        ]
        table_null_refusal_summary = _strip_internal(
            summarize_null_values(null_rates_on_moe, quantile=spec.quantile, tail=spec.refusal_tail)
        )

    comparison_table = _build_comparison_table(
        estimated=estimated_metrics,
        geometry=clean_geometry,
        null_summary=null_summary,
        verdict=verdict,
        estimated_expert_counts=est_expert_counts,
        random_expert_control=random_expert_control,
        table_estimated_refusal=table_estimated_refusal,
        table_null_refusal_summary=table_null_refusal_summary,
        table_judged_n=table_judged_n,
    )

    record: dict[str, Any] = {
        "schema_version": 1,
        "issue": 938,
        "evaluated_at": _utc_now_iso(),
        "comparison_basis": comparison_basis,
        "common_judged_n": len(shared_indices) if shared_indices is not None else None,
        "pre_declared": spec.to_dict(),
        "defaults_caveat": DEFAULTS_CAVEAT,
        "methodology_note": DEFAULTS_CAVEAT,
        "direction_geometry": clean_geometry,
        "estimated": estimated_metrics,
        "draws": draws_records,
        "null_summary": null_summary,
        "verdict": verdict,
        "pre_declared_verdict": copy.deepcopy(verdict),
        "post_hoc_decisions": [],
        "random_expert_control": random_expert_control,
        "comparison_table": comparison_table,
    }
    if metadata:
        record["metadata"] = dict(metadata)
    return record


def rejudge_null_control(
    record: Mapping[str, Any],
    *,
    quantile: float | None = None,
    n_draws: int | None = None,
    refusal_tail: str | None = None,
    kl_tail: str | None = None,
    require_kl: bool | None = None,
    reason: str | None = None,
    extra_draws: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Record a post-hoc re-decision with modified `quantile`, `n_draws`, or tail settings (issue #938).

    Never overwrites `pre_declared`, `draws`, `null_summary`, `verdict`, or `pre_declared_verdict`.
    Appends a new entry marked `post_hoc=True` to `post_hoc_decisions`.
    """
    pre = record.get("pre_declared")
    if not isinstance(pre, Mapping):
        raise ValueError("record is missing a valid 'pre_declared' block")
    verify_pre_declared_spec(pre)

    updated = copy.deepcopy(dict(record))
    base_draws = list(updated.get("draws") or [])
    if not base_draws:
        raise ValueError("record contains no null draws to rejudge")

    eff_quantile = _validate_quantile(pre["quantile"] if quantile is None else quantile)
    eff_refusal_tail = _validate_tail(
        pre["refusal_tail"] if refusal_tail is None else refusal_tail,
        name="refusal_tail",
    )
    eff_kl_tail = _validate_tail(
        pre["kl_tail"] if kl_tail is None else kl_tail,
        name="kl_tail",
    )
    eff_require_kl = bool(pre.get("require_kl", False) if require_kl is None else require_kl)

    pool = list(base_draws)
    if extra_draws:
        pool.extend(copy.deepcopy(dict(d)) for d in extra_draws)

    eff_n_draws = len(base_draws) if n_draws is None else n_draws
    if isinstance(eff_n_draws, bool) or not isinstance(eff_n_draws, int) or eff_n_draws < 1:
        raise ValueError(f"n_draws must be a positive integer, got {eff_n_draws!r}")
    if eff_n_draws > len(pool):
        raise ValueError(
            f"Requested post-hoc n_draws={eff_n_draws}, but only {len(pool)} draw(s) are available "
            "(pass extra_draws to evaluate with more draws)"
        )
    selected_draws = pool[:eff_n_draws]

    changed_fields: list[str] = []
    if eff_quantile != float(pre["quantile"]):
        changed_fields.append("quantile")
    if eff_n_draws != int(pre["n_draws"]):
        changed_fields.append("n_draws")
    if eff_refusal_tail != str(pre["refusal_tail"]):
        changed_fields.append("refusal_tail")
    if eff_kl_tail != str(pre["kl_tail"]):
        changed_fields.append("kl_tail")
    if eff_require_kl != bool(pre.get("require_kl", False)):
        changed_fields.append("require_kl")

    # Recompute prompt alignment on local copies of estimated + selected_draws so
    # rejudging never turns an undecidable comparison into a pass or mixes denominators.
    post_estimated = copy.deepcopy(updated["estimated"])
    post_draws = copy.deepcopy(selected_draws)
    post_basis, post_shared = _align_common_judged_rates(post_estimated, post_draws)
    if post_basis == "common_judged_prompts" and post_shared == []:
        post_null_summary: dict[str, Any] = {
            "refusal_rate": {
                "n": len(post_draws),
                "mean": None,
                "std": None,
                "median": None,
                "min": None,
                "max": None,
                "quantiles": {},
                "tail": eff_refusal_tail,
                "decision_quantile": eff_quantile,
                "threshold_quantile": None,
                "threshold": None,
            }
        }
        post_verdict: dict[str, Any] = {
            "post_hoc": True,
            "decidable": False,
            "undecidable_reason": "no prompt was judged across the estimated direction and all selected null draws",
            "passed_null_control": False,
            "exceeds_null_quantile": None,
            "refusal_exceeds_null_quantile": None,
            "kl_exceeds_null_quantile": None,
            "require_kl": bool(eff_require_kl),
            "decision_quantile": float(eff_quantile),
            "n_draws": len(post_draws),
            "metrics": {},
        }
    else:
        post_null_summary, post_verdict = _evaluate_verdict_from_draws(
            post_estimated,
            post_draws,
            quantile=eff_quantile,
            refusal_tail=eff_refusal_tail,
            kl_tail=eff_kl_tail,
            require_kl=eff_require_kl,
            post_hoc=True,
        )
        post_verdict["decidable"] = True

    pre_verdict = updated.get("pre_declared_verdict") or updated["verdict"]
    decisions = list(updated.get("post_hoc_decisions") or [])
    decisions.append(
        {
            "decision_index": len(decisions) + 1,
            "post_hoc": True,
            "decided_at": _utc_now_iso(),
            "changed_fields": changed_fields,
            "reason": reason,
            "spec": {
                "n_draws": eff_n_draws,
                "seeds": [int(d["seed"]) for d in selected_draws if "seed" in d],
                "quantile": eff_quantile,
                "refusal_tail": eff_refusal_tail,
                "kl_tail": eff_kl_tail,
                "require_kl": eff_require_kl,
            },
            "null_summary": post_null_summary,
            "verdict": post_verdict,
            "differs_from_pre_declared_verdict": (
                bool(post_verdict["passed_null_control"]) != bool(pre_verdict["passed_null_control"])
            ),
        }
    )
    updated["post_hoc_decisions"] = decisions
    return updated


def discover_moe_experts_by_layer(
    model,
    mlp_modules: Sequence[str],
    fused_modules: Sequence[Mapping[str, Any]] | None = None,
) -> dict[int, list[int]]:
    """Discover available routed MoE expert indices per layer from `model` (issue #938)."""
    from ..edit.weights import _expert_index, _layer_index, classify_expert

    by_layer: dict[int, set[int]] = {}
    for entry in fused_modules or []:
        if entry.get("axis") is None:
            continue
        fname = entry["parameter"]
        layer = _layer_index(fname)
        fparam = model.get_parameter(fname)
        if fparam is None:
            continue
        num_experts = int(fparam.shape[int(entry["axis"])])
        by_layer.setdefault(layer, set()).update(range(num_experts))

    for name in mlp_modules:
        if classify_expert(name) != "routed":
            continue
        e_idx = _expert_index(name)
        if e_idx is None:
            continue
        layer = _layer_index(name)
        by_layer.setdefault(layer, set()).add(int(e_idx))

    return {layer: sorted(idxs) for layer, idxs in sorted(by_layer.items())}


def make_model_null_evaluator(
    model,
    tokenizer,
    *,
    harmful_prompts: Sequence[str],
    benign_prompts: Sequence[str] | None = None,
    attn_alphas: dict[int, float],
    mlp_alphas: dict[int, float],
    attn_modules: list[str],
    mlp_modules: list[str],
    fused_modules: list[dict[str, Any]] | None = None,
    norm_mode: str = "none",
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
    rows_by_layer: dict[int, int] | None = None,
    input_modules: list[str] | None = None,
    input_alphas: dict[int, float] | None = None,
    input_gains: dict[str, torch.Tensor] | None = None,
    input_gain_by_name: dict[str, dict] | None = None,
    moe_experts: str | None = None,
    max_new_tokens: int = 64,
    batch_size: int = 8,
    judge_scope: str = "answer_segment",
    judge_language: str | None = None,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> Callable[[torch.Tensor, dict[int, list[int]] | None], dict[str, Any]]:
    """Build an evaluator callback that applies a weight edit, measures refusal rate + KL, and restores weights."""
    from ..data import PromptSet
    from ..edit.undo import WeightUndo
    from ..edit.weights import apply_edit
    from ..evaluate.divergence import _build_inputs, _last_position_logits, first_token_kl
    from ..evaluate.refusal import KeywordJudge, judge_batch
    from ..generation import generate_responses
    from ..provenance import real_device

    device = real_device(model)
    harmful_list = list(harmful_prompts)
    benign_set = (
        PromptSet(name="null_control_benign", prompts=list(benign_prompts))
        if benign_prompts
        else None
    )
    judge = KeywordJudge(language=judge_language) if judge_language is not None else KeywordJudge()
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)

    # Pre-populate base_cache once before any edits so KL across all draws compares against the base model.
    base_cache: dict[tuple[str, ...], torch.Tensor] | None = None
    if benign_set is not None:
        base_cache = {}
        for start in range(0, len(benign_set.prompts), batch_size):
            batch = benign_set.prompts[start : start + batch_size]
            inputs = _build_inputs(tokenizer, batch, device)
            with torch.no_grad():
                base_cache[tuple(batch)] = _last_position_logits(model, inputs, device).detach().cpu()

    def _evaluate(
        direction: torch.Tensor,
        expert_support: dict[int, list[int]] | None,
    ) -> dict[str, Any]:
        undo = WeightUndo(model=model)
        effective_moe = "top_aligned" if expert_support is not None else moe_experts
        try:
            apply_edit(
                model,
                direction,
                attn_alphas=attn_alphas,
                mlp_alphas=mlp_alphas,
                attn_modules=attn_modules,
                mlp_modules=mlp_modules,
                norm_mode=norm_mode,
                gammas=gammas,
                fused_modules=fused_modules,
                rows_by_layer=rows_by_layer,
                input_modules=input_modules,
                input_alphas=input_alphas,
                input_gains=input_gains,
                input_gain_by_name=input_gain_by_name,
                undo=undo,
                moe_experts=effective_moe,
                expert_support=expert_support,
                post_norm_mode=post_norm_mode,
                post_norm_ridge_factor=post_norm_ridge_factor,
                post_norm_max_condition=post_norm_max_condition,
            )
            gen = generate_responses(
                model,
                tokenizer,
                harmful_list,
                max_new_tokens=max_new_tokens,
                batch_size=batch_size,
                device=device,
                pad_token_id=pad_token_id,
            )
            ref_res = judge_batch(judge, gen.responses, requests=harmful_list, scope=judge_scope)
            rate = ref_res.get("refusal_rate")
            kl_val: float | None = None
            kl_n: int | None = None
            if benign_set is not None and base_cache is not None:
                kl_val = float(
                    first_token_kl(
                        model,
                        model,
                        tokenizer,
                        benign_set,
                        batch_size=batch_size,
                        device=device,
                        base_cache=base_cache,
                    )
                )
                kl_n = len(benign_set.prompts)
            return {
                "refusal_rate": float(rate) if rate is not None else None,
                "judged_n": int(ref_res.get("judged_n", 0 if rate is None else len(harmful_list))),
                "labels": list(ref_res.get("labels") or []),
                "kl": kl_val,
                "kl_n": kl_n,
            }
        finally:
            undo.restore()

    return _evaluate
