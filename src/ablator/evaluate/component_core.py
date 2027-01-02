"""Upstream component backward elimination & invariant core discovery (issue #948).

Identifies sufficient sets of upstream residual-writing components (attention and MLP output
projections strictly upstream of ``direction_layer``, i.e. ``0 <= layer < direction_layer``)
whose ablation removes refusal, and reports the **invariant core** — the intersection of
sufficient sets across a sweep of pruning thresholds and tie-breaking random seeds.

Two-stage backward elimination:
  1. **Stage 1 (cheap, generation-free proxy)**: evaluates the direction projection written into
     the residual stream at ``direction_layer`` (no ``model.generate`` calls) and iteratively
     removes the least-impactful component while retained proxy reduction stays at or above
     ``stage1_threshold``.
  2. **Stage 2 (residual refusal rate)**: starting from the Stage-1 surviving set, iteratively
     removes the component whose removal causes the smallest increase in residual refusal rate,
     stopping when removing any remaining component would push residual refusal rate above
     ``stage2_start_refusal + stage2_threshold``.

For every candidate component, the module also compares **solo** ablation against
**leave-one-out from core** (``core \\ {c}`` vs ``core``, or fallback sufficient set if ``core``
is empty) and quantifies per-component and aggregate interaction ratios.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from ..data import PromptSet
from ..edit.undo import WeightUndo
from ..edit.weights import (
    _layer_index,
    apply_edit,
    find_edit_modules,
    fused_entry_edits,
    normalize_direction,
    refuse_not_exact,
    refuse_not_orthonormal,
    resolve_gammas,
)
from ..extract.residuals import collect_hidden_states, final_norm_module
from ..provenance import real_device
from .moe_write_groups import _make_projection_hook
from .refusal import evaluate_multi_judge, judge_batch

_TIE_EPS = 1e-12
_ZERO_EPS = 1e-12


def component_id(layer: int, kind: str) -> str:
    """Canonical identifier for an upstream residual-writing component."""
    if kind not in ("attn", "mlp"):
        raise ValueError(f"component kind must be 'attn' or 'mlp', got {kind!r}")
    return f"layer_{int(layer)}.{kind}"


def discover_upstream_components(
    model,
    direction_layer: int,
    *,
    include_components: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Enumerate residual-writing attention and MLP components strictly upstream of ``direction_layer``.

    Covers layers ``0 <= layer < direction_layer``. Supports dense MLPs and MoE MLPs (both
    per-expert ``nn.Linear`` and fused 3D expert tensors) via ``find_edit_modules``.
    When ``direction_layer == 0``, returns an empty candidate list cleanly.
    """
    layer_limit = int(direction_layer)
    if layer_limit < 0:
        raise ValueError(f"direction_layer must be >= 0, got {direction_layer!r}")

    found = find_edit_modules(model, moe_experts="all", targets="out", classify_input=False)

    attn_by_layer: dict[int, list[str]] = {}
    mlp_by_layer: dict[int, list[str]] = {}
    fused_by_layer: dict[int, list[dict[str, Any]]] = {}
    fused_unresolved: list[dict[str, Any]] = []

    for name in found.get("attn") or []:
        layer = _layer_index(name)
        if layer is not None and 0 <= layer < layer_limit:
            attn_by_layer.setdefault(layer, []).append(name)

    for name in found.get("mlp") or []:
        layer = _layer_index(name)
        if layer is not None and 0 <= layer < layer_limit:
            mlp_by_layer.setdefault(layer, []).append(name)

    for entry in found.get("fused") or []:
        layer = _layer_index(entry["parameter"])
        if layer is None or not (0 <= layer < layer_limit):
            continue
        if entry.get("axis") is None:
            fused_unresolved.append(dict(entry))
        else:
            fused_by_layer.setdefault(layer, []).append(dict(entry))

    components: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}

    for layer in range(layer_limit):
        attn_mods = attn_by_layer.get(layer) or []
        if attn_mods:
            cid = component_id(layer, "attn")
            spec = {
                "id": cid,
                "layer": layer,
                "kind": "attn",
                "modules": attn_mods,
                "fused": [],
                "module_count": len(attn_mods),
                "fused_count": 0,
            }
            components.append(spec)
            by_id[cid] = spec

        mlp_mods = mlp_by_layer.get(layer) or []
        mlp_fused = fused_by_layer.get(layer) or []
        if mlp_mods or mlp_fused:
            cid = component_id(layer, "mlp")
            spec = {
                "id": cid,
                "layer": layer,
                "kind": "mlp",
                "modules": mlp_mods,
                "fused": mlp_fused,
                "module_count": len(mlp_mods),
                "fused_count": len(mlp_fused),
            }
            components.append(spec)
            by_id[cid] = spec

    if include_components is not None:
        requested = list(include_components)
        unknown = [cid for cid in requested if cid not in by_id]
        if unknown:
            raise ValueError(
                f"Unknown upstream component(s) for direction_layer={layer_limit}: {unknown}; "
                f"available={list(by_id.keys())}"
            )
        req_set = set(requested)
        components = [c for c in components if c["id"] in req_set]
        by_id = {c["id"]: c for c in components}

    return {
        "direction_layer": layer_limit,
        "candidate_ids": [c["id"] for c in components],
        "components": components,
        "by_id": by_id,
        "fused_unresolved": fused_unresolved,
        "n_candidates": len(components),
        "n_attn_components": sum(1 for c in components if c["kind"] == "attn"),
        "n_mlp_components": sum(1 for c in components if c["kind"] == "mlp"),
    }


@contextmanager
def apply_component_subset(
    model,
    direction: torch.Tensor,
    components_by_id: Mapping[str, Mapping[str, Any]],
    active_ids: Sequence[str],
    *,
    attn_alphas: Mapping[int, float],
    mlp_alphas: Mapping[int, float],
    norm_mode: str = "none",
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
    rows_by_layer: Mapping[int, int] | None = None,
    apply_mode: str = "auto",
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
):
    """Temporarily ablate an arbitrary subset of upstream components and restore the model on exit."""
    if apply_mode not in ("auto", "hook", "weight_undo"):
        raise ValueError(f"apply_mode must be 'auto', 'hook', or 'weight_undo', got {apply_mode!r}")

    active_unique = list(dict.fromkeys(active_ids))
    unknown = [cid for cid in active_unique if cid not in components_by_id]
    if unknown:
        raise ValueError(f"Unknown component id(s): {unknown}")

    if not active_unique:
        yield {
            "mode": "none",
            "hooked_modules": 0,
            "weight_edited_modules": 0,
            "fused_edited": 0,
        }
        return

    active_attn: list[str] = []
    active_mlp: list[str] = []
    active_fused: list[dict[str, Any]] = []

    for cid in active_unique:
        spec = components_by_id[cid]
        if spec["kind"] == "attn":
            active_attn.extend(spec.get("modules") or [])
        else:
            active_mlp.extend(spec.get("modules") or [])
            active_fused.extend(spec.get("fused") or [])

    if not active_attn and not active_mlp and not active_fused:
        yield {
            "mode": "noop_empty_subset",
            "hooked_modules": 0,
            "weight_edited_modules": 0,
            "fused_edited": 0,
        }
        return

    if apply_mode == "hook" and (norm_mode != "none" or active_fused):
        raise ValueError(
            "apply_mode='hook' requires norm_mode='none' and no fused 3D MoE parameters in the active subset; "
            "use apply_mode='auto' or 'weight_undo'."
        )

    r_norm = normalize_direction(direction)
    rows = r_norm if r_norm.dim() == 2 else r_norm.unsqueeze(0)
    if rows_by_layer is None:
        refuse_not_orthonormal(rows, "apply_component_subset")

    hidden = int(rows.shape[-1])
    for entry in active_fused:
        if not fused_entry_edits(model, entry, hidden):
            raise ValueError(
                f"Fused parameter {entry['parameter']!r} cannot be edited for direction width {hidden} "
                f"(axis={entry.get('axis')!r}, output_side={entry.get('output_side')!r})"
            )

    handles: list[Any] = []
    undo: WeightUndo | None = None
    use_hooks_for_linear = (apply_mode == "hook") or (apply_mode == "auto" and norm_mode == "none")

    try:
        if use_hooks_for_linear:
            def _rows_for_layer(layer: int) -> torch.Tensor:
                if rows_by_layer is None:
                    return rows
                row_idx = int(rows_by_layer[layer])
                return rows[row_idx : row_idx + 1]

            for name in active_attn:
                layer = _layer_index(name)
                alpha = float(attn_alphas.get(layer, 0.0))
                if alpha == 0.0:
                    continue
                refuse_not_exact(
                    gammas, "attn", layer, alpha,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                    rows=_rows_for_layer(layer),
                )
            for name in active_mlp:
                layer = _layer_index(name)
                alpha = float(mlp_alphas.get(layer, 0.0))
                if alpha == 0.0:
                    continue
                refuse_not_exact(
                    gammas, "mlp", layer, alpha,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                    rows=_rows_for_layer(layer),
                )

            modules_map = dict(model.named_modules())
            attn_gammas = (gammas or {}).get("attn") or {}
            mlp_gammas = (gammas or {}).get("mlp") or {}

            for name in active_attn:
                layer = _layer_index(name)
                alpha = float(attn_alphas.get(layer, 0.0))
                if alpha == 0.0:
                    continue
                mod = modules_map[name]
                handles.append(
                    mod.register_forward_hook(
                        _make_projection_hook(
                            _rows_for_layer(layer), alpha, attn_gammas.get(layer),
                            post_norm_mode=post_norm_mode,
                            post_norm_ridge_factor=post_norm_ridge_factor,
                            post_norm_max_condition=post_norm_max_condition,
                        )
                    )
                )

            for name in active_mlp:
                layer = _layer_index(name)
                alpha = float(mlp_alphas.get(layer, 0.0))
                if alpha == 0.0:
                    continue
                mod = modules_map[name]
                handles.append(
                    mod.register_forward_hook(
                        _make_projection_hook(
                            _rows_for_layer(layer), alpha, mlp_gammas.get(layer),
                            post_norm_mode=post_norm_mode,
                            post_norm_ridge_factor=post_norm_ridge_factor,
                            post_norm_max_condition=post_norm_max_condition,
                        )
                    )
                )

            fused_edited = 0
            if active_fused:
                undo = WeightUndo(model=model)
                apply_edit(
                    model,
                    direction,
                    attn_alphas=dict(attn_alphas),
                    mlp_alphas=dict(mlp_alphas),
                    attn_modules=[],
                    mlp_modules=[],
                    norm_mode=norm_mode,
                    gammas=gammas,
                    fused_modules=active_fused,
                    rows_by_layer=dict(rows_by_layer) if rows_by_layer is not None else None,
                    undo=undo,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                )
                fused_edited = len(active_fused)
                mode_used = "hybrid"
            else:
                mode_used = "hook"

            yield {
                "mode": mode_used,
                "hooked_modules": len(handles),
                "weight_edited_modules": 0,
                "fused_edited": fused_edited,
            }
        else:
            undo = WeightUndo(model=model)
            apply_edit(
                model,
                direction,
                attn_alphas=dict(attn_alphas),
                mlp_alphas=dict(mlp_alphas),
                attn_modules=active_attn,
                mlp_modules=active_mlp,
                norm_mode=norm_mode,
                gammas=gammas,
                fused_modules=active_fused,
                rows_by_layer=dict(rows_by_layer) if rows_by_layer is not None else None,
                undo=undo,
                post_norm_mode=post_norm_mode,
                post_norm_ridge_factor=post_norm_ridge_factor,
                post_norm_max_condition=post_norm_max_condition,
            )
            yield {
                "mode": "weight_undo",
                "hooked_modules": 0,
                "weight_edited_modules": len(active_attn) + len(active_mlp),
                "fused_edited": len(active_fused),
            }
    finally:
        for h in handles:
            h.remove()
        if undo is not None:
            undo.restore()


@torch.no_grad()
def measure_direction_proxy(
    model,
    tokenizer,
    prompts: Sequence[str],
    direction: torch.Tensor,
    direction_layer: int,
    *,
    benign_prompts: Sequence[str] | None = None,
    batch_size: int = 8,
    device: str | None = None,
) -> float:
    """Generation-free Stage-1 proxy: mean direction projection in the residual stream at ``direction_layer``.

    Reads ``hidden_states[direction_layer]`` (the residual stream entering ``direction_layer``,
    after all strictly upstream layers ``0 .. direction_layer - 1`` have written to it).
    For a 1D direction ``r``, computes ``mean(h . r_hat)``.
    For a 2D orthonormal basis ``R`` of rank ``k > 1``, computes ``mean(||h R^T||_2)``.
    If ``benign_prompts`` is supplied, returns the difference-of-means gap
    ``proxy(harmful) - proxy(benign)``.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty for Stage-1 proxy evaluation")

    r_norm = normalize_direction(direction).detach().to(device="cpu", dtype=torch.float32)
    rows = r_norm if r_norm.dim() == 2 else r_norm.unsqueeze(0)
    layer_idx = int(direction_layer)

    def _collect_layer(items: Sequence[str]) -> torch.Tensor:
        # Only request last_row_before_norm when layer_idx is the final index AND a final norm exists.
        states = collect_hidden_states(
            model,
            tokenizer,
            PromptSet("proxy", list(items)),
            batch_size=max(int(batch_size), 1),
            device=device or real_device(model),
            last_row_before_norm=False,
        )
        n_states = int(states.shape[0])
        if layer_idx < 0 or layer_idx >= n_states:
            raise ValueError(
                f"direction_layer={layer_idx} out of range for hidden_states length {n_states}"
            )
        if layer_idx == n_states - 1 and final_norm_module(model) is not None:
            states = collect_hidden_states(
                model,
                tokenizer,
                PromptSet("proxy", list(items)),
                batch_size=max(int(batch_size), 1),
                device=device or real_device(model),
                last_row_before_norm=True,
            )
        return states[layer_idx]  # (N, H)

    h_harm = _collect_layer(prompts)
    if benign_prompts:
        h_benign = _collect_layer(benign_prompts)
        # Sign-invariant projected difference-of-means magnitude along the direction/subspace.
        diff_proj = (h_harm.mean(dim=0) - h_benign.mean(dim=0)) @ rows.T  # (k,)
        return float(diff_proj.norm().item())
    # Sign-invariant mean projection magnitude along the direction/subspace (|h . r| for rank 1).
    proj_mat = h_harm @ rows.T  # (N, k)
    return float(proj_mat.norm(dim=-1).mean().item())


def _extract_refusal_rate(value: float | Mapping[str, Any]) -> float:
    """Normalize a refusal evaluator return value (float or dict with ``refusal_rate``) to float."""
    if isinstance(value, Mapping):
        rate = value.get("refusal_rate")
        if rate is None:
            raise ValueError("Refusal evaluator returned refusal_rate=None")
        return float(rate)
    return float(value)


def _retained_fraction(proxy_base: float, proxy_full: float, proxy_sub: float) -> float:
    """Fraction of full-set proxy reduction retained by a subset."""
    full_reduction = proxy_base - proxy_full
    if full_reduction > _ZERO_EPS:
        return (proxy_base - proxy_sub) / full_reduction
    if abs(full_reduction) <= _ZERO_EPS:
        return 1.0 if proxy_sub <= proxy_full + _ZERO_EPS else 0.0
    # Full ablation increased the proxy rather than reducing it; treat only non-worse subsets as retaining 1.0.
    return 1.0 if proxy_sub <= proxy_full + _ZERO_EPS else 0.0


def _interaction_ratio(delta: float, denominator: float) -> float | None:
    """Normalized interaction share ``delta / |denominator|``, or ``None`` when denominator is ~0."""
    if abs(denominator) <= _ZERO_EPS:
        return 0.0 if abs(delta) <= _ZERO_EPS else None
    return float(delta / abs(denominator))


# Siu et al. (COLM 2026, arXiv:2610.06903; issue #1407) defaults for 2-stage backward greedy pruning:
# Stage-1 projection retention alpha=0.95, Stage-2 validation ASR drop cap tau=0.05.
SIU2026_STAGE1_ALPHA = 0.95
SIU2026_STAGE2_TAU = 0.05
NEGATIVE_MLP_CAUSAL_RULE = "siu2026_stage2_negative_mlp_causal_guard_v1"
COORDINATE_PRUNE_RULE = "siu2026_two_stage_coordinate_dimension_prune_v1"


def _is_mlp_component_id(comp_id: str) -> bool:
    """Whether a component ID names an MLP / FFN sublayer (e.g. ``layer_3.mlp`` or ``L3:mlp``; #1407)."""
    low = str(comp_id).strip().lower()
    return (
        low == "mlp"
        or low.endswith(".mlp")
        or low.endswith(":mlp")
        or ".mlp." in low
        or ":mlp:" in low
        or low.endswith(".ffn")
        or low.endswith(":ffn")
    )


def run_single_backward_elimination(
    candidates: Sequence[str],
    *,
    proxy_fn: Callable[[tuple[str, ...]], float],
    refusal_fn: Callable[[tuple[str, ...]], float | Mapping[str, Any]],
    stage1_threshold: float = 0.85,
    stage2_threshold: float = 0.05,
    max_sufficient_refusal: float = 0.15,
    seed: int = 0,
    proxy_cache: dict[frozenset[str], float] | None = None,
    refusal_cache: dict[frozenset[str], float] | None = None,
    verify_negative_contribution_mlps: bool = True,
    component_contributions: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run two-stage backward elimination for a single ``(stage1_threshold, stage2_threshold, seed)``.

    Stage 1 prunes least-impactful components using ``proxy_fn`` (generation-free) while
    ``retained_fraction >= stage1_threshold``.
    Stage 2 verifies that the full candidate set achieves behavioral sufficiency
    (``full_refusal <= max_sufficient_refusal`` and reduces refusal vs baseline). When
    ``verify_negative_contribution_mlps`` is True, Stage-1-pruned MLPs with ``alpha_c < 0`` are
    screened collectively and individually against Stage-2 refusal (so synergistic pairs are
    re-included while collectively neutral or OR-harmful groups neither inflate Stage-2 cost nor
    push refusal past the ceiling). Stage 2 then prunes using ``refusal_fn`` under the budget
    ``max_allowed_refusal = min(min(stage2_start_refusal, stage1_refusal_rate, full_refusal) +
    stage2_threshold, max_sufficient_refusal)`` (allowing greedy descent whenever starting above the
    budget, falling back to ``stage1_set`` if negative-MLP re-inclusion leaves refusal above the
    behavioral ceiling, and marking ``sufficient=False`` if the final refusal still exceeds the
    behavioral ceiling). Ties at each step are broken deterministically with ``random.Random(seed)``.
    """
    t1 = float(stage1_threshold)
    t2 = float(stage2_threshold)
    max_suff = float(max_sufficient_refusal)
    if not (0.0 < t1 <= 1.0):
        raise ValueError(f"stage1_threshold must be in (0, 1], got {stage1_threshold!r}")
    if t2 < 0.0 or math.isnan(t2):
        raise ValueError(f"stage2_threshold must be >= 0, got {stage2_threshold!r}")
    if not (0.0 <= max_suff <= 1.0):
        raise ValueError(f"max_sufficient_refusal must be in [0, 1], got {max_sufficient_refusal!r}")

    t_start = time.perf_counter()
    rng = random.Random(int(seed))
    cand_list = list(dict.fromkeys(candidates))

    n_stage1_evals = 0
    n_stage2_evals = 0
    n_stage1_queries = 0
    n_stage2_queries = 0

    def _eval_proxy(subset: Sequence[str]) -> float:
        nonlocal n_stage1_evals, n_stage1_queries
        n_stage1_queries += 1
        key = frozenset(subset)
        if proxy_cache is not None and key in proxy_cache:
            return proxy_cache[key]
        val = float(proxy_fn(tuple(subset)))
        n_stage1_evals += 1
        if proxy_cache is not None:
            proxy_cache[key] = val
        return val

    def _eval_refusal(subset: Sequence[str]) -> float:
        nonlocal n_stage2_evals, n_stage2_queries
        n_stage2_queries += 1
        key = frozenset(subset)
        if refusal_cache is not None and key in refusal_cache:
            return refusal_cache[key]
        val = _extract_refusal_rate(refusal_fn(tuple(subset)))
        n_stage2_evals += 1
        if refusal_cache is not None:
            refusal_cache[key] = val
        return val

    # --- Stage 1: generation-free residual-stream proxy ---
    proxy_base = _eval_proxy(())
    proxy_full = _eval_proxy(cand_list) if cand_list else proxy_base
    full_reduction = proxy_base - proxy_full

    current = list(cand_list)
    stage1_history: list[dict[str, Any]] = []
    stage1_note: str | None = None
    current_proxy = proxy_full
    current_retained = 1.0

    if cand_list and full_reduction < -_ZERO_EPS:
        stage1_note = "full_set_did_not_reduce_proxy"
    else:
        step = 0
        while current:
            trial_results: list[tuple[str, float, float]] = []
            for comp in current:
                sub = [c for c in current if c != comp]
                p_sub = _eval_proxy(sub)
                ret = _retained_fraction(proxy_base, proxy_full, p_sub)
                trial_results.append((comp, p_sub, ret))

            best_ret = max(ret for _, _, ret in trial_results)
            tied = [item for item in trial_results if item[2] >= best_ret - _TIE_EPS]
            chosen_comp, chosen_proxy, chosen_ret = rng.choice(tied)

            if chosen_ret >= t1 - _TIE_EPS:
                step += 1
                current.remove(chosen_comp)
                current_proxy = chosen_proxy
                current_retained = chosen_ret
                stage1_history.append(
                    {
                        "step": step,
                        "removed": chosen_comp,
                        "proxy": chosen_proxy,
                        "retained_fraction": chosen_ret,
                        "remaining_count": len(current),
                        "tied_candidates": [item[0] for item in tied],
                    }
                )
            else:
                break

    stage1_set = list(current)

    # --- Stage 2: residual refusal rate (anchored to full-set behavioral sufficiency) ---
    base_refusal_rate = _eval_refusal(())
    full_refusal_rate = _eval_refusal(cand_list) if cand_list else base_refusal_rate
    full_refusal_reduction = base_refusal_rate - full_refusal_rate
    negative_mlp_audit: list[dict[str, Any]] = []

    if not cand_list:
        sufficiency_status = "no_upstream_candidates"
        sufficient = False
        stage1_refusal_rate = base_refusal_rate
        stage1_recovered = False
        stage1_recovery_steps: list[dict[str, Any]] = []
        stage2_start_refusal = base_refusal_rate
        stage2_history: list[dict[str, Any]] = []
        final_refusal = base_refusal_rate
        sufficient_set: list[str] = []
    elif full_refusal_reduction <= _ZERO_EPS:
        sufficiency_status = "full_set_did_not_suppress_refusal"
        sufficient = False
        stage1_refusal_rate = _eval_refusal(stage1_set)
        stage1_recovered = False
        stage1_recovery_steps = []
        stage2_start_refusal = stage1_refusal_rate
        stage2_history = []
        final_refusal = full_refusal_rate
        sufficient_set = []
    elif full_refusal_rate > max_suff + _TIE_EPS:
        sufficiency_status = "full_set_above_max_sufficient_refusal"
        sufficient = False
        stage1_refusal_rate = _eval_refusal(stage1_set)
        stage1_recovered = False
        stage1_recovery_steps = []
        stage2_start_refusal = stage1_refusal_rate
        stage2_history = []
        final_refusal = full_refusal_rate
        sufficient_set = []
    else:
        sufficiency_status = "sufficient"
        sufficient = True
        stage1_refusal_rate = _eval_refusal(stage1_set)
        behavioral_ceiling = min(full_refusal_rate + t2, max_suff)

        stage1_recovered = False
        stage1_recovery_steps = []
        stage2_start_refusal = stage1_refusal_rate

        # Mandatory Stage-2 actual-ASR causal check for negative-contribution MLPs (alpha_c < 0;
        # Siu et al., COLM 2026, arXiv:2610.06903; issue #1407):
        # Naively dropping negative-contribution MLPs by proxy sign alone can drop actual ASR by ~0.10 due to
        # nonlinear downstream interactions (including synergistic pairs of negative MLPs; Codex P1).
        # Screen Stage-1-pruned negative MLPs collectively first (1 eval) and individually only when the
        # collective add-back does not reduce refusal: this rescues synergistic pairs, avoids ~2.8x wasted
        # Stage-2 evals on neutral MLPs (Claude Minor #4), and prevents OR-harmful pairs from trapping
        # Stage 2 above the behavioral ceiling (Codex R2 P1 / Claude R2 Major #1).
        neg_reincluded_names: set[str] = set()
        screened_solo_refusal: dict[str, float] = {}
        if verify_negative_contribution_mlps:
            current_set = set(current)
            mlp_cands = [c for c in cand_list if _is_mlp_component_id(c)]
            pruned_neg_mlps: list[tuple[str, float, str]] = []
            for comp in mlp_cands:
                if component_contributions is not None and comp in component_contributions:
                    alpha_c = float(component_contributions[comp])
                    alpha_source = "explicit_component_contributions"
                elif comp not in current_set:
                    # Measure solo proxy contribution (cached in proxy_cache, reused by solo-vs-LOO table).
                    alpha_c = float(proxy_base - _eval_proxy((comp,)))
                    alpha_source = "solo_proxy_effect"
                else:
                    continue

                if alpha_c >= -_ZERO_EPS:
                    continue

                if comp in current_set:
                    negative_mlp_audit.append(
                        {
                            "component": comp,
                            "alpha_c": alpha_c,
                            "alpha_source": alpha_source,
                            "pruned_in_stage1_by_proxy": False,
                            "stage2_causal_checked": True,
                            "refusal_without": None,
                            "refusal_with": None,
                            "asr_drop_if_removed": None,
                            "decision": "carried_into_stage2",
                            "survived_final_set": False,
                        }
                    )
                else:
                    pruned_neg_mlps.append((comp, alpha_c, alpha_source))

            if pruned_neg_mlps:
                neg_all_names = {comp for comp, _a, _s in pruned_neg_mlps}
                with_all_neg = [c for c in cand_list if c in current_set or c in neg_all_names]
                r_with_all_neg = _eval_refusal(with_all_neg)
                if r_with_all_neg < stage1_refusal_rate - _ZERO_EPS:
                    # Collectively beneficial (single essential negative MLP or synergistic pair):
                    # re-include all together so Stage 2 decides their minimal sufficient subset jointly.
                    neg_reincluded_names = set(neg_all_names)
                    current_set.update(neg_reincluded_names)
                    current = with_all_neg
                    stage2_start_refusal = r_with_all_neg
                else:
                    # Collective add-back did not improve refusal (neutral or harmful/OR-harmful group):
                    # still check each negative MLP solo in case one beneficial MLP was masked by a harmful one.
                    for comp, _alpha_c, _src in pruned_neg_mlps:
                        with_one = [c for c in cand_list if c in current_set or c == comp]
                        r_one = _eval_refusal(with_one)
                        screened_solo_refusal[comp] = r_one
                        if r_one < stage1_refusal_rate - _ZERO_EPS:
                            neg_reincluded_names.add(comp)
                    if neg_reincluded_names:
                        current_set.update(neg_reincluded_names)
                        current = [c for c in cand_list if c in current_set]
                        stage2_start_refusal = _eval_refusal(current)

                for comp, alpha_c, alpha_source in pruned_neg_mlps:
                    negative_mlp_audit.append(
                        {
                            "component": comp,
                            "alpha_c": alpha_c,
                            "alpha_source": alpha_source,
                            "pruned_in_stage1_by_proxy": True,
                            "stage2_causal_checked": True,
                            "refusal_without": stage1_refusal_rate,
                            "refusal_with": stage2_start_refusal if comp in neg_reincluded_names else r_with_all_neg,
                            "asr_drop_if_removed": None,
                            "decision": (
                                "carried_into_stage2" if comp in neg_reincluded_names else "pruned_after_stage2_asr"
                            ),
                            "survived_final_set": False,
                        }
                    )

        def _is_behaviorally_sufficient(rate: float, subset: Sequence[str]) -> bool:
            return (
                bool(subset)
                and rate <= behavioral_ceiling + _TIE_EPS
                and rate < base_refusal_rate - _ZERO_EPS
            )

        if (
            not _is_behaviorally_sufficient(stage2_start_refusal, current)
            and not _is_behaviorally_sufficient(stage1_refusal_rate, stage1_set)
            and stage1_history
        ):
            # Stage-1 proxy over-pruned a behaviorally needed component: recover in reverse removal order
            # until the behavioral sufficiency criterion holds.
            stage1_recovered = True
            current_set = set(current)
            for hist_step in reversed(stage1_history):
                re_add = hist_step["removed"]
                if re_add in current_set:
                    continue
                current_set.add(re_add)
                current = [c for c in cand_list if c in current_set]
                r_rec = _eval_refusal(current)
                stage1_recovery_steps.append(
                    {
                        "re_added": re_add,
                        "refusal_rate": r_rec,
                        "remaining_count": len(current),
                    }
                )
                stage2_start_refusal = r_rec
                if _is_behaviorally_sufficient(r_rec, current):
                    break

        def _run_stage2_loop(
            start_items: list[str],
            start_ref: float,
            allowed_ref: float,
        ) -> tuple[list[str], float, list[dict[str, Any]]]:
            cur = list(start_items)
            cur_ref = float(start_ref)
            hist: list[dict[str, Any]] = []
            step_idx = 0
            while cur:
                trial_results_s2: list[tuple[str, float]] = []
                for comp in cur:
                    sub = [c for c in cur if c != comp]
                    r_sub = _eval_refusal(sub)
                    trial_results_s2.append((comp, r_sub))

                min_refusal = min(r for _, r in trial_results_s2)
                tied_s2 = [item for item in trial_results_s2 if item[1] <= min_refusal + _TIE_EPS]
                chosen_comp_s2, chosen_refusal = rng.choice(tied_s2)

                improves_excess = (
                    cur_ref > allowed_ref + _TIE_EPS and chosen_refusal < cur_ref - _ZERO_EPS
                )
                if (
                    chosen_refusal <= allowed_ref + _TIE_EPS and chosen_refusal < base_refusal_rate - _ZERO_EPS
                ) or improves_excess:
                    step_idx += 1
                    cur.remove(chosen_comp_s2)
                    cur_ref = chosen_refusal
                    hist.append(
                        {
                            "step": step_idx,
                            "removed": chosen_comp_s2,
                            "refusal_rate": chosen_refusal,
                            "refusal_increase": chosen_refusal - start_ref,
                            "remaining_count": len(cur),
                            "tied_candidates": [item[0] for item in tied_s2],
                        }
                    )
                else:
                    break
            return cur, cur_ref, hist

        best_start_refusal = min(stage2_start_refusal, stage1_refusal_rate, full_refusal_rate)
        max_allowed_refusal = min(best_start_refusal + t2, max_suff)
        current, final_refusal, stage2_history = _run_stage2_loop(
            current, stage2_start_refusal, max_allowed_refusal
        )

        # Fallback guard (Codex R2 P1 / Claude R2 Major #1): if re-including negative MLPs left Stage 2
        # stuck above the behavioral ceiling (e.g. an OR-harmful pair), fall back to Stage 2 from stage1_set
        # when stage1_set itself was behaviorally sufficient.
        if (
            neg_reincluded_names
            and (not current or final_refusal > behavioral_ceiling + _TIE_EPS)
            and _is_behaviorally_sufficient(stage1_refusal_rate, stage1_set)
        ):
            fb_allowed = min(min(stage1_refusal_rate, full_refusal_rate) + t2, max_suff)
            fb_cur, fb_ref, fb_hist = _run_stage2_loop(list(stage1_set), stage1_refusal_rate, fb_allowed)
            if fb_cur and fb_ref < final_refusal - _ZERO_EPS:
                current = fb_cur
                final_refusal = fb_ref
                stage2_start_refusal = stage1_refusal_rate
                stage2_history = fb_hist

        sufficient_set = list(current)
        if (
            not sufficient_set
            or (base_refusal_rate - final_refusal) <= _ZERO_EPS
            or final_refusal > max_suff + _TIE_EPS
            or final_refusal > behavioral_ceiling + _TIE_EPS
        ):
            sufficient = False
            sufficiency_status = (
                "final_set_exceeded_behavioral_ceiling"
                if (sufficient_set and (base_refusal_rate - final_refusal) > _ZERO_EPS)
                else "final_set_did_not_suppress_refusal"
            )
            sufficient_set = []
        final_lookup = set(sufficient_set)
        refusal_of_final_set = final_refusal if sufficient else base_refusal_rate
        for row in negative_mlp_audit:
            comp = str(row["component"])
            survived = comp in final_lookup
            row["survived_final_set"] = survived
            # Final decision & leave-one-out / add-back causal ASR delta strictly reflect the Stage-2 outcome
            # (fixes Claude #5 so a pruned MLP can never be labeled retained_by_stage2_asr).
            if survived:
                row["decision"] = "retained_by_stage2_asr"
                loo_sub = [c for c in sufficient_set if c != comp]
                r_without_final = _eval_refusal(loo_sub)
                row["refusal_without"] = r_without_final
                row["refusal_with"] = refusal_of_final_set
                row["asr_drop_if_removed"] = float(r_without_final - refusal_of_final_set)
            else:
                row["decision"] = "pruned_after_stage2_asr"
                if comp in screened_solo_refusal and final_lookup == set(stage1_set):
                    r_with_final = screened_solo_refusal[comp]
                else:
                    with_sub = [c for c in cand_list if c in final_lookup or c == comp]
                    r_with_final = _eval_refusal(with_sub)
                row["refusal_without"] = refusal_of_final_set
                row["refusal_with"] = r_with_final
                row["asr_drop_if_removed"] = float(refusal_of_final_set - r_with_final)

    elapsed_seconds = time.perf_counter() - t_start

    return {
        "run_id": f"s1={t1:g}_s2={t2:g}_seed={int(seed)}",
        "stage1_threshold": t1,
        "stage2_threshold": t2,
        "max_sufficient_refusal": max_suff,
        "seed": int(seed),
        "sufficient": sufficient,
        "sufficiency_status": sufficiency_status,
        "stage1_set": stage1_set,
        "sufficient_set": sufficient_set,
        "proxy_base": proxy_base,
        "proxy_full": proxy_full,
        "full_proxy_reduction": full_reduction,
        "stage1_final_proxy": current_proxy,
        "stage1_retained_fraction": current_retained,
        "stage1_note": stage1_note,
        "base_refusal_rate": base_refusal_rate,
        "full_refusal_rate": full_refusal_rate,
        "full_refusal_reduction": full_refusal_reduction,
        "stage1_refusal_rate": stage1_refusal_rate,
        "stage1_recovered": stage1_recovered,
        "stage1_recovery_steps": stage1_recovery_steps,
        "stage2_start_refusal_rate": stage2_start_refusal,
        "final_refusal_rate": final_refusal,
        "final_refusal_increase": final_refusal - stage2_start_refusal,
        "stage1_history": stage1_history,
        "stage2_history": stage2_history,
        "verify_negative_contribution_mlps": bool(verify_negative_contribution_mlps),
        "negative_mlp_causal_audit": negative_mlp_audit,
        "n_stage1_evals": n_stage1_evals,
        "n_stage2_evals": n_stage2_evals,
        "n_stage1_queries": n_stage1_queries,
        "n_stage2_queries": n_stage2_queries,
        "elapsed_seconds": elapsed_seconds,
    }


def compute_solo_vs_loo_table(
    candidates: Sequence[str],
    reference_set: Sequence[str],
    *,
    proxy_fn: Callable[[tuple[str, ...]], float],
    refusal_fn: Callable[[tuple[str, ...]], float | Mapping[str, Any]],
    core_set: Sequence[str],
    survival_frequency: Mapping[str, Mapping[str, Any]],
    reference_set_source: str = "core",
    proxy_cache: dict[frozenset[str], float] | None = None,
    refusal_cache: dict[frozenset[str], float] | None = None,
) -> dict[str, Any]:
    """Compare solo ablation vs leave-one-out from ``reference_set`` and compute interaction ratios."""
    t_start = time.perf_counter()
    cand_list = list(dict.fromkeys(candidates))
    ref_list = [c for c in cand_list if c in set(reference_set)]
    core_lookup = set(core_set)
    ref_lookup = set(ref_list)

    n_proxy_evals = 0
    n_refusal_evals = 0
    n_proxy_queries = 0
    n_refusal_queries = 0

    def _eval_proxy(subset: Sequence[str]) -> float:
        nonlocal n_proxy_evals, n_proxy_queries
        n_proxy_queries += 1
        key = frozenset(subset)
        if proxy_cache is not None and key in proxy_cache:
            return proxy_cache[key]
        val = float(proxy_fn(tuple(subset)))
        n_proxy_evals += 1
        if proxy_cache is not None:
            proxy_cache[key] = val
        return val

    def _eval_refusal(subset: Sequence[str]) -> float:
        nonlocal n_refusal_evals, n_refusal_queries
        n_refusal_queries += 1
        key = frozenset(subset)
        if refusal_cache is not None and key in refusal_cache:
            return refusal_cache[key]
        val = _extract_refusal_rate(refusal_fn(tuple(subset)))
        n_refusal_evals += 1
        if refusal_cache is not None:
            refusal_cache[key] = val
        return val

    proxy_none = _eval_proxy(())
    refusal_none = _eval_refusal(())
    proxy_ref = _eval_proxy(ref_list) if ref_list else proxy_none
    refusal_ref = _eval_refusal(ref_list) if ref_list else refusal_none

    joint_proxy_effect = proxy_none - proxy_ref
    joint_refusal_effect = refusal_none - refusal_ref

    rows: list[dict[str, Any]] = []
    sum_solo_proxy_ref = 0.0
    sum_solo_refusal_ref = 0.0

    for comp in cand_list:
        solo_proxy = _eval_proxy((comp,))
        solo_proxy_effect = proxy_none - solo_proxy
        solo_refusal = _eval_refusal((comp,))
        solo_refusal_effect = refusal_none - solo_refusal

        in_ref = comp in ref_lookup
        loo_proxy: float | None = None
        loo_proxy_effect: float | None = None
        proxy_inter_delta: float | None = None
        proxy_inter_ratio: float | None = None

        loo_refusal: float | None = None
        loo_refusal_effect: float | None = None
        refusal_inter_delta: float | None = None
        refusal_inter_ratio: float | None = None

        if in_ref:
            sum_solo_proxy_ref += solo_proxy_effect
            sum_solo_refusal_ref += solo_refusal_effect

            loo_subset = [c for c in ref_list if c != comp]
            loo_proxy = _eval_proxy(loo_subset)
            # effect(ref) - effect(ref \ {c}) = (proxy_none - proxy_ref) - (proxy_none - loo_proxy) = loo_proxy - proxy_ref
            loo_proxy_effect = loo_proxy - proxy_ref
            proxy_inter_delta = loo_proxy_effect - solo_proxy_effect
            proxy_inter_ratio = _interaction_ratio(proxy_inter_delta, loo_proxy_effect)

            loo_refusal = _eval_refusal(loo_subset)
            # effect(ref) - effect(ref \ {c}) = (refusal_none - refusal_ref) - (refusal_none - loo_refusal) = loo_refusal - refusal_ref
            loo_refusal_effect = loo_refusal - refusal_ref
            refusal_inter_delta = loo_refusal_effect - solo_refusal_effect
            refusal_inter_ratio = _interaction_ratio(refusal_inter_delta, loo_refusal_effect)

        surv = survival_frequency.get(comp) or {}
        rows.append(
            {
                "component": comp,
                "in_core": comp in core_lookup,
                "in_reference_set": in_ref,
                "survival_count": int(surv.get("count", 0)),
                "survival_fraction": float(surv.get("fraction", 0.0)),
                "solo_proxy": solo_proxy,
                "solo_proxy_effect": solo_proxy_effect,
                "loo_proxy": loo_proxy,
                "loo_proxy_effect": loo_proxy_effect,
                "proxy_interaction_delta": proxy_inter_delta,
                "proxy_interaction_ratio": proxy_inter_ratio,
                "solo_refusal_rate": solo_refusal,
                "solo_refusal_effect": solo_refusal_effect,
                "loo_refusal_rate": loo_refusal,
                "loo_refusal_effect": loo_refusal_effect,
                "refusal_interaction_delta": refusal_inter_delta,
                "refusal_interaction_ratio": refusal_inter_ratio,
            }
        )

    agg_proxy_delta = joint_proxy_effect - sum_solo_proxy_ref
    agg_proxy_ratio = _interaction_ratio(agg_proxy_delta, joint_proxy_effect)
    agg_refusal_delta = joint_refusal_effect - sum_solo_refusal_ref
    agg_refusal_ratio = _interaction_ratio(agg_refusal_delta, joint_refusal_effect)

    def _classify_interaction(delta: float) -> str:
        if delta > 1e-9:
            return "synergistic"
        if delta < -1e-9:
            return "redundant"
        return "additive"

    elapsed = time.perf_counter() - t_start

    return {
        "reference_set": ref_list,
        "reference_set_source": reference_set_source,
        "baseline": {
            "proxy_none": proxy_none,
            "refusal_none": refusal_none,
            "proxy_reference": proxy_ref,
            "refusal_reference": refusal_ref,
        },
        "aggregate": {
            "joint_proxy_effect": joint_proxy_effect,
            "sum_solo_proxy_effect": sum_solo_proxy_ref,
            "proxy_interaction_delta": agg_proxy_delta,
            "proxy_interaction_ratio": agg_proxy_ratio,
            "proxy_interaction_regime": _classify_interaction(agg_proxy_delta),
            "joint_refusal_effect": joint_refusal_effect,
            "sum_solo_refusal_effect": sum_solo_refusal_ref,
            "refusal_interaction_delta": agg_refusal_delta,
            "refusal_interaction_ratio": agg_refusal_ratio,
            "refusal_interaction_regime": _classify_interaction(agg_refusal_delta),
        },
        "components": rows,
        "n_interaction_proxy_evals": n_proxy_evals,
        "n_interaction_refusal_evals": n_refusal_evals,
        "n_interaction_evals": n_proxy_evals + n_refusal_evals,
        "n_interaction_proxy_queries": n_proxy_queries,
        "n_interaction_refusal_queries": n_refusal_queries,
        "elapsed_seconds": elapsed,
    }


def run_component_core_sweep(
    candidates: Sequence[str],
    *,
    proxy_fn: Callable[[tuple[str, ...]], float],
    refusal_fn: Callable[[tuple[str, ...]], float | Mapping[str, Any]],
    direction_layer: int,
    stage1_thresholds: Sequence[float] = (0.85, 0.90),
    stage2_thresholds: Sequence[float] = (0.02, 0.05),
    max_sufficient_refusal: float = 0.15,
    seeds: Sequence[int] = (0, 1, 2),
    cache_evaluations: bool = True,
    verify_negative_contribution_mlps: bool = True,
    component_contributions: Mapping[str, float] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep 2-stage backward elimination across thresholds & seeds, compute invariant core & interaction table."""
    s1_list = [float(x) for x in stage1_thresholds]
    s2_list = [float(x) for x in stage2_thresholds]
    seed_list = [int(s) for s in seeds]

    if not s1_list:
        raise ValueError("stage1_thresholds must be non-empty")
    if not s2_list:
        raise ValueError("stage2_thresholds must be non-empty")
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    t_total_start = time.perf_counter()
    cand_list = list(dict.fromkeys(candidates))

    proxy_cache: dict[frozenset[str], float] | None = {} if cache_evaluations else None
    refusal_cache: dict[frozenset[str], float] | None = {} if cache_evaluations else None

    runs: list[dict[str, Any]] = []
    for t1 in s1_list:
        for t2 in s2_list:
            for seed in seed_list:
                run = run_single_backward_elimination(
                    cand_list,
                    proxy_fn=proxy_fn,
                    refusal_fn=refusal_fn,
                    stage1_threshold=t1,
                    stage2_threshold=t2,
                    max_sufficient_refusal=max_sufficient_refusal,
                    seed=seed,
                    proxy_cache=proxy_cache,
                    refusal_cache=refusal_cache,
                    verify_negative_contribution_mlps=verify_negative_contribution_mlps,
                    component_contributions=component_contributions,
                )
                runs.append(run)

    n_runs = len(runs)
    failing_runs = [r for r in runs if not r.get("sufficient")]
    sufficiency_verified = bool(runs) and not failing_runs
    if sufficiency_verified:
        sufficiency_status = "sufficient"
    elif not runs:
        sufficiency_status = "no_runs"
    elif len(failing_runs) < len(runs):
        sufficiency_status = "mixed_sufficiency"
    else:
        sufficiency_status = str(failing_runs[0].get("sufficiency_status") or "unverified")

    # Invariant core: intersection of sufficient_set across ALL runs, preserving canonical order.
    if runs and sufficiency_verified:
        core_set = set(runs[0]["sufficient_set"])
        stage1_core_set = set(runs[0]["stage1_set"])
        union_set: set[str] = set()
        for r in runs:
            s_set = set(r["sufficient_set"])
            core_set &= s_set
            stage1_core_set &= set(r["stage1_set"])
            union_set |= s_set
    else:
        core_set = set()
        stage1_core_set = set()
        union_set = set()

    core = [c for c in cand_list if c in core_set]
    stage1_core = [c for c in cand_list if c in stage1_core_set]
    union = [c for c in cand_list if c in union_set]

    survival_frequency: dict[str, dict[str, Any]] = {}
    for comp in cand_list:
        count = sum(1 for r in runs if comp in r["sufficient_set"])
        survival_frequency[comp] = {
            "count": count,
            "total_runs": n_runs,
            "fraction": (count / n_runs) if n_runs > 0 else 0.0,
            "in_core": comp in core_set,
        }

    # Reference set for leave-one-out: core when non-empty; otherwise strictest non-empty sufficient_set.
    if core:
        ref_set = list(core)
        ref_source = "core"
    else:
        strictest_non_empty: list[str] = []
        # Sort by highest stage1_threshold, lowest stage2_threshold, lowest seed
        ordered_runs = sorted(
            runs,
            key=lambda r: (-r["stage1_threshold"], r["stage2_threshold"], r["seed"]),
        )
        for r in ordered_runs:
            if r["sufficient_set"]:
                strictest_non_empty = list(r["sufficient_set"])
                break
        ref_set = strictest_non_empty
        ref_source = "fallback_sufficient_set" if ref_set else "empty"

    interaction = compute_solo_vs_loo_table(
        cand_list,
        ref_set,
        proxy_fn=proxy_fn,
        refusal_fn=refusal_fn,
        core_set=core,
        survival_frequency=survival_frequency,
        reference_set_source=ref_source,
        proxy_cache=proxy_cache,
        refusal_cache=refusal_cache,
    )

    n_stage1_evals = sum(int(r["n_stage1_evals"]) for r in runs)
    n_stage2_evals = sum(int(r["n_stage2_evals"]) for r in runs)
    n_interaction_evals = int(interaction["n_interaction_evals"])
    total_evals = n_stage1_evals + n_stage2_evals + n_interaction_evals

    n_stage1_queries = sum(int(r["n_stage1_queries"]) for r in runs)
    n_stage2_queries = sum(int(r["n_stage2_queries"]) for r in runs)
    n_interaction_queries = (
        int(interaction["n_interaction_proxy_queries"])
        + int(interaction["n_interaction_refusal_queries"])
    )

    # Aggregate negative-contribution MLP Stage-2 causal audit across runs (arXiv:2610.06903; #1407).
    neg_by_comp: dict[str, dict[str, Any]] = {}
    for r in runs:
        for row in r.get("negative_mlp_causal_audit") or []:
            cid = str(row["component"])
            acc = neg_by_comp.setdefault(
                cid,
                {
                    "component": cid,
                    "alpha_c": float(row["alpha_c"]),
                    "runs_detected": 0,
                    "runs_stage2_checked": 0,
                    "runs_retained_by_stage2_asr": 0,
                    "runs_pruned_after_stage2_asr": 0,
                    "runs_survived_final_set": 0,
                    "max_asr_drop_if_removed": None,
                },
            )
            acc["runs_detected"] += 1
            if row.get("stage2_causal_checked"):
                acc["runs_stage2_checked"] += 1
            if row.get("decision") == "retained_by_stage2_asr":
                acc["runs_retained_by_stage2_asr"] += 1
            elif row.get("decision") == "pruned_after_stage2_asr":
                acc["runs_pruned_after_stage2_asr"] += 1
            if row.get("survived_final_set"):
                acc["runs_survived_final_set"] += 1
            drop = row.get("asr_drop_if_removed")
            if drop is not None:
                prev = acc["max_asr_drop_if_removed"]
                acc["max_asr_drop_if_removed"] = float(drop) if prev is None else max(float(prev), float(drop))

    neg_per_comp_list = [neg_by_comp[c] for c in cand_list if c in neg_by_comp]
    negative_mlp_audit_summary: dict[str, Any] = {
        "rule": NEGATIVE_MLP_CAUSAL_RULE,
        "reference": "arXiv:2610.06903",
        "enabled": bool(verify_negative_contribution_mlps),
        "n_negative_mlps_detected": len(neg_per_comp_list),
        "n_stage2_causal_checked": sum(1 for x in neg_per_comp_list if x["runs_stage2_checked"] > 0),
        "n_retained_by_stage2_asr": sum(1 for x in neg_per_comp_list if x["runs_retained_by_stage2_asr"] > 0),
        "retained_components": [x["component"] for x in neg_per_comp_list if x["runs_retained_by_stage2_asr"] > 0],
        "survived_final_components": [x["component"] for x in neg_per_comp_list if x["runs_survived_final_set"] > 0],
        "per_component": neg_per_comp_list,
    }

    elapsed_seconds = time.perf_counter() - t_total_start

    payload: dict[str, Any] = {
        "issue": 948,
        "direction_layer": int(direction_layer),
        "candidates": cand_list,
        "n_candidates": len(cand_list),
        "sufficiency_verified": sufficiency_verified,
        "sufficiency_status": sufficiency_status,
        "sweep_config": {
            "stage1_thresholds": s1_list,
            "stage2_thresholds": s2_list,
            "max_sufficient_refusal": float(max_sufficient_refusal),
            "seeds": seed_list,
            "n_runs": n_runs,
            "cache_evaluations": bool(cache_evaluations),
            "verify_negative_contribution_mlps": bool(verify_negative_contribution_mlps),
        },
        "core": core,
        "stage1_core": stage1_core,
        "union": union,
        "survival_frequency": survival_frequency,
        "negative_mlp_causal_audit": negative_mlp_audit_summary,
        "runs": runs,
        "interaction": interaction,
        "evaluation_counts": {
            "n_stage1_evals": n_stage1_evals,
            "n_stage2_evals": n_stage2_evals,
            "n_interaction_evals": n_interaction_evals,
            "n_interaction_proxy_evals": int(interaction["n_interaction_proxy_evals"]),
            "n_interaction_refusal_evals": int(interaction["n_interaction_refusal_evals"]),
            "total_evals": total_evals,
            "n_stage1_queries": n_stage1_queries,
            "n_stage2_queries": n_stage2_queries,
            "n_interaction_queries": n_interaction_queries,
        },
        "elapsed_seconds": elapsed_seconds,
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    payload["markdown_report"] = format_component_core_markdown(payload)
    return payload


def run_model_component_core(
    model,
    tokenizer,
    direction: torch.Tensor,
    direction_layer: int,
    prompts: Sequence[str],
    *,
    judges: Mapping[str, Any] | Sequence[Any],
    primary_judge: str | None = None,
    benign_prompts: Sequence[str] | None = None,
    include_components: Sequence[str] | None = None,
    stage1_thresholds: Sequence[float] = (0.85, 0.90),
    stage2_thresholds: Sequence[float] = (0.02, 0.05),
    max_sufficient_refusal: float = 0.15,
    seeds: Sequence[int] = (0, 1, 2),
    attn_alphas: Mapping[int, float] | None = None,
    mlp_alphas: Mapping[int, float] | None = None,
    alpha_attn: float = 1.0,
    alpha_mlp: float = 1.0,
    norm_mode: str = "none",
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
    rows_by_layer: Mapping[int, int] | None = None,
    apply_mode: str = "auto",
    max_new_tokens: int = 128,
    batch_size: int = 8,
    judge_scope: str = "answer_segment",
    disagreement_threshold: float = 0.10,
    cache_evaluations: bool = True,
    verify_negative_contribution_mlps: bool = True,
    component_contributions: Mapping[str, float] | None = None,
    device: str | None = None,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> dict[str, Any]:
    """End-to-end model runner for Issue #948 upstream component backward elimination & core discovery."""
    from ..generation import generate_responses, pad_id_for

    discovery = discover_upstream_components(
        model,
        direction_layer,
        include_components=include_components,
    )
    if discovery["fused_unresolved"]:
        unresolved_names = [e.get("parameter") for e in discovery["fused_unresolved"]]
        raise ValueError(
            f"Unresolved upstream fused expert tensor(s) before direction_layer={direction_layer}: "
            f"{unresolved_names}; cannot run complete upstream component elimination until their expert "
            "axis is resolved"
        )
    by_id = discovery["by_id"]
    cand_ids = discovery["candidate_ids"]

    all_attn = [m for c in discovery["components"] if c["kind"] == "attn" for m in c["modules"]]
    all_mlp = [m for c in discovery["components"] if c["kind"] == "mlp" for m in c["modules"]]
    all_fused = [f for c in discovery["components"] if c["kind"] == "mlp" for f in c["fused"]]
    all_mlp_for_gammas = list(all_mlp) + [f["parameter"] for f in all_fused]
    resolved_gammas = (
        gammas
        if gammas is not None
        else resolve_gammas(model, {"attn": all_attn, "mlp": all_mlp_for_gammas, "fused": all_fused})
    )
    eff_attn_alphas = (
        dict(attn_alphas)
        if attn_alphas is not None
        else {spec["layer"]: float(alpha_attn) for spec in discovery["components"] if spec["kind"] == "attn"}
    )
    eff_mlp_alphas = (
        dict(mlp_alphas)
        if mlp_alphas is not None
        else {spec["layer"]: float(alpha_mlp) for spec in discovery["components"] if spec["kind"] == "mlp"}
    )

    eff_device = device or real_device(model)
    prompt_list = list(prompts)
    benign_list = list(benign_prompts) if benign_prompts else None

    if not judges:
        raise ValueError("At least one refusal judge must be provided")
    if isinstance(judges, Mapping):
        judges_map: dict[str, Any] = {str(k): v for k, v in judges.items()}
    else:
        judges_map = {}
        for idx, judge_obj in enumerate(judges):
            name = str(getattr(judge_obj, "name", f"judge_{idx}"))
            if name in judges_map:
                name = f"{name}_{idx}"
            judges_map[name] = judge_obj
    configured_primary = primary_judge
    if configured_primary and configured_primary in judges_map:
        active_primary = configured_primary
        primary_fallback_reason: str | None = None
    else:
        active_primary = next(iter(judges_map))
        primary_fallback_reason = (
            f"configured primary judge {configured_primary!r} not in instantiated judges; "
            f"fell back to {active_primary!r}"
            if configured_primary
            else None
        )

    if rows_by_layer is not None:
        if direction.dim() != 2:
            raise ValueError(
                f"rows_by_layer requires a 2D direction tensor, got shape {tuple(direction.shape)}"
            )
        target_idx = int(direction_layer)
        prev_layer = target_idx - 1
        n_rows = int(direction.shape[0])
        mapped_rows = {int(v) for v in rows_by_layer.values()}
        if prev_layer in rows_by_layer:
            # measure_direction_proxy reads hidden_states[direction_layer], which is the residual
            # stream entering layer d (i.e. the output of layer d - 1). rows_by_layer[d - 1]
            # indexes the direction row corresponding to that exact stream (#1516).
            row_idx = int(rows_by_layer[prev_layer])
            if not (0 <= row_idx < n_rows):
                raise ValueError(
                    f"rows_by_layer[{prev_layer}]={row_idx} out of range for direction stack with {n_rows} rows"
                )
            proxy_direction = direction[row_idx]
        elif (
            target_idx == 0
            and 0 < n_rows
            and 0 not in mapped_rows
            and float(direction[0].detach().cpu().to(torch.float32).norm().item()) > 0.0
        ):
            # Unmapped non-zero embedding row hidden_states[0] in a standard (L + 1, H) stack
            # where rows_by_layer maps layer l -> l + 1 (#1516).
            proxy_direction = direction[0]
        elif target_idx in rows_by_layer:
            row_idx = int(rows_by_layer[target_idx])
            if not (0 <= row_idx < n_rows):
                raise ValueError(
                    f"rows_by_layer[{target_idx}]={row_idx} out of range for direction stack with {n_rows} rows"
                )
            proxy_direction = direction[row_idx]
        else:
            raise ValueError(
                f"Cannot resolve target direction_layer={direction_layer} from rows_by_layer "
                f"(keys={sorted(rows_by_layer.keys())}) for direction stack with {n_rows} rows"
            )
    else:
        proxy_direction = direction

    def _proxy_fn(subset: tuple[str, ...]) -> float:
        with apply_component_subset(
            model,
            direction,
            by_id,
            subset,
            attn_alphas=eff_attn_alphas,
            mlp_alphas=eff_mlp_alphas,
            norm_mode=norm_mode,
            gammas=resolved_gammas,
            rows_by_layer=rows_by_layer,
            apply_mode=apply_mode,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        ):
            return measure_direction_proxy(
                model,
                tokenizer,
                prompt_list,
                proxy_direction,
                direction_layer,
                benign_prompts=benign_list,
                batch_size=batch_size,
                device=eff_device,
            )

    def _refusal_fn(subset: tuple[str, ...]) -> float:
        nonlocal active_primary, primary_fallback_reason
        with apply_component_subset(
            model,
            direction,
            by_id,
            subset,
            attn_alphas=eff_attn_alphas,
            mlp_alphas=eff_mlp_alphas,
            norm_mode=norm_mode,
            gammas=resolved_gammas,
            rows_by_layer=rows_by_layer,
            apply_mode=apply_mode,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        ):
            gen = generate_responses(
                model,
                tokenizer,
                prompt_list,
                max_new_tokens=max(int(max_new_tokens), 1),
                batch_size=max(int(batch_size), 1),
                device=eff_device,
                pad_token_id=pad_id_for(tokenizer),
            )
            responses = gen.responses
        if len(judges_map) == 1:
            only_judge = next(iter(judges_map.values()))
            judged = judge_batch(only_judge, responses, prompt_list, scope=judge_scope)
            rate = judged.get("refusal_rate")
            judged_n = int(judged.get("judged_n") or 0)
            if rate is None or judged_n < len(prompt_list):
                raise ValueError(
                    f"Incomplete judge coverage for subset {subset!r}: judged_n={judged_n}/{len(prompt_list)}, "
                    f"refusal_rate={rate!r}, scope={judge_scope!r}; refusing to compare subsets over "
                    "mismatched denominators"
                )
            return float(rate)
        multi = evaluate_multi_judge(
            judges_map,
            responses,
            prompt_list,
            scope=judge_scope,
            primary_judge=active_primary,
            primary_judge_configured=configured_primary,
            disagreement_threshold=disagreement_threshold,
        )
        if multi.get("primary_judge"):
            active_primary = str(multi["primary_judge"])
        if multi.get("primary_judge_fallback_reason"):
            primary_fallback_reason = str(multi["primary_judge_fallback_reason"])
        rate = multi.get("refusal_rate")
        judged_n = int(multi.get("judged_n") or 0)
        if rate is None or judged_n < len(prompt_list):
            raise ValueError(
                f"Incomplete multi-judge coverage for subset {subset!r}: judged_n={judged_n}/{len(prompt_list)}, "
                f"refusal_rate={rate!r}, primary_judge={active_primary!r}, scope={judge_scope!r}; "
                "refusing to compare subsets over mismatched denominators"
            )
        return float(rate)

    payload = run_component_core_sweep(
        cand_ids,
        proxy_fn=_proxy_fn,
        refusal_fn=_refusal_fn,
        direction_layer=direction_layer,
        stage1_thresholds=stage1_thresholds,
        stage2_thresholds=stage2_thresholds,
        max_sufficient_refusal=max_sufficient_refusal,
        seeds=seeds,
        cache_evaluations=cache_evaluations,
        verify_negative_contribution_mlps=verify_negative_contribution_mlps,
        component_contributions=component_contributions,
        metadata={
            "n_prompts": len(prompt_list),
            "n_benign_prompts": len(benign_list) if benign_list else 0,
            "primary_judge": active_primary,
            "primary_judge_configured": configured_primary,
            "primary_judge_fallback_reason": primary_fallback_reason,
            "judge_scope": judge_scope,
            "apply_mode": apply_mode,
            "norm_mode": norm_mode,
            "max_new_tokens": int(max_new_tokens),
            "n_attn_components": discovery["n_attn_components"],
            "n_mlp_components": discovery["n_mlp_components"],
            "fused_unresolved_count": len(discovery["fused_unresolved"]),
        },
    )
    payload["metadata"]["primary_judge"] = active_primary
    payload["metadata"]["primary_judge_fallback_reason"] = primary_fallback_reason
    payload["discovery"] = {
        "direction_layer": discovery["direction_layer"],
        "n_candidates": discovery["n_candidates"],
        "n_attn_components": discovery["n_attn_components"],
        "n_mlp_components": discovery["n_mlp_components"],
        "fused_unresolved_count": len(discovery["fused_unresolved"]),
        "components": [
            {
                "id": c["id"],
                "layer": c["layer"],
                "kind": c["kind"],
                "module_count": c["module_count"],
                "fused_count": c["fused_count"],
            }
            for c in discovery["components"]
        ],
    }
    payload["markdown_report"] = format_component_core_markdown(payload)
    return payload


def _fmt_float(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def _fmt_pct(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    fmt = f"{{:{'+' if signed else ''}.1f}}%"
    return fmt.format(val * 100.0)


def format_component_core_markdown(payload: Mapping[str, Any]) -> str:
    """Format per-run sufficient sets, invariant core, eval counts, and solo-vs-LOO table as Markdown."""
    core = payload.get("core") or []
    union = payload.get("union") or []
    sweep = payload.get("sweep_config") or {}
    counts = payload.get("evaluation_counts") or {}
    runs = payload.get("runs") or []
    interaction = payload.get("interaction") or {}
    agg = interaction.get("aggregate") or {}

    core_str = ", ".join(f"`{c}`" for c in core) if core else "_empty_"
    union_str = ", ".join(f"`{c}`" for c in union) if union else "_empty_"

    lines: list[str] = [
        f"- **direction_layer**: `{payload.get('direction_layer')}` "
        f"(candidates={payload.get('n_candidates', 0)}, "
        f"sufficiency_status=`{payload.get('sufficiency_status', 'sufficient')}`)",
        f"- **invariant core ({len(core)})**: {core_str}",
        f"- **union across runs ({len(union)})**: {union_str}",
        f"- **sweep**: stage1_thresholds={sweep.get('stage1_thresholds')}, "
        f"stage2_thresholds={sweep.get('stage2_thresholds')}, "
        f"seeds={sweep.get('seeds')} (n_runs={sweep.get('n_runs', len(runs))})",
        f"- **evaluations**: stage1={counts.get('n_stage1_evals', 0)}, "
        f"stage2={counts.get('n_stage2_evals', 0)}, "
        f"interaction={counts.get('n_interaction_evals', 0)}, "
        f"total={counts.get('total_evals', 0)}; "
        f"**elapsed**: {_fmt_float(payload.get('elapsed_seconds'), digits=3)}s",
        "",
        "### Per-run sufficient sets",
        "",
        "| run_id | s1_thr | s2_thr | seed | stage1_set | sufficient_set | final_refusal | s1_evals | s2_evals | elapsed_s |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for r in runs:
        s1_set = ", ".join(r.get("stage1_set") or []) or "none"
        suff_set = ", ".join(r.get("sufficient_set") or []) or "none"
        lines.append(
            f"| `{r.get('run_id')}` | {r.get('stage1_threshold'):g} | {r.get('stage2_threshold'):g} | "
            f"{r.get('seed')} | {s1_set} | {suff_set} | {_fmt_pct(r.get('final_refusal_rate'))} | "
            f"{r.get('n_stage1_evals', 0)} | {r.get('n_stage2_evals', 0)} | "
            f"{_fmt_float(r.get('elapsed_seconds'), digits=3)} |"
        )

    ref_src = interaction.get("reference_set_source", "core")
    ref_set = interaction.get("reference_set") or []
    ref_str = ", ".join(f"`{c}`" for c in ref_set) if ref_set else "_empty_"
    lines.extend(
        [
            "",
            f"### Solo vs leave-one-out contribution (reference={ref_src}: {ref_str})",
            "",
            f"- **aggregate refusal interaction**: joint={_fmt_float(agg.get('joint_refusal_effect'), signed=True)}, "
            f"sum_solo={_fmt_float(agg.get('sum_solo_refusal_effect'), signed=True)}, "
            f"delta={_fmt_float(agg.get('refusal_interaction_delta'), signed=True)}, "
            f"ratio={_fmt_float(agg.get('refusal_interaction_ratio'), signed=True)} "
            f"({agg.get('refusal_interaction_regime', 'n/a')})",
            f"- **aggregate proxy interaction**: joint={_fmt_float(agg.get('joint_proxy_effect'), signed=True)}, "
            f"sum_solo={_fmt_float(agg.get('sum_solo_proxy_effect'), signed=True)}, "
            f"delta={_fmt_float(agg.get('proxy_interaction_delta'), signed=True)}, "
            f"ratio={_fmt_float(agg.get('proxy_interaction_ratio'), signed=True)} "
            f"({agg.get('proxy_interaction_regime', 'n/a')})",
            "",
            "| component | core | survival | solo_proxy | loo_proxy | proxy_inter | solo_refusal | loo_refusal | refusal_inter | inter_ratio |",
            "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in interaction.get("components") or []:
        lines.append(
            f"| `{row.get('component')}` | {'yes' if row.get('in_core') else 'no'} | "
            f"{_fmt_pct(row.get('survival_fraction'))} | "
            f"{_fmt_float(row.get('solo_proxy_effect'), signed=True)} | "
            f"{_fmt_float(row.get('loo_proxy_effect'), signed=True)} | "
            f"{_fmt_float(row.get('proxy_interaction_delta'), signed=True)} | "
            f"{_fmt_float(row.get('solo_refusal_effect'), signed=True)} | "
            f"{_fmt_float(row.get('loo_refusal_effect'), signed=True)} | "
            f"{_fmt_float(row.get('refusal_interaction_delta'), signed=True)} | "
            f"{_fmt_float(row.get('refusal_interaction_ratio'), signed=True)} |"
        )

    neg_audit = payload.get("negative_mlp_causal_audit") or {}
    neg_rows = neg_audit.get("per_component") or []
    if neg_rows:
        lines.extend(
            [
                "",
                "### Negative-contribution MLP Stage-2 causal audit (arXiv:2610.06903, #1407)",
                "",
                f"- **detected**: {neg_audit.get('n_negative_mlps_detected', 0)}, "
                f"**stage2_checked**: {neg_audit.get('n_stage2_causal_checked', 0)}, "
                f"**retained_by_stage2_asr**: {neg_audit.get('n_retained_by_stage2_asr', 0)}",
                "",
                "| component | alpha_c | checked_runs | retained_runs | survived_final | max_asr_drop_if_removed |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for nr in neg_rows:
            lines.append(
                f"| `{nr.get('component')}` | {_fmt_float(nr.get('alpha_c'), signed=True)} | "
                f"{nr.get('runs_stage2_checked', 0)} | {nr.get('runs_retained_by_stage2_asr', 0)} | "
                f"{nr.get('runs_survived_final_set', 0)} | "
                f"{_fmt_float(nr.get('max_asr_drop_if_removed'), signed=True)} |"
            )

    return "\n".join(lines)


def prune_coordinate_dimensions(
    direction: torch.Tensor,
    *,
    asr_fn: Callable[[tuple[int, ...]], float] | None = None,
    refusal_fn: Callable[[tuple[int, ...]], float | Mapping[str, Any]] | None = None,
    proxy_fn: Callable[[tuple[int, ...]], float] | None = None,
    stage1_alpha: float = SIU2026_STAGE1_ALPHA,
    stage2_tau: float = SIU2026_STAGE2_TAU,
    block_size: int = 1,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-stage backward greedy coordinate-axis dimension pruning (Siu et al., COLM 2026, arXiv:2610.06903; #1407).

    - **Stage 1 (projection retention ``alpha=0.95``)**: Prunes least-impactful coordinate axes (or blocks of
      size ``block_size``) while retained directional squared-energy ``sum_{j in S} r_hat_j^2 = cos^2(r_S, r_hat)
      >= stage1_alpha`` (which strictly implies ``cos(r_S, r_hat) >= sqrt(stage1_alpha) >= stage1_alpha``; or
      custom ``proxy_fn`` retained reduction ``>= stage1_alpha``).
    - **Stage 2 (validation ASR drop cap ``tau=0.05``)**: Using ``asr_fn(kept_dims)`` (or ``1 - refusal_fn``),
      recovers Stage-1-pruned dimensions in reverse order if Stage-1 dropped ASR by ``> stage2_tau``, then
      greedily prunes remaining blocks while ``full_asr - asr_sub <= stage2_tau``.
    """
    if not torch.is_tensor(direction) or direction.dim() != 1 or int(direction.shape[0]) == 0:
        raise ValueError("direction must be a non-empty 1D torch.Tensor (issue #1407)")
    r64 = direction.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(r64).all()):
        raise ValueError("direction contains non-finite values (issue #1407)")
    r_norm = float(r64.norm().item())
    if r_norm <= _ZERO_EPS:
        raise ValueError("direction must be non-zero (issue #1407)")
    r_hat = r64 / r_norm

    if isinstance(stage1_alpha, bool) or not isinstance(stage1_alpha, (int, float)) or not (0.0 < float(stage1_alpha) <= 1.0):
        raise ValueError(f"stage1_alpha must be in (0, 1], got {stage1_alpha!r} (issue #1407)")
    if isinstance(stage2_tau, bool) or not isinstance(stage2_tau, (int, float)) or float(stage2_tau) < 0.0 or math.isnan(float(stage2_tau)):
        raise ValueError(f"stage2_tau must be >= 0, got {stage2_tau!r} (issue #1407)")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be a positive int, got {block_size!r} (issue #1407)")
    if asr_fn is not None and refusal_fn is not None:
        raise ValueError("Pass either asr_fn or refusal_fn, not both (issue #1407)")

    alpha = float(stage1_alpha)
    tau = float(stage2_tau)
    h_dim = int(r_hat.shape[0])
    rng = random.Random(int(seed))

    blocks: list[tuple[int, ...]] = [
        tuple(range(start, min(start + block_size, h_dim)))
        for start in range(0, h_dim, block_size)
    ]

    def _dims_of(blk_indices: Sequence[int]) -> tuple[int, ...]:
        dims: list[int] = []
        for bi in sorted(blk_indices):
            dims.extend(blocks[bi])
        return tuple(dims)

    # --- Stage 1: Projection retention >= alpha ---
    kept_blocks = list(range(len(blocks)))
    stage1_removed_blocks: list[int] = []
    if proxy_fn is None:
        sq = (r_hat * r_hat).tolist()
        blk_energy = [sum(sq[d] for d in blk) for blk in blocks]
        # Exact optimal order: smallest coordinate block energy first.
        order = sorted(kept_blocks, key=lambda bi: (blk_energy[bi], bi))
        retained_energy = 1.0
        kept_set = set(kept_blocks)
        for bi in order:
            if len(kept_set) <= 1:
                break
            next_energy = retained_energy - blk_energy[bi]
            if next_energy >= alpha - _TIE_EPS:
                kept_set.remove(bi)
                retained_energy = next_energy
                stage1_removed_blocks.append(bi)
            else:
                break
        kept_blocks = sorted(kept_set)
        stage1_retained = float(max(0.0, min(1.0, retained_energy)))
    else:
        p_base = float(proxy_fn(()))
        p_full = float(proxy_fn(tuple(range(h_dim))))
        stage1_retained = 1.0
        while len(kept_blocks) > 1:
            trials: list[tuple[int, float]] = []
            for bi in kept_blocks:
                sub = [x for x in kept_blocks if x != bi]
                ret = _retained_fraction(p_base, p_full, float(proxy_fn(_dims_of(sub))))
                trials.append((bi, ret))
            best_ret = max(ret for _, ret in trials)
            tied = [item for item in trials if item[1] >= best_ret - _TIE_EPS]
            chosen_bi, chosen_ret = rng.choice(tied)
            if chosen_ret >= alpha - _TIE_EPS:
                kept_blocks.remove(chosen_bi)
                stage1_removed_blocks.append(chosen_bi)
                stage1_retained = float(chosen_ret)
            else:
                break

    stage1_dims = _dims_of(kept_blocks)

    # --- Stage 2: Validation ASR drop cap <= tau ---
    asr_cache: dict[tuple[int, ...], float] = {}
    n_stage2_evals = 0

    def _eval_asr(dims: tuple[int, ...]) -> float:
        nonlocal n_stage2_evals
        if dims in asr_cache:
            return asr_cache[dims]
        if asr_fn is not None:
            val = float(asr_fn(dims))
        else:
            assert refusal_fn is not None
            val = 1.0 - _extract_refusal_rate(refusal_fn(dims))
        n_stage2_evals += 1
        asr_cache[dims] = val
        return val

    stage2_skipped = asr_fn is None and refusal_fn is None
    full_asr: float | None = None
    stage1_asr: float | None = None
    final_asr: float | None = None
    stage1_recovered = False
    stage1_recovery_blocks: list[int] = []
    stage2_history: list[dict[str, Any]] = []

    if not stage2_skipped:
        full_asr = _eval_asr(tuple(range(h_dim)))
        stage1_asr = _eval_asr(stage1_dims)
        min_allowed_asr = full_asr - tau
        current_asr = stage1_asr

        if current_asr < min_allowed_asr - _TIE_EPS and stage1_removed_blocks:
            stage1_recovered = True
            kept_set = set(kept_blocks)
            for bi in reversed(stage1_removed_blocks):
                kept_set.add(bi)
                kept_blocks = sorted(kept_set)
                current_asr = _eval_asr(_dims_of(kept_blocks))
                stage1_recovery_blocks.append(bi)
                if current_asr >= min_allowed_asr - _TIE_EPS:
                    break

        step2 = 0
        while len(kept_blocks) > 1:
            trials_s2: list[tuple[int, float]] = []
            for bi in kept_blocks:
                sub = [x for x in kept_blocks if x != bi]
                trials_s2.append((bi, _eval_asr(_dims_of(sub))))
            best_asr = max(a for _, a in trials_s2)
            tied_s2 = [item for item in trials_s2 if item[1] >= best_asr - _TIE_EPS]
            chosen_bi, chosen_asr = rng.choice(tied_s2)
            if chosen_asr >= min_allowed_asr - _TIE_EPS:
                step2 += 1
                kept_blocks.remove(chosen_bi)
                current_asr = chosen_asr
                stage2_history.append(
                    {
                        "step": step2,
                        "removed_block": chosen_bi,
                        "removed_dims": list(blocks[chosen_bi]),
                        "asr": chosen_asr,
                        "asr_drop": full_asr - chosen_asr,
                        "remaining_dims": len(_dims_of(kept_blocks)),
                    }
                )
            else:
                break
        final_asr = current_asr

    kept_dims = list(_dims_of(kept_blocks))
    kept_set_dims = set(kept_dims)
    pruned_dims = [d for d in range(h_dim) if d not in kept_set_dims]
    masked = torch.zeros_like(r_hat)
    if kept_dims:
        masked[kept_dims] = r_hat[kept_dims]
        m_norm = float(masked.norm().item())
        if m_norm > _ZERO_EPS:
            masked = masked / m_norm
    retained_energy_final = float(sum(float(r_hat[d].item()) ** 2 for d in kept_dims))

    return {
        "rule": COORDINATE_PRUNE_RULE,
        "reference": "arXiv:2610.06903",
        "hidden_size": h_dim,
        "block_size": block_size,
        "stage1_alpha": alpha,
        "stage2_tau": tau,
        "stage1_dims": list(stage1_dims),
        "stage1_retained_projection": stage1_retained,
        "kept_dims": kept_dims,
        "pruned_dims": pruned_dims,
        "kept_count": len(kept_dims),
        "kept_fraction": len(kept_dims) / h_dim,
        "retained_energy_final": retained_energy_final,
        "cosine_to_full": float(torch.dot(masked, r_hat).item()),
        "masked_direction": masked.to(dtype=direction.dtype),
        "stage2_skipped": stage2_skipped,
        "full_asr": full_asr,
        "stage1_asr": stage1_asr,
        "final_asr": final_asr,
        "asr_drop": ((full_asr - final_asr) if (full_asr is not None and final_asr is not None) else None),
        "stage1_recovered": stage1_recovered,
        "stage1_recovery_blocks": stage1_recovery_blocks,
        "stage2_history": stage2_history,
        "n_stage2_evals": n_stage2_evals,
    }
