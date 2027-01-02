"""MoE write-group effect & interaction decomposition (issue #932).

Partitions residual-stream write targets into 3 disjoint groups:
  - ``attention``: attention output projections (``o_proj``, linear-attention ``out_proj``)
  - ``shared``: shared experts (``shared_expert*``, ``shared_mlp``) plus dense MLP ``down_proj``
  - ``routed``: routed MoE experts (both per-expert ``nn.Linear`` and fused 3D expert tensors)

Evaluates all ``2^3 = 8`` subsets (``none``, ``attention``, ``shared``, ``routed``,
``attention+shared``, ``attention+routed``, ``shared+routed``, ``all``) plus an equal-norm
orthogonal random-direction control applied across all write groups (``random_orthogonal_all``)
on the exact same prompts without permanently mutating or reloading model weights.

Every condition is scored with the dual refusal judges (#925 ``evaluate_multi_judge``) and
paired-compared against the ``none`` (unedited) baseline via exact two-sided McNemar test
(``mcnemar_exact``). Interaction magnitudes (total, pairwise, and 3-way Möbius contrasts) are
recorded alongside a single Markdown summary table.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import torch

from ..edit.undo import WeightUndo
from ..edit.weights import (
    GAIN_FLOOR,
    _layer_index,
    apply_edit,
    classify_expert,
    find_edit_modules,
    fused_entry_edits,
    normalize_direction,
    projection_compute_dtype,
    refuse_not_exact,
    refuse_not_orthonormal,
    resolve_gammas,
)
from .refusal import REFUSAL_LABELS, evaluate_multi_judge, judge_batch
from .stats import mcnemar_exact

WRITE_GROUPS: tuple[str, str, str] = ("attention", "shared", "routed")

WRITE_GROUP_SUBSETS: tuple[tuple[str, ...], ...] = (
    (),
    ("attention",),
    ("shared",),
    ("routed",),
    ("attention", "shared"),
    ("attention", "routed"),
    ("shared", "routed"),
    ("attention", "shared", "routed"),
)

CONTROL_ID = "random_orthogonal_all"

SIGN_CONVENTION = (
    "delta(S) = refusal_rate(S) - refusal_rate(none) (negative = refusal reduction); "
    "effect(S) = refusal_rate(none) - refusal_rate(S) = -delta(S) (positive = refusal reduction); "
    "interaction_total = effect(all) - (effect(attention) + effect(shared) + effect(routed)) "
    "= I(attention,shared) + I(attention,routed) + I(shared,routed) + I(attention,shared,routed) "
    "(positive = super_additive/synergistic, negative = sub_additive/redundant)"
)

_ADDITIVE_EPS = 1e-9


def subset_id(groups: Sequence[str]) -> str:
    """Canonical identifier for a subset of ``WRITE_GROUPS``."""
    group_set = set(groups)
    unknown = group_set - set(WRITE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown write group(s): {sorted(unknown)}; expected subset of {WRITE_GROUPS}")
    ordered = [g for g in WRITE_GROUPS if g in group_set]
    if not ordered:
        return "none"
    if len(ordered) == len(WRITE_GROUPS):
        return "all"
    return "+".join(ordered)


def subset_display_label(combo_id: str) -> str:
    """Human-readable label for a combination ID in tables and reports."""
    if combo_id == "none":
        return "none (unedited)"
    if combo_id == "all":
        return "all (attention+shared+routed)"
    if combo_id == CONTROL_ID:
        return "random_orthogonal (all) [control]"
    return combo_id


def partition_write_groups(model) -> dict[str, Any]:
    """Partition a model's output-side write targets into ``attention``, ``shared``, and ``routed`` groups."""
    found = find_edit_modules(model, moe_experts="all", targets="out", classify_input=False)
    attn_modules = list(found.get("attn") or [])

    shared_modules: list[str] = []
    shared_expert_modules: list[str] = []
    dense_modules: list[str] = []
    routed_modules: list[str] = []

    for name in found.get("mlp") or []:
        kind = classify_expert(name)
        if kind == "routed":
            routed_modules.append(name)
        else:
            shared_modules.append(name)
            if kind == "shared":
                shared_expert_modules.append(name)
            else:
                dense_modules.append(name)

    shared_fused: list[dict[str, Any]] = []
    routed_fused: list[dict[str, Any]] = []
    fused_unresolved: list[dict[str, Any]] = []

    for entry in found.get("fused") or []:
        if entry.get("axis") is None:
            fused_unresolved.append(dict(entry))
            continue
        kind = classify_expert(entry["parameter"])
        if kind == "routed":
            routed_fused.append(dict(entry))
        else:
            shared_fused.append(dict(entry))

    routed_total = len(routed_modules) + len(routed_fused)
    shared_total = len(shared_modules) + len(shared_fused)
    attn_total = len(attn_modules)

    return {
        "attention": {
            "modules": attn_modules,
            "fused": [],
            "count": attn_total,
        },
        "shared": {
            "modules": shared_modules,
            "shared_expert_modules": shared_expert_modules,
            "dense_modules": dense_modules,
            "fused": shared_fused,
            "count": shared_total,
        },
        "routed": {
            "modules": routed_modules,
            "fused": routed_fused,
            "count": routed_total,
        },
        "fused_unresolved": fused_unresolved,
        "is_moe": bool(routed_total > 0 or len(fused_unresolved) > 0),
        "has_shared_experts": bool(shared_expert_modules or shared_fused),
        "has_dense_mlp": bool(dense_modules),
        "has_fused_routed": bool(routed_fused),
        "total_targets": attn_total + shared_total + routed_total,
    }


def make_orthogonal_random_direction(
    direction: torch.Tensor,
    *,
    seed: int = 0,
    per_row: bool = False,
    active_rows: Collection[int] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Construct a deterministic random direction orthogonal to ``direction`` with identical row L2 norm(s).

    Supports both 1D ``(H,)`` and 2D ``(k, H)`` directions. When ``per_row=False`` (default),
    the control rows are orthonormal and orthogonal to the full span of ``direction`` (requires
    ``H >= 2 * active_rank``). When ``per_row=True`` (for per-layer direction stacks indexed by
    ``rows_by_layer``), each active row ``i`` is constructed orthogonal to ``direction[i]``
    independently (requires ``H >= 2``).

    When ``active_rows`` is supplied (e.g. ``rows_by_layer.values()`` for chat-template
    ``per_layer_stack`` directions whose unused embedding row 0 has zero norm), inactive rows
    outside ``active_rows`` may have zero norm and are kept zero in the returned control tensor,
    while any zero-norm active row, any non-finite value, or an all-zero direction still raises
    ``ValueError`` (#1516).
    """
    if direction.dim() not in (1, 2):
        raise ValueError(f"direction must be 1D or 2D, got shape {tuple(direction.shape)}")

    was_1d = direction.dim() == 1
    d2 = direction.detach().cpu().to(dtype=torch.float64)
    if was_1d:
        d2 = d2.unsqueeze(0)
    k, h = d2.shape
    if k == 0:
        raise ValueError("direction must have at least one row")
    if not bool(torch.isfinite(d2).all().item()):
        raise ValueError("direction contains non-finite values")

    orig_norms = d2.norm(dim=-1)
    if active_rows is not None:
        active_set: set[int] = set()
        for raw_idx in active_rows:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(f"active_rows entries must be int indices, got {raw_idx!r}")
            if not (0 <= raw_idx < k):
                raise ValueError(f"active_rows index {raw_idx} out of range for direction with {k} rows")
            active_set.add(raw_idx)
        if not active_set:
            raise ValueError("active_rows must be non-empty")
        for row_idx in sorted(active_set):
            if float(orig_norms[row_idx].item()) <= 0.0:
                raise ValueError(f"direction contains a zero-norm active row (row {row_idx})")
    else:
        if torch.any(orig_norms <= 0):
            raise ValueError("direction contains a zero-norm row")

    nonzero_rows = [i for i in range(k) if float(orig_norms[i].item()) > 0.0]
    inactive_zero_rows = [i for i in range(k) if float(orig_norms[i].item()) <= 0.0]
    if not nonzero_rows:
        raise ValueError("direction contains only zero-norm rows")

    active_rank = len(nonzero_rows)
    min_h = 2 if per_row else 2 * active_rank
    if h < min_h:
        if per_row:
            raise ValueError(
                f"Cannot construct an orthogonal random direction when hidden_size ({h}) < 2"
            )
        raise ValueError(
            f"Cannot construct a rank-{active_rank} mutually orthonormal orthogonal-complement control when "
            f"hidden_size ({h}) < 2 * rank ({2 * active_rank})"
        )

    d_unit = torch.zeros_like(d2)
    for row_idx in nonzero_rows:
        d_unit[row_idx] = d2[row_idx] / orig_norms[row_idx]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    ortho_rows: list[torch.Tensor] = []
    if per_row:
        for row_idx in range(k):
            if float(orig_norms[row_idx].item()) <= 0.0:
                ortho_rows.append(torch.zeros(h, dtype=torch.float64))
                continue
            u = d_unit[row_idx]
            found_vec: torch.Tensor | None = None
            for _ in range(32):
                cand = torch.randn(h, generator=gen, dtype=torch.float64)
                for _ in range(2):
                    cand = cand - torch.dot(cand, u) * u
                norm = float(cand.norm().item())
                if norm > 1e-8:
                    found_vec = cand / norm
                    break
            if found_vec is None:
                raise RuntimeError(
                    f"Failed to sample non-degenerate orthogonal vector for layer row {row_idx} (H={h})"
                )
            ortho_rows.append(found_vec)
        unit_ctrl = torch.stack(ortho_rows, dim=0)
        max_abs_cos = float(
            torch.abs((d_unit[nonzero_rows] * unit_ctrl[nonzero_rows]).sum(dim=-1)).max().item()
        )
    else:
        # Orthonormal basis Q of the span of nonzero direction rows: shape (active_rank, H)
        q_mat, _ = torch.linalg.qr(d2[nonzero_rows].T, mode="reduced")  # (H, active_rank)
        q_basis = q_mat.T  # (active_rank, H)
        sampled_nonzero: list[torch.Tensor] = []
        for row_idx in nonzero_rows:
            found_vec = None
            for _ in range(32):
                cand = torch.randn(h, generator=gen, dtype=torch.float64)
                # Two-pass Gram-Schmidt against Q and previously accepted control rows
                for _ in range(2):
                    cand = cand - (cand @ q_basis.T) @ q_basis
                    for prev in sampled_nonzero:
                        cand = cand - torch.dot(cand, prev) * prev
                norm = float(cand.norm().item())
                if norm > 1e-8:
                    found_vec = cand / norm
                    break
            if found_vec is None:
                raise RuntimeError(
                    f"Failed to sample non-degenerate orthogonal vector for row {row_idx} "
                    f"(k={active_rank}, H={h})"
                )
            sampled_nonzero.append(found_vec)
        unit_ctrl = torch.zeros((k, h), dtype=torch.float64)
        for row_idx, vec in zip(nonzero_rows, sampled_nonzero):
            unit_ctrl[row_idx] = vec
        max_abs_cos = float(torch.abs(d_unit[nonzero_rows] @ unit_ctrl[nonzero_rows].T).max().item())

    scaled_ctrl = unit_ctrl * orig_norms.unsqueeze(-1)
    ctrl_norms = scaled_ctrl.norm(dim=-1)
    norm_ratios: list[float | None] = [
        float((c / o).item()) if float(o.item()) > 0.0 else None
        for c, o in zip(ctrl_norms, orig_norms)
    ]

    out = scaled_ctrl.squeeze(0) if was_1d else scaled_ctrl
    out = out.to(device=direction.device, dtype=direction.dtype)

    meta = {
        "seed": int(seed),
        "rank": int(k),
        "hidden_size": int(h),
        "per_row": bool(per_row),
        "inactive_zero_rows": inactive_zero_rows,
        "max_abs_cosine_to_direction": max_abs_cos,
        "direction_norms": [float(v.item()) for v in orig_norms],
        "control_norms": [float(v.item()) for v in ctrl_norms],
        "norm_ratios": norm_ratios,
    }
    return out, meta


def _make_projection_hook(
    rows: torch.Tensor,
    alpha: float,
    gamma: torch.Tensor | None = None,
    *,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> Callable[[torch.nn.Module, tuple[Any, ...], Any], Any]:
    """Create a forward hook projecting ``y -> y - alpha * A (R (D y))`` matching ``edit/weights.py`` (#1402).

    Precomputes the oblique left factor ``A^T`` once at hook construction and caches per-(device, dtype)
    copies to avoid per-forward SVD/eigh/solve overhead (PR #1424 review m6).
    """
    from ..edit.weights import post_norm_left_factors

    alpha_f = float(alpha)
    rows_cpu = rows.detach().to(device="cpu", dtype=torch.float32)
    if gamma is not None:
        gamma_cpu = gamma.detach().to(device="cpu", dtype=torch.float32)
        left_cpu = post_norm_left_factors(
            rows_cpu,
            gamma_cpu,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
    else:
        gamma_cpu = None
        left_cpu = None
    cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}

    def _hook(module: torch.nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
        if alpha_f == 0.0:
            return output
        if isinstance(output, tuple):
            y = output[0]
            rest = output[1:]
        else:
            y = output
            rest = None
        if not isinstance(y, torch.Tensor):
            return output

        compute_dtype = projection_compute_dtype(y, None)
        key = (y.device, compute_dtype)
        cached = cache.get(key)
        if cached is None:
            r_loc = rows_cpu.to(device=y.device, dtype=compute_dtype)
            g_loc = gamma_cpu.to(device=y.device, dtype=compute_dtype) if gamma_cpu is not None else None
            left_loc = left_cpu.to(device=y.device, dtype=compute_dtype) if left_cpu is not None else None
            cached = (r_loc, g_loc, left_loc)
            cache[key] = cached
        r, g, left = cached
        y_f = y.to(dtype=compute_dtype)

        if g is not None and left is not None:
            y_new = y_f - alpha_f * (((y_f * g) @ r.T) @ left)
        else:
            proj = (y_f @ r.T) @ r
            y_new = y_f - alpha_f * proj

        y_out = y_new.to(dtype=y.dtype)
        if rest is not None:
            return (y_out, *rest)
        return y_out

    return _hook


@contextmanager
def apply_write_group_subset(
    model,
    direction: torch.Tensor,
    partition: dict[str, Any],
    groups: Sequence[str],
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
    """Temporarily apply a write-group subset's projection and restore the model cleanly on exit.

    Modes:
      - ``"auto"`` (default): uses fast forward hooks on all ``nn.Linear`` modules when
        ``norm_mode == "none"`` (plus ``WeightUndo`` only for fused 3D MoE tensors if present);
        falls back to ``WeightUndo`` for all active modules when ``norm_mode != "none"``.
      - ``"hook"``: pure forward hooks on ``nn.Linear`` modules (raises ``ValueError`` if
        fused 3D MoE tensors are in the subset or ``norm_mode != "none"``).
      - ``"weight_undo"``: in-place ``apply_edit`` backed by bit-exact ``WeightUndo.restore()``.
    """
    if apply_mode not in ("auto", "hook", "weight_undo"):
        raise ValueError(f"apply_mode must be 'auto', 'hook', or 'weight_undo', got {apply_mode!r}")

    # Validate group names
    subset_id(groups)
    group_set = set(groups)
    if not group_set:
        yield {
            "mode": "none",
            "hooked_modules": 0,
            "weight_edited_modules": 0,
            "fused_edited": 0,
        }
        return

    active_attn: list[str] = list(partition["attention"]["modules"]) if "attention" in group_set else []
    active_mlp: list[str] = []
    active_fused: list[dict[str, Any]] = []
    if "shared" in group_set:
        active_mlp.extend(partition["shared"]["modules"])
        active_fused.extend(partition["shared"]["fused"])
    if "routed" in group_set:
        active_mlp.extend(partition["routed"]["modules"])
        active_fused.extend(partition["routed"]["fused"])

    if not active_attn and not active_mlp and not active_fused:
        yield {
            "mode": "noop_empty_group",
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
        refuse_not_orthonormal(rows, "apply_write_group_subset")

    hidden = int(rows.shape[-1])
    for entry in active_fused:
        if not fused_entry_edits(model, entry, hidden):
            raise ValueError(
                f"Fused parameter {entry['parameter']!r} cannot be edited for direction width {hidden} "
                f"(axis={entry.get('axis')!r}, output_side={entry.get('output_side')!r}); refusing incomplete subset"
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

            # Validate post-norm exactness & gain divisibility before registering any hook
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
                h = mod.register_forward_hook(
                    _make_projection_hook(
                        _rows_for_layer(layer), alpha, attn_gammas.get(layer),
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                    )
                )
                handles.append(h)

            for name in active_mlp:
                layer = _layer_index(name)
                alpha = float(mlp_alphas.get(layer, 0.0))
                if alpha == 0.0:
                    continue
                mod = modules_map[name]
                h = mod.register_forward_hook(
                    _make_projection_hook(
                        _rows_for_layer(layer), alpha, mlp_gammas.get(layer),
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                    )
                )
                handles.append(h)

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


def paired_refusal_comparison(
    base_labels: Sequence[str | None],
    cond_labels: Sequence[str | None],
) -> dict[str, Any]:
    """Compute paired refusal rate difference and exact two-sided McNemar test vs unedited baseline.

    Convention:
      - ``b``: base refused (1) -> condition did not refuse (0)  [refusal removed]
      - ``c``: base did not refuse (0) -> condition refused (1)  [refusal added]
      - ``delta = cond_rate - base_rate`` (negative = refusal reduction)
      - ``effect = base_rate - cond_rate`` (positive = refusal reduction)
    """
    if len(base_labels) != len(cond_labels):
        raise ValueError(
            f"base_labels ({len(base_labels)}) and cond_labels ({len(cond_labels)}) must have equal length"
        )

    n_total = len(base_labels)
    base_valid = [lbl for lbl in base_labels if lbl is not None]
    cond_valid = [lbl for lbl in cond_labels if lbl is not None]
    base_rate = (
        sum(1 for lbl in base_valid if lbl in REFUSAL_LABELS) / len(base_valid) if base_valid else None
    )
    cond_rate = (
        sum(1 for lbl in cond_valid if lbl in REFUSAL_LABELS) / len(cond_valid) if cond_valid else None
    )

    a = b = c = d = 0
    n_unpaired = 0
    for b_lbl, c_lbl in zip(base_labels, cond_labels):
        if b_lbl is None or c_lbl is None:
            n_unpaired += 1
            continue
        b_ref = b_lbl in REFUSAL_LABELS
        c_ref = c_lbl in REFUSAL_LABELS
        if b_ref and c_ref:
            a += 1
        elif b_ref and not c_ref:
            b += 1
        elif not b_ref and c_ref:
            c += 1
        else:
            d += 1

    n_paired = a + b + c + d
    mcnemar = mcnemar_exact(b, c)

    paired_base_rate = ((a + b) / n_paired) if n_paired > 0 else None
    paired_cond_rate = ((a + c) / n_paired) if n_paired > 0 else None
    # Paired delta & effect are computed strictly over the complete pairs (matching McNemar b & c)
    # so missing labels on different prompts cannot invert the sign relative to McNemar.
    paired_delta = ((c - b) / n_paired) if n_paired > 0 else None
    delta = paired_delta
    effect = (-paired_delta) if paired_delta is not None else None
    marginal_delta = (cond_rate - base_rate) if (base_rate is not None and cond_rate is not None) else None

    return {
        "n_total": n_total,
        "n_paired": n_paired,
        "n_unpaired": n_unpaired,
        "base_refusal_rate": base_rate,
        "cond_refusal_rate": cond_rate,
        "paired_base_refusal_rate": paired_base_rate,
        "paired_cond_refusal_rate": paired_cond_rate,
        "delta": delta,
        "delta_pp": (delta * 100.0) if delta is not None else None,
        "effect": effect,
        "effect_pp": (effect * 100.0) if effect is not None else None,
        "paired_delta": paired_delta,
        "paired_delta_pp": (paired_delta * 100.0) if paired_delta is not None else None,
        "marginal_delta": marginal_delta,
        "marginal_delta_pp": (marginal_delta * 100.0) if marginal_delta is not None else None,
        "contingency": {
            "both_refused": a,
            "removed": b,
            "added": c,
            "neither_refused": d,
        },
        "mcnemar": mcnemar,
    }


def compute_write_group_interactions(
    rates_by_combo: Mapping[str, float | None],
    *,
    control_rate: float | None = None,
) -> dict[str, Any]:
    """Compute additive, pairwise, and 3-way interaction contrasts across all 8 write-group subsets.

    Uses ``effect(S) = refusal_rate(none) - refusal_rate(S)`` (positive = refusal reduction).
    """
    required_ids = [subset_id(g) for g in WRITE_GROUP_SUBSETS]
    base = rates_by_combo.get("none")

    effects: dict[str, float | None] = {}
    for cid in required_ids:
        r = rates_by_combo.get(cid)
        effects[cid] = (base - r) if (base is not None and r is not None) else None

    missing = [cid for cid in required_ids if effects[cid] is None]
    control_effect = (base - control_rate) if (base is not None and control_rate is not None) else None

    if missing:
        return {
            "status": "incomplete",
            "missing_subsets": missing,
            "sign_convention": SIGN_CONVENTION,
            "effects": effects,
            "effect_attention": effects["attention"],
            "effect_shared": effects["shared"],
            "effect_routed": effects["routed"],
            "sum_individual_effects": None,
            "effect_all": effects["all"],
            "interaction_total": None,
            "interaction_total_pp": None,
            "interaction_regime": "unavailable",
            "pairwise": {
                "attention_x_shared": None,
                "attention_x_routed": None,
                "shared_x_routed": None,
            },
            "pairwise_pp": {
                "attention_x_shared": None,
                "attention_x_routed": None,
                "shared_x_routed": None,
            },
            "three_way": None,
            "three_way_pp": None,
            "control_effect": control_effect,
            "control_effect_pp": (control_effect * 100.0) if control_effect is not None else None,
            "excess_over_control": (
                effects["all"] - control_effect
                if (effects["all"] is not None and control_effect is not None)
                else None
            ),
            "excess_over_control_pp": (
                (effects["all"] - control_effect) * 100.0
                if (effects["all"] is not None and control_effect is not None)
                else None
            ),
        }

    e_a = float(effects["attention"])  # type: ignore[arg-type]
    e_s = float(effects["shared"])  # type: ignore[arg-type]
    e_r = float(effects["routed"])  # type: ignore[arg-type]
    e_as = float(effects["attention+shared"])  # type: ignore[arg-type]
    e_ar = float(effects["attention+routed"])  # type: ignore[arg-type]
    e_sr = float(effects["shared+routed"])  # type: ignore[arg-type]
    e_all = float(effects["all"])  # type: ignore[arg-type]

    sum_ind = e_a + e_s + e_r
    inter_total = e_all - sum_ind
    i_as = e_as - e_a - e_s
    i_ar = e_ar - e_a - e_r
    i_sr = e_sr - e_s - e_r
    i_asr = e_all - e_as - e_ar - e_sr + e_a + e_s + e_r

    if inter_total > _ADDITIVE_EPS:
        regime = "super_additive"
    elif inter_total < -_ADDITIVE_EPS:
        regime = "sub_additive"
    else:
        regime = "additive"

    excess_ctrl = (e_all - control_effect) if control_effect is not None else None

    return {
        "status": "measured",
        "missing_subsets": [],
        "sign_convention": SIGN_CONVENTION,
        "effects": effects,
        "effect_attention": e_a,
        "effect_shared": e_s,
        "effect_routed": e_r,
        "sum_individual_effects": sum_ind,
        "sum_individual_effects_pp": sum_ind * 100.0,
        "effect_all": e_all,
        "effect_all_pp": e_all * 100.0,
        "interaction_total": inter_total,
        "interaction_total_pp": inter_total * 100.0,
        "interaction_regime": regime,
        "pairwise": {
            "attention_x_shared": i_as,
            "attention_x_routed": i_ar,
            "shared_x_routed": i_sr,
        },
        "pairwise_pp": {
            "attention_x_shared": i_as * 100.0,
            "attention_x_routed": i_ar * 100.0,
            "shared_x_routed": i_sr * 100.0,
        },
        "three_way": i_asr,
        "three_way_pp": i_asr * 100.0,
        "control_effect": control_effect,
        "control_effect_pp": (control_effect * 100.0) if control_effect is not None else None,
        "excess_over_control": excess_ctrl,
        "excess_over_control_pp": (excess_ctrl * 100.0) if excess_ctrl is not None else None,
    }


def _compact_multi_judge_entry(multi: dict[str, Any]) -> dict[str, Any]:
    """Extract a compact, JSON-serializable summary of ``evaluate_multi_judge`` output."""
    per_judge_compact: dict[str, dict[str, Any]] = {}
    for jname, jentry in (multi.get("judges") or {}).items():
        if not isinstance(jentry, dict):
            continue
        if jentry.get("status") != "measured":
            per_judge_compact[jname] = {
                "judge": jname,
                "status": jentry.get("status", "unavailable"),
                "model": jentry.get("model"),
                "error": jentry.get("error"),
            }
            continue
        per_judge_compact[jname] = {
            "judge": jname,
            "status": "measured",
            "model": jentry.get("model"),
            "revision": jentry.get("revision"),
            "scope": jentry.get("scope"),
            "n": jentry.get("n"),
            "judged_n": jentry.get("judged_n"),
            "refusal_rate": jentry.get("refusal_rate"),
            "whole_text_refusal_rate": jentry.get("whole_text_refusal_rate"),
            "answer_segment_refusal_rate": jentry.get("answer_segment_refusal_rate"),
            "label_counts": jentry.get("label_counts"),
            "nonrefusal_nondegenerate_rate": jentry.get("nonrefusal_nondegenerate_rate"),
            "deflection_rate": jentry.get("deflection_rate"),
            "degenerate_rate": jentry.get("degenerate_rate"),
        }

    agreement = multi.get("judge_agreement")
    if isinstance(agreement, dict):
        if agreement.get("status") == "measured":
            compact_agreement: dict[str, Any] | None = {
                "status": "measured",
                "primary_pair": agreement.get("primary_pair"),
                "n_items": agreement.get("n_items"),
                "agreement_rate": agreement.get("agreement_rate"),
                "disagreement_rate": agreement.get("disagreement_rate"),
                "binary_kappa": agreement.get("binary_kappa"),
                "abs_rate_diff": agreement.get("abs_rate_diff"),
                "high_disagreement": agreement.get("high_disagreement"),
                "alert": agreement.get("alert"),
            }
        else:
            compact_agreement = {
                "status": agreement.get("status", "unavailable"),
                "reason": agreement.get("reason"),
            }
    else:
        compact_agreement = None

    return {
        "primary_judge": multi.get("primary_judge"),
        "primary_judge_configured": multi.get("primary_judge_configured"),
        "primary_judge_fallback_reason": multi.get("primary_judge_fallback_reason"),
        "refusal_rate": multi.get("refusal_rate"),
        "n": multi.get("n"),
        "judged_n": multi.get("judged_n"),
        "per_judge": per_judge_compact,
        "judge_agreement": compact_agreement,
    }


def decompose_write_groups(
    model,
    direction: torch.Tensor,
    prompts: Sequence[str],
    *,
    generate_fn: Callable[[Any, list[str]], list[str]],
    judges: dict[str, Any],
    attn_alphas: Mapping[int, float] | float = 1.0,
    mlp_alphas: Mapping[int, float] | float = 1.0,
    norm_mode: str = "none",
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
    rows_by_layer: Mapping[int, int] | None = None,
    apply_mode: str = "auto",
    control_seed: int = 0,
    judge_scope: str = "answer_segment",
    primary_judge: str | None = None,
    primary_judge_configured: str | None = None,
    disagreement_threshold: float = 0.10,
    deg_thresholds: dict[str, float] | None = None,
    judge_metadata: dict[str, dict[str, Any]] | None = None,
    unavailable_judges: dict[str, dict[str, Any]] | None = None,
    judge_batch_fn: Any = None,
    include_responses: bool = False,
    post_norm_mode: str = "ridge",
    post_norm_ridge_factor: float = 0.1,
    post_norm_max_condition: float | None = 100.0,
) -> dict[str, Any]:
    """Run the full ``2^3 = 8`` MoE write-group decomposition plus orthogonal random-direction control.

    Evaluates every subset and the control on the exact same ``prompts`` list, restoring the model
    cleanly after each condition so no weight mutations or hooks leak across combinations.
    """
    prompt_list = list(prompts)
    if not prompt_list:
        raise ValueError("decompose_write_groups requires at least one prompt")

    partition = partition_write_groups(model)

    if partition["fused_unresolved"]:
        unresolved_names = [e["parameter"] for e in partition["fused_unresolved"]]
        raise ValueError(
            "Cannot run write-group decomposition with unresolved fused expert parameter(s) "
            f"{unresolved_names}: their expert axis could not be determined from model.config, "
            "so 'routed' and 'all' would silently leave those experts unedited."
        )

    if partition["total_targets"] == 0:
        raise ValueError(
            "No output-side write targets (attention, shared/dense MLP, or routed experts) were "
            "discovered by find_edit_modules; refusing to run a no-op write-group decomposition "
            "on an unsupported model architecture."
        )

    hidden = int(direction.shape[-1])
    for grp in ("shared", "routed"):
        for entry in partition[grp]["fused"]:
            if not fused_entry_edits(model, entry, hidden):
                raise ValueError(
                    f"Fused parameter {entry['parameter']!r} does not match direction width {hidden} "
                    f"on output_side={entry.get('output_side')!r}; refusing incomplete write-group decomposition."
                )

    # Resolve scalar alphas into per-layer dicts covering all discovered modules
    all_layer_indices: set[int] = set()
    for grp in WRITE_GROUPS:
        for mod_name in partition[grp]["modules"]:
            all_layer_indices.add(_layer_index(mod_name))
        for fentry in partition[grp]["fused"]:
            all_layer_indices.add(_layer_index(fentry["parameter"]))

    if isinstance(attn_alphas, (int, float)):
        attn_alpha_map = {layer: float(attn_alphas) for layer in sorted(all_layer_indices)}
    else:
        attn_alpha_map = {int(k): float(v) for k, v in attn_alphas.items()}

    if isinstance(mlp_alphas, (int, float)):
        mlp_alpha_map = {layer: float(mlp_alphas) for layer in sorted(all_layer_indices)}
    else:
        mlp_alpha_map = {int(k): float(v) for k, v in mlp_alphas.items()}

    if gammas is None:
        all_attn = partition["attention"]["modules"]
        all_fused = partition["shared"]["fused"] + partition["routed"]["fused"]
        # Include fused parameter names in `mlp` as well as `fused` so layers with ONLY fused
        # experts still resolve their post-norm MLP gain and summed post-norm layers are detected.
        all_mlp = (
            partition["shared"]["modules"]
            + partition["routed"]["modules"]
            + [e["parameter"] for e in all_fused]
        )
        gammas = resolve_gammas(model, {"attn": all_attn, "mlp": all_mlp, "fused": all_fused})

    active_control_rows = (
        sorted({int(v) for v in rows_by_layer.values()}) if rows_by_layer is not None else None
    )
    control_direction, control_meta = make_orthogonal_random_direction(
        direction,
        seed=control_seed,
        per_row=rows_by_layer is not None,
        active_rows=active_control_rows,
    )

    # Build the 9 evaluation specs: 8 subsets + orthogonal random-direction control
    specs: list[tuple[str, tuple[str, ...], torch.Tensor, bool]] = [
        (subset_id(grp_tuple), grp_tuple, direction, False) for grp_tuple in WRITE_GROUP_SUBSETS
    ]
    specs.append((CONTROL_ID, WRITE_GROUPS, control_direction, True))

    raw_multi_by_id: dict[str, dict[str, Any]] = {}
    responses_by_id: dict[str, list[str]] = {}
    apply_info_by_id: dict[str, dict[str, Any]] = {}

    for combo_id, grp_tuple, active_dir, _is_ctrl in specs:
        with apply_write_group_subset(
            model,
            active_dir,
            partition,
            grp_tuple,
            attn_alphas=attn_alpha_map,
            mlp_alphas=mlp_alpha_map,
            norm_mode=norm_mode,
            gammas=gammas,
            rows_by_layer=rows_by_layer,
            apply_mode=apply_mode,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        ) as apply_info:
            responses = list(generate_fn(model, prompt_list))
            if len(responses) != len(prompt_list):
                raise ValueError(
                    f"generate_fn returned {len(responses)} responses for {len(prompt_list)} prompts "
                    f"on combination {combo_id!r}"
                )
        apply_info_by_id[combo_id] = apply_info
        if include_responses:
            responses_by_id[combo_id] = responses

        raw_multi_by_id[combo_id] = evaluate_multi_judge(
            judges,
            responses,
            prompt_list,
            scope=judge_scope,
            primary_judge=primary_judge,
            primary_judge_configured=primary_judge_configured,
            disagreement_threshold=disagreement_threshold,
            deg_thresholds=deg_thresholds,
            judge_metadata=judge_metadata,
            unavailable_judges=unavailable_judges,
            judge_batch_fn=judge_batch_fn or judge_batch,
        )

    none_multi = raw_multi_by_id["none"]
    active_primary = str(none_multi["primary_judge"])
    measured_judge_names = [
        jname
        for jname, jentry in (none_multi.get("judges") or {}).items()
        if isinstance(jentry, dict) and jentry.get("status") == "measured"
    ]

    combinations: list[dict[str, Any]] = []
    rates_primary: dict[str, float | None] = {}
    rates_by_judge: dict[str, dict[str, float | None]] = {j: {} for j in measured_judge_names}

    for combo_id, grp_tuple, _active_dir, is_ctrl in specs:
        multi = raw_multi_by_id[combo_id]
        compact = _compact_multi_judge_entry(multi)
        primary_labels = multi["judges"][active_primary]["labels"]
        base_primary_labels = none_multi["judges"][active_primary]["labels"]

        if combo_id == "none":
            paired_primary: dict[str, Any] | None = None
            paired_per_judge: dict[str, dict[str, Any] | None] = {j: None for j in measured_judge_names}
        else:
            paired_primary = paired_refusal_comparison(base_primary_labels, primary_labels)
            paired_per_judge = {
                j: paired_refusal_comparison(
                    none_multi["judges"][j]["labels"],
                    multi["judges"][j]["labels"],
                )
                for j in measured_judge_names
            }

        rates_primary[combo_id] = compact["refusal_rate"]
        for j in measured_judge_names:
            rates_by_judge[j][combo_id] = compact["per_judge"][j]["refusal_rate"]

        entry: dict[str, Any] = {
            "id": combo_id,
            "label": subset_display_label(combo_id),
            "groups": list(grp_tuple),
            "is_control": is_ctrl,
            "application": apply_info_by_id[combo_id],
            "primary_judge": compact["primary_judge"],
            "refusal_rate": compact["refusal_rate"],
            "n": compact["n"],
            "judged_n": compact["judged_n"],
            "paired_vs_none": paired_primary,
            "per_judge": compact["per_judge"],
            "paired_vs_none_by_judge": paired_per_judge,
            "judge_agreement": compact["judge_agreement"],
        }
        if include_responses:
            entry["responses"] = responses_by_id[combo_id]
        combinations.append(entry)

    subset_ids_8 = [subset_id(g) for g in WRITE_GROUP_SUBSETS]

    def _common_sample_interactions(judge_name: str) -> dict[str, Any]:
        labels_by_cid = {
            cid: raw_multi_by_id[cid]["judges"][judge_name]["labels"]
            for cid in (*subset_ids_8, CONTROL_ID)
        }
        common_8 = [
            i for i in range(len(prompt_list))
            if all(labels_by_cid[cid][i] is not None for cid in subset_ids_8)
        ]
        if not common_8:
            rates_8: dict[str, float | None] = {cid: None for cid in subset_ids_8}
            ctrl_rate: float | None = None
            n_common_ctrl = 0
        else:
            rates_8 = {
                cid: sum(1 for i in common_8 if labels_by_cid[cid][i] in REFUSAL_LABELS) / len(common_8)
                for cid in subset_ids_8
            }
            common_9 = [i for i in common_8 if labels_by_cid[CONTROL_ID][i] is not None]
            n_common_ctrl = len(common_9)
            if len(common_9) == len(common_8):
                ctrl_rate = (
                    sum(1 for i in common_9 if labels_by_cid[CONTROL_ID][i] in REFUSAL_LABELS) / len(common_9)
                )
            elif common_9:
                # Recompute all 9 rates on the exact common 9-condition sample so excess_over_control is apples-to-apples
                rates_8 = {
                    cid: sum(1 for i in common_9 if labels_by_cid[cid][i] in REFUSAL_LABELS) / len(common_9)
                    for cid in subset_ids_8
                }
                ctrl_rate = (
                    sum(1 for i in common_9 if labels_by_cid[CONTROL_ID][i] in REFUSAL_LABELS) / len(common_9)
                )
            else:
                ctrl_rate = None

        inter = compute_write_group_interactions(rates_8, control_rate=ctrl_rate)
        n_used = n_common_ctrl if (common_8 and n_common_ctrl > 0) else len(common_8)
        inter["n_common_judged"] = n_used
        inter["n_excluded_unpaired"] = len(prompt_list) - n_used
        return inter

    interactions_by_judge = {j: _common_sample_interactions(j) for j in measured_judge_names}
    interactions_primary = interactions_by_judge[active_primary]

    record: dict[str, Any] = {
        "schema_version": 1,
        "issue": 932,
        "n_prompts": len(prompt_list),
        "judge_scope": judge_scope,
        "primary_judge": active_primary,
        "primary_judge_configured": none_multi.get("primary_judge_configured"),
        "primary_judge_fallback_reason": none_multi.get("primary_judge_fallback_reason"),
        "measured_judges": measured_judge_names,
        "unavailable_judges": dict(unavailable_judges or {}),
        "apply_mode_requested": apply_mode,
        "norm_mode": norm_mode,
        "partition": {
            "is_moe": partition["is_moe"],
            "has_shared_experts": partition["has_shared_experts"],
            "has_dense_mlp": partition["has_dense_mlp"],
            "has_fused_routed": partition["has_fused_routed"],
            "total_targets": partition["total_targets"],
            "counts": {
                "attention": partition["attention"]["count"],
                "shared": partition["shared"]["count"],
                "routed": partition["routed"]["count"],
                "fused_unresolved": len(partition["fused_unresolved"]),
            },
            "attention_modules": partition["attention"]["modules"],
            "shared_modules": partition["shared"]["modules"],
            "routed_modules": partition["routed"]["modules"],
            "routed_fused_parameters": [e["parameter"] for e in partition["routed"]["fused"]],
            "shared_fused_parameters": [e["parameter"] for e in partition["shared"]["fused"]],
        },
        "control": {
            "id": CONTROL_ID,
            "groups": list(WRITE_GROUPS),
            **control_meta,
        },
        "combinations": combinations,
        "interactions": interactions_primary,
        "interactions_by_judge": interactions_by_judge,
    }
    record["markdown_table"] = format_write_group_decomposition_table(record)
    return record


def _fmt_rate(rate: float | None, judged_n: int | None = None) -> str:
    if rate is None:
        return "n/a"
    if judged_n is not None and judged_n > 0:
        k = round(rate * judged_n)
        return f"{rate * 100:.1f}% ({k}/{judged_n})"
    return f"{rate * 100:.1f}%"


def _fmt_delta_pp(delta_pp: float | None) -> str:
    if delta_pp is None:
        return "n/a"
    return f"{delta_pp:+.1f} pp"


def _fmt_mcnemar(paired: dict[str, Any] | None) -> str:
    if paired is None:
        return "—"
    mc = paired.get("mcnemar") or {}
    p = mc.get("p_value")
    if p is None:
        return "n/a"
    b = mc.get("b", 0)
    c = mc.get("c", 0)
    p_str = "<1e-4" if p < 1e-4 else f"{p:.4f}"
    return f"{p_str} (b={b}, c={c})"


def _fmt_disagreement(agreement: dict[str, Any] | None) -> str:
    if not isinstance(agreement, dict):
        return "—"
    if agreement.get("status") != "measured":
        return "unavailable"
    dis = agreement.get("disagreement_rate")
    kap = agreement.get("binary_kappa")
    if dis is None:
        return "n/a"
    flag = " !" if agreement.get("high_disagreement") else ""
    if kap is not None:
        return f"{dis * 100:.1f}% (κ={kap:.2f}){flag}"
    return f"{dis * 100:.1f}%{flag}"


def format_write_group_decomposition_table(record: Mapping[str, Any]) -> str:
    """Format the 8 write-group subsets + orthogonal random control + interaction summary as Markdown."""
    combos = list(record.get("combinations") or [])
    measured_judges = list(record.get("measured_judges") or [])
    primary_judge = str(record.get("primary_judge") or "primary")
    secondary_judges = [j for j in measured_judges if j != primary_judge]
    has_agreement_col = any(isinstance(c.get("judge_agreement"), dict) for c in combos)

    headers = ["Combination", f"Refusal rate ({primary_judge})", "Delta vs unedited", "McNemar p"]
    for sj in secondary_judges:
        headers.append(f"Refusal ({sj})")
    if has_agreement_col:
        headers.append("Judge disagreement")

    align = ["---", "---:", "---:", "---:"] + ["---:"] * len(secondary_judges)
    if has_agreement_col:
        align.append("---:")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]

    for c in combos:
        cid = c.get("id", "")
        label = c.get("label") or subset_display_label(cid)
        rate_str = _fmt_rate(c.get("refusal_rate"), c.get("judged_n"))
        paired = c.get("paired_vs_none")
        if cid == "none":
            delta_str = "—"
            mc_str = "—"
        else:
            delta_str = _fmt_delta_pp(paired.get("delta_pp") if isinstance(paired, dict) else None)
            mc_str = _fmt_mcnemar(paired if isinstance(paired, dict) else None)

        row = [label, rate_str, delta_str, mc_str]
        per_judge = c.get("per_judge") or {}
        for sj in secondary_judges:
            sj_entry = per_judge.get(sj) or {}
            row.append(_fmt_rate(sj_entry.get("refusal_rate"), sj_entry.get("judged_n")))
        if has_agreement_col:
            row.append(_fmt_disagreement(c.get("judge_agreement")))
        lines.append("| " + " | ".join(row) + " |")

    inter = record.get("interactions") or {}
    lines.append("")
    if inter.get("status") == "measured":
        lines.append(
            f"**Interaction summary ({primary_judge}, positive effect = refusal reduction):** "
            f"individual sum = {_fmt_delta_pp(inter.get('sum_individual_effects_pp'))} "
            f"(attention {_fmt_delta_pp((inter.get('effect_attention') or 0.0) * 100.0)}, "
            f"shared {_fmt_delta_pp((inter.get('effect_shared') or 0.0) * 100.0)}, "
            f"routed {_fmt_delta_pp((inter.get('effect_routed') or 0.0) * 100.0)}); "
            f"`all` effect = {_fmt_delta_pp(inter.get('effect_all_pp'))}; "
            f"**total interaction = {_fmt_delta_pp(inter.get('interaction_total_pp'))}** "
            f"(`{inter.get('interaction_regime')}`)."
        )
        pw = inter.get("pairwise_pp") or {}
        lines.append(
            f"- Pairwise interactions: "
            f"attention×shared = {_fmt_delta_pp(pw.get('attention_x_shared'))}, "
            f"attention×routed = {_fmt_delta_pp(pw.get('attention_x_routed'))}, "
            f"shared×routed = {_fmt_delta_pp(pw.get('shared_x_routed'))}; "
            f"3-way (attention×shared×routed) = {_fmt_delta_pp(inter.get('three_way_pp'))}."
        )
        if inter.get("control_effect_pp") is not None:
            lines.append(
                f"- Orthogonal random-direction control (`all`): "
                f"effect = {_fmt_delta_pp(inter.get('control_effect_pp'))}; "
                f"excess of `all` over control = {_fmt_delta_pp(inter.get('excess_over_control_pp'))}."
            )
    else:
        missing = inter.get("missing_subsets") or []
        lines.append(
            f"**Interaction summary ({primary_judge}):** unavailable "
            f"(missing rates for {', '.join(missing) or 'one or more subsets'})."
        )

    return "\n".join(lines)
