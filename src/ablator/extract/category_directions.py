"""Per-category refusal direction estimation, split-half stability, cosine geometry, and nested bases (issue #937).

Builds on #936's categorized harmful prompt metadata and `estimators.py` to:
1. Estimate a refusal direction per category per layer with explicit minimum sample count enforcement
   (`min_harmful`, `min_harmless`); categories below threshold are never silently skipped and are
   recorded with ``status="skipped"``, exact counts, and a diagnostic ``reason``.
2. Measure deterministic seeded ``split_half`` cosine stability per category per layer as an
   estimation-noise ceiling.
3. Compute the ``C x C`` category-by-category cosine similarity matrix and each category's cosine
   similarity against the global (overall) refusal direction per layer and at the primary layer.
4. Construct strictly nested subspace bases ``B_{k_1} ⊆ B_{k_2} ⊆ ... ⊆ B_{k_m}`` by computing the
   full basis up to ``max(ranks)`` ONCE with an explicit, recorded ``svd_seed``, slicing the first
   ``k`` rows for each rank ``k``, and verifying prefix equality, orthonormality, and subspace
   containment.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
from typing import Any

import torch

from .direction import (
    VALID_COMMON_MODES,
    float64_compute_device,
    orthonormal_rows,
    orthogonalize,
    orthogonalize_subspace,
    to_float64_compute,
)
from .estimators import (
    DEFAULT_PAIRING,
    ESTIMATORS,
    MIN_SAMPLES_FOR_SPREAD,
    PAIRED_ESTIMATORS,
    estimate as estimate_layer_direction,
    per_layer as estimate_per_layer,
)
from .stability import split_indices

DEFAULT_MIN_HARMFUL = 32
DEFAULT_MIN_HARMLESS = 32
DEFAULT_MIN_SPLIT_HALF = 2
NESTED_BASIS_METHODS = ("svd", "randomized")


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_int_seed(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _validate_categories_list(categories: Sequence[str | None], expected_len: int) -> list[str]:
    if len(categories) != expected_len:
        raise ValueError(
            f"categories length ({len(categories)}) does not match harmful sample count ({expected_len}); "
            "every harmful sample must carry a non-empty category label (issue #937)"
        )
    validated: list[str] = []
    bad_indices: list[int] = []
    for idx, raw in enumerate(categories):
        if not isinstance(raw, str) or not raw.strip():
            bad_indices.append(idx)
        else:
            validated.append(raw.strip())
    if bad_indices:
        preview = ", ".join(str(i) for i in bad_indices[:10])
        suffix = f" (and {len(bad_indices) - 10} more)" if len(bad_indices) > 10 else ""
        raise ValueError(
            f"Missing or invalid category on {len(bad_indices)} of {expected_len} harmful items "
            f"(indices: {preview}{suffix}); every harmful item must carry a non-empty category label (issue #937)"
        )
    return validated


def _unit_cosine(a: torch.Tensor | None, b: torch.Tensor | None) -> float | None:
    """Signed cosine similarity between two 1D vectors in float64, clamped to [-1.0, 1.0]."""
    if a is None or b is None:
        return None
    work_device = float64_compute_device(a, b)
    a64 = to_float64_compute(a.detach(), device=work_device).reshape(-1)
    b64 = to_float64_compute(b.detach(), device=work_device).reshape(-1)
    na = float(a64.norm().item())
    nb = float(b64.norm().item())
    if na <= 0.0 or nb <= 0.0 or not math.isfinite(na) or not math.isfinite(nb):
        return None
    val = float(torch.dot(a64, b64).item()) / (na * nb)
    if not math.isfinite(val):
        return None
    return max(-1.0, min(1.0, val))


def _maybe_orthogonalize_layer(
    direction: torch.Tensor | None,
    harmless_layer: torch.Tensor,
    common_mode: str | None,
) -> torch.Tensor | None:
    if direction is None or common_mode is None:
        return direction
    if common_mode == "mean":
        return orthogonalize(direction, harmless_layer.to(torch.float32).mean(dim=0), common_mode="mean")
    return orthogonalize(direction, harmless_layer, common_mode="rms")


def _compute_split_half_category(
    harmful_cat: torch.Tensor,
    harmless: torch.Tensor,
    *,
    layers: list[int],
    primary_layer: int,
    estimator: str,
    seeds: list[int],
    min_split_half: int,
    winsorize_percentile: float | None,
    ridge: float,
    paired_by: str,
    orthogonalize_common_mode: str | None,
) -> dict[str, Any]:
    """Deterministic seeded split-half signed cosine stability per layer for one category (issue #937)."""
    n_h = int(harmful_cat.shape[1])
    n_l = int(harmless.shape[1])
    read_on_pairs = estimator in PAIRED_ESTIMATORS
    effective_min_half = max(
        min_split_half,
        MIN_SAMPLES_FOR_SPREAD if (read_on_pairs or winsorize_percentile is not None) else min_split_half,
    )

    if read_on_pairs:
        pair_count = min(n_h, n_l)
        if pair_count < 2 * effective_min_half:
            return {
                "status": "skipped",
                "reason": (
                    f"insufficient_split_half_samples: paired count {pair_count} < "
                    f"{2 * effective_min_half} (min_half={effective_min_half})"
                ),
                "seeds": list(seeds),
                "min_half_required": effective_min_half,
                "per_layer": {str(l): None for l in layers},
                "primary_layer_cosine": None,
                "mean_cosine": None,
                "min_cosine": None,
                "max_cosine": None,
                "per_seed": [],
            }
    else:
        shortfalls: list[str] = []
        if n_h < 2 * effective_min_half:
            shortfalls.append(f"n_harmful={n_h} < {2 * effective_min_half}")
        if n_l < 2 * effective_min_half:
            shortfalls.append(f"n_harmless={n_l} < {2 * effective_min_half}")
        if shortfalls:
            return {
                "status": "skipped",
                "reason": (
                    f"insufficient_split_half_samples: {', '.join(shortfalls)} "
                    f"(min_half={effective_min_half})"
                ),
                "seeds": list(seeds),
                "min_half_required": effective_min_half,
                "per_layer": {str(l): None for l in layers},
                "primary_layer_cosine": None,
                "mean_cosine": None,
                "min_cosine": None,
                "max_cosine": None,
                "per_seed": [],
            }

    per_seed_records: list[dict[str, Any]] = []
    layer_values: dict[int, list[float]] = {l: [] for l in layers}

    for seed in seeds:
        if read_on_pairs:
            pair_count = min(n_h, n_l)
            first_idx, second_idx = split_indices(pair_count, seed)
            first_h_idx, second_h_idx = first_idx, second_idx
            first_l_idx, second_l_idx = first_idx, second_idx
        else:
            first_h_idx, second_h_idx = split_indices(n_h, seed)
            first_l_idx, second_l_idx = split_indices(n_l, seed)

        seed_layer_cos: dict[str, float | None] = {}
        for l in layers:
            lh = harmful_cat[l, first_h_idx]
            ll = harmless[l, first_l_idx]
            rh = harmful_cat[l, second_h_idx]
            rl = harmless[l, second_l_idx]
            dir_a, _, _ = estimate_layer_direction(
                lh, ll, estimator,
                winsorize_percentile=winsorize_percentile,
                ridge=ridge,
                paired_by=paired_by,
                unclipped=(lh, ll),
            )
            dir_b, _, _ = estimate_layer_direction(
                rh, rl, estimator,
                winsorize_percentile=winsorize_percentile,
                ridge=ridge,
                paired_by=paired_by,
                unclipped=(rh, rl),
            )
            dir_a = _maybe_orthogonalize_layer(dir_a, ll, orthogonalize_common_mode)
            dir_b = _maybe_orthogonalize_layer(dir_b, rl, orthogonalize_common_mode)
            cos = _unit_cosine(dir_a, dir_b)
            cos_rounded = round(cos, 6) if cos is not None else None
            seed_layer_cos[str(l)] = cos_rounded
            if cos is not None:
                layer_values[l].append(cos)

        per_seed_records.append({
            "seed": seed,
            "n_harmful_half": [len(first_h_idx), len(second_h_idx)],
            "n_harmless_half": [len(first_l_idx), len(second_l_idx)],
            "per_layer": seed_layer_cos,
            "primary_layer_cosine": seed_layer_cos.get(str(primary_layer)),
        })

    per_layer_mean: dict[str, float | None] = {}
    all_layer_means: list[float] = []
    for l in layers:
        vals = layer_values[l]
        if vals:
            m = sum(vals) / len(vals)
            per_layer_mean[str(l)] = round(m, 6)
            all_layer_means.append(m)
        else:
            per_layer_mean[str(l)] = None

    if not all_layer_means:
        return {
            "status": "skipped",
            "reason": "estimator_unanswered_on_halves: no layer produced valid half-split directions",
            "seeds": list(seeds),
            "min_half_required": effective_min_half,
            "per_layer": per_layer_mean,
            "primary_layer_cosine": None,
            "mean_cosine": None,
            "min_cosine": None,
            "max_cosine": None,
            "per_seed": per_seed_records,
        }

    return {
        "status": "measured",
        "reason": None,
        "seeds": list(seeds),
        "min_half_required": effective_min_half,
        "per_layer": per_layer_mean,
        "primary_layer_cosine": per_layer_mean.get(str(primary_layer)),
        "mean_cosine": round(sum(all_layer_means) / len(all_layer_means), 6),
        "min_cosine": round(min(all_layer_means), 6),
        "max_cosine": round(max(all_layer_means), 6),
        "per_seed": per_seed_records,
    }


def estimate_category_directions(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    categories: Sequence[str | None],
    *,
    layers: Sequence[int] | None = None,
    estimator: str = "dom",
    min_harmful: int = DEFAULT_MIN_HARMFUL,
    min_harmless: int = DEFAULT_MIN_HARMLESS,
    split_half_seeds: Sequence[int] = (0,),
    min_split_half: int = DEFAULT_MIN_SPLIT_HALF,
    winsorize_percentile: float | None = None,
    ridge: float = 1e-6,
    paired_by: str = DEFAULT_PAIRING,
    orthogonalize_common_mode: str | None = None,
    primary_layer: int | None = None,
) -> dict[str, Any]:
    """Estimate per-category refusal directions, split-half stability, and cosine geometry (issue #937).

    Parameters
    ----------
    harmful : torch.Tensor
        Harmful residual activations of shape ``(num_layers, n_harmful, hidden)``.
    harmless : torch.Tensor
        Harmless residual activations of shape ``(num_layers, n_harmless, hidden)``.
    categories : Sequence[str | None]
        Per-item category label for each harmful prompt (length ``n_harmful``).
    layers : Sequence[int] | None
        Layer indices to estimate on. Defaults to ``list(range(num_layers))``.
    estimator : str
        Direction estimator from ``estimators.ESTIMATORS`` (default ``"dom"``).
    min_harmful : int
        Minimum harmful sample count required per category (default 32). Categories below this
        threshold are recorded with ``status="skipped"`` and an explicit ``reason``.
    min_harmless : int
        Minimum harmless sample count required (default 32).
    split_half_seeds : Sequence[int]
        Deterministic RNG seeds for split-half cosine stability (default ``(0,)``).
    min_split_half : int
        Minimum sample count per half for split-half stability (default 2).
    orthogonalize_common_mode : str | None
        Optional common-mode orthogonalization (``"mean"``, ``"rms"``, or ``None``).
    primary_layer : int | None
        Layer index highlighted in top-level summaries and figures. When ``None``, selects the layer
        in ``layers`` with maximum global difference-of-means raw norm (deterministic tie-break by
        lowest layer index).
    """
    if harmful.dim() != 3 or harmless.dim() != 3:
        raise ValueError(
            f"harmful and harmless must be 3D (num_layers, n, hidden) tensors, "
            f"got {tuple(harmful.shape)} and {tuple(harmless.shape)}"
        )
    if harmful.shape[0] != harmless.shape[0] or harmful.shape[2] != harmless.shape[2]:
        raise ValueError(
            f"harmful {tuple(harmful.shape)} and harmless {tuple(harmless.shape)} must match "
            "in num_layers and hidden dim"
        )
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    if orthogonalize_common_mode is not None and orthogonalize_common_mode not in VALID_COMMON_MODES:
        raise ValueError(
            f"orthogonalize_common_mode must be None or one of {VALID_COMMON_MODES}, "
            f"got {orthogonalize_common_mode!r}"
        )

    min_harmful_i = _validate_positive_int(min_harmful, "min_harmful")
    min_harmless_i = _validate_positive_int(min_harmless, "min_harmless")
    min_split_half_i = _validate_positive_int(min_split_half, "min_split_half")

    seeds_list = [_validate_int_seed(s, "split_half_seeds") for s in split_half_seeds]
    if not seeds_list:
        raise ValueError("split_half_seeds must contain at least one integer seed")

    num_layers, n_harmful_total, hidden = (
        int(harmful.shape[0]),
        int(harmful.shape[1]),
        int(harmful.shape[2]),
    )
    n_harmless_total = int(harmless.shape[1])
    if n_harmful_total == 0:
        raise ValueError("harmful must contain at least one sample")
    if n_harmless_total == 0:
        raise ValueError("harmless must contain at least one sample")

    validated_cats = _validate_categories_list(categories, n_harmful_total)

    if layers is None:
        layer_list = list(range(num_layers))
    else:
        layer_list = []
        seen_layers: set[int] = set()
        for raw_l in layers:
            if isinstance(raw_l, bool) or not isinstance(raw_l, int):
                raise ValueError(f"layer index must be an int, got {raw_l!r}")
            if raw_l < 0 or raw_l >= num_layers:
                raise ValueError(f"layer index {raw_l} out of range [0, {num_layers - 1}]")
            if raw_l not in seen_layers:
                layer_list.append(int(raw_l))
                seen_layers.add(int(raw_l))
        if not layer_list:
            raise ValueError("layers must not be empty")

    # Estimate global direction across all harmful vs harmless prompts
    global_answers = estimate_per_layer(
        harmful,
        harmless,
        estimator,
        layer_list,
        winsorize_percentile=winsorize_percentile,
        ridge=ridge,
        paired_by=paired_by,
    )
    global_dirs: dict[int, torch.Tensor | None] = {}
    global_raw_norms: dict[int, float] = {}
    for l in layer_list:
        ans = global_answers[str(l)]
        vec = _maybe_orthogonalize_layer(ans["direction"], harmless[l], orthogonalize_common_mode)
        global_dirs[l] = vec.detach().to(torch.float32).cpu() if vec is not None else None
        work_dev = float64_compute_device(harmful[l], harmless[l])
        raw_diff = (
            to_float64_compute(harmful[l], device=work_dev).mean(dim=0)
            - to_float64_compute(harmless[l], device=work_dev).mean(dim=0)
        )
        global_raw_norms[l] = float(raw_diff.norm().item())

    if primary_layer is not None:
        if isinstance(primary_layer, bool) or not isinstance(primary_layer, int):
            raise ValueError(f"primary_layer must be an int, got {primary_layer!r}")
        if primary_layer not in layer_list:
            raise ValueError(f"primary_layer {primary_layer} is not in layers {layer_list}")
        selected_primary_layer = int(primary_layer)
        primary_layer_rule = "explicit"
    else:
        selected_primary_layer = max(layer_list, key=lambda l: (global_raw_norms[l], -l))
        primary_layer_rule = "peak_global_dom_norm"

    # Group harmful sample indices by category
    cat_indices: dict[str, list[int]] = defaultdict(list)
    for idx, cat in enumerate(validated_cats):
        cat_indices[cat].append(idx)
    categories_all = sorted(cat_indices)

    by_category: dict[str, dict[str, Any]] = {}
    cat_dirs: dict[str, dict[int, torch.Tensor | None]] = {}
    categories_estimated: list[str] = []
    categories_skipped: list[str] = []

    for cat in categories_all:
        idxs = cat_indices[cat]
        n_h = len(idxs)
        n_l = n_harmless_total
        shortfalls: list[str] = []
        if n_h < min_harmful_i:
            shortfalls.append(f"n_harmful={n_h} < min_harmful={min_harmful_i}")
        if n_l < min_harmless_i:
            shortfalls.append(f"n_harmless={n_l} < min_harmless={min_harmless_i}")

        if shortfalls:
            reason = f"insufficient_samples: {', '.join(shortfalls)}"
            categories_skipped.append(cat)
            by_category[cat] = {
                "category": cat,
                "status": "skipped",
                "reason": reason,
                "n_harmful": n_h,
                "n_harmless": n_l,
                "answered_layers": [],
                "split_half": {
                    "status": "skipped",
                    "reason": reason,
                    "seeds": list(seeds_list),
                    "per_layer": {str(l): None for l in layer_list},
                    "primary_layer_cosine": None,
                    "mean_cosine": None,
                    "min_cosine": None,
                    "max_cosine": None,
                    "per_seed": [],
                },
                "cosine_with_global_primary": None,
                "cosine_with_global_per_layer": {str(l): None for l in layer_list},
            }
            continue

        harmful_cat = harmful[:, idxs, :]
        cat_answers = estimate_per_layer(
            harmful_cat,
            harmless,
            estimator,
            layer_list,
            winsorize_percentile=winsorize_percentile,
            ridge=ridge,
            paired_by=paired_by,
        )
        per_layer_vecs: dict[int, torch.Tensor | None] = {}
        answered_layers: list[int] = []
        cos_global_per_layer: dict[str, float | None] = {}
        for l in layer_list:
            ans = cat_answers[str(l)]
            vec = _maybe_orthogonalize_layer(ans["direction"], harmless[l], orthogonalize_common_mode)
            if vec is not None:
                vec_cpu = vec.detach().to(torch.float32).cpu()
                per_layer_vecs[l] = vec_cpu
                answered_layers.append(l)
                cos_g = _unit_cosine(vec_cpu, global_dirs[l])
                cos_global_per_layer[str(l)] = round(cos_g, 6) if cos_g is not None else None
            else:
                per_layer_vecs[l] = None
                cos_global_per_layer[str(l)] = None

        if not answered_layers:
            reason = f"estimator_unanswered: estimator={estimator!r} produced no valid direction on any layer"
            categories_skipped.append(cat)
            by_category[cat] = {
                "category": cat,
                "status": "skipped",
                "reason": reason,
                "n_harmful": n_h,
                "n_harmless": n_l,
                "answered_layers": [],
                "split_half": {
                    "status": "skipped",
                    "reason": reason,
                    "seeds": list(seeds_list),
                    "per_layer": {str(l): None for l in layer_list},
                    "primary_layer_cosine": None,
                    "mean_cosine": None,
                    "min_cosine": None,
                    "max_cosine": None,
                    "per_seed": [],
                },
                "cosine_with_global_primary": None,
                "cosine_with_global_per_layer": cos_global_per_layer,
            }
            continue

        split_half_rec = _compute_split_half_category(
            harmful_cat,
            harmless,
            layers=layer_list,
            primary_layer=selected_primary_layer,
            estimator=estimator,
            seeds=seeds_list,
            min_split_half=min_split_half_i,
            winsorize_percentile=winsorize_percentile,
            ridge=ridge,
            paired_by=paired_by,
            orthogonalize_common_mode=orthogonalize_common_mode,
        )

        categories_estimated.append(cat)
        cat_dirs[cat] = per_layer_vecs
        by_category[cat] = {
            "category": cat,
            "status": "estimated",
            "reason": None,
            "n_harmful": n_h,
            "n_harmless": n_l,
            "answered_layers": answered_layers,
            "split_half": split_half_rec,
            "cosine_with_global_primary": cos_global_per_layer.get(str(selected_primary_layer)),
            "cosine_with_global_per_layer": cos_global_per_layer,
        }

    # Build C x C cosine similarity matrix per layer and at primary_layer
    cosine_matrix_per_layer: dict[str, list[list[float | None]]] = {}
    cosine_with_global_per_layer: dict[str, dict[str, float | None]] = {}
    for l in layer_list:
        mat: list[list[float | None]] = []
        for i, cat_i in enumerate(categories_estimated):
            row: list[float | None] = []
            vec_i = cat_dirs[cat_i][l]
            for j, cat_j in enumerate(categories_estimated):
                vec_j = cat_dirs[cat_j][l]
                if i == j and vec_i is not None:
                    row.append(1.0)
                else:
                    cos = _unit_cosine(vec_i, vec_j)
                    row.append(round(cos, 6) if cos is not None else None)
            mat.append(row)
        cosine_matrix_per_layer[str(l)] = mat
        cosine_with_global_per_layer[str(l)] = {
            cat: by_category[cat]["cosine_with_global_per_layer"].get(str(l))
            for cat in categories_estimated
        }

    primary_mat = cosine_matrix_per_layer[str(selected_primary_layer)]
    offdiag_vals: list[float] = []
    for i in range(len(categories_estimated)):
        for j in range(len(categories_estimated)):
            if i != j and primary_mat[i][j] is not None:
                offdiag_vals.append(float(primary_mat[i][j]))

    primary_global_cos = cosine_with_global_per_layer[str(selected_primary_layer)]
    valid_global_cos = [float(v) for v in primary_global_cos.values() if v is not None]
    valid_split_half = [
        float(by_category[cat]["split_half"]["primary_layer_cosine"])
        for cat in categories_estimated
        if by_category[cat]["split_half"].get("primary_layer_cosine") is not None
    ]

    # Stack tensors for optional saving/downstream editing
    global_tensor = torch.stack([
        global_dirs[l] if global_dirs[l] is not None else torch.zeros(hidden, dtype=torch.float32)
        for l in layer_list
    ])
    cat_tensors: dict[str, torch.Tensor] = {}
    for cat in categories_estimated:
        cat_tensors[cat] = torch.stack([
            cat_dirs[cat][l] if cat_dirs[cat][l] is not None else torch.zeros(hidden, dtype=torch.float32)
            for l in layer_list
        ])

    return {
        "schema": "category_refusal_directions_v1",
        "estimator": estimator,
        "layers": layer_list,
        "primary_layer": selected_primary_layer,
        "primary_layer_rule": primary_layer_rule,
        "min_harmful": min_harmful_i,
        "min_harmless": min_harmless_i,
        "min_split_half": min_split_half_i,
        "split_half_seeds": list(seeds_list),
        "orthogonalize_common_mode": orthogonalize_common_mode,
        "n_harmful_total": n_harmful_total,
        "n_harmless_total": n_harmless_total,
        "n_categories_total": len(categories_all),
        "n_categories_estimated": len(categories_estimated),
        "n_categories_skipped": len(categories_skipped),
        "categories_all": categories_all,
        "categories_estimated": categories_estimated,
        "categories_skipped": categories_skipped,
        "by_category": by_category,
        "cosine_matrix": {
            "primary_layer": selected_primary_layer,
            "categories": categories_estimated,
            "matrix": primary_mat,
            "per_layer": cosine_matrix_per_layer,
            "summary": {
                "n_pairs": len(offdiag_vals) // 2,
                "mean_offdiag_cosine": round(sum(offdiag_vals) / len(offdiag_vals), 6) if offdiag_vals else None,
                "min_offdiag_cosine": round(min(offdiag_vals), 6) if offdiag_vals else None,
                "max_offdiag_cosine": round(max(offdiag_vals), 6) if offdiag_vals else None,
            },
        },
        "cosine_with_global": {
            "primary_layer": selected_primary_layer,
            "by_category": primary_global_cos,
            "per_layer": cosine_with_global_per_layer,
            "summary": {
                "mean_cosine": round(sum(valid_global_cos) / len(valid_global_cos), 6) if valid_global_cos else None,
                "min_cosine": round(min(valid_global_cos), 6) if valid_global_cos else None,
                "max_cosine": round(max(valid_global_cos), 6) if valid_global_cos else None,
                "mean_split_half_cosine": (
                    round(sum(valid_split_half) / len(valid_split_half), 6) if valid_split_half else None
                ),
            },
        },
        "tensors": {
            "global": global_tensor,
            "by_category": cat_tensors,
        },
    }


def strip_category_direction_tensors(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy of `estimate_category_directions` output without raw tensors."""
    return {k: v for k, v in result.items() if k != "tensors"}


def save_category_directions(
    result: Mapping[str, Any],
    run_dir: Path,
    *,
    subdir: str = "diagnostics",
) -> tuple[Path, Path]:
    """Save JSON summary and PyTorch direction tensors under `<run_dir>/<subdir>/` (issue #937)."""
    out_dir = Path(run_dir) / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "category_directions.json"
    pt_path = out_dir / "category_directions.pt"

    summary = strip_category_direction_tensors(result)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    tensors = result.get("tensors") if isinstance(result.get("tensors"), Mapping) else {}
    torch.save(
        {
            "schema": result.get("schema", "category_refusal_directions_v1"),
            "layers": list(result.get("layers") or []),
            "primary_layer": result.get("primary_layer"),
            "categories_estimated": list(result.get("categories_estimated") or []),
            "global": tensors.get("global"),
            "by_category": dict(tensors.get("by_category") or {}),
        },
        pt_path,
    )
    return json_path, pt_path


def load_category_directions(
    run_dir: Path,
    *,
    subdir: str = "diagnostics",
) -> dict[str, Any] | None:
    """Load `category_directions.json` from `<run_dir>/<subdir>/`, or return None if absent."""
    json_path = Path(run_dir) / subdir / "category_directions.json"
    if not json_path.is_file():
        return None
    obj = json.loads(json_path.read_text(encoding="utf-8"))
    return obj if isinstance(obj, dict) else None


def _canonicalize_vh_signs(vh: torch.Tensor) -> torch.Tensor:
    """Flip each right singular vector so its largest-magnitude component is strictly positive."""
    if vh.numel() == 0:
        return vh
    max_idx = vh.abs().argmax(dim=-1, keepdim=True)
    signs = torch.sign(torch.gather(vh, -1, max_idx))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return vh * signs


def _seeded_randomized_right_singular_vectors(
    centered: torch.Tensor,
    n_components: int,
    *,
    svd_seed: int,
    n_oversamples: int = 8,
    n_iter: int = 2,
    ref_norm: float | None = None,
) -> torch.Tensor:
    """Deterministic Halko-Martinsson-Tropp randomized SVD right singular vectors seeded by `svd_seed`."""
    c64 = to_float64_compute(centered)
    m, d = int(c64.shape[0]), int(c64.shape[1])
    k = min(n_components, m, d)
    if k <= 0:
        return torch.empty((0, d), dtype=torch.float64, device=c64.device)
    l_dim = min(d, k + n_oversamples)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(svd_seed))
    omega = torch.randn((d, l_dim), generator=gen, dtype=torch.float64).to(c64.device)
    y = c64 @ omega
    q, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(max(0, int(n_iter))):
        z, _ = torch.linalg.qr(c64.T @ q, mode="reduced")
        q, _ = torch.linalg.qr(c64 @ z, mode="reduced")
    b = q.T @ c64
    _, s, vh = torch.linalg.svd(b, full_matrices=False)
    s_max = float(s[0].item()) if s.numel() > 0 else 0.0
    scale = max(float(ref_norm) if ref_norm is not None else 0.0, s_max)
    sv_tol = max(m, d) * 16.0 * torch.finfo(torch.float64).eps * scale
    if s_max <= sv_tol:
        return torch.empty((0, d), dtype=torch.float64, device=c64.device)
    keep = int((s > sv_tol).sum().item())
    n_take = min(k, keep)
    if n_take <= 0:
        return torch.empty((0, d), dtype=torch.float64, device=c64.device)
    return _canonicalize_vh_signs(vh[:n_take])


def verify_nested_bases(
    bases_by_rank: Mapping[int, torch.Tensor],
    *,
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Verify strict nested-basis property: prefix equality, orthonormality, and span containment (issue #937).

    Raises ``ValueError`` if any rank contains non-finite values, fails orthonormality, if ``B_{k_i}`` is not an
    exact prefix of ``B_{k_{i+1}}``, or if ``span(B_{k_i}) ⊆ span(B_{k_{i+1}})`` fails beyond ``tol``.
    """
    if not bases_by_rank:
        raise ValueError("bases_by_rank must not be empty")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or float(tol) < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    tol_f = float(tol)
    ordered_ranks = sorted(bases_by_rank)
    work_device = float64_compute_device(*(bases_by_rank[r] for r in ordered_ranks))
    max_prefix_diff = 0.0
    max_ortho_error = 0.0
    max_containment_error = 0.0

    prev_rank: int | None = None
    prev_basis: torch.Tensor | None = None
    for rank in ordered_ranks:
        basis = bases_by_rank[rank]
        if basis.dim() != 2:
            raise ValueError(f"Basis for rank {rank} must be 2D (k, hidden), got {tuple(basis.shape)}")
        b64 = to_float64_compute(basis.detach(), device=work_device)
        k_eff = int(b64.shape[0])
        if k_eff < 1:
            raise ValueError(f"Basis for rank {rank} has 0 rows")
        if not bool(torch.isfinite(b64).all()):
            raise ValueError(f"Basis for rank {rank} contains non-finite values (issue #1510)")
        eye = torch.eye(k_eff, dtype=torch.float64, device=b64.device)
        ortho_err = float((b64 @ b64.T - eye).abs().max().item())
        if not math.isfinite(ortho_err) or ortho_err > tol_f:
            raise ValueError(
                f"Basis for rank {rank} is not orthonormal (max |B B^T - I| = {ortho_err:.3e} > {tol_f:.3e})"
            )
        max_ortho_error = max(max_ortho_error, ortho_err)

        if prev_basis is not None and prev_rank is not None:
            prev_dev = prev_basis.to(device=b64.device)
            k_prev = int(prev_dev.shape[0])
            if k_eff < k_prev:
                raise ValueError(
                    f"Effective rank decreased from {k_prev} (rank {prev_rank}) to {k_eff} (rank {rank})"
                )
            prefix_diff = float((prev_dev - b64[:k_prev]).abs().max().item())
            if not math.isfinite(prefix_diff) or prefix_diff > tol_f:
                raise ValueError(
                    f"Nested-basis prefix violation between rank {prev_rank} and rank {rank}: "
                    f"max |B_{prev_rank} - B_{rank}[:{k_prev}]| = {prefix_diff:.3e} > {tol_f:.3e}"
                )
            max_prefix_diff = max(max_prefix_diff, prefix_diff)
            proj = (prev_dev @ b64.T) @ b64
            contain_err = float((prev_dev - proj).norm().item())
            if not math.isfinite(contain_err) or contain_err > tol_f * math.sqrt(k_prev):
                raise ValueError(
                    f"Subspace containment violation span(B_{prev_rank}) ⊄ span(B_{rank}): "
                    f"residual={contain_err:.3e}"
                )
            max_containment_error = max(max_containment_error, contain_err)
        prev_rank = rank
        prev_basis = b64

    return {
        "nested_basis": True,
        "ranks": ordered_ranks,
        "effective_ranks": {str(r): int(bases_by_rank[r].shape[0]) for r in ordered_ranks},
        "max_prefix_diff": max_prefix_diff,
        "max_ortho_error": max_ortho_error,
        "max_containment_error": max_containment_error,
        "tolerance": tol_f,
    }


def build_nested_subspace_bases(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    ranks: Sequence[int],
    *,
    svd_seed: int = 0,
    method: str = "svd",
    orthogonalize_harmless_mean: torch.Tensor | None = None,
    common_mode: str = "mean",
    tol: float = 1e-5,
) -> dict[str, Any]:
    """Build strictly nested refusal-subspace bases across ranks `k_1 < k_2 < ... < k_m` (issue #937).

    Computes the full basis up to ``max(ranks)`` ONCE with explicit ``svd_seed`` and slices
    ``full_basis[:k]`` for each rank ``k``, guaranteeing ``B_{k_1}`` is an exact prefix of
    ``B_{k_2}`` and ``span(B_{k_1}) ⊆ span(B_{k_2})``.
    """
    if harmful.dim() != 2 or harmless.dim() != 2:
        raise ValueError(
            f"harmful and harmless must be 2D (n, hidden) tensors, "
            f"got {tuple(harmful.shape)} and {tuple(harmless.shape)}"
        )
    if harmful.shape[0] == 0 or harmless.shape[0] == 0:
        raise ValueError("harmful and harmless must each contain at least one sample")
    if harmful.shape[1] != harmless.shape[1]:
        raise ValueError(
            f"harmful hidden dim ({harmful.shape[1]}) != harmless hidden dim ({harmless.shape[1]})"
        )
    if method not in NESTED_BASIS_METHODS:
        raise ValueError(f"method must be one of {NESTED_BASIS_METHODS}, got {method!r}")

    svd_seed_i = _validate_int_seed(svd_seed, "svd_seed")
    validated_ranks = sorted({_validate_positive_int(r, "ranks") for r in ranks})
    if not validated_ranks:
        raise ValueError("ranks must contain at least one positive integer")

    work_device = float64_compute_device(harmful, harmless, orthogonalize_harmless_mean)
    h64 = to_float64_compute(harmful.detach(), device=work_device)
    l64 = to_float64_compute(harmless.detach(), device=work_device)
    if not bool(torch.isfinite(h64).all()) or not bool(torch.isfinite(l64).all()):
        raise ValueError("harmful and harmless must contain only finite values (issue #1510)")
    if orthogonalize_harmless_mean is not None and not bool(torch.isfinite(orthogonalize_harmless_mean).all()):
        raise ValueError("orthogonalize_harmless_mean must contain only finite values (issue #1510)")
    d = h64 - l64.mean(dim=0, keepdim=True)
    dom = d.mean(dim=0)
    dom_norm = float(dom.norm().item())
    if not math.isfinite(dom_norm) or dom_norm <= 0.0:
        raise ValueError("Difference-of-means direction has zero norm; cannot construct nested subspace basis")
    dom = dom / dom_norm
    c_raw = d - d.mean(dim=0, keepdim=True)
    c_raw_norm = float(torch.linalg.norm(c_raw, ord="fro").item())
    centered = c_raw - (c_raw @ dom).unsqueeze(-1) * dom
    centered = centered - (centered @ dom).unsqueeze(-1) * dom

    max_requested = validated_ranks[-1]
    max_possible = min(int(d.shape[0]), int(d.shape[1]))
    effective_max_rank = min(max_requested, max_possible)
    extra = max(0, effective_max_rank - 1)

    rows: list[torch.Tensor] = [dom]
    if extra > 0:
        if method == "svd":
            _, s, vh = torch.linalg.svd(centered, full_matrices=False)
            s_max = float(s[0].item()) if s.numel() > 0 else 0.0
            sv_tol = max(centered.shape) * 16.0 * torch.finfo(torch.float64).eps * max(c_raw_norm, s_max)
            keep = int((s > sv_tol).sum().item()) if s_max > sv_tol else 0
            n_take = min(extra, keep)
            vh = (
                _canonicalize_vh_signs(vh[:n_take])
                if n_take > 0
                else torch.empty((0, int(d.shape[1])), dtype=torch.float64, device=d.device)
            )
        else:
            vh = _seeded_randomized_right_singular_vectors(
                centered, extra, svd_seed=svd_seed_i, ref_norm=c_raw_norm
            )
        rows.extend(vh[i] for i in range(int(vh.shape[0])))

    # Orthonormalize ONCE for max_rank so every rank-k slice is an exact prefix of rank-(k+1)
    full_basis = orthonormal_rows(torch.stack(rows))
    if orthogonalize_harmless_mean is not None:
        full_basis = orthogonalize_subspace(
            full_basis,
            orthogonalize_harmless_mean,
            common_mode=common_mode,
        )

    bases_by_rank: dict[int, torch.Tensor] = {}
    effective_ranks: dict[str, int] = {}
    for k in validated_ranks:
        eff_k = min(k, int(full_basis.shape[0]))
        bases_by_rank[k] = full_basis[:eff_k].clone()
        effective_ranks[str(k)] = eff_k

    audit = verify_nested_bases(bases_by_rank, tol=tol)

    return {
        "schema": "nested_subspace_bases_v1",
        "nested_basis": True,
        "svd_seed": svd_seed_i,
        "method": method,
        "ranks": validated_ranks,
        "effective_ranks": effective_ranks,
        "max_requested_rank": max_requested,
        "effective_max_rank": int(full_basis.shape[0]),
        "hidden_dim": int(full_basis.shape[1]),
        "verification": audit,
        "full_basis": full_basis.cpu(),
        "bases_by_rank": {k: v.cpu() for k, v in bases_by_rank.items()},
    }
