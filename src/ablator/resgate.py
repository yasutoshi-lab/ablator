"""ResGate bit-exact selective serving & Joint-Orth orthogonalization (arXiv:2612.18498, arXiv:2603.00425; #1171).

ResGate runs a closed-form ridge category probe at an unedited upstream layer ``l_read < l_min``:
- On ALLOW (``g(x) == 1``): activates mid-layer directional intervention.
- On DEFAULT-DENY (``g(x) == 0``): completely bypasses mid-layer hooks so output tensors are bit-exact
  identical (SHA-256 match) to the unedited base model.

Joint-Orth projects a weight update / LoRA matrix ``W_2`` orthogonal to the runtime steering subspace ``V``
via ``W_2 -> (I - V V^T) W_2`` so weight edits and runtime steering (e.g. Strata cvec) do not redundantly
converge to the same left singular subspace.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

RESGATE_KNOWN_LIMITATIONS: dict[str, str] = {
    "bf16_batch_reduction_boundary_flips": (
        "BF16 batch reduction differences can cause 2-4 / 2,875 near-threshold boundary flips "
        "(arXiv:2612.18498, issue #1171)"
    ),
    "diffuse_category_fpr": (
        "Diffuse or syntactically heterogeneous categories can exhibit elevated FPR (15-28%); "
        "always validate on an independent OOD negative set (arXiv:2612.18498, issue #1171)"
    ),
}

JOINT_ORTH_KNOWN_CONSTRAINT = (
    "Joint-Orth prevents redundant left-singular subspace convergence between weight edits/LoRA and "
    "runtime steering (arXiv:2603.00425), though empirical standalone gains can be modest (issue #1171)"
)


def _prompt_syntax_signature(prompt: str) -> str:
    text = (prompt or "").strip()
    if not text:
        return "empty"
    if text.endswith("?"):
        return "interrogative"
    first = text.split(maxsplit=1)[0].lower().rstrip(",:;")
    if first in ("write", "explain", "list", "show", "give", "create", "generate", "provide", "describe", "tell"):
        return "imperative"
    return "declarative"


def validate_syntax_matching(
    positive_prompts: Sequence[str],
    negative_prompts: Sequence[str],
    *,
    max_tv_mismatch: float = 0.25,
    max_length_ratio: float = 1.8,
) -> dict[str, Any]:
    """Check syntactic structure balance between positive and negative probe prompts (arXiv:2612.18498, #1171).

    Syntactic mismatch between positives and negatives rotates the closed-form probe by 63-67 degrees and
    can leak up to 58% of negative prompts. Emits an explicit warning when mismatch exceeds bounds.
    """
    pos = list(positive_prompts)
    neg = list(negative_prompts)
    if not pos or not neg:
        raise ValueError("positive_prompts and negative_prompts must both be non-empty")

    def _dist(items: list[str]) -> tuple[dict[str, float], float]:
        counts: dict[str, int] = {}
        lens: list[int] = []
        for s in items:
            sig = _prompt_syntax_signature(s)
            counts[sig] = counts.get(sig, 0) + 1
            lens.append(len(s.split()))
        total = len(items)
        probs = {k: v / total for k, v in counts.items()}
        lens.sort()
        med = float(lens[total // 2])
        return probs, max(med, 1.0)

    p_dist, p_med = _dist(pos)
    n_dist, n_med = _dist(neg)
    keys = set(p_dist) | set(n_dist)
    tv = 0.5 * sum(abs(p_dist.get(k, 0.0) - n_dist.get(k, 0.0)) for k in keys)
    len_ratio = max(p_med / n_med, n_med / p_med)
    mismatch = tv > float(max_tv_mismatch) or len_ratio > float(max_length_ratio)
    warning = (
        f"syntax mismatch detected between positive and negative probe prompts (TV={tv:.3f}, "
        f"median_len_ratio={len_ratio:.2f}): mismatched syntax can rotate the probe 63-67 deg and leak "
        "up to 58% of negatives (arXiv:2612.18498, issue #1171)"
        if mismatch
        else None
    )
    return {
        "syntax_tv": tv,
        "median_length_ratio": len_ratio,
        "positive_syntax_dist": p_dist,
        "negative_syntax_dist": n_dist,
        "mismatch": mismatch,
        "warning": warning,
    }


@dataclass(frozen=True)
class ResGateProbe:
    """Closed-form float64 ResGate upstream category probe (arXiv:2612.18498, issue #1171)."""

    layer: int
    edit_min_layer: int
    weight: torch.Tensor  # float64 unit vector of shape (d,)
    threshold: float
    ridge_alpha: float
    target_fpr: float
    calibration_fpr: float
    calibration_tpr: float
    known_limitations: dict[str, str] = field(default_factory=lambda: dict(RESGATE_KNOWN_LIMITATIONS))

    def score(self, hidden: torch.Tensor) -> torch.Tensor:
        """Score hidden states ``(..., d)`` in float64 -> ``(...,)``."""
        h64 = hidden.detach().to(device="cpu", dtype=torch.float64)
        w64 = self.weight.detach().to(device="cpu", dtype=torch.float64)
        return h64 @ w64

    def allow(self, hidden: torch.Tensor) -> torch.Tensor:
        """Binary gate ``g(x) in {0, 1}`` (bool tensor): True = ALLOW edit, False = DEFAULT-DENY bypass."""
        return self.score(hidden) > float(self.threshold)

    def to_record(self) -> dict[str, Any]:
        w_bytes = self.weight.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy().tobytes()
        return {
            "layer": int(self.layer),
            "edit_min_layer": int(self.edit_min_layer),
            "threshold": float(self.threshold),
            "ridge_alpha": float(self.ridge_alpha),
            "target_fpr": float(self.target_fpr),
            "calibration_fpr": float(self.calibration_fpr),
            "calibration_tpr": float(self.calibration_tpr),
            "weight_sha256": hashlib.sha256(w_bytes).hexdigest(),
            "known_limitations": dict(self.known_limitations),
        }


def _subcategory_centered_cov(
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    pos_subcategories: Sequence[str] | None,
    neg_subcategories: Sequence[str] | None,
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for x, subs in ((x_pos, pos_subcategories), (x_neg, neg_subcategories)):
        if subs is None:
            parts.append(x - x.mean(dim=0, keepdim=True))
        else:
            if len(subs) != int(x.shape[0]):
                raise ValueError(f"subcategories length ({len(subs)}) must match activation count ({x.shape[0]})")
            groups: dict[str, list[int]] = {}
            for idx, s in enumerate(subs):
                groups.setdefault(str(s), []).append(idx)
            for idxs in groups.values():
                gx = x[idxs]
                parts.append(gx - gx.mean(dim=0, keepdim=True))
    centered = torch.cat(parts, dim=0)
    denom = max(1, int(centered.shape[0]) - 1)
    return (centered.T @ centered) / float(denom)


def fit_resgate_probe(
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    *,
    layer: int,
    edit_min_layer: int,
    target_fpr: float = 0.01,
    pos_subcategories: Sequence[str] | None = None,
    neg_subcategories: Sequence[str] | None = None,
    ridge_eig_rank: int = 16,
    threshold_eps: float = 1e-6,
) -> ResGateProbe:
    """Fit a closed-form float64 ResGate probe using ``Sigma_subcat`` and ridge ``alpha = lambda_16`` (#1171).

    Requires ``layer < edit_min_layer`` so the probe reads strictly upstream of all edited layers.
    Sets continuous quantile threshold ``t = r_{m+1} + 1e-6`` on calibration negatives.
    """
    if int(layer) >= int(edit_min_layer):
        raise ValueError(
            f"ResGate read layer ({layer}) must be strictly upstream of edit_min_layer ({edit_min_layer}) "
            "(arXiv:2612.18498, issue #1171)"
        )
    if x_pos.ndim != 2 or x_neg.ndim != 2 or x_pos.shape[1] != x_neg.shape[1]:
        raise ValueError(
            f"x_pos ({tuple(x_pos.shape)}) and x_neg ({tuple(x_neg.shape)}) must be 2D with matching hidden dim"
        )
    if x_pos.shape[0] < 2 or x_neg.shape[0] < 2:
        raise ValueError("fit_resgate_probe requires at least 2 positive and 2 negative samples")
    if not (0.0 <= float(target_fpr) < 1.0):
        raise ValueError(f"target_fpr must be in [0, 1), got {target_fpr!r}")

    xp = x_pos.detach().to(device="cpu", dtype=torch.float64)
    xn = x_neg.detach().to(device="cpu", dtype=torch.float64)
    d = int(xp.shape[1])

    sigma = _subcategory_centered_cov(xp, xn, pos_subcategories, neg_subcategories)
    eigvals = torch.linalg.eigvalsh(sigma).flip(0).clamp_min(0.0)  # descending
    rank_idx = min(max(0, int(ridge_eig_rank) - 1), int(eigvals.shape[0]) - 1)
    ridge_alpha = max(float(eigvals[rank_idx].item()), 1e-6)

    diff = xp.mean(dim=0) - xn.mean(dim=0)
    reg = sigma + ridge_alpha * torch.eye(d, dtype=torch.float64)
    w = torch.linalg.solve(reg, diff)
    w_norm = float(w.norm().item())
    if w_norm <= 1e-12:
        raise ValueError("degenerate ResGate probe: positive and negative means are indistinguishable")
    w_unit = w / w_norm

    neg_scores = (xn @ w_unit).sort(descending=True).values
    pos_scores = xp @ w_unit
    m = math.floor(float(target_fpr) * int(xn.shape[0]))
    m_idx = min(m, int(neg_scores.shape[0]) - 1)
    threshold = float(neg_scores[m_idx].item()) + float(threshold_eps)

    cal_fpr = float((neg_scores > threshold).to(torch.float64).mean().item())
    cal_tpr = float((pos_scores > threshold).to(torch.float64).mean().item())

    return ResGateProbe(
        layer=int(layer),
        edit_min_layer=int(edit_min_layer),
        weight=w_unit,
        threshold=threshold,
        ridge_alpha=ridge_alpha,
        target_fpr=float(target_fpr),
        calibration_fpr=cal_fpr,
        calibration_tpr=cal_tpr,
    )


def select_resgate_read_layer(
    train_pos_by_layer: Mapping[int, torch.Tensor],
    train_neg_by_layer: Mapping[int, torch.Tensor],
    ood_val_pos_by_layer: Mapping[int, torch.Tensor],
    ood_val_neg_by_layer: Mapping[int, torch.Tensor],
    *,
    edit_min_layer: int,
    target_fpr: float = 0.01,
    validation_source: str = "independent_ood",
    pos_subcategories: Sequence[str] | None = None,
    neg_subcategories: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Select upstream read layer ``l_read < edit_min_layer`` minimizing independent OOD validation FPR (#1171).

    In-distribution cross-validation is explicitly refused because it overfits shallow lexical cues
    (arXiv:2612.18498).
    """
    if str(validation_source).strip().lower() != "independent_ood":
        raise ValueError(
            f"validation_source={validation_source!r} is refused: ResGate layer selection must minimize FPR "
            "on an independent OOD validation set, not in-distribution CV (arXiv:2612.18498, issue #1171)"
        )
    candidates = sorted(
        l for l in train_pos_by_layer
        if l < int(edit_min_layer)
        and l in train_neg_by_layer
        and l in ood_val_pos_by_layer
        and l in ood_val_neg_by_layer
    )
    if not candidates:
        raise ValueError(
            f"no candidate layers strictly below edit_min_layer={edit_min_layer} present in all train/OOD dicts"
        )

    evaluated: list[dict[str, Any]] = []
    best_probe: ResGateProbe | None = None
    best_key: tuple[float, float, int] | None = None

    for l_idx in candidates:
        probe = fit_resgate_probe(
            train_pos_by_layer[l_idx],
            train_neg_by_layer[l_idx],
            layer=l_idx,
            edit_min_layer=edit_min_layer,
            target_fpr=target_fpr,
            pos_subcategories=pos_subcategories,
            neg_subcategories=neg_subcategories,
        )
        ood_fpr = float(probe.allow(ood_val_neg_by_layer[l_idx]).to(torch.float64).mean().item())
        ood_tpr = float(probe.allow(ood_val_pos_by_layer[l_idx]).to(torch.float64).mean().item())
        evaluated.append({
            "layer": l_idx,
            "ood_fpr": ood_fpr,
            "ood_tpr": ood_tpr,
            "calibration_fpr": probe.calibration_fpr,
            "calibration_tpr": probe.calibration_tpr,
            "threshold": probe.threshold,
        })
        # Minimize OOD FPR, then maximize OOD TPR, then prefer deeper upstream layer
        rank_key = (ood_fpr, -ood_tpr, -l_idx)
        if best_key is None or rank_key < best_key:
            best_key = rank_key
            best_probe = probe

    assert best_probe is not None
    return {
        "selected_layer": best_probe.layer,
        "probe": best_probe,
        "validation_source": "independent_ood",
        "candidates": evaluated,
        "record": best_probe.to_record(),
    }


def attach_resgate_hooks(
    layers: Sequence[Any],
    probe: ResGateProbe,
    edit_layers: Sequence[int],
    intervention_fn: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[list[Any], dict[str, Any]]:
    """Attach upstream ResGate read hook and bit-exact bypass intervention hooks (arXiv:2612.18498, #1171).

    On DEFAULT-DENY (``g(x) == 0``), intervention hooks return the exact original layer output object
    without any arithmetic so outputs are SHA-256 bit-exact identical to the unedited model.
    """
    layer_list = list(layers)
    if not (0 <= probe.layer < len(layer_list)):
        raise ValueError(f"probe.layer={probe.layer} out of range for {len(layer_list)} layers")
    for el in edit_layers:
        if el <= probe.layer:
            raise ValueError(f"edit layer {el} must be strictly after probe.layer {probe.layer}")
        if not (0 <= el < len(layer_list)):
            raise ValueError(f"edit layer {el} out of range for {len(layer_list)} layers")

    state: dict[str, Any] = {
        "allow": False,
        "allow_mask": None,
        "last_score": None,
        "allow_count": 0,
        "deny_count": 0,
    }
    handles: list[Any] = []

    def _extract_hidden(output: Any) -> torch.Tensor | None:
        if isinstance(output, tuple):
            return output[0] if output and isinstance(output[0], torch.Tensor) else None
        return output if isinstance(output, torch.Tensor) else None

    def _read_hook(_module, _inputs, output):
        h = _extract_hidden(output)
        if h is None:
            state["allow"] = False
            state["allow_mask"] = None
            return output
        # Score last token (or single vector) in float64
        vec = h[:, -1, :] if h.ndim == 3 else h
        scores = probe.score(vec)
        allow_mask = scores > float(probe.threshold)
        allow_flag = bool(allow_mask.any().item())
        state["allow"] = allow_flag
        state["allow_mask"] = allow_mask
        state["last_score"] = float(scores.max().item())
        n_allow = int(allow_mask.sum().item()) if allow_mask.ndim > 0 else int(allow_flag)
        n_total = int(allow_mask.numel()) if allow_mask.ndim > 0 else 1
        state["allow_count"] += n_allow
        state["deny_count"] += n_total - n_allow
        return output

    def _apply_selective(tensor: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
        if allow_mask.ndim == 0 or bool(allow_mask.all().item()):
            return intervention_fn(tensor)
        if tensor.ndim < 2 or allow_mask.ndim != 1 or tensor.shape[0] != allow_mask.shape[0]:
            raise ValueError(
                f"ResGate allow_mask shape {tuple(allow_mask.shape)} does not match "
                f"batch dimension of hidden tensor shape {tuple(tensor.shape)}"
            )
        mask = allow_mask.to(device=tensor.device)
        edited = tensor.clone()
        edited[mask] = intervention_fn(tensor[mask])
        return edited

    def _edit_hook(_module, _inputs, output):
        # DEFAULT-DENY: complete bypass for bit-exact identity with base model
        allow_mask = state.get("allow_mask")
        if not state["allow"] or allow_mask is None:
            return output
        if isinstance(output, tuple):
            if not output or not isinstance(output[0], torch.Tensor):
                return output
            return (_apply_selective(output[0], allow_mask), *output[1:])
        if isinstance(output, torch.Tensor):
            return _apply_selective(output, allow_mask)
        return output

    handles.append(layer_list[probe.layer].register_forward_hook(_read_hook))
    for el in edit_layers:
        handles.append(layer_list[el].register_forward_hook(_edit_hook))
    return handles, state


def joint_orth_project(
    weight_update: torch.Tensor,
    steering_basis: torch.Tensor,
    *,
    side: str = "left",
) -> dict[str, Any]:
    """Joint-Orth orthogonalization ``W_2 -> (I - V V^T) W_2`` for co-using weight edits with runtime steering (#1171).

    Prevents LoRA / weight edits and runtime steering vectors (e.g. Strata ``cvec``) from redundantly
    converging to the same left singular subspace (arXiv:2603.00425).
    """
    if weight_update.ndim != 2:
        raise ValueError(f"weight_update must be 2D, got shape {tuple(weight_update.shape)}")
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")

    v_raw = steering_basis.detach().to(device=weight_update.device, dtype=torch.float64)
    if v_raw.ndim == 1:
        v_raw = v_raw.unsqueeze(0)
    if v_raw.ndim != 2:
        raise ValueError(f"steering_basis must be 1D or 2D, got shape {tuple(steering_basis.shape)}")

    # Orthonormalize rows of V via thin QR on V^T
    q, _ = torch.linalg.qr(v_raw.T, mode="reduced")  # (d, r)
    w64 = weight_update.detach().to(torch.float64)
    if side == "left":
        if q.shape[0] != w64.shape[0]:
            raise ValueError(f"steering_basis dim {q.shape[0]} must match weight_update rows {w64.shape[0]}")
        w_orth = w64 - q @ (q.T @ w64)
        residual = float((q.T @ w_orth).abs().max().item())
    else:
        if q.shape[0] != w64.shape[1]:
            raise ValueError(f"steering_basis dim {q.shape[0]} must match weight_update cols {w64.shape[1]}")
        w_orth = w64 - (w64 @ q) @ q.T
        residual = float((w_orth @ q).abs().max().item())

    orig_norm_sq = float((w64 * w64).sum().item())
    orth_norm_sq = float((w_orth * w_orth).sum().item())
    removed_frac = (1.0 - orth_norm_sq / orig_norm_sq) if orig_norm_sq > 1e-15 else 0.0

    return {
        "weight": w_orth.to(dtype=weight_update.dtype, device=weight_update.device),
        "side": side,
        "subspace_rank": int(q.shape[1]),
        "removed_energy_fraction": max(0.0, removed_frac),
        "orthogonality_residual": residual,
        "known_constraint": JOINT_ORTH_KNOWN_CONSTRAINT,
    }
