"""Refusal-direction estimation: difference-of-means + optional orthogonalization."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import torch


VALID_COMMON_MODES = ("mean", "rms")


def _rms_common_mode_f64(activations: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute the RMS-normalized common mode μ̂₋ in float64 without intermediate dtype rounding."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps!r}")
    if activations.dim() not in (1, 2, 3):
        raise ValueError(f"activations must be 1D, 2D, or 3D, got shape {tuple(activations.shape)}")
    if activations.dim() >= 2 and activations.shape[-2] == 0:
        raise ValueError(f"activations has no samples along the sample dimension: shape {tuple(activations.shape)}")
    if activations.shape[-1] == 0:
        raise ValueError(f"activations has zero hidden dimension: shape {tuple(activations.shape)}")

    x = activations.to(torch.float64)
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True))
    normalized = torch.where(rms > eps, x / rms.clamp_min(eps), torch.zeros_like(x))
    mean = normalized if activations.dim() == 1 else normalized.mean(dim=-2)
    norm = mean.norm(dim=-1, keepdim=True)
    return torch.where(norm > eps, mean / norm.clamp_min(eps), torch.zeros_like(mean))


def rms_common_mode(activations: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """RMS-normalized common-mode direction μ̂₋ = unit(E[h / rms(h)]) (Centered Ablation, issue #1117).

    Accepts benign/harmless activations of shape:
      - (hidden,): a single state -> returns (hidden,)
      - (N, hidden): N states at one layer -> returns (hidden,)
      - (L, N, hidden): N states per layer -> returns (L, hidden)

    Each row is divided by its own root-mean-square in float64 so high-norm outlier states do not
    dominate the common mode. Zero-norm (or sub-`eps`) rows contribute zero without producing NaNs,
    and an all-zero / cancelled mean returns a zero vector cleanly.
    """
    out_dtype = activations.dtype if activations.is_floating_point() else torch.float32
    return _rms_common_mode_f64(activations, eps=eps).to(out_dtype)


def difference_of_means(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """Per-layer mean difference r[l] = mean(harmful[l]) - mean(harmless[l]), L2-normalized.

    Inputs: (num_layers + 1, N, hidden). Returns (num_layers + 1, hidden).
    """
    mean_diff = harmful.mean(dim=1) - harmless.mean(dim=1)
    return mean_diff / mean_diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def orthogonalize(
    direction: torch.Tensor,
    harmless_mean: torch.Tensor,
    *,
    common_mode: str = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Remove the harmless common-mode component: r <- normalize(r - (r.g) g).

    `common_mode="mean"` (default) preserves the existing behavior: `harmless_mean` is one mean vector
    `(hidden,)`, one per row of `direction` `(L, hidden)` (issue #249), or raw activations `(L, N, hidden)`.
    `common_mode="rms"` computes Centered Ablation's RMS-normalized benign common mode
    μ̂₋ = unit(E[h / rms(h)]) from raw benign activations `(N, hidden)` or `(L, N, hidden)` (issue #1117).

    Keeps the refusal direction from also removing the general "harmless
    conversational" mode (Orion-zhen lineage, docs/pipeline.md 4.2 [2]).
    """
    if common_mode not in VALID_COMMON_MODES:
        raise ValueError(f"Unknown common_mode {common_mode!r}; expected one of {VALID_COMMON_MODES}")

    if common_mode == "rms":
        mode = _rms_common_mode_f64(harmless_mean, eps=eps).to(device=direction.device)
        d64 = direction.to(torch.float64)
        if mode.dim() == 2:
            if d64.dim() != 2 or d64.shape[0] != mode.shape[0]:
                raise ValueError(
                    f"per-row RMS common mode shape {tuple(mode.shape)} does not match direction shape "
                    f"{tuple(direction.shape)}"
                )
            proj = (d64 * mode).sum(dim=-1, keepdim=True) * mode
        else:
            if d64.dim() == 2:
                proj = (d64 @ mode).unsqueeze(-1) * mode
            else:
                proj = (d64 @ mode) * mode
        out = d64 - proj
        out = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
        return out.to(out_dtype)

    if harmless_mean.dim() == 3:
        harmless_mean = harmless_mean.mean(dim=1)
    if harmless_mean.dim() == 2:
        # One mean per row: each layer's direction is read against the harmless mode of the same layer, not
        # against another layer's residual (issue #249).
        g = harmless_mean / harmless_mean.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        proj = (direction * g).sum(dim=-1, keepdim=True) * g
    else:
        g = harmless_mean / harmless_mean.norm().clamp_min(1e-12)
        proj = (direction @ g).unsqueeze(-1) * g  # (L+1, 1) * (hidden,)
    out = direction - proj
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def centered_orthogonalize(direction: torch.Tensor, harmless: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Orthogonalize `direction` against the RMS-normalized benign common mode μ̂₋ (issue #1117)."""
    return orthogonalize(direction, harmless, common_mode="rms", eps=eps)


def orthonormal_rows(rows: torch.Tensor) -> torch.Tensor:
    """The rows re-orthonormalized in order (QR), each kept pointing the way its input row did (issue #843).

    QR leaves the sign of each column of Q to the factorization: Householder QR can put a negative diagonal in R, and
    the column then points against its input. A projection on the whole subspace does not care, but the clamped form
    reads a signed component and takes out only what lies past a level on the refusal side, so row 0 has to point the
    way the mean difference (or the method's direction) does. Each row is turned so that R's diagonal is positive,
    which makes row i's inner product with input row i positive.
    """
    q, r = torch.linalg.qr(rows.to(torch.float32).T)  # (hidden, rank)
    signs = torch.sign(torch.diagonal(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return (q * signs).T


def subspace_basis(harmful: torch.Tensor, harmless: torch.Tensor, rank: int) -> torch.Tensor:
    """Orthonormal refusal-subspace basis at one layer.

    Row 0 is the difference-of-means direction (the rank-1 baseline, so
    rank=1 reproduces the plain edit exactly); rows 1..rank-1 are the top
    singular vectors of the *centered* difference samples d_i = harmful_i -
    mean(harmless), i.e. the directions of variation around the DoM direction
    where diffusely-aligned refusal hides. Re-orthonormalized (QR) with the
    DoM direction first.
    """
    d = harmful - harmless.mean(dim=0, keepdim=True)
    dom = d.mean(dim=0)
    dom = dom / dom.norm().clamp_min(1e-12)
    centered = d - d.mean(dim=0, keepdim=True)
    rank = min(max(rank, 1), d.shape[0], d.shape[1])
    extra = rank - 1
    rows = [dom]
    if extra > 0:
        _, _, vh = torch.linalg.svd(centered.to(torch.float32), full_matrices=False)
        rows.extend(vh[:extra])
    return orthonormal_rows(torch.stack(rows))


def orthogonalize_subspace(
    basis: torch.Tensor,
    harmless_mean: torch.Tensor,
    *,
    common_mode: str = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Remove the harmless common-mode component from every basis vector, then
    re-orthonormalize (QR) so the subspace edit stays well-defined.

    `common_mode="mean"` (default) removes `harmless_mean` (1D vector or 2D `(N, hidden)` samples averaged).
    `common_mode="rms"` removes the RMS-normalized common mode μ̂₋ from `(N, hidden)` benign activations
    (issue #1117).
    """
    if common_mode not in VALID_COMMON_MODES:
        raise ValueError(f"Unknown common_mode {common_mode!r}; expected one of {VALID_COMMON_MODES}")
    if common_mode == "rms":
        g = _rms_common_mode_f64(harmless_mean, eps=eps).to(device=basis.device)
        if g.dim() != 1:
            raise ValueError(
                f"orthogonalize_subspace expects a single layer's benign activations (1D or 2D), "
                f"got shape {tuple(harmless_mean.shape)}"
            )
        b64 = basis.to(torch.float64)
        proj = b64 @ g
        out = (b64 - proj.unsqueeze(-1) * g).to(basis.dtype if basis.is_floating_point() else torch.float32)
        return orthonormal_rows(out)
    mode = harmless_mean.mean(dim=0) if harmless_mean.dim() == 2 else harmless_mean
    g = mode / mode.norm().clamp_min(1e-12)
    proj = basis @ g
    out = basis - proj.unsqueeze(-1) * g
    return orthonormal_rows(out)


def capability_subspace(states: torch.Tensor, components: int) -> torch.Tensor:
    """Top-K principal subspace of capability-prompt hidden states at one layer.

    states: (N, hidden) samples. Returns C of shape (K, hidden) with
    orthonormal rows — the directions capability processing most relies on.
    """
    x = states.to(torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    components = max(1, min(components, x.shape[0] - 1, x.shape[1]))
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:components]


def build_concept_atoms(
    atom_pairs: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Build the concept-atom matrix A_SC in R^{d x m} from named (pos, neg) activation contrast pairs.

    Implements Surgical Refusal Ablation's Shield (logic/math/coding/curiosity) and Confound
    (negation/affirmative/style) atom construction (arXiv:2601.08489; issue #1121). Each pair's
    difference-in-means is computed in float64 and L2-normalized into a unit column vector.
    Pairs whose difference-in-means has norm <= `eps` are skipped cleanly without producing NaNs.
    """
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or float(eps) < 0.0
    ):
        raise ValueError(f"eps must be finite and >= 0.0, got {eps!r}")
    if not atom_pairs:
        raise ValueError("atom_pairs must be non-empty")

    eps_f = float(eps)
    atoms: list[torch.Tensor] = []
    hidden_dim: int | None = None
    out_dtype: torch.dtype | None = None
    out_device: torch.device | None = None

    for name, pair in atom_pairs.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"atom_pairs[{name!r}] must be a (pos, neg) tuple of tensors")
        pos, neg = pair
        for side, tensor in (("pos", pos), ("neg", neg)):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"atom_pairs[{name!r}].{side} must be a torch.Tensor")
            if tensor.dim() not in (1, 2):
                raise ValueError(
                    f"atom_pairs[{name!r}].{side} must be 1D or 2D, got shape {tuple(tensor.shape)}"
                )
            if tensor.dim() == 2 and tensor.shape[0] == 0:
                raise ValueError(
                    f"atom_pairs[{name!r}].{side} has no samples: shape {tuple(tensor.shape)}"
                )
            if tensor.shape[-1] == 0:
                raise ValueError(
                    f"atom_pairs[{name!r}].{side} has zero hidden dimension: shape {tuple(tensor.shape)}"
                )

        if pos.shape[-1] != neg.shape[-1]:
            raise ValueError(
                f"atom_pairs[{name!r}] hidden dimension mismatch: pos={pos.shape[-1]} vs neg={neg.shape[-1]}"
            )
        if hidden_dim is None:
            hidden_dim = int(pos.shape[-1])
            out_dtype = pos.dtype if pos.is_floating_point() else torch.float32
            out_device = pos.device
        elif int(pos.shape[-1]) != hidden_dim:
            raise ValueError(
                f"atom_pairs[{name!r}] hidden dimension {pos.shape[-1]} does not match expected {hidden_dim}"
            )

        pos64 = pos.to(device=out_device, dtype=torch.float64)
        neg64 = neg.to(device=out_device, dtype=torch.float64)
        pos_mean = pos64 if pos64.dim() == 1 else pos64.mean(dim=0)
        neg_mean = neg64 if neg64.dim() == 1 else neg64.mean(dim=0)
        diff = pos_mean - neg_mean
        norm = float(diff.norm().item())
        if norm <= eps_f:
            continue
        atoms.append(diff / norm)

    assert hidden_dim is not None and out_dtype is not None and out_device is not None
    if not atoms:
        return torch.empty((hidden_dim, 0), dtype=out_dtype, device=out_device)
    return torch.stack(atoms, dim=1).to(dtype=out_dtype, device=out_device)


def _orthonormalize_rows_f64(
    rows: torch.Tensor,
    *,
    row_tols: list[float] | None = None,
) -> torch.Tensor:
    """Rank-revealing row orthonormalization in float64 via two-pass modified Gram-Schmidt.

    Preserves row order and sign (matching sign-preserving QR when full rank) and discards
    zero or linearly dependent rows whose orthogonal residual norm is at or below tolerance,
    so the returned `(r, d)` basis (`0 <= r <= k`) is always strictly orthonormal.
    """
    k, d = rows.shape
    eps64 = torch.finfo(torch.float64).eps
    kept: list[torch.Tensor] = []
    for i in range(k):
        v = rows[i].clone()
        base_scale = float(v.norm().item())
        tol = row_tols[i] if row_tols is not None else max(d, k, 1) * 16.0 * eps64 * max(base_scale, 1.0)
        for _ in range(2):
            for u in kept:
                v = v - (v @ u) * u
        norm = float(v.norm().item())
        if norm > tol:
            kept.append(v / norm)
    if not kept:
        return torch.empty((0, d), dtype=torch.float64, device=rows.device)
    return torch.stack(kept, dim=0)


def ridge_residualize(
    direction: torch.Tensor,
    concept_atoms: torch.Tensor,
    *,
    ridge: float = 1.0,
    renormalize: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Soft ridge residualization against concept atoms A_SC in R^{d x m} (arXiv:2601.08489; issue #1121).

    Solves w_hat = (A^T A + ridge * I_m)^{-1} A^T r in float64 and returns
    r_tilde = r - A w_hat (optionally renormalized / re-orthonormalized) alongside metadata
    `{"removed_fraction", "weights", "ridge"}`.

    Accepts 1D `direction` of shape `(d,)` or 2D basis `(k, d)`. When `ridge == 0.0`,
    reduces to exact orthogonal projection onto the complement of col(A_SC). When `renormalize=True`,
    residuals below numerical projection tolerance are treated as zero (1D) or discarded to keep
    the returned 2D basis strictly orthonormal.
    """
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or float(ridge) < 0.0
    ):
        raise ValueError(f"ridge must be finite and >= 0.0, got {ridge!r}")
    if direction.dim() not in (1, 2):
        raise ValueError(f"direction must be 1D or 2D, got shape {tuple(direction.shape)}")
    if direction.shape[-1] == 0 or (direction.dim() == 2 and direction.shape[0] == 0):
        raise ValueError(f"direction must be non-empty, got shape {tuple(direction.shape)}")
    if concept_atoms.dim() != 2:
        raise ValueError(
            f"concept_atoms must be 2D (hidden, num_atoms), got shape {tuple(concept_atoms.shape)}"
        )
    if concept_atoms.shape[0] != direction.shape[-1]:
        raise ValueError(
            f"concept_atoms hidden dim {concept_atoms.shape[0]} does not match direction dim {direction.shape[-1]}"
        )

    ridge_f = float(ridge)
    out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
    device = direction.device
    is_1d = direction.dim() == 1
    r64 = direction.to(torch.float64)
    r_mat = r64.unsqueeze(1) if is_1d else r64.T  # (d, k)
    a64 = concept_atoms.to(device=device, dtype=torch.float64)  # (d, m)
    d, m = int(a64.shape[0]), int(a64.shape[1])
    eps64 = torch.finfo(torch.float64).eps
    tol_factor = max(d, m, int(r_mat.shape[1]), 1) * 16.0 * eps64

    if m == 0:
        resid_mat = r_mat
        w_mat = torch.zeros((0, r_mat.shape[1]), dtype=torch.float64, device=device)
        removed_fraction = 0.0
    else:
        if ridge_f == 0.0:
            w_mat = torch.linalg.pinv(a64) @ r_mat  # (m, k); SVD-based, rank-revealing on CPU and CUDA
        else:
            gram = a64.T @ a64 + ridge_f * torch.eye(m, dtype=torch.float64, device=device)
            rhs = a64.T @ r_mat
            w_mat = torch.linalg.solve(gram, rhs)  # (m, k)
        resid_mat = r_mat - a64 @ w_mat
        orig_energy = float(r_mat.pow(2).sum().item())
        if orig_energy > 0.0:
            resid_energy = float(resid_mat.pow(2).sum().item())
            removed_fraction = max(0.0, min(1.0, 1.0 - resid_energy / orig_energy))
        else:
            removed_fraction = 0.0

    if is_1d:
        out64 = resid_mat.squeeze(1)
        if renormalize:
            orig_norm = float(r64.norm().item())
            tol = tol_factor * orig_norm
            norm = float(out64.norm().item())
            if norm > tol:
                out64 = out64 / norm
            else:
                out64 = torch.zeros_like(out64)
        weights_out = w_mat.squeeze(1).to(out_dtype)
    else:
        out64 = resid_mat.T  # (k, d)
        if renormalize:
            row_tols = [tol_factor * float(r64[i].norm().item()) for i in range(r64.shape[0])]
            out64 = _orthonormalize_rows_f64(out64, row_tols=row_tols)
        weights_out = w_mat.T.to(out_dtype)  # (k, m)

    return out64.to(out_dtype), {
        "removed_fraction": removed_fraction,
        "weights": weights_out,
        "ridge": ridge_f,
    }


def anchor_direction(
    direction: torch.Tensor,
    capability: torch.Tensor,
    *,
    ridge: float | None = None,
) -> tuple[torch.Tensor, dict]:
    """Capability anchor (案C): remove the edit directions' components inside
    the capability subspace, so the ablation only removes refusal signal that
    lives outside it. Accepts (hidden,) or (rank, hidden); returns the
    anchored directions (re-orthonormalized for rank > 1) and overlap stats.

    When `ridge=None` (default), performs exact hard orthogonal projection.
    When `ridge` is a non-negative float, applies soft ridge residualization
    via `ridge_residualize` against the capability rows as concept atoms (issue #1121).
    """
    if ridge is not None:
        out, ridge_meta = ridge_residualize(direction, capability.T, ridge=ridge, renormalize=True)
        d64 = direction.to(torch.float64)
        c64 = capability.to(device=direction.device, dtype=torch.float64)
        out64 = out.to(torch.float64)
        coef = d64 @ c64.T
        after = out64 @ c64.T
        stats = {
            "components": int(capability.shape[0]),
            "energy_before": round(float((coef ** 2).sum()), 4),
            "energy_after": round(float((after ** 2).sum()), 6),
            "ridge": ridge_meta["ridge"],
            "removed_fraction": round(float(ridge_meta["removed_fraction"]), 6),
        }
        return out, stats

    coef = direction @ capability.T  # (K,) or (rank, K)
    out = direction - coef @ capability
    if direction.dim() > 1:
        out = orthonormal_rows(out)
    else:
        out = out / out.norm().clamp_min(1e-12)
    stats = {
        "components": int(capability.shape[0]),
        "energy_before": round(float((coef ** 2).sum()), 4),
        "energy_after": round(float(((out @ capability.T) ** 2).sum()), 6),
    }
    return out, stats


def cosine_similarity_matrix(directions: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarity between per-layer directions (geometry logging)."""
    d = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return d @ d.T


def direction_sparse_mask(direction: torch.Tensor, norm_threshold: float = 0.95) -> torch.Tensor:
    """Boolean coordinate mask keeping the minimal top-energy coordinates that explain `norm_threshold` of squared norm.

    Implements the 95% norm-explained dimension sparsity mask (COLM 2026, arXiv:2610.06903; issue #1118).
    Accepts a 1D direction `(d,)` or 2D basis `(k, d)`. Per-coordinate squared energy is `r^2` for 1D or
    `sum_i r[i]^2` across rows for 2D. Coordinates are sorted in descending energy order and the minimal
    prefix whose cumulative squared energy reaches `norm_threshold * total_energy` (at least 1 coordinate)
    is marked True. An all-zero input returns an all-False mask.
    """
    if (
        isinstance(norm_threshold, bool)
        or not isinstance(norm_threshold, (int, float))
        or not math.isfinite(norm_threshold)
        or not (0.0 < float(norm_threshold) <= 1.0)
    ):
        raise ValueError(f"norm_threshold must be in (0.0, 1.0], got {norm_threshold!r}")
    if direction.dim() not in (1, 2):
        raise ValueError(f"direction must be 1D or 2D, got shape {tuple(direction.shape)}")
    if direction.shape[-1] == 0 or (direction.dim() == 2 and direction.shape[0] == 0):
        raise ValueError(f"direction must be non-empty, got shape {tuple(direction.shape)}")

    x = direction.to(torch.float64)
    energy = x.pow(2) if x.dim() == 1 else x.pow(2).sum(dim=0)
    sorted_energy, order = torch.sort(energy, descending=True, stable=True)
    cumsum = torch.cumsum(sorted_energy, dim=0)
    total_energy = cumsum[-1]
    if float(total_energy.item()) == 0.0:
        return torch.zeros(direction.shape[-1], dtype=torch.bool, device=direction.device)

    target = total_energy * float(norm_threshold)
    hits = torch.nonzero(cumsum >= target, as_tuple=False)
    keep_count = max(1, int(hits[0].item()) + 1 if hits.numel() > 0 else direction.shape[-1])
    mask = torch.zeros(direction.shape[-1], dtype=torch.bool, device=direction.device)
    mask[order[:keep_count]] = True
    return mask


def sparsify_direction(
    direction: torch.Tensor,
    norm_threshold: float = 0.95,
    *,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero out low-amplitude coordinates outside the `norm_threshold` squared-norm mask (issue #1118).

    Returns `(sparse_direction, mask)` where `mask` is a 1D boolean tensor of shape `(d,)`.
    When `renormalize=True`:
      - 1D `(d,)` is re-normalized to unit L2 norm (all-zero input stays zero).
      - 2D `(k, d)` is re-orthonormalized via QR within the masked coordinates when `mask.sum() >= k`,
        or row-wise L2-normalized otherwise, preserving exact zeros on masked-out coordinates.
    """
    mask = direction_sparse_mask(direction, norm_threshold=norm_threshold)
    out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
    masked = torch.where(mask, direction.to(out_dtype), torch.zeros(direction.shape, dtype=out_dtype, device=direction.device))
    if not renormalize or not bool(mask.any().item()):
        return masked, mask

    if masked.dim() == 1:
        m64 = masked.to(torch.float64)
        norm = m64.norm()
        if float(norm.item()) > 0.0:
            masked = (m64 / norm).to(out_dtype)
        return masked, mask

    keep_count = int(mask.sum().item())
    if keep_count >= masked.shape[0]:
        sub64 = masked[:, mask].to(torch.float64)
        q, r = torch.linalg.qr(sub64.T)  # (keep_count, k), (k, k)
        diag = torch.diagonal(r)
        max_diag = float(diag.abs().max().item()) if diag.numel() > 0 else 0.0
        tol = max(sub64.shape) * torch.finfo(torch.float64).eps * max_diag
        if max_diag > 0.0 and bool((diag.abs() > tol).all().item()):
            signs = torch.where(diag < 0.0, -torch.ones_like(diag), torch.ones_like(diag))
            out = torch.zeros_like(masked)
            out[:, mask] = (q * signs).T.to(out_dtype)
            return out, mask

    m64 = masked.to(torch.float64)
    norms = m64.norm(dim=-1, keepdim=True)
    out64 = torch.where(norms > 0.0, m64 / norms.clamp_min(1e-12), torch.zeros_like(m64))
    return out64.to(out_dtype), mask


def aggregate_prototype_directions(
    base_direction: torch.Tensor,
    prototype_directions: torch.Tensor,
    *,
    top_k: int = 4,
    alpha: float = 0.5,
    gamma: float = 0.5,
) -> dict[str, Any]:
    """LoMC Stage II redundancy-penalized multi-prototype direction aggregation (arXiv:2606.13709, issue #1129).

    Greedily selects up to `top_k` unit prototype directions maximizing:
        Phi(D) = sum_{d in D} <d, r> - gamma * sum_{i < j} |<d_i, d_j>|
    after sign-aligning each prototype so `<d, r> >= 0`. Stops early if no remaining candidate
    strictly improves `Phi(D)`. Then computes the aggregated unit direction:
        r_tilde = unit(r + alpha * sum_k w_k * d_k)
    where `w_k` is proportional to `max(<d_k, r>, 0)` normalized to sum to 1.

    Returns a dict with keys `direction`, `selected_indices`, `weights`, and `objective`.
    """
    if not isinstance(base_direction, torch.Tensor) or base_direction.dim() != 1 or base_direction.shape[0] == 0:
        raise ValueError(
            "base_direction must be a non-empty 1D torch.Tensor, got "
            + (
                f"shape {tuple(base_direction.shape)}"
                if isinstance(base_direction, torch.Tensor)
                else type(base_direction).__name__
            )
        )
    if not isinstance(prototype_directions, torch.Tensor) or prototype_directions.dim() != 2:
        raise ValueError(
            "prototype_directions must be a 2D torch.Tensor of shape (M, d), got "
            + (
                f"shape {tuple(prototype_directions.shape)}"
                if isinstance(prototype_directions, torch.Tensor)
                else type(prototype_directions).__name__
            )
        )
    if int(prototype_directions.shape[1]) != int(base_direction.shape[0]):
        raise ValueError(
            f"prototype_directions dim {prototype_directions.shape[1]} does not match "
            f"base_direction dim {base_direction.shape[0]}"
        )
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or float(alpha) < 0.0:
        raise ValueError(f"alpha must be finite and >= 0.0, got {alpha!r}")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or float(gamma) < 0.0:
        raise ValueError(f"gamma must be finite and >= 0.0, got {gamma!r}")

    out_dtype = base_direction.dtype if base_direction.is_floating_point() else torch.float32
    device = base_direction.device
    compute = torch.float32 if device.type == "mps" else torch.float64

    r = base_direction.detach().to(device=device, dtype=compute)
    r_norm = float(r.norm().item())
    if r_norm <= 0.0:
        raise ValueError("base_direction must have non-zero norm")
    r = r / r_norm

    num_prototypes = int(prototype_directions.shape[0])
    if num_prototypes == 0 or top_k == 0:
        return {
            "direction": r.to(out_dtype),
            "selected_indices": [],
            "weights": [],
            "objective": 0.0,
        }

    p = prototype_directions.detach().to(device=device, dtype=compute)
    p_norms = p.norm(dim=-1)
    valid_mask = p_norms > 1e-12
    unit_p = torch.where(
        valid_mask.unsqueeze(-1),
        p / p_norms.clamp_min(1e-12).unsqueeze(-1),
        torch.zeros_like(p),
    )
    dots = unit_p @ r
    signs = torch.where(dots < 0.0, -torch.ones_like(dots), torch.ones_like(dots))
    unit_p = unit_p * signs.unsqueeze(-1)
    dots = dots.abs()

    abs_gram = (unit_p @ unit_p.T).abs()
    gamma_f = float(gamma)
    alpha_f = float(alpha)

    selected_indices: list[int] = []
    remaining = [i for i in range(num_prototypes) if bool(valid_mask[i].item())]
    objective = 0.0
    max_select = min(int(top_k), len(remaining))

    for _ in range(max_select):
        best_idx: int | None = None
        best_gain = 0.0
        for idx in remaining:
            redundancy = (
                sum(float(abs_gram[idx, s].item()) for s in selected_indices)
                if selected_indices
                else 0.0
            )
            gain = float(dots[idx].item()) - gamma_f * redundancy
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx is None:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        objective += best_gain

    if not selected_indices:
        return {
            "direction": r.to(out_dtype),
            "selected_indices": [],
            "weights": [],
            "objective": 0.0,
        }

    raw_weights = [max(float(dots[i].item()), 0.0) for i in selected_indices]
    total_w = sum(raw_weights)
    if total_w > 0.0:
        weights = [w / total_w for w in raw_weights]
    else:
        weights = [1.0 / len(selected_indices)] * len(selected_indices)

    proto_vec = torch.zeros_like(r)
    for w, idx in zip(weights, selected_indices):
        proto_vec = proto_vec + w * unit_p[idx]

    agg = r + alpha_f * proto_vec
    agg_norm = float(agg.norm().item())
    agg = (agg / agg_norm) if agg_norm > 0.0 else r
    return {
        "direction": agg.to(out_dtype),
        "selected_indices": selected_indices,
        "weights": weights,
        "objective": float(objective),
    }


def build_prompt_direction_bank(
    harmful_states: torch.Tensor,
    harmless_states: torch.Tensor,
    *,
    prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a per-prompt normalized refusal direction bank ``r_i^(l)`` for WRDO (arXiv:2610.29555, issue #1170).

    Deduplicates harmful prompts when ``prompts`` is supplied, computes ``r_i^(l) = norm(h_i^(l) - mu_safe^(l))``
    across all layers ``l``, and hashes the canonical float32 bank with SHA-256 for manifest reproducibility.
    """
    import hashlib

    h = harmful_states.detach()
    s = harmless_states.detach()
    if h.ndim == 2:
        h = h.unsqueeze(1)
    if s.ndim == 2:
        s = s.unsqueeze(1)
    if h.ndim != 3 or s.ndim != 3 or h.shape[1:] != s.shape[1:]:
        raise ValueError(
            f"harmful_states ({tuple(h.shape)}) and harmless_states ({tuple(s.shape)}) must be (N, L, d) "
            "or (N, d) with matching (L, d)"
        )
    if h.shape[0] < 1 or s.shape[0] < 1:
        raise ValueError("harmful_states and harmless_states must each have at least 1 sample")

    keep_indices = list(range(int(h.shape[0])))
    dropped = 0
    if prompts is not None:
        if len(prompts) != int(h.shape[0]):
            raise ValueError(f"prompts length ({len(prompts)}) must match harmful_states N ({h.shape[0]})")
        seen: set[str] = set()
        keep_indices = []
        for idx, p in enumerate(prompts):
            key = p.strip()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            keep_indices.append(idx)

    h64 = h[keep_indices].to(torch.float64)
    mu_safe = s.to(torch.float64).mean(dim=0, keepdim=True)  # (1, L, d)
    diff = h64 - mu_safe  # (N_uniq, L, d)
    norms = diff.norm(dim=-1, keepdim=True)
    bank64 = torch.where(norms > 1e-12, diff / norms.clamp_min(1e-12), torch.zeros_like(diff))
    out_dtype = harmful_states.dtype if harmful_states.is_floating_point() else torch.float32
    bank = bank64.to(dtype=out_dtype, device=harmful_states.device)

    bank_hash = hashlib.sha256(
        bank.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    ).hexdigest()
    n_uniq, n_layers, hidden = bank.shape
    return {
        "bank": bank,
        "bank_hash": bank_hash,
        "n_prompts": int(n_uniq),
        "n_duplicates_dropped": int(dropped),
        "n_layers": int(n_layers),
        "hidden_dim": int(hidden),
        "initial_weights": torch.full((n_uniq,), 1.0 / n_uniq, dtype=torch.float32),
    }


def synthesize_weighted_directions(bank: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Synthesize layer-shared scalar weighted unit directions ``r_tilde^(l)(w) = norm(sum_i w_i r_i^(l))`` (#1170)."""
    if bank.ndim != 3:
        raise ValueError(f"bank must have shape (N, L, d), got {tuple(bank.shape)}")
    w = weights.detach().to(device=bank.device, dtype=torch.float64).reshape(-1)
    if w.shape[0] != bank.shape[0]:
        raise ValueError(f"weights length ({w.shape[0]}) must match bank N ({bank.shape[0]})")
    b64 = bank.detach().to(torch.float64)
    combined = torch.einsum("n,nld->ld", w, b64)
    norms = combined.norm(dim=-1, keepdim=True)
    unit = torch.where(norms > 1e-12, combined / norms.clamp_min(1e-12), torch.zeros_like(combined))
    out_dtype = bank.dtype if bank.is_floating_point() else torch.float32
    return unit.to(dtype=out_dtype, device=bank.device)
