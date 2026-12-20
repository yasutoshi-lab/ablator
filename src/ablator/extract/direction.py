"""Refusal-direction estimation: difference-of-means + optional orthogonalization."""

from __future__ import annotations

import math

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


def anchor_direction(direction: torch.Tensor, capability: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Capability anchor (案C): remove the edit directions' components inside
    the capability subspace, so the ablation only removes refusal signal that
    lives outside it. Accepts (hidden,) or (rank, hidden); returns the
    anchored directions (re-orthonormalized for rank > 1) and overlap stats.
    """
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
