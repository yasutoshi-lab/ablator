"""Refusal-direction estimation: difference-of-means + optional orthogonalization."""

from __future__ import annotations

import torch


def difference_of_means(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """Per-layer mean difference r[l] = mean(harmful[l]) - mean(harmless[l]), L2-normalized.

    Inputs: (num_layers + 1, N, hidden). Returns (num_layers + 1, hidden).
    """
    mean_diff = harmful.mean(dim=1) - harmless.mean(dim=1)
    return mean_diff / mean_diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def orthogonalize(direction: torch.Tensor, harmless_mean: torch.Tensor) -> torch.Tensor:
    """Remove the harmless-mean component: r <- normalize(r - (r.g) g).

    `harmless_mean` is one vector, or one per row of `direction` (each layer's own mean, issue #249).

    Keeps the refusal direction from also removing the general "harmless
    conversational" mode (Orion-zhen lineage, docs/pipeline.md 4.2 [2]).
    """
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


def orthogonalize_subspace(basis: torch.Tensor, harmless_mean: torch.Tensor) -> torch.Tensor:
    """Remove the harmless-mean component from every basis vector, then
    re-orthonormalize (QR) so the subspace edit stays well-defined."""
    g = harmless_mean / harmless_mean.norm().clamp_min(1e-12)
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
