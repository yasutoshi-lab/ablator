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

    Keeps the refusal direction from also removing the general "harmless
    conversational" mode (Orion-zhen lineage, docs/proposal.md 4.2 [2]).
    """
    g = harmless_mean / harmless_mean.norm().clamp_min(1e-12)
    proj = (direction @ g).unsqueeze(-1) * g  # (L+1, 1) * (hidden,)
    out = direction - proj
    return out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def subspace_basis(harmful: torch.Tensor, harmless: torch.Tensor, rank: int) -> torch.Tensor:
    """Top-rank orthonormal basis of the refusal subspace at one layer.

    Inputs: (N_h, hidden) and (N_g, hidden) hidden-state samples. Per-sample
    differences d_i = harmful_i - mean(harmless) are centered and SVD'd; the
    top `rank` right singular vectors span the subspace (rank-1 recovers the
    PCA view of the difference-of-means direction).
    """
    d = harmful - harmless.mean(dim=0, keepdim=True)
    d = d - d.mean(dim=0, keepdim=True)
    rank = min(rank, d.shape[0], d.shape[1])
    _, _, vh = torch.linalg.svd(d.to(torch.float32), full_matrices=False)
    return vh[:rank]


def orthogonalize_subspace(basis: torch.Tensor, harmless_mean: torch.Tensor) -> torch.Tensor:
    """Remove the harmless-mean component from every basis vector, then
    re-orthonormalize (QR) so the subspace edit stays well-defined."""
    g = harmless_mean / harmless_mean.norm().clamp_min(1e-12)
    proj = basis @ g
    out = basis - proj.unsqueeze(-1) * g
    q, _ = torch.linalg.qr(out.to(torch.float32).T)  # (hidden, rank)
    return q.T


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
        q, _ = torch.linalg.qr(out.to(torch.float32).T)
        out = q.T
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
