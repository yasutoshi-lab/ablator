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


def cosine_similarity_matrix(directions: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarity between per-layer directions (geometry logging)."""
    d = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return d @ d.T
