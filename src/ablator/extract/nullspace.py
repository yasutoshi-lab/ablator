"""STEEREDIT approximate left null-space basis extraction (issue #1120).

Computes an orthonormal basis ``Q`` spanning the bottom-``p`` fraction of
singular vectors of benign writer (e.g. ``down_proj``) input key activations
``K_0``, so that ``P = Q Q^T`` is an approximate projector onto the left null
space of ``K_0`` (``P K_0 ≈ 0``), following STEEREDIT (Yin et al., 2026,
arXiv:2604.12359).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class NullSpaceBasis:
    """Orthonormal approximate left null-space basis for one writer module."""

    module_name: str
    basis: torch.Tensor
    nullspace_fraction: float
    input_dim: int
    nullspace_dim: int
    retained_energy_ratio: float


@torch.no_grad()
def compute_nullspace_basis(
    key_activations: torch.Tensor,
    *,
    nullspace_fraction: float = 0.5,
    ridge: float = 0.0,
    module_name: str = "",
) -> NullSpaceBasis:
    """Compute the approximate left null-space basis ``Q`` of benign key activations ``K_0``.

    Args:
        key_activations: Benign writer input activations of shape ``(N, d_in)``
            (e.g. collected via ``collect_writer_inputs``).
        nullspace_fraction: Fraction ``p`` of input dimensions retained in the
            approximate null space (``0.0 < p <= 1.0``). Selects
            ``m = max(1, min(d_in, int(round(d_in * p))))`` bottom singular vectors.
        ridge: Optional non-negative ridge term added to the covariance diagonal
            ``C = K_0^T K_0 / N + ridge * I`` when ``N >= d_in``.
        module_name: Optional module path stored in the returned ``NullSpaceBasis``.

    Returns:
        ``NullSpaceBasis`` with float32 CPU ``basis`` of shape ``(d_in, m)`` whose
        columns are orthonormal and span the bottom-``p`` singular subspace of ``K_0``.
    """
    if not isinstance(key_activations, torch.Tensor) or key_activations.dim() != 2:
        raise ValueError(
            "key_activations must be a 2D torch.Tensor of shape (N, d_in), got "
            + (
                f"shape {tuple(key_activations.shape)}"
                if isinstance(key_activations, torch.Tensor)
                else type(key_activations).__name__
            )
        )
    n_samples, d_in = int(key_activations.shape[0]), int(key_activations.shape[1])
    if n_samples == 0 or d_in == 0:
        raise ValueError(
            f"key_activations must be non-empty, got shape ({n_samples}, {d_in})"
        )
    if (
        isinstance(nullspace_fraction, bool)
        or not isinstance(nullspace_fraction, (int, float))
        or not math.isfinite(float(nullspace_fraction))
        or not (0.0 < float(nullspace_fraction) <= 1.0)
    ):
        raise ValueError(
            f"nullspace_fraction must be finite and in (0.0, 1.0], got {nullspace_fraction!r}"
        )
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(float(ridge))
        or float(ridge) < 0.0
    ):
        raise ValueError(f"ridge must be finite and >= 0.0, got {ridge!r}")

    k64 = key_activations.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(k64).all()):
        raise ValueError("key_activations contains non-finite values")

    frac = float(nullspace_fraction)
    m = max(1, min(d_in, int(round(d_in * frac))))

    if n_samples < d_in:
        # Full SVD directly avoids squaring the condition number and yields
        # machine-precision exact null-space vectors in the trailing d_in - N rows.
        _, _, vh = torch.linalg.svd(k64, full_matrices=True)
        q64 = vh[d_in - m :, :].T.contiguous()
    else:
        cov = (k64.T @ k64) / float(n_samples)
        if float(ridge) > 0.0:
            cov = cov + float(ridge) * torch.eye(d_in, dtype=torch.float64)
        # eigh returns eigenvalues in ascending order, so the first m columns
        # span the bottom-m singular subspace.
        _, evecs = torch.linalg.eigh(cov)
        q64 = evecs[:, :m].contiguous()

    basis = q64.to(torch.float32).contiguous()

    total_energy = float((k64 ** 2).sum().item())
    if total_energy == 0.0:
        retained_energy_ratio = 0.0
    else:
        proj_energy = float(((k64 @ basis.to(torch.float64)) ** 2).sum().item())
        retained_energy_ratio = proj_energy / total_energy

    return NullSpaceBasis(
        module_name=module_name,
        basis=basis,
        nullspace_fraction=frac,
        input_dim=d_in,
        nullspace_dim=m,
        retained_energy_ratio=retained_energy_ratio,
    )
