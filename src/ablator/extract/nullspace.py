"""STEEREDIT approximate left null-space basis extraction (issue #1120).

Computes an orthonormal basis ``Q`` spanning the bottom-``p`` fraction of
singular vectors of benign writer (e.g. ``down_proj``) input key activations
``K_0``, so that ``P = Q Q^T`` is an approximate projector onto the left null
space of ``K_0`` (``P K_0 ≈ 0``), following STEEREDIT (Yin et al., 2026,
arXiv:2604.12359).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from dataclasses import dataclass
from typing import Any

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
    harmless_samples: int = 0
    capability_samples: int = 0
    capability_weight: float = 1.0
    harmless_retained_energy_ratio: float | None = None
    capability_retained_energy_ratio: float | None = None
    source_mode: str = "harmless_only"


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
    return compute_combined_nullspace_basis(
        key_activations,
        capability_activations=None,
        nullspace_fraction=nullspace_fraction,
        capability_weight=0.0,
        ridge=ridge,
        module_name=module_name,
    )


def _retained_energy_ratio(k64: torch.Tensor, basis64: torch.Tensor) -> float:
    total_energy = float((k64 ** 2).sum().item())
    if total_energy == 0.0:
        return 0.0
    proj_energy = float(((k64 @ basis64) ** 2).sum().item())
    return proj_energy / total_energy


@torch.no_grad()
def compute_combined_nullspace_basis(
    harmless_activations: torch.Tensor,
    capability_activations: torch.Tensor | None = None,
    *,
    nullspace_fraction: float = 0.5,
    capability_weight: float = 1.0,
    ridge: float = 0.0,
    module_name: str = "",
) -> NullSpaceBasis:
    """Compute the approximate left null-space basis ``Q`` spanning the bottom-``p`` singular subspace of
    combined harmless + capability (e.g. GSM8K) writer inputs (Dai & Xu 2026, arXiv:2612.35476, issue #1406).

    Each domain is normalized by its own sample count so a smaller capability set (e.g. GSM8K) is never drowned
    out by a larger harmless pool:
        ``C_comb = (K_harmless^T K_harmless) / N_h + capability_weight * (K_cap^T K_cap) / N_c + ridge * I``.
    When ``N_total < d_in`` and ``ridge == 0.0``, runs full SVD directly on the sample-normalized stacked matrix to
    avoid squaring the condition number.
    """
    if not isinstance(harmless_activations, torch.Tensor) or harmless_activations.dim() != 2:
        raise ValueError(
            "harmless_activations must be a 2D torch.Tensor of shape (N, d_in), got "
            + (
                f"shape {tuple(harmless_activations.shape)}"
                if isinstance(harmless_activations, torch.Tensor)
                else type(harmless_activations).__name__
            )
        )
    n_h, d_in = int(harmless_activations.shape[0]), int(harmless_activations.shape[1])
    if n_h == 0 or d_in == 0:
        raise ValueError(f"harmless_activations must be non-empty, got shape ({n_h}, {d_in})")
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
        isinstance(capability_weight, bool)
        or not isinstance(capability_weight, (int, float))
        or not math.isfinite(float(capability_weight))
        or float(capability_weight) < 0.0
    ):
        raise ValueError(f"capability_weight must be finite and >= 0.0, got {capability_weight!r}")
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(float(ridge))
        or float(ridge) < 0.0
    ):
        raise ValueError(f"ridge must be finite and >= 0.0, got {ridge!r}")

    kh64 = harmless_activations.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(kh64).all()):
        raise ValueError("harmless_activations contains non-finite values")

    w_cap = float(capability_weight)
    kc64: torch.Tensor | None = None
    n_c = 0
    if capability_activations is not None:
        if not isinstance(capability_activations, torch.Tensor) or capability_activations.dim() != 2:
            raise ValueError(
                "capability_activations must be a 2D torch.Tensor of shape (N_c, d_in) or None, got "
                + (
                    f"shape {tuple(capability_activations.shape)}"
                    if isinstance(capability_activations, torch.Tensor)
                    else type(capability_activations).__name__
                )
            )
        if int(capability_activations.shape[1]) != d_in:
            raise ValueError(
                f"capability_activations dim {capability_activations.shape[1]} does not match "
                f"harmless_activations dim {d_in} (issue #1406)"
            )
        if int(capability_activations.shape[0]) > 0:
            kc64 = capability_activations.detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(kc64).all()):
                raise ValueError("capability_activations contains non-finite values")
            n_c = int(kc64.shape[0])

    use_cap = kc64 is not None and n_c > 0 and w_cap > 0.0
    frac = float(nullspace_fraction)
    m = max(1, min(d_in, int(round(d_in * frac))))
    ridge_f = float(ridge)

    if use_cap and kc64 is not None:
        kh_scaled = kh64 / math.sqrt(float(n_h))
        kc_scaled = kc64 * math.sqrt(w_cap / float(n_c))
        k_comb = torch.cat([kh_scaled, kc_scaled], dim=0)
        n_total = n_h + n_c
        if n_total < d_in and ridge_f == 0.0:
            _, _, vh = torch.linalg.svd(k_comb, full_matrices=True)
            q64 = vh[d_in - m :, :].T.contiguous()
        else:
            cov = k_comb.T @ k_comb
            if ridge_f > 0.0:
                cov = cov + ridge_f * torch.eye(d_in, dtype=torch.float64)
            _, evecs = torch.linalg.eigh(cov)
            q64 = evecs[:, :m].contiguous()
        source_mode = "harmless_plus_capability"
    else:
        k_comb = kh64
        if n_h < d_in and ridge_f == 0.0:
            _, _, vh = torch.linalg.svd(kh64, full_matrices=True)
            q64 = vh[d_in - m :, :].T.contiguous()
        else:
            cov = (kh64.T @ kh64) / float(n_h)
            if ridge_f > 0.0:
                cov = cov + ridge_f * torch.eye(d_in, dtype=torch.float64)
            _, evecs = torch.linalg.eigh(cov)
            q64 = evecs[:, :m].contiguous()
        source_mode = "harmless_only"

    basis = q64.to(torch.float32).contiguous()
    basis64 = basis.to(torch.float64)
    harmless_ret = _retained_energy_ratio(kh64, basis64)
    cap_ret = _retained_energy_ratio(kc64, basis64) if (kc64 is not None and n_c > 0) else None
    comb_ret = _retained_energy_ratio(k_comb, basis64) if use_cap else harmless_ret

    return NullSpaceBasis(
        module_name=module_name,
        basis=basis,
        nullspace_fraction=frac,
        input_dim=d_in,
        nullspace_dim=m,
        retained_energy_ratio=comb_ret,
        harmless_samples=n_h,
        capability_samples=n_c,
        capability_weight=w_cap,
        harmless_retained_energy_ratio=harmless_ret,
        capability_retained_energy_ratio=cap_ret,
        source_mode=source_mode,
    )


@torch.no_grad()
def collect_combined_nullspace_bases(
    model,
    tokenizer,
    harmless_prompts: Sequence[str] | Any,
    layer_modules: Sequence[str],
    *,
    capability_prompts: Sequence[str] | Any | None = None,
    nullspace_fraction: float = 0.5,
    capability_weight: float = 1.0,
    ridge: float = 0.0,
    batch_size: int = 8,
    device: str | None = None,
    position: str = "last",
    strict: bool = True,
) -> tuple[dict[str, NullSpaceBasis], dict[str, Any]]:
    """Collect harmless + optional capability (e.g. GSM8K) writer inputs and compute per-module combined SVD
    left null-space bases for online orthogonal peeling (arXiv:2612.35476, issue #1406)."""
    from .sparse_columns import collect_writer_inputs

    mod_list = list(layer_modules)
    if not mod_list:
        return {}, {
            "enabled": False,
            "modules": 0,
            "source_mode": "none",
            "nullspace_fraction": float(nullspace_fraction),
            "capability_weight": float(capability_weight),
            "harmless_samples": 0,
            "capability_samples": 0,
            "mean_harmless_retained_energy": None,
            "mean_capability_retained_energy": None,
            "mean_retained_energy": None,
        }

    harmless_inputs = collect_writer_inputs(
        model,
        tokenizer,
        harmless_prompts,
        mod_list,
        batch_size=batch_size,
        device=device,
        position=position,
    )
    cap_prompts_list = (
        list(capability_prompts.prompts)
        if hasattr(capability_prompts, "prompts")
        else (list(capability_prompts) if capability_prompts is not None else [])
    )
    capability_inputs: dict[str, torch.Tensor] = {}
    if cap_prompts_list and float(capability_weight) > 0.0:
        capability_inputs = collect_writer_inputs(
            model,
            tokenizer,
            cap_prompts_list,
            mod_list,
            batch_size=batch_size,
            device=device,
            position=position,
        )

    bases: dict[str, NullSpaceBasis] = {}
    harmless_rets: list[float] = []
    cap_rets: list[float] = []
    comb_rets: list[float] = []
    source_modes: set[str] = set()
    h_samples = 0
    c_samples = 0
    require_capability = bool(cap_prompts_list) and float(capability_weight) > 0.0
    missing_harmless: list[str] = []
    missing_capability: list[str] = []

    for name in mod_list:
        kh = harmless_inputs.get(name)
        if kh is None or kh.shape[0] == 0:
            missing_harmless.append(name)
            continue
        kc = capability_inputs.get(name)
        if require_capability and (kc is None or kc.shape[0] == 0):
            missing_capability.append(name)
            if strict:
                continue
        ns = compute_combined_nullspace_basis(
            kh,
            kc if (kc is not None and kc.shape[0] > 0) else None,
            nullspace_fraction=nullspace_fraction,
            capability_weight=capability_weight,
            ridge=ridge,
            module_name=name,
        )
        bases[name] = ns
        source_modes.add(ns.source_mode)
        h_samples = max(h_samples, ns.harmless_samples)
        c_samples = max(c_samples, ns.capability_samples)
        comb_rets.append(float(ns.retained_energy_ratio))
        if ns.harmless_retained_energy_ratio is not None:
            harmless_rets.append(float(ns.harmless_retained_energy_ratio))
        if ns.capability_retained_energy_ratio is not None:
            cap_rets.append(float(ns.capability_retained_energy_ratio))

    if strict and missing_harmless:
        raise ValueError(
            "null-space calibration captured no harmless inputs for target modules "
            f"{missing_harmless[:4]}; refusing to leave selected writers unprotected (issue #1406)"
        )
    if strict and missing_capability:
        raise ValueError(
            "null-space calibration captured no capability inputs for target modules "
            f"{missing_capability[:4]}; refusing to silently downgrade to harmless-only protection (issue #1406)"
        )

    mode_str = (
        "harmless_plus_capability"
        if "harmless_plus_capability" in source_modes
        else ("harmless_only" if bases else "none")
    )
    summary = {
        "enabled": bool(bases),
        "modules": len(bases),
        "source_mode": mode_str,
        "nullspace_fraction": float(nullspace_fraction),
        "capability_weight": float(capability_weight),
        "ridge": float(ridge),
        "harmless_samples": int(h_samples),
        "capability_samples": int(c_samples),
        "mean_retained_energy": (
            round(sum(comb_rets) / len(comb_rets), 8) if comb_rets else None
        ),
        "mean_harmless_retained_energy": (
            round(sum(harmless_rets) / len(harmless_rets), 8) if harmless_rets else None
        ),
        "mean_capability_retained_energy": (
            round(sum(cap_rets) / len(cap_rets), 8) if cap_rets else None
        ),
    }
    return bases, summary
