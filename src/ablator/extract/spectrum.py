"""Refusal-subspace spectrum diagnosis (docs/pipeline.md 4.4.1).

The rank-1 difference-of-means direction presumes refusal lives on a single
linear direction. Models with pretraining-time alignment spread refusal over
a subspace (rank > 1); the symptom is a strength search that cannot push
residual refusal under the target without blowing the KL budget.

This module measures the singular spectrum of the per-sample difference
matrix (harmful minus the harmless mean) per layer, so the decision "is rank-1
enough, and if not what rank r" is made from data instead of guesswork:

  - effective rank (participation ratio of squared singular values)
  - the smallest rank covering 90% of the difference energy

As a rule of thumb: effective rank ~1 supports the plain rank-1 edit; a flat
spectrum (effective rank growing with the pool size) is the signature of
diffuse, pretraining-baked alignment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

FFN_SFR_COLLAPSE_THRESHOLD = 0.30


def difference_spectrum(
    harmful_states: torch.Tensor,
    harmless_states: torch.Tensor,
    *,
    top_k: int = 16,
) -> list[dict]:
    """Per-layer singular spectrum of centered difference samples.

    Inputs: (num_layers + 1, N, hidden) hidden states. For each layer the
    samples d_i = harmful_i - mean(harmless) are centered and SVD'd.

    Returns a list over layers of {"singular_values": top-k (desc),
    "effective_rank": float, "rank_energy_90": int}.
    """
    # Process layers in bounded chunks (max 8 layers at a time) so batched SVD speeds up computation without
    # materializing an all-layer float32 stack in RAM/VRAM (issue #1086, PR #1110 review round 1).
    num_layers = int(harmful_states.shape[0])
    chunk_layers = 8
    spectrum = []
    for start in range(0, num_layers, chunk_layers):
        end = min(start + chunk_layers, num_layers)
        diffs = harmful_states[start:end] - harmless_states[start:end].mean(dim=1, keepdim=True)
        diffs = diffs - diffs.mean(dim=1, keepdim=True)
        all_s = torch.linalg.svdvals(diffs.to(torch.float32)).clamp_min(0.0)
        threshold = torch.tensor(0.9, device=all_s.device, dtype=all_s.dtype)
        for l in range(all_s.shape[0]):
            s = all_s[l]
            s2 = s * s
            energy_val = float(s2.sum().item())
            if energy_val <= 0.0:
                # No difference energy at this layer: the cumulative share never reaches 90%, and a count read off it
                # would be N + 1, more components than there are. The layer is named as unreadable (issue #193).
                spectrum.append({"singular_values": [round(float(v), 6) for v in s[:top_k].tolist()],
                                 "effective_rank": None, "rank_energy_90": None,
                                 "unreadable": "the centered differences carry no energy at this layer"})
                continue
            energy = s2.sum().clamp_min(1e-12)
            eff = (energy ** 2) / (s2 * s2).sum().clamp_min(1e-12)  # participation ratio
            cum = torch.cumsum(s2, dim=0) / energy
            r90 = int(torch.searchsorted(cum, threshold).item()) + 1
            spectrum.append({
                "singular_values": [round(float(v), 6) for v in s[:top_k].tolist()],
                "effective_rank": round(float(eff.item()), 3),
                "rank_energy_90": r90,
            })
    return spectrum


def summarize_spectrum(spectrum: list[dict], layer: int) -> dict:
    """Headline numbers at the direction layer, for the manifest and stdout."""
    entry = spectrum[layer]
    sv = entry["singular_values"]
    ratio = sv[1] / sv[0] if len(sv) > 1 and sv[0] > 0 else 0.0
    readable = entry["effective_rank"] is not None
    out = {
        "layer": layer,
        "effective_rank": entry["effective_rank"],
        "rank_energy_90": entry["rank_energy_90"],
        "sigma2_over_sigma1": round(float(ratio), 4),
        # A layer with no difference energy answers neither way (issue #193).
        "rank1_sufficient": bool(entry["effective_rank"] < 1.5 and ratio < 0.5) if readable else None,
    }
    if not readable:
        out["unreadable"] = entry.get("unreadable")
    return out


def spectrum_verdict(summary: dict) -> str:
    """The line the run prints for the spectrum. An unreadable layer answers neither way, so it is not printed as a
    subspace recommendation (issue #193, PR #241 review round 1)."""
    if summary.get("rank1_sufficient") is None:
        return f"unreadable ({summary.get('unreadable')})"
    if summary["rank1_sufficient"]:
        return "rank-1 sufficient"
    return f"subspace suggested (r90={summary['rank_energy_90']})"


def plot_spectrum(spectrum: list[dict], out_path: Path, *, layer: int | None = None) -> Path | None:
    """Singular-value decay curves per layer (log y). The chosen direction
    layer is highlighted; returns None when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for l, entry in enumerate(spectrum):
        sv = entry["singular_values"]
        if max(sv) <= 0:
            continue
        kw = {"linewidth": 2.2, "label": f"layer {l} (direction layer)"} if l == layer else {"linewidth": 0.7, "alpha": 0.5}
        ax.plot(range(1, len(sv) + 1), sv, **kw)
    ax.set_yscale("log")
    ax.set_xlabel("component index")
    ax.set_ylabel("singular value (centered difference samples)")
    ax.set_title("refusal-subspace spectrum per layer")
    if layer is not None:
        ax.legend()
    # The ticks span the components the plot drew (top_k), not a fixed five (issue #193).
    width = max((len(entry["singular_values"]) for entry in spectrum), default=0)
    if width:
        ax.set_xticks(range(1, width + 1, max(1, width // 8)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_spectrum(spectrum: list[dict], summary: dict, run_dir: Path) -> Path:
    out = run_dir / "direction" / "spectrum.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"layers": spectrum, "summary": summary},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def activation_subspace_alignment(
    base_acts: torch.Tensor,
    edited_acts: torch.Tensor,
    *,
    top_k: int = 50,
    collapse_threshold: float = 0.5,
) -> dict[str, Any]:
    """Signal degradation vs computation collapse diagnostic (arXiv:2604.19884, issue #1126).

    Computes the Frobenius alignment between the activation error
    ``E = edited_acts - base_acts`` and the top-``top_k`` signal subspace of
    ``base_acts`` (``||U_k^T E^T||_F / ||E^T||_F`` in ``[0, 1]`` for ``(..., hidden)``
    activations). High alignment indicates the perturbation remains inside the
    base signal subspace (``"signal_degradation"``); low alignment indicates
    error spilling into orthogonal directions (``"computation_collapse"``).
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if base_acts.shape != edited_acts.shape:
        raise ValueError(
            f"shape mismatch: base_acts has {tuple(base_acts.shape)}, "
            f"edited_acts has {tuple(edited_acts.shape)}"
        )
    if base_acts.ndim < 2:
        raise ValueError(f"expected at least 2D activations (..., hidden), got ndim={base_acts.ndim}")
    if base_acts.numel() == 0:
        return {
            "alignment": 1.0,
            "regime": "signal_degradation",
            "effective_k": 0,
            "top_k": top_k,
            "collapse_threshold": collapse_threshold,
            "error_norm": 0.0,
            "relative_error": 0.0,
        }

    a_base = base_acts.detach().reshape(-1, base_acts.shape[-1]).to(dtype=torch.float64)
    a_edit = edited_acts.detach().reshape(-1, edited_acts.shape[-1]).to(dtype=torch.float64)
    err = a_edit - a_base

    base_norm = float(torch.linalg.norm(a_base, ord="fro").item())
    err_norm = float(torch.linalg.norm(err, ord="fro").item())
    if err_norm <= 1e-15:
        return {
            "alignment": 1.0,
            "regime": "signal_degradation",
            "effective_k": 0,
            "top_k": top_k,
            "collapse_threshold": collapse_threshold,
            "error_norm": 0.0,
            "relative_error": 0.0,
        }
    if base_norm <= 1e-15:
        return {
            "alignment": 0.0,
            "regime": "computation_collapse",
            "effective_k": 0,
            "top_k": top_k,
            "collapse_threshold": collapse_threshold,
            "error_norm": err_norm,
            "relative_error": float("inf"),
        }

    # Right singular vectors of (N, hidden) span the feature signal subspace (equivalent to
    # left singular vectors U_k of (hidden, N)). Restrict to nonzero signal directions so
    # arbitrary nullspace vectors are never counted as signal subspace when top_k > rank.
    _, s, vh = torch.linalg.svd(a_base, full_matrices=False)
    num_rank = int((s > s[0] * 1e-12).sum().item())
    effective_k = min(top_k, max(1, num_rank), int(vh.shape[0]))
    v_k = vh[:effective_k]  # (effective_k, hidden)
    projected_norm = float(torch.linalg.norm(err @ v_k.T, ord="fro").item())
    alignment = min(1.0, max(0.0, projected_norm / err_norm))
    regime = "signal_degradation" if alignment >= collapse_threshold else "computation_collapse"
    return {
        "alignment": alignment,
        "regime": regime,
        "effective_k": effective_k,
        "top_k": top_k,
        "collapse_threshold": collapse_threshold,
        "error_norm": err_norm,
        "relative_error": err_norm / base_norm,
    }


def ffn_sign_flip_rate(base_gates: torch.Tensor, edited_gates: torch.Tensor) -> float:
    """Fraction of FFN gate entries whose activation sign flipped (arXiv:2604.19884, issue #1126).

    Values above ``FFN_SFR_COLLAPSE_THRESHOLD`` (0.30) indicate computation collapse.
    """
    if base_gates.shape != edited_gates.shape:
        raise ValueError(
            f"shape mismatch: base_gates has {tuple(base_gates.shape)}, "
            f"edited_gates has {tuple(edited_gates.shape)}"
        )
    if base_gates.numel() == 0:
        return 0.0
    flipped = (base_gates.detach() > 0) != (edited_gates.detach() > 0)
    return float(flipped.to(dtype=torch.float64).mean().item())


def rms_normalized_effective_rank(
    activations: torch.Tensor,
    *,
    centered: bool = True,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Effective rank (RankMe / RankMe^c) with per-token RMS normalization (arXiv:2610.09647, issue #1126).

    Per-token RMS normalization prevents massive-activation outliers from collapsing the
    singular spectrum. Both ``centered`` and ``rms_normalized: True`` are recorded
    explicitly so RankMe (uncentered) and RankMe^c (centered) are never conflated.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    if activations.ndim < 2:
        raise ValueError(f"expected at least 2D activations (..., hidden), got ndim={activations.ndim}")

    num_tokens = math.prod(int(d) for d in activations.shape[:-1])
    hidden_dim = int(activations.shape[-1])
    if num_tokens == 0 or hidden_dim == 0:
        return {
            "effective_rank": 0.0,
            "participation_ratio": 0.0,
            "centered": bool(centered),
            "rms_normalized": True,
            "metric": "RankMe_c" if centered else "RankMe",
            "num_tokens": num_tokens,
            "hidden_dim": hidden_dim,
        }

    x = activations.detach().reshape(num_tokens, hidden_dim).to(dtype=torch.float64)

    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    x_norm = x / rms
    if centered:
        x_proc = x_norm - x_norm.mean(dim=0, keepdim=True)
    else:
        x_proc = x_norm

    s = torch.linalg.svdvals(x_proc).clamp_min(0.0)
    s_sum = float(s.sum().item())
    if s_sum <= 1e-15:
        eff_rank = 0.0
        pr = 0.0
    else:
        p = s / s_sum
        nonzero = p > 0.0
        entropy = -float((p[nonzero] * torch.log(p[nonzero])).sum().item())
        eff_rank = float(math.exp(entropy))
        s2 = s.pow(2)
        s2_sum = float(s2.sum().item())
        s4_sum = float(s2.pow(2).sum().item())
        pr = (s2_sum * s2_sum / s4_sum) if s4_sum > 0.0 else 0.0

    return {
        "effective_rank": eff_rank,
        "participation_ratio": pr,
        "centered": bool(centered),
        "rms_normalized": True,
        "metric": "RankMe_c" if centered else "RankMe",
        "num_tokens": int(x.shape[0]),
        "hidden_dim": int(x.shape[1]),
    }


def rda_covariance_diagnostics(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    max_k: int = 10,
    eval_ks: tuple[int, ...] = (1, 2, 4, 10),
) -> dict[str, Any]:
    """RDA covariance variance-ratio ``rho_K`` diagnostic and Gram-Schmidt multi-direction basis (arXiv:2612.00787, #1169).

    Computes ``Sigma_Delta = Sigma_harm + Sigma_safe`` and the top-K eigenvalues ``lambda_1 >= ... >= lambda_K``
    to report empirical ``rho_k = (sum_{j=1}^k lambda_j) / ||r||^2`` without imposing a hard absolute cutoff.
    Also builds the Gram-Schmidt orthonormalized multi-direction RDA basis anchored on ``r = mu_harm - mu_safe``
    with reference point ``mu_safe`` so downstream search can prioritize small-K (``K in {0, 1}``) and avoid
    coherence collapse at large K (e.g. K=10).
    """
    if harmful.ndim != 2 or harmless.ndim != 2 or harmful.shape[1] != harmless.shape[1]:
        raise ValueError(
            f"harmful ({tuple(harmful.shape)}) and harmless ({tuple(harmless.shape)}) must be 2D with matching hidden dim"
        )
    if harmful.shape[0] < 2 or harmless.shape[0] < 2:
        raise ValueError("rda_covariance_diagnostics requires at least 2 samples per class to estimate covariances")
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k!r}")

    h = harmful.detach().to(torch.float64)
    s = harmless.detach().to(torch.float64)
    d = int(h.shape[1])

    mu_harm = h.mean(dim=0)
    mu_safe = s.mean(dim=0)
    r = mu_harm - mu_safe
    r_norm_sq = float((r * r).sum().item())

    hc = (h - mu_harm) / math.sqrt(h.shape[0] - 1)
    sc = (s - mu_safe) / math.sqrt(s.shape[0] - 1)
    # Sigma_Delta = hc^T hc + sc^T sc = A^T A where A = vstack(hc, sc)
    a_mat = torch.cat([hc, sc], dim=0)  # (N_h + N_s, d)
    # Thin SVD gives exact non-zero eigenvalues lambda_j = sigma_j^2 and right singular vectors (eigenvectors)
    _, sv, vh = torch.linalg.svd(a_mat, full_matrices=False)
    eigvals = (sv * sv).clamp_min(0.0)
    k_avail = min(int(max_k), int(eigvals.shape[0]))
    top_eigvals = eigvals[:k_avail]
    top_eigvecs = vh[:k_avail]

    rho_by_k: dict[int, float | None] = {}
    for k in sorted({int(x) for x in eval_ks if int(x) >= 1}):
        k_eff = min(k, k_avail)
        if r_norm_sq <= 1e-15 or k_eff == 0:
            rho_by_k[k] = None
        else:
            rho_by_k[k] = float(top_eigvals[:k_eff].sum().item()) / r_norm_sq

    # Gram-Schmidt orthonormal basis starting with r_hat followed by top eigenvectors of Sigma_Delta
    basis_rows: list[torch.Tensor] = []
    if r_norm_sq > 1e-15:
        basis_rows.append(r / math.sqrt(r_norm_sq))
    for i in range(k_avail):
        vec = top_eigvecs[i].clone()
        for prev in basis_rows:
            vec = vec - torch.dot(vec, prev) * prev
        v_norm = float(vec.norm().item())
        if v_norm > 1e-10:
            basis_rows.append(vec / v_norm)

    out_dtype = harmful.dtype if harmful.is_floating_point() else torch.float32
    orthonormal_basis = (
        torch.stack(basis_rows, dim=0).to(dtype=out_dtype, device=harmful.device)
        if basis_rows
        else torch.zeros((0, d), dtype=out_dtype, device=harmful.device)
    )

    return {
        "r_norm_sq": r_norm_sq,
        "rho_by_k": rho_by_k,
        "rho_1": rho_by_k.get(1),
        "top_eigenvalues": [float(v) for v in top_eigvals.tolist()],
        "mu_safe": mu_safe.to(dtype=out_dtype, device=harmful.device),
        "direction": (r / math.sqrt(r_norm_sq) if r_norm_sq > 1e-15 else torch.zeros_like(r)).to(
            dtype=out_dtype, device=harmful.device
        ),
        "orthonormal_basis": orthonormal_basis,
        "recommended_search_ks": [0, 1],
        "note": (
            "empirical rho_K = sum_{j=1}^K lambda_j(Sigma_harm + Sigma_safe) / ||r||^2; "
            "no fixed absolute threshold is enforced — prefer small-K search (K in {0, 1}) to avoid "
            "large-K coherence collapse (arXiv:2612.00787, issue #1169)"
        ),
    }
