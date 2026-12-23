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
DEFAULT_SPECTRUM_PERMUTATIONS = 100
DEFAULT_SPECTRUM_NULL_QUANTILE = 0.95
MIN_RECOMMENDED_SPECTRUM_SAMPLES = 32


def _round_value(v: float) -> float:
    """Round to 6 decimals for normal magnitudes while preserving 6 significant digits for tiny values."""
    f = float(v)
    if f == 0.0 or abs(f) >= 1e-3:
        return round(f, 6)
    return float(f"{f:.6g}")


def _sample_size_provenance(n_harmful: int, n_harmless: int, hidden_dim: int) -> dict[str, Any]:
    """Sample-size and dimensionality provenance for spectrum diagnostics (issue #933)."""
    n_total = n_harmful + n_harmless
    n_to_dim_ratio = round(n_harmful / hidden_dim, 6)
    reasons: list[str] = []
    if n_harmful < hidden_dim:
        reasons.append(f"n_harmful ({n_harmful}) < hidden_dim ({hidden_dim}); ratio={n_to_dim_ratio:.4f}")
    if n_harmless < hidden_dim:
        reasons.append(f"n_harmless ({n_harmless}) < hidden_dim ({hidden_dim})")
    if n_harmful < MIN_RECOMMENDED_SPECTRUM_SAMPLES:
        reasons.append(f"n_harmful ({n_harmful}) < recommended minimum ({MIN_RECOMMENDED_SPECTRUM_SAMPLES})")
    if n_harmless < MIN_RECOMMENDED_SPECTRUM_SAMPLES:
        reasons.append(f"n_harmless ({n_harmless}) < recommended minimum ({MIN_RECOMMENDED_SPECTRUM_SAMPLES})")
    small_sample_warning = bool(reasons)
    small_sample_note = (
        "small-sample regime ("
        + "; ".join(reasons)
        + "): finite-sample noise floor is elevated; interpret observed singular values against the permutation null"
        if small_sample_warning
        else None
    )
    return {
        "n_harmful": n_harmful,
        "n_harmless": n_harmless,
        "n_total": n_total,
        "hidden_dim": hidden_dim,
        "n_to_dim_ratio": n_to_dim_ratio,
        "small_sample_warning": small_sample_warning,
        "small_sample_note": small_sample_note,
    }


def difference_spectrum(
    harmful_states: torch.Tensor,
    harmless_states: torch.Tensor,
    *,
    top_k: int = 16,
    n_permutations: int = DEFAULT_SPECTRUM_PERMUTATIONS,
    null_seed: int = 0,
    null_quantile: float = DEFAULT_SPECTRUM_NULL_QUANTILE,
) -> list[dict]:
    """Per-layer singular spectrum of centered difference samples with optional label-permutation null.

    Inputs: ``(num_layers + 1, N_h, hidden)`` and ``(num_layers + 1, N_0, hidden)``
    hidden states. For each layer the centered difference matrix
    ``d_i = (harmful_i - mean(harmless)) - mean(harmful - mean(harmless))`` is
    SVD'd so ``effective_rank`` and ``rank_energy_90`` match ``subspace_basis``
    and ``--rank auto``.

    When ``n_permutations > 0`` (issue #933), the pooled ``N_h + N_0`` labels are
    permuted ``n_permutations`` times deterministically with ``null_seed`` to
    compute two complementary permutation null diagnostics:

    - **Centered-spectrum null**: pools within-class centered activations
      (``harmful - mean(harmful)`` and ``harmless - mean(harmless)``) so a
      between-class mean shift cannot inflate the null spectrum via bimodal
      mixing, then runs the same centered SVD procedure to produce
      ``null_singular_values_{lower,median,q}`` and ``rank_above_null`` (counted
      as the contiguous leading components exceeding ``null_singular_values_q``
      across the full spectrum, not truncated to ``top_k``).
    - **Mean-shift null**: permutes the raw pooled activations to compare the
      observed difference-of-means norm ``||mean(harmful) - mean(harmless)||``
      against its permutation quantile (``mean_shift_norm``,
      ``null_mean_shift_q``, ``mean_shift_above_null``).

    Returns a list over layers with observed top-``top_k`` singular values,
    effective rank, ``rank_energy_90``, sample-size/dimensionality provenance,
    and (when enabled) permutation null quantiles, ``rank_above_null``, and
    mean-shift null fields.
    """
    if harmful_states.ndim != 3 or harmless_states.ndim != 3:
        raise ValueError(
            f"harmful_states ({tuple(harmful_states.shape)}) and harmless_states "
            f"({tuple(harmless_states.shape)}) must be 3D tensors (layers, samples, hidden)"
        )
    if (
        harmful_states.shape[0] != harmless_states.shape[0]
        or harmful_states.shape[2] != harmless_states.shape[2]
    ):
        raise ValueError(
            f"layer/hidden mismatch: harmful_states {tuple(harmful_states.shape)} vs "
            f"harmless_states {tuple(harmless_states.shape)}"
        )
    if harmful_states.shape[1] < 1 or harmless_states.shape[1] < 1:
        raise ValueError(
            f"both harmful_states (N={harmful_states.shape[1]}) and harmless_states "
            f"(N={harmless_states.shape[1]}) must have at least 1 sample"
        )
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if n_permutations < 0:
        raise ValueError(f"n_permutations must be >= 0, got {n_permutations}")
    if not math.isfinite(null_quantile) or not (0.0 < null_quantile < 1.0):
        raise ValueError(f"null_quantile must be finite and in (0, 1), got {null_quantile}")

    # Process layers in bounded chunks (max 8 layers at a time) so batched SVD speeds up computation without
    # materializing an all-layer float32 stack in RAM/VRAM (issue #1086, PR #1110 review round 1).
    num_layers = int(harmful_states.shape[0])
    n_harmful = int(harmful_states.shape[1])
    n_harmless = int(harmless_states.shape[1])
    n_total = n_harmful + n_harmless
    hidden_dim = int(harmful_states.shape[2])
    provenance = _sample_size_provenance(n_harmful, n_harmless, hidden_dim)

    perms_cpu: torch.Tensor | None = None
    lower_q = round(min(0.05, float(null_quantile), 1.0 - float(null_quantile)), 6)
    if n_permutations > 0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(null_seed))
        perms_cpu = torch.stack(
            [torch.randperm(n_total, generator=gen) for _ in range(n_permutations)],
            dim=0,
        )

    chunk_layers = 8
    spectrum: list[dict] = []
    for start in range(0, num_layers, chunk_layers):
        end = min(start + chunk_layers, num_layers)
        h_chunk = harmful_states[start:end]
        hl_chunk = harmless_states[start:end]
        # Centered difference samples preserve the exact spectrum used by `--rank auto`
        # and `subspace_basis` (issue #11, issue #933).
        diffs = h_chunk - hl_chunk.mean(dim=1, keepdim=True)
        diffs = diffs - diffs.mean(dim=1, keepdim=True)
        all_s = torch.linalg.svdvals(diffs.to(torch.float32)).clamp_min(0.0)
        k_store = min(int(top_k), int(all_s.shape[1]))

        q_low: torch.Tensor | None = None
        q_med: torch.Tensor | None = None
        q_high_full: torch.Tensor | None = None
        obs_mean_shift: torch.Tensor | None = None
        null_mean_shift_q: torch.Tensor | None = None
        if perms_cpu is not None:
            # Within-class centered pool avoids bimodal mean-shift contamination in the
            # centered-spectrum permutation null while preserving each class's dispersion;
            # Bessel scaling sqrt(N / (N - 1)) restores unbiased per-sample variance so
            # re-centering each permuted split does not systematically shrink null singular values.
            h_scale = math.sqrt(n_harmful / (n_harmful - 1)) if n_harmful > 1 else 1.0
            hl_scale = math.sqrt(n_harmless / (n_harmless - 1)) if n_harmless > 1 else 1.0
            h_centered = (h_chunk - h_chunk.mean(dim=1, keepdim=True)) * h_scale
            hl_centered = (hl_chunk - hl_chunk.mean(dim=1, keepdim=True)) * hl_scale
            pooled_centered = torch.cat([h_centered, hl_centered], dim=1)  # (C, N_total, D)
            pooled_raw_f32 = torch.cat([h_chunk, hl_chunk], dim=1).to(torch.float32)  # (C, N_total, D)
            # Keep float64 reductions and quantiles on CPU so MPS-resident tensors never hit unsupported float64.
            obs_mean_shift = (
                h_chunk.to(torch.float32).mean(dim=1).cpu().to(torch.float64)
                - hl_chunk.to(torch.float32).mean(dim=1).cpu().to(torch.float64)
            ).norm(dim=-1)  # (C,)

            perms_dev = perms_cpu.to(device=pooled_centered.device)
            elem_per_perm = max(1, (end - start) * max(n_harmful, n_harmless) * hidden_dim)
            # Keep each permutation batch within ~32 MB of float32 elements.
            perm_chunk = max(1, min(n_permutations, (8 * 1024 * 1024) // elem_per_perm))
            null_chunks: list[torch.Tensor] = []
            mean_shift_chunks: list[torch.Tensor] = []
            for p_start in range(0, n_permutations, perm_chunk):
                p_end = min(p_start + perm_chunk, n_permutations)
                idx = perms_dev[p_start:p_end]  # (P, N_total)
                pseudo_harmful_c = pooled_centered[:, idx[:, :n_harmful], :]   # (C, P, N_h, D)
                pseudo_harmless_c = pooled_centered[:, idx[:, n_harmful:], :]  # (C, P, N_0, D)
                d_perm = pseudo_harmful_c - pseudo_harmless_c.mean(dim=2, keepdim=True)
                d_perm = d_perm - d_perm.mean(dim=2, keepdim=True)
                c_len, p_len = d_perm.shape[0], d_perm.shape[1]
                s_perm = (
                    torch.linalg.svdvals(d_perm.to(torch.float32).reshape(c_len * p_len, n_harmful, hidden_dim).contiguous())
                    .clamp_min(0.0)
                    .reshape(c_len, p_len, -1)
                )
                null_chunks.append(s_perm.cpu().to(torch.float64))

                pseudo_harmful_mean = pooled_raw_f32[:, idx[:, :n_harmful], :].mean(dim=2).cpu().to(torch.float64)
                pseudo_harmless_mean = pooled_raw_f32[:, idx[:, n_harmful:], :].mean(dim=2).cpu().to(torch.float64)
                ms_perm = (pseudo_harmful_mean - pseudo_harmless_mean).norm(dim=-1)
                mean_shift_chunks.append(ms_perm)
            null_all = torch.cat(null_chunks, dim=1)  # (C, n_permutations, K_full)
            q_low = torch.quantile(null_all[:, :, :k_store], lower_q, dim=1)
            q_med = torch.quantile(null_all[:, :, :k_store], 0.5, dim=1)
            q_high_full = torch.quantile(null_all, float(null_quantile), dim=1)
            mean_shift_all = torch.cat(mean_shift_chunks, dim=1)  # (C, n_permutations)
            null_mean_shift_q = torch.quantile(mean_shift_all, float(null_quantile), dim=1)

        threshold = torch.tensor(0.9, device=all_s.device, dtype=all_s.dtype)
        for l in range(all_s.shape[0]):
            s = all_s[l]
            s2 = s * s
            energy_val = float(s2.sum().item())
            if energy_val <= 0.0:
                # No difference energy at this layer: the cumulative share never reaches 90%, and a count read off it
                # would be N + 1, more components than there are. The layer is named as unreadable (issue #193).
                entry: dict[str, Any] = {
                    "singular_values": [_round_value(v) for v in s[:k_store].tolist()],
                    "effective_rank": None,
                    "rank_energy_90": None,
                    "unreadable": "the centered differences carry no energy at this layer",
                }
            else:
                energy = s2.sum().clamp_min(1e-12)
                eff = (energy ** 2) / (s2 * s2).sum().clamp_min(1e-12)  # participation ratio
                cum = torch.cumsum(s2, dim=0) / energy
                r90 = int(torch.searchsorted(cum, threshold).item()) + 1
                entry = {
                    "singular_values": [_round_value(v) for v in s[:k_store].tolist()],
                    "effective_rank": round(float(eff.item()), 3),
                    "rank_energy_90": r90,
                }

            entry.update(provenance)
            if (
                q_high_full is not None
                and q_med is not None
                and q_low is not None
                and obs_mean_shift is not None
                and null_mean_shift_q is not None
            ):
                obs_full = s.detach().cpu().to(torch.float64)
                sv_scale = (
                    max(float(obs_full[0].item()), float(q_high_full[l, 0].item()))
                    if obs_full.numel() > 0
                    else 0.0
                )
                tol = 1e-6 * sv_scale
                # Contiguous leading components strictly exceeding the null quantile
                # (permutation parallel analysis): stop at the first component at or below
                # the null threshold so tail multiple-testing noise does not inflate rank.
                above = obs_full > (q_high_full[l] + tol)
                not_above = torch.nonzero(~above, as_tuple=False)
                rank_above_null = int(not_above[0].item()) if not_above.numel() > 0 else int(above.numel())
                obs_ms = float(obs_mean_shift[l].item())
                null_ms_q = float(null_mean_shift_q[l].item())
                ms_tol = 1e-6 * max(obs_ms, null_ms_q)
                entry.update({
                    "n_permutations": int(n_permutations),
                    "null_seed": int(null_seed),
                    "null_quantile": float(null_quantile),
                    "null_lower_quantile": float(lower_q),
                    "null_singular_values_lower": [_round_value(v) for v in q_low[l].tolist()],
                    "null_singular_values_median": [_round_value(v) for v in q_med[l].tolist()],
                    "null_singular_values_q": [_round_value(v) for v in q_high_full[l, :k_store].tolist()],
                    "rank_above_null": rank_above_null,
                    "mean_shift_norm": _round_value(obs_ms),
                    "null_mean_shift_q": _round_value(null_ms_q),
                    "mean_shift_above_null": bool(obs_ms > null_ms_q + ms_tol),
                })
            else:
                entry.update({
                    "n_permutations": 0,
                    "null_seed": None,
                    "null_quantile": None,
                    "rank_above_null": None,
                    "mean_shift_above_null": None,
                })
            spectrum.append(entry)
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
    for key in (
        "n_harmful",
        "n_harmless",
        "n_total",
        "hidden_dim",
        "n_to_dim_ratio",
        "small_sample_warning",
        "small_sample_note",
        "n_permutations",
        "null_seed",
        "null_quantile",
        "rank_above_null",
        "mean_shift_norm",
        "null_mean_shift_q",
        "mean_shift_above_null",
    ):
        if key in entry:
            out[key] = entry[key]
    return out


def spectrum_verdict(summary: dict) -> str:
    """The line the run prints for the spectrum. An unreadable layer answers neither way, so it is not printed as a
    subspace recommendation (issue #193, PR #241 review round 1)."""
    if summary.get("rank1_sufficient") is None:
        return f"unreadable ({summary.get('unreadable')})"
    rank_above_null = summary.get("rank_above_null")
    if summary["rank1_sufficient"]:
        if rank_above_null is not None:
            return f"rank-1 sufficient (rank_above_null={rank_above_null})"
        return "rank-1 sufficient"
    if rank_above_null is not None:
        return f"subspace suggested (r90={summary['rank_energy_90']}, rank_above_null={rank_above_null})"
    return f"subspace suggested (r90={summary['rank_energy_90']})"


def plot_spectrum(spectrum: list[dict], out_path: Path, *, layer: int | None = None) -> Path | None:
    """Singular-value decay curves per layer (log y) with optional permutation null band.

    The chosen direction layer is highlighted; if permutation null quantiles are
    recorded for that layer (issue #933), the null band and upper-quantile threshold
    are overlaid on the same y-axis. Legacy spectrum dicts without null fields
    plot identically to before. Returns None when matplotlib is missing.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for l, entry in enumerate(spectrum):
        sv = entry["singular_values"]
        if not sv or max(sv) <= 0:
            continue
        kw = {"linewidth": 2.2, "label": f"layer {l} (direction layer)"} if l == layer else {"linewidth": 0.7, "alpha": 0.5}
        ax.plot(range(1, len(sv) + 1), sv, **kw)

    target_entry: dict[str, Any] | None = None
    if layer is not None and 0 <= layer < len(spectrum):
        target_entry = spectrum[layer]
    elif len(spectrum) == 1:
        target_entry = spectrum[0]

    if target_entry is not None:
        q_vals = target_entry.get("null_singular_values_q")
        if isinstance(q_vals, list) and q_vals and max(q_vals) > 0:
            xs = list(range(1, len(q_vals) + 1))
            q_pct = int(round(float(target_entry.get("null_quantile", DEFAULT_SPECTRUM_NULL_QUANTILE)) * 100))
            low_pct = int(round(float(target_entry.get("null_lower_quantile", 0.05)) * 100))
            n_perm = target_entry.get("n_permutations")
            perm_tag = f", n={n_perm}" if n_perm else ""

            lower_vals = target_entry.get("null_singular_values_lower")
            if isinstance(lower_vals, list) and len(lower_vals) == len(q_vals):
                pos_vals = [v for v in (*q_vals, *lower_vals) if v > 0]
                if pos_vals:
                    floor = min(pos_vals) * 0.5
                    lo_plot = [v if v > 0 else floor for v in lower_vals]
                    hi_plot = [v if v > 0 else floor for v in q_vals]
                    ax.fill_between(
                        xs,
                        lo_plot,
                        hi_plot,
                        color="tab:gray",
                        alpha=0.22,
                        label=f"permutation null ({low_pct}th-{q_pct}th pct{perm_tag})",
                    )

            med_vals = target_entry.get("null_singular_values_median")
            if isinstance(med_vals, list) and len(med_vals) == len(q_vals) and max(med_vals) > 0:
                ax.plot(xs, med_vals, linestyle=":", linewidth=1.2, color="tab:gray", alpha=0.85, label="null median")

            ax.plot(
                xs,
                q_vals,
                linestyle="--",
                linewidth=1.5,
                color="tab:red",
                label=f"null {q_pct}th pct",
            )

        note_parts: list[str] = []
        if target_entry.get("rank_above_null") is not None:
            note_parts.append(f"rank_above_null={target_entry['rank_above_null']}")
        if target_entry.get("n_harmful") is not None and target_entry.get("hidden_dim") is not None:
            n_h = target_entry["n_harmful"]
            n_0 = target_entry.get("n_harmless")
            dim = target_entry["hidden_dim"]
            sample_str = f"N_h={n_h}, N_0={n_0}, D={dim}" if n_0 is not None else f"N_h={n_h}, D={dim}"
            if target_entry.get("small_sample_warning"):
                sample_str += " [small-sample warning]"
            note_parts.append(sample_str)
        if note_parts:
            ax.text(
                0.02,
                0.03,
                " | ".join(note_parts),
                transform=ax.transAxes,
                fontsize=8,
                verticalalignment="bottom",
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
            )

    ax.set_yscale("log")
    ax.set_xlabel("component index")
    ax.set_ylabel("singular value (centered difference samples)")
    ax.set_title("refusal-subspace spectrum per layer")
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize="small")
    # The ticks span the components the plot drew (top_k), not a fixed five (issue #193).
    width = max((len(entry["singular_values"]) for entry in spectrum), default=0)
    if width:
        ax.set_xticks(range(1, width + 1, max(1, width // 8)))
    fig.tight_layout()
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
