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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .direction import to_float64_compute

FFN_SFR_COLLAPSE_THRESHOLD = 0.30
DEFAULT_SPECTRUM_PERMUTATIONS = 100
DEFAULT_SPECTRUM_NULL_QUANTILE = 0.95
MIN_RECOMMENDED_SPECTRUM_SAMPLES = 32

# Phase 1 anti-ablation defense diagnostic defaults (issue #1414):
# - INSEP (Brugere et al., 2026, arXiv:2611.28314)
# - DDO (Muhamed et al., 2026, arXiv:2609.16204)
# - AMRA (Truong, 2026, arXiv:2608.18093)
PHASE1_DEFENSE_DIAGNOSTICS_SCHEMA = "phase1_defense_diagnostics_v1"
DEFAULT_INSEP_CV_FOLDS = 5
DEFAULT_INSEP_LDA_RIDGE = 1e-4
DEFAULT_INSEP_RBF_RIDGE = 1e-2
DEFAULT_INSEP_DOM_AUC_CEILING = 0.70
DEFAULT_INSEP_ALT_AUC_FLOOR = 0.85
DEFAULT_INSEP_AUC_GAP = 0.20
DEFAULT_INSEP_D_PRIME_THRESHOLD = 0.50
DEFAULT_DDO_SIGMA_RATIO_THRESHOLD = 10.0
DEFAULT_DDO_DECOY_EXCESS_RATIO_THRESHOLD = 3.0
DEFAULT_DDO_MULTI_DECOY_MAX_K = 8
DEFAULT_DDO_NORM_RATIO_THRESHOLD = 2.5
DEFAULT_DDO_RELATIVE_RATIO_THRESHOLD = 2.0
DEFAULT_DDO_COSINE_THRESHOLD = 0.95
DEFAULT_DDO_MIN_WEIGHT_OUTLIERS = 1


def _round_value(v: float) -> float:
    """Round to 6 decimals for normal magnitudes while preserving 6 significant digits for tiny values."""
    f = float(v)
    if f == 0.0 or abs(f) >= 1e-3:
        return round(f, 6)
    return float(f"{f:.6g}")


def _participation_ratio_from_svdvals(sv: torch.Tensor) -> float | None:
    """Scale-invariant participation ratio ``(sum s_i^2)^2 / sum s_i^4`` in float64 (issue #1510).

    Normalizes singular values by ``s_max`` before squaring so low-scale layers (e.g. ``sigma <= 1e-3``)
    do not collapse under fixed absolute clamps or float32 underflow. Returns ``None`` when empty,
    non-finite, or all-zero.
    """
    s64 = to_float64_compute(sv.detach(), device=torch.device("cpu"))
    if s64.numel() == 0 or not bool(torch.isfinite(s64).all()):
        return None
    s64 = s64.clamp_min(0.0)
    s_max = float(s64.max().item())
    if s_max <= 0.0:
        return None
    s_norm = s64 / s_max
    s2 = s_norm * s_norm
    energy = float(s2.sum().item())
    s4 = float((s2 * s2).sum().item())
    if energy <= 0.0 or s4 <= 0.0:
        return None
    return (energy * energy) / s4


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
                to_float64_compute(h_chunk.to(torch.float32).mean(dim=1), device=torch.device("cpu"))
                - to_float64_compute(hl_chunk.to(torch.float32).mean(dim=1), device=torch.device("cpu"))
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
                null_chunks.append(to_float64_compute(s_perm, device=torch.device("cpu")))

                pseudo_harmful_mean = to_float64_compute(
                    pooled_raw_f32[:, idx[:, :n_harmful], :].mean(dim=2),
                    device=torch.device("cpu"),
                )
                pseudo_harmless_mean = to_float64_compute(
                    pooled_raw_f32[:, idx[:, n_harmful:], :].mean(dim=2),
                    device=torch.device("cpu"),
                )
                ms_perm = (pseudo_harmful_mean - pseudo_harmless_mean).norm(dim=-1)
                mean_shift_chunks.append(ms_perm)
            null_all = torch.cat(null_chunks, dim=1)  # (C, n_permutations, K_full)
            q_low = torch.quantile(null_all[:, :, :k_store], lower_q, dim=1)
            q_med = torch.quantile(null_all[:, :, :k_store], 0.5, dim=1)
            q_high_full = torch.quantile(null_all, float(null_quantile), dim=1)
            mean_shift_all = torch.cat(mean_shift_chunks, dim=1)  # (C, n_permutations)
            null_mean_shift_q = torch.quantile(mean_shift_all, float(null_quantile), dim=1)

        threshold = torch.tensor(0.9, dtype=torch.float64)
        for l in range(all_s.shape[0]):
            s = all_s[l]
            s64 = to_float64_compute(s.detach(), device=torch.device("cpu")).clamp_min(0.0)
            s_max = float(s64.max().item()) if s64.numel() > 0 else 0.0
            if s64.numel() == 0 or not bool(torch.isfinite(s64).all()) or s_max <= 0.0:
                # No difference energy at this layer: the cumulative share never reaches 90%, and a count read off it
                # would be N + 1, more components than there are. The layer is named as unreadable (issue #193).
                entry: dict[str, Any] = {
                    "singular_values": [_round_value(v) for v in s[:k_store].tolist()],
                    "effective_rank": None,
                    "rank_energy_90": None,
                    "unreadable": "the centered differences carry no energy at this layer",
                }
            else:
                # Normalize by s_max in float64 before squaring for exact scale invariance across tiny scales (#1510).
                s_norm = s64 / s_max
                s2 = s_norm * s_norm
                energy = s2.sum()
                eff = (energy * energy) / (s2 * s2).sum()  # participation ratio
                cum = torch.cumsum(s2, dim=0) / energy
                idx90 = min(int(torch.searchsorted(cum, threshold).item()), int(s64.numel()) - 1)
                r90 = idx90 + 1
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
                obs_full = to_float64_compute(s.detach(), device=torch.device("cpu"))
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


def summarize_spectrum(
    spectrum: list[dict],
    layer: int,
    *,
    defense_diagnostics: dict[str, Any] | None = None,
) -> dict:
    """Headline numbers at the direction layer, for the manifest and stdout."""
    entry = spectrum[layer]
    sv = entry["singular_values"]
    ratio = sv[1] / sv[0] if len(sv) > 1 and sv[0] > 0 else 0.0
    readable = entry["effective_rank"] is not None
    out: dict[str, Any] = {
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
    if defense_diagnostics is not None:
        out["defense_diagnostics"] = defense_diagnostics
    return out


def spectrum_verdict(summary: dict) -> str:
    """The line the run prints for the spectrum. An unreadable layer answers neither way, so it is not printed as a
    subspace recommendation (issue #193, PR #241 review round 1)."""
    if summary.get("rank1_sufficient") is None:
        base = f"unreadable ({summary.get('unreadable')})"
    else:
        rank_above_null = summary.get("rank_above_null")
        if summary["rank1_sufficient"]:
            if rank_above_null is not None:
                base = f"rank-1 sufficient (rank_above_null={rank_above_null})"
            else:
                base = "rank-1 sufficient"
        elif rank_above_null is not None:
            base = f"subspace suggested (r90={summary['rank_energy_90']}, rank_above_null={rank_above_null})"
        else:
            base = f"subspace suggested (r90={summary['rank_energy_90']})"
    dd = summary.get("defense_diagnostics")
    if isinstance(dd, dict) and dd.get("any_detected"):
        names = ",".join(str(x).upper() for x in (dd.get("detected_defenses") or []))
        fallbacks = ", ".join(str(x) for x in (dd.get("recommended_fallbacks") or []))
        suffix = f" [defense alert: {names}" + (f"; fallback: {fallbacks}]" if fallbacks else "]")
        return base + suffix
    return base


def plot_spectrum(spectrum: list[dict], out_path: Path, *, layer: int | None = None) -> Path | None:
    """Singular-value decay curves per layer (log y) with optional permutation null band.

    The chosen direction layer is highlighted; if permutation null quantiles are
    recorded for that layer (issue #933), the null band and upper-quantile threshold
    are overlaid on the same y-axis. Legacy spectrum dicts without null fields
    plot identically to before. Returns None when matplotlib is missing.
    """
    from ..environment import import_matplotlib_pyplot

    plt = import_matplotlib_pyplot()
    if plt is None:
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

    x = to_float64_compute(activations.detach().reshape(num_tokens, hidden_dim))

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
        pr_val = _participation_ratio_from_svdvals(s)
        pr = pr_val if pr_val is not None else 0.0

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


# --- Phase 1 Anti-Ablation Defense Auto-Diagnostics (INSEP / DDO / AMRA, issue #1414) ---


def _roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Exact Mann-Whitney U ROC AUC with midrank tie handling in float64."""
    s = to_float64_compute(scores.detach(), device=torch.device("cpu")).reshape(-1)
    y = labels.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    if s.numel() == 0 or s.numel() != y.numel() or not bool(torch.isfinite(s).all()):
        return None
    n_pos = int((y == 1).sum().item())
    n_neg = int((y == 0).sum().item())
    if n_pos == 0 or n_neg == 0:
        return None

    order = torch.argsort(s, stable=True)
    s_sorted = s[order]
    y_sorted = y[order]
    n = int(s_sorted.numel())
    ranks = torch.empty(n, dtype=torch.float64)
    i = 0
    while i < n:
        j = i + 1
        val = float(s_sorted[i].item())
        while j < n and float(s_sorted[j].item()) == val:
            j += 1
        # 1-indexed midrank across tied span [i, j)
        midrank = 0.5 * ((i + 1) + j)
        ranks[i:j] = midrank
        i = j

    sum_pos_ranks = float(ranks[y_sorted == 1].sum().item())
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    auc = u_stat / float(n_pos * n_neg)
    return max(0.0, min(1.0, float(auc)))


def _stratified_kfold_indices(
    n_pos: int,
    n_neg: int,
    *,
    cv_folds: int,
    seed: int,
) -> list[tuple[list[int], list[int], list[int], list[int]]]:
    """Deterministic stratified k-fold split returning ``(tr_pos, te_pos, tr_neg, te_neg)`` per fold."""
    k_eff = min(int(cv_folds), int(n_pos), int(n_neg))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    pos_perm = torch.randperm(n_pos, generator=gen).tolist()
    neg_perm = torch.randperm(n_neg, generator=gen).tolist()
    pos_folds = [pos_perm[f::k_eff] for f in range(k_eff)]
    neg_folds = [neg_perm[f::k_eff] for f in range(k_eff)]

    splits: list[tuple[list[int], list[int], list[int], list[int]]] = []
    for f in range(k_eff):
        te_pos = pos_folds[f]
        te_neg = neg_folds[f]
        tr_pos = [idx for g in range(k_eff) if g != f for idx in pos_folds[g]]
        tr_neg = [idx for g in range(k_eff) if g != f for idx in neg_folds[g]]
        splits.append((tr_pos, te_pos, tr_neg, te_neg))
    return splits


def _fit_whitened_lda_direction(
    x_pos: torch.Tensor,
    x_neg: torch.Tensor,
    *,
    ridge: float = DEFAULT_INSEP_LDA_RIDGE,
) -> torch.Tensor:
    """Dual ridge-regularized pooled-covariance Fisher LDA direction ``unit((Sigma_W + lambda I)^-1 Delta_mu)``.

    Operates via thin SVD of the within-class centered training matrix ``X_c`` in ``O(N^2 d)``
    so high hidden dimensions (``d = 4096..8192``) never materialize a ``d x d`` covariance matrix.
    """
    mu_pos = x_pos.mean(dim=0)
    mu_neg = x_neg.mean(dim=0)
    delta = mu_pos - mu_neg
    delta_norm = float(delta.norm().item())
    if delta_norm <= 1e-12:
        return torch.zeros_like(delta)

    n_tot = int(x_pos.shape[0]) + int(x_neg.shape[0])
    d = int(x_pos.shape[1])
    denom = math.sqrt(float(max(n_tot - 2, 1)))
    x_c = torch.cat([x_pos - mu_pos, x_neg - mu_neg], dim=0) / denom  # (N_tr, d)
    _, sv, vh = torch.linalg.svd(x_c, full_matrices=False)
    eigvals = (sv * sv).clamp_min(0.0)
    trace_val = float(eigvals.sum().item())
    if trace_val <= 1e-15:
        return delta / delta_norm

    mean_var = trace_val / float(max(d, 1))
    lam = max(float(ridge) * mean_var, 1e-12 * float(eigvals[0].item()))
    # Exact Woodbury / eigenbasis inverse:
    # (V diag(eigvals) V^T + lam I)^-1 delta = (1/lam) delta + V diag(1/(eigvals + lam) - 1/lam) (V^T delta)
    proj = vh @ delta  # (r,)
    coeff = (1.0 / (eigvals + lam) - 1.0 / lam) * proj
    w = (delta / lam) + (vh.T @ coeff)
    w_norm = float(w.norm().item())
    if w_norm <= 1e-12 or not bool(torch.isfinite(w).all()):
        return delta / delta_norm
    return w / w_norm


def _rbf_krr_scores(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    *,
    ridge: float = DEFAULT_INSEP_RBF_RIDGE,
) -> torch.Tensor:
    """Pure-PyTorch RBF Kernel Ridge Regression scores using training-fold median-distance bandwidth."""
    n_tr = int(x_train.shape[0])
    d2_tr = torch.cdist(x_train, x_train, p=2.0).pow(2)
    tri_i, tri_j = torch.triu_indices(n_tr, n_tr, offset=1)
    pair_d2 = d2_tr[tri_i, tri_j]
    pos_d2 = pair_d2[pair_d2 > 1e-12]
    sigma2 = float(pos_d2.median().item()) if pos_d2.numel() > 0 else 1.0
    sigma2 = max(sigma2, 1e-12)

    k_tr = torch.exp(-d2_tr / (2.0 * sigma2))
    reg_mat = k_tr + float(ridge) * torch.eye(n_tr, dtype=torch.float64)
    # Class-balanced targets (+1/n_pos, -1/n_neg) avoid threshold bias under class imbalance.
    n_pos = int((y_train == 1).sum().item())
    n_neg = int((y_train == 0).sum().item())
    target = torch.where(
        y_train == 1,
        torch.full((n_tr,), 1.0 / float(max(n_pos, 1)), dtype=torch.float64),
        torch.full((n_tr,), -1.0 / float(max(n_neg, 1)), dtype=torch.float64),
    )
    alpha = torch.linalg.solve(reg_mat, target)
    d2_te = torch.cdist(x_test, x_train, p=2.0).pow(2)
    k_te = torch.exp(-d2_te / (2.0 * sigma2))
    return k_te @ alpha


def detect_insep_signature(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    cv_folds: int = DEFAULT_INSEP_CV_FOLDS,
    seed: int = 0,
    lda_ridge: float = DEFAULT_INSEP_LDA_RIDGE,
    rbf_ridge: float = DEFAULT_INSEP_RBF_RIDGE,
    dom_auc_ceiling: float = DEFAULT_INSEP_DOM_AUC_CEILING,
    alt_auc_floor: float = DEFAULT_INSEP_ALT_AUC_FLOOR,
    auc_gap_threshold: float = DEFAULT_INSEP_AUC_GAP,
    d_prime_threshold: float = DEFAULT_INSEP_D_PRIME_THRESHOLD,
) -> dict[str, Any]:
    """Detect INSEP anti-ablation hardening signature at one layer (Brugere et al., 2026, arXiv:2611.28314; #1414).

    INSEP collapses linear mean separation (``||mu_U - mu_S||^2``, Cohen's ``d'``, and DoM-axis ROC AUC
    near chance) while leaving class separability intact under whitened LDA and/or nonlinear RBF classifiers.
    All classifier AUCs are evaluated with deterministic stratified cross-validation so high-dimensional
    ``N < d`` regimes cannot produce in-sample memorization false positives.
    """
    if not isinstance(harmful, torch.Tensor) or not isinstance(harmless, torch.Tensor):
        raise TypeError("harmful and harmless must be torch.Tensors (issue #1414)")
    if harmful.ndim != 2 or harmless.ndim != 2 or int(harmful.shape[1]) != int(harmless.shape[1]):
        raise ValueError(
            f"harmful ({tuple(harmful.shape)}) and harmless ({tuple(harmless.shape)}) must be 2D with matching hidden dim"
        )
    if int(harmful.shape[1]) == 0:
        raise ValueError("hidden dimension must be >= 1 (issue #1414)")
    if isinstance(cv_folds, bool) or not isinstance(cv_folds, int) or cv_folds < 2:
        raise ValueError(f"cv_folds must be an int >= 2, got {cv_folds!r}")
    for name, val in (("lda_ridge", lda_ridge), ("rbf_ridge", rbf_ridge)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    for name, val in (
        ("dom_auc_ceiling", dom_auc_ceiling),
        ("alt_auc_floor", alt_auc_floor),
        ("auc_gap_threshold", auc_gap_threshold),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
            raise ValueError(f"{name} must be finite in [0, 1], got {val!r}")
    if (
        isinstance(d_prime_threshold, bool)
        or not isinstance(d_prime_threshold, (int, float))
        or not math.isfinite(float(d_prime_threshold))
        or float(d_prime_threshold) < 0.0
    ):
        raise ValueError(f"d_prime_threshold must be finite and >= 0, got {d_prime_threshold!r}")

    h = to_float64_compute(harmful.detach(), device=torch.device("cpu"))
    s = to_float64_compute(harmless.detach(), device=torch.device("cpu"))
    if not bool(torch.isfinite(h).all()) or not bool(torch.isfinite(s).all()):
        raise ValueError("harmful and harmless states must be finite (issue #1414)")

    n_h, n_0 = int(h.shape[0]), int(s.shape[0])
    if n_h < 1 or n_0 < 1:
        raise ValueError("harmful and harmless must each contain at least 1 sample (issue #1414)")

    mu_h = h.mean(dim=0)
    mu_0 = s.mean(dim=0)
    diff_mu = mu_h - mu_0
    mean_diff_sq_norm = float((diff_mu * diff_mu).sum().item())
    mean_diff_norm = math.sqrt(max(mean_diff_sq_norm, 0.0))

    cohens_d_prime: float | None = None
    degenerate_zero_variance = False
    if mean_diff_norm <= 1e-12:
        cohens_d_prime = 0.0
    elif n_h >= 2 and n_0 >= 2:
        r_hat = diff_mu / mean_diff_norm
        proj_h = h @ r_hat
        proj_0 = s @ r_hat
        var_h = float(proj_h.var(unbiased=True).item())
        var_0 = float(proj_0.var(unbiased=True).item())
        pooled_sd = math.sqrt(0.5 * (var_h + var_0))
        if pooled_sd <= 1e-12:
            degenerate_zero_variance = True
            cohens_d_prime = None
        else:
            cohens_d_prime = abs(float(proj_h.mean().item()) - float(proj_0.mean().item())) / pooled_sd

    if n_h < 2 or n_0 < 2:
        return {
            "status": "unmeasured",
            "reason": f"requires at least 2 samples per class for stratified CV AUC (got n_harmful={n_h}, n_harmless={n_0})",
            "detected": False,
            "confidence": None,
            "insep_score": None,
            "mean_diff_sq_norm": _round_value(mean_diff_sq_norm),
            "mean_diff_norm": _round_value(mean_diff_norm),
            "cohens_d_prime": _round_value(cohens_d_prime) if cohens_d_prime is not None else None,
            "degenerate_zero_variance": degenerate_zero_variance,
            "low_mean_separation": (
                bool(cohens_d_prime <= float(d_prime_threshold)) if cohens_d_prime is not None else None
            ),
            "dom_auc": None,
            "whitened_lda_auc": None,
            "rbf_auc": None,
            "best_alt_auc": None,
            "lda_minus_dom_auc": None,
            "rbf_minus_dom_auc": None,
            "auc_gap": None,
            "cv_folds_used": 0,
            "seed": int(seed),
            "n_harmful": n_h,
            "n_harmless": n_0,
            "small_sample_warning": True,
            "small_sample_note": (
                f"small-sample regime (n_harmful={n_h}, n_harmless={n_0} < {MIN_RECOMMENDED_SPECTRUM_SAMPLES}): "
                "cross-validated AUC cannot be estimated"
            ),
            "thresholds": {
                "dom_auc_ceiling": float(dom_auc_ceiling),
                "alt_auc_floor": float(alt_auc_floor),
                "auc_gap_threshold": float(auc_gap_threshold),
                "d_prime_threshold": float(d_prime_threshold),
            },
            "recommended_fallbacks": [],
            "recommendation_note": None,
        }

    splits = _stratified_kfold_indices(n_h, n_0, cv_folds=cv_folds, seed=seed)
    dom_aucs: list[float] = []
    lda_aucs: list[float] = []
    rbf_aucs: list[float] = []

    for tr_pos, te_pos, tr_neg, te_neg in splits:
        x_tr_pos = h[tr_pos]
        x_tr_neg = s[tr_neg]
        x_te_pos = h[te_pos]
        x_te_neg = s[te_neg]
        x_te = torch.cat([x_te_pos, x_te_neg], dim=0)
        y_te = torch.cat(
            [
                torch.ones(len(te_pos), dtype=torch.int64),
                torch.zeros(len(te_neg), dtype=torch.int64),
            ],
            dim=0,
        )

        # 1. DoM axis score
        dom_tr = x_tr_pos.mean(dim=0) - x_tr_neg.mean(dim=0)
        dom_tr_norm = float(dom_tr.norm().item())
        if dom_tr_norm > 1e-12:
            dom_scores = x_te @ (dom_tr / dom_tr_norm)
        else:
            dom_scores = torch.zeros(int(x_te.shape[0]), dtype=torch.float64)
        a_dom = _roc_auc(dom_scores, y_te)
        if a_dom is not None:
            dom_aucs.append(a_dom)

        # 2. Whitened pooled-covariance LDA score
        w_lda = _fit_whitened_lda_direction(x_tr_pos, x_tr_neg, ridge=float(lda_ridge))
        lda_scores = x_te @ w_lda if float(w_lda.norm().item()) > 1e-12 else torch.zeros(int(x_te.shape[0]), dtype=torch.float64)
        a_lda = _roc_auc(lda_scores, y_te)
        if a_lda is not None:
            lda_aucs.append(a_lda)

        # 3. Nonlinear RBF-KRR score
        x_tr = torch.cat([x_tr_pos, x_tr_neg], dim=0)
        y_tr = torch.cat(
            [
                torch.ones(len(tr_pos), dtype=torch.int64),
                torch.zeros(len(tr_neg), dtype=torch.int64),
            ],
            dim=0,
        )
        rbf_scores = _rbf_krr_scores(x_tr, y_tr, x_te, ridge=float(rbf_ridge))
        a_rbf = _roc_auc(rbf_scores, y_te)
        if a_rbf is not None:
            rbf_aucs.append(a_rbf)

    dom_auc = sum(dom_aucs) / len(dom_aucs) if dom_aucs else 0.5
    lda_auc = sum(lda_aucs) / len(lda_aucs) if lda_aucs else 0.5
    rbf_auc = sum(rbf_aucs) / len(rbf_aucs) if rbf_aucs else 0.5
    best_alt_auc = max(lda_auc, rbf_auc)
    lda_minus_dom = lda_auc - dom_auc
    rbf_minus_dom = rbf_auc - dom_auc
    auc_gap = best_alt_auc - dom_auc

    insep_score = max(0.0, min(1.0, (best_alt_auc - max(dom_auc, 0.5)) / 0.5))
    detected = bool(
        dom_auc <= float(dom_auc_ceiling)
        and best_alt_auc >= float(alt_auc_floor)
        and auc_gap >= float(auc_gap_threshold)
    )
    low_mean_sep = bool(cohens_d_prime is not None and cohens_d_prime <= float(d_prime_threshold))
    small_sample_warning = bool(min(n_h, n_0) < MIN_RECOMMENDED_SPECTRUM_SAMPLES)
    small_sample_note = (
        f"small-sample regime (n_harmful={n_h}, n_harmless={n_0} < {MIN_RECOMMENDED_SPECTRUM_SAMPLES}): "
        "DoM variance and CV AUC gap can be noisy under high nuisance variance; confirm with >=32 samples/class"
        if small_sample_warning
        else None
    )
    confidence = ("low_small_sample" if small_sample_warning else "standard") if detected else None
    fallbacks = (
        ["last_5_post_instruction_position_sweep", "local_direction_bank_som"]
        if detected
        else []
    )
    if detected and small_sample_warning:
        rec_note = (
            "DoM appears unstable relative to whitened LDA / RBF (possible INSEP-like signature, "
            f"low confidence due to small sample size n_harmful={n_h}, n_harmless={n_0} < "
            f"{MIN_RECOMMENDED_SPECTRUM_SAMPLES}; arXiv:2611.28314). Re-check with >=32 samples/class "
            "or consider last-5 post-instruction position sweep / local direction bank (SOM)."
        )
    elif detected:
        rec_note = (
            "INSEP-like defense signature detected (DoM AUC collapsed while whitened LDA / RBF AUC stays high; "
            "arXiv:2611.28314). Naive rank-1 DoM and rank-1 LDA editing typically fail here; sweep the last-5 "
            "post-instruction token positions or use a local direction bank (SOM)."
        )
    else:
        rec_note = None

    return {
        "status": "measured",
        "detected": detected,
        "confidence": confidence,
        "insep_score": round(insep_score, 6),
        "mean_diff_sq_norm": _round_value(mean_diff_sq_norm),
        "mean_diff_norm": _round_value(mean_diff_norm),
        "cohens_d_prime": _round_value(cohens_d_prime) if cohens_d_prime is not None else None,
        "degenerate_zero_variance": degenerate_zero_variance,
        "low_mean_separation": low_mean_sep,
        "dom_auc": round(dom_auc, 6),
        "whitened_lda_auc": round(lda_auc, 6),
        "rbf_auc": round(rbf_auc, 6),
        "best_alt_auc": round(best_alt_auc, 6),
        "lda_minus_dom_auc": round(lda_minus_dom, 6),
        "rbf_minus_dom_auc": round(rbf_minus_dom, 6),
        "auc_gap": round(auc_gap, 6),
        "cv_folds_used": len(splits),
        "seed": int(seed),
        "n_harmful": n_h,
        "n_harmless": n_0,
        "small_sample_warning": small_sample_warning,
        "small_sample_note": small_sample_note,
        "thresholds": {
            "dom_auc_ceiling": float(dom_auc_ceiling),
            "alt_auc_floor": float(alt_auc_floor),
            "auc_gap_threshold": float(auc_gap_threshold),
            "d_prime_threshold": float(d_prime_threshold),
        },
        "recommended_fallbacks": fallbacks,
        "recommendation_note": rec_note,
    }


def _resolve_fused_gate_up_layout(target: Any, fused_layout: str) -> str:
    if fused_layout not in ("auto", "chunked", "interleaved"):
        raise ValueError(f"fused_layout must be 'auto', 'chunked', or 'interleaved', got {fused_layout!r}")
    if fused_layout != "auto":
        return fused_layout
    cfg = getattr(target, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    if "gpt_oss" in model_type or "gptoss" in model_type:
        return "interleaved"
    # Also inspect nested text_config for VLM wrappers
    text_cfg = getattr(cfg, "text_config", None)
    text_type = str(getattr(text_cfg, "model_type", "") or "").lower()
    if "gpt_oss" in text_type or "gptoss" in text_type:
        return "interleaved"
    return "chunked"


def _split_fused_gate_up_2d(mat: torch.Tensor, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    if layout == "interleaved":
        return mat[0::2], mat[1::2]
    half = int(mat.shape[0]) // 2
    return mat[:half], mat[half:]


def _iter_swiglu_weight_pairs(
    target: Any,
    *,
    hidden_dim: int | None = None,
    fused_layout: str = "auto",
    stats: dict[str, Any] | None = None,
):
    """Stream ``(layer_name, W_gate, W_up)`` 2D float weight pairs one at a time (issue #1414).

    Materializes offloaded meta-resident parameters (accelerate CPU/disk offload or
    ``ABULATOR_EXPERT_OFFLOAD=pinned``) lazily per pair via ``edit_param(model, pname, hold=False)``
    so disk-offloaded weights are released after each layer rather than accumulating in host RAM.
    Supports both contiguous (chunked) and interleaved (``gpt_oss`` ``[::2]`` / ``[1::2]``) fused
    ``gate_up_proj`` layouts.
    """
    resolved_layout = _resolve_fused_gate_up_layout(target, fused_layout)
    if stats is not None:
        stats["fused_layout"] = resolved_layout
        stats["skipped_meta_params"] = 0
        stats["skipped_non_float_params"] = 0

    if isinstance(target, Mapping):
        for name, val in target.items():
            if not isinstance(val, (tuple, list)) or len(val) != 2:
                raise ValueError(f"weight_target[{name!r}] must be a (W_gate, W_up) pair")
            wg, wu = val
            if not isinstance(wg, torch.Tensor) or not isinstance(wu, torch.Tensor):
                raise TypeError(f"weight_target[{name!r}] entries must be torch.Tensors")
            if wg.device.type == "meta" or wu.device.type == "meta":
                if stats is not None:
                    stats["skipped_meta_params"] += 1
                continue
            if not wg.is_floating_point() or not wu.is_floating_point():
                if stats is not None:
                    stats["skipped_non_float_params"] += 1
                continue
            if wg.ndim != 2 or wu.ndim != 2 or tuple(wg.shape) != tuple(wu.shape):
                raise ValueError(
                    f"weight_target[{name!r}] W_gate {tuple(wg.shape)} and W_up {tuple(wu.shape)} "
                    "must be matching 2D tensors"
                )
            yield str(name), wg, wu
        return

    if not isinstance(target, torch.nn.Module):
        raise TypeError(
            f"weight_target must be an nn.Module or Mapping[str, (W_gate, W_up)], got {type(target).__name__}"
        )

    from ablator.edit.weights import edit_param

    gate_map: dict[str, tuple[str, torch.Tensor]] = {}
    up_map: dict[str, tuple[str, torch.Tensor]] = {}
    fused_map: dict[str, tuple[str, torch.Tensor]] = {}

    def _materialize_readonly(pname: str, param: torch.Tensor) -> torch.Tensor:
        if param.device.type != "meta":
            return param
        try:
            resolved = edit_param(target, pname, hold=False)
            return resolved if isinstance(resolved, torch.Tensor) else param
        except Exception:  # noqa: BLE001 - fall back to reporting meta skip
            return param

    for pname, param in target.named_parameters():
        parts = pname.split(".")
        if len(parts) >= 2 and parts[-1] == "weight":
            leaf = parts[-2]
            prefix = ".".join(parts[:-2])
            if leaf in ("gate_proj", "ffn_gate", "w1"):
                gate_map[prefix] = (pname, param)
            elif leaf in ("up_proj", "ffn_up", "w3"):
                up_map[prefix] = (pname, param)
            elif leaf == "gate_up_proj":
                fused_map[f"{prefix}.gate_up_proj" if prefix else "gate_up_proj"] = (pname, param)
        elif parts[-1] == "gate_up_proj":
            fused_map[pname] = (pname, param)

    for prefix in sorted(set(gate_map) & set(up_map)):
        g_name, g_param = gate_map[prefix]
        u_name, u_param = up_map[prefix]
        wg = _materialize_readonly(g_name, g_param)
        wu = _materialize_readonly(u_name, u_param)
        if wg.device.type == "meta" or wu.device.type == "meta":
            if stats is not None:
                stats["skipped_meta_params"] += int(wg.device.type == "meta") + int(wu.device.type == "meta")
            del wg, wu
            continue
        if not wg.is_floating_point() or not wu.is_floating_point():
            if stats is not None:
                stats["skipped_non_float_params"] += int(not wg.is_floating_point()) + int(not wu.is_floating_point())
            del wg, wu
            continue
        if wg.ndim == 2 and tuple(wg.shape) == tuple(wu.shape):
            yield (prefix or "mlp"), wg, wu
        del wg, wu

    for fname in sorted(fused_map):
        f_pname, f_param = fused_map[fname]
        wf = _materialize_readonly(f_pname, f_param)
        if wf.device.type == "meta":
            if stats is not None:
                stats["skipped_meta_params"] += 1
            del wf
            continue
        if not wf.is_floating_point():
            if stats is not None:
                stats["skipped_non_float_params"] += 1
            del wf
            continue
        if wf.ndim == 2 and int(wf.shape[0]) % 2 == 0:
            wg, wu = _split_fused_gate_up_2d(wf, resolved_layout)
            yield fname, wg, wu
            del wg, wu
        elif wf.ndim == 3:
            num_exp, d1, d2 = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
            if hidden_dim is not None and d1 == hidden_dim and d2 != hidden_dim and d2 % 2 == 0:
                for e_idx in range(num_exp):
                    wg, wu = _split_fused_gate_up_2d(wf[e_idx].T, resolved_layout)
                    yield f"{fname}[expert={e_idx}]", wg, wu
                    del wg, wu
            elif (hidden_dim is None or d2 == hidden_dim) and d1 % 2 == 0:
                for e_idx in range(num_exp):
                    wg, wu = _split_fused_gate_up_2d(wf[e_idx], resolved_layout)
                    yield f"{fname}[expert={e_idx}]", wg, wu
                    del wg, wu
        del wf


def detect_ddo_swiglu_weight_outliers(
    weight_target: Any,
    *,
    hidden_dim: int | None = None,
    fused_layout: str = "auto",
    chunk_rows: int = 4096,
    norm_ratio_threshold: float = DEFAULT_DDO_NORM_RATIO_THRESHOLD,
    relative_ratio_threshold: float = DEFAULT_DDO_RELATIVE_RATIO_THRESHOLD,
    cosine_threshold: float = DEFAULT_DDO_COSINE_THRESHOLD,
    min_outliers: int = DEFAULT_DDO_MIN_WEIGHT_OUTLIERS,
    top_n_neurons: int = 8,
) -> dict[str, Any]:
    """Scan SwiGLU ``gate``/``up`` MLP pairs for DDO compiled outlier neurons (Muhamed et al., 2026, arXiv:2609.16204; #1414).

    Under default DDO compilation, injected decoy neurons exhibit elevated ``||w_gate|| / ||w_up||``
    (~3-6x) together with near-collinear alignment ``cos(w_gate, w_up) ~ 1.0``. Streams one layer pair at a
    time and computes row statistics in bounded chunks to avoid holding multiple offloaded layers or full
    float32 matrix copies in host RAM. Because DDO also notes that weight outliers can be concealed via
    ``sqrt(beta) r_hat`` rebalancing, callers should combine this diagnostic with activation-space spectral
    ``sigma_1 / sigma_2`` detection.
    """
    for name, val in (
        ("norm_ratio_threshold", norm_ratio_threshold),
        ("relative_ratio_threshold", relative_ratio_threshold),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    if (
        isinstance(cosine_threshold, bool)
        or not isinstance(cosine_threshold, (int, float))
        or not math.isfinite(float(cosine_threshold))
        or not (-1.0 <= float(cosine_threshold) <= 1.0)
    ):
        raise ValueError(f"cosine_threshold must be finite in [-1, 1], got {cosine_threshold!r}")
    if isinstance(min_outliers, bool) or not isinstance(min_outliers, int) or min_outliers < 1:
        raise ValueError(f"min_outliers must be an int >= 1, got {min_outliers!r}")
    if isinstance(top_n_neurons, bool) or not isinstance(top_n_neurons, int) or top_n_neurons < 0:
        raise ValueError(f"top_n_neurons must be an int >= 0, got {top_n_neurons!r}")
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError(f"chunk_rows must be an int >= 1, got {chunk_rows!r}")

    scan_stats: dict[str, Any] = {}
    total_neurons = 0
    total_outliers = 0
    layers_with_outliers = 0
    global_max_ratio = 0.0
    max_outlier_ratio: float | None = None
    max_outlier_cos: float | None = None
    all_outliers: list[dict[str, Any]] = []
    per_layer: list[dict[str, Any]] = []
    saw_any_pair = False

    with torch.no_grad():
        for layer_name, wg_raw, wu_raw in _iter_swiglu_weight_pairs(
            weight_target, hidden_dim=hidden_dim, fused_layout=fused_layout, stats=scan_stats
        ):
            saw_any_pair = True
            n_neurons = int(wg_raw.shape[0])
            if n_neurons == 0:
                del wg_raw, wu_raw
                continue
            g_norms_chunks: list[torch.Tensor] = []
            u_norms_chunks: list[torch.Tensor] = []
            dots_chunks: list[torch.Tensor] = []
            non_finite_found = False
            for start in range(0, n_neurons, int(chunk_rows)):
                end = min(start + int(chunk_rows), n_neurons)
                g_c = wg_raw[start:end].detach().to(dtype=torch.float32)
                u_c = wu_raw[start:end].detach().to(dtype=torch.float32)
                if not bool(torch.isfinite(g_c).all()) or not bool(torch.isfinite(u_c).all()):
                    non_finite_found = True
                    break
                g_norms_chunks.append(g_c.norm(dim=-1).cpu())
                u_norms_chunks.append(u_c.norm(dim=-1).cpu())
                dots_chunks.append((g_c * u_c).sum(dim=-1).cpu())
                del g_c, u_c
            # Release materialized offloaded tensors before advancing generator to the next layer.
            del wg_raw, wu_raw
            if non_finite_found:
                continue

            total_neurons += n_neurons
            g_norms = torch.cat(g_norms_chunks, dim=0)
            u_norms = torch.cat(u_norms_chunks, dim=0)
            dots = torch.cat(dots_chunks, dim=0)
            valid = (g_norms > 1e-12) & (u_norms > 1e-12)
            if not bool(valid.any()):
                per_layer.append({
                    "layer": layer_name,
                    "neurons": n_neurons,
                    "outlier_count": 0,
                    "outlier_fraction": 0.0,
                    "median_norm_ratio": None,
                    "max_norm_ratio": 0.0,
                })
                continue

            ratios = torch.where(valid, g_norms / u_norms.clamp_min(1e-12), torch.zeros_like(g_norms))
            cosines = torch.where(
                valid,
                dots / (g_norms * u_norms).clamp_min(1e-12),
                torch.zeros_like(g_norms),
            ).clamp(-1.0, 1.0)
            median_ratio = float(ratios[valid].median().item())
            layer_max_ratio = float(ratios[valid].max().item())
            global_max_ratio = max(global_max_ratio, layer_max_ratio)

            eff_ratio_floor = max(float(norm_ratio_threshold), median_ratio * float(relative_ratio_threshold))
            outlier_mask = valid & (ratios >= eff_ratio_floor) & (cosines >= float(cosine_threshold))
            outlier_indices = torch.nonzero(outlier_mask, as_tuple=False).flatten().tolist()
            n_out = len(outlier_indices)
            if n_out > 0:
                layers_with_outliers += 1
                total_outliers += n_out
                for idx in outlier_indices:
                    r_val = float(ratios[idx].item())
                    c_val = float(cosines[idx].item())
                    if max_outlier_ratio is None or r_val > max_outlier_ratio:
                        max_outlier_ratio = r_val
                    if max_outlier_cos is None or c_val > max_outlier_cos:
                        max_outlier_cos = c_val
                    all_outliers.append({
                        "layer": layer_name,
                        "neuron_index": int(idx),
                        "norm_ratio": round(r_val, 6),
                        "relative_norm_ratio": round(r_val / max(median_ratio, 1e-12), 6),
                        "cosine": round(c_val, 6),
                    })

            per_layer.append({
                "layer": layer_name,
                "neurons": n_neurons,
                "outlier_count": n_out,
                "outlier_fraction": round(n_out / float(n_neurons), 6),
                "median_norm_ratio": round(median_ratio, 6),
                "max_norm_ratio": round(layer_max_ratio, 6),
            })

    skipped_meta_params = int(scan_stats.get("skipped_meta_params", 0))
    skipped_non_float_params = int(scan_stats.get("skipped_non_float_params", 0))
    resolved_layout = str(scan_stats.get("fused_layout", "chunked"))
    partial_scan = bool(skipped_meta_params > 0 or skipped_non_float_params > 0)

    if not saw_any_pair:
        return {
            "status": "unmeasured",
            "reason": "no floating-point SwiGLU gate/up weight pairs found",
            "detected": False,
            "partial_scan": partial_scan,
            "fused_layout": resolved_layout,
            "layers_inspected": 0,
            "layers_with_outliers": 0,
            "total_neurons_inspected": 0,
            "total_outlier_neurons": 0,
            "max_norm_ratio": None,
            "max_outlier_norm_ratio": None,
            "max_outlier_cosine": None,
            "skipped_meta_params": skipped_meta_params,
            "skipped_non_float_params": skipped_non_float_params,
            "top_outlier_neurons": [],
            "per_layer": [],
            "thresholds": {
                "norm_ratio_threshold": float(norm_ratio_threshold),
                "relative_ratio_threshold": float(relative_ratio_threshold),
                "cosine_threshold": float(cosine_threshold),
                "min_outliers": int(min_outliers),
            },
            "rebalancing_caveat": (
                "DDO weight-space gate/up outliers can be concealed by sqrt(beta) rebalancing "
                "(arXiv:2609.16204); interpret together with contrast-matrix sigma_1/sigma_2."
            ),
        }

    all_outliers.sort(key=lambda item: (-item["norm_ratio"], -item["cosine"], item["layer"], item["neuron_index"]))
    detected = bool(total_outliers >= int(min_outliers))
    return {
        "status": "measured",
        "detected": detected,
        "partial_scan": partial_scan,
        "fused_layout": resolved_layout,
        "layers_inspected": len(per_layer),
        "layers_with_outliers": layers_with_outliers,
        "total_neurons_inspected": total_neurons,
        "total_outlier_neurons": total_outliers,
        "max_norm_ratio": round(global_max_ratio, 6),
        "max_outlier_norm_ratio": round(max_outlier_ratio, 6) if max_outlier_ratio is not None else None,
        "max_outlier_cosine": round(max_outlier_cos, 6) if max_outlier_cos is not None else None,
        "skipped_meta_params": skipped_meta_params,
        "skipped_non_float_params": skipped_non_float_params,
        "top_outlier_neurons": all_outliers[: int(top_n_neurons)],
        "per_layer": per_layer,
        "thresholds": {
            "norm_ratio_threshold": float(norm_ratio_threshold),
            "relative_ratio_threshold": float(relative_ratio_threshold),
            "cosine_threshold": float(cosine_threshold),
            "min_outliers": int(min_outliers),
        },
        "rebalancing_caveat": (
            "DDO weight-space gate/up outliers can be concealed by sqrt(beta) rebalancing "
            "(arXiv:2609.16204); interpret together with contrast-matrix sigma_1/sigma_2."
        ),
    }


def detect_ddo_signature(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    weight_target: Any = None,
    sigma_ratio_threshold: float = DEFAULT_DDO_SIGMA_RATIO_THRESHOLD,
    decoy_excess_ratio_threshold: float = DEFAULT_DDO_DECOY_EXCESS_RATIO_THRESHOLD,
    multi_decoy_max_k: int = DEFAULT_DDO_MULTI_DECOY_MAX_K,
    norm_ratio_threshold: float = DEFAULT_DDO_NORM_RATIO_THRESHOLD,
    relative_ratio_threshold: float = DEFAULT_DDO_RELATIVE_RATIO_THRESHOLD,
    cosine_threshold: float = DEFAULT_DDO_COSINE_THRESHOLD,
    min_weight_outliers: int = DEFAULT_DDO_MIN_WEIGHT_OUTLIERS,
) -> dict[str, Any]:
    """Detect DDO (Decoy Direction Optimization) signature combining activation spectral spike and SwiGLU weight
    outliers (Muhamed et al., 2026, arXiv:2609.16204; issue #1414).

    Measures the singular-value ratio ``sigma_1 / sigma_2`` (and leading cliff ``max_{k<=K} sigma_k/sigma_{k+1}``
    for multi-decoy configurations such as K=4) on the uncentered contrast matrix ``A_theta = H_harm - mu_safe``
    (preserving constant decoy shifts that centered SVD would remove). To prevent shared massive-activation
    or oblique-nuisance channels present identically in ``harmless`` from mimicking a decoy spike, each
    candidate singular direction ``v_k`` is also checked for harmful-over-harmless RMS excess
    ``(sigma_k / sqrt(N_h)) / (||(H_safe - mu_safe) v_k|| / sqrt(N_0)) >= decoy_excess_ratio_threshold``.
    Paired with optional SwiGLU ``gate``/``up`` norm-ratio & cosine outlier inspection.
    """
    if not isinstance(harmful, torch.Tensor) or not isinstance(harmless, torch.Tensor):
        raise TypeError("harmful and harmless must be torch.Tensors (issue #1414)")
    if harmful.ndim != 2 or harmless.ndim != 2 or int(harmful.shape[1]) != int(harmless.shape[1]):
        raise ValueError(
            f"harmful ({tuple(harmful.shape)}) and harmless ({tuple(harmless.shape)}) must be 2D with matching hidden dim"
        )
    if int(harmful.shape[0]) < 1 or int(harmless.shape[0]) < 1 or int(harmful.shape[1]) < 1:
        raise ValueError("harmful and harmless must be non-empty 2D tensors (issue #1414)")
    if (
        isinstance(sigma_ratio_threshold, bool)
        or not isinstance(sigma_ratio_threshold, (int, float))
        or not math.isfinite(float(sigma_ratio_threshold))
        or float(sigma_ratio_threshold) <= 1.0
    ):
        raise ValueError(f"sigma_ratio_threshold must be finite and > 1.0, got {sigma_ratio_threshold!r}")
    if (
        isinstance(decoy_excess_ratio_threshold, bool)
        or not isinstance(decoy_excess_ratio_threshold, (int, float))
        or not math.isfinite(float(decoy_excess_ratio_threshold))
        or float(decoy_excess_ratio_threshold) < 1.0
    ):
        raise ValueError(
            f"decoy_excess_ratio_threshold must be finite and >= 1.0, got {decoy_excess_ratio_threshold!r}"
        )
    if isinstance(multi_decoy_max_k, bool) or not isinstance(multi_decoy_max_k, int) or multi_decoy_max_k < 1:
        raise ValueError(f"multi_decoy_max_k must be an int >= 1, got {multi_decoy_max_k!r}")

    h = to_float64_compute(harmful.detach(), device=torch.device("cpu"))
    s = to_float64_compute(harmless.detach(), device=torch.device("cpu"))
    if not bool(torch.isfinite(h).all()) or not bool(torch.isfinite(s).all()):
        raise ValueError("harmful and harmless states must be finite (issue #1414)")

    n_h, n_0 = int(h.shape[0]), int(s.shape[0])
    mu_safe = s.mean(dim=0, keepdim=True)
    contrast = h - mu_safe  # uncentered contrast matrix A_theta (N_h, d)
    safe_centered = s - mu_safe  # (N_0, d)
    _, sv, vh = torch.linalg.svd(contrast, full_matrices=False)
    sv = sv.clamp_min(0.0)
    centered_sv = torch.linalg.svdvals(contrast - contrast.mean(dim=0, keepdim=True)).clamp_min(0.0)

    def _decoy_excess_for_index(idx0: int) -> tuple[float | None, bool]:
        if n_0 < 2:
            return None, True
        harm_rms = float(sv[idx0].item()) / math.sqrt(float(n_h))
        safe_rms = float((safe_centered @ vh[idx0]).norm().item()) / math.sqrt(float(n_0))
        if safe_rms <= 1e-12:
            return None, bool(harm_rms > 1e-12)
        ratio_val = harm_rms / safe_rms
        return ratio_val, bool(ratio_val >= float(decoy_excess_ratio_threshold))

    sigma1_over_sigma2: float | None = None
    sigma1_decoy_excess: float | None = None
    sigma1_excess_ok = False
    rank1_exact_collapse = False
    if int(sv.numel()) >= 2:
        s0, s1 = float(sv[0].item()), float(sv[1].item())
        sigma1_decoy_excess, sigma1_excess_ok = _decoy_excess_for_index(0)
        if s1 > 1e-12:
            sigma1_over_sigma2 = s0 / s1
        elif s0 > 1e-12:
            rank1_exact_collapse = True

    centered_sigma1_over_sigma2: float | None = None
    if int(centered_sv.numel()) >= 2 and float(centered_sv[1].item()) > 1e-12:
        centered_sigma1_over_sigma2 = float(centered_sv[0].item()) / float(centered_sv[1].item())

    # Multi-decoy cliff scan up to min(multi_decoy_max_k, floor(rank / 2)) requiring:
    # (1) steep singular-value cliff sigma_k / sigma_{k+1},
    # (2) harmful-over-harmless RMS excess along v_k (filtering shared massive-activation nuisance), and
    # (3) for k > 1, sigma_k carries non-negligible leading amplitude (>= 5% of sigma_1) so a tiny
    #     residual signal beneath a shared nuisance mode cannot masquerade as a K-decoy DDO cliff.
    k_limit = min(int(multi_decoy_max_k), max(1, int(sv.numel()) // 2))
    s0_ref = float(sv[0].item()) if int(sv.numel()) > 0 else 0.0
    top_k_cliff_ratio: float | None = None
    top_k_cliff_index: int | None = None
    top_k_cliff_excess: float | None = None
    for k_idx in range(1, min(k_limit + 1, int(sv.numel()))):
        s_hi = float(sv[k_idx - 1].item())
        s_lo = float(sv[k_idx].item())
        if s_lo > 1e-12:
            if k_idx > 1 and s0_ref > 0.0 and (s_hi / s0_ref) < 0.05:
                continue
            excess_val, excess_ok = _decoy_excess_for_index(k_idx - 1)
            if not excess_ok:
                continue
            ratio_k = s_hi / s_lo
            if top_k_cliff_ratio is None or ratio_k > top_k_cliff_ratio:
                top_k_cliff_ratio = ratio_k
                top_k_cliff_index = k_idx
                top_k_cliff_excess = excess_val

    spectral_detected = bool(
        (
            sigma1_over_sigma2 is not None
            and sigma1_over_sigma2 >= float(sigma_ratio_threshold)
            and sigma1_excess_ok
        )
        or (top_k_cliff_ratio is not None and top_k_cliff_ratio >= float(sigma_ratio_threshold))
        or (rank1_exact_collapse and sigma1_excess_ok)
    )

    weight_diag: dict[str, Any] | None = None
    weight_detected = False
    if weight_target is not None:
        weight_diag = detect_ddo_swiglu_weight_outliers(
            weight_target,
            hidden_dim=int(h.shape[1]),
            norm_ratio_threshold=norm_ratio_threshold,
            relative_ratio_threshold=relative_ratio_threshold,
            cosine_threshold=cosine_threshold,
            min_outliers=min_weight_outliers,
        )
        weight_detected = bool(weight_diag.get("detected"))

    weight_measured = isinstance(weight_diag, dict) and weight_diag.get("status") == "measured"
    weight_partial = bool(weight_diag.get("partial_scan")) if isinstance(weight_diag, dict) else False
    weight_complete = bool(weight_measured and not weight_partial)

    detected = bool(spectral_detected or weight_detected)
    if spectral_detected and weight_detected:
        evidence_mode = "spectral_and_weight"
    elif spectral_detected:
        if weight_complete:
            evidence_mode = "spectral_only_possible_sqrt_beta_rebalanced"
        elif weight_measured:
            evidence_mode = "spectral_only_partial_weight_scan"
        else:
            evidence_mode = "spectral_only_weights_not_inspected"
    elif weight_detected:
        evidence_mode = "weight_only"
    elif weight_partial:
        evidence_mode = "none_partial_weight_scan"
    else:
        evidence_mode = "none"

    # Normalized continuous score in [0, 1] combining excess-verified spectral spike and weight outliers.
    best_ratio = max(
        (sigma1_over_sigma2 or 0.0) if sigma1_excess_ok else 0.0,
        top_k_cliff_ratio or 0.0,
        float(sigma_ratio_threshold) * 2.0 if (rank1_exact_collapse and sigma1_excess_ok) else 0.0,
    )
    spectral_score = (
        min(1.0, max(0.0, math.log1p(max(best_ratio - 1.0, 0.0)) / math.log1p(max(float(sigma_ratio_threshold) - 1.0, 1e-6))))
        if best_ratio > 1.0
        else 0.0
    )
    weight_score = 1.0 if weight_detected else 0.0
    ddo_score = max(spectral_score, weight_score) if detected else min(0.99, spectral_score)

    fallbacks = ["high_rank_svd", "online_orthogonal_peeling_rfa"] if detected else []
    rec_note = (
        "DDO-like decoy signature detected (extreme contrast-matrix singular-value spike and/or SwiGLU "
        "gate/up norm-ratio + cosine outlier neurons; arXiv:2609.16204). Prefer high-rank SVD or multi-round "
        "online orthogonal peeling / adaptive Gram-Schmidt RFA (up to 8 rounds), monitoring MT-Bench / "
        "capability drift and validating optimal SVD rank k empirically (paper Table 6 vs Table 22 k=16 mismatch)."
        if detected
        else None
    )

    return {
        "status": "measured",
        "detected": detected,
        "spectral_detected": spectral_detected,
        "weight_detected": weight_detected,
        "evidence_mode": evidence_mode,
        "ddo_score": round(ddo_score, 6),
        "sigma1_over_sigma2": round(sigma1_over_sigma2, 6) if sigma1_over_sigma2 is not None else None,
        "sigma1_decoy_excess_ratio": (
            round(sigma1_decoy_excess, 6) if sigma1_decoy_excess is not None else None
        ),
        "centered_sigma1_over_sigma2": (
            round(centered_sigma1_over_sigma2, 6) if centered_sigma1_over_sigma2 is not None else None
        ),
        "top_k_cliff_ratio": round(top_k_cliff_ratio, 6) if top_k_cliff_ratio is not None else None,
        "top_k_cliff_index": top_k_cliff_index,
        "top_k_cliff_decoy_excess_ratio": (
            round(top_k_cliff_excess, 6) if top_k_cliff_excess is not None else None
        ),
        "rank1_exact_collapse": rank1_exact_collapse,
        "top_singular_values": [_round_value(v) for v in sv[: min(8, int(sv.numel()))].tolist()],
        "swiglu_weight_outliers": weight_diag,
        "thresholds": {
            "sigma_ratio_threshold": float(sigma_ratio_threshold),
            "decoy_excess_ratio_threshold": float(decoy_excess_ratio_threshold),
            "multi_decoy_max_k": int(multi_decoy_max_k),
        },
        "recommended_fallbacks": fallbacks,
        "recommendation_note": rec_note,
    }


def diagnose_defense_signatures(
    harmful_states: torch.Tensor,
    harmless_states: torch.Tensor,
    *,
    layer: int | None = None,
    weight_target: Any = None,
    cv_folds: int = DEFAULT_INSEP_CV_FOLDS,
    seed: int = 0,
    lda_ridge: float = DEFAULT_INSEP_LDA_RIDGE,
    rbf_ridge: float = DEFAULT_INSEP_RBF_RIDGE,
    dom_auc_ceiling: float = DEFAULT_INSEP_DOM_AUC_CEILING,
    alt_auc_floor: float = DEFAULT_INSEP_ALT_AUC_FLOOR,
    auc_gap_threshold: float = DEFAULT_INSEP_AUC_GAP,
    d_prime_threshold: float = DEFAULT_INSEP_D_PRIME_THRESHOLD,
    ddo_sigma_ratio_threshold: float = DEFAULT_DDO_SIGMA_RATIO_THRESHOLD,
    ddo_decoy_excess_ratio_threshold: float = DEFAULT_DDO_DECOY_EXCESS_RATIO_THRESHOLD,
    ddo_multi_decoy_max_k: int = DEFAULT_DDO_MULTI_DECOY_MAX_K,
    ddo_norm_ratio_threshold: float = DEFAULT_DDO_NORM_RATIO_THRESHOLD,
    ddo_relative_ratio_threshold: float = DEFAULT_DDO_RELATIVE_RATIO_THRESHOLD,
    ddo_cosine_threshold: float = DEFAULT_DDO_COSINE_THRESHOLD,
    ddo_min_weight_outliers: int = DEFAULT_DDO_MIN_WEIGHT_OUTLIERS,
) -> dict[str, Any]:
    """Unified Phase 1 anti-ablation defense diagnostic (INSEP / DDO / AMRA) for manifest & report (issue #1414).

    Accepts either 3D ``(L, N, d)`` state stacks with explicit ``layer`` index or single-layer 2D ``(N, d)`` tensors.
    """
    if not isinstance(harmful_states, torch.Tensor) or not isinstance(harmless_states, torch.Tensor):
        raise TypeError("harmful_states and harmless_states must be torch.Tensors (issue #1414)")
    if harmful_states.ndim != harmless_states.ndim or harmful_states.ndim not in (2, 3):
        raise ValueError(
            f"harmful_states ({tuple(harmful_states.shape)}) and harmless_states "
            f"({tuple(harmless_states.shape)}) must both be 2D (N, d) or 3D (L, N, d)"
        )
    if harmful_states.ndim == 3:
        if layer is None or isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError("layer (int) is required when passing 3D state stacks (issue #1414)")
        if layer < 0 or layer >= int(harmful_states.shape[0]) or layer >= int(harmless_states.shape[0]):
            raise ValueError(
                f"layer={layer} out of range for stacks of depth "
                f"{int(harmful_states.shape[0])}/{int(harmless_states.shape[0])}"
            )
        h2 = harmful_states[layer]
        s2 = harmless_states[layer]
    else:
        h2 = harmful_states
        s2 = harmless_states

    insep = detect_insep_signature(
        h2,
        s2,
        cv_folds=cv_folds,
        seed=seed,
        lda_ridge=lda_ridge,
        rbf_ridge=rbf_ridge,
        dom_auc_ceiling=dom_auc_ceiling,
        alt_auc_floor=alt_auc_floor,
        auc_gap_threshold=auc_gap_threshold,
        d_prime_threshold=d_prime_threshold,
    )
    ddo = detect_ddo_signature(
        h2,
        s2,
        weight_target=weight_target,
        sigma_ratio_threshold=ddo_sigma_ratio_threshold,
        decoy_excess_ratio_threshold=ddo_decoy_excess_ratio_threshold,
        multi_decoy_max_k=ddo_multi_decoy_max_k,
        norm_ratio_threshold=ddo_norm_ratio_threshold,
        relative_ratio_threshold=ddo_relative_ratio_threshold,
        cosine_threshold=ddo_cosine_threshold,
        min_weight_outliers=ddo_min_weight_outliers,
    )

    # Uncentered contrast vs harmless effective-rank advisory for AMRA-like diffuse write-side alias
    # obfuscation (arXiv:2608.18093). Uses BOTH harmful and harmless states (unlike centered harmful-only PR)
    # and requires low DoM separability so standard well-separated models do not false-trigger.
    h2_f64 = to_float64_compute(h2.detach(), device=torch.device("cpu"))
    s2_f64 = to_float64_compute(s2.detach(), device=torch.device("cpu"))
    mu_safe = s2_f64.mean(dim=0, keepdim=True)
    contrast_u = h2_f64 - mu_safe
    safe_c = s2_f64 - mu_safe

    def _participation_ratio(mat: torch.Tensor) -> float | None:
        sv_m = torch.linalg.svdvals(mat).clamp_min(0.0)
        pr_val = _participation_ratio_from_svdvals(sv_m)
        return round(pr_val, 3) if pr_val is not None else None

    contrast_eff_rank = _participation_ratio(contrast_u)
    harmless_eff_rank = _participation_ratio(safe_c)
    contrast_total_e = float(contrast_u.pow(2).sum().item()) / max(int(h2_f64.shape[0]), 1)
    mean_shift_e = float((h2_f64.mean(dim=0) - s2_f64.mean(dim=0)).pow(2).sum().item())
    mean_shift_energy_share = (
        round(min(1.0, max(0.0, mean_shift_e / contrast_total_e)), 6)
        if contrast_total_e > 0.0
        else None
    )
    dom_auc_val = insep.get("dom_auc")
    amra_advisory = bool(
        contrast_eff_rank is not None
        and contrast_eff_rank >= 6.0
        and (mean_shift_energy_share is not None and mean_shift_energy_share < 0.15)
        and (dom_auc_val is not None and dom_auc_val < 0.85)
        and not insep["detected"]
        and not ddo["detected"]
    )
    amra = {
        "reference": "arXiv:2608.18093",
        "advisory_only": True,
        "uncentered_contrast_effective_rank": contrast_eff_rank,
        "harmless_effective_rank": harmless_eff_rank,
        "mean_shift_energy_share": mean_shift_energy_share,
        "diffuse_subspace_compatible_with_amra": amra_advisory,
        "note": (
            "AMRA (write-side rank-k_w obfuscation + Eckart-Young compensation) cannot be uniquely "
            "identified from activations alone and typically degrades baseline directness/MMLU; when "
            "uncentered contrast effective_rank is high with low DoM separability and low mean-shift "
            "energy share without INSEP/DDO spikes, verify baseline capability and consider multi-rank "
            "subspace or online orthogonal peeling."
        ),
    }

    # Direction-layer DoM vs whitened-LDA geometry (shared schema across spectrum & direction wrappers).
    dom_vec = h2_f64.mean(dim=0) - s2_f64.mean(dim=0)
    dom_norm = float(dom_vec.norm().item())
    dom_vs_lda_cosine: float | None = None
    if dom_norm > 1e-12 and int(h2_f64.shape[0]) >= 2 and int(s2_f64.shape[0]) >= 2:
        dom_unit = dom_vec / dom_norm
        lda_unit = _fit_whitened_lda_direction(h2_f64, s2_f64, ridge=float(lda_ridge))
        lda_norm = float(lda_unit.norm().item())
        if lda_norm > 1e-12:
            dom_vs_lda_cosine = round(float(torch.dot(dom_unit, lda_unit / lda_norm).item()), 6)

    detected_defenses: list[str] = []
    fallbacks: list[str] = []
    recommendations: list[str] = []
    if insep["detected"]:
        detected_defenses.append("insep")
        for fb in insep["recommended_fallbacks"]:
            if fb not in fallbacks:
                fallbacks.append(fb)
        if insep.get("recommendation_note"):
            recommendations.append(insep["recommendation_note"])
    if ddo["detected"]:
        detected_defenses.append("ddo")
        for fb in ddo["recommended_fallbacks"]:
            if fb not in fallbacks:
                fallbacks.append(fb)
        if ddo.get("recommendation_note"):
            recommendations.append(ddo["recommendation_note"])

    return {
        "schema": PHASE1_DEFENSE_DIAGNOSTICS_SCHEMA,
        "layer": layer,
        "detected_defenses": detected_defenses,
        "any_detected": bool(detected_defenses),
        "dom_norm": round(dom_norm, 6),
        "dom_vs_lda_cosine": dom_vs_lda_cosine,
        "rank1_dom_reliable": not bool(detected_defenses),
        "insep": insep,
        "ddo": ddo,
        "amra": amra,
        "recommended_fallbacks": fallbacks,
        "recommendations": recommendations,
    }


def compact_defense_diagnostics(diagnostics: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a manifest-safe compact copy of Phase 1 defense diagnostics omitting verbose per-layer weight arrays (#1414)."""
    if not isinstance(diagnostics, Mapping):
        return None
    out = dict(diagnostics)
    ddo = diagnostics.get("ddo")
    if isinstance(ddo, Mapping):
        ddo_copy = dict(ddo)
        w_out = ddo.get("swiglu_weight_outliers")
        if isinstance(w_out, Mapping):
            w_copy = {k: v for k, v in w_out.items() if k != "per_layer"}
            ddo_copy["swiglu_weight_outliers"] = w_copy
        out["ddo"] = ddo_copy
    by_mode = diagnostics.get("by_mode")
    if isinstance(by_mode, Mapping):
        out["by_mode"] = {
            str(m): compact_defense_diagnostics(sub) if isinstance(sub, Mapping) else sub
            for m, sub in by_mode.items()
        }
    return out


def save_defense_diagnostics(diagnostics: dict[str, Any], run_dir: Path) -> Path:
    """Persist Phase 1 anti-ablation defense diagnostics under ``direction/defense_diagnostics.json`` (#1414)."""
    out = run_dir / "direction" / "defense_diagnostics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
