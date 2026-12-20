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
from pathlib import Path

import torch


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
