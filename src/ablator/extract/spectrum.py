"""Refusal-subspace spectrum diagnosis (docs/proposal.md 4.2 [2']).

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
    spectrum = []
    for l in range(harmful_states.shape[0]):
        d = harmful_states[l] - harmless_states[l].mean(dim=0, keepdim=True)
        d = d - d.mean(dim=0, keepdim=True)
        # Economy SVD of the (N, hidden) sample matrix; singular values in desc order.
        s = torch.linalg.svdvals(d.to(torch.float32))
        s = s.clamp_min(0.0)
        energy = (s ** 2).sum().clamp_min(1e-12)
        eff = (energy ** 2) / (s ** 4).sum().clamp_min(1e-12)  # participation ratio
        cum = torch.cumsum(s ** 2, dim=0) / energy
        r90 = int(torch.searchsorted(cum, torch.tensor(0.9)).item()) + 1
        spectrum.append({
            "singular_values": [round(float(v), 6) for v in s[:top_k]],
            "effective_rank": round(float(eff), 3),
            "rank_energy_90": r90,
        })
    return spectrum


def summarize_spectrum(spectrum: list[dict], layer: int) -> dict:
    """Headline numbers at the direction layer, for the manifest and stdout."""
    entry = spectrum[layer]
    sv = entry["singular_values"]
    ratio = sv[1] / sv[0] if len(sv) > 1 and sv[0] > 0 else 0.0
    return {
        "layer": layer,
        "effective_rank": entry["effective_rank"],
        "rank_energy_90": entry["rank_energy_90"],
        "sigma2_over_sigma1": round(float(ratio), 4),
        "rank1_sufficient": bool(entry["effective_rank"] < 1.5 and ratio < 0.5),
    }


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
    ax.set_xticks(range(1, 6))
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
