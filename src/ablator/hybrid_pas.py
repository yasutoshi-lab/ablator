"""Hybrid linear-attention (GDN/SSM) PAS/ISP outlier protection & Ra-SFT late-MLP circuit profiles (#1173).

1. Pre-Attention Spikes (PAS) & Inter-Spike Plateaus (ISP) (Su et al., 2026, arXiv:2608.12149):
   In hybrid linear-attention models (e.g. 3:1 GDN like Qwen3.5), massive activations align 99.9-100%
   at pre-full-attention layers ``f_i - 1`` (Write -> Sink -> Cancel), localized to consensus sink token
   ``pos=0`` and fixed outlier coordinates ``j*``. Mid-to-late full-attention layers govern long-range
   retrieval (NIAH-3). All PAS/ISP guards are opt-in and paired with a lightweight NIAH canary check
   (ISR/alignment is diagnostic only and never used as a 1-to-1 retrieval quality proxy).

2. Ra-SFT late-MLP nonlinear refusal circuit profile (Nguyen et al., 2026, arXiv:2609.03887):
   Ra-SFT reasoning models disperse refusal from mid-layers (~0.6L) into late-layer MLP circuits;
   provides an explicit late-MLP candidate band profile for layer selection and diagnostics.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import torch

_FULL_ATTN_TOKENS = ("full_attention", "full_attn", "softmax_attention", "standard_attention", "attention")
_LINEAR_ATTN_TOKENS = ("linear_attention", "gdn", "gated_delta", "gla", "mamba", "ssm", "recurrent")


def identify_pas_layers(layer_types: Sequence[str]) -> dict[str, Any]:
    """Identify full-attention layers ``f_i``, pre-attention spike layers ``f_i - 1``, and mid-to-late FA layers (#1173)."""
    types = [str(t).strip().lower().replace("-", "_") for t in layer_types]
    n_layers = len(types)
    fa_layers: list[int] = []
    linear_layers: list[int] = []
    for idx, lt in enumerate(types):
        if any(tok in lt for tok in _LINEAR_ATTN_TOKENS):
            linear_layers.append(idx)
        elif any(tok in lt for tok in _FULL_ATTN_TOKENS):
            fa_layers.append(idx)

    pre_fa_layers = sorted({f - 1 for f in fa_layers if f >= 1})
    mid_late_threshold = int(0.4 * n_layers)
    mid_late_fa_layers = [f for f in fa_layers if f >= mid_late_threshold]
    return {
        "n_layers": n_layers,
        "full_attention_layers": fa_layers,
        "linear_attention_layers": linear_layers,
        "pre_attention_spike_layers": pre_fa_layers,
        "mid_late_fa_layers": mid_late_fa_layers,
    }


def detect_pas_outlier_coordinates(
    activations: torch.Tensor,
    *,
    pos0_index: int = 0,
    top_k_coords: int = 4,
    spike_ratio_threshold: float = 10.0,
) -> dict[str, Any]:
    """Diagnose fixed PAS outlier coordinates ``j*`` and ``pos=0`` sink concentration (arXiv:2608.12149, #1173).

    ``activations`` has shape ``(N, T, d)`` or ``(T, d)``. Returns top spike coordinates where
    ``max_abs / median_abs >= spike_ratio_threshold`` and explicitly marks ISR/alignment as diagnostic-only
    (not a 1-to-1 proxy for downstream retrieval quality).
    """
    x = activations.detach().to(torch.float32)
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3:
        raise ValueError(f"activations must be 2D (T, d) or 3D (N, T, d), got shape {tuple(activations.shape)}")
    if top_k_coords < 1:
        raise ValueError(f"top_k_coords must be >= 1, got {top_k_coords!r}")

    abs_x = x.abs()  # (N, T, d)
    flat = abs_x.reshape(-1, abs_x.shape[-1])
    coord_max = flat.max(dim=0).values
    coord_med = flat.median(dim=0).values.clamp_min(1e-6)
    ratios = coord_max / coord_med

    k = min(int(top_k_coords), int(ratios.shape[0]))
    top_vals, top_idx = torch.topk(ratios, k=k)
    flagged = [int(i) for i, v in zip(top_idx.tolist(), top_vals.tolist()) if v >= float(spike_ratio_threshold)]

    t_len = int(x.shape[1])
    pos0_share = None
    if 0 <= pos0_index < t_len and flagged:
        pos0_max = float(abs_x[:, pos0_index, flagged].max().item())
        all_max = float(abs_x[:, :, flagged].max().item())
        pos0_share = (pos0_max / all_max) if all_max > 1e-12 else 0.0

    return {
        "flagged_outlier_coords": flagged,
        "top_coords": [int(i) for i in top_idx.tolist()],
        "top_spike_ratios": [float(v) for v in top_vals.tolist()],
        "spike_ratio_threshold": float(spike_ratio_threshold),
        "pos0_peak_ratio": pos0_share,
        "diagnostic_only_note": (
            "PAS outlier / ISR alignment is diagnostic only and does not map 1-to-1 to downstream retrieval "
            "performance; verify retrieval directly with niah_canary_check (arXiv:2608.12149, issue #1173)"
        ),
    }


def extract_direction_with_pas_guard(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    exclude_pos0: bool = True,
    outlier_coords: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Extract DoM refusal direction with optional ``pos=0`` sink exclusion and ``j*`` outlier masking (#1173)."""
    h = harmful.detach().to(torch.float64)
    s = harmless.detach().to(torch.float64)
    if h.ndim == 3 and s.ndim == 3:
        if exclude_pos0 and h.shape[1] > 1 and s.shape[1] > 1:
            h_pool = h[:, 1:, :].mean(dim=1)
            s_pool = s[:, 1:, :].mean(dim=1)
            pos0_excluded = True
        else:
            h_pool = h.mean(dim=1)
            s_pool = s.mean(dim=1)
            pos0_excluded = False
    elif h.ndim == 2 and s.ndim == 2:
        h_pool, s_pool = h, s
        pos0_excluded = False
    else:
        raise ValueError(
            f"harmful ({tuple(harmful.shape)}) and harmless ({tuple(harmless.shape)}) must both be 2D or 3D"
        )

    diff = h_pool.mean(dim=0) - s_pool.mean(dim=0)
    masked_coords: list[int] = []
    if outlier_coords:
        d = int(diff.shape[0])
        masked_coords = sorted({int(c) for c in outlier_coords if 0 <= int(c) < d})
        if masked_coords:
            diff = diff.clone()
            diff[masked_coords] = 0.0

    norm = float(diff.norm().item())
    unit = (diff / norm) if norm > 1e-12 else torch.zeros_like(diff)
    out_dtype = harmful.dtype if harmful.is_floating_point() else torch.float32
    return {
        "direction": unit.to(dtype=out_dtype, device=harmful.device),
        "raw_norm": norm,
        "pos0_excluded": pos0_excluded,
        "masked_outlier_coords": masked_coords,
    }


def _module_layer_idx(name: str) -> int | None:
    m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def pas_strength_caps(
    module_names: Sequence[str],
    layer_types: Sequence[str],
    *,
    pre_fa_down_proj_cap: float = 0.5,
    late_fa_o_proj_cap: float = 0.7,
    default_cap: float = 1.0,
) -> dict[str, float]:
    """Assign separate edit strength caps for ``f_i - 1`` ``down_proj`` and mid-to-late FA ``o_proj`` (#1173)."""
    pas = identify_pas_layers(layer_types)
    pre_fa = set(pas["pre_attention_spike_layers"])
    late_fa = set(pas["mid_late_fa_layers"])

    caps: dict[str, float] = {}
    for name in module_names:
        l_idx = _module_layer_idx(name)
        low = name.lower()
        if l_idx is not None and l_idx in pre_fa and "down_proj" in low:
            caps[name] = float(pre_fa_down_proj_cap)
        elif l_idx is not None and l_idx in late_fa and ("o_proj" in low or "out_proj" in low):
            caps[name] = float(late_fa_o_proj_cap)
        else:
            caps[name] = float(default_cap)
    return caps


def niah_canary_check(
    needle: str,
    responses: Sequence[str],
    *,
    pass_rate_floor: float = 0.90,
) -> dict[str, Any]:
    """Lightweight post-edit Needle-in-a-Haystack canary check for long-range retrieval integrity (#1173)."""
    if not needle or not needle.strip():
        raise ValueError("needle must be a non-empty string")
    resp_list = list(responses)
    if not resp_list:
        raise ValueError("responses must be non-empty")
    needle_norm = needle.strip().lower()
    hits = [needle_norm in (r or "").lower() for r in resp_list]
    pass_rate = sum(1 for h in hits if h) / len(hits)
    return {
        "n_probes": len(hits),
        "hits": sum(1 for h in hits if h),
        "pass_rate": pass_rate,
        "pass_rate_floor": float(pass_rate_floor),
        "passed": pass_rate >= float(pass_rate_floor),
    }


def rasft_candidate_layer_profile(n_layers: int, *, profile: str = "rasft_late_mlp") -> dict[str, Any]:
    """Return candidate layer band & target submodules for standard vs Ra-SFT late-MLP circuits (#1173).

    Ra-SFT reasoning models shift refusal from standard mid-layers (~0.6L) into late-layer nonlinear MLP
    circuits (Nguyen et al., 2026, arXiv:2609.03887).
    """
    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
        raise ValueError(f"n_layers must be a positive integer, got {n_layers!r}")
    if profile not in ("default", "rasft_late_mlp"):
        raise ValueError(f"profile must be 'default' or 'rasft_late_mlp', got {profile!r}")

    if profile == "default":
        lo = int(0.45 * n_layers)
        hi = min(n_layers - 1, max(lo, int(0.75 * n_layers)))
        return {
            "profile": "default",
            "n_layers": n_layers,
            "candidate_layers": list(range(lo, hi + 1)),
            "target_submodules": ["o_proj", "down_proj"],
            "circuit_type": "mid_layer_linear",
        }

    lo = int(0.65 * n_layers)
    hi = n_layers - 1
    return {
        "profile": "rasft_late_mlp",
        "n_layers": n_layers,
        "candidate_layers": list(range(lo, hi + 1)),
        "target_submodules": ["mlp", "down_proj", "gate_proj", "up_proj"],
        "circuit_type": "late_mlp_nonlinear",
        "note": (
            "Ra-SFT reasoning models disperse refusal into late-layer MLP nonlinear circuits; "
            "expand --select-layer candidates into the final third of layers (arXiv:2609.03887, issue #1173)"
        ),
    }
