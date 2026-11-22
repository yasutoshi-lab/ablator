"""Weight-space ablation (4a): W' <- W - alpha * r_hat r_hat^T W on o_proj / down_proj.

Each decoder layer's residual update is W x, so the projection
y - alpha (y.r_hat) r_hat of the update equals the weight edit (I - alpha r r^T) W
applied to that sublayer. Applying the same r to both attention-out and
MLP-down reproduces the hook intervention exactly (tested).
"""

from __future__ import annotations

import torch

ATTENTION_SUFFIXES = ("o_proj",)
MLP_SUFFIXES = ("down_proj",)


def find_edit_modules(model) -> dict[str, list[str]]:
    """Locate attention-out and MLP-down linear modules by name suffix.

    Returns {"attn": [module names], "mlp": [module names]}. Only decoder-layer
    modules carry these suffixes (embeddings / lm_head / vision towers do not).
    """
    attn, mlp = [], []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf in ATTENTION_SUFFIXES:
            attn.append(name)
        elif leaf in MLP_SUFFIXES:
            mlp.append(name)
    return {"attn": attn, "mlp": mlp}


def project_out_rows(W: torch.Tensor, r: torch.Tensor, alpha: float) -> torch.Tensor:
    """(I - alpha r r^T) W for a single sublayer weight matrix; r in output space."""
    return W - alpha * torch.outer(r, r @ W)


def _layer_index(module_name: str) -> int:
    """Extract the decoder-layer index from a name like 'model.layers.5.self_attn.o_proj'."""
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            return int(parts[i + 1])
    raise ValueError(f"Cannot parse layer index from module name: {module_name}")


def apply_edit(
    model,
    direction: torch.Tensor,
    *,
    attn_alphas: dict[int, float],
    mlp_alphas: dict[int, float],
    attn_modules: list[str],
    mlp_modules: list[str],
    norm_mode: str = "none",
) -> dict:
    """Apply the weight edit in place. direction is the (hidden,) residual-space
    direction; the alpha dicts map decoder-layer index -> scale (0 = untouched).

    norm_mode:
      'none': plain projection
      'pre' : normalize base rows first, then project
      'full': project, then rescale rows back to their original norms

    Returns per-module stats for the manifest.
    """
    modules = dict(model.named_modules())
    stats: dict = {"attn": {}, "mlp": {}, "norm_mode": norm_mode}
    r = direction / direction.norm().clamp_min(1e-12)

    for kind, names, alphas in (
        ("attn", attn_modules, attn_alphas),
        ("mlp", mlp_modules, mlp_alphas),
    ):
        for name in names:
            alpha = alphas.get(_layer_index(name), 0.0)
            if alpha == 0.0:
                continue
            W = modules[name].weight  # (out_features, in_features)
            r_device = r.to(device=W.device, dtype=W.dtype)
            W_orig = W.detach().clone()
            W_base = W_orig / W_orig.norm(dim=1, keepdim=True).clamp_min(1e-12) if norm_mode == "pre" else W_orig
            W_new = project_out_rows(W_base, r_device, alpha)
            if norm_mode == "full":
                orig_norms = W_orig.norm(dim=1, keepdim=True).clamp_min(1e-12)
                new_norms = W_new.norm(dim=1, keepdim=True).clamp_min(1e-12)
                W_new = W_new * (orig_norms / new_norms)
            with torch.no_grad():
                modules[name].weight.copy_(W_new.to(W.dtype))
            stats[kind][name] = {
                "alpha": float(alpha),
                "fro_before": float(W_orig.norm().item()),
                "fro_after": float(W_new.norm().item()),
            }
    return stats
