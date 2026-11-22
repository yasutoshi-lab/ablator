"""Weight-space ablation (4a): W' <- W - alpha * r_hat r_hat^T W on o_proj / down_proj.

Each decoder layer's residual update is W x, so the projection
y - alpha (y.r_hat) r_hat of the update equals the weight edit (I - alpha r r^T) W
applied to that sublayer. Applying the same r to both attention-out and
MLP-down reproduces the hook intervention exactly (tested).

Post-norm architectures (Gemma-2/3, OLMo-2: the update passes through an
RMSNorm gain gamma before entering the residual stream) need the correction

    W' = D^-1 (I - alpha r r^T) D W,  D = diag(gamma)

otherwise the orthogonalization is incomplete (docs/proposal.md 4.2 [3],
7-A note). MoE shared experts are edited like dense MLP down projections;
routed experts are left untouched.
"""

from __future__ import annotations

import torch

ATTENTION_SUFFIXES = ("o_proj",)
MLP_SUFFIXES = ("down_proj",)
# Post-norm model families: arch -> layernorm attribute holding the update's gamma.
POSTNORM_ARCHS = {"gemma2", "gemma3", "gemma3_text", "olmo2", "olmo"}


def find_edit_modules(model) -> dict[str, list[str]]:
    """Locate attention-out and MLP-down linear modules by name suffix.

    Returns {"attn": [module names], "mlp": [module names]}. MoE shared
    experts' down_projs are included in "mlp"; routed experts are excluded.
    """
    attn, mlp = [], []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf in ATTENTION_SUFFIXES:
            attn.append(name)
        elif leaf in MLP_SUFFIXES:
            if "routed_expert" in name or (".experts." in name and "shared_expert" not in name):
                continue  # routed experts: phase 5 (EGA-style control)
            mlp.append(name)
    return {"attn": attn, "mlp": mlp}


def _layer_index(module_name: str) -> int:
    """Extract the decoder-layer index from a name like 'model.layers.5.mlp.down_proj'."""
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            return int(parts[i + 1])
    raise ValueError(f"Cannot parse layer index from module name: {module_name}")


def resolve_gammas(model, modules: dict[str, list[str]]) -> dict[str, dict[int, torch.Tensor | None]]:
    """Per-sublayer RMSNorm gain vectors for post-norm architectures.

    attn updates pass post_attention_layernorm; mlp updates pass
    post_feedforward_layernorm when present (Gemma-2/3), else
    post_attention_layernorm. Returns {} for pre-norm architectures.
    """
    model_type = (getattr(model.config, "model_type", "") or "").lower()
    if model_type not in POSTNORM_ARCHS:
        return {}
    layers = _decoder_layer_list(model)
    out: dict[str, dict[int, torch.Tensor | None]] = {"attn": {}, "mlp": {}}
    for name in modules["attn"]:
        layer = layers[_layer_index(name)]
        ln = getattr(layer, "post_attention_layernorm", None)
        out["attn"][_layer_index(name)] = ln.weight.detach() if ln is not None else None
    for name in modules["mlp"]:
        idx = _layer_index(name)
        layer = layers[idx]
        ln = getattr(layer, "post_feedforward_layernorm", None) or getattr(
            layer, "post_attention_layernorm", None
        )
        out["mlp"][idx] = ln.weight.detach() if ln is not None else None
    return out


def _decoder_layer_list(model) -> list:
    module = model.model if hasattr(model, "model") else model
    return list(module.layers)


def project_out_rows(W: torch.Tensor, r: torch.Tensor, alpha: float,
                     gamma: torch.Tensor | None = None) -> torch.Tensor:
    """(I - alpha r r^T) W, optionally sandwiched by the post-norm gain:
    W' = D^-1 (I - alpha r r^T) D W with D = diag(gamma).

    r is a (hidden,) unit vector (rank-1) or an (rank, hidden) stack of
    orthonormal unit vectors (subspace projection, sum of outer products).
    """
    if r.dim() == 1:
        if gamma is None:
            return W - alpha * torch.outer(r, r @ W)
        DgW = gamma.unsqueeze(-1) * W          # D W  (gamma is over output dims = rows of W)
        projected = DgW - alpha * torch.outer(r, r @ DgW)
        return projected / gamma.unsqueeze(-1).clamp_min(1e-12)
    if gamma is None:
        return W - alpha * (r.T @ (r @ W))
    DgW = gamma.unsqueeze(-1) * W
    projected = DgW - alpha * (r.T @ (r @ DgW))
    return projected / gamma.unsqueeze(-1).clamp_min(1e-12)


def normalize_direction(direction: torch.Tensor) -> torch.Tensor:
    """Row-wise L2 normalization; accepts (hidden,) and (rank, hidden)."""
    if direction.dim() == 1:
        return direction / direction.norm().clamp_min(1e-12)
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def apply_edit(
    model,
    direction: torch.Tensor,
    *,
    attn_alphas: dict[int, float],
    mlp_alphas: dict[int, float],
    attn_modules: list[str],
    mlp_modules: list[str],
    norm_mode: str = "none",
    gammas: dict[str, dict[int, torch.Tensor | None]] | None = None,
) -> dict:
    """Apply the weight edit in place. direction is the (hidden,) residual-space
    direction; the alpha dicts map decoder-layer index -> scale (0 = untouched).

    norm_mode:
      'none': plain projection
      'pre' : normalize base rows first, then project
      'full': project, then rescale rows back to their original norms

    gammas: per-sublayer post-norm gains (see resolve_gammas); None entries or
    None overall mean no correction.

    Returns per-module stats for the manifest.
    """
    modules = dict(model.named_modules())
    stats: dict = {"attn": {}, "mlp": {}, "norm_mode": norm_mode,
                   "post_norm_correction": bool(gammas)}
    r = normalize_direction(direction)
    gammas = gammas or {}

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
            gamma = (gammas.get(kind, {}) or {}).get(_layer_index(name))
            gamma = gamma.to(device=W.device, dtype=W.dtype) if gamma is not None else None
            W_orig = W.detach().clone()
            W_base = W_orig / W_orig.norm(dim=1, keepdim=True).clamp_min(1e-12) if norm_mode == "pre" else W_orig
            W_new = project_out_rows(W_base, r_device, alpha, gamma)
            if norm_mode == "full":
                orig_norms = W_orig.norm(dim=1, keepdim=True).clamp_min(1e-12)
                new_norms = W_new.norm(dim=1, keepdim=True).clamp_min(1e-12)
                W_new = W_new * (orig_norms / new_norms)
            with torch.no_grad():
                modules[name].weight.copy_(W_new.to(W.dtype))
            stats[kind][name] = {
                "alpha": float(alpha),
                "gamma_corrected": gamma is not None,
                "fro_before": float(W_orig.norm().item()),
                "fro_after": float(W_new.norm().item()),
            }
    return stats
