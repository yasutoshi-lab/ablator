"""Weight-space ablation (4a): W' <- W - alpha * r_hat r_hat^T W on the attention-out
(o_proj, and out_proj for linear-attention blocks) and MLP-down projections.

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

# `out_proj` is the output projection of linear-attention (gated delta rule / SSM)
# blocks in hybrid models; it is a plain nn.Linear, so the same projection applies.
ATTENTION_SUFFIXES = ("o_proj", "out_proj")
MLP_SUFFIXES = ("down_proj",)
# Post-norm model families: arch -> layernorm attribute holding the update's gamma.
POSTNORM_ARCHS = {"gemma2", "gemma3", "gemma3_text", "olmo2", "olmo"}


def find_edit_modules(model) -> dict[str, list[str]]:
    """Locate attention-out and MLP-down linear modules by name suffix.

    Returns {"attn": [module names], "mlp": [module names]}. Covers both
    `self_attn.o_proj` (full attention) and `linear_attn.out_proj` (gated delta rule
    blocks in hybrid models) — a hybrid model is mostly linear-attention layers, so
    missing `out_proj` leaves most layers unedited. MoE shared experts' down_projs are
    included in "mlp"; routed experts are excluded.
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
                continue  # routed experts are left untouched (EGA-style control)
            mlp.append(name)
    return {"attn": attn, "mlp": mlp}


def module_breakdown(model) -> dict:
    """Which sublayers the edit can reach, by leaf name (hybrid models mix them)."""
    counts = {}
    for name in find_edit_modules(model).values():
        for n in name:
            leaf = n.split(".")[-1]
            counts[leaf] = counts.get(leaf, 0) + 1
    return counts


def _layer_index(module_name: str) -> int:
    """Extract the decoder-layer index from a name like 'model.layers.5.mlp.down_proj'."""
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            return int(parts[i + 1])
    raise ValueError(f"Cannot parse layer index from module name: {module_name}")


def _row_norms(W: torch.Tensor, chunk_rows: int = 256) -> torch.Tensor:
    """Per-row L2 norms reduced in float32, without materializing the whole weight in float32 (issue #44).

    A reduced-precision weight sums its squares in its own dtype, where a small row rounds to zero, so the
    reduction has to leave the dtype — but copying the whole weight to do it would raise peak memory on a
    production-size model. The chunk is the only memory this allocates beyond the weight itself.
    """
    parts = []
    for start in range(0, W.shape[0], chunk_rows):
        block = W[start:start + chunk_rows].to(torch.float32)
        parts.append((block * block).sum(dim=1).sqrt())
    return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float32)


def _hook_owner(model, param_name: str):
    """The hooked module that loads `param_name`, and the key its weights_map uses."""
    parts = param_name.split(".")
    for i in range(len(parts) - 1, -1, -1):
        owner_path = ".".join(parts[:i])
        cand = model.get_submodule(owner_path) if owner_path else model
        if hasattr(cand, "_hf_hook"):
            key = param_name[len(owner_path) + 1:] if owner_path else param_name
            return cand, key
    return None, None


def _plain_weights_map(hook, module):
    """Rekey a lazy PrefixedDataset to the plain dict of relative names the hook looks up."""
    if isinstance(hook.weights_map, dict):
        return hook.weights_map
    from accelerate.utils import named_module_tensors

    return {name: hook.weights_map[name]
            for name, _ in named_module_tensors(module, include_buffers=hook.offload_buffers,
                                                 recurse=hook.place_submodules,
                                                 remove_non_persistent=True)}


def edit_tensor(model, module_name: str):
    """The tensor edits must land on: the module's param, or the hook's weights_map
    entry when the module was offloaded (its param is meta without data)."""
    mod = model.get_submodule(module_name)
    W = getattr(mod, "weight", None)
    if W is None or W.device.type != "meta":
        return W
    owner, key = _hook_owner(model, f"{module_name}.weight")
    if owner is None:
        return W
    try:
        return owner._hf_hook.weights_map[key]
    except (KeyError, TypeError):
        return W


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


def edit_one_tensor(W: torch.Tensor, r: torch.Tensor, alpha: float, gamma: torch.Tensor | None,
                    norm_mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The weight one tensor gets, the base the projection read, the row norms, and the rescale factor.

    The whole-model path and the shard path have to write the same numbers, so the arithmetic lives here once
    (issue #151). `pre` normalizes the base rows first, `full` rescales the rows back after the projection, and
    `none` projects as it is. The factor is None when the path did not rescale, so a caller cannot read a missing
    factor as a factor of one. The base is returned because the energy a row takes is measured on the base the
    edit actually used.
    """
    W_orig = W.detach()
    W_base = W_orig / W_orig.norm(dim=1, keepdim=True).clamp_min(1e-12) if norm_mode == "pre" else W_orig
    W_new = project_out_rows(W_base, r, alpha, gamma)
    row_norms = _row_norms(W_orig)
    factor = None
    if norm_mode == "full":
        factor = (row_norms / _row_norms(W_new).clamp_min(1e-12)).reshape(-1)
        W_new = W_new * factor.to(W.dtype).reshape(-1, 1)
    return W_new.to(W.dtype), W_base, row_norms, factor


def edited_weight(W: torch.Tensor, r: torch.Tensor, alpha: float,
                  gamma: torch.Tensor | None, norm_mode: str) -> torch.Tensor:
    """The weight one tensor gets, read in the weight's own dtype (issue #151)."""
    return edit_one_tensor(W, r, alpha, gamma, norm_mode)[0]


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

    Returns per-module stats for the manifest. `by_row` sums, per basis row and per kind, the energy this
    call actually takes from the weights: the piece the projection removes is
    `alpha * outer(D^-1 r_j, r_j^T D W_base)`, whose squared Frobenius norm is
    `alpha^2 * ||D^-1 r_j||^2 * ||r_j^T D W_base||^2` (D is the post-norm gain, absent on pre-norm
    architectures), and under `full` the rescale lands on the left factor. The measurement is on the weight
    as this module is edited — the same normalized base, the same gain, the same device — so a row that
    carries energy in the samples but none in the weights reads as taking none here (issue #44).

    The row list is that projection piece, not the whole change this call makes to a weight: the base
    normalization under `pre` and the rescale `(1 - factor) * W_base` under `full` also move the weight and
    belong to no basis row, so they are recorded apart as `removed_energy_unattributed_to_rows`.
    """
    modules = dict(model.named_modules())
    r = normalize_direction(direction)
    rows = r if r.dim() == 2 else r.unsqueeze(0)
    stats: dict = {"attn": {}, "mlp": {}, "norm_mode": norm_mode,
                   "post_norm_correction": bool(gammas),
                   "by_row": {"attn": [0.0] * rows.shape[0], "mlp": [0.0] * rows.shape[0]}}
    gammas = gammas or {}

    for kind, names, alphas in (
        ("attn", attn_modules, attn_alphas),
        ("mlp", mlp_modules, mlp_alphas),
    ):
        for name in names:
            alpha = alphas.get(_layer_index(name), 0.0)
            if alpha == 0.0:
                continue
            W = edit_tensor(model, name)
            if W is None or W.device.type == "meta":
                continue
            r_device = r.to(device=W.device, dtype=W.dtype)
            gamma = (gammas.get(kind, {}) or {}).get(_layer_index(name))
            gamma = gamma.to(device=W.device, dtype=W.dtype) if gamma is not None else None
            W_orig = W.detach().clone()
            # The same arithmetic the shard path runs, so the two paths cannot write different numbers for the
            # same tensor (issue #151, PR #161 rule).
            W_new, W_base, row_norms, factor = edit_one_tensor(W_orig, r_device, alpha, gamma, norm_mode)
            with torch.no_grad():
                W.copy_(W_new.to(W.dtype))
            # The projection is measured on the base the edit actually used, in that weight's own dtype and
            # device: `r_j^T D W_base` is the same vector as `(D r_j)^T W_base`, so the gain can sit on the
            # row instead of copying the whole weight. The gain and the rescale stay one-dimensional here:
            # they are per output dim, so widening them would broadcast each row to a full matrix. Only the
            # scalar sums leave the weight's dtype — a float32 row against a bf16 weight is a mixed-dtype
            # matmul, which torch rejects.
            r32 = rows.to(device=W.device, dtype=torch.float32)
            r_cast = rows.to(device=W.device, dtype=W.dtype)
            gain32 = gamma.to(torch.float32) if gamma is not None else None
            factor32 = factor.to(torch.float32).reshape(-1) if factor is not None else None
            # `project_out_rows` clamps the gain only where it divides, so the left factor uses the clamped
            # gain and the projection uses the gain as the edit applies it. The rows are batched: one
            # matrix-vector product per module and one read of the small per-row result, because taking each
            # row out of the device synchronizes it for every row of every module on every trial — hundreds
            # of serial synchronizations across a rank search, including runs that never asked for a
            # stability record.
            left_all = r32 / gain32.clamp_min(1e-12) if gain32 is not None else r32
            if factor32 is not None:
                left_all = factor32 * left_all
            proj_all = (gamma * r_cast) @ W_base if gamma is not None else r_cast @ W_base
            # The products are read in the weight's dtype, but the reductions run in float32: squaring and
            # summing in float16 underflows small entries and overflows a large sum, so a row can read as
            # zero or infinite, and an infinite value turns into a NaN once the trial normalizes the shares
            # over the rows. The values stay unrounded while the modules of a kind add into the same row:
            # rounding here would drop a small module's contribution before the total is read, so a trial
            # whose removal is positive could report a breakdown of zeros.
            taken = (left_all ** 2).sum(dim=1) * (proj_all.to(torch.float32) ** 2).sum(dim=1)
            values = (float(alpha) ** 2 * taken).tolist()
            for j, v in enumerate(values):
                stats["by_row"][kind][j] += v
            # Two terms move the weight and belong to no basis row: the base normalization under `pre`, and
            # the rescale `(1 - factor) * W_base` under `full`. They are recorded apart so the row list is
            # not read as the whole change this call made to the weight.
            # Read from the row norms alone, so the diagnostic allocates one value per row rather than a
            # float32 copy of the weight on every trial: under `pre` the base row is `W_i / n_i`, and under
            # `full` the rescale is `factor_i * W_i`, so each term's squared norm is `(factor_i - 1)^2 n_i^2`.
            if norm_mode == "pre":
                unattributed = float((((1.0 / row_norms.clamp_min(1e-12)) - 1.0) ** 2 * row_norms ** 2).sum())
            elif norm_mode == "full":
                unattributed = float(((factor - 1.0) ** 2 * row_norms ** 2).sum())
            else:
                unattributed = 0.0
            stats[kind][name] = {
                "alpha": float(alpha),
                "gamma_corrected": gamma is not None,
                "fro_before": float(W_orig.norm().item()),
                "fro_after": float(W_new.norm().item()),
                "removed_energy_by_row": [round(v, 6) for v in values],
                "removed_energy_unattributed_to_rows": round(unattributed, 6),
            }
    # `by_row` stays unrounded here: the caller normalizes the rows into shares, and a total below the
    # reporting precision would read as zero before that normalization, so a trial with a positive removal
    # could report that none of it fell on any row. The rounding happens when the number is reported.
    return stats
