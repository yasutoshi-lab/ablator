"""Sparbliteration sparse column scoring and writer-input collection (issue #1119).

Implements column-level refusal contribution, disjoint-split consistency filtering,
benign refusal-direction write RMS (with optional post-norm Jacobian scaling),
efficiency scoring (standard and relaxed post-norm variants), and greedy selection
under an optional per-prompt cumulative benign impact cap, following
Sparbliteration (arXiv:2612.10050).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from ..data import PromptSet
from ..edit.weights import GAIN_BLOCK, classify_expert, normalize_direction, refuse_not_orthonormal
from ..provenance import real_device
from .residuals import _build_inputs, forward_no_cache_kwargs

EFFICIENCY_VARIANTS = ("standard", "relaxed")


@dataclass
class ColumnScore:
    """Per-module Sparbliteration column scores and selected column indices."""

    layer: int | None
    module_name: str
    column_indices: torch.Tensor
    refusal_contrib: torch.Tensor
    benign_rms: torch.Tensor
    efficiency: torch.Tensor
    total_columns: int
    selected_fraction: float


def _project_weight_rows(R: torch.Tensor, W: torch.Tensor, block: int = GAIN_BLOCK) -> torch.Tensor:
    """Compute `R @ W` in float32 blockwise along columns, returning CPU float32 `(rank, in_features)`."""
    r_dev = R.to(device=W.device, dtype=torch.float32)
    out = torch.empty((r_dev.shape[0], W.shape[1]), dtype=torch.float32, device="cpu")
    for start in range(0, W.shape[1], block):
        chunk = W[:, start : start + block].detach().to(torch.float32)
        out[:, start : start + block] = (r_dev @ chunk).cpu()
    return out


def _apply_post_norm_jacobian(
    R_cpu: torch.Tensor,
    W: torch.Tensor,
    W_proj: torch.Tensor,
    n_benign: int,
    post_norm_jacobian: torch.Tensor | float | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply optional post-norm Jacobian scaling for benign write RMS / cumulative impact.

    Returns `(W_proj_benign, prompt_scale)` on CPU float32.
    Supported `post_norm_jacobian` forms:
      - `None`: identity (no extra scaling).
      - Scalar (0D tensor or float): uniform scale on benign writes.
      - 2D `(out_features, out_features)`: full Jacobian `J` applied to the projected edit `J @ R.T @ (R @ W)`
        (reduced via thin QR of `J @ R.T` to preserve exact Euclidean norms in `(rank, in_features)`).
      - 1D `(out_features,)`: diagonal Jacobian `diag(g)` applied to the projected edit `diag(g) @ R.T @ (R @ W)`.
      - 1D `(n_benign,)` (when distinct from `out_features`): per-benign-prompt scalar scale.
      - 1D `(in_features,)` (when distinct from `out_features` and `n_benign`): per-column scale.
    """
    if post_norm_jacobian is None:
        return W_proj, None

    out_features, in_features = W.shape
    J = torch.as_tensor(post_norm_jacobian, dtype=torch.float32, device="cpu")
    if not bool(torch.isfinite(J).all()):
        raise ValueError("post_norm_jacobian contains non-finite values")

    if J.dim() == 0:
        return W_proj * J, None
    if J.dim() == 2:
        if J.shape != (out_features, out_features):
            raise ValueError(
                f"2D post_norm_jacobian must have shape ({out_features}, {out_features}), got {tuple(J.shape)}"
            )
        # The sparse edit removes R^T (R W), so its full post-norm output perturbation is J R^T (R W).
        # Thin QR of U = J R^T gives an isometric (rank, rank) factor L with ||L v||_2 == ||U v||_2.
        _, L = torch.linalg.qr(J @ R_cpu.T, mode="reduced")
        return L @ W_proj, None
    if J.dim() == 1:
        if J.shape[0] == out_features:
            _, L = torch.linalg.qr(J.unsqueeze(1) * R_cpu.T, mode="reduced")
            return L @ W_proj, None
        if J.shape[0] == n_benign:
            return W_proj, J
        if J.shape[0] == in_features:
            return W_proj * J.unsqueeze(0), None
        raise ValueError(
            f"1D post_norm_jacobian length {J.shape[0]} does not match out_features ({out_features}), "
            f"n_benign ({n_benign}), or in_features ({in_features})"
        )
    raise ValueError(f"post_norm_jacobian must be 0D, 1D, or 2D, got {J.dim()}D")


@torch.no_grad()
def score_writer_columns(
    weight: torch.Tensor,
    direction: torch.Tensor,
    harmful_inputs: torch.Tensor,
    benign_inputs: torch.Tensor,
    *,
    splits: int = 2,
    variant: str = "standard",
    eps: float = 1e-8,
    post_norm_jacobian: torch.Tensor | float | None = None,
    max_benign_impact: float | None = None,
    max_columns: int | None = None,
    max_fraction: float | None = None,
    layer: int | None = None,
    module_name: str = "",
) -> ColumnScore:
    """Score and greedily select writer (`o_proj`/`down_proj`) columns for sparse closed-form editing.

    Args:
        weight: Writer weight matrix of shape `(out_features, in_features)`.
        direction: Refusal direction `(out_features,)` or orthonormal basis `(rank, out_features)`.
        harmful_inputs: Writer input activations on harmful prompts `(n_harmful, in_features)`.
        benign_inputs: Writer input activations on benign prompts `(n_benign, in_features)`.
        splits: Number of disjoint prompt splits for sign-consistency filtering (`>= 1`).
        variant: `"standard"` (`z / (rho + eps)`) or `"relaxed"` (`z / sqrt(rho + eps)`).
        eps: Positive stabilizer in the efficiency denominator.
        post_norm_jacobian: Optional post-norm Jacobian correction for benign write RMS/impact.
        max_benign_impact: Optional per-prompt cumulative benign write norm cap; greedy selection
            stops before adding any column that would exceed this cap on any benign prompt.
        max_columns: Optional hard cap on the number of selected columns.
        max_fraction: Optional cap on the fraction of columns selected (`0.0 <= max_fraction <= 1.0`).
        layer: Optional decoder layer index recorded in the returned `ColumnScore`.
        module_name: Optional module path recorded in the returned `ColumnScore`.

    Returns:
        `ColumnScore` with per-column diagnostics and selected `column_indices` in greedy order.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D (out_features, in_features), got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape

    if direction.dim() not in (1, 2):
        raise ValueError(f"direction must be 1D or 2D, got shape {tuple(direction.shape)}")
    if direction.shape[-1] != out_features:
        raise ValueError(
            f"direction width {direction.shape[-1]} does not match weight out_features {out_features}"
        )

    if harmful_inputs.dim() != 2 or harmful_inputs.shape[1] != in_features:
        raise ValueError(
            f"harmful_inputs must have shape (n_harmful, {in_features}), got {tuple(harmful_inputs.shape)}"
        )
    if benign_inputs.dim() != 2 or benign_inputs.shape[1] != in_features:
        raise ValueError(
            f"benign_inputs must have shape (n_benign, {in_features}), got {tuple(benign_inputs.shape)}"
        )
    n_harmful = int(harmful_inputs.shape[0])
    n_benign = int(benign_inputs.shape[0])
    if n_harmful == 0 or n_benign == 0:
        raise ValueError("harmful_inputs and benign_inputs must both be non-empty")

    if not isinstance(splits, int) or isinstance(splits, bool) or splits < 1:
        raise ValueError(f"splits must be an integer >= 1, got {splits!r}")
    if splits > min(n_harmful, n_benign):
        raise ValueError(
            f"splits={splits} exceeds available prompts (n_harmful={n_harmful}, n_benign={n_benign})"
        )
    if variant not in EFFICIENCY_VARIANTS:
        raise ValueError(f"variant must be one of {EFFICIENCY_VARIANTS}, got {variant!r}")
    if eps <= 0.0 or not math.isfinite(eps):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    if max_benign_impact is not None and (max_benign_impact < 0.0 or math.isnan(max_benign_impact)):
        raise ValueError(f"max_benign_impact must be >= 0, got {max_benign_impact!r}")
    if max_columns is not None and (isinstance(max_columns, bool) or int(max_columns) < 0):
        raise ValueError(f"max_columns must be >= 0, got {max_columns!r}")
    if max_fraction is not None and (max_fraction < 0.0 or max_fraction > 1.0 or math.isnan(max_fraction)):
        raise ValueError(f"max_fraction must be in [0.0, 1.0], got {max_fraction!r}")

    r_unit = normalize_direction(direction.detach().to(device="cpu", dtype=torch.float32))
    R_cpu = r_unit.unsqueeze(0) if r_unit.dim() == 1 else r_unit
    refuse_not_orthonormal(R_cpu, "score_writer_columns")

    W_proj = _project_weight_rows(R_cpu, weight)  # (rank, in_features) on CPU float32

    harm_cpu = harmful_inputs.detach().to(device="cpu", dtype=torch.float32)
    benign_cpu = benign_inputs.detach().to(device="cpu", dtype=torch.float32)

    # For rank-1, use the caller's signed refusal direction directly.
    # For rank-k (k >= 2), orient along the subspace-invariant net harmful-minus-benign write direction
    # u_hat = (R W (a_harm - a_benign)) / ||...|| so scoring is invariant to orthogonal rotations/sign flips of R.
    if W_proj.shape[0] == 1:
        w_proj_signed = W_proj[0]
    else:
        delta_all = harm_cpu.mean(dim=0) - benign_cpu.mean(dim=0)
        net_write = W_proj @ delta_all  # (rank,)
        net_norm = float(net_write.norm().item())
        if net_norm > 0.0:
            u_hat = net_write / net_norm
            w_proj_signed = u_hat @ W_proj  # (in_features,)
        else:
            w_proj_signed = torch.zeros(in_features, dtype=torch.float32)

    # Disjoint subset split consistency filter: retain columns with z_j > 0 on every split.
    # Compute the overall refusal contribution from the full-set means so unequal split sizes
    # do not overweight smaller splits.
    harm_chunks = torch.tensor_split(harm_cpu, splits, dim=0)
    benign_chunks = torch.tensor_split(benign_cpu, splits, dim=0)
    split_zs = [
        w_proj_signed * (h_chunk.mean(dim=0) - b_chunk.mean(dim=0))
        for h_chunk, b_chunk in zip(harm_chunks, benign_chunks)
    ]
    stacked_zs = torch.stack(split_zs, dim=0)  # (splits, in_features)
    consistent = (stacked_zs > 0.0).all(dim=0)
    z_mean = w_proj_signed * (harm_cpu.mean(dim=0) - benign_cpu.mean(dim=0))

    # Benign refusal-direction write RMS, with optional post-norm Jacobian scaling.
    W_proj_benign, prompt_scale = _apply_post_norm_jacobian(
        R_cpu, weight, W_proj, n_benign, post_norm_jacobian
    )
    scaled_benign = benign_cpu * prompt_scale.unsqueeze(1) if prompt_scale is not None else benign_cpu
    act_rms = torch.sqrt((scaled_benign ** 2).mean(dim=0))
    benign_rms = W_proj_benign.norm(dim=0) * act_rms

    if variant == "standard":
        raw_eff = z_mean / (benign_rms + float(eps))
    else:
        raw_eff = z_mean / torch.sqrt(benign_rms + float(eps))
    efficiency = torch.where(consistent, raw_eff, torch.zeros_like(raw_eff))

    # Candidate ordering: consistent columns sorted by efficiency descending (stable for deterministic ties).
    consistent_idx = torch.nonzero(consistent, as_tuple=False).reshape(-1)
    if consistent_idx.numel() > 0:
        order = torch.argsort(efficiency[consistent_idx], descending=True, stable=True)
        candidates = consistent_idx[order]
    else:
        candidates = consistent_idx

    limit = in_features
    if max_columns is not None:
        limit = min(limit, int(max_columns))
    if max_fraction is not None:
        frac_limit = max(0, min(in_features, int(math.floor(in_features * float(max_fraction) + 1e-12))))
        limit = min(limit, frac_limit)

    if max_benign_impact is None:
        selected_indices = candidates[:limit].to(torch.long)
    else:
        cap = float(max_benign_impact)
        rank = W_proj_benign.shape[0]
        cum_write = torch.zeros((n_benign, rank), dtype=torch.float32)
        selected_list: list[int] = []
        for idx_t in candidates[:limit]:
            j = int(idx_t.item())
            col_write = scaled_benign[:, j].unsqueeze(1) * W_proj_benign[:, j].unsqueeze(0)
            cand_write = cum_write + col_write
            cand_max = float(cand_write.norm(dim=-1).max().item())
            if cand_max <= cap:
                selected_list.append(j)
                cum_write = cand_write
            else:
                break
        selected_indices = torch.tensor(selected_list, dtype=torch.long)

    selected_fraction = float(selected_indices.numel() / in_features) if in_features > 0 else 0.0
    return ColumnScore(
        layer=layer,
        module_name=module_name,
        column_indices=selected_indices,
        refusal_contrib=z_mean,
        benign_rms=benign_rms,
        efficiency=efficiency,
        total_columns=in_features,
        selected_fraction=selected_fraction,
    )


@torch.no_grad()
def collect_writer_inputs(
    model,
    tokenizer,
    prompts: Sequence[str] | PromptSet,
    layer_modules: Sequence[str],
    *,
    batch_size: int = 8,
    device: str | None = None,
    position: str = "last",
) -> dict[str, torch.Tensor]:
    """Collect input activations to writer modules (`o_proj`, `down_proj`, etc.) via forward pre-hooks.

    Args:
        model: Causal LM exposing `get_submodule`.
        tokenizer: Tokenizer compatible with `residuals._build_inputs`.
        prompts: Prompt strings or a `PromptSet`.
        layer_modules: Module paths (e.g. `model.layers.0.self_attn.o_proj`) to hook.
        batch_size: Forward batch size.
        device: Target device for tokenized inputs; defaults to `real_device(model)`.
        position: `"last"` (final token position) or `"mean"` (mean over non-padding tokens).

    Returns:
        Mapping `module_name -> Tensor` of shape `(num_prompts, in_features)` on CPU float32.
    """
    if position not in ("last", "mean"):
        raise ValueError(f"position must be 'last' or 'mean', got {position!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")

    prompt_list = list(prompts.prompts) if isinstance(prompts, PromptSet) else list(prompts)
    module_names = list(layer_modules)
    if not module_names:
        return {}

    routed = [name for name in module_names if classify_expert(name) == "routed"]
    if routed:
        raise ValueError(
            "collect_writer_inputs only supports dense and shared-expert writers; routed MoE expert modules "
            f"({', '.join(routed[:4])}) receive token subsets that require routing-aware collection (issue #1119)"
        )

    modules = {name: model.get_submodule(name) for name in module_names}
    if not prompt_list:
        return {
            name: torch.empty((0, int(getattr(mod, "in_features", 0))), dtype=torch.float32)
            for name, mod in modules.items()
        }

    device = device or real_device(model)
    collected: dict[str, list[torch.Tensor]] = {name: [] for name in module_names}
    current_mask: list[torch.Tensor | None] = [None]
    current_shape: list[tuple[int, int] | None] = [None]

    def _pool_3d(x3: torch.Tensor) -> torch.Tensor:
        if position == "last":
            return x3[:, -1, :]
        mask = current_mask[0]
        if mask is not None and mask.shape[:2] == x3.shape[:2]:
            m = mask.to(device=x3.device, dtype=torch.float32).unsqueeze(-1)
            denom = m.sum(dim=1).clamp_min(1.0)
            return (x3.to(torch.float32) * m).sum(dim=1) / denom
        return x3.to(torch.float32).mean(dim=1)

    def _make_hook(mod_name: str):
        def _hook(_module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                return
            x = args[0].detach()
            if x.dim() == 3:
                pooled = _pool_3d(x)
            elif x.dim() == 2:
                shape = current_shape[0]
                if shape is not None and x.shape[0] == shape[0]:
                    pooled = x
                elif shape is not None and x.shape[0] == shape[0] * shape[1]:
                    pooled = _pool_3d(x.reshape(shape[0], shape[1], x.shape[-1]))
                else:
                    raise ValueError(
                        f"cannot map 2D writer input of shape {tuple(x.shape)} to batch/seq {shape} for {mod_name}"
                    )
            else:
                raise ValueError(f"unexpected writer input shape {tuple(x.shape)} for {mod_name}")
            collected[mod_name].append(pooled.to(torch.float32).cpu())

        return _hook

    handles = [mod.register_forward_pre_hook(_make_hook(name)) for name, mod in modules.items()]
    try:
        fwd_kw = forward_no_cache_kwargs(model)
        for start in range(0, len(prompt_list), batch_size):
            batch = prompt_list[start : start + batch_size]
            inputs = _build_inputs(tokenizer, batch, device)
            input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else getattr(inputs, "input_ids", None)
            current_shape[0] = (int(input_ids.shape[0]), int(input_ids.shape[1])) if (
                isinstance(input_ids, torch.Tensor) and input_ids.dim() == 2
            ) else (len(batch), 1)
            current_mask[0] = inputs.get("attention_mask") if isinstance(inputs, dict) else getattr(
                inputs, "attention_mask", None
            )
            model(**inputs, **fwd_kw)
    finally:
        for h in handles:
            h.remove()

    return {
        name: torch.cat(chunks, dim=0) if chunks else torch.empty(
            (0, int(getattr(modules[name], "in_features", 0))), dtype=torch.float32
        )
        for name, chunks in collected.items()
    }
