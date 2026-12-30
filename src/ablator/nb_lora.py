"""NB-LoRA: Approximate Nullspace LoRA Reparameterization for Reasoning-Preserving Heal (arXiv:2609.25618, #1174).

Constructs an offline approximate nullspace basis ``N_{s,l} in R^{d x k_l}`` from the Gram matrix
``G_l = H_l^T H_l`` of anchor-set hidden states ``H_l`` (excluding the top 99% principal energy eigenspace)
and reparameterizes LoRA as:
    ``Delta W_l = (alpha / r) * B_l @ C_l @ N_{s,l}^T``
structurally guaranteeing ``H_l @ Delta W_l^T ≈ 0`` throughout training.

Includes:
- Anchor-set size guard (refuses ``<= 32`` unstable anchor examples; default minimum 64).
- Energy threshold guard (refuses ``< 0.75``; safe range 0.95-0.99, default 0.99).
- Q/K/V shared null-basis computation (computed once per layer and shared across q_proj, k_proj, v_proj).
- Cost-optimized ``Q, K, V, up_proj`` default profile avoiding expensive ``down_proj`` eigendecomposition.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn

MIN_ANCHOR_EXAMPLES = 64
UNSTABLE_ANCHOR_CEILING = 32
MIN_ENERGY_THRESHOLD = 0.75
DEFAULT_ENERGY_THRESHOLD = 0.99
NB_LORA_QKV_UP_TARGETS = ("q_proj", "k_proj", "v_proj", "up_proj")
NB_LORA_ALL_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj")


def compute_null_basis(
    hidden_states: torch.Tensor,
    *,
    energy_threshold: float = DEFAULT_ENERGY_THRESHOLD,
    n_examples: int | None = None,
    min_examples: int = MIN_ANCHOR_EXAMPLES,
) -> dict[str, Any]:
    """Compute approximate nullspace basis ``N_s in R^{d x k}`` from ``G = H^T H`` (arXiv:2609.25618, #1174)."""
    if not (MIN_ENERGY_THRESHOLD <= float(energy_threshold) < 1.0):
        raise ValueError(
            f"energy_threshold must be in [{MIN_ENERGY_THRESHOLD}, 1.0) (safe range 0.95-0.99), "
            f"got {energy_threshold!r} (issue #1174)"
        )
    if n_examples is not None and (
        isinstance(n_examples, bool) or not isinstance(n_examples, int) or n_examples <= UNSTABLE_ANCHOR_CEILING
    ):
        raise ValueError(
            f"anchor set size n_examples={n_examples!r} is unstable (<= {UNSTABLE_ANCHOR_CEILING} examples "
            f"refused; provide >= {min_examples} anchor examples; arXiv:2609.25618, issue #1174)"
        )
    h = hidden_states.detach().to(torch.float64)
    if h.ndim == 3:
        h = h.reshape(-1, h.shape[-1])
    if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 2:
        raise ValueError(f"hidden_states must be 2D/3D with >= 2 tokens and dim >= 2, got {tuple(hidden_states.shape)}")

    gram = h.T @ h  # (d, d) symmetric PSD
    eigvals, eigvecs = torch.linalg.eigh(gram)  # ascending eigenvalues
    eigvals = eigvals.clamp_min(0.0)
    # Reverse to descending order to find principal energy cutoff
    desc_vals = eigvals.flip(0)
    total_energy = float(desc_vals.sum().item())
    if total_energy <= 1e-15:
        raise ValueError("hidden_states has zero total energy; cannot build nullspace basis")

    cum_frac = torch.cumsum(desc_vals, dim=0) / total_energy
    # Number of principal eigenvectors needed to capture `energy_threshold` of total energy
    exceed = (cum_frac >= float(energy_threshold)).nonzero(as_tuple=False)
    n_principal = int(exceed[0].item()) + 1 if exceed.numel() > 0 else int(desc_vals.shape[0])
    d = int(eigvals.shape[0])
    k_null = d - n_principal
    if k_null < 1:
        # Always keep at least the single smallest-eigenvalue direction so NB-LoRA has a non-empty subspace
        k_null = 1
        n_principal = d - 1

    # Ascending eigvecs[:, :k_null] are the exact k_null smallest eigenvectors!
    n_s = eigvecs[:, :k_null].contiguous()  # (d, k_null)
    proj_norm = float((h @ n_s).norm().item())
    h_norm = float(h.norm().item())
    leakage = (proj_norm / h_norm) if h_norm > 1e-12 else 0.0

    small_anchor_warning = (
        f"n_examples={n_examples} is below recommended minimum {min_examples} (issue #1174)"
        if (n_examples is not None and n_examples < min_examples)
        else None
    )

    out_dtype = hidden_states.dtype if hidden_states.is_floating_point() else torch.float32
    return {
        "null_basis": n_s.to(dtype=out_dtype, device=hidden_states.device),
        "hidden_dim": d,
        "principal_dim": n_principal,
        "null_dim": k_null,
        "energy_threshold": float(energy_threshold),
        "anchor_projection_leakage": leakage,
        "n_examples": n_examples,
        "small_anchor_warning": small_anchor_warning,
    }


class NBLoRALinear(nn.Module):
    """Linear layer wrapped with Null-Basis LoRA ``Delta W = (alpha / r) * B @ C @ N_s^T`` (#1174)."""

    def __init__(
        self,
        base_linear: nn.Linear,
        null_basis: torch.Tensor,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        seed: int = 0,
    ):
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"base_linear must be nn.Linear, got {type(base_linear).__name__}")
        if null_basis.ndim != 2 or null_basis.shape[0] != base_linear.in_features:
            raise ValueError(
                f"null_basis must have shape ({base_linear.in_features}, k), got {tuple(null_basis.shape)}"
            )
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank!r}")

        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        k_null = int(null_basis.shape[1])
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.register_buffer("null_basis", null_basis.detach().to(device=base_linear.weight.device, dtype=base_linear.weight.dtype))

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        c_init = torch.randn((self.rank, k_null), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(max(1, k_null)))
        self.lora_C = nn.Parameter(c_init.to(device=base_linear.weight.device, dtype=base_linear.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros((base_linear.out_features, self.rank), device=base_linear.weight.device, dtype=base_linear.weight.dtype))

    def delta_weight(self) -> torch.Tensor:
        """Compute effective ``Delta W = (alpha / r) * B @ C @ N_s^T`` of shape ``(out_features, in_features)``."""
        return self.scaling * ((self.lora_B @ self.lora_C) @ self.null_basis.T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        # x @ N_s @ C^T @ B^T
        proj = x @ self.null_basis
        delta = (proj @ self.lora_C.T) @ self.lora_B.T
        return base_out + self.scaling * delta

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        """Merge ``Delta W`` into ``base_linear.weight`` in-place and return ``base_linear``."""
        self.base_linear.weight.add_(self.delta_weight())
        self.lora_B.zero_()
        return self.base_linear


def build_shared_qkv_and_mlp_null_bases(
    attn_input_hidden: torch.Tensor,
    mlp_input_hidden: torch.Tensor | None = None,
    *,
    energy_threshold: float = DEFAULT_ENERGY_THRESHOLD,
    n_examples: int | None = None,
    target_profile: str = "qkv_up",
) -> dict[str, dict[str, Any]]:
    """Compute nullspace bases once per shared input stream (Q/K/V share one eigendecomposition; #1174).

    Default ``target_profile='qkv_up'`` targets ``q_proj, k_proj, v_proj, up_proj``, avoiding expensive
    high-dimensional ``down_proj`` eigendecomposition while staying within ~1 pt of all-5 projections.
    """
    if target_profile not in ("qkv_up", "all"):
        raise ValueError(f"target_profile must be 'qkv_up' or 'all', got {target_profile!r}")
    qkv_basis = compute_null_basis(
        attn_input_hidden, energy_threshold=energy_threshold, n_examples=n_examples,
    )
    out: dict[str, dict[str, Any]] = {
        "q_proj": qkv_basis,
        "k_proj": qkv_basis,
        "v_proj": qkv_basis,
    }
    if mlp_input_hidden is not None:
        mlp_basis = compute_null_basis(
            mlp_input_hidden, energy_threshold=energy_threshold, n_examples=n_examples,
        )
        out["up_proj"] = mlp_basis
        if target_profile == "all":
            out["gate_proj"] = mlp_basis
    return out


def wrap_modules_with_nb_lora(
    named_linears: Mapping[str, nn.Linear],
    bases_by_suffix: Mapping[str, dict[str, Any]],
    *,
    rank: int = 8,
    alpha: float = 16.0,
    seed: int = 0,
    allowed_targets: Sequence[str] = NB_LORA_QKV_UP_TARGETS,
    static_layer_mask: Sequence[int] | None = None,
) -> dict[str, NBLoRALinear]:
    """Wrap matching ``nn.Linear`` modules with ``NBLoRALinear`` using their shared nullspace basis (#1174, #1413).

    When ``static_layer_mask`` is supplied, it must be non-empty and only modules belonging to those layer
    indices are wrapped (excluded layers stay statically frozen without adapter allocation; arXiv:2612.40610).
    """
    from .heal import _extract_layer_index

    allowed = set(allowed_targets)
    layer_allow: set[int] | None = None
    if static_layer_mask is not None:
        layer_allow = {int(i) for i in static_layer_mask}
        if not layer_allow:
            raise ValueError("static_layer_mask must be non-empty when supplied (issue #1413)")
    wrapped: dict[str, NBLoRALinear] = {}
    for idx, (name, mod) in enumerate(named_linears.items()):
        if layer_allow is not None:
            layer_idx = _extract_layer_index(name)
            if layer_idx is None or layer_idx not in layer_allow:
                for p in mod.parameters():
                    p.requires_grad_(False)
                continue
        suffix = name.rsplit(".", 1)[-1]
        if suffix not in allowed or suffix not in bases_by_suffix:
            continue
        wrapped[name] = NBLoRALinear(
            mod, bases_by_suffix[suffix]["null_basis"], rank=rank, alpha=alpha, seed=int(seed) + idx,
        )
    return wrapped


def merge_nb_lora_with_nll_audit(
    model: nn.Module,
    tokenizer,
    wrapped_modules: Mapping[str, NBLoRALinear],
    audit_pairs: Sequence[dict[str, Any] | tuple[str, str]],
    *,
    before_item_nlls: Sequence[Mapping[str, Any]] | None = None,
    top_k_worst: int = 10,
    degradation_nll_threshold: float = 0.5,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Merge ``NBLoRALinear`` modules in-place and audit per-item exclusive-knowledge ΔNLL vs base (arXiv:2612.30467; #1413).

    Compares the merged post-adapter model against the pre-adapter base model (either via explicit
    ``before_item_nlls`` or by evaluating the base weights with adapters temporarily zeroed before merging),
    so the audit measures true adapter-induced exclusive-knowledge ΔNLL rather than merge rounding alone
    (issue #1413). Also records ``merge_rounding_max_abs_delta_nll`` (unmerged vs merged).
    """
    from .heal import audit_exclusive_knowledge_delta_nll, compute_item_nlls

    unmerged_nlls = compute_item_nlls(model, tokenizer, audit_pairs, batch_size=batch_size)
    if before_item_nlls is not None:
        base_nlls = list(before_item_nlls)
    else:
        saved_b = {name: nb_mod.lora_B.detach().clone() for name, nb_mod in wrapped_modules.items()}
        try:
            with torch.no_grad():
                for nb_mod in wrapped_modules.values():
                    nb_mod.lora_B.zero_()
            base_nlls = compute_item_nlls(model, tokenizer, audit_pairs, batch_size=batch_size)
        finally:
            with torch.no_grad():
                for name, nb_mod in wrapped_modules.items():
                    nb_mod.lora_B.copy_(saved_b[name])

    merged_names: list[str] = []
    for name, nb_mod in wrapped_modules.items():
        nb_mod.merge_into_base()
        merged_names.append(name)
    after_nlls = compute_item_nlls(model, tokenizer, audit_pairs, batch_size=batch_size)
    audit = audit_exclusive_knowledge_delta_nll(
        base_nlls,
        after_nlls,
        top_k_worst=top_k_worst,
        degradation_nll_threshold=degradation_nll_threshold,
    )
    rounding = audit_exclusive_knowledge_delta_nll(
        unmerged_nlls,
        after_nlls,
        top_k_worst=0,
        degradation_nll_threshold=degradation_nll_threshold,
    )
    audit["merged_modules"] = merged_names
    audit["comparison_baseline"] = "explicit_before_item_nlls" if before_item_nlls is not None else "pre_adapter_base_weights"
    audit["merge_rounding_max_abs_delta_nll"] = (
        max(abs(rounding["max_delta_nll"] or 0.0), abs(rounding["min_delta_nll"] or 0.0))
        if rounding.get("n_compared")
        else None
    )
    return audit
