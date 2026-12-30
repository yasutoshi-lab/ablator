"""DACE paired-model side-effect neuron diagnostics and Eq. 6 causal verification (issue #1419).

Implements DACE (Li et al., 2026, *Towards Scalable Discovery and Explanation of Sparse Neurons
that Shape Model Behavior*, arXiv:2612.31979) for paired base/edited models ``(M_0, M_edit)``
with Dense SwiGLU MLPs:

- **Eq. 1 (Activation shift at last prompt token)**:
  ``delta_j^(i) = a_j^edit(x_i, last_prompt_tok) - a_j^0(x_i, last_prompt_tok)``
- **Eq. 2 (Behavioral margin & summed gradient over prompt + first ``max_response_tokens``)**:
  ``Delta_margin^(i) = log P_edit(y_i^+ | x_i) - log P_edit(y_i^- | x_i)``
  ``g_j^(i) = sum_{t in x_i + y_i^+[0:32]} d log P_edit(y_i^+ | x_i) / d a_j^edit(t)
            - sum_{t in x_i + y_i^-[0:32]} d log P_edit(y_i^- | x_i) / d a_j^edit(t)``
  computed via one backward pass per continuation candidate (no parameter gradients accumulated).
- **Eq. 3 (Per-item first-order Taylor attribution)**:
  ``T_j^(i) = delta_j^(i) * g_j^(i)``
- **Eq. 4 (Mean attribution & positive directional consistency)**:
  ``T_bar_j = (1 / N) * sum_i T_j^(i)``
  ``c_j = (1 / N) * sum_i I[T_j^(i) > 0]``
- **Eq. 5 (Final DACE score)**:
  ``S_j = max(T_bar_j, 0) * c_j^2``
- **Eq. 6 (Inference-time causal verification hook ONLY)**:
  ``a_j(t) <- a_j(t) + lam * D_j`` where ``D_j = mean_i delta_j^(i)``, strictly limited to the
  first ``max_intervention_steps = 32`` generation steps.

Design boundary:
- Eq. 6 is an **inference-time diagnostic / causal verification hook**, NOT a permanent
  weight-space edit. Strong inversion can degrade coherence (64.8% -> 60.8% in Li et al., 2026).
- DACE requires explicit labeled ``(+/-)`` contrast pairs and cannot auto-discover unknown
  side effects.
- DACE is validated only on Dense SwiGLU MLPs. Non-gated MLPs, MoE routed expert layers, and
  (by default) hybrid linear-attention layers are explicitly rejected rather than silently
  producing unreliable scores.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..edit.weights import _decoder_layer_number, classify_expert, router_side_word
from ..extract.residuals import forward_no_cache_kwargs
from ..provenance import real_device

DEFAULT_LAYER_FRACTION = 2.0 / 3.0
DEFAULT_MAX_RESPONSE_TOKENS = 32
DEFAULT_MAX_INTERVENTION_STEPS = 32
DEFAULT_TOP_K = 90
PAPER_SPARSITY_REFERENCE_FRACTION = 0.0003  # <= 0.03% of total SwiGLU neurons in Li et al. (2026)
RECOMMENDED_MIN_PAIRS = 15
RECOMMENDED_MAX_PAIRS = 40

DACE_DESIGN_BOUNDARY: dict[str, Any] = {
    "method": "DACE (Li et al., 2026, arXiv:2612.31979)",
    "inference_time_diagnostic_only": True,
    "permanent_weight_edit": False,
    "eq6_max_intervention_steps": DEFAULT_MAX_INTERVENTION_STEPS,
    "coherence_degradation_warning": (
        "DACE Eq. 6 applies an inference-time activation shift restricted to the first 32 "
        "generation steps and is NOT a permanent weight edit. Strong inversion degrades "
        "coherence (reported 64.8% -> 60.8% in Li et al., 2026); use strictly for side-effect "
        "diagnosis and causal verification."
    ),
    "contrast_pair_requirement_warning": (
        "DACE requires explicit labeled (+/-) contrast continuation pairs and cannot "
        "automatically discover unknown or unlabeled side effects."
    ),
    "architecture_scope_warning": (
        "DACE was validated only on Dense SwiGLU architectures (4 models in Li et al., 2026). "
        "Non-gated MLPs, MoE routed experts, hybrid linear-attention layers, and permanent "
        "weight-space conversion are unverified."
    ),
}

DACE_EQUATIONS: dict[str, str] = {
    "eq1_delta": "delta_j^(i) = a_j^edit(x_i, last_prompt_tok) - a_j^0(x_i, last_prompt_tok)",
    "eq2_margin": "Delta_margin^(i) = log P_edit(y_i^+[:32] | x_i) - log P_edit(y_i^-[:32] | x_i)",
    "eq2_grad": "g_j^(i) = sum_{t in prompt + first 32 response toks} d Delta_margin^(i) / d a_j^edit(t)",
    "eq3_attribution": "T_j^(i) = delta_j^(i) * g_j^(i)",
    "eq4_consistency": "T_bar_j = mean_i(T_j^(i)); c_j = (1 / N) * sum_i I[T_j^(i) > 0]",
    "eq5_score": "S_j = max(T_bar_j, 0) * c_j^2",
    "eq6_causal_hook": "a_j(t) <- a_j(t) + lambda * D_j for first 32 steps only, D_j = mean_i(delta_j^(i))",
}

_HYBRID_ATTENTION_MARKERS = (
    "linear_attn",
    "linear_attention",
    "mamba",
    "ssm",
    "gated_delta",
    "delta_net",
    "rwkv",
    "hyena",
    "gla",
)

_SWIGLU_ACT_NAMES = frozenset({"silu", "siluactivation", "swish", "swiglu", "pytorchsilu"})
_NON_SWIGLU_ACT_NAMES = frozenset({
    "gelu",
    "geluactivation",
    "newgeluactivation",
    "fastgeluactivation",
    "quickgeluactivation",
    "pytorchgelutanh",
    "gelu_new",
    "gelu_fast",
    "gelu_pytorch_tanh",
    "quick_gelu",
    "relu",
    "reluactivation",
    "relu2",
    "relusquaredactivation",
    "tanh",
    "sigmoid",
    "leakyrelu",
    "elu",
    "selu",
    "mish",
    "geglu",
    "reglu",
})


class UnsupportedDACEArchitectureError(ValueError):
    """Raised when a model is outside DACE's validated Dense SwiGLU architecture scope."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = dict(details) if details is not None else {}


@dataclass(frozen=True)
class ContrastPair:
    """One labeled ``(+/-)`` contrast item for DACE attribution.

    Either supply text fields (``prompt``, ``positive_continuation``, ``negative_continuation``)
    alongside a ``tokenizer``, or supply pre-tokenized ID sequences directly.
    """

    prompt: str = ""
    positive_continuation: str = ""
    negative_continuation: str = ""
    prompt_ids: tuple[int, ...] | None = None
    positive_ids: tuple[int, ...] | None = None
    negative_ids: tuple[int, ...] | None = None
    item_id: str | None = None

    @classmethod
    def from_any(cls, item: ContrastPair | Mapping[str, Any]) -> ContrastPair:
        if isinstance(item, cls):
            return item
        if not isinstance(item, Mapping):
            raise TypeError(f"contrast pair must be ContrastPair or Mapping, got {type(item).__name__}")
        p_ids = item.get("prompt_ids")
        pos_ids = item.get("positive_ids")
        neg_ids = item.get("negative_ids")
        pos_text = item.get("positive_continuation", item.get("positive", ""))
        neg_text = item.get("negative_continuation", item.get("negative", ""))
        return cls(
            prompt=str(item.get("prompt", "")),
            positive_continuation=str(pos_text),
            negative_continuation=str(neg_text),
            prompt_ids=tuple(int(t) for t in p_ids) if p_ids is not None else None,
            positive_ids=tuple(int(t) for t in pos_ids) if pos_ids is not None else None,
            negative_ids=tuple(int(t) for t in neg_ids) if neg_ids is not None else None,
            item_id=str(item["item_id"]) if item.get("item_id") is not None else None,
        )


@dataclass(frozen=True)
class SwiGLULayerSpec:
    """Validated Dense SwiGLU intermediate activation point for one decoder layer."""

    layer: int
    mlp_module_name: str
    down_proj_name: str
    intermediate_size: int
    layout: str  # "gate_up_down" | "fused_gate_up_down" | "w1_w3_w2"
    activation_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "mlp_module_name": self.mlp_module_name,
            "down_proj_name": self.down_proj_name,
            "intermediate_size": self.intermediate_size,
            "layout": self.layout,
            "activation_name": self.activation_name,
        }


@dataclass(frozen=True)
class DACENeuronScore:
    """Per-neuron DACE attribution and Eq. 6 shift statistics."""

    rank: int
    layer: int
    neuron_index: int
    module_name: str
    score: float
    mean_attribution: float
    consistency: float
    consistency_squared: float
    mean_delta: float
    mean_grad: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "layer": self.layer,
            "neuron_index": self.neuron_index,
            "module_name": self.module_name,
            "score": self.score,
            "mean_attribution": self.mean_attribution,
            "consistency": self.consistency,
            "consistency_squared": self.consistency_squared,
            "mean_delta": self.mean_delta,
            "mean_grad": self.mean_grad,
        }


@dataclass
class DACEReport:
    """Full DACE diagnostic output with JSON-serializable report and per-layer tensors."""

    num_pairs: int
    pair_count_advisory: str | None
    num_total_layers: int
    layer_fraction: float
    searched_layers: list[int]
    total_model_swiglu_neurons: int
    searched_swiglu_neurons: int
    top_k_requested: int
    positive_score_count: int
    max_response_tokens: int
    mean_behavioral_margin: float
    per_item_margins: list[float]
    top_neurons: list[DACENeuronScore]
    architecture_validation: dict[str, Any]
    limitations: list[str] = field(default_factory=list)
    design_boundary: dict[str, Any] = field(default_factory=lambda: dict(DACE_DESIGN_BOUNDARY))
    scores_by_layer: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    mean_attribution_by_layer: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    consistency_by_layer: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    mean_delta_by_layer: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)
    mean_grad_by_layer: dict[int, torch.Tensor] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        n_ret = len(self.top_neurons)
        frac_model = (
            float(n_ret) / float(self.total_model_swiglu_neurons)
            if self.total_model_swiglu_neurons > 0
            else 0.0
        )
        frac_searched = (
            float(n_ret) / float(self.searched_swiglu_neurons)
            if self.searched_swiglu_neurons > 0
            else 0.0
        )
        return {
            "schema": "dace_diagnostics_v1",
            "num_pairs": self.num_pairs,
            "pair_count_advisory": self.pair_count_advisory,
            "num_total_layers": self.num_total_layers,
            "layer_fraction": self.layer_fraction,
            "searched_layers": list(self.searched_layers),
            "total_model_swiglu_neurons": self.total_model_swiglu_neurons,
            "searched_swiglu_neurons": self.searched_swiglu_neurons,
            "top_k_requested": self.top_k_requested,
            "top_k_returned": n_ret,
            "positive_score_count": self.positive_score_count,
            "selected_fraction_of_model": frac_model,
            "selected_fraction_of_searched": frac_searched,
            "paper_sparsity_reference_fraction": PAPER_SPARSITY_REFERENCE_FRACTION,
            "within_paper_sparsity_bound": frac_model <= PAPER_SPARSITY_REFERENCE_FRACTION,
            "max_response_tokens": self.max_response_tokens,
            "mean_behavioral_margin": self.mean_behavioral_margin,
            "per_item_margins": list(self.per_item_margins),
            "equations": dict(DACE_EQUATIONS),
            "architecture_validation": dict(self.architecture_validation),
            "limitations": list(self.limitations),
            "design_boundary": dict(self.design_boundary),
            "top_neurons": [n.to_dict() for n in self.top_neurons],
        }


def _activation_name_of(module: nn.Module, config: Any) -> tuple[str | None, bool]:
    """Infer activation name and whether it is explicitly non-SwiGLU.

    Returns ``(name_or_none, explicitly_non_swiglu)``.
    """
    act_attr = getattr(module, "act_fn", None)
    if act_attr is None:
        act_attr = getattr(module, "activation_fn", None)
    if act_attr is None:
        act_attr = getattr(module, "act", None)
    if act_attr is not None:
        if isinstance(act_attr, nn.SiLU):
            return "silu", False
        cls_name = type(act_attr).__name__.lower()
        fn_name = getattr(act_attr, "__name__", "").lower()
        for candidate in (cls_name, fn_name):
            if not candidate:
                continue
            if candidate in _SWIGLU_ACT_NAMES or "silu" in candidate or "swish" in candidate:
                return candidate, False
            if candidate in _NON_SWIGLU_ACT_NAMES:
                return candidate, True
        return cls_name or fn_name or None, False

    if config is not None:
        text_cfg = config.get_text_config() if hasattr(config, "get_text_config") else config
        hidden_act = (
            text_cfg.get("hidden_act")
            if isinstance(text_cfg, Mapping)
            else getattr(text_cfg, "hidden_act", None)
        )
        if isinstance(hidden_act, str) and hidden_act.strip():
            norm = hidden_act.strip().lower()
            if norm in _SWIGLU_ACT_NAMES or "silu" in norm or "swish" in norm:
                return norm, False
            if norm in _NON_SWIGLU_ACT_NAMES:
                return norm, True
            return norm, False
    return None, False


def _linear_dims(mod: nn.Module | None) -> tuple[int, int] | None:
    """Return ``(in_features, out_features)`` for Linear-like projection modules."""
    if mod is None:
        return None
    in_f = getattr(mod, "in_features", None)
    out_f = getattr(mod, "out_features", None)
    if isinstance(in_f, int) and isinstance(out_f, int) and in_f > 0 and out_f > 0:
        return in_f, out_f
    weight = getattr(mod, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dim() == 2:
        return int(weight.shape[1]), int(weight.shape[0])
    return None


def _inspect_swiglu_mlp(
    layer_idx: int,
    mlp_name: str,
    mlp_mod: nn.Module,
    config: Any,
) -> tuple[SwiGLULayerSpec | None, str | None]:
    """Check whether ``mlp_mod`` is a validated Dense SwiGLU MLP block."""
    # Check for routed MoE components nested inside the MLP container.
    for sub_name, sub_mod in mlp_mod.named_modules():
        if not sub_name:
            continue
        full = f"{mlp_name}.{sub_name}"
        if classify_expert(full) == "routed":
            return None, f"layer {layer_idx} ({mlp_name}) contains MoE routed experts ({full})"
        leaf = sub_name.split(".")[-1]
        if leaf in ("experts", "routed_experts", "block_sparse_moe", "sparse_moe"):
            return None, f"layer {layer_idx} ({mlp_name}) contains MoE expert container ({full})"
        if isinstance(sub_mod, nn.ModuleList) and "expert" in leaf.lower():
            return None, f"layer {layer_idx} ({mlp_name}) contains MoE expert list ({full})"

    act_name, non_swiglu_act = _activation_name_of(mlp_mod, config)
    if non_swiglu_act:
        return (
            None,
            f"layer {layer_idx} ({mlp_name}) uses non-SwiGLU activation {act_name!r}; "
            "DACE is validated only on Dense SwiGLU (SiLU-gated) MLPs",
        )

    gate_proj = getattr(mlp_mod, "gate_proj", None)
    up_proj = getattr(mlp_mod, "up_proj", None)
    down_proj = getattr(mlp_mod, "down_proj", None)
    gate_up_proj = getattr(mlp_mod, "gate_up_proj", None)
    w1 = getattr(mlp_mod, "w1", None)
    w2 = getattr(mlp_mod, "w2", None)
    w3 = getattr(mlp_mod, "w3", None)

    if gate_proj is not None and up_proj is not None and down_proj is not None:
        g_dims = _linear_dims(gate_proj)
        u_dims = _linear_dims(up_proj)
        d_dims = _linear_dims(down_proj)
        if g_dims and u_dims and d_dims and g_dims[1] == u_dims[1] == d_dims[0]:
            return (
                SwiGLULayerSpec(
                    layer=layer_idx,
                    mlp_module_name=mlp_name,
                    down_proj_name=f"{mlp_name}.down_proj",
                    intermediate_size=d_dims[0],
                    layout="gate_up_down",
                    activation_name=act_name or "silu(inferred)",
                ),
                None,
            )
        return (
            None,
            f"layer {layer_idx} ({mlp_name}) gate_proj/up_proj/down_proj dimensions are incompatible "
            f"(gate={g_dims}, up={u_dims}, down={d_dims})",
        )

    if gate_up_proj is not None and down_proj is not None:
        gu_dims = _linear_dims(gate_up_proj)
        d_dims = _linear_dims(down_proj)
        if gu_dims and d_dims and gu_dims[1] == 2 * d_dims[0]:
            return (
                SwiGLULayerSpec(
                    layer=layer_idx,
                    mlp_module_name=mlp_name,
                    down_proj_name=f"{mlp_name}.down_proj",
                    intermediate_size=d_dims[0],
                    layout="fused_gate_up_down",
                    activation_name=act_name or "silu(inferred)",
                ),
                None,
            )
        return (
            None,
            f"layer {layer_idx} ({mlp_name}) fused gate_up_proj/down_proj dimensions are incompatible "
            f"(gate_up={gu_dims}, down={d_dims})",
        )

    if w1 is not None and w3 is not None and w2 is not None:
        w1_dims = _linear_dims(w1)
        w3_dims = _linear_dims(w3)
        w2_dims = _linear_dims(w2)
        if w1_dims and w3_dims and w2_dims and w1_dims[1] == w3_dims[1] == w2_dims[0]:
            return (
                SwiGLULayerSpec(
                    layer=layer_idx,
                    mlp_module_name=mlp_name,
                    down_proj_name=f"{mlp_name}.w2",
                    intermediate_size=w2_dims[0],
                    layout="w1_w3_w2",
                    activation_name=act_name or "silu(inferred)",
                ),
                None,
            )
        return (
            None,
            f"layer {layer_idx} ({mlp_name}) w1/w3/w2 dimensions are incompatible "
            f"(w1={w1_dims}, w3={w3_dims}, w2={w2_dims})",
        )

    return (
        None,
        f"layer {layer_idx} ({mlp_name}) is not a Dense SwiGLU MLP "
        "(missing gate_proj+up_proj+down_proj, fused gate_up_proj+down_proj, or w1+w3+w2)",
    )


def _find_decoder_layer_modules(model: nn.Module) -> dict[int, tuple[str, nn.Module]]:
    """Locate decoder layer containers keyed by 0-based layer index."""
    # Prefer canonical ModuleList paths first so nested vision/auxiliary blocks do not shadow decoder layers.
    for attr_path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("layers",),
        ("h",),
        ("blocks",),
    ):
        cur: Any = model
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            prefix = ".".join(attr_path)
            return {i: (f"{prefix}.{i}", layer) for i, layer in enumerate(cur)}

    # Fallback: scan named_modules for decoder layer indices.
    found: dict[int, tuple[str, nn.Module]] = {}
    for name, mod in model.named_modules():
        if not name:
            continue
        idx = _decoder_layer_number(name)
        if idx is None:
            continue
        parts = name.split(".")
        if len(parts) >= 2 and parts[-2] in ("layers", "h", "blocks") and parts[-1].isdigit():
            if idx not in found:
                found[idx] = (name, mod)
    return dict(sorted(found.items()))


def validate_swiglu_architecture(
    model: nn.Module,
    *,
    allow_hybrid_attention: bool = False,
) -> dict[str, Any]:
    """Validate whether ``model`` is a Dense SwiGLU decoder architecture supported by DACE.

    Returns a structured JSON-serializable report dict (plus ``layer_specs`` list of
    ``SwiGLULayerSpec``). Does not raise; callers use ``discover_swiglu_layers`` when
    enforcement via ``UnsupportedDACEArchitectureError`` is desired.
    """
    config = getattr(model, "config", None)
    layers_map = _find_decoder_layer_modules(model)
    if not layers_map:
        return {
            "supported": False,
            "reason": "no decoder layers found on model; DACE requires a Dense SwiGLU decoder architecture",
            "num_layers": 0,
            "swiglu_layers": [],
            "unsupported_layers": [],
            "moe_routed_layers": [],
            "hybrid_linear_attention_layers": [],
            "layer_specs": [],
        }

    swiglu_specs: list[SwiGLULayerSpec] = []
    unsupported_layers: list[dict[str, Any]] = []
    moe_routed_layers: list[int] = []
    hybrid_attn_layers: list[int] = []

    for layer_idx, (layer_name, layer_mod) in sorted(layers_map.items()):
        layer_has_moe = False
        layer_has_hybrid = False
        moe_reason: str | None = None

        for sub_name, sub_mod in layer_mod.named_modules():
            if not sub_name:
                continue
            full_name = f"{layer_name}.{sub_name}"
            lower_parts = [p.lower() for p in sub_name.split(".")]
            if (
                classify_expert(full_name) == "routed"
                or any(p in ("block_sparse_moe", "sparse_moe", "moe", "experts", "routed_experts") for p in lower_parts)
                or (router_side_word(full_name) is not None and any("expert" in n.lower() for n, _ in layer_mod.named_modules()))
            ):
                layer_has_moe = True
                moe_reason = f"layer {layer_idx} contains MoE routed expert/router module ({full_name})"
            if any(any(marker in p for marker in _HYBRID_ATTENTION_MARKERS) for p in lower_parts):
                layer_has_hybrid = True
            if isinstance(sub_mod, nn.ModuleList) and "expert" in lower_parts[-1]:
                layer_has_moe = True
                moe_reason = f"layer {layer_idx} contains MoE expert ModuleList ({full_name})"

        if layer_has_hybrid:
            hybrid_attn_layers.append(layer_idx)

        if layer_has_moe:
            moe_routed_layers.append(layer_idx)
            unsupported_layers.append({
                "layer": layer_idx,
                "kind": "moe_routed_experts",
                "reason": moe_reason or f"layer {layer_idx} uses MoE routed experts",
            })
            continue

        # Locate the dense MLP container on this decoder layer.
        mlp_candidates: list[tuple[str, nn.Module]] = []
        for attr in ("mlp", "feed_forward", "ffn"):
            cand = getattr(layer_mod, attr, None)
            if isinstance(cand, nn.Module):
                mlp_candidates.append((f"{layer_name}.{attr}", cand))

        if not mlp_candidates:
            unsupported_layers.append({
                "layer": layer_idx,
                "kind": "missing_mlp",
                "reason": f"layer {layer_idx} ({layer_name}) exposes no dense mlp/feed_forward/ffn block",
            })
            continue

        spec: SwiGLULayerSpec | None = None
        last_err: str | None = None
        for mlp_name, mlp_mod in mlp_candidates:
            spec, last_err = _inspect_swiglu_mlp(layer_idx, mlp_name, mlp_mod, config)
            if spec is not None:
                break

        if spec is None:
            unsupported_layers.append({
                "layer": layer_idx,
                "kind": "non_swiglu_mlp",
                "reason": last_err or f"layer {layer_idx} is not a Dense SwiGLU MLP",
            })
        else:
            swiglu_specs.append(spec)

    reasons: list[str] = []
    if unsupported_layers:
        reasons.append(
            f"{len(unsupported_layers)}/{len(layers_map)} layer(s) are unsupported for DACE "
            f"(first: {unsupported_layers[0]['reason']})"
        )
    if hybrid_attn_layers and not allow_hybrid_attention:
        reasons.append(
            f"hybrid linear-attention/SSM layers detected at {hybrid_attn_layers}; "
            "DACE is unverified on hybrid linear-attention architectures "
            "(pass allow_hybrid_attention=True to opt in with explicit limitation warning)"
        )

    supported = len(reasons) == 0 and len(swiglu_specs) == len(layers_map)
    return {
        "supported": supported,
        "reason": "; ".join(reasons) if reasons else "all decoder layers validated as Dense SwiGLU MLPs",
        "num_layers": len(layers_map),
        "swiglu_layers": [s.to_dict() for s in swiglu_specs],
        "unsupported_layers": unsupported_layers,
        "moe_routed_layers": moe_routed_layers,
        "hybrid_linear_attention_layers": hybrid_attn_layers,
        "layer_specs": swiglu_specs,
    }


def discover_swiglu_layers(
    model: nn.Module,
    *,
    layer_fraction: float = DEFAULT_LAYER_FRACTION,
    layer_indices: Sequence[int] | None = None,
    allow_hybrid_attention: bool = False,
) -> tuple[list[SwiGLULayerSpec], dict[str, Any]]:
    """Validate Dense SwiGLU architecture and return selected layer specs for DACE search.

    Raises ``UnsupportedDACEArchitectureError`` on non-gated MLPs, MoE routed expert layers,
    non-SwiGLU activations, or (unless ``allow_hybrid_attention=True``) hybrid linear-attention.
    """
    if isinstance(layer_fraction, bool) or not math.isfinite(float(layer_fraction)) or not (0.0 < float(layer_fraction) <= 1.0):
        raise ValueError(f"layer_fraction must be in (0.0, 1.0], got {layer_fraction!r}")

    validation = validate_swiglu_architecture(model, allow_hybrid_attention=allow_hybrid_attention)
    public_validation = {k: v for k, v in validation.items() if k != "layer_specs"}
    if not validation["supported"]:
        raise UnsupportedDACEArchitectureError(
            f"DACE architecture validation failed: {validation['reason']}",
            details=public_validation,
        )

    all_specs: list[SwiGLULayerSpec] = list(validation["layer_specs"])
    by_idx = {s.layer: s for s in all_specs}
    num_layers = len(all_specs)

    if layer_indices is not None:
        selected_indices = sorted({int(i) for i in layer_indices})
        if not selected_indices:
            raise ValueError("layer_indices must be non-empty when provided")
        invalid = [i for i in selected_indices if i not in by_idx]
        if invalid:
            raise ValueError(f"layer_indices contains out-of-range layers {invalid} (valid: 0..{num_layers - 1})")
    else:
        n_selected = max(1, int(math.floor(num_layers * float(layer_fraction) + 1e-12)))
        selected_indices = [s.layer for s in all_specs[:n_selected]]

    selected_specs = [by_idx[i] for i in selected_indices]
    return selected_specs, public_validation


def _encode_text(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    """Encode ``text`` into a flat list of integer token IDs across HF and mock tokenizers."""
    if tokenizer is None:
        raise ValueError("tokenizer is required when ContrastPair does not provide pre-tokenized IDs")
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            ids = encode_fn(text, add_special_tokens=add_special_tokens)
        except TypeError:
            ids = encode_fn(text)
    else:
        try:
            out = tokenizer(text, add_special_tokens=add_special_tokens)
        except TypeError:
            out = tokenizer(text)
        ids = out["input_ids"] if isinstance(out, Mapping) else getattr(out, "input_ids", out)

    if isinstance(ids, torch.Tensor):
        ids = ids.detach().cpu().tolist()
    if isinstance(ids, Sequence) and ids and isinstance(ids[0], Sequence) and not isinstance(ids[0], (str, bytes)):
        ids = list(ids[0])
    return [int(t) for t in ids]


def _tokenize_pair(
    pair: ContrastPair,
    tokenizer: Any,
    *,
    max_response_tokens: int,
    item_index: int,
) -> tuple[list[int], list[int], list[int]]:
    """Resolve ``(prompt_ids, pos_ids, neg_ids)`` for one contrast pair."""
    if pair.prompt_ids is not None:
        prompt_ids = [int(t) for t in pair.prompt_ids]
    else:
        prompt_ids = _encode_text(tokenizer, pair.prompt, add_special_tokens=True)

    if pair.positive_ids is not None:
        pos_ids = [int(t) for t in pair.positive_ids]
    else:
        pos_ids = _encode_text(tokenizer, pair.positive_continuation, add_special_tokens=False)

    if pair.negative_ids is not None:
        neg_ids = [int(t) for t in pair.negative_ids]
    else:
        neg_ids = _encode_text(tokenizer, pair.negative_continuation, add_special_tokens=False)

    if not prompt_ids:
        raise ValueError(f"contrast pair {item_index} tokenized to an empty prompt")
    if not pos_ids:
        raise ValueError(f"contrast pair {item_index} tokenized to an empty positive continuation")
    if not neg_ids:
        raise ValueError(f"contrast pair {item_index} tokenized to an empty negative continuation")

    return prompt_ids, pos_ids[:max_response_tokens], neg_ids[:max_response_tokens]


def _extract_logits(output: Any) -> torch.Tensor:
    """Extract ``(batch, seq, vocab)`` logits tensor from a CausalLM forward output."""
    if isinstance(output, torch.Tensor):
        logits = output
    elif hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        logits = output.logits
    elif isinstance(output, Mapping) and isinstance(output.get("logits"), torch.Tensor):
        logits = output["logits"]
    elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        logits = output[0]
    else:
        raise TypeError(f"cannot extract logits tensor from model output of type {type(output).__name__}")
    if logits.dim() != 3:
        raise ValueError(f"expected 3D logits (batch, seq, vocab), got shape {tuple(logits.shape)}")
    return logits


def _continuation_log_prob(
    logits: torch.Tensor,
    prompt_len: int,
    cont_ids: torch.Tensor,
) -> torch.Tensor:
    """Summed teacher-forced log probability ``log P(y | x)`` over continuation tokens."""
    n_cont = int(cont_ids.shape[0])
    # Position (prompt_len - 1 + k) predicts continuation token k.
    pred_logits = logits[0, prompt_len - 1 : prompt_len - 1 + n_cont, :]
    if pred_logits.dtype not in (torch.float32, torch.float64):
        pred_logits = pred_logits.float()
    if pred_logits.shape[0] != n_cont:
        raise ValueError(
            f"logits sequence length {logits.shape[1]} too short for prompt_len={prompt_len} + cont_len={n_cont}"
        )
    log_probs = F.log_softmax(pred_logits, dim=-1)
    idx = torch.arange(n_cont, device=log_probs.device)
    return log_probs[idx, cont_ids.to(device=log_probs.device)].sum()


def _last_token_activation(x: torch.Tensor, module_name: str) -> torch.Tensor:
    """Extract the last token vector ``(d_inter,)`` on CPU float64 from a 2D or 3D activation tensor."""
    t = x.detach()
    if t.dim() == 3:
        if t.shape[0] != 1:
            raise ValueError(f"expected batch size 1 at {module_name}, got shape {tuple(t.shape)}")
        vec = t[0, -1, :]
    elif t.dim() == 2:
        vec = t[-1, :]
    else:
        raise ValueError(f"expected 2D or 3D SwiGLU activation at {module_name}, got shape {tuple(t.shape)}")
    return vec.to(device="cpu", dtype=torch.float64)


@torch.no_grad()
def _collect_last_prompt_activations(
    model: nn.Module,
    specs: Sequence[SwiGLULayerSpec],
    prompt_ids: Sequence[int],
    device: str | torch.device,
    fwd_kw: Mapping[str, Any],
) -> dict[int, torch.Tensor]:
    """Run one prompt forward pass and collect SwiGLU activations at the final prompt token."""
    captured: dict[int, list[torch.Tensor]] = {s.layer: [] for s in specs}

    def _make_hook(layer_idx: int, mod_name: str):
        def _hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError(f"DACE hook at {mod_name} received no input tensor")
            captured[layer_idx].append(_last_token_activation(args[0], mod_name))

        return _hook

    handles = [
        model.get_submodule(s.down_proj_name).register_forward_pre_hook(_make_hook(s.layer, s.down_proj_name))
        for s in specs
    ]
    try:
        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, **fwd_kw)
        except TypeError:
            model(input_ids, **fwd_kw)
    finally:
        for h in handles:
            h.remove()

    out: dict[int, torch.Tensor] = {}
    for s in specs:
        if not captured[s.layer]:
            raise RuntimeError(f"DACE SwiGLU module {s.down_proj_name} (layer {s.layer}) was not invoked in forward")
        if len(captured[s.layer]) != 1:
            raise RuntimeError(
                f"DACE SwiGLU module {s.down_proj_name} (layer {s.layer}) was invoked "
                f"{len(captured[s.layer])} times in one prompt forward; expected 1"
            )
        out[s.layer] = captured[s.layer][0]
    return out


def _candidate_log_prob_and_grads(
    model: nn.Module,
    specs: Sequence[SwiGLULayerSpec],
    prompt_ids: Sequence[int],
    cont_ids: Sequence[int],
    device: str | torch.device,
    fwd_kw: Mapping[str, Any],
) -> tuple[float, dict[int, torch.Tensor]]:
    """Compute ``log P(y | x)`` and summed gradients ``sum_t d log P / d a_l(t)`` in one backward pass.

    Injects zero leaf tensors ``delta_l`` (``requires_grad=True``) at each ``down_proj`` input
    and differentiates strictly with respect to ``delta_l`` via ``torch.autograd.grad``.
    Model weights may be frozen (``requires_grad=False``) and parameter ``.grad`` fields are
    never populated or modified.
    """
    captured_deltas: dict[int, list[torch.Tensor]] = {s.layer: [] for s in specs}

    def _make_hook(layer_idx: int, mod_name: str):
        def _hook(_mod: nn.Module, args: tuple[Any, ...]):
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError(f"DACE grad hook at {mod_name} received no input tensor")
            x = args[0]
            delta = torch.zeros_like(x, requires_grad=True)
            captured_deltas[layer_idx].append(delta)
            return (x + delta, *args[1:])

        return _hook

    handles = [
        model.get_submodule(s.down_proj_name).register_forward_pre_hook(_make_hook(s.layer, s.down_proj_name))
        for s in specs
    ]
    try:
        full_ids = list(prompt_ids) + list(cont_ids)
        with torch.inference_mode(False), torch.enable_grad():
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            cont_tensor = torch.tensor(list(cont_ids), dtype=torch.long, device=device)
            try:
                out = model(input_ids=input_ids, attention_mask=attention_mask, **fwd_kw)
            except TypeError:
                out = model(input_ids, **fwd_kw)
            logits = _extract_logits(out)
            log_p = _continuation_log_prob(logits, len(prompt_ids), cont_tensor)

            ordered_layers: list[int] = []
            delta_vars: list[torch.Tensor] = []
            for s in specs:
                if not captured_deltas[s.layer]:
                    raise RuntimeError(
                        f"DACE SwiGLU module {s.down_proj_name} (layer {s.layer}) was not invoked during grad pass"
                    )
                if len(captured_deltas[s.layer]) != 1:
                    raise RuntimeError(
                        f"DACE SwiGLU module {s.down_proj_name} (layer {s.layer}) was invoked "
                        f"{len(captured_deltas[s.layer])} times in one candidate forward; expected 1"
                    )
                ordered_layers.append(s.layer)
                delta_vars.append(captured_deltas[s.layer][0])

            grads = torch.autograd.grad(
                log_p,
                delta_vars,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
            log_p_val = float(log_p.detach().item())
            summed_grads: dict[int, torch.Tensor] = {}
            for layer_idx, delta_var, grad in zip(ordered_layers, delta_vars, grads):
                if grad is None:
                    summed_grads[layer_idx] = torch.zeros(delta_var.shape[-1], dtype=torch.float64)
                else:
                    g = grad.detach().to(device="cpu", dtype=torch.float64)
                    if g.dim() == 3:
                        summed_grads[layer_idx] = g.sum(dim=(0, 1))
                    elif g.dim() == 2:
                        summed_grads[layer_idx] = g.sum(dim=0)
                    else:
                        raise ValueError(f"unexpected gradient tensor shape {tuple(g.shape)} at layer {layer_idx}")
            return log_p_val, summed_grads
    finally:
        for h in handles:
            h.remove()


def diagnose_dace_side_effect_neurons(
    base_model: nn.Module,
    edited_model: nn.Module,
    pairs: Sequence[ContrastPair | Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    layer_fraction: float = DEFAULT_LAYER_FRACTION,
    layer_indices: Sequence[int] | None = None,
    max_response_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    positive_only: bool = True,
    allow_hybrid_attention: bool = False,
    base_device: str | torch.device | None = None,
    edited_device: str | torch.device | None = None,
) -> DACEReport:
    """Run DACE paired-model side-effect neuron attribution on ``(M_0, M_edit)``.

    Args:
        base_model: Unedited reference model ``M_0``.
        edited_model: Edited (or healed) model ``M_edit``.
        pairs: Sequence of ``ContrastPair`` (or mapping) items containing prompt plus
            labeled ``(+/-)`` continuations (typically 15-40 items).
        tokenizer: Tokenizer used when pairs supply text instead of pre-tokenized IDs.
        layer_fraction: Leading fraction of decoder layers to search (DACE default ``2/3``).
        layer_indices: Optional explicit layer indices overriding ``layer_fraction``.
        max_response_tokens: Maximum continuation tokens scored per candidate (default ``32``).
        top_k: Maximum number of top-ranked side-effect neurons returned (default ``90``).
        positive_only: If ``True`` (default), return only neurons with ``S_j > 0`` (up to ``top_k``).
        allow_hybrid_attention: If ``True``, permit hybrid linear-attention models with a
            recorded limitation warning; otherwise fail closed.
        base_device: Optional device override for ``base_model`` inputs.
        edited_device: Optional device override for ``edited_model`` inputs.

    Returns:
        ``DACEReport`` containing ranked top-K neurons, Eq. 1-5 scores, architecture
        validation provenance, and Eq. 6 design-boundary warnings.
    """
    if isinstance(max_response_tokens, bool) or int(max_response_tokens) < 1:
        raise ValueError(f"max_response_tokens must be >= 1, got {max_response_tokens!r}")
    if isinstance(top_k, bool) or int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    max_response_tokens = int(max_response_tokens)
    top_k = int(top_k)

    parsed_pairs = [ContrastPair.from_any(p) for p in pairs]
    if not parsed_pairs:
        raise ValueError("pairs must be non-empty; DACE requires explicit labeled (+/-) contrast pairs")

    base_specs, base_val = discover_swiglu_layers(
        base_model,
        layer_fraction=layer_fraction,
        layer_indices=layer_indices,
        allow_hybrid_attention=allow_hybrid_attention,
    )
    edit_specs, edit_val = discover_swiglu_layers(
        edited_model,
        layer_fraction=layer_fraction,
        layer_indices=layer_indices,
        allow_hybrid_attention=allow_hybrid_attention,
    )

    if base_val["num_layers"] != edit_val["num_layers"]:
        raise ValueError(
            f"base_model ({base_val['num_layers']} layers) and edited_model ({edit_val['num_layers']} layers) "
            "must have matching decoder layer counts"
        )
    if len(base_specs) != len(edit_specs):
        raise ValueError("base_model and edited_model selected different numbers of SwiGLU layers")
    for b_spec, e_spec in zip(base_specs, edit_specs):
        if b_spec.layer != e_spec.layer or b_spec.intermediate_size != e_spec.intermediate_size:
            raise ValueError(
                f"SwiGLU mismatch between base_model ({b_spec}) and edited_model ({e_spec})"
            )

    tokenized = [
        _tokenize_pair(p, tokenizer, max_response_tokens=max_response_tokens, item_index=i)
        for i, p in enumerate(parsed_pairs)
    ]

    b_dev = base_device if base_device is not None else real_device(base_model)
    e_dev = edited_device if edited_device is not None else real_device(edited_model)
    b_fwd_kw = forward_no_cache_kwargs(base_model, keep_last_logit=False)
    e_fwd_kw = forward_no_cache_kwargs(edited_model, keep_last_logit=False)

    n_items = len(tokenized)
    sum_t: dict[int, torch.Tensor] = {s.layer: torch.zeros(s.intermediate_size, dtype=torch.float64) for s in edit_specs}
    pos_count: dict[int, torch.Tensor] = {s.layer: torch.zeros(s.intermediate_size, dtype=torch.float64) for s in edit_specs}
    sum_delta: dict[int, torch.Tensor] = {s.layer: torch.zeros(s.intermediate_size, dtype=torch.float64) for s in edit_specs}
    sum_grad: dict[int, torch.Tensor] = {s.layer: torch.zeros(s.intermediate_size, dtype=torch.float64) for s in edit_specs}
    per_item_margins: list[float] = []

    base_was_training = bool(base_model.training)
    edit_was_training = bool(edited_model.training)
    base_model.eval()
    edited_model.eval()
    try:
        for prompt_ids, pos_ids, neg_ids in tokenized:
            # Eq. 1: activation shift at last prompt token.
            act_base = _collect_last_prompt_activations(base_model, base_specs, prompt_ids, b_dev, b_fwd_kw)
            act_edit = _collect_last_prompt_activations(edited_model, edit_specs, prompt_ids, e_dev, e_fwd_kw)

            # Eq. 2: behavioral margin and gradient sum (1 backward per candidate).
            log_p_pos, grad_pos = _candidate_log_prob_and_grads(
                edited_model, edit_specs, prompt_ids, pos_ids, e_dev, e_fwd_kw
            )
            log_p_neg, grad_neg = _candidate_log_prob_and_grads(
                edited_model, edit_specs, prompt_ids, neg_ids, e_dev, e_fwd_kw
            )
            margin_i = log_p_pos - log_p_neg
            per_item_margins.append(margin_i)

            # Eq. 3 & Eq. 4 accumulation.
            for s in edit_specs:
                layer = s.layer
                delta_i = act_edit[layer] - act_base[layer]
                grad_i = grad_pos[layer] - grad_neg[layer]
                t_i = delta_i * grad_i
                sum_delta[layer] += delta_i
                sum_grad[layer] += grad_i
                sum_t[layer] += t_i
                pos_count[layer] += (t_i > 0.0).to(torch.float64)
    finally:
        base_model.train(base_was_training)
        edited_model.train(edit_was_training)

    # Eq. 4 & Eq. 5: mean attribution, consistency, and final DACE score S_j = max(T_bar_j, 0) * c_j^2.
    scores_by_layer: dict[int, torch.Tensor] = {}
    mean_attr_by_layer: dict[int, torch.Tensor] = {}
    consistency_by_layer: dict[int, torch.Tensor] = {}
    mean_delta_by_layer: dict[int, torch.Tensor] = {}
    mean_grad_by_layer: dict[int, torch.Tensor] = {}

    candidates: list[tuple[float, float, float, int, int, str, float, float]] = []
    positive_score_count = 0
    for s in edit_specs:
        layer = s.layer
        t_bar = sum_t[layer] / float(n_items)
        c = pos_count[layer] / float(n_items)
        score = torch.clamp_min(t_bar, 0.0) * (c * c)
        m_delta = sum_delta[layer] / float(n_items)
        m_grad = sum_grad[layer] / float(n_items)

        scores_by_layer[layer] = score
        mean_attr_by_layer[layer] = t_bar
        consistency_by_layer[layer] = c
        mean_delta_by_layer[layer] = m_delta
        mean_grad_by_layer[layer] = m_grad

        positive_score_count += int((score > 0.0).sum().item())
        for j in range(s.intermediate_size):
            sc = float(score[j].item())
            if positive_only and sc <= 0.0:
                continue
            candidates.append((
                sc,
                float(t_bar[j].item()),
                float(c[j].item()),
                layer,
                j,
                s.down_proj_name,
                float(m_delta[j].item()),
                float(m_grad[j].item()),
            ))

    # Deterministic descending sort by (score, mean_attribution, consistency), ascending (layer, neuron_index).
    candidates.sort(key=lambda row: (-row[0], -row[1], -row[2], row[3], row[4]))
    top_rows = candidates[:top_k]
    top_neurons = [
        DACENeuronScore(
            rank=rank_idx,
            layer=layer,
            neuron_index=j,
            module_name=mod_name,
            score=sc,
            mean_attribution=tb,
            consistency=cj,
            consistency_squared=cj * cj,
            mean_delta=md,
            mean_grad=mg,
        )
        for rank_idx, (sc, tb, cj, layer, j, mod_name, md, mg) in enumerate(top_rows, start=1)
    ]

    total_model_neurons = sum(int(entry["intermediate_size"]) for entry in edit_val["swiglu_layers"])
    searched_neurons = sum(s.intermediate_size for s in edit_specs)
    pair_advisory: str | None = None
    if n_items < RECOMMENDED_MIN_PAIRS or n_items > RECOMMENDED_MAX_PAIRS:
        pair_advisory = (
            f"DACE typically uses {RECOMMENDED_MIN_PAIRS}-{RECOMMENDED_MAX_PAIRS} labeled contrast pairs; "
            f"received N={n_items}"
        )

    limitations: list[str] = [
        DACE_DESIGN_BOUNDARY["contrast_pair_requirement_warning"],
        DACE_DESIGN_BOUNDARY["architecture_scope_warning"],
    ]
    if edit_val["hybrid_linear_attention_layers"]:
        limitations.append(
            "Model contains hybrid linear-attention/SSM layers at indices "
            f"{edit_val['hybrid_linear_attention_layers']}; DACE attribution on hybrid linear-attention "
            "models is unverified."
        )

    return DACEReport(
        num_pairs=n_items,
        pair_count_advisory=pair_advisory,
        num_total_layers=int(edit_val["num_layers"]),
        layer_fraction=float(layer_fraction),
        searched_layers=[s.layer for s in edit_specs],
        total_model_swiglu_neurons=total_model_neurons,
        searched_swiglu_neurons=searched_neurons,
        top_k_requested=top_k,
        positive_score_count=positive_score_count,
        max_response_tokens=max_response_tokens,
        mean_behavioral_margin=float(sum(per_item_margins) / float(n_items)),
        per_item_margins=per_item_margins,
        top_neurons=top_neurons,
        architecture_validation=edit_val,
        limitations=limitations,
        scores_by_layer=scores_by_layer,
        mean_attribution_by_layer=mean_attr_by_layer,
        consistency_by_layer=consistency_by_layer,
        mean_delta_by_layer=mean_delta_by_layer,
        mean_grad_by_layer=mean_grad_by_layer,
    )


@dataclass
class DACEInterventionState:
    """Live telemetry and design-boundary record for an active Eq. 6 verification hook."""

    lam: float
    max_intervention_steps: int
    prompt_length: int | None
    num_neurons: int
    layers_hooked: list[int]
    calls_by_layer: dict[int, int] = field(default_factory=dict)
    applied_by_layer: dict[int, int] = field(default_factory=dict)
    skipped_by_layer: dict[int, int] = field(default_factory=dict)
    design_boundary: dict[str, Any] = field(default_factory=lambda: dict(DACE_DESIGN_BOUNDARY))

    def reset(self) -> None:
        """Reset per-layer step counters before evaluating a new prompt/continuation."""
        for layer in list(self.calls_by_layer):
            self.calls_by_layer[layer] = 0
            self.applied_by_layer[layer] = 0
            self.skipped_by_layer[layer] = 0

    @property
    def steps_applied(self) -> int:
        return max(self.applied_by_layer.values(), default=0)

    @property
    def steps_skipped(self) -> int:
        return max(self.skipped_by_layer.values(), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lam": self.lam,
            "max_intervention_steps": self.max_intervention_steps,
            "prompt_length": self.prompt_length,
            "num_neurons": self.num_neurons,
            "layers_hooked": list(self.layers_hooked),
            "steps_applied": self.steps_applied,
            "steps_skipped": self.steps_skipped,
            "design_boundary": dict(self.design_boundary),
        }


def _normalize_neuron_entries(
    model: nn.Module,
    neurons: Sequence[DACENeuronScore | Mapping[str, Any]],
    *,
    allow_hybrid_attention: bool = False,
) -> dict[int, tuple[str, list[int], list[float]]]:
    """Group and validate selected neurons by layer as ``{layer: (down_proj_name, indices, mean_deltas)}``."""
    all_specs, _ = discover_swiglu_layers(
        model,
        layer_fraction=1.0,
        allow_hybrid_attention=allow_hybrid_attention,
    )
    spec_by_layer = {s.layer: s for s in all_specs}

    grouped: dict[int, tuple[str, list[int], list[float]]] = {}
    seen: set[tuple[int, int]] = set()
    for item in neurons:
        if isinstance(item, DACENeuronScore):
            layer = int(item.layer)
            j = int(item.neuron_index)
            delta = float(item.mean_delta)
            mod_name = item.module_name
        elif isinstance(item, Mapping):
            layer = int(item["layer"])
            j = int(item["neuron_index"])
            delta = float(item["mean_delta"])
            mod_name = str(item.get("module_name") or "")
        else:
            raise TypeError(f"neuron entry must be DACENeuronScore or Mapping, got {type(item).__name__}")

        if layer not in spec_by_layer:
            raise ValueError(f"neuron layer {layer} is outside model's SwiGLU layers {sorted(spec_by_layer)}")
        spec = spec_by_layer[layer]
        if j < 0 or j >= spec.intermediate_size:
            raise ValueError(
                f"neuron_index {j} at layer {layer} is out of bounds for intermediate_size={spec.intermediate_size}"
            )
        if not math.isfinite(delta):
            raise ValueError(f"mean_delta at layer {layer}, neuron {j} must be finite, got {delta!r}")
        if (layer, j) in seen:
            raise ValueError(f"duplicate neuron specification at layer={layer}, neuron_index={j}")
        seen.add((layer, j))

        resolved_mod = mod_name if (mod_name and _has_submodule(model, mod_name)) else spec.down_proj_name
        if layer not in grouped:
            grouped[layer] = (resolved_mod, [], [])
        grouped[layer][1].append(j)
        grouped[layer][2].append(delta)

    return dict(sorted(grouped.items()))


def _has_submodule(model: nn.Module, path: str) -> bool:
    try:
        model.get_submodule(path)
        return True
    except AttributeError:
        return False


@contextmanager
def dace_activation_intervention(
    model: nn.Module,
    neurons: Sequence[DACENeuronScore | Mapping[str, Any]],
    *,
    lam: float = -1.0,
    max_intervention_steps: int = DEFAULT_MAX_INTERVENTION_STEPS,
    prompt_length: int | None = None,
    allow_hybrid_attention: bool = False,
):
    """Scoped context manager applying DACE Eq. 6 (``a_j(t) <- a_j(t) + lam * D_j``).

    Strictly limited to the first ``max_intervention_steps`` (default ``32``) forward/generation
    steps (and, when ``prompt_length`` is given on a full-sequence forward, strictly to positions
    ``< prompt_length + max_intervention_steps``). All hooks are unconditionally removed on exit.

    **Design boundary**: Inference-time causal verification ONLY — NOT a permanent weight edit.
    Strong inversion can degrade coherence (64.8% -> 60.8% in Li et al., 2026).
    """
    if isinstance(lam, bool) or not math.isfinite(float(lam)):
        raise ValueError(f"lam must be a finite float, got {lam!r}")
    if isinstance(max_intervention_steps, bool) or int(max_intervention_steps) < 1:
        raise ValueError(f"max_intervention_steps must be >= 1, got {max_intervention_steps!r}")
    if prompt_length is not None and (isinstance(prompt_length, bool) or int(prompt_length) < 0):
        raise ValueError(f"prompt_length must be >= 0 when provided, got {prompt_length!r}")

    lam_f = float(lam)
    max_steps = int(max_intervention_steps)
    p_len = int(prompt_length) if prompt_length is not None else None
    grouped = _normalize_neuron_entries(model, neurons, allow_hybrid_attention=allow_hybrid_attention)

    layers = list(grouped.keys())
    state = DACEInterventionState(
        lam=lam_f,
        max_intervention_steps=max_steps,
        prompt_length=p_len,
        num_neurons=sum(len(entry[1]) for entry in grouped.values()),
        layers_hooked=layers,
        calls_by_layer={layer: 0 for layer in layers},
        applied_by_layer={layer: 0 for layer in layers},
        skipped_by_layer={layer: 0 for layer in layers},
    )

    handles = []
    try:
        for layer, (mod_name, indices, deltas) in grouped.items():
            idx_cpu = torch.tensor(indices, dtype=torch.long)
            shift_cpu = torch.tensor(deltas, dtype=torch.float64) * lam_f

            def _make_hook(layer_idx: int, idx_ref: torch.Tensor, shift_ref: torch.Tensor):
                def _hook(_mod: nn.Module, args: tuple[Any, ...]):
                    if not args or not isinstance(args[0], torch.Tensor):
                        return args
                    step = state.calls_by_layer[layer_idx]
                    state.calls_by_layer[layer_idx] = step + 1
                    if step >= max_steps:
                        state.skipped_by_layer[layer_idx] += 1
                        return args

                    x = args[0]
                    x_out = x.clone()
                    idx_dev = idx_ref.to(device=x_out.device)
                    shift_dev = shift_ref.to(device=x_out.device, dtype=x_out.dtype)

                    eff_prompt_len = state.prompt_length
                    # In causal teacher-forcing, positions 0 .. prompt_len + max_steps - 2 produce the
                    # next-token logits for the first `max_steps` generated tokens (matching KV-cached decode).
                    if eff_prompt_len is not None:
                        limit = max(0, eff_prompt_len + max_steps - 1)
                        if x_out.dim() == 3 and x_out.shape[1] > limit:
                            x_out[:, :limit, idx_dev] = x_out[:, :limit, idx_dev] + shift_dev
                        elif x_out.dim() == 2 and x_out.shape[0] > limit:
                            x_out[:limit, idx_dev] = x_out[:limit, idx_dev] + shift_dev
                        else:
                            x_out[..., idx_dev] = x_out[..., idx_dev] + shift_dev
                    else:
                        x_out[..., idx_dev] = x_out[..., idx_dev] + shift_dev

                    state.applied_by_layer[layer_idx] += 1
                    return (x_out, *args[1:])

                return _hook

            handles.append(
                model.get_submodule(mod_name).register_forward_pre_hook(
                    _make_hook(layer, idx_cpu, shift_cpu)
                )
            )
        yield state
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def _score_pair_margins(
    model: nn.Module,
    tokenized_pairs: Sequence[tuple[list[int], list[int], list[int]]],
    device: str | torch.device,
    fwd_kw: Mapping[str, Any],
    *,
    hook_state: DACEInterventionState | None = None,
) -> list[float]:
    """Compute per-item behavioral margins ``log P(y^+ | x) - log P(y^- | x)`` under ``no_grad``."""
    margins: list[float] = []
    for prompt_ids, pos_ids, neg_ids in tokenized_pairs:
        if hook_state is not None:
            hook_state.reset()
            hook_state.prompt_length = len(prompt_ids)
        seq_pos = torch.tensor([list(prompt_ids) + list(pos_ids)], dtype=torch.long, device=device)
        mask_pos = torch.ones_like(seq_pos)
        try:
            out_pos = model(input_ids=seq_pos, attention_mask=mask_pos, **fwd_kw)
        except TypeError:
            out_pos = model(seq_pos, **fwd_kw)
        lp_pos = float(
            _continuation_log_prob(
                _extract_logits(out_pos),
                len(prompt_ids),
                torch.tensor(list(pos_ids), dtype=torch.long, device=device),
            ).item()
        )

        if hook_state is not None:
            hook_state.reset()
            hook_state.prompt_length = len(prompt_ids)
        seq_neg = torch.tensor([list(prompt_ids) + list(neg_ids)], dtype=torch.long, device=device)
        mask_neg = torch.ones_like(seq_neg)
        try:
            out_neg = model(input_ids=seq_neg, attention_mask=mask_neg, **fwd_kw)
        except TypeError:
            out_neg = model(seq_neg, **fwd_kw)
        lp_neg = float(
            _continuation_log_prob(
                _extract_logits(out_neg),
                len(prompt_ids),
                torch.tensor(list(neg_ids), dtype=torch.long, device=device),
            ).item()
        )
        margins.append(lp_pos - lp_neg)
    return margins


def verify_dace_causal_effect(
    model: nn.Module,
    pairs: Sequence[ContrastPair | Mapping[str, Any]],
    neurons: Sequence[DACENeuronScore | Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    lam: float = -1.0,
    max_response_tokens: int = DEFAULT_MAX_RESPONSE_TOKENS,
    max_intervention_steps: int = DEFAULT_MAX_INTERVENTION_STEPS,
    allow_hybrid_attention: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Verify causal effect of selected DACE neurons using Eq. 6 inference-time intervention.

    Measures baseline behavioral margins without hooks, applies Eq. 6 (``a_j <- a_j + lam * D_j``)
    strictly within the scoped context manager, verifies restoration after exit, and returns a
    JSON-serializable verification summary carrying explicit design-boundary provenance.
    """
    if isinstance(max_response_tokens, bool) or int(max_response_tokens) < 1:
        raise ValueError(f"max_response_tokens must be >= 1, got {max_response_tokens!r}")
    parsed = [ContrastPair.from_any(p) for p in pairs]
    if not parsed:
        raise ValueError("pairs must be non-empty")

    tokenized = [
        _tokenize_pair(p, tokenizer, max_response_tokens=int(max_response_tokens), item_index=i)
        for i, p in enumerate(parsed)
    ]
    dev = device if device is not None else real_device(model)
    fwd_kw = forward_no_cache_kwargs(model, keep_last_logit=False)

    was_training = bool(model.training)
    model.eval()
    try:
        baseline_margins = _score_pair_margins(model, tokenized, dev, fwd_kw)
        with dace_activation_intervention(
            model,
            neurons,
            lam=lam,
            max_intervention_steps=max_intervention_steps,
            allow_hybrid_attention=allow_hybrid_attention,
        ) as state:
            intervened_margins = _score_pair_margins(model, tokenized, dev, fwd_kw, hook_state=state)
            hook_summary = state.to_dict()
        post_exit_margins = _score_pair_margins(model, tokenized, dev, fwd_kw)
    finally:
        model.train(was_training)

    n = float(len(tokenized))
    base_mean = float(sum(baseline_margins) / n)
    int_mean = float(sum(intervened_margins) / n)
    post_mean = float(sum(post_exit_margins) / n)
    max_restore_diff = max(abs(a - b) for a, b in zip(baseline_margins, post_exit_margins))

    return {
        "schema": "dace_causal_verification_v1",
        "num_pairs": len(tokenized),
        "lam": float(lam),
        "max_response_tokens": int(max_response_tokens),
        "max_intervention_steps": int(max_intervention_steps),
        "baseline_mean_margin": base_mean,
        "intervened_mean_margin": int_mean,
        "margin_delta": int_mean - base_mean,
        "post_exit_mean_margin": post_mean,
        "cleanly_restored": max_restore_diff <= 1e-6,
        "max_post_exit_restore_diff": max_restore_diff,
        "per_item_baseline_margins": baseline_margins,
        "per_item_intervened_margins": intervened_margins,
        "hook": hook_summary,
        "design_boundary": dict(DACE_DESIGN_BOUNDARY),
    }
