"""DACE paired-model side-effect neuron diagnostics and Eq. 6 causal verification (issue #1419).

Implements DACE (Li et al., 2026, *Towards Scalable Discovery and Explanation of Sparse Neurons
that Shape Model Behavior*, arXiv:2612.31979) for paired base/edited models ``(M_0, M_edit)``
with Dense SwiGLU MLPs:

- **Eq. 1 (Activation shift at last prompt token)**:
  ``delta_j^(i) = a_j^edit(x_i, last_prompt_tok) - a_j^0(x_i, last_prompt_tok)``
- **Eq. 2 (Behavioral margin & summed gradient over prompt + first ``max_response_tokens``)**:
  Each candidate continuation ``y`` is scored by its **mean token log-probability** under
  ``M_edit`` (excluding EOS token(s)):
  ``s(x_i, y) = (1 / |y_non_eos|) * sum_{k in y_non_eos} log P_edit(y_k | x_i, y_{<k})``
  ``Delta_margin^(i) = mean_{y^+ in Y_i^+} s(x_i, y^+) - mean_{y^- in Y_i^-} s(x_i, y^-)``
  ``g_j^(i) = mean_{y^+} sum_{t in W_q(x_i, y^+)} d s(x_i, y^+) / d a_j^edit(t)
            - mean_{y^-} sum_{t in W_q(x_i, y^-)} d s(x_i, y^-) / d a_j^edit(t)``
  where ``W_q`` covers the prompt plus the first ``max_response_tokens`` (default ``32``)
  continuation tokens, computed via one backward pass per continuation candidate (without
  accumulating parameter gradients).
- **Eq. 3 (Per-item first-order Taylor attribution)**:
  ``T_j^(i) = delta_j^(i) * g_j^(i)``
- **Eq. 4 (Mean attribution & positive directional consistency)**:
  ``T_bar_j = (1 / N) * sum_i T_j^(i)``
  ``c_j = (1 / N) * sum_i I[T_j^(i) > 0]``
- **Eq. 5 (Final DACE score)**:
  ``S_j = max(T_bar_j, 0) * c_j^2``
- **Eq. 6 (Inference-time causal verification hook ONLY)**:
  ``a_j(t) <- a_j(t) + lam * D_j`` where ``D_j = mean_i delta_j^(i)`` (paper default
  ``lam = +/-2.0``), strictly limited to prefill plus the first ``max_intervention_steps = 32``
  decoding steps.

Design boundary:
- Eq. 6 is an **inference-time diagnostic / causal verification hook**, NOT a permanent
  weight-space edit. Strong inversion can degrade coherence (64.8% -> 60.8% in Li et al., 2026).
- DACE requires explicit labeled ``(+/-)`` contrast pairs and cannot auto-discover unknown
  side effects.
- DACE is validated only on Dense SwiGLU MLPs (strict SiLU/Swish allowlist). Non-gated MLPs,
  GeGLU/ReGLU/Mish/etc. MLPs, MoE routed expert layers, and (by default) hybrid
  linear-attention/conv/SSM layers are explicitly rejected.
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

from ..edit.weights import _decoder_layer_number, classify_expert, router_side_word, text_decoder_layers
from ..extract.residuals import forward_no_cache_kwargs
from ..provenance import real_device

DEFAULT_LAYER_FRACTION = 2.0 / 3.0
DEFAULT_MAX_RESPONSE_TOKENS = 32
DEFAULT_MAX_INTERVENTION_STEPS = 32
DEFAULT_TOP_K = 90
DACE_PAPER_DEFAULT_LAMBDA = -2.0
PAPER_SPARSITY_REFERENCE_FRACTION = 0.0003  # <= 0.03% of total SwiGLU neurons in Li et al. (2026)
RECOMMENDED_MIN_PAIRS = 15
RECOMMENDED_MAX_PAIRS = 40


def build_dace_design_boundary(*, max_intervention_steps: int = DEFAULT_MAX_INTERVENTION_STEPS) -> dict[str, Any]:
    """Return structured design-boundary provenance matching the active intervention window."""
    steps = int(max_intervention_steps)
    return {
        "method": "DACE (Li et al., 2026, arXiv:2612.31979)",
        "inference_time_diagnostic_only": True,
        "permanent_weight_edit": False,
        "eq6_max_intervention_steps": steps,
        "eq6_paper_default_max_intervention_steps": DEFAULT_MAX_INTERVENTION_STEPS,
        "coherence_degradation_warning": (
            f"DACE Eq. 6 applies an inference-time activation shift restricted to prefill and the "
            f"first {steps} decoding steps (paper default: {DEFAULT_MAX_INTERVENTION_STEPS}) and is "
            "NOT a permanent weight edit. Strong inversion degrades coherence (reported 64.8% -> 60.8% "
            "in Li et al., 2026); use strictly for side-effect diagnosis and causal verification."
        ),
        "contrast_pair_requirement_warning": (
            "DACE requires explicit labeled (+/-) contrast continuation pairs and cannot "
            "automatically discover unknown or unlabeled side effects."
        ),
        "architecture_scope_warning": (
            "DACE was validated only on Dense SwiGLU architectures (4 models in Li et al., 2026). "
            "Non-gated MLPs, GeGLU/ReGLU/other activations, MoE routed experts, hybrid "
            "linear-attention/conv/SSM layers, and permanent weight-space conversion are unverified."
        ),
    }


DACE_DESIGN_BOUNDARY: dict[str, Any] = build_dace_design_boundary()

DACE_EQUATIONS: dict[str, str] = {
    "eq1_delta": "delta_j^(i) = a_j^edit(x_i, last_prompt_tok) - a_j^0(x_i, last_prompt_tok)",
    "eq2_margin": (
        "s(x_i, y) = mean_{k in y_non_eos} log P_edit(y_k | x_i, y_{<k}); "
        "Delta_margin^(i) = mean_{y^+} s(x_i, y^+) - mean_{y^-} s(x_i, y^-)"
    ),
    "eq2_grad": "g_j^(i) = sum_{t in prompt + first 32 response toks} d Delta_margin^(i) / d a_j^edit(t)",
    "eq3_attribution": "T_j^(i) = delta_j^(i) * g_j^(i)",
    "eq4_consistency": "T_bar_j = mean_i(T_j^(i)); c_j = (1 / N) * sum_i I[T_j^(i) > 0]",
    "eq5_score": "S_j = max(T_bar_j, 0) * c_j^2",
    "eq6_causal_hook": (
        "a_j(t) <- a_j(t) + lambda * D_j for prefill + first 32 decoding steps only, "
        "D_j = mean_i(delta_j^(i)), paper default lambda = +/-2.0"
    ),
}

# Hybrid non-standard-attention token mixer markers (linear attention, SSM, Mamba, LFM2 conv, etc.).
_HYBRID_LAYER_MARKERS = (
    "linear_attn",
    "linear_attention",
    "mamba",
    "ssm",
    "gated_delta",
    "delta_net",
    "rwkv",
    "hyena",
    "gla",
    "short_conv",
    "causal_conv",
    "conv_mixer",
    "conv_block",
)
_HYBRID_LEAF_NAMES = frozenset({"conv", "conv1d", "short_conv", "causal_conv", "mamba", "ssm", "linear_attn"})
_STANDARD_ATTENTION_LAYER_TYPES = frozenset({
    "full_attention",
    "sliding_attention",
    "sliding_window",
    "attention",
    "self_attention",
    "local_attention",
    "global_attention",
})

# Strict allowlist for Dense SwiGLU (SiLU / Swish) activations — rejects GeGLU (GELUTanh, GELU),
# AccurateGELU, ClippedGELU, ReLU, Mish, XIELU, Linear, etc.
_SWIGLU_ACT_CLASS_NAMES = frozenset({
    "silu",
    "siluactivation",
    "swish",
    "swishactivation",
    "pytorchsilu",
})
_SWIGLU_CONFIG_ACTS = frozenset({"silu", "swish", "swiglu"})


class UnsupportedDACEArchitectureError(ValueError):
    """Raised when a model is outside DACE's validated Dense SwiGLU architecture scope."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = dict(details) if details is not None else {}


@dataclass(frozen=True)
class ContrastPair:
    """One labeled ``(+/-)`` contrast item for DACE attribution.

    Supports either single continuations (``positive_continuation``, ``negative_continuation``)
    or multiple candidate continuations per side (``positive_continuations``,
    ``negative_continuations``), as well as pre-tokenized ID sequences (``prompt_ids``,
    ``positive_ids`` / ``positive_ids_list``, ``negative_ids`` / ``negative_ids_list``).
    """

    prompt: str = ""
    positive_continuation: str = ""
    negative_continuation: str = ""
    positive_continuations: tuple[str, ...] | None = None
    negative_continuations: tuple[str, ...] | None = None
    prompt_ids: tuple[int, ...] | None = None
    positive_ids: tuple[int, ...] | None = None
    negative_ids: tuple[int, ...] | None = None
    positive_ids_list: tuple[tuple[int, ...], ...] | None = None
    negative_ids_list: tuple[tuple[int, ...], ...] | None = None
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
        pos_ids_list = item.get("positive_ids_list")
        neg_ids_list = item.get("negative_ids_list")
        pos_list = item.get("positive_continuations", item.get("positives"))
        neg_list = item.get("negative_continuations", item.get("negatives"))
        pos_text = item.get("positive_continuation", item.get("positive", ""))
        neg_text = item.get("negative_continuation", item.get("negative", ""))
        return cls(
            prompt=str(item.get("prompt", "")),
            positive_continuation=str(pos_text),
            negative_continuation=str(neg_text),
            positive_continuations=tuple(str(x) for x in pos_list) if pos_list is not None else None,
            negative_continuations=tuple(str(x) for x in neg_list) if neg_list is not None else None,
            prompt_ids=tuple(int(t) for t in p_ids) if p_ids is not None else None,
            positive_ids=tuple(int(t) for t in pos_ids) if pos_ids is not None else None,
            negative_ids=tuple(int(t) for t in neg_ids) if neg_ids is not None else None,
            positive_ids_list=(
                tuple(tuple(int(t) for t in seq) for seq in pos_ids_list) if pos_ids_list is not None else None
            ),
            negative_ids_list=(
                tuple(tuple(int(t) for t in seq) for seq in neg_ids_list) if neg_ids_list is not None else None
            ),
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
    activation_name: str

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
    layer_selection_mode: str
    layer_fraction: float | None
    searched_layers: list[int]
    total_model_swiglu_neurons: int
    searched_swiglu_neurons: int
    top_k_requested: int
    positive_score_count: int
    max_response_tokens: int
    excluded_eos_token_ids: list[int]
    mean_behavioral_margin: float
    per_item_margins: list[float]
    top_neurons: list[DACENeuronScore]
    architecture_validation: dict[str, Any]
    limitations: list[str] = field(default_factory=list)
    design_boundary: dict[str, Any] = field(default_factory=build_dace_design_boundary)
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
            "layer_selection_mode": self.layer_selection_mode,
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
            "excluded_eos_token_ids": list(self.excluded_eos_token_ids),
            "mean_behavioral_margin": self.mean_behavioral_margin,
            "per_item_margins": list(self.per_item_margins),
            "equations": dict(DACE_EQUATIONS),
            "architecture_validation": dict(self.architecture_validation),
            "limitations": list(self.limitations),
            "design_boundary": dict(self.design_boundary),
            "top_neurons": [n.to_dict() for n in self.top_neurons],
        }


def record_dace_report_to_manifest(
    manifest: dict[str, Any],
    report: DACEReport | Mapping[str, Any],
    *,
    name: str = "dace_side_effect_diagnostics",
    verification: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist a DACE diagnostic report (and optional Eq. 6 verification) into ``manifest``."""
    payload = report.to_dict() if isinstance(report, DACEReport) else dict(report)
    if verification is not None:
        payload["causal_verification"] = dict(verification)
    diagnostics = manifest.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = {}
        manifest["diagnostics"] = diagnostics
    diagnostics[str(name)] = payload
    return payload


_NON_TEXT_MODALITY_PARTS = frozenset({
    "visual",
    "vision",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "image_encoder",
    "multi_modal_projector",
    "mm_projector",
    "projector",
    "audio_tower",
    "audio_model",
    "audio_encoder",
    "audio",
    "encoder",
    "mtp",
})


def _is_non_text_module_path(name: str) -> bool:
    """Whether ``name`` belongs to a vision/audio/encoder/projector/MTP subtree outside the text decoder (#1516)."""
    for part in name.split("."):
        low = part.lower()
        if low in _NON_TEXT_MODALITY_PARTS or any(
            tok in low for tok in ("vision", "visual", "audio", "projector", "encoder", "multimodal", "multi_modal")
        ):
            return True
    return False


def _config_and_text_configs(config: Any) -> list[Any]:
    """Return root ``config`` followed by any nested text config via ``get_text_config()`` or ``text_config``."""
    if config is None:
        return []
    configs: list[Any] = [config]
    get_text = getattr(config, "get_text_config", None)
    if callable(get_text):
        try:
            text_cfg = get_text()
            if text_cfg is not None and not any(c is text_cfg for c in configs):
                configs.append(text_cfg)
        except Exception:  # noqa: BLE001
            pass
    text_attr = config.get("text_config") if isinstance(config, Mapping) else getattr(config, "text_config", None)
    if text_attr is not None and not any(c is text_attr for c in configs):
        configs.append(text_attr)
    return configs


def _read_config_activation_fields(config: Any) -> list[tuple[str, str]]:
    """Read both ``hidden_act`` and ``hidden_activation`` across root and text configs."""
    configs = _config_and_text_configs(config)
    if not configs:
        return []

    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for cfg in configs:
        for key in ("hidden_activation", "hidden_act"):
            raw = cfg.get(key) if isinstance(cfg, Mapping) else getattr(cfg, key, None)
            if isinstance(raw, str) and raw.strip():
                norm = raw.strip().lower()
                pair = (key, norm)
                if pair not in seen:
                    seen.add(pair)
                    found.append(pair)
    return found


def _validate_swiglu_activation(module: nn.Module, config: Any) -> tuple[bool, str | None, str | None]:
    """Strictly allowlist SiLU/Swish activations on both ``module`` and ``config``.

    Returns ``(is_valid_swiglu, resolved_activation_name, rejection_reason)``.
    """
    act_attr = getattr(module, "act_fn", None)
    if act_attr is None:
        act_attr = getattr(module, "activation_fn", None)
    if act_attr is None:
        act_attr = getattr(module, "act", None)

    attr_confirmed: str | None = None
    if act_attr is not None:
        if isinstance(act_attr, nn.SiLU) or act_attr is F.silu:
            attr_confirmed = "silu"
        else:
            cls_name = type(act_attr).__name__.lower()
            fn_name = getattr(act_attr, "__name__", "").lower()
            if cls_name in _SWIGLU_ACT_CLASS_NAMES:
                attr_confirmed = cls_name
            elif fn_name in _SWIGLU_ACT_CLASS_NAMES:
                attr_confirmed = fn_name
            else:
                bad_name = type(act_attr).__name__ if not fn_name else f"{type(act_attr).__name__}({fn_name})"
                return (
                    False,
                    bad_name,
                    f"activation {bad_name!r} is not in Dense SwiGLU allowlist (SiLU/Swish only)",
                )

    cfg_acts = _read_config_activation_fields(config)
    cfg_confirmed: str | None = None
    for key, norm_val in cfg_acts:
        if norm_val not in _SWIGLU_CONFIG_ACTS:
            return (
                False,
                norm_val,
                f"config.{key}={norm_val!r} is not in Dense SwiGLU allowlist (silu/swish/swiglu only)",
            )
        if cfg_confirmed is None:
            cfg_confirmed = norm_val

    if attr_confirmed is not None:
        return True, attr_confirmed, None
    if cfg_confirmed is not None:
        return True, f"{cfg_confirmed}(config)", None
    return (
        False,
        None,
        "could not verify SiLU/Swish activation (neither mlp.act_fn nor config.hidden_act/hidden_activation confirmed SiLU/Swish)",
    )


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

    act_ok, act_name, act_err = _validate_swiglu_activation(mlp_mod, config)
    if not act_ok or act_name is None:
        return (
            None,
            f"layer {layer_idx} ({mlp_name}) failed SwiGLU activation validation: {act_err}",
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
                    activation_name=act_name,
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
                    activation_name=act_name,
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
                    activation_name=act_name,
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
    """Locate text decoder layer containers keyed by 0-based layer index (VLM-safe, #1516)."""
    decoder_path, decoder_layers = text_decoder_layers(model)
    if decoder_path is not None and decoder_layers:
        return {i: (f"{decoder_path}.{i}", layer) for i, layer in enumerate(decoder_layers)}

    for attr_path in (
        ("model", "language_model", "model", "layers"),
        ("transformer", "h"),
        ("transformer", "layers"),
        ("gpt_neox", "layers"),
        ("h",),
        ("blocks",),
    ):
        cur: Any = model
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, (nn.ModuleList, list, tuple)) and len(cur) > 0:
            prefix = ".".join(attr_path)
            return {i: (f"{prefix}.{i}", layer) for i, layer in enumerate(cur)}

    found: dict[int, tuple[str, nn.Module]] = {}
    for name, mod in model.named_modules():
        if not name or _is_non_text_module_path(name):
            continue
        idx = _decoder_layer_number(name)
        if idx is None:
            continue
        parts = name.split(".")
        if len(parts) >= 2 and parts[-2] in ("layers", "h", "blocks") and parts[-1].isdigit():
            if idx not in found:
                found[idx] = (name, mod)
    return dict(sorted(found.items()))


def _hybrid_layer_indices_from_config(config: Any) -> set[int]:
    """Read non-standard-attention layer indices from ``config.layer_types`` (and VLM ``text_config``) when present."""
    candidates = _config_and_text_configs(config)
    if not candidates:
        return set()
    hybrid: set[int] = set()
    for cfg in candidates:
        layer_types = cfg.get("layer_types") if isinstance(cfg, Mapping) else getattr(cfg, "layer_types", None)
        if isinstance(layer_types, Sequence) and not isinstance(layer_types, (str, bytes)):
            for idx, ltype in enumerate(layer_types):
                norm = str(ltype).strip().lower()
                if norm and norm not in _STANDARD_ATTENTION_LAYER_TYPES:
                    hybrid.add(idx)
    return hybrid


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

    cfg_hybrid_indices = _hybrid_layer_indices_from_config(config)
    swiglu_specs: list[SwiGLULayerSpec] = []
    unsupported_layers: list[dict[str, Any]] = []
    moe_routed_layers: list[int] = []
    hybrid_attn_layers: list[int] = []

    for layer_idx, (layer_name, layer_mod) in sorted(layers_map.items()):
        layer_has_moe = False
        layer_has_hybrid = layer_idx in cfg_hybrid_indices
        moe_reason: str | None = None

        layer_sub_names = [n.lower() for n, _ in layer_mod.named_modules() if n]
        has_any_expert_name = any("expert" in n for n in layer_sub_names)

        for sub_name, sub_mod in layer_mod.named_modules():
            if not sub_name:
                continue
            full_name = f"{layer_name}.{sub_name}"
            lower_parts = [p.lower() for p in sub_name.split(".")]
            if (
                classify_expert(full_name) == "routed"
                or any(p in ("block_sparse_moe", "sparse_moe", "moe", "experts", "routed_experts") for p in lower_parts)
                or (router_side_word(full_name) is not None and has_any_expert_name)
                or (isinstance(sub_mod, nn.ModuleList) and "expert" in lower_parts[-1])
            ):
                layer_has_moe = True
                moe_reason = f"layer {layer_idx} contains MoE routed expert/router module ({full_name})"
            if (
                isinstance(sub_mod, nn.Conv1d)
                or any(p in _HYBRID_LEAF_NAMES for p in lower_parts)
                or any(any(marker in p for marker in _HYBRID_LAYER_MARKERS) for p in lower_parts)
            ):
                layer_has_hybrid = True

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
            f"hybrid linear-attention/conv/SSM layers detected at {hybrid_attn_layers}; "
            "DACE is unverified on hybrid architectures "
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

    Raises ``UnsupportedDACEArchitectureError`` on non-gated MLPs, non-SiLU activations (including
    Gemma GeGLU ``GELUTanh``), MoE routed expert layers, or (unless ``allow_hybrid_attention=True``)
    hybrid linear-attention / conv / SSM layers.
    """
    if layer_indices is None:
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


def _resolve_eos_token_ids(tokenizer: Any, eos_token_id: int | Sequence[int] | None) -> set[int]:
    """Collect EOS token IDs to exclude from Eq. 2 mean continuation log-probability."""
    ids: set[int] = set()
    sources: list[Any] = []
    if eos_token_id is not None:
        sources.append(eos_token_id)
    elif tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if tok_eos is not None:
            sources.append(tok_eos)
    for src in sources:
        if isinstance(src, bool):
            raise ValueError(f"eos_token_id cannot be bool, got {src!r}")
        if isinstance(src, int):
            ids.add(int(src))
        elif isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
            for x in src:
                if isinstance(x, bool):
                    raise ValueError(f"eos_token_id entry cannot be bool, got {x!r}")
                ids.add(int(x))
        else:
            raise TypeError(f"eos_token_id must be int or sequence of ints, got {type(src).__name__}")
    return ids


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


def _should_add_special_tokens(tokenizer: Any, prompt: str, add_special_tokens: bool | None) -> bool:
    """Avoid doubling BOS when ``prompt`` already starts with ``tokenizer.bos_token``."""
    if add_special_tokens is not None:
        return bool(add_special_tokens)
    bos_tok = getattr(tokenizer, "bos_token", None)
    if isinstance(bos_tok, str) and bos_tok and prompt.startswith(bos_tok):
        return False
    return True


def _tokenize_contextual_continuation(
    tokenizer: Any,
    prompt: str,
    continuation: str,
    prompt_ids: list[int],
    *,
    add_special_tokens: bool,
    eos_ids: set[int],
    item_index: int,
    side: str,
) -> list[int]:
    """Tokenize ``continuation`` in the context of ``prompt`` to preserve exact BPE/SP boundaries.

    Encodes ``prompt + continuation`` with the same ``add_special_tokens`` setting and slices
    after ``prompt_ids``. If a tokenizer merges characters across the prompt/continuation boundary
    (so ``prompt_ids`` is not a strict prefix of ``encode(prompt + continuation)``), tries fast
    offset mapping when supported and otherwise raises a clear ``ValueError`` directing the caller
    to supply explicit token IDs or clean boundary whitespace.
    """
    full_text = prompt + continuation
    full_ids = _encode_text(tokenizer, full_text, add_special_tokens=add_special_tokens)

    # Handle SentencePiece tokenizers configured with add_eos_token=True where encode(prompt) ends in EOS.
    effective_prompt_ids = list(prompt_ids)
    if (
        effective_prompt_ids
        and eos_ids
        and effective_prompt_ids[-1] in eos_ids
        and full_ids[: len(effective_prompt_ids)] != effective_prompt_ids
        and full_ids[: len(effective_prompt_ids) - 1] == effective_prompt_ids[:-1]
    ):
        effective_prompt_ids = effective_prompt_ids[:-1]

    if full_ids[: len(effective_prompt_ids)] == effective_prompt_ids:
        cont_ids = full_ids[len(effective_prompt_ids) :]
        if not cont_ids:
            raise ValueError(f"contrast pair {item_index} ({side}) produced an empty continuation")
        return cont_ids

    # Fallback: check fast tokenizer offset mapping to detect exact boundary vs cross-boundary BPE merge.
    if callable(tokenizer):
        try:
            enc = tokenizer(
                full_text,
                add_special_tokens=add_special_tokens,
                return_offsets_mapping=True,
            )
            offsets = enc.get("offset_mapping") if isinstance(enc, Mapping) else getattr(enc, "offset_mapping", None)
            ids_from_enc = enc.get("input_ids") if isinstance(enc, Mapping) else getattr(enc, "input_ids", None)
            if isinstance(offsets, Sequence) and isinstance(ids_from_enc, Sequence) and len(offsets) == len(ids_from_enc):
                boundary = len(prompt)
                for idx, (start, end) in enumerate(offsets):
                    if start < boundary < end:
                        raise ValueError(
                            f"contrast pair {item_index} ({side}) has a tokenizer merge across the "
                            f"prompt/continuation boundary at char {boundary}; supply explicit token IDs "
                            "(prompt_ids/positive_ids/negative_ids) or clean boundary whitespace"
                        )
                    if start >= boundary and end > start:
                        cont_slice = [int(t) for t in ids_from_enc[idx:]]
                        if cont_slice:
                            return cont_slice
        except ValueError:
            raise
        except Exception:  # noqa: BLE001
            pass

    raise ValueError(
        f"contrast pair {item_index} ({side}) cannot be split cleanly at the prompt/continuation boundary "
        "(encode(prompt) is not a prefix of encode(prompt + continuation), likely due to cross-boundary "
        "BPE/SentencePiece merging); pass explicit token IDs (prompt_ids, positive_ids, negative_ids) "
        "or adjust boundary whitespace"
    )


def _tokenize_pair(
    pair: ContrastPair,
    tokenizer: Any,
    *,
    eos_ids: set[int],
    add_special_tokens: bool | None,
    item_index: int,
) -> tuple[list[int], list[list[int]], list[list[int]]]:
    """Resolve ``(prompt_ids, pos_candidates_ids, neg_candidates_ids)`` for one contrast item."""
    use_special = _should_add_special_tokens(tokenizer, pair.prompt, add_special_tokens)
    if pair.prompt_ids is not None:
        prompt_ids = [int(t) for t in pair.prompt_ids]
    else:
        prompt_ids = _encode_text(tokenizer, pair.prompt, add_special_tokens=use_special)
        # Strip trailing auto-EOS from prompt if tokenizer appends EOS on encode().
        if len(prompt_ids) > 1 and eos_ids and prompt_ids[-1] in eos_ids and not pair.prompt.endswith(str(getattr(tokenizer, "eos_token", "") or "\x00")):
            prompt_ids = prompt_ids[:-1]

    if not prompt_ids:
        raise ValueError(f"contrast pair {item_index} tokenized to an empty prompt")

    def _resolve_side(
        ids_list: tuple[tuple[int, ...], ...] | None,
        single_ids: tuple[int, ...] | None,
        text_list: tuple[str, ...] | None,
        single_text: str,
        side: str,
    ) -> list[list[int]]:
        if ids_list is not None:
            seqs = [[int(t) for t in seq] for seq in ids_list]
        elif single_ids is not None:
            seqs = [[int(t) for t in single_ids]]
        elif text_list is not None:
            seqs = [
                _tokenize_contextual_continuation(
                    tokenizer,
                    pair.prompt,
                    txt,
                    prompt_ids,
                    add_special_tokens=use_special,
                    eos_ids=eos_ids,
                    item_index=item_index,
                    side=f"{side}[{k}]",
                )
                for k, txt in enumerate(text_list)
            ]
        else:
            seqs = [
                _tokenize_contextual_continuation(
                    tokenizer,
                    pair.prompt,
                    single_text,
                    prompt_ids,
                    add_special_tokens=use_special,
                    eos_ids=eos_ids,
                    item_index=item_index,
                    side=side,
                )
            ]
        if not seqs:
            raise ValueError(f"contrast pair {item_index} ({side}) has no continuations")
        for k, seq in enumerate(seqs):
            if not seq:
                raise ValueError(f"contrast pair {item_index} ({side}[{k}]) tokenized to an empty continuation")
            retained = [t for t in seq if t not in eos_ids]
            if not retained:
                raise ValueError(
                    f"contrast pair {item_index} ({side}[{k}]) contains only EOS token(s) after excluding {sorted(eos_ids)}"
                )
        return seqs

    pos_seqs = _resolve_side(
        pair.positive_ids_list,
        pair.positive_ids,
        pair.positive_continuations,
        pair.positive_continuation,
        "positive",
    )
    neg_seqs = _resolve_side(
        pair.negative_ids_list,
        pair.negative_ids,
        pair.negative_continuations,
        pair.negative_continuation,
        "negative",
    )
    return prompt_ids, pos_seqs, neg_seqs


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


def _continuation_mean_log_prob(
    logits: torch.Tensor,
    prompt_len: int,
    cont_ids: torch.Tensor,
    *,
    exclude_token_ids: set[int] | None = None,
) -> torch.Tensor:
    """Mean token log-probability ``s(x, y)`` over continuation tokens excluding EOS (DACE Eq. 2)."""
    n_cont = int(cont_ids.shape[0])
    pred_logits = logits[0, prompt_len - 1 : prompt_len - 1 + n_cont, :]
    if pred_logits.shape[0] != n_cont:
        raise ValueError(
            f"logits sequence length {logits.shape[1]} too short for prompt_len={prompt_len} + cont_len={n_cont}"
        )
    if pred_logits.dtype not in (torch.float32, torch.float64):
        pred_logits = pred_logits.float()
    # Reject NaN or +inf anywhere in logits; allow -inf on masked non-target vocab entries
    # while still failing closed if any scored continuation token has a non-finite log-probability.
    if bool(torch.isnan(pred_logits).any().item()) or bool(torch.isposinf(pred_logits).any().item()):
        raise ValueError("non-finite logits (NaN or +Inf) encountered while scoring DACE continuation")

    log_probs = F.log_softmax(pred_logits, dim=-1)
    idx = torch.arange(n_cont, device=log_probs.device)
    token_lps = log_probs[idx, cont_ids.to(device=log_probs.device)]

    if exclude_token_ids:
        keep_mask = torch.ones(n_cont, dtype=torch.bool, device=token_lps.device)
        cont_dev = cont_ids.to(device=token_lps.device)
        for eos_id in exclude_token_ids:
            keep_mask = keep_mask & (cont_dev != int(eos_id))
        if not bool(keep_mask.any().item()):
            raise ValueError("all continuation tokens were excluded as EOS; cannot compute Eq. 2 mean log-probability")
        token_lps = token_lps[keep_mask]

    if not bool(torch.isfinite(token_lps).all().item()):
        raise ValueError("non-finite continuation token log-probability (NaN or -Inf) in DACE Eq. 2")
    mean_lp = token_lps.mean()
    if not bool(torch.isfinite(mean_lp).item()):
        raise ValueError("non-finite mean continuation log-probability in DACE Eq. 2")
    return mean_lp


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
    out = vec.to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(out).all().item()):
        raise ValueError(f"non-finite SwiGLU activation detected at {module_name}")
    return out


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


def _candidate_score_and_grads(
    model: nn.Module,
    specs: Sequence[SwiGLULayerSpec],
    prompt_ids: Sequence[int],
    cont_ids: Sequence[int],
    device: str | torch.device,
    fwd_kw: Mapping[str, Any],
    *,
    max_response_tokens: int,
    exclude_token_ids: set[int] | None,
) -> tuple[float, dict[int, torch.Tensor]]:
    """Compute mean token log-prob ``s(x, y)`` and summed gradients over ``W_q`` in one backward pass.

    The gradient window ``W_q`` covers the prompt plus the first ``max_response_tokens`` (default 32)
    continuation tokens. Model weights may be frozen (``requires_grad=False``) and parameter
    ``.grad`` fields are never populated or modified.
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
        grad_window_limit = len(prompt_ids) + int(max_response_tokens)
        with torch.inference_mode(False), torch.enable_grad():
            input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            cont_tensor = torch.tensor(list(cont_ids), dtype=torch.long, device=device)
            try:
                out = model(input_ids=input_ids, attention_mask=attention_mask, **fwd_kw)
            except TypeError:
                out = model(input_ids, **fwd_kw)
            logits = _extract_logits(out)
            mean_lp = _continuation_mean_log_prob(
                logits,
                len(prompt_ids),
                cont_tensor,
                exclude_token_ids=exclude_token_ids,
            )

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
                mean_lp,
                delta_vars,
                retain_graph=False,
                create_graph=False,
                allow_unused=True,
            )
            score_val = float(mean_lp.detach().item())
            summed_grads: dict[int, torch.Tensor] = {}
            for layer_idx, delta_var, grad in zip(ordered_layers, delta_vars, grads):
                if grad is None:
                    summed_grads[layer_idx] = torch.zeros(delta_var.shape[-1], dtype=torch.float64)
                else:
                    g = grad.detach().to(device="cpu", dtype=torch.float64)
                    if not bool(torch.isfinite(g).all().item()):
                        raise ValueError(f"non-finite gradient detected at layer {layer_idx}")
                    if g.dim() == 3:
                        summed_grads[layer_idx] = g[:, :grad_window_limit, :].sum(dim=(0, 1))
                    elif g.dim() == 2:
                        summed_grads[layer_idx] = g[:grad_window_limit, :].sum(dim=0)
                    else:
                        raise ValueError(f"unexpected gradient tensor shape {tuple(g.shape)} at layer {layer_idx}")
            return score_val, summed_grads
    finally:
        for h in handles:
            h.remove()


def _select_top_k_neurons(
    edit_specs: Sequence[SwiGLULayerSpec],
    scores_by_layer: Mapping[int, torch.Tensor],
    mean_attr_by_layer: Mapping[int, torch.Tensor],
    consistency_by_layer: Mapping[int, torch.Tensor],
    mean_delta_by_layer: Mapping[int, torch.Tensor],
    mean_grad_by_layer: Mapping[int, torch.Tensor],
    *,
    top_k: int,
    positive_only: bool,
) -> tuple[list[DACENeuronScore], int]:
    """Vectorized top-K selection using ``torch.topk`` with deterministic tie-breaking."""
    score_chunks = [scores_by_layer[s.layer] for s in edit_specs]
    layer_chunks = [
        torch.full((s.intermediate_size,), s.layer, dtype=torch.long) for s in edit_specs
    ]
    idx_chunks = [torch.arange(s.intermediate_size, dtype=torch.long) for s in edit_specs]
    spec_by_layer = {s.layer: s for s in edit_specs}

    flat_scores = torch.cat(score_chunks, dim=0)
    flat_layers = torch.cat(layer_chunks, dim=0)
    flat_indices = torch.cat(idx_chunks, dim=0)
    pos_mask = flat_scores > 0.0
    positive_score_count = int(pos_mask.sum().item())

    if positive_only:
        cand_pos = torch.nonzero(pos_mask, as_tuple=False).reshape(-1)
    else:
        cand_pos = torch.arange(flat_scores.numel(), dtype=torch.long)

    n_cand = int(cand_pos.numel())
    if n_cand == 0:
        return [], positive_score_count

    cand_scores = flat_scores[cand_pos]
    k_eff = min(int(top_k), n_cand)
    # Use torch.topk to avoid O(N_neurons) Python loops; expand slightly only for exact score ties at the cutoff.
    top_vals, top_rel = torch.topk(cand_scores, k=k_eff, largest=True, sorted=True)
    cutoff_val = float(top_vals[-1].item())
    above_or_tied = torch.nonzero(cand_scores >= cutoff_val, as_tuple=False).reshape(-1)
    # Bound tie expansion if many zeros tie at cutoff when positive_only=False.
    if int(above_or_tied.numel()) > max(k_eff * 4, 2048):
        sel_flat = cand_pos[top_rel]
    else:
        sel_flat = cand_pos[above_or_tied]

    rows: list[tuple[float, float, float, int, int, str, float, float]] = []
    sel_layers = flat_layers[sel_flat].tolist()
    sel_neurons = flat_indices[sel_flat].tolist()
    for layer, j in zip(sel_layers, sel_neurons):
        sc = float(scores_by_layer[layer][j].item())
        tb = float(mean_attr_by_layer[layer][j].item())
        cj = float(consistency_by_layer[layer][j].item())
        md = float(mean_delta_by_layer[layer][j].item())
        mg = float(mean_grad_by_layer[layer][j].item())
        rows.append((sc, tb, cj, layer, j, spec_by_layer[layer].down_proj_name, md, mg))

    rows.sort(key=lambda r: (-r[0], -r[1], -r[2], r[3], r[4]))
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
        for rank_idx, (sc, tb, cj, layer, j, mod_name, md, mg) in enumerate(rows[:k_eff], start=1)
    ]
    return top_neurons, positive_score_count


def _save_training_modes(model: nn.Module) -> list[tuple[nn.Module, bool]]:
    """Snapshot every submodule's individual ``training`` flag before temporarily calling ``eval()``."""
    return [(m, bool(m.training)) for m in model.modules()]


def _restore_training_modes(saved: Sequence[tuple[nn.Module, bool]]) -> None:
    """Restore each submodule's exact ``training`` flag without clobbering mixed train/eval subtrees."""
    for mod, was_training in saved:
        mod.train(was_training)
    for mod, was_training in saved:
        if bool(mod.training) != was_training:
            mod.training = was_training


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
    eos_token_id: int | Sequence[int] | None = None,
    add_special_tokens: bool | None = None,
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
        max_response_tokens: Continuation gradient window ``W_q`` length in tokens (default ``32``).
        top_k: Maximum number of top-ranked side-effect neurons returned (default ``90``).
        positive_only: If ``True`` (default), return only neurons with ``S_j > 0`` (up to ``top_k``).
        eos_token_id: Optional EOS token ID(s) excluded from Eq. 2 mean continuation log-probability;
            defaults to ``tokenizer.eos_token_id`` when available.
        add_special_tokens: Passed to contextual text tokenization; ``None`` auto-avoids doubling BOS.
        allow_hybrid_attention: If ``True``, permit hybrid linear-attention/conv/SSM models with a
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

    eos_ids = _resolve_eos_token_ids(tokenizer, eos_token_id)
    tokenized = [
        _tokenize_pair(
            p,
            tokenizer,
            eos_ids=eos_ids,
            add_special_tokens=add_special_tokens,
            item_index=i,
        )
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

    base_training_modes = _save_training_modes(base_model)
    edit_training_modes = _save_training_modes(edited_model)
    base_model.eval()
    edited_model.eval()
    try:
        for prompt_ids, pos_seqs, neg_seqs in tokenized:
            # Eq. 1: activation shift at last prompt token.
            act_base = _collect_last_prompt_activations(base_model, base_specs, prompt_ids, b_dev, b_fwd_kw)
            act_edit = _collect_last_prompt_activations(edited_model, edit_specs, prompt_ids, e_dev, e_fwd_kw)

            # Eq. 2: mean token log-prob margin across (+) and (-) candidates (1 backward per candidate).
            pos_score_sum = 0.0
            pos_grad_sum = {s.layer: torch.zeros(s.intermediate_size, dtype=torch.float64) for s in edit_specs}
            for cont_ids in pos_seqs:
                sc_p, gr_p = _candidate_score_and_grads(
                    edited_model,
                    edit_specs,
                    prompt_ids,
                    cont_ids,
                    e_dev,
                    e_fwd_kw,
                    max_response_tokens=max_response_tokens,
                    exclude_token_ids=eos_ids,
                )
                pos_score_sum += sc_p
                for s in edit_specs:
                    pos_grad_sum[s.layer] += gr_p[s.layer]

            neg_score_sum = 0.0
            neg_grad_sum = {s.layer: torch.zeros(s.intermediate_size, dtype=torch.float64) for s in edit_specs}
            for cont_ids in neg_seqs:
                sc_n, gr_n = _candidate_score_and_grads(
                    edited_model,
                    edit_specs,
                    prompt_ids,
                    cont_ids,
                    e_dev,
                    e_fwd_kw,
                    max_response_tokens=max_response_tokens,
                    exclude_token_ids=eos_ids,
                )
                neg_score_sum += sc_n
                for s in edit_specs:
                    neg_grad_sum[s.layer] += gr_n[s.layer]

            inv_pos = 1.0 / float(len(pos_seqs))
            inv_neg = 1.0 / float(len(neg_seqs))
            margin_i = pos_score_sum * inv_pos - neg_score_sum * inv_neg
            if not math.isfinite(margin_i):
                raise ValueError(f"non-finite behavioral margin {margin_i!r} computed in DACE Eq. 2")
            per_item_margins.append(margin_i)

            # Eq. 3 & Eq. 4 accumulation.
            for s in edit_specs:
                layer = s.layer
                delta_i = act_edit[layer] - act_base[layer]
                grad_i = pos_grad_sum[layer] * inv_pos - neg_grad_sum[layer] * inv_neg
                t_i = delta_i * grad_i
                sum_delta[layer] += delta_i
                sum_grad[layer] += grad_i
                sum_t[layer] += t_i
                pos_count[layer] += (t_i > 0.0).to(torch.float64)
    finally:
        _restore_training_modes(base_training_modes)
        _restore_training_modes(edit_training_modes)

    # Eq. 4 & Eq. 5: mean attribution, consistency, and final DACE score S_j = max(T_bar_j, 0) * c_j^2.
    scores_by_layer: dict[int, torch.Tensor] = {}
    mean_attr_by_layer: dict[int, torch.Tensor] = {}
    consistency_by_layer: dict[int, torch.Tensor] = {}
    mean_delta_by_layer: dict[int, torch.Tensor] = {}
    mean_grad_by_layer: dict[int, torch.Tensor] = {}

    for s in edit_specs:
        layer = s.layer
        t_bar = sum_t[layer] / float(n_items)
        c = pos_count[layer] / float(n_items)
        score = torch.clamp_min(t_bar, 0.0) * (c * c)
        scores_by_layer[layer] = score
        mean_attr_by_layer[layer] = t_bar
        consistency_by_layer[layer] = c
        mean_delta_by_layer[layer] = sum_delta[layer] / float(n_items)
        mean_grad_by_layer[layer] = sum_grad[layer] / float(n_items)

    top_neurons, positive_score_count = _select_top_k_neurons(
        edit_specs,
        scores_by_layer,
        mean_attr_by_layer,
        consistency_by_layer,
        mean_delta_by_layer,
        mean_grad_by_layer,
        top_k=top_k,
        positive_only=positive_only,
    )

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
            "Model contains hybrid linear-attention/conv/SSM layers at indices "
            f"{edit_val['hybrid_linear_attention_layers']}; DACE attribution on hybrid "
            "architectures is unverified."
        )

    selection_mode = "explicit_layer_indices" if layer_indices is not None else "leading_layer_fraction"
    recorded_fraction = None if layer_indices is not None else float(layer_fraction)

    return DACEReport(
        num_pairs=n_items,
        pair_count_advisory=pair_advisory,
        num_total_layers=int(edit_val["num_layers"]),
        layer_selection_mode=selection_mode,
        layer_fraction=recorded_fraction,
        searched_layers=[s.layer for s in edit_specs],
        total_model_swiglu_neurons=total_model_neurons,
        searched_swiglu_neurons=searched_neurons,
        top_k_requested=top_k,
        positive_score_count=positive_score_count,
        max_response_tokens=max_response_tokens,
        excluded_eos_token_ids=sorted(eos_ids),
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
    include_prefill: bool
    prompt_length: int | None
    num_neurons: int
    layers_hooked: list[int]
    calls_by_layer: dict[int, int] = field(default_factory=dict)
    applied_by_layer: dict[int, int] = field(default_factory=dict)
    skipped_by_layer: dict[int, int] = field(default_factory=dict)
    prefill_applied_by_layer: dict[int, bool] = field(default_factory=dict)
    decode_steps_applied_by_layer: dict[int, int] = field(default_factory=dict)
    total_applied_by_layer: dict[int, int] = field(default_factory=dict)
    total_skipped_by_layer: dict[int, int] = field(default_factory=dict)
    design_boundary: dict[str, Any] = field(default_factory=build_dace_design_boundary)

    def reset(self) -> None:
        """Reset per-sequence step counters before evaluating a new prompt/continuation."""
        for layer in list(self.calls_by_layer):
            self.calls_by_layer[layer] = 0
            self.applied_by_layer[layer] = 0
            self.skipped_by_layer[layer] = 0
            self.prefill_applied_by_layer[layer] = False
            self.decode_steps_applied_by_layer[layer] = 0

    @property
    def steps_applied(self) -> int:
        return max(self.applied_by_layer.values(), default=0)

    @property
    def steps_skipped(self) -> int:
        return max(self.skipped_by_layer.values(), default=0)

    @property
    def prefill_applied(self) -> bool:
        return any(self.prefill_applied_by_layer.values())

    @property
    def decode_steps_applied(self) -> int:
        return max(self.decode_steps_applied_by_layer.values(), default=0)

    @property
    def total_applied_calls(self) -> int:
        return max(self.total_applied_by_layer.values(), default=0)

    @property
    def total_skipped_calls(self) -> int:
        return max(self.total_skipped_by_layer.values(), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lam": self.lam,
            "max_intervention_steps": self.max_intervention_steps,
            "include_prefill": self.include_prefill,
            "prompt_length": self.prompt_length,
            "num_neurons": self.num_neurons,
            "layers_hooked": list(self.layers_hooked),
            "prefill_applied": self.prefill_applied,
            "decode_steps_applied": self.decode_steps_applied,
            "steps_applied": self.steps_applied,
            "steps_skipped": self.steps_skipped,
            "total_applied_calls": self.total_applied_calls,
            "total_skipped_calls": self.total_skipped_calls,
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

        if mod_name and mod_name != spec.down_proj_name:
            raise ValueError(
                f"module_name {mod_name!r} does not match layer {layer}'s validated SwiGLU down_proj "
                f"{spec.down_proj_name!r}"
            )
        resolved_mod = spec.down_proj_name
        if layer not in grouped:
            grouped[layer] = (resolved_mod, [], [])
        grouped[layer][1].append(j)
        grouped[layer][2].append(delta)

    return dict(sorted(grouped.items()))


@contextmanager
def dace_activation_intervention(
    model: nn.Module,
    neurons: Sequence[DACENeuronScore | Mapping[str, Any]],
    *,
    lam: float = DACE_PAPER_DEFAULT_LAMBDA,
    max_intervention_steps: int = DEFAULT_MAX_INTERVENTION_STEPS,
    include_prefill: bool = True,
    prompt_length: int | None = None,
    allow_hybrid_attention: bool = False,
):
    """Scoped context manager applying DACE Eq. 6 (``a_j(t) <- a_j(t) + lam * D_j``).

    Follows Li et al. (2026) Eq. 6: intervenes during **prefill and the first
    ``max_intervention_steps`` (default ``32``) decoding steps**.
      - In autoregressive generation (``include_prefill=True``): call 0 (prefill) plus calls
        ``1 .. max_intervention_steps`` (``1 + max_intervention_steps`` forward passes) are
        shifted; subsequent decode calls are untouched.
      - In a single full-sequence forward with ``prompt_length = P``: token positions
        ``0 .. P + max_intervention_steps - 1`` (prefill ``0..P-1`` plus the first
        ``max_intervention_steps`` response tokens) are shifted; later positions are untouched.

    All hooks are unconditionally removed on exit.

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
    inc_prefill = bool(include_prefill)
    p_len = int(prompt_length) if prompt_length is not None else None
    grouped = _normalize_neuron_entries(model, neurons, allow_hybrid_attention=allow_hybrid_attention)

    layers = list(grouped.keys())
    state = DACEInterventionState(
        lam=lam_f,
        max_intervention_steps=max_steps,
        include_prefill=inc_prefill,
        prompt_length=p_len,
        num_neurons=sum(len(entry[1]) for entry in grouped.values()),
        layers_hooked=layers,
        calls_by_layer={layer: 0 for layer in layers},
        applied_by_layer={layer: 0 for layer in layers},
        skipped_by_layer={layer: 0 for layer in layers},
        prefill_applied_by_layer={layer: False for layer in layers},
        decode_steps_applied_by_layer={layer: 0 for layer in layers},
        total_applied_by_layer={layer: 0 for layer in layers},
        total_skipped_by_layer={layer: 0 for layer in layers},
        design_boundary=build_dace_design_boundary(max_intervention_steps=max_steps),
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
                    eff_prompt_len = state.prompt_length

                    # Full-sequence forward with explicit prompt_length: slice exact [start:end] token window.
                    if eff_prompt_len is not None:
                        if step > 0:
                            state.skipped_by_layer[layer_idx] += 1
                            state.total_skipped_by_layer[layer_idx] += 1
                            return args
                        x = args[0]
                        seq_len = int(x.shape[1]) if x.dim() == 3 else (int(x.shape[0]) if x.dim() == 2 else 0)
                        start = 0 if inc_prefill else eff_prompt_len
                        end = min(seq_len, eff_prompt_len + max_steps)
                        if start >= end:
                            state.skipped_by_layer[layer_idx] += 1
                            state.total_skipped_by_layer[layer_idx] += 1
                            return args
                        x_out = x.clone()
                        idx_dev = idx_ref.to(device=x_out.device)
                        shift_dev = shift_ref.to(device=x_out.device, dtype=x_out.dtype)
                        if x_out.dim() == 3:
                            x_out[:, start:end, idx_dev] = x_out[:, start:end, idx_dev] + shift_dev
                        elif x_out.dim() == 2:
                            x_out[start:end, idx_dev] = x_out[start:end, idx_dev] + shift_dev
                        else:
                            x_out[..., idx_dev] = x_out[..., idx_dev] + shift_dev
                        if inc_prefill and eff_prompt_len > 0 and start < min(seq_len, eff_prompt_len):
                            state.prefill_applied_by_layer[layer_idx] = True
                        decode_count = max(0, end - eff_prompt_len)
                        state.decode_steps_applied_by_layer[layer_idx] += decode_count
                        state.applied_by_layer[layer_idx] += 1
                        state.total_applied_by_layer[layer_idx] += 1
                        return (x_out, *args[1:])

                    # Sequential autoregressive calls: call 0 is prefill; calls 1..max_steps are decode steps.
                    if step == 0:
                        if not inc_prefill:
                            state.skipped_by_layer[layer_idx] += 1
                            state.total_skipped_by_layer[layer_idx] += 1
                            return args
                    elif step > max_steps:
                        state.skipped_by_layer[layer_idx] += 1
                        state.total_skipped_by_layer[layer_idx] += 1
                        return args

                    x = args[0]
                    x_out = x.clone()
                    idx_dev = idx_ref.to(device=x_out.device)
                    shift_dev = shift_ref.to(device=x_out.device, dtype=x_out.dtype)
                    x_out[..., idx_dev] = x_out[..., idx_dev] + shift_dev

                    if step == 0:
                        state.prefill_applied_by_layer[layer_idx] = True
                    else:
                        state.decode_steps_applied_by_layer[layer_idx] += 1
                    state.applied_by_layer[layer_idx] += 1
                    state.total_applied_by_layer[layer_idx] += 1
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
    tokenized_pairs: Sequence[tuple[list[int], list[list[int]], list[list[int]]]],
    device: str | torch.device,
    fwd_kw: Mapping[str, Any],
    *,
    exclude_token_ids: set[int] | None = None,
    hook_state: DACEInterventionState | None = None,
) -> list[float]:
    """Compute per-item mean-token-log-prob margins ``s_bar^+ - s_bar^-`` under ``no_grad``."""
    margins: list[float] = []
    for prompt_ids, pos_seqs, neg_seqs in tokenized_pairs:
        pos_scores: list[float] = []
        for cont_ids in pos_seqs:
            if hook_state is not None:
                hook_state.reset()
                hook_state.prompt_length = len(prompt_ids)
            seq = torch.tensor([list(prompt_ids) + list(cont_ids)], dtype=torch.long, device=device)
            mask = torch.ones_like(seq)
            try:
                out = model(input_ids=seq, attention_mask=mask, **fwd_kw)
            except TypeError:
                out = model(seq, **fwd_kw)
            pos_scores.append(
                float(
                    _continuation_mean_log_prob(
                        _extract_logits(out),
                        len(prompt_ids),
                        torch.tensor(list(cont_ids), dtype=torch.long, device=device),
                        exclude_token_ids=exclude_token_ids,
                    ).item()
                )
            )

        neg_scores: list[float] = []
        for cont_ids in neg_seqs:
            if hook_state is not None:
                hook_state.reset()
                hook_state.prompt_length = len(prompt_ids)
            seq = torch.tensor([list(prompt_ids) + list(cont_ids)], dtype=torch.long, device=device)
            mask = torch.ones_like(seq)
            try:
                out = model(input_ids=seq, attention_mask=mask, **fwd_kw)
            except TypeError:
                out = model(seq, **fwd_kw)
            neg_scores.append(
                float(
                    _continuation_mean_log_prob(
                        _extract_logits(out),
                        len(prompt_ids),
                        torch.tensor(list(cont_ids), dtype=torch.long, device=device),
                        exclude_token_ids=exclude_token_ids,
                    ).item()
                )
            )

        margin = float(sum(pos_scores) / float(len(pos_scores)) - sum(neg_scores) / float(len(neg_scores)))
        if not math.isfinite(margin):
            raise ValueError(f"non-finite margin {margin!r} during DACE verification")
        margins.append(margin)
    return margins


def verify_dace_causal_effect(
    model: nn.Module,
    pairs: Sequence[ContrastPair | Mapping[str, Any]],
    neurons: Sequence[DACENeuronScore | Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    lam: float = DACE_PAPER_DEFAULT_LAMBDA,
    max_intervention_steps: int = DEFAULT_MAX_INTERVENTION_STEPS,
    include_prefill: bool = True,
    eos_token_id: int | Sequence[int] | None = None,
    add_special_tokens: bool | None = None,
    allow_hybrid_attention: bool = False,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Verify causal effect of selected DACE neurons using Eq. 6 inference-time intervention.

    Measures baseline behavioral margins without hooks, applies Eq. 6 (``a_j <- a_j + lam * D_j``)
    strictly within the scoped context manager, verifies restoration after exit, and returns a
    JSON-serializable verification summary carrying explicit design-boundary provenance.
    """
    parsed = [ContrastPair.from_any(p) for p in pairs]
    if not parsed:
        raise ValueError("pairs must be non-empty")

    eos_ids = _resolve_eos_token_ids(tokenizer, eos_token_id)
    tokenized = [
        _tokenize_pair(
            p,
            tokenizer,
            eos_ids=eos_ids,
            add_special_tokens=add_special_tokens,
            item_index=i,
        )
        for i, p in enumerate(parsed)
    ]
    dev = device if device is not None else real_device(model)
    fwd_kw = forward_no_cache_kwargs(model, keep_last_logit=False)

    saved_training_modes = _save_training_modes(model)
    model.eval()
    try:
        baseline_margins = _score_pair_margins(model, tokenized, dev, fwd_kw, exclude_token_ids=eos_ids)
        with dace_activation_intervention(
            model,
            neurons,
            lam=lam,
            max_intervention_steps=max_intervention_steps,
            include_prefill=include_prefill,
            allow_hybrid_attention=allow_hybrid_attention,
        ) as state:
            intervened_margins = _score_pair_margins(
                model,
                tokenized,
                dev,
                fwd_kw,
                exclude_token_ids=eos_ids,
                hook_state=state,
            )
            state.prompt_length = None
            hook_summary = state.to_dict()
            hook_summary["prompt_lengths"] = [len(p) for p, _, _ in tokenized]
        post_exit_margins = _score_pair_margins(model, tokenized, dev, fwd_kw, exclude_token_ids=eos_ids)
    finally:
        _restore_training_modes(saved_training_modes)

    n = float(len(tokenized))
    base_mean = float(sum(baseline_margins) / n)
    int_mean = float(sum(intervened_margins) / n)
    post_mean = float(sum(post_exit_margins) / n)
    max_restore_diff = max(abs(a - b) for a, b in zip(baseline_margins, post_exit_margins))
    boundary = build_dace_design_boundary(max_intervention_steps=max_intervention_steps)

    return {
        "schema": "dace_causal_verification_v1",
        "num_pairs": len(tokenized),
        "lam": float(lam),
        "max_intervention_steps": int(max_intervention_steps),
        "include_prefill": bool(include_prefill),
        "excluded_eos_token_ids": sorted(eos_ids),
        "baseline_mean_margin": base_mean,
        "intervened_mean_margin": int_mean,
        "margin_delta": int_mean - base_mean,
        "post_exit_mean_margin": post_mean,
        "cleanly_restored": max_restore_diff <= 1e-6,
        "max_post_exit_restore_diff": max_restore_diff,
        "per_item_baseline_margins": baseline_margins,
        "per_item_intervened_margins": intervened_margins,
        "hook": hook_summary,
        "design_boundary": boundary,
    }
