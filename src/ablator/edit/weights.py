"""Weight-space ablation (4a): W' <- W - alpha * r_hat r_hat^T W on the attention-out
(o_proj, and out_proj for linear-attention blocks) and MLP-down projections.

Each decoder layer's residual update is W x, so the projection
y - alpha (y.r_hat) r_hat of the update equals the weight edit (I - alpha r r^T) W
applied to that sublayer. Applying the same r to both attention-out and
MLP-down reproduces the hook intervention exactly (tested).

Post-norm architectures (Gemma-2/3/4, OLMo-2/3, EXAONE-4, GLM-4, MuseGlimmer: the update passes
through an RMSNorm gain gamma before entering the residual stream) apply oblique gain correction

    W' = W - alpha * A (R D W),  D = diag(gamma)

where `post_norm_mode='ridge'` (default, arXiv:2611.17846 App. B.2, issue #1402) chooses the
Tikhonov-regularized left factor A solving (R D) A = R R^T while bounding weight blow-up on
near-zero gamma entries; `post_norm_mode='exact'` recovers the raw D^-1 (I - alpha R^T R) D W
formula (docs/pipeline.md 4.2 [3], 7-A note). MoE shared experts are edited like dense MLP down
projections; routed experts are left untouched unless the run names a scope that reaches them
(issue #132).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ..extract.nullspace import NullSpaceBasis

# The weight dtypes an edit projects on. A float8 or an integer weight holds a quantized checkpoint's values, not the
# weights, so a projection on it ignores the scales they are stored with (issue #965).
EDITABLE_WEIGHT_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)

# `out_proj` is the output projection of linear-attention (gated delta rule / SSM)
# blocks in hybrid models; it is a plain nn.Linear, so the same projection applies.
ATTENTION_SUFFIXES = ("o_proj", "out_proj")
MLP_SUFFIXES = ("down_proj",)
# MLP output projections a family names apart from `down_proj`, read only under the parent module the family puts them
# in: `c_proj` is GPT-2's attention output as well, so the leaf alone does not say the side (issue #976). Starcoder2
# puts its MLP output at `mlp.c_proj`, GraniteMoeShared its shared MLP's at `shared_mlp.output_linear`, LFM2 its MLP's
# at `feed_forward.w2` (a routed expert's `w2` sits under `experts.N`, not under this parent).
MLP_OUTPUT_BY_PARENT = {"c_proj": ("mlp",), "output_linear": ("shared_mlp",), "w2": ("feed_forward",)}
# The parent modules a decoder layer's MLP block is named by, read to tell an MLP whose output carries a name this code
# does not read from one the scope left out (issue #976).
MLP_BLOCK_NAMES = ("mlp", "shared_mlp", "feed_forward", "ffn")
# The input side: the projections that read the residual, not the ones that write it back (issue #144). A name
# is matched per model, so the record names which family put the module, and a model that names q_b / kv_b (MLA)
# is not read as a model that names q_proj.
# The names the families put on the projections that read the residual. In an MLA block the low-rank paths
# (`q_a_proj`, `kv_a_proj_with_mqa`) read the residual, while `q_b_proj` and `kv_b_proj` read the latent,
# A projection that fuses q, k and v and nothing else reads the residual the way the three do, and the input edit
# `W (I - r r^T)` acts on every output row alike, so the row order inside the fused tensor does not matter:
# Phi-3 `qkv_proj`, GPT-NeoX `query_key_value`, DBRX `Wqkv`, and the linear-attention `in_proj_qkv` of Qwen3.5
# (issue #485).
# Value-only (OV-priority) input-side projections (HaRD, Piao et al., 2026, arXiv:2612.37759; issue #1407):
# `v_proj` reads the residual strictly for the Value (OV) path while keeping `k_proj`/`q_proj` bit-invariant.
# In MLA models, `kv_a_proj_with_mqa` reads the residual (and carries the compressed KV latent feeding Value,
# coupled with compressed K + k_R; noted explicitly in `mla_value_path_notes`), while `kv_b_proj` reads the
# low-rank latent (`in_features != hidden_size`) so `find_edit_modules` filters it transparently by width.
INPUT_VALUE_ATTENTION_SUFFIXES = ("v_proj", "kv_a_proj_with_mqa", "kv_b_proj")
# Query/Key-only projections excluded under `targets="out+v"` (kept bit-invariant per HaRD arXiv:2612.37759).
INPUT_QK_ONLY_SUFFIXES = ("q_proj", "k_proj", "q_a_proj", "q_b_proj", "q_nope_proj", "q_latent_proj")
# Fused QKV projections: under `targets="out+qkv"` all rows are edited uniformly; under `targets="out+v"`
# they are NOT silently mutated whole-tensor (doing so would alter Q/K rows and pre-hooks cannot separate V
# from Q/K), and instead are recorded in `fused_qkv_audit` with slice-layout diagnostics & explicit skip reason.
FUSED_QKV_SUFFIXES = ("qkv_proj", "query_key_value", "Wqkv", "in_proj_qkv")
INPUT_ATTENTION_SUFFIXES = ("q_proj", "k_proj", "v_proj", "q_a_proj", "kv_a_proj_with_mqa",
                            "q_b_proj", "kv_b_proj", "q_nope_proj", "q_latent_proj",
                            "qkv_proj", "query_key_value", "Wqkv", "in_proj_qkv")
# The linear-attention projections that read the residual but carry more than q, k and v: the output gate `z` and
# the decay and beta coefficients `a` / `b`. Projecting the direction out of the whole tensor would also change the
# gate and the coefficients, and cutting the q/k/v rows out of `in_proj_qkvz` is a separate design decision, so
# these are named as left out rather than edited or skipped without a word (issue #485).
INPUT_PROJECTIONS_LEFT_OUT = {
    "in_proj_qkvz": "the tensor fuses q, k and v with the output gate z",
    "in_proj_ba": "the tensor holds the beta and decay coefficients, not q, k or v",
    "in_proj_z": "the tensor holds the output gate z, not q, k or v",
    "in_proj_b": "the tensor holds the beta coefficient, not q, k or v",
    "in_proj_a": "the tensor holds the decay coefficient, not q, k or v",
}
# `out+v` edits output projections + Value (OV) path while keeping k_proj/q_proj bit-invariant (HaRD, #1407);
# `out+qkv` is preserved as an explicit opt-in comparison mode covering Q, K, and V input projections (#144).
TARGETS = ("out", "out+v", "out+qkv")
INPUT_SIDE_TARGETS = ("out+v", "out+qkv")


def target_has_input_side(targets: str | None) -> bool:
    """Whether ``targets`` edits attention input-side projections (``out+v`` or ``out+qkv``; issue #1407)."""
    return (targets or "out") in INPUT_SIDE_TARGETS


def input_attention_suffixes_for_target(targets: str | None) -> tuple[str, ...]:
    """Return the attention input-side leaf suffixes targeted by ``targets`` (issue #1407)."""
    t = targets or "out"
    if t == "out+v":
        return INPUT_VALUE_ATTENTION_SUFFIXES
    if t == "out+qkv":
        return INPUT_ATTENTION_SUFFIXES
    return ()


def fused_qkv_value_slice_info(config: Any, module: torch.nn.Linear, leaf: str) -> dict[str, Any]:
    """Inspect a fused QKV linear module under ``targets='out+v'`` and record sliceability & skip reason (#1407).

    A pre-hook on a fused QKV module modifies the shared input ``x`` seen by Q, K, and V simultaneously, and
    row layouts vary across model families (contiguous ``[Q|K|V]`` in Phi-3 vs per-head interleaved in GPT-NeoX).
    Therefore ``targets='out+v'`` never mutates fused QKV tensors whole-tensor; it records whether a family-known
    contiguous Value row slice exists along with the explicit skip reason directing callers to explicit opt-in
    ``targets='out+qkv'``.
    """
    mtypes = model_types_of(config)
    text_cfg = config.get_text_config() if (config is not None and hasattr(config, "get_text_config")) else config
    if isinstance(text_cfg, dict):
        n_heads = text_cfg.get("num_attention_heads")
        n_kv = text_cfg.get("num_key_value_heads", n_heads)
        head_dim = text_cfg.get("head_dim")
        hidden = text_cfg.get("hidden_size")
    else:
        n_heads = getattr(text_cfg, "num_attention_heads", None)
        n_kv = getattr(text_cfg, "num_key_value_heads", n_heads)
        head_dim = getattr(text_cfg, "head_dim", None)
        hidden = getattr(text_cfg, "hidden_size", None)
    if head_dim is None and n_heads and hidden and int(hidden) % int(n_heads) == 0:
        head_dim = int(hidden) // int(n_heads)

    out_features = int(module.out_features)
    layout = "unknown"
    v_slice: list[int] | None = None
    weight_slice_editable = False
    if any(mt in ("phi3", "phi3_v") for mt in mtypes) and leaf == "qkv_proj" and n_heads and n_kv and head_dim:
        q_dim = int(n_heads) * int(head_dim)
        kv_dim = int(n_kv) * int(head_dim)
        if q_dim + 2 * kv_dim == out_features:
            layout = "contiguous_q_k_v"
            v_slice = [q_dim + kv_dim, out_features]
            weight_slice_editable = True
    elif any(mt in ("gpt_neox",) for mt in mtypes) and leaf == "query_key_value":
        layout = "interleaved_per_head"
    elif leaf == "in_proj_qkv":
        layout = "linear_attention_fused_qkv"

    reason = (
        f"fused QKV projection `{leaf}` (layout={layout}, out_features={out_features}) is skipped under "
        "targets='out+v' to keep Key/Query rows bit-invariant and preserve weight/hook/export equivalence "
        "(pre-hooks on fused QKV cannot separate Value from Q/K; HaRD arXiv:2612.37759, issue #1407). "
        "Use explicit opt-in targets='out+qkv' to edit fused QKV projections."
    )
    return {
        "leaf": leaf,
        "layout": layout,
        "out_features": out_features,
        "in_features": int(module.in_features),
        "weight_slice_editable": weight_slice_editable,
        "v_row_slice": v_slice,
        "hook_pre_input_separable": False,
        "action": "skipped",
        "reason": reason,
    }


def _is_vlm_config(config: Any, decoder_path: str | None) -> bool:
    if decoder_path and "language_model" in decoder_path:
        return True
    if config is None:
        return False
    if isinstance(config, dict):
        return bool(config.get("vision_config") or config.get("visual") or config.get("image_token_id") is not None)
    return bool(
        getattr(config, "vision_config", None) is not None
        or getattr(config, "visual", None) is not None
        or getattr(config, "image_token_id", None) is not None
    )
# Post-norm model families: arch -> the norm each side's update passes before it is added to the residual, read
# from the decoder layer's forward in transformers. A name is not read across families: GLM-4 names its norms
# `post_self_attn_layernorm` and `post_mlp_layernorm`, and its `post_attention_layernorm` is the norm before the MLP
# (transformers `Glm4DecoderLayer`), so the side's norm is named per family, not guessed (issue #380).
# OLMo-1 (`olmo`) is pre-norm, and its parameter-free LayerNorm holds no gain, so it is not listed (issue #244).
_GEMMA_STYLE = {"attn": "post_attention_layernorm", "mlp": "post_feedforward_layernorm"}
POSTNORM_NORMS: dict[str, dict[str, str]] = {
    "gemma2": _GEMMA_STYLE, "gemma3": _GEMMA_STYLE, "gemma3_text": _GEMMA_STYLE,
    "gemma4": _GEMMA_STYLE, "gemma4_text": _GEMMA_STYLE,
    "muse_glimmer": _GEMMA_STYLE, "muse_glimmer_text": _GEMMA_STYLE,
    "olmo2": _GEMMA_STYLE, "olmo3": _GEMMA_STYLE, "exaone4": _GEMMA_STYLE,
    "glm4": {"attn": "post_self_attn_layernorm", "mlp": "post_mlp_layernorm"},
}
POSTNORM_ARCHS = frozenset(POSTNORM_NORMS)
# Norm names only a post-norm layer carries (a pre-norm layer's `post_attention_layernorm` is its pre-MLP norm, so
# that name says nothing). A layer that holds one under a family the table does not name is a post-norm layer
# whose correction this code does not read, and an edit without it leaves the direction in the update (issue #380).
POSTNORM_MARKERS = ("post_feedforward_layernorm", "post_self_attn_layernorm", "post_mlp_layernorm",
                    "post_ffn_norm", "post_operator_norm", "post_norm1", "post_norm2")
# A Gemma 4 MoE layer puts the dense MLP's output through `post_feedforward_layernorm_1`, adds the experts' output
# from `post_feedforward_layernorm_2`, and puts the sum through `post_feedforward_layernorm`
# (transformers `Gemma4TextDecoderLayer`). The update the residual takes is a norm of a sum, so no single gain makes
# the MLP side's projection exact (issue #380).
POSTNORM_SUM_MARKERS = ("post_feedforward_layernorm_1", "post_feedforward_layernorm_2")
# Families whose RMSNorm multiplies by `1 + weight`: the stored weight is an offset from one, so the gain the
# forward applies is not the tensor the checkpoint holds (transformers `Gemma2RMSNorm`, `Gemma3RMSNorm`; issue #243).
# Qwen3-Next and Qwen3.5 store their norm weights as the same offset (`x * (1 + weight)`, read from their forward on
# transformers 5.24.1, issue #564).
# MuseGlimmer's `MuseGlimmerTextCenteredRMSNorm` also multiplies by `1 + weight` (transformers 5.24+, issue #1378).
# Qwen4-MoE's `Qwen4MoeTextRMSNorm` also multiplies by `1 + weight` (transformers 5.26+, issue #1401).
UNIT_OFFSET_NORM_ARCHS = {"gemma", "gemma2", "gemma3", "gemma3_text", "muse_glimmer", "muse_glimmer_text",
                          "qwen3_next", "qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
                          "qwen4_moe", "qwen4_moe_text"}
# The smallest gain magnitude a division by the gain reads. The sign is kept: a negative gain flips the update, and
# flooring it at a positive number would divide that entry by the floor instead (issue #243).
GAIN_FLOOR = 1e-12
# The columns a gain-corrected edit widens at a time (PR #304 review round 4).
GAIN_BLOCK = 4096
# Output post-norm gain correction modes (arXiv:2611.17846 App. B.2, issue #1402):
# - 'ridge' (default): Tikhonov-regularized oblique projection W' = W - alpha A (B W) with
#   B = R diag(gamma), tilde_A^T = R diag(gamma / (gamma^2 + delta^2)), A^T = (B tilde_A)^{-1} tilde_A^T,
#   delta = max(ridge_factor * rms(gamma), max|gamma| / max_condition). Preserves exact post-norm cancellation
#   (B A = I) while bounding near-zero / high-condition gamma amplification.
# - 'clip': floors |gamma_i| at max(GAIN_FLOOR, max|gamma| / max_condition) before dividing (sign-preserving).
# - 'exact': legacy raw reciprocal 1 / safe_gain(gamma) (refuses entries < GAIN_FLOOR per issue #975).
POSTNORM_GAIN_MODES = ("ridge", "clip", "exact")
DEFAULT_POSTNORM_MODE = "ridge"
DEFAULT_POSTNORM_RIDGE_FACTOR = 0.1
DEFAULT_POSTNORM_MAX_CONDITION = 100.0


EXPERT_SCOPES = ("none", "shared", "all", "top_aligned")
# Projection modes for weight-space ablation (issue #940):
# - 'origin': standard origin-anchored projection (I - alpha R^T R) W
# - 'orthogonalized': direction orthogonalized against mu_safe, then origin projection
# - 'mean_anchored': origin projection plus a constant residual-stream anchor bias term
#   + alpha * D^-1 (R^T R mu_safe) added once per edited layer (ACE / RDA)
PROJECTION_MODES = ("origin", "orthogonalized", "mean_anchored")
# Input-side projections of routed experts edited when `edit_support_gate_up=True` (LoMC, issue #1129).
EXPERT_GATE_UP_SUFFIXES = ("gate_up_proj", "gate_proj", "up_proj")


def is_mlp_output(module_name: str) -> bool:
    """Whether a module is the MLP's output projection: a `down_proj`, or a name a family puts under its MLP block
    (`MLP_OUTPUT_BY_PARENT`, issue #976)."""
    parts = module_name.split(".")
    leaf = parts[-1]
    return leaf in MLP_SUFFIXES or (len(parts) > 1 and parts[-2] in MLP_OUTPUT_BY_PARENT.get(leaf, ()))


def classify_expert(name: str) -> str:
    """What kind of down_proj a name is: dense, the shared expert, or a routed expert (issue #132).

    The name is the only thing that says it. A shared expert and a routed expert hold the same shape, so the
    tensor cannot tell them apart, and a dense MLP in a non-MoE model has no expert part in its name at all.
    The shared side is read first: a name that carries both `experts` and `shared_expert` names the shared
    expert, not one of the routed ones. A family that names its routed block `routed_expert` instead of an
    `experts` path component is still routed, which is what the path read before the scope existed (issue #66).
    """
    parts = name.split(".")
    # GraniteMoeShared names the MLP every token passes `shared_mlp` (issue #976).
    if any(part.startswith("shared_expert") or part == "shared_mlp" for part in parts):
        return "shared"
    if "experts" in parts or any(part.startswith("routed_expert") for part in parts):
        return "routed"
    return "dense"


def is_gate(name: str) -> bool:
    """Whether a name is an expert gate rather than a projection the edit writes (issue #135).

    A gate multiplies the output of the expert it names; it is not a weight the projection edits. `nn.Linear`
    covers both, so the type cannot tell them apart and the name is the only thing that says it. Naming a gate as
    not reached is not the same as naming it as skipped: the edit cannot write a gate it did not read.
    """
    return any(part == "gate" or part.endswith("_gate") for part in name.split("."))


# The words that put a module on the router side for the hook (issue #208). `gate` names the module the families
# put as the chooser as of issue #135; `router` names it the other way, as Gemma4 puts
# `model.language_model.layers.N.router`. The record names which word read the module, so a run that read one
# naming is not read as a run that covered both.
ROUTER_SIDE_WORDS = ("gate", "router")


def router_side_word(name: str) -> str | None:
    """The word that puts a module on the router side, read on the leaf that names the module (issue #208).

    `is_gate` names the gate the edit writes no weight on, which is the naming the edit path uses. The hook counts
    the selection, so it reads the names the families put the chooser on. The leaf is what names the module:
    `model.language_model.layers.0.router` names a router, and `...router.proj` names a module the router
    contains, not the router itself — the selection the router put is not something a contained module put.
    A name that puts the module nowhere answers None, which is not the module the hook skipped because its
    output was not a selection.
    """
    leaf = name.split(".")[-1]
    for word in ROUTER_SIDE_WORDS:
        if leaf == word or leaf.endswith(f"_{word}"):
            return word
    return None


def reaches(kind: str, scope: str) -> bool:
    """Whether the edit reaches a module of that kind under the scope the run named (issue #132).

    `none` reaches no expert: a dense MLP is not an expert, so a run that names none still edits the dense
    down_proj the arm names. `shared` reaches the shared expert and the dense modules, which is what the path
    did before the scope existed. `all` reaches every expert, the EGA-style set the issue asks for.
    `top_aligned` reaches routed experts as candidates so `apply_edit` can gate them to the LoMC top-E
    weight-aligned support per layer (issue #1129).
    """
    if scope in ("all", "top_aligned"):
        return True
    if scope == "shared":
        return kind in ("dense", "shared")
    return kind == "dense"


# Families whose fused down_proj holds each expert as `(intermediate, hidden)` and computes `x @ W`, so the output
# side of a slice is its last axis. Every other fused family holds `(hidden, intermediate)` the way `F.linear`
# reads it. The shape cannot decide this alone: GPT-OSS puts hidden = intermediate = 2880 (issue #261).
FUSED_OUTPUT_LAST_FAMILIES = ("gpt_oss", "openai_privacy_filter", "llama4", "llama4_text", "aria", "aria_text")
# Families whose fused `gate_up_proj` interleaves `gate` and `up` along the intermediate axis
# (`gate = gate_up[..., ::2]`, `up = gate_up[..., 1::2]`, e.g. transformers `GptOssExperts`, issue #1506).
# Every other fused family stores them as two contiguous halves (`gate = [:half]`, `up = [half:]`).
INTERLEAVED_GATE_UP_FAMILIES = ("gpt_oss",)


def model_types_of(config) -> list[str]:
    """The model types the config and its text block put, in the order `config_blocks` reads them."""
    out = []
    for _, block in config_blocks(config):
        value = block.get("model_type") if isinstance(block, dict) else getattr(block, "model_type", None)
        if value:
            out.append(str(value).lower())
    return out


def fused_output_side(model_types) -> tuple[str, str]:
    """Which axis of a fused expert slice is the output (hidden) side, and what named it (issue #261)."""
    types = [str(t).lower() for t in (model_types or []) if t]
    for family in types:
        if family in FUSED_OUTPUT_LAST_FAMILIES:
            return "last", (f"the model type {family!r}, a family that stores each expert as (intermediate, "
                            "hidden) and computes x @ W")
    return "first", ("the model types " + (", ".join(repr(t) for t in types) or "(none put)")
                     + ", none of them a family that computes x @ W, so the slice is read as F.linear reads it")


def fused_gate_up_interleaved(model_types) -> bool:
    """Whether fused `gate_up_proj` stores gate/up rows interleaved (`0::2` / `1::2`) rather than
    as two contiguous halves (issue #1506)."""
    types = [str(t).lower() for t in (model_types or []) if t]
    return any(family in INTERLEAVED_GATE_UP_FAMILIES for family in types)


def _split_fused_gate_up_rows(W: torch.Tensor, *, interleaved: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a `(2 * intermediate, hidden)` fused `gate_up_proj` matrix into `(W_gate, W_up)`."""
    if interleaved:
        return W[0::2, :], W[1::2, :]
    half = int(W.shape[0]) // 2
    return W[:half, :], W[half:, :]


def _merge_fused_gate_up_rows(
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    *,
    interleaved: bool,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Merge `(W_gate, W_up)` back into a `(2 * intermediate, hidden)` fused `gate_up_proj` matrix."""
    target_dtype = W_up.dtype if dtype is None else dtype
    g = W_gate.to(target_dtype)
    u = W_up.to(target_dtype)
    if interleaved:
        out = torch.empty((g.shape[0] + u.shape[0], g.shape[1]), dtype=target_dtype, device=u.device)
        out[0::2, :] = g
        out[1::2, :] = u
        return out
    return torch.cat([g, u], dim=0)


def fused_slice_output_mismatch(slice_shape, hidden: int, side: str) -> str | None:
    """Why a fused slice cannot be read as one expert's down_proj on the side named, or None (issue #261)."""
    out_dim = int(slice_shape[-1] if side == "last" else slice_shape[0])
    if out_dim != int(hidden):
        return (f"the slice's {side} axis, read as its output side, holds {out_dim}, not the hidden size "
                f"{int(hidden)} the direction carries, so the slice is not edited")
    return None


def fused_entry_edits(model, entry: dict, hidden: int | None) -> bool:
    """Whether the edit writes a fused parameter `find_edit_modules` named (issue #263).

    An entry whose shape named no expert axis is not written, and neither is one whose slice does not carry the
    hidden size on the side its family names (issue #261). The hidden size is the width of the direction the
    edit runs on, the one `apply_edit` checks, not a config key: a wrapper's top block can put another width than
    its text decoder's (PR #331 review round 1). With no direction yet, only the axis is read.
    """
    if entry.get("axis") is None:
        return False
    if hidden is None:
        return True
    shape = [s for i, s in enumerate(model.get_parameter(entry["parameter"]).shape) if i != int(entry["axis"])]
    return fused_slice_output_mismatch(shape, hidden, entry.get("output_side", "first")) is None


def expert_axis(param: torch.Tensor, expert_count: int | None, named_by: str) -> tuple[int | None, dict]:
    """The axis a fused expert parameter's experts sit on, read from the shape the parameter carries (issue #132).

    A fused parameter is read as one tensor per expert only when its shape names which axis the experts sit on.
    A shape that matches the expert count on no dimension, or on more than one, cannot be read as one tensor per
    expert: the record names the axis as not decided instead of picking one, because a transposed layout puts the
    same projection on a different axis. A run that put no expert count cannot match a dim against it, so the axis
    is named as not decided for that reason, which is a different reading from a shape that failed to match.
    """
    if expert_count is None:
        return None, {"read_as": "the record put no expert count, so the shape cannot be read as one tensor per "
                                  "expert", "named_by": named_by, "shape": [int(s) for s in param.shape],
                       "expert_count_named_by_the_record": None}
    axes = [i for i, size in enumerate(param.shape) if size == expert_count]
    if len(axes) == 1:
        return int(axes[0]), {"read_as": "the shape names the axis: the dim equal to the expert count the record put",
                              "named_by": named_by, "axis": int(axes[0])}
    return None, {"read_as": ("the shape cannot name the expert axis: no dim matches the expert count the record put"
                              if not axes else
                              "more than one dim matches the expert count, so the axis is not decided by the shape"),
                  "named_by": named_by, "shape": [int(s) for s in param.shape],
                  "expert_count_named_by_the_record": int(expert_count) if expert_count is not None else None}


def config_blocks(config) -> list[tuple[str, Any]]:
    """The blocks a config can put the model's keys on, in the order the reading takes them (issue #192, #209).

    A wrapper config puts the model's keys on its text block, so a reading that names a key has to say which
    block put it. A block that put no key answers nothing, and the reading names which block answered so the
    record can separate the two sides.
    """
    if config is None:
        return []
    blocks = [("the config", config)]
    text = config.get("text_config") if isinstance(config, dict) else getattr(config, "text_config", None)
    if text is not None:
        blocks.append(("the text block the config put", text))
    return blocks


def hidden_size_from(config) -> tuple[int | None, str]:
    """The hidden width the model put, and the block that put it (issue #192, #209, #144 review round 8).

    A wrapper config keeps the model's keys on its text block, so the width has to be read from the block that
    put it. A config that put no width answers nothing, and the edit cannot check a projection against the
    direction.
    """
    for where, block in config_blocks(config):
        value = block.get("hidden_size") if isinstance(block, dict) else getattr(block, "hidden_size", None)
        if value is not None:
            return int(value), f"{where} put the width"
    return None, "no block put a hidden width"


def expert_count_from(config) -> tuple[int | None, str | None]:
    """The expert count the model put, and the key and block that named it, read from the keys the families use
    (issue #132, PR #167 review round 1, issue #192, #209).

    A config that names the count under one key and a checkpoint that names it under another would decide the
    axis on one side and leave the fused tensor unchanged on the other, so both sides read through this. A
    wrapper config puts the model's keys on its text block, so the record names which block put the count. A
    config that put no count is named as nothing put, not as a count of zero.
    """
    for where, block in config_blocks(config):
        # GPT-OSS and Mixtral put the count as `num_local_experts` in config.json; the config object maps
        # `num_experts` onto it, so a reading of the file and a reading of the object name the same count (issue #261).
        for key in ("num_experts", "n_experts", "num_local_experts"):
            value = block.get(key) if isinstance(block, dict) else getattr(block, key, None)
            if value:
                return int(value), f"the key {key} on {where}"
    return None, None


def layer_count_from(config) -> tuple[int | None, str | None]:
    """The layer count the model put, and the key and block that named it (issue #209, #195).

    The direct reads called the top block `the config` even when a wrapper put the key on its text block, so
    every side that sizes a kernel or a candidate list reads through here. A config that put no layer count
    answers nothing put, which is not a count of zero: a run that read `or 0` sized a kernel for a model with
    no layers instead of naming the side that put nothing.
    """
    for where, block in config_blocks(config):
        value = block.get("num_hidden_layers") if isinstance(block, dict) else getattr(block, "num_hidden_layers", None)
        if value:
            return int(value), f"the key num_hidden_layers on {where}"
    return None, None


HYPER_CONNECTION_KEYS = ("hyper_connections", "num_residual_streams", "n_hyper_connections", "hc_count")
# Families that put the stream count where other models put the maximum sequence length. `n_positions` is a
# context-length key for the rest of this repository (`backend.py` reads it as the budget the generation needs),
# so reading it as a stream count for every model rejects an ordinary single-stream model (issue #135,
# PR #168 review round 1).
HYPER_CONNECTION_FAMILIES = ("deepseek_v4", "glm5", "glm_5_3")


def _parse_stream_count(key: str, value: Any) -> int | None:
    """Parse a hyper-connection stream count. Empty/falsy values mean unset; fractional, non-finite, or
    non-empty non-integer values fail closed with `ValueError` so structured or malformed multi-stream configs
    cannot bypass #135/#565 refusal (issue #1401)."""
    if value is None or value is False or value == 0 or value == "" or value == {} or value == []:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(
                f"unsupported non-integer hyper-connection config {key}={value!r}; refusing to assume single-stream "
                "(issue #135, #565, #1401)"
            )
        parsed = int(value)
    elif isinstance(value, int):
        parsed = value
    else:
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"unsupported non-integer hyper-connection config {key}={value!r}; refusing to assume single-stream "
                "(issue #135, #565, #1401)"
            ) from exc
    return parsed if parsed > 1 else None


def hyper_connection_streams(config) -> int | None:
    """The number of residual streams the model puts, read from the keys the families use (issue #135, #1401).

    Searches every block returned by `config_blocks(config)` (both the top-level config and nested `text_config`)
    so composite VLM configs such as `Qwen4MoeConfig` (`text_config.hc_count = 4`) are detected accurately.
    Empty/falsy values mean unset; non-empty non-integer values fail closed with `ValueError`; `n_positions` is
    read as a stream count only for the families that put it there.
    """
    if config is None:
        return None
    for _, block in config_blocks(config):
        for key in HYPER_CONNECTION_KEYS:
            value = block.get(key) if isinstance(block, dict) else getattr(block, key, None)
            parsed = _parse_stream_count(key, value)
            if parsed is not None:
                return parsed
    for _, block in config_blocks(config):
        model_type = str((block.get("model_type") if isinstance(block, dict)
                          else getattr(block, "model_type", "")) or "").lower()
        if model_type in HYPER_CONNECTION_FAMILIES:
            value = block.get("n_positions") if isinstance(block, dict) else getattr(block, "n_positions", None)
            parsed = _parse_stream_count("n_positions", value)
            if parsed is not None:
                return parsed
    return None


def find_edit_modules(model, moe_experts: str = "shared", targets: str = "out",
                      mhc_block_input: bool = False, input_gain_mode: str = "auto",
                      path_check: bool = True, classify_input: bool = True) -> dict[str, Any]:
    """Locate the modules and the fused parameters the edit reaches, by name (issue #132, issue #66).

    Returns `attn` and `mlp` as before, plus `fused`: parameters that hold several experts' down_proj in one
    tensor. A fused parameter is listed whether or not its axis can be read, because the record has to name the
    parameter it looked at and the axis it decided, so a caller cannot read a missed expert as an edited one.

    A model that put no config, or put no expert count, is a run that cannot match a shape against the count, so
    the axis is named as not decided instead of read as the first dim. The scope is checked against the names the
    issue lists: a scope the run did not name is not read as `shared`.

    `input_gain` names the path each input-side module reads through, so the record can say which formula the edit
    ran on it (issue #508). A run that read no input side names no path, which is not read as a path that was read
    and found nothing. `path_check` is the one forward the classification runs to see whether the module's input is
    the tensor the norm answered; a run that named no check is named as no check, not as a check that passed.

    `classify_input=False` resolves the names alone: a hook reads its gains from the record, so it runs neither the
    classification nor the forward the check needs (issue #600). The block is then named as not read.
    """
    if targets not in TARGETS:
        raise ValueError(f"The target {targets!r} is not one of {TARGETS}, so no module can be read as named "
                         "by the run (issue #144)")
    if moe_experts not in EXPERT_SCOPES:
        raise ValueError(f"The scope {moe_experts!r} is not one of {EXPERT_SCOPES}, so nothing the edit reaches "
                         "can be read as named by the run")
    config = getattr(model, "config", None)
    streams = hyper_connection_streams(config)
    if streams:
        from ..extract.mhc import gated_residual_hc_record

        gated_hc = gated_residual_hc_record(model)
        if gated_hc is not None:
            multi_stream = {
                "streams": streams,
                "mode": gated_hc["mode"],
                "gated_residual_hc": gated_hc,
                "read_as": (
                    f"the model keeps {streams} gated-residual streams extracted via pre-norm stream mean "
                    f"(width {gated_hc['hidden_size']}) before attn_hyper_connection, and edits sublayer output "
                    "projections in that hidden_size space where scalar injection_weights commute with output "
                    "projection (issue #1401)."
                ),
            }
        elif not mhc_block_input:
            raise ValueError(f"The model puts {streams} residual streams. Ablator resolves one stream per layer, "
                             "so the direction this edit reads is not the stream the model keeps (issue #135). "
                             "The mode that reads the row the model mixes the streams into is "
                             "`extract.mhc.collect_block_inputs` (issue #200), a library call the CLI does not "
                             "offer (issue #565).")
        else:
            multi_stream = {"streams": streams,
                            "read_as": ("the model keeps several streams, and this run read the row the model put them "
                                        "into, not one stream and not an average of them (issue #200, issue #135).")}
    else:
        multi_stream = {"streams": None,
                        "read_as": ("the config put no stream count, so the model is read as one stream: this is "
                                    "not read as a count the run named (issue #135).")}
    attn, mlp, fused, excluded = [], [], [], []
    attn_in: list[str] = []
    input_layers: set[int] = set()
    fused_qkv_audit: list[dict[str, Any]] = []
    mla_value_path_notes: list[dict[str, Any]] = []
    has_input_side = target_has_input_side(targets)
    active_input_suffixes = input_attention_suffixes_for_target(targets)
    count, count_named_by = expert_count_from(config)
    named_by = (f"the shape the parameter carries against the expert count {count_named_by}" if count is not None
                else "the shape the parameter carries, with no expert count put by the config or its text block")
    # Only the text decoder's layers are edited: a vision tower's `layers.N.self_attn.out_proj` carries the same
    # suffix and the same layer number, and editing it with the text layer's strength is not the edit the record
    # names (issue #259).
    decoder_path, _ = text_decoder_layers(model)
    decoder_prefix = f"{decoder_path}." if decoder_path else ""
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if decoder_prefix and not name.startswith(decoder_prefix):
            continue
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.dtype not in EDITABLE_WEIGHT_DTYPES:
            # A quantized layer (`FP8Linear` is an `nn.Linear`) holds the quantized values, not the weights: a
            # projection on them ignores the scales, so the direction stays (issue #965).
            raise ValueError(f"{name} holds its weight as {weight.dtype}, a quantized layer "
                             f"({type(module).__name__}). Ablator edits the BF16 weights; pass the unquantized "
                             "checkpoint (issue #965)")
        leaf = name.split(".")[-1]
        if leaf in ATTENTION_SUFFIXES:
            attn.append(name)
            continue
        if has_input_side and leaf in active_input_suffixes:
            # On MLA the projections named here read a low-rank latent, not the residual stream, so the input width
            # is not the length the direction carries and the projection cannot be formed on the module. The name is
            # matched, and the module is named as not reached instead of read as an edit on another axis (issue
            # #144, review round 2).
            hidden, hidden_named_by = hidden_size_from(model.config)
            if hidden is None:
                # A wrapper config puts the model's keys on its text block, so a reading that names the outer
                # block answers nothing here. Without a width the projection cannot be checked against the
                # direction, so the name is matched and the module is named as not read (issue #209's rule that a
                # key no block put answers nothing, issue #144 review round 8).
                excluded.append({"name": name, "kind": "input_projection",
                                 "reason": ("the config put no hidden width on any block, so this projection's "
                                            "input width is not checked against the direction the edit runs on "
                                            "(issue #144, review round 8)")})
                continue
            if int(hidden) == int(module.in_features):
                attn_in.append(name)
                layer = _decoder_layer_number(name)
                if layer is not None:
                    input_layers.add(layer)
                if targets == "out+v" and leaf == "kv_a_proj_with_mqa":
                    mla_value_path_notes.append({
                        "name": name,
                        "leaf": leaf,
                        "note": (
                            "MLA compressed-KV input projection `kv_a_proj_with_mqa` carries the shared KV latent "
                            "(feeding Value via kv_b_proj) alongside compressed K and RoPE k_R; included under "
                            "targets='out+v' as the residual-width MLA Value path while q_a_proj remains untouched "
                            "(issue #1407)."
                        ),
                    })
            else:
                excluded.append({"name": name, "kind": "input_projection",
                                 "reason": (f"the module reads {module.in_features} inputs, not the residual width "
                                            f"{hidden} the direction carries, so the input edit cannot be read on it "
                                            "(issue #144, review round 2)")})
            continue
        if targets == "out+v" and leaf in FUSED_QKV_SUFFIXES:
            info = fused_qkv_value_slice_info(config, module, leaf)
            info_with_name = {"name": name, **info}
            fused_qkv_audit.append(info_with_name)
            excluded.append({
                "name": name,
                "kind": "input_projection_fused_qkv_skipped",
                "slice_editable": info["weight_slice_editable"],
                "v_row_slice": info["v_row_slice"],
                "layout": info["layout"],
                "reason": info["reason"],
            })
            continue
        if targets == "out+v" and leaf in INPUT_QK_ONLY_SUFFIXES:
            excluded.append({
                "name": name,
                "kind": "input_projection_excluded_by_target",
                "reason": (
                    f"targets='out+v' (OV-priority mode) edits Value projections only and keeps `{leaf}` "
                    "bit-invariant (HaRD, arXiv:2612.37759, issue #1407); use explicit opt-in targets='out+qkv' "
                    "for Q/K/V comparison."
                ),
            })
            continue
        if has_input_side and _reads_the_residual_in_attention(model, name, module):
            # A projection in the attention block that reads the residual and carries a name the input side does
            # not edit is named, with the reason, so the record does not read the layer as edited on its input
            # side (issue #485).
            excluded.append({"name": name, "kind": "input_projection_not_named",
                             "reason": (f"{INPUT_PROJECTIONS_LEFT_OUT[leaf]}, so the input edit, which acts on "
                                        "every row, would change more than q, k and v (issue #485)"
                                        if leaf in INPUT_PROJECTIONS_LEFT_OUT else
                                        f"the module reads the residual inside the attention block, but `{leaf}` is "
                                        "not a name the input side reads for this target, so it was not edited "
                                        "(issue #485)")})
            continue
        kind = "gate" if is_gate(name) else classify_expert(name)
        if kind == "gate":
            excluded.append({"name": name, "kind": "gate",
                             "reason": "the gate multiplies the expert's output, so the edit writes no gate it "
                                       "did not read"})
            continue
        if not is_mlp_output(name):
            continue
        # A gate is not a projection the edit writes, so it is named as not reached whatever the scope says. An
        # expert the scope does not reach is named as excluded by the scope, not as a tensor the path happened to
        # skip because its type was not `nn.Linear` (issue #135).
        if kind == "gate" or not reaches(kind, moe_experts):
            excluded.append({"name": name, "kind": kind,
                             "reason": ("the gate multiplies the expert's output, so the edit writes no gate it "
                                        "did not read" if kind == "gate"
                                        else f"the scope {moe_experts!r} does not reach a {kind} expert")})
            continue
        mlp.append(name)
    scan = getattr(model, "named_parameters", None)
    if scan is None:
        # An object that carries no named_parameters was handed here, so no fused parameter was looked at. That
        # is not the same as a model that has no fused parameter, and the record names which side it is
        # (issue #132, #66).
        fused_note = "the caller handed an object with no named_parameters, so no fused parameter was looked at"
    else:
        for name, param in scan():
            if name.split(".")[-1] != "down_proj" or param.dim() != 3:
                continue
            if decoder_prefix and not name.startswith(decoder_prefix):
                continue
            if param.dtype not in EDITABLE_WEIGHT_DTYPES:
                # A fused expert tensor held as float8 or integers is quantized the same way (PR review round 2).
                raise ValueError(f"{name} holds its weight as {param.dtype}, a quantized parameter. Ablator edits "
                                 "the BF16 weights; pass the unquantized checkpoint (issue #965)")
            kind = classify_expert(name)
            if not reaches(kind, moe_experts):
                # A fused parameter is excluded by the scope the run named, not by the fact that it is not an
                # `nn.Linear`. The record has to say which of the two kept it out (issue #135).
                excluded.append({"name": name, "kind": kind,
                                 "reason": f"the scope {moe_experts!r} does not reach a {kind} fused parameter"})
                continue
            axis, note = expert_axis(param, count, named_by)
            side, side_named_by = fused_output_side(model_types_of(config))
            fused.append({"parameter": name, "axis": axis, "expert_count": count, "named": note,
                          "output_side": side, "output_side_named_by": side_named_by})
        fused_note = ("the model carries named_parameters and the scope reached no fused parameter"
                      if not fused else "the parameters named above")
    layers_without_input = []
    if has_input_side:
        output_layers = {_decoder_layer_number(name) for name in attn} - {None}
        layers_without_input = sorted(output_layers - input_layers)
    # The path the input side reads through, per module (issue #508). A run that read no input side names no path,
    # so the block is put as it was not read, not as a classification that found nothing.
    from .input_gain import INPUT_GAIN_RULE, input_gain_record

    input_gain_block: dict[str, Any] | None = None
    if has_input_side and attn_in and classify_input:
        width, _ = hidden_size_from(model.config)
        if width is not None:
            input_gain_block = input_gain_record(model, attn_in, int(width), mode=input_gain_mode,
                                                 verify=path_check)
    vlm_key_caveat = (
        "Multimodal/VLM config detected: HaRD's Key-space non-causality (arXiv:2612.37759) was verified on text "
        "LLMs, whereas VLMs exhibit Key row-identity effects on visual label switching (arXiv:2612.28565). "
        "Only text-decoder layers are edited; validate out+v vs out+qkv empirically on VLM tasks (issue #1407)."
        if (has_input_side and _is_vlm_config(config, decoder_path))
        else None
    )
    return {"attn": attn, "mlp": mlp, "fused": fused, "moe_experts": moe_experts,
            "fused_note": fused_note, "excluded": excluded,
            # The input side the run named, and the name family each module came from (issue #144, #1407). A run that
            # named `out` read no input side, which is not read as an input side that matched nothing.
            "attn_in": attn_in,
            "targets": targets,
            "targets_named_by": ("the flag the run named" if targets != "out" else
                                 "the run read the output side only; this is the rule every recorded run used, not "
                                 "a value the call named (issue #144)"),
            "input_side_named_by": (
                (
                    (
                        "the Value (OV) input projections including MLA shared-KV path `kv_a_proj_with_mqa` "
                        "(q_a_proj kept bit-invariant; NOTE: MLA `kv_a_proj_with_mqa` couples compressed K and k_R "
                        "with the Value latent so Keys are also altered on MLA layers; see `mla_value_path_notes`; "
                        "issue #1407)"
                        if mla_value_path_notes
                        else "the Value (OV) input projections (`v_proj`; k_proj & q_proj kept bit-invariant; "
                             "HaRD arXiv:2612.37759, issue #1407)"
                    )
                    if targets == "out+v"
                    else "the names the model put on the projections that read the residual (explicit opt-in QKV mode)"
                )
                if attn_in
                else "no input-side module was named by the target the run chose"
            ),
            # A hybrid model edits the input side only on the layers whose projections carry a name it reads for
            # this target, so the layers whose output side is edited and whose input side is not are named (#485).
            "layers_without_input_side": layers_without_input,
            "fused_qkv_audit": fused_qkv_audit,
            "mla_value_path_notes": mla_value_path_notes,
            "vlm_key_caveat": vlm_key_caveat,
            "streams": multi_stream,
            "block_input_mode": mhc_block_input,
            # The path the input side reads through, per module, with the rule this code put (issue #508). A run
            # that read no input side puts no block, which is not read as a classification that found no module.
            "input_gain": input_gain_block,
            "input_gain_rule": INPUT_GAIN_RULE if input_gain_block else (
                "no input side was read, so no path was classified (issue #508)"),
            "input_gain_named_by": ("the classification this code read per module (issue #508)" if input_gain_block
                                    else "the caller resolved the names alone, so no path was read (issue #600)"
                                    if has_input_side and attn_in and not classify_input
                                    else "no input-side module was named by the target the run chose, so no path was "
                                         "read"),
        }


def refuse_empty_input_side(modules: dict) -> None:
    """Raise when the run named the input side and no module carries it (issue #485, #1407).

    Every trial the search would run on the input side changes nothing, and the strength it picks would be recorded
    on no module, so the search does not start. `find_edit_modules` itself returns the empty side, so a reader that
    only names what a model carries still gets the record.
    """
    t = modules.get("targets")
    if not target_has_input_side(t) or modules.get("attn_in"):
        return
    left_out = [e["name"] for e in modules.get("excluded") or []
                if str(e.get("kind", "")).startswith("input_projection")]
    expected = input_attention_suffixes_for_target(t)
    fused_hint = (
        " Fused QKV projections are skipped under out+v to keep k_proj/q_proj bit-invariant; use explicit "
        "opt-in targets='out+qkv' to edit fused QKV tensors."
        if (t == "out+v" and modules.get("fused_qkv_audit"))
        else ""
    )
    raise ValueError(
        f"the run named the input side ({t}), but no projection in the text decoder carries a name "
        f"the input side reads ({', '.join(expected)}) at the residual width. Projections left out: "
        f"{left_out[:6]}.{fused_hint} (issue #485, #1407)"
    )


def refuse_empty_edit(modules: dict, model=None, hidden: int | None = None, input_active: bool = True,
                      excluded_layers: set[int] | None = None, mlp_active: bool = True) -> None:
    """Raise when the edit reaches no tensor at all (issue #673).

    The modules are found by their leaf names, so a model whose output projections carry other names (Phi's `dense`
    and `fc2`, GPT-NeoX's `dense` and `dense_4h_to_h`) reaches nothing on either side. Every trial would then leave
    the weights as they were, the KL gate would pass at any strength, and the saved weights would be the base model
    recorded as an applied edit. A fused parameter counts only when the edit writes it: its expert axis was decided
    and, once the direction's width `hidden` is known, its slice carries that width (`fused_entry_edits`, PR #737
    review round 1). The input side counts only when a strength can reach it: a run that fixed the input strength at
    0 writes nothing there (`input_active`). The linear layers' leaf names the decoder does carry are named, so the
    reader sees what the model calls its projections instead of an empty list.
    """
    def writes(entry: dict) -> bool:
        if model is None or not hasattr(model, "get_parameter"):
            return entry.get("axis") is not None
        return fused_entry_edits(model, entry, hidden)

    fused = [entry for entry in modules.get("fused") or [] if writes(entry)]
    if modules.get("attn") or modules.get("mlp") or (input_active and modules.get("attn_in")) or fused:
        # An edit that puts no strength on the MLP side writes nothing there, so its names are not read (review
        # round 5).
        if mlp_active:
            refuse_unread_mlp_output(model, modules.get("moe_experts") or "shared", excluded_layers)
        return
    seen: list[str] = []
    if model is not None and hasattr(model, "named_modules"):
        for name, module in model.named_modules():
            leaf = name.split(".")[-1]
            if isinstance(module, torch.nn.Linear) and leaf not in seen:
                seen.append(leaf)
    raise ValueError(
        "the edit reaches no tensor: no linear layer carries a name the output side reads "
        f"({', '.join(ATTENTION_SUFFIXES + MLP_SUFFIXES)}), no input-side projection is written and no fused expert "
        "parameter the edit can write, so every strength would leave the weights unchanged"
        + ("" if input_active or not modules.get("attn_in") else
           " (the input side carries projections, and the run fixed its strength at 0)")
        + ". The model's linear "
        f"layers are named {seen[:12] if seen else 'nothing that could be read'} (issue #673)")


def refuse_unread_mlp_output(model, moe_experts: str = "shared", excluded_layers: set[int] | None = None) -> None:
    """Raise when a decoder layer's MLP block holds no output projection this code reads (issue #976).

    Each dense or shared MLP block of the text decoder is read on its own, so a layer whose MLP output carries a name
    this code does not read is refused even when other layers, or a fused expert, are reached: the edit would leave
    that layer's MLP side as it was while the strength searched for the MLP side is recorded for every layer. A block
    the scope `moe_experts` leaves out is not read, whatever its output is named (review round 2). A routed expert is
    not read either, as the scope decides whether it is reached; a gate or a router is not a projection the edit
    writes. A layer the run took out of the edit set (`excluded_layers`) is not written, so it is not read either
    (review round 4).
    """
    if model is None or not hasattr(model, "named_modules"):
        return
    skip = {int(layer) for layer in (excluded_layers or ())}
    decoder_path, _ = text_decoder_layers(model)
    prefix = f"{decoder_path}." if decoder_path else ""
    blocks: dict[str, dict] = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or (prefix and not name.startswith(prefix)):
            continue
        parts = name.split(".")
        at = next((i for i, part in enumerate(parts[:-1]) if part in MLP_BLOCK_NAMES), None)
        if at is None or _decoder_layer_number(name) is None or _decoder_layer_number(name) in skip:
            continue
        kind = classify_expert(name)
        # A router, and any layer inside one, picks experts; it is not a projection the edit writes (review round 3).
        routing = any(part == "router" or part.endswith("_router") for part in parts[at + 1:])
        if is_gate(name) or routing or kind == "routed" or not reaches(kind, moe_experts):
            continue
        block = blocks.setdefault(".".join(parts[:at + 1]), {"read": False, "leaves": []})
        block["read"] = block["read"] or is_mlp_output(name)
        if parts[-1] not in block["leaves"]:
            block["leaves"].append(parts[-1])
    unread = {path: sorted(block["leaves"]) for path, block in blocks.items() if not block["read"]}
    if unread:
        first = sorted(unread)[0]
        raise ValueError(
            f"{len(unread)} MLP block(s) carry no output projection this code reads ({first} holds "
            f"{', '.join(unread[first])}; the output side reads {', '.join(MLP_SUFFIXES)} and "
            + ", ".join(f"{parent}.{leaf}" for leaf, parents in MLP_OUTPUT_BY_PARENT.items() for parent in parents)
            + "), so the edit would leave their MLP side as it was while the strength searched for the MLP side is "
            "recorded for every layer (issue #976)")


def refuse_input_gain_modules(modules: dict, can_edit: set[str] | None = None) -> None:
    """Raise when the run read the input side under `auto` and the classification refused a module it named (issue
    #508).

    A run that named `ignore` runs the formula issue #144 wrote for comparison, so it is not refused here: the
    record names the mode the flag put, and a refused reading is named as the classification's decision, not as an
    edit that ran on a gain it could not read.

    `can_edit` names the modules the run can put an input strength on. A module outside that set writes nothing, so
    its refused reading is named in the record without stopping a run that edits the output side only (issue #508,
    review round 7). None means every module the classification named can be edited.
    """
    block = modules.get("input_gain") or {}
    refused = block.get("refused") or {}
    if not refused:
        return
    if can_edit is not None:
        refused = {n: r for n, r in refused.items() if n in can_edit}
        if not refused:
            return
    names = sorted(refused)
    raise ValueError("the run read the input side under `auto`, and the classification refused "
                     f"{len(names)} module(s) it named ({', '.join(names[:6])}): {refused[names[0]]} (issue #508)")


def _decoder_layer_number(name: str) -> int | None:
    """The decoder layer a module name puts, read from the `layers.N.` part, or None (issue #485)."""
    parts = name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part in ("layers", "h", "blocks") and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _reads_the_residual_in_attention(model, name: str, module) -> bool:
    """Whether a linear module sits in an attention block and reads the residual width (issue #485)."""
    parts = name.split(".")[:-1]
    if not any("attn" in part.lower() or "attention" in part.lower() for part in parts):
        return False
    hidden, _ = hidden_size_from(model.config)
    return hidden is not None and int(module.in_features) == int(hidden)


def module_breakdown(model, moe_experts: str = "shared", targets: str = "out") -> dict:
    """Which sublayers the edit can reach, by leaf name (hybrid models mix them) (issue #66, #132, #144).

    A fused expert parameter is not a module, so it is not counted here: `expert_breakdown` names the parameters
    the scope reaches and the axis the shape decided, apart from the module counts.

    The input side is counted under its own name. A run that read the output side only counted no input module,
    which is not read as an input side that matched nothing (issue #144).
    """
    editable = find_edit_modules(model, moe_experts, targets=targets)
    counts = {}
    for names in (editable["attn"], editable["mlp"], editable.get("attn_in") or []):
        for n in names:
            leaf = n.split(".")[-1]
            counts[leaf] = counts.get(leaf, 0) + 1
    return counts


def fused_not_read(modules: dict, alphas_by_layer: dict[int, float]) -> dict[str, str]:
    """The fused parameters the scope reached, the shape could not name the axis for, and the strengths reach
    (issue #132, PR #167 review round 5).

    A parameter the strengths do not reach was not supposed to change, so a write that named it as a target it
    could not read would reject a reproduction that did what the run asked for. The mapping is what the record
    has to carry: without it a reader sees a failed reproduction and cannot tell which parameter decided it.
    """
    return {entry["parameter"]: entry["named"]["read_as"] for entry in (modules.get("fused") or [])
            if entry["axis"] is None and alphas_by_layer.get(_layer_index(entry["parameter"]), 0.0) != 0.0}


def expert_breakdown(model, moe_experts: str = "shared") -> dict:
    """Which expert kinds the scope reaches, and which fused parameters can be read as one tensor per expert
    (issue #132).

    The kind is read from the name, because a shared expert and a routed expert hold the same shape. A fused
    parameter whose shape names the expert axis on exactly one dim is listed as decided; a shape that matches the
    expert count on no dim, or on more than one, is listed as not decided instead of picking an axis.
    """
    editable = find_edit_modules(model, moe_experts)
    by_kind: dict[str, int] = {}
    for name in editable["mlp"]:
        kind = classify_expert(name)
        by_kind[kind] = by_kind.get(kind, 0) + 1
    excluded = editable.get("excluded") or []
    gates = sorted(e["name"] for e in excluded if e["kind"] == "gate")
    by_excluded_kind: dict[str, int] = {}
    for entry in excluded:
        by_excluded_kind[entry["kind"]] = by_excluded_kind.get(entry["kind"], 0) + 1
    decided = sorted(e["parameter"] for e in editable["fused"] if e["axis"] is not None)
    not_decided = sorted(e["parameter"] for e in editable["fused"] if e["axis"] is None)
    return {
        "scope": moe_experts,
        "modules_by_kind": by_kind,
        "fused_parameters_named": len(editable["fused"]),
        "fused_axis_decided": decided,
        "fused_axis_not_decided": not_decided,
        # The names the scope kept out are counted apart from the names it reached, so a run that reached nothing
        # on the MLP side is not read as a run that edited a dense MLP (issue #135).
        "excluded_by_kind": by_excluded_kind,
        "excluded_names": sorted(excluded, key=lambda e: e["name"]),
        "gates_named": gates,
        "read_as": ("the parameters the shape decided" if decided else
                    ("no fused parameter could be read as one tensor per expert" if editable["fused"]
                     else "the scope named no fused parameter")),
        # A fused parameter with a decided axis is an MLP-side target the edit reaches, so a run whose only MLP-side
        # names are fused parameters is read as reaching the MLP side (issue #135, PR #168 review round 1).
        "mlp_side_reached": bool(editable["mlp"]) or bool(decided),
    }


def _layer_index(module_name: str) -> int:
    """Extract the decoder-layer index from a name like 'model.layers.5.mlp.down_proj'."""
    parts = module_name.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts):
            return int(parts[i + 1])
    raise ValueError(f"Cannot parse layer index from module name: {module_name}")


def _expert_index(module_name: str) -> int | None:
    """Extract the routed expert index from a name like 'model.layers.0.mlp.experts.3.down_proj' (issue #1129)."""
    parts = module_name.split(".")
    for i, part in enumerate(parts[:-1]):
        if (part == "experts" or part.startswith("routed_expert")) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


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


def _col_norms(W: torch.Tensor, chunk_rows: int = 256) -> torch.Tensor:
    """Per-column L2 norms reduced in float32, read a block of rows at a time (issue #258).

    The columns are the input side of the weight. The projection acts on the rows (the residual side), so a
    rescale per column keeps the projected direction out, where a rescale per row puts some of it back.
    """
    total = torch.zeros(W.shape[1], dtype=torch.float32, device=W.device)
    for start in range(0, W.shape[0], chunk_rows):
        block = W[start:start + chunk_rows].to(torch.float32)
        total += (block * block).sum(dim=0)
    return total.sqrt()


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


class _OverlayWeightsMap(dict):
    """A hook's weights map that holds only the entries a run wrote, over the lazy map it replaced (issue #248,
    PR #315 review round 1).

    A disk offload reads each value from its file on lookup, so a new tensor comes back every time and a write into
    it is lost. Rekeying the whole map into a plain dict keeps every tensor of the hook's module in RAM, which a
    disk-offloaded model is offloaded to avoid. The overlay keeps the entries put into it and reads every other
    entry from the lazy map, as before.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base

    def __missing__(self, key):
        return self.base[key]

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self.base

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def _plain_weights_map(hook, module):
    """The hook's map as one a write can land on: a plain dict stays as it is, and a lazy reader is wrapped in an
    overlay that holds only the entries put into it (issue #248, PR #315 review round 1). `module` is kept for the
    callers that name the hook's owner."""
    if isinstance(hook.weights_map, dict):
        return hook.weights_map
    return _OverlayWeightsMap(hook.weights_map)


def _held_entry(weights_map, key):
    """The entry the map holds for `key`, put into an overlay first, so a write into it is what the next lookup
    returns (issue #248)."""
    if isinstance(weights_map, _OverlayWeightsMap) and not dict.__contains__(weights_map, key):
        weights_map[key] = weights_map.base[key]
    return weights_map[key]


def edit_tensor(model, module_name: str, hold: bool = True):
    """The tensor edits must land on: the module's param, or the hook's weights_map
    entry when the module was offloaded (its param is meta without data)."""
    mod = model.get_submodule(module_name)
    W = getattr(mod, "weight", None)
    if W is None or W.device.type != "meta":
        return W
    # The same read `edit_param` makes: a lazy reader (a safetensors-indexed offload) answers a new tensor per
    # lookup, so the hook's map is rekeyed to a plain dict first. Returning the lookup without it handed the edit a
    # tensor the hook does not hold, and the next forward read the weight as it was (issue #248).
    return edit_param(model, f"{module_name}.weight", hold=hold)


def offload_holds(model, param_name: str) -> bool:
    """Whether an offload hook holds the value of a meta parameter, asked of the hook's map without loading it (PR
    #610 review round 4). A map that cannot answer membership is read as holding it, as `edit_param` would try."""
    owner, key = _hook_owner(model, param_name)
    if owner is None:
        return False
    weights_map = getattr(owner._hf_hook, "weights_map", None)
    if weights_map is None:
        # A hook with no map holds no value, and `edit_param` hands back the placeholder (PR #610 review round 6).
        return False
    try:
        if isinstance(weights_map, dict):
            return key in weights_map
        # Accelerate's maps inherit `Mapping.__contains__`, which fetches the value; their iteration names the keys
        # without loading any. A prefixed map iterates the full names its `prefix` puts in front of the key (PR #610
        # review round 5).
        return f"{getattr(weights_map, 'prefix', '')}{key}" in set(iter(weights_map))
    except (TypeError, KeyError, IndexError):
        # A map whose iteration falls back to indexing cannot answer membership either (issue #975).
        return True


def edit_param(model, param_name: str, hold: bool = True):
    """The tensor an edit has to land on for a parameter name, not a module name (issue #132).

    `edit_tensor` reads a module's `weight`. A fused expert parameter is named by the parameter itself, so the
    offload hook has to be looked up with the full parameter name. A lazy reader answers a new tensor per lookup,
    so the rekey has to be installed on the hook before the tensor is handed back: writing into a tensor the hook
    does not hold would be recorded as an edit while the next forward reads the original weight (issue #132,
    PR #167 review round 1, following the rule issue #149 set for the adapter path). The caller writes through
    whatever this returns and records which side it wrote into.

    `hold=False` is a read that writes nothing: the map is not rekeyed and the tensor is not kept, so a caller that
    only reads (an adapter export) does not load a disk-offloaded module into RAM (PR #315 review round 2).
    """
    param = model.get_parameter(param_name)
    if param is None or param.device.type != "meta":
        return param
    owner, key = _hook_owner(model, param_name)
    if owner is None:
        return param
    hook = owner._hf_hook
    if not hold:
        # A read that writes nothing does not have to keep the tensor: the value is read from the map as it stands,
        # so a disk-offloaded weight read only to export an adapter goes back to disk afterwards (PR #315 review
        # round 2).
        try:
            return hook.weights_map[key]
        except (KeyError, TypeError):
            return param
    plain = _plain_weights_map(hook, owner)
    hook.weights_map = plain
    try:
        return _held_entry(plain, key)
    except (KeyError, TypeError):
        return param


def edit_bias(model, module_name: str, hold: bool = True):
    """The bias an edit has to land on for a module, or None when the module has no bias (issue #262).

    The hook projects the module's whole output, the bias included, so a weight edit that left the bias would keep
    its component along the direction. The offloaded case reads the hook's map entry, as `edit_tensor` does.
    """
    mod = model.get_submodule(module_name)
    b = getattr(mod, "bias", None)
    if not isinstance(b, torch.Tensor):
        return None
    if b.device.type != "meta":
        return b
    return edit_param(model, f"{module_name}.bias", hold=hold)


def fused_bias_name(parameter: str) -> str:
    """The name a fused down_proj keeps its per-expert bias under (GPT-OSS: `experts.down_proj_bias`)."""
    return f"{parameter}_bias"


def fused_bias(model, parameter: str, hold: bool = True):
    """The per-expert bias a fused parameter carries, or None when it carries none (issue #262)."""
    name = fused_bias_name(parameter)
    try:
        model.get_parameter(name)
    except AttributeError:
        return None
    return edit_param(model, name, hold=hold)


def project_out_vector(b: torch.Tensor, r: torch.Tensor, alpha: float,
                       gamma: torch.Tensor | None = None, *,
                       post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                       post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                       post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> torch.Tensor:
    """`D^-1 (I - alpha r r^T) D b` (or its ridge-regularized oblique projection under `post_norm_mode='ridge'`,
    issue #1402): the projection a bias takes, the arithmetic the weight takes on one column (issue #262).
    The norm modes rescale a weight's input columns, which a bias does not have, so none applies."""
    # The row is read at the precision the weight path computes in, so the bias and the weight take the same
    # projection operator: rounding the row to the bias's dtype here would put a different projection on the bias
    # than the one the edit applies to the weight, and the bias could put part of the direction back
    # (issue #299, review round 3). The bias is put back into its own dtype at the write.
    return project_out_rows(
        b.unsqueeze(-1), r.to(projection_compute_dtype(b, gamma)), alpha, gamma,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    ).squeeze(-1)


def _anchor_bias_shift_f64(
    mu_safe: torch.Tensor,
    rows: torch.Tensor,
    alpha: float,
    gamma: torch.Tensor | None = None,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> torch.Tensor:
    """Compute the constant residual-stream anchor term `alpha * A (R mu_safe)` in float64 (issue #940, #1402)."""
    if mu_safe.dim() != 1:
        raise ValueError(f"anchor_mean (mu_safe) must be a 1D tensor (hidden,), got shape {tuple(mu_safe.shape)}")
    r2d = rows if rows.dim() == 2 else rows.unsqueeze(0)
    if int(mu_safe.shape[0]) != int(r2d.shape[-1]):
        raise ValueError(
            f"anchor_mean width {int(mu_safe.shape[0])} does not match direction width {int(r2d.shape[-1])}"
        )
    if not torch.isfinite(mu_safe).all():
        raise ValueError("anchor_mean (mu_safe) contains non-finite values")
    mu64 = mu_safe.detach().to(device=r2d.device, dtype=torch.float64)
    r64 = r2d.detach().to(dtype=torch.float64)
    # Coeffs = R mu_safe (k,). With post-norm gain gamma, left = A^T satisfies (R diag(gamma)) A = I_k,
    # so gamma * (alpha * coeffs @ left) has exact projection alpha * (R mu_safe) along R (issue #1402).
    coeffs = r64 @ mu64
    if gamma is not None:
        g64 = gamma.detach().to(device=coeffs.device, dtype=torch.float64)
        left64 = post_norm_left_factors(
            r64, g64,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        return float(alpha) * (coeffs @ left64)
    return float(alpha) * (coeffs @ r64)


def anchor_bias_shift(
    mu_safe: torch.Tensor,
    rows: torch.Tensor,
    alpha: float,
    gamma: torch.Tensor | None = None,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> torch.Tensor:
    """Constant residual-stream bias shift `+ alpha * A (R mu_safe)` for mean-anchored projection (issue #940, #1402).

    For a single unit direction `r`, this equals `+ alpha * (mu_safe . r) * a` where `a = D^-1 r` in `exact` mode
    or the ridge-regularized oblique left factor satisfying `(gamma * r) . a = 1` in `ridge` mode.
    Adding this shift once per edited layer to an unconditional residual-writing bias turns origin-anchored weight
    projection `(I - alpha R^T R) W` into exact mean-anchored projection `y <- y - alpha R^T R (y - mu_safe)`.
    """
    out_dtype = mu_safe.dtype if mu_safe.is_floating_point() else torch.float32
    return _anchor_bias_shift_f64(
        mu_safe, rows, alpha, gamma,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    ).to(device=mu_safe.device, dtype=out_dtype)


def _resolve_anchor_mean_for_layer(
    anchor_mean: torch.Tensor | Mapping[int, torch.Tensor] | None,
    layer: int,
    hidden: int,
    num_layers: int | None,
) -> torch.Tensor | None:
    """Resolve the per-layer harmless mean vector `mu_safe` (shape `(hidden,)`) for `layer` (issue #940)."""
    if anchor_mean is None:
        return None
    if isinstance(anchor_mean, Mapping):
        vec = anchor_mean.get(layer)
        if vec is None:
            vec = anchor_mean.get(str(layer))
        if vec is None:
            return None
        if not isinstance(vec, torch.Tensor) or vec.dim() != 1 or int(vec.shape[0]) != int(hidden):
            raise ValueError(
                f"anchor_mean[{layer}] must be a 1D tensor of length {hidden}, "
                f"got {tuple(vec.shape) if isinstance(vec, torch.Tensor) else type(vec).__name__}"
            )
        if not torch.isfinite(vec).all():
            raise ValueError(f"anchor_mean[{layer}] contains non-finite values")
        return vec
    if not isinstance(anchor_mean, torch.Tensor):
        raise ValueError(
            f"anchor_mean must be a torch.Tensor or Mapping[int, torch.Tensor], got {type(anchor_mean).__name__}"
        )
    if anchor_mean.dim() == 1:
        if int(anchor_mean.shape[0]) != int(hidden):
            raise ValueError(
                f"anchor_mean width {int(anchor_mean.shape[0])} does not match direction width {int(hidden)}"
            )
        if not torch.isfinite(anchor_mean).all():
            raise ValueError("anchor_mean contains non-finite values")
        return anchor_mean
    if anchor_mean.dim() == 2:
        if int(anchor_mean.shape[1]) != int(hidden):
            raise ValueError(
                f"anchor_mean width {int(anchor_mean.shape[1])} does not match direction width {int(hidden)}"
            )
        if num_layers is not None and int(anchor_mean.shape[0]) == int(num_layers) + 1:
            idx = int(layer) + 1
        else:
            idx = int(layer)
        if idx < 0 or idx >= int(anchor_mean.shape[0]):
            return None
        vec = anchor_mean[idx]
        if not torch.isfinite(vec).all():
            raise ValueError(f"anchor_mean[{idx}] (layer {layer}) contains non-finite values")
        return vec
    raise ValueError(f"anchor_mean must be 1D or 2D tensor, got shape {tuple(anchor_mean.shape)}")


def bias_energy_by_row(b: torch.Tensor, rows: torch.Tensor, alpha: float, gamma: torch.Tensor | None, *,
                       post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                       post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                       post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> list[float]:
    """`alpha^2 * ||a_j||^2 * (r_j^T D b)^2` per basis row: what the projection takes from the bias."""
    r32 = rows.to(device=b.device, dtype=torch.float32)
    b32 = b.detach().to(torch.float32)
    if gamma is not None:
        g32 = gamma.to(device=b.device, dtype=torch.float32)
        left = post_norm_left_factors(
            r32, g32,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        along = r32 @ (g32 * b32)
    else:
        left, along = r32, r32 @ b32
    return (float(alpha) ** 2 * (left ** 2).sum(dim=1) * along ** 2).tolist()


def _sync_model_hot_experts(model, undo=None, *, module: str | None = None) -> None:
    """Keep pinned host maps, fixed-address GPU anchor slots, GPU-resident hot-expert pools, and 2-split CUDA Graph
    slot caches synchronized with in-place CPU weight edits and undo restores (issue #1112, #1415)."""
    from ..expert_offload import sync_hot_experts

    sync_hot_experts(model, module=module)
    if undo is not None and hasattr(undo, "add_post_restore"):
        undo.add_post_restore(lambda m=model: sync_hot_experts(m), key=("hot_experts", id(model)))


def fused_bias_projection(model, parameter: str, experts: int, rows: torch.Tensor, r: torch.Tensor,
                          alpha: float, gain: torch.Tensor | None, undo=None,
                          skip_experts: set[int] | None = None, *,
                          post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                          post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                          post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> dict | None:
    """Project each expert's bias a fused parameter carries, and say how it was read (issue #262).

    The bias is `(experts, hidden)`: the axis that holds the expert count is the expert axis and the other has to
    be the hidden side. A shape that names neither is not written, and the record says so.
    """
    b = fused_bias(model, parameter)
    if b is None:
        return None
    skip = skip_experts or set()
    if len(skip) >= experts and all(i in skip for i in range(experts)):
        return None
    name = fused_bias_name(parameter)
    if b.device.type == "meta":
        return {"parameter": name, "projected": False,
                "reason": "the bias is meta, so the tensor the forward reads was not read"}
    hidden = rows.shape[-1]
    axes = [i for i, size in enumerate(b.shape) if size == experts]
    if b.dim() != 2 or len(axes) != 1 or b.shape[1 - axes[0]] != hidden:
        return {"parameter": name, "projected": False, "shape": [int(s) for s in b.shape],
                "reason": f"the shape does not read as ({experts} experts, {hidden} hidden), so the bias is not "
                          "written"}
    axis = axes[0]
    b_gain = gain.to(device=b.device) if gain is not None else None
    energy = [0.0] * rows.shape[0]
    if undo is not None:
        # The bias is written one expert at a time, so the record keeps it whole first (issue #1046).
        undo.hold(b)
    try:
        with torch.no_grad():
            moved = torch.moveaxis(b, axis, 0)
            for i in range(moved.shape[0]):
                if i in skip:
                    continue
                for j, v in enumerate(bias_energy_by_row(
                    moved[i], rows, alpha, b_gain,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                )):
                    energy[j] += v
                moved[i].copy_(project_out_vector(
                    moved[i].detach().clone(), r.to(device=b.device), alpha, b_gain,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                ).to(b.dtype))
    finally:
        mod_name = parameter.rsplit(".", 1)[0] if "." in parameter else None
        _sync_model_hot_experts(model, undo=undo, module=mod_name)
    return {"parameter": name, "projected": True, "axis": int(axis),
            "removed_energy_by_row": [round(v, 6) for v in energy]}


# The rule a bias is read under. An edit on a model whose reached modules carry a bias records it, so a run made
# before the bias took the projection, whose edit left the bias as stored, is not pooled with or reproduced as the
# weights this code writes (issue #262, PR #330 review round 1).
BIAS_RULE = "the bias takes the projection its weight takes (issue #262)"


def biases_in_reach(model, modules: dict, attn_strengths: dict | None = None,
                    mlp_strengths: dict | None = None, hidden: int | None = None) -> list[str]:
    """The biases of the modules and fused parameters the scope reaches, which this code projects (issue #262).

    With the per-layer strengths, a bias on a layer its side runs at zero is not reached: the edit leaves it as
    stored under either rule (PR #330 review round 2). Without them every bias the scope names is counted.
    """
    def reached(kind: str, name: str) -> bool:
        strengths = attn_strengths if kind == "attn" else mlp_strengths
        return strengths is None or float(strengths.get(_layer_index(name), 0.0)) != 0.0

    names = []
    for kind in ("attn", "mlp"):
        for name in modules.get(kind) or []:
            if reached(kind, name) and isinstance(getattr(model.get_submodule(name), "bias", None), torch.Tensor):
                names.append(f"{name}.bias")
    for entry in modules.get("fused") or []:
        if (fused_entry_edits(model, entry, hidden) and reached("mlp", entry["parameter"])
                and fused_bias(model, entry["parameter"], hold=False) is not None):
            names.append(fused_bias_name(entry["parameter"]))
    return sorted(names)


# The rows a bias is read against under a per-layer stack. An edit made before issue #713 projected the bias on every
# row of the stack while the weight took its layer's row, so a per-layer run that names the rule is not pooled with
# one that does not (PR #786 review round 1).
BIAS_ROWS_RULE = "under a per-layer stack a bias is projected on its layer's own row, as its weight is (issue #713)"


def bias_rule_cannot_be_read(edit_cfg: dict, reached) -> str | None:
    """Why this code cannot write the weights an edit record names on the biases it reaches, or None (issue #262)."""
    if not reached:
        return None
    if (edit_cfg or {}).get("bias_rule") != BIAS_RULE:
        return (f"the record names no bias rule, and this code projects {len(reached)} bias(es) the scope reaches "
                "that the recorded edit left as stored, so the weights it writes are not the weights the record "
                "names")
    return None


def refuse_unread_postnorm(model) -> None:
    """Raise when the decoder layers carry a post-norm the family table does not name (issue #380).

    An edit without the correction leaves the direction in the update the residual takes, and the record would
    only say `post_norm_correction: False`, so the family is named and the call stops instead.
    """
    model_type = (getattr(getattr(model, "config", None), "model_type", "") or "").lower()
    if model_type in POSTNORM_NORMS:
        return
    _, found = text_decoder_layers(model)
    held = sorted({attr for layer in (found or []) for attr in POSTNORM_MARKERS
                   if getattr(layer, attr, None) is not None})
    if held:
        raise ValueError(f"The decoder layers of {model_type or 'this model'} carry {', '.join(held)}, a norm on "
                         "the sublayer output, but the post-norm correction is not read for this family, so an edit "
                         "would leave the direction in the update the residual takes (issue #380)")


def resolve_gammas(model, modules: dict[str, list[str]]) -> dict[str, dict[int, torch.Tensor | None]]:
    """Per-sublayer RMSNorm gain vectors for post-norm architectures.

    Each side's update passes the norm `POSTNORM_NORMS` names for the family. Returns {} for pre-norm
    architectures. A layer that carries a post-norm the table does not name for its family, or a Gemma 4 MoE layer
    whose MLP side passes a norm of a sum, is refused by name: editing it without the correction would leave the
    direction in the update with nothing in the record saying so (issue #380).
    """
    model_type = (getattr(model.config, "model_type", "") or "").lower()
    norms = POSTNORM_NORMS.get(model_type)
    if norms is None:
        refuse_unread_postnorm(model)
        return {}
    layers = _decoder_layer_list(model)
    summed = {i for i, layer in enumerate(layers)
              if any(getattr(layer, attr, None) is not None for attr in POSTNORM_SUM_MARKERS)}
    out: dict[str, dict] = {"attn": {}, "mlp": {}}
    for kind in ("attn", "mlp"):
        for name in modules[kind]:
            idx = _layer_index(name)
            if kind == "mlp" and idx in summed:
                # No gain is handed for this side; an edit that reaches it is refused by `refuse_not_exact`, and
                # the attention side of the same layer is still read exactly (PR #418 review round 1).
                out.setdefault("mlp_not_exact", {})[idx] = (
                    f"the MLP side of layer {idx} of {model_type} passes a norm of the dense MLP's and the experts' "
                    "outputs summed, so no single gain makes the projection exact")
                continue
            ln = getattr(layers[idx], norms[kind], None)
            # A norm built without a scale applies no gain, so the plain projection is the exact one.
            out[kind][idx] = _gain(model, ln) if getattr(ln, "weight", None) is not None else None
    if modules.get("fused"):
        # Fused MoE expert tensors also sit on the MLP side: resolve their post-norm gain (or refuse summed layers)
        # even when a layer carries no separate nn.Linear MLP module (issue #1268).
        for entry in modules["fused"]:
            idx = _layer_index(entry["parameter"])
            if idx in summed:
                out.setdefault("mlp_not_exact", {}).setdefault(idx, (
                    f"the experts of layer {idx} of {model_type} pass a norm of the dense MLP's and the experts' "
                    "outputs summed, so no single gain makes the projection exact"))
                continue
            if idx not in out["mlp"]:
                ln = getattr(layers[idx], norms["mlp"], None)
                out["mlp"][idx] = _gain(model, ln) if getattr(ln, "weight", None) is not None else None
    return out


def validate_post_norm_options(
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> tuple[str, float, float | None]:
    """Validate post-norm gain correction hyperparameters (issue #1402)."""
    if post_norm_mode not in POSTNORM_GAIN_MODES:
        raise ValueError(
            f"post_norm_mode must be one of {POSTNORM_GAIN_MODES}, got {post_norm_mode!r} (issue #1402)"
        )
    if (isinstance(post_norm_ridge_factor, bool)
            or not isinstance(post_norm_ridge_factor, (int, float))
            or not math.isfinite(float(post_norm_ridge_factor))
            or float(post_norm_ridge_factor) < 0.0):
        raise ValueError(
            f"post_norm_ridge_factor must be a finite number >= 0.0, got {post_norm_ridge_factor!r} (issue #1402)"
        )
    if post_norm_max_condition is not None:
        if (isinstance(post_norm_max_condition, bool)
                or not isinstance(post_norm_max_condition, (int, float))
                or not math.isfinite(float(post_norm_max_condition))
                or float(post_norm_max_condition) < 1.0):
            raise ValueError(
                f"post_norm_max_condition must be None or a finite number >= 1.0, got "
                f"{post_norm_max_condition!r} (issue #1402)"
            )
        max_cond: float | None = float(post_norm_max_condition)
    else:
        max_cond = None
    return post_norm_mode, float(post_norm_ridge_factor), max_cond


def refuse_not_exact(
    gammas: dict | None,
    kind: str,
    layer: int,
    alpha: float,
    check_gain: bool = True,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
    rows: torch.Tensor | None = None,
) -> None:
    """Raise when an edit reaches a side whose post-norm correction cannot be exact or numerically usable
    (issue #380, #975, #1402).

    A side with no strength is not edited, so it is not refused: an attention-only edit on a Gemma 4 MoE layer
    reads its attention gain exactly (PR #418 review round 1).
    """
    mode, ridge_factor, max_cond = validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )
    reason = ((gammas or {}).get("mlp_not_exact") or {}).get(layer) if kind == "mlp" else None
    if reason and float(alpha) != 0.0:
        raise ValueError(f"{reason}, and the edit runs it at strength {alpha}: it would leave the direction in the "
                         "update the residual takes (issue #380)")
    gain = (((gammas or {}).get(kind) or {}) if kind in ("attn", "mlp") else {}).get(layer)
    if check_gain and isinstance(gain, torch.Tensor) and float(alpha) != 0.0:
        read = output_gain_read(
            gain,
            post_norm_mode=mode,
            post_norm_ridge_factor=ridge_factor,
            post_norm_max_condition=max_cond,
        )
        if not read["finite"]:
            raise ValueError(
                f"the post-norm gain of the {kind} side of layer {layer} has an entry that is not finite, "
                f"so the post-norm correction cannot be applied, and the edit runs the side at strength {alpha} "
                f"(issue #975)"
            )
        if mode == "exact":
            if not read["divisible"]:
                raise ValueError(
                    f"the post-norm gain of the {kind} side of layer {layer} has "
                    f"an entry {read['min_abs']} under the floor {GAIN_FLOOR}"
                    f", so `1/g` is not a factor this code can name, and the edit runs the side at strength "
                    f"{alpha} (issue #975)"
                )
        else:
            if not read["usable"]:
                raise ValueError(
                    f"the post-norm gain of the {kind} side of layer {layer} has "
                    f"max_abs={read['max_abs']}, rms={read['rms']} under the floor {GAIN_FLOOR}"
                    + (f" (ridge delta={read['delta']})" if mode == "ridge" else "")
                    + f", so post-norm mode {mode!r} cannot form a valid correction at strength {alpha} "
                    f"(issue #975, #1402)"
                )
            if mode == "ridge" and rows is not None and torch.is_tensor(rows) and rows.dim() >= 1:
                # Verify that B = R diag(gamma) is non-singular so the oblique projector M = B tilde_A is invertible.
                post_norm_left_factors(
                    rows.to(device=gain.device, dtype=torch.float32),
                    gain.to(dtype=torch.float32),
                    post_norm_mode=mode,
                    post_norm_ridge_factor=ridge_factor,
                    post_norm_max_condition=max_cond,
                )


def output_gain_read(
    gain: torch.Tensor,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> dict:
    """The smallest/largest entries, RMS, raw condition, ridge delta, and effective amplification of a post-norm
    gain the output side corrects by (issue #975, #1402).

    Under `post_norm_mode='ridge'` (default, arXiv:2611.17846 App. B.2), delta = max(ridge_factor * rms(gamma),
    max|gamma| / max_condition) bounds the effective inverse amplification while preserving exact post-norm
    cancellation B A = I_k. Under `post_norm_mode='exact'`, raw `1/g` requires `min_abs >= GAIN_FLOOR`.
    """
    from .input_gain import GAIN_CONDITION_LIMIT

    mode, ridge_factor, max_cond = validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )
    values = gain.detach().reshape(-1).abs().to(torch.float64)
    if values.numel() == 0 or not bool(torch.isfinite(values).all()):
        return {
            "min_abs": None,
            "max_abs": None,
            "rms": None,
            "condition": float("inf"),
            "divisible": False,
            "finite": False,
            "usable": False,
            "over_condition_limit": True,
            "mode": mode,
            "ridge_factor": (ridge_factor if mode == "ridge" else None),
            "max_condition": max_cond,
            "delta": None,
            "effective_amplification": float("inf"),
            "condition_capped": False,
        }
    smallest = float(values.min().item())
    largest = float(values.max().item())
    rms = float(torch.sqrt((values * values).mean()).item())
    condition = largest / smallest if smallest > 0 else float("inf")
    divisible = smallest >= GAIN_FLOOR
    nonzero = largest >= GAIN_FLOOR and rms >= GAIN_FLOOR

    if mode == "ridge":
        delta_ridge = ridge_factor * rms
        delta_cond = (largest / max_cond) if max_cond is not None else 0.0
        delta = max(delta_ridge, delta_cond)
        condition_capped = bool(max_cond is not None and delta_cond > delta_ridge)
        if not nonzero:
            eff_amp = float("inf")
            usable = False
        elif delta > 0.0:
            inv_mag = values / (values * values + delta * delta)
            eff_amp = float(inv_mag.max().item()) * largest
            usable = True
        else:
            eff_amp = condition
            usable = divisible
    elif mode == "clip":
        cond_cap = max_cond if max_cond is not None else float(GAIN_CONDITION_LIMIT)
        g_floor = max(GAIN_FLOOR, largest / cond_cap) if nonzero else GAIN_FLOOR
        delta = g_floor
        condition_capped = bool(nonzero and smallest < g_floor)
        eff_amp = (largest / g_floor) if nonzero else float("inf")
        usable = nonzero
        max_cond = cond_cap
    else:  # exact
        delta = 0.0
        condition_capped = False
        eff_amp = condition
        usable = divisible

    return {
        "min_abs": smallest,
        "max_abs": largest,
        "rms": rms,
        "condition": condition,
        "divisible": divisible,
        "finite": True,
        "usable": usable,
        "over_condition_limit": condition > GAIN_CONDITION_LIMIT,
        "mode": mode,
        "ridge_factor": (ridge_factor if mode == "ridge" else None),
        "max_condition": max_cond,
        "delta": delta,
        "effective_amplification": eff_amp,
        "condition_capped": condition_capped,
    }


def post_norm_left_factors(
    rows: torch.Tensor,
    gain: torch.Tensor,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> torch.Tensor:
    """Compute left-side oblique projection factors `A^T` matching `rows` shape (`(H,)` or `(k, H)`) for
    post-norm edit `W' = W - alpha * A (B W)` where `B = R diag(gamma)` (issue #1402).

    - `ridge` (default, arXiv:2611.17846 App. B.2):
      `delta = max(ridge_factor * rms(gamma), max|gamma| / max_condition)`
      `tilde_inv = gamma / (gamma^2 + delta^2)`, `tilde_A^T = R diag(tilde_inv)`,
      `M = B tilde_A = R diag(gamma * tilde_inv) R^T`, `A^T = M^{-1} tilde_A^T`.
      Satisfies `B A = I_k` identically (exact post-norm cancellation at alpha=1) while bounding
      the oblique projector norm `||A B||_2` even when individual `gamma_i` approach or equal zero.
    - `clip`: divides `R` by sign-preserving `gamma` floored at `max(GAIN_FLOOR, max|gamma| / max_condition)`.
    - `exact`: legacy `R / safe_gain(gamma)`.
    """
    from .input_gain import GAIN_CONDITION_LIMIT

    mode, ridge_factor, max_cond = validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )
    was_1d = rows.dim() == 1
    rows2d = rows.unsqueeze(0) if was_1d else rows
    out_dtype = rows.dtype
    out_device = rows.device
    wd = wide_dtype(out_device)

    r_w = rows2d.detach().to(device=out_device, dtype=wd)
    g_w = gain.detach().to(device=out_device, dtype=wd).reshape(-1)
    if g_w.numel() != r_w.shape[-1]:
        raise ValueError(
            f"post-norm gain length {g_w.numel()} does not match direction width {r_w.shape[-1]} (issue #1402)"
        )
    if not bool(torch.isfinite(g_w).all().item()):
        raise ValueError("post-norm gain contains non-finite values (issue #975, #1402)")

    abs_g = g_w.abs()
    largest = float(abs_g.max().item()) if abs_g.numel() else 0.0
    if mode == "exact":
        left_w = r_w / safe_gain(g_w).unsqueeze(0)
    elif mode == "clip":
        if largest < GAIN_FLOOR:
            raise ValueError(
                f"post-norm gain max_abs={largest} is under the floor {GAIN_FLOOR}, so clipped correction "
                "cannot be formed (issue #1402)"
            )
        cond_cap = max_cond if max_cond is not None else float(GAIN_CONDITION_LIMIT)
        g_floor = max(GAIN_FLOOR, largest / cond_cap)
        sign = torch.where(g_w < 0, -torch.ones_like(g_w), torch.ones_like(g_w))
        g_clipped = torch.where(abs_g < g_floor, sign * g_floor, g_w)
        left_w = r_w / g_clipped.unsqueeze(0)
    else:  # ridge
        rms = float(torch.sqrt((g_w * g_w).mean()).item()) if g_w.numel() else 0.0
        if largest < GAIN_FLOOR or rms < GAIN_FLOOR:
            raise ValueError(
                f"post-norm gain max_abs={largest}, rms={rms} is under the floor {GAIN_FLOOR}, so ridge "
                "correction cannot be formed (issue #1402)"
            )
        delta_ridge = ridge_factor * rms
        delta_cond = (largest / max_cond) if max_cond is not None else 0.0
        delta = max(delta_ridge, delta_cond)
        if delta == 0.0:
            smallest = float(abs_g.min().item())
            if smallest < GAIN_FLOOR:
                raise ValueError(
                    f"post-norm gain has entry {smallest} under {GAIN_FLOOR} with ridge delta=0.0 (issue #1402)"
                )
            left_w = r_w / safe_gain(g_w).unsqueeze(0)
        else:
            tilde_inv = g_w / (g_w * g_w + delta * delta)
            # Run small k x k / k x H linear algebra on CPU float64 for MPS compatibility and numerical precision (#1402).
            r_cpu = r_w.to(device="cpu", dtype=torch.float64)
            g_cpu = g_w.to(device="cpu", dtype=torch.float64)
            tilde_inv_cpu = tilde_inv.to(device="cpu", dtype=torch.float64)
            r_sv = torch.linalg.svdvals(r_cpu)
            if r_sv.numel() == 0 or float(r_sv.min().item()) <= GAIN_FLOOR * max(float(r_sv.max().item()), 1.0):
                raise ValueError(
                    "edit direction rows are zero or rank-deficient, so post-norm ridge oblique projection "
                    "cannot be formed (issue #1402)"
                )
            tilde_left_cpu = r_cpu * tilde_inv_cpu.unsqueeze(0)  # (k, H) = tilde_A^T
            b_cpu = r_cpu * g_cpu.unsqueeze(0)                   # (k, H) = B = R diag(gamma)
            # Check B is full row rank so M = B tilde_A is strictly SPD.
            b_sv = torch.linalg.svdvals(b_cpu)
            if b_sv.numel() == 0 or float(b_sv.min().item()) <= GAIN_FLOOR * max(largest * float(r_sv.max().item()), 1.0):
                raise ValueError(
                    "post-norm gain kills a component of the edit subspace (R diag(gamma) is rank-deficient), "
                    "so no finite oblique projection can remove that direction after the post-norm (issue #1402)"
                )
            gram = b_cpu @ tilde_left_cpu.T                      # (k, k) symmetric PSD
            gram = 0.5 * (gram + gram.T)
            eigvals = torch.linalg.eigvalsh(gram)
            max_eig = float(eigvals.max().item()) if eigvals.numel() else 0.0
            min_eig = float(eigvals.min().item()) if eigvals.numel() else 0.0
            if (not math.isfinite(min_eig) or not math.isfinite(max_eig)
                    or min_eig <= 1e-12 * max(max_eig, 1.0)):
                raise ValueError(
                    f"post-norm ridge Gram matrix B tilde_A is singular/ill-conditioned "
                    f"(min_eig={min_eig:.4g}, max_eig={max_eig:.4g}, delta={delta:.4g}) (issue #1402)"
                )
            # Match exact-mode identity B A = R R^T (equal to I_k for orthonormal R and scaling linearly for
            # non-unit R when normalize=False, PR #1424 review m2).
            r_gram = r_cpu @ r_cpu.T
            left_cpu = r_gram @ torch.linalg.solve(gram, tilde_left_cpu)
            left_w = left_cpu.to(device=out_device, dtype=wd)

    left = left_w.to(device=out_device, dtype=out_dtype)
    return left.squeeze(0) if was_1d else left


def post_norm_inject_factors(
    rows: torch.Tensor,
    gain: torch.Tensor,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> torch.Tensor:
    """Compute pre-norm constant-injection vectors matching `rows` shape (`(H,)` or `(k, H)`) for
    `y -> y + alpha * c * d_pre` so post-norm output shifts by `g * d_pre ~= r` (issue #387, #1402).

    Unlike oblique projection (`post_norm_left_factors`), constant injection has no `B y` term and must
    remain linear in `rows` (preserving both direction and magnitude for unnormalized vectors). Under
    `ridge` and `clip`, coordinates with `|gamma_i|` below `max|gamma| / max_condition` are condition-capped
    (and dead `|gamma_i| < GAIN_FLOOR` coordinates are zeroed under `ridge`) while well-conditioned gains
    reproduce `g * d_pre == r` identically.
    """
    from .input_gain import GAIN_CONDITION_LIMIT

    mode, _ridge_factor, max_cond = validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )
    was_1d = rows.dim() == 1
    rows2d = rows.unsqueeze(0) if was_1d else rows
    out_dtype = rows.dtype
    out_device = rows.device
    wd = wide_dtype(out_device)

    r_w = rows2d.detach().to(device=out_device, dtype=wd)
    g_w = gain.detach().to(device=out_device, dtype=wd).reshape(-1)
    if g_w.numel() != r_w.shape[-1]:
        raise ValueError(
            f"post-norm gain length {g_w.numel()} does not match direction width {r_w.shape[-1]} (issue #1402)"
        )
    if not bool(torch.isfinite(g_w).all().item()):
        raise ValueError("post-norm gain contains non-finite values (issue #975, #1402)")

    if mode == "exact":
        inv_g = 1.0 / safe_gain(g_w)
    else:
        abs_g = g_w.abs()
        largest = float(abs_g.max().item()) if abs_g.numel() else 0.0
        if largest < GAIN_FLOOR:
            raise ValueError(
                f"post-norm gain max_abs={largest} is under the floor {GAIN_FLOOR}, so post-norm injection "
                "cannot be formed (issue #1402)"
            )
        cond_cap = max_cond if max_cond is not None else float(GAIN_CONDITION_LIMIT)
        g_floor = max(GAIN_FLOOR, largest / cond_cap)
        sign = torch.where(g_w < 0, -torch.ones_like(g_w), torch.ones_like(g_w))
        g_capped = torch.where(abs_g < g_floor, sign * g_floor, g_w)
        inv_g = 1.0 / g_capped
        if mode == "ridge":
            # Dead coordinates cannot carry signal after multiplying by gamma; zeroing avoids uncompensated drift.
            inv_g = torch.where(abs_g < GAIN_FLOOR, torch.zeros_like(inv_g), inv_g)
    out = (r_w * inv_g.unsqueeze(0)).to(device=out_device, dtype=out_dtype)
    return out.squeeze(0) if was_1d else out


def post_norm_operator_metrics(
    rows: torch.Tensor,
    gain: torch.Tensor,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> dict[str, float]:
    """Measure exact operator norms `||A||_2`, `||A B||_2`, and oblique residual `max|B A - R R^T|` (#1402)."""
    rows2d = rows.unsqueeze(0) if rows.dim() == 1 else rows
    r_cpu = rows2d.detach().to(device="cpu", dtype=torch.float64)
    g_cpu = gain.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    left_cpu = post_norm_left_factors(
        r_cpu, g_cpu,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    ).to(dtype=torch.float64)
    b_cpu = r_cpu * g_cpu.unsqueeze(0)
    # ||A||_2 = sqrt(lambda_max(A^T A)), where A^T = left_cpu is (k, H).
    ata = left_cpu @ left_cpu.T
    ata = 0.5 * (ata + ata.T)
    left_norm = math.sqrt(max(float(torch.linalg.eigvalsh(ata).max().item()), 0.0)) if ata.numel() else 0.0
    # ||A B||_2 = ||L_A L_B^T||_2 using QR of A and B^T (both tiny k x k after QR).
    _, ra = torch.linalg.qr(left_cpu.T, mode="reduced")
    _, rb = torch.linalg.qr(b_cpu.T, mode="reduced")
    proj_sv = torch.linalg.svdvals(ra @ rb.T)
    projector_norm = float(proj_sv.max().item()) if proj_sv.numel() else 0.0
    ba = b_cpu @ left_cpu.T
    r_gram = r_cpu @ r_cpu.T
    oblique_residual = float((ba - r_gram).abs().max().item()) if ba.numel() else 0.0
    return {
        "left_norm": left_norm,
        "projector_norm": projector_norm,
        "oblique_residual": oblique_residual,
    }


DEFAULT_MHC_NEGLIGIBLE_WRITE_THRESHOLD = 1e-3
DEFAULT_MHC_MIN_RETENTION = 1e-2


def _normalize_matrix_sequence(raw: Any) -> list[Any]:
    """Normalize a None / single Tensor / single Module / Sequence into a list without triggering Tensor truthiness."""
    if raw is None:
        return []
    if isinstance(raw, torch.Tensor) or isinstance(raw, torch.nn.Module):
        return [raw]
    return list(raw)


def extract_gate_write_rows(
    matrices: Sequence[torch.Tensor | Any] | torch.Tensor | Any,
    hidden_size: int,
) -> torch.Tensor:
    """Extract row vectors in R^{hidden_size} from gate/write weight matrices (W_d, W_w) (issue #1405).

    Supports both single-stream matrices ``(..., hidden_size)`` and concatenated multi-stream matrices
    ``(..., S * hidden_size)`` (splitting each stream's slice into rows of width ``hidden_size``, assuming
    stream-major concatenation ``[R_0, ..., R_{S-1}]``) as well as ``nn.Module`` objects carrying a ``.weight``
    tensor.
    """
    if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 1:
        raise ValueError(f"hidden_size must be a positive int, got {hidden_size!r} (issue #1405)")
    chunks: list[torch.Tensor] = []
    for item in _normalize_matrix_sequence(matrices):
        if item is None:
            continue
        tensor = getattr(item, "weight", item)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(
                f"gate/write matrix must be a torch.Tensor or module with .weight, got {type(item).__name__} "
                "(issue #1405)"
            )
        t = tensor.detach().to(device="cpu", dtype=torch.float64)
        if t.numel() == 0:
            continue
        if t.dim() == 1:
            t = t.unsqueeze(0)
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError("gate/write matrix contains non-finite values (issue #1405)")
        last = int(t.shape[-1])
        if last == hidden_size:
            chunks.append(t.reshape(-1, hidden_size))
        elif last > hidden_size and last % hidden_size == 0:
            streams = last // hidden_size
            # Split stacked multi-stream input (..., S * H) -> (..., S, H) -> (-1, H).
            chunks.append(t.reshape(-1, streams, hidden_size).reshape(-1, hidden_size))
        else:
            raise ValueError(
                f"gate/write matrix last dim {last} is neither hidden_size ({hidden_size}) nor a multiple of it "
                "(issue #1405)"
            )
    if not chunks:
        return torch.empty((0, hidden_size), dtype=torch.float64)
    return torch.cat(chunks, dim=0)


def build_protected_subspace_basis(
    constants: torch.Tensor | Sequence[torch.Tensor] | None = None,
    gate_write_matrices: Sequence[torch.Tensor | Any] | torch.Tensor | None = None,
    *,
    hidden_size: int | None = None,
    rtol: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build an orthonormal float64 row basis U (p, H) for span({m_i}) + row(W_d) + row(W_w) (arXiv:2612.18878,
    issue #1405).
    """
    const_rows_list: list[torch.Tensor] = []
    if constants is not None:
        raw_consts = [constants] if isinstance(constants, torch.Tensor) else list(constants)
        for c in raw_consts:
            if c is None:
                continue
            tc = c.detach().to(device="cpu", dtype=torch.float64)
            if tc.numel() == 0:
                continue
            if not bool(torch.isfinite(tc).all().item()):
                raise ValueError("stream constant vector contains non-finite values (issue #1405)")
            if tc.dim() == 1:
                tc = tc.unsqueeze(0)
            else:
                tc = tc.reshape(-1, tc.shape[-1])
            if hidden_size is None:
                hidden_size = int(tc.shape[-1])
            elif int(tc.shape[-1]) != int(hidden_size):
                raise ValueError(
                    f"stream constant width {int(tc.shape[-1])} does not match hidden_size {hidden_size} "
                    "(issue #1405)"
                )
            const_rows_list.append(tc)

    gw_seq = _normalize_matrix_sequence(gate_write_matrices)
    if hidden_size is None:
        if gw_seq:
            raise ValueError(
                "hidden_size must be specified when constants is None so concatenated multi-stream gate/write "
                "matrices (S * H) are not misread as single-stream width (issue #1405)"
            )
        raise ValueError("cannot determine hidden_size from empty constants and gate_write_matrices (issue #1405)")

    const_rows = (
        torch.cat(const_rows_list, dim=0)
        if const_rows_list
        else torch.empty((0, int(hidden_size)), dtype=torch.float64)
    )
    gw_rows = (
        extract_gate_write_rows(gw_seq, int(hidden_size))
        if gw_seq
        else torch.empty((0, int(hidden_size)), dtype=torch.float64)
    )

    parts = [p for p in (const_rows, gw_rows) if p.shape[0] > 0]
    if not parts:
        empty = torch.empty((0, int(hidden_size)), dtype=torch.float64)
        return empty, {
            "hidden_size": int(hidden_size),
            "constant_vectors": 0,
            "gate_write_rows": 0,
            "protected_dim": 0,
            "protected_fraction": 0.0,
        }
    stacked = torch.cat(parts, dim=0)
    # Normalize non-zero rows before SVD so large-norm stream constants do not drown smaller gate/write rows.
    row_norms = stacked.norm(dim=-1, keepdim=True)
    keep_nz = (row_norms.squeeze(-1) > 1e-12)
    if not bool(keep_nz.any().item()):
        empty = torch.empty((0, int(hidden_size)), dtype=torch.float64)
        return empty, {
            "hidden_size": int(hidden_size),
            "constant_vectors": int(const_rows.shape[0]),
            "gate_write_rows": int(gw_rows.shape[0]),
            "protected_dim": 0,
            "protected_fraction": 0.0,
        }
    unit_rows = stacked[keep_nz] / row_norms[keep_nz]
    _u, s, vh = torch.linalg.svd(unit_rows, full_matrices=False)
    s_max = float(s.max().item()) if s.numel() else 0.0
    cutoff = max(float(rtol) * s_max, 1e-12)
    rank = int((s > cutoff).sum().item())
    basis = vh[:rank].contiguous()
    return basis, {
        "hidden_size": int(hidden_size),
        "constant_vectors": int(const_rows.shape[0]),
        "gate_write_rows": int(gw_rows.shape[0]),
        "protected_dim": rank,
        "protected_fraction": (float(rank) / float(hidden_size)) if hidden_size else 0.0,
    }


def project_direction_to_protected_nullspace(
    direction: torch.Tensor,
    *,
    constants: torch.Tensor | Sequence[torch.Tensor] | None = None,
    gate_write_matrices: Sequence[torch.Tensor | Any] | torch.Tensor | None = None,
    protected_basis: torch.Tensor | None = None,
    min_retention: float = DEFAULT_MHC_MIN_RETENTION,
    normalize: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Project direction `r` (1D `(H,)` or 2D `(k, H)`) onto `ker([W_d; W_w]) ∩ {m_i}^perp` (arXiv:2612.18878,
    issue #1405).

    If both `protected_basis` and `constants`/`gate_write_matrices` are supplied, their spans are merged so no
    constraint is silently ignored. Raises ValueError if projection collapses below `min_retention`.
    """
    if not isinstance(direction, torch.Tensor) or direction.dim() not in (1, 2):
        raise ValueError("direction must be a 1D or 2D torch.Tensor (issue #1405)")
    if (isinstance(min_retention, bool) or not isinstance(min_retention, (int, float))
            or not math.isfinite(float(min_retention)) or float(min_retention) < 0.0 or float(min_retention) > 1.0):
        raise ValueError(f"min_retention must be in [0, 1], got {min_retention!r} (issue #1405)")

    was_1d = direction.dim() == 1
    rows = direction.detach().to(device="cpu", dtype=torch.float64)
    if was_1d:
        rows = rows.unsqueeze(0)
    hidden = int(rows.shape[-1])
    if not bool(torch.isfinite(rows).all().item()):
        raise ValueError("direction contains non-finite values (issue #1405)")

    gw_seq = _normalize_matrix_sequence(gate_write_matrices)
    extra_basis, extra_meta = build_protected_subspace_basis(
        constants=constants,
        gate_write_matrices=gw_seq,
        hidden_size=hidden,
    )
    basis_parts: list[torch.Tensor] = []
    if extra_basis.shape[0] > 0:
        basis_parts.append(extra_basis)
    if protected_basis is not None:
        u_in = protected_basis.detach().to(device="cpu", dtype=torch.float64)
        if u_in.dim() == 1:
            u_in = u_in.unsqueeze(0)
        if u_in.shape[-1] != hidden:
            raise ValueError(
                f"protected_basis width {int(u_in.shape[-1])} does not match direction width {hidden} (issue #1405)"
            )
        if not bool(torch.isfinite(u_in).all().item()):
            raise ValueError("protected_basis contains non-finite values (issue #1405)")
        if u_in.shape[0] > 0:
            basis_parts.append(u_in)

    if basis_parts:
        merged = torch.cat(basis_parts, dim=0)
        mn = merged.norm(dim=-1, keepdim=True)
        keep_m = (mn.squeeze(-1) > 1e-12)
        if bool(keep_m.any().item()):
            _uu, sv, vh = torch.linalg.svd(merged[keep_m] / mn[keep_m], full_matrices=False)
            s_max = float(sv.max().item()) if sv.numel() else 0.0
            rk = int((sv > max(1e-6 * s_max, 1e-12)).sum().item())
            u = vh[:rk].contiguous()
        else:
            u = torch.empty((0, hidden), dtype=torch.float64)
    else:
        u = torch.empty((0, hidden), dtype=torch.float64)

    basis_meta: dict[str, Any] = {
        "hidden_size": hidden,
        "constant_vectors": extra_meta["constant_vectors"],
        "gate_write_rows": extra_meta["gate_write_rows"],
        "protected_dim": int(u.shape[0]),
        "protected_fraction": float(u.shape[0]) / float(hidden) if hidden else 0.0,
    }

    orig_norms = rows.norm(dim=-1)
    if bool((orig_norms <= 1e-12).any().item()):
        raise ValueError("direction has a zero-norm row and cannot be projected (issue #1405)")

    if u.shape[0] > 0:
        # Two-pass Classical Gram-Schmidt (CGS2) projection onto U^perp for float64 orthogonality precision.
        proj = rows - (rows @ u.T) @ u
        proj = proj - (proj @ u.T) @ u
    else:
        proj = rows.clone()

    proj_norms = proj.norm(dim=-1)
    retentions = [float((proj_norms[i] / orig_norms[i]).item()) for i in range(rows.shape[0])]
    min_ret = min(retentions) if retentions else 0.0
    eff_floor = max(float(min_retention), 1e-12)
    if min_ret < eff_floor:
        raise ValueError(
            f"direction collapsed into protected mHC constant + gate/write subspace "
            f"(min_retention={min_ret:.6g} < {eff_floor}, protected_dim={u.shape[0]}/{hidden}) (issue #1405)"
        )

    if normalize:
        if rows.shape[0] == 1:
            out_rows = proj / proj_norms.unsqueeze(-1)
        else:
            q, r_tri = torch.linalg.qr(proj.T, mode="reduced")
            diag_min = float(r_tri.diagonal().abs().min().item()) if r_tri.numel() else 0.0
            if diag_min <= eff_floor * float(orig_norms.min().item()):
                raise ValueError(
                    f"multi-row direction became rank-deficient after mHC nullspace projection "
                    f"(min_diag={diag_min:.6g}, protected_dim={u.shape[0]}/{hidden}) (issue #1405)"
                )
            # Re-project once after QR to kill any rounding leakage back into U.
            out_rows = q.T.contiguous()
            if u.shape[0] > 0:
                out_rows = out_rows - (out_rows @ u.T) @ u
                q2, _ = torch.linalg.qr(out_rows.T, mode="reduced")
                out_rows = q2.T.contiguous()
    else:
        out_rows = proj

    result = out_rows.to(device=direction.device, dtype=direction.dtype)
    # Measure reported orthogonality residuals on the actual cast output so bf16/fp16 rounding is honestly reported.
    eval_rows = result.detach().to(device="cpu", dtype=torch.float64)
    eval_norms = eval_rows.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    eval_unit = eval_rows / eval_norms

    max_const_dot = 0.0
    max_const_cos = 0.0
    if constants is not None:
        raw_consts = [constants] if isinstance(constants, torch.Tensor) else list(constants)
        for c in raw_consts:
            if c is None or c.numel() == 0:
                continue
            tc = c.detach().to(device="cpu", dtype=torch.float64)
            tc = tc.unsqueeze(0) if tc.dim() == 1 else tc.reshape(-1, hidden)
            max_const_dot = max(max_const_dot, float((eval_rows @ tc.T).abs().max().item()))
            cn = tc.norm(dim=-1, keepdim=True)
            nz = (cn.squeeze(-1) > 1e-12)
            if bool(nz.any().item()):
                tc_u = tc[nz] / cn[nz]
                max_const_cos = max(max_const_cos, float((eval_unit @ tc_u.T).abs().max().item()))
    max_gw_dot = 0.0
    max_gw_cos = 0.0
    if gw_seq:
        gw_rows = extract_gate_write_rows(gw_seq, hidden)
        if gw_rows.shape[0] > 0:
            max_gw_dot = float((eval_rows @ gw_rows.T).abs().max().item())
            gn = gw_rows.norm(dim=-1, keepdim=True)
            nz = (gn.squeeze(-1) > 1e-12)
            if bool(nz.any().item()):
                gw_u = gw_rows[nz] / gn[nz]
                max_gw_cos = float((eval_unit @ gw_u.T).abs().max().item())
    max_basis_dot = float((eval_rows @ u.T).abs().max().item()) if u.shape[0] > 0 else 0.0

    if was_1d:
        result = result.squeeze(0)
    report = {
        **basis_meta,
        "retention_by_row": retentions,
        "retention_min": min_ret,
        "max_constant_dot": max_const_dot,
        "max_constant_cosine": max_const_cos,
        "max_gate_write_dot": max_gw_dot,
        "max_gate_write_cosine": max_gw_cos,
        "max_protected_basis_dot": max_basis_dot,
    }
    return result, report


def norm_gain(weight: torch.Tensor, model_type: str | None) -> torch.Tensor:
    """The gain an RMSNorm applies in the forward, read from its stored weight (issue #243).

    Gemma's norms compute `x * (1 + weight)`, so the stored weight is an offset and the gain is one more than it.
    The sum is taken and kept in float32, the precision the norm computes it in: a bf16 offset of 2^-8 is a gain of
    1 + 2^-8 in the forward, which bf16 would round back to 1 (PR #304 review round 1). Other families apply the
    weight itself.
    """
    if (model_type or "").lower() in UNIT_OFFSET_NORM_ARCHS:
        return 1.0 + weight.to(torch.float32)
    return weight


def gain_projection(rows_read: torch.Tensor, gain_read: torch.Tensor, W: torch.Tensor,
                    block: int = GAIN_BLOCK) -> torch.Tensor:
    """`(D r_j)^T W` for every row, read at the precision the edit computes in (PR #304 review round 3, issue #299).

    A bf16 weight would round a Gemma gain of 1 + 2^-8 to 1 if the product were read in the weight's dtype, so the
    measured projection would not be the one the edit took out. The weight is widened one block of columns at a
    time, so the measurement holds a widened copy of a block rather than of the whole weight. The rows and the
    gain are read at the same precision as the arithmetic, so a float64 gain is not put against a float32 row.
    """
    dtype = projection_compute_dtype(W, gain_read)
    left = gain_read.to(dtype).unsqueeze(0) * rows_read.to(dtype)
    out = torch.empty(left.shape[0], W.shape[1], dtype=dtype, device=W.device)
    for start in range(0, W.shape[1], block):
        out[:, start:start + block] = left @ W[:, start:start + block].to(dtype)
    return out


def wide_dtype(device: torch.device) -> torch.dtype:
    """The widest float the device holds: float64, except on MPS, which has none (issue #598, review round 1)."""
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


def energy_between_rows(left: torch.Tensor, proj: torch.Tensor, alpha: float) -> torch.Tensor:
    """The part of `||alpha * sum_j outer(proj_j, left_j)||^2` no single row carries: the terms between rows j != k,
    `alpha^2 * (proj_j . proj_k)(left_j . left_k)` (issue #598).

    Each row's value is `alpha^2 * ||left_j||^2 ||proj_j||^2`, so the rows sum to the change only where the left
    factors are orthogonal. A gain read on the row (`r_j / g`) leaves them not orthogonal unless the gain is constant,
    and at rank 2 or more the rows then miss the terms between them.

    The value stays a tensor on the factors' device, so a caller that adds it over many experts reads it back once
    instead of synchronizing on each (review round 2).
    """
    if left.shape[0] < 2:
        return torch.zeros((), device=left.device, dtype=wide_dtype(left.device))
    dtype = wide_dtype(left.device)
    lw, pw = left.detach().to(dtype), proj.detach().to(device=left.device, dtype=dtype)
    both = (lw @ lw.T) * (pw @ pw.T)
    # The entries off the diagonal are summed alone: subtracting the diagonal from the whole sum loses a small
    # term between rows against a large row total in float32 (review round 3). The matrix is symmetric, so the
    # upper triangle is read twice.
    return float(alpha) ** 2 * 2.0 * torch.triu(both, diagonal=1).sum()


def safe_gain(gain: torch.Tensor) -> torch.Tensor:
    """The gain as a divisor: entries closer to zero than `GAIN_FLOOR` are moved to the floor on their own side, so
    a negative entry stays negative instead of being divided by a positive floor (issue #243)."""
    sign = torch.where(gain < 0, -torch.ones_like(gain), torch.ones_like(gain))
    return torch.where(gain.abs() < GAIN_FLOOR, sign * GAIN_FLOOR, gain)


def _gain(model, norm) -> torch.Tensor:
    """A norm's gain with data: an offloaded norm keeps a meta placeholder, and the value is in the offload hook's
    weights map (issue #186, PR #236 review round 1). A gain that cannot be read is an error, not a meta tensor
    handed to the hook or the edit."""
    weight = norm.weight
    names: dict[int, str] = {}
    if weight.device.type == "meta":
        # Only an offloaded norm needs its name, to find the hook that holds it.
        names = {id(module): name for name, module in model.named_modules()}
        name = names.get(id(norm))
        if name is not None:
            weight = edit_param(model, f"{name}.weight")
    if weight is None or weight.device.type == "meta":
        raise ValueError(f"The post-norm gain of {names.get(id(norm), 'a norm')} is on the meta device and the "
                         "offload hook does not hold it, so the gain the edit applies cannot be read")
    return norm_gain(weight.detach(), getattr(model.config, "model_type", None))


# Where a text decoder keeps its layers, the wrapped forms first: a vision-language model read through
# `AutoModelForCausalLM` (Gemma3ForConditionalGeneration) keeps the text decoder under `language_model` and a
# vision tower with its own `layers` beside it (issue #259).
TEXT_DECODER_PATHS = ("model.language_model.layers", "language_model.model.layers", "language_model.layers",
                      "model.layers", "layers")


def _attribute_path(model, path: str):
    node = model
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return None
    return node


def text_decoder_layers(model) -> tuple[str | None, list]:
    """The text decoder's layers and the name they sit under, read in one place (issue #259).

    The edit, the gains and the hook read the same list, so a vision tower's `layers.N` is not a decoder layer
    any of them reaches. The name is None when no path holds a layer list, which a caller reads as no
    restriction.
    """
    for path in TEXT_DECODER_PATHS:
        node = _attribute_path(model, path)
        if node is not None and isinstance(node, (list, tuple, torch.nn.ModuleList)):
            return path, list(node)
    return None, []


def _decoder_layer_list(model) -> list:
    path, layers = text_decoder_layers(model)
    if path is None:
        raise ValueError("No text decoder layer list was found on the model, so no layer can be read as the "
                         f"decoder's (looked at {', '.join(TEXT_DECODER_PATHS)}; issue #259)")
    return layers


def projection_compute_dtype(W: torch.Tensor, gamma: torch.Tensor | None = None) -> torch.dtype:
    """The precision the projection runs in (issue #299).

    A bf16 weight rounds the remainder of the direction twice: on a 2048x2048 stub the share of `|r^T W|` that
    survives the projection is 0.0018 read in bf16 against 0.0006 read in float32 and cast back once. The saved
    weight keeps its own dtype, so the storage format does not change — only where the arithmetic runs. A weight
    already wider than float32 is read in its own dtype, since casting down would lose the precision the issue
    asks to keep (issue #204).
    """
    if W.dtype == torch.float64 or (gamma is not None and gamma.dtype == torch.float64):
        return torch.float64
    return torch.float32


def _resolve_column_indices(column_mask: torch.Tensor, num_columns: int, device: torch.device) -> torch.Tensor:
    """Convert a 1D boolean mask or 1D integer index tensor into unique sorted `torch.long` column indices."""
    if not isinstance(column_mask, torch.Tensor) or column_mask.dim() != 1:
        raise ValueError(
            f"column_mask must be a 1D torch.Tensor, got {type(column_mask).__name__}"
            + (f" with shape {tuple(column_mask.shape)}" if isinstance(column_mask, torch.Tensor) else "")
        )
    if column_mask.dtype == torch.bool:
        if column_mask.shape[0] != num_columns:
            raise ValueError(
                f"boolean column_mask length {column_mask.shape[0]} does not match weight columns {num_columns}"
            )
        return torch.nonzero(column_mask.to(device=device), as_tuple=False).reshape(-1).to(torch.long)
    if column_mask.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        idx = column_mask.to(device=device, dtype=torch.long)
        if idx.numel() == 0:
            return idx
        min_idx = int(idx.min().item())
        max_idx = int(idx.max().item())
        if min_idx < 0 or max_idx >= num_columns:
            raise ValueError(f"column index out of range [0, {num_columns}): min={min_idx}, max={max_idx}")
        return torch.unique(idx, sorted=True)
    raise ValueError(f"column_mask must have boolean or integer dtype, got {column_mask.dtype}")


def _resolve_nullspace_basis(
    nullspace_basis: torch.Tensor | NullSpaceBasis,
    num_columns: int,
    device: torch.device | None = None,
    *,
    where: str = "nullspace_basis",
) -> torch.Tensor:
    """Validate and extract an orthonormal ``(num_columns, m)`` null-space basis tensor (issue #1120)."""
    q = nullspace_basis.basis if hasattr(nullspace_basis, "basis") and isinstance(nullspace_basis.basis, torch.Tensor) else nullspace_basis
    if not isinstance(q, torch.Tensor) or q.dim() != 2:
        raise ValueError(
            f"{where}: nullspace_basis must be a 2D torch.Tensor or NullSpaceBasis, got "
            + (f"shape {tuple(q.shape)}" if isinstance(q, torch.Tensor) else type(q).__name__)
        )
    if not q.is_floating_point():
        raise ValueError(f"{where}: nullspace_basis must have a floating-point dtype, got {q.dtype}")
    if int(q.shape[0]) != int(num_columns) or int(q.shape[1]) < 1 or int(q.shape[1]) > int(num_columns):
        raise ValueError(
            f"{where}: nullspace_basis must have shape ({num_columns}, m) with 1 <= m <= {num_columns}, "
            f"got {tuple(q.shape)}"
        )
    q32 = q.detach().to(device="cpu", dtype=torch.float32)
    if not bool(torch.isfinite(q32).all()):
        raise ValueError(f"{where}: nullspace_basis contains non-finite values")
    m = int(q32.shape[1])
    gap = float((q32.T @ q32 - torch.eye(m, dtype=torch.float32)).abs().max().item())
    if gap > ORTHONORMAL_TOLERANCE:
        raise ValueError(
            f"{where}: nullspace_basis columns are not orthonormal (max |Q^T Q - I| = {gap:.4g}, "
            f"over {ORTHONORMAL_TOLERANCE}) (issue #1120)"
        )
    return q.detach().to(device=device) if device is not None else q.detach()


def project_out_rows(W: torch.Tensor, r: torch.Tensor, alpha: float,
                     gamma: torch.Tensor | None = None, cast: bool = True,
                     column_indices: torch.Tensor | None = None,
                     nullspace_basis: torch.Tensor | NullSpaceBasis | None = None,
                     *,
                     post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                     post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                     post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> torch.Tensor:
    """(I - alpha r r^T) W, optionally corrected for a post-norm gain `D = diag(gamma)`:
    `W' = W - alpha * A (R D W)` where `A^T = post_norm_left_factors(R, gamma, ...)` (default `post_norm_mode='ridge'`
    per arXiv:2611.17846 App. B.2, issue #1402; `post_norm_mode='exact'` recovers `D^-1 (I - alpha R^T R) D W`).

    r is a (hidden,) unit vector (rank-1) or an (rank, hidden) stack of
    orthonormal unit vectors (subspace projection, sum of outer products).

    When `column_indices` is provided (a 1D boolean mask or 1D integer index tensor), only the selected
    columns are projected and all unselected columns are left bit-for-bit untouched (issue #1119).

    When `nullspace_basis` is provided (an orthonormal `(in_features, m)` tensor or `NullSpaceBasis`),
    the rank-k update is restricted to the approximate left null space `P = Q Q^T` without materializing
    the `in_features x in_features` projector:
    `Delta W_ns = -alpha * A ((R D W) Q) Q^T` (issue #1120).

    The arithmetic runs in the precision `projection_compute_dtype` names. `cast` puts the result back into the
    weight's dtype, which is what a write does; a caller that keeps the projection for a further reading — the
    rescale factor, which has to be computed on the projection the edit made rather than on the rounded copy —
    reads it with `cast=False` and casts once at the end (issue #299). The gain is read at the wider of its own precision and the
    weight's, so a float32 gain is not rounded to the weight's dtype before it multiplies (PR #304 review round
    1). The rows act on the output side only, so the columns are independent: the weight is widened one block of
    columns at a time, and an edit holds a widened block rather than a widened copy of the whole weight (PR #304
    review round 4) — the dtype change costs one block, not a copy of the tensor.
    """
    if column_indices is not None and nullspace_basis is not None:
        raise ValueError("project_out_rows does not accept both column_indices and nullspace_basis (issue #1120)")
    dtype = projection_compute_dtype(W, gamma)
    if column_indices is not None:
        idx = _resolve_column_indices(column_indices, W.shape[1], W.device)
        out = W.clone() if cast else W.to(dtype).clone()
        if idx.numel() == 0:
            return out
        out[:, idx] = project_out_rows(
            W[:, idx], r, alpha, gamma=gamma, cast=cast,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        return out
    rc = r.to(dtype)
    if nullspace_basis is not None:
        qc = _resolve_nullspace_basis(
            nullspace_basis, W.shape[1], W.device, where="project_out_rows"
        ).to(dtype)
        rows2d = rc.unsqueeze(0) if rc.dim() == 1 else rc
        rw_q = torch.zeros((rows2d.shape[0], qc.shape[1]), dtype=dtype, device=W.device)
        if gamma is None:
            left_t = rows2d.T
            for start in range(0, W.shape[1], GAIN_BLOCK):
                end = min(start + GAIN_BLOCK, W.shape[1])
                block = W[:, start:end].to(dtype)
                rw_q += (rows2d @ block) @ qc[start:end]
        else:
            gc = gamma.to(dtype)
            left_t = post_norm_left_factors(
                rows2d, gc,
                post_norm_mode=post_norm_mode,
                post_norm_ridge_factor=post_norm_ridge_factor,
                post_norm_max_condition=post_norm_max_condition,
            ).T
            for start in range(0, W.shape[1], GAIN_BLOCK):
                end = min(start + GAIN_BLOCK, W.shape[1])
                DgW = gc.unsqueeze(-1) * W[:, start:end].to(dtype)
                rw_q += (rows2d @ DgW) @ qc[start:end]
        out = torch.empty(W.shape, dtype=(dtype if not cast else W.dtype), device=W.device)
        for start in range(0, W.shape[1], GAIN_BLOCK):
            end = min(start + GAIN_BLOCK, W.shape[1])
            block = W[:, start:end].to(dtype)
            projected = block - alpha * (left_t @ (rw_q @ qc[start:end].T))
            out[:, start:end] = projected.to(W.dtype) if cast else projected
        return out
    # The buffer holds the arithmetic until the write casts it, so `cast=False` cannot be handed a tensor in the
    # storage dtype — assigning into it would round at every block, which is the reading issue #299 removes.
    # The weight is widened one block of columns at a time, not copied whole: a full float32 copy of a large
    # layer is the memory the block path exists to avoid (issue #299, review round 1).
    out = torch.empty(W.shape, dtype=(dtype if not cast else W.dtype), device=W.device)
    if gamma is None:
        for start in range(0, W.shape[1], GAIN_BLOCK):
            block = W[:, start:start + GAIN_BLOCK].to(dtype)
            if rc.dim() == 1:
                projected = block - alpha * torch.outer(rc, rc @ block)
            else:
                projected = block - alpha * (rc.T @ (rc @ block))
            out[:, start:start + GAIN_BLOCK] = (projected.to(W.dtype) if cast else projected)
        return out

    gc = gamma.to(dtype)
    left = post_norm_left_factors(
        rc, gc,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    )
    for start in range(0, W.shape[1], GAIN_BLOCK):
        block = W[:, start:start + GAIN_BLOCK].to(dtype)
        DgW = gc.unsqueeze(-1) * block   # D W (gamma is over the rows of W)
        if rc.dim() == 1:
            block_out = block - alpha * torch.outer(left, rc @ DgW)
        else:
            block_out = block - alpha * (left.T @ (rc @ DgW))
        out[:, start:start + GAIN_BLOCK] = block_out.to(W.dtype) if cast else block_out
    return out


NORM_RULE = "per input column: full rescales each column back to its norm, pre restores it (issue #258)"


def norm_rule_cannot_be_read(edit_cfg: dict) -> str | None:
    """Why this code cannot write the weights an edit record names under its norm mode, or None (issue #258)."""
    mode = (edit_cfg or {}).get("norm_mode") or "none"
    if mode == "none" or (edit_cfg or {}).get("norm_rule") == NORM_RULE:
        return None
    return (f"the record's norm_mode={mode} was read under the per-row rule used before issue #258, and this code "
            "reads it per input column, so the weights it writes are not the weights the record names")


def project_out_columns(W: torch.Tensor, r: torch.Tensor, alpha: float) -> torch.Tensor:
    """The weight the input side gets: `W (I - alpha r rᵀ)` (issue #144, #1068).

    The output side takes a row of `W` out; the input side takes a column out, so the same direction reads the
    residual on the way in instead of writing it on the way out. The two are not the same intervention, and the
    record keeps them apart: a column the projection removed is not a row the edit wrote.

    `r` is read as the row the projection uses (already normalized), so the caller cannot pass a direction at a
    different scale and get a strength that is not the one the record names.
    """
    r32 = r.to(W.dtype)
    rows = r32.reshape(1, -1) if r32.dim() == 1 else r32
    # Batched GEMM `(W @ rows.T) @ rows` computes the same sum of outer products without per-row `torch.outer`
    # allocations (issue #1068).
    return W - alpha * ((W @ rows.T) @ rows)


def project_out_columns_masked(
    weight: torch.Tensor,
    basis: torch.Tensor,
    column_mask: torch.Tensor,
    strength: float = 1.0,
    *,
    gamma: torch.Tensor | None = None,
    cast: bool = True,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> torch.Tensor:
    """Closed-form rank-k projection on selected writer columns only (issue #1119).

    Applies `W[:, S] <- W[:, S] - strength * A (R D W[:, S])` only to columns `S` selected by `column_mask`
    (a 1D boolean mask or 1D integer index tensor), leaving all unselected columns bit-for-bit untouched.
    """
    r = normalize_direction(basis.to(device=weight.device))
    rows = r if r.dim() == 2 else r.unsqueeze(0)
    refuse_not_orthonormal(rows, "project_out_columns_masked")
    return project_out_rows(
        weight, r, float(strength), gamma=gamma, cast=cast, column_indices=column_mask,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    )


def project_out_rows_nullspace(
    weight: torch.Tensor,
    basis: torch.Tensor,
    nullspace_basis: torch.Tensor | NullSpaceBasis,
    strength: float = 1.0,
    *,
    gamma: torch.Tensor | None = None,
    cast: bool = True,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> torch.Tensor:
    """STEEREDIT approximate left null-space rank-k weight projection (issue #1120).

    Applies ``W' = W - strength * A ((R D W) Q) Q^T`` without materializing ``P = Q Q^T``.
    """
    r = normalize_direction(basis.to(device=weight.device))
    rows = r if r.dim() == 2 else r.unsqueeze(0)
    refuse_not_orthonormal(rows, "project_out_rows_nullspace")
    q = _resolve_nullspace_basis(
        nullspace_basis, weight.shape[1], weight.device, where="project_out_rows_nullspace"
    )
    return project_out_rows(
        weight, r, float(strength), gamma=gamma, cast=cast, nullspace_basis=q,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    )


def edit_one_tensor(W: torch.Tensor, r: torch.Tensor, alpha: float, gamma: torch.Tensor | None,
                    norm_mode: str, side: str = "out",
                    input_gain: torch.Tensor | None = None,
                    column_indices: torch.Tensor | None = None,
                    nullspace_basis: torch.Tensor | NullSpaceBasis | None = None,
                    *,
                    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """The weight one tensor gets, the column norms, the base the projection read, and the rescale factor.

    The whole-model path and the shard path have to write the same numbers, so the arithmetic lives here once
    (issue #151). The norms are read per column, the input side: the projection acts on the rows (the residual
    side), so a per-column scale commutes with it and keeps the projected direction out, where a per-row scale
    put part of it back (issue #258).

    `full` rescales each column back to its base norm after the projection, so at alpha 0 the factor is one and
    the weight is the base. `none` projects as it is. The factor is None when the path did not rescale, so a
    caller cannot read a missing factor as a factor of one.

    `side` names which side the projection acts on: `out` is the row (the residual side the edit writes), `in` is
    the column the module reads (issue #144). The energy is read on the side the edit actually took.

    `input_gain` is the diagonal gain the classification read between the residual and the module's input (issue
    #508). The `gamma` argument is the post-norm gain the output side passes, so it is not read here: on the input
    side the gain is the one the module reads through, and a run that named `ignore`, or a module the residual
    reaches with no norm in between, hands `None` and gets the formula issue #144 wrote.

    The arithmetic runs in the precision `projection_compute_dtype` names — float32 for a bf16 weight — and the
    weight is put back into its own dtype once, at the return (issue #299). The base is returned in that
    precision, so the energy a row takes is measured on the same reading the edit used.
    """
    dtype = projection_compute_dtype(W, gamma if gamma is not None else input_gain)
    W_orig = W.detach()
    W_base = W_orig.to(dtype)
    # The factor is read on the projection as the edit computed it, before the storage rounding, so
    # the rescale is not decided on a copy the write would have rounded (issue #299).
    if side == "in":
        # The gain here is the one the module reads through, not the post-norm gain the output side passes: a run
        # that names `in` on a pre-norm model reads the norm's answer, so the projection has to put the gain back on
        # the columns it divides (issue #508). With no gain named the read is the one issue #144 wrote (issue #244).
        if input_gain is not None:
            from .input_gain import project_in_columns

            W_new = project_in_columns(W_base, r, alpha, input_gain)
        else:
            W_new = project_out_columns(W_base, r, alpha)
        return W_new.to(W.dtype), W_base, None, None
    if column_indices is not None and nullspace_basis is not None:
        raise ValueError("edit_one_tensor does not accept both column_indices and nullspace_basis (issue #1120)")
    if nullspace_basis is not None and norm_mode == "full":
        raise ValueError(
            "norm_mode='full' is incompatible with nullspace_basis: per-column rescaling perturbs "
            "benign keys orthogonal to the null-space basis (issue #1120)"
        )
    if column_indices is not None:
        idx = _resolve_column_indices(column_indices, W_orig.shape[1], W_orig.device)
        if idx.numel() == 0:
            return W_orig.clone(), W_base, None, None
        sub_orig = W_orig[:, idx]
        sub_new = project_out_rows(
            sub_orig, r, alpha, gamma, cast=False,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        col_norms = _col_norms(sub_orig) if norm_mode == "full" else None
        factor = None
        if norm_mode == "full":
            factor = (col_norms / _col_norms(sub_new).clamp_min(1e-12)).reshape(-1)
            sub_new = rescale_columns(sub_new, factor)
        W_out = W_orig.clone()
        W_out[:, idx] = sub_new.to(W.dtype)
        return W_out, W_base, col_norms, factor
    W_new = project_out_rows(
        W_base, r, alpha, gamma, cast=False, nullspace_basis=nullspace_basis,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    )
    col_norms = _col_norms(W_orig) if norm_mode == "full" else None
    factor = None
    if norm_mode == "full":
        factor = (col_norms / _col_norms(W_new).clamp_min(1e-12)).reshape(-1)
        W_new = rescale_columns(W_new, factor)
    return W_new.to(W.dtype), W_base, col_norms, factor


def rescale_columns(W: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """`W * factor` over the columns, multiplied in float32 one block of columns at a time (PR #326 review round 1).

    A column the projection removed entirely has a guarded factor far above float16's range; cast to the weight's
    dtype first, it turns infinite and the zero column becomes NaN. Multiplied in at least float32, the zero column
    stays zero, and only a block is widened at a time.
    """
    out = torch.empty_like(W)
    # At least float32, and the weight's own precision when it is wider.
    wide = torch.promote_types(W.dtype, torch.float32)
    factor_wide = factor.to(device=W.device, dtype=wide).reshape(-1)
    for start in range(0, W.shape[1], GAIN_BLOCK):
        block = W[:, start:start + GAIN_BLOCK].to(wide) * factor_wide[start:start + GAIN_BLOCK]
        out[:, start:start + GAIN_BLOCK] = block.to(W.dtype)
    return out


def edited_weight(W: torch.Tensor, r: torch.Tensor, alpha: float,
                  gamma: torch.Tensor | None, norm_mode: str, *,
                  post_norm_mode: str = DEFAULT_POSTNORM_MODE,
                  post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
                  post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION) -> torch.Tensor:
    """The weight one tensor gets, read in the weight's own dtype (issue #151, #1402)."""
    return edit_one_tensor(
        W, r, alpha, gamma, norm_mode,
        post_norm_mode=post_norm_mode,
        post_norm_ridge_factor=post_norm_ridge_factor,
        post_norm_max_condition=post_norm_max_condition,
    )[0]


def normalize_direction(direction: torch.Tensor) -> torch.Tensor:
    """Row-wise L2 normalization; accepts (hidden,) and (rank, hidden)."""
    if direction.dim() == 1:
        return direction / direction.norm().clamp_min(1e-12)
    return direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)


# How far a basis's Gram matrix may sit from the identity and still be read as orthonormal: float32 Gram-Schmidt
# leaves entries around 1e-7, and a row that shares a component with another sits far above this (issue #396).
ORTHONORMAL_TOLERANCE = 1e-3


def refuse_not_orthonormal(rows: torch.Tensor, where: str) -> None:
    """Stop an edit whose basis rows are not orthonormal (issue #396).

    `I - alpha * sum_j r_j r_j^T` is a projection, and the per-row energy is `alpha^2 |r_j^T W|^2`, only when the
    rows are orthonormal. Two rows that share a component take it out twice, so at alpha 1 the edit leaves part of
    the first row in the weight and the record names energies the weight did not lose.
    """
    if rows.dim() != 2 or rows.shape[0] < 2:
        return
    unit = normalize_direction(rows.detach().to(torch.float32))
    gap = float((unit @ unit.T - torch.eye(unit.shape[0], device=unit.device)).abs().max())
    if gap > ORTHONORMAL_TOLERANCE:
        raise ValueError(f"{where}: the {unit.shape[0]} basis rows are not orthonormal (the largest Gram entry off "
                         f"the identity is {gap:.4g}, over {ORTHONORMAL_TOLERANCE}), so the projection they put is "
                         "not a projection and the per-row energies would not be the energy the weight lost "
                         "(issue #396)")


GATE_UP_MODES = ("up_only", "orthogonalize_gate", "both")


def orthogonalize_direction_against_mean(
    rows: torch.Tensor,
    mu: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor | None, float]:
    """Orthogonalize direction row basis ``rows`` against SwiGLU implicit-bias mean ``mu`` (arXiv:2612.14224, #1164).

    Returns ``(orth_rows, max_abs_cos)`` where ``orth_rows`` has orthonormal rows satisfying
    ``orth_rows @ mu == 0`` (or ``None`` if ``rows`` is collinear with ``mu``), and ``max_abs_cos`` is
    ``max_j |cos(r_j, mu)|``.
    """
    r2 = rows.detach().to(dtype=torch.float64)
    if r2.dim() == 1:
        r2 = r2.unsqueeze(0)
    mu64 = mu.detach().to(device=r2.device, dtype=torch.float64).reshape(-1)
    if mu64.numel() != r2.shape[-1]:
        raise ValueError(
            f"swiglu_input_means dim {mu64.numel()} does not match direction dim {r2.shape[-1]} (issue #1164)"
        )
    mu_norm = float(mu64.norm().item())
    if mu_norm <= eps:
        return r2.to(dtype=rows.dtype), 0.0
    mu_unit = mu64 / mu_norm
    r_norms = r2.norm(dim=-1).clamp_min(eps)
    dots = r2 @ mu_unit
    max_abs_cos = float((dots.abs() / r_norms).max().item()) if dots.numel() > 0 else 0.0

    # Remove component along mu_unit from every row, then orthonormalize surviving rows.
    proj_out = r2 - dots.unsqueeze(-1) * mu_unit.unsqueeze(0)
    keep = proj_out.norm(dim=-1) > eps
    if not bool(keep.any().item()):
        return None, max_abs_cos
    kept = proj_out[keep]
    if kept.shape[0] == 1:
        orth = kept / kept.norm(dim=-1, keepdim=True).clamp_min(eps)
    else:
        q, _ = torch.linalg.qr(kept.T, mode="reduced")
        orth = q.T.contiguous()
    return orth.to(dtype=rows.dtype), max_abs_cos


def _resolve_swiglu_mean_for_layer(
    swiglu_input_means: torch.Tensor | Mapping[int, torch.Tensor] | None,
    layer: int,
    hidden_dim: int,
) -> torch.Tensor | None:
    if swiglu_input_means is None:
        return None
    if isinstance(swiglu_input_means, Mapping):
        vec = swiglu_input_means.get(layer)
        if vec is None:
            return None
        t = vec.detach().reshape(-1)
        if t.numel() != hidden_dim:
            raise ValueError(
                f"swiglu_input_means[{layer}] has dim {t.numel()}, expected {hidden_dim} (issue #1164)"
            )
        return t
    t = swiglu_input_means.detach()
    if t.dim() == 1:
        if t.numel() != hidden_dim:
            raise ValueError(f"swiglu_input_means has dim {t.numel()}, expected {hidden_dim} (issue #1164)")
        return t
    if t.dim() == 2 and int(t.shape[1]) == hidden_dim:
        if 0 <= layer < int(t.shape[0]):
            return t[layer]
        return None
    raise ValueError(
        f"swiglu_input_means must be (hidden,), (n_layers, hidden), or dict[int, Tensor], got shape {tuple(t.shape)} "
        "(issue #1164)"
    )


def _apply_support_gate_up_edits(
    model,
    *,
    resolved_support: dict[int, list[int]],
    mlp_alphas: dict[int, float],
    rows_for,
    hidden_dim: int,
    norm_mode: str,
    fused_modules: list[dict] | None = None,
    undo=None,
    gate_up_mode: str = "up_only",
    swiglu_input_means: torch.Tensor | Mapping[int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Apply input-side projection on `gate_up_proj`/`gate_proj`/`up_proj` for the selected routed expert support.

    Implements LoMC support-shared input-side editing (arXiv:2606.13709, issue #1129) with SwiGLU implicit-bias
    protection (arXiv:2612.14224, issue #1164):
    - ``"up_only"`` (default): leaves ``gate_proj`` / gate half of fused ``gate_up_proj`` untouched so
      ``W_gate @ mu_l`` is bit-exact invariant.
    - ``"orthogonalize_gate"``: projects ``up`` with full ``r_l`` and projects ``gate`` with ``r_l``
      orthogonalized against ``mu_l`` so ``W_gate @ mu_l`` remains invariant.
    - ``"both"``: legacy unguarded input projection on both ``gate`` and ``up``.
    """
    if gate_up_mode not in GATE_UP_MODES:
        raise ValueError(f"gate_up_mode must be one of {GATE_UP_MODES}, got {gate_up_mode!r} (issue #1164)")
    decoder_path, _ = text_decoder_layers(model)
    decoder_prefix = f"{decoder_path}." if decoder_path else ""
    config = getattr(model, "config", None)
    count, count_named_by = expert_count_from(config)
    named_by = (
        f"the shape the parameter carries against the expert count {count_named_by}"
        if count is not None
        else "the shape the parameter carries against the layer's down_proj expert count"
    )
    model_types = model_types_of(config)
    side, side_named_by = fused_output_side(model_types)
    gate_up_interleaved_by_family = fused_gate_up_interleaved(model_types)

    layer_fused_info: dict[int, tuple[int, int]] = {}
    for entry in fused_modules or []:
        if entry.get("axis") is None:
            continue
        fname = entry["parameter"]
        try:
            fparam = model.get_parameter(fname)
        except AttributeError:
            continue
        if fparam is None or fparam.dim() != 3:
            continue
        faxis = int(entry["axis"])
        layer_fused_info[_layer_index(fname)] = (faxis, int(fparam.shape[faxis]))

    gate_up_stats: dict[str, Any] = {
        "mode": gate_up_mode,
        "modules": {},
        "fused": {},
    }

    def _gate_diag(W_before: torch.Tensor, W_after: torch.Tensor, mu_vec: torch.Tensor | None, cos_val: float | None) -> dict[str, Any]:
        diag: dict[str, Any] = {"cos_r_mu": round(float(cos_val), 6) if cos_val is not None else None}
        if mu_vec is not None:
            mu64 = mu_vec.to(device=W_before.device, dtype=torch.float64).reshape(-1)
            gb = W_before.detach().to(torch.float64) @ mu64
            ga = W_after.detach().to(torch.float64) @ mu64
            diag["gate_positive_rate_before"] = round(float((gb > 0).to(torch.float64).mean().item()), 6)
            diag["gate_positive_rate_after"] = round(float((ga > 0).to(torch.float64).mean().item()), 6)
            denom = max(float(gb.norm().item()), 1e-12)
            diag["gate_mu_preservation_error"] = round(float((ga - gb).norm().item()) / denom, 8)
        return diag

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if decoder_prefix and not name.startswith(decoder_prefix):
            continue
        leaf = name.split(".")[-1]
        if leaf not in EXPERT_GATE_UP_SUFFIXES:
            continue
        if is_gate(name) or classify_expert(name) != "routed":
            continue
        layer = _decoder_layer_number(name)
        if layer is None:
            continue
        alpha = float(mlp_alphas.get(layer, 0.0))
        if alpha == 0.0:
            continue
        selected_set = set(resolved_support.get(layer, []))
        e_idx = _expert_index(name)
        if e_idx is None or e_idx not in selected_set:
            continue
        if leaf == "gate_proj" and gate_up_mode == "up_only":
            gate_up_stats["modules"][name] = {
                "layer": layer,
                "expert": e_idx,
                "applied": False,
                "reason": "gate_proj protected under gate_up_mode='up_only' (SwiGLU implicit bias, issue #1164)",
            }
            continue
        W = edit_tensor(model, name)
        if W is None or W.device.type == "meta":
            continue
        if W.dtype not in EDITABLE_WEIGHT_DTYPES:
            raise ValueError(
                f"{name} holds its weight as {W.dtype}, a quantized layer ({type(module).__name__}). "
                "Ablator edits the BF16 weights; pass the unquantized checkpoint (issue #965)"
            )
        if int(W.shape[1]) != int(hidden_dim):
            continue
        read_rows, row_numbers = rows_for(layer)
        compute = projection_compute_dtype(W, None)
        r_read = read_rows.to(device=W.device, dtype=compute)
        mu_vec = _resolve_swiglu_mean_for_layer(swiglu_input_means, layer, int(hidden_dim))
        W_orig = W.detach()
        fro_before = float(W_orig.norm().item())
        diag: dict[str, Any] = {}

        if leaf == "gate_proj" and gate_up_mode == "orthogonalize_gate":
            if mu_vec is None:
                raise ValueError(
                    f"gate_up_mode='orthogonalize_gate' requires swiglu_input_means for layer {layer} (issue #1164)"
                )
            r_gate, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=W.device))
            if r_gate is None:
                gate_up_stats["modules"][name] = {
                    "layer": layer,
                    "expert": e_idx,
                    "applied": False,
                    "reason": "direction collinear with swiglu_input_means; gate_proj left untouched (#1164)",
                    **_gate_diag(W_orig, W_orig, mu_vec, cos_val),
                }
                continue
            W_new, _, _, _ = edit_one_tensor(W_orig, r_gate, alpha, None, norm_mode, side="in")
            written = W_new.to(W.dtype)
            diag = _gate_diag(W_orig, written, mu_vec, cos_val)
            rows2d_undo = r_gate.reshape(-1, r_gate.shape[-1])
        else:
            W_new, _, _, _ = edit_one_tensor(W_orig, r_read, alpha, None, norm_mode, side="in")
            written = W_new.to(W.dtype)
            if leaf == "gate_proj" and mu_vec is not None:
                _, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=W.device))
                diag = _gate_diag(W_orig, written, mu_vec, cos_val)
            rows2d_undo = r_read.reshape(-1, r_read.shape[-1])

        if undo is not None:
            written = undo.record(W, written, right=rows2d_undo, name=name)
        with torch.no_grad():
            W.copy_(written)
        gate_up_stats["modules"][name] = {
            "layer": layer,
            "expert": e_idx,
            "applied": True,
            "alpha": alpha,
            "side": "in",
            "gate_up_mode": gate_up_mode,
            "rows": list(row_numbers),
            "fro_before": round(fro_before, 6),
            "fro_after": round(float(W.detach().norm().item()), 6),
            **diag,
        }

    scan = getattr(model, "named_parameters", None)
    if scan is not None:
        for name, declared in scan():
            leaf = name.split(".")[-1]
            if leaf not in EXPERT_GATE_UP_SUFFIXES or declared.dim() != 3:
                continue
            if decoder_prefix and not name.startswith(decoder_prefix):
                continue
            if is_gate(name) or classify_expert(name) != "routed":
                continue
            layer = _decoder_layer_number(name)
            if layer is None:
                continue
            alpha = float(mlp_alphas.get(layer, 0.0))
            if alpha == 0.0:
                continue
            selected_sorted = sorted(set(resolved_support.get(layer, [])))
            if not selected_sorted:
                gate_up_stats["fused"][name] = {
                    "applied": False,
                    "selected_experts": [],
                    "reason": "no routed expert selected for this layer under support-gated editing",
                }
                continue
            if declared.dtype not in EDITABLE_WEIGHT_DTYPES:
                raise ValueError(
                    f"{name} holds its weight as {declared.dtype}, a quantized parameter. "
                    "Ablator edits the BF16 weights; pass the unquantized checkpoint (issue #965)"
                )
            fallback_axis, fallback_count = layer_fused_info.get(layer, (None, None))
            layer_count = count if count is not None else fallback_count
            axis, note = expert_axis(declared, layer_count, named_by)
            if axis is None and fallback_axis is not None and fallback_count is not None:
                if int(declared.shape[fallback_axis]) == int(fallback_count):
                    axis = int(fallback_axis)
            if axis is None:
                gate_up_stats["fused"][name] = {
                    "applied": False,
                    "shape": [int(s) for s in declared.shape],
                    "reason": note["read_as"],
                }
                continue
            param = edit_param(model, name)
            if param is None or param.device.type == "meta":
                gate_up_stats["fused"][name] = {
                    "applied": False,
                    "axis": axis,
                    "reason": "the parameter is meta, so the tensor the forward reads was not read",
                }
                continue
            num_experts = int(param.shape[axis])
            for e_idx in selected_sorted:
                if e_idx < 0 or e_idx >= num_experts:
                    raise ValueError(
                        f"expert_support[{layer}] contains out-of-range expert index {e_idx} "
                        f"for {name} with {num_experts} experts"
                    )
            slice_shape = [s for k, s in enumerate(param.shape) if k != axis]
            in_dim = int(slice_shape[0] if side == "last" else slice_shape[-1])
            if in_dim != int(hidden_dim):
                gate_up_stats["fused"][name] = {
                    "applied": False,
                    "axis": axis,
                    "experts": num_experts,
                    "reason": (
                        f"the slice input dim {in_dim} (output_side={side!r}) does not match "
                        f"hidden size {int(hidden_dim)}, so the parameter was not edited"
                    ),
                }
                continue
            read_rows, row_numbers = rows_for(layer)
            compute = projection_compute_dtype(param, None)
            r_read = read_rows.to(device=param.device, dtype=compute)
            rows2d = r_read.reshape(-1, r_read.shape[-1])
            mu_vec = _resolve_swiglu_mean_for_layer(swiglu_input_means, layer, int(hidden_dim))
            r_gate_orth: torch.Tensor | None = None
            cos_val: float | None = None
            if leaf == "gate_up_proj" and gate_up_mode == "orthogonalize_gate":
                if mu_vec is None:
                    raise ValueError(
                        f"gate_up_mode='orthogonalize_gate' requires swiglu_input_means for layer {layer} (issue #1164)"
                    )
                r_gate_orth, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=param.device))
            elif mu_vec is not None:
                _, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=param.device))

            owner_mod = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            gate_up_interleaved = gate_up_interleaved_by_family or (
                getattr(owner_mod, "is_concatenated", True) is False
            )
            moved = torch.moveaxis(param, axis, 0)
            fro_before = float(moved.detach().norm().item())
            expert_diags: dict[int, dict[str, Any]] = {}
            try:
                with torch.no_grad():
                    for i in selected_sorted:
                        W_orig = moved[i].detach()
                        if side == "last":
                            W_orig = W_orig.T.contiguous()
                        if leaf == "gate_up_proj" and gate_up_mode in ("up_only", "orthogonalize_gate") and W_orig.shape[0] % 2 == 0:
                            W_gate_orig, W_up_orig = _split_fused_gate_up_rows(
                                W_orig, interleaved=gate_up_interleaved
                            )
                            if gate_up_mode == "up_only" or r_gate_orth is None:
                                W_gate_new = W_gate_orig
                            else:
                                W_gate_new, _, _, _ = edit_one_tensor(
                                    W_gate_orig, r_gate_orth, alpha, None, norm_mode, side="in"
                                )
                            W_up_new, _, _, _ = edit_one_tensor(
                                W_up_orig, r_read, alpha, None, norm_mode, side="in"
                            )
                            W_new = _merge_fused_gate_up_rows(
                                W_gate_new, W_up_new, interleaved=gate_up_interleaved
                            )
                            written = (W_new.T if side == "last" else W_new).to(param.dtype)
                            if mu_vec is not None:
                                written_2d = written.T if side == "last" else written
                                W_gate_written, _ = _split_fused_gate_up_rows(
                                    written_2d, interleaved=gate_up_interleaved
                                )
                                expert_diags[i] = _gate_diag(
                                    W_gate_orig,
                                    W_gate_written,
                                    mu_vec,
                                    cos_val,
                                )
                            if undo is not None:
                                undo.hold(moved[i])
                        else:
                            W_new, _, _, _ = edit_one_tensor(W_orig, r_read, alpha, None, norm_mode, side="in")
                            written = (W_new.T if side == "last" else W_new).to(param.dtype)
                            if leaf == "gate_up_proj" and mu_vec is not None and W_orig.shape[0] % 2 == 0:
                                written_2d = written.T if side == "last" else written
                                W_gate_orig, _ = _split_fused_gate_up_rows(
                                    W_orig, interleaved=gate_up_interleaved
                                )
                                W_gate_written, _ = _split_fused_gate_up_rows(
                                    written_2d, interleaved=gate_up_interleaved
                                )
                                expert_diags[i] = _gate_diag(
                                    W_gate_orig,
                                    W_gate_written,
                                    mu_vec,
                                    cos_val,
                                )
                            if undo is not None:
                                written = undo.record(
                                    moved[i],
                                    written,
                                    **({"left": rows2d.T} if side == "last" else {"right": rows2d}),
                                    name=f"{name}#{i}",
                                    layout=("in_out" if side == "last" else "out_in"),
                                )
                        moved[i].copy_(written)
            finally:
                mod_name = name.rsplit(".", 1)[0] if "." in name else None
                _sync_model_hot_experts(model, undo=undo, module=mod_name)
            fused_entry: dict[str, Any] = {
                "applied": True,
                "layer": layer,
                "axis": axis,
                "experts": num_experts,
                "selected_experts": selected_sorted,
                "output_side": side,
                "output_side_named_by": side_named_by,
                "gate_up_mode": gate_up_mode,
                "gate_up_layout": ("interleaved" if gate_up_interleaved else "contiguous"),
                "cos_r_mu": round(float(cos_val), 6) if cos_val is not None else None,
                "alpha": alpha,
                "rows": list(row_numbers),
                "fro_before": round(fro_before, 6),
                "fro_after": round(float(param.detach().norm().item()), 6),
            }
            if expert_diags:
                fused_entry["gate_diagnostics"] = expert_diags
            gate_up_stats["fused"][name] = fused_entry

    return gate_up_stats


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
    fused_modules: list[dict] | None = None,
    # The row each layer is read against, for a per-layer acquisition (issue #140). A stack of per-layer
    # directions is not one span: projecting every layer against every row would move a layer by another layer's
    # direction. None means the run reads the rows as one basis.
    rows_by_layer: dict[int, int] | None = None,
    # The modules the input side reaches and the strength the run named for it (issue #144). A run that named no
    # input side wrote nothing there, which is not read as an input side that measured zero.
    input_modules: list[str] | None = None,
    input_alphas: dict[int, float] | None = None,
    # The gain the classification read between the residual and each input-side module's input (issue #508). A
    # module the residual reaches with no norm in between carries nothing here, so the projection is the one issue
    # #144 wrote, which is not read as a gain read as zero.
    input_gains: dict[str, torch.Tensor] | None = None,
    # The classification entry the record puts per input-side module (issue #508), so the number the edit ran on is
    # named from the reading that decided it.
    input_gain_by_name: dict[str, dict] | None = None,
    # The record a caller puts its weights back from (issue #1046): every weight this call writes is handed to it
    # before the write, with the value it takes. None writes without keeping anything.
    undo=None,
    # Optional per-module sparse column masks/indices for Sparbliteration closed-form column editing (issue #1119).
    column_masks: Mapping[str, torch.Tensor] | None = None,
    # Optional per-module approximate left null-space bases for STEEREDIT benign-key-preserving editing (issue #1120).
    nullspace_bases: Mapping[str, torch.Tensor | NullSpaceBasis] | None = None,
    # Optional LoMC support-gated MoE editing controls (arXiv:2606.13709, issue #1129;
    # SwiGLU implicit-bias & MoE late-1/3 / shared-expert guards, issue #1164).
    moe_experts: str | None = None,
    expert_support: Mapping[int, Sequence[int]] | None = None,
    top_aligned_experts: int | None = None,
    edit_support_gate_up: bool = False,
    gate_up_mode: str = "up_only",
    swiglu_input_means: torch.Tensor | Mapping[int, torch.Tensor] | None = None,
    protect_late_third_layers: bool = True,
    late_third_alpha_cap: float = 0.0,
    protect_shared_expert: bool = True,
    # Mean-anchored projection (ACE / RDA, issue #940):
    # - 'origin': standard origin-anchored projection (I - alpha R^T R) W
    # - 'orthogonalized': direction orthogonalized against mu_safe, then origin projection
    # - 'mean_anchored': origin projection + constant residual anchor term
    #   + alpha * D^-1 (R^T R mu_safe) added once per edited layer via an existing bias tensor
    projection_mode: str = "origin",
    anchor_mean: torch.Tensor | Mapping[int, torch.Tensor] | None = None,
    anchor_provenance: dict[str, Any] | None = None,
    # Post-norm gain regularization controls (arXiv:2611.17846 App. B.2, issue #1402).
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
    # Optional mHC / multi-stream ballast constant & gate/write nullspace protection (arXiv:2612.18878, issue #1405).
    mhc_ballast_constraints: dict[str, Any] | None = None,
) -> dict:
    """Apply the weight edit in place. direction is the (hidden,) residual-space
    direction; the alpha dicts map decoder-layer index -> scale (0 = untouched).

    norm_mode:
      'none': plain projection
      'pre' : normalize each input column, project, and restore its norm; a per-column scale commutes with the
              row-side projection, so this writes the plain projection (issue #258)
      'full': project, then rescale each input column back to its original norm (issue #258)

    gammas: per-sublayer post-norm gains (see resolve_gammas); None entries or
    None overall mean no correction.

    Returns per-module stats for the manifest. `by_row` sums, per basis row and per kind, the energy this
    call actually takes from the weights: the piece the projection removes is
    `alpha * outer(D^-1 r_j, r_j^T D W_base)`, whose squared Frobenius norm is
    `alpha^2 * ||D^-1 r_j||^2 * ||r_j^T D W_base||^2` (D is the post-norm gain, absent on pre-norm
    architectures). Under `full` the per-column rescale of the projected weight is recorded apart from the rows (issue #258). The measurement is on the weight
    as this module is edited — the same normalized base, the same gain, the same device — so a row that
    carries energy in the samples but none in the weights reads as taking none here (issue #44).

    The row list is that projection piece, not the whole change this call makes to a weight: the base
    normalization under `pre` and the rescale `(1 - factor) * W_base` under `full` also move the weight and
    belong to no basis row, so they are recorded apart as `removed_energy_unattributed_to_rows`.

    `fused_modules` is the list `find_edit_modules` put for parameters that hold several experts' down_proj in
    one tensor. The same projection is applied to each expert's slice, so a fused parameter is read as one
    tensor per expert, and the record names the axis it read the experts on. A parameter whose shape cannot name
    the axis is not edited: the record names it as not read instead of picking an axis (issue #132). The post-norm
    gain is read on the sublayer output, so a routed expert whose contribution is scaled by its routing weight is
    not the same reading as a dense MLP; the record says which side the gain was applied to.
    """
    modules = dict(model.named_modules())
    r = normalize_direction(direction)
    rows = r if r.dim() == 2 else r.unsqueeze(0)
    if rows_by_layer is None:
        refuse_not_orthonormal(rows, "apply_edit")

    if projection_mode not in PROJECTION_MODES:
        raise ValueError(f"projection_mode must be one of {PROJECTION_MODES}, got {projection_mode!r} (issue #940)")
    if projection_mode == "mean_anchored" and anchor_mean is None:
        raise ValueError("projection_mode='mean_anchored' requires anchor_mean (mu_safe) (issue #940)")
    post_norm_mode, post_norm_ridge_factor, post_norm_max_condition = validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )

    if moe_experts is not None and moe_experts not in EXPERT_SCOPES:
        raise ValueError(f"moe_experts must be one of {EXPERT_SCOPES}, got {moe_experts!r}")
    if top_aligned_experts is not None and (
        isinstance(top_aligned_experts, bool)
        or not isinstance(top_aligned_experts, int)
        or top_aligned_experts < 1
    ):
        raise ValueError(f"top_aligned_experts must be a positive integer, got {top_aligned_experts!r}")
    if expert_support is not None and top_aligned_experts is not None:
        raise ValueError("apply_edit cannot accept both expert_support and top_aligned_experts (issue #1129)")
    support_gated = (
        moe_experts == "top_aligned"
        or expert_support is not None
        or top_aligned_experts is not None
    )
    if moe_experts is not None and moe_experts != "top_aligned" and (
        expert_support is not None or top_aligned_experts is not None
    ):
        raise ValueError(
            f"expert_support / top_aligned_experts require moe_experts='top_aligned' (or None), "
            f"got moe_experts={moe_experts!r} (issue #1129)"
        )
    if moe_experts == "top_aligned" and expert_support is None and top_aligned_experts is None:
        raise ValueError(
            "moe_experts='top_aligned' requires either expert_support or top_aligned_experts (issue #1129)"
        )
    if edit_support_gate_up and not support_gated:
        raise ValueError(
            "edit_support_gate_up=True requires moe_experts='top_aligned' (or expert_support / "
            "top_aligned_experts) (issue #1129)"
        )
    if gate_up_mode not in GATE_UP_MODES:
        raise ValueError(f"gate_up_mode must be one of {GATE_UP_MODES}, got {gate_up_mode!r} (issue #1164)")
    if isinstance(late_third_alpha_cap, bool) or not isinstance(late_third_alpha_cap, (int, float)) or late_third_alpha_cap < 0.0:
        raise ValueError(f"late_third_alpha_cap must be >= 0.0, got {late_third_alpha_cap!r} (issue #1164)")

    # Resolve optional mHC ballast constant + gate/write nullspace protection BEFORE any weight write (issue #1405).
    attn_alphas = dict(attn_alphas)
    mlp_alphas = dict(mlp_alphas)
    input_alphas = dict(input_alphas) if input_alphas is not None else None
    mhc_projected_rows: dict[int, torch.Tensor] = {}
    mhc_ballast_stats: dict[str, Any] | None = None
    if mhc_ballast_constraints is not None:
        if not isinstance(mhc_ballast_constraints, dict):
            raise ValueError("mhc_ballast_constraints must be a dict or None (issue #1405)")
        if norm_mode == "full":
            raise ValueError(
                "norm_mode='full' is incompatible with mhc_ballast_constraints: per-column rescaling alters weight "
                "components outside the nullspace-projected direction and leaks into protected constants and "
                "downstream gate/write networks (issue #1405)"
            )
        raw_early = mhc_ballast_constraints.get("protect_early_layers", 0)
        if raw_early is None:
            raw_early = 0
        if isinstance(raw_early, bool) or not isinstance(raw_early, int) or raw_early < 0:
            raise ValueError(f"protect_early_layers must be a non-negative int, got {raw_early!r} (issue #1405)")
        protect_early = int(raw_early)
        min_ret = float(mhc_ballast_constraints.get("min_retention", DEFAULT_MHC_MIN_RETENTION))
        allow_unprotected = bool(mhc_ballast_constraints.get("allow_unprotected_layers", False))
        raw_excl = {int(l) for l in (mhc_ballast_constraints.get("exclude_layers") or ())}
        negligible_excl = {int(l) for l in (mhc_ballast_constraints.get("negligible_write_layers") or ())}
        all_seen_layers = (
            set(int(k) for k in attn_alphas)
            | set(int(k) for k in mlp_alphas)
            | set(int(k) for k in (input_alphas or {}))
            | {_layer_index(n) for n in attn_modules}
            | {_layer_index(n) for n in mlp_modules}
            | {_layer_index(e["parameter"]) for e in (fused_modules or []) if e.get("parameter")}
        )
        early_excl = {l for l in all_seen_layers if l < protect_early}
        combined_excl = sorted(raw_excl | early_excl | negligible_excl)
        for lyr in combined_excl:
            if lyr in attn_alphas:
                attn_alphas[lyr] = 0.0
            if lyr in mlp_alphas:
                mlp_alphas[lyr] = 0.0
            if input_alphas is not None and lyr in input_alphas:
                input_alphas[lyr] = 0.0

        consts_map = mhc_ballast_constraints.get("constants_by_layer") or {}
        gw_map = mhc_ballast_constraints.get("gate_write_by_layer") or {}
        basis_map = mhc_ballast_constraints.get("protected_basis_by_layer") or {}
        global_consts = mhc_ballast_constraints.get("constants")
        global_gw = mhc_ballast_constraints.get("gate_write_matrices")
        global_basis = mhc_ballast_constraints.get("protected_basis")

        active_layers = sorted(
            l for l in all_seen_layers
            if float(attn_alphas.get(l, 0.0)) != 0.0
            or float(mlp_alphas.get(l, 0.0)) != 0.0
            or float((input_alphas or {}).get(l, 0.0)) != 0.0
        )
        # Refuse combining mHC ballast orthogonality with non-exact post-norm regularization (ridge/clip), where
        # the actual residual write direction diag(gamma) A deviates from r_perp (PR #1425 M8).
        if gammas and post_norm_mode != "exact":
            g_active = [
                l for l in active_layers
                if ((gammas.get("attn") or {}).get(l) is not None and float(attn_alphas.get(l, 0.0)) != 0.0)
                or ((gammas.get("mlp") or {}).get(l) is not None and float(mlp_alphas.get(l, 0.0)) != 0.0)
            ]
            if g_active:
                raise ValueError(
                    f"mhc_ballast_constraints on post-norm layers {g_active} requires post_norm_mode='exact' "
                    f"(got {post_norm_mode!r}): under ridge/clip, diag(gamma) A deviates from r_perp and leaks "
                    "into protected constants/gates (issue #1405)"
                )

        by_layer_mhc: dict[int, dict[str, Any]] = {}
        unprotected_active: list[int] = []
        layers_without_gw: list[int] = []
        missing_const_active: list[int] = []
        missing_gw_active: list[int] = []
        require_consts = bool(mhc_ballast_constraints.get("require_constants", True))
        require_gw = bool(
            mhc_ballast_constraints.get(
                "require_gate_write",
                mhc_ballast_constraints.get("target", "writer") != "block_input",
            )
        )
        final_layers = (
            {int(l) for l in (mhc_ballast_constraints.get("final_layers") or ())}
            if mhc_ballast_constraints.get("target", "writer") == "writer"
            else set()
        )
        missing_next_gw_layers = {
            int(l) for l in (mhc_ballast_constraints.get("missing_next_block_gate_write_layers") or ())
        }
        for lyr in active_layers:
            l_const = consts_map.get(lyr, consts_map.get(str(lyr), global_consts))
            l_gw = _normalize_matrix_sequence(gw_map.get(lyr, gw_map.get(str(lyr), global_gw)))
            l_basis = basis_map.get(lyr, basis_map.get(str(lyr), global_basis))
            if l_const is None and not l_gw and l_basis is None:
                unprotected_active.append(lyr)
                continue
            if rows_by_layer is not None and lyr not in rows_by_layer:
                continue
            if require_consts and l_const is None and l_basis is None:
                missing_const_active.append(lyr)
            incomplete_gw = (not l_gw) or (lyr in missing_next_gw_layers)
            if incomplete_gw and l_basis is None:
                layers_without_gw.append(lyr)
                if require_gw and lyr not in final_layers:
                    missing_gw_active.append(lyr)
                    # Do NOT `continue`: if the caller opted out via allow_unprotected_layers=True, still apply
                    # whatever constant/intra-block protection IS available rather than falling back to raw rows.
            base_rows = rows if rows_by_layer is None else rows[int(rows_by_layer[lyr]): int(rows_by_layer[lyr]) + 1]
            proj_rows, rep = project_direction_to_protected_nullspace(
                base_rows,
                constants=l_const,
                gate_write_matrices=l_gw,
                protected_basis=l_basis,
                min_retention=min_ret,
                normalize=True,
            )
            mhc_projected_rows[lyr] = proj_rows
            by_layer_mhc[lyr] = rep

        if unprotected_active and not allow_unprotected:
            raise ValueError(
                f"mhc_ballast_constraints missing protection data (constants / gate_write / protected_basis) for "
                f"active layer(s) {unprotected_active}; exclude those layers, supply full diagnostics, or pass "
                "allow_unprotected_layers=True (issue #1405)"
            )
        if missing_const_active and not allow_unprotected:
            raise ValueError(
                f"mhc_ballast_constraints missing stream constants for active layer(s) {missing_const_active} with "
                "require_constants=True; supply observed stream constant diagnostics or opt out explicitly with "
                "require_constants=False / allow_unprotected_layers=True (issue #1405)"
            )
        if missing_gw_active and not allow_unprotected:
            raise ValueError(
                f"mhc_ballast_constraints missing complete downstream gate/write matrices for non-final active "
                f"layer(s) {missing_gw_active}; supply downstream (W_d, W_w) diagnostics, mark true terminal layers "
                "via final_layers, or opt out explicitly with require_gate_write=False / allow_unprotected_layers=True "
                "(issue #1405)"
            )

        mhc_ballast_stats = {
            "active": True,
            "protect_early_layers": protect_early,
            "excluded_early_layers": sorted(early_excl),
            "excluded_negligible_write_layers": sorted(negligible_excl),
            "excluded_layers": combined_excl,
            "unprotected_active_layers": unprotected_active,
            "layers_without_gate_write": layers_without_gw,
            "missing_constants_layers": missing_const_active,
            "missing_gate_write_layers": missing_gw_active,
            "by_layer": by_layer_mhc,
            "min_retention": (
                min((r["retention_min"] for r in by_layer_mhc.values()), default=1.0)
            ),
            "max_constant_dot": (
                max((r["max_constant_dot"] for r in by_layer_mhc.values()), default=0.0)
            ),
            "max_constant_cosine": (
                max((r["max_constant_cosine"] for r in by_layer_mhc.values()), default=0.0)
            ),
            "max_gate_write_dot": (
                max((r["max_gate_write_dot"] for r in by_layer_mhc.values()), default=0.0)
            ),
            "max_gate_write_cosine": (
                max((r["max_gate_write_cosine"] for r in by_layer_mhc.values()), default=0.0)
            ),
        }

    def rows_for(layer):
        """The rows one layer is projected against, and the numbers they carry in the record (issue #140, #1405)."""
        if rows_by_layer is None:
            row_nums = list(range(rows.shape[0]))
            return (mhc_projected_rows[layer] if layer in mhc_projected_rows else rows), row_nums
        row = int(rows_by_layer[layer])
        return (mhc_projected_rows[layer] if layer in mhc_projected_rows else rows[row: row + 1]), [row]

    resolved_support: dict[int, list[int]] = {}
    if support_gated:
        has_routed_candidates = any(classify_expert(n) == "routed" for n in mlp_modules) or bool(fused_modules)
        if not has_routed_candidates:
            discovered = find_edit_modules(model, moe_experts="top_aligned", classify_input=False)
            existing_mlp = set(mlp_modules)
            routed_mlp = [n for n in discovered["mlp"] if classify_expert(n) == "routed" and n not in existing_mlp]
            if routed_mlp:
                mlp_modules = list(mlp_modules) + routed_mlp
            if discovered["fused"]:
                existing_fused = {e["parameter"] for e in (fused_modules or [])}
                extra_fused = [e for e in discovered["fused"] if e["parameter"] not in existing_fused]
                if extra_fused:
                    fused_modules = list(fused_modules or []) + extra_fused

        if expert_support is not None:
            for layer_key, idxs in expert_support.items():
                if isinstance(layer_key, bool) or not isinstance(layer_key, int):
                    raise ValueError(f"expert_support layer key must be int, got {layer_key!r}")
                clean_idxs: list[int] = []
                for idx in idxs:
                    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                        raise ValueError(
                            f"expert_support[{layer_key}] contains invalid expert index {idx!r}"
                        )
                    if idx not in clean_idxs:
                        clean_idxs.append(int(idx))
                resolved_support[int(layer_key)] = sorted(clean_idxs)
        else:
            assert top_aligned_experts is not None
            from ..extract.routing import select_top_aligned_experts

            for entry in fused_modules or []:
                if entry.get("axis") is None:
                    continue
                fname = entry["parameter"]
                layer = _layer_index(fname)
                if mlp_alphas.get(layer, 0.0) == 0.0:
                    continue
                fparam = edit_param(model, fname, hold=False)
                if fparam is None or fparam.device.type == "meta":
                    continue
                faxis = int(entry["axis"])
                fside = entry.get("output_side", "first")
                fslice = [s for k, s in enumerate(fparam.shape) if k != faxis]
                if fused_slice_output_mismatch(fslice, rows.shape[-1], fside) is not None:
                    continue
                read_rows, _ = rows_for(layer)
                sel = select_top_aligned_experts(
                    fparam,
                    read_rows,
                    top_e=top_aligned_experts,
                    expert_axis=faxis,
                    output_side=fside,
                )
                resolved_support[layer] = list(sel["selected_experts"])

            routed_by_layer: dict[int, list[tuple[int, str]]] = {}
            for name in mlp_modules:
                if classify_expert(name) != "routed":
                    continue
                e_idx = _expert_index(name)
                if e_idx is None:
                    continue
                layer = _layer_index(name)
                if layer in resolved_support or mlp_alphas.get(layer, 0.0) == 0.0:
                    continue
                routed_by_layer.setdefault(layer, []).append((e_idx, name))
            for layer, pairs in sorted(routed_by_layer.items()):
                pairs.sort(key=lambda pair: pair[0])
                valid_indices: list[int] = []
                valid_weights: list[torch.Tensor] = []
                for e_idx, name in pairs:
                    w = edit_tensor(model, name, hold=False)
                    if w is not None and w.device.type != "meta":
                        valid_indices.append(e_idx)
                        valid_weights.append(w)
                if valid_weights:
                    read_rows, _ = rows_for(layer)
                    sel = select_top_aligned_experts(
                        valid_weights,
                        read_rows,
                        top_e=top_aligned_experts,
                        output_side="rows",
                    )
                    resolved_support[layer] = [valid_indices[pos] for pos in sel["selected_experts"]]

        for entry in fused_modules or []:
            if entry.get("axis") is None:
                continue
            fname = entry["parameter"]
            layer = _layer_index(fname)
            if mlp_alphas.get(layer, 0.0) == 0.0:
                continue
            fparam = model.get_parameter(fname)
            if fparam is None:
                continue
            num_experts = int(fparam.shape[int(entry["axis"])])
            for e_idx in resolved_support.get(layer, []):
                if e_idx < 0 or e_idx >= num_experts:
                    raise ValueError(
                        f"expert_support[{layer}] contains out-of-range expert index {e_idx} "
                        f"for {fname} with {num_experts} experts"
                    )

        routed_indices_by_layer: dict[int, set[int]] = {}
        for name in mlp_modules:
            if classify_expert(name) != "routed":
                continue
            e_idx = _expert_index(name)
            if e_idx is None:
                continue
            layer = _layer_index(name)
            if mlp_alphas.get(layer, 0.0) == 0.0:
                continue
            routed_indices_by_layer.setdefault(layer, set()).add(e_idx)
        for layer, available in routed_indices_by_layer.items():
            for e_idx in resolved_support.get(layer, []):
                if e_idx not in available:
                    raise ValueError(
                        f"expert_support[{layer}] contains out-of-range expert index {e_idx}; "
                        f"discovered routed experts for layer {layer}: {sorted(available)}"
                    )

        fused_layers = {
            _layer_index(entry["parameter"])
            for entry in (fused_modules or [])
            if entry.get("axis") is not None and mlp_alphas.get(_layer_index(entry["parameter"]), 0.0) != 0.0
        }
        routed_layers = fused_layers | set(routed_indices_by_layer)
        for layer, idxs in resolved_support.items():
            if idxs and mlp_alphas.get(layer, 0.0) != 0.0 and layer not in routed_layers:
                raise ValueError(
                    f"expert_support[{layer}] names routed experts {idxs}, but layer {layer} has no "
                    "routed down_proj modules or fused parameters to edit (issue #1129)"
                )

    # MoE safety guards for LoMC support-gated editing (arXiv:2612.12529, issue #1164):
    # - Protect late-1/3 layers (l >= floor(2L/3)) by excluding or capping alpha.
    # - Protect shared experts from top-E routed editing by default.
    effective_mlp_alphas = dict(mlp_alphas)
    late_third_start: int | None = None
    protected_late_layers: list[int] = []
    protected_shared_modules: list[str] = []
    if support_gated:
        num_layers_cfg, _ = layer_count_from(getattr(model, "config", None))
        if num_layers_cfg is not None and int(num_layers_cfg) >= 2:
            late_third_start = (2 * int(num_layers_cfg)) // 3
            if protect_late_third_layers:
                for lyr in sorted(set(resolved_support) | set(effective_mlp_alphas)):
                    if int(lyr) >= late_third_start:
                        protected_late_layers.append(int(lyr))
                        if float(late_third_alpha_cap) <= 0.0:
                            resolved_support[int(lyr)] = []
                            effective_mlp_alphas[int(lyr)] = 0.0
                        else:
                            effective_mlp_alphas[int(lyr)] = min(
                                float(effective_mlp_alphas.get(int(lyr), 0.0)),
                                float(late_third_alpha_cap),
                            )
        if protect_shared_expert:
            kept_mlp: list[str] = []
            for name in mlp_modules:
                if classify_expert(name) == "shared":
                    protected_shared_modules.append(name)
                else:
                    kept_mlp.append(name)
            mlp_modules = kept_mlp
    mlp_alphas = effective_mlp_alphas

    stats: dict = {"attn": {}, "mlp": {}, "input": {}, "norm_mode": norm_mode,
                   # The side the projection acted on for each module group (issue #144). An input side is read on
                   # the module's own input, so no post-norm gain is applied to it.
                   "side_read": {"attn": "out", "mlp": "out", "input": "in"},
                   # How the rows were read: one span for every layer, or the row of the layer each tensor names
                   # (issue #140). A stack of per-layer directions is not an orthonormal basis, so the orthonormal
                   # check is not read on it.
                   "rows_read_as": ("every row is one span the projection reads for every layer"
                                    if rows_by_layer is None else
                                    "each layer is read against the row of the layer its name puts (issue #140)"),
                   "rows_by_layer": dict(rows_by_layer or {}),
                   # The precision the projection runs in, and where the weight's dtype is put back (issue #299).
                   "projection_computed_in": str(projection_compute_dtype(torch.empty(0), None)).split(".")[-1],
                   "dtype_cast_back_at": "the write, once per tensor",
                   "post_norm_correction": bool(gammas),
                   "by_row": {"attn": [0.0] * rows.shape[0], "mlp": [0.0] * rows.shape[0],
                              # The input side is named only when the run has a module on it: a run that
                              # never reached this side should not report it as measured at zero (issue
                              # #144, review round 3).
                              **({"input": [0.0] * rows.shape[0]} if input_modules else {})},
                   "fused": {}}
    if mhc_ballast_stats is not None:
        stats["mhc_ballast_protection"] = mhc_ballast_stats
    gammas = gammas or {}
    # Every side the strengths reach is checked before any weight is written, so a refusal leaves the model as it
    # was rather than with its attention side already edited (issue #380, PR #418 review round 2).
    def writes(param_name: str) -> bool:
        # The loops below skip a weight nothing holds a value for, so its gain is not divided by (review round 4).
        try:
            param = model.get_parameter(param_name)
        except AttributeError:
            return False
        return param is not None and (param.device.type != "meta" or offload_holds(model, param_name))

    for name in attn_modules:
        lyr = _layer_index(name)
        refuse_not_exact(
            gammas, "attn", lyr, attn_alphas.get(lyr, 0.0),
            check_gain=writes(f"{name}.weight"),
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
            rows=(rows_for(lyr)[0] if rows_by_layer is None or lyr in rows_by_layer else None),
        )
    for name in mlp_modules:
        lyr = _layer_index(name)
        refuse_not_exact(
            gammas, "mlp", lyr, mlp_alphas.get(lyr, 0.0),
            check_gain=writes(f"{name}.weight"),
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
            rows=(rows_for(lyr)[0] if rows_by_layer is None or lyr in rows_by_layer else None),
        )
    for entry in (fused_modules or []):
        layer = _layer_index(entry["parameter"])
        refuse_not_exact(
            gammas, "mlp", layer, mlp_alphas.get(layer, 0.0),
            check_gain=fused_entry_edits(model, entry, int(rows.shape[-1])) and writes(entry["parameter"]),
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
            rows=(rows_for(layer)[0] if rows_by_layer is None or layer in rows_by_layer else None),
        )
    # The post-norm gains the correction uses on the sides this call edits, with their raw condition, ridge delta,
    # and effective amplification against GAIN_CONDITION_LIMIT (issue #975, #1402).
    reached: dict[str, dict[int, dict]] = {}
    for kind, layers_reached, alphas in (
            ("attn", [_layer_index(name) for name in attn_modules if writes(f"{name}.weight")], attn_alphas),
            ("mlp", [_layer_index(name) for name in mlp_modules if writes(f"{name}.weight")]
             + [_layer_index(entry["parameter"]) for entry in (fused_modules or [])
                if fused_entry_edits(model, entry, int(rows.shape[-1])) and writes(entry["parameter"])], mlp_alphas)):
        for layer in layers_reached:
            gain = (gammas.get(kind) or {}).get(layer)
            if isinstance(gain, torch.Tensor) and float(alphas.get(layer, 0.0)) != 0.0:
                read = output_gain_read(
                    gain,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                )
                entry_rec = {
                    key: read[key]
                    for key in ("min_abs", "max_abs", "rms", "condition", "over_condition_limit",
                                "delta", "effective_amplification", "condition_capped", "mode")
                }
                if rows_by_layer is None or layer in rows_by_layer:
                    op_m = post_norm_operator_metrics(
                        rows_for(layer)[0],
                        gain,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                    )
                    entry_rec.update(op_m)
                reached.setdefault(kind, {})[layer] = entry_rec
    if reached:
        from .input_gain import GAIN_CONDITION_LIMIT

        over = sorted(f"{kind} {layer}" for kind, by_layer in reached.items()
                      for layer, read in by_layer.items() if read["over_condition_limit"])
        all_reads = [read for by_layer in reached.values() for read in by_layer.values()]
        max_raw_cond = max((r["condition"] for r in all_reads if r["condition"] is not None), default=0.0)
        max_delta = max((r["delta"] for r in all_reads if r["delta"] is not None), default=0.0)
        max_eff_amp = max((r["effective_amplification"] for r in all_reads
                           if r["effective_amplification"] is not None), default=0.0)
        max_left_norm = max((r["left_norm"] for r in all_reads if r.get("left_norm") is not None), default=0.0)
        max_proj_norm = max((r["projector_norm"] for r in all_reads
                             if r.get("projector_norm") is not None), default=0.0)
        max_oblique_res = max((r["oblique_residual"] for r in all_reads
                               if r.get("oblique_residual") is not None), default=0.0)
        effective_max_cond = (
            float(GAIN_CONDITION_LIMIT) if (post_norm_mode == "clip" and post_norm_max_condition is None)
            else post_norm_max_condition
        )
        post_norm_warnings: list[str] = []
        if over:
            if post_norm_mode == "exact":
                post_norm_warnings.append(
                    f"post-norm raw condition exceeds {GAIN_CONDITION_LIMIT} on {len(over)} side(s) "
                    f"(max={max_raw_cond:.2f}) under raw 'exact' 1/g mode; prefer post_norm_mode='ridge' "
                    f"(issue #1402)"
                )
            else:
                post_norm_warnings.append(
                    f"post-norm raw condition exceeds {GAIN_CONDITION_LIMIT} on {len(over)} side(s) "
                    f"(max_raw_condition={max_raw_cond:.2f}); regularized with mode={post_norm_mode!r} "
                    f"(max_delta={max_delta:.4g}, max_projector_norm={max_proj_norm:.2f}, "
                    f"max_left_norm={max_left_norm:.2f}) (issue #1402)"
                )
        stats["post_norm_gain"] = {
            "mode": post_norm_mode,
            "ridge_factor": (post_norm_ridge_factor if post_norm_mode == "ridge" else None),
            "max_condition": effective_max_cond,
            "by_side": reached,
            "condition_limit": GAIN_CONDITION_LIMIT,
            "over_condition_limit": over,
            "max_raw_condition": max_raw_cond,
            "max_delta": max_delta,
            "max_effective_amplification": max_eff_amp,
            "max_left_norm": max_left_norm,
            "max_projector_norm": max_proj_norm,
            "max_oblique_residual": max_oblique_res,
            "warnings": post_norm_warnings,
            "read_as": (
                f"post-norm gain correction applied in mode={post_norm_mode!r} "
                f"(ridge_factor={post_norm_ridge_factor}, max_condition={effective_max_cond}); "
                "sides over GAIN_CONDITION_LIMIT are recorded alongside their ridge delta, operator norms "
                "(||A||_2, ||A B||_2), and oblique residual (issue #975, #1402)"
            ),
        }
    # A module the record names as read through a gain the rebuild could not read again is refused before any
    # weight is written, and only where the loop below would write it: at a nonzero strength, with the input width
    # the row carries (issue #568, PR #610 review rounds 1 and 2). The width is read off the module's own parameter,
    # whose shape a meta placeholder keeps, so the check loads no offloaded weight (PR #610 review round 3).
    unread = getattr(input_gains, "unread", None) or {}
    if unread:
        from .input_gain import refuse_unread_gain

        for name in input_modules or []:
            if name not in unread or (input_alphas or {}).get(_layer_index(name), 0.0) == 0.0:
                continue
            W = getattr(model.get_submodule(name), "weight", None)
            if W is None or int(W.shape[1]) != int(r.shape[-1]):
                continue
            if W.device.type == "meta" and not offload_holds(model, f"{name}.weight"):
                # A placeholder no offload hook holds is skipped by the loop below, so it is not refused (PR #610
                # review round 4).
                continue
            refuse_unread_gain(input_gains, name)

    if column_masks:
        for name in input_modules or []:
            if name in column_masks and (input_alphas or {}).get(_layer_index(name), 0.0) != 0.0:
                raise ValueError(
                    f"column_masks is only supported for output-side writer modules, got input-side module {name!r} "
                    "(issue #1119)"
                )
        for kind_names, alphas in ((attn_modules, attn_alphas), (mlp_modules, mlp_alphas)):
            for name in kind_names:
                if name not in column_masks or alphas.get(_layer_index(name), 0.0) == 0.0:
                    continue
                W_decl = getattr(model.get_submodule(name), "weight", None)
                if W_decl is not None:
                    _resolve_column_indices(column_masks[name], int(W_decl.shape[1]), torch.device("cpu"))
        for entry in fused_modules or []:
            if entry.get("axis") is None:
                continue
            fname = entry["parameter"]
            if mlp_alphas.get(_layer_index(fname), 0.0) == 0.0:
                continue
            fparam = model.get_parameter(fname)
            if fparam is None or (fparam.device.type == "meta" and not offload_holds(model, fname)):
                continue
            faxis = int(entry["axis"])
            fside = entry.get("output_side", "first")
            fslice = [s for k, s in enumerate(fparam.shape) if k != faxis]
            if fused_slice_output_mismatch(fslice, rows.shape[-1], fside) is not None:
                continue
            in_cols = int(fslice[0] if fside == "last" else fslice[1])
            for i in range(int(fparam.shape[faxis])):
                key = f"{fname}#{i}"
                fmask = column_masks[key] if key in column_masks else column_masks.get(fname)
                if fmask is not None:
                    _resolve_column_indices(fmask, in_cols, torch.device("cpu"))

    if nullspace_bases:
        for name in input_modules or []:
            if name in nullspace_bases and (input_alphas or {}).get(_layer_index(name), 0.0) != 0.0:
                raise ValueError(
                    f"nullspace_bases is only supported for output-side writer modules, got input-side module {name!r} "
                    "(issue #1120)"
                )
        for kind_names, alphas in ((attn_modules, attn_alphas), (mlp_modules, mlp_alphas)):
            for name in kind_names:
                if name not in nullspace_bases or alphas.get(_layer_index(name), 0.0) == 0.0:
                    continue
                if column_masks and name in column_masks:
                    raise ValueError(
                        f"cannot specify both column_masks and nullspace_bases for module {name!r} (issue #1120)"
                    )
                if norm_mode == "full":
                    raise ValueError(
                        f"norm_mode='full' is incompatible with nullspace_bases (module {name!r}): "
                        "per-column rescaling perturbs benign keys orthogonal to the null-space basis (issue #1120)"
                    )
                W_decl = getattr(model.get_submodule(name), "weight", None)
                if W_decl is not None:
                    _resolve_nullspace_basis(
                        nullspace_bases[name], int(W_decl.shape[1]), where=f"apply_edit({name})"
                    )
        for entry in fused_modules or []:
            if entry.get("axis") is None:
                continue
            fname = entry["parameter"]
            if mlp_alphas.get(_layer_index(fname), 0.0) == 0.0:
                continue
            fparam = model.get_parameter(fname)
            if fparam is None or (fparam.device.type == "meta" and not offload_holds(model, fname)):
                continue
            faxis = int(entry["axis"])
            fside = entry.get("output_side", "first")
            fslice = [s for k, s in enumerate(fparam.shape) if k != faxis]
            if fused_slice_output_mismatch(fslice, rows.shape[-1], fside) is not None:
                continue
            in_cols = int(fslice[0] if fside == "last" else fslice[1])
            for i in range(int(fparam.shape[faxis])):
                key = f"{fname}#{i}"
                fns = nullspace_bases[key] if key in nullspace_bases else nullspace_bases.get(fname)
                if fns is None:
                    continue
                fmask = (
                    column_masks[key] if (column_masks and key in column_masks)
                    else (column_masks.get(fname) if column_masks else None)
                )
                if fmask is not None:
                    raise ValueError(
                        f"cannot specify both column_masks and nullspace_bases for fused expert {key!r} (issue #1120)"
                    )
                if norm_mode == "full":
                    raise ValueError(
                        f"norm_mode='full' is incompatible with nullspace_bases (fused expert {key!r}): "
                        "per-column rescaling perturbs benign keys orthogonal to the null-space basis (issue #1120)"
                    )
                _resolve_nullspace_basis(fns, in_cols, where=f"apply_edit({key})")

    fused_read = stats["fused"]
    for entry in (fused_modules or []):
        name = entry["parameter"]
        if entry["axis"] is None:
            # The parameter is named, but the shape does not say which axis the experts sit on, so no slice can
            # be read as one expert's down_proj. Nothing is written, and the record names the axis as undecided
            # (issue #132, PR #166 review round 5).
            fused_read[name] = {"applied": False, "shape": entry["named"].get("shape"),
                                "reason": entry["named"]["read_as"]}
            continue
        declared = model.get_parameter(name)
        param = edit_param(model, name)
        if param is None or param.device.type == "meta":
            # Nothing was read as this parameter's tensor, so no slice can be written. A meta parameter is the
            # placeholder an offload hook leaves behind; the tensor the forward reads is the hook's map entry
            # (issue #132, #66).
            fused_read[name] = {"applied": False, "axis": entry["axis"],
                                "reason": "the parameter is meta, so the tensor the forward reads was not read"}
            continue
        axis = int(entry["axis"])
        layer = _layer_index(name)
        alpha = mlp_alphas.get(layer, 0.0)
        if alpha == 0.0:
            fused_read[name] = {"applied": False, "axis": axis, "experts": int(param.shape[axis]),
                                "reason": "the alphas do not reach the layer the parameter sits on"}
            continue
        # The output side of each slice is named by the family, not by the shape: a family that computes `x @ W`
        # holds the hidden side last, and projecting the first axis there edits the input side (issue #261).
        side = entry.get("output_side", "first")
        slice_shape = [s for i, s in enumerate(param.shape) if i != axis]
        mismatch = fused_slice_output_mismatch(slice_shape, rows.shape[-1], side)
        if mismatch is not None:
            fused_read[name] = {"applied": False, "axis": axis, "experts": int(param.shape[axis]),
                                "output_side": side, "reason": mismatch}
            continue
        selected_experts_set: set[int] | None = None
        if support_gated:
            selected_experts_set = set(resolved_support.get(layer, []))
            if not selected_experts_set:
                fused_read[name] = {
                    "applied": False,
                    "axis": axis,
                    "experts": int(param.shape[axis]),
                    "selected_experts": [],
                    "reason": "no routed expert selected for this layer under support-gated editing",
                }
                continue
        read_rows, row_numbers = rows_for(layer)
        gain = (gammas.get("mlp", {}) or {}).get(layer)
        # The edit reads the gain at its own precision; the measured projection below reads it in the weight's
        # dtype, as before (PR #304 review round 1).
        gain = gain.to(device=param.device) if gain is not None else None
        # The row is read at the precision the projection runs in, not at the parameter's dtype: rounding it to
        # bf16 before the projection loses bits the edit does not lose (issue #299, review round 1).
        compute = projection_compute_dtype(param, gain)
        r_read = read_rows.to(device=param.device, dtype=compute)
        gain_read = gain.to(compute) if gain is not None else None
        left_all = (
            post_norm_left_factors(
                r_read, gain_read,
                post_norm_mode=post_norm_mode,
                post_norm_ridge_factor=post_norm_ridge_factor,
                post_norm_max_condition=post_norm_max_condition,
            )
            if gain_read is not None else r_read
        )
        moved = torch.moveaxis(param, axis, 0)
        energy = [0.0] * len(row_numbers)
        # Added on the device over the experts and read back once after the loop (review round 2).
        between = None
        skip_bias_experts: set[int] = set()
        fro_before = float(moved.detach().norm().item())
        try:
            with torch.no_grad():
                for i in range(moved.shape[0]):
                    if selected_experts_set is not None and i not in selected_experts_set:
                        skip_bias_experts.add(i)
                        continue
                    # A slice stored output-last is read transposed, so the rows are its output side (issue #261).
                    # `edit_one_tensor` does not mutate `W_orig`, so no clone is needed before `moved[i].copy_`
                    # (issue #1068).
                    W_orig = moved[i].detach()
                    if side == "last":
                        W_orig = W_orig.T.contiguous()
                    col_mask = ((column_masks or {}).get(f"{name}#{i}")
                                if (column_masks and f"{name}#{i}" in column_masks)
                                else (column_masks or {}).get(name))
                    ns_entry = ((nullspace_bases or {}).get(f"{name}#{i}")
                                if (nullspace_bases and f"{name}#{i}" in nullspace_bases)
                                else (nullspace_bases or {}).get(name))
                    if col_mask is not None or ns_entry is not None:
                        skip_bias_experts.add(i)
                    col_idx = (_resolve_column_indices(col_mask, W_orig.shape[1], W_orig.device)
                               if col_mask is not None else None)
                    ns_q = (_resolve_nullspace_basis(
                        ns_entry, W_orig.shape[1], W_orig.device, where=f"apply_edit({name}#{i})"
                    ) if ns_entry is not None else None)
                    # The same arithmetic the module path and the shard path run on one tensor, so a fused slice is
                    # not edited by a different reading than the dense path (issue #151, #132).
                    W_new, W_base, _, factor = edit_one_tensor(
                        W_orig, r_read, alpha, gain, norm_mode,
                        column_indices=col_idx, nullspace_basis=ns_q,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition)
                    # Compute `proj_all` before `moved[i].copy_` so float32 slices (where `W_base` aliases `W_orig`)
                    # still read the unedited weight without needing a full clone (issue #1068).
                    if col_idx is not None:
                        if col_idx.numel() == 0:
                            proj_all = torch.zeros((r_read.shape[0], 0), dtype=compute, device=W_base.device)
                        else:
                            W_sub = W_base[:, col_idx]
                            proj_all = (gain_projection(r_read, gain_read, W_sub) if gain_read is not None
                                        else r_read @ W_sub.to(compute))
                    elif ns_q is not None:
                        rw_full = (gain_projection(r_read, gain_read, W_base) if gain_read is not None
                                   else r_read @ W_base.to(compute))
                        proj_all = rw_full @ ns_q.to(device=W_base.device, dtype=compute)
                    else:
                        proj_all = (gain_projection(r_read, gain_read, W_base) if gain_read is not None
                                    else r_read @ W_base.to(compute))
                    written = (W_new.T if side == "last" else W_new).to(param.dtype)
                    if undo is not None:
                        # The change is `A (...)` on the slice's output side (A = left_all^T, matching
                        # post_norm_mode='ridge'|'clip'|'exact'), so that is the basis it is read on:
                        # the columns of a slice stored output-first, the rows of one stored output-last
                        # (issue #1046, #1402).
                        basis = left_all.reshape(-1, left_all.shape[-1])
                        written = undo.record(moved[i], written, **({"right": basis} if side == "last"
                                                                     else {"left": basis.T}),
                                              name=f"{entry['parameter']}#{i}",
                                              layout=("in_out" if side == "last" else "out_in"))
                    moved[i].copy_(written)
                    # The rows carry the unscaled projection, and the rescale is the term apart (issue #258, PR #326
                    # review round 2).
                    proj32 = proj_all.to(torch.float32)
                    taken = (left_all ** 2).sum(dim=1) * (proj32 ** 2).sum(dim=1)
                    for j in range(len(row_numbers)):
                        energy[j] += float(alpha ** 2 * taken[j])
                    term = energy_between_rows(left_all, proj_all, alpha)
                    between = term if between is None else between + term.to(between.device)
                # `moved` is the parameter's own storage seen from the row side, so every write above already landed on
                # the parameter. Copying the same elements back through a second moveaxis wrote the tensor twice for no
                # reading the record names (issue #195).
        finally:
            mod_name = name.rsplit(".", 1)[0] if "." in name else None
            _sync_model_hot_experts(model, undo=undo, module=mod_name)
        # The bias is read against the rows its weight is read against: under a per-layer stack that is the layer's
        # own row, not every row of a stack that is not orthonormal (issue #713). For sparse column or null-space
        # edits, leave only the masked/null-space experts' biases untouched while projecting unmasked experts as usual
        # (issue #1119, issue #1120).
        bias_read = fused_bias_projection(
            model, name, int(moved.shape[0]), read_rows,
            read_rows, alpha, gain, undo=undo,
            skip_experts=skip_bias_experts,
            post_norm_mode=post_norm_mode,
            post_norm_ridge_factor=post_norm_ridge_factor,
            post_norm_max_condition=post_norm_max_condition,
        )
        if bias_read is not None and bias_read.get("projected"):
            bias_read["rows"] = list(row_numbers)
        for j, row in enumerate(row_numbers):
            stats["by_row"]["mlp"][row] += energy[j]
        fused_read[name] = {
            "applied": True, "axis": axis, "experts": int(moved.shape[0]),
            **({"selected_experts": sorted(selected_experts_set)} if selected_experts_set is not None else {}),
            "output_side": side, "output_side_named_by": entry.get("output_side_named_by"),
            "alpha": float(alpha), "gamma_corrected": gain is not None,
            "fro_before": round(fro_before, 6), "fro_after": round(float(param.norm().item()), 6),
            "removed_energy_by_row": [round(v, 6) for v in energy],
            # The terms between rows no row carries, summed over the experts (issue #598).
            "removed_energy_between_rows": round(float(between) if between is not None else 0.0, 6),
            "energy_read_on": "the mlp kind the row list reports. A fused parameter is not a module, so the "
                               "record has no module kind to name it under (issue #132)",
            "read_on": "one slice per expert, read as the tensor the parameter holds for that expert",
            "wrote_into": ("the hook's weights_map entry the rekey installed, not the tensor the module's "
                           "parameter holds" if param is not declared else "the tensor the module's parameter holds"),
            "axis_named_by": entry["named"]["named_by"],
            "bias": bias_read,
            "gain_read_on": ("the sublayer gain, read on the sum the router weights scale. A routed expert whose "
                             "contribution is scaled by its routing weight is not the same reading as a dense "
                             "MLP, so the record names the gain as applied to the sublayer output, not to this "
                             "expert alone" if gain is not None else "no gain: the architecture is pre-norm"),
        }

    # Mean-anchored projection (issue #940): plan the single unconditional residual-writing bias per edited
    # decoder layer that will receive `+ alpha * D^-1 (R^T R mu_safe)` so the constant residual term is added
    # once per layer (never double-counted across o_proj and down_proj, and never placed on router-weighted
    # routed experts). Layers where no eligible bias exists are recorded explicitly with their exact reason.
    anchor_target_by_layer: dict[int, tuple[str, str, torch.Tensor]] = {}
    anchor_bias_records: list[dict[str, Any]] = []
    bias_skipped_layers: list[dict[str, Any]] = []
    if projection_mode == "mean_anchored":
        hidden_dim = int(rows.shape[-1])
        num_layers_cfg, _ = layer_count_from(getattr(model, "config", None))
        edited_layers: set[int] = set()
        layer_candidates: dict[int, list[tuple[int, str, str, float]]] = {}
        routed_only_layers: set[int] = set()

        for name in attn_modules:
            lyr = _layer_index(name)
            a = float(attn_alphas.get(lyr, 0.0))
            if a == 0.0:
                continue
            edited_layers.add(lyr)
            if (column_masks and name in column_masks) or (nullspace_bases and name in nullspace_bases):
                continue
            W_chk = edit_tensor(model, name, hold=False)
            if W_chk is None or W_chk.device.type == "meta":
                continue
            layer_candidates.setdefault(lyr, []).append((0, "attn", name, a))

        for name in mlp_modules:
            lyr = _layer_index(name)
            a = float(mlp_alphas.get(lyr, 0.0))
            if a == 0.0:
                continue
            expert_kind = classify_expert(name)
            if support_gated and expert_kind == "routed":
                e_idx = _expert_index(name)
                if e_idx is None or e_idx not in resolved_support.get(lyr, []):
                    continue
            edited_layers.add(lyr)
            if expert_kind == "routed":
                routed_only_layers.add(lyr)
                continue
            if (column_masks and name in column_masks) or (nullspace_bases and name in nullspace_bases):
                continue
            W_chk = edit_tensor(model, name, hold=False)
            if W_chk is None or W_chk.device.type == "meta":
                continue
            prio = 1 if expert_kind == "dense" else 2
            layer_candidates.setdefault(lyr, []).append((prio, "mlp", name, a))

        for entry in (fused_modules or []):
            fname = entry["parameter"]
            lyr = _layer_index(fname)
            if float(mlp_alphas.get(lyr, 0.0)) != 0.0 and fused_read.get(fname, {}).get("applied"):
                edited_layers.add(lyr)
                routed_only_layers.add(lyr)

        for lyr in sorted(edited_layers):
            mu_vec = _resolve_anchor_mean_for_layer(anchor_mean, lyr, hidden_dim, num_layers_cfg)
            layer_alpha = float(attn_alphas.get(lyr, 0.0) or mlp_alphas.get(lyr, 0.0))
            if mu_vec is None:
                reason = f"no anchor_mean (mu_safe) vector provided for layer {lyr}"
                anchor_bias_records.append({
                    "layer": int(lyr),
                    "applied": False,
                    "module": None,
                    "kind": None,
                    "alpha": layer_alpha,
                    "gamma_corrected": False,
                    "mu_safe_norm": None,
                    "shift_norm": 0.0,
                    "reason": reason,
                })
                bias_skipped_layers.append({"layer": int(lyr), "reason": reason})
                continue

            cands = sorted(layer_candidates.get(lyr, []), key=lambda item: (item[0], item[2]))
            failure_reasons: list[str] = []
            chosen: tuple[str, str, torch.Tensor] | None = None
            for _, ckind, cname, _calpha in cands:
                b_cand = edit_bias(model, cname, hold=False)
                if b_cand is None:
                    failure_reasons.append(f"{cname}: bias is None")
                    continue
                if b_cand.device.type == "meta":
                    failure_reasons.append(f"{cname}: bias is on meta device")
                    continue
                if b_cand.dtype not in EDITABLE_WEIGHT_DTYPES:
                    failure_reasons.append(f"{cname}: non-editable bias dtype {b_cand.dtype}")
                    continue
                if b_cand.dim() != 1 or int(b_cand.shape[0]) != hidden_dim:
                    failure_reasons.append(
                        f"{cname}: bias shape {tuple(b_cand.shape)} does not match hidden size {hidden_dim}"
                    )
                    continue
                chosen = (ckind, cname, mu_vec)
                break

            if chosen is not None:
                anchor_target_by_layer[lyr] = chosen
            else:
                if not cands and lyr in routed_only_layers:
                    reason = (
                        f"only routed expert modules are edited in layer {lyr}; "
                        "routed biases are router-weighted per token and cannot carry a constant residual anchor"
                    )
                elif failure_reasons:
                    reason = (
                        f"no eligible bias tensor in layer {lyr} ({'; '.join(failure_reasons)})"
                    )
                else:
                    reason = f"no eligible unconditional output projection with bias in layer {lyr}"
                anchor_bias_records.append({
                    "layer": int(lyr),
                    "applied": False,
                    "module": None,
                    "kind": None,
                    "alpha": layer_alpha,
                    "gamma_corrected": False,
                    "mu_safe_norm": float(mu_vec.detach().float().norm().item()),
                    "shift_norm": 0.0,
                    "reason": reason,
                })
                bias_skipped_layers.append({"layer": int(lyr), "reason": reason})

    for kind, names, alphas, side in (
        ("attn", attn_modules, attn_alphas, "out"),
        ("mlp", mlp_modules, mlp_alphas, "out"),
        ("input", input_modules or [], input_alphas or {}, "in"),
    ):
        for name in names:
            layer = _layer_index(name)
            alpha = alphas.get(layer, 0.0)
            if alpha == 0.0:
                continue
            if support_gated and kind == "mlp" and classify_expert(name) == "routed":
                e_idx = _expert_index(name)
                if e_idx is None or e_idx not in resolved_support.get(layer, []):
                    continue
            W = edit_tensor(model, name)
            if W is None or W.device.type == "meta":
                continue
            if side == "in" and int(W.shape[1]) != int(r.shape[-1]):
                # A name the target check did not filter is not read as an edit that ran: the projection cannot be
                # formed when the module's input width is not the row the run carries (issue #144, review round 2).
                stats[kind][name] = {"alpha": float(alpha),
                                     "read_as": (f"the module reads {int(W.shape[1])} inputs, not the {int(r.shape[-1])} "
                                                 "the run's row carries, so the input side wrote nothing here (issue "
                                                 "#144, review round 2)")}
                continue
            # A per-layer acquisition reads each module against the row of the layer its name puts, not against
            # every row of the stack (issue #140).
            read_rows, row_numbers = rows_for(layer)
            # The input side has no post-norm gain between the projection and the residual, but the classification can
            # name a gain the module reads through: that one is put here from the reading the record names, not from
            # the output side's gammas (issue #144, issue #508).
            gain = (input_gains or {}).get(name) if side == "in" else (gammas.get(kind, {}) or {}).get(layer)
            # The edit reads the gain at its own precision, and the row at the precision the projection runs in:
            # rounding the row to the weight's dtype before the projection loses bits the edit does not lose
            # (PR #304 review round 1, issue #299, review round 1).
            gain = gain.to(device=W.device) if gain is not None else None
            compute = projection_compute_dtype(W, gain)
            r_read = read_rows.to(device=W.device, dtype=compute)
            gain_read = gain.to(compute) if gain is not None else None
            col_mask = (column_masks or {}).get(name) if side != "in" else None
            col_idx = _resolve_column_indices(col_mask, W.shape[1], W.device) if col_mask is not None else None
            ns_entry = (nullspace_bases or {}).get(name) if side != "in" else None
            ns_q = (_resolve_nullspace_basis(
                ns_entry, W.shape[1], W.device, where=f"apply_edit({name})"
            ) if ns_entry is not None else None)
            W_orig = W.detach()
            fro_before = float(W_orig.norm().item())
            # The same arithmetic the shard path runs, so the two paths cannot write different numbers for the
            # same tensor (issue #151, PR #161 rule).
            # The input side's gain is `input_gain`, not the post-norm `gamma`: passing it in the position the output
            # side uses would leave the input-side branch with no gain and write the formula issue #144 wrote while
            # the record names the path the classification read (issue #508, review round 1).
            W_new, W_base, col_norms, factor = edit_one_tensor(
                W_orig, r_read, alpha, (None if side == "in" else gain), norm_mode, side=side,
                input_gain=(gain if side == "in" else None), column_indices=col_idx, nullspace_basis=ns_q,
                post_norm_mode=post_norm_mode,
                post_norm_ridge_factor=post_norm_ridge_factor,
                post_norm_max_condition=post_norm_max_condition)
            # Compute `proj_all` before `W.copy_(written)` so float32 weights (where `W_base` aliases `W`)
            # still read the unedited base without needing `W.detach().clone()` (issue #1068).
            if side == "in":
                if gain_read is not None:
                    left_all = r_read / safe_gain(gain_read)
                    proj_all = (W_base.to(compute) @ (gain_read.unsqueeze(0) * r_read.to(compute)).T).T
                else:
                    left_all = r_read
                    proj_all = (W_base.to(compute) @ r_read.to(compute).T).T
            else:
                left_all = (
                    post_norm_left_factors(
                        r_read, gain_read,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                    )
                    if gain_read is not None else r_read
                )
                if col_idx is not None:
                    if col_idx.numel() == 0:
                        proj_all = torch.zeros((r_read.shape[0], 0), dtype=compute, device=W_base.device)
                    else:
                        W_sub = W_base[:, col_idx]
                        proj_all = (gain_projection(r_read, gain_read, W_sub) if gain_read is not None
                                    else r_read @ W_sub.to(compute))
                elif ns_q is not None:
                    rw_full = (gain_projection(r_read, gain_read, W_base) if gain_read is not None
                               else r_read @ W_base.to(compute))
                    proj_all = rw_full @ ns_q.to(device=W_base.device, dtype=compute)
                else:
                    proj_all = (gain_projection(r_read, gain_read, W_base) if gain_read is not None
                                else r_read @ W_base.to(compute))
            written = W_new.to(W.dtype)
            if undo is not None:
                # The edit's own basis, on the side it acts on: `A` over the output side, `R` (or `R diag(1/g)`
                # under a gain) over the input side (issue #1046, #1402).
                rows2d = r_read.reshape(-1, r_read.shape[-1])
                if side == "in":
                    basis = {"right": rows2d / safe_gain(gain_read) if gain_read is not None else rows2d}
                else:
                    basis = {"left": left_all.reshape(-1, left_all.shape[-1]).T}
                written = undo.record(W, written, **basis, name=name)
            with torch.no_grad():
                W.copy_(written)
            # The products are read in the weight's dtype, but the reductions run in float32: squaring and
            # summing in float16 underflows small entries and overflows a large sum, so a row can read as
            # zero or infinite, and an infinite value turns into a NaN once the trial normalizes the shares
            # over the rows. The values stay unrounded while the modules of a kind add into the same row:
            # rounding here would drop a small module's contribution before the total is read, so a trial
            # whose removal is positive could report a breakdown of zeros.
            # The change is read as the unscaled projection plus the rescale of the projected weight, so the rows
            # carry the projection and the rescale is the term apart: `W - W'` = `alpha * outer(left, proj)` +
            # `P W (1 - factor)`. A guarded factor on a column the projection removed multiplies a zero column
            # there, so neither term carries it (issue #258, PR #326 review round 2).
            proj32 = proj_all.to(torch.float32)
            taken = (left_all ** 2).sum(dim=1) * (proj32 ** 2).sum(dim=1)
            values = (float(alpha) ** 2 * taken).tolist()
            # The terms between rows, which no row carries once a gain leaves the left factors not orthogonal (issue
            # #598). They belong to no basis row, so they are put with the rescale among the terms apart.
            between = float(energy_between_rows(left_all, proj_all, alpha))
            for j, v in enumerate(values):
                stats["by_row"].setdefault(kind, [0.0] * rows.shape[0])[row_numbers[j]] += v
            # The rescale under `full` moves the weight and belongs to no basis row, so it is recorded apart and
            # the row list is not read as the whole change this call made to the weight. It is read from the
            # column norms alone, so the diagnostic allocates one value per column rather than a float32 copy of
            # the weight on every trial.
            # Under `full` the rescale is `(factor_k - 1)` times the projected column, whose norm is
            # `n_k / factor_k`. `pre` restores each column's norm, so it adds no term (issue #258).
            # The input side has no rescale factor: the norm rule reads the output columns, and this side took a
            # column out on the axis the module reads, so the row list is the whole change this call made to the
            # tensor. The record names that instead of running the rescale on a factor it never read (issue #144,
            # review round 1).
            if norm_mode == "full" and factor is not None:
                factor_cpu = factor.to(torch.float32).cpu()
                norms_cpu = col_norms.to(torch.float32).cpu()
                # The projected column's norm is `n_k / factor_k` except where the factor was guarded: a column the
                # projection removed reads the guard there, not its norm of zero, and rescaling a zero column
                # changes nothing (PR #326 review round 3).
                projected_norms = norms_cpu / factor_cpu.clamp_min(1e-12)
                projected_norms = torch.where(projected_norms <= 1e-12, torch.zeros_like(projected_norms),
                                              projected_norms)
                unattributed = float(((factor_cpu - 1.0) ** 2 * projected_norms ** 2).sum())
            else:
                unattributed = 0.0
            stats[kind][name] = {
                "alpha": float(alpha),
                "gamma_corrected": gain is not None,
                "fro_before": fro_before,
                "fro_after": float(W_new.norm().item()),
                "removed_energy_by_row": [round(v, 6) for v in values],
                # The rows, the terms between them and the rescale sum to `||W - W'||^2` (issue #598).
                "removed_energy_between_rows": round(between, 6),
                "removed_energy_unattributed_to_rows": round(unattributed + between, 6),
            }
            if col_idx is not None:
                stats[kind][name]["sparse_columns"] = {
                    "selected": int(col_idx.numel()),
                    "total": int(W.shape[1]),
                    "fraction": float(col_idx.numel() / W.shape[1]) if W.shape[1] else 0.0,
                }
            if ns_q is not None:
                ns_meta: dict[str, Any] = {
                    "input_dim": int(ns_q.shape[0]),
                    "nullspace_dim": int(ns_q.shape[1]),
                    "fraction": float(ns_q.shape[1] / ns_q.shape[0]) if ns_q.shape[0] else 0.0,
                }
                if hasattr(ns_entry, "retained_energy_ratio"):
                    ns_meta["retained_energy_ratio"] = float(ns_entry.retained_energy_ratio)
                stats[kind][name]["nullspace"] = ns_meta
            if side == "in":
                gain_entry = (input_gain_by_name or {}).get(name)
                if gain_entry is not None:
                    # The number this edit ran on is named from the path the classification read, not from the value
                    # the module was handed at the forward (issue #508).
                    stats[kind][name]["input_gain"] = dict(gain_entry)
                    stats[kind][name]["gain_read_by"] = ("the classification this code put for this module (issue "
                                                         "#508)" if gain is not None
                                                         else "the classification read no gain for this module, so the "
                                                              "formula issue #144 wrote is what ran (issue #508)")
                stats[kind][name]["rescale_read_as"] = ("the input side is not rescaled. The norm rule reads the "
                                                        "output columns, and this edit took a column out on the side "
                                                        "the module reads, so the row list and the terms between the "
                                                        "rows are the whole change this call made to the tensor "
                                                        "(issue #144, review round 1, issue #598)")
                # The input edit is `W (I - alpha r rᵀ)` and the bias is added after the module reads its input, so
                # the bias takes no projection here; a bias whose output width is not the residual width cannot be
                # read against the row at all (issue #144, review round 1).
                stats[kind][name]["bias_read_as"] = ("the input side leaves the bias as it is. The projection runs on "
                                                     "the input the module reads, and the bias is added after it, so "
                                                     "the energy this call took is the weight's alone (issue #144, "
                                                     "review round 1)")
                continue
            # The hook projects the output with the bias in it, so the bias takes the same projection; the energy
            # it gives up is recorded apart from the weight's rows (issue #262). For sparse column or null-space
            # edits, leave the bias untouched so benign inputs in the preserved subspace are unaffected
            # (issue #1119, issue #1120).
            b = edit_bias(model, name)
            if col_idx is None and ns_q is None and b is not None and b.device.type != "meta":
                b_gain = gain.to(device=b.device) if gain is not None else None
                # The bias is read against the exact rows its weight is read against (including per-layer stacks
                # and mHC nullspace-projected rows, issue #713, #1405).
                bias_rows = read_rows
                taken_b = bias_energy_by_row(
                    b, read_rows, alpha, b_gain,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                )
                b_projected = project_out_vector(
                    b.detach(), bias_rows.to(device=b.device), alpha, b_gain,
                    post_norm_mode=post_norm_mode,
                    post_norm_ridge_factor=post_norm_ridge_factor,
                    post_norm_max_condition=post_norm_max_condition,
                )
                anchor_target = anchor_target_by_layer.get(layer) if projection_mode == "mean_anchored" else None
                if anchor_target is not None and anchor_target[0] == kind and anchor_target[1] == name:
                    mu_vec = anchor_target[2]
                    shift_f64 = _anchor_bias_shift_f64(
                        mu_vec.to(device=b.device),
                        bias_rows.to(device=b.device),
                        alpha,
                        b_gain,
                        post_norm_mode=post_norm_mode,
                        post_norm_ridge_factor=post_norm_ridge_factor,
                        post_norm_max_condition=post_norm_max_condition,
                    )
                    b_written = (b_projected.to(torch.float64) + shift_f64).to(b.dtype)
                    if undo is not None:
                        undo.hold(b)
                    with torch.no_grad():
                        b.copy_(b_written)
                    shift_norm = float(shift_f64.norm().item())
                    mu_norm = float(mu_vec.detach().float().norm().item())
                    stats[kind][name]["anchor_bias_applied"] = True
                    stats[kind][name]["anchor_shift_norm"] = round(shift_norm, 6)
                    anchor_bias_records.append({
                        "layer": int(layer),
                        "applied": True,
                        "module": name,
                        "kind": kind,
                        "alpha": float(alpha),
                        "gamma_corrected": b_gain is not None,
                        "mu_safe_norm": round(mu_norm, 6),
                        "shift_norm": round(shift_norm, 6),
                        "reason": None,
                    })
                else:
                    if undo is not None:
                        undo.hold(b)
                    with torch.no_grad():
                        b.copy_(b_projected.to(b.dtype))
                stats[kind][name]["bias_projected"] = True
                stats[kind][name]["bias_removed_energy_by_row"] = [round(v, 6) for v in taken_b]
                stats[kind][name]["bias_rows"] = list(row_numbers)
    if support_gated:
        stats["expert_support"] = {layer: list(idxs) for layer, idxs in sorted(resolved_support.items())}
        stats["lomc_safety"] = {
            "gate_up_mode": gate_up_mode,
            "protect_late_third_layers": bool(protect_late_third_layers),
            "late_third_start_layer": late_third_start,
            "late_third_alpha_cap": float(late_third_alpha_cap),
            "late_third_protected_layers": protected_late_layers,
            "protect_shared_expert": bool(protect_shared_expert),
            "shared_expert_protected_modules": protected_shared_modules,
            "live_rmsnorm_preserved": True,
        }
        if edit_support_gate_up:
            stats["support_gate_up"] = _apply_support_gate_up_edits(
                model,
                resolved_support=resolved_support,
                mlp_alphas=mlp_alphas,
                rows_for=rows_for,
                hidden_dim=int(rows.shape[-1]),
                norm_mode=norm_mode,
                fused_modules=fused_modules,
                undo=undo,
                gate_up_mode=gate_up_mode,
                swiglu_input_means=swiglu_input_means,
            )
    # Record projection mode, anchor provenance, and per-layer anchor bias status (issue #940, #1257).
    anchor_bias_records.sort(key=lambda rec: int(rec["layer"]))
    bias_skipped_layers.sort(key=lambda rec: int(rec["layer"]))
    stats["projection_mode"] = projection_mode
    stats["anchor_provenance"] = (
        dict(anchor_provenance) if anchor_provenance is not None else None
    )
    stats["anchor_bias_records"] = anchor_bias_records
    stats["bias_skipped_layers"] = bias_skipped_layers
    stats["anchor_bias_summary"] = summarize_anchor_bias(
        projection_mode, anchor_bias_records, bias_skipped_layers
    )
    # `by_row` stays unrounded here: the caller normalizes the rows into shares, and a total below the
    # reporting precision would read as zero before that normalization, so a trial with a positive removal
    # could report that none of it fell on any row. The rounding happens when the number is reported.
    return stats


def summarize_anchor_bias(
    projection_mode: str,
    anchor_bias_records: list[dict[str, Any]] | None,
    bias_skipped_layers: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Summarize per-layer mean-anchored affine shift application vs origin fallback (issue #1257)."""
    records = list(anchor_bias_records or [])
    skipped = list(bias_skipped_layers or [])
    applied_layers = sorted({int(rec["layer"]) for rec in records if rec.get("applied")})
    skipped_layers = sorted({int(rec["layer"]) for rec in skipped})
    n_applied = len(applied_layers)
    n_skipped = len(skipped_layers)
    n_edited_layers = len(set(applied_layers) | set(skipped_layers))
    if projection_mode != "mean_anchored":
        application_status = "not_applicable"
    elif n_applied > 0 and n_skipped == 0:
        application_status = "full"
    elif n_applied > 0 and n_skipped > 0:
        application_status = "partial"
    elif n_applied == 0 and n_skipped > 0:
        application_status = "degenerate_origin"
    else:
        application_status = "none"
    return {
        "projection_mode": projection_mode,
        "applied_layers": applied_layers,
        "skipped_layers": skipped_layers,
        "n_applied": n_applied,
        "n_skipped": n_skipped,
        "n_edited_layers": n_edited_layers,
        "application_status": application_status,
    }


def cans_neuron_scales(
    grad: torch.Tensor,
    diag_fisher: torch.Tensor,
    *,
    kl_budget: float,
    damping: float = 1e-6,
    direction_sign: float = -1.0,
    min_scale: float = 0.0,
    max_scale: float = 2.0,
) -> torch.Tensor:
    """Closed-form CANS diagonal-Fisher neuron scaling factors (arXiv:2610.35530, issue #1122).

    Computes:
        alpha_j* = 1 + sign * sqrt(2 * kl_budget / sum_k (g_k^2 / (F_k + damping))) * g_j / (F_j + damping)
    clamped to `[min_scale, max_scale]`. Returns ones safely when `grad` is zero or `kl_budget == 0`.
    """
    if grad.dim() != 1 or diag_fisher.dim() != 1 or grad.shape != diag_fisher.shape:
        raise ValueError(
            f"grad and diag_fisher must be 1D tensors of the same shape, got {tuple(grad.shape)} and "
            f"{tuple(diag_fisher.shape)}"
        )
    if kl_budget < 0.0:
        raise ValueError(f"kl_budget must be non-negative, got {kl_budget}")
    if damping < 0.0:
        raise ValueError(f"damping must be non-negative, got {damping}")
    if float(direction_sign) not in (-1.0, 1.0):
        raise ValueError(f"direction_sign must be -1.0 or 1.0, got {direction_sign}")
    if min_scale > max_scale:
        raise ValueError(f"min_scale ({min_scale}) must be <= max_scale ({max_scale})")
    if min_scale > 1.0 or max_scale < 1.0:
        raise ValueError(
            f"[min_scale, max_scale] ([{min_scale}, {max_scale}]) must include 1.0 so the identity scale is feasible"
        )

    out_dtype = grad.dtype if grad.is_floating_point() else torch.float32
    g = grad.detach().to(dtype=torch.float64)
    f = diag_fisher.detach().to(device=g.device, dtype=torch.float64)
    if bool((f < 0.0).any().item()):
        raise ValueError("diag_fisher must be non-negative")
    denom = f + float(damping)
    if bool((denom <= 0.0).any().item()):
        raise ValueError("diag_fisher + damping must be strictly positive")

    if g.numel() == 0 or kl_budget == 0.0:
        return torch.ones_like(g).clamp(min=float(min_scale), max=float(max_scale)).to(dtype=out_dtype)

    inv_f_g = g / denom
    quad = float((g * inv_f_g).sum().item())
    if quad <= 0.0:
        return torch.ones_like(g).clamp(min=float(min_scale), max=float(max_scale)).to(dtype=out_dtype)

    step = math.sqrt(2.0 * float(kl_budget) / quad)
    scales = 1.0 + float(direction_sign) * step * inv_f_g
    scales = scales.clamp(min=float(min_scale), max=float(max_scale))
    return scales.to(dtype=out_dtype)


def scale_writer_columns(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Fold per-neuron scales into a writer matrix `W_down <- W_down @ diag(scales)` in-place (issue #1122).

    `weight` has shape `(out_features, in_features)` and `scales` has shape `(in_features,)`.
    Updates `weight` in-place and returns it for zero inference overhead.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be a 2D tensor (out_features, in_features), got shape {tuple(weight.shape)}")
    if scales.dim() != 1:
        raise ValueError(f"scales must be a 1D tensor (in_features,), got shape {tuple(scales.shape)}")
    if int(weight.shape[1]) != int(scales.shape[0]):
        raise ValueError(
            f"weight has {int(weight.shape[1])} columns, but scales has length {int(scales.shape[0])}"
        )
    compute = projection_compute_dtype(weight, None)
    s = scales.detach().to(device=weight.device, dtype=compute).unsqueeze(0)
    scaled = (weight.detach().to(compute) * s).to(weight.dtype)
    with torch.no_grad():
        weight.copy_(scaled)
    return weight


# ---------------------------------------------------------------------------
# Online Iterative Orthogonal Peeling & MoE Shared-Path Priority helpers
# (Dai & Xu 2026, arXiv:2612.35476, issue #1406)
# ---------------------------------------------------------------------------

DEFAULT_MAX_LAYER_FROBENIUS_RATIO = 0.25


def _tensor_bit_sha256(tensor: torch.Tensor) -> str:
    """Exact bit-level SHA-256 digest of a tensor's raw bytes (BF16/FP16/FP32/FP64 lossless)."""
    raw = tensor.detach().to("cpu").contiguous().view(torch.uint8)
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def find_shared_path_modules(
    model,
    *,
    targets: str = "out",
    mhc_block_input: bool = False,
    input_gain_mode: str = "auto",
    path_check: bool = True,
    classify_input: bool = True,
) -> dict[str, Any]:
    """MoE shared-path-first module preset: edits ONLY shared Attention/MLA + shared/dense MLP while keeping all
    routed experts strictly read-only frozen (Dai & Xu 2026, arXiv:2612.35476; issue #924, #1406)."""
    found = find_edit_modules(
        model,
        moe_experts="shared",
        targets=targets,
        mhc_block_input=mhc_block_input,
        input_gain_mode=input_gain_mode,
        path_check=path_check,
        classify_input=classify_input,
    )
    # Defensive invariant: shared-path priority must never include any routed expert or fused routed tensor.
    routed_leaks = [
        name for name in (*found.get("attn", ()), *found.get("mlp", ())) if classify_expert(name) == "routed"
    ] + [
        entry["parameter"]
        for entry in found.get("fused", ())
        if classify_expert(entry["parameter"]) == "routed"
    ]
    if routed_leaks:
        raise RuntimeError(
            f"find_shared_path_modules unexpectedly included routed expert tensors: {routed_leaks[:4]} (issue #1406)"
        )
    found["moe_shared_priority"] = True
    found["routed_experts_frozen"] = True
    return found


def snapshot_routed_expert_checksums(model) -> dict[str, str]:
    """Snapshot bit-level SHA-256 digests of every routed expert parameter (and router gate) under the text decoder
    so MoE shared-path-first runs can prove routed experts remained 100% bit-invariant (issue #1406)."""
    decoder_path, _ = text_decoder_layers(model)
    decoder_prefix = f"{decoder_path}." if decoder_path else ""
    checksums: dict[str, str] = {}
    for name, _param in model.named_parameters():
        if decoder_prefix and not name.startswith(decoder_prefix):
            continue
        mod_path = name.rsplit(".", 1)[0] if "." in name else name
        if classify_expert(name) != "routed" and not is_gate(mod_path) and router_side_word(mod_path) is None:
            continue
        tensor = edit_param(model, name, hold=False)
        if tensor is None or tensor.device.type == "meta":
            continue
        checksums[name] = _tensor_bit_sha256(tensor)
    return checksums


def verify_routed_experts_frozen(
    model,
    before_checksums: Mapping[str, str],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify every snapshotted routed expert and router parameter is bit-identical to ``before_checksums`` (#1406)."""
    after = snapshot_routed_expert_checksums(model)
    mutated: list[str] = []
    missing: list[str] = []
    for name, digest in before_checksums.items():
        if name not in after:
            missing.append(name)
        elif after[name] != digest:
            mutated.append(name)
    verified = (len(mutated) == 0) and (len(missing) == 0)
    rec = {
        "verified": bool(verified),
        "has_routed_experts": any(classify_expert(name) == "routed" for name in before_checksums),
        "checked_parameters": len(before_checksums),
        "mutated_parameters": mutated,
        "missing_parameters": missing,
    }
    if strict and not verified:
        raise RuntimeError(
            f"MoE shared-path priority invariant violated: routed experts mutated={mutated[:4]}, "
            f"missing={missing[:4]} (issue #1406)"
        )
    return rec


def _resolve_tracked_tensor(model, name: str, *, hold: bool = True) -> tuple[torch.Tensor | None, bool]:
    """Return ``(tensor, is_fused_param)`` for either a module path (`edit_tensor`) or a parameter path (`edit_param`)."""
    try:
        W = edit_tensor(model, name, hold=hold)
    except AttributeError:
        W = None
    if W is not None:
        return W, False
    try:
        P = edit_param(model, name, hold=hold)
    except AttributeError:
        return None, False
    if P is None:
        return None, False
    return P, (P.dim() == 3)


def _resolve_tracked_bias(model, name: str, *, hold: bool = True) -> tuple[torch.Tensor | None, bool]:
    """Return ``(bias_tensor, is_fused_bias)`` for a module path or fused parameter path, else ``(None, False)``."""
    try:
        mod = model.get_submodule(name)
    except AttributeError:
        mod = None
    if mod is not None:
        b = getattr(mod, "bias", None)
        if isinstance(b, torch.Tensor):
            try:
                b_real = edit_param(model, f"{name}.bias", hold=hold)
            except AttributeError:
                b_real = b
            if b_real is not None and b_real.device.type != "meta":
                return b_real, False
        return None, False
    fb = fused_bias(model, name, hold=hold)
    if fb is not None and fb.device.type != "meta":
        return fb, True
    return None, False


def snapshot_module_weights(model, module_names: Sequence[str]) -> dict[str, torch.Tensor]:
    """Snapshot detached CPU float32 weight copies for ``module_names`` (dense/shared modules or fused params, #1406)."""
    snaps: dict[str, torch.Tensor] = {}
    for name in module_names:
        if name in snaps:
            continue
        W, _ = _resolve_tracked_tensor(model, name, hold=False)
        if W is None or W.device.type == "meta":
            continue
        snaps[name] = W.detach().to(device="cpu", dtype=torch.float32).clone()
    return snaps


def snapshot_module_biases(model, module_names: Sequence[str]) -> dict[str, torch.Tensor]:
    """Snapshot detached CPU float32 bias copies for any module/fused parameter in ``module_names`` carrying a bias."""
    snaps: dict[str, torch.Tensor] = {}
    for name in module_names:
        if name in snaps:
            continue
        b, _ = _resolve_tracked_bias(model, name, hold=False)
        if b is None or b.device.type == "meta":
            continue
        snaps[name] = b.detach().to(device="cpu", dtype=torch.float32).clone()
    return snaps


def compute_layer_frobenius_ratios(
    model,
    baseline_weights: Mapping[str, torch.Tensor],
) -> dict[str, Any]:
    """Compute cumulative per-layer relative Frobenius change ``||W_cur,l - W_0,l||_F / ||W_0,l||_F`` in float64
    against unedited baseline weights ``baseline_weights`` (Dai & Xu 2026, arXiv:2612.35476, issue #1406)."""
    layer_delta_sq: dict[int, float] = {}
    layer_base_sq: dict[int, float] = {}
    per_module: dict[str, float] = {}

    for name, w0 in baseline_weights.items():
        W, _ = _resolve_tracked_tensor(model, name, hold=False)
        if W is None or W.device.type == "meta":
            continue
        w0_64 = w0.detach().to(device="cpu", dtype=torch.float64)
        wc_64 = W.detach().to(device="cpu", dtype=torch.float64)
        base_sq = float((w0_64 ** 2).sum().item())
        delta_sq = float(((wc_64 - w0_64) ** 2).sum().item())
        per_module[name] = (math.sqrt(delta_sq) / math.sqrt(base_sq)) if base_sq > 0.0 else 0.0
        lyr = _layer_index(name)
        layer_delta_sq[lyr] = layer_delta_sq.get(lyr, 0.0) + delta_sq
        layer_base_sq[lyr] = layer_base_sq.get(lyr, 0.0) + base_sq

    by_layer: dict[int, float] = {}
    for lyr in sorted(layer_base_sq):
        bsq = layer_base_sq[lyr]
        dsq = layer_delta_sq[lyr]
        by_layer[lyr] = (math.sqrt(dsq) / math.sqrt(bsq)) if bsq > 0.0 else 0.0

    max_ratio = max(by_layer.values()) if by_layer else 0.0
    return {
        "by_layer": by_layer,
        "per_module": per_module,
        "max_observed_ratio": float(max_ratio),
    }


def enforce_layer_frobenius_cap(
    model,
    baseline_weights: Mapping[str, torch.Tensor],
    *,
    max_layer_frobenius_ratio: float = DEFAULT_MAX_LAYER_FROBENIUS_RATIO,
    prev_weights: Mapping[str, torch.Tensor] | None = None,
    prev_biases: Mapping[str, torch.Tensor] | None = None,
    undo=None,
) -> dict[str, Any]:
    """Enforce cumulative per-layer relative Frobenius cap ``||W_cur,l - W_0,l||_F / ||W_0,l||_F <= max_ratio``
    (Dai & Xu 2026: ``<= 0.25``, arXiv:2612.35476, issue #1406).

    When ``prev_weights`` (pre-round snapshots ``W_{t-1}``) are provided, solves the exact float64 quadratic for
    the largest scale ``s in [0, 1]`` on the current round's increment ``delta = W_cur - W_{t-1}`` so that
    ``||W_{t-1} + s * delta - W_0||_F <= max_ratio * ||W_0||_F`` (with post-cast BF16 verification backoff).
    When ``prev_weights`` is None, radially rescales ``W_cur - W_0`` directly.
    """
    if (
        isinstance(max_layer_frobenius_ratio, bool)
        or not isinstance(max_layer_frobenius_ratio, (int, float))
        or not math.isfinite(float(max_layer_frobenius_ratio))
        or float(max_layer_frobenius_ratio) <= 0.0
    ):
        raise ValueError(
            f"max_layer_frobenius_ratio must be finite and > 0.0, got {max_layer_frobenius_ratio!r} (issue #1406)"
        )
    cap = float(max_layer_frobenius_ratio)
    before = compute_layer_frobenius_ratios(model, baseline_weights)

    by_layer_names: dict[int, list[str]] = {}
    for name in baseline_weights:
        by_layer_names.setdefault(_layer_index(name), []).append(name)

    capped_layers: list[int] = []
    scale_by_layer: dict[int, float] = {}

    for lyr, names in sorted(by_layer_names.items()):
        ratio_before = before["by_layer"].get(lyr, 0.0)
        if ratio_before <= cap:
            scale_by_layer[lyr] = 1.0
            continue

        base_sq = 0.0
        prev_delta_sq = 0.0
        inc_sq = 0.0
        cross = 0.0
        entries: list[tuple[str, torch.Tensor, bool, torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for name in names:
            W, is_fused = _resolve_tracked_tensor(model, name)
            if W is None or W.device.type == "meta":
                continue
            w0 = baseline_weights[name].detach().to(device="cpu", dtype=torch.float64)
            wc = W.detach().to(device="cpu", dtype=torch.float64)
            wp = (
                prev_weights[name].detach().to(device="cpu", dtype=torch.float64)
                if (prev_weights is not None and name in prev_weights)
                else w0
            )
            d_prev = wp - w0
            d_inc = wc - wp
            base_sq += float((w0 ** 2).sum().item())
            prev_delta_sq += float((d_prev ** 2).sum().item())
            inc_sq += float((d_inc ** 2).sum().item())
            cross += float((d_prev * d_inc).sum().item())
            entries.append((name, W, is_fused, w0, wp, d_inc))

        target_sq = (cap * cap) * base_sq
        c_term = prev_delta_sq - target_sq
        b_term = 2.0 * cross
        disc = b_term * b_term - 4.0 * inc_sq * c_term
        if inc_sq <= 1e-24 or disc < 0.0:
            s = 0.0
            s_center = 0.0
        else:
            s = max(0.0, min(1.0, (-b_term + math.sqrt(disc)) / (2.0 * inc_sq)))
            s_center = max(0.0, min(1.0, -b_term / (2.0 * inc_sq)))

        # Apply scaling and verify post-dtype-cast ratio stays <= cap (handles BF16/FP32 rounding cleanly).
        fused_touched: set[str] = set()
        accepted_s: float | None = None
        s_init = s
        for shrink in (0.0, 1e-6, 1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2, 1e-1):
            s = s_center + (1.0 - shrink) * (s_init - s_center)
            cast_delta_sq = 0.0
            written_tensors: list[tuple[str, torch.Tensor, bool, torch.Tensor]] = []
            for ename, W, is_fused, w0, wp, d_inc in entries:
                cand = (wp + s * d_inc).to(device=W.device, dtype=W.dtype)
                cand_cpu = cand.detach().to(device="cpu", dtype=torch.float64)
                cast_delta_sq += float(((cand_cpu - w0) ** 2).sum().item())
                written_tensors.append((ename, W, is_fused, cand))
            cast_ratio = (math.sqrt(cast_delta_sq) / math.sqrt(base_sq)) if base_sq > 0.0 else 0.0
            if cast_ratio <= cap + 1e-12:
                for ename, W, is_fused, cand in written_tensors:
                    if undo is not None and hasattr(undo, "hold"):
                        undo.hold(W)
                    with torch.no_grad():
                        W.copy_(cand)
                    if is_fused and "." in ename:
                        fused_touched.add(ename.rsplit(".", 1)[0])
                accepted_s = float(s)
                break
            if abs(s - s_center) <= 1e-12:
                break
        if accepted_s is None:
            # Try exact closest point s_center if distinct from 0, else fall back conservatively to wp.
            s_try = s_center
            cast_delta_sq = 0.0
            written_center: list[tuple[str, torch.Tensor, bool, torch.Tensor]] = []
            for ename, W, is_fused, w0, wp, d_inc in entries:
                cand = (wp + s_try * d_inc).to(device=W.device, dtype=W.dtype)
                cand_cpu = cand.detach().to(device="cpu", dtype=torch.float64)
                cast_delta_sq += float(((cand_cpu - w0) ** 2).sum().item())
                written_center.append((ename, W, is_fused, cand))
            center_ratio = (math.sqrt(cast_delta_sq) / math.sqrt(base_sq)) if base_sq > 0.0 else 0.0
            if center_ratio <= cap + 1e-12:
                accepted_s = float(s_try)
                for ename, W, is_fused, cand in written_center:
                    if undo is not None and hasattr(undo, "hold"):
                        undo.hold(W)
                    with torch.no_grad():
                        W.copy_(cand)
                    if is_fused and "." in ename:
                        fused_touched.add(ename.rsplit(".", 1)[0])
            else:
                accepted_s = 0.0
                for ename, W, is_fused, _w0, wp, _d_inc in entries:
                    if undo is not None and hasattr(undo, "hold"):
                        undo.hold(W)
                    with torch.no_grad():
                        W.copy_(wp.to(device=W.device, dtype=W.dtype))
                    if is_fused and "." in ename:
                        fused_touched.add(ename.rsplit(".", 1)[0])

        # Scale corresponding layer bias increments by the exact same `accepted_s` so weight and bias
        # projections never diverge under Frobenius capping (Claude M2, #262, #1406).
        if prev_biases is not None:
            for ename in names:
                if ename not in prev_biases:
                    continue
                b_tensor, is_fb = _resolve_tracked_bias(model, ename, hold=True)
                if b_tensor is None or b_tensor.device.type == "meta":
                    continue
                bp = prev_biases[ename].detach().to(device="cpu", dtype=torch.float64)
                bc = b_tensor.detach().to(device="cpu", dtype=torch.float64)
                b_scaled = (bp + accepted_s * (bc - bp)).to(device=b_tensor.device, dtype=b_tensor.dtype)
                if undo is not None and hasattr(undo, "hold"):
                    undo.hold(b_tensor)
                with torch.no_grad():
                    b_tensor.copy_(b_scaled)
                if is_fb and "." in ename:
                    fused_touched.add(ename.rsplit(".", 1)[0])

        for mod_name in sorted(fused_touched):
            _sync_model_hot_experts(model, undo=undo, module=mod_name)

        capped_layers.append(lyr)
        scale_by_layer[lyr] = round(float(accepted_s), 6)

    after = compute_layer_frobenius_ratios(model, baseline_weights)
    return {
        "max_layer_frobenius_ratio": cap,
        "max_observed_ratio_before": float(before["max_observed_ratio"]),
        "max_observed_ratio_after": float(after["max_observed_ratio"]),
        "capped_layers": capped_layers,
        "scale_by_layer": scale_by_layer,
        "by_layer_before": {str(k): round(v, 6) for k, v in before["by_layer"].items()},
        "by_layer_after": {str(k): round(v, 6) for k, v in after["by_layer"].items()},
    }


def find_shared_swiglu_read_modules(
    model,
    *,
    layers: Sequence[int] | None = None,
) -> list[str]:
    """Locate non-routed (dense or MoE shared-expert) SwiGLU read-side ``gate_proj`` / ``up_proj`` / ``gate_up_proj``
    linear modules for opt-in write-side-saturated fallback (Dai & Xu 2026, arXiv:2612.35476; issue #1164, #1406)."""
    decoder_path, _ = text_decoder_layers(model)
    decoder_prefix = f"{decoder_path}." if decoder_path else ""
    layer_filter = None if layers is None else {int(l) for l in layers}
    found: list[str] = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if decoder_prefix and not name.startswith(decoder_prefix):
            continue
        leaf = name.split(".")[-1]
        if leaf not in EXPERT_GATE_UP_SUFFIXES:
            continue
        if is_gate(name) or classify_expert(name) == "routed":
            continue
        lyr = _decoder_layer_number(name)
        if lyr is None:
            continue
        if layer_filter is not None and lyr not in layer_filter:
            continue
        found.append(name)
    return found


@torch.no_grad()
def collect_swiglu_input_means(
    model,
    tokenizer,
    prompts: Sequence[str] | Any,
    *,
    layers: Sequence[int] | None = None,
    batch_size: int = 8,
    device: str | None = None,
    position: str = "last",
) -> dict[int, torch.Tensor]:
    """Collect benign SwiGLU MLP input mean vectors ``mu_l`` per layer on non-routed ``up_proj`` / ``gate_proj`` /
    ``gate_up_proj`` modules so ``gate_up_mode='orthogonalize_gate'`` protects ``W_gate @ mu_l`` (#1164, #1406)."""
    from ..extract.sparse_columns import collect_writer_inputs

    read_mods = find_shared_swiglu_read_modules(model, layers=layers)
    # Pick one representative module per layer (gate_proj / up_proj / gate_up_proj share the same MLP input).
    rep_by_layer: dict[int, str] = {}
    for name in read_mods:
        lyr = _decoder_layer_number(name)
        if lyr is not None and lyr not in rep_by_layer:
            rep_by_layer[lyr] = name
    if not rep_by_layer:
        return {}
    collected = collect_writer_inputs(
        model,
        tokenizer,
        prompts,
        list(rep_by_layer.values()),
        batch_size=batch_size,
        device=device,
        position=position,
    )
    means: dict[int, torch.Tensor] = {}
    for lyr, mod_name in sorted(rep_by_layer.items()):
        acts = collected.get(mod_name)
        if acts is not None and acts.shape[0] > 0:
            means[lyr] = acts.to(torch.float64).mean(dim=0).to(torch.float32)
    return means


def apply_shared_swiglu_read_edit(
    model,
    direction: torch.Tensor,
    *,
    layer_alphas: Mapping[int, float],
    gate_up_mode: str = "up_only",
    swiglu_input_means: torch.Tensor | Mapping[int, torch.Tensor] | None = None,
    norm_mode: str = "none",
    rows_by_layer: Mapping[int, int] | None = None,
    undo=None,
) -> dict[str, Any]:
    """Opt-in read-side SwiGLU fallback on non-routed (dense/shared) ``gate_proj`` / ``up_proj`` / ``gate_up_proj``
    when write-side layers saturate their KL/Frobenius budget, preserving `#1164` SwiGLU implicit-bias ``mu_l``
    protection while keeping all routed MoE experts strictly frozen (arXiv:2612.35476, arXiv:2612.14224, #1406)."""
    if gate_up_mode not in GATE_UP_MODES:
        raise ValueError(f"gate_up_mode must be one of {GATE_UP_MODES}, got {gate_up_mode!r} (issue #1164)")
    r = normalize_direction(direction)
    rows = r if r.dim() == 2 else r.unsqueeze(0)
    if rows_by_layer is None:
        refuse_not_orthonormal(rows, "apply_shared_swiglu_read_edit")
    hidden_dim = int(rows.shape[-1])

    def _rows_for(layer: int) -> tuple[torch.Tensor, list[int]]:
        if rows_by_layer is not None:
            if layer not in rows_by_layer:
                return rows[:0], []
            idx = int(rows_by_layer[layer])
            row = rows[idx : idx + 1]
            if float(row.norm().item()) <= 1e-12:
                return rows[:0], []
            return row, [idx]
        return rows, list(range(int(rows.shape[0])))

    def _gate_diag(
        W_before: torch.Tensor,
        W_after: torch.Tensor,
        mu_vec: torch.Tensor | None,
        cos_val: float | None,
    ) -> dict[str, Any]:
        diag: dict[str, Any] = {"cos_r_mu": round(float(cos_val), 6) if cos_val is not None else None}
        if mu_vec is not None:
            mu64 = mu_vec.to(device=W_before.device, dtype=torch.float64).reshape(-1)
            gb = W_before.detach().to(torch.float64) @ mu64
            ga = W_after.detach().to(torch.float64) @ mu64
            denom = max(float(gb.norm().item()), 1e-12)
            diag["gate_mu_preservation_error"] = round(float((ga - gb).norm().item()) / denom, 8)
        return diag

    active_layers = [int(l) for l, a in layer_alphas.items() if float(a) != 0.0]
    candidates = find_shared_swiglu_read_modules(model, layers=active_layers)
    gate_up_interleaved_by_family = fused_gate_up_interleaved(
        model_types_of(getattr(model, "config", None))
    )
    mod_stats: dict[str, Any] = {}
    layers_edited: set[int] = set()
    max_mu_err = 0.0

    for name in candidates:
        lyr = _decoder_layer_number(name)
        if lyr is None:
            continue
        alpha = float(layer_alphas.get(lyr, 0.0))
        if alpha == 0.0:
            continue
        read_rows, row_numbers = _rows_for(lyr)
        if read_rows.shape[0] == 0:
            continue
        leaf = name.split(".")[-1]
        if leaf == "gate_proj" and gate_up_mode == "up_only":
            mod_stats[name] = {
                "layer": lyr,
                "applied": False,
                "reason": "gate_proj protected under gate_up_mode='up_only' (SwiGLU implicit bias, issue #1164)",
            }
            continue
        W = edit_tensor(model, name)
        if W is None or W.device.type == "meta":
            continue
        if W.dtype not in EDITABLE_WEIGHT_DTYPES:
            raise ValueError(f"{name} holds quantized dtype {W.dtype}; pass unquantized BF16/FP32 weights (#965)")
        if int(W.shape[1]) != hidden_dim:
            continue

        compute = projection_compute_dtype(W, None)
        r_read = read_rows.to(device=W.device, dtype=compute)
        mu_vec = _resolve_swiglu_mean_for_layer(swiglu_input_means, lyr, hidden_dim)
        W_orig = W.detach()
        fro_before = float(W_orig.norm().item())
        diag: dict[str, Any] = {}

        if leaf == "gate_up_proj" and W.dim() == 2 and int(W.shape[0]) % 2 == 0:
            owner_mod = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            gate_up_interleaved = gate_up_interleaved_by_family or (
                getattr(owner_mod, "is_concatenated", True) is False
            )
            gate_w, up_w = _split_fused_gate_up_rows(W_orig, interleaved=gate_up_interleaved)
            up_new, _, _, _ = edit_one_tensor(up_w, r_read, alpha, None, norm_mode, side="in")
            if gate_up_mode == "up_only":
                gate_new = gate_w.clone()
                diag = _gate_diag(gate_w, gate_new, mu_vec, None)
            elif gate_up_mode == "orthogonalize_gate":
                if mu_vec is None:
                    raise ValueError(
                        f"gate_up_mode='orthogonalize_gate' requires swiglu_input_means for layer {lyr} (issue #1164)"
                    )
                r_gate, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=W.device))
                if r_gate is None:
                    gate_new = gate_w.clone()
                else:
                    gate_new, _, _, _ = edit_one_tensor(gate_w, r_gate, alpha, None, norm_mode, side="in")
                diag = _gate_diag(gate_w, gate_new.to(W.dtype), mu_vec, cos_val)
            else:
                gate_new, _, _, _ = edit_one_tensor(gate_w, r_read, alpha, None, norm_mode, side="in")
                cos_val = (
                    orthogonalize_direction_against_mean(r_read, mu_vec.to(device=W.device))[1]
                    if mu_vec is not None
                    else None
                )
                diag = _gate_diag(gate_w, gate_new.to(W.dtype), mu_vec, cos_val)
            written = _merge_fused_gate_up_rows(
                gate_new, up_new, interleaved=gate_up_interleaved, dtype=W.dtype
            )
            if undo is not None:
                undo.hold(W)
            with torch.no_grad():
                W.copy_(written)
        elif leaf == "gate_proj" and gate_up_mode == "orthogonalize_gate":
            if mu_vec is None:
                raise ValueError(
                    f"gate_up_mode='orthogonalize_gate' requires swiglu_input_means for layer {lyr} (issue #1164)"
                )
            r_gate, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=W.device))
            if r_gate is None:
                mod_stats[name] = {
                    "layer": lyr,
                    "applied": False,
                    "reason": "direction collinear with swiglu_input_means; gate_proj left untouched (#1164)",
                    **_gate_diag(W_orig, W_orig, mu_vec, cos_val),
                }
                continue
            W_new, _, _, _ = edit_one_tensor(W_orig, r_gate, alpha, None, norm_mode, side="in")
            written = W_new.to(W.dtype)
            diag = _gate_diag(W_orig, written, mu_vec, cos_val)
            if undo is not None:
                written = undo.record(W, written, right=r_gate.reshape(-1, hidden_dim), name=name)
            with torch.no_grad():
                W.copy_(written)
        else:
            W_new, _, _, _ = edit_one_tensor(W_orig, r_read, alpha, None, norm_mode, side="in")
            written = W_new.to(W.dtype)
            if leaf == "gate_proj" and mu_vec is not None:
                _, cos_val = orthogonalize_direction_against_mean(r_read, mu_vec.to(device=W.device))
                diag = _gate_diag(W_orig, written, mu_vec, cos_val)
            if undo is not None:
                written = undo.record(W, written, right=r_read.reshape(-1, hidden_dim), name=name)
            with torch.no_grad():
                W.copy_(written)

        if diag.get("gate_mu_preservation_error") is not None:
            max_mu_err = max(max_mu_err, float(diag["gate_mu_preservation_error"]))
        layers_edited.add(lyr)
        mod_stats[name] = {
            "layer": lyr,
            "applied": True,
            "alpha": alpha,
            "side": "in",
            "gate_up_mode": gate_up_mode,
            "rows": list(row_numbers),
            "fro_before": round(fro_before, 6),
            "fro_after": round(float(W.detach().norm().item()), 6),
            **diag,
        }

    return {
        "gate_up_mode": gate_up_mode,
        "layers_edited": sorted(layers_edited),
        "modules": mod_stats,
        "max_gate_mu_preservation_error": round(max_mu_err, 8),
    }
