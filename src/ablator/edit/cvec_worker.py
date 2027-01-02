"""Inference-time control vector (`cvec`) hook manager and vLLM Worker Extension (issue #1195).

Instead of serializing and loading per-trial LoRA adapters (which requires padding every routed expert in MoE layers
and incurring disk/`/dev/shm` + adapter-load overhead per trial), this module applies the exact linear projection

    y <- y - alpha * (y @ Q.T) @ Q

directly inside lightweight PyTorch forward hooks on the inference engine's resident model. Switching
`(direction, alpha_attn, alpha_mlp, alpha_in, layers, rank)` between trials is an in-memory update taking
microseconds (0 s switch overhead, 0 bytes written to disk).

Equivalence with weight projection (`edit/weights.py:apply_edit`):
- Under `norm_mode="none"` and `targets="out"` (no post-norm gain `gammas`, standard pre-norm architectures such as
  Llama / Qwen2 / Qwen3 / Qwen3.5 / LFM2), projecting a layer's attention output (`o_proj`) and MLP output
  (`down_proj` on dense layers; the full MoE block output when `moe_experts="all"`, or `shared_expert` alone when
  `moe_experts="shared"`) is mathematically identical to `W' = W - alpha * Q Q^T W` and `b' = b - alpha * Q Q^T b`,
  including all 256 routed experts on MoE models (by linearity of `sum_e g_e (I - alpha Q Q^T) W_e h_e`).
- Under `norm_mode="pre"` and `targets="out"`, column-norm restoration commutes with row-side projection
  (issue #258), so output projection matches up to column-norm rounding.
- Under `norm_mode="full"`, post-projection per-column rescaling is non-linear in output space and is refused.
- Under `targets="out+qkv"` with `alpha_in != 0`, input pre-hooks project `x <- x - alpha_in * (x @ Q.T) @ Q` before
  `q/k/v_proj` (`qkv_proj` in vLLM), exact under `norm_mode="none"` with `input_gain_mode="ignore"`.

vLLM usage:
    vllm serve <model> --worker-extension-cls ablator.edit.cvec_worker.AblatorCvecWorkerExtension ...
"""

from __future__ import annotations

import base64
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from .weights import INPUT_ATTENTION_SUFFIXES

_LAYER_NUM_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")
_VISION_COMPONENT_NAMES = frozenset({
    "visual",
    "vision_tower",
    "vision_model",
    "vision_encoder",
    "image_encoder",
    "multi_modal_projector",
})
_ATTN_CONTAINER_NAMES = ("self_attn", "attn", "attention", "linear_attn", "self_attention", "mha", "mla")
_ATTN_OUT_LEAVES = ("o_proj", "out_proj", "c_proj", "dense")
_ATTN_IN_LEAVES = INPUT_ATTENTION_SUFFIXES
_DENSE_MLP_OUT_LEAVES = ("down_proj", "c_proj", "fc2", "w2")
_SHARED_EXPERT_NAMES = ("shared_expert", "shared_experts")


def check_cvec_equivalence(
    *,
    norm_mode: str = "none",
    targets: str = "out",
    moe_experts: str = "shared",
    input_gain_mode: str = "auto",
    has_post_norm_gammas: bool = False,
    projection_mode: str = "origin",
) -> dict[str, Any]:
    """Assess mathematical equivalence between `apply_edit` weight projection and inference-time `cvec` hooks
    (issue #1195, #1258).

    Returns a provenance dict with keys `supported`, `exact`, `mode` (`"exact"` | `"approximate"` | `"unsupported"`),
    and `reason`.
    """
    if norm_mode == "full":
        return {
            "supported": False,
            "exact": False,
            "mode": "unsupported",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": bool(has_post_norm_gammas),
            "projection_mode": projection_mode,
            "reason": (
                "--norm-mode full rescales weight columns after projection, which cannot be represented as a linear "
                "inference-time output projection (cvec); use --norm-mode none (exact) or pre, or search locally "
                "(issue #1195)"
            ),
        }
    if moe_experts == "top_aligned":
        return {
            "supported": False,
            "exact": False,
            "mode": "unsupported",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": bool(has_post_norm_gammas),
            "projection_mode": projection_mode,
            "reason": (
                "--moe-experts top_aligned edits a subset of routed experts per layer, which is not equivalent to a "
                "uniform layer-level cvec output projection (issue #1195)"
            ),
        }
    if projection_mode == "mean_anchored":
        return {
            "supported": False,
            "exact": False,
            "mode": "unsupported",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": bool(has_post_norm_gammas),
            "projection_mode": projection_mode,
            "reason": (
                "--projection-mode mean_anchored adds a per-layer affine bias shift (+alpha * D^-1 R^T R mu_safe) "
                "that CvecHookManager does not apply; search locally or use --projection-mode origin/orthogonalized "
                "(issue #1258)"
            ),
        }
    if targets == "out+v":
        return {
            "supported": False,
            "exact": False,
            "mode": "unsupported",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": bool(has_post_norm_gammas),
            "projection_mode": projection_mode,
            "reason": (
                "served cvec hooks are unsupported under targets='out+v': vLLM fuses Q/K/V into `qkv_proj`, "
                "where an input pre-hook cannot isolate Value without mutating Q/K (and skipping `qkv_proj` "
                "would silently drop alpha_in). Use LoRA adapter or weight-edit mode for targets='out+v' "
                "(HaRD arXiv:2612.37759, issue #1407)."
            ),
        }
    if has_post_norm_gammas:
        return {
            "supported": True,
            "exact": False,
            "mode": "approximate",
            "requires_final_apply_edit_verification": True,
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": True,
            "projection_mode": projection_mode,
            "reason": (
                "approximate during search (post-norm model with non-empty RMSNorm gammas): CvecHookManager applies "
                "(I - alpha Q Q^T) without D^-1 ... D gain correction, so the final chosen candidate must be "
                "re-verified with real apply_edit weights (issue #1258)"
            ),
        }
    if norm_mode == "none" and targets == "out":
        return {
            "supported": True,
            "exact": True,
            "mode": "exact",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": False,
            "projection_mode": projection_mode,
            "reason": (
                "exact equivalence: under norm_mode='none' and targets='out', y <- y - alpha * (y @ Q.T) @ Q on "
                "attention and MLP outputs equals W' = W - alpha * Q Q^T W (including biases and all routed MoE "
                "experts when moe_experts='all')"
            ),
        }
    if norm_mode == "pre" and targets == "out":
        return {
            "supported": True,
            "exact": True,
            "mode": "exact",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": False,
            "projection_mode": projection_mode,
            "reason": (
                "exact up to column-norm rounding: under norm_mode='pre' and targets='out', per-column normalization "
                "commutes with row-side projection (issue #258); verify the final chosen candidate with apply_edit"
            ),
        }
    if norm_mode == "none" and targets == "out+qkv" and input_gain_mode == "ignore":
        return {
            "supported": True,
            "exact": True,
            "mode": "exact",
            "norm_mode": norm_mode,
            "targets": targets,
            "moe_experts": moe_experts,
            "has_post_norm_gammas": False,
            "projection_mode": projection_mode,
            "reason": (
                "exact equivalence: under norm_mode='none', targets='out+qkv', and input_gain='ignore', output hooks "
                "plus input pre-hooks before q/k/v projections equal apply_edit"
            ),
        }
    return {
        "supported": True,
        "exact": False,
        "mode": "approximate",
        "norm_mode": norm_mode,
        "targets": targets,
        "moe_experts": moe_experts,
        "has_post_norm_gammas": False,
        "projection_mode": projection_mode,
        "reason": (
            f"approximate during search (norm_mode={norm_mode!r}, targets={targets!r}, "
            f"input_gain_mode={input_gain_mode!r}): fast cvec search should be verified on the final chosen candidate "
            "with real apply_edit weights (issue #1195)"
        ),
    }


def _orthonormalize_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Return float32 row-orthonormal basis of shape `(rank, hidden)`."""
    t = tensor.detach().to(device="cpu", dtype=torch.float32)
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if t.dim() != 2 or t.shape[0] == 0 or t.shape[1] == 0:
        raise ValueError(f"cvec direction must be 1D or 2D non-empty tensor, got shape {tuple(t.shape)}")
    if t.shape[0] == 1:
        norm = torch.linalg.norm(t[0])
        if float(norm) == 0.0 or not math.isfinite(float(norm)):
            raise ValueError("cvec direction has zero or non-finite norm")
        return (t / norm).contiguous()
    # Reduced QR on columns of t.T -> orthonormal columns -> transpose back to `(rank, hidden)`.
    q, r = torch.linalg.qr(t.T, mode="reduced")
    diag = torch.diag(r)
    if torch.any(diag.abs() <= 1e-7) or not torch.isfinite(q).all():
        raise ValueError("cvec basis rows are rank-deficient or non-finite")
    # Fix sign ambiguity so rank-1 / already-orthonormal rows keep their sign.
    signs = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    return (q * signs.unsqueeze(0)).T.contiguous()


def _encode_f32_tensor(t: torch.Tensor) -> dict[str, Any]:
    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    raw = bytes(arr.untyped_storage())
    return {
        "shape": list(arr.shape),
        "dtype": "float32",
        "b64": base64.b64encode(raw).decode("ascii"),
    }


def _decode_f32_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if isinstance(obj, dict) and "b64" in obj and "shape" in obj:
        raw = base64.b64decode(obj["b64"].encode("ascii"))
        shape = tuple(int(s) for s in obj["shape"])
        buf = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
        return buf.view(shape)
    return torch.as_tensor(obj, dtype=torch.float32)


@dataclass
class CvecSpec:
    """In-memory specification of one trial's control-vector intervention (issue #1195).

    `directions`: mapping `{layer_idx: basis}` where `basis` has shape `(rank, hidden)` (or a single shared
    `direction` tensor applied to all active layers).
    `attn_alphas` / `mlp_alphas` / `input_alphas`: per-layer effective strengths (`alpha * kernel[layer]`).
    """

    direction: torch.Tensor | None = None
    directions_by_layer: dict[int, torch.Tensor] = field(default_factory=dict)
    attn_alphas: dict[int, float] = field(default_factory=dict)
    mlp_alphas: dict[int, float] = field(default_factory=dict)
    input_alphas: dict[int, float] = field(default_factory=dict)
    moe_experts: str = "all"
    targets: str = "out+qkv"
    rank: int = 1
    trial_id: str | None = None

    def __post_init__(self) -> None:
        if self.direction is not None:
            self.direction = _orthonormalize_rows(self.direction)
            self.rank = int(self.direction.shape[0])
        if self.directions_by_layer:
            normed: dict[int, torch.Tensor] = {}
            for layer, vec in self.directions_by_layer.items():
                normed[int(layer)] = _orthonormalize_rows(vec)
            self.directions_by_layer = normed
            if self.direction is None and normed:
                self.rank = int(next(iter(normed.values())).shape[0])
        self.attn_alphas = {int(k): float(v) for k, v in self.attn_alphas.items() if float(v) != 0.0}
        self.mlp_alphas = {int(k): float(v) for k, v in self.mlp_alphas.items() if float(v) != 0.0}
        self.input_alphas = {int(k): float(v) for k, v in self.input_alphas.items() if float(v) != 0.0}

    def is_noop(self) -> bool:
        return not (self.attn_alphas or self.mlp_alphas or self.input_alphas)

    def basis_for_layer(self, layer: int) -> torch.Tensor | None:
        if layer in self.directions_by_layer:
            return self.directions_by_layer[layer]
        return self.direction

    def active_layers(self) -> list[int]:
        return sorted(set(self.attn_alphas) | set(self.mlp_alphas) | set(self.input_alphas))

    def to_payload(self) -> dict[str, Any]:
        """Serialize to a compact JSON-safe dict for HTTP / vLLM collective_rpc transport."""
        # Bump payload version to 2 only for targets='out+v' so default 'out' and legacy 'out+qkv' remain
        # version 1 for backward compatibility with external v1 workers (issue #1407).
        payload: dict[str, Any] = {
            "version": (2 if self.targets == "out+v" else 1),
            "moe_experts": self.moe_experts,
            "targets": self.targets,
            "rank": int(self.rank),
            "attn_alphas": {str(k): float(v) for k, v in self.attn_alphas.items()},
            "mlp_alphas": {str(k): float(v) for k, v in self.mlp_alphas.items()},
            "input_alphas": {str(k): float(v) for k, v in self.input_alphas.items()},
            "trial_id": self.trial_id,
        }
        if self.direction is not None:
            payload["direction"] = _encode_f32_tensor(self.direction)
        if self.directions_by_layer:
            payload["directions_by_layer"] = {
                str(k): _encode_f32_tensor(v) for k, v in self.directions_by_layer.items()
            }
        return payload

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any] | None) -> CvecSpec | None:
        if payload is None or not payload:
            return None
        ver = int(payload.get("version", 1))
        if ver not in (1, 2):
            raise ValueError(f"Unsupported CvecSpec payload version {ver!r}; expected 1 or 2 (issue #1407)")
        direction = _decode_f32_tensor(payload["direction"]) if payload.get("direction") is not None else None
        by_layer_raw = payload.get("directions_by_layer") or {}
        by_layer = {int(k): _decode_f32_tensor(v) for k, v in by_layer_raw.items()}
        attn = {int(k): float(v) for k, v in (payload.get("attn_alphas") or {}).items()}
        mlp = {int(k): float(v) for k, v in (payload.get("mlp_alphas") or {}).items()}
        inp = {int(k): float(v) for k, v in (payload.get("input_alphas") or {}).items()}
        return cls(
            direction=direction,
            directions_by_layer=by_layer,
            attn_alphas=attn,
            mlp_alphas=mlp,
            input_alphas=inp,
            moe_experts=str(payload.get("moe_experts") or "all"),
            targets=str(payload.get("targets") or "out+qkv"),
            rank=int(payload.get("rank") or 1),
            trial_id=payload.get("trial_id"),
        )


def build_cvec_spec(
    direction: torch.Tensor,
    *,
    kernel_weights: Mapping[int, float] | list[float],
    alpha_attn: float,
    alpha_mlp: float,
    alpha_in: float = 0.0,
    excluded_layers: set[int] | list[int] | None = None,
    rows_by_layer: Mapping[int, int] | None = None,
    moe_experts: str = "all",
    targets: str = "out+qkv",
    trial_id: str | None = None,
) -> CvecSpec:
    """Construct a `CvecSpec` from `StrengthSearch` parameters (`direction`, kernel weights, strengths, exclusions)."""
    skip = {int(x) for x in (excluded_layers or ())}
    if isinstance(kernel_weights, Mapping):
        layer_weights = {int(k): float(v) for k, v in kernel_weights.items()}
    else:
        layer_weights = {i: float(w) for i, w in enumerate(kernel_weights)}

    attn_alphas: dict[int, float] = {}
    mlp_alphas: dict[int, float] = {}
    input_alphas: dict[int, float] = {}
    for layer, w in layer_weights.items():
        if layer in skip or w == 0.0:
            continue
        if alpha_attn != 0.0:
            val = float(w * alpha_attn)
            if val != 0.0:
                attn_alphas[layer] = val
        if alpha_mlp != 0.0:
            val = float(w * alpha_mlp)
            if val != 0.0:
                mlp_alphas[layer] = val
        if alpha_in != 0.0:
            val = float(w * alpha_in)
            if val != 0.0:
                input_alphas[layer] = val

    if rows_by_layer is not None:
        dir_2d = direction if direction.dim() == 2 else direction.unsqueeze(0)
        active_layers = set(attn_alphas) | set(mlp_alphas) | set(input_alphas)
        by_layer = {
            int(layer): dir_2d[int(row_idx)]
            for layer, row_idx in rows_by_layer.items()
            if int(layer) in active_layers
        }
        return CvecSpec(
            direction=None,
            directions_by_layer=by_layer,
            attn_alphas=attn_alphas,
            mlp_alphas=mlp_alphas,
            input_alphas=input_alphas,
            moe_experts=moe_experts,
            targets=targets,
            rank=1,
            trial_id=trial_id,
        )

    rank = int(direction.shape[0]) if direction.dim() == 2 else 1
    return CvecSpec(
        direction=direction,
        attn_alphas=attn_alphas,
        mlp_alphas=mlp_alphas,
        input_alphas=input_alphas,
        moe_experts=moe_experts,
        targets=targets,
        rank=rank,
        trial_id=trial_id,
    )


def project_tensor(tensor: torch.Tensor, basis: torch.Tensor, alpha: float) -> torch.Tensor:
    """Apply `y <- y - alpha * (y @ Q.T) @ Q` in float32 and cast back to `tensor.dtype`."""
    if alpha == 0.0 or tensor.numel() == 0:
        return tensor
    orig_dtype = tensor.dtype
    y = tensor.float()
    q = basis
    if q.device != y.device or q.dtype != torch.float32:
        q = q.to(device=y.device, dtype=torch.float32)
    # y: (..., d), q: (r, d) -> proj_coeff: (..., r), delta: (..., d)
    coeff = torch.matmul(y, q.T)
    projected = y - float(alpha) * torch.matmul(coeff, q)
    return projected.to(orig_dtype)


def _layer_index_from_name(name: str) -> int | None:
    m = _LAYER_NUM_RE.search(name)
    return int(m.group(1)) if m else None


def _is_moe_mlp_block(module: torch.nn.Module) -> bool:
    """Whether `module` is a MoE MLP container holding routed `experts`."""
    return hasattr(module, "experts")


def _discover_hook_targets(model: torch.nn.Module) -> dict[str, list[tuple[int, str, torch.nn.Module]]]:
    """Discover per-layer attention output, MLP output (dense / MoE all / MoE shared), and attention input modules.

    Works on both HuggingFace `transformers` models (Llama, Qwen2/3, Qwen3-MoE, Qwen3.5-MoE, LFM2-MoE) and vLLM
    model classes without modifying model code.
    """
    attn_out: list[tuple[int, str, torch.nn.Module]] = []
    attn_in: list[tuple[int, str, torch.nn.Module]] = []
    mlp_dense: list[tuple[int, str, torch.nn.Module]] = []
    mlp_moe_block: list[tuple[int, str, torch.nn.Module]] = []
    mlp_moe_shared: list[tuple[int, str, torch.nn.Module]] = []

    from .weights import classify_expert, hidden_size_from, is_mlp_output, text_decoder_layers

    text_prefix, _ = text_decoder_layers(model)
    hidden, _ = hidden_size_from(getattr(model, "config", None))
    named = list(model.named_modules())
    if text_prefix is not None:
        prefix_dot = text_prefix + "."
        named = [(n, m) for n, m in named if n.startswith(prefix_dot)]
    else:
        named = [
            (n, m) for n, m in named
            if not any(p in _VISION_COMPONENT_NAMES for p in n.split("."))
        ]
    moe_layer_prefixes: set[str] = set()
    for name, mod in named:
        layer = _layer_index_from_name(name)
        if layer is None:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("mlp", "feed_forward", "block_sparse_moe", "ffn") and _is_moe_mlp_block(mod):
            moe_layer_prefixes.add(name + ".")
            mlp_moe_block.append((layer, name, mod))

    for name, mod in named:
        layer = _layer_index_from_name(name)
        if layer is None:
            continue
        leaf = name.rsplit(".", 1)[-1]
        parts = name.split(".")

        # Attention output projections (e.g. `self_attn.o_proj`, `linear_attn.out_proj`, `conv.out_proj`).
        in_attn = any(p in _ATTN_CONTAINER_NAMES for p in parts)
        if (in_attn and leaf in _ATTN_OUT_LEAVES) or ("conv" in parts and leaf == "out_proj"):
            attn_out.append((layer, name, mod))
            continue
        if in_attn and leaf in _ATTN_IN_LEAVES:
            in_dim = getattr(mod, "in_features", None)
            if in_dim is None:
                in_dim = getattr(mod, "input_size", None)
            if hidden is not None and in_dim is not None and int(in_dim) != int(hidden):
                continue
            attn_in.append((layer, name, mod))
            continue

        # Inside an MoE MLP block: collect shared expert modules separately; skip routed expert leaves because
        # `mlp_moe_block` already covers `moe_experts="all"` linearly in one projection!
        under_moe = any(name.startswith(pref) for pref in moe_layer_prefixes)
        if under_moe:
            if leaf in _SHARED_EXPERT_NAMES:
                mlp_moe_shared.append((layer, name, mod))
            elif (
                any(p in _SHARED_EXPERT_NAMES or p == "shared_mlp" for p in parts)
                and (leaf in _DENSE_MLP_OUT_LEAVES or is_mlp_output(name))
            ):
                # If a parent shared_expert module was already collected, skip its inner down_proj to avoid double-hooking.
                parent_shared = any(name.startswith(sn + ".") for _, sn, _ in mlp_moe_shared)
                if not parent_shared:
                    mlp_moe_shared.append((layer, name, mod))
            continue

        # Standalone shared MLP / shared expert sibling of an MoE block (e.g., GraniteMoeShared
        # `layers.N.shared_mlp.output_linear` alongside `layers.N.block_sparse_moe`).
        if classify_expert(name) == "shared" and (leaf in _DENSE_MLP_OUT_LEAVES or is_mlp_output(name)):
            parent_shared = any(name.startswith(sn + ".") for _, sn, _ in mlp_moe_shared)
            if not parent_shared:
                mlp_moe_shared.append((layer, name, mod))
            continue

        # Dense MLP output projection (`mlp.down_proj`, `feed_forward.w2`, etc.).
        in_mlp = any(p in ("mlp", "feed_forward", "ffn") for p in parts)
        if (
            in_mlp
            and leaf in _DENSE_MLP_OUT_LEAVES
            and not _is_moe_mlp_block(mod)
            and classify_expert(name) == "dense"
        ):
            mlp_dense.append((layer, name, mod))

    return {
        "attn_out": attn_out,
        "attn_in": attn_in,
        "mlp_dense": mlp_dense,
        "mlp_moe_block": mlp_moe_block,
        "mlp_moe_shared": mlp_moe_shared,
    }


class CvecHookManager:
    """Manages resident PyTorch forward/pre-forward hooks on a model for zero-overhead `cvec` switching (issue #1195)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._targets = _discover_hook_targets(model)
        self._handles: list[Any] = []
        self._spec: CvecSpec | None = None
        # Device-cached basis tensors `(layer, device) -> float32 (rank, hidden)` cleared whenever spec changes.
        self._basis_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._installed = False
        self.switches = 0

    @property
    def active_spec(self) -> CvecSpec | None:
        return self._spec

    def _get_basis(self, layer: int, device: torch.device) -> torch.Tensor | None:
        spec = self._spec
        if spec is None:
            return None
        key = (layer, device)
        cached = self._basis_cache.get(key)
        if cached is not None:
            return cached
        raw = spec.basis_for_layer(layer)
        if raw is None:
            return None
        dev_basis = raw.to(device=device, dtype=torch.float32)
        self._basis_cache[key] = dev_basis
        return dev_basis

    def _apply_output(self, output: Any, layer: int, alpha: float) -> Any:
        if alpha == 0.0:
            return output
        if isinstance(output, torch.Tensor):
            basis = self._get_basis(layer, output.device)
            return project_tensor(output, basis, alpha) if basis is not None else output
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            basis = self._get_basis(layer, output[0].device)
            if basis is None:
                return output
            return (project_tensor(output[0], basis, alpha), *output[1:])
        return output

    def install(self) -> dict[str, int]:
        """Register hooks once on all discovered projections. Idempotent."""
        if self._installed:
            return self.target_counts()

        def _make_attn_hook(layer: int):
            def _hook(_mod, _inp, output):
                spec = self._spec
                if spec is None:
                    return output
                alpha = spec.attn_alphas.get(layer, 0.0)
                return self._apply_output(output, layer, alpha) if alpha != 0.0 else output
            return _hook

        def _make_dense_mlp_hook(layer: int):
            def _hook(_mod, _inp, output):
                spec = self._spec
                if spec is None:
                    return output
                alpha = spec.mlp_alphas.get(layer, 0.0)
                return self._apply_output(output, layer, alpha) if alpha != 0.0 else output
            return _hook

        def _make_moe_block_hook(layer: int):
            def _hook(_mod, _inp, output):
                spec = self._spec
                if spec is None or spec.moe_experts != "all":
                    return output
                alpha = spec.mlp_alphas.get(layer, 0.0)
                return self._apply_output(output, layer, alpha) if alpha != 0.0 else output
            return _hook

        moe_block_prefixes = tuple(f"{name}." for _, name, _ in self._targets["mlp_moe_block"])

        def _make_moe_shared_hook(layer: int, *, standalone: bool):
            def _hook(_mod, _inp, output):
                spec = self._spec
                if spec is None:
                    return output
                if standalone:
                    if spec.moe_experts not in ("shared", "all"):
                        return output
                elif spec.moe_experts != "shared":
                    return output
                alpha = spec.mlp_alphas.get(layer, 0.0)
                return self._apply_output(output, layer, alpha) if alpha != 0.0 else output
            return _hook

        from .weights import input_attention_suffixes_for_target

        def _make_attn_in_pre_hook(layer: int, leaf: str):
            def _pre_hook(_mod, args):
                spec = self._spec
                if spec is None or not args:
                    return None
                if leaf not in input_attention_suffixes_for_target(spec.targets):
                    return None
                alpha = spec.input_alphas.get(layer, 0.0)
                if alpha == 0.0 or not isinstance(args[0], torch.Tensor):
                    return None
                basis = self._get_basis(layer, args[0].device)
                if basis is None or int(args[0].shape[-1]) != int(basis.shape[-1]):
                    return None
                return (project_tensor(args[0], basis, alpha), *args[1:])
            return _pre_hook

        for layer, _name, mod in self._targets["attn_out"]:
            self._handles.append(mod.register_forward_hook(_make_attn_hook(layer)))
        for layer, _name, mod in self._targets["mlp_dense"]:
            self._handles.append(mod.register_forward_hook(_make_dense_mlp_hook(layer)))
        for layer, _name, mod in self._targets["mlp_moe_block"]:
            self._handles.append(mod.register_forward_hook(_make_moe_block_hook(layer)))
        for layer, name, mod in self._targets["mlp_moe_shared"]:
            standalone = not name.startswith(moe_block_prefixes)
            self._handles.append(mod.register_forward_hook(_make_moe_shared_hook(layer, standalone=standalone)))
        for layer, name, mod in self._targets["attn_in"]:
            leaf = name.rsplit(".", 1)[-1]
            self._handles.append(mod.register_forward_pre_hook(_make_attn_in_pre_hook(layer, leaf)))

        self._installed = True
        return self.target_counts()

    def target_counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._targets.items()}

    def set_cvec(self, spec: CvecSpec | None) -> dict[str, Any]:
        """Switch active control vector in-memory (0 s disk/adapter overhead)."""
        if not self._installed:
            self.install()
        if spec is not None and not spec.is_noop() and spec.input_alphas:
            from .weights import input_attention_suffixes_for_target

            allowed = set(input_attention_suffixes_for_target(spec.targets))
            active_in_hooks = sum(
                1
                for layer, name, _mod in self._targets["attn_in"]
                if layer in spec.input_alphas and name.rsplit(".", 1)[-1] in allowed
            )
            if active_in_hooks == 0:
                raise ValueError(
                    f"CvecSpec requested non-zero input_alphas on layers {sorted(spec.input_alphas)} with "
                    f"targets={spec.targets!r}, but 0 installed attn_in hooks match {sorted(allowed)} "
                    "(e.g. fused qkv_proj cannot isolate Value under out+v; issue #1407)"
                )
        self._basis_cache.clear()
        self._spec = None if (spec is None or spec.is_noop()) else spec
        self.switches += 1
        return self.status()

    def clear(self) -> dict[str, Any]:
        """Disable active control vector so the model behaves identically to the base weights."""
        return self.set_cvec(None)

    def uninstall(self) -> None:
        """Remove all registered PyTorch hook handles cleanly."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._basis_cache.clear()
        self._spec = None
        self._installed = False

    def status(self) -> dict[str, Any]:
        spec = self._spec
        return {
            "active": spec is not None,
            "trial_id": spec.trial_id if spec is not None else None,
            "rank": spec.rank if spec is not None else 0,
            "moe_experts": spec.moe_experts if spec is not None else None,
            "active_layers": spec.active_layers() if spec is not None else [],
            "switches": self.switches,
            "targets": self.target_counts(),
        }


class AblatorCvecWorkerExtension:
    """vLLM Worker Extension exposing zero-overhead in-memory `cvec` switching and exact first-token logprobs
    via vLLM `collective_rpc` (issue #1195).

    Launch vLLM with:
        vllm serve <model> --worker-extension-cls ablator.edit.cvec_worker.AblatorCvecWorkerExtension

    Works with any vLLM worker exposing `self.model_runner.model` (or `self.model` in standalone tests).
    """

    def _ablator_resolve_model(self) -> torch.nn.Module:
        runner = getattr(self, "model_runner", None)
        model = getattr(runner, "model", None) if runner is not None else None
        if model is None:
            model = getattr(self, "model", None)
        if model is None:
            raise RuntimeError("AblatorCvecWorkerExtension could not find a resident model on this worker (issue #1195)")
        return model

    def _ablator_cvec_manager(self) -> CvecHookManager:
        mgr = getattr(self, "_ablator_cvec_mgr", None)
        if mgr is None:
            mgr = CvecHookManager(self._ablator_resolve_model())
            mgr.install()
            self._ablator_cvec_mgr = mgr
        return mgr

    def ablator_set_cvec(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        """Install/replace the active control vector in-memory across all worker layers."""
        spec = CvecSpec.from_payload(payload)
        return self._ablator_cvec_manager().set_cvec(spec)

    def ablator_clear_cvec(self) -> dict[str, Any]:
        """Clear any active control vector so subsequent forwards run on exact base weights."""
        return self._ablator_cvec_manager().clear()

    def ablator_cvec_status(self) -> dict[str, Any]:
        """Return current hook installation and active cvec metadata."""
        return self._ablator_cvec_manager().status()

    @torch.no_grad()
    def ablator_first_token_logprobs(self, prompt_token_ids: list[list[int]]) -> list[list[float]]:
        """Run 1-token prefill on the worker's resident model and return exact float64 last-position log-probs
        for each prompt so `first_token_kl` executes on the inference GPU with zero local CPU fallback."""
        model = self._ablator_resolve_model()
        device = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
        results: list[list[float]] = []
        for ids in prompt_token_ids:
            inp = torch.tensor([list(ids)], dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=False)
            logits = out.logits if hasattr(out, "logits") else out
            last_logits = logits[0, -1, :].double()
            log_p = F.log_softmax(last_logits, dim=-1).cpu().tolist()
            results.append(log_p)
        return results
