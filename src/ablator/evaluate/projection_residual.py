"""Weight-only projection residual check (issue #931).

Measures whether the weight difference ``Delta = W' - W`` between a base checkpoint and an
edited/exported/healed checkpoint has the form of a low-rank projection removal
``W' = (I - alpha * U_k U_k^T) W`` without running the model or loading the full model into
memory.

For each 2D weight matrix pair ``(W, W')`` on CPU (streamed one tensor at a time via
``safetensors.safe_open``; fused 3D MoE expert tensors are sliced per expert):

  - ``Delta = W' - W``
  - ``U_k``: top-``k`` left singular vectors of ``Delta``
  - ``P_k = U_k U_k^T W``
  - ``c_k = <Delta, P_k> / (||Delta||_F ||P_k||_F)``
  - ``r_k = sqrt(max(0, 1 - c_k^2))``
  - ``alpha_hat = -<Delta, P_k> / ||P_k||_F^2``
      Sign convention: for a projection removal ``W' = W - alpha * P_k`` with ``alpha > 0``,
      ``Delta = -alpha * P_k``, so ``<Delta, P_k> = -alpha ||P_k||_F^2 < 0`` and
      ``alpha_hat = +alpha > 0`` (positive = removal, negative = addition).

Sweeping ``k = 1 .. K``, ``k_hat`` minimizes ``r_k`` and ``r_hat = r_{k_hat}`` is the
projection residual. Pure projection removal yields ``r_hat`` near 0 (bounded below by
the storage dtype's rounding floor); non-projection updates (such as LoRA fine-tuning or
corrupted weights) push ``r_hat`` toward 1.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from ..edit.input_gain import (
    ATTENTION_INPUT_NORM_FORMS,
    ATTENTION_INPUT_NORMS,
    GAIN_CONDITION_LIMIT,
    INPUT_GAIN_MODES,
    input_norm_name,
)
from ..edit.kernel import kernel_weights
from ..edit.weights import (
    DEFAULT_POSTNORM_MAX_CONDITION,
    DEFAULT_POSTNORM_MODE,
    DEFAULT_POSTNORM_RIDGE_FACTOR,
    GAIN_FLOOR,
    POSTNORM_ARCHS,
    TARGETS,
    _layer_index,
    classify_expert,
    expert_axis,
    expert_count_from,
    fused_output_side,
    fused_slice_output_mismatch,
    hidden_size_from,
    is_gate,
    layer_count_from,
    model_types_of,
    norm_gain,
    validate_post_norm_options,
)
from ..shard_export import (
    _hash_file_sha256,
    decoder_layer_of,
    decoder_prefix,
    gain_name,
    is_bias,
    kind_of,
    shard_map,
)

DEFAULT_MAX_K = 8
DEFAULT_ALPHA_TOL = 0.15
EXACT_SVD_THRESHOLD = 512
HEAL_DETECTION_NORM_RATIO = 3.0  # arXiv 2612.02704 threshold (~3x edit magnitude)

# Canonical dtype -> (unit_roundoff_eps, default_r_hat_threshold, precision_rank)
# Lower precision_rank means coarser rounding (takes precedence as effective dtype).
_DTYPE_SPECS: dict[str, tuple[float, float, int]] = {
    "float64": (2.0**-53, 1e-6, 50),
    "float32": (2.0**-24, 1e-3, 40),
    "float16": (2.0**-11, 0.05, 30),
    "bfloat16": (2.0**-8, 0.20, 20),
    "float8_e5m2": (2.0**-3, 0.35, 10),
    "float8_e4m3fn": (2.0**-4, 0.35, 10),
    "int8": (1.0 / 127.0, 0.35, 5),
    "uint8": (1.0 / 255.0, 0.35, 5),
    "int4": (1.0 / 7.0, 0.45, 2),
    "quantized": (1.0 / 127.0, 0.35, 5),
}

_DTYPE_ALIASES: dict[str, str] = {
    "f64": "float64",
    "torch.float64": "float64",
    "double": "float64",
    "f32": "float32",
    "torch.float32": "float32",
    "float": "float32",
    "f16": "float16",
    "torch.float16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "torch.bfloat16": "bfloat16",
    "f8_e4m3": "float8_e4m3fn",
    "f8_e4m3fn": "float8_e4m3fn",
    "torch.float8_e4m3fn": "float8_e4m3fn",
    "f8_e5m2": "float8_e5m2",
    "torch.float8_e5m2": "float8_e5m2",
    "i8": "int8",
    "torch.int8": "int8",
    "u8": "uint8",
    "torch.uint8": "uint8",
    "i4": "int4",
    "q4_k_m": "int4",
    "q8_0": "int8",
}


def normalize_dtype_name(dtype: Any) -> str:
    """Normalize a torch.dtype or safetensors dtype string to a canonical name."""
    raw = str(dtype).strip().lower()
    if raw in _DTYPE_SPECS:
        return raw
    if raw in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[raw]
    if raw.startswith("torch."):
        stripped = raw[len("torch.") :]
        if stripped in _DTYPE_SPECS:
            return stripped
        if stripped in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[stripped]
    if raw.startswith(("f8", "float8")):
        return "float8_e4m3fn"
    if raw.startswith(("i", "u", "int", "uint", "q")):
        return "quantized"
    return raw or "unknown"


def dtype_rounding_info(dtype: Any) -> dict[str, Any]:
    """Return rounding-floor metadata and default ``r_hat`` threshold for a weight dtype."""
    canonical = normalize_dtype_name(dtype)
    if canonical in _DTYPE_SPECS:
        eps, threshold, rank = _DTYPE_SPECS[canonical]
    else:
        eps, threshold, rank = (2.0**-8, 0.20, 15)
    return {
        "dtype": canonical,
        "unit_roundoff": eps,
        "default_threshold": threshold,
        "precision_rank": rank,
    }


def coarsest_dtype(dtypes: list[str]) -> str:
    """Return the lowest-precision dtype among ``dtypes`` (which dominates rounding error)."""
    if not dtypes:
        return "unknown"
    normalized = [normalize_dtype_name(d) for d in dtypes]
    return min(normalized, key=lambda d: dtype_rounding_info(d)["precision_rank"])


def _top_k_left_singular_vectors(
    delta: torch.Tensor,
    k: int,
    *,
    exact_svd_threshold: int = EXACT_SVD_THRESHOLD,
) -> torch.Tensor:
    """Return the top-``k`` orthonormal left singular vectors of ``delta`` (shape ``(m, k)``).

    Uses exact ``torch.linalg.svd`` when ``min(m, n) <= exact_svd_threshold`` and a
    deterministic Halko-Martinsson-Tropp subspace iteration for larger matrices so huge
    weight matrices stay fast and memory-bounded on CPU.
    """
    m, n = delta.shape
    k = min(k, m, n)
    if min(m, n) <= exact_svd_threshold:
        u, _, _ = torch.linalg.svd(delta, full_matrices=False)
        return u[:, :k].contiguous()

    # Deterministic randomized SVD (HMT subspace iteration) on CPU in float64
    # to preserve sqrt(1 - c_k^2) precision near c_k = +-1.
    q = min(k + 16, m, n)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(0)
    work = delta if delta.dtype == torch.float64 else delta.to(torch.float64)
    omega = torch.randn((n, q), generator=gen, dtype=work.dtype, device="cpu")
    y = work @ omega
    q_mat, _ = torch.linalg.qr(y, mode="reduced")
    for _ in range(4):
        z = work.T @ q_mat
        z, _ = torch.linalg.qr(z, mode="reduced")
        y = work @ z
        q_mat, _ = torch.linalg.qr(y, mode="reduced")
    b_small = q_mat.T @ work
    u_small, _, _ = torch.linalg.svd(b_small, full_matrices=False)
    return (q_mat @ u_small[:, :k]).contiguous()


def _layer_path_of(tensor_name: str) -> str | None:
    """Return the decoder layer prefix (e.g. ``'model.layers.0'`` or ``'layers.0'``) for ``tensor_name``."""
    parts = tensor_name.split(".")
    for i, part in enumerate(parts[:-1]):
        if part in ("layers", "h", "blocks") and parts[i + 1].isdigit():
            return ".".join(parts[: i + 2])
    return None


def _resolve_post_norm_metric_options(
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> tuple[str, float, float | None]:
    """Validate post-norm metric options, also accepting ``'none'`` for unscaled identity evaluation."""
    if post_norm_mode == "none":
        return "none", float(post_norm_ridge_factor), post_norm_max_condition
    return validate_post_norm_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )


def _post_norm_metric_diagonals(
    gamma: torch.Tensor,
    *,
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Compute diagonal metrics ``(base_metric, delta_metric)`` (1D CPU float64) matching ``edit/weights.py``.

    For post-norm edits ``W' = W - alpha * A (R D W)`` with ``D = diag(gamma)`` and ``Delta = W' - W``:

    - ``'ridge'`` (default, #1402): ``delta = max(ridge_factor * rms(gamma), max|gamma| / max_condition)``,
      ``T = sqrt(gamma^2 + delta^2)`` (or ``gamma`` when ``delta == 0``). Returns ``(T, T)`` so
      ``T Delta = -alpha Q Q^T (T W)`` is an exact orthogonal projection.
    - ``'exact'``: returns ``(gamma, gamma)`` (legacy exact ``D = diag(gamma)``).
    - ``'clip'``: left factor divides by sign-preserving ``g_clipped`` floored at
      ``max(GAIN_FLOOR, max|gamma| / max_condition)`` while right factor multiplies by original ``gamma``,
      giving ``Delta = -alpha D_clip^{-1} R^T (R D W)``. Returns ``(gamma, g_clipped)`` so
      ``D_clip Delta = -alpha R^T R (D W)`` is an exact orthogonal projection for all ranks ``k >= 1``.
    - ``'none'``: returns ``(None, None)`` (identity metric, unscaled).
    """
    mode, ridge_factor, max_cond = _resolve_post_norm_metric_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )
    if mode == "none":
        return None, None
    g = gamma.detach().cpu().to(dtype=torch.float64).reshape(-1)
    if not bool(torch.isfinite(g).all().item()):
        raise ValueError("gamma contains non-finite values")
    if mode == "exact":
        return g, g
    abs_g = g.abs()
    largest = float(abs_g.max().item()) if abs_g.numel() else 0.0
    if mode == "clip":
        cond_cap = max_cond if max_cond is not None else float(GAIN_CONDITION_LIMIT)
        g_floor = max(GAIN_FLOOR, largest / cond_cap) if largest >= GAIN_FLOOR else GAIN_FLOOR
        sign = torch.where(g < 0, -torch.ones_like(g), torch.ones_like(g))
        g_clipped = torch.where(abs_g < g_floor, sign * g_floor, g)
        return g, g_clipped
    # ridge
    rms = float(torch.sqrt((g * g).mean()).item()) if g.numel() else 0.0
    delta_ridge = ridge_factor * rms
    delta_cond = (largest / max_cond) if max_cond is not None else 0.0
    delta = max(delta_ridge, delta_cond)
    if delta > 0.0:
        t_metric = torch.sqrt(g * g + delta * delta)
        return t_metric, t_metric
    return g, g


def compute_matrix_projection_residual(
    w_base: torch.Tensor,
    w_edited: torch.Tensor,
    *,
    max_k: int = DEFAULT_MAX_K,
    exact_svd_threshold: int = EXACT_SVD_THRESHOLD,
    gamma: torch.Tensor | None = None,
    side: str = "out",
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
) -> dict[str, Any]:
    """Compute projection residual ``(r_hat, k_hat, alpha_hat)`` for one 2D matrix pair on CPU.

    Parameters
    ----------
    w_base, w_edited:
        2D tensors of identical shape ``(m, n)`` where ``m`` is the output dimension and ``n``
        is the input dimension.
    max_k:
        Maximum rank ``K`` to sweep (clamped to ``min(m, n)``).
    gamma:
        Optional 1D gain vector:
        - When ``side="out"`` (length ``m``): post-norm output gain for post-norm architectures
          (Gemma-2/3/4, OLMo-2/3, EXAONE-4, GLM-4). Evaluated in the diagonal metric(s) matching
          ``post_norm_mode``: ``(T, T)`` with ``T = diag(sqrt(gamma^2 + delta^2))`` for ``"ridge"``
          (default, #1402), ``(D, D)`` for ``"exact"``, ``(D, D_clip)`` for ``"clip"`` (scaling
          ``W_base`` by ``D`` and ``W_edited - W_base`` by ``D_clip``), or identity for ``"none"``.
        - When ``side="in"`` (length ``n``): input-side RMSNorm gain (``input_layernorm``) for
          ``out+v`` / ``out+qkv`` column projections ``W' = W - alpha W D_g R^T R D_g^{-1}``,
          evaluated on transposed weights in the exact basis ``(D_g W^T, D_g (W')^T)`` (#1516).
    side:
        ``"out"`` for row/output-side projections (``o_proj``, ``down_proj``) or ``"in"`` for
        column/input-side projections (``v_proj``, ``q_proj``, ``k_proj``, etc.).
    """
    if side not in ("out", "in"):
        raise ValueError(f"side must be 'out' or 'in', got {side!r}")
    if w_base.dim() != 2 or w_edited.dim() != 2:
        raise ValueError(
            f"expected 2D tensors, got shapes {tuple(w_base.shape)} and {tuple(w_edited.shape)}"
        )
    if w_base.shape != w_edited.shape:
        raise ValueError(
            f"shape mismatch: base {tuple(w_base.shape)} vs edited {tuple(w_edited.shape)}"
        )
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")

    base_dtype = normalize_dtype_name(w_base.dtype)
    edited_dtype = normalize_dtype_name(w_edited.dtype)
    orig_m, orig_n = int(w_base.shape[0]), int(w_base.shape[1])

    # Move to CPU before promoting to float64 so MPS tensors never hit float64-on-MPS errors (#1516).
    w0 = w_base.detach().cpu().to(dtype=torch.float64)
    w1 = w_edited.detach().cpu().to(dtype=torch.float64)
    if side == "in":
        w0 = w0.T.contiguous()
        w1 = w1.T.contiguous()
    m, n = int(w0.shape[0]), int(w0.shape[1])

    raw_delta = w1 - w0
    post_norm_applied = False
    input_gain_applied = False
    applied_post_norm_mode: str | None = None
    if gamma is not None:
        g_raw = gamma.detach().cpu().to(dtype=torch.float64).reshape(-1)
        if int(g_raw.numel()) != m:
            axis_label = "input" if side == "in" else "output"
            raise ValueError(f"gamma length {int(g_raw.numel())} does not match matrix {axis_label} dim {m}")
        if side == "in":
            if not bool(torch.isfinite(g_raw).all().item()):
                raise ValueError("input gamma contains non-finite values")
            w0 = w0 * g_raw.unsqueeze(1)
            delta = raw_delta * g_raw.unsqueeze(1)
            input_gain_applied = True
        else:
            mode_resolved, _, _ = _resolve_post_norm_metric_options(
                post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
            )
            base_metric, delta_metric = _post_norm_metric_diagonals(
                g_raw,
                post_norm_mode=post_norm_mode,
                post_norm_ridge_factor=post_norm_ridge_factor,
                post_norm_max_condition=post_norm_max_condition,
            )
            if base_metric is not None and delta_metric is not None:
                w0 = w0 * base_metric.unsqueeze(1)
                delta = raw_delta * delta_metric.unsqueeze(1)
                post_norm_applied = True
                applied_post_norm_mode = mode_resolved
            else:
                delta = raw_delta
    else:
        delta = raw_delta

    base_norm = float(torch.linalg.norm(w0, ord="fro").item())
    delta_norm = float(torch.linalg.norm(delta, ord="fro").item())
    delta_rel = delta_norm / base_norm if base_norm > 0.0 else (0.0 if delta_norm == 0.0 else math.inf)

    if delta_norm == 0.0:
        return {
            "status": "unchanged",
            "modified": False,
            "side": side,
            "shape": [orig_m, orig_n],
            "base_dtype": base_dtype,
            "edited_dtype": edited_dtype,
            "post_norm_gain_applied": post_norm_applied,
            "post_norm_mode": applied_post_norm_mode,
            "input_gain_applied": input_gain_applied,
            "base_norm": base_norm,
            "delta_norm": 0.0,
            "delta_relative_norm": 0.0,
            "r_hat": None,
            "k_hat": None,
            "c_hat": None,
            "alpha_hat": None,
            "direction": None,
            "r_by_k": [],
        }

    k_max = min(int(max_k), m, n)
    u_k = _top_k_left_singular_vectors(delta, k_max, exact_svd_threshold=exact_svd_threshold)

    # Exact O(K * m * n) identities without materializing P_k = U_k U_k^T W:
    #   A = U_K^T W      -> ||P_k||_F^2 = sum_{i < k} ||A[i]||_2^2
    #   B = U_K^T Delta  -> <Delta, P_k> = sum_{i < k} <B[i], A[i]>
    a_proj = u_k.T @ w0  # (K, n)
    b_proj = u_k.T @ delta  # (K, n)

    p_norm_sq_terms = (a_proj * a_proj).sum(dim=1)
    inner_terms = (b_proj * a_proj).sum(dim=1)

    cum_p_norm_sq = torch.cumsum(p_norm_sq_terms, dim=0)
    cum_inner = torch.cumsum(inner_terms, dim=0)

    best_r = math.inf
    best_k = 1
    best_c = 0.0
    best_alpha = 0.0
    r_by_k: list[float] = []

    for idx in range(k_max):
        k = idx + 1
        p_norm_sq = float(cum_p_norm_sq[idx].item())
        inner = float(cum_inner[idx].item())
        if p_norm_sq <= 0.0:
            c_k = 0.0
            r_k = 1.0
            alpha_k = 0.0
        else:
            p_norm = math.sqrt(p_norm_sq)
            c_k = inner / (delta_norm * p_norm)
            c_k = max(-1.0, min(1.0, c_k))
            r_k = math.sqrt(max(0.0, 1.0 - c_k * c_k))
            # Positive alpha_hat means removal (Delta = -alpha * P_k); negative means addition.
            alpha_k = -inner / p_norm_sq
        r_by_k.append(r_k)
        if r_k < best_r:
            best_r = r_k
            best_k = k
            best_c = c_k
            best_alpha = alpha_k

    direction = "removal" if best_alpha > 0.0 else ("addition" if best_alpha < 0.0 else "zero")

    return {
        "status": "measured",
        "modified": True,
        "side": side,
        "shape": [orig_m, orig_n],
        "base_dtype": base_dtype,
        "edited_dtype": edited_dtype,
        "post_norm_gain_applied": post_norm_applied,
        "post_norm_mode": applied_post_norm_mode,
        "input_gain_applied": input_gain_applied,
        "base_norm": base_norm,
        "delta_norm": delta_norm,
        "delta_relative_norm": delta_rel,
        "r_hat": best_r,
        "k_hat": best_k,
        "c_hat": best_c,
        "alpha_hat": best_alpha,
        "direction": direction,
        "r_by_k": r_by_k,
    }


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolation quantile on a non-empty sorted list of floats."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_distribution(values: list[float]) -> dict[str, Any]:
    """Compute distribution summary (count, min, p25, median, p75, p95, max, mean)."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "p95": None,
            "max": None,
            "mean": None,
        }
    s = sorted(float(v) for v in values)
    return {
        "count": len(s),
        "min": s[0],
        "p25": _quantile(s, 0.25),
        "median": _quantile(s, 0.50),
        "p75": _quantile(s, 0.75),
        "p95": _quantile(s, 0.95),
        "max": s[-1],
        "mean": sum(s) / len(s),
    }


def _load_config_json(directory: Path) -> dict[str, Any] | None:
    cfg_path = Path(directory) / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _is_target_weight_tensor(
    name: str,
    *,
    moe_experts: str = "all",
    edit_targets: str = "out",
    model_type: str | None = None,
) -> str | None:
    """Return ``'attn'`` or ``'mlp'`` if ``name`` is a target projection weight, else None."""
    if is_bias(name) or is_gate(name):
        return None
    kind = kind_of(name, moe_experts=moe_experts, edit_targets=edit_targets, model_type=model_type)
    if kind in ("attn", "mlp", "attn_in"):
        return kind
    # Also recognize Mixtral / PhiMoE per-expert w2 weights even without transformers conversion rules
    parts = name.split(".")
    if (
        len(parts) >= 4
        and parts[-1] == "weight"
        and parts[-2] == "w2"
        and parts[-3].isdigit()
        and parts[-4] == "experts"
    ):
        if moe_experts == "all":
            return "mlp"
    return None


def _expected_alpha_for_entry(
    kind: str,
    layer: int | None,
    *,
    expected_alpha_attn: float | None,
    expected_alpha_mlp: float | None,
    expected_alpha_in: float | None = None,
    expected_op: str | None,
    layer_weights: list[float] | None,
) -> float | None:
    if kind == "attn_in":
        base = expected_alpha_in
    elif kind == "attn":
        base = expected_alpha_attn
    else:
        base = expected_alpha_mlp
    if base is None:
        return None
    val = float(base)
    if layer_weights is not None and layer is not None and 0 <= layer < len(layer_weights):
        val *= float(layer_weights[layer])
    # alpha_hat is positive for removal (Delta = -alpha P_k) and negative for addition (Delta = +alpha P_k).
    if expected_op == "addition":
        val = -abs(val)
    elif expected_op == "removal":
        val = abs(val)
    return val


def evaluate_checkpoints_projection_residual(
    base_dir: str | Path,
    edited_dir: str | Path,
    *,
    stage: str = "edit",
    max_k: int | None = None,
    threshold: float | None = None,
    expected_rank: int | None = None,
    expected_alpha_attn: float | None = None,
    expected_alpha_mlp: float | None = None,
    expected_alpha_in: float | None = None,
    expected_op: str | None = "removal",
    kernel: str | None = None,
    kernel_config: Mapping[str, Any] | None = None,
    moe_experts: str = "all",
    edit_targets: str = "out",
    input_gain_mode: str = "auto",
    post_norm_mode: str = DEFAULT_POSTNORM_MODE,
    post_norm_ridge_factor: float = DEFAULT_POSTNORM_RIDGE_FACTOR,
    post_norm_max_condition: float | None = DEFAULT_POSTNORM_MAX_CONDITION,
    scan_non_target_changes: bool = True,
    alpha_tol: float = DEFAULT_ALPHA_TOL,
    exact_svd_threshold: int = EXACT_SVD_THRESHOLD,
    reference_edited_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stream target projection weights matrix-by-matrix on CPU and compute projection residuals.

    Never loads the full model into memory: opens one safetensors shard pair at a time via
    ``safetensors.safe_open(..., device='cpu')`` and reads a single tensor pair per step.
    Fused 3D MoE expert tensors are sliced and evaluated per expert.
    """
    if edit_targets not in TARGETS:
        raise ValueError(f"edit_targets must be one of {TARGETS}, got {edit_targets!r}")
    if input_gain_mode not in INPUT_GAIN_MODES:
        raise ValueError(f"input_gain_mode must be one of {INPUT_GAIN_MODES}, got {input_gain_mode!r}")
    post_norm_mode, post_norm_ridge_factor, post_norm_max_condition = _resolve_post_norm_metric_options(
        post_norm_mode, post_norm_ridge_factor, post_norm_max_condition
    )

    base_path = Path(base_dir)
    edited_path = Path(edited_dir)
    if not base_path.is_dir():
        raise ValueError(f"base directory does not exist or is not a directory: {base_path}")
    if not edited_path.is_dir():
        raise ValueError(f"edited directory does not exist or is not a directory: {edited_path}")

    base_map, _, base_pickled = shard_map(base_path)
    edited_map, _, edited_pickled = shard_map(edited_path)
    if not base_map:
        raise ValueError(
            f"base directory {base_path} contains no readable safetensors checkpoint"
            + (f" (found pickled files: {base_pickled})" if base_pickled else "")
        )
    if not edited_map:
        raise ValueError(
            f"edited directory {edited_path} contains no readable safetensors checkpoint"
            + (f" (found pickled files: {edited_pickled})" if edited_pickled else "")
        )

    config = _load_config_json(base_path) or _load_config_json(edited_path)
    model_types = model_types_of(config) if config is not None else []
    model_type = model_types[0] if model_types else None
    postnorm_type = next((t for t in model_types if t in POSTNORM_ARCHS), None)
    input_norm_arch = next((t for t in model_types if t in ATTENTION_INPUT_NORMS), None)
    base_names_set = set(base_map.keys())
    gain_cache: dict[tuple[str, str], torch.Tensor] = {}

    def _load_postnorm_gamma(tensor_name: str, tensor_kind: str) -> torch.Tensor | None:
        if postnorm_type is None or post_norm_mode == "none" or tensor_kind not in ("attn", "mlp"):
            return None
        if _layer_path_of(tensor_name) is None:
            return None
        g_name = gain_name(tensor_name, base_names_set, tensor_kind, model_type=postnorm_type)
        if g_name is None or g_name not in base_map:
            return None
        cache_key = (postnorm_type, g_name)
        if cache_key not in gain_cache:
            with safe_open(base_path / base_map[g_name], framework="pt", device="cpu") as gf:
                raw_g = gf.get_tensor(g_name).detach().cpu()
            gain_cache[cache_key] = norm_gain(raw_g, postnorm_type).detach().cpu().to(dtype=torch.float64)
        return gain_cache[cache_key]

    def _load_input_gain(tensor_name: str) -> torch.Tensor | None:
        if input_gain_mode == "ignore" or input_norm_arch is None:
            return None
        if ATTENTION_INPUT_NORM_FORMS.get(input_norm_arch) != "rmsnorm":
            return None
        layer_path = _layer_path_of(tensor_name)
        if layer_path is None:
            return None
        norm_attr, _, state = input_norm_name(input_norm_arch, layer_path, base_names_set)
        if state != "held" or not norm_attr:
            return None
        g_name = f"{layer_path}.{norm_attr}.weight"
        if g_name not in base_map:
            return None
        cache_key = (input_norm_arch, g_name)
        if cache_key not in gain_cache:
            with safe_open(base_path / base_map[g_name], framework="pt", device="cpu") as gf:
                raw_g = gf.get_tensor(g_name).detach().cpu()
            gain_cache[cache_key] = norm_gain(raw_g, input_norm_arch).detach().cpu().to(dtype=torch.float64)
        return gain_cache[cache_key]
    expert_count, expert_count_named_by = expert_count_from(config) if config is not None else (None, None)
    hidden_size, _ = hidden_size_from(config) if config is not None else (None, None)
    num_layers, _ = layer_count_from(config) if config is not None else (None, None)
    fused_side, fused_side_named_by = fused_output_side(model_types)

    layer_weights: list[float] | None = None
    kernel_name: str | None = None
    k_cfg: dict[str, Any] = dict(kernel_config) if isinstance(kernel_config, Mapping) else {}
    if isinstance(kernel, Mapping):
        k_cfg = {**dict(kernel), **k_cfg}
        kernel_name = str(kernel.get("kernel")) if kernel.get("kernel") is not None else None
    elif kernel is not None:
        kernel_name = str(kernel)
    if kernel_name and kernel_name != "uniform" and num_layers:
        try:
            layer_weights = [float(x) for x in kernel_weights(int(num_layers), k_cfg, kernel=kernel_name)]
        except (ValueError, KeyError, TypeError):
            layer_weights = None

    ref_edited_path: Path | None = Path(reference_edited_dir) if reference_edited_dir is not None else None
    ref_edited_map: dict[str, str] = {}
    if ref_edited_path is not None and ref_edited_path.is_dir():
        ref_edited_map, _, _ = shard_map(ref_edited_path)

    effective_max_k = (
        int(max_k)
        if max_k is not None
        else max(DEFAULT_MAX_K, int(expected_rank) * 2 if expected_rank is not None else DEFAULT_MAX_K)
    )

    prefix = decoder_prefix(base_map.keys())
    target_names: list[tuple[str, str]] = []
    non_target_names: list[str] = []
    for name in sorted(base_map):
        if prefix is not None and decoder_layer_of(name, prefix) is None:
            continue
        kind = _is_target_weight_tensor(
            name, moe_experts=moe_experts, edit_targets=edit_targets, model_type=model_type
        )
        if kind is not None:
            target_names.append((name, kind))
        elif scan_non_target_changes and name in edited_map:
            non_target_names.append(name)

    # Group by (base_shard, edited_shard, ref_edited_shard) to avoid reopening the same shard repeatedly
    # while still loading only ONE tensor pair/triple at a time via safe_open.get_tensor().
    grouped: dict[tuple[str, str | None, str | None], list[tuple[str, str]]] = {}
    for name, kind in target_names:
        key = (base_map[name], edited_map.get(name), ref_edited_map.get(name) if ref_edited_map else None)
        grouped.setdefault(key, []).append((name, kind))

    matrices: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    base_dtypes_seen: set[str] = set()
    edited_dtypes_seen: set[str] = set()
    base_shards_read: set[str] = set()
    edited_shards_read: set[str] = set()
    ref_edited_shards_read: set[str] = set()

    for (b_shard, e_shard, r_shard), items in sorted(
        grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2] or "")
    ):
        if e_shard is None:
            for name, kind in items:
                skipped.append({"name": name, "component": kind, "reason": "missing_in_edited"})
            continue
        base_shards_read.add(b_shard)
        edited_shards_read.add(e_shard)
        if ref_edited_path is not None and r_shard is not None:
            ref_edited_shards_read.add(r_shard)

        rf_ctx = (
            safe_open(ref_edited_path / r_shard, framework="pt", device="cpu")
            if (ref_edited_path is not None and r_shard is not None)
            else None
        )
        with (
            safe_open(base_path / b_shard, framework="pt", device="cpu") as bf,
            safe_open(edited_path / e_shard, framework="pt", device="cpu") as ef,
        ):
            rf = rf_ctx.__enter__() if rf_ctx is not None else None
            try:
                for name, kind in items:
                    w_base = bf.get_tensor(name)
                    w_edited = ef.get_tensor(name)
                    w_ref = rf.get_tensor(name) if rf is not None else None
                    try:
                        if w_base.shape != w_edited.shape:
                            skipped.append(
                                {
                                    "name": name,
                                    "component": kind,
                                    "reason": "shape_mismatch",
                                    "base_shape": list(w_base.shape),
                                    "edited_shape": list(w_edited.shape),
                                }
                            )
                            continue

                        expert_kind = classify_expert(name) if kind == "mlp" else "attn"
                        layer = (
                            decoder_layer_of(name, prefix)
                            if prefix is not None
                            else None
                        )
                        if layer is None:
                            layer = _layer_index(name)

                        eval_side = "in" if kind == "attn_in" else "out"
                        if eval_side == "in":
                            gamma_vec = _load_input_gain(name)
                            if gamma_vec is not None and (w_base.dim() != 2 or int(gamma_vec.numel()) != int(w_base.shape[1])):
                                gamma_vec = None
                            delta_metric_vec = gamma_vec
                        else:
                            gamma_vec = _load_postnorm_gamma(name, kind)
                            _, delta_metric_vec = (
                                _post_norm_metric_diagonals(
                                    gamma_vec,
                                    post_norm_mode=post_norm_mode,
                                    post_norm_ridge_factor=post_norm_ridge_factor,
                                    post_norm_max_condition=post_norm_max_condition,
                                )
                                if gamma_vec is not None
                                else (None, None)
                            )

                        if w_base.dim() == 2:
                            rec = compute_matrix_projection_residual(
                                w_base,
                                w_edited,
                                max_k=effective_max_k,
                                exact_svd_threshold=exact_svd_threshold,
                                gamma=gamma_vec,
                                side=eval_side,
                                post_norm_mode=post_norm_mode,
                                post_norm_ridge_factor=post_norm_ridge_factor,
                                post_norm_max_condition=post_norm_max_condition,
                            )
                            if w_ref is not None and w_ref.shape == w_edited.shape:
                                heal_diff = (
                                    w_edited.detach().cpu().to(dtype=torch.float64)
                                    - w_ref.detach().cpu().to(dtype=torch.float64)
                                )
                                if eval_side == "in":
                                    heal_diff = heal_diff.T.contiguous()
                                if delta_metric_vec is not None and int(delta_metric_vec.numel()) == int(heal_diff.shape[0]):
                                    heal_diff = heal_diff * delta_metric_vec.unsqueeze(1)
                                rec["heal_update_norm"] = float(torch.linalg.norm(heal_diff, ord="fro").item())
                            base_dtypes_seen.add(rec["base_dtype"])
                            edited_dtypes_seen.add(rec["edited_dtype"])
                            rec.update(
                                {
                                    "name": name,
                                    "component": kind,
                                    "expert_kind": expert_kind,
                                    "layer": layer,
                                    "fused": False,
                                    "expert_index": None,
                                }
                            )
                            matrices.append(rec)
                        elif w_base.dim() == 3:
                            # Fused MoE expert tensor: slice and evaluate per expert.
                            if expert_count is not None:
                                axis, axis_note = expert_axis(
                                    w_base,
                                    expert_count,
                                    expert_count_named_by or "config.json",
                                )
                                if axis is None:
                                    skipped.append(
                                        {
                                            "name": name,
                                            "component": kind,
                                            "reason": f"unreadable_expert_axis: {axis_note['read_as']}",
                                            "shape": list(w_base.shape),
                                        }
                                    )
                                    continue
                                axis_source = axis_note.get("named_by", "config.json")
                            else:
                                axis = 0
                                axis_source = "default_axis_0_no_config"

                            slice_shape = [int(s) for i, s in enumerate(w_base.shape) if i != axis]
                            if hidden_size is not None:
                                mismatch = fused_slice_output_mismatch(slice_shape, hidden_size, fused_side)
                                if mismatch is not None:
                                    skipped.append(
                                        {
                                            "name": name,
                                            "component": kind,
                                            "reason": f"fused_output_mismatch: {mismatch}",
                                            "shape": list(w_base.shape),
                                        }
                                    )
                                    continue

                            n_experts = int(w_base.shape[axis])
                            for e_idx in range(n_experts):
                                wb_slice = torch.select(w_base, axis, e_idx)
                                we_slice = torch.select(w_edited, axis, e_idx)
                                wr_slice = (
                                    torch.select(w_ref, axis, e_idx)
                                    if (w_ref is not None and w_ref.shape == w_edited.shape)
                                    else None
                                )
                                if fused_side == "last":
                                    wb_slice = wb_slice.T.contiguous()
                                    we_slice = we_slice.T.contiguous()
                                    if wr_slice is not None:
                                        wr_slice = wr_slice.T.contiguous()
                                rec = compute_matrix_projection_residual(
                                    wb_slice,
                                    we_slice,
                                    max_k=effective_max_k,
                                    exact_svd_threshold=exact_svd_threshold,
                                    gamma=gamma_vec,
                                    side="out",
                                    post_norm_mode=post_norm_mode,
                                    post_norm_ridge_factor=post_norm_ridge_factor,
                                    post_norm_max_condition=post_norm_max_condition,
                                )
                                if wr_slice is not None:
                                    heal_diff = (
                                        we_slice.detach().cpu().to(dtype=torch.float64)
                                        - wr_slice.detach().cpu().to(dtype=torch.float64)
                                    )
                                    if delta_metric_vec is not None and int(delta_metric_vec.numel()) == int(heal_diff.shape[0]):
                                        heal_diff = heal_diff * delta_metric_vec.unsqueeze(1)
                                    rec["heal_update_norm"] = float(torch.linalg.norm(heal_diff, ord="fro").item())
                                base_dtypes_seen.add(rec["base_dtype"])
                                edited_dtypes_seen.add(rec["edited_dtype"])
                                rec.update(
                                    {
                                        "name": f"{name}[expert={e_idx}]",
                                        "parent_tensor": name,
                                        "component": kind,
                                        "expert_kind": expert_kind,
                                        "layer": layer,
                                        "fused": True,
                                        "expert_index": e_idx,
                                        "expert_axis": axis,
                                        "expert_axis_source": axis_source,
                                        "output_side": fused_side,
                                        "output_side_named_by": fused_side_named_by,
                                    }
                                )
                                matrices.append(rec)
                        else:
                            skipped.append(
                                {
                                    "name": name,
                                    "component": kind,
                                    "reason": f"unsupported_ndim_{w_base.dim()}",
                                    "shape": list(w_base.shape),
                                }
                            )
                    finally:
                        del w_base, w_edited, w_ref
            finally:
                if rf_ctx is not None:
                    rf_ctx.__exit__(None, None, None)

    all_dtypes = sorted(base_dtypes_seen | edited_dtypes_seen)
    eff_dtype = coarsest_dtype(all_dtypes) if all_dtypes else "unknown"
    rounding = dtype_rounding_info(eff_dtype)
    thresholds_by_dtype: dict[str, float] = {}
    if threshold is not None:
        eff_threshold = float(threshold)
        threshold_source = "explicit"
    else:
        eff_threshold = float(rounding["default_threshold"])
        threshold_source = f"dtype_default({eff_dtype})"

    # Evaluate pass/flag and rank/alpha consistency per matrix
    modified_r_hats: list[float] = []
    attn_r_hats: list[float] = []
    attn_in_r_hats: list[float] = []
    mlp_r_hats: list[float] = []
    routed_r_hats: list[float] = []
    flagged_matrices: list[str] = []
    rank_matches = 0
    rank_mismatches = 0
    rank_mismatched_names: list[str] = []
    alpha_matches = 0
    alpha_mismatches = 0
    alpha_mismatched_names: list[str] = []
    unchanged_count = 0

    for rec in matrices:
        pair_dtype = coarsest_dtype([rec["base_dtype"], rec["edited_dtype"]])
        pair_threshold = (
            float(threshold)
            if threshold is not None
            else float(dtype_rounding_info(pair_dtype)["default_threshold"])
        )
        thresholds_by_dtype[pair_dtype] = pair_threshold
        rec["effective_dtype"] = pair_dtype
        rec["threshold"] = pair_threshold

        if not rec["modified"]:
            unchanged_count += 1
            rec["flagged"] = False
            rec["flag_reasons"] = []
            rec["residual_ok"] = None
            rec["rank_ok"] = None
            rec["alpha_ok"] = None
            rec["expected_alpha"] = None
            continue

        r_hat = float(rec["r_hat"])
        k_hat = int(rec["k_hat"])
        alpha_hat = float(rec["alpha_hat"])
        modified_r_hats.append(r_hat)
        if rec["component"] in ("attn", "attn_in"):
            attn_r_hats.append(r_hat)
            if rec["component"] == "attn_in":
                attn_in_r_hats.append(r_hat)
        else:
            mlp_r_hats.append(r_hat)
            if rec.get("expert_kind") == "routed":
                routed_r_hats.append(r_hat)

        reasons: list[str] = []
        residual_ok = r_hat <= pair_threshold
        if not residual_ok:
            reasons.append(f"r_hat={r_hat:.4f}>{pair_threshold:.4g}({pair_dtype})")

        if expected_op == "removal" and alpha_hat < 0.0:
            reasons.append(f"sign_mismatch(alpha_hat={alpha_hat:.4f}<0)")
        elif expected_op == "addition" and alpha_hat > 0.0:
            reasons.append(f"sign_mismatch(alpha_hat={alpha_hat:.4f}>0)")

        rank_ok: bool | None = None
        if expected_rank is not None:
            rank_ok = k_hat == int(expected_rank)
            if rank_ok:
                rank_matches += 1
            else:
                rank_mismatches += 1
                rank_mismatched_names.append(rec["name"])

        exp_alpha = _expected_alpha_for_entry(
            rec["component"],
            rec["layer"],
            expected_alpha_attn=expected_alpha_attn,
            expected_alpha_mlp=expected_alpha_mlp,
            expected_alpha_in=expected_alpha_in,
            expected_op=expected_op,
            layer_weights=layer_weights,
        )
        alpha_ok: bool | None = None
        if exp_alpha is not None:
            tol = max(float(alpha_tol), float(alpha_tol) * abs(exp_alpha))
            alpha_ok = abs(alpha_hat - exp_alpha) <= tol
            if alpha_ok:
                alpha_matches += 1
            else:
                alpha_mismatches += 1
                alpha_mismatched_names.append(rec["name"])

        flagged = bool(reasons)
        if flagged:
            flagged_matrices.append(rec["name"])

        rec["flagged"] = flagged
        rec["flag_reasons"] = reasons
        rec["residual_ok"] = residual_ok
        rec["rank_ok"] = rank_ok
        rec["alpha_ok"] = alpha_ok
        rec["expected_alpha"] = exp_alpha

    dist_all = summarize_distribution(modified_r_hats)
    dist_attn = summarize_distribution(attn_r_hats)
    dist_attn_in = summarize_distribution(attn_in_r_hats)
    dist_mlp = summarize_distribution(mlp_r_hats)
    dist_routed = summarize_distribution(routed_r_hats)

    rank_total = rank_matches + rank_mismatches
    alpha_total = alpha_matches + alpha_mismatches

    if threshold is None and len(thresholds_by_dtype) > 1:
        threshold_source = "per_matrix_dtype_default"

    base_shard_hashes = {
        shard: _hash_file_sha256(base_path / shard) for shard in sorted(base_shards_read)
    }
    edited_shard_hashes = {
        shard: _hash_file_sha256(edited_path / shard) for shard in sorted(edited_shards_read)
    }
    ref_edited_shard_hashes = (
        {shard: _hash_file_sha256(ref_edited_path / shard) for shard in sorted(ref_edited_shards_read)}
        if ref_edited_path is not None
        else None
    )

    # Scan non-target decoder tensors (e.g. q_proj, v_proj, router gates from train_lora / train_router_kd)
    # so out-of-scope weight updates are reported explicitly rather than silently appearing as zero change (#1282).
    non_target_modified_tensors: list[dict[str, Any]] = []
    non_target_norm_sq = 0.0
    non_target_heal_norm_sq = 0.0
    non_target_heal_measured = False
    if scan_non_target_changes and non_target_names:
        nt_grouped: dict[tuple[str, str, str | None], list[str]] = {}
        for name in non_target_names:
            nt_key = (base_map[name], edited_map[name], ref_edited_map.get(name) if ref_edited_map else None)
            nt_grouped.setdefault(nt_key, []).append(name)
        for (b_shard, e_shard, r_shard), names in sorted(
            nt_grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "")
        ):
            rf_ctx = (
                safe_open(ref_edited_path / r_shard, framework="pt", device="cpu")
                if (ref_edited_path is not None and r_shard is not None)
                else None
            )
            with (
                safe_open(base_path / b_shard, framework="pt", device="cpu") as bf,
                safe_open(edited_path / e_shard, framework="pt", device="cpu") as ef,
            ):
                rf = rf_ctx.__enter__() if rf_ctx is not None else None
                try:
                    for name in names:
                        w_base = bf.get_tensor(name)
                        w_edited = ef.get_tensor(name)
                        w_ref = rf.get_tensor(name) if rf is not None else None
                        try:
                            base_changed = w_base.shape != w_edited.shape or not torch.equal(w_base, w_edited)
                            heal_changed = (
                                w_ref is not None
                                and (w_ref.shape != w_edited.shape or not torch.equal(w_ref, w_edited))
                            )
                            if not base_changed and not heal_changed:
                                continue
                            delta_norm: float | None = None
                            if w_base.shape == w_edited.shape and w_base.is_floating_point() and w_edited.is_floating_point():
                                diff = (
                                    w_edited.detach().cpu().to(dtype=torch.float64)
                                    - w_base.detach().cpu().to(dtype=torch.float64)
                                )
                                delta_norm = float(torch.linalg.norm(diff.reshape(-1)).item())
                                non_target_norm_sq += delta_norm * delta_norm
                            heal_norm: float | None = None
                            if (
                                w_ref is not None
                                and w_ref.shape == w_edited.shape
                                and w_ref.is_floating_point()
                                and w_edited.is_floating_point()
                            ):
                                hdiff = (
                                    w_edited.detach().cpu().to(dtype=torch.float64)
                                    - w_ref.detach().cpu().to(dtype=torch.float64)
                                )
                                heal_norm = float(torch.linalg.norm(hdiff.reshape(-1)).item())
                                non_target_heal_norm_sq += heal_norm * heal_norm
                                non_target_heal_measured = True
                            layer = decoder_layer_of(name, prefix) if prefix is not None else None
                            if layer is None:
                                layer = _layer_index(name)
                            non_target_modified_tensors.append(
                                {
                                    "name": name,
                                    "layer": layer,
                                    "shape": list(w_edited.shape),
                                    "delta_norm": delta_norm,
                                    "heal_update_norm": heal_norm,
                                }
                            )
                        finally:
                            del w_base, w_edited, w_ref
                finally:
                    if rf_ctx is not None:
                        rf_ctx.__exit__(None, None, None)

    non_target_update_norm = math.sqrt(non_target_norm_sq)
    non_target_heal_update_norm = math.sqrt(non_target_heal_norm_sq) if non_target_heal_measured else None

    return {
        "schema_version": 1,
        "stage": stage,
        "base_dir": str(base_path.resolve()),
        "edited_dir": str(edited_path.resolve()),
        "base_shard_hashes": base_shard_hashes,
        "edited_shard_hashes": edited_shard_hashes,
        "reference_edited_dir": str(ref_edited_path.resolve()) if ref_edited_path is not None else None,
        "reference_edited_shard_hashes": ref_edited_shard_hashes,
        "max_k": effective_max_k,
        "moe_experts": moe_experts,
        "edit_targets": edit_targets,
        "input_gain_mode": input_gain_mode,
        "post_norm_mode": post_norm_mode,
        "post_norm_ridge_factor": post_norm_ridge_factor if post_norm_mode == "ridge" else None,
        "post_norm_max_condition": post_norm_max_condition,
        "measured_dtypes": {
            "base": sorted(base_dtypes_seen),
            "edited": sorted(edited_dtypes_seen),
            "effective_dtype": eff_dtype,
            "unit_roundoff": rounding["unit_roundoff"],
        },
        "threshold": eff_threshold,
        "thresholds_by_dtype": thresholds_by_dtype,
        "threshold_source": threshold_source,
        "summary": {
            "total_matrices": len(matrices),
            "modified_matrices": len(modified_r_hats),
            "unchanged_matrices": unchanged_count,
            "skipped_tensors": len(skipped),
            "flagged_count": len(flagged_matrices),
            "non_target_modified_count": len(non_target_modified_tensors),
            "non_target_update_norm": non_target_update_norm,
            "passed": len(flagged_matrices) == 0 and len(modified_r_hats) > 0 and len(skipped) == 0,
            "median_r_hat": dist_all["median"],
            "distribution": dist_all,
            "by_component": {
                "attn": dist_attn,
                "attn_in": dist_attn_in,
                "mlp": dist_mlp,
                "routed_experts": dist_routed,
            },
        },
        "non_target_modified_tensors": non_target_modified_tensors,
        "non_target_update_norm": non_target_update_norm,
        "non_target_heal_update_norm": non_target_heal_update_norm,
        "consistency": {
            "expected_op": expected_op,
            "expected_rank": expected_rank,
            "rank_match_count": rank_matches,
            "rank_mismatch_count": rank_mismatches,
            "rank_match_rate": (rank_matches / rank_total) if rank_total > 0 else None,
            "rank_mismatched_matrices": rank_mismatched_names,
            "expected_alpha_attn": expected_alpha_attn,
            "expected_alpha_mlp": expected_alpha_mlp,
            "expected_alpha_in": expected_alpha_in,
            "kernel": kernel_name,
            "alpha_tol": float(alpha_tol),
            "alpha_match_count": alpha_matches,
            "alpha_mismatch_count": alpha_mismatches,
            "alpha_match_rate": (alpha_matches / alpha_total) if alpha_total > 0 else None,
            "alpha_mismatched_matrices": alpha_mismatched_names,
        },
        "flagged_matrices": flagged_matrices,
        "skipped": skipped,
        "matrices": matrices,
    }


def compare_projection_residuals(
    post_edit: Mapping[str, Any],
    post_heal: Mapping[str, Any],
    *,
    norm_ratio_warning: float = HEAL_DETECTION_NORM_RATIO,
) -> dict[str, Any]:
    """Compare post-edit and post-heal projection residual records side by side (issue #931).

    Tracks how median ``r_hat`` shifts after LoRA healing/merging, which matrices become
    newly flagged, and which matrices have ``||W_heal - W_edit||_F / ||W_edit - W_base||_F``
    exceeding the ~3x detectability threshold (arXiv 2612.02704).
    """
    edit_base = post_edit.get("base_dir")
    heal_base = post_heal.get("base_dir")
    if edit_base and heal_base and Path(str(edit_base)).resolve() != Path(str(heal_base)).resolve():
        raise ValueError(
            f"cannot compare projection residuals measured against different base checkpoints: "
            f"{edit_base!r} vs {heal_base!r}"
        )
    edit_base_hashes = post_edit.get("base_shard_hashes")
    heal_base_hashes = post_heal.get("base_shard_hashes")
    if (
        isinstance(edit_base_hashes, Mapping)
        and isinstance(heal_base_hashes, Mapping)
        and edit_base_hashes
        and heal_base_hashes
    ):
        shared_shards = set(edit_base_hashes) & set(heal_base_hashes)
        if any(edit_base_hashes[s] != heal_base_hashes[s] for s in shared_shards):
            raise ValueError(
                "cannot compare projection residuals: base checkpoint shard hashes differ between the two measurements"
            )

    edit_summary = post_edit.get("summary") or {}
    heal_summary = post_heal.get("summary") or {}

    edit_median = edit_summary.get("median_r_hat")
    heal_median = heal_summary.get("median_r_hat")
    delta_median = (
        float(heal_median) - float(edit_median)
        if edit_median is not None and heal_median is not None
        else None
    )

    edit_by_name = {m["name"]: m for m in (post_edit.get("matrices") or []) if "name" in m}
    heal_by_name = {m["name"]: m for m in (post_heal.get("matrices") or []) if "name" in m}
    shared_names = sorted(set(edit_by_name) & set(heal_by_name))

    edit_flagged = set(post_edit.get("flagged_matrices") or [])
    heal_flagged = set(post_heal.get("flagged_matrices") or [])
    newly_flagged = sorted(heal_flagged - edit_flagged)
    resolved_flagged = sorted(edit_flagged - heal_flagged)

    # Verify that heal_update_norm (if recorded on post_heal) was measured against the same post_edit checkpoint.
    ref_matches_edit = True
    heal_ref_dir = post_heal.get("reference_edited_dir")
    edit_dir = post_edit.get("edited_dir")
    if heal_ref_dir and edit_dir and Path(str(heal_ref_dir)).resolve() != Path(str(edit_dir)).resolve():
        ref_matches_edit = False
    heal_ref_hashes = post_heal.get("reference_edited_shard_hashes")
    edit_hashes = post_edit.get("edited_shard_hashes")
    if (
        ref_matches_edit
        and isinstance(heal_ref_hashes, Mapping)
        and isinstance(edit_hashes, Mapping)
        and heal_ref_hashes
        and edit_hashes
    ):
        shared_ref_shards = set(heal_ref_hashes) & set(edit_hashes)
        if not shared_ref_shards or any(heal_ref_hashes[s] != edit_hashes[s] for s in shared_ref_shards):
            ref_matches_edit = False

    per_matrix: list[dict[str, Any]] = []
    norm_ratios: list[float] = []
    exceeded_norm_ratio_matrices: list[str] = []

    for name in shared_names:
        em = edit_by_name[name]
        hm = heal_by_name[name]
        r_e = em.get("r_hat")
        r_h = hm.get("r_hat")
        d_r = (float(r_h) - float(r_e)) if r_e is not None and r_h is not None else None
        dn_e = float(em.get("delta_norm") or 0.0)
        dn_h = float(hm.get("delta_norm") or 0.0)
        heal_update_norm = hm.get("heal_update_norm") if ref_matches_edit else None
        total_delta_ratio = (dn_h / dn_e) if dn_e > 0.0 else None
        if heal_update_norm is not None and dn_e > 0.0:
            ratio = float(heal_update_norm) / dn_e
            ratio_source = "exact_heal_update"
        else:
            ratio = None
            ratio_source = "unavailable_without_reference_edit_weights"
        exceeded = ratio is not None and ratio > norm_ratio_warning
        if ratio is not None:
            norm_ratios.append(ratio)
        if exceeded:
            exceeded_norm_ratio_matrices.append(name)
        per_matrix.append(
            {
                "name": name,
                "component": hm.get("component") or em.get("component"),
                "r_hat_edit": r_e,
                "r_hat_heal": r_h,
                "delta_r_hat": d_r,
                "k_hat_edit": em.get("k_hat"),
                "k_hat_heal": hm.get("k_hat"),
                "alpha_hat_edit": em.get("alpha_hat"),
                "alpha_hat_heal": hm.get("alpha_hat"),
                "delta_norm_edit": dn_e,
                "delta_norm_heal": dn_h,
                "heal_update_norm": float(heal_update_norm) if heal_update_norm is not None else None,
                "total_delta_norm_ratio": total_delta_ratio,
                "heal_to_edit_norm_ratio": ratio,
                "norm_ratio_source": ratio_source,
                "exceeds_detectability_ratio": exceeded,
                "flagged_edit": bool(em.get("flagged")),
                "flagged_heal": bool(hm.get("flagged")),
            }
        )

    edit_non_target = {
        m["name"]: m
        for m in (post_edit.get("non_target_modified_tensors") or [])
        if isinstance(m, Mapping) and "name" in m
    }
    heal_non_target = {
        m["name"]: m
        for m in (post_heal.get("non_target_modified_tensors") or [])
        if isinstance(m, Mapping) and "name" in m
    }
    non_target_changed: list[dict[str, Any]] = []
    nt_norm_sq = 0.0
    for name in sorted(heal_non_target):
        hm = heal_non_target[name]
        em = edit_non_target.get(name)
        heal_upd = hm.get("heal_update_norm") if ref_matches_edit else None
        is_new_or_changed = (
            em is None
            or (heal_upd is not None and float(heal_upd) > 0.0)
            or (hm.get("delta_norm") != em.get("delta_norm"))
        )
        if not is_new_or_changed:
            continue
        effective_norm = float(heal_upd) if heal_upd is not None else float(hm.get("delta_norm") or 0.0)
        nt_norm_sq += effective_norm * effective_norm
        non_target_changed.append(
            {
                "name": name,
                "layer": hm.get("layer"),
                "delta_norm_edit": em.get("delta_norm") if em is not None else 0.0,
                "delta_norm_heal": hm.get("delta_norm"),
                "heal_update_norm": float(heal_upd) if heal_upd is not None else None,
            }
        )
    non_target_update_norm = math.sqrt(nt_norm_sq)

    return {
        "edit_stage": post_edit.get("stage", "edit"),
        "heal_stage": post_heal.get("stage", "heal"),
        "edit_targets": post_heal.get("edit_targets", post_edit.get("edit_targets", "out")),
        "edit_median_r_hat": edit_median,
        "heal_median_r_hat": heal_median,
        "delta_median_r_hat": delta_median,
        "edit_flagged_count": len(edit_flagged),
        "heal_flagged_count": len(heal_flagged),
        "newly_flagged_matrices": newly_flagged,
        "resolved_flagged_matrices": resolved_flagged,
        "norm_ratio_warning_threshold": norm_ratio_warning,
        "norm_ratio_measured_count": len(norm_ratios),
        "norm_ratio_unavailable_count": len(shared_names) - len(norm_ratios),
        "norm_ratio_distribution": summarize_distribution(norm_ratios),
        "exceeded_detectability_ratio_count": len(exceeded_norm_ratio_matrices) if norm_ratios else None,
        "exceeded_detectability_ratio_matrices": exceeded_norm_ratio_matrices if norm_ratios else None,
        "shared_matrices": len(shared_names),
        "non_target_modified_count": len(non_target_changed),
        "non_target_update_norm": non_target_update_norm,
        "non_target_modified_tensors": non_target_changed,
        "per_matrix": per_matrix,
    }
