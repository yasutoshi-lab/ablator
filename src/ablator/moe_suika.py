"""MoE-Suika draft-conditioned lossless BF16 expert compression for Phase 4 evaluation & serving (issue #1416).

Implements MoE-Suika (Peirui Liu et al., 2026, arXiv:2612.32217):

1. **Strict Frozen Post-Edit Evaluation / Serving Boundary & Dual Memory Guards**:
   MoE-Suika is strictly restricted to frozen post-edit Phase 4 evaluation and serving (``phase="phase4"`` /
   ``stage="frozen_eval"`` — distinct from ``ablator edit``'s internal checkpoint phase ``"4"``, which writes final
   weight edits and is explicitly rejected). Activation during Phase 3 editing/search or on mutable weights is
   refused with :class:`MoESuikaPhaseBoundaryError` documenting all four structural barriers:
     (1) Unedited W4 draft drift after refusal ablation inflates residuals and degrades compression;
     (2) Post-hoc low-rank projection on GPU is non-associative with merged BF16 rounding;
     (3) ``gate_up_proj`` nonlinearity (SwiGLU) prevents linear folding of low-rank deltas;
     (4) Resident W4 draft (~18.4 GiB for a 30B-class MoE including trunk) competes with Phase 3 search VRAM.
   Auto-activation is gated by BOTH :func:`check_moe_suika_vram_budget` (using free+cached VRAM per execution
   device) AND :func:`check_moe_suika_host_ram_budget` (using ``min(MemAvailable, cgroup remaining)``), falling back
   cleanly to ``standard_bf16_offload`` whenever either budget is exceeded.

2. **Scale-Anchored Lossless BF16 Residual Decomposition (Eq.1-3) & Storage Permutations ``pi(i)``**:
   Operates directly on raw 16-bit BF16 bit views (``uint16``) without lossy float32 roundtrips, guaranteeing
   100% 16-bit bit-exact reconstruction across all 65,536 BF16 bit patterns (including ``+0.0``, ``-0.0``, all
   subnormals, ``+Inf``, ``-Inf``, and signaling/quiet NaNs with arbitrary mantissa payloads).
   Provides explicit bijective storage permutations ``pi(i)`` for:
     - ``gguf_q4_0_g32``: group-32 split-half nibble layout matching llama.cpp ``block_q4_0`` nibble placement
       (logical ``0..15`` in low nibbles, ``16..31`` in high nibbles) with symmetric center-8 quantization;
     - ``marlin_g128``: built-in group-128 16x64 warp-tile + ``lop3`` ``[0, 2, 4, 6, 1, 3, 5, 7]`` bijective
       permutation (external upstream Marlin/vLLM checkpoints with custom repack orders pass their exact
       ``StoragePermutation`` via ``permutation=...`` in :meth:`W4Draft.from_external`,
       :func:`encode_bf16_residual`, and :func:`restore_bf16_u16`).
   Supports both serialized wire formats:
     - ``compact``: draft-conditioned multi-tier bit-packed residuals + 16-bit literal escape (~7.7-8.2 bpw);
     - ``parallel``: 1-byte/lane warp-ballot-friendly tiled residual stream + 16-bit literal escape (~9.1-9.4 bpw).

3. **Device-Resident W4 Draft & On-Device PyTorch Decoder (Compressed-Payload-Only H2D on CUDA)**:
   :class:`DeviceW4Draft` places packed 4-bit codes ``Q`` and scales ``S`` directly on the target execution device
   (CUDA VRAM on GPU hosts). On each cold expert miss, ONLY the compressed sidecar ``payload`` (pinned ``uint8`` on
   CUDA hosts) crosses PCIe H2D, and :func:`decode_bf16_payload_torch` reconstructs the exact 16-bit BF16 tensor
   directly on-device using deterministic IEEE-754 RNE anchor arithmetic bit-identical to the NumPy reference.

4. **Startup Probe ``R_io`` Auto-Selection (Eq.6-7), Sidecar+Draft Persistence, & Manifest Audit Recording**:
   Computes ``R_io = (1 - h0) * b_C / (B_PCIe * t_C)`` using the real execution decode backend, persists and
   reuses offline ``(sidecar, w4draft)`` artifacts with SHA-256 verification, and records measured H2D transfer
   bytes, throughput, and bitwise/token parity into ``manifest.yaml`` via ``ablator.manifest``.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import struct
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

SUPPORTED_LAYOUTS = ("marlin_g128", "gguf_q4_0_g32")
LAYOUT_GROUP_SIZES: dict[str, int] = {
    "marlin_g128": 128,
    "gguf_q4_0_g32": 32,
}
LAYOUT_DEFAULT_SCALE_DTYPE: dict[str, str] = {
    "marlin_g128": "bf16",
    "gguf_q4_0_g32": "fp16",
}
SUPPORTED_SCALE_DTYPES = ("bf16", "fp16")
SUPPORTED_FORMATS = ("compact", "parallel")

# Accepted frozen post-edit evaluation/serving stage names. Note: `ablator edit` internal checkpoint phase "4"
# (final edit application, edit/checkpoints.py) mutates weights and is explicitly NOT in this allow-list.
ALLOWED_PHASES = frozenset({"phase4", "phase4_eval", "phase4_serving", "frozen_eval", "frozen_serving"})
EXPLICITLY_FORBIDDEN_PHASES = frozenset(
    {"1", "2", "3", "3a", "3b", "3c", "4", "phase1", "phase2", "phase3", "phase3a", "phase3b", "phase3c", "edit_phase4"}
)

CENTER_QUANT_CODE = 8
CENTER_EXPONENT_OFFSET = 2  # 2^-2 * S = 0.25 * S anchor for q_i == 8 (center code)
PARALLEL_TILE_SIZE = 256  # 8 warps of 32 lanes each
WARP_SIZE = 32

DEFAULT_VRAM_HEADROOM_BYTES = 1024 * 1024 * 1024  # 1 GiB VRAM safety headroom
DEFAULT_HOST_RAM_HEADROOM_BYTES = 1024 * 1024 * 1024  # 1 GiB host RAM safety headroom
DEFAULT_R_IO_THRESHOLD = 1.0
DEFAULT_PCIE_GEN4_X16_BPS = 24.0 * (1024**3)  # ~24 GiB/s effective H2D bandwidth fallback on CPU-only hosts

SIDECAR_MAGIC = b"MOESUIKA"
SIDECAR_VERSION = 1
W4DRAFT_MAGIC = b"MOESW4DR"
W4DRAFT_VERSION = 1
_COMPACT_MAGIC = b"MSKC"
_PARALLEL_MAGIC = b"MSKP"
_PAYLOAD_VERSION = 1

# Marlin lop3 8-nibble interleave bijection on [0..7].
_MARLIN_LOP3_PERM = np.array([0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)

PHASE3_INCOMPATIBILITY_BARRIERS: tuple[dict[str, Any], ...] = (
    {
        "index": 1,
        "id": "unedited_w4_draft_drift",
        "title": "Unedited W4 draft drift after refusal ablation",
        "description": (
            "Editing BF16 expert weights during Phase 3 causes the unedited GPU-resident W4 draft (Q, S) to "
            "drift from the modified weights, inflating residual magnitudes and escape rates."
        ),
    },
    {
        "index": 2,
        "id": "post_hoc_projection_rounding_non_associativity",
        "title": "Post-hoc projection vs merged BF16 rounding non-associativity",
        "description": (
            "Adding a low-rank edit delta on GPU after reconstructing base BF16 weights is not bit-equivalent "
            "to merged BF16 weight rounding, breaking 16-bit lossless fidelity."
        ),
    },
    {
        "index": 3,
        "id": "gate_up_proj_nonlinearity",
        "title": "gate_up_proj SwiGLU nonlinearity",
        "description": (
            "Fused gate_up_proj outputs pass through nonlinear SiLU(gate) * up activation, preventing linear "
            "output-space folding of low-rank weight deltas."
        ),
    },
    {
        "index": 4,
        "id": "w4_draft_vram_occupancy",
        "title": "Resident W4 draft ~18.4 GiB VRAM occupancy",
        "description": (
            "Holding a GPU-resident W4 draft (~18.4 GiB including trunk on a 30B-class MoE) occupies VRAM "
            "required by Phase 3 search batches, activations, and undo buffers."
        ),
    },
)


class MoESuikaError(Exception):
    """Base error for MoE-Suika lossless BF16 offload operations (issue #1416)."""


class MoESuikaPhaseBoundaryError(MoESuikaError, RuntimeError):
    """Raised when MoE-Suika is requested or mutated outside frozen Phase 4 evaluation/serving (issue #1416).

    Inherits from ``RuntimeError`` (NOT ``ValueError``) so broad ``except ValueError:`` handlers during Phase 3
    search never silently swallow phase-boundary violations.
    """

    def __init__(self, message: str, *, phase: str, reason: str) -> None:
        super().__init__(message)
        self.phase = phase
        self.reason = reason
        self.barriers = PHASE3_INCOMPATIBILITY_BARRIERS


class MoESuikaIntegrityError(MoESuikaError, ValueError):
    """Raised when MoE-Suika sidecar/draft framing, draft binding, or SHA-256 bit-exactness fails (issue #1416)."""


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-negative integer, got {type(value).__name__} ({value!r})")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _validate_positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a positive finite number, got {type(value).__name__} ({value!r})")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return out


def _require_json_int(value: Any, field: str, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MoESuikaIntegrityError(
            f"Metadata field {field!r} in {context} must be an integer, got {type(value).__name__} ({value!r})"
        )
    return int(value)


def _format_barriers_summary() -> str:
    return "; ".join(f"({b['index']}) {b['title']}" for b in PHASE3_INCOMPATIBILITY_BARRIERS)


# ---------------------------------------------------------------------------
# 1. Strict Phase-4-Only Design Boundary & Dual VRAM / Host-RAM Budget Guards
# ---------------------------------------------------------------------------


def check_phase4_boundary(
    *,
    phase: str | None = None,
    stage: str | None = None,
    editing_active: bool = False,
    mutable_weights: bool = False,
    weights_frozen: bool = True,
    model: Any = None,
) -> dict[str, Any]:
    """Validate that MoE-Suika is strictly limited to frozen post-edit Phase 4 evaluation/serving (issue #1416).

    Accepts ``phase="phase4"`` (post-edit evaluation/serving per issue #1416) or explicit
    ``stage="frozen_eval"`` / ``"frozen_serving"``. Explicitly rejects ``ablator edit`` internal checkpoint phases
    (``"1"``, ``"2"``, ``"3a"``, ``"3b"``, ``"3c"``, ``"4"``, ``"edit_phase4"``) as well as ``"phase3"``.
    """
    raw_phase = stage if (phase is None and stage is not None) else phase
    norm_phase = str(raw_phase).strip().lower() if raw_phase is not None else ""
    reasons: list[str] = []

    if norm_phase not in ALLOWED_PHASES:
        if norm_phase in ("4", "edit_phase4"):
            reasons.append(
                f"phase={raw_phase!r} refers to ablator edit's internal final-edit stage (mutable weights); "
                "MoE-Suika requires post-edit frozen evaluation/serving ('phase4' / 'frozen_eval')"
            )
        elif norm_phase in EXPLICITLY_FORBIDDEN_PHASES:
            reasons.append(
                f"phase={raw_phase!r} is explicitly forbidden (mutable pre-evaluation/edit phase; "
                "MoE-Suika is restricted to frozen post-edit 'phase4' / 'frozen_eval')"
            )
        else:
            reasons.append(
                f"phase={raw_phase!r} is not allowed (MoE-Suika is restricted to frozen post-edit 'phase4' / "
                "'frozen_eval')"
            )
    if stage is not None and phase is not None:
        norm_stage = str(stage).strip().lower()
        if norm_stage not in ALLOWED_PHASES:
            reasons.append(f"stage={stage!r} is not allowed (expected one of {sorted(ALLOWED_PHASES)})")
    if bool(editing_active):
        reasons.append("editing_active=True (weight editing/search is active)")
    if bool(mutable_weights):
        reasons.append("mutable_weights=True (weights are not frozen)")
    if not bool(weights_frozen):
        reasons.append("weights_frozen=False (weights must be frozen before sidecar compression)")

    if model is not None:
        if bool(getattr(model, "training", False)):
            reasons.append("model.training=True (model must be in eval() mode)")
        if hasattr(model, "named_modules"):
            from .expert_offload import _is_routed_expert_candidate, _read

            for mname, mod in model.named_modules():
                if hasattr(mod, "_ablator_pinned"):
                    for pname, param in mod.named_parameters(recurse=False):
                        if bool(getattr(param, "requires_grad", False)):
                            reasons.append(
                                f"pinned expert parameter {mname}.{pname} has requires_grad=True (mutable)"
                            )
                            break
                elif getattr(mod, "_hf_hook", None) is not None and _is_routed_expert_candidate(mod):
                    # Accelerate/transformers offload hooks leave `meta` placeholder params at PyTorch's default
                    # requires_grad=True even in eval()-only inference loads (provenance.py); inspect the actual
                    # backing weights_map tensors and any non-meta parameters so trainable offloaded experts are
                    # rejected before pinning rather than silently frozen to requires_grad=False.
                    wmap = getattr(mod._hf_hook, "weights_map", None)
                    for pname, param in mod.named_parameters(recurse=False):
                        non_meta_grad = param.device.type != "meta" and bool(getattr(param, "requires_grad", False))
                        backing_grad = False
                        if wmap is not None:
                            try:
                                backing_t, _, _ = _read(wmap, pname)
                                backing_grad = bool(getattr(backing_t, "requires_grad", False))
                            except (KeyError, TypeError, AttributeError):
                                backing_grad = False
                        if non_meta_grad or backing_grad:
                            reasons.append(
                                f"offloaded expert parameter {mname}.{pname} has requires_grad=True (mutable)"
                            )
                            break

    allowed = len(reasons) == 0
    reason = None if allowed else "; ".join(reasons)
    return {
        "rule": "moe_suika_phase4_only_boundary_v1",
        "reference": "arXiv:2612.32217",
        "allowed": allowed,
        "phase": norm_phase,
        "editing_active": bool(editing_active),
        "mutable_weights": bool(mutable_weights),
        "weights_frozen": bool(weights_frozen),
        "reason": reason,
        "barriers": [dict(b) for b in PHASE3_INCOMPATIBILITY_BARRIERS],
    }


def require_phase4_boundary(
    *,
    phase: str | None = None,
    stage: str | None = None,
    editing_active: bool = False,
    mutable_weights: bool = False,
    weights_frozen: bool = True,
    model: Any = None,
) -> dict[str, Any]:
    """Enforce the frozen Phase-4-only boundary, raising :class:`MoESuikaPhaseBoundaryError` on any violation."""
    verdict = check_phase4_boundary(
        phase=phase,
        stage=stage,
        editing_active=editing_active,
        mutable_weights=mutable_weights,
        weights_frozen=weights_frozen,
        model=model,
    )
    if not verdict["allowed"]:
        raise MoESuikaPhaseBoundaryError(
            f"MoE-Suika lossless BF16 offload is strictly restricted to frozen Phase 4 evaluation/serving: "
            f"{verdict['reason']}. Phase 3 incompatibility barriers: {_format_barriers_summary()} (issue #1416).",
            phase=verdict["phase"],
            reason=str(verdict["reason"]),
        )
    return verdict


def estimate_w4_draft_bytes(
    numel: int,
    *,
    layout: str = "marlin_g128",
    group_size: int | None = None,
    scale_bytes: int = 2,
) -> int:
    """Estimate GPU-resident W4 draft byte footprint (packed 4-bit weights + per-group scales)."""
    n = _validate_non_negative_int(numel, "numel")
    s_bytes = _validate_non_negative_int(scale_bytes, "scale_bytes")
    if group_size is None:
        if layout not in LAYOUT_GROUP_SIZES:
            raise ValueError(f"Unsupported layout {layout!r}; expected one of {SUPPORTED_LAYOUTS}")
        gs = LAYOUT_GROUP_SIZES[layout]
    else:
        gs = _validate_non_negative_int(group_size, "group_size")
        if gs < 1:
            raise ValueError(f"group_size must be >= 1, got {gs}")
    if n == 0:
        return 0
    q_bytes = (n + 1) // 2
    num_groups = (n + gs - 1) // gs
    return int(q_bytes + num_groups * s_bytes)


def _read_cuda_free_and_cached_bytes(device: torch.device) -> tuple[int, int]:
    """Return ``(free_plus_cached_bytes, total_bytes)`` on a CUDA device."""
    free_b, total_b = torch.cuda.mem_get_info(device)
    cached_free = max(0, int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device)))
    return int(free_b + cached_free), int(total_b)


def check_moe_suika_vram_budget(
    *,
    w4_draft_bytes: int,
    total_vram_bytes: int | None = None,
    available_vram_bytes: int | None = None,
    trunk_bytes: int = 0,
    kv_cache_bytes: int | None = None,
    staging_bytes: int = 0,
    suika_workspace_bytes: int = 0,
    headroom_bytes: int = DEFAULT_VRAM_HEADROOM_BYTES,
    trunk_already_resident: bool = False,
    staging_already_allocated: bool = False,
    model: Any = None,
    batch_size: int = 1,
    max_seq_len: int = 16384,
    device: Any = 0,
    free_vram_fn: Any = None,
) -> dict[str, Any]:
    """Guard MoE-Suika auto-activation against host GPU VRAM budget (issue #1416).

    When querying a live CUDA device (or ``free_vram_fn``), checks against **free + cached-free VRAM** rather than
    raw total VRAM, excludes already-resident trunk / already-allocated staging buffers from the new-allocation
    requirement (avoiding double-counting), and accounts for MoE-Suika working memory (``suika_workspace_bytes``).
    Falls back cleanly to ``standard_bf16_offload`` whenever the required footprint exceeds available VRAM.
    """
    draft_b = _validate_non_negative_int(w4_draft_bytes, "w4_draft_bytes")
    trunk_b = _validate_non_negative_int(trunk_bytes, "trunk_bytes")
    stage_b = _validate_non_negative_int(staging_bytes, "staging_bytes")
    work_b = _validate_non_negative_int(suika_workspace_bytes, "suika_workspace_bytes")
    headroom_b = _validate_non_negative_int(headroom_bytes, "headroom_bytes")

    if kv_cache_bytes is None:
        if model is not None:
            from .expert_offload import estimate_kv_cache_bytes

            kv_b = int(estimate_kv_cache_bytes(model, batch_size=batch_size, max_seq_len=max_seq_len))
        else:
            kv_b = 0
    else:
        kv_b = _validate_non_negative_int(kv_cache_bytes, "kv_cache_bytes")

    budget_source: str
    budget_bytes: int | None = None
    eff_trunk_already_resident = bool(trunk_already_resident)
    eff_staging_already_allocated = bool(staging_already_allocated)

    if total_vram_bytes is not None and available_vram_bytes is not None:
        tot_b = _validate_non_negative_int(total_vram_bytes, "total_vram_bytes")
        avail_b = _validate_non_negative_int(available_vram_bytes, "available_vram_bytes")
        budget_bytes = min(tot_b, avail_b)
        budget_source = "explicit_min_total_and_available"
    elif available_vram_bytes is not None:
        budget_bytes = _validate_non_negative_int(available_vram_bytes, "available_vram_bytes")
        budget_source = "explicit_available_vram"
    elif total_vram_bytes is not None:
        budget_bytes = _validate_non_negative_int(total_vram_bytes, "total_vram_bytes")
        budget_source = "explicit_total_vram"
    elif free_vram_fn is not None:
        dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        budget_bytes = _validate_non_negative_int(free_vram_fn(dev), "free_vram_fn(device)")
        budget_source = f"free_vram_fn({dev})"
    elif torch.cuda.is_available():
        dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        if dev.type == "cuda":
            free_plus_cached, _ = _read_cuda_free_and_cached_bytes(dev)
            budget_bytes = int(free_plus_cached)
            budget_source = f"cuda_free_plus_cached_vram({dev})"
        else:
            budget_source = "non_cuda_device"
    else:
        budget_source = "cuda_unavailable"

    effective_trunk_b = 0 if eff_trunk_already_resident else trunk_b
    effective_stage_b = 0 if eff_staging_already_allocated else stage_b
    required_bytes = int(draft_b + effective_trunk_b + kv_b + effective_stage_b + work_b + headroom_b)
    breakdown = {
        "w4_draft_bytes": draft_b,
        "trunk_bytes": trunk_b,
        "effective_trunk_bytes": effective_trunk_b,
        "kv_cache_bytes": kv_b,
        "staging_bytes": stage_b,
        "effective_staging_bytes": effective_stage_b,
        "suika_workspace_bytes": work_b,
        "headroom_bytes": headroom_b,
    }

    if budget_bytes is None:
        return {
            "rule": "moe_suika_vram_budget_guard_v1",
            "fits": False,
            "allow_auto_enable": False,
            "recommended_mode": "standard_bf16_offload",
            "fallback_mode": "standard_bf16_offload",
            "budget_bytes": 0,
            "budget_source": budget_source,
            "required_bytes": required_bytes,
            "margin_bytes": -required_bytes,
            "breakdown": breakdown,
            "reason": (
                f"Unable to determine CUDA VRAM budget ({budget_source}); falling back to standard BF16 offload."
            ),
        }

    margin = int(budget_bytes - required_bytes)
    fits = margin >= 0
    if fits:
        reason = (
            f"Resident W4 draft + trunk + KV + headroom ({required_bytes / 2**30:.2f} GiB) fits within "
            f"VRAM budget ({budget_bytes / 2**30:.2f} GiB from {budget_source}; margin {margin / 2**30:.2f} GiB)."
        )
    else:
        deficit = -margin
        reason = (
            f"Resident W4 draft + trunk + KV + headroom ({required_bytes / 2**30:.2f} GiB) exceeds "
            f"VRAM budget ({budget_bytes / 2**30:.2f} GiB from {budget_source}) by {deficit / 2**30:.2f} GiB; "
            "falling back to standard BF16 offload."
        )

    return {
        "rule": "moe_suika_vram_budget_guard_v1",
        "fits": bool(fits),
        "allow_auto_enable": bool(fits),
        "recommended_mode": "moe_suika" if fits else "standard_bf16_offload",
        "fallback_mode": None if fits else "standard_bf16_offload",
        "budget_bytes": int(budget_bytes),
        "budget_source": budget_source,
        "required_bytes": required_bytes,
        "margin_bytes": margin,
        "breakdown": breakdown,
        "reason": reason,
    }


def _read_cgroup_remaining_bytes(
    *,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Walk the current process's cgroup hierarchy (v2 or v1) and return the tightest ``max - current`` limit."""
    v2_rel: str | None = None
    v1_mem_rel: str | None = None
    with contextlib.suppress(OSError), open(proc_cgroup_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split(":", 2)
            if len(parts) != 3:
                continue
            hier_id, controllers, rel_path = parts
            if hier_id == "0" and controllers == "":
                v2_rel = rel_path
            elif "memory" in controllers.split(","):
                v1_mem_rel = rel_path

    min_rem: int | None = None

    def _walk_v2(start_rel: str) -> None:
        nonlocal min_rem
        rel = start_rel.lstrip("/")
        cur = (cgroup_root / rel) if rel else cgroup_root
        root_resolved = cgroup_root.resolve()
        while True:
            with contextlib.suppress(OSError, ValueError):
                max_p = cur / "memory.max"
                cur_p = cur / "memory.current"
                if max_p.is_file() and cur_p.is_file():
                    max_txt = max_p.read_text(encoding="utf-8").strip()
                    if max_txt != "max":
                        rem = max(0, int(max_txt) - int(cur_p.read_text(encoding="utf-8").strip()))
                        min_rem = rem if min_rem is None else min(min_rem, rem)
            if cur.resolve() == root_resolved or cur.parent == cur:
                break
            cur = cur.parent

    if v2_rel is not None:
        _walk_v2(v2_rel)
    else:
        _walk_v2("")

    if min_rem is None and v1_mem_rel is not None:
        v1_root = cgroup_root / "memory"
        rel = v1_mem_rel.lstrip("/")
        cur = (v1_root / rel) if rel else v1_root
        v1_resolved = v1_root.resolve() if v1_root.exists() else v1_root
        while True:
            with contextlib.suppress(OSError, ValueError):
                lim_p = cur / "memory.limit_in_bytes"
                use_p = cur / "memory.usage_in_bytes"
                if lim_p.is_file() and use_p.is_file():
                    lim = int(lim_p.read_text(encoding="utf-8").strip())
                    use = int(use_p.read_text(encoding="utf-8").strip())
                    if lim < (1 << 50):
                        rem = max(0, lim - use)
                        min_rem = rem if min_rem is None else min(min_rem, rem)
            if cur == v1_root or (cur.exists() and cur.resolve() == v1_resolved) or cur.parent == cur:
                break
            cur = cur.parent
    return min_rem


def _detect_host_ram_available_bytes(
    *,
    proc_meminfo_path: Path = Path("/proc/meminfo"),
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> tuple[int | None, str]:
    """Read ``min(MemAvailable, process cgroup hierarchy remaining)`` on Linux hosts for host RAM budgeting."""
    mem_avail: int | None = None
    with contextlib.suppress(OSError, ValueError), open(proc_meminfo_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    mem_avail = int(parts[1]) * 1024
                break

    cgroup_rem = _read_cgroup_remaining_bytes(
        proc_cgroup_path=proc_cgroup_path,
        cgroup_root=cgroup_root,
    )

    if mem_avail is not None and cgroup_rem is not None:
        return min(mem_avail, cgroup_rem), "min(proc_meminfo_available,cgroup_hierarchy_remaining)"
    if mem_avail is not None:
        return mem_avail, "proc_meminfo_available"
    if cgroup_rem is not None:
        return cgroup_rem, "cgroup_hierarchy_remaining"
    return None, "host_ram_unavailable"


def check_moe_suika_host_ram_budget(
    *,
    host_sidecar_bytes: int,
    host_draft_bytes: int = 0,
    host_perm_cache_bytes: int = 0,
    temp_build_bytes: int = 0,
    headroom_bytes: int = DEFAULT_HOST_RAM_HEADROOM_BYTES,
    available_host_ram_bytes: int | None = None,
    host_ram_fn: Any = None,
) -> dict[str, Any]:
    """Guard MoE-Suika additional host RAM footprint against ``min(MemAvailable, cgroup remaining)`` (issue #1416)."""
    sc_b = _validate_non_negative_int(host_sidecar_bytes, "host_sidecar_bytes")
    dr_b = _validate_non_negative_int(host_draft_bytes, "host_draft_bytes")
    perm_b = _validate_non_negative_int(host_perm_cache_bytes, "host_perm_cache_bytes")
    tmp_b = _validate_non_negative_int(temp_build_bytes, "temp_build_bytes")
    hd_b = _validate_non_negative_int(headroom_bytes, "headroom_bytes")

    if available_host_ram_bytes is not None:
        avail_b: int | None = _validate_non_negative_int(available_host_ram_bytes, "available_host_ram_bytes")
        source = "explicit_available_host_ram"
    elif host_ram_fn is not None:
        avail_b = _validate_non_negative_int(host_ram_fn(), "host_ram_fn()")
        source = "host_ram_fn"
    else:
        avail_b, source = _detect_host_ram_available_bytes()

    required_bytes = int(sc_b + dr_b + perm_b + tmp_b + hd_b)
    breakdown = {
        "host_sidecar_bytes": sc_b,
        "host_draft_bytes": dr_b,
        "host_perm_cache_bytes": perm_b,
        "temp_build_bytes": tmp_b,
        "headroom_bytes": hd_b,
    }
    if avail_b is None:
        return {
            "rule": "moe_suika_host_ram_budget_guard_v1",
            "fits": False,
            "allow_auto_enable": False,
            "fallback_mode": "standard_bf16_offload",
            "budget_bytes": 0,
            "budget_source": source,
            "required_bytes": required_bytes,
            "margin_bytes": -required_bytes,
            "breakdown": breakdown,
            "reason": f"Unable to detect available host RAM ({source}); falling back to standard BF16 offload.",
        }

    margin = int(avail_b - required_bytes)
    fits = margin >= 0
    if fits:
        reason = (
            f"Additional host RAM ({required_bytes / 2**30:.2f} GiB incl. headroom) fits within "
            f"available host RAM ({avail_b / 2**30:.2f} GiB from {source}; margin {margin / 2**30:.2f} GiB)."
        )
    else:
        reason = (
            f"Additional host RAM ({required_bytes / 2**30:.2f} GiB incl. headroom) exceeds available host RAM "
            f"({avail_b / 2**30:.2f} GiB from {source}) by {-margin / 2**30:.2f} GiB; falling back to standard "
            "BF16 offload."
        )
    return {
        "rule": "moe_suika_host_ram_budget_guard_v1",
        "fits": bool(fits),
        "allow_auto_enable": bool(fits),
        "fallback_mode": None if fits else "standard_bf16_offload",
        "budget_bytes": int(avail_b),
        "budget_source": source,
        "required_bytes": required_bytes,
        "margin_bytes": margin,
        "breakdown": breakdown,
        "reason": reason,
    }


def estimate_long_context_cache_hit_rate(
    *,
    total_vram_bytes: int,
    fixed_resident_bytes: int,
    kv_cache_bytes: int,
    total_expert_bytes: int,
    max_hit_rate: float = 0.95,
) -> float:
    """Estimate GPU expert cache hit rate ``h0`` as KV cache grows under long context (16K-32K).

    As KV cache expands, available GPU expert cache slots shrink monotonically, lowering ``h0`` and pushing
    ``R_io = (1 - h0) * b_C / (B_PCIe * t_C)`` upward toward the ``compact`` regime.
    """
    tot = _validate_non_negative_int(total_vram_bytes, "total_vram_bytes")
    fixed = _validate_non_negative_int(fixed_resident_bytes, "fixed_resident_bytes")
    kv = _validate_non_negative_int(kv_cache_bytes, "kv_cache_bytes")
    experts = _validate_non_negative_int(total_expert_bytes, "total_expert_bytes")
    if isinstance(max_hit_rate, bool) or not isinstance(max_hit_rate, (int, float, np.number)):
        raise TypeError(f"max_hit_rate must be a float in [0, 1], got {type(max_hit_rate).__name__} ({max_hit_rate!r})")
    cap = float(max_hit_rate)
    if not math.isfinite(cap) or not (0.0 <= cap <= 1.0):
        raise ValueError(f"max_hit_rate must be in [0, 1], got {max_hit_rate!r}")
    if experts == 0:
        return cap
    cache_slot_bytes = max(0, tot - fixed - kv)
    slot_fraction = min(1.0, cache_slot_bytes / float(experts))
    return float(min(cap, slot_fraction * cap))


# ---------------------------------------------------------------------------
# 2. Cached Storage Permutations pi(i): Marlin group-128 & GGUF Q4_0 group-32
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoragePermutation:
    """Explicit bijective storage permutation ``pi(i)`` aligning BF16 sidecars with backend W4 layouts.

    Convention:
      - ``perm[i]`` is the storage slot of logical element ``i`` (``storage[perm[i]] = logical[i]``).
      - ``inv[j]`` is the logical index stored at storage slot ``j`` (``logical[inv[j]] = storage[j]``).
      - Therefore ``to_storage(logical) == logical[inv]`` and ``to_logical(storage) == storage[perm]``.
    """

    layout: str
    name: str
    group_size: int
    shape: tuple[int, ...]
    numel: int
    perm: np.ndarray
    inv: np.ndarray
    group_ids_storage: np.ndarray

    def to_storage(self, logical_1d: np.ndarray) -> np.ndarray:
        """Reorder a flat logical array into backend quantized storage order ``pi``."""
        arr = np.asarray(logical_1d).reshape(-1)
        if arr.size != self.numel:
            raise ValueError(f"Expected {self.numel} elements for layout {self.layout}, got {arr.size}")
        return np.ascontiguousarray(arr[self.inv])

    def to_logical(self, storage_1d: np.ndarray) -> np.ndarray:
        """Reorder a flat storage-ordered array back into logical row-major order ``pi^-1``."""
        arr = np.asarray(storage_1d).reshape(-1)
        if arr.size != self.numel:
            raise ValueError(f"Expected {self.numel} elements for layout {self.layout}, got {arr.size}")
        return np.ascontiguousarray(arr[self.perm])

    def verify_bijection(self) -> bool:
        """Verify that ``perm`` and ``inv`` form an exact bijection on ``0..numel-1``."""
        n = self.numel
        if self.perm.shape != (n,) or self.inv.shape != (n,):
            return False
        if n == 0:
            return True
        if int(self.perm.min()) < 0 or int(self.perm.max()) >= n:
            return False
        if int(self.inv.min()) < 0 or int(self.inv.max()) >= n:
            return False
        identity = np.arange(n, dtype=np.int64)
        return bool(np.array_equal(self.inv[self.perm], identity) and np.array_equal(self.perm[self.inv], identity))


def _apply_lop3_chunks(indices: np.ndarray) -> np.ndarray:
    """Apply 8-element lop3 nibble permutation to full 8-element chunks, preserving any <8 tail."""
    m = int(indices.size)
    if m < 8:
        return indices.copy()
    full = (m // 8) * 8
    out = np.empty(m, dtype=np.int64)
    chunks = indices[:full].reshape(-1, 8)
    storage_chunks = np.empty_like(chunks)
    storage_chunks[:, _MARLIN_LOP3_PERM] = chunks
    out[:full] = storage_chunks.reshape(-1)
    if full < m:
        out[full:] = indices[full:]
    return out


def _build_marlin_g128_inv(shape: tuple[int, ...], numel: int) -> tuple[np.ndarray, str]:
    """Construct ``inv[storage_pos] = logical_idx`` for the group-128 16x64 warp-tile + lop3 layout.

    For 2D+ matrices with ``rows >= 16`` and ``cols >= 64``, applies a bijective 16x64 warp-tile layout
    combined with the 8-nibble ``lop3`` register interleave ``[0, 2, 4, 6, 1, 3, 5, 7]`` on every full 16x64
    tile, and ``lop3`` chunking on non-divisible edge rows/cols.
    For 1D or smaller matrices, applies 128-element group 4-lane stripe + ``lop3`` interleave.
    Note: integrating an external upstream Marlin checkpoint with a backend-specific transpose/repack convention
    requires passing that checkpoint's ``(Q, S)`` via :meth:`W4Draft.from_external` and its exact permutation.
    """
    if numel == 0:
        return np.empty(0, dtype=np.int64), "marlin_g128_empty_v1"

    if len(shape) >= 2 and shape[-2] >= 16 and shape[-1] >= 64:
        rows = int(shape[-2])
        cols = int(shape[-1])
        slice_size = rows * cols
        num_slices = numel // slice_size
        tr = rows // 16
        tc = cols // 64

        r_idx = np.arange(16, dtype=np.int64)[:, None]
        c_idx = np.arange(64, dtype=np.int64)[None, :]
        r_hi = r_idx // 8
        r_lo = r_idx % 8
        c_blk = c_idx // 8
        c_sub = c_idx % 8
        lane = r_lo * 4 + (c_blk % 4)
        word = r_hi * 2 + (c_blk // 4)
        nib = _MARLIN_LOP3_PERM[c_sub]
        tile_slot = (lane * 32 + word * 8 + nib).reshape(-1)
        tile_local_logical = (r_idx * cols + c_idx).reshape(-1)
        tile_inv = np.empty(1024, dtype=np.int64)
        tile_inv[tile_slot] = tile_local_logical

        ti = np.arange(tr, dtype=np.int64)[:, None]
        tj = np.arange(tc, dtype=np.int64)[None, :]
        tile_bases = (ti * 16 * cols + tj * 64).reshape(-1, 1)
        tiled_inv = (tile_bases + tile_inv[None, :]).reshape(-1)

        tiled_count = int(tiled_inv.size)
        if tiled_count == slice_size:
            inv_slice = tiled_inv
        else:
            border_parts: list[np.ndarray] = []
            if tc * 64 < cols:
                rr = np.arange(tr * 16, dtype=np.int64)[:, None]
                cc = np.arange(tc * 64, cols, dtype=np.int64)[None, :]
                border_parts.append((rr * cols + cc).reshape(-1))
            if tr * 16 < rows:
                rr = np.arange(tr * 16, rows, dtype=np.int64)[:, None]
                cc = np.arange(cols, dtype=np.int64)[None, :]
                border_parts.append((rr * cols + cc).reshape(-1))
            border_logical = np.concatenate(border_parts)
            border_inv = _apply_lop3_chunks(border_logical)
            inv_slice = np.concatenate([tiled_inv, border_inv])

        if num_slices == 1:
            return inv_slice, "marlin_g128_tile16x64_lop3_v1"
        slice_bases = (np.arange(num_slices, dtype=np.int64) * slice_size)[:, None]
        return (slice_bases + inv_slice[None, :]).reshape(-1), "marlin_g128_tile16x64_lop3_v1"

    n_full_groups = numel // 128
    parts: list[np.ndarray] = []
    if n_full_groups > 0:
        sub16 = np.arange(16, dtype=np.int64)[:, None]
        sub8 = np.arange(8, dtype=np.int64)[None, :]
        stripe = (sub16 % 4) * 4 + (sub16 // 4)
        nib = _MARLIN_LOP3_PERM[sub8]
        grp_slot = (stripe * 8 + nib).reshape(-1)
        grp_inv = np.empty(128, dtype=np.int64)
        grp_inv[grp_slot] = np.arange(128, dtype=np.int64)
        grp_bases = (np.arange(n_full_groups, dtype=np.int64) * 128)[:, None]
        parts.append((grp_bases + grp_inv[None, :]).reshape(-1))
    rem_start = n_full_groups * 128
    if rem_start < numel:
        parts.append(_apply_lop3_chunks(np.arange(rem_start, numel, dtype=np.int64)))
    return np.concatenate(parts), "marlin_g128_group128_lop3_v1"


def _build_gguf_q4_0_g32_inv(numel: int) -> tuple[np.ndarray, str]:
    """Construct ``inv[storage_pos] = logical_idx`` for GGUF Q4_0 group-32 split-half nibble placement.

    In each 32-element block, logical elements ``0..15`` occupy low nibbles (even storage positions ``0, 2, ..., 30``)
    and logical elements ``16..31`` occupy high nibbles (odd storage positions ``1, 3, ..., 31``), matching the
    nibble packing order of llama.cpp ``block_q4_0``. Any partial tail of length ``t < 32`` uses the exact
    split-half interleave bijection on ``0..t-1``.
    """
    if numel == 0:
        return np.empty(0, dtype=np.int64), "gguf_q4_0_g32_split_nibble_v1"

    n_full = numel // 32
    parts: list[np.ndarray] = []
    if n_full > 0:
        blk_inv = np.empty(32, dtype=np.int64)
        blk_inv[0::2] = np.arange(16, dtype=np.int64)
        blk_inv[1::2] = np.arange(16, 32, dtype=np.int64)
        blk_bases = (np.arange(n_full, dtype=np.int64) * 32)[:, None]
        parts.append((blk_bases + blk_inv[None, :]).reshape(-1))
    rem_start = n_full * 32
    rem = numel - rem_start
    if rem > 0:
        half = (rem + 1) // 2
        tail_inv = np.empty(rem, dtype=np.int64)
        tail_inv[0::2] = rem_start + np.arange(half, dtype=np.int64)
        tail_inv[1::2] = rem_start + np.arange(half, rem, dtype=np.int64)
        parts.append(tail_inv)
    return np.concatenate(parts), "gguf_q4_0_g32_split_nibble_v1"


@functools.lru_cache(maxsize=128)
def _build_storage_permutation_cached(norm_shape: tuple[int, ...], layout: str) -> StoragePermutation:
    numel = int(math.prod(norm_shape)) if norm_shape else 1
    group_size = LAYOUT_GROUP_SIZES[layout]

    if layout == "marlin_g128":
        inv, name = _build_marlin_g128_inv(norm_shape, numel)
    else:
        inv, name = _build_gguf_q4_0_g32_inv(numel)

    perm = np.empty(numel, dtype=np.int64)
    if numel > 0:
        perm[inv] = np.arange(numel, dtype=np.int64)
    group_ids_storage = (inv // group_size).astype(np.int64) if numel > 0 else np.empty(0, dtype=np.int64)

    perm.setflags(write=False)
    inv.setflags(write=False)
    group_ids_storage.setflags(write=False)

    sp = StoragePermutation(
        layout=layout,
        name=name,
        group_size=group_size,
        shape=norm_shape,
        numel=numel,
        perm=perm,
        inv=inv,
        group_ids_storage=group_ids_storage,
    )
    if not sp.verify_bijection():  # pragma: no cover - defensive invariant
        raise RuntimeError(f"Storage permutation {name} failed bijection invariant for shape {norm_shape}")
    return sp


def build_storage_permutation(shape: tuple[int, ...] | list[int], layout: str) -> StoragePermutation:
    """Build (cached) and verify the bijective storage permutation ``pi(i)`` for ``(shape, layout)``."""
    if layout not in SUPPORTED_LAYOUTS:
        raise ValueError(f"Unsupported MoE-Suika layout {layout!r}; expected one of {SUPPORTED_LAYOUTS}")
    norm_shape = tuple(int(d) for d in shape)
    if any(d < 0 for d in norm_shape):
        raise ValueError(f"Tensor shape dimensions must be non-negative, got {norm_shape}")
    return _build_storage_permutation_cached(norm_shape, layout)


# ---------------------------------------------------------------------------
# 3. Raw BF16 Bit Views, Deterministic IEEE-754 Helpers, & W4 Draft (Q, S)
# ---------------------------------------------------------------------------


def bf16_to_raw_u16(weights: torch.Tensor | np.ndarray) -> tuple[np.ndarray, tuple[int, ...], str]:
    """Extract raw 16-bit BF16 bit patterns (little-endian ``uint16``) without lossy float32 conversion.

    Accepts:
      - ``torch.Tensor`` with ``dtype == torch.bfloat16``
      - ``numpy.ndarray`` with ``dtype == np.uint16`` (raw BF16 words)
      - ``numpy.ndarray`` with a 2-byte structured ``uint16`` BF16 view (single field named ``bf16``/``bfloat16``/``bits``)
        or ``ml_dtypes.bfloat16`` (``dtype.name == "bfloat16"``)
    """
    if isinstance(weights, torch.Tensor):
        base_t = getattr(weights, "_elem", weights)
        if base_t.dtype != torch.bfloat16:
            raise TypeError(
                f"MoE-Suika requires torch.bfloat16 tensors for lossless BF16 coding, got {base_t.dtype}"
            )
        shape = tuple(int(d) for d in base_t.shape)
        u16 = base_t.detach().to("cpu").contiguous().view(torch.uint16).numpy().astype("<u2", copy=False)
        return np.ascontiguousarray(u16.reshape(-1)), shape, "torch_bf16"

    if isinstance(weights, np.ndarray):
        shape = tuple(int(d) for d in weights.shape)
        dt = weights.dtype
        if dt == np.uint16:
            u16 = np.ascontiguousarray(weights.astype("<u2", copy=False)).reshape(-1)
            return u16, shape, "numpy_u16"
        if dt.name == "bfloat16" and dt.itemsize == 2:
            u16 = np.ascontiguousarray(weights).view("<u2").reshape(-1)
            return u16, shape, "numpy_bf16"
        if dt.names is not None and len(dt.names) == 1 and dt.itemsize == 2:
            fname = dt.names[0]
            fdt = dt.fields[fname][0]
            if fname.lower() in ("bf16", "bfloat16", "bits") and fdt == np.uint16:
                u16 = np.ascontiguousarray(weights[fname].astype("<u2", copy=False)).reshape(-1)
                return u16, shape, "numpy_bf16_struct"
        raise TypeError(
            f"Unsupported numpy dtype {dt!r} for raw BF16 view; expected uint16, bfloat16, or 2-byte structured "
            "BF16 array (refusing silent float16/int16 reinterpretation)."
        )

    raise TypeError(f"Expected torch.bfloat16 Tensor or numpy uint16/BF16 ndarray, got {type(weights).__name__}")


def raw_u16_to_bf16_tensor(
    raw_u16: np.ndarray,
    shape: tuple[int, ...],
    *,
    device: Any = "cpu",
) -> torch.Tensor:
    """Reconstruct a ``torch.bfloat16`` tensor directly from raw ``uint16`` bit patterns (0-bit loss)."""
    u16 = np.ascontiguousarray(np.asarray(raw_u16, dtype=np.uint16).reshape(shape))
    t_u16 = torch.from_numpy(u16.copy())
    t_bf16 = t_u16.view(torch.bfloat16)
    dev = torch.device(device)
    return t_bf16 if dev.type == "cpu" else t_bf16.to(dev)


def sha256_bf16_u16(raw_u16: np.ndarray) -> str:
    """Compute canonical SHA-256 hex digest of raw BF16 little-endian ``uint16`` bytes."""
    arr = np.ascontiguousarray(np.asarray(raw_u16, dtype="<u2"))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def split_bf16_words(raw_u16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eq.1 split of 16-bit BF16 words into upper 12-bit ``H = (w >> 4) & 0xFFF`` and lower 4-bit ``L = w & 0xF``."""
    w = np.asarray(raw_u16, dtype=np.uint16)
    upper12 = ((w >> np.uint16(4)) & np.uint16(0x0FFF)).astype(np.uint16)
    lower4 = (w & np.uint16(0x000F)).astype(np.uint8)
    return upper12, lower4


def _bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Exact widening from raw BF16 ``uint16`` bits to IEEE-754 ``float32``."""
    u32 = np.asarray(raw_u16, dtype=np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16_u16_rne(values_f32: np.ndarray) -> np.ndarray:
    """Deterministic IEEE-754 round-to-nearest-even ``float32 -> BF16 uint16`` in pure uint32 integer ops."""
    f32 = np.ascontiguousarray(np.asarray(values_f32, dtype=np.float32))
    u32 = f32.view(np.uint32)
    exp = (u32 >> np.uint32(23)) & np.uint32(0xFF)
    mant = u32 & np.uint32(0x007FFFFF)
    is_nan = (exp == np.uint32(0xFF)) & (mant != np.uint32(0))
    rounding_bias = np.uint32(0x00007FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_u16 = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_u16, rounded).astype("<u2", copy=False)


def _pack_1bit(vals: np.ndarray) -> bytes:
    arr = np.asarray(vals, dtype=np.uint8).reshape(-1)
    if arr.size == 0:
        return b""
    return np.packbits(arr & np.uint8(1), bitorder="little").tobytes()


def _unpack_1bit(buf: bytes | memoryview, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    expected = (count + 7) // 8
    if len(buf) != expected:
        raise MoESuikaIntegrityError(f"1-bit stream length mismatch: expected {expected} bytes, got {len(buf)}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:count].copy()


def _pack_2bit(vals: np.ndarray) -> bytes:
    arr = (np.asarray(vals, dtype=np.uint8).reshape(-1)) & np.uint8(0x03)
    n = int(arr.size)
    if n == 0:
        return b""
    pad = (-n) % 4
    if pad:
        arr = np.pad(arr, (0, pad), mode="constant")
    g = arr.reshape(-1, 4)
    packed = g[:, 0] | (g[:, 1] << np.uint8(2)) | (g[:, 2] << np.uint8(4)) | (g[:, 3] << np.uint8(6))
    return packed.astype(np.uint8, copy=False).tobytes()


def _unpack_2bit(buf: bytes | memoryview, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    expected = (count + 3) // 4
    if len(buf) != expected:
        raise MoESuikaIntegrityError(f"2-bit stream length mismatch: expected {expected} bytes, got {len(buf)}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty((raw.size, 4), dtype=np.uint8)
    out[:, 0] = raw & np.uint8(0x03)
    out[:, 1] = (raw >> np.uint8(2)) & np.uint8(0x03)
    out[:, 2] = (raw >> np.uint8(4)) & np.uint8(0x03)
    out[:, 3] = (raw >> np.uint8(6)) & np.uint8(0x03)
    return out.reshape(-1)[:count].copy()


def _pack_3bit(vals: np.ndarray) -> bytes:
    arr = (np.asarray(vals, dtype=np.uint8).reshape(-1)) & np.uint8(0x07)
    n = int(arr.size)
    if n == 0:
        return b""
    pad = (-n) % 8
    if pad:
        arr = np.pad(arr, (0, pad), mode="constant")
    g = arr.reshape(-1, 8).astype(np.uint32)
    w = (
        g[:, 0]
        | (g[:, 1] << np.uint32(3))
        | (g[:, 2] << np.uint32(6))
        | (g[:, 3] << np.uint32(9))
        | (g[:, 4] << np.uint32(12))
        | (g[:, 5] << np.uint32(15))
        | (g[:, 6] << np.uint32(18))
        | (g[:, 7] << np.uint32(21))
    )
    out = np.empty((w.size, 3), dtype=np.uint8)
    out[:, 0] = (w & np.uint32(0xFF)).astype(np.uint8)
    out[:, 1] = ((w >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    out[:, 2] = ((w >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    exact_bytes = (n * 3 + 7) // 8
    return out.reshape(-1)[:exact_bytes].tobytes()


def _unpack_3bit(buf: bytes | memoryview, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    expected = (count * 3 + 7) // 8
    if len(buf) != expected:
        raise MoESuikaIntegrityError(f"3-bit stream length mismatch: expected {expected} bytes, got {len(buf)}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    n_blocks = (count + 7) // 8
    padded_len = n_blocks * 3
    if raw.size < padded_len:
        raw = np.pad(raw, (0, padded_len - raw.size), mode="constant")
    b = raw.reshape(n_blocks, 3).astype(np.uint32)
    w = b[:, 0] | (b[:, 1] << np.uint32(8)) | (b[:, 2] << np.uint32(16))
    out = np.empty((n_blocks, 8), dtype=np.uint8)
    for k in range(8):
        out[:, k] = ((w >> np.uint32(3 * k)) & np.uint32(0x07)).astype(np.uint8)
    return out.reshape(-1)[:count].copy()


def _pack_4bit(vals: np.ndarray) -> bytes:
    arr = (np.asarray(vals, dtype=np.uint8).reshape(-1)) & np.uint8(0x0F)
    n = int(arr.size)
    if n == 0:
        return b""
    if n & 1:
        arr = np.pad(arr, (0, 1), mode="constant")
    g = arr.reshape(-1, 2)
    return (g[:, 0] | (g[:, 1] << np.uint8(4))).astype(np.uint8, copy=False).tobytes()


def _unpack_4bit(buf: bytes | memoryview, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    expected = (count + 1) // 2
    if len(buf) != expected:
        raise MoESuikaIntegrityError(f"4-bit stream length mismatch: expected {expected} bytes, got {len(buf)}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty((raw.size, 2), dtype=np.uint8)
    out[:, 0] = raw & np.uint8(0x0F)
    out[:, 1] = (raw >> np.uint8(4)) & np.uint8(0x0F)
    return out.reshape(-1)[:count].copy()


def _pack_6bit(vals: np.ndarray) -> bytes:
    arr = (np.asarray(vals, dtype=np.uint8).reshape(-1)) & np.uint8(0x3F)
    n = int(arr.size)
    if n == 0:
        return b""
    pad = (-n) % 4
    if pad:
        arr = np.pad(arr, (0, pad), mode="constant")
    g = arr.reshape(-1, 4).astype(np.uint32)
    w = g[:, 0] | (g[:, 1] << np.uint32(6)) | (g[:, 2] << np.uint32(12)) | (g[:, 3] << np.uint32(18))
    out = np.empty((w.size, 3), dtype=np.uint8)
    out[:, 0] = (w & np.uint32(0xFF)).astype(np.uint8)
    out[:, 1] = ((w >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    out[:, 2] = ((w >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    exact_bytes = (n * 6 + 7) // 8
    return out.reshape(-1)[:exact_bytes].tobytes()


def _unpack_6bit(buf: bytes | memoryview, count: int) -> np.ndarray:
    if count == 0:
        return np.empty(0, dtype=np.uint8)
    expected = (count * 6 + 7) // 8
    if len(buf) != expected:
        raise MoESuikaIntegrityError(f"6-bit stream length mismatch: expected {expected} bytes, got {len(buf)}")
    raw = np.frombuffer(buf, dtype=np.uint8)
    n_blocks = (count + 3) // 4
    padded_len = n_blocks * 3
    if raw.size < padded_len:
        raw = np.pad(raw, (0, padded_len - raw.size), mode="constant")
    b = raw.reshape(n_blocks, 3).astype(np.uint32)
    w = b[:, 0] | (b[:, 1] << np.uint32(8)) | (b[:, 2] << np.uint32(16))
    out = np.empty((n_blocks, 4), dtype=np.uint8)
    for k in range(4):
        out[:, k] = ((w >> np.uint32(6 * k)) & np.uint32(0x3F)).astype(np.uint8)
    return out.reshape(-1)[:count].copy()


def _compute_draft_sha256(
    *,
    layout: str,
    group_size: int,
    scale_dtype: str,
    shape: tuple[int, ...],
    numel: int | None = None,
    packed_q: bytes,
    scales_u16: np.ndarray,
    permutation_name: str | None = None,
) -> str:
    eff_numel = (int(math.prod(shape)) if shape else 1) if numel is None else int(numel)
    h = hashlib.sha256()
    perm_part = "" if permutation_name is None else f"|{permutation_name}"
    header = (
        f"{layout}|{group_size}|{scale_dtype}|{','.join(str(d) for d in shape)}|{eff_numel}{perm_part}|"
    ).encode("ascii")
    h.update(header)
    h.update(packed_q)
    h.update(np.ascontiguousarray(scales_u16, dtype="<u2").tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class W4Draft:
    """Immutable host representation of a symmetric W4 draft ``(Q, S)`` in backend permutation order ``pi(i)``."""

    layout: str
    group_size: int
    scale_dtype: str
    shape: tuple[int, ...]
    numel: int
    packed_q: bytes
    scales_u16: np.ndarray
    draft_sha256: str
    permutation_name: str | None = None

    def __post_init__(self) -> None:
        if self.layout not in SUPPORTED_LAYOUTS:
            raise MoESuikaIntegrityError(f"Unsupported W4Draft layout {self.layout!r}")
        if self.scale_dtype not in SUPPORTED_SCALE_DTYPES:
            raise MoESuikaIntegrityError(f"Unsupported W4Draft scale_dtype {self.scale_dtype!r}")
        if self.group_size < 1:
            raise MoESuikaIntegrityError(f"W4Draft group_size must be >= 1, got {self.group_size}")
        if any(d < 0 for d in self.shape):
            raise MoESuikaIntegrityError(f"W4Draft shape dimensions must be non-negative, got {self.shape}")
        expected_numel = int(math.prod(self.shape)) if self.shape else 1
        if int(self.numel) != expected_numel:
            raise MoESuikaIntegrityError(
                f"W4Draft numel mismatch: shape={self.shape} implies {expected_numel}, got {self.numel}"
            )
        expected_q_bytes = (expected_numel + 1) // 2
        if len(self.packed_q) != expected_q_bytes:
            raise MoESuikaIntegrityError(
                f"W4Draft packed_q length mismatch: expected {expected_q_bytes} bytes for numel={expected_numel}, "
                f"got {len(self.packed_q)}"
            )
        scales_ro = np.ascontiguousarray(np.asarray(self.scales_u16, dtype="<u2")).copy()
        scales_ro.setflags(write=False)
        object.__setattr__(self, "scales_u16", scales_ro)
        expected_groups = (expected_numel + self.group_size - 1) // self.group_size if expected_numel > 0 else 0
        if int(scales_ro.size) != expected_groups:
            raise MoESuikaIntegrityError(
                f"W4Draft scales count mismatch: expected {expected_groups} groups, got {scales_ro.size}"
            )
        expected_sha = _compute_draft_sha256(
            layout=self.layout,
            group_size=self.group_size,
            scale_dtype=self.scale_dtype,
            shape=self.shape,
            numel=expected_numel,
            packed_q=self.packed_q,
            scales_u16=scales_ro,
            permutation_name=self.permutation_name,
        )
        if self.draft_sha256 != expected_sha:
            raise MoESuikaIntegrityError(
                f"W4Draft digest mismatch on construction: declared {self.draft_sha256[:16]}..., "
                f"actual {expected_sha[:16]}..."
            )

    @property
    def total_bytes(self) -> int:
        return int(len(self.packed_q) + int(self.scales_u16.size) * 2)

    def unpack_q_storage(self) -> np.ndarray:
        """Unpack 4-bit unsigned quantization codes ``q in [0..15]`` in storage order ``pi``."""
        return _unpack_4bit(self.packed_q, self.numel)

    @classmethod
    def from_external(
        cls,
        packed_q: bytes | bytearray | memoryview | np.ndarray,
        scales_u16: np.ndarray | torch.Tensor,
        *,
        shape: tuple[int, ...] | list[int],
        layout: str = "marlin_g128",
        scale_dtype: str | None = None,
        permutation: StoragePermutation | None = None,
    ) -> W4Draft:
        """Ingest a pre-existing external W4 draft ``(Q, S)`` packed in ``layout`` or custom ``permutation`` order."""
        if layout not in SUPPORTED_LAYOUTS:
            raise ValueError(f"Unsupported layout {layout!r}; expected one of {SUPPORTED_LAYOUTS}")
        eff_scale_dtype = LAYOUT_DEFAULT_SCALE_DTYPE[layout] if scale_dtype is None else str(scale_dtype).lower()
        if eff_scale_dtype not in SUPPORTED_SCALE_DTYPES:
            raise ValueError(f"Unsupported scale_dtype {scale_dtype!r}; expected one of {SUPPORTED_SCALE_DTYPES}")
        norm_shape = tuple(int(d) for d in shape)
        if any(d < 0 for d in norm_shape):
            raise ValueError(f"Shape dimensions must be non-negative, got {norm_shape}")
        numel = int(math.prod(norm_shape)) if norm_shape else 1
        group_size = LAYOUT_GROUP_SIZES[layout]

        perm_name: str | None = None
        if permutation is not None:
            if not permutation.verify_bijection():
                raise MoESuikaIntegrityError("External StoragePermutation failed bijection check")
            if permutation.numel != numel or permutation.shape != norm_shape:
                raise ValueError(
                    f"External permutation shape {permutation.shape} (numel={permutation.numel}) does not match "
                    f"{norm_shape} (numel={numel})"
                )
            if permutation.layout != layout or permutation.group_size != group_size:
                raise ValueError(
                    f"External permutation ({permutation.layout}, g={permutation.group_size}) does not match "
                    f"({layout}, g={group_size})"
                )
            perm_name = permutation.name

        if isinstance(packed_q, np.ndarray):
            q_bytes = np.ascontiguousarray(packed_q, dtype=np.uint8).tobytes()
        else:
            q_bytes = bytes(packed_q)
        expected_q_bytes = (numel + 1) // 2
        if len(q_bytes) != expected_q_bytes:
            raise MoESuikaIntegrityError(
                f"External packed_q length mismatch: expected {expected_q_bytes} bytes for numel={numel}, "
                f"got {len(q_bytes)}"
            )

        if isinstance(scales_u16, torch.Tensor):
            if scales_u16.dtype in (torch.bfloat16, torch.float16, torch.uint16):
                s_arr = scales_u16.detach().to("cpu").contiguous().view(torch.uint16).numpy().astype("<u2", copy=False)
            else:
                raise TypeError(f"Unsupported scales tensor dtype {scales_u16.dtype}; expected uint16/bfloat16/float16")
        else:
            arr = np.asarray(scales_u16)
            if arr.dtype == np.float16 and eff_scale_dtype == "fp16":
                s_arr = np.ascontiguousarray(arr).view("<u2")
            elif arr.dtype == np.uint16:
                s_arr = np.ascontiguousarray(arr.astype("<u2", copy=False))
            else:
                raise TypeError(f"Unsupported scales array dtype {arr.dtype}; expected uint16 (or float16 for fp16)")
        s_flat = s_arr.reshape(-1)
        expected_groups = (numel + group_size - 1) // group_size if numel > 0 else 0
        if int(s_flat.size) != expected_groups:
            raise MoESuikaIntegrityError(
                f"External scales count mismatch: expected {expected_groups} groups, got {s_flat.size}"
            )
        digest = _compute_draft_sha256(
            layout=layout,
            group_size=group_size,
            scale_dtype=eff_scale_dtype,
            shape=norm_shape,
            numel=numel,
            packed_q=q_bytes,
            scales_u16=s_flat,
            permutation_name=perm_name,
        )
        return cls(
            layout=layout,
            group_size=group_size,
            scale_dtype=eff_scale_dtype,
            shape=norm_shape,
            numel=numel,
            packed_q=q_bytes,
            scales_u16=s_flat,
            draft_sha256=digest,
            permutation_name=perm_name,
        )


def quantize_w4_draft(
    weights: torch.Tensor | np.ndarray,
    *,
    layout: str = "marlin_g128",
    scale_dtype: str | None = None,
) -> W4Draft:
    """Quantize BF16 weights into a symmetric W4 draft ``(Q, S)`` in backend storage order ``pi(i)``.

    Uses unsigned 4-bit codes ``q_i in [0..15]`` centered at ``CENTER_QUANT_CODE = 8`` (signed ``c_i = q_i - 8``
    in ``[-8, +7]``). Non-finite values (NaN / Inf) are masked out when estimating group scales and assigned the
    center code ``q_i = 8`` so they never corrupt sibling group scales.
    """
    if layout not in SUPPORTED_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; expected one of {SUPPORTED_LAYOUTS}")
    eff_scale_dtype = LAYOUT_DEFAULT_SCALE_DTYPE[layout] if scale_dtype is None else str(scale_dtype).lower()
    if eff_scale_dtype not in SUPPORTED_SCALE_DTYPES:
        raise ValueError(
            f"Unsupported scale_dtype {scale_dtype!r}; expected one of {SUPPORTED_SCALE_DTYPES}"
        )

    raw_u16, shape, _ = bf16_to_raw_u16(weights)
    numel = int(raw_u16.size)
    group_size = LAYOUT_GROUP_SIZES[layout]

    if numel == 0:
        scales_empty = np.empty(0, dtype="<u2")
        return W4Draft(
            layout=layout,
            group_size=group_size,
            scale_dtype=eff_scale_dtype,
            shape=shape,
            numel=0,
            packed_q=b"",
            scales_u16=scales_empty,
            draft_sha256=_compute_draft_sha256(
                layout=layout,
                group_size=group_size,
                scale_dtype=eff_scale_dtype,
                shape=shape,
                packed_q=b"",
                scales_u16=scales_empty,
            ),
        )

    perm = build_storage_permutation(shape, layout)
    wf = _bf16_u16_to_f32(raw_u16)
    finite_mask = np.isfinite(wf)
    wf_safe = np.where(finite_mask, wf, np.float32(0.0))

    pad = (-numel) % group_size
    if pad:
        wf_padded = np.pad(wf_safe, (0, pad), mode="constant")
        fin_padded = np.pad(finite_mask, (0, pad), mode="constant", constant_values=False)
    else:
        wf_padded = wf_safe
        fin_padded = finite_mask

    groups = wf_padded.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1)
    scale_f32 = np.where(max_abs > np.float32(0.0), max_abs / np.float32(7.0), np.float32(1.0)).astype(np.float32)

    if eff_scale_dtype == "bf16":
        scales_u16 = _f32_to_bf16_u16_rne(scale_f32)
        scale_val = _bf16_u16_to_f32(scales_u16)
    else:
        fp16_max = np.float32(np.finfo(np.float16).max)
        fp16_min_pos = np.float32(2.0**-14)
        clamped = np.where(
            scale_f32 > np.float32(0.0),
            np.clip(scale_f32, fp16_min_pos, fp16_max),
            np.float32(1.0),
        ).astype(np.float16)
        scales_u16 = np.ascontiguousarray(clamped.view("<u2"))
        scale_val = clamped.astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled = groups / scale_val[:, None]
        q_signed = np.clip(np.rint(scaled), -8.0, 7.0)
        q_signed = np.where(fin_padded.reshape(-1, group_size) & np.isfinite(q_signed), q_signed, 0.0)
    q_logical = (q_signed.astype(np.int32) + CENTER_QUANT_CODE).astype(np.uint8).reshape(-1)[:numel]
    q_storage = perm.to_storage(q_logical)
    packed_q = _pack_4bit(q_storage)

    return W4Draft(
        layout=layout,
        group_size=group_size,
        scale_dtype=eff_scale_dtype,
        shape=shape,
        numel=numel,
        packed_q=packed_q,
        scales_u16=scales_u16,
        draft_sha256=_compute_draft_sha256(
            layout=layout,
            group_size=group_size,
            scale_dtype=eff_scale_dtype,
            shape=shape,
            packed_q=packed_q,
            scales_u16=scales_u16,
        ),
    )


def _decode_scales_f32(scales_u16: np.ndarray, scale_dtype: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode raw ``scales_u16`` into deterministic ``(abs_scale_f32, scale_valid_mask)``."""
    u16 = np.asarray(scales_u16, dtype="<u2").reshape(-1)
    if scale_dtype == "bf16":
        exp = (u16 >> np.uint16(7)) & np.uint16(0xFF)
        valid = (exp > np.uint16(0)) & (exp < np.uint16(0xFF))
        abs_u16 = u16 & np.uint16(0x7FFF)
        abs_f32 = _bf16_u16_to_f32(abs_u16)
        return np.where(valid, abs_f32, np.float32(0.0)), valid
    if scale_dtype == "fp16":
        exp = (u16 >> np.uint16(10)) & np.uint16(0x1F)
        abs_u16 = u16 & np.uint16(0x7FFF)
        valid = (exp < np.uint16(0x1F)) & (abs_u16 > np.uint16(0))
        abs_f32 = abs_u16.view(np.float16).astype(np.float32)
        return np.where(valid, abs_f32, np.float32(0.0)), valid
    raise ValueError(f"Unsupported scale_dtype {scale_dtype!r}")


def compute_w4_anchor_upper12(
    draft: W4Draft,
    permutation: StoragePermutation | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the deterministic upper-12-bit W4 draft anchor ``A`` in storage order ``pi(i)`` (Eq.2)."""
    n = draft.numel
    if n == 0:
        return (
            np.empty(0, dtype=np.uint16),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
        )
    perm = build_storage_permutation(draft.shape, draft.layout) if permutation is None else permutation
    if perm.numel != n or perm.layout != draft.layout:
        raise MoESuikaIntegrityError(
            f"Permutation mismatch: draft has layout={draft.layout}, numel={n}; "
            f"permutation has layout={perm.layout}, numel={perm.numel}"
        )

    expected_groups = (n + draft.group_size - 1) // draft.group_size
    if int(draft.scales_u16.size) != expected_groups:
        raise MoESuikaIntegrityError(
            f"Draft scales count mismatch: expected {expected_groups} groups, got {draft.scales_u16.size}"
        )

    q_storage = draft.unpack_q_storage()
    c = q_storage.astype(np.int32) - CENTER_QUANT_CODE
    abs_c = np.abs(c)

    group_ids_storage = perm.group_ids_storage
    scale_abs_f32, scale_valid = _decode_scales_f32(draft.scales_u16, draft.scale_dtype)
    scale_sign = ((np.asarray(draft.scales_u16, dtype="<u2").reshape(-1) >> np.uint16(15)) & np.uint16(1)).astype(
        np.uint8
    )

    s_f32 = scale_abs_f32[group_ids_storage]
    s_valid = scale_valid[group_ids_storage]
    s_sign = scale_sign[group_ids_storage]

    factor = np.where(c != 0, abs_c, 1).astype(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        prod_f32 = factor * s_f32
    prod_u32 = np.ascontiguousarray(prod_f32).view(np.uint32)
    prod_exp = (prod_u32 >> np.uint32(23)) & np.uint32(0xFF)
    prod_overflow = prod_exp == np.uint32(0xFF)

    est_bf16 = _f32_to_bf16_u16_rne(np.where(prod_overflow, np.float32(0.0), prod_f32))
    est_mag = ((est_bf16 >> np.uint16(4)) & np.uint16(0x07FF)).astype(np.int32)
    est_mag = np.where(prod_overflow | (est_mag >= 0x07F8), np.int32(0x07F7), est_mag)
    est_mag = np.where(s_valid, est_mag, np.int32(0))

    center_shift = np.int32(8 * CENTER_EXPONENT_OFFSET)
    anchor_mag = np.where(c != 0, est_mag, np.maximum(np.int32(0), est_mag - center_shift)).astype(np.int32)
    anchor_sign = np.where(c != 0, ((c < 0).astype(np.uint8) ^ s_sign), np.uint8(0)).astype(np.uint8)
    anchor_upper12 = ((anchor_sign.astype(np.uint16) << np.uint16(11)) | anchor_mag.astype(np.uint16)).astype(
        np.uint16
    )
    return anchor_upper12, anchor_sign, anchor_mag


# ---------------------------------------------------------------------------
# 4. Device-Resident W4 Draft & Vectorized PyTorch On-Device Decoder (CPU/CUDA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DevicePermutation:
    """Shared per-(shape, layout, device) permutation tensors cached on the execution device."""

    layout: str
    name: str
    shape: tuple[int, ...]
    numel: int
    device: torch.device
    perm_dev: torch.Tensor  # int32 or int64 on device
    group_ids_storage_dev: torch.Tensor  # int32 or int64 on device

    @property
    def total_bytes(self) -> int:
        return int(
            self.perm_dev.numel() * self.perm_dev.element_size()
            + self.group_ids_storage_dev.numel() * self.group_ids_storage_dev.element_size()
        )


_DEVICE_PERM_CACHE: dict[tuple[tuple[int, ...], str, str], DevicePermutation] = {}


def clear_device_permutation_cache(device: Any = None) -> int:
    """Release cached device-side permutation tensors (for ``device`` or all devices) and return freed bytes."""
    released = 0
    if device is None:
        for dp in _DEVICE_PERM_CACHE.values():
            released += dp.total_bytes
        _DEVICE_PERM_CACHE.clear()
        return released
    target = str(torch.device(device))
    drop_keys = [k for k in _DEVICE_PERM_CACHE if k[2] == target]
    for k in drop_keys:
        released += _DEVICE_PERM_CACHE.pop(k).total_bytes
    return released


def build_device_permutation(permutation: StoragePermutation, device: Any) -> DevicePermutation:
    """Upload a custom or built-in :class:`StoragePermutation` onto ``device`` (using int32 when numel < 2^31)."""
    dev = torch.device(device)
    idx_dtype = torch.int32 if permutation.numel < (1 << 31) else torch.long
    perm_dev = torch.from_numpy(permutation.perm.copy()).to(device=dev, dtype=idx_dtype)
    grp_dev = torch.from_numpy(permutation.group_ids_storage.copy()).to(device=dev, dtype=idx_dtype)
    return DevicePermutation(
        layout=permutation.layout,
        name=permutation.name,
        shape=permutation.shape,
        numel=permutation.numel,
        device=dev,
        perm_dev=perm_dev,
        group_ids_storage_dev=grp_dev,
    )


def get_device_permutation(shape: tuple[int, ...], layout: str, device: Any) -> DevicePermutation:
    """Return cached device-side permutation tensors for ``(shape, layout, device)``."""
    dev = torch.device(device)
    norm_shape = tuple(int(d) for d in shape)
    key = (norm_shape, layout, str(dev))
    cached = _DEVICE_PERM_CACHE.get(key)
    if cached is not None:
        return cached
    sp = build_storage_permutation(norm_shape, layout)
    dp = build_device_permutation(sp, dev)
    if len(_DEVICE_PERM_CACHE) >= 128:
        _DEVICE_PERM_CACHE.clear()
    _DEVICE_PERM_CACHE[key] = dp
    return dp


@dataclass(frozen=True)
class DeviceW4Draft:
    """Execution-device-resident W4 draft ``(Q, S)`` (CUDA VRAM on GPU hosts, CPU RAM on CPU hosts).

    Holds ONLY the compact W4 draft tensors on ``device`` (``q_packed_dev`` + ``scales_u16_dev``) plus static
    bucket element counts so on-device decoding requires ZERO host-device synchronization.
    """

    layout: str
    group_size: int
    scale_dtype: str
    shape: tuple[int, ...]
    numel: int
    device: torch.device
    residency: str  # "cuda" or "cpu"
    q_packed_dev: torch.Tensor  # uint8 on device
    scales_u16_dev: torch.Tensor  # uint16 on device
    draft_sha256: str
    n_a: int
    n_b: int
    n_c: int
    n_d: int
    n_center: int

    @property
    def total_bytes(self) -> int:
        return int(
            self.q_packed_dev.numel() * self.q_packed_dev.element_size()
            + self.scales_u16_dev.numel() * self.scales_u16_dev.element_size()
        )


def upload_w4_draft_to_device(draft: W4Draft, device: Any) -> DeviceW4Draft:
    """Upload a host :class:`W4Draft` onto ``device`` (CUDA VRAM or CPU) for compressed-payload-only decoding."""
    dev = torch.device(device)
    q_storage = draft.unpack_q_storage()
    if draft.numel > 0:
        abs_c = np.abs(q_storage.astype(np.int32) - CENTER_QUANT_CODE)
        n_a = int(np.count_nonzero(abs_c >= 5))
        n_b = int(np.count_nonzero((abs_c >= 2) & (abs_c <= 4)))
        n_c = int(np.count_nonzero(abs_c == 1))
        n_d = int(np.count_nonzero(abs_c == 0))
    else:
        n_a = n_b = n_c = n_d = 0

    q_np = np.frombuffer(draft.packed_q, dtype=np.uint8).copy()
    q_packed_dev = torch.from_numpy(q_np).to(device=dev, dtype=torch.uint8)
    s_np = np.ascontiguousarray(draft.scales_u16, dtype=np.uint16).copy()
    scales_u16_dev = torch.from_numpy(s_np).to(device=dev, dtype=torch.uint16)

    return DeviceW4Draft(
        layout=draft.layout,
        group_size=draft.group_size,
        scale_dtype=draft.scale_dtype,
        shape=draft.shape,
        numel=draft.numel,
        device=dev,
        residency="cuda" if dev.type == "cuda" else "cpu",
        q_packed_dev=q_packed_dev,
        scales_u16_dev=scales_u16_dev,
        draft_sha256=draft.draft_sha256,
        n_a=n_a,
        n_b=n_b,
        n_c=n_c,
        n_d=n_d,
        n_center=n_d,
    )


def _unpack_1bit_torch(raw_u8: torch.Tensor, count: int) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=raw_u8.device)
    shifts = torch.arange(8, dtype=torch.uint8, device=raw_u8.device)
    bits = ((raw_u8.unsqueeze(1) >> shifts.unsqueeze(0)) & 1).reshape(-1)[:count]
    return bits.to(torch.int32)


def _unpack_2bit_torch(raw_u8: torch.Tensor, count: int) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=raw_u8.device)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=raw_u8.device)
    vals = ((raw_u8.unsqueeze(1) >> shifts.unsqueeze(0)) & 0x03).reshape(-1)[:count]
    return vals.to(torch.int32)


def _unpack_3bit_torch(raw_u8: torch.Tensor, count: int) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=raw_u8.device)
    n_blocks = (count + 7) // 8
    padded_len = n_blocks * 3
    if raw_u8.numel() < padded_len:
        pad = torch.zeros(padded_len - raw_u8.numel(), dtype=torch.uint8, device=raw_u8.device)
        raw_u8 = torch.cat((raw_u8, pad), dim=0)
    b = raw_u8.reshape(n_blocks, 3).to(torch.int32)
    w = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    shifts = torch.arange(0, 24, 3, dtype=torch.int32, device=raw_u8.device)
    return ((w.unsqueeze(1) >> shifts.unsqueeze(0)) & 0x07).reshape(-1)[:count]


def _unpack_4bit_torch(raw_u8: torch.Tensor, count: int) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=raw_u8.device)
    lo = (raw_u8 & 0x0F).to(torch.int32)
    hi = ((raw_u8 >> 4) & 0x0F).to(torch.int32)
    return torch.stack((lo, hi), dim=1).reshape(-1)[:count]


def _unpack_6bit_torch(raw_u8: torch.Tensor, count: int) -> torch.Tensor:
    if count == 0:
        return torch.empty(0, dtype=torch.int32, device=raw_u8.device)
    n_blocks = (count + 3) // 4
    padded_len = n_blocks * 3
    if raw_u8.numel() < padded_len:
        pad = torch.zeros(padded_len - raw_u8.numel(), dtype=torch.uint8, device=raw_u8.device)
        raw_u8 = torch.cat((raw_u8, pad), dim=0)
    b = raw_u8.reshape(n_blocks, 3).to(torch.int32)
    w = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    shifts = torch.arange(0, 24, 6, dtype=torch.int32, device=raw_u8.device)
    return ((w.unsqueeze(1) >> shifts.unsqueeze(0)) & 0x3F).reshape(-1)[:count]


def _read_le_u16_torch(raw_u8: torch.Tensor) -> torch.Tensor:
    if raw_u8.numel() == 0:
        return torch.empty(0, dtype=torch.int32, device=raw_u8.device)
    pairs = raw_u8.reshape(-1, 2).to(torch.int32)
    return pairs[:, 0] | (pairs[:, 1] << 8)


def _f32_nonneg_to_bf16_u16_rne_torch(values_f32: torch.Tensor) -> torch.Tensor:
    """Deterministic IEEE-754 RNE ``float32 -> BF16 uint16`` for non-negative finite floats using compact int32 ops."""
    # Non-negative finite float32 has bit 31 == 0 and u <= 0x7F7FFFFF, so u + 0x8000 <= 0x7F807FFF < 0x7FFFFFFF:
    # signed int32 arithmetic is exact with zero overflow and half the peak VRAM of int64.
    u = values_f32.contiguous().view(torch.int32)
    rounding_bias = ((u >> 16) & 1) + 0x7FFF
    return (u + rounding_bias) >> 16


def _compute_w4_anchor_torch(
    device_draft: DeviceW4Draft,
    dev_perm: DevicePermutation,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(q_storage_i32, anchor_sign_i32, anchor_mag_i32)`` on ``device_draft.device`` (bit-identical to NumPy)."""
    dev = device_draft.device
    n = device_draft.numel
    if n == 0:
        empty = torch.empty(0, dtype=torch.int32, device=dev)
        return empty, empty, empty

    q_storage = _unpack_4bit_torch(device_draft.q_packed_dev, n)
    c = q_storage - CENTER_QUANT_CODE
    abs_c = c.abs()

    s_u16_i32 = device_draft.scales_u16_dev.to(torch.int32)
    scale_sign = (s_u16_i32 >> 15) & 1
    abs_s_u16_i32 = s_u16_i32 & 0x7FFF

    if device_draft.scale_dtype == "bf16":
        exp = (s_u16_i32 >> 7) & 0xFF
        valid = (exp > 0) & (exp < 0xFF)
        scale_abs_f32 = (abs_s_u16_i32 << 16).view(torch.float32)
        scale_abs_f32 = torch.where(valid, scale_abs_f32, torch.zeros_like(scale_abs_f32))
    else:
        exp = (s_u16_i32 >> 10) & 0x1F
        valid = (exp < 0x1F) & (abs_s_u16_i32 > 0)
        scale_abs_f32 = abs_s_u16_i32.to(torch.uint16).view(torch.float16).to(torch.float32)
        scale_abs_f32 = torch.where(valid, scale_abs_f32, torch.zeros_like(scale_abs_f32))

    gids = dev_perm.group_ids_storage_dev
    s_f32 = scale_abs_f32.index_select(0, gids)
    s_valid = valid.index_select(0, gids)
    s_sign = scale_sign.index_select(0, gids)

    factor = torch.where(c != 0, abs_c, torch.ones_like(abs_c)).to(torch.float32)
    prod_f32 = factor * s_f32
    del factor, s_f32
    # factor >= 1 and s_f32 >= 0 -> prod_f32 >= 0 -> bit 31 is 0 in int32.
    prod_i32 = prod_f32.contiguous().view(torch.int32)
    prod_overflow = ((prod_i32 >> 23) & 0xFF) == 0xFF
    del prod_i32

    safe_prod = torch.where(prod_overflow, torch.zeros_like(prod_f32), prod_f32)
    del prod_f32
    est_bf16 = _f32_nonneg_to_bf16_u16_rne_torch(safe_prod)
    del safe_prod
    est_mag = (est_bf16 >> 4) & 0x07FF
    del est_bf16
    est_mag = torch.where(prod_overflow | (est_mag >= 0x07F8), torch.full_like(est_mag, 0x07F7), est_mag)
    del prod_overflow
    est_mag = torch.where(s_valid, est_mag, torch.zeros_like(est_mag))
    del s_valid

    center_shift = 8 * CENTER_EXPONENT_OFFSET
    anchor_mag = torch.where(c != 0, est_mag, (est_mag - center_shift).clamp_min(0))
    anchor_sign = torch.where(c != 0, (c < 0).to(torch.int32) ^ s_sign, torch.zeros_like(s_sign))
    return q_storage, anchor_sign, anchor_mag


def _parse_and_validate_payload_header(
    header_bytes: bytes,
    total_payload_len: int,
    *,
    fmt: str,
    device_draft: DeviceW4Draft,
) -> tuple[int, int]:
    """Parse and validate 24-byte payload header on CPU before H2D transfer (zero GPU sync).

    Returns ``(numel, n_escaped)``.
    """
    if fmt == "compact":
        if total_payload_len < _COMPACT_HEADER_STRUCT.size:
            raise MoESuikaIntegrityError(
                f"Truncated Compact payload header: {total_payload_len} < {_COMPACT_HEADER_STRUCT.size} bytes"
            )
        magic, version, center_off, reserved, n, n_escaped = _COMPACT_HEADER_STRUCT.unpack_from(header_bytes, 0)
        if magic != _COMPACT_MAGIC:
            raise MoESuikaIntegrityError(f"Invalid Compact payload magic: {magic!r}")
        if version != _PAYLOAD_VERSION or center_off != CENTER_EXPONENT_OFFSET or reserved != 0:
            raise MoESuikaIntegrityError(
                f"Invalid Compact header parameters: version={version}, center_off={center_off}, reserved={reserved}"
            )
        if int(n) != device_draft.numel:
            raise MoESuikaIntegrityError(f"Compact numel mismatch: header={n}, draft={device_draft.numel}")
        if int(n_escaped) > int(n):
            raise MoESuikaIntegrityError(f"Compact n_escaped ({n_escaped}) exceeds numel ({n})")
        n_non_esc = int(n) - int(n_escaped)
        expected = (
            _COMPACT_HEADER_STRUCT.size
            + (device_draft.n_a + 3) // 4
            + (device_draft.n_b * 3 + 7) // 8
            + (device_draft.n_c + 1) // 2
            + (device_draft.n_d * 6 + 7) // 8
            + (n_non_esc + 1) // 2
            + int(n_escaped) * 2
        )
        if total_payload_len != expected:
            raise MoESuikaIntegrityError(
                f"Compact payload size mismatch: expected {expected} bytes, got {total_payload_len}"
            )
        return int(n), int(n_escaped)

    if fmt == "parallel":
        if total_payload_len < _PARALLEL_HEADER_STRUCT.size:
            raise MoESuikaIntegrityError(
                f"Truncated Parallel payload header: {total_payload_len} < {_PARALLEL_HEADER_STRUCT.size} bytes"
            )
        magic, version, center_off, tile_size, n, n_escaped = _PARALLEL_HEADER_STRUCT.unpack_from(header_bytes, 0)
        if magic != _PARALLEL_MAGIC:
            raise MoESuikaIntegrityError(f"Invalid Parallel payload magic: {magic!r}")
        if version != _PAYLOAD_VERSION or center_off != CENTER_EXPONENT_OFFSET or tile_size != PARALLEL_TILE_SIZE:
            raise MoESuikaIntegrityError(
                f"Invalid Parallel header parameters: version={version}, center_off={center_off}, "
                f"tile_size={tile_size}"
            )
        if int(n) != device_draft.numel:
            raise MoESuikaIntegrityError(f"Parallel numel mismatch: header={n}, draft={device_draft.numel}")
        if int(n_escaped) > int(n):
            raise MoESuikaIntegrityError(f"Parallel n_escaped ({n_escaped}) exceeds numel ({n})")
        n_tiles = (int(n) + PARALLEL_TILE_SIZE - 1) // PARALLEL_TILE_SIZE if n > 0 else 0
        expected = (
            _PARALLEL_HEADER_STRUCT.size
            + n_tiles * 8
            + int(n)
            + (device_draft.n_center + 7) // 8
            + int(n_escaped) * 2
        )
        if total_payload_len != expected:
            raise MoESuikaIntegrityError(
                f"Parallel payload size mismatch: expected {expected} bytes, got {total_payload_len}"
            )
        return int(n), int(n_escaped)

    raise MoESuikaIntegrityError(f"Unknown MoE-Suika format {fmt!r}")


def decode_bf16_payload_torch(
    payload_dev: torch.Tensor,
    device_draft: DeviceW4Draft,
    *,
    fmt: str,
    n_escaped: int,
    dev_perm: DevicePermutation | None = None,
    strict_bounds_check: bool = False,
) -> torch.Tensor:
    """Decode a compressed sidecar payload tensor ALREADY on ``device_draft.device`` directly into ``torch.bfloat16``.

    Executes 100% in vectorized PyTorch ops on ``device_draft.device`` (CUDA GPU or CPU) without transferring
    uncompressed BF16 tensors over PCIe.
    """
    dev = device_draft.device
    n = device_draft.numel
    if n == 0:
        return torch.empty(device_draft.shape, dtype=torch.bfloat16, device=dev)

    dp = get_device_permutation(device_draft.shape, device_draft.layout, dev) if dev_perm is None else dev_perm
    q_storage, anchor_sign, anchor_mag = _compute_w4_anchor_torch(device_draft, dp)

    if fmt == "compact":
        abs_c = (q_storage - CENTER_QUANT_CODE).abs()
        b_a = abs_c >= 5
        b_b = (abs_c >= 2) & (abs_c <= 4)
        b_c = abs_c == 1
        b_d = abs_c == 0

        n_a, n_b, n_c, n_d = device_draft.n_a, device_draft.n_b, device_draft.n_c, device_draft.n_d
        n_non_esc = n - n_escaped

        len_a = (n_a + 3) // 4
        len_b = (n_b * 3 + 7) // 8
        len_c = (n_c + 1) // 2
        len_d = (n_d * 6 + 7) // 8
        len_l = (n_non_esc + 1) // 2
        len_esc = n_escaped * 2

        pos = _COMPACT_HEADER_STRUCT.size
        codes_a = _unpack_2bit_torch(payload_dev[pos : pos + len_a], n_a)
        pos += len_a
        codes_b = _unpack_3bit_torch(payload_dev[pos : pos + len_b], n_b)
        pos += len_b
        codes_c = _unpack_4bit_torch(payload_dev[pos : pos + len_c], n_c)
        pos += len_c
        codes_d = _unpack_6bit_torch(payload_dev[pos : pos + len_d], n_d)
        pos += len_d
        lower4_non_esc = _unpack_4bit_torch(payload_dev[pos : pos + len_l], n_non_esc)
        pos += len_l
        esc_i32 = _read_le_u16_torch(payload_dev[pos : pos + len_esc])

        escaped = torch.zeros(n, dtype=torch.bool, device=dev)
        delta = torch.zeros(n, dtype=torch.int32, device=dev)
        sign_out = anchor_sign.clone()

        if n_a > 0:
            escaped[b_a] = codes_a == 3
            delta[b_a] = codes_a - 1
        if n_b > 0:
            escaped[b_b] = codes_b == 7
            delta[b_b] = codes_b - 3
        if n_c > 0:
            escaped[b_c] = codes_c == 15
            delta[b_c] = codes_c - 9
        if n_d > 0:
            d_mag = codes_d & 0x1F
            escaped[b_d] = d_mag == 31
            delta[b_d] = d_mag - 22
            sign_out[b_d] = (codes_d >> 5) & 1

        if strict_bounds_check:
            actual_esc = int(escaped.sum().item())
            if actual_esc != n_escaped:
                raise MoESuikaIntegrityError(
                    f"Compact escape count mismatch on device: header={n_escaped}, decoded={actual_esc}"
                )

        out_storage_i32 = torch.empty(n, dtype=torch.int32, device=dev)
        non_esc = ~escaped
        if n_non_esc > 0:
            mag_rec = anchor_mag[non_esc] + delta[non_esc]
            if strict_bounds_check:
                min_m = int(mag_rec.min().item())
                max_m = int(mag_rec.max().item())
                if min_m < 0x008 or max_m > 0x07F7:
                    raise MoESuikaIntegrityError(
                        f"Corrupted Compact residual decoded out-of-range BF16 magnitude [{min_m}, {max_m}]"
                    )
            out_storage_i32[non_esc] = (sign_out[non_esc] << 15) | (mag_rec << 4) | lower4_non_esc
        if n_escaped > 0:
            out_storage_i32[escaped] = esc_i32

    elif fmt == "parallel":
        is_center = q_storage == CENTER_QUANT_CODE
        n_center = device_draft.n_center
        n_tiles = (n + PARALLEL_TILE_SIZE - 1) // PARALLEL_TILE_SIZE
        len_tiles = n_tiles * 8
        len_lanes = n
        len_ctr = (n_center + 7) // 8
        len_esc = n_escaped * 2

        pos = _PARALLEL_HEADER_STRUCT.size
        tile_raw = payload_dev[pos : pos + len_tiles]
        pos += len_tiles
        lane_bytes = payload_dev[pos : pos + len_lanes]
        pos += len_lanes
        center_signs = _unpack_1bit_torch(payload_dev[pos : pos + len_ctr], n_center)
        pos += len_ctr
        esc_i32 = _read_le_u16_torch(payload_dev[pos : pos + len_esc])

        code_4bit = ((lane_bytes >> 4) & 0x0F).to(torch.int32)
        l_4bit = (lane_bytes & 0x0F).to(torch.int32)
        escaped = code_4bit == 15

        if strict_bounds_check:
            actual_esc = int(escaped.sum().item())
            if actual_esc != n_escaped:
                raise MoESuikaIntegrityError(
                    f"Parallel escape count mismatch on device: header={n_escaped}, decoded={actual_esc}"
                )
            # Verify per-tile prefix offsets on device.
            pad = n_tiles * PARALLEL_TILE_SIZE - n
            esc_p = (
                torch.cat((escaped, torch.zeros(pad, dtype=torch.bool, device=dev)), dim=0) if pad else escaped
            )
            ctr_p = (
                torch.cat((is_center, torch.zeros(pad, dtype=torch.bool, device=dev)), dim=0) if pad else is_center
            )
            esc_per = esc_p.reshape(n_tiles, PARALLEL_TILE_SIZE).sum(dim=1, dtype=torch.int64)
            ctr_per = ctr_p.reshape(n_tiles, PARALLEL_TILE_SIZE).sum(dim=1, dtype=torch.int64)
            exp_tiles = torch.zeros((n_tiles, 2), dtype=torch.int64, device=dev)
            if n_tiles > 1:
                exp_tiles[1:, 0] = torch.cumsum(esc_per[:-1], dim=0)
                exp_tiles[1:, 1] = torch.cumsum(ctr_per[:-1], dim=0)
            q4 = tile_raw.reshape(n_tiles, 2, 4).to(torch.int64)
            stored_tiles = q4[:, :, 0] | (q4[:, :, 1] << 8) | (q4[:, :, 2] << 16) | (q4[:, :, 3] << 24)
            if not bool(torch.equal(stored_tiles, exp_tiles)):
                raise MoESuikaIntegrityError("Parallel tile offset table corrupted or inconsistent with lane masks")

        sign_out = anchor_sign.clone()
        if n_center > 0:
            sign_out[is_center] = center_signs

        delta = code_4bit - 7
        mag_rec = anchor_mag + delta
        if strict_bounds_check and (n - n_escaped) > 0:
            non_esc_mag = mag_rec[~escaped]
            min_m = int(non_esc_mag.min().item())
            max_m = int(non_esc_mag.max().item())
            if min_m < 0x008 or max_m > 0x07F7:
                raise MoESuikaIntegrityError(
                    f"Corrupted Parallel residual decoded out-of-range BF16 magnitude [{min_m}, {max_m}]"
                )
        out_storage_i32 = (sign_out << 15) | ((mag_rec & 0x07FF) << 4) | l_4bit
        if n_escaped > 0:
            out_storage_i32[escaped] = esc_i32
    else:
        raise MoESuikaIntegrityError(f"Unknown MoE-Suika format {fmt!r}")

    out_storage_u16 = out_storage_i32.to(torch.uint16)
    out_logical_u16 = out_storage_u16.index_select(0, dp.perm_dev)
    return out_logical_u16.view(torch.bfloat16).reshape(device_draft.shape)


def restore_bf16_tensor_on_device(
    encoded: SuikaEncodedTensor,
    device_draft: DeviceW4Draft,
    *,
    payload_host: torch.Tensor | None = None,
    dev_perm: DevicePermutation | None = None,
    verify_sha256: bool = False,
) -> tuple[torch.Tensor, int]:
    """Transfer ONLY the compressed sidecar payload to ``device_draft.device`` and decode to ``torch.bfloat16``.

    Returns ``(restored_bf16_tensor_on_device, actual_cuda_h2d_bytes)`` where ``actual_cuda_h2d_bytes`` is the
    exact byte length transferred over PCIe H2D on CUDA (``0`` on CPU execution where no PCIe transfer occurs).
    """
    if encoded.format not in SUPPORTED_FORMATS:
        raise MoESuikaIntegrityError(f"Unknown MoE-Suika format {encoded.format!r}")
    if encoded.layout != device_draft.layout or encoded.group_size != device_draft.group_size:
        raise MoESuikaIntegrityError(
            f"Layout mismatch between sidecar ({encoded.layout}, g={encoded.group_size}) and device draft "
            f"({device_draft.layout}, g={device_draft.group_size})"
        )
    if encoded.shape != device_draft.shape or encoded.numel != device_draft.numel:
        raise MoESuikaIntegrityError(
            f"Shape mismatch between sidecar ({encoded.shape}) and device draft ({device_draft.shape})"
        )
    if encoded.scale_dtype != device_draft.scale_dtype:
        raise MoESuikaIntegrityError(
            f"Scale dtype mismatch between sidecar ({encoded.scale_dtype}) and device draft ({device_draft.scale_dtype})"
        )
    if encoded.draft_sha256 != device_draft.draft_sha256:
        raise MoESuikaIntegrityError(
            f"W4 draft digest mismatch: sidecar expects {encoded.draft_sha256[:16]}..., "
            f"got {device_draft.draft_sha256[:16]}..."
        )

    dev = device_draft.device
    dp = get_device_permutation(device_draft.shape, device_draft.layout, dev) if dev_perm is None else dev_perm
    if (
        dp.name != encoded.permutation_name
        or dp.layout != encoded.layout
        or dp.shape != encoded.shape
        or dp.numel != encoded.numel
    ):
        raise MoESuikaIntegrityError(
            f"Storage permutation mismatch: sidecar expects ({encoded.permutation_name!r}, {encoded.layout}, "
            f"shape={encoded.shape}, numel={encoded.numel}), got ({dp.name!r}, {dp.layout}, "
            f"shape={dp.shape}, numel={dp.numel})"
        )

    if payload_host is None:
        raw_bytes = encoded.payload
        if not raw_bytes and encoded.compressed_bytes > 0:
            raise MoESuikaIntegrityError(
                "Metadata-only SuikaEncodedTensor has no inline payload; pass payload_host=..."
            )
        if verify_sha256:
            actual_payload_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_payload_sha != encoded.payload_sha256:
                raise MoESuikaIntegrityError(
                    f"Sidecar payload SHA-256 mismatch: expected {encoded.payload_sha256}, got {actual_payload_sha}"
                )
        _, n_escaped = _parse_and_validate_payload_header(
            raw_bytes[:24], len(raw_bytes), fmt=encoded.format, device_draft=device_draft
        )
        host_u8 = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy())
    else:
        host_u8 = payload_host.contiguous()
        total_len = int(host_u8.numel())
        host_np = host_u8.numpy()
        hdr_bytes = host_np[:24].tobytes()
        if verify_sha256:
            actual_payload_sha = hashlib.sha256(memoryview(host_np)).hexdigest()
            if actual_payload_sha != encoded.payload_sha256:
                raise MoESuikaIntegrityError(
                    f"Sidecar payload SHA-256 mismatch: expected {encoded.payload_sha256}, got {actual_payload_sha}"
                )
        _, n_escaped = _parse_and_validate_payload_header(
            hdr_bytes, total_len, fmt=encoded.format, device_draft=device_draft
        )

    if dev.type == "cuda":
        payload_dev = host_u8.to(dev, non_blocking=False)
        actual_cuda_h2d_bytes = int(host_u8.numel() * host_u8.element_size())
    else:
        payload_dev = host_u8
        actual_cuda_h2d_bytes = 0

    restored = decode_bf16_payload_torch(
        payload_dev,
        device_draft,
        fmt=encoded.format,
        n_escaped=n_escaped,
        dev_perm=dp,
        strict_bounds_check=verify_sha256,
    )

    if verify_sha256:
        restored_u16, _, _ = bf16_to_raw_u16(restored)
        actual_bf16_sha = sha256_bf16_u16(restored_u16)
        if actual_bf16_sha != encoded.raw_bf16_sha256:
            raise MoESuikaIntegrityError(
                f"Restored BF16 SHA-256 bit-exactness check failed: expected {encoded.raw_bf16_sha256}, "
                f"got {actual_bf16_sha}"
            )

    return restored, actual_cuda_h2d_bytes


# ---------------------------------------------------------------------------
# 5. Scale-Anchored Lossless Codec (Compact & Parallel) + Offline Sidecar/Draft I/O
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SuikaEncodedTensor:
    """Lossless MoE-Suika residual sidecar for one BF16 tensor (Compact or Parallel format)."""

    format: str
    layout: str
    group_size: int
    scale_dtype: str
    center_exp_offset: int
    permutation_name: str
    shape: tuple[int, ...]
    numel: int
    uncompressed_bytes: int
    compressed_bytes: int
    bpw: float
    escape_count: int
    escape_rate: float
    raw_bf16_sha256: str
    payload_sha256: str
    draft_sha256: str
    payload: bytes
    tensor_name: str | None = None

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes <= 0:
            return 1.0
        return float(self.uncompressed_bytes) / float(self.compressed_bytes)

    @property
    def h2d_reduction_ratio(self) -> float:
        if self.uncompressed_bytes <= 0:
            return 0.0
        return 1.0 - (float(self.compressed_bytes) / float(self.uncompressed_bytes))

    def without_payload(self) -> SuikaEncodedTensor:
        """Return a metadata-only copy with ``payload=b''`` so host RAM never duplicates pinned payload slabs."""
        if not self.payload:
            return self
        return SuikaEncodedTensor(
            format=self.format,
            layout=self.layout,
            group_size=self.group_size,
            scale_dtype=self.scale_dtype,
            center_exp_offset=self.center_exp_offset,
            permutation_name=self.permutation_name,
            shape=self.shape,
            numel=self.numel,
            uncompressed_bytes=self.uncompressed_bytes,
            compressed_bytes=self.compressed_bytes,
            bpw=self.bpw,
            escape_count=self.escape_count,
            escape_rate=self.escape_rate,
            raw_bf16_sha256=self.raw_bf16_sha256,
            payload_sha256=self.payload_sha256,
            draft_sha256=self.draft_sha256,
            payload=b"",
            tensor_name=self.tensor_name,
        )

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SIDECAR_VERSION,
            "format": self.format,
            "layout": self.layout,
            "group_size": int(self.group_size),
            "scale_dtype": self.scale_dtype,
            "center_exp_offset": int(self.center_exp_offset),
            "permutation": self.permutation_name,
            "shape": [int(d) for d in self.shape],
            "numel": int(self.numel),
            "uncompressed_bytes": int(self.uncompressed_bytes),
            "compressed_bytes": int(self.compressed_bytes),
            "bpw": float(self.bpw),
            "compression_ratio": round(self.compression_ratio, 6),
            "h2d_reduction_ratio": round(self.h2d_reduction_ratio, 6),
            "escape_count": int(self.escape_count),
            "escape_rate": float(self.escape_rate),
            "raw_bf16_sha256": self.raw_bf16_sha256,
            "payload_sha256": self.payload_sha256,
            "draft_sha256": self.draft_sha256,
            "tensor_name": self.tensor_name,
        }


# Compact payload header: magic(4s), version(B), center_exp_offset(B), reserved(H), numel(Q), n_escaped(Q) = 24 bytes
_COMPACT_HEADER_STRUCT = struct.Struct("<4sBBHQQ")
# Parallel payload header: magic(4s), version(B), center_exp_offset(B), tile_size(H), numel(Q), n_escaped(Q) = 24 bytes
_PARALLEL_HEADER_STRUCT = struct.Struct("<4sBBHQQ")


def _encode_compact_payload(
    raw_storage_u16: np.ndarray,
    q_storage: np.ndarray,
    anchor_sign: np.ndarray,
    anchor_mag: np.ndarray,
) -> tuple[bytes, int]:
    """Encode BF16 residuals in draft-conditioned multi-tier Compact bit-packed wire format."""
    n = int(raw_storage_u16.size)
    if n == 0:
        return _COMPACT_HEADER_STRUCT.pack(_COMPACT_MAGIC, _PAYLOAD_VERSION, CENTER_EXPONENT_OFFSET, 0, 0, 0), 0

    upper12, lower4 = split_bf16_words(raw_storage_u16)
    sign = ((upper12 >> np.uint16(11)) & np.uint16(1)).astype(np.uint8)
    mag = (upper12 & np.uint16(0x07FF)).astype(np.int32)
    exp = ((upper12 >> np.uint16(3)) & np.uint16(0xFF)).astype(np.uint8)
    is_special = (exp == np.uint8(0)) | (exp == np.uint8(0xFF))

    c = q_storage.astype(np.int32) - CENTER_QUANT_CODE
    abs_c = np.abs(c)
    delta = mag - anchor_mag

    b_a = abs_c >= 5
    b_b = (abs_c >= 2) & (abs_c <= 4)
    b_c = abs_c == 1
    b_d = abs_c == 0

    ok_a = b_a & (~is_special) & (sign == anchor_sign) & (delta >= -1) & (delta <= 1)
    ok_b = b_b & (~is_special) & (sign == anchor_sign) & (delta >= -3) & (delta <= 3)
    ok_c = b_c & (~is_special) & (sign == anchor_sign) & (delta >= -9) & (delta <= 5)
    ok_d = b_d & (~is_special) & (delta >= -22) & (delta <= 8)

    escaped = ~(ok_a | ok_b | ok_c | ok_d)
    n_escaped = int(np.count_nonzero(escaped))

    codes_a = np.where(ok_a[b_a], delta[b_a] + 1, 3).astype(np.uint8)
    codes_b = np.where(ok_b[b_b], delta[b_b] + 3, 7).astype(np.uint8)
    codes_c = np.where(ok_c[b_c], delta[b_c] + 9, 15).astype(np.uint8)
    d_mag_code = np.where(ok_d[b_d], delta[b_d] + 22, 31).astype(np.uint8)
    d_sign_bit = np.where(ok_d[b_d], sign[b_d], np.uint8(0)).astype(np.uint8)
    codes_d = (d_sign_bit << np.uint8(5)) | d_mag_code

    stream_a = _pack_2bit(codes_a)
    stream_b = _pack_3bit(codes_b)
    stream_c = _pack_4bit(codes_c)
    stream_d = _pack_6bit(codes_d)
    stream_l = _pack_4bit(lower4[~escaped])
    stream_esc = np.ascontiguousarray(raw_storage_u16[escaped], dtype="<u2").tobytes()

    header = _COMPACT_HEADER_STRUCT.pack(
        _COMPACT_MAGIC, _PAYLOAD_VERSION, CENTER_EXPONENT_OFFSET, 0, n, n_escaped
    )
    payload = b"".join((header, stream_a, stream_b, stream_c, stream_d, stream_l, stream_esc))
    return payload, n_escaped


def _decode_compact_payload(
    payload: bytes,
    q_storage: np.ndarray,
    anchor_sign: np.ndarray,
    anchor_mag: np.ndarray,
) -> np.ndarray:
    """Decode Compact wire payload into raw BF16 ``uint16`` values in storage order ``pi`` (NumPy reference)."""
    if len(payload) < _COMPACT_HEADER_STRUCT.size:
        raise MoESuikaIntegrityError(
            f"Truncated Compact payload header: {len(payload)} < {_COMPACT_HEADER_STRUCT.size} bytes"
        )
    magic, version, center_off, reserved, n, n_escaped = _COMPACT_HEADER_STRUCT.unpack_from(payload, 0)
    if magic != _COMPACT_MAGIC:
        raise MoESuikaIntegrityError(f"Invalid Compact payload magic: {magic!r}")
    if version != _PAYLOAD_VERSION:
        raise MoESuikaIntegrityError(f"Unsupported Compact payload version: {version}")
    if center_off != CENTER_EXPONENT_OFFSET or reserved != 0:
        raise MoESuikaIntegrityError(
            f"Invalid Compact header parameters: center_exp_offset={center_off}, reserved={reserved}"
        )
    if int(n) != int(q_storage.size):
        raise MoESuikaIntegrityError(f"Compact numel mismatch: header={n}, draft={q_storage.size}")
    if n == 0:
        if len(payload) != _COMPACT_HEADER_STRUCT.size or n_escaped != 0:
            raise MoESuikaIntegrityError("Non-empty trailing bytes in empty Compact payload")
        return np.empty(0, dtype="<u2")
    if n_escaped > n:
        raise MoESuikaIntegrityError(f"Compact n_escaped ({n_escaped}) exceeds numel ({n})")

    c = q_storage.astype(np.int32) - CENTER_QUANT_CODE
    abs_c = np.abs(c)
    b_a = abs_c >= 5
    b_b = (abs_c >= 2) & (abs_c <= 4)
    b_c = abs_c == 1
    b_d = abs_c == 0

    n_a = int(np.count_nonzero(b_a))
    n_b = int(np.count_nonzero(b_b))
    n_c = int(np.count_nonzero(b_c))
    n_d = int(np.count_nonzero(b_d))
    n_non_esc = int(n - n_escaped)

    len_a = (n_a + 3) // 4
    len_b = (n_b * 3 + 7) // 8
    len_c = (n_c + 1) // 2
    len_d = (n_d * 6 + 7) // 8
    len_l = (n_non_esc + 1) // 2
    len_esc = int(n_escaped) * 2
    expected_total = _COMPACT_HEADER_STRUCT.size + len_a + len_b + len_c + len_d + len_l + len_esc
    if len(payload) != expected_total:
        raise MoESuikaIntegrityError(
            f"Compact payload size mismatch: expected {expected_total} bytes, got {len(payload)}"
        )

    mv = memoryview(payload)
    pos = _COMPACT_HEADER_STRUCT.size
    codes_a = _unpack_2bit(mv[pos : pos + len_a], n_a)
    pos += len_a
    codes_b = _unpack_3bit(mv[pos : pos + len_b], n_b)
    pos += len_b
    codes_c = _unpack_4bit(mv[pos : pos + len_c], n_c)
    pos += len_c
    codes_d = _unpack_6bit(mv[pos : pos + len_d], n_d)
    pos += len_d
    lower4_non_esc = _unpack_4bit(mv[pos : pos + len_l], n_non_esc)
    pos += len_l
    esc_u16 = np.frombuffer(mv[pos : pos + len_esc], dtype="<u2")

    escaped = np.zeros(n, dtype=bool)
    delta = np.zeros(n, dtype=np.int32)
    sign_out = anchor_sign.copy()

    if n_a > 0:
        esc_a = codes_a == np.uint8(3)
        escaped[b_a] = esc_a
        delta[b_a] = codes_a.astype(np.int32) - 1
    if n_b > 0:
        esc_b = codes_b == np.uint8(7)
        escaped[b_b] = esc_b
        delta[b_b] = codes_b.astype(np.int32) - 3
    if n_c > 0:
        esc_c = codes_c == np.uint8(15)
        escaped[b_c] = esc_c
        delta[b_c] = codes_c.astype(np.int32) - 9
    if n_d > 0:
        d_mag = codes_d & np.uint8(0x1F)
        esc_d = d_mag == np.uint8(31)
        escaped[b_d] = esc_d
        delta[b_d] = d_mag.astype(np.int32) - 22
        sign_out[b_d] = (codes_d >> np.uint8(5)) & np.uint8(1)

    actual_esc = int(np.count_nonzero(escaped))
    if actual_esc != int(n_escaped):
        raise MoESuikaIntegrityError(
            f"Compact escape count mismatch: header={n_escaped}, decoded={actual_esc}"
        )

    out_u16 = np.empty(n, dtype="<u2")
    non_esc = ~escaped
    if n_non_esc > 0:
        mag_rec = anchor_mag[non_esc] + delta[non_esc]
        if int(mag_rec.min()) < 0x008 or int(mag_rec.max()) > 0x07F7:
            raise MoESuikaIntegrityError(
                f"Corrupted Compact residual decoded out-of-range BF16 magnitude "
                f"[{int(mag_rec.min())}, {int(mag_rec.max())}]"
            )
        out_u16[non_esc] = (
            (sign_out[non_esc].astype(np.uint16) << np.uint16(15))
            | (mag_rec.astype(np.uint16) << np.uint16(4))
            | lower4_non_esc.astype(np.uint16)
        )
    if n_escaped > 0:
        out_u16[escaped] = esc_u16
    return out_u16


def _encode_parallel_payload(
    raw_storage_u16: np.ndarray,
    q_storage: np.ndarray,
    anchor_sign: np.ndarray,
    anchor_mag: np.ndarray,
) -> tuple[bytes, int]:
    """Encode BF16 residuals in 256-lane tiled, 1-byte/lane Parallel wire format."""
    n = int(raw_storage_u16.size)
    if n == 0:
        return (
            _PARALLEL_HEADER_STRUCT.pack(
                _PARALLEL_MAGIC, _PAYLOAD_VERSION, CENTER_EXPONENT_OFFSET, PARALLEL_TILE_SIZE, 0, 0
            ),
            0,
        )

    upper12, lower4 = split_bf16_words(raw_storage_u16)
    sign = ((upper12 >> np.uint16(11)) & np.uint16(1)).astype(np.uint8)
    mag = (upper12 & np.uint16(0x07FF)).astype(np.int32)
    exp = ((upper12 >> np.uint16(3)) & np.uint16(0xFF)).astype(np.uint8)
    is_special = (exp == np.uint8(0)) | (exp == np.uint8(0xFF))

    is_center = q_storage == np.uint8(CENTER_QUANT_CODE)
    delta = mag - anchor_mag
    sign_ok = is_center | (sign == anchor_sign)
    ok = (~is_special) & sign_ok & (delta >= -7) & (delta <= 7)
    escaped = ~ok
    n_escaped = int(np.count_nonzero(escaped))

    code_4bit = np.where(ok, delta + 7, 15).astype(np.uint8)
    l_4bit = np.where(ok, lower4, np.uint8(0)).astype(np.uint8)
    lane_bytes = ((code_4bit << np.uint8(4)) | l_4bit).astype(np.uint8)

    n_tiles = (n + PARALLEL_TILE_SIZE - 1) // PARALLEL_TILE_SIZE
    pad = n_tiles * PARALLEL_TILE_SIZE - n
    esc_padded = np.pad(escaped, (0, pad), mode="constant", constant_values=False) if pad else escaped
    ctr_padded = np.pad(is_center, (0, pad), mode="constant", constant_values=False) if pad else is_center
    esc_per_tile = esc_padded.reshape(n_tiles, PARALLEL_TILE_SIZE).sum(axis=1, dtype=np.uint64)
    ctr_per_tile = ctr_padded.reshape(n_tiles, PARALLEL_TILE_SIZE).sum(axis=1, dtype=np.uint64)

    tile_offsets = np.empty((n_tiles, 2), dtype="<u4")
    if n_tiles > 0:
        tile_offsets[0, 0] = 0
        tile_offsets[0, 1] = 0
        if n_tiles > 1:
            esc_cum = np.cumsum(esc_per_tile[:-1], dtype=np.uint64)
            ctr_cum = np.cumsum(ctr_per_tile[:-1], dtype=np.uint64)
            if int(esc_cum[-1]) > 0xFFFFFFFF or int(ctr_cum[-1]) > 0xFFFFFFFF:
                raise OverflowError("Parallel tile offset exceeded uint32 range")
            tile_offsets[1:, 0] = esc_cum.astype("<u4")
            tile_offsets[1:, 1] = ctr_cum.astype("<u4")

    center_signs = _pack_1bit(sign[is_center])
    stream_esc = np.ascontiguousarray(raw_storage_u16[escaped], dtype="<u2").tobytes()

    header = _PARALLEL_HEADER_STRUCT.pack(
        _PARALLEL_MAGIC, _PAYLOAD_VERSION, CENTER_EXPONENT_OFFSET, PARALLEL_TILE_SIZE, n, n_escaped
    )
    payload = b"".join((header, tile_offsets.tobytes(), lane_bytes.tobytes(), center_signs, stream_esc))
    return payload, n_escaped


def _decode_parallel_payload(
    payload: bytes,
    q_storage: np.ndarray,
    anchor_sign: np.ndarray,
    anchor_mag: np.ndarray,
) -> np.ndarray:
    """Decode Parallel wire payload into raw BF16 ``uint16`` values in storage order ``pi`` (NumPy reference)."""
    if len(payload) < _PARALLEL_HEADER_STRUCT.size:
        raise MoESuikaIntegrityError(
            f"Truncated Parallel payload header: {len(payload)} < {_PARALLEL_HEADER_STRUCT.size} bytes"
        )
    magic, version, center_off, tile_size, n, n_escaped = _PARALLEL_HEADER_STRUCT.unpack_from(payload, 0)
    if magic != _PARALLEL_MAGIC:
        raise MoESuikaIntegrityError(f"Invalid Parallel payload magic: {magic!r}")
    if version != _PAYLOAD_VERSION:
        raise MoESuikaIntegrityError(f"Unsupported Parallel payload version: {version}")
    if center_off != CENTER_EXPONENT_OFFSET or tile_size != PARALLEL_TILE_SIZE:
        raise MoESuikaIntegrityError(
            f"Invalid Parallel header parameters: center_exp_offset={center_off}, tile_size={tile_size}"
        )
    if int(n) != int(q_storage.size):
        raise MoESuikaIntegrityError(f"Parallel numel mismatch: header={n}, draft={q_storage.size}")
    if n == 0:
        if len(payload) != _PARALLEL_HEADER_STRUCT.size or n_escaped != 0:
            raise MoESuikaIntegrityError("Non-empty trailing bytes in empty Parallel payload")
        return np.empty(0, dtype="<u2")
    if n_escaped > n:
        raise MoESuikaIntegrityError(f"Parallel n_escaped ({n_escaped}) exceeds numel ({n})")

    is_center = q_storage == np.uint8(CENTER_QUANT_CODE)
    n_center = int(np.count_nonzero(is_center))
    n_tiles = (int(n) + PARALLEL_TILE_SIZE - 1) // PARALLEL_TILE_SIZE

    len_tiles = n_tiles * 8
    len_lanes = int(n)
    len_ctr = (n_center + 7) // 8
    len_esc = int(n_escaped) * 2
    expected_total = _PARALLEL_HEADER_STRUCT.size + len_tiles + len_lanes + len_ctr + len_esc
    if len(payload) != expected_total:
        raise MoESuikaIntegrityError(
            f"Parallel payload size mismatch: expected {expected_total} bytes, got {len(payload)}"
        )

    mv = memoryview(payload)
    pos = _PARALLEL_HEADER_STRUCT.size
    tile_offsets = np.frombuffer(mv[pos : pos + len_tiles], dtype="<u4").reshape(n_tiles, 2)
    pos += len_tiles
    lane_bytes = np.frombuffer(mv[pos : pos + len_lanes], dtype=np.uint8)
    pos += len_lanes
    center_signs = _unpack_1bit(mv[pos : pos + len_ctr], n_center)
    pos += len_ctr
    esc_u16 = np.frombuffer(mv[pos : pos + len_esc], dtype="<u2")

    code_4bit = (lane_bytes >> np.uint8(4)) & np.uint8(0x0F)
    l_4bit = lane_bytes & np.uint8(0x0F)
    escaped = code_4bit == np.uint8(15)
    actual_esc = int(np.count_nonzero(escaped))
    if actual_esc != int(n_escaped):
        raise MoESuikaIntegrityError(
            f"Parallel escape count mismatch: header={n_escaped}, decoded={actual_esc}"
        )

    pad = n_tiles * PARALLEL_TILE_SIZE - int(n)
    esc_padded = np.pad(escaped, (0, pad), mode="constant", constant_values=False) if pad else escaped
    ctr_padded = np.pad(is_center, (0, pad), mode="constant", constant_values=False) if pad else is_center
    esc_per_tile = esc_padded.reshape(n_tiles, PARALLEL_TILE_SIZE).sum(axis=1, dtype=np.uint64)
    ctr_per_tile = ctr_padded.reshape(n_tiles, PARALLEL_TILE_SIZE).sum(axis=1, dtype=np.uint64)
    expected_tile_offsets = np.zeros((n_tiles, 2), dtype="<u4")
    if n_tiles > 1:
        expected_tile_offsets[1:, 0] = np.cumsum(esc_per_tile[:-1], dtype=np.uint64).astype("<u4")
        expected_tile_offsets[1:, 1] = np.cumsum(ctr_per_tile[:-1], dtype=np.uint64).astype("<u4")
    if not np.array_equal(tile_offsets, expected_tile_offsets):
        raise MoESuikaIntegrityError("Parallel tile offset table corrupted or inconsistent with lane ballot masks")

    sign_out = anchor_sign.copy()
    if n_center > 0:
        sign_out[is_center] = center_signs

    out_u16 = np.empty(int(n), dtype="<u2")
    non_esc = ~escaped
    if int(np.count_nonzero(non_esc)) > 0:
        delta = code_4bit[non_esc].astype(np.int32) - 7
        mag_rec = anchor_mag[non_esc] + delta
        if int(mag_rec.min()) < 0x008 or int(mag_rec.max()) > 0x07F7:
            raise MoESuikaIntegrityError(
                f"Corrupted Parallel residual decoded out-of-range BF16 magnitude "
                f"[{int(mag_rec.min())}, {int(mag_rec.max())}]"
            )
        out_u16[non_esc] = (
            (sign_out[non_esc].astype(np.uint16) << np.uint16(15))
            | (mag_rec.astype(np.uint16) << np.uint16(4))
            | l_4bit[non_esc].astype(np.uint16)
        )
    if n_escaped > 0:
        out_u16[escaped] = esc_u16
    return out_u16


def encode_bf16_residual(
    weights: torch.Tensor | np.ndarray,
    draft: W4Draft | None = None,
    *,
    fmt: str = "compact",
    layout: str = "marlin_g128",
    scale_dtype: str | None = None,
    tensor_name: str | None = None,
    permutation: StoragePermutation | None = None,
) -> tuple[SuikaEncodedTensor, W4Draft]:
    """Encode BF16 weights into a lossless MoE-Suika residual sidecar conditioned on W4 draft ``(Q, S)``."""
    norm_fmt = str(fmt).strip().lower()
    if norm_fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported MoE-Suika format {fmt!r}; expected one of {SUPPORTED_FORMATS}")

    raw_logical_u16, shape, _ = bf16_to_raw_u16(weights)
    numel = int(raw_logical_u16.size)

    if draft is None:
        eff_draft = quantize_w4_draft(weights, layout=layout, scale_dtype=scale_dtype)
    else:
        eff_draft = draft
        if eff_draft.shape != shape or eff_draft.numel != numel:
            raise ValueError(
                f"Draft shape {eff_draft.shape} (numel={eff_draft.numel}) does not match weights shape "
                f"{shape} (numel={numel})"
            )

    perm = build_storage_permutation(shape, eff_draft.layout) if permutation is None else permutation
    if not perm.verify_bijection():
        raise MoESuikaIntegrityError("StoragePermutation failed bijection verification")
    if perm.numel != numel or perm.layout != eff_draft.layout:
        raise ValueError(
            f"Permutation ({perm.layout}, numel={perm.numel}) does not match draft ({eff_draft.layout}, numel={numel})"
        )
    if eff_draft.permutation_name is not None and eff_draft.permutation_name != perm.name:
        raise MoESuikaIntegrityError(
            f"Draft permutation {eff_draft.permutation_name!r} does not match supplied permutation {perm.name!r}"
        )
    raw_storage_u16 = perm.to_storage(raw_logical_u16)
    q_storage = eff_draft.unpack_q_storage()
    _, anchor_sign, anchor_mag = compute_w4_anchor_upper12(eff_draft, permutation=perm)

    if norm_fmt == "compact":
        payload, n_escaped = _encode_compact_payload(raw_storage_u16, q_storage, anchor_sign, anchor_mag)
    else:
        payload, n_escaped = _encode_parallel_payload(raw_storage_u16, q_storage, anchor_sign, anchor_mag)

    raw_sha = sha256_bf16_u16(raw_logical_u16)
    payload_sha = hashlib.sha256(payload).hexdigest()
    uncompressed_bytes = numel * 2
    compressed_bytes = len(payload)
    bpw = (compressed_bytes * 8.0 / numel) if numel > 0 else 0.0
    esc_rate = (n_escaped / float(numel)) if numel > 0 else 0.0

    encoded = SuikaEncodedTensor(
        format=norm_fmt,
        layout=eff_draft.layout,
        group_size=eff_draft.group_size,
        scale_dtype=eff_draft.scale_dtype,
        center_exp_offset=CENTER_EXPONENT_OFFSET,
        permutation_name=perm.name,
        shape=shape,
        numel=numel,
        uncompressed_bytes=uncompressed_bytes,
        compressed_bytes=compressed_bytes,
        bpw=bpw,
        escape_count=n_escaped,
        escape_rate=esc_rate,
        raw_bf16_sha256=raw_sha,
        payload_sha256=payload_sha,
        draft_sha256=eff_draft.draft_sha256,
        payload=payload,
        tensor_name=tensor_name,
    )
    return encoded, eff_draft


def restore_bf16_u16(
    encoded: SuikaEncodedTensor,
    draft: W4Draft,
    *,
    verify_sha256: bool = True,
    permutation: StoragePermutation | None = None,
) -> np.ndarray:
    """Restore raw 16-bit BF16 words (``np.ndarray[uint16]`` of ``encoded.shape``) using the NumPy reference."""
    if encoded.format not in SUPPORTED_FORMATS:
        raise MoESuikaIntegrityError(f"Unknown MoE-Suika format {encoded.format!r}")
    if encoded.layout != draft.layout or encoded.group_size != draft.group_size:
        raise MoESuikaIntegrityError(
            f"Layout mismatch between sidecar ({encoded.layout}, g={encoded.group_size}) and draft "
            f"({draft.layout}, g={draft.group_size})"
        )
    if encoded.shape != draft.shape or encoded.numel != draft.numel:
        raise MoESuikaIntegrityError(
            f"Shape mismatch between sidecar ({encoded.shape}) and draft ({draft.shape})"
        )
    if encoded.scale_dtype != draft.scale_dtype:
        raise MoESuikaIntegrityError(
            f"Scale dtype mismatch between sidecar ({encoded.scale_dtype}) and draft ({draft.scale_dtype})"
        )
    if encoded.draft_sha256 != draft.draft_sha256:
        raise MoESuikaIntegrityError(
            f"W4 draft digest mismatch: sidecar expects {encoded.draft_sha256[:16]}..., "
            f"got {draft.draft_sha256[:16]}..."
        )
    if verify_sha256:
        actual_payload_sha = hashlib.sha256(encoded.payload).hexdigest()
        if actual_payload_sha != encoded.payload_sha256:
            raise MoESuikaIntegrityError(
                f"Sidecar payload SHA-256 mismatch: expected {encoded.payload_sha256}, got {actual_payload_sha}"
            )

    perm = build_storage_permutation(encoded.shape, encoded.layout) if permutation is None else permutation
    if perm.name != encoded.permutation_name:
        raise MoESuikaIntegrityError(
            f"Storage permutation mismatch: sidecar uses {encoded.permutation_name!r}, "
            f"decoder constructed {perm.name!r}"
        )

    q_storage = draft.unpack_q_storage()
    _, anchor_sign, anchor_mag = compute_w4_anchor_upper12(draft, permutation=perm)

    if encoded.format == "compact":
        raw_storage_u16 = _decode_compact_payload(encoded.payload, q_storage, anchor_sign, anchor_mag)
    else:
        raw_storage_u16 = _decode_parallel_payload(encoded.payload, q_storage, anchor_sign, anchor_mag)

    raw_logical_u16 = perm.to_logical(raw_storage_u16)
    if verify_sha256:
        actual_bf16_sha = sha256_bf16_u16(raw_logical_u16)
        if actual_bf16_sha != encoded.raw_bf16_sha256:
            raise MoESuikaIntegrityError(
                f"Restored BF16 SHA-256 bit-exactness check failed: expected {encoded.raw_bf16_sha256}, "
                f"got {actual_bf16_sha}"
            )
    return raw_logical_u16.reshape(encoded.shape)


def restore_bf16_tensor(
    encoded: SuikaEncodedTensor,
    draft: W4Draft,
    *,
    device: Any = "cpu",
    verify_sha256: bool = True,
    permutation: StoragePermutation | None = None,
) -> torch.Tensor:
    """Restore a bit-exact ``torch.bfloat16`` tensor from ``(encoded, draft)`` on ``device``."""
    dev = torch.device(device)
    if dev.type == "cuda":
        dev_draft = upload_w4_draft_to_device(draft, dev)
        dev_perm = build_device_permutation(permutation, dev) if permutation is not None else None
        restored, _ = restore_bf16_tensor_on_device(
            encoded, dev_draft, dev_perm=dev_perm, verify_sha256=verify_sha256
        )
        return restored
    raw_u16 = restore_bf16_u16(encoded, draft, verify_sha256=verify_sha256, permutation=permutation)
    return raw_u16_to_bf16_tensor(raw_u16, encoded.shape, device=dev)


# Sidecar binary framing: magic(8s), version(I), meta_len(I), payload_len(Q) = 24 bytes
_SIDECAR_HEADER_STRUCT = struct.Struct("<8sIIQ")
# W4Draft binary framing: magic(8s), version(I), meta_len(I), q_len(Q), scales_len(Q) = 32 bytes
_W4DRAFT_HEADER_STRUCT = struct.Struct("<8sIIQQ")


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(staged, target)
    except BaseException:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)
        raise


def save_sidecar(path: str | Path, encoded: SuikaEncodedTensor) -> dict[str, Any]:
    """Atomically write an offline MoE-Suika residual sidecar artifact with metadata and SHA-256 digests."""
    target = Path(path)
    meta = encoded.metadata_dict()
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header = _SIDECAR_HEADER_STRUCT.pack(SIDECAR_MAGIC, SIDECAR_VERSION, len(meta_bytes), len(encoded.payload))
    _atomic_write_bytes(target, header + meta_bytes + encoded.payload)
    return {**meta, "sidecar_path": str(target), "file_bytes": len(header) + len(meta_bytes) + len(encoded.payload)}


def load_sidecar(path: str | Path, *, verify_payload_sha256: bool = True) -> SuikaEncodedTensor:
    """Load an offline MoE-Suika residual sidecar artifact with strict framing, type, and SHA-256 validation."""
    target = Path(path)
    data = target.read_bytes()
    if len(data) < _SIDECAR_HEADER_STRUCT.size:
        raise MoESuikaIntegrityError(
            f"Truncated MoE-Suika sidecar file {target}: {len(data)} < {_SIDECAR_HEADER_STRUCT.size} bytes"
        )
    magic, version, meta_len, payload_len = _SIDECAR_HEADER_STRUCT.unpack_from(data, 0)
    if magic != SIDECAR_MAGIC:
        raise MoESuikaIntegrityError(f"Invalid MoE-Suika sidecar magic in {target}: {magic!r}")
    if version != SIDECAR_VERSION:
        raise MoESuikaIntegrityError(f"Unsupported MoE-Suika sidecar version {version} in {target}")
    expected_len = _SIDECAR_HEADER_STRUCT.size + meta_len + payload_len
    if len(data) != expected_len:
        raise MoESuikaIntegrityError(
            f"Corrupted sidecar file length in {target}: expected {expected_len} bytes, got {len(data)}"
        )

    meta_start = _SIDECAR_HEADER_STRUCT.size
    meta_end = meta_start + meta_len
    try:
        meta = json.loads(data[meta_start:meta_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MoESuikaIntegrityError(f"Corrupted sidecar metadata JSON in {target}: {exc}") from exc
    if not isinstance(meta, dict):
        raise MoESuikaIntegrityError(f"Sidecar metadata must be a JSON object in {target}")

    required_keys = (
        "format",
        "layout",
        "group_size",
        "scale_dtype",
        "center_exp_offset",
        "permutation",
        "shape",
        "numel",
        "uncompressed_bytes",
        "compressed_bytes",
        "escape_count",
        "raw_bf16_sha256",
        "payload_sha256",
        "draft_sha256",
    )
    missing = [k for k in required_keys if k not in meta]
    if missing:
        raise MoESuikaIntegrityError(f"Sidecar metadata in {target} missing required keys: {missing}")

    ctx = str(target)
    raw_shape = meta["shape"]
    if not isinstance(raw_shape, list):
        raise MoESuikaIntegrityError(f"Sidecar shape in {ctx} must be a list of integers")
    shape = tuple(_require_json_int(d, "shape[]", ctx) for d in raw_shape)
    if any(d < 0 for d in shape):
        raise MoESuikaIntegrityError(f"Sidecar shape dimensions must be non-negative in {ctx}: {shape}")

    group_size = _require_json_int(meta["group_size"], "group_size", ctx)
    center_exp_offset = _require_json_int(meta["center_exp_offset"], "center_exp_offset", ctx)
    numel = _require_json_int(meta["numel"], "numel", ctx)
    uncompressed_bytes = _require_json_int(meta["uncompressed_bytes"], "uncompressed_bytes", ctx)
    compressed_bytes = _require_json_int(meta["compressed_bytes"], "compressed_bytes", ctx)
    escape_count = _require_json_int(meta["escape_count"], "escape_count", ctx)

    expected_numel = int(math.prod(shape)) if shape else 1
    if numel != expected_numel or uncompressed_bytes != numel * 2 or escape_count < 0 or escape_count > numel:
        raise MoESuikaIntegrityError(
            f"Sidecar size/count invariant failed in {ctx}: shape={shape}, numel={numel}, "
            f"uncompressed_bytes={uncompressed_bytes}, escape_count={escape_count}"
        )

    payload = data[meta_end:]
    if len(payload) != compressed_bytes:
        raise MoESuikaIntegrityError(
            f"Sidecar compressed_bytes mismatch in {ctx}: metadata={compressed_bytes}, actual={len(payload)}"
        )
    if verify_payload_sha256:
        actual_sha = hashlib.sha256(payload).hexdigest()
        if actual_sha != str(meta["payload_sha256"]):
            raise MoESuikaIntegrityError(
                f"Sidecar payload SHA-256 mismatch in {ctx}: expected {meta['payload_sha256']}, got {actual_sha}"
            )

    bpw = (compressed_bytes * 8.0 / numel) if numel > 0 else 0.0
    escape_rate = (escape_count / float(numel)) if numel > 0 else 0.0

    return SuikaEncodedTensor(
        format=str(meta["format"]),
        layout=str(meta["layout"]),
        group_size=group_size,
        scale_dtype=str(meta["scale_dtype"]),
        center_exp_offset=center_exp_offset,
        permutation_name=str(meta["permutation"]),
        shape=shape,
        numel=numel,
        uncompressed_bytes=uncompressed_bytes,
        compressed_bytes=compressed_bytes,
        bpw=bpw,
        escape_count=escape_count,
        escape_rate=escape_rate,
        raw_bf16_sha256=str(meta["raw_bf16_sha256"]),
        payload_sha256=str(meta["payload_sha256"]),
        draft_sha256=str(meta["draft_sha256"]),
        payload=payload,
        tensor_name=(None if meta.get("tensor_name") is None else str(meta["tensor_name"])),
    )


def save_w4_draft(path: str | Path, draft: W4Draft) -> dict[str, Any]:
    """Atomically write an offline :class:`W4Draft` binary artifact paired with a residual sidecar."""
    target = Path(path)
    scales_bytes = np.ascontiguousarray(draft.scales_u16, dtype="<u2").tobytes()
    meta: dict[str, Any] = {
        "schema_version": W4DRAFT_VERSION,
        "layout": draft.layout,
        "group_size": int(draft.group_size),
        "scale_dtype": draft.scale_dtype,
        "shape": [int(d) for d in draft.shape],
        "numel": int(draft.numel),
        "draft_sha256": draft.draft_sha256,
    }
    if draft.permutation_name is not None:
        meta["permutation_name"] = draft.permutation_name
    meta_bytes = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header = _W4DRAFT_HEADER_STRUCT.pack(
        W4DRAFT_MAGIC, W4DRAFT_VERSION, len(meta_bytes), len(draft.packed_q), len(scales_bytes)
    )
    _atomic_write_bytes(target, header + meta_bytes + draft.packed_q + scales_bytes)
    return {**meta, "draft_path": str(target), "file_bytes": len(header) + len(meta_bytes) + len(draft.packed_q) + len(scales_bytes)}


def load_w4_draft(path: str | Path) -> W4Draft:
    """Load an offline :class:`W4Draft` artifact and verify framing and SHA-256 digest."""
    target = Path(path)
    data = target.read_bytes()
    if len(data) < _W4DRAFT_HEADER_STRUCT.size:
        raise MoESuikaIntegrityError(
            f"Truncated W4Draft file {target}: {len(data)} < {_W4DRAFT_HEADER_STRUCT.size} bytes"
        )
    magic, version, meta_len, q_len, scales_len = _W4DRAFT_HEADER_STRUCT.unpack_from(data, 0)
    if magic != W4DRAFT_MAGIC:
        raise MoESuikaIntegrityError(f"Invalid W4Draft magic in {target}: {magic!r}")
    if version != W4DRAFT_VERSION:
        raise MoESuikaIntegrityError(f"Unsupported W4Draft version {version} in {target}")
    expected_len = _W4DRAFT_HEADER_STRUCT.size + meta_len + q_len + scales_len
    if len(data) != expected_len or (scales_len % 2) != 0:
        raise MoESuikaIntegrityError(f"Corrupted W4Draft file length in {target}")

    meta_start = _W4DRAFT_HEADER_STRUCT.size
    meta_end = meta_start + meta_len
    try:
        meta = json.loads(data[meta_start:meta_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MoESuikaIntegrityError(f"Corrupted W4Draft metadata JSON in {target}: {exc}") from exc
    if not isinstance(meta, dict):
        raise MoESuikaIntegrityError(f"W4Draft metadata must be a JSON object in {target}")

    ctx = str(target)
    for k in ("layout", "group_size", "scale_dtype", "shape", "numel", "draft_sha256"):
        if k not in meta:
            raise MoESuikaIntegrityError(f"W4Draft metadata in {ctx} missing required key {k!r}")
    raw_shape = meta["shape"]
    if not isinstance(raw_shape, list):
        raise MoESuikaIntegrityError(f"W4Draft shape in {ctx} must be a list of integers")
    shape = tuple(_require_json_int(d, "shape[]", ctx) for d in raw_shape)
    numel = _require_json_int(meta["numel"], "numel", ctx)
    group_size = _require_json_int(meta["group_size"], "group_size", ctx)

    q_start = meta_end
    q_end = q_start + q_len
    packed_q = data[q_start:q_end]
    scales_u16 = np.frombuffer(data[q_end:], dtype="<u2").copy()
    return W4Draft(
        layout=str(meta["layout"]),
        group_size=group_size,
        scale_dtype=str(meta["scale_dtype"]),
        shape=shape,
        numel=numel,
        packed_q=packed_q,
        scales_u16=scales_u16,
        draft_sha256=str(meta["draft_sha256"]),
        permutation_name=(None if meta.get("permutation_name") is None else str(meta["permutation_name"])),
    )


def generate_offline_sidecar(
    weights: torch.Tensor | np.ndarray,
    sidecar_path: str | Path,
    *,
    draft_path: str | Path | None = None,
    fmt: str = "compact",
    layout: str = "marlin_g128",
    scale_dtype: str | None = None,
    tensor_name: str | None = None,
    verify_roundtrip: bool = True,
) -> tuple[SuikaEncodedTensor, W4Draft, dict[str, Any]]:
    """Offline workflow: quantize W4 draft, encode BF16 residual sidecar, persist atomically, and verify SHA-256."""
    encoded, draft = encode_bf16_residual(
        weights, fmt=fmt, layout=layout, scale_dtype=scale_dtype, tensor_name=tensor_name
    )
    save_meta = save_sidecar(sidecar_path, encoded)
    if draft_path is not None:
        draft_meta = save_w4_draft(draft_path, draft)
        save_meta["draft_path"] = draft_meta["draft_path"]
    if verify_roundtrip:
        reloaded = load_sidecar(sidecar_path, verify_payload_sha256=True)
        reloaded_draft = load_w4_draft(draft_path) if draft_path is not None else draft
        restored_u16 = restore_bf16_u16(reloaded, reloaded_draft, verify_sha256=True)
        orig_u16, orig_shape, _ = bf16_to_raw_u16(weights)
        if not np.array_equal(restored_u16.reshape(-1), orig_u16) or restored_u16.shape != orig_shape:
            raise MoESuikaIntegrityError("Offline sidecar roundtrip failed 16-bit equality verification")
    return encoded, draft, save_meta


# ---------------------------------------------------------------------------
# 6. Startup Probe R_io Auto-Selection (Eq.6-7)
# ---------------------------------------------------------------------------


def compute_r_io(
    cache_hit_rate_h0: float,
    compact_bytes_per_expert: float,
    pcie_bandwidth_bps: float,
    compact_decode_seconds: float,
) -> float:
    """Compute MoE-Suika Eq.6 IO-to-decode ratio ``R_io = (1 - h0) * b_C / (B_PCIe * t_C)`` (issue #1416)."""
    if isinstance(cache_hit_rate_h0, bool) or not isinstance(cache_hit_rate_h0, (int, float, np.number)):
        raise TypeError(
            f"cache_hit_rate_h0 must be a real number in [0, 1], got {type(cache_hit_rate_h0).__name__} "
            f"({cache_hit_rate_h0!r})"
        )
    h0 = float(cache_hit_rate_h0)
    if not math.isfinite(h0) or not (0.0 <= h0 <= 1.0):
        raise ValueError(f"cache_hit_rate_h0 must be in [0.0, 1.0], got {cache_hit_rate_h0!r}")

    b_c = _validate_positive_finite(compact_bytes_per_expert, "compact_bytes_per_expert")
    b_pcie = _validate_positive_finite(pcie_bandwidth_bps, "pcie_bandwidth_bps")
    t_c = _validate_positive_finite(compact_decode_seconds, "compact_decode_seconds")

    return float(((1.0 - h0) * b_c) / (b_pcie * t_c))


@dataclass(frozen=True)
class SuikaModeSelection:
    """Structured Eq.6-7 Compact vs Parallel selection + net-gain check vs standard BF16 offload."""

    mode: str
    r_io: float
    threshold: float
    regime: str
    cache_hit_rate_h0: float
    miss_rate: float
    compact_bytes_per_expert: float
    pcie_bandwidth_bps: float
    compact_decode_seconds: float
    amortized_transfer_seconds: float
    rationale: str
    parallel_bytes_per_expert: float | None = None
    parallel_decode_seconds: float | None = None
    uncompressed_bytes_per_expert: float | None = None
    extra_miss_overhead_seconds: float = 0.0
    suika_miss_seconds: float | None = None
    baseline_bf16_miss_seconds: float | None = None
    predicted_miss_speedup: float | None = None
    net_gain_positive: bool | None = None
    recommended_runtime_mode: str = ""
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if not self.recommended_runtime_mode:
            rec = self.mode if (self.net_gain_positive is not False) else "standard_bf16_offload"
            object.__setattr__(self, "recommended_runtime_mode", rec)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": "moe_suika_r_io_selection_eq6_eq7_v1",
            "reference": "arXiv:2612.32217",
            "mode": self.mode,
            "recommended_runtime_mode": self.recommended_runtime_mode,
            "net_gain_positive": self.net_gain_positive,
            "predicted_miss_speedup": (
                None if self.predicted_miss_speedup is None else round(float(self.predicted_miss_speedup), 6)
            ),
            "extra_miss_overhead_seconds": float(self.extra_miss_overhead_seconds),
            "suika_miss_seconds": self.suika_miss_seconds,
            "baseline_bf16_miss_seconds": self.baseline_bf16_miss_seconds,
            "fallback_reason": self.fallback_reason,
            "r_io": round(float(self.r_io), 6),
            "threshold": float(self.threshold),
            "regime": self.regime,
            "cache_hit_rate_h0": round(float(self.cache_hit_rate_h0), 6),
            "miss_rate": round(float(self.miss_rate), 6),
            "compact_bytes_per_expert": float(self.compact_bytes_per_expert),
            "pcie_bandwidth_bps": float(self.pcie_bandwidth_bps),
            "compact_decode_seconds": float(self.compact_decode_seconds),
            "amortized_transfer_seconds": float(self.amortized_transfer_seconds),
            "parallel_bytes_per_expert": self.parallel_bytes_per_expert,
            "parallel_decode_seconds": self.parallel_decode_seconds,
            "uncompressed_bytes_per_expert": self.uncompressed_bytes_per_expert,
            "rationale": self.rationale,
        }


def select_suika_mode(
    *,
    cache_hit_rate_h0: float,
    compact_bytes_per_expert: float,
    pcie_bandwidth_bps: float,
    compact_decode_seconds: float,
    threshold: float = DEFAULT_R_IO_THRESHOLD,
    parallel_bytes_per_expert: float | None = None,
    parallel_decode_seconds: float | None = None,
    uncompressed_bytes_per_expert: float | None = None,
    extra_miss_overhead_seconds: float = 0.0,
    forced_mode: str | None = None,
) -> SuikaModeSelection:
    """Select ``compact`` when ``R_io >= threshold`` (default 1.0), else ``parallel`` (Eq.6-7, issue #1416).

    When ``uncompressed_bytes_per_expert`` is provided, evaluates per-miss net gain against standard uncompressed
    BF16 offload: ``T_suika(x) = b_x / B_PCIe + t_x + extra_miss_overhead_seconds`` vs ``T_bf16 = b_BF16 / B_PCIe``.
    When ``forced_mode`` is None and the ``R_io``-selected mode has ``T_suika >= T_bf16``, checks whether the other
    format achieves ``T_suika < T_bf16`` before recommending ``standard_bf16_offload``.
    """
    thr = _validate_positive_finite(threshold, "threshold")
    if parallel_bytes_per_expert is not None:
        parallel_bytes_per_expert = _validate_positive_finite(
            parallel_bytes_per_expert, "parallel_bytes_per_expert"
        )
    if parallel_decode_seconds is not None:
        parallel_decode_seconds = _validate_positive_finite(parallel_decode_seconds, "parallel_decode_seconds")
    if uncompressed_bytes_per_expert is not None:
        uncompressed_bytes_per_expert = _validate_positive_finite(
            uncompressed_bytes_per_expert, "uncompressed_bytes_per_expert"
        )
    if isinstance(extra_miss_overhead_seconds, bool) or not isinstance(
        extra_miss_overhead_seconds, (int, float, np.number)
    ):
        raise TypeError(
            f"extra_miss_overhead_seconds must be a non-negative finite number, got {extra_miss_overhead_seconds!r}"
        )
    t_extra = float(extra_miss_overhead_seconds)
    if not math.isfinite(t_extra) or t_extra < 0.0:
        raise ValueError(f"extra_miss_overhead_seconds must be non-negative and finite, got {t_extra!r}")
    if forced_mode is not None and str(forced_mode).strip().lower() not in SUPPORTED_FORMATS:
        raise ValueError(f"forced_mode must be None or one of {SUPPORTED_FORMATS}, got {forced_mode!r}")

    r_io = compute_r_io(
        cache_hit_rate_h0=cache_hit_rate_h0,
        compact_bytes_per_expert=compact_bytes_per_expert,
        pcie_bandwidth_bps=pcie_bandwidth_bps,
        compact_decode_seconds=compact_decode_seconds,
    )
    h0 = float(cache_hit_rate_h0)
    miss_rate = 1.0 - h0
    amortized_xfer = (miss_rate * float(compact_bytes_per_expert)) / float(pcie_bandwidth_bps)

    if r_io >= thr:
        r_io_mode = "compact"
        regime = "io_bound"
        rationale = (
            f"R_io={r_io:.4f} >= {thr:.2f} (PCIe H2D transfer {amortized_xfer * 1e6:.2f} us >= "
            f"Compact decode {compact_decode_seconds * 1e6:.2f} us at h0={h0:.3f}, "
            f"B_PCIe={pcie_bandwidth_bps / 1e9:.2f} GB/s): selecting Compact to minimize H2D bytes."
        )
    else:
        r_io_mode = "parallel"
        regime = "decode_bound"
        rationale = (
            f"R_io={r_io:.4f} < {thr:.2f} (PCIe H2D transfer {amortized_xfer * 1e6:.2f} us < "
            f"Compact decode {compact_decode_seconds * 1e6:.2f} us at h0={h0:.3f}, "
            f"B_PCIe={pcie_bandwidth_bps / 1e9:.2f} GB/s): selecting Parallel for faster decode."
        )

    mode = str(forced_mode).strip().lower() if forced_mode is not None else r_io_mode
    suika_miss_s: float | None = None
    bf16_miss_s: float | None = None
    pred_speedup: float | None = None
    net_gain_positive: bool | None = None
    rec_runtime = mode
    fb_reason: str | None = None

    if uncompressed_bytes_per_expert is not None:
        bf16_miss_s = float(uncompressed_bytes_per_expert) / float(pcie_bandwidth_bps)
        compact_miss_s = (
            float(compact_bytes_per_expert) / float(pcie_bandwidth_bps) + float(compact_decode_seconds) + t_extra
        )
        parallel_miss_s = (
            (
                float(parallel_bytes_per_expert) / float(pcie_bandwidth_bps)
                + float(parallel_decode_seconds)
                + t_extra
            )
            if (parallel_bytes_per_expert is not None and parallel_decode_seconds is not None)
            else None
        )

        primary_miss_s = (
            compact_miss_s if (mode == "compact" or parallel_miss_s is None) else parallel_miss_s
        )
        suika_miss_s = primary_miss_s
        if primary_miss_s < bf16_miss_s:
            net_gain_positive = True
            rec_runtime = mode
        elif forced_mode is None and parallel_miss_s is not None:
            alt_mode = "parallel" if mode == "compact" else "compact"
            alt_miss_s = parallel_miss_s if alt_mode == "parallel" else compact_miss_s
            if alt_miss_s < bf16_miss_s:
                suika_miss_s = alt_miss_s
                net_gain_positive = True
                rec_runtime = alt_mode
                rationale = (
                    f"{rationale} Primary mode {mode!r} exceeded BF16 H2D ({primary_miss_s * 1e3:.3f}ms >= "
                    f"{bf16_miss_s * 1e3:.3f}ms), switching runtime recommendation to {alt_mode!r} "
                    f"({alt_miss_s * 1e3:.3f}ms < {bf16_miss_s * 1e3:.3f}ms)."
                )
            else:
                net_gain_positive = False
                rec_runtime = "standard_bf16_offload"
        else:
            net_gain_positive = False
            rec_runtime = "standard_bf16_offload"

        pred_speedup = bf16_miss_s / max(suika_miss_s, 1e-12)
        if not net_gain_positive:
            fb_reason = (
                f"slower_than_standard_bf16_offload(suika_miss={suika_miss_s * 1e3:.3f}ms >= "
                f"bf16_h2d={bf16_miss_s * 1e3:.3f}ms, predicted_speedup={pred_speedup:.3f}x)"
            )
            rationale = f"{rationale} Net-gain guard recommends standard_bf16_offload ({fb_reason})."

    return SuikaModeSelection(
        mode=mode,
        r_io=r_io,
        threshold=thr,
        regime=regime,
        cache_hit_rate_h0=h0,
        miss_rate=miss_rate,
        compact_bytes_per_expert=float(compact_bytes_per_expert),
        pcie_bandwidth_bps=float(pcie_bandwidth_bps),
        compact_decode_seconds=float(compact_decode_seconds),
        amortized_transfer_seconds=amortized_xfer,
        rationale=rationale,
        parallel_bytes_per_expert=parallel_bytes_per_expert,
        parallel_decode_seconds=parallel_decode_seconds,
        uncompressed_bytes_per_expert=uncompressed_bytes_per_expert,
        extra_miss_overhead_seconds=t_extra,
        suika_miss_seconds=suika_miss_s,
        baseline_bf16_miss_seconds=bf16_miss_s,
        predicted_miss_speedup=pred_speedup,
        net_gain_positive=net_gain_positive,
        recommended_runtime_mode=rec_runtime,
        fallback_reason=fb_reason,
    )


@dataclass(frozen=True)
class SuikaProbeResult:
    """Result of the <1s MoE-Suika startup probe (Eq.6-7 + net-gain check vs standard BF16 offload)."""

    selected_mode: str
    recommended_runtime_mode: str
    net_gain_positive: bool
    predicted_miss_speedup: float
    fallback_reason: str | None
    r_io: float
    layout: str
    selection: SuikaModeSelection
    decode_backend: str
    h0_source: str
    uncompressed_bytes_per_expert: int
    compact_bytes_per_expert: int
    parallel_bytes_per_expert: int
    compact_bpw: float
    parallel_bpw: float
    pcie_bandwidth_bps: float
    pcie_bandwidth_source: str
    compact_decode_seconds: float
    parallel_decode_seconds: float
    probe_elapsed_seconds: float
    bit_exact_verified: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": "moe_suika_startup_probe_v1",
            "reference": "arXiv:2612.32217",
            "selected_mode": self.selected_mode,
            "recommended_runtime_mode": self.recommended_runtime_mode,
            "net_gain_positive": bool(self.net_gain_positive),
            "predicted_miss_speedup": round(float(self.predicted_miss_speedup), 6),
            "fallback_reason": self.fallback_reason,
            "r_io": round(float(self.r_io), 6),
            "layout": self.layout,
            "decode_backend": self.decode_backend,
            "h0_source": self.h0_source,
            "selection": self.selection.to_dict(),
            "uncompressed_bytes_per_expert": int(self.uncompressed_bytes_per_expert),
            "compact_bytes_per_expert": int(self.compact_bytes_per_expert),
            "parallel_bytes_per_expert": int(self.parallel_bytes_per_expert),
            "compact_bpw": round(float(self.compact_bpw), 6),
            "parallel_bpw": round(float(self.parallel_bpw), 6),
            "pcie_bandwidth_bps": float(self.pcie_bandwidth_bps),
            "pcie_bandwidth_source": self.pcie_bandwidth_source,
            "compact_decode_seconds": float(self.compact_decode_seconds),
            "parallel_decode_seconds": float(self.parallel_decode_seconds),
            "probe_elapsed_seconds": round(float(self.probe_elapsed_seconds), 6),
            "bit_exact_verified": bool(self.bit_exact_verified),
            "rationale": self.rationale,
        }


def _measure_cuda_h2d_bandwidth_bps(
    nbytes: int,
    device: torch.device,
    *,
    warmup_iters: int = 1,
    probe_iters: int = 3,
) -> float:
    """Measure pinned host -> CUDA H2D transfer bandwidth in bytes/sec using a short probe buffer."""
    probe_bytes = max(int(nbytes), 4 * 1024 * 1024)
    host_buf = torch.empty(probe_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
    dev_buf = torch.empty(probe_bytes, dtype=torch.uint8, device=device)
    for _ in range(max(1, int(warmup_iters))):
        dev_buf.copy_(host_buf, non_blocking=False)
    torch.cuda.synchronize(device)
    iters = max(1, int(probe_iters))
    t0 = time.perf_counter()
    for _ in range(iters):
        dev_buf.copy_(host_buf, non_blocking=False)
    torch.cuda.synchronize(device)
    dt = max(time.perf_counter() - t0, 1e-9)
    return float(probe_bytes * iters) / dt


def probe_suika_codec_mode(
    *,
    sample_weights: torch.Tensor | np.ndarray | None = None,
    sample_shape: tuple[int, ...] = (256, 256),
    layout: str = "marlin_g128",
    scale_dtype: str | None = None,
    cache_hit_rate_h0: float = 0.5,
    h0_source: str = "explicit",
    pcie_bandwidth_bps: float | None = None,
    threshold: float = DEFAULT_R_IO_THRESHOLD,
    device: Any = None,
    warmup_iters: int = 1,
    probe_iters: int = 3,
    measure_pcie_bw_fn: Any = None,
    measure_decode_fn: Any = None,
    include_forward_verify_overhead: bool = False,
    measure_verify_fn: Any = None,
    forward_freshness_overhead_fn: Any = None,
    forced_mode: str | None = None,
) -> SuikaProbeResult:
    """Run the startup probe on the actual execution decode backend and select ``compact`` vs ``parallel`` via ``R_io``."""
    t_probe_start = time.perf_counter()
    if layout not in SUPPORTED_LAYOUTS:
        raise ValueError(f"Unsupported layout {layout!r}; expected one of {SUPPORTED_LAYOUTS}")
    if isinstance(warmup_iters, bool) or int(warmup_iters) < 0:
        raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters!r}")
    if isinstance(probe_iters, bool) or int(probe_iters) < 1:
        raise ValueError(f"probe_iters must be >= 1, got {probe_iters!r}")
    if isinstance(cache_hit_rate_h0, bool) or not isinstance(cache_hit_rate_h0, (int, float, np.number)):
        raise TypeError(
            f"cache_hit_rate_h0 must be a real number in [0, 1], got {type(cache_hit_rate_h0).__name__} "
            f"({cache_hit_rate_h0!r})"
        )
    h0_val = float(cache_hit_rate_h0)
    if not math.isfinite(h0_val) or not (0.0 <= h0_val <= 1.0):
        raise ValueError(f"cache_hit_rate_h0 must be in [0.0, 1.0], got {cache_hit_rate_h0!r}")

    if sample_weights is None:
        gen = torch.Generator().manual_seed(1416)
        weights_probe: torch.Tensor | np.ndarray = (
            torch.randn(sample_shape, generator=gen, dtype=torch.float32) * 0.02
        ).to(torch.bfloat16)
    else:
        weights_probe = sample_weights

    raw_orig_u16, orig_shape, _ = bf16_to_raw_u16(weights_probe)
    if raw_orig_u16.size == 0:
        raise ValueError("probe_suika_codec_mode requires non-empty sample_weights")

    eff_dev = (
        torch.device(device)
        if device is not None
        else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
    )
    decode_backend = "torch_cuda" if eff_dev.type == "cuda" else "torch_cpu"

    draft = quantize_w4_draft(weights_probe, layout=layout, scale_dtype=scale_dtype)
    enc_compact, _ = encode_bf16_residual(weights_probe, draft, fmt="compact", layout=layout)
    enc_parallel, _ = encode_bf16_residual(weights_probe, draft, fmt="parallel", layout=layout)

    # Upload W4 draft to actual execution device and verify bit-exactness of BOTH formats on-device (fail-closed).
    dev_draft = upload_w4_draft_to_device(draft, eff_dev)
    dev_perm = get_device_permutation(orig_shape, layout, eff_dev)
    rec_c_t, _ = restore_bf16_tensor_on_device(enc_compact, dev_draft, dev_perm=dev_perm, verify_sha256=True)
    rec_p_t, _ = restore_bf16_tensor_on_device(enc_parallel, dev_draft, dev_perm=dev_perm, verify_sha256=True)
    rec_c_u16, _, _ = bf16_to_raw_u16(rec_c_t)
    rec_p_u16, _, _ = bf16_to_raw_u16(rec_p_t)
    if not (
        np.array_equal(rec_c_u16, raw_orig_u16)
        and np.array_equal(rec_p_u16, raw_orig_u16)
        and tuple(rec_c_t.shape) == orig_shape
        and tuple(rec_p_t.shape) == orig_shape
    ):
        raise MoESuikaIntegrityError("Startup probe on-device bit-exactness verification failed")

    # Measure on-device decode time (t_C, t_P) using the real decode kernel (excluding H2D transfer, per Eq.6).
    if measure_decode_fn is not None:
        t_c = _validate_positive_finite(measure_decode_fn("compact", enc_compact, draft), "compact_decode_seconds")
        t_p = _validate_positive_finite(
            measure_decode_fn("parallel", enc_parallel, draft), "parallel_decode_seconds"
        )
    else:
        w_iters = int(warmup_iters)
        p_iters = int(probe_iters)
        pay_c_dev = torch.from_numpy(np.frombuffer(enc_compact.payload, dtype=np.uint8).copy()).to(eff_dev)
        pay_p_dev = torch.from_numpy(np.frombuffer(enc_parallel.payload, dtype=np.uint8).copy()).to(eff_dev)
        for _ in range(w_iters):
            decode_bf16_payload_torch(
                pay_c_dev, dev_draft, fmt="compact", n_escaped=enc_compact.escape_count, dev_perm=dev_perm
            )
            decode_bf16_payload_torch(
                pay_p_dev, dev_draft, fmt="parallel", n_escaped=enc_parallel.escape_count, dev_perm=dev_perm
            )
        if eff_dev.type == "cuda":
            torch.cuda.synchronize(eff_dev)
        tc0 = time.perf_counter()
        for _ in range(p_iters):
            decode_bf16_payload_torch(
                pay_c_dev, dev_draft, fmt="compact", n_escaped=enc_compact.escape_count, dev_perm=dev_perm
            )
        if eff_dev.type == "cuda":
            torch.cuda.synchronize(eff_dev)
        t_c = max((time.perf_counter() - tc0) / p_iters, 1e-9)

        tp0 = time.perf_counter()
        for _ in range(p_iters):
            decode_bf16_payload_torch(
                pay_p_dev, dev_draft, fmt="parallel", n_escaped=enc_parallel.escape_count, dev_perm=dev_perm
            )
        if eff_dev.type == "cuda":
            torch.cuda.synchronize(eff_dev)
        t_p = max((time.perf_counter() - tp0) / p_iters, 1e-9)

    if pcie_bandwidth_bps is not None:
        bw_bps = _validate_positive_finite(pcie_bandwidth_bps, "pcie_bandwidth_bps")
        bw_source = "explicit"
    elif measure_pcie_bw_fn is not None:
        bw_bps = _validate_positive_finite(measure_pcie_bw_fn(enc_compact.compressed_bytes), "pcie_bandwidth_bps")
        bw_source = "measured_callback"
    elif eff_dev.type == "cuda" and torch.cuda.is_available():
        bw_bps = _measure_cuda_h2d_bandwidth_bps(
            enc_compact.compressed_bytes,
            eff_dev,
            warmup_iters=warmup_iters,
            probe_iters=probe_iters,
        )
        bw_source = f"measured_cuda_h2d({eff_dev})"
    else:
        bw_bps = DEFAULT_PCIE_GEN4_X16_BPS
        bw_source = "default_pcie_gen4_x16"

    extra_overhead_s = 0.0
    if include_forward_verify_overhead:
        if measure_verify_fn is not None:
            raw_ov = measure_verify_fn(weights_probe)
            if isinstance(raw_ov, bool) or not isinstance(raw_ov, (int, float, np.number)):
                raise TypeError(f"measure_verify_fn() must return a non-negative finite float, got {raw_ov!r}")
            extra_overhead_s = float(raw_ov)
            if not math.isfinite(extra_overhead_s) or extra_overhead_s < 0.0:
                raise ValueError(f"measure_verify_fn() must be non-negative and finite, got {extra_overhead_s!r}")
        else:
            import zlib

            raw_mv = memoryview(np.ascontiguousarray(raw_orig_u16).view(np.uint8))
            tv0 = time.perf_counter()
            for _ in range(int(probe_iters)):
                zlib.crc32(raw_mv)
            t_crc = max((time.perf_counter() - tv0) / int(probe_iters), 0.0)

            # Also measure full verified restore delta (payload SHA-256 + strict bounds .item() + D2H + BF16 SHA-256)
            # beyond raw H2D + decode so verify_on_forward=True never underestimates per-miss overhead.
            pay_host_c = torch.from_numpy(np.frombuffer(enc_compact.payload, dtype=np.uint8).copy())
            if eff_dev.type == "cuda":
                torch.cuda.synchronize(eff_dev)
            tr0 = time.perf_counter()
            for _ in range(int(probe_iters)):
                restore_bf16_tensor_on_device(
                    enc_compact, dev_draft, payload_host=pay_host_c, dev_perm=dev_perm, verify_sha256=True
                )
            if eff_dev.type == "cuda":
                torch.cuda.synchronize(eff_dev)
            t_verified_total = max((time.perf_counter() - tr0) / int(probe_iters), 0.0)
            t_base_xfer = (enc_compact.compressed_bytes / bw_bps) if eff_dev.type == "cuda" else 0.0
            t_verify_delta = max(0.0, t_verified_total - t_c - t_base_xfer)
            miss_scale = 1.0 / max(1.0 - h0_val, 1e-3)
            extra_overhead_s = t_crc * miss_scale + t_verify_delta
    elif forward_freshness_overhead_fn is not None:
        raw_ov = forward_freshness_overhead_fn(weights_probe)
        if isinstance(raw_ov, bool) or not isinstance(raw_ov, (int, float, np.number)):
            raise TypeError(
                f"forward_freshness_overhead_fn() must return a non-negative finite float, got {raw_ov!r}"
            )
        extra_overhead_s = float(raw_ov)
        if not math.isfinite(extra_overhead_s) or extra_overhead_s < 0.0:
            raise ValueError(
                f"forward_freshness_overhead_fn() must be non-negative and finite, got {extra_overhead_s!r}"
            )

    selection = select_suika_mode(
        cache_hit_rate_h0=h0_val,
        compact_bytes_per_expert=enc_compact.compressed_bytes,
        pcie_bandwidth_bps=bw_bps,
        compact_decode_seconds=t_c,
        threshold=threshold,
        parallel_bytes_per_expert=enc_parallel.compressed_bytes,
        parallel_decode_seconds=t_p,
        uncompressed_bytes_per_expert=enc_compact.uncompressed_bytes,
        extra_miss_overhead_seconds=extra_overhead_s,
        forced_mode=forced_mode,
    )
    elapsed = time.perf_counter() - t_probe_start
    return SuikaProbeResult(
        selected_mode=selection.mode,
        recommended_runtime_mode=selection.recommended_runtime_mode,
        net_gain_positive=bool(selection.net_gain_positive),
        predicted_miss_speedup=float(selection.predicted_miss_speedup or 0.0),
        fallback_reason=selection.fallback_reason,
        r_io=selection.r_io,
        layout=layout,
        selection=selection,
        decode_backend=decode_backend,
        h0_source=str(h0_source),
        uncompressed_bytes_per_expert=enc_compact.uncompressed_bytes,
        compact_bytes_per_expert=enc_compact.compressed_bytes,
        parallel_bytes_per_expert=enc_parallel.compressed_bytes,
        compact_bpw=enc_compact.bpw,
        parallel_bpw=enc_parallel.bpw,
        pcie_bandwidth_bps=bw_bps,
        pcie_bandwidth_source=bw_source,
        compact_decode_seconds=t_c,
        parallel_decode_seconds=t_p,
        probe_elapsed_seconds=elapsed,
        bit_exact_verified=True,
        rationale=selection.rationale,
    )


# ---------------------------------------------------------------------------
# 7. Benchmark & Manifest Audit Recording (uses ablator.manifest APIs)
# ---------------------------------------------------------------------------


def build_moe_suika_audit_record(
    *,
    layout: str,
    selected_mode: str,
    baseline_bf16_h2d_bytes: int,
    suika_h2d_bytes: int,
    baseline_tokens_per_sec: float | None = None,
    suika_tokens_per_sec: float | None = None,
    baseline_latency_ms: float | None = None,
    suika_latency_ms: float | None = None,
    probe_result: SuikaProbeResult | dict[str, Any] | None = None,
    vram_budget: dict[str, Any] | None = None,
    host_ram_budget: dict[str, Any] | None = None,
    decode_backend: str = "torch_cpu",
    draft_residency: str = "cpu",
    h2d_measurement: str = "cpu_logical_transfer_bytes",
    h2d_baseline_kind: str = "measured_baseline_offload_transfer",
    throughput_measurement_kind: str = "prefill_forward_tokens_per_sec",
    experts_verified: int = 0,
    experts_total: int = 0,
    sha256_all_match: bool | None = None,
    logits_bitwise_equal: bool = True,
    max_abs_logit_diff: float = 0.0,
    tokens_matched: int = 0,
    tokens_total: int = 0,
    phase: str | None = None,
    stage: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Build a YAML/JSON-serializable Phase-4 MoE-Suika benchmark & parity audit record (issue #1416)."""
    boundary = require_phase4_boundary(phase=phase, stage=stage)
    eff_phase = str(boundary["phase"])
    base_bytes = _validate_non_negative_int(baseline_bf16_h2d_bytes, "baseline_bf16_h2d_bytes")
    suika_bytes = _validate_non_negative_int(suika_h2d_bytes, "suika_h2d_bytes")
    exp_ver = _validate_non_negative_int(experts_verified, "experts_verified")
    exp_tot = _validate_non_negative_int(experts_total, "experts_total")
    tok_m = _validate_non_negative_int(tokens_matched, "tokens_matched")
    tok_t = _validate_non_negative_int(tokens_total, "tokens_total")
    if tok_m > tok_t:
        raise ValueError(f"tokens_matched ({tok_m}) cannot exceed tokens_total ({tok_t})")
    if exp_ver > exp_tot:
        raise ValueError(f"experts_verified ({exp_ver}) cannot exceed experts_total ({exp_tot})")

    bytes_saved = base_bytes - suika_bytes
    reduction_ratio = (bytes_saved / float(base_bytes)) if base_bytes > 0 else 0.0
    compression_ratio = (float(base_bytes) / float(suika_bytes)) if suika_bytes > 0 else (
        1.0 if base_bytes == 0 else 0.0
    )

    speedup: float | None = None
    if baseline_tokens_per_sec is not None and suika_tokens_per_sec is not None:
        b_tps = _validate_positive_finite(baseline_tokens_per_sec, "baseline_tokens_per_sec")
        s_tps = _validate_positive_finite(suika_tokens_per_sec, "suika_tokens_per_sec")
        speedup = round(s_tps / b_tps, 6)
    elif baseline_latency_ms is not None and suika_latency_ms is not None:
        b_ms = _validate_positive_finite(baseline_latency_ms, "baseline_latency_ms")
        s_ms = _validate_positive_finite(suika_latency_ms, "suika_latency_ms")
        speedup = round(b_ms / s_ms, 6)

    # Truthful SHA-256 status: never report True when 0 experts were actually verified.
    eff_sha_match: bool | None
    if exp_tot == 0:
        eff_sha_match = None
    elif exp_ver == 0:
        eff_sha_match = None if sha256_all_match is not False else False
    else:
        eff_sha_match = bool(sha256_all_match) and (exp_ver == exp_tot)

    token_match_rate = (tok_m / float(tok_t)) if tok_t > 0 else 1.0
    token_parity_passed = tok_t == 0 or tok_m == tok_t
    output_parity_passed = bool(logits_bitwise_equal and token_parity_passed)
    sha256_verified_complete = eff_sha_match is True or exp_tot == 0
    parity_passed = bool(output_parity_passed and sha256_verified_complete)

    probe_dict = probe_result.to_dict() if isinstance(probe_result, SuikaProbeResult) else (
        dict(probe_result) if isinstance(probe_result, dict) else None
    )

    record: dict[str, Any] = {
        "schema": "moe_suika_phase4_audit_v1",
        "reference": "arXiv:2612.32217",
        "issue": 1416,
        "phase": eff_phase,
        "layout": str(layout),
        "selected_mode": str(selected_mode),
        "decode_backend": str(decode_backend),
        "draft_residency": str(draft_residency),
        "probe": probe_dict,
        "vram_budget": dict(vram_budget) if isinstance(vram_budget, dict) else None,
        "host_ram_budget": dict(host_ram_budget) if isinstance(host_ram_budget, dict) else None,
        "h2d_transfer": {
            "measurement": str(h2d_measurement),
            "baseline_kind": str(h2d_baseline_kind),
            "baseline_bf16_bytes": base_bytes,
            "suika_compressed_bytes": suika_bytes,
            "bytes_saved": bytes_saved,
            "reduction_ratio": round(reduction_ratio, 6),
            "reduction_pct": round(reduction_ratio * 100.0, 3),
            "compression_ratio": round(compression_ratio, 6),
        },
        "throughput": {
            "measurement_kind": str(throughput_measurement_kind),
            "baseline_tokens_per_sec": (
                None if baseline_tokens_per_sec is None else round(float(baseline_tokens_per_sec), 4)
            ),
            "suika_tokens_per_sec": (
                None if suika_tokens_per_sec is None else round(float(suika_tokens_per_sec), 4)
            ),
            "baseline_latency_ms": (
                None if baseline_latency_ms is None else round(float(baseline_latency_ms), 4)
            ),
            "suika_latency_ms": (
                None if suika_latency_ms is None else round(float(suika_latency_ms), 4)
            ),
            "speedup": speedup,
        },
        "parity": {
            "experts_verified": exp_ver,
            "experts_total": exp_tot,
            "sha256_all_match": eff_sha_match,
            "logits_bitwise_equal": bool(logits_bitwise_equal),
            "max_abs_logit_diff": float(max_abs_logit_diff),
            "tokens_matched": tok_m,
            "tokens_total": tok_t,
            "token_match_rate": round(token_match_rate, 6),
            "output_parity_passed": output_parity_passed,
            "passed": parity_passed,
        },
    }
    if notes is not None:
        record["notes"] = str(notes)
    return record


def record_moe_suika_audit_to_manifest(
    run_dir: str | Path,
    manifest: dict[str, Any] | None,
    audit_record: dict[str, Any],
    *,
    event_name: str = "moe_suika_audit",
) -> dict[str, Any]:
    """Record a Phase-4 MoE-Suika audit summary & event into ``manifest.yaml`` using ``ablator.manifest``."""
    from . import manifest as manifest_mod

    run_path = Path(run_dir)
    if manifest is None:
        manifest = manifest_mod.load(run_path)

    parity = audit_record.get("parity") or {}
    throughput = audit_record.get("throughput") or {}
    h2d_transfer = audit_record.get("h2d_transfer") or {}
    speedup = throughput.get("speedup")
    bytes_saved = h2d_transfer.get("bytes_saved")
    if audit_record.get("selected_mode") == "standard_bf16_offload":
        status = "fallback"
    elif not parity.get("passed", False):
        status = "error"
    elif speedup is None:
        # Cannot certify "ok" without an end-to-end throughput measurement.
        status = "unmeasured"
    elif float(speedup) < 1.0 or (bytes_saved is not None and int(bytes_saved) <= 0):
        # Parity passed, but throughput regressed or H2D bytes were not reduced; never label as "ok".
        status = "degraded"
    else:
        status = "ok"

    manifest_mod.update(manifest, moe_suika=audit_record)
    manifest_mod.append_event(run_path, manifest, event_name, status=status, **audit_record)
    return manifest


def benchmark_moe_suika_vs_baseline(
    model: Any,
    input_ids: torch.Tensor,
    *,
    phase: str | None = None,
    stage: str | None = None,
    editing_active: bool = False,
    mutable_weights: bool = False,
    weights_frozen: bool = True,
    layout: str = "marlin_g128",
    mode: str = "auto",
    cache_hit_rate_h0: float | None = None,
    pcie_bandwidth_bps: float | None = None,
    total_vram_bytes: int | None = None,
    available_vram_bytes: int | None = None,
    trunk_bytes: int | None = None,
    kv_cache_bytes: int | None = None,
    headroom_bytes: int = DEFAULT_VRAM_HEADROOM_BYTES,
    available_host_ram_bytes: int | None = None,
    host_headroom_bytes: int = DEFAULT_HOST_RAM_HEADROOM_BYTES,
    enforce_vram_budget: bool = True,
    enforce_host_ram_budget: bool = True,
    require_net_speedup: bool = False,
    verify_sha256: bool = True,
    warmup_iters: int = 1,
    benchmark_iters: int = 3,
    keep_enabled: bool = False,
    run_dir: str | Path | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure baseline BF16 offload vs MoE-Suika H2D bytes, prefill throughput, and bitwise/token parity (issue #1416).

    Measures actual bytes transferred during the baseline pass AND during the MoE-Suika pass (including any
    skipped non-BF16 pinned expert modules still using standard offload), and restores the model's exact prior
    MoE-Suika configuration on exit unless ``keep_enabled=True``.
    """
    from . import expert_offload

    boundary = require_phase4_boundary(
        phase=phase,
        stage=stage,
        editing_active=editing_active,
        mutable_weights=mutable_weights,
        weights_frozen=weights_frozen,
        model=model,
    )
    eff_phase = str(boundary["phase"])
    if run_dir is not None and not verify_sha256:
        raise ValueError("verify_sha256=True is required when recording a MoE-Suika audit to manifest.yaml")
    if isinstance(warmup_iters, bool) or int(warmup_iters) < 0:
        raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters!r}")
    if isinstance(benchmark_iters, bool) or int(benchmark_iters) < 1:
        raise ValueError(f"benchmark_iters must be >= 1, got {benchmark_iters!r}")

    # Snapshot prior MoE-Suika state so `finally:` restores only verified-fresh prior state (never stale sidecars!).
    prior_had_record = hasattr(model, "_ablator_moe_suika_record")
    prior_record = expert_offload.get_moe_suika_record(model) if prior_had_record else None
    prior_states: list[tuple[Any, Any]] = []
    for _, mod in expert_offload._iter_pinned_modules(model):
        st = getattr(mod, "_ablator_moe_suika", None)
        if st is not None:
            st.restore_guarded_params(mod)
            prior_states.append((mod, st))
            mod._ablator_moe_suika = None
    if hasattr(model, "_ablator_moe_suika_record"):
        delattr(model, "_ablator_moe_suika_record")

    # Collect ONLY and ALL CUDA devices actually used by the model / pinned experts / inputs so:
    # (1) non-current and multi-GPU CUDA execution devices are ALL synchronized around timed intervals, and
    # (2) CPU-only model benchmarks on GPU hosts never touch CUDA or initialize a stray CUDA context.
    cuda_sync_devs_set: set[torch.device] = set()
    if input_ids.device.type == "cuda":
        cuda_sync_devs_set.add(input_ids.device)
    if hasattr(model, "parameters"):
        for p in model.parameters():
            if p.device.type == "cuda":
                cuda_sync_devs_set.add(p.device)
    for _, mod in expert_offload._iter_pinned_modules(model):
        dev = mod._ablator_pinned.get("device")
        if isinstance(dev, torch.device) and dev.type == "cuda":
            cuda_sync_devs_set.add(dev)
    cuda_sync_devices = sorted(cuda_sync_devs_set, key=str)

    def _sync_cuda_devices() -> None:
        if cuda_sync_devices and torch.cuda.is_available():
            for dev in cuda_sync_devices:
                torch.cuda.synchronize(dev)

    n_tokens = max(1, int(input_ids.numel()))

    def _run_forward() -> torch.Tensor:
        with torch.no_grad():
            out = model(input_ids=input_ids)
            return out.logits if hasattr(out, "logits") else out

    enable_completed = False
    enable_activated = False
    audit_failed = False
    try:
        # 1) Baseline BF16 offload measurement (with real transferred-byte accounting).
        for _ in range(int(warmup_iters)):
            _run_forward()
        expert_offload.reset_offload_transfer_stats(model)
        _sync_cuda_devices()
        t0 = time.perf_counter()
        baseline_logits: torch.Tensor | None = None
        for _ in range(int(benchmark_iters)):
            baseline_logits = _run_forward()
        _sync_cuda_devices()
        baseline_s = max(time.perf_counter() - t0, 1e-9)
        baseline_lat_ms = (baseline_s * 1000.0) / int(benchmark_iters)
        baseline_tps = (n_tokens * int(benchmark_iters)) / baseline_s
        if baseline_logits is None:  # pragma: no cover - benchmark_iters >= 1
            raise RuntimeError("Baseline benchmark produced no logits")
        baseline_tokens = baseline_logits.argmax(dim=-1)
        baseline_xfer = expert_offload.get_offload_transfer_stats(model)

        # 2) Enable MoE-Suika (Phase 4 only + VRAM & Host RAM budget guards).
        enable_rec = expert_offload.enable_moe_suika_offload(
            model,
            phase=phase,
            stage=stage,
            editing_active=editing_active,
            mutable_weights=mutable_weights,
            weights_frozen=weights_frozen,
            layout=layout,
            mode=mode,
            cache_hit_rate_h0=cache_hit_rate_h0,
            pcie_bandwidth_bps=pcie_bandwidth_bps,
            total_vram_bytes=total_vram_bytes,
            available_vram_bytes=available_vram_bytes,
            trunk_bytes=trunk_bytes,
            kv_cache_bytes=kv_cache_bytes,
            headroom_bytes=headroom_bytes,
            available_host_ram_bytes=available_host_ram_bytes,
            host_headroom_bytes=host_headroom_bytes,
            enforce_vram_budget=enforce_vram_budget,
            enforce_host_ram_budget=enforce_host_ram_budget,
            require_net_speedup=require_net_speedup,
            verify_sha256=verify_sha256,
        )
        enable_completed = True
        enable_activated = bool(enable_rec.get("enabled"))

        if not enable_activated:
            is_cuda_run = baseline_xfer["cuda_h2d_bytes"] > 0
            measured_base_bytes = (
                int(baseline_xfer["cuda_h2d_bytes"]) if is_cuda_run else int(baseline_xfer["logical_copy_bytes"])
            )
            audit = build_moe_suika_audit_record(
                layout=layout,
                selected_mode=str(enable_rec.get("fallback_mode") or "standard_bf16_offload"),
                baseline_bf16_h2d_bytes=measured_base_bytes,
                suika_h2d_bytes=measured_base_bytes,
                baseline_tokens_per_sec=baseline_tps,
                suika_tokens_per_sec=baseline_tps,
                baseline_latency_ms=baseline_lat_ms,
                suika_latency_ms=baseline_lat_ms,
                probe_result=enable_rec.get("probe"),
                vram_budget=enable_rec.get("vram_budget"),
                host_ram_budget=enable_rec.get("host_ram_budget"),
                decode_backend="none",
                draft_residency="none",
                h2d_measurement="actual_cuda_h2d_bytes" if is_cuda_run else "cpu_logical_transfer_bytes",
                experts_verified=0,
                experts_total=0,
                sha256_all_match=None,
                logits_bitwise_equal=True,
                max_abs_logit_diff=0.0,
                tokens_matched=int(baseline_tokens.numel()),
                tokens_total=int(baseline_tokens.numel()),
                phase=eff_phase,
                notes=str(enable_rec.get("reason") or "fallback_to_standard_bf16_offload"),
            )
            if run_dir is not None:
                record_moe_suika_audit_to_manifest(run_dir, manifest, audit)
            return audit

        # 3) MoE-Suika timed measurement (also track standard-offload bytes for any skipped non-BF16 modules).
        for _ in range(int(warmup_iters)):
            _run_forward()
        expert_offload.reset_moe_suika_stats(model)
        expert_offload.reset_offload_transfer_stats(model)
        _sync_cuda_devices()
        t1 = time.perf_counter()
        suika_logits: torch.Tensor | None = None
        for _ in range(int(benchmark_iters)):
            suika_logits = _run_forward()
        _sync_cuda_devices()
        suika_s = max(time.perf_counter() - t1, 1e-9)
        suika_lat_ms = (suika_s * 1000.0) / int(benchmark_iters)
        suika_tps = (n_tokens * int(benchmark_iters)) / suika_s
        if suika_logits is None:  # pragma: no cover - benchmark_iters >= 1
            raise RuntimeError("MoE-Suika benchmark produced no logits")
        suika_tokens = suika_logits.argmax(dim=-1)

        # Boundary freshness audit (outside timed loop) confirms zero silent weight mutation during benchmark.
        try:
            expert_offload.audit_moe_suika_freshness(model)
        except MoESuikaPhaseBoundaryError:
            audit_failed = True
            raise

        stats = expert_offload.get_moe_suika_stats(model)
        suika_skipped_xfer = expert_offload.get_offload_transfer_stats(model)
        is_cuda_run = str(enable_rec.get("draft_residency")) == "cuda"
        if is_cuda_run:
            measured_base_bytes = int(baseline_xfer["cuda_h2d_bytes"])
            measured_suika_bytes = int(stats["actual_cuda_h2d_bytes"]) + int(suika_skipped_xfer["cuda_h2d_bytes"])
            meas_kind = "actual_cuda_h2d_bytes"
        else:
            measured_base_bytes = int(baseline_xfer["logical_copy_bytes"])
            measured_suika_bytes = int(stats["sidecar_payload_bytes"]) + int(
                suika_skipped_xfer["logical_copy_bytes"]
            )
            meas_kind = "cpu_logical_transfer_bytes"

        logits_equal = bool(torch.equal(suika_logits, baseline_logits))
        max_diff = (
            float((suika_logits.float() - baseline_logits.float()).abs().max().item())
            if baseline_logits.numel()
            else 0.0
        )
        tokens_matched = int((suika_tokens == baseline_tokens).sum().item())
        tokens_total = int(baseline_tokens.numel())

        audit = build_moe_suika_audit_record(
            layout=layout,
            selected_mode=str(enable_rec["selected_mode"]),
            baseline_bf16_h2d_bytes=measured_base_bytes,
            suika_h2d_bytes=measured_suika_bytes,
            baseline_tokens_per_sec=baseline_tps,
            suika_tokens_per_sec=suika_tps,
            baseline_latency_ms=baseline_lat_ms,
            suika_latency_ms=suika_lat_ms,
            probe_result=enable_rec.get("probe"),
            vram_budget=enable_rec.get("vram_budget"),
            host_ram_budget=enable_rec.get("host_ram_budget"),
            decode_backend=str(enable_rec.get("decode_backend") or "torch_cpu"),
            draft_residency=str(enable_rec.get("draft_residency") or "cpu"),
            h2d_measurement=meas_kind,
            experts_verified=int(enable_rec["experts_verified"]),
            experts_total=int(enable_rec["experts_encoded"]),
            sha256_all_match=enable_rec["sha256_all_match"],
            logits_bitwise_equal=logits_equal,
            max_abs_logit_diff=max_diff,
            tokens_matched=tokens_matched,
            tokens_total=tokens_total,
            phase=eff_phase,
        )
        if run_dir is not None:
            record_moe_suika_audit_to_manifest(run_dir, manifest, audit)
        return audit
    finally:
        if audit_failed or (keep_enabled and enable_completed and enable_activated):
            for _, st in prior_states:
                st.release()
        else:
            expert_offload.disable_moe_suika_offload(model, clear_record=True)
            if prior_states:
                # Audit every prior state with full CRC32 before restoring so pre-benchmark `.data` edits
                # NEVER leave stale sidecars attached after benchmark exits!
                stale_reason: str | None = None
                for mod, st in prior_states:
                    first_p = next(iter(st.param_versions), None)
                    n_e = int(mod._parameters[first_p].shape[0]) if (first_p and first_p in mod._parameters) else 0
                    reason = st.verify_weights_unmutated(mod, list(range(n_e)), full_crc=True)
                    if reason is not None:
                        stale_reason = reason
                        break
                if stale_reason is not None:
                    for _, st in prior_states:
                        st.release()
                    expert_offload._invalidate_moe_suika_and_derived_caches(model, reason=stale_reason)
                    if prior_had_record and prior_record is not None:
                        prior_record.pop("stats", None)
                        prior_record["enabled"] = False
                        prior_record["invalidated"] = True
                        prior_record["invalidation_reason"] = stale_reason
                        model._ablator_moe_suika_record = prior_record
                else:
                    for mod, st in prior_states:
                        st.install_guarded_params(mod)
                        mod._ablator_moe_suika = st
                    expert_offload._arm_soft_dirty_tracking([st for _, st in prior_states])
                    if prior_had_record and prior_record is not None:
                        prior_record.pop("stats", None)
                        model._ablator_moe_suika_record = prior_record
            elif prior_had_record and prior_record is not None:
                prior_record.pop("stats", None)
                model._ablator_moe_suika_record = prior_record
