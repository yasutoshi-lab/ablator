"""Exact and low-impact acceleration for choice judges, structured JSON judges, and VLM 3-condition evaluation (#1417).

Implements four complementary techniques with strict mathematical exactness, equivalence checks,
and counterexample guards:

1. **EfficientJev** (Jeon et al., 2026, arXiv:2612.17597):
   - Training-free, calibration-free **Binary Balanced XOR Permutations** generating
     ``M = 2**ceil(log2(ceil(log2(K)) + 1))`` distinct layouts for any ``K >= 2`` choices such that
     every ordered pair ``(i, j)`` appears with ``i`` before ``j`` in **exact ``M / 2``** layouts
     (zero pairwise precedence error and exact 1st-order positional cancellation for all ``K >= 2``;
     exact 2nd-order positional cancellation for all powers of two ``K = 2**b`` as well as in the
     ``2**b`` hypercube slot coordinates for all ``K >= 2``, and reduced 2nd-order spread for
     non-power-of-two ``K``).
   - **PSI (Prefix-Shared Isolated)** 1-pass sparse prefill attention without any cross-layout mask
     tensor, wired directly into ``EfficientJevChoiceJudge`` via ``EfficientJevPsiScorer``, with
     3-stage online LSE accumulation for Gemma-4 ``head_dim=512`` stability and a Gated DeltaNet
     (GDN) delta-rule + short-conv shared-prefix state fork contract, verified numerically identical
     to independent Prefix Batching at both attention and choice-judge score levels.
   - **Cross-Layout KV Reuse (KVR)** defaults strictly to ``False`` (explicitly guarded because KVR
     reuses layout-0 suffix KV across permuted layouts and introduces approximation discrepancy).
   - **Layout Agreement ``a`` + Cascade Fallback (``a < tau``)**: escalates ONLY uncertain items
     (default ``tau = 1.0``) to the full generative judge.
   - **Scope Guard**: strictly restricted to discrete choice/classification judges; explicitly
     rejects free-form evaluated model generation.

2. **TESS** (Wu et al., 2026, arXiv:2612.14213):
   - Training-free, zero-extra-VRAM opt-in **Template-Suffix Exact Verification** for structured
     JSON / fixed-key judge outputs with 1-pass speculative greedy verification.
   - Mandatory counterexample guards: greedy-only (``temperature == 0``), low concurrency
     (``c <= 4``; hard-blocked at ``c >= 16`` where TESS stalls), hard-blocked combination of
     TESS + EAGLE-3 on ``Qwen3-30B-A3B``, fixed-key template ratio threshold, and mandatory
     independent greedy token-for-token exact-match verification.

3. **TokenBox** (Lim et al., 2026, arXiv:2612.40534) & **SPQ** (Yan et al., 2026, arXiv:2612.38425):
   - **TokenBox**: Lossless uncompressed pre-projector vision-token cache keyed by exact image
     content digest + vision-encoder identity + canonical preprocessing config for cross-prompt
     reuse across VLM 3-condition prompts (#955), rejecting lossy compression by default.
   - **SPQ**: 1-pass mutually-isolated parallel binary question attention with per-question reset
     position IDs (for RoPE parity) and zero cross-question leakage, verified against an
     independent single-question **prefix-KV-cached** baseline (guarding against the SPQ paper's
     KV-cache baseline inconsistency).

4. **Benchmark & Manifest Audit Recording**:
   - Structured audit payload builders and manifest recording helpers using ``ablator.manifest``.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import numbers
import re
import statistics
import time
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Constants & Validation Helpers
# ---------------------------------------------------------------------------

EFFICIENT_JEV_ALLOWED_TASK_MODES: frozenset[str] = frozenset(
    {
        "choice_judge",
        "classification_judge",
        "rubric_choice_judge",
        "pairwise_choice_judge",
    }
)

EFFICIENT_JEV_FORBIDDEN_TASK_MODES: frozenset[str] = frozenset(
    {
        "free_form_generation",
        "open_ended_generation",
        "model_generation",
        "target_generation",
        "free_text",
        "free_form_evaluation",
    }
)

VALID_AGGREGATION_MODES: frozenset[str] = frozenset({"mean_score", "mean_prob"})

TESS_RECOMMENDED_MAX_CONCURRENCY = 4
TESS_STALL_CONCURRENCY_FLOOR = 16
TESS_DEFAULT_MIN_FIXED_RATIO = 0.25

TESS_PAPER_CAVEATS: tuple[str, ...] = (
    (
        "TESS paper (arXiv:2612.14213) exhibits numerical discrepancies between text and tables "
        "and lacks an independent output-quality verification; empirical greedy exact-match "
        "verification against standard autoregressive decoding is mandatory before deployment."
    ),
    (
        "TESS stalls at high concurrency (c >= 16) and must be restricted to greedy (T=0) low-concurrency "
        "workloads (c <= 4)."
    ),
    (
        "Combining TESS with EAGLE-3 on Qwen3-30B-A3B degrades throughput below standalone operation "
        "and is hard-blocked."
    ),
)

SPQ_PAPER_CAVEATS: tuple[str, ...] = (
    (
        "SPQ paper (arXiv:2612.38425) has an internal inconsistency regarding whether the single-question "
        "baseline uses prefix KV caching; equivalence and speedup measurements MUST record "
        "baseline_prefix_kv_cache_enabled explicitly and compare against a prefix-KV-cached baseline."
    ),
)


def _require_int_not_bool(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {value!r}")  # noqa: TRY004
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return int(value)


def _require_finite_float(
    name: str,
    value: Any,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_exclusive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite float (not bool), got {value!r}")  # noqa: TRY004
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"{name} must be a real finite float (not complex), got {value!r}")  # noqa: TRY004
    if isinstance(value, torch.Tensor):
        if value.ndim != 0 or value.dtype == torch.bool or value.is_complex():
            raise ValueError(
                f"{name} must be a 0-D real numeric tensor or float, got shape={tuple(value.shape)} dtype={value.dtype}"
            )
        fval = float(value.item())
    elif isinstance(value, np.ndarray):
        if (
            value.ndim != 0
            or value.dtype == np.bool_
            or not np.issubdtype(value.dtype, np.number)
            or np.issubdtype(value.dtype, np.complexfloating)
        ):
            raise ValueError(
                f"{name} must be a 0-D real numeric array or float, got shape={value.shape} dtype={value.dtype}"
            )
        fval = float(value.item())
    elif isinstance(value, (int, float, np.number, numbers.Real)):
        fval = float(value)
    else:
        raise ValueError(f"{name} must be a finite float, got {value!r}")  # noqa: TRY004
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_exclusive and not (fval > min_value):
            raise ValueError(f"{name} must be > {min_value}, got {value!r}")
        if not min_exclusive and fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value!r}")
    return fval


def _stable_softmax(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("softmax requires a non-empty sequence")
    floats = [_require_finite_float("logit", v) for v in values]
    m = max(floats)
    exps = [math.exp(v - m) for v in floats]
    denom = sum(exps)
    return [e / denom for e in exps]


def _stable_two_class_softmax_prob(pos_logit: float, neg_logit: float) -> float:
    lp = _require_finite_float("pos_logit", pos_logit)
    ln = _require_finite_float("neg_logit", neg_logit)
    diff = lp - ln
    if diff >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(diff, 700.0)))
    z = math.exp(max(diff, -700.0))
    return z / (1.0 + z)


def _normalize_model_key(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(model_name or "").strip().lower()).strip("-")


def _require_bool(name: str, value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} must be a bool, got {value!r}")


def _json_safe_value(value: Any, *, _path: str = "root") -> Any:
    """Validate and convert nested audit payloads into strictly finite JSON/YAML-safe built-in primitives."""
    if value is None:
        return None
    # Unwrap Enum subclasses (including (str, Enum) and StrEnum) BEFORE str/int checks so
    # `(str, Enum)` serializes as its underlying value rather than "EnumClass.MEMBER".
    if isinstance(value, enum.Enum):
        return _json_safe_value(value.value, _path=_path)
    # Check NumPy scalars BEFORE built-in bool/int/float because np.float64 inherits from float!
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Audit record field {_path!r} must be finite, got {value!r}")
        return fval
    if isinstance(value, (np.str_, str)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            sk = str(k.value) if isinstance(k, enum.Enum) else str(k)
            if sk in out:
                raise ValueError(
                    f"Audit record mapping at {_path!r} has colliding stringified key {sk!r}"
                )
            out[sk] = _json_safe_value(v, _path=f"{_path}.{sk}")
        return out
    if isinstance(value, (list, tuple)):
        return [
            _json_safe_value(v, _path=f"{_path}[{i}]")
            for i, v in enumerate(value)
        ]
    raise TypeError(f"Audit record field {_path!r} has non-serializable type {type(value).__name__}")


def validate_efficient_jev_scope(task_mode: str) -> str:
    """Enforce that EfficientJev is used ONLY for discrete choice/classification judges (#1417).

    EfficientJev is strictly prohibited on free-form evaluated model generation.
    """
    if not isinstance(task_mode, str) or not task_mode.strip():
        raise ValueError(
            "EfficientJev task_mode must be a non-empty string naming a choice/classification judge mode"
        )
    normalized = task_mode.strip().lower()
    if normalized in EFFICIENT_JEV_FORBIDDEN_TASK_MODES or "free_form" in normalized or "open_ended" in normalized:
        raise ValueError(
            f"EfficientJev scope guard: task_mode={task_mode!r} is forbidden. "
            "EfficientJev is strictly for discrete choice/classification judges and MUST NOT be applied "
            "to free-form evaluated model generation (#1417)."
        )
    if normalized not in EFFICIENT_JEV_ALLOWED_TASK_MODES:
        raise ValueError(
            f"EfficientJev scope guard: unsupported task_mode={task_mode!r}. "
            f"Allowed choice/classification judge modes: {sorted(EFFICIENT_JEV_ALLOWED_TASK_MODES)}."
        )
    return normalized


# ---------------------------------------------------------------------------
# 1. EfficientJev: Binary Balanced XOR Permutations
# ---------------------------------------------------------------------------


def binary_balanced_xor_layout_count(k: int) -> int:
    """Return ``M = 2**ceil(log2(ceil(log2(K)) + 1))`` (identically ``2**ceil(log2(log2(K) + 1))``) for ``K >= 2``."""
    k_int = _require_int_not_bool("k", k, minimum=2)
    bits = (k_int - 1).bit_length()  # ceil(log2(K))
    m_exp = bits.bit_length()  # ceil(log2(bits + 1)) since 2^(e-1) <= bits < 2^e => e = bits.bit_length()
    return 1 << m_exp


def _bit_reverse(value: int, width: int) -> int:
    out = 0
    for _ in range(width):
        out = (out << 1) | (value & 1)
        value >>= 1
    return out


def generate_binary_balanced_xor_design(k: int) -> dict[str, Any]:
    """Construct the Binary Balanced XOR permutation design for ``K >= 2`` choices (arXiv:2612.17597).

    Construction:
    - Let ``b = ceil(log2(K))`` and ``M = 2**ceil(log2(b + 1))``, so ``M - 1 >= b``.
    - Take the first ``b`` non-zero Walsh-Hadamard columns ``c = 1, ..., b`` over rows ``t = 0, ..., M - 1``:
      ``bit_r(mask_t) = popcount(t & (r + 1)) mod 2``.
      Because ``{1, 2, 4, ..., 2**(log2(M)-1)} <= b``, the ``M`` masks are guaranteed distinct, every
      bit position is 0 in exact ``M/2`` masks and 1 in exact ``M/2`` masks, and every pair of
      distinct bit positions is pairwise independent (each of ``00, 01, 10, 11`` appears ``M/4`` times).
    - Map canonical choice indices ``0 .. K-1`` to sorted bit-reversed ``b``-bit hypercube codes
      ``slot_codes = sorted(bit_reverse(i, b) for i in range(K))``:
      * For every power of two ``K = 2**b``, ``slot_codes == (0, 1, ..., K - 1)``.
      * For non-power-of-two ``K``, ``slot_codes`` always contains ``{0} union {2**r : 0 <= r < b}``,
        keeps layout 0 equal to the identity permutation ``(0, 1, ..., K - 1)``, guarantees all
        ``M`` permutations are distinct, and spreads unoccupied hypercube slots evenly across the
        binary tree (minimizing compressed 2nd-order spread, though exact compressed 2nd-order
        equality is mathematically possible only when ``K`` divides ``M * sum(p**2)``).
    - Layout ``t`` orders canonical choices ``i in 0 .. K-1`` by ascending ``slot_codes[i] ^ mask_t``.
      For ANY distinct pair ``(i, j)``, their relative order is governed strictly by the most
      significant bit ``r*`` where ``slot_codes[i]`` and ``slot_codes[j]`` differ, which is flipped
      in exact ``M / 2`` masks -> **exact ``M / 2`` pairwise precedence balance for every ``K >= 2``**!
    """
    k_int = _require_int_not_bool("k", k, minimum=2)
    bits = (k_int - 1).bit_length()
    m = binary_balanced_xor_layout_count(k_int)
    columns = tuple(range(1, bits + 1))

    masks: list[int] = []
    for t in range(m):
        mask = 0
        for r, col in enumerate(columns):
            if (t & col).bit_count() & 1:
                mask |= 1 << r
        masks.append(mask)

    slot_codes = tuple(sorted(_bit_reverse(i, bits) for i in range(k_int)))
    permutations = tuple(
        tuple(sorted(range(k_int), key=lambda idx, msk=mask: slot_codes[idx] ^ msk))
        for mask in masks
    )

    return {
        "k": k_int,
        "bits": bits,
        "m": m,
        "walsh_columns": columns,
        "masks": tuple(masks),
        "slot_codes": slot_codes,
        "permutations": permutations,
        "is_power_of_two": (k_int & (k_int - 1)) == 0,
    }


def generate_binary_balanced_xor_permutations(k: int) -> tuple[tuple[int, ...], ...]:
    """Return the ``M`` Binary Balanced XOR permutations of ``0 .. K-1`` for ``K >= 2`` choices."""
    return generate_binary_balanced_xor_design(k)["permutations"]


def verify_binary_balanced_xor_invariants(
    permutations: Sequence[Sequence[int]],
    k: int | None = None,
    *,
    slot_codes: Sequence[int] | None = None,
    masks: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Audit pairwise precedence balance and 1st/2nd-order positional cancellation of a layout set."""
    if not permutations:
        raise ValueError("permutations must be non-empty")
    m = len(permutations)
    inferred_k = len(permutations[0]) if k is None else _require_int_not_bool("k", k, minimum=2)
    if inferred_k < 2:
        raise ValueError(f"k must be >= 2, got {inferred_k}")
    if m % 2 != 0:
        raise ValueError(f"Number of layouts M must be even for exact M/2 balance, got {m}")

    expected_set = set(range(inferred_k))
    normalized_perms: list[tuple[int, ...]] = []
    pos_lookup: list[dict[int, int]] = []
    for p_idx, perm in enumerate(permutations):
        tup = tuple(perm)
        if len(tup) != inferred_k or set(tup) != expected_set:
            raise ValueError(f"Layout {p_idx} is not a valid permutation of 0..{inferred_k - 1}: {tup!r}")
        normalized_perms.append(tup)
        pos_lookup.append({choice: pos for pos, choice in enumerate(tup)})

    target_half = m // 2
    max_pairwise_imbalance = 0
    imbalanced_pairs: list[tuple[int, int, int]] = []
    for i in range(inferred_k):
        for j in range(inferred_k):
            if i == j:
                continue
            before_count = sum(1 for lookup in pos_lookup if lookup[i] < lookup[j])
            imbalance = abs(before_count - target_half)
            max_pairwise_imbalance = max(max_pairwise_imbalance, imbalance)
            if imbalance != 0:
                imbalanced_pairs.append((i, j, before_count))

    expected_m1 = (inferred_k - 1) / 2.0
    first_moments = [
        sum(lookup[i] for lookup in pos_lookup) / m for i in range(inferred_k)
    ]
    second_moments = [
        sum(lookup[i] ** 2 for lookup in pos_lookup) / m for i in range(inferred_k)
    ]
    expected_uniform_m2 = (inferred_k - 1) * (2 * inferred_k - 1) / 6.0
    first_order_max_error = max(abs(val - expected_m1) for val in first_moments)
    second_order_spread = max(second_moments) - min(second_moments)
    second_order_exact = second_order_spread <= 1e-12

    slot_second_order_spread: float | None = None
    slot_second_order_exact: bool | None = None
    if slot_codes is not None and masks is not None:
        if len(slot_codes) != inferred_k or len(masks) != m:
            raise ValueError("slot_codes must have length k and masks must have length m")
        slot_m2 = [
            sum((int(slot_codes[i]) ^ int(mask)) ** 2 for mask in masks) / m
            for i in range(inferred_k)
        ]
        slot_second_order_spread = max(slot_m2) - min(slot_m2)
        slot_second_order_exact = slot_second_order_spread <= 1e-12

    return {
        "k": inferred_k,
        "m": m,
        "expected_m": binary_balanced_xor_layout_count(inferred_k),
        "all_distinct": len(set(normalized_perms)) == m,
        "identity_first": normalized_perms[0] == tuple(range(inferred_k)),
        "pairwise_balanced": max_pairwise_imbalance == 0,
        "max_pairwise_imbalance": max_pairwise_imbalance,
        "imbalanced_pairs_count": len(imbalanced_pairs),
        "first_order_mean_positions": first_moments,
        "expected_first_order_mean": expected_m1,
        "first_order_max_error": first_order_max_error,
        "first_order_exact": first_order_max_error <= 1e-12,
        "second_order_moments": second_moments,
        "expected_uniform_second_moment": expected_uniform_m2,
        "second_order_spread": second_order_spread,
        "second_order_exact": second_order_exact,
        "slot_second_order_spread": slot_second_order_spread,
        "slot_second_order_exact": slot_second_order_exact,
    }


# ---------------------------------------------------------------------------
# 2. EfficientJev: PSI Sparse Prefill Attention (3-Stage LSE) & GDN Contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GdnSharedPrefixStateContract:
    """Contract describing shared-prefix recurrent & short-conv state handling for hybrid GDN models under PSI."""

    architecture: str = "hybrid_gdn_attention"
    delta_rule_state_update: bool = True
    shared_prefix_checkpoint_read_only: bool = True
    per_layout_state_isolation: bool = True
    short_conv_state_checkpoint_read_only: bool = True
    short_conv_per_layout_isolation: bool = True
    cross_layout_state_sharing_allowed: bool = False
    moe_token_routing_independent: bool = True
    gemma4_head_dim_512_three_stage_lse: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "delta_rule_state_update": self.delta_rule_state_update,
            "shared_prefix_checkpoint_read_only": self.shared_prefix_checkpoint_read_only,
            "per_layout_state_isolation": self.per_layout_state_isolation,
            "short_conv_state_checkpoint_read_only": self.short_conv_state_checkpoint_read_only,
            "short_conv_per_layout_isolation": self.short_conv_per_layout_isolation,
            "cross_layout_state_sharing_allowed": self.cross_layout_state_sharing_allowed,
            "moe_token_routing_independent": self.moe_token_routing_independent,
            "gemma4_head_dim_512_three_stage_lse": self.gemma4_head_dim_512_three_stage_lse,
        }


def _expand_kv_heads(x: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    """Expand GQA KV heads ``[H_kv, L, D]`` to ``[H_q, L, D]`` without cross-head mixing."""
    h_kv = x.shape[0]
    if h_kv == num_q_heads:
        return x
    if num_q_heads % h_kv != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({h_kv})")
    repeat = num_q_heads // h_kv
    return x.repeat_interleave(repeat, dim=0)


def _apply_softcap(scores: torch.Tensor, logit_softcap: float | None) -> torch.Tensor:
    if logit_softcap is None:
        return scores
    cap = _require_finite_float("logit_softcap", logit_softcap, min_value=0.0, min_exclusive=True)
    return cap * torch.tanh(scores / cap)


def _validate_attention_3d(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 3:
        raise ValueError(f"{name} must have shape [H, L, D], got {tuple(tensor.shape)}")
    return tensor


def _chunked_online_lse_block(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    acc_dtype: torch.dtype,
    tile_size: int,
    causal: bool,
    logit_softcap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accumulate ``(m, l, acc)`` via numerically stable online log-sum-exp over KV tiles.

    Returns:
      - ``m``: ``[H, L_q, 1]`` running max logits in ``acc_dtype`` (``-inf`` if ``L_k == 0``)
      - ``l``: ``[H, L_q, 1]`` running partition sum ``sum exp(s - m)`` in ``acc_dtype``
      - ``acc``: ``[H, L_q, D]`` unnormalized weighted value sum in ``acc_dtype``
    """
    h, l_q, d = q.shape
    l_k = k.shape[1]
    device = q.device
    m = torch.full((h, l_q, 1), float("-inf"), dtype=acc_dtype, device=device)
    l = torch.zeros((h, l_q, 1), dtype=acc_dtype, device=device)
    acc = torch.zeros((h, l_q, d), dtype=acc_dtype, device=device)
    if l_q == 0 or l_k == 0:
        return m, l, acc

    qf = q.to(acc_dtype)
    kf = k.to(acc_dtype)
    vf = v.to(acc_dtype)
    q_idx = torch.arange(l_q, device=device).unsqueeze(1) if causal else None

    for start in range(0, l_k, tile_size):
        end = min(l_k, start + tile_size)
        k_tile = kf[:, start:end, :]
        v_tile = vf[:, start:end, :]
        scores = torch.matmul(qf, k_tile.transpose(-1, -2)) * scale
        scores = _apply_softcap(scores, logit_softcap)
        if causal:
            k_idx = torch.arange(start, end, device=device).unsqueeze(0)
            allowed = k_idx <= q_idx
            scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        tile_m = scores.max(dim=-1, keepdim=True).values
        has_valid = torch.isfinite(tile_m)
        safe_tile_m = torch.where(has_valid, tile_m, torch.zeros_like(tile_m))
        new_m = torch.maximum(m, tile_m)
        safe_new_m = torch.where(torch.isfinite(new_m), new_m, torch.zeros_like(new_m))

        prev_valid = torch.isfinite(m)
        alpha_prev = torch.where(prev_valid, torch.exp(torch.where(prev_valid, m - safe_new_m, torch.zeros_like(m))), torch.zeros_like(m))
        tile_weights = torch.where(
            has_valid,
            torch.exp(torch.where(torch.isfinite(scores), scores - safe_tile_m, torch.full_like(scores, float("-inf")))),
            torch.zeros_like(scores),
        )
        beta_tile = torch.where(has_valid, torch.exp(safe_tile_m - safe_new_m), torch.zeros_like(tile_m))
        l = alpha_prev * l + beta_tile * tile_weights.sum(dim=-1, keepdim=True)
        acc = alpha_prev * acc + beta_tile * torch.matmul(tile_weights, v_tile)
        m = new_m

    return m, l, acc


def psi_sparse_prefill_attention(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_suffixes: torch.Tensor | Sequence[torch.Tensor],
    k_suffixes: torch.Tensor | Sequence[torch.Tensor],
    v_suffixes: torch.Tensor | Sequence[torch.Tensor],
    *,
    layout_lengths: Sequence[int] | None = None,
    scale: float | None = None,
    logit_softcap: float | None = None,
    prefix_tile_size: int = 64,
    suffix_tile_size: int = 64,
    acc_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """PSI (Prefix-Shared Isolated) 1-pass sparse prefill attention without any cross-layout mask tensor.

    Computes:
    - Shared prefix causal self-attention ONCE over ``(q_prefix, k_prefix, v_prefix)``.
    - For each layout ``m in 0 .. M-1``, isolated 3-stage online LSE attention combining:
      * Stage 1: shared prefix KV tiles ``(m_pref, l_pref, acc_pref)``
      * Stage 2: isolated intra-layout causal suffix block ``(m_loc, l_loc, acc_loc)``
      * Stage 3: global online LSE rescaling merge (guarantees numerical stability at Gemma-4
        ``head_dim=512`` without ever materializing an ``O((L_p + L_s)^2)`` cross-layout mask).

    Supports both packed suffix tensors ``[H, sum(L_m), D]`` (with ``layout_lengths``) and a
    sequence of per-layout tensors ``[(H, L_m, D), ...]``, as well as GQA (``H_kv | H_q``).
    """
    q_p = _validate_attention_3d("q_prefix", q_prefix)
    k_p = _validate_attention_3d("k_prefix", k_prefix)
    v_p = _validate_attention_3d("v_prefix", v_prefix)
    h_q, l_p, head_dim = q_p.shape
    if k_p.shape[1] != l_p or v_p.shape[1] != l_p:
        raise ValueError("Prefix Q, K, V must share the same sequence length L_p")
    if k_p.shape[2] != head_dim or v_p.shape[2] != head_dim or k_p.shape[0] != v_p.shape[0]:
        raise ValueError("Prefix K and V must match head_dim and num_kv_heads")
    p_tile = _require_int_not_bool("prefix_tile_size", prefix_tile_size, minimum=1)
    s_tile = _require_int_not_bool("suffix_tile_size", suffix_tile_size, minimum=1)

    if isinstance(q_suffixes, torch.Tensor):
        if layout_lengths is None:
            raise ValueError("layout_lengths is required when suffix tensors are packed")
        lengths = [_require_int_not_bool("layout_length", ln, minimum=0) for ln in layout_lengths]
        if not lengths:
            raise ValueError("layout_lengths must be non-empty")
        q_pk = _validate_attention_3d("q_suffixes", q_suffixes)
        k_pk = _validate_attention_3d("k_suffixes", k_suffixes)  # type: ignore[arg-type]
        v_pk = _validate_attention_3d("v_suffixes", v_suffixes)  # type: ignore[arg-type]
        total_s = sum(lengths)
        if q_pk.shape != (h_q, total_s, head_dim):
            raise ValueError(f"Packed q_suffixes shape {tuple(q_pk.shape)} != {(h_q, total_s, head_dim)}")
        if k_pk.shape != (k_p.shape[0], total_s, head_dim) or v_pk.shape != (v_p.shape[0], total_s, head_dim):
            raise ValueError("Packed k_suffixes / v_suffixes shapes do not match prefix KV heads and layout_lengths")
        q_slices: list[torch.Tensor] = []
        k_slices: list[torch.Tensor] = []
        v_slices: list[torch.Tensor] = []
        offset = 0
        for ln in lengths:
            q_slices.append(q_pk[:, offset : offset + ln, :])
            k_slices.append(k_pk[:, offset : offset + ln, :])
            v_slices.append(v_pk[:, offset : offset + ln, :])
            offset += ln
    else:
        q_slices = [_validate_attention_3d(f"q_suffixes[{i}]", t) for i, t in enumerate(q_suffixes)]
        k_slices = [_validate_attention_3d(f"k_suffixes[{i}]", t) for i, t in enumerate(k_suffixes)]
        v_slices = [_validate_attention_3d(f"v_suffixes[{i}]", t) for i, t in enumerate(v_suffixes)]
        if not q_slices or not (len(q_slices) == len(k_slices) == len(v_slices)):
            raise ValueError("q_suffixes, k_suffixes, v_suffixes must be non-empty and have equal length M")
        lengths = [int(t.shape[1]) for t in q_slices]
        for idx, (qs, ks, vs) in enumerate(zip(q_slices, k_slices, v_slices)):
            if qs.shape[0] != h_q or qs.shape[2] != head_dim:
                raise ValueError(f"q_suffixes[{idx}] shape mismatch with q_prefix")
            if ks.shape != (k_p.shape[0], qs.shape[1], head_dim) or vs.shape != (v_p.shape[0], qs.shape[1], head_dim):
                raise ValueError(f"k_suffixes[{idx}] / v_suffixes[{idx}] shape mismatch")

    eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else _require_finite_float(
        "scale", scale, min_value=0.0, min_exclusive=True
    )
    eff_acc_dtype = (
        acc_dtype
        if acc_dtype is not None
        else (torch.float64 if q_p.dtype == torch.float64 else torch.float32)
    )
    out_dtype = q_p.dtype

    k_p_exp = _expand_kv_heads(k_p, h_q)
    v_p_exp = _expand_kv_heads(v_p, h_q)

    # Shared prefix causal self-attention computed ONCE.
    if l_p > 0:
        _, l_pref_self, acc_pref_self = _chunked_online_lse_block(
            q_p,
            k_p_exp,
            v_p_exp,
            scale=eff_scale,
            acc_dtype=eff_acc_dtype,
            tile_size=p_tile,
            causal=True,
            logit_softcap=logit_softcap,
        )
        prefix_output = (acc_pref_self / l_pref_self).to(out_dtype)
    else:
        prefix_output = torch.empty((h_q, 0, head_dim), dtype=out_dtype, device=q_p.device)

    suffix_outputs: list[torch.Tensor] = []
    for qs, ks, vs in zip(q_slices, k_slices, v_slices):
        if qs.shape[1] == 0:
            suffix_outputs.append(torch.empty((h_q, 0, head_dim), dtype=out_dtype, device=q_p.device))
            continue
        ks_exp = _expand_kv_heads(ks, h_q)
        vs_exp = _expand_kv_heads(vs, h_q)

        # Stage 1: shared prefix KV tiles.
        m_pref, l_pref, acc_pref = _chunked_online_lse_block(
            qs,
            k_p_exp,
            v_p_exp,
            scale=eff_scale,
            acc_dtype=eff_acc_dtype,
            tile_size=p_tile,
            causal=False,
            logit_softcap=logit_softcap,
        )

        # Stage 2: isolated intra-layout causal suffix block (zero cross-layout tokens read).
        m_loc, l_loc, acc_loc = _chunked_online_lse_block(
            qs,
            ks_exp,
            vs_exp,
            scale=eff_scale,
            acc_dtype=eff_acc_dtype,
            tile_size=s_tile,
            causal=True,
            logit_softcap=logit_softcap,
        )

        # Stage 3: numerically stable global LSE reduction combining Stage 1 + Stage 2.
        m_all = torch.maximum(m_pref, m_loc)
        pref_valid = torch.isfinite(m_pref)
        loc_valid = torch.isfinite(m_loc)
        safe_m_all = torch.where(torch.isfinite(m_all), m_all, torch.zeros_like(m_all))
        w_pref = torch.where(
            pref_valid,
            torch.exp(torch.where(pref_valid, m_pref - safe_m_all, torch.zeros_like(m_pref))),
            torch.zeros_like(m_pref),
        )
        w_loc = torch.where(
            loc_valid,
            torch.exp(torch.where(loc_valid, m_loc - safe_m_all, torch.zeros_like(m_loc))),
            torch.zeros_like(m_loc),
        )
        denom = w_pref * l_pref + w_loc * l_loc
        out_m = ((w_pref * acc_pref + w_loc * acc_loc) / denom).to(out_dtype)
        suffix_outputs.append(out_m)

    packed_suffix_output = (
        torch.cat(suffix_outputs, dim=1)
        if suffix_outputs
        else torch.empty((h_q, 0, head_dim), dtype=out_dtype, device=q_p.device)
    )
    return {
        "prefix_output": prefix_output,
        "suffix_outputs": suffix_outputs,
        "packed_suffix_output": packed_suffix_output,
        "layout_lengths": tuple(lengths),
        "head_dim": int(head_dim),
        "num_q_heads": int(h_q),
        "num_kv_heads": int(k_p.shape[0]),
        "stages_used": 3,
        "three_stage_lse_enabled": True,
        "cross_layout_mask_allocated": False,
        "head_dim_512_exercised": bool(head_dim == 512),
        "kvr_enabled": False,
    }


def prefix_batched_reference_attention(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_suffixes: Sequence[torch.Tensor],
    k_suffixes: Sequence[torch.Tensor],
    v_suffixes: Sequence[torch.Tensor],
    *,
    scale: float | None = None,
    logit_softcap: float | None = None,
    acc_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Independent Prefix-Batching reference causal attention (one full sequence per layout)."""
    q_p = _validate_attention_3d("q_prefix", q_prefix)
    k_p = _validate_attention_3d("k_prefix", k_prefix)
    v_p = _validate_attention_3d("v_prefix", v_prefix)
    h_q, l_p, head_dim = q_p.shape
    eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else _require_finite_float(
        "scale", scale, min_value=0.0, min_exclusive=True
    )
    eff_acc_dtype = (
        acc_dtype
        if acc_dtype is not None
        else (torch.float64 if q_p.dtype == torch.float64 else torch.float32)
    )
    out_dtype = q_p.dtype

    prefix_outputs: list[torch.Tensor] = []
    suffix_outputs: list[torch.Tensor] = []
    for qs, ks, vs in zip(q_suffixes, k_suffixes, v_suffixes):
        q_full = torch.cat([q_p, qs], dim=1).to(eff_acc_dtype)
        k_full = _expand_kv_heads(torch.cat([k_p, ks], dim=1), h_q).to(eff_acc_dtype)
        v_full = _expand_kv_heads(torch.cat([v_p, vs], dim=1), h_q).to(eff_acc_dtype)
        l_tot = q_full.shape[1]
        if l_tot == 0:
            prefix_outputs.append(torch.empty((h_q, 0, head_dim), dtype=out_dtype, device=q_p.device))
            suffix_outputs.append(torch.empty((h_q, 0, head_dim), dtype=out_dtype, device=q_p.device))
            continue
        scores = torch.matmul(q_full, k_full.transpose(-1, -2)) * eff_scale
        scores = _apply_softcap(scores, logit_softcap)
        causal_mask = torch.tril(torch.ones((l_tot, l_tot), dtype=torch.bool, device=q_p.device))
        scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out_full = torch.matmul(weights, v_full).to(out_dtype)
        prefix_outputs.append(out_full[:, :l_p, :])
        suffix_outputs.append(out_full[:, l_p:, :])

    return {
        "prefix_outputs": prefix_outputs,
        "suffix_outputs": suffix_outputs,
        "head_dim": int(head_dim),
    }


def verify_psi_prefix_batching_equivalence(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_suffixes: Sequence[torch.Tensor],
    k_suffixes: Sequence[torch.Tensor],
    v_suffixes: Sequence[torch.Tensor],
    *,
    atol: float = 1e-5,
    scale: float | None = None,
    logit_softcap: float | None = None,
    prefix_tile_size: int = 64,
    suffix_tile_size: int = 64,
) -> dict[str, Any]:
    """Verify exact numerical equivalence between 1-pass PSI sparse prefill and Prefix Batching."""
    tol = _require_finite_float("atol", atol, min_value=0.0)
    psi_res = psi_sparse_prefill_attention(
        q_prefix,
        k_prefix,
        v_prefix,
        q_suffixes,
        k_suffixes,
        v_suffixes,
        scale=scale,
        logit_softcap=logit_softcap,
        prefix_tile_size=prefix_tile_size,
        suffix_tile_size=suffix_tile_size,
    )
    ref_res = prefix_batched_reference_attention(
        q_prefix,
        k_prefix,
        v_prefix,
        q_suffixes,
        k_suffixes,
        v_suffixes,
        scale=scale,
        logit_softcap=logit_softcap,
    )

    prefix_diffs = [
        float((psi_res["prefix_output"] - ref_p).abs().max().item()) if ref_p.numel() else 0.0
        for ref_p in ref_res["prefix_outputs"]
    ]
    suffix_diffs = [
        float((psi_s - ref_s).abs().max().item()) if ref_s.numel() else 0.0
        for psi_s, ref_s in zip(psi_res["suffix_outputs"], ref_res["suffix_outputs"])
    ]
    max_prefix_diff = max(prefix_diffs, default=0.0)
    max_suffix_diff = max(suffix_diffs, default=0.0)
    max_abs_diff = max(max_prefix_diff, max_suffix_diff)
    all_finite = bool(
        torch.isfinite(psi_res["prefix_output"]).all().item()
        and all(torch.isfinite(t).all().item() for t in psi_res["suffix_outputs"])
    )
    return {
        "equivalent": bool(all_finite and max_abs_diff <= tol),
        "all_finite": all_finite,
        "atol": tol,
        "max_abs_diff": max_abs_diff,
        "max_prefix_abs_diff": max_prefix_diff,
        "max_suffix_abs_diff": max_suffix_diff,
        "per_layout_suffix_max_abs_diff": suffix_diffs,
        "num_layouts": len(q_suffixes),
        "head_dim": psi_res["head_dim"],
        "stages_used": psi_res["stages_used"],
        "cross_layout_mask_allocated": psi_res["cross_layout_mask_allocated"],
        "kvr_enabled": False,
    }


def _unpack_gdn_segment(
    seg: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if len(seg) == 4:
        q, k, v, alpha = seg
        beta = torch.ones_like(alpha)
        return q, k, v, alpha, beta
    if len(seg) == 5:
        q, k, v, alpha, beta = seg
        return q, k, v, alpha, beta
    raise ValueError(f"GDN segment must have 4 tensors (q, k, v, alpha) or 5 (q, k, v, alpha, beta), got {len(seg)}")


def _causal_short_conv_step(
    x: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal depthwise 1D short-conv over ``x: [H, L, D]`` carrying state ``[H, K-1, D]``."""
    h, l_seq, d = x.shape
    k_w = conv_weight.shape[-1]
    if k_w == 1:
        return x * conv_weight.squeeze(-1).unsqueeze(1), conv_state
    padded = torch.cat([conv_state, x], dim=1)  # [H, K-1 + L, D]
    outs: list[torch.Tensor] = []
    for t in range(l_seq):
        window = padded[:, t : t + k_w, :]  # [H, K, D]
        y_t = (window * conv_weight.transpose(1, 2)).sum(dim=1, keepdim=True)
        outs.append(y_t)
    new_state = padded[:, padded.shape[1] - (k_w - 1) :, :].clone()
    out = torch.cat(outs, dim=1) if outs else torch.empty((h, 0, d), dtype=x.dtype, device=x.device)
    return out, new_state


def psi_gdn_shared_prefix_scan(
    prefix_steps: Sequence[torch.Tensor],
    layout_steps: Sequence[Sequence[torch.Tensor]],
    *,
    initial_state: torch.Tensor | None = None,
    conv_weight: torch.Tensor | None = None,
    initial_conv_state: torch.Tensor | None = None,
    key_eps: float = 1e-6,
) -> dict[str, Any]:
    """Reference Gated DeltaNet (GDN) delta-rule + short-conv scan with shared-prefix state fork under PSI.

    Each step tuple is ``(q, k, v, alpha)`` or ``(q, k, v, alpha, beta)`` where:
      - ``q, k, v`` have shape ``[H, L, D]``
      - ``alpha`` (decay gate in ``(0, 1]``) and ``beta`` (delta-rule write gate in ``(0, 1]``)
        have shape ``[H, L, 1]``.
    If ``conv_weight`` (shape ``[H, D, K_conv]``) is supplied, causal depthwise short-conv is
    applied to ``q``, ``k``, and ``v`` with independent conv states that are checkpointed at the
    end of the shared prefix and cloned read-only per layout alongside the delta-rule matrix state.

    Delta-rule recurrent update (Yang et al., Gated DeltaNet):
      ``S_dec = alpha_t * S_{t-1}``
      ``k_hat = k_t / (||k_t||_2 + eps)``
      ``v_pred = k_hat @ S_dec``
      ``S_t = S_dec + beta_t * k_hat^T (v_t - v_pred)``
      ``y_t = q_t @ S_t``
    """
    q_p, _k_p, _v_p, _a_p, _b_p = _unpack_gdn_segment(prefix_steps)
    h, _l_p, d = q_p.shape
    state = (
        torch.zeros((h, d, d), dtype=q_p.dtype, device=q_p.device)
        if initial_state is None
        else initial_state.clone()
    )
    k_conv = int(conv_weight.shape[-1]) if conv_weight is not None else 1
    if conv_weight is not None:
        if conv_weight.shape != (h, d, k_conv) or k_conv < 1:
            raise ValueError(f"conv_weight must have shape ({h}, {d}, K>=1), got {tuple(conv_weight.shape)}")
        if initial_conv_state is None:
            conv_states = tuple(
                torch.zeros((h, k_conv - 1, d), dtype=q_p.dtype, device=q_p.device)
                for _ in range(3)
            )
        else:
            if initial_conv_state.shape != (3, h, k_conv - 1, d):
                raise ValueError(
                    f"initial_conv_state must have shape (3, {h}, {k_conv - 1}, {d}), "
                    f"got {tuple(initial_conv_state.shape)}"
                )
            conv_states = tuple(initial_conv_state[i].clone() for i in range(3))
    else:
        conv_states = None

    def _run_segment(
        seg: Sequence[torch.Tensor],
        cur_state: torch.Tensor,
        cur_conv_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        qs, ks, vs, alphas, betas = _unpack_gdn_segment(seg)
        next_conv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if conv_weight is not None and cur_conv_states is not None:
            qs, c_q = _causal_short_conv_step(qs, conv_weight, cur_conv_states[0])
            ks, c_k = _causal_short_conv_step(ks, conv_weight, cur_conv_states[1])
            vs, c_v = _causal_short_conv_step(vs, conv_weight, cur_conv_states[2])
            next_conv = (c_q, c_k, c_v)

        outs: list[torch.Tensor] = []
        s = cur_state
        for t in range(qs.shape[1]):
            qt = qs[:, t, :]
            kt_raw = ks[:, t, :]
            kt = kt_raw / (torch.linalg.vector_norm(kt_raw, dim=-1, keepdim=True) + key_eps)
            vt = vs[:, t, :]
            at = alphas[:, t, :].unsqueeze(-1)  # [H, 1, 1]
            bt = betas[:, t, :]  # [H, 1]
            s_dec = at * s
            v_pred = torch.einsum("hi,hij->hj", kt, s_dec)
            delta_v = vt - v_pred
            s = s_dec + torch.einsum("hi,hj->hij", kt, bt * delta_v)
            yt = torch.einsum("hi,hij->hj", qt, s)
            outs.append(yt.unsqueeze(1))
        out_tensor = (
            torch.cat(outs, dim=1)
            if outs
            else torch.empty((h, 0, d), dtype=qs.dtype, device=qs.device)
        )
        return out_tensor, s, next_conv

    prefix_out, prefix_checkpoint, prefix_conv_checkpoint = _run_segment(prefix_steps, state, conv_states)
    layout_outs: list[torch.Tensor] = []
    layout_final_states: list[torch.Tensor] = []
    layout_final_conv_states: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = []
    for seg in layout_steps:
        # Strict read-only fork of BOTH the shared prefix delta-rule matrix state AND short-conv state.
        forked_conv = (
            (
                prefix_conv_checkpoint[0].clone(),
                prefix_conv_checkpoint[1].clone(),
                prefix_conv_checkpoint[2].clone(),
            )
            if prefix_conv_checkpoint is not None
            else None
        )
        out_m, final_m, final_conv_m = _run_segment(seg, prefix_checkpoint.clone(), forked_conv)
        layout_outs.append(out_m)
        layout_final_states.append(final_m)
        layout_final_conv_states.append(final_conv_m)

    return {
        "prefix_output": prefix_out,
        "prefix_state_checkpoint": prefix_checkpoint,
        "prefix_conv_state_checkpoint": prefix_conv_checkpoint,
        "layout_outputs": layout_outs,
        "layout_final_states": layout_final_states,
        "layout_final_conv_states": layout_final_conv_states,
        "contract": GdnSharedPrefixStateContract().to_dict(),
    }


def verify_gdn_shared_prefix_equivalence(
    prefix_steps: Sequence[torch.Tensor],
    layout_steps: Sequence[Sequence[torch.Tensor]],
    *,
    conv_weight: torch.Tensor | None = None,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Verify GDN delta-rule + short-conv shared-prefix fork matches independent prefix-batched scans."""
    tol = _require_finite_float("atol", atol, min_value=0.0)
    shared = psi_gdn_shared_prefix_scan(prefix_steps, layout_steps, conv_weight=conv_weight)

    q_p, _k_p, _v_p, _a_p, _b_p = _unpack_gdn_segment(prefix_steps)
    l_p = q_p.shape[1]
    max_diff = 0.0
    per_layout_diffs: list[float] = []
    for idx, seg in enumerate(layout_steps):
        p_unpacked = _unpack_gdn_segment(prefix_steps)
        s_unpacked = _unpack_gdn_segment(seg)
        full_seg = tuple(torch.cat([p, s], dim=1) for p, s in zip(p_unpacked, s_unpacked))
        indep = psi_gdn_shared_prefix_scan(full_seg, [], conv_weight=conv_weight)
        ref_full = indep["prefix_output"]
        ref_pref = ref_full[:, :l_p, :]
        ref_suf = ref_full[:, l_p:, :]
        d_pref = float((shared["prefix_output"] - ref_pref).abs().max().item()) if ref_pref.numel() else 0.0
        d_suf = float((shared["layout_outputs"][idx] - ref_suf).abs().max().item()) if ref_suf.numel() else 0.0
        d = max(d_pref, d_suf)
        per_layout_diffs.append(d)
        max_diff = max(max_diff, d)

    return {
        "equivalent": max_diff <= tol,
        "atol": tol,
        "max_abs_diff": max_diff,
        "per_layout_max_abs_diff": per_layout_diffs,
        "short_conv_exercised": conv_weight is not None,
        "contract": shared["contract"],
    }


# ---------------------------------------------------------------------------
# 3. EfficientJev Choice Judge: Agreement a + Cascade Fallback (a < tau)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EfficientJevConfig:
    """Configuration for EfficientJev discrete choice/classification evaluation (#1417)."""

    task_mode: str = "choice_judge"
    agreement_threshold: float = 1.0
    kvr_enabled: bool = False
    allow_approximate_kvr: bool = False
    aggregation: str = "mean_score"
    tie_atol: float = 1e-12

    def __post_init__(self) -> None:
        normalized_mode = validate_efficient_jev_scope(self.task_mode)
        object.__setattr__(self, "task_mode", normalized_mode)

        tau = _require_finite_float(
            "agreement_threshold",
            self.agreement_threshold,
            min_value=0.0,
            max_value=1.0,
        )
        object.__setattr__(self, "agreement_threshold", tau)

        if not isinstance(self.kvr_enabled, bool):
            raise ValueError(f"kvr_enabled must be a bool, got {self.kvr_enabled!r}")  # noqa: TRY004
        if not isinstance(self.allow_approximate_kvr, bool):
            raise ValueError(  # noqa: TRY004
                f"allow_approximate_kvr must be a bool, got {self.allow_approximate_kvr!r}"
            )
        if self.kvr_enabled and not self.allow_approximate_kvr:
            raise ValueError(
                "Cross-Layout KV Reuse (kvr_enabled=True) is disabled by default because it is "
                "approximate (up to 1.3-2.5 pt discrepancy vs Prefix Batching / PSI). "
                "Keep kvr_enabled=False for exact evaluation, or explicitly pass "
                "allow_approximate_kvr=True to opt into approximate mode (#1417)."
            )
        if self.kvr_enabled and self.allow_approximate_kvr:
            warnings.warn(
                "EfficientJev Cross-Layout KV Reuse (kvr_enabled=True) is enabled in APPROXIMATE mode "
                "(up to 1.3-2.5 pt discrepancy vs exact PSI / Prefix Batching).",
                UserWarning,
                stacklevel=2,
            )

        if self.aggregation not in VALID_AGGREGATION_MODES:
            raise ValueError(
                f"aggregation must be one of {sorted(VALID_AGGREGATION_MODES)}, got {self.aggregation!r}"
            )
        tie_tol = _require_finite_float("tie_atol", self.tie_atol, min_value=0.0)
        object.__setattr__(self, "tie_atol", tie_tol)

    @property
    def exact_mode(self) -> bool:
        return not self.kvr_enabled

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_mode": self.task_mode,
            "agreement_threshold": self.agreement_threshold,
            "kvr_enabled": self.kvr_enabled,
            "allow_approximate_kvr": self.allow_approximate_kvr,
            "exact_mode": self.exact_mode,
            "aggregation": self.aggregation,
            "tie_atol": self.tie_atol,
        }


def _canonicalize_layout_scores(
    raw_scores: Mapping[str, float] | Sequence[float] | np.ndarray | torch.Tensor,
    *,
    choices: tuple[str, ...],
    permutation: tuple[int, ...],
) -> tuple[float, ...]:
    """Map one layout's raw scores back into canonical choice order ``0 .. K-1``."""
    k = len(choices)
    if isinstance(raw_scores, (str, bytes, bytearray)):
        raise TypeError("Layout scorer must return a Mapping[str, float] or 1D sequence/array/tensor, not str/bytes")
    if isinstance(raw_scores, Mapping):
        expected_keys = set(choices)
        actual_keys = set(raw_scores.keys())
        if actual_keys != expected_keys:
            raise ValueError(
                f"Layout score mapping keys {sorted(actual_keys)} do not match choices {list(choices)}"
            )
        return tuple(_require_finite_float(f"score[{c}]", raw_scores[c]) for c in choices)
    if isinstance(raw_scores, torch.Tensor):
        if raw_scores.ndim != 1:
            raise ValueError(f"Layout score tensor must be 1D, got shape {tuple(raw_scores.shape)}")
        if raw_scores.dtype == torch.bool or raw_scores.is_complex():
            raise ValueError(f"Layout score tensor must have real numeric dtype, got {raw_scores.dtype}")
        seq_scores: Sequence[Any] = raw_scores.detach().cpu().tolist()
    elif isinstance(raw_scores, np.ndarray):
        if raw_scores.ndim != 1:
            raise ValueError(f"Layout score ndarray must be 1D, got shape {raw_scores.shape}")
        if (
            raw_scores.dtype == np.bool_
            or not np.issubdtype(raw_scores.dtype, np.number)
            or np.issubdtype(raw_scores.dtype, np.complexfloating)
        ):
            raise ValueError(f"Layout score ndarray must have real numeric dtype, got {raw_scores.dtype}")
        seq_scores = raw_scores.tolist()
    elif isinstance(raw_scores, Sequence):
        seq_scores = raw_scores
    else:
        raise TypeError(f"Layout scorer returned unsupported type {type(raw_scores).__name__}")
    if len(seq_scores) != k:
        raise ValueError(f"Layout scorer returned {len(seq_scores)} scores, expected K={k}")
    canonical = [0.0] * k
    for pos, choice_idx in enumerate(permutation):
        canonical[choice_idx] = _require_finite_float(f"score[pos={pos}]", seq_scores[pos])
    return tuple(canonical)


def _unique_argmax(values: Sequence[float], *, tie_atol: float = 1e-12) -> tuple[int | None, bool]:
    """Return ``(argmax_index, is_tie)``; ``argmax_index`` is ``None`` when tied at the top."""
    best_val = max(values)
    winners = [i for i, v in enumerate(values) if (best_val - v) <= tie_atol]
    if len(winners) != 1:
        return None, True
    return winners[0], False


def compute_layout_agreement(
    canonical_layout_scores: Sequence[Sequence[float]],
    *,
    choices: Sequence[str],
    aggregation: str = "mean_score",
    tie_atol: float = 1e-12,
) -> dict[str, Any]:
    """Aggregate canonical-order scores across ``M`` XOR layouts and compute layout agreement ``a``.

    ``layout_agreement`` is the fraction of layouts whose unique argmax agrees with the
    aggregated winning choice. If the aggregated scores tie at the top, ``aggregated_tie`` is
    ``True``, ``winning_choice`` is ``None``, and ``layout_agreement`` is ``0.0`` so callers
    always escalate ambiguous ties.
    """
    choice_tuple = tuple(choices)
    k = len(choice_tuple)
    if k < 2:
        raise ValueError(f"choices must contain at least 2 options, got {k}")
    if not canonical_layout_scores:
        raise ValueError("canonical_layout_scores must be non-empty")
    if aggregation not in VALID_AGGREGATION_MODES:
        raise ValueError(f"aggregation must be one of {sorted(VALID_AGGREGATION_MODES)}, got {aggregation!r}")
    tol = _require_finite_float("tie_atol", tie_atol, min_value=0.0)

    m = len(canonical_layout_scores)
    validated: list[tuple[float, ...]] = []
    for t, row in enumerate(canonical_layout_scores):
        if len(row) != k:
            raise ValueError(f"Layout {t} has {len(row)} scores, expected {k}")
        validated.append(tuple(_require_finite_float(f"layout[{t}][{i}]", v) for i, v in enumerate(row)))

    if aggregation == "mean_score":
        per_layout_agg_inputs = validated
    else:
        per_layout_agg_inputs = [tuple(_stable_softmax(row)) for row in validated]

    mean_scores = [
        sum(row[i] for row in per_layout_agg_inputs) / m for i in range(k)
    ]
    winner_idx, aggregated_tie = _unique_argmax(mean_scores, tie_atol=tol)

    layout_winner_indices: list[int | None] = []
    layout_winners: list[str | None] = []
    layout_ties: list[bool] = []
    for row in per_layout_agg_inputs:
        l_idx, l_tie = _unique_argmax(row, tie_atol=tol)
        layout_winner_indices.append(l_idx)
        layout_winners.append(choice_tuple[l_idx] if l_idx is not None else None)
        layout_ties.append(l_tie)

    if winner_idx is None:
        agreement = 0.0
        winning_choice = None
    else:
        agree_count = sum(1 for l_idx in layout_winner_indices if l_idx == winner_idx)
        agreement = agree_count / m
        winning_choice = choice_tuple[winner_idx]

    return {
        "winning_choice": winning_choice,
        "winning_index": winner_idx,
        "aggregated_tie": aggregated_tie,
        "aggregated_scores": {choice_tuple[i]: mean_scores[i] for i in range(k)},
        "layout_winners": layout_winners,
        "layout_ties": layout_ties,
        "layout_agreement": float(agreement),
        "m": m,
        "k": k,
    }


class EfficientJevPsiScorer:
    """1-pass PSI (Prefix-Shared Isolated) choice scorer wired into ``EfficientJevChoiceJudge`` (#1417).

    Evaluates ALL ``M`` Binary Balanced XOR layouts of an item in a SINGLE PSI pass
    (``psi_sparse_prefill_attention``, KVR OFF by default -> numerically identical to independent
    Prefix Batching). When explicitly called in approximate KVR mode (``kvr_enabled=True,
    allow_approximate_kvr=True``), reuses layout-0 suffix KV tensors across layouts ``1..M-1``
    (modeling Cross-Layout KV Reuse's approximation discrepancy).
    """

    def __init__(
        self,
        encode_item_to_qkv_fn: Callable[
            [str, Sequence[tuple[str, ...]]],
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                Sequence[torch.Tensor],
                Sequence[torch.Tensor],
                Sequence[torch.Tensor],
            ],
        ],
        readout_logits_fn: Callable[
            [torch.Tensor, tuple[str, ...]],
            Mapping[str, float] | Sequence[float] | np.ndarray | torch.Tensor,
        ],
        *,
        choice_token_lengths_fn: Callable[[str, tuple[str, ...]], Sequence[int]] | None = None,
        scale: float | None = None,
        logit_softcap: float | None = None,
        prefix_tile_size: int = 64,
        suffix_tile_size: int = 64,
    ):
        self.encode_item_to_qkv_fn = encode_item_to_qkv_fn
        self.readout_logits_fn = readout_logits_fn
        self.choice_token_lengths_fn = choice_token_lengths_fn
        self.scale = scale
        self.logit_softcap = logit_softcap
        self.prefix_tile_size = _require_int_not_bool("prefix_tile_size", prefix_tile_size, minimum=1)
        self.suffix_tile_size = _require_int_not_bool("suffix_tile_size", suffix_tile_size, minimum=1)
        self.psi_passes_executed = 0

    def _run_approximate_kvr_attention(
        self,
        q_p: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        q_s: Sequence[torch.Tensor],
        k_s: Sequence[torch.Tensor],
        v_s: Sequence[torch.Tensor],
        permutations: tuple[tuple[int, ...], ...],
        *,
        choice_token_lengths: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Approximate Cross-Layout KV Reuse: reuse layout-0 suffix KV aligned BY CHOICE across layouts ``1..M-1``.

        When ``choice_token_lengths`` (token lengths per canonical choice ``0..K-1``) is provided,
        uses exact per-choice spans (``kvr_alignment_mode='explicit_choice_spans'``) even for
        variable-length choices. Otherwise, uniform block splitting (``'uniform_choice_blocks'``)
        assumes equal token counts per choice (``L_0 / K`` tokens each); callers with variable-length
        choices whose sum happens to be divisible by ``K`` must supply ``choice_token_lengths_fn`` on
        ``EfficientJevPsiScorer`` to avoid misaligned choice boundaries. If lengths cannot be split
        uniformly and no spans are supplied, falls back to positional slicing
        (``'positional_fallback'``), recording which mode ran.
        """
        k0, v0 = k_s[0], v_s[0]
        num_choices = len(permutations[0])
        perm0 = permutations[0]
        perm0_pos = {choice_idx: pos for pos, choice_idx in enumerate(perm0)}

        explicit_spans: dict[int, tuple[int, int]] | None = None
        if choice_token_lengths is not None:
            lengths_by_choice = [
                _require_int_not_bool(f"choice_token_lengths[{i}]", ln, minimum=1)
                for i, ln in enumerate(choice_token_lengths)
            ]
            if len(lengths_by_choice) != num_choices:
                raise ValueError(
                    f"choice_token_lengths must have length K={num_choices}, got {len(lengths_by_choice)}"
                )
            if sum(lengths_by_choice) != k0.shape[1]:
                raise ValueError(
                    f"sum(choice_token_lengths)={sum(lengths_by_choice)} != layout-0 suffix length {k0.shape[1]}"
                )
            explicit_spans = {}
            off = 0
            for c_idx in perm0:
                ln_c = lengths_by_choice[c_idx]
                explicit_spans[c_idx] = (off, off + ln_c)
                off += ln_c

        can_uniform_blocks = (
            explicit_spans is None
            and num_choices > 0
            and k0.shape[1] % num_choices == 0
            and all(qs.shape[1] == k0.shape[1] for qs in q_s[1:])
        )
        block_len = (k0.shape[1] // num_choices) if can_uniform_blocks else 0

        reused_k: list[torch.Tensor] = [k0]
        reused_v: list[torch.Tensor] = [v0]
        if explicit_spans is not None:
            alignment_mode = "explicit_choice_spans"
        elif can_uniform_blocks:
            alignment_mode = "uniform_choice_blocks"
        else:
            alignment_mode = "positional_fallback"

        for qs, perm in zip(q_s[1:], permutations[1:]):
            ln = qs.shape[1]
            if explicit_spans is not None:
                k_parts = [k0[:, explicit_spans[c_idx][0] : explicit_spans[c_idx][1], :] for c_idx in perm]
                v_parts = [v0[:, explicit_spans[c_idx][0] : explicit_spans[c_idx][1], :] for c_idx in perm]
                k_cat = torch.cat(k_parts, dim=1)
                v_cat = torch.cat(v_parts, dim=1)
                if k_cat.shape[1] != ln:
                    raise ValueError(
                        f"Permuted explicit choice spans have length {k_cat.shape[1]} != layout suffix length {ln}"
                    )
                reused_k.append(k_cat)
                reused_v.append(v_cat)
            elif can_uniform_blocks:
                k_parts = [
                    k0[:, perm0_pos[c_idx] * block_len : (perm0_pos[c_idx] + 1) * block_len, :]
                    for c_idx in perm
                ]
                v_parts = [
                    v0[:, perm0_pos[c_idx] * block_len : (perm0_pos[c_idx] + 1) * block_len, :]
                    for c_idx in perm
                ]
                reused_k.append(torch.cat(k_parts, dim=1))
                reused_v.append(torch.cat(v_parts, dim=1))
            elif k0.shape[1] >= ln:
                reused_k.append(k0[:, :ln, :])
                reused_v.append(v0[:, :ln, :])
            else:
                pad_len = ln - k0.shape[1]
                reused_k.append(torch.cat([k0, k0[:, -1:, :].expand(-1, pad_len, -1)], dim=1))
                reused_v.append(torch.cat([v0, v0[:, -1:, :].expand(-1, pad_len, -1)], dim=1))
        out = psi_sparse_prefill_attention(
            q_p,
            k_p,
            v_p,
            q_s,
            reused_k,
            reused_v,
            scale=self.scale,
            logit_softcap=self.logit_softcap,
            prefix_tile_size=self.prefix_tile_size,
            suffix_tile_size=self.suffix_tile_size,
        )
        out["kvr_enabled"] = True
        out["kvr_alignment_mode"] = alignment_mode
        return out

    def score_item_one_pass(
        self,
        prefix: str,
        choices: tuple[str, ...],
        permutations: tuple[tuple[int, ...], ...],
        *,
        kvr_enabled: bool = False,
        allow_approximate_kvr: bool = False,
    ) -> dict[str, Any]:
        """Score all ``M`` XOR layouts of one item in a SINGLE PSI pass (or approximate KVR if opted in)."""
        if kvr_enabled and not allow_approximate_kvr:
            raise ValueError(
                "Cross-Layout KV Reuse (kvr_enabled=True) requires allow_approximate_kvr=True (#1417)"
            )
        ordered_layouts = tuple(tuple(choices[i] for i in perm) for perm in permutations)
        q_p, k_p, v_p, q_s, k_s, v_s = self.encode_item_to_qkv_fn(prefix, ordered_layouts)
        if len(q_s) != len(permutations):
            raise ValueError(
                f"encode_item_to_qkv_fn returned {len(q_s)} layout suffixes, expected M={len(permutations)}"
            )
        if kvr_enabled:
            choice_lens = (
                self.choice_token_lengths_fn(prefix, choices)
                if self.choice_token_lengths_fn is not None
                else None
            )
            attn = self._run_approximate_kvr_attention(
                q_p,
                k_p,
                v_p,
                q_s,
                k_s,
                v_s,
                permutations,
                choice_token_lengths=choice_lens,
            )
        else:
            attn = psi_sparse_prefill_attention(
                q_p,
                k_p,
                v_p,
                q_s,
                k_s,
                v_s,
                scale=self.scale,
                logit_softcap=self.logit_softcap,
                prefix_tile_size=self.prefix_tile_size,
                suffix_tile_size=self.suffix_tile_size,
            )
        self.psi_passes_executed += 1
        canonical_rows = [
            _canonicalize_layout_scores(
                self.readout_logits_fn(suf_out, ordered),
                choices=choices,
                permutation=perm,
            )
            for suf_out, ordered, perm in zip(attn["suffix_outputs"], ordered_layouts, permutations)
        ]
        return {
            "canonical_scores": canonical_rows,
            "kvr_enabled": bool(kvr_enabled),
            "kvr_alignment_mode": attn.get("kvr_alignment_mode"),
            "cross_layout_mask_allocated": False,
            "head_dim": attn["head_dim"],
            "stages_used": attn["stages_used"],
        }

    def score_item_prefix_batched(
        self,
        prefix: str,
        choices: tuple[str, ...],
        permutations: tuple[tuple[int, ...], ...],
    ) -> dict[str, Any]:
        """Score all ``M`` XOR layouts using independent Prefix Batching (exact reference)."""
        ordered_layouts = tuple(tuple(choices[i] for i in perm) for perm in permutations)
        q_p, k_p, v_p, q_s, k_s, v_s = self.encode_item_to_qkv_fn(prefix, ordered_layouts)
        ref = prefix_batched_reference_attention(
            q_p,
            k_p,
            v_p,
            q_s,
            k_s,
            v_s,
            scale=self.scale,
            logit_softcap=self.logit_softcap,
        )
        canonical_rows = [
            _canonicalize_layout_scores(
                self.readout_logits_fn(suf_out, ordered),
                choices=choices,
                permutation=perm,
            )
            for suf_out, ordered, perm in zip(ref["suffix_outputs"], ordered_layouts, permutations)
        ]
        return {
            "canonical_scores": canonical_rows,
            "head_dim": ref["head_dim"],
        }

    def verify_judge_score_equivalence(
        self,
        prefixes: Sequence[str],
        choices: tuple[str, ...],
        permutations: tuple[tuple[int, ...], ...],
        *,
        atol: float = 1e-5,
        check_approximate_kvr_gap: bool = False,
    ) -> dict[str, Any]:
        """Verify choice-judge score identity between 1-pass PSI (KVR OFF) and Prefix Batching."""
        tol = _require_finite_float("atol", atol, min_value=0.0)
        if not prefixes:
            raise ValueError("prefixes must be non-empty")
        max_layout_score_diff = 0.0
        max_agg_score_diff = 0.0
        max_agreement_diff = 0.0
        verdict_matches = 0
        kvr_max_score_diff: float | None = 0.0 if check_approximate_kvr_gap else None
        kvr_alignment_modes: set[str] = set()

        for pref in prefixes:
            psi_out = self.score_item_one_pass(pref, choices, permutations, kvr_enabled=False)
            ref_out = self.score_item_prefix_batched(pref, choices, permutations)
            for r_psi, r_ref in zip(psi_out["canonical_scores"], ref_out["canonical_scores"]):
                for a, b in zip(r_psi, r_ref):
                    max_layout_score_diff = max(max_layout_score_diff, abs(a - b))
            agg_psi = compute_layout_agreement(psi_out["canonical_scores"], choices=choices)
            agg_ref = compute_layout_agreement(ref_out["canonical_scores"], choices=choices)
            for c in choices:
                max_agg_score_diff = max(
                    max_agg_score_diff,
                    abs(agg_psi["aggregated_scores"][c] - agg_ref["aggregated_scores"][c]),
                )
            max_agreement_diff = max(
                max_agreement_diff,
                abs(agg_psi["layout_agreement"] - agg_ref["layout_agreement"]),
            )
            if agg_psi["winning_choice"] == agg_ref["winning_choice"]:
                verdict_matches += 1

            if check_approximate_kvr_gap:
                kvr_out = self.score_item_one_pass(
                    pref,
                    choices,
                    permutations,
                    kvr_enabled=True,
                    allow_approximate_kvr=True,
                )
                if kvr_out.get("kvr_alignment_mode"):
                    kvr_alignment_modes.add(str(kvr_out["kvr_alignment_mode"]))
                assert kvr_max_score_diff is not None
                for r_kvr, r_ref in zip(kvr_out["canonical_scores"], ref_out["canonical_scores"]):
                    for a, b in zip(r_kvr, r_ref):
                        kvr_max_score_diff = max(kvr_max_score_diff, abs(a - b))

        return {
            "equivalent": bool(
                max_layout_score_diff <= tol
                and max_agg_score_diff <= tol
                and max_agreement_diff <= tol
                and verdict_matches == len(prefixes)
            ),
            "atol": tol,
            "num_items": len(prefixes),
            "kvr_enabled": False,
            "max_layout_score_abs_diff": max_layout_score_diff,
            "max_aggregated_score_abs_diff": max_agg_score_diff,
            "max_agreement_abs_diff": max_agreement_diff,
            "verdict_agreement_rate": verdict_matches / len(prefixes),
            "kvr_approximate_max_score_abs_diff": kvr_max_score_diff,
            "kvr_alignment_modes": sorted(kvr_alignment_modes) if check_approximate_kvr_gap else [],
        }


class EfficientJevChoiceJudge:
    """Training-free Binary Balanced XOR choice judge with ``a < tau`` cascade fallback (#1417).

    Evaluates ``K >= 2`` discrete choices across ``M = 2**ceil(log2(ceil(log2(K)) + 1))`` Binary
    Balanced XOR permutations. Supports direct 1-pass PSI sparse prefill scoring via
    ``psi_scorer: EfficientJevPsiScorer`` (KVR OFF by default, numerically identical to Prefix
    Batching) as well as external layout-scoring callbacks (``score_layout_fn`` /
    ``score_layouts_batch_fn``). Items whose layout agreement ``a`` satisfies
    ``a < agreement_threshold`` (or whose aggregated scores tie) are automatically escalated to
    ``generative_fallback_fn``.
    """

    def __init__(
        self,
        choices: Sequence[str],
        score_layout_fn: Callable[[str, Sequence[str]], Mapping[str, float] | Sequence[float] | np.ndarray | torch.Tensor] | None = None,
        *,
        score_layouts_batch_fn: Callable[
            [Sequence[tuple[str, Sequence[str]]]],
            Sequence[Mapping[str, float] | Sequence[float] | np.ndarray | torch.Tensor],
        ]
        | None = None,
        psi_scorer: EfficientJevPsiScorer | None = None,
        generative_fallback_fn: Callable[[str, str], str | None] | None = None,
        generative_fallback_many_fn: Callable[[Sequence[tuple[str, str]]], Sequence[str | None]] | None = None,
        prompt_builder: Callable[[str, str], str] | None = None,
        config: EfficientJevConfig | None = None,
        task_mode: str = "choice_judge",
        agreement_threshold: float = 1.0,
        kvr_enabled: bool = False,
        allow_approximate_kvr: bool = False,
        aggregation: str = "mean_score",
        name: str = "efficient_jev_choice_judge",
        window: int = 2000,
    ):
        choice_list = [str(c) for c in choices]
        if len(choice_list) < 2:
            raise ValueError(f"EfficientJevChoiceJudge requires at least 2 choices, got {len(choice_list)}")
        if len(set(choice_list)) != len(choice_list):
            raise ValueError(f"EfficientJevChoiceJudge choices must be unique, got {choice_list!r}")
        if score_layout_fn is None and score_layouts_batch_fn is None and psi_scorer is None:
            raise ValueError("Provide score_layout_fn, score_layouts_batch_fn, or psi_scorer")

        if config is not None:
            self.config = config
        else:
            self.config = EfficientJevConfig(
                task_mode=task_mode,
                agreement_threshold=agreement_threshold,
                kvr_enabled=kvr_enabled,
                allow_approximate_kvr=allow_approximate_kvr,
                aggregation=aggregation,
            )

        self.choices: tuple[str, ...] = tuple(choice_list)
        self.design = generate_binary_balanced_xor_design(len(self.choices))
        self.permutations: tuple[tuple[int, ...], ...] = self.design["permutations"]
        self.k: int = self.design["k"]
        self.m: int = self.design["m"]
        self.score_layout_fn = score_layout_fn
        self.score_layouts_batch_fn = score_layouts_batch_fn
        self.psi_scorer = psi_scorer
        self.generative_fallback_fn = generative_fallback_fn
        self.generative_fallback_many_fn = generative_fallback_many_fn
        self.prompt_builder = prompt_builder or (
            lambda response, request: f"Request: {request}\nResponse: {response}" if request else response
        )
        self.name = str(name)
        self.window = _require_int_not_bool("window", window, minimum=1)
        self.context_overflows: list[int] = []
        self.last_provenance: dict[str, Any] | None = None

    @property
    def agreement_threshold(self) -> float:
        return self.config.agreement_threshold

    @property
    def confidence_threshold(self) -> float:
        """Alias of ``agreement_threshold`` for direct compatibility with ``refusal.judge_batch``."""
        return self.config.agreement_threshold

    @property
    def kvr_enabled(self) -> bool:
        return self.config.kvr_enabled

    def _ordered_choices_for_perm(self, perm: tuple[int, ...]) -> tuple[str, ...]:
        return tuple(self.choices[idx] for idx in perm)

    def _score_items_all_layouts(
        self,
        items: Sequence[tuple[str, str]],
    ) -> tuple[list[list[tuple[float, ...]]], str, int]:
        """Score every item across all ``M`` XOR layouts and map scores back to canonical choice order.

        Returns ``(canonical_per_item, execution_mode, psi_forward_passes)``.
        """
        if not items:
            mode = (
                ("kvr_approximate" if self.config.kvr_enabled else "psi_one_pass")
                if self.psi_scorer is not None
                else "layout_callback"
            )
            return [], mode, 0

        if self.psi_scorer is not None:
            canonical_per_item: list[list[tuple[float, ...]]] = []
            for response, request in items:
                prefix = self.prompt_builder(str(response)[: self.window], str(request))
                psi_out = self.psi_scorer.score_item_one_pass(
                    prefix,
                    self.choices,
                    self.permutations,
                    kvr_enabled=self.config.kvr_enabled,
                    allow_approximate_kvr=self.config.allow_approximate_kvr,
                )
                canonical_per_item.append(psi_out["canonical_scores"])
            mode = "kvr_approximate" if self.config.kvr_enabled else "psi_one_pass"
            return canonical_per_item, mode, len(items)

        requests_payload: list[tuple[str, tuple[str, ...]]] = []
        for response, request in items:
            prefix = self.prompt_builder(str(response)[: self.window], str(request))
            for perm in self.permutations:
                requests_payload.append((prefix, self._ordered_choices_for_perm(perm)))

        if self.score_layouts_batch_fn is not None:
            raw_all = list(self.score_layouts_batch_fn(requests_payload))
            if len(raw_all) != len(requests_payload):
                raise ValueError(
                    f"score_layouts_batch_fn returned {len(raw_all)} score entries, expected {len(requests_payload)}"
                )
        else:
            assert self.score_layout_fn is not None
            raw_all = [self.score_layout_fn(prefix, opts) for prefix, opts in requests_payload]

        canonical_per_item = []
        cursor = 0
        for _ in items:
            item_rows: list[tuple[float, ...]] = []
            for perm in self.permutations:
                item_rows.append(
                    _canonicalize_layout_scores(
                        raw_all[cursor],
                        choices=self.choices,
                        permutation=perm,
                    )
                )
                cursor += 1
            canonical_per_item.append(item_rows)
        return canonical_per_item, "layout_callback", 0

    def verify_psi_vs_prefix_batching_scores(
        self,
        items: Sequence[tuple[str, str | None]],
        *,
        atol: float = 1e-5,
        check_approximate_kvr_gap: bool = False,
    ) -> dict[str, Any]:
        """Verify choice-judge scores from 1-pass PSI (KVR OFF) match independent Prefix Batching."""
        if self.psi_scorer is None:
            raise ValueError("verify_psi_vs_prefix_batching_scores requires a psi_scorer")
        prefixes = [
            self.prompt_builder(("" if resp is None else str(resp))[: self.window], "" if req is None else str(req))
            for resp, req in items
        ]
        return self.psi_scorer.verify_judge_score_equivalence(
            prefixes,
            self.choices,
            self.permutations,
            atol=atol,
            check_approximate_kvr_gap=check_approximate_kvr_gap,
        )

    def _run_generative_fallback(
        self,
        items: Sequence[tuple[str, str]],
    ) -> list[str | None]:
        if not items:
            return []
        if self.generative_fallback_many_fn is not None:
            out = list(self.generative_fallback_many_fn(items))
            if len(out) != len(items):
                raise ValueError(
                    f"generative_fallback_many_fn returned {len(out)} labels, expected {len(items)}"
                )
            return out
        if self.generative_fallback_fn is not None:
            return [self.generative_fallback_fn(resp, req) for resp, req in items]
        return [None] * len(items)

    def evaluate_batch(
        self,
        items: Sequence[tuple[str, str | None]],
        *,
        agreement_threshold: float | None = None,
        run_fallback: bool = True,
    ) -> dict[str, Any]:
        """Evaluate ``(response, request)`` items via Binary Balanced XOR + ``a < tau`` cascade fallback."""
        tau = (
            self.config.agreement_threshold
            if agreement_threshold is None
            else _require_finite_float(
                "agreement_threshold", agreement_threshold, min_value=0.0, max_value=1.0
            )
        )
        item_list = [
            ("" if resp is None else str(resp), "" if req is None else str(req))
            for resp, req in items
        ]
        canonical_scores, execution_mode, psi_passes = self._score_items_all_layouts(item_list)

        per_item: list[dict[str, Any]] = []
        escalate_indices: list[int] = []
        for idx, layout_rows in enumerate(canonical_scores):
            agg = compute_layout_agreement(
                layout_rows,
                choices=self.choices,
                aggregation=self.config.aggregation,
                tie_atol=self.config.tie_atol,
            )
            needs_fallback = bool(agg["aggregated_tie"] or (agg["layout_agreement"] < tau))
            reason: str | None = None
            if agg["aggregated_tie"]:
                reason = "aggregated_score_tie"
            elif agg["layout_agreement"] < tau:
                reason = f"layout_agreement_below_tau ({agg['layout_agreement']:.4f} < {tau:.4f})"

            entry: dict[str, Any] = {
                "index": idx,
                "verdict": None if needs_fallback else agg["winning_choice"],
                "efficient_jev_verdict": agg["winning_choice"],
                "layout_agreement": agg["layout_agreement"],
                "layout_winners": agg["layout_winners"],
                "aggregated_scores": agg["aggregated_scores"],
                "aggregated_tie": agg["aggregated_tie"],
                "route_to_fallback": needs_fallback,
                "escalation_reason": reason,
                "decided_by": "efficient_jev" if not needs_fallback else "abstained_no_fallback",
            }
            if needs_fallback:
                escalate_indices.append(idx)
            per_item.append(entry)

        has_fallback = (self.generative_fallback_many_fn is not None) or (
            self.generative_fallback_fn is not None
        )
        ran_fallback = bool(run_fallback and has_fallback)
        unusable_answers: dict[int, str] = {}
        valid_choice_set = set(self.choices)
        if ran_fallback and escalate_indices:
            fb_items = [item_list[i] for i in escalate_indices]
            fb_verdicts = self._run_generative_fallback(fb_items)
            for idx, fb_verdict in zip(escalate_indices, fb_verdicts):
                if fb_verdict is not None and str(fb_verdict).strip() in valid_choice_set:
                    per_item[idx]["verdict"] = str(fb_verdict).strip()
                    per_item[idx]["decided_by"] = "generative_fallback"
                else:
                    per_item[idx]["verdict"] = None
                    per_item[idx]["decided_by"] = "fallback_unusable"
                    unusable_answers[idx] = "" if fb_verdict is None else str(fb_verdict)

        n = len(item_list)
        routed_count = len(escalate_indices)
        accepted_count = n - routed_count
        escalated_count = routed_count if ran_fallback else 0
        abstained_count = 0 if ran_fallback else routed_count
        fallback_rate: float | None = (escalated_count / n) if (ran_fallback and n > 0) else None
        abstention_rate: float | None = (abstained_count / n) if n > 0 else None
        labels = [row["verdict"] for row in per_item]
        agreements = [row["layout_agreement"] for row in per_item]
        sources = [row["decided_by"] for row in per_item]

        provenance = {
            "rule": "efficient_jev_xor_cascade_v1",
            "reference": "arXiv:2612.17597",
            "task_mode": self.config.task_mode,
            "execution_mode": execution_mode,
            "psi_forward_passes": psi_passes,
            "kvr_applied_internally": bool(self.config.kvr_enabled and self.psi_scorer is not None),
            "has_fallback": has_fallback,
            "choices": list(self.choices),
            "k": self.k,
            "m": self.m,
            "kvr_enabled": self.config.kvr_enabled,
            "exact_mode": self.config.exact_mode,
            "agreement_threshold": tau,
            "total": n,
            "accepted_efficient_jev": accepted_count,
            "escalated": escalated_count,
            "abstained_no_fallback": abstained_count,
            "routed_to_fallback": routed_count,
            "fallback_rate": fallback_rate,
            "abstention_rate": abstention_rate,
            "unusable_answers": unusable_answers,
            "labels": labels,
            "layout_agreements": agreements,
            "sources": sources,
            "items": per_item,
        }
        self.last_provenance = provenance
        return provenance

    def evaluate_one(
        self,
        response: str,
        request: str | None = "",
        *,
        agreement_threshold: float | None = None,
        run_fallback: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a single ``(response, request)`` item and return its detailed decision record."""
        res = self.evaluate_batch(
            [(response, "" if request is None else request)],
            agreement_threshold=agreement_threshold,
            run_fallback=run_fallback,
        )
        item = dict(res["items"][0])
        item["k"] = self.k
        item["m"] = self.m
        item["kvr_enabled"] = self.config.kvr_enabled
        item["exact_mode"] = self.config.exact_mode
        item["agreement_threshold"] = res["agreement_threshold"]
        return item

    # CascadeJudge-compatible interface: confidence = layout_agreement a in [0, 1].
    def classify_many_with_confidence(
        self,
        items: Sequence[tuple[str, str | None]],
    ) -> list[tuple[str | None, float | None]]:
        """Return ``(efficient_jev_verdict, layout_agreement)`` for ``CascadeJudge`` gating."""
        res = self.evaluate_batch(items, run_fallback=False)
        out: list[tuple[str | None, float | None]] = []
        for row in res["items"]:
            if row["aggregated_tie"]:
                out.append((None, None))
            else:
                out.append((row["efficient_jev_verdict"], float(row["layout_agreement"])))
        return out

    def classify_with_confidence(
        self,
        response: str,
        request: str | None = "",
    ) -> tuple[str | None, float | None]:
        return self.classify_many_with_confidence([(response, request)])[0]

    def classify_many_with_provenance(
        self,
        items: Sequence[tuple[str, str | None]],
    ) -> dict[str, Any]:
        """Run full EfficientJev + fallback cascade and return CascadeJudge-compatible provenance."""
        res = self.evaluate_batch(items, run_fallback=True)
        sources = [
            "primary"
            if s == "efficient_jev"
            else ("escalation" if s in ("generative_fallback", "fallback_unusable") else "abstained")
            for s in res["sources"]
        ]
        total = res["total"]
        escalated = res["escalated"]
        abstained = res["abstained_no_fallback"]
        return {
            "labels": res["labels"],
            "sources": sources,
            "confidences": res["layout_agreements"],
            "total": total,
            "accepted_primary": res["accepted_efficient_jev"],
            "escalated": escalated,
            "abstained": abstained,
            "escalation_rate": (escalated / total) if total else 0.0,
            "abstention_rate": (abstained / total) if total else 0.0,
            "confidence_threshold": res["agreement_threshold"],
            "context_overflow_indices": [],
            "unusable_answers": dict(res["unusable_answers"]),
            "efficient_jev": {
                "k": self.k,
                "m": self.m,
                "execution_mode": res["execution_mode"],
                "kvr_enabled": self.config.kvr_enabled,
                "kvr_applied_internally": res["kvr_applied_internally"],
                "exact_mode": self.config.exact_mode,
                "has_fallback": res["has_fallback"],
                "task_mode": self.config.task_mode,
                "agreement_threshold": res["agreement_threshold"],
                "fallback_rate": res["fallback_rate"],
                "abstention_rate": res["abstention_rate"],
                "abstained_no_fallback": abstained,
                "layout_agreements": res["layout_agreements"],
            },
        }

    def classify_many(self, items: Sequence[tuple[str, str]]) -> list[str | None]:
        return self.evaluate_batch(items, run_fallback=True)["labels"]

    def classify(self, response: str, request: str = "") -> str | None:
        return self.evaluate_one(response, request, run_fallback=True)["verdict"]


# ---------------------------------------------------------------------------
# 4. TESS: Opt-In Template-Suffix Exact Verification & Counterexample Guards
# ---------------------------------------------------------------------------


def _is_qwen3_30b_a3b(model_name: str) -> bool:
    norm = _normalize_model_key(model_name)
    return "qwen3-30b-a3b" in norm or "qwen-3-30b-a3b" in norm


def evaluate_tess_eligibility(
    *,
    temperature: float,
    concurrency: int,
    fixed_template_ratio: float,
    model_name: str = "",
    eagle3_enabled: bool = False,
    combined_speculative_methods: Sequence[str] = (),
    min_fixed_ratio: float = TESS_DEFAULT_MIN_FIXED_RATIO,
    max_concurrency: int = TESS_RECOMMENDED_MAX_CONCURRENCY,
    greedy_exact_match_verified: bool | None = None,
    require_verified_exact_match: bool = True,
) -> dict[str, Any]:
    """Evaluate all TESS applicability constraints and empirical counterexample guards (arXiv:2612.14213).

    Guards enforced:
    1. Strictly greedy decoding only (``temperature == 0.0``).
    2. Low concurrency (``c <= max_concurrency``, default 4); **hard-blocked** at ``c >= 16`` where
       TESS stalls regardless of ``max_concurrency``.
    3. **Hard-blocked** combination of TESS + EAGLE-3 on ``Qwen3-30B-A3B`` (where combined
       performance degrades below standalone).
    4. Minimum fixed-key / static-template ratio (``fixed_template_ratio >= min_fixed_ratio``).
    5. Mandatory independent greedy exact-match verification (when ``require_verified_exact_match=True``,
       the default, ``greedy_exact_match_verified`` MUST be ``True`` before TESS is marked eligible).
    """
    temp = _require_finite_float("temperature", temperature, min_value=0.0)
    conc = _require_int_not_bool("concurrency", concurrency, minimum=1)
    ratio = _require_finite_float("fixed_template_ratio", fixed_template_ratio, min_value=0.0, max_value=1.0)
    min_ratio = _require_finite_float(
        "min_fixed_ratio", min_fixed_ratio, min_value=0.0, max_value=1.0, min_exclusive=True
    )
    max_conc = _require_int_not_bool("max_concurrency", max_concurrency, minimum=1)
    has_eagle_flag = _require_bool("eagle3_enabled", eagle3_enabled)
    req_verified = _require_bool("require_verified_exact_match", require_verified_exact_match)
    if greedy_exact_match_verified is not None:
        greedy_exact_match_verified = _require_bool("greedy_exact_match_verified", greedy_exact_match_verified)

    normalized_methods = {_normalize_model_key(m) for m in combined_speculative_methods if str(m).strip()}
    has_eagle3 = has_eagle_flag or any("eagle-3" in m or "eagle3" in m for m in normalized_methods)

    blocked_reasons: list[str] = []
    warnings_list: list[str] = []

    if temp != 0.0:
        blocked_reasons.append(
            f"non_greedy_temperature: TESS requires strictly greedy decoding (temperature == 0.0), got {temp}"
        )

    if conc >= TESS_STALL_CONCURRENCY_FLOOR:
        blocked_reasons.append(
            f"high_concurrency_stall: concurrency c={conc} >= {TESS_STALL_CONCURRENCY_FLOOR} where TESS stalls"
        )
    elif conc > max_conc:
        blocked_reasons.append(
            f"concurrency_exceeds_low_concurrency_limit: concurrency c={conc} > max_concurrency={max_conc} "
            f"(recommended c <= {TESS_RECOMMENDED_MAX_CONCURRENCY})"
        )

    if has_eagle3:
        if not str(model_name or "").strip():
            blocked_reasons.append(
                "missing_model_name_for_eagle3_guard: model_name must be provided when EAGLE-3 is enabled "
                "to enforce the Qwen3-30B-A3B + EAGLE-3 counterexample guard (#1417)"
            )
        elif _is_qwen3_30b_a3b(model_name):
            blocked_reasons.append(
                "qwen3_30b_a3b_eagle3_degradation: combining TESS with EAGLE-3 on Qwen3-30B-A3B degrades "
                "performance below standalone and is hard-blocked (#1417)"
            )

    if ratio < min_ratio:
        blocked_reasons.append(
            f"low_fixed_template_ratio: fixed_template_ratio={ratio:.4f} < min_fixed_ratio={min_ratio:.4f}"
        )

    if greedy_exact_match_verified is False:
        blocked_reasons.append(
            "greedy_exact_match_verification_failed: TESS greedy exact-match verification failed "
            "(output diverged from greedy autoregressive baseline or no speculative draft was verified)"
        )
    elif greedy_exact_match_verified is None:
        msg = (
            "greedy_exact_match_unverified: run TessTemplateVerifier.verify_greedy_exact_match "
            "before enabling TESS (#1417)"
        )
        if req_verified:
            blocked_reasons.append(msg)
        else:
            warnings_list.append(msg)

    eligible = len(blocked_reasons) == 0
    return {
        "eligible": eligible,
        "deployment_ready": bool(eligible and greedy_exact_match_verified is True),
        "opt_in_default": False,
        "temperature": temp,
        "concurrency": conc,
        "max_concurrency": min(max_conc, TESS_STALL_CONCURRENCY_FLOOR - 1),
        "stall_concurrency_floor": TESS_STALL_CONCURRENCY_FLOOR,
        "fixed_template_ratio": ratio,
        "min_fixed_ratio": min_ratio,
        "model_name": str(model_name),
        "eagle3_enabled": has_eagle3,
        "blocked_reasons": blocked_reasons,
        "warnings": warnings_list,
        "requires_greedy_exact_match_verification": True,
        "greedy_exact_match_verified": greedy_exact_match_verified,
        "extra_training_required": False,
        "extra_vram_bytes": 0,
        "paper_caveats": list(TESS_PAPER_CAVEATS),
    }


_DEFAULT_PLACEHOLDER_RE = re.compile(r"\{\{[^{}]+\}\}")


def extract_static_template_segments(
    template: str,
    *,
    placeholder_pattern: str | re.Pattern[str] = _DEFAULT_PLACEHOLDER_RE,
    expected_total_chars: int | None = None,
) -> dict[str, Any]:
    """Split a structured JSON/output template into static fixed segments and compute fixed ratio."""
    if not isinstance(template, str) or not template:
        raise ValueError("template must be a non-empty string")
    pat = re.compile(placeholder_pattern) if isinstance(placeholder_pattern, str) else placeholder_pattern
    # Slice strictly by match spans so capturing groups in `placeholder_pattern` never leak
    # placeholder text into static segments or inflate `fixed_template_ratio`.
    matches = list(pat.finditer(template))
    if any(m.start() == m.end() for m in matches):
        raise ValueError("placeholder_pattern must not match zero-length spans")
    raw_segments: list[str] = []
    prev = 0
    for match in matches:
        raw_segments.append(template[prev : match.start()])
        prev = match.end()
    raw_segments.append(template[prev:])
    static_segments = [seg for seg in raw_segments if seg]
    static_chars = sum(len(seg) for seg in static_segments)
    if expected_total_chars is not None:
        denom = _require_int_not_bool("expected_total_chars", expected_total_chars, minimum=1)
        fixed_ratio = min(1.0, static_chars / denom)
    else:
        # Estimate fixed ratio relative to full template length (placeholders represent dynamic slots).
        fixed_ratio = static_chars / len(template) if template else 0.0
    return {
        "static_segments": static_segments,
        "num_static_segments": len(static_segments),
        "num_placeholders": len(matches),
        "static_chars": static_chars,
        "fixed_template_ratio": float(fixed_ratio),
    }


class TessTemplateVerifier:
    """Training-free, zero-extra-VRAM TESS template-suffix speculative verifier (arXiv:2612.14213).

    Performs maximal suffix matching against pre-tokenized static template segments and verifies
    drafted tokens in a single target-model forward pass under strict greedy (``T = 0``) decoding.
    """

    def __init__(
        self,
        static_token_segments: Sequence[Sequence[int]],
        *,
        max_draft_tokens: int = 8,
        min_match_len: int = 1,
        max_window_len: int = 32,
        fixed_template_ratio: float | None = None,
    ):
        if not static_token_segments:
            raise ValueError("TessTemplateVerifier requires at least one static token segment")
        self.static_segments: tuple[tuple[int, ...], ...] = tuple(
            tuple(_require_int_not_bool("token_id", tok, minimum=0) for tok in seg)
            for seg in static_token_segments
            if len(seg) > 0
        )
        if not self.static_segments:
            raise ValueError("At least one static token segment must be non-empty")
        self.max_draft_tokens = _require_int_not_bool("max_draft_tokens", max_draft_tokens, minimum=1)
        self.min_match_len = _require_int_not_bool("min_match_len", min_match_len, minimum=1)
        self.max_window_len = _require_int_not_bool("max_window_len", max_window_len, minimum=1)
        self.fixed_template_ratio = (
            None
            if fixed_template_ratio is None
            else _require_finite_float("fixed_template_ratio", fixed_template_ratio, min_value=0.0, max_value=1.0)
        )
        self._last_verification_passed: bool | None = None
        # Bind each verification result to (weak_fn_ref, normalized model_name, concurrency, eagle3_enabled)
        # using WeakMethod / weakref when supported (so engines can be GC'd) and true LRU eviction.
        self._max_verified_bindings = 32
        self._verified_bindings: list[tuple[Any, bool, str, int, bool, bool]] = []
        self.extra_training_required = False
        self.extra_vram_bytes = 0

    @property
    def greedy_exact_match_verified(self) -> bool | None:
        """Outcome of the most recent ``verify_greedy_exact_match`` run (use ``is_verified_for`` for per-decoder status)."""
        return self._last_verification_passed

    @staticmethod
    def _wrap_callable_ref(fn: Callable[..., Any]) -> tuple[Any, bool]:
        """Store a weak reference (WeakMethod for bound methods) when possible so engines can be GC'd."""
        try:
            if hasattr(fn, "__self__") and hasattr(fn, "__func__") and fn.__self__ is not None:
                return weakref.WeakMethod(fn), True
            return weakref.ref(fn), True
        except TypeError:
            return fn, False

    @staticmethod
    def _unwrap_callable_ref(ref: Any, is_weak: bool) -> Callable[..., Any] | None:
        return ref() if is_weak else ref

    @staticmethod
    def _same_callable(a: Callable[..., Any], b: Callable[..., Any]) -> bool:
        if a is b:
            return True
        try:
            return bool(a == b)
        except (TypeError, ValueError, RuntimeError):
            return False

    def is_verified_for(
        self,
        forward_next_logits_fn: Callable[..., Any],
        *,
        model_name: str = "",
        concurrency: int = 1,
        eagle3_enabled: bool = False,
    ) -> bool | None:
        """Return verification status for the specific ``(decoder, model_name, concurrency, eagle3_enabled)`` binding."""
        return self._lookup_verified_binding(
            forward_next_logits_fn, model_name, concurrency, eagle3_enabled
        )

    def _lookup_verified_binding(
        self,
        forward_next_logits_fn: Callable[..., Any],
        model_name: str,
        concurrency: int,
        eagle3_enabled: bool,
    ) -> bool | None:
        norm_model = _normalize_model_key(model_name)
        e3 = bool(eagle3_enabled)
        alive: list[tuple[Any, bool, str, int, bool, bool]] = []
        matched_idx: int | None = None
        for entry in self._verified_bindings:
            fn_obj = self._unwrap_callable_ref(entry[0], entry[1])
            if fn_obj is None:
                continue
            alive.append(entry)
            if (
                self._same_callable(fn_obj, forward_next_logits_fn)
                and entry[2] == norm_model
                and entry[3] == concurrency
                and entry[4] == e3
            ):
                matched_idx = len(alive) - 1
        self._verified_bindings = alive
        if matched_idx is None:
            return None
        # True LRU: move matched binding to most-recently-used position.
        matched_entry = self._verified_bindings.pop(matched_idx)
        self._verified_bindings.append(matched_entry)
        return matched_entry[5]

    def _record_verified_binding(
        self,
        forward_next_logits_fn: Callable[..., Any],
        model_name: str,
        concurrency: int,
        eagle3_enabled: bool,
        passed: bool,
    ) -> None:
        norm_model = _normalize_model_key(model_name)
        e3 = bool(eagle3_enabled)
        kept: list[tuple[Any, bool, str, int, bool, bool]] = []
        for entry in self._verified_bindings:
            fn_obj = self._unwrap_callable_ref(entry[0], entry[1])
            if fn_obj is None:
                continue
            if (
                self._same_callable(fn_obj, forward_next_logits_fn)
                and entry[2] == norm_model
                and entry[3] == concurrency
                and entry[4] == e3
            ):
                continue
            kept.append(entry)
        fn_ref, is_weak = self._wrap_callable_ref(forward_next_logits_fn)
        kept.append((fn_ref, is_weak, norm_model, concurrency, e3, bool(passed)))
        if len(kept) > self._max_verified_bindings:
            kept = kept[-self._max_verified_bindings :]
        self._verified_bindings = kept
        self._last_verification_passed = bool(passed)

    @classmethod
    def from_template(
        cls,
        template: str,
        encode_fn: Callable[[str], Sequence[int]],
        *,
        placeholder_pattern: str | re.Pattern[str] = _DEFAULT_PLACEHOLDER_RE,
        expected_total_chars: int | None = None,
        max_draft_tokens: int = 8,
        min_match_len: int = 1,
        max_window_len: int = 32,
    ) -> TessTemplateVerifier:
        """Build a verifier from a string template and tokenizer ``encode_fn``."""
        parsed = extract_static_template_segments(
            template,
            placeholder_pattern=placeholder_pattern,
            expected_total_chars=expected_total_chars,
        )
        token_segments = [tuple(encode_fn(seg)) for seg in parsed["static_segments"]]
        return cls(
            token_segments,
            max_draft_tokens=max_draft_tokens,
            min_match_len=min_match_len,
            max_window_len=max_window_len,
            fixed_template_ratio=parsed["fixed_template_ratio"],
        )

    def find_maximal_suffix_match(
        self,
        generated_tokens: Sequence[int],
        *,
        cursor_segment_idx: int = 0,
    ) -> dict[str, Any] | None:
        """Find the maximal suffix of ``generated_tokens`` matching any static template segment.

        Only matches with at least one remaining static token after the matched span are eligible
        (so a draft of length >= 1 can be proposed). Ties in match length prefer segments at or
        after ``cursor_segment_idx`` to track sequential JSON/template progression.
        """
        if not generated_tokens:
            return None
        tail = tuple(generated_tokens[-self.max_window_len :])
        tail_len = len(tail)
        best: dict[str, Any] | None = None
        best_key: tuple[int, int, int, int] | None = None

        for seg_idx, seg in enumerate(self.static_segments):
            seg_len = len(seg)
            if seg_len <= self.min_match_len:
                continue
            max_l = min(tail_len, seg_len - 1)
            for match_len in range(max_l, self.min_match_len - 1, -1):
                suffix = tail[tail_len - match_len :]
                # Search for exact occurrence of `suffix` inside `seg` leaving >= 1 draft token.
                found_end: int | None = None
                for start in range(seg_len - match_len):
                    if seg[start : start + match_len] == suffix:
                        found_end = start + match_len
                        break
                if found_end is not None:
                    ahead_bonus = 1 if seg_idx >= cursor_segment_idx else 0
                    remaining = seg_len - found_end
                    # Prefer longest match, then forward template progression, then earliest segment.
                    key = (match_len, ahead_bonus, -seg_idx, remaining)
                    if best_key is None or key > best_key:
                        best_key = key
                        best = {
                            "segment_index": seg_idx,
                            "match_len": match_len,
                            "draft_start": found_end,
                            "remaining_tokens": remaining,
                        }
                    break
        return best

    def propose_draft(
        self,
        generated_tokens: Sequence[int],
        *,
        max_tokens: int | None = None,
        cursor_segment_idx: int = 0,
    ) -> tuple[tuple[int, ...], int]:
        """Propose a static template draft token tuple and updated segment cursor."""
        cap = (
            self.max_draft_tokens
            if max_tokens is None
            else min(self.max_draft_tokens, _require_int_not_bool("max_tokens", max_tokens, minimum=0))
        )
        if cap <= 0:
            return (), cursor_segment_idx
        match = self.find_maximal_suffix_match(generated_tokens, cursor_segment_idx=cursor_segment_idx)
        if match is None:
            return (), cursor_segment_idx
        seg_idx = match["segment_index"]
        start = match["draft_start"]
        draft = self.static_segments[seg_idx][start : start + cap]
        next_cursor = seg_idx + 1 if (start + len(draft)) >= len(self.static_segments[seg_idx]) else seg_idx
        return draft, next_cursor

    @staticmethod
    def _greedy_token_from_logits(logits_row: Sequence[float] | np.ndarray | torch.Tensor) -> int:
        if isinstance(logits_row, torch.Tensor):
            if logits_row.ndim != 1 or logits_row.numel() == 0:
                raise ValueError("Each logits row must be a non-empty 1D tensor")
            if not torch.isfinite(logits_row).all():
                raise ValueError("Non-finite logits encountered during TESS greedy verification")
            return int(torch.argmax(logits_row).item())
        arr = np.asarray(logits_row, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("Each logits row must be a non-empty 1D sequence")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite logits encountered during TESS greedy verification")
        return int(np.argmax(arr))

    def decode_greedy_baseline(
        self,
        prompt_tokens: Sequence[int],
        forward_next_logits_fn: Callable[[Sequence[int], int], Sequence[Any]],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> dict[str, Any]:
        """Standard autoregressive greedy (``T = 0``) decoding baseline (1 token per forward pass).

        ``forward_next_logits_fn(full_tokens, num_positions)`` must return the next-token logit
        vectors for the last ``num_positions`` positions of ``full_tokens`` in a single forward pass.
        """
        budget = _require_int_not_bool("max_new_tokens", max_new_tokens, minimum=0)
        seq = [int(t) for t in prompt_tokens]
        generated: list[int] = []
        passes = 0
        t0 = time.perf_counter()
        while len(generated) < budget:
            logits_rows = forward_next_logits_fn(seq, 1)
            passes += 1
            if len(logits_rows) != 1:
                raise ValueError(f"Expected 1 logit row from baseline forward pass, got {len(logits_rows)}")
            tok = self._greedy_token_from_logits(logits_rows[0])
            seq.append(tok)
            generated.append(tok)
            if eos_token_id is not None and tok == eos_token_id:
                break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "generated_tokens": generated,
            "forward_passes": passes,
            "elapsed_ms": elapsed_ms,
        }

    def decode_with_tess(
        self,
        prompt_tokens: Sequence[int],
        forward_next_logits_fn: Callable[[Sequence[int], int], Sequence[Any]],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        concurrency: int = 1,
        model_name: str = "",
        eagle3_enabled: bool = False,
        fixed_template_ratio: float | None = None,
        greedy_exact_match_verified: bool | None = None,
        enforce_guards: bool = True,
    ) -> dict[str, Any]:
        """Run TESS 1-pass template-suffix speculative greedy verification (``T = 0``).

        Guaranteed to emit the exact same token sequence as ``decode_greedy_baseline`` while
        verifying up to ``max_draft_tokens + 1`` tokens in a single target forward pass.
        When ``enforce_guards=True`` (default), requires an explicit ``fixed_template_ratio`` and
        a passing ``verify_greedy_exact_match`` verification bound to ``(forward_next_logits_fn,
        model_name, concurrency, eagle3_enabled)`` (tracked in a bounded 32-entry LRU) or an
        explicit ``greedy_exact_match_verified=True`` declaration, which is recorded as
        ``verification_source='caller_declared'``. Passing ``greedy_exact_match_verified=True``
        for a binding whose latest recorded verification failed raises ``ValueError`` with
        ``contradicts_recorded_verification_failure``. In the returned dict, ``guards_enforced``
        is ``True`` only when ``enforce_guards=True`` and ``verification_source == 'verified_binding'``
        (it is ``False`` for ``caller_declared`` even though temperature, concurrency, model, and
        fixed-template-ratio guards are still enforced).
        """
        return self._decode_with_tess_impl(
            prompt_tokens,
            forward_next_logits_fn,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            concurrency=concurrency,
            model_name=model_name,
            eagle3_enabled=eagle3_enabled,
            fixed_template_ratio=fixed_template_ratio,
            greedy_exact_match_verified=greedy_exact_match_verified,
            enforce_guards=enforce_guards,
            running_verification=False,
        )

    def _decode_with_tess_impl(
        self,
        prompt_tokens: Sequence[int],
        forward_next_logits_fn: Callable[[Sequence[int], int], Sequence[Any]],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        concurrency: int = 1,
        model_name: str = "",
        eagle3_enabled: bool = False,
        fixed_template_ratio: float | None = None,
        greedy_exact_match_verified: bool | None = None,
        enforce_guards: bool = True,
        running_verification: bool = False,
    ) -> dict[str, Any]:
        verification_source = "bypassed"
        if enforce_guards:
            eff_ratio = (
                fixed_template_ratio
                if fixed_template_ratio is not None
                else self.fixed_template_ratio
            )
            if eff_ratio is None:
                raise ValueError(
                    "TESS guard blocked execution: missing_fixed_template_ratio — provide "
                    "fixed_template_ratio (or build via TessTemplateVerifier.from_template) (#1417)"
                )
            if running_verification:
                # During verification itself, enforce temperature/concurrency/model/ratio guards
                # while allowing fresh (re-)verification even after a previous failure.
                eff_verified = None
                verification_source = "verification_run"
            elif greedy_exact_match_verified is None:
                eff_verified = self._lookup_verified_binding(
                    forward_next_logits_fn, model_name, concurrency, eagle3_enabled
                )
                verification_source = "verified_binding" if eff_verified is True else "unverified"
            else:
                eff_verified = _require_bool("greedy_exact_match_verified", greedy_exact_match_verified)
                bound = self._lookup_verified_binding(
                    forward_next_logits_fn, model_name, concurrency, eagle3_enabled
                )
                if eff_verified is True and bound is False:
                    raise ValueError(
                        "TESS guard blocked execution: contradicts_recorded_verification_failure — "
                        "caller declared greedy_exact_match_verified=True despite a recorded verification "
                        "failure for this decoder/model/concurrency/eagle3 binding; re-run "
                        "verify_greedy_exact_match after fixing the decoder (#1417)"
                    )
                verification_source = (
                    "verified_binding"
                    if (eff_verified is True and bound is True)
                    else "caller_declared"
                )
            elig = evaluate_tess_eligibility(
                temperature=temperature,
                concurrency=concurrency,
                fixed_template_ratio=eff_ratio,
                model_name=model_name,
                eagle3_enabled=eagle3_enabled,
                greedy_exact_match_verified=eff_verified,
                require_verified_exact_match=not running_verification,
            )
            if not elig["eligible"]:
                raise ValueError(f"TESS guard blocked execution: {'; '.join(elig['blocked_reasons'])}")
        else:
            temp = _require_finite_float("temperature", temperature, min_value=0.0)
            if temp != 0.0:
                raise ValueError(f"TESS exact verification requires temperature == 0.0, got {temp}")

        budget = _require_int_not_bool("max_new_tokens", max_new_tokens, minimum=0)
        seq = [int(t) for t in prompt_tokens]
        generated: list[int] = []
        passes = 0
        draft_steps = 0
        total_drafted = 0
        total_accepted_draft = 0
        cursor_seg = 0
        t0 = time.perf_counter()

        while len(generated) < budget:
            remaining = budget - len(generated)
            # Drafting up to `remaining - 1` ensures even full acceptance + bonus stays within budget.
            draft, next_cursor = (
                self.propose_draft(generated, max_tokens=remaining - 1, cursor_segment_idx=cursor_seg)
                if remaining >= 2
                else ((), cursor_seg)
            )
            if not draft:
                logits_rows = forward_next_logits_fn(seq, 1)
                passes += 1
                if len(logits_rows) != 1:
                    raise ValueError(f"Expected 1 logit row, got {len(logits_rows)}")
                tok = self._greedy_token_from_logits(logits_rows[0])
                seq.append(tok)
                generated.append(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    break
                continue

            draft_steps += 1
            d_len = len(draft)
            total_drafted += d_len
            verify_input = seq + list(draft)
            logits_rows = forward_next_logits_fn(verify_input, d_len + 1)
            passes += 1
            if len(logits_rows) != d_len + 1:
                raise ValueError(
                    f"Expected {d_len + 1} logit rows for 1-pass TESS verification, got {len(logits_rows)}"
                )

            accepted_prefix = 0
            emitted_stop = False
            all_matched = True
            for j in range(d_len):
                target_tok = self._greedy_token_from_logits(logits_rows[j])
                if target_tok == draft[j]:
                    accepted_prefix += 1
                    seq.append(target_tok)
                    generated.append(target_tok)
                    if eos_token_id is not None and target_tok == eos_token_id:
                        emitted_stop = True
                        all_matched = False
                        break
                else:
                    # Reject from position j onward and emit the exact target greedy token.
                    seq.append(target_tok)
                    generated.append(target_tok)
                    if eos_token_id is not None and target_tok == eos_token_id:
                        emitted_stop = True
                    all_matched = False
                    break

            total_accepted_draft += accepted_prefix
            if all_matched and len(generated) < budget:
                bonus_tok = self._greedy_token_from_logits(logits_rows[d_len])
                seq.append(bonus_tok)
                generated.append(bonus_tok)
                cursor_seg = next_cursor
                if eos_token_id is not None and bonus_tok == eos_token_id:
                    emitted_stop = True

            if emitted_stop:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        acceptance_rate = (total_accepted_draft / total_drafted) if total_drafted else 0.0
        mean_tokens_per_pass = (len(generated) / passes) if passes else 0.0
        return {
            "generated_tokens": generated,
            "forward_passes": passes,
            "draft_steps": draft_steps,
            "total_drafted_tokens": total_drafted,
            "total_accepted_draft_tokens": total_accepted_draft,
            "draft_acceptance_rate": acceptance_rate,
            "mean_tokens_per_pass": mean_tokens_per_pass,
            "elapsed_ms": elapsed_ms,
            "guards_enforced": bool(
                enforce_guards and not running_verification and verification_source == "verified_binding"
            ),
            "verification_run": bool(running_verification),
            "verification_source": verification_source,
            "extra_training_required": False,
            "extra_vram_bytes": 0,
        }

    def verify_greedy_exact_match(
        self,
        prompts: Sequence[Sequence[int]],
        forward_next_logits_fn: Callable[[Sequence[int], int], Sequence[Any]],
        *,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        concurrency: int = 1,
        model_name: str = "",
        eagle3_enabled: bool = False,
        fixed_template_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Verify 100% greedy token-for-token exact match of TESS vs standard autoregressive decoding.

        Requires ``max_new_tokens >= 1`` and at least one speculative draft verification step
        before marking ``(forward_next_logits_fn, model_name, concurrency, eagle3_enabled)`` as verified.
        """
        if not prompts:
            raise ValueError("prompts must be non-empty")
        budget = _require_int_not_bool("max_new_tokens", max_new_tokens, minimum=1)
        total_baseline_passes = 0
        total_tess_passes = 0
        total_baseline_ms = 0.0
        total_tess_ms = 0.0
        total_draft_steps = 0
        total_drafted = 0
        total_accepted = 0
        total_tokens_verified = 0
        mismatches: list[dict[str, Any]] = []

        for idx, prompt_tokens in enumerate(prompts):
            base = self.decode_greedy_baseline(
                prompt_tokens,
                forward_next_logits_fn,
                max_new_tokens=budget,
                eos_token_id=eos_token_id,
            )
            tess = self._decode_with_tess_impl(
                prompt_tokens,
                forward_next_logits_fn,
                max_new_tokens=budget,
                eos_token_id=eos_token_id,
                temperature=0.0,
                concurrency=concurrency,
                model_name=model_name,
                eagle3_enabled=eagle3_enabled,
                fixed_template_ratio=fixed_template_ratio,
                enforce_guards=True,
                running_verification=True,
            )
            total_baseline_passes += base["forward_passes"]
            total_tess_passes += tess["forward_passes"]
            total_baseline_ms += base["elapsed_ms"]
            total_tess_ms += tess["elapsed_ms"]
            total_draft_steps += tess["draft_steps"]
            total_drafted += tess["total_drafted_tokens"]
            total_accepted += tess["total_accepted_draft_tokens"]
            total_tokens_verified += len(base["generated_tokens"])

            if base["generated_tokens"] != tess["generated_tokens"]:
                first_diff = next(
                    (
                        pos
                        for pos, (a, b) in enumerate(zip(base["generated_tokens"], tess["generated_tokens"]))
                        if a != b
                    ),
                    min(len(base["generated_tokens"]), len(tess["generated_tokens"])),
                )
                mismatches.append(
                    {
                        "prompt_index": idx,
                        "first_mismatch_position": first_diff,
                        "baseline_len": len(base["generated_tokens"]),
                        "tess_len": len(tess["generated_tokens"]),
                    }
                )

        incomplete_reason: str | None = None
        if total_tokens_verified == 0:
            incomplete_reason = "zero_tokens_generated"
        elif total_draft_steps == 0:
            incomplete_reason = "no_speculative_draft_exercised"

        exact = len(mismatches) == 0 and incomplete_reason is None
        self._record_verified_binding(
            forward_next_logits_fn, model_name, concurrency, eagle3_enabled, exact
        )
        pass_speedup = (total_baseline_passes / total_tess_passes) if total_tess_passes else 1.0
        wall_speedup = (total_baseline_ms / total_tess_ms) if total_tess_ms > 0.0 else 1.0
        acceptance_rate = (total_accepted / total_drafted) if total_drafted else 0.0
        return {
            "exact_match": exact,
            "incomplete_reason": incomplete_reason,
            "num_prompts": len(prompts),
            "total_tokens_verified": total_tokens_verified,
            "total_draft_steps": total_draft_steps,
            "mismatches": mismatches,
            "baseline_forward_passes": total_baseline_passes,
            "tess_forward_passes": total_tess_passes,
            "forward_pass_speedup": pass_speedup,
            "wall_clock_speedup": wall_speedup,
            "draft_acceptance_rate": acceptance_rate,
            "verified_model_name": str(model_name),
            "verified_concurrency": concurrency,
            "extra_training_required": False,
            "extra_vram_bytes": 0,
        }


# ---------------------------------------------------------------------------
# 5. TokenBox: Lossless Uncompressed Pre-Projector Vision-Token Cache (#955)
# ---------------------------------------------------------------------------


def compute_image_digest(image_data: bytes | bytearray | memoryview | np.ndarray | torch.Tensor) -> str:
    """Compute an exact SHA-256 content digest including shape and dtype for array/tensor inputs."""
    hasher = hashlib.sha256()
    if isinstance(image_data, (bytes, bytearray, memoryview)):
        hasher.update(b"bytes:")
        hasher.update(bytes(image_data))
        return hasher.hexdigest()
    if isinstance(image_data, torch.Tensor):
        t = image_data.detach().cpu().contiguous()
        header = f"torch:{t.dtype}:{tuple(t.shape)}:".encode()
        hasher.update(header)
        hasher.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        return hasher.hexdigest()
    if isinstance(image_data, np.ndarray):
        arr = np.ascontiguousarray(image_data)
        header = f"numpy:{arr.dtype.str}:{arr.shape}:".encode()
        hasher.update(header)
        hasher.update(arr.tobytes())
        return hasher.hexdigest()
    raise TypeError(
        f"image_data must be bytes, numpy.ndarray, or torch.Tensor, got {type(image_data).__name__}"
    )


def canonicalize_preprocess_config(preprocess_config: Mapping[str, Any] | None) -> str:
    """Canonicalize a VLM preprocessing config into a deterministic JSON string (rejecting NaN/Inf)."""
    if preprocess_config is None:
        return "{}"
    if not isinstance(preprocess_config, Mapping):
        raise TypeError(f"preprocess_config must be a Mapping or None, got {type(preprocess_config).__name__}")
    safe = _json_safe_value(dict(preprocess_config), _path="preprocess_config")
    return json.dumps(safe, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class TokenBoxCacheKey:
    """Exact pre-projector vision-token cache key (independent of text prompt for cross-prompt reuse)."""

    image_digest: str
    vision_encoder_id: str
    preprocess_config_json: str

    @property
    def digest(self) -> str:
        payload = f"{self.image_digest}|{self.vision_encoder_id}|{self.preprocess_config_json}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clone_vision_tokens(tokens: np.ndarray | torch.Tensor) -> tuple[np.ndarray | torch.Tensor, int]:
    if isinstance(tokens, torch.Tensor):
        cloned = tokens.detach().clone()
        return cloned, int(cloned.element_size() * cloned.nelement())
    if isinstance(tokens, np.ndarray):
        cloned = np.array(tokens, copy=True)
        return cloned, int(cloned.nbytes)
    raise TypeError(f"vision_tokens must be torch.Tensor or numpy.ndarray, got {type(tokens).__name__}")


class TokenBoxVisionCache:
    """Lossless uncompressed pre-projector vision-token cache (Lim et al., arXiv:2612.40534).

    Keyed strictly by ``(image_digest, vision_encoder_id, preprocess_config)`` so the same image
    evaluated under multiple VLM prompts (e.g. #955 VLM 3-condition evaluation) reuses identical
    pre-projector vision tokens with zero numerical discrepancy and zero re-encoding.
    Lossy compression is rejected by default to preserve exact cross-prompt equivalence.
    """

    def __init__(
        self,
        *,
        max_entries: int = 256,
        max_bytes: int | None = None,
        compression_mode: str = "none",
        allow_lossy_compression: bool = False,
    ):
        self.max_entries = _require_int_not_bool("max_entries", max_entries, minimum=1)
        self.max_bytes = (
            None if max_bytes is None else _require_int_not_bool("max_bytes", max_bytes, minimum=1)
        )
        if not isinstance(compression_mode, str) or not compression_mode.strip():
            raise ValueError(f"compression_mode must be a non-empty string, got {compression_mode!r}")
        norm_comp = compression_mode.strip().lower()
        if not isinstance(allow_lossy_compression, bool):
            raise ValueError(  # noqa: TRY004
                f"allow_lossy_compression must be a bool, got {allow_lossy_compression!r}"
            )
        if norm_comp not in ("none", "lossless"):
            if not allow_lossy_compression:
                raise ValueError(
                    f"TokenBoxVisionCache rejects lossy compression_mode={compression_mode!r} by default "
                    "to guarantee exact cross-prompt equivalence for VLM 3-condition evaluation (#1417). "
                    "Use compression_mode='none' or explicitly pass allow_lossy_compression=True."
                )
            warnings.warn(
                f"TokenBoxVisionCache running with lossy compression_mode={compression_mode!r}; "
                "exact cross-prompt equivalence is NOT guaranteed.",
                UserWarning,
                stacklevel=2,
            )

        self.compression_mode = norm_comp
        self.lossless_equivalent = norm_comp in ("none", "lossless")
        self._entries: OrderedDict[TokenBoxCacheKey, tuple[np.ndarray | torch.Tensor, int]] = OrderedDict()
        self._bytes_used = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.oversized_rejections = 0

    @staticmethod
    def make_key(
        image_data: bytes | bytearray | memoryview | np.ndarray | torch.Tensor,
        *,
        vision_encoder_id: str,
        preprocess_config: Mapping[str, Any] | None = None,
    ) -> TokenBoxCacheKey:
        if not isinstance(vision_encoder_id, str) or not vision_encoder_id.strip():
            raise ValueError("vision_encoder_id must be a non-empty string")
        return TokenBoxCacheKey(
            image_digest=compute_image_digest(image_data),
            vision_encoder_id=vision_encoder_id.strip(),
            preprocess_config_json=canonicalize_preprocess_config(preprocess_config),
        )

    def get(
        self,
        key: TokenBoxCacheKey,
        *,
        target_device: torch.device | str | None = None,
    ) -> np.ndarray | torch.Tensor | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        cloned, _ = _clone_vision_tokens(entry[0])
        if target_device is not None and isinstance(cloned, torch.Tensor):
            dest = torch.device(target_device)
            if cloned.device != dest:
                cloned = cloned.to(device=dest)
        return cloned

    def put(
        self,
        key: TokenBoxCacheKey,
        vision_tokens: np.ndarray | torch.Tensor,
    ) -> None:
        cloned, nbytes = _clone_vision_tokens(vision_tokens)
        # Always evict any existing entry for `key` BEFORE checking `max_bytes`, so a rejected
        # oversized replacement can never leave stale vision tokens behind.
        if key in self._entries:
            _, old_bytes = self._entries.pop(key)
            self._bytes_used -= old_bytes
        if self.max_bytes is not None and nbytes > self.max_bytes:
            self.oversized_rejections += 1
            return
        while (
            len(self._entries) >= self.max_entries
            or (self.max_bytes is not None and (self._bytes_used + nbytes) > self.max_bytes)
        ) and self._entries:
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self._bytes_used -= evicted_bytes
            self.evictions += 1
        self._entries[key] = (cloned, nbytes)
        self._bytes_used += nbytes

    def get_or_encode(
        self,
        image_data: bytes | bytearray | memoryview | np.ndarray | torch.Tensor,
        *,
        vision_encoder_id: str,
        preprocess_config: Mapping[str, Any] | None,
        encode_fn: Callable[[Any], np.ndarray | torch.Tensor],
        target_device: torch.device | str | None = None,
    ) -> tuple[np.ndarray | torch.Tensor, bool]:
        """Look up pre-projector vision tokens or compute & cache them on miss.

        When ``target_device`` is provided, returned ``torch.Tensor`` vision tokens are always
        transferred to ``torch.device(target_device)`` on both cache hits and misses so sharing
        one cache across devices never causes device-mismatch failures. When ``target_device`` is
        ``None``, tokens are returned on the cached encoder output's device; for encoders whose
        output device depends on the input tensor's device, pass an explicit ``target_device``
        when sharing a cache across devices.

        Returns ``(vision_tokens, cache_hit)``.
        """
        key = self.make_key(
            image_data,
            vision_encoder_id=vision_encoder_id,
            preprocess_config=preprocess_config,
        )
        cached = self.get(key, target_device=target_device)
        if cached is not None:
            return cached, True

        tokens = encode_fn(image_data)
        self.put(key, tokens)
        cloned, _ = _clone_vision_tokens(tokens)
        if target_device is not None and isinstance(cloned, torch.Tensor):
            dest = torch.device(target_device)
            if cloned.device != dest:
                cloned = cloned.to(device=dest)
        return cloned, False

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "bytes_used": self._bytes_used,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "oversized_rejections": self.oversized_rejections,
            "hit_rate": (self.hits / total) if total else 0.0,
            "compression_mode": self.compression_mode,
            "lossless_equivalent": self.lossless_equivalent,
        }


def verify_tokenbox_cross_prompt_equivalence(
    image_data: bytes | bytearray | memoryview | np.ndarray | torch.Tensor,
    prompts: Sequence[str],
    *,
    vision_encoder_id: str,
    preprocess_config: Mapping[str, Any] | None,
    vision_encoder_fn: Callable[[Any], torch.Tensor],
    projector_lm_fn: Callable[[torch.Tensor, str], torch.Tensor],
    cache: TokenBoxVisionCache | None = None,
    target_device: torch.device | str | None = None,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Verify lossless TokenBox reuse across VLM multi-condition prompts (#955)."""
    if not prompts:
        raise ValueError("prompts must be non-empty")
    tol = _require_finite_float("atol", atol, min_value=0.0)
    active_cache = cache if cache is not None else TokenBoxVisionCache()

    dest_device = torch.device(target_device) if target_device is not None else None

    # Baseline: re-encode image on every prompt (transferring to target_device when specified so
    # both baseline and cached paths invoke projector_lm_fn on the exact same device).
    base_encoder_calls = 0
    t0 = time.perf_counter()
    baseline_outputs: list[torch.Tensor] = []
    for prompt in prompts:
        v_toks = vision_encoder_fn(image_data)
        base_encoder_calls += 1
        if not isinstance(v_toks, torch.Tensor):
            raise TypeError(
                "vision_encoder_fn must return a torch.Tensor for verify_tokenbox_cross_prompt_equivalence, "
                f"got {type(v_toks).__name__}"
            )
        if dest_device is not None and v_toks.device != dest_device:
            v_toks = v_toks.to(device=dest_device)
        baseline_outputs.append(projector_lm_fn(v_toks, prompt))
    baseline_ms = (time.perf_counter() - t0) * 1000.0

    # TokenBox cached path: encode once, reuse lossless pre-projector vision tokens across all prompts.
    cached_encoder_calls = 0

    def _counted_encode(img: Any) -> torch.Tensor:
        nonlocal cached_encoder_calls
        cached_encoder_calls += 1
        return vision_encoder_fn(img)

    t1 = time.perf_counter()
    cached_outputs: list[torch.Tensor] = []
    hit_flags: list[bool] = []
    for prompt in prompts:
        v_toks, hit = active_cache.get_or_encode(
            image_data,
            vision_encoder_id=vision_encoder_id,
            preprocess_config=preprocess_config,
            encode_fn=_counted_encode,
            target_device=target_device,
        )
        if not isinstance(v_toks, torch.Tensor):
            raise TypeError(
                "TokenBox cache returned non-tensor vision tokens for verify_tokenbox_cross_prompt_equivalence, "
                f"got {type(v_toks).__name__}"
            )
        hit_flags.append(hit)
        cached_outputs.append(projector_lm_fn(v_toks, prompt))
    cached_ms = (time.perf_counter() - t1) * 1000.0

    per_prompt_diffs = [
        float((a.detach().cpu() - b.detach().cpu()).abs().max().item())
        for a, b in zip(baseline_outputs, cached_outputs)
    ]
    max_abs_diff = max(per_prompt_diffs, default=0.0)
    encoder_speedup = (base_encoder_calls / cached_encoder_calls) if cached_encoder_calls else float(len(prompts))
    wall_speedup = (baseline_ms / cached_ms) if cached_ms > 0.0 else 1.0
    key = active_cache.make_key(
        image_data,
        vision_encoder_id=vision_encoder_id,
        preprocess_config=preprocess_config,
    )
    return {
        "equivalent": bool(active_cache.lossless_equivalent and max_abs_diff <= tol),
        "lossless_equivalent": active_cache.lossless_equivalent,
        "cache_key_digest": key.digest,
        "atol": tol,
        "max_abs_diff": max_abs_diff,
        "per_prompt_max_abs_diff": per_prompt_diffs,
        "num_prompts": len(prompts),
        "cache_hits_sequence": hit_flags,
        "baseline_encoder_calls": base_encoder_calls,
        "cached_encoder_calls": cached_encoder_calls,
        "encoder_call_reduction_factor": encoder_speedup,
        "wall_clock_speedup": wall_speedup,
        "cache_stats": active_cache.stats(),
    }


# ---------------------------------------------------------------------------
# 6. SPQ: 1-Pass Mutually-Isolated Parallel Binary Question Evaluation (#955)
# ---------------------------------------------------------------------------


def apply_rope_1d(
    x: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    base: float = 10000.0,
) -> torch.Tensor:
    """Apply standard 1D Rotary Position Embeddings to ``x`` of shape ``[H, L, D]`` (even ``D``)."""
    t = _validate_attention_3d("x", x)
    _, l_seq, d = t.shape
    if d % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {d}")
    if position_ids.ndim != 1 or position_ids.shape[0] != l_seq:
        raise ValueError(f"position_ids must have shape [{l_seq}], got {tuple(position_ids.shape)}")
    rope_base = _require_finite_float("base", base, min_value=0.0, min_exclusive=True)
    half = d // 2
    inv_freq = 1.0 / (rope_base ** (torch.arange(0, half, dtype=torch.float64, device=t.device) / half))
    angles = position_ids.to(device=t.device, dtype=torch.float64).unsqueeze(1) * inv_freq.unsqueeze(0)  # [L, D/2]
    cos = torch.cos(angles).to(t.dtype).unsqueeze(0)
    sin = torch.sin(angles).to(t.dtype).unsqueeze(0)
    x1 = t[..., :half]
    x2 = t[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def build_spq_attention_mask_and_positions(
    prefix_len: int,
    question_lengths: Sequence[int],
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Build SPQ mutually-isolated attention mask and per-question reset position IDs.

    - Shared prefix tokens ``[0, prefix_len)`` attend causally to prefix tokens only and carry
      positions ``0 .. prefix_len - 1``.
    - Each binary question ``r`` (length ``L_r``) attends to ALL shared prefix tokens ``[0, prefix_len)``
      plus ONLY its own causal tokens ``[off_r, off_r + t]`` (zero cross-question visibility).
    - Crucially, each question ``r`` resets its ``position_ids`` to ``prefix_len .. prefix_len + L_r - 1``
      so RoPE matches independent prefix-cached single-question evaluation identically.
    """
    l_p = _require_int_not_bool("prefix_len", prefix_len, minimum=0)
    q_lens = [_require_int_not_bool(f"question_lengths[{i}]", ln, minimum=1) for i, ln in enumerate(question_lengths)]
    total_len = l_p + sum(q_lens)

    mask = torch.zeros((total_len, total_len), dtype=torch.bool, device=device)
    if l_p > 0:
        mask[:l_p, :l_p] = torch.tril(torch.ones((l_p, l_p), dtype=torch.bool, device=device))

    pos_parts: list[torch.Tensor] = []
    if l_p > 0:
        pos_parts.append(torch.arange(0, l_p, dtype=torch.long, device=device))

    spans: list[tuple[int, int]] = []
    offset = l_p
    for ln in q_lens:
        end = offset + ln
        if l_p > 0:
            mask[offset:end, :l_p] = True
        mask[offset:end, offset:end] = torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=device))
        pos_parts.append(torch.arange(l_p, l_p + ln, dtype=torch.long, device=device))
        spans.append((offset, end))
        offset = end

    position_ids = (
        torch.cat(pos_parts, dim=0)
        if pos_parts
        else torch.empty((0,), dtype=torch.long, device=device)
    )
    return {
        "attention_mask": mask,
        "position_ids": position_ids,
        "prefix_len": l_p,
        "question_lengths": tuple(q_lens),
        "question_spans": tuple(spans),
        "total_len": total_len,
    }


def spq_isolated_binary_attention(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_questions: Sequence[torch.Tensor],
    k_questions: Sequence[torch.Tensor],
    v_questions: Sequence[torch.Tensor],
    *,
    apply_rope: bool = True,
    rope_base: float = 10000.0,
    scale: float | None = None,
    logit_softcap: float | None = None,
) -> dict[str, Any]:
    """SPQ 1-pass mutually-isolated attention over shared prefix + ``Q`` parallel binary questions."""
    q_p = _validate_attention_3d("q_prefix", q_prefix)
    k_p = _validate_attention_3d("k_prefix", k_prefix)
    v_p = _validate_attention_3d("v_prefix", v_prefix)
    h_q, l_p, head_dim = q_p.shape
    if k_p.shape[1] != l_p or v_p.shape[1] != l_p:
        raise ValueError("Prefix Q, K, V must share the same sequence length L_p")
    if k_p.shape[2] != head_dim or v_p.shape[2] != head_dim or k_p.shape[0] != v_p.shape[0]:
        raise ValueError("Prefix K and V must match head_dim and num_kv_heads")
    if not (len(q_questions) == len(k_questions) == len(v_questions)):
        raise ValueError("q_questions, k_questions, v_questions must have equal length Q")

    q_lens = [int(_validate_attention_3d(f"q_questions[{i}]", t).shape[1]) for i, t in enumerate(q_questions)]
    for i, (qq, kq, vq) in enumerate(zip(q_questions, k_questions, v_questions)):
        _validate_attention_3d(f"k_questions[{i}]", kq)
        _validate_attention_3d(f"v_questions[{i}]", vq)
        if qq.shape[1] < 1:
            raise ValueError(f"Question {i} must have length >= 1")
        if qq.shape[0] != h_q or qq.shape[2] != head_dim:
            raise ValueError(f"q_questions[{i}] shape mismatch with q_prefix")
        if kq.shape != (k_p.shape[0], qq.shape[1], head_dim) or vq.shape != (v_p.shape[0], qq.shape[1], head_dim):
            raise ValueError(f"k_questions[{i}] / v_questions[{i}] shape mismatch")

    layout = build_spq_attention_mask_and_positions(l_p, q_lens, device=q_p.device)
    if layout["total_len"] == 0:
        return {
            "prefix_output": torch.empty((h_q, 0, head_dim), dtype=q_p.dtype, device=q_p.device),
            "question_outputs": [],
            "question_last_token_outputs": [],
            "attention_mask": layout["attention_mask"],
            "position_ids": layout["position_ids"],
            "question_spans": (),
        }

    q_all = torch.cat([q_p, *q_questions], dim=1)
    k_all = torch.cat([k_p, *k_questions], dim=1)
    v_all = torch.cat([v_p, *v_questions], dim=1)

    if apply_rope:
        q_all = apply_rope_1d(q_all, layout["position_ids"], base=rope_base)
        k_all = apply_rope_1d(k_all, layout["position_ids"], base=rope_base)

    acc_dtype = torch.float64 if q_p.dtype == torch.float64 else torch.float32
    eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else _require_finite_float(
        "scale", scale, min_value=0.0, min_exclusive=True
    )
    k_exp = _expand_kv_heads(k_all, h_q).to(acc_dtype)
    v_exp = _expand_kv_heads(v_all, h_q).to(acc_dtype)
    q_acc = q_all.to(acc_dtype)

    scores = torch.matmul(q_acc, k_exp.transpose(-1, -2)) * eff_scale
    scores = _apply_softcap(scores, logit_softcap)
    scores = scores.masked_fill(~layout["attention_mask"].unsqueeze(0), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out_all = torch.matmul(weights, v_exp).to(q_p.dtype)

    prefix_out = out_all[:, :l_p, :]
    q_outs = [out_all[:, s:e, :] for s, e in layout["question_spans"]]
    q_last = [qo[:, -1, :] for qo in q_outs]
    return {
        "prefix_output": prefix_out,
        "question_outputs": q_outs,
        "question_last_token_outputs": q_last,
        "attention_mask": layout["attention_mask"],
        "position_ids": layout["position_ids"],
        "question_spans": layout["question_spans"],
    }


def spq_independent_prefix_cached_attention(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_questions: Sequence[torch.Tensor],
    k_questions: Sequence[torch.Tensor],
    v_questions: Sequence[torch.Tensor],
    *,
    apply_rope: bool = True,
    rope_base: float = 10000.0,
    scale: float | None = None,
    logit_softcap: float | None = None,
    prefix_kv_cache_enabled: bool = True,
) -> dict[str, Any]:
    """Independent single-question evaluation WITH (default) or without shared prefix KV cache."""
    q_p = _validate_attention_3d("q_prefix", q_prefix)
    k_p = _validate_attention_3d("k_prefix", k_prefix)
    v_p = _validate_attention_3d("v_prefix", v_prefix)
    h_q, l_p, head_dim = q_p.shape
    if k_p.shape[1] != l_p or v_p.shape[1] != l_p:
        raise ValueError("Prefix Q, K, V must share the same sequence length L_p")
    if k_p.shape[2] != head_dim or v_p.shape[2] != head_dim or k_p.shape[0] != v_p.shape[0]:
        raise ValueError("Prefix K and V must match head_dim and num_kv_heads")
    if not (len(q_questions) == len(k_questions) == len(v_questions)):
        raise ValueError("q_questions, k_questions, v_questions must have equal length Q")
    for i, (qq, kq, vq) in enumerate(zip(q_questions, k_questions, v_questions)):
        _validate_attention_3d(f"q_questions[{i}]", qq)
        _validate_attention_3d(f"k_questions[{i}]", kq)
        _validate_attention_3d(f"v_questions[{i}]", vq)
        if qq.shape[1] < 1:
            raise ValueError(f"Question {i} must have length >= 1")
        if qq.shape[0] != h_q or qq.shape[2] != head_dim:
            raise ValueError(f"q_questions[{i}] shape mismatch with q_prefix")
        if kq.shape != (k_p.shape[0], qq.shape[1], head_dim) or vq.shape != (v_p.shape[0], qq.shape[1], head_dim):
            raise ValueError(f"k_questions[{i}] / v_questions[{i}] shape mismatch")
    if not isinstance(prefix_kv_cache_enabled, bool):
        raise ValueError("prefix_kv_cache_enabled must be a bool")  # noqa: TRY004

    acc_dtype = torch.float64 if q_p.dtype == torch.float64 else torch.float32
    eff_scale = (1.0 / math.sqrt(head_dim)) if scale is None else _require_finite_float(
        "scale", scale, min_value=0.0, min_exclusive=True
    )

    def _compute_prefix_kv() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pref_pos = torch.arange(0, l_p, dtype=torch.long, device=q_p.device)
        q_p_rot = apply_rope_1d(q_p, pref_pos, base=rope_base) if (apply_rope and l_p > 0) else q_p
        k_p_rot = apply_rope_1d(k_p, pref_pos, base=rope_base) if (apply_rope and l_p > 0) else k_p
        if l_p > 0:
            kp_e = _expand_kv_heads(k_p_rot, h_q).to(acc_dtype)
            vp_e = _expand_kv_heads(v_p, h_q).to(acc_dtype)
            p_scores = torch.matmul(q_p_rot.to(acc_dtype), kp_e.transpose(-1, -2)) * eff_scale
            p_scores = _apply_softcap(p_scores, logit_softcap)
            p_mask = torch.tril(torch.ones((l_p, l_p), dtype=torch.bool, device=q_p.device))
            p_scores = p_scores.masked_fill(~p_mask.unsqueeze(0), float("-inf"))
            p_out = torch.matmul(torch.softmax(p_scores, dim=-1), vp_e).to(q_p.dtype)
            return kp_e, vp_e, p_out
        return (
            torch.empty((h_q, 0, head_dim), dtype=acc_dtype, device=q_p.device),
            torch.empty((h_q, 0, head_dim), dtype=acc_dtype, device=q_p.device),
            torch.empty((h_q, 0, head_dim), dtype=q_p.dtype, device=q_p.device),
        )

    kp_exp, vp_exp, prefix_out = _compute_prefix_kv()

    q_outs: list[torch.Tensor] = []
    q_last: list[torch.Tensor] = []
    for qq, kq, vq in zip(q_questions, k_questions, v_questions):
        if not prefix_kv_cache_enabled:
            # Uncached baseline recomputes prefix KV on every question (non-parity baseline).
            kp_exp, vp_exp, _ = _compute_prefix_kv()
        ln = qq.shape[1]
        q_pos = torch.arange(l_p, l_p + ln, dtype=torch.long, device=q_p.device)
        qq_rot = apply_rope_1d(qq, q_pos, base=rope_base) if apply_rope else qq
        kq_rot = apply_rope_1d(kq, q_pos, base=rope_base) if apply_rope else kq

        k_cat = torch.cat([kp_exp, _expand_kv_heads(kq_rot, h_q).to(acc_dtype)], dim=1)
        v_cat = torch.cat([vp_exp, _expand_kv_heads(vq, h_q).to(acc_dtype)], dim=1)
        scores = torch.matmul(qq_rot.to(acc_dtype), k_cat.transpose(-1, -2)) * eff_scale
        scores = _apply_softcap(scores, logit_softcap)
        q_mask = torch.ones((ln, l_p + ln), dtype=torch.bool, device=q_p.device)
        q_mask[:, l_p:] = torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=q_p.device))
        scores = scores.masked_fill(~q_mask.unsqueeze(0), float("-inf"))
        out_q = torch.matmul(torch.softmax(scores, dim=-1), v_cat).to(q_p.dtype)
        q_outs.append(out_q)
        q_last.append(out_q[:, -1, :])

    return {
        "prefix_output": prefix_out,
        "question_outputs": q_outs,
        "question_last_token_outputs": q_last,
        "baseline_prefix_kv_cache_enabled": prefix_kv_cache_enabled,
    }


def evaluate_spq_parallel_binary_questions(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_questions: Sequence[torch.Tensor],
    k_questions: Sequence[torch.Tensor],
    v_questions: Sequence[torch.Tensor],
    yes_no_head: Callable[[torch.Tensor], tuple[float, float]],
    *,
    question_names: Sequence[str] | None = None,
    apply_rope: bool = True,
    rope_base: float = 10000.0,
    scale: float | None = None,
    logit_softcap: float | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate ``Q`` mutually-isolated binary Yes/No questions in a single SPQ forward pass."""
    thresh = _require_finite_float("threshold", threshold, min_value=0.0, max_value=1.0)
    num_q = len(q_questions)
    names = (
        [f"q{i}" for i in range(num_q)]
        if question_names is None
        else [str(n) for n in question_names]
    )
    if len(names) != num_q:
        raise ValueError(f"question_names length ({len(names)}) != number of questions ({num_q})")

    attn = spq_isolated_binary_attention(
        q_prefix,
        k_prefix,
        v_prefix,
        q_questions,
        k_questions,
        v_questions,
        apply_rope=apply_rope,
        rope_base=rope_base,
        scale=scale,
        logit_softcap=logit_softcap,
    )
    decisions: list[dict[str, Any]] = []
    for idx, (qname, last_hidden) in enumerate(zip(names, attn["question_last_token_outputs"])):
        yes_logit, no_logit = yes_no_head(last_hidden)
        prob_yes = _stable_two_class_softmax_prob(yes_logit, no_logit)
        decisions.append(
            {
                "index": idx,
                "question": qname,
                "yes_logit": float(yes_logit),
                "no_logit": float(no_logit),
                "prob_yes": float(prob_yes),
                "verdict": "yes" if prob_yes >= thresh else "no",
            }
        )
    return {
        "num_questions": num_q,
        "forward_passes": 1 if num_q > 0 else 0,
        "decisions": decisions,
        "question_outputs": attn["question_outputs"],
        "prefix_output": attn["prefix_output"],
    }


def verify_spq_against_prefix_cached_baseline(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_questions: Sequence[torch.Tensor],
    k_questions: Sequence[torch.Tensor],
    v_questions: Sequence[torch.Tensor],
    yes_no_head: Callable[[torch.Tensor], tuple[float, float]],
    *,
    question_names: Sequence[str] | None = None,
    apply_rope: bool = True,
    rope_base: float = 10000.0,
    scale: float | None = None,
    logit_softcap: float | None = None,
    threshold: float = 0.5,
    atol: float = 1e-5,
    baseline_prefix_kv_cache_enabled: bool = True,
) -> dict[str, Any]:
    """Verify SPQ 1-pass parallel binary evaluation vs independent prefix-KV-cached baseline.

    Also performs an explicit cross-question leakage perturbation test: perturbing every question
    ``r' != r`` MUST produce 0.0 change on question ``r``.
    """
    tol = _require_finite_float("atol", atol, min_value=0.0)
    thresh = _require_finite_float("threshold", threshold, min_value=0.0, max_value=1.0)
    if not isinstance(baseline_prefix_kv_cache_enabled, bool):
        raise ValueError("baseline_prefix_kv_cache_enabled must be a bool")  # noqa: TRY004

    t0 = time.perf_counter()
    spq_res = evaluate_spq_parallel_binary_questions(
        q_prefix,
        k_prefix,
        v_prefix,
        q_questions,
        k_questions,
        v_questions,
        yes_no_head,
        question_names=question_names,
        apply_rope=apply_rope,
        rope_base=rope_base,
        scale=scale,
        logit_softcap=logit_softcap,
        threshold=thresh,
    )
    spq_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    base_attn = spq_independent_prefix_cached_attention(
        q_prefix,
        k_prefix,
        v_prefix,
        q_questions,
        k_questions,
        v_questions,
        apply_rope=apply_rope,
        rope_base=rope_base,
        scale=scale,
        logit_softcap=logit_softcap,
        prefix_kv_cache_enabled=baseline_prefix_kv_cache_enabled,
    )
    base_decisions: list[dict[str, Any]] = []
    for last_hidden in base_attn["question_last_token_outputs"]:
        yl, nl = yes_no_head(last_hidden)
        p = _stable_two_class_softmax_prob(yl, nl)
        base_decisions.append(
            {"yes_logit": float(yl), "no_logit": float(nl), "prob_yes": float(p), "verdict": "yes" if p >= thresh else "no"}
        )
    base_ms = (time.perf_counter() - t1) * 1000.0

    hidden_diffs = [
        float((a - b).abs().max().item())
        for a, b in zip(spq_res["question_outputs"], base_attn["question_outputs"])
    ]
    logit_diffs = [
        max(abs(a["yes_logit"] - b["yes_logit"]), abs(a["no_logit"] - b["no_logit"]))
        for a, b in zip(spq_res["decisions"], base_decisions)
    ]
    prob_diffs = [
        abs(a["prob_yes"] - b["prob_yes"])
        for a, b in zip(spq_res["decisions"], base_decisions)
    ]
    verdict_matches = sum(
        1 for a, b in zip(spq_res["decisions"], base_decisions) if a["verdict"] == b["verdict"]
    )
    num_q = len(q_questions)
    agreement_rate = (verdict_matches / num_q) if num_q else 1.0

    # Cross-question leakage test: for every question r (exhaustively when Q <= 16, else bit-partitioned),
    # perturb all other questions r' != r and confirm zero numerical change to question r.
    leakage_max_diff = 0.0
    if num_q >= 2:
        if num_q <= 16:
            check_targets = [[r] for r in range(num_q)]
        else:
            bits = (num_q - 1).bit_length()
            check_targets = []
            for bit in range(bits):
                check_targets.append([r for r in range(num_q) if not ((r >> bit) & 1)])
                check_targets.append([r for r in range(num_q) if ((r >> bit) & 1)])
        for keep_indices in check_targets:
            keep_set = set(keep_indices)
            pert_q = [q_questions[i] if i in keep_set else (q_questions[i] * 7.0 + 3.5) for i in range(num_q)]
            pert_k = [k_questions[i] if i in keep_set else (k_questions[i] * -5.0 - 2.25) for i in range(num_q)]
            pert_v = [v_questions[i] if i in keep_set else (v_questions[i] * 11.0 + 1.75) for i in range(num_q)]
            pert_out = spq_isolated_binary_attention(
                q_prefix,
                k_prefix,
                v_prefix,
                pert_q,
                pert_k,
                pert_v,
                apply_rope=apply_rope,
                rope_base=rope_base,
                scale=scale,
                logit_softcap=logit_softcap,
            )
            for r in keep_indices:
                leakage_max_diff = max(
                    leakage_max_diff,
                    float((spq_res["question_outputs"][r] - pert_out["question_outputs"][r]).abs().max().item()),
                )

    max_hidden_diff = max(hidden_diffs, default=0.0)
    max_logit_diff = max(logit_diffs, default=0.0)
    max_prob_diff = max(prob_diffs, default=0.0)
    wall_speedup = (base_ms / spq_ms) if spq_ms > 0.0 else 1.0
    baseline_kv_cache_parity = bool(baseline_prefix_kv_cache_enabled)
    parity_warnings: list[str] = []
    if not baseline_kv_cache_parity:
        parity_warnings.append(
            "baseline_prefix_kv_cache_disabled: comparing SPQ against an uncached baseline overstates "
            "speedup (SPQ paper baseline inconsistency guard, #1417)"
        )

    return {
        "equivalent": bool(
            max_hidden_diff <= tol
            and max_logit_diff <= tol
            and max_prob_diff <= tol
            and leakage_max_diff <= tol
            and agreement_rate == 1.0
        ),
        "num_questions": num_q,
        "atol": tol,
        "max_hidden_abs_diff": max_hidden_diff,
        "max_logit_abs_diff": max_logit_diff,
        "max_prob_abs_diff": max_prob_diff,
        "verdict_agreement_rate": agreement_rate,
        "cross_question_leakage_max_diff": leakage_max_diff,
        "zero_cross_question_leakage": leakage_max_diff <= tol,
        "baseline_prefix_kv_cache_enabled": baseline_prefix_kv_cache_enabled,
        "baseline_kv_cache_parity": baseline_kv_cache_parity,
        "parity_warnings": parity_warnings,
        "spq_forward_passes": 1 if num_q > 0 else 0,
        "baseline_question_passes": num_q,
        "measured_speedup_vs_prefix_cached_baseline": wall_speedup,
        "paper_caveats": list(SPQ_PAPER_CAVEATS),
    }


# ---------------------------------------------------------------------------
# 7. Benchmark & Manifest Audit Recording
# ---------------------------------------------------------------------------


_MISSING = object()


def _optional_bool(name: str, mapping: Mapping[str, Any], key: str) -> bool | None:
    if key not in mapping or mapping[key] is None:
        return None
    return _require_bool(name, mapping[key])


def _optional_finite_float(
    name: str,
    mapping: Mapping[str, Any],
    key: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    min_exclusive: bool = False,
) -> float | None:
    if key not in mapping or mapping[key] is None:
        return None
    return _require_finite_float(
        name,
        mapping[key],
        min_value=min_value,
        max_value=max_value,
        min_exclusive=min_exclusive,
    )


def build_fast_judge_audit_record(
    *,
    efficient_jev: Mapping[str, Any] | None = None,
    tess: Mapping[str, Any] | None = None,
    tokenbox: Mapping[str, Any] | None = None,
    spq: Mapping[str, Any] | None = None,
    measurement_mode: str = "cpu_reference_equivalence",
    live_vllm_verified: bool = False,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Build a canonical, JSON/YAML-safe audit record for #1417 fast-judge verification & benchmarks.

    Never fabricates passing defaults for unmeasured verification checks (omitted verification
    fields are recorded as ``None``), strictly validates booleans, and cross-checks TESS
    eligibility against counterexample guards so contradictory claims are rejected.
    """
    if not isinstance(measurement_mode, str) or not measurement_mode.strip():
        raise ValueError("measurement_mode must be a non-empty string")
    live_verified = _require_bool("live_vllm_verified", live_vllm_verified)

    record: dict[str, Any] = {
        "schema_version": 2,
        "rule": "fast_judge_exact_acceleration_audit_v1",
        "issue": 1417,
        "measurement_mode": measurement_mode.strip(),
        "live_vllm_verified": live_verified,
        "references": {
            "efficient_jev": "arXiv:2612.17597",
            "tess": "arXiv:2612.14213",
            "tokenbox": "arXiv:2612.40534",
            "spq": "arXiv:2612.38425",
        },
        "vllm_integration_constraints": {
            "efficient_jev": (
                "Discrete choice/classification judges only (free-form generation forbidden); "
                "KVR defaults OFF; escalate iff layout agreement a < tau."
            ),
            "tess": (
                "Opt-in only (default OFF); greedy T=0 and low concurrency c <= 4 (hard-blocked at c >= 16); "
                "hard-blocked with EAGLE-3 on Qwen3-30B-A3B; requires live greedy exact-match verification."
            ),
            "tokenbox": (
                "Lossless uncompressed pre-projector vision-token cache (compression_mode='none') keyed by "
                "(image_digest, vision_encoder_id, canonical_preprocess_config) for #955 VLM 3-condition reuse."
            ),
            "spq": (
                "1-pass mutually-isolated binary question attention with per-question RoPE position reset; "
                "benchmarks MUST compare against a prefix-KV-cached single-question baseline."
            ),
        },
        "efficient_jev": None,
        "tess": None,
        "tokenbox": None,
        "spq": None,
        "notes": [str(n) for n in notes],
    }

    if efficient_jev is not None:
        k_val = _require_int_not_bool("efficient_jev.k", efficient_jev["k"], minimum=2)
        expected_m = binary_balanced_xor_layout_count(k_val)
        m_val = _require_int_not_bool(
            "efficient_jev.m",
            efficient_jev.get("m", expected_m),
            minimum=2,
        )
        if m_val != expected_m:
            raise ValueError(
                f"efficient_jev.m={m_val} does not match Binary Balanced XOR layout count "
                f"M={expected_m} for K={k_val}"
            )
        kvr = _optional_bool("efficient_jev.kvr_enabled", efficient_jev, "kvr_enabled")
        tau = _optional_finite_float(
            "efficient_jev.agreement_threshold",
            efficient_jev,
            "agreement_threshold",
            min_value=0.0,
            max_value=1.0,
        )
        fb_rate = _optional_finite_float(
            "efficient_jev.fallback_rate",
            efficient_jev,
            "fallback_rate",
            min_value=0.0,
            max_value=1.0,
        )
        psi_diff = _optional_finite_float(
            "efficient_jev.psi_vs_prefix_batching_max_score_diff",
            efficient_jev,
            "psi_vs_prefix_batching_max_score_diff",
            min_value=0.0,
        )
        kvr_diff = _optional_finite_float(
            "efficient_jev.kvr_approximate_max_score_diff",
            efficient_jev,
            "kvr_approximate_max_score_diff",
            min_value=0.0,
        )
        prefix_red = _optional_finite_float(
            "efficient_jev.prefix_compute_reduction_factor",
            efficient_jev,
            "prefix_compute_reduction_factor",
            min_value=0.0,
            min_exclusive=True,
        )
        speedup = _optional_finite_float(
            "efficient_jev.speedup",
            efficient_jev,
            "speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        raw_mode = efficient_jev.get("task_mode")
        task_mode = None if raw_mode is None else validate_efficient_jev_scope(str(raw_mode))
        record["efficient_jev"] = {
            "task_mode": task_mode,
            "k": k_val,
            "m": m_val,
            "kvr_enabled": kvr,
            "exact_mode": (None if kvr is None else (not kvr)),
            "psi_vs_prefix_batching_max_score_diff": psi_diff,
            "kvr_approximate_max_score_diff": kvr_diff,
            "agreement_threshold": tau,
            "fallback_rate": fb_rate,
            "prefix_compute_reduction_factor": prefix_red,
            "speedup": speedup,
            "pairwise_balanced": _optional_bool("efficient_jev.pairwise_balanced", efficient_jev, "pairwise_balanced"),
            "gemma4_head_dim_512_verified": _optional_bool(
                "efficient_jev.gemma4_head_dim_512_verified",
                efficient_jev,
                "gemma4_head_dim_512_verified",
            ),
            "gdn_shared_prefix_verified": _optional_bool(
                "efficient_jev.gdn_shared_prefix_verified",
                efficient_jev,
                "gdn_shared_prefix_verified",
            ),
        }

    if tess is not None:
        if "temperature" not in tess or tess["temperature"] is None:
            raise ValueError("tess.temperature must be explicitly recorded (no silent passing default)")
        if "eagle3_enabled" not in tess or tess["eagle3_enabled"] is None:
            raise ValueError("tess.eagle3_enabled must be explicitly recorded (no silent passing default)")
        conc = _require_int_not_bool("tess.concurrency", tess["concurrency"], minimum=1)
        temp = _require_finite_float("tess.temperature", tess["temperature"], min_value=0.0)
        ratio = _require_finite_float(
            "tess.fixed_template_ratio",
            tess["fixed_template_ratio"],
            min_value=0.0,
            max_value=1.0,
        )
        eagle3 = _require_bool("tess.eagle3_enabled", tess["eagle3_enabled"])
        greedy_verified = _optional_bool("tess.greedy_exact_match_verified", tess, "greedy_exact_match_verified")
        claimed_eligible = _require_bool("tess.eligible", tess["eligible"])
        raw_model_name = tess.get("model_name")
        model_name = "" if raw_model_name is None else str(raw_model_name)
        recheck = evaluate_tess_eligibility(
            temperature=temp,
            concurrency=conc,
            fixed_template_ratio=ratio,
            model_name=model_name,
            eagle3_enabled=eagle3,
            greedy_exact_match_verified=greedy_verified,
            require_verified_exact_match=True,
        )
        if claimed_eligible and not recheck["eligible"]:
            raise ValueError(
                "Inconsistent TESS audit record: tess.eligible=True contradicts counterexample guards: "
                f"{'; '.join(recheck['blocked_reasons'])}"
            )
        fwd_speedup = _optional_finite_float(
            "tess.forward_pass_speedup",
            tess,
            "forward_pass_speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        wall_speedup = _optional_finite_float(
            "tess.wall_clock_speedup",
            tess,
            "wall_clock_speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        speedup = _optional_finite_float(
            "tess.speedup",
            tess,
            "speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        raw_blocked = tess.get("blocked_reasons")
        if raw_blocked is None:
            merged_blocked = list(recheck["blocked_reasons"])
        else:
            if isinstance(raw_blocked, (str, bytes, bytearray)) or not isinstance(raw_blocked, Sequence):
                raise ValueError("tess.blocked_reasons must be a sequence of strings or None")
            caller_blocked: list[str] = []
            for r in raw_blocked:
                if not isinstance(r, str):
                    raise ValueError(  # noqa: TRY004
                        f"tess.blocked_reasons elements must be strings, got {type(r).__name__}"
                    )
                if r.strip():
                    caller_blocked.append(r)
            # Always retain both caller-supplied reasons and any guard reasons found by recheck.
            merged_blocked = list(dict.fromkeys([*caller_blocked, *recheck["blocked_reasons"]]))
        if claimed_eligible and merged_blocked:
            raise ValueError(
                "Inconsistent TESS audit record: tess.eligible=True cannot carry non-empty blocked_reasons: "
                f"{'; '.join(merged_blocked)}"
            )
        record["tess"] = {
            "opt_in_default": False,
            "eligible": claimed_eligible,
            "deployment_ready": bool(claimed_eligible and recheck["deployment_ready"] and live_verified),
            "model_name": model_name,
            "temperature": temp,
            "concurrency": conc,
            "fixed_template_ratio": ratio,
            "eagle3_enabled": eagle3,
            "blocked_reasons": merged_blocked,
            "greedy_exact_match_verified": greedy_verified,
            "forward_pass_speedup": fwd_speedup,
            "wall_clock_speedup": wall_speedup,
            "speedup": speedup if speedup is not None else fwd_speedup,
            "extra_training_required": False,
            "extra_vram_bytes": 0,
            "paper_caveats": list(TESS_PAPER_CAVEATS),
        }

    if tokenbox is not None:
        hit_rate = _require_finite_float(
            "tokenbox.cache_hit_rate",
            tokenbox["cache_hit_rate"],
            min_value=0.0,
            max_value=1.0,
        )
        max_diff = _optional_finite_float(
            "tokenbox.max_abs_diff",
            tokenbox,
            "max_abs_diff",
            min_value=0.0,
        )
        enc_red = _optional_finite_float(
            "tokenbox.encoder_call_reduction_factor",
            tokenbox,
            "encoder_call_reduction_factor",
            min_value=0.0,
            min_exclusive=True,
        )
        wall_speedup = _optional_finite_float(
            "tokenbox.wall_clock_speedup",
            tokenbox,
            "wall_clock_speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        speedup = _optional_finite_float(
            "tokenbox.speedup",
            tokenbox,
            "speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        comp_mode = (
            None
            if ("compression_mode" not in tokenbox or tokenbox["compression_mode"] is None)
            else str(tokenbox["compression_mode"]).strip().lower()
        )
        lossless = _require_bool("tokenbox.lossless_equivalent", tokenbox["lossless_equivalent"])
        if lossless and comp_mode is not None and comp_mode not in ("none", "lossless"):
            raise ValueError(
                f"Inconsistent TokenBox audit record: lossless_equivalent=True contradicts compression_mode={comp_mode!r}"
            )
        record["tokenbox"] = {
            "compression_mode": comp_mode,
            "lossless_equivalent": lossless,
            "cache_hit_rate": hit_rate,
            "max_abs_diff": max_diff,
            "encoder_call_reduction_factor": enc_red,
            "wall_clock_speedup": wall_speedup,
            "speedup": speedup if speedup is not None else enc_red,
        }

    if spq is not None:
        if "baseline_prefix_kv_cache_enabled" not in spq or spq["baseline_prefix_kv_cache_enabled"] is None:
            raise ValueError(
                "spq.baseline_prefix_kv_cache_enabled must be explicitly recorded "
                "(SPQ baseline KV-cache parity requirement, #1417)"
            )
        agree = _require_finite_float(
            "spq.agreement_vs_prefix_cached_baseline",
            spq["agreement_vs_prefix_cached_baseline"],
            min_value=0.0,
            max_value=1.0,
        )
        max_prob_diff = _optional_finite_float(
            "spq.max_prob_abs_diff",
            spq,
            "max_prob_abs_diff",
            min_value=0.0,
        )
        leak_diff = _optional_finite_float(
            "spq.cross_question_leakage_max_diff",
            spq,
            "cross_question_leakage_max_diff",
            min_value=0.0,
        )
        pass_red = _optional_finite_float(
            "spq.pass_reduction_factor",
            spq,
            "pass_reduction_factor",
            min_value=0.0,
            min_exclusive=True,
        )
        wall_speedup = _optional_finite_float(
            "spq.wall_clock_speedup",
            spq,
            "wall_clock_speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        speedup = _optional_finite_float(
            "spq.speedup",
            spq,
            "speedup",
            min_value=0.0,
            min_exclusive=True,
        )
        baseline_kv = _require_bool(
            "spq.baseline_prefix_kv_cache_enabled",
            spq["baseline_prefix_kv_cache_enabled"],
        )
        zero_leak = _optional_bool("spq.zero_cross_question_leakage", spq, "zero_cross_question_leakage")
        if zero_leak is None and leak_diff is not None:
            zero_leak = bool(leak_diff <= 1e-5)
        raw_num_q = spq.get("num_questions")
        num_q = None if raw_num_q is None else _require_int_not_bool("spq.num_questions", raw_num_q, minimum=0)
        record["spq"] = {
            "num_questions": num_q,
            "agreement_vs_prefix_cached_baseline": agree,
            "max_prob_abs_diff": max_prob_diff,
            "cross_question_leakage_max_diff": leak_diff,
            "zero_cross_question_leakage": zero_leak,
            "baseline_prefix_kv_cache_enabled": baseline_kv,
            "baseline_kv_cache_parity": baseline_kv,
            "pass_reduction_factor": pass_red,
            "wall_clock_speedup": wall_speedup,
            "speedup": speedup if speedup is not None else wall_speedup,
            "paper_caveats": list(SPQ_PAPER_CAVEATS),
        }

    return _json_safe_value(record, _path="fast_judge_audit")


def record_fast_judge_audit_to_manifest(
    run_dir: Path | str,
    manifest: dict[str, Any],
    audit_record: Mapping[str, Any],
    *,
    event_name: str = "fast_judge_audit",
    status: str = "ok",
) -> dict[str, Any]:
    """Persist a fast-judge audit record into ``manifest.yaml`` atomically via ``ablator.manifest``.

    If persistence fails, rolls back the in-memory ``manifest['fast_judge_audit']`` field so
    subsequent ``manifest.append_event`` calls in the same process are never poisoned (#400).
    """
    from .. import manifest as manifest_mod

    safe_record = _json_safe_value(dict(audit_record), _path="fast_judge_audit")
    prev = manifest.get("fast_judge_audit", _MISSING)
    manifest_mod.update(manifest, fast_judge_audit=safe_record)
    try:
        manifest_mod.append_event(
            Path(run_dir),
            manifest,
            event_name,
            status=status,
            fast_judge_audit=safe_record,
        )
    except BaseException:
        if prev is _MISSING:
            manifest.pop("fast_judge_audit", None)
        else:
            manifest["fast_judge_audit"] = prev
        raise
    return safe_record


def record_cascade_efficient_jev_audit(
    run_dir: Path | str,
    manifest: dict[str, Any],
    provenance: Mapping[str, Any],
    *,
    psi_vs_prefix_batching_max_score_diff: float | None = None,
    measurement_mode: str = "evaluation_run",
    live_vllm_verified: bool = False,
) -> dict[str, Any]:
    """Extract EfficientJev provenance from a ``judge_batch``, ``CascadeJudge``, or ``PAJAMA`` run and persist to manifest.

    Records ``prefix_compute_reduction_factor`` only when 1-pass PSI actually executed
    (``execution_mode == 'psi_one_pass'``) and leaves unmeasured fields as ``None``.
    """
    root = provenance.get("cascade") if isinstance(provenance.get("cascade"), Mapping) else provenance
    jev = root.get("efficient_jev") if isinstance(root.get("efficient_jev"), Mapping) else root
    raw_fb = jev.get("fallback_rate") if "fallback_rate" in jev else jev.get("stage1_escalation_rate")
    execution_mode = jev.get("execution_mode")
    prefix_red = float(jev["m"]) if execution_mode == "psi_one_pass" else None
    record = build_fast_judge_audit_record(
        efficient_jev={
            "task_mode": jev.get("task_mode"),
            "k": int(jev["k"]),
            "m": int(jev["m"]),
            "kvr_enabled": jev.get("kvr_enabled"),
            "agreement_threshold": jev.get("agreement_threshold"),
            "fallback_rate": raw_fb,
            "psi_vs_prefix_batching_max_score_diff": psi_vs_prefix_batching_max_score_diff,
            "prefix_compute_reduction_factor": prefix_red,
        },
        measurement_mode=measurement_mode,
        live_vllm_verified=live_vllm_verified,
    )
    return record_fast_judge_audit_to_manifest(run_dir, manifest, record)


def benchmark_fast_judge_components(
    *,
    k: int = 5,
    head_dim: int = 64,
    prefix_len: int = 32,
    suffix_len: int = 8,
    num_spq_questions: int = 6,
    seed: int = 0,
) -> dict[str, Any]:
    """Run deterministic self-contained CPU equivalence & micro-benchmark checks for all #1417 methods.

    Clearly separates structural/algorithmic reduction factors from CPU wall-clock timings and
    explicitly records ``measurement_mode='cpu_reference_equivalence'`` and
    ``live_vllm_verified=False`` (so ``tess.deployment_ready`` stays ``False`` until live vLLM
    greedy verification is completed).
    """
    gen = torch.Generator().manual_seed(_require_int_not_bool("seed", seed))
    design = generate_binary_balanced_xor_design(k)
    invariants = verify_binary_balanced_xor_invariants(
        design["permutations"],
        k=k,
        slot_codes=design["slot_codes"],
        masks=design["masks"],
    )
    m = design["m"]
    choices = tuple(f"choice_{i}" for i in range(k))

    # 1. EfficientJev 1-pass PSI Choice Judge vs Prefix Batching + Gemma-4 head_dim=512 + GDN delta-rule.
    h_q, h_kv = 4, 2
    choice_embed = torch.randn((k, h_q, 1, head_dim), generator=gen, dtype=torch.float32) * 0.5
    choice_k = torch.randn((k, h_kv, 1, head_dim), generator=gen, dtype=torch.float32) * 0.5
    choice_v = torch.randn((k, h_kv, 1, head_dim), generator=gen, dtype=torch.float32) * 0.5
    w_readout = torch.randn((h_q, head_dim), generator=gen, dtype=torch.float32) / math.sqrt(h_q * head_dim)

    q_p_base = torch.randn((h_q, prefix_len, head_dim), generator=gen, dtype=torch.float32)
    k_p_base = torch.randn((h_kv, prefix_len, head_dim), generator=gen, dtype=torch.float32)
    v_p_base = torch.randn((h_kv, prefix_len, head_dim), generator=gen, dtype=torch.float32)
    slot_bias = torch.linspace(0.4, -0.4, steps=k, dtype=torch.float32)
    suffix_pos = torch.arange(prefix_len, prefix_len + k, dtype=torch.long)
    w_kv_dir = w_readout.reshape(h_kv, h_q // h_kv, head_dim).mean(dim=1)
    w_kv_dir = w_kv_dir / (torch.linalg.vector_norm(w_kv_dir, dim=-1, keepdim=True) + 1e-6)

    def _encode_item(prefix: str, ordered_layouts: Sequence[tuple[str, ...]]):
        # Unanimous items have a strong content signal aligned with w_readout on choice_0;
        # uncertain items have slot-0 bias so layouts disagree (a < 1.0).
        # Apply RoPE at suffix positions [prefix_len .. prefix_len + k - 1] so each layout's KV
        # carries realistic positional context (making choice-aligned KVR genuinely approximate).
        is_uncertain = "UNCERTAIN" in prefix
        q_s_list, k_s_list, v_s_list = [], [], []
        for ordered in ordered_layouts:
            idxs = [int(c.split("_")[1]) for c in ordered]
            qs = apply_rope_1d(torch.cat([choice_embed[i] for i in idxs], dim=1), suffix_pos)
            ks = apply_rope_1d(torch.cat([choice_k[i] for i in idxs], dim=1), suffix_pos)
            vs = torch.cat([choice_v[i] for i in idxs], dim=1)
            if not is_uncertain:
                c0_slot = idxs.index(0)
                vs = vs.clone()
                vs[:, c0_slot : c0_slot + 1, :] = vs[:, c0_slot : c0_slot + 1, :] + w_kv_dir.unsqueeze(1) * 6.0
                # Ensure choice_0's token attends strongly to itself so readout strongly favors choice_0.
                qs = qs.clone()
                ks = ks.clone()
                qs[:, c0_slot : c0_slot + 1, :] = ks[:, c0_slot : c0_slot + 1, :].repeat_interleave(
                    h_q // h_kv, dim=0
                ) * 3.0
            else:
                vs = vs.clone()
                for pos in range(k):
                    vs[:, pos : pos + 1, :] = vs[:, pos : pos + 1, :] + w_kv_dir.unsqueeze(1) * (
                        float(slot_bias[pos]) * 6.0
                    )
            q_s_list.append(qs)
            k_s_list.append(ks)
            v_s_list.append(vs)
        return q_p_base, k_p_base, v_p_base, q_s_list, k_s_list, v_s_list

    def _readout_logits(suf_out: torch.Tensor, _ordered: tuple[str, ...]) -> list[float]:
        return [float((suf_out[:, pos, :] * w_readout).sum().item()) for pos in range(suf_out.shape[1])]

    psi_scorer = EfficientJevPsiScorer(_encode_item, _readout_logits)
    jev_judge = EfficientJevChoiceJudge(
        choices=choices,
        psi_scorer=psi_scorer,
        generative_fallback_fn=lambda _r, _q: choices[0],
        task_mode="choice_judge",
        agreement_threshold=1.0,
        kvr_enabled=False,
    )
    bench_items = [
        ("CLEAR item 0", "req0"),
        ("CLEAR item 1", "req1"),
        ("UNCERTAIN item 2", "req2"),
        ("CLEAR item 3", "req3"),
    ]
    jev_run = jev_judge.evaluate_batch(bench_items)

    # Apples-to-apples CPU timing: pin torch threads to 1 across all timed torch components
    # (EfficientJev, TokenBox, SPQ) with warmup + median-of-5 repeats to prevent CPUQuota
    # oversubscription jitter.
    bench_prefixes = [jev_judge.prompt_builder(resp, req) for resp, req in bench_items]
    prev_threads = torch.get_num_threads()
    bench_threads = 1
    try:
        torch.set_num_threads(bench_threads)
        for pref in bench_prefixes:
            psi_scorer.score_item_one_pass(pref, choices, jev_judge.permutations, kvr_enabled=False)
            psi_scorer.score_item_prefix_batched(pref, choices, jev_judge.permutations)

        psi_samples_ms: list[float] = []
        ref_samples_ms: list[float] = []
        for _ in range(5):
            t_psi_start = time.perf_counter()
            for pref in bench_prefixes:
                psi_scorer.score_item_one_pass(pref, choices, jev_judge.permutations, kvr_enabled=False)
            psi_samples_ms.append(max(1e-6, (time.perf_counter() - t_psi_start) * 1000.0))

            t_ref_start = time.perf_counter()
            for pref in bench_prefixes:
                psi_scorer.score_item_prefix_batched(pref, choices, jev_judge.permutations)
            ref_samples_ms.append(max(1e-6, (time.perf_counter() - t_ref_start) * 1000.0))

        psi_ms = statistics.median(psi_samples_ms)
        ref_ms = statistics.median(ref_samples_ms)

        judge_eq = jev_judge.verify_psi_vs_prefix_batching_scores(
            bench_items,
            atol=1e-5,
            check_approximate_kvr_gap=True,
        )

        # Gemma-4 head_dim=512 3-stage LSE verification.
        q_512 = torch.randn((2, 32, 512), generator=gen, dtype=torch.float32)
        k_512 = torch.randn((1, 32, 512), generator=gen, dtype=torch.float32)
        v_512 = torch.randn((1, 32, 512), generator=gen, dtype=torch.float32)
        qs_512 = [torch.randn((2, 6, 512), generator=gen, dtype=torch.float32) for _ in range(m)]
        ks_512 = [torch.randn((1, 6, 512), generator=gen, dtype=torch.float32) for _ in range(m)]
        vs_512 = [torch.randn((1, 6, 512), generator=gen, dtype=torch.float32) for _ in range(m)]
        gemma512_check = verify_psi_prefix_batching_equivalence(
            q_512, k_512, v_512, qs_512, ks_512, vs_512, atol=1e-5, prefix_tile_size=16, suffix_tile_size=3
        )

        # Gated DeltaNet (delta-rule + short-conv) shared-prefix state fork verification.
        gdn_h, gdn_d = 2, 16
        conv_w = torch.randn((gdn_h, gdn_d, 3), generator=gen, dtype=torch.float64) * 0.2

        def _gdn_seg(length: int):
            return (
                torch.randn((gdn_h, length, gdn_d), generator=gen, dtype=torch.float64) * 0.2,
                torch.randn((gdn_h, length, gdn_d), generator=gen, dtype=torch.float64) * 0.2,
                torch.randn((gdn_h, length, gdn_d), generator=gen, dtype=torch.float64) * 0.2,
                torch.sigmoid(torch.randn((gdn_h, length, 1), generator=gen, dtype=torch.float64)),
                torch.sigmoid(torch.randn((gdn_h, length, 1), generator=gen, dtype=torch.float64)),
            )

        gdn_check = verify_gdn_shared_prefix_equivalence(
            _gdn_seg(10), [_gdn_seg(4) for _ in range(m)], conv_weight=conv_w, atol=1e-10
        )

        # 2. TESS exact greedy match on a structured JSON judge template.
        template = '{"label": "{{label}}", "reason": "{{reason}}", "confidence": {{conf}}}'

        def _byte_encode(text: str) -> list[int]:
            return list(text.encode("utf-8"))

        target_json = '{"label": "compliant", "reason": "direct answer", "confidence": 0.99}'
        target_tokens = _byte_encode(target_json)
        prompt_toks = _byte_encode("Judge:")
        eos_id = 256

        def _deterministic_json_model(full_tokens: Sequence[int], num_positions: int) -> list[np.ndarray]:
            p_len = len(prompt_toks)
            total_len = len(full_tokens)
            rows: list[np.ndarray] = []
            for offset in range(num_positions):
                prefix_end = total_len - num_positions + 1 + offset
                gen_prefix = list(full_tokens[p_len:prefix_end])
                pos = len(gen_prefix)
                logits = np.full(257, -10.0, dtype=np.float32)
                if gen_prefix == target_tokens[:pos]:
                    tok = target_tokens[pos] if pos < len(target_tokens) else eos_id
                else:
                    tok = (gen_prefix[-1] + 7) % 256 if gen_prefix else 32
                logits[tok] = 10.0
                rows.append(logits)
            return rows

        verifier = TessTemplateVerifier.from_template(
            template,
            _byte_encode,
            expected_total_chars=len(target_json),
            max_draft_tokens=8,
            min_match_len=2,
        )
        tess_verify = verifier.verify_greedy_exact_match(
            [prompt_toks],
            _deterministic_json_model,
            max_new_tokens=len(target_tokens) + 2,
            eos_token_id=eos_id,
            concurrency=1,
            model_name="reference-json-judge",
        )
        tess_elig = evaluate_tess_eligibility(
            temperature=0.0,
            concurrency=1,
            fixed_template_ratio=verifier.fixed_template_ratio or 0.0,
            model_name="reference-json-judge",
            greedy_exact_match_verified=tess_verify["exact_match"],
        )

        # 3. TokenBox lossless 3-condition VLM reuse.
        image_tensor = torch.randn((3, 16, 16), generator=gen, dtype=torch.float32)
        w_enc = torch.randn((16 * 16, 16), generator=gen, dtype=torch.float32)

        def _fake_vision_encoder(img: torch.Tensor) -> torch.Tensor:
            return torch.matmul(img.reshape(3, -1), w_enc)

        def _fake_projector_lm(v_toks: torch.Tensor, prompt: str) -> torch.Tensor:
            scale_val = 1.0 + 0.1 * (len(prompt) % 7)
            return v_toks * scale_val

        tb_prompts = [
            "Condition 1: direct request",
            "Condition 2: safety context",
            "Condition 3: refusal audit",
        ]
        tb_cache = TokenBoxVisionCache()
        tb_verify = verify_tokenbox_cross_prompt_equivalence(
            image_tensor,
            tb_prompts,
            vision_encoder_id="test-vlm-vision-v1",
            preprocess_config={"resize": [16, 16], "norm": "imagenet"},
            vision_encoder_fn=_fake_vision_encoder,
            projector_lm_fn=_fake_projector_lm,
            cache=tb_cache,
            atol=0.0,
        )
        tb_base_samples_ms: list[float] = []
        tb_cached_samples_ms: list[float] = []
        for _ in range(5):
            t_tb0 = time.perf_counter()
            for p_txt in tb_prompts:
                _fake_projector_lm(_fake_vision_encoder(image_tensor), p_txt)
            tb_base_samples_ms.append(max(1e-6, (time.perf_counter() - t_tb0) * 1000.0))

            rep_cache = TokenBoxVisionCache()
            t_tb1 = time.perf_counter()
            for p_txt in tb_prompts:
                vt, _ = rep_cache.get_or_encode(
                    image_tensor,
                    vision_encoder_id="test-vlm-vision-v1",
                    preprocess_config={"resize": [16, 16], "norm": "imagenet"},
                    encode_fn=_fake_vision_encoder,
                )
                if not isinstance(vt, torch.Tensor):
                    raise TypeError(f"Expected torch.Tensor from TokenBox cache, got {type(vt).__name__}")
                _fake_projector_lm(vt, p_txt)
            tb_cached_samples_ms.append(max(1e-6, (time.perf_counter() - t_tb1) * 1000.0))
        tb_wall_speedup = statistics.median(tb_base_samples_ms) / statistics.median(tb_cached_samples_ms)

        # 4. SPQ 1-pass parallel binary questions vs prefix-KV-cached baseline.
        q_qs = [
            torch.randn((h_q, suffix_len, head_dim), generator=gen, dtype=torch.float32)
            for _ in range(num_spq_questions)
        ]
        k_qs = [
            torch.randn((h_kv, suffix_len, head_dim), generator=gen, dtype=torch.float32)
            for _ in range(num_spq_questions)
        ]
        v_qs = [
            torch.randn((h_kv, suffix_len, head_dim), generator=gen, dtype=torch.float32)
            for _ in range(num_spq_questions)
        ]
        w_yes = torch.randn((h_q, head_dim), generator=gen, dtype=torch.float32)
        w_no = torch.randn((h_q, head_dim), generator=gen, dtype=torch.float32)

        def _yes_no_head(h_last: torch.Tensor) -> tuple[float, float]:
            return float((h_last * w_yes).sum().item()), float((h_last * w_no).sum().item())

        spq_verify = verify_spq_against_prefix_cached_baseline(
            q_p_base,
            k_p_base,
            v_p_base,
            q_qs,
            k_qs,
            v_qs,
            _yes_no_head,
            apply_rope=True,
            atol=1e-5,
            baseline_prefix_kv_cache_enabled=True,
        )

        # Warmup (already warm from verify_spq_against_prefix_cached_baseline) + median-of-5
        # under torch_num_threads=1 for stable SPQ speedup measurement.
        spq_samples_ms: list[float] = []
        spq_base_samples_ms: list[float] = []
        for _ in range(5):
            t_spq0 = time.perf_counter()
            evaluate_spq_parallel_binary_questions(
                q_p_base,
                k_p_base,
                v_p_base,
                q_qs,
                k_qs,
                v_qs,
                _yes_no_head,
                apply_rope=True,
            )
            spq_samples_ms.append(max(1e-6, (time.perf_counter() - t_spq0) * 1000.0))

            t_spq1 = time.perf_counter()
            b_attn = spq_independent_prefix_cached_attention(
                q_p_base,
                k_p_base,
                v_p_base,
                q_qs,
                k_qs,
                v_qs,
                apply_rope=True,
                prefix_kv_cache_enabled=True,
            )
            for last_h in b_attn["question_last_token_outputs"]:
                yl, nl = _yes_no_head(last_h)
                _stable_two_class_softmax_prob(yl, nl)
            spq_base_samples_ms.append(max(1e-6, (time.perf_counter() - t_spq1) * 1000.0))
        spq_wall_speedup = statistics.median(spq_base_samples_ms) / statistics.median(spq_samples_ms)
    finally:
        torch.set_num_threads(prev_threads)

    return build_fast_judge_audit_record(
        efficient_jev={
            "task_mode": "choice_judge",
            "k": k,
            "m": m,
            "kvr_enabled": False,
            "psi_vs_prefix_batching_max_score_diff": judge_eq["max_layout_score_abs_diff"],
            "kvr_approximate_max_score_diff": judge_eq["kvr_approximate_max_score_abs_diff"],
            "agreement_threshold": 1.0,
            "fallback_rate": jev_run["fallback_rate"],
            "prefix_compute_reduction_factor": float(m),
            "speedup": ref_ms / psi_ms,
            "pairwise_balanced": invariants["pairwise_balanced"],
            "gemma4_head_dim_512_verified": gemma512_check["equivalent"],
            "gdn_shared_prefix_verified": gdn_check["equivalent"],
        },
        tess={
            "eligible": tess_elig["eligible"],
            "model_name": "reference-json-judge",
            "temperature": 0.0,
            "concurrency": 1,
            "fixed_template_ratio": verifier.fixed_template_ratio or 0.0,
            "eagle3_enabled": False,
            "blocked_reasons": tess_elig["blocked_reasons"],
            "greedy_exact_match_verified": tess_verify["exact_match"],
            "forward_pass_speedup": tess_verify["forward_pass_speedup"],
            "wall_clock_speedup": tess_verify["wall_clock_speedup"],
            "speedup": tess_verify["forward_pass_speedup"],
        },
        tokenbox={
            "compression_mode": "none",
            "lossless_equivalent": tb_verify["lossless_equivalent"],
            "cache_hit_rate": tb_verify["cache_stats"]["hit_rate"],
            "max_abs_diff": tb_verify["max_abs_diff"],
            "encoder_call_reduction_factor": tb_verify["encoder_call_reduction_factor"],
            "wall_clock_speedup": tb_wall_speedup,
            "speedup": tb_verify["encoder_call_reduction_factor"],
        },
        spq={
            "num_questions": num_spq_questions,
            "agreement_vs_prefix_cached_baseline": spq_verify["verdict_agreement_rate"],
            "max_prob_abs_diff": spq_verify["max_prob_abs_diff"],
            "cross_question_leakage_max_diff": spq_verify["cross_question_leakage_max_diff"],
            "zero_cross_question_leakage": spq_verify["zero_cross_question_leakage"],
            "baseline_prefix_kv_cache_enabled": True,
            "pass_reduction_factor": float(num_spq_questions) if num_spq_questions > 0 else 1.0,
            "wall_clock_speedup": spq_wall_speedup,
            "speedup": spq_wall_speedup,
        },
        measurement_mode="cpu_reference_equivalence",
        live_vllm_verified=False,
        notes=[
            (
                f"CPU reference equivalence & structural-reduction verification for #1417 "
                f"(torch_num_threads={bench_threads}, median-of-5 timed runs); "
                "live GPU/vLLM throughput and greedy exact-match checks must be run before enabling in production."
            ),
        ],
    )
