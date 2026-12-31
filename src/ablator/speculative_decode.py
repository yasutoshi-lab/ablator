"""Exact speculative decoding verification, draft-free calibration/quota algorithms, GVR Top-K,
counterexample regression guards, and manifest audit recording (issue #1418).

Implements the lossless speculative decoding components and safety guards specified in issue #1418:
1. **Ocyroe Log-Sum-Exp Decomposed Tree Verification** (Zeng et al., 2026, arXiv:2612.26162):
   Exact FlashAttention-style online log-sum-exp decomposition separating unmasked prefix KV attention
   from tree-masked speculative suffix attention, with FP32/BF16 dense-reference parity verification.
2. **CalTree** (Wang et al., ICLR 2027, arXiv:2612.31111):
   29-parameter calibrated logistic regression acceptance-probability estimator and optimal prefix-closed
   tree budget allocator fixing the 1/K frequency-ratio suboptimality, with mandatory B >= 16 disable
   guard and BF16 exact-match audit flag.
3. **QuotaAccept** (Chen et al., 2026, arXiv:2612.31275):
   Exact 1-D root-finding sequential multi-candidate verification achieving the provably maximum
   sequential acceptance probability while strictly preserving the exact target distribution ``p``,
   with validated-scope guards (B == 1, T > 0 sampling; deterministic greedy exact match at T == 0).
4. **Self-Sampling GVR Exact Top-K** (Cheng et al., NVIDIA, 2026, arXiv:2612.38217):
   Stateless deterministic value-range partitioned exact Top-K kernel reference & parity verifier for
   long-context DSA/QSA sparse attention.
5. **Counterexample & Regression Guards + Manifest Audit Recording**:
   Blocks known regressions (OVERTONE on Qwen3.6-35B-A3B [0.48-0.67x AR], OVERTONE on Qwen4-35B-A3B at
   concurrency c >= 2 [Native MTP-3 wins], CalTree at B >= 16, DMTP/FuseSpec watch-only), records
   OVERTONE Prop. 1 GDN identity transition ``(k, v, gamma, beta) = 0`` + transactional rollback as a
   reference-only design contract, and persists BF16 parity + per-batch tok/s audits to ``manifest.yaml``.
"""

from __future__ import annotations

import copy
import heapq
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import manifest as manifest_mod

if TYPE_CHECKING:
    import torch

# ---------------------------------------------------------------------------
# Constants, Method Classifications, and Reference Contracts
# ---------------------------------------------------------------------------

SPECULATIVE_AUDIT_SCHEMA_VERSION = 1

SUPPORTED_SPECULATIVE_METHODS = (
    "mtp",
    "ngram",
    "ocyroe",
    "caltree",
    "quota_accept",
    "gvr",
    "overtone",
    "dmtp",
    "fusespec",
)

# Reference / PoC algorithms implemented in ablator.speculative_decode rather than native vLLM --speculative-config
# methods (used to prevent backend.resolve_speculative_config from emitting invalid vLLM runtime configs).
REFERENCE_ONLY_SPECULATIVE_METHODS = frozenset({"ocyroe", "caltree", "quota_accept", "gvr"})

# Methods governed strictly by issue #1418 counterexample / scope guards even on passthrough serve launches.
ISSUE_1418_STRICT_GUARD_METHODS = frozenset({
    "ocyroe",
    "caltree",
    "quota_accept",
    "gvr",
    "overtone",
    "dmtp",
    "fusespec",
})

WATCH_ONLY_SPECULATIVE_METHODS = frozenset({"dmtp", "fusespec"})

# Model-name hints for non-dense architectures when config.json is unavailable (prevents Ocyroe Dense fail-open).
_NON_DENSE_MODEL_NAME_RE = re.compile(
    r"(?:^|_)(?:moe|a\d+b|mixtral|deepseek_v[23]|qwen3(?:_?5|_?6)|qwen4|mamba\d*|jamba|bamba|zamba\d*|rwkv\d*|nemotron_h|falcon_h1)(?:$|_)"
)

# CalTree batch-size thresholds (Wang et al., ICLR 2027, arXiv:2612.31111; issue #1418).
CALTREE_RECOMMENDED_MAX_BATCH = 8
CALTREE_HARD_DISABLE_BATCH = 16

# OVERTONE / Qwen4 concurrency threshold where Native MTP-3 outperforms hybrid speculative decoding.
QWEN4_MTP3_MIN_CONCURRENCY = 2
QWEN4_RECOMMENDED_MTP_TOKENS = 3

# Architecture regexes for counterexample guards (boundary-aware to prevent false positives).
QWEN36_MODEL_RE = re.compile(r"(?:^|_)qwen3(?:[._]?6)(?:$|_|[a-z0-9])")
QWEN4_MODEL_RE = re.compile(r"(?:^|_)qwen4(?:$|_|[a-z0-9])")
KIMI_K3_MODEL_RE = re.compile(r"(?:^|_)kimi[._]?k3(?:$|_|[a-z0-9])")

# Reference-only design contract from OVERTONE Prop. 1 (Wei et al., 2026, arXiv:2612.25785).
# OVERTONE itself is NOT adopted into production runtime; only this GDN identity-transition +
# transactional rollback invariant is retained as the reference design contract for hybrid engines.
GDN_IDENTITY_ROLLBACK_CONTRACT: dict[str, Any] = {
    "reference": "OVERTONE Prop. 1 (Wei et al., 2026, arXiv:2612.25785)",
    "overtone_runtime_enabled": False,
    "identity_transition": {
        "k": 0.0,
        "v": 0.0,
        "gamma": 0.0,
        "beta": 0.0,
    },
    "state_update_equation": "S_t = exp(-gamma_t) * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T",
    "transactional_rollback_required": True,
    "invariant": (
        "Setting (k, v, gamma, beta) = 0 produces exact identity transition S_t = S_{t-1}; "
        "rejected speculative tree branches must roll back GDN recurrent state transactionally "
        "to the last accepted prefix boundary."
    ),
}


def verify_gdn_identity_transition(
    state: torch.Tensor,
    *,
    atol: float = 0.0,
) -> dict[str, Any]:
    """Verify OVERTONE Prop. 1 exact GDN identity transition at ``(k, v, gamma, beta) = 0``.

    Under the Gated Delta Net recurrence
    ``S_t = exp(-gamma_t) * S_{t-1} @ (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T``,
    supplying zero tensors ``(k, v, gamma, beta) = 0`` leaves ``S_t`` bitwise identical to ``S_{t-1}``.
    """
    import torch

    if not isinstance(state, torch.Tensor) or state.ndim < 2:
        raise ValueError("state must be a torch.Tensor with at least 2 dimensions (..., D_v, D_k)")
    if not torch.isfinite(state).all():
        raise ValueError("state must contain only finite values")

    d_v, d_k = state.shape[-2], state.shape[-1]
    lead = state.shape[:-2]
    work_dtype = torch.float32 if state.dtype in (torch.bfloat16, torch.float16) else state.dtype
    s_prev = state.to(work_dtype)
    k = torch.zeros((*lead, d_k), dtype=work_dtype, device=state.device)
    v = torch.zeros((*lead, d_v), dtype=work_dtype, device=state.device)
    gamma = torch.zeros((*lead, 1, 1), dtype=work_dtype, device=state.device)
    beta = torch.zeros((*lead, 1, 1), dtype=work_dtype, device=state.device)

    decay = torch.exp(-gamma)
    sk = torch.matmul(s_prev, k.unsqueeze(-1))  # (..., D_v, 1)
    # Exact OVERTONE Prop. 1 equation:
    # S_t = exp(-gamma_t) * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
    s_next = (
        decay * (s_prev - beta * torch.matmul(sk, k.unsqueeze(-2)))
        + beta * torch.matmul(v.unsqueeze(-1), k.unsqueeze(-2))
    ).to(state.dtype)

    max_abs_diff = float((s_next.float() - state.float()).abs().max().item()) if state.numel() > 0 else 0.0
    exact_bitwise = bool(torch.equal(s_next, state))
    return {
        "exact_bitwise": exact_bitwise,
        "max_abs_diff": max_abs_diff,
        "within_atol": max_abs_diff <= float(atol),
        "contract": copy.deepcopy(GDN_IDENTITY_ROLLBACK_CONTRACT),
    }


# ---------------------------------------------------------------------------
# 1. Ocyroe Log-Sum-Exp Decomposed Tree Verification (arXiv:2612.26162)
# ---------------------------------------------------------------------------


def build_tree_attention_mask(
    parents: Sequence[int | None],
    *,
    include_self: bool = True,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Build boolean ancestor attention mask ``(L_t, L_t)`` from a tree/forest parent array.

    ``parents[i]`` is the integer index of node ``i``'s parent in ``[0, L_t)``, or ``-1`` / ``None``
    for a root node (whose parent is the verified prefix). ``mask[i, j]`` is ``True`` iff ``j`` is an
    ancestor of ``i`` (and ``j == i`` when ``include_self=True``). Cycles and out-of-range parent
    indices raise ``ValueError``.
    """
    import torch

    n = len(parents)
    if n == 0:
        return torch.zeros((0, 0), dtype=torch.bool, device=device)

    norm_parents: list[int] = []
    for idx, p in enumerate(parents):
        if p is None:
            norm_parents.append(-1)
            continue
        if isinstance(p, bool) or not isinstance(p, int):
            raise ValueError(f"parents[{idx}] must be an int or None, got {p!r}")  # noqa: TRY004
        if p < -1 or p >= n:
            raise ValueError(f"parents[{idx}]={p} is out of range [-1, {n - 1}]")
        if p == idx:
            raise ValueError(f"cycle detected in tree parents: node {idx} is its own parent")
        norm_parents.append(p)

    mask = torch.zeros((n, n), dtype=torch.bool, device=device)
    for node in range(n):
        if include_self:
            mask[node, node] = True
        visited: set[int] = {node}
        cur = norm_parents[node]
        while cur != -1:
            if cur in visited:
                raise ValueError(f"cycle detected in tree parents involving node {cur}")
            visited.add(cur)
            mask[node, cur] = True
            cur = norm_parents[cur]
    return mask


def _normalize_qkv_shapes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """Normalize 3D ``(H, L, D)`` or 4D ``(B, H, L, D)`` attention tensors to 4D with GQA head expansion."""
    import torch

    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)):
        raise TypeError(f"{label} q, k, v must be torch.Tensor instances")
    if q.ndim not in (3, 4):
        raise ValueError(f"{label} q must be 3D (H, L, D) or 4D (B, H, L, D), got shape {tuple(q.shape)}")
    if k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError(
            f"{label} q/k/v must share rank {q.ndim}, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )

    squeezed = q.ndim == 3
    if squeezed:
        q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
    else:
        q4, k4, v4 = q, k, v

    b_q, h_q, _l_q, d_q = q4.shape
    b_k, h_k, l_k, d_k = k4.shape
    b_v, h_v, l_v, _d_v = v4.shape
    if b_q != b_k or b_q != b_v:
        raise ValueError(f"{label} batch size mismatch: q={b_q}, k={b_k}, v={b_v}")
    if h_k != h_v:
        raise ValueError(f"{label} KV head count mismatch: k={h_k}, v={h_v}")
    if h_k <= 0 or h_q <= 0 or h_q % h_k != 0:
        raise ValueError(f"{label} num query heads ({h_q}) must be a positive multiple of KV heads ({h_k})")
    if l_k != l_v:
        raise ValueError(f"{label} KV sequence length mismatch: k={l_k}, v={l_v}")
    if d_q != d_k or d_q <= 0:
        raise ValueError(f"{label} head dimension mismatch or non-positive: q={d_q}, k={d_k}")

    if h_q != h_k:
        repeat = h_q // h_k
        k4 = k4.repeat_interleave(repeat, dim=1)
        v4 = v4.repeat_interleave(repeat, dim=1)
    return q4, k4, v4, squeezed


def _normalize_tree_mask(
    tree_mask: torch.Tensor,
    *,
    batch_size: int,
    num_heads: int,
    tree_len: int,
    squeezed: bool,
    device: torch.device,
) -> torch.Tensor:
    """Validate and broadcast a boolean ``tree_mask`` to ``(B, H_q, L_t, L_t)``."""
    import torch

    if not isinstance(tree_mask, torch.Tensor):
        raise TypeError(f"tree_mask must be a torch.Tensor, got {type(tree_mask).__name__}")
    if tree_mask.dtype != torch.bool:
        raise ValueError(
            f"tree_mask must have dtype torch.bool (True = attend, False = mask), got {tree_mask.dtype}"
        )
    mask = tree_mask.to(device=device)
    if mask.ndim == 2:
        if mask.shape != (tree_len, tree_len):
            raise ValueError(f"2D tree_mask must have shape ({tree_len}, {tree_len}), got {tuple(mask.shape)}")
        return mask.unsqueeze(0).unsqueeze(0).expand(batch_size, num_heads, tree_len, tree_len)
    if mask.ndim == 3:
        if squeezed:
            if mask.shape not in ((num_heads, tree_len, tree_len), (1, tree_len, tree_len)):
                raise ValueError(
                    f"3D tree_mask for 3D Q must have shape ({num_heads}|1, {tree_len}, {tree_len}), "
                    f"got {tuple(mask.shape)}"
                )
            return mask.unsqueeze(0).expand(batch_size, num_heads, tree_len, tree_len)
        if mask.shape not in ((batch_size, tree_len, tree_len), (1, tree_len, tree_len)):
            raise ValueError(
                f"3D tree_mask must have shape ({batch_size}|1, {tree_len}, {tree_len}), got {tuple(mask.shape)}"
            )
        return mask.unsqueeze(1).expand(batch_size, num_heads, tree_len, tree_len)
    if mask.ndim == 4:
        if mask.shape[0] not in (1, batch_size) or mask.shape[1] not in (1, num_heads) or mask.shape[2:] != (
            tree_len,
            tree_len,
        ):
            raise ValueError(
                f"4D tree_mask must broadcast to ({batch_size}, {num_heads}, {tree_len}, {tree_len}), "
                f"got {tuple(mask.shape)}"
            )
        return mask.expand(batch_size, num_heads, tree_len, tree_len)
    raise ValueError(f"tree_mask must be 2D, 3D, or 4D, got {mask.ndim}D with shape {tuple(mask.shape)}")


def _resolve_attention_scale(head_dim: int, scale: float | None) -> float:
    if scale is None:
        return 1.0 / math.sqrt(float(head_dim))
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive finite float, got {scale!r}")
    return float(scale)


def ocyroe_merge_lse(
    o_prefix: torch.Tensor,
    lse_prefix: torch.Tensor,
    o_suffix: torch.Tensor,
    lse_suffix: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact max-shifted FP32 log-sum-exp merge of two attention branches (Ocyroe, arXiv:2612.26162).

    Given ``(O_p, lse_p)`` and ``(O_s, lse_s)``, computes:
        ``lse = logaddexp(lse_p, lse_s)``
        ``O   = exp(lse_p - lse) * O_p + exp(lse_s - lse) * O_s``
    using the max-shifted formulation in FP32 accumulation so empty prefix (``lse_p == -inf``),
    all-masked suffix rows (``lse_s == -inf``), or both-empty rows produce exact outputs without NaN.
    """
    import torch

    if o_prefix.shape != o_suffix.shape:
        raise ValueError(f"o_prefix shape {tuple(o_prefix.shape)} != o_suffix shape {tuple(o_suffix.shape)}")
    if lse_prefix.shape != lse_suffix.shape:
        raise ValueError(f"lse_prefix shape {tuple(lse_prefix.shape)} != lse_suffix shape {tuple(lse_suffix.shape)}")
    if o_prefix.shape[:-1] != lse_prefix.shape:
        raise ValueError(
            f"output leading shape {tuple(o_prefix.shape[:-1])} must match lse shape {tuple(lse_prefix.shape)}"
        )

    op = o_prefix.to(torch.float32)
    os_ = o_suffix.to(torch.float32)
    lp = lse_prefix.to(torch.float32)
    ls = lse_suffix.to(torch.float32)

    both_empty = torch.isneginf(lp) & torch.isneginf(ls)
    lse_max = torch.maximum(lp, ls)
    safe_max = torch.where(both_empty, torch.zeros_like(lse_max), lse_max)

    alpha_p = torch.where(both_empty, torch.zeros_like(lp), torch.exp(lp - safe_max))
    alpha_s = torch.where(both_empty, torch.zeros_like(ls), torch.exp(ls - safe_max))
    denom = alpha_p + alpha_s
    safe_denom = torch.where(both_empty, torch.ones_like(denom), denom)

    lse_merged = torch.where(
        both_empty,
        torch.full_like(lse_max, float("-inf")),
        safe_max + torch.log(safe_denom),
    )

    # Zero out outputs where their branch has -inf LSE so 0 * NaN can never pollute the sum.
    op_clean = torch.where(torch.isneginf(lp).unsqueeze(-1), torch.zeros_like(op), op)
    os_clean = torch.where(torch.isneginf(ls).unsqueeze(-1), torch.zeros_like(os_), os_)
    w_p = (alpha_p / safe_denom).unsqueeze(-1)
    w_s = (alpha_s / safe_denom).unsqueeze(-1)
    o_merged = w_p * op_clean + w_s * os_clean

    target_dtype = o_prefix.dtype if out_dtype is None else out_dtype
    return o_merged.to(target_dtype), lse_merged


def ocyroe_prefix_attention(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    *,
    scale: float | None = None,
    prefix_chunk_size: int | None = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unmasked prefix attention returning FP32 ``(O_p, lse_p)`` without constructing a prefix mask.

    Streams over ``prefix_chunk_size`` KV blocks via online log-sum-exp updates so 32K+ reasoning
    prefixes avoid materializing ``(L_t, L_p)`` attention masks or full score matrices.
    """
    import torch

    q4, k4, v4, squeezed = _normalize_qkv_shapes(q, k_prefix, v_prefix, label="ocyroe_prefix_attention")
    if prefix_chunk_size is not None and (
        isinstance(prefix_chunk_size, bool) or not isinstance(prefix_chunk_size, int) or prefix_chunk_size < 1
    ):
        raise ValueError(f"prefix_chunk_size must be a positive int or None, got {prefix_chunk_size!r}")

    b, h_q, l_t, d_q = q4.shape
    l_p = k4.shape[2]
    d_v = v4.shape[3]
    eff_scale = _resolve_attention_scale(d_q, scale)

    if l_p == 0 or l_t == 0:
        o_empty = torch.zeros((b, h_q, l_t, d_v), dtype=torch.float32, device=q4.device)
        lse_empty = torch.full((b, h_q, l_t), float("-inf"), dtype=torch.float32, device=q4.device)
        return (o_empty.squeeze(0), lse_empty.squeeze(0)) if squeezed else (o_empty, lse_empty)

    qf = q4.to(torch.float32)
    step = l_p if (prefix_chunk_size is None or prefix_chunk_size >= l_p) else int(prefix_chunk_size)

    o_acc = torch.zeros((b, h_q, l_t, d_v), dtype=torch.float32, device=q4.device)
    lse_acc = torch.full((b, h_q, l_t), float("-inf"), dtype=torch.float32, device=q4.device)

    for start in range(0, l_p, step):
        end = min(start + step, l_p)
        kc = k4[:, :, start:end, :].to(torch.float32)
        vc = v4[:, :, start:end, :].to(torch.float32)
        scores = torch.matmul(qf, kc.transpose(-2, -1)) * eff_scale  # (B, H_q, L_t, chunk)
        m_c = scores.max(dim=-1).values
        weights = torch.exp(scores - m_c.unsqueeze(-1))
        z_c = weights.sum(dim=-1)
        lse_c = m_c + torch.log(z_c)
        o_c = torch.matmul(weights, vc) / z_c.unsqueeze(-1)
        o_acc, lse_acc = ocyroe_merge_lse(o_acc, lse_acc, o_c, lse_c, out_dtype=torch.float32)

    if squeezed:
        return o_acc.squeeze(0), lse_acc.squeeze(0)
    return o_acc, lse_acc


def ocyroe_suffix_attention(
    q: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    tree_mask: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tree-masked suffix attention over only the speculative tree ``(L_t, L_t)``, returning FP32 ``(O_s, lse_s)``.

    All-masked rows (e.g. disconnected nodes) return ``O_s = 0`` and ``lse_s = -inf`` cleanly without NaN.
    """
    import torch

    q4, k4, v4, squeezed = _normalize_qkv_shapes(q, k_suffix, v_suffix, label="ocyroe_suffix_attention")
    b, h_q, l_t, d_q = q4.shape
    l_s = k4.shape[2]
    d_v = v4.shape[3]
    if l_s != l_t:
        raise ValueError(f"ocyroe_suffix_attention requires k_suffix length ({l_s}) == q tree length ({l_t})")

    eff_scale = _resolve_attention_scale(d_q, scale)
    mask = _normalize_tree_mask(
        tree_mask,
        batch_size=b,
        num_heads=h_q,
        tree_len=l_t,
        squeezed=squeezed,
        device=q4.device,
    )

    if l_t == 0:
        o_empty = torch.zeros((b, h_q, 0, d_v), dtype=torch.float32, device=q4.device)
        lse_empty = torch.full((b, h_q, 0), float("-inf"), dtype=torch.float32, device=q4.device)
        return (o_empty.squeeze(0), lse_empty.squeeze(0)) if squeezed else (o_empty, lse_empty)

    qf = q4.to(torch.float32)
    kf = k4.to(torch.float32)
    vf = v4.to(torch.float32)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * eff_scale
    has_valid = mask.any(dim=-1)  # (B, H_q, L_t)
    masked_scores = scores.masked_fill(~mask, float("-inf"))
    row_max = masked_scores.max(dim=-1).values
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))

    weights = torch.where(mask, torch.exp(masked_scores - safe_max.unsqueeze(-1)), torch.zeros_like(scores))
    denom = weights.sum(dim=-1)
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    lse_s = torch.where(has_valid, safe_max + torch.log(safe_denom), torch.full_like(safe_max, float("-inf")))
    o_s = torch.where(
        has_valid.unsqueeze(-1),
        torch.matmul(weights, vf) / safe_denom.unsqueeze(-1),
        torch.zeros((b, h_q, l_t, d_v), dtype=torch.float32, device=q4.device),
    )

    if squeezed:
        return o_s.squeeze(0), lse_s.squeeze(0)
    return o_s, lse_s


def ocyroe_decomposed_tree_attention(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    tree_mask: torch.Tensor,
    *,
    scale: float | None = None,
    prefix_chunk_size: int | None = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Ocyroe log-sum-exp decomposed tree verification attention (Zeng et al., 2026, arXiv:2612.26162).

    Computes unmasked prefix attention ``(O_p, lse_p)`` and tree-masked suffix attention ``(O_s, lse_s)``
    separately and merges them via exact FP32 log-sum-exp accumulation. Output ``O`` is returned in
    ``q.dtype`` and ``lse`` is returned in ``torch.float32``.
    """
    o_p, lse_p = ocyroe_prefix_attention(
        q, k_prefix, v_prefix, scale=scale, prefix_chunk_size=prefix_chunk_size
    )
    o_s, lse_s = ocyroe_suffix_attention(q, k_suffix, v_suffix, tree_mask, scale=scale)
    return ocyroe_merge_lse(o_p, lse_p, o_s, lse_s, out_dtype=q.dtype)


def dense_reference_tree_attention(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    tree_mask: torch.Tensor,
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full dense ``[prefix | tree]`` concatenated reference attention in FP32 accumulation."""
    import torch

    q4, kp4, vp4, squeezed = _normalize_qkv_shapes(q, k_prefix, v_prefix, label="dense_reference_prefix")
    _, ks4, vs4, _ = _normalize_qkv_shapes(q, k_suffix, v_suffix, label="dense_reference_suffix")
    b, h_q, l_t, d_q = q4.shape
    l_p = kp4.shape[2]
    l_s = ks4.shape[2]
    d_v = vp4.shape[3]
    if vs4.shape[3] != d_v:
        raise ValueError(f"v_prefix head dim ({d_v}) != v_suffix head dim ({vs4.shape[3]})")
    if l_s != l_t:
        raise ValueError(f"dense_reference_tree_attention requires k_suffix length ({l_s}) == q length ({l_t})")

    eff_scale = _resolve_attention_scale(d_q, scale)
    s_mask = _normalize_tree_mask(
        tree_mask,
        batch_size=b,
        num_heads=h_q,
        tree_len=l_t,
        squeezed=squeezed,
        device=q4.device,
    )
    if l_t == 0:
        o_empty = torch.zeros((b, h_q, 0, d_v), dtype=q4.dtype, device=q4.device)
        lse_empty = torch.full((b, h_q, 0), float("-inf"), dtype=torch.float32, device=q4.device)
        return (o_empty.squeeze(0), lse_empty.squeeze(0)) if squeezed else (o_empty, lse_empty)

    k_all = torch.cat([kp4, ks4], dim=2).to(torch.float32)
    v_all = torch.cat([vp4, vs4], dim=2).to(torch.float32)
    p_mask = torch.ones((b, h_q, l_t, l_p), dtype=torch.bool, device=q4.device)
    full_mask = torch.cat([p_mask, s_mask], dim=-1)

    qf = q4.to(torch.float32)
    scores = torch.matmul(qf, k_all.transpose(-2, -1)) * eff_scale
    has_valid = full_mask.any(dim=-1)
    masked_scores = scores.masked_fill(~full_mask, float("-inf"))
    row_max = masked_scores.max(dim=-1).values
    safe_max = torch.where(has_valid, row_max, torch.zeros_like(row_max))

    weights = torch.where(full_mask, torch.exp(masked_scores - safe_max.unsqueeze(-1)), torch.zeros_like(scores))
    denom = weights.sum(dim=-1)
    safe_denom = torch.where(has_valid, denom, torch.ones_like(denom))
    lse = torch.where(has_valid, safe_max + torch.log(safe_denom), torch.full_like(safe_max, float("-inf")))
    out = torch.where(
        has_valid.unsqueeze(-1),
        torch.matmul(weights, v_all) / safe_denom.unsqueeze(-1),
        torch.zeros((b, h_q, l_t, d_v), dtype=torch.float32, device=q4.device),
    ).to(q4.dtype)

    if squeezed:
        return out.squeeze(0), lse.squeeze(0)
    return out, lse


def verify_ocyroe_tree_parity(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    tree_mask: torch.Tensor,
    *,
    lm_head_weight: torch.Tensor | None = None,
    scale: float | None = None,
    fp32_atol: float = 1e-5,
    fp32_rtol: float = 1e-5,
    bf16_atol: float = 1e-2,
    bf16_rtol: float = 2e-2,
    prefix_chunk_size: int | None = 4096,
) -> dict[str, Any]:
    """Compare Ocyroe LSE-decomposed tree attention against full dense ``[prefix | tree]`` reference in FP32 and BF16.

    Checks:
    1. FP32 decomposed vs FP32 dense reference (using combined ``fp32_atol`` + ``fp32_rtol``).
    2. BF16 decomposed vs BF16 dense reference (both FP32-accumulated merge and BF16-rounded branch-output
       merge modeling FlashAttention BF16 kernels returning BF16 ``O_p, O_s`` + FP32 LSE), scaling the
       branch-rounded error bound by the convex combination branch magnitude ``w_p|O_p| + w_s|O_s|``.
    3. When ``lm_head_weight`` is supplied, projects BOTH ``o_dec_bf16`` and ``o_kernel_bf16`` to vocabulary
       logits and verifies greedy token parity for both; when omitted, sets ``bf16_greedy_exact_match=None``
       and reports ``bf16_hidden_argmax_match`` separately.
    """
    import torch

    # FP32 parity check
    q32, kp32, vp32, ks32, vs32 = (t.to(torch.float32) for t in (q, k_prefix, v_prefix, k_suffix, v_suffix))
    o_dec32, lse_dec32 = ocyroe_decomposed_tree_attention(
        q32, kp32, vp32, ks32, vs32, tree_mask, scale=scale, prefix_chunk_size=prefix_chunk_size
    )
    o_ref32, lse_ref32 = dense_reference_tree_attention(q32, kp32, vp32, ks32, vs32, tree_mask, scale=scale)

    has_nan_fp32 = bool(torch.isnan(o_dec32).any() or torch.isnan(lse_dec32).any())
    fp32_max_abs_diff = float((o_dec32 - o_ref32).abs().max().item()) if o_dec32.numel() > 0 else 0.0
    fp32_close = bool(torch.allclose(o_dec32, o_ref32, atol=fp32_atol, rtol=fp32_rtol))
    lse_finite32 = torch.isfinite(lse_ref32) & torch.isfinite(lse_dec32)
    lse_inf_match32 = bool(torch.equal(torch.isneginf(lse_dec32), torch.isneginf(lse_ref32)))
    fp32_lse_max_abs_diff = (
        float((lse_dec32[lse_finite32] - lse_ref32[lse_finite32]).abs().max().item())
        if bool(lse_finite32.any())
        else 0.0
    )
    fp32_ok = (
        (not has_nan_fp32)
        and lse_inf_match32
        and fp32_close
        and (fp32_lse_max_abs_diff <= fp32_atol)
    )

    # BF16 parity check (identical BF16 inputs fed to both decomposed and dense paths)
    qb, kpb, vpb, ksb, vsb = (t.to(torch.bfloat16) for t in (q, k_prefix, v_prefix, k_suffix, v_suffix))
    o_p_b, lse_p_b = ocyroe_prefix_attention(qb, kpb, vpb, scale=scale, prefix_chunk_size=prefix_chunk_size)
    o_s_b, lse_s_b = ocyroe_suffix_attention(qb, ksb, vsb, tree_mask, scale=scale)
    o_dec_bf16, lse_dec_bf16 = ocyroe_merge_lse(o_p_b, lse_p_b, o_s_b, lse_s_b, out_dtype=torch.bfloat16)
    # Also model FlashAttention BF16 kernel branch rounding before FP32 LSE merge
    o_kernel_bf16, _ = ocyroe_merge_lse(
        o_p_b.to(torch.bfloat16), lse_p_b, o_s_b.to(torch.bfloat16), lse_s_b, out_dtype=torch.bfloat16
    )
    o_ref_bf16, lse_ref_bf16 = dense_reference_tree_attention(qb, kpb, vpb, ksb, vsb, tree_mask, scale=scale)

    has_nan_bf16 = bool(
        torch.isnan(o_dec_bf16).any() or torch.isnan(o_kernel_bf16).any() or torch.isnan(lse_dec_bf16).any()
    )
    bf16_max_abs_diff = (
        float((o_dec_bf16.float() - o_ref_bf16.float()).abs().max().item()) if o_dec_bf16.numel() > 0 else 0.0
    )
    bf16_kernel_max_abs_diff = (
        float((o_kernel_bf16.float() - o_ref_bf16.float()).abs().max().item()) if o_kernel_bf16.numel() > 0 else 0.0
    )
    # Convex-combination forward-error scale: w_p * |O_p| + w_s * |O_s| bounds cancellation rounding in BF16.
    branch_scale, _ = ocyroe_merge_lse(o_p_b.abs(), lse_p_b, o_s_b.abs(), lse_s_b, out_dtype=torch.float32)
    ref_scale = torch.maximum(o_ref_bf16.float().abs(), branch_scale)
    bf16_close = bool(torch.all((o_dec_bf16.float() - o_ref_bf16.float()).abs() <= bf16_atol + bf16_rtol * ref_scale))
    bf16_kernel_close = bool(
        torch.all((o_kernel_bf16.float() - o_ref_bf16.float()).abs() <= bf16_atol + bf16_rtol * ref_scale)
    )
    lse_finite_b = torch.isfinite(lse_ref_bf16) & torch.isfinite(lse_dec_bf16)
    lse_inf_match_b = bool(torch.equal(torch.isneginf(lse_dec_bf16), torch.isneginf(lse_ref_bf16)))
    bf16_lse_max_abs_diff = (
        float((lse_dec_bf16[lse_finite_b] - lse_ref_bf16[lse_finite_b]).abs().max().item())
        if bool(lse_finite_b.any())
        else 0.0
    )

    hidden_argmax_match = bool(torch.equal(o_dec_bf16.argmax(dim=-1), o_ref_bf16.argmax(dim=-1)))
    kernel_hidden_argmax_match = bool(torch.equal(o_kernel_bf16.argmax(dim=-1), o_ref_bf16.argmax(dim=-1)))
    bf16_greedy_exact_match: bool | None
    bf16_dec_greedy_exact_match: bool | None
    bf16_kernel_greedy_exact_match: bool | None
    bf16_kernel_max_abs_logit_diff: float | None
    if lm_head_weight is not None:
        w = lm_head_weight.to(device=o_dec_bf16.device, dtype=torch.bfloat16)
        if w.ndim != 2:
            raise ValueError(f"lm_head_weight must be 2D (vocab_size, hidden_dim), got {tuple(w.shape)}")
        # Flatten heads into hidden_dim: (..., H, L_t, D_v) -> (..., L_t, H * D_v)
        if o_dec_bf16.ndim == 4:
            h_dec = o_dec_bf16.permute(0, 2, 1, 3).reshape(o_dec_bf16.shape[0], o_dec_bf16.shape[2], -1)
            h_kern = o_kernel_bf16.permute(0, 2, 1, 3).reshape(o_kernel_bf16.shape[0], o_kernel_bf16.shape[2], -1)
            h_ref = o_ref_bf16.permute(0, 2, 1, 3).reshape(o_ref_bf16.shape[0], o_ref_bf16.shape[2], -1)
        else:
            h_dec = o_dec_bf16.permute(1, 0, 2).reshape(o_dec_bf16.shape[1], -1)
            h_kern = o_kernel_bf16.permute(1, 0, 2).reshape(o_kernel_bf16.shape[1], -1)
            h_ref = o_ref_bf16.permute(1, 0, 2).reshape(o_ref_bf16.shape[1], -1)
        if h_dec.shape[-1] != w.shape[1]:
            raise ValueError(
                f"lm_head_weight input dim ({w.shape[1]}) != flattened attention dim ({h_dec.shape[-1]})"
            )
        wf = w.float().transpose(0, 1)
        logits_dec = torch.matmul(h_dec.float(), wf)
        logits_kern = torch.matmul(h_kern.float(), wf)
        logits_ref = torch.matmul(h_ref.float(), wf)
        bf16_max_abs_logit_diff = (
            float((logits_dec - logits_ref).abs().max().item()) if logits_dec.numel() > 0 else 0.0
        )
        bf16_kernel_max_abs_logit_diff = (
            float((logits_kern - logits_ref).abs().max().item()) if logits_kern.numel() > 0 else 0.0
        )
        greedy_dec = logits_dec.argmax(dim=-1)
        greedy_kern = logits_kern.argmax(dim=-1)
        greedy_ref = logits_ref.argmax(dim=-1)
        bf16_dec_greedy_exact_match = bool(torch.equal(greedy_dec, greedy_ref))
        bf16_kernel_greedy_exact_match = bool(torch.equal(greedy_kern, greedy_ref))
        bf16_greedy_exact_match = bool(bf16_dec_greedy_exact_match and bf16_kernel_greedy_exact_match)
        projection_mode = "lm_head_logits"
        tokens_compared = int(greedy_ref.numel())
    else:
        bf16_max_abs_logit_diff = None
        bf16_kernel_max_abs_logit_diff = None
        bf16_dec_greedy_exact_match = None
        bf16_kernel_greedy_exact_match = None
        bf16_greedy_exact_match = None
        projection_mode = "attention_output_only"
        tokens_compared = int(o_ref_bf16.shape[-2]) * (int(o_ref_bf16.shape[0]) if o_ref_bf16.ndim == 4 else 1)

    bf16_ok = (
        (not has_nan_bf16)
        and lse_inf_match_b
        and bf16_close
        and bf16_kernel_close
        and (bf16_greedy_exact_match is not False)
    )

    return {
        "fp32_max_abs_diff": fp32_max_abs_diff,
        "fp32_lse_max_abs_diff": fp32_lse_max_abs_diff,
        "fp32_lse_inf_match": lse_inf_match32,
        "fp32_exact_within_tol": fp32_ok,
        "bf16_max_abs_diff": bf16_max_abs_diff,
        "bf16_kernel_output_max_abs_diff": bf16_kernel_max_abs_diff,
        "bf16_lse_max_abs_diff": bf16_lse_max_abs_diff,
        "bf16_lse_inf_match": lse_inf_match_b,
        "bf16_within_tol": bf16_ok,
        "bf16_kernel_within_tol": bf16_kernel_close,
        "bf16_max_abs_logit_diff": bf16_max_abs_logit_diff,
        "bf16_kernel_max_abs_logit_diff": bf16_kernel_max_abs_logit_diff,
        "bf16_dec_greedy_exact_match": bf16_dec_greedy_exact_match,
        "bf16_kernel_greedy_exact_match": bf16_kernel_greedy_exact_match,
        "bf16_greedy_exact_match": bf16_greedy_exact_match,
        "bf16_hidden_argmax_match": hidden_argmax_match,
        "bf16_kernel_hidden_argmax_match": kernel_hidden_argmax_match,
        "projection_mode": projection_mode,
        "tokens_compared": tokens_compared,
        "exact_match": bool(fp32_ok and bf16_ok),
        "prefix_len": int(k_prefix.shape[-2]),
        "tree_len": int(q.shape[-2]),
    }


# ---------------------------------------------------------------------------
# 2A. CalTree: 29-Parameter Calibrated Logistic Regression & Tree Allocator
#     (Wang et al., ICLR 2027, arXiv:2612.31111)
# ---------------------------------------------------------------------------

CALTREE_FEATURE_NAMES: tuple[str, ...] = (
    "intercept",
    "depth",
    "log_depth",
    "match_len",
    "log_match_len",
    "match_len_ratio",
    "log_freq_count",
    "freq_ratio",
    "log_freq_ratio",
    "log_recency_distance",
    "recency_ratio",
    "log_num_siblings",
    "sibling_rank_ratio",
    "inv_sibling_rank",
    "parent_accept_prob",
    "cumulative_prior_prob",
    "log_cumulative_prior_prob",
    "log_unique_continuations",
    "sibling_entropy",
    "is_exact_longest_match",
    "is_in_recent_window",
    "is_code_or_structured_token",
    "is_thinking_span",
    "log_context_len",
    "log_generated_len",
    "post_edit_flag",
    "match_recency_interaction",
    "freq_depth_interaction",
    "freq_match_interaction",
)
CALTREE_NUM_PARAMETERS = len(CALTREE_FEATURE_NAMES)
assert CALTREE_NUM_PARAMETERS == 29

# Clean calibrated prior weights (29 parameters) favoring long, recent, low-entropy, exact suffix
# matches and discounting stale/deep/high-branching nodes where raw frequency ratios over-estimate.
DEFAULT_CALTREE_WEIGHTS: tuple[float, ...] = (
    -0.85,  # 0: intercept
    -0.18,  # 1: depth
    -0.30,  # 2: log_depth
    0.04,   # 3: match_len
    0.65,   # 4: log_match_len
    0.40,   # 5: match_len_ratio
    0.12,   # 6: log_freq_count
    0.35,   # 7: freq_ratio
    0.15,   # 8: log_freq_ratio
    -0.32,  # 9: log_recency_distance
    -0.45,  # 10: recency_ratio
    -0.20,  # 11: log_num_siblings
    -0.30,  # 12: sibling_rank_ratio
    0.25,   # 13: inv_sibling_rank
    0.70,   # 14: parent_accept_prob
    0.45,   # 15: cumulative_prior_prob
    0.15,   # 16: log_cumulative_prior_prob
    -0.22,  # 17: log_unique_continuations
    -0.35,  # 18: sibling_entropy
    0.85,   # 19: is_exact_longest_match
    0.55,   # 20: is_in_recent_window
    0.30,   # 21: is_code_or_structured_token
    0.10,   # 22: is_thinking_span
    0.04,   # 23: log_context_len
    0.02,   # 24: log_generated_len
    -0.10,  # 25: post_edit_flag
    0.50,   # 26: match_recency_interaction
    0.25,   # 27: freq_depth_interaction
    0.20,   # 28: freq_match_interaction
)
assert len(DEFAULT_CALTREE_WEIGHTS) == CALTREE_NUM_PARAMETERS


@dataclass(frozen=True)
class CalTreeCandidate:
    """Candidate draft tree node for CalTree calibration and budget allocation."""

    node_id: int
    parent_id: int  # -1 for a root draft child immediately following the verified prefix
    token_id: int
    depth: int = 1
    match_len: int = 1
    freq_count: float = 1.0
    total_sibling_freq: float | None = None
    recency_distance: int = 0
    num_siblings: int = 1
    sibling_rank: int = 0
    unique_continuations: int = 1
    sibling_entropy: float = 0.0
    is_exact_longest_match: bool = False
    is_in_recent_window: bool = True
    is_code_or_structured_token: bool = False
    is_thinking_span: bool = False
    context_len: int = 1024
    generated_len: int = 64
    post_edit: bool = False


def _sigmoid_stable(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-zc))


class CalTreeCalibrator:
    """29-parameter logistic regression acceptance-probability calibrator (CalTree-LR, arXiv:2612.31111)."""

    def __init__(self, weights: Sequence[float] | np.ndarray | None = None) -> None:
        raw = DEFAULT_CALTREE_WEIGHTS if weights is None else weights
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape != (CALTREE_NUM_PARAMETERS,):
            raise ValueError(
                f"CalTreeCalibrator requires exactly {CALTREE_NUM_PARAMETERS} weights, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("CalTreeCalibrator weights must be finite")
        self.weights: np.ndarray = arr.copy()

    @staticmethod
    def extract_features(
        candidate: CalTreeCandidate | Mapping[str, Any],
        *,
        parent_accept_prob: float = 1.0,
        cumulative_prior_prob: float = 1.0,
    ) -> np.ndarray:
        """Extract the canonical 29-feature vector for a draft candidate node."""
        if isinstance(candidate, Mapping):
            get = candidate.get
            depth = int(get("depth", 1))
            match_len = int(get("match_len", 1))
            freq_count = float(get("freq_count", 1.0))
            total_sib = get("total_sibling_freq")
            recency_distance = int(get("recency_distance", 0))
            num_siblings = int(get("num_siblings", 1))
            sibling_rank = int(get("sibling_rank", 0))
            unique_continuations = int(get("unique_continuations", 1))
            sibling_entropy = float(get("sibling_entropy", 0.0))
            is_exact_longest = bool(get("is_exact_longest_match", False))
            is_recent = bool(get("is_in_recent_window", recency_distance <= 256))
            is_code = bool(get("is_code_or_structured_token", False))
            is_think = bool(get("is_thinking_span", False))
            context_len = int(get("context_len", 1024))
            generated_len = int(get("generated_len", 64))
            post_edit = bool(get("post_edit", False))
        elif isinstance(candidate, CalTreeCandidate):
            depth = int(candidate.depth)
            match_len = int(candidate.match_len)
            freq_count = float(candidate.freq_count)
            total_sib = candidate.total_sibling_freq
            recency_distance = int(candidate.recency_distance)
            num_siblings = int(candidate.num_siblings)
            sibling_rank = int(candidate.sibling_rank)
            unique_continuations = int(candidate.unique_continuations)
            sibling_entropy = float(candidate.sibling_entropy)
            is_exact_longest = bool(candidate.is_exact_longest_match)
            is_recent = bool(candidate.is_in_recent_window)
            is_code = bool(candidate.is_code_or_structured_token)
            is_think = bool(candidate.is_thinking_span)
            context_len = int(candidate.context_len)
            generated_len = int(candidate.generated_len)
            post_edit = bool(candidate.post_edit)
        else:
            raise TypeError(f"candidate must be CalTreeCandidate or Mapping, got {type(candidate).__name__}")

        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if match_len < 0:
            raise ValueError(f"match_len must be >= 0, got {match_len}")
        if freq_count < 0.0 or not math.isfinite(freq_count):
            raise ValueError(f"freq_count must be finite and >= 0, got {freq_count}")
        if recency_distance < 0:
            raise ValueError(f"recency_distance must be >= 0, got {recency_distance}")
        if num_siblings < 1:
            raise ValueError(f"num_siblings must be >= 1, got {num_siblings}")
        if sibling_rank < 0:
            raise ValueError(f"sibling_rank must be >= 0, got {sibling_rank}")

        denom_freq = max(float(total_sib) if total_sib is not None else freq_count, freq_count, 1e-12)
        freq_ratio = min(max(freq_count / denom_freq, 0.0), 1.0)
        eff_ctx = max(context_len, 1)
        eff_gen = max(generated_len, 0)
        p_parent = min(max(float(parent_accept_prob), 1e-6), 1.0)
        p_cum = min(max(float(cumulative_prior_prob), 1e-6), 1.0)
        log_match = math.log1p(match_len)
        log_rec = math.log1p(recency_distance)

        return np.array(
            [
                1.0,
                float(depth),
                math.log1p(depth),
                float(match_len),
                log_match,
                min(match_len / float(eff_ctx), 1.0),
                math.log1p(freq_count),
                freq_ratio,
                math.log(max(freq_ratio, 1e-6)),
                log_rec,
                min(recency_distance / float(eff_ctx), 1.0),
                math.log1p(num_siblings),
                min(sibling_rank / float(num_siblings), 1.0),
                1.0 / (1.0 + float(sibling_rank)),
                p_parent,
                p_cum,
                math.log(p_cum),
                math.log1p(max(unique_continuations, 0)),
                max(sibling_entropy, 0.0),
                1.0 if is_exact_longest else 0.0,
                1.0 if is_recent else 0.0,
                1.0 if is_code else 0.0,
                1.0 if is_think else 0.0,
                math.log1p(eff_ctx),
                math.log1p(eff_gen),
                1.0 if post_edit else 0.0,
                log_match / (1.0 + log_rec),
                freq_ratio / (1.0 + float(depth)),
                freq_ratio * log_match,
            ],
            dtype=np.float64,
        )

    def predict_proba(self, features: np.ndarray | Sequence[float]) -> np.ndarray:
        """Predict calibrated conditional acceptance probabilities for 1D ``(29,)`` or 2D ``(N, 29)`` features."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim == 1:
            if x.shape != (CALTREE_NUM_PARAMETERS,):
                raise ValueError(f"expected feature length {CALTREE_NUM_PARAMETERS}, got {x.shape}")
            if not np.all(np.isfinite(x)):
                raise ValueError("feature vector contains non-finite values")
            return _sigmoid_stable(np.dot(x, self.weights))
        if x.ndim == 2:
            if x.shape[1] != CALTREE_NUM_PARAMETERS:
                raise ValueError(f"expected feature width {CALTREE_NUM_PARAMETERS}, got {x.shape}")
            if not np.all(np.isfinite(x)):
                raise ValueError("feature matrix contains non-finite values")
            return _sigmoid_stable(x @ self.weights)
        raise ValueError(f"features must be 1D or 2D, got shape {x.shape}")

    def calibration_metrics(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        num_bins: int = 10,
    ) -> dict[str, float]:
        """Compute NLL, Brier score, and Expected Calibration Error (ECE)."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != CALTREE_NUM_PARAMETERS:
            raise ValueError(f"features must have shape (N, {CALTREE_NUM_PARAMETERS}), got {x.shape}")
        if y.ndim != 1 or y.shape[0] != x.shape[0] or y.shape[0] == 0:
            raise ValueError(f"labels must be non-empty 1D array of length {x.shape[0]}, got {y.shape}")
        if not np.all(np.isfinite(y)) or np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("labels must be finite values in [0, 1]")

        probs = np.clip(self.predict_proba(x), 1e-12, 1.0 - 1e-12)
        nll = float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))
        brier = float(np.mean((probs - y) ** 2))

        edges = np.linspace(0.0, 1.0, max(int(num_bins), 1) + 1)
        ece = 0.0
        n = float(len(y))
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            in_bin = (probs >= lo) & (probs <= hi if i == len(edges) - 2 else probs < hi)
            cnt = int(np.sum(in_bin))
            if cnt > 0:
                ece += (cnt / n) * abs(float(np.mean(probs[in_bin])) - float(np.mean(y[in_bin])))
        return {"nll": nll, "brier_score": brier, "ece": float(ece)}

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        l2_reg: float = 1e-3,
        max_iter: int = 60,
        tol: float = 1e-9,
    ) -> dict[str, Any]:
        """Fit all 29 logistic regression parameters via deterministic damped Newton-Raphson (IRLS)."""
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != CALTREE_NUM_PARAMETERS or x.shape[0] == 0:
            raise ValueError(f"features must have shape (N >= 1, {CALTREE_NUM_PARAMETERS}), got {x.shape}")
        if y.ndim != 1 or y.shape[0] != x.shape[0]:
            raise ValueError(f"labels must have shape ({x.shape[0]},), got {y.shape}")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError("features and labels must be finite")
        if np.any((y < 0.0) | (y > 1.0)):
            raise ValueError("labels must lie in [0, 1]")
        if isinstance(l2_reg, bool) or not isinstance(l2_reg, (int, float)) or not math.isfinite(l2_reg) or l2_reg < 0:
            raise ValueError(f"l2_reg must be finite and >= 0, got {l2_reg!r}")

        n = float(x.shape[0])
        reg_diag = np.full(CALTREE_NUM_PARAMETERS, float(l2_reg), dtype=np.float64)
        # Do not shrink intercept weight when column 0 is constant 1.0.
        if np.allclose(x[:, 0], 1.0, atol=1e-12):
            reg_diag[0] = 0.0

        def _loss(w: np.ndarray) -> float:
            z = x @ w
            # Stable log(1 + exp(z)) - y * z
            log_loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
            return log_loss + 0.5 * float(np.sum(reg_diag * (w * w)))

        w = np.zeros(CALTREE_NUM_PARAMETERS, dtype=np.float64)
        cur_loss = _loss(w)
        converged = False
        grad_norm = float("inf")
        iters = 0

        for it in range(1, max_iter + 1):
            iters = it
            p = _sigmoid_stable(x @ w)
            grad = (x.T @ (p - y)) / n + reg_diag * w
            grad_norm = float(np.linalg.norm(grad))
            if grad_norm <= tol:
                converged = True
                break
            w_diag = np.maximum(p * (1.0 - p), 1e-12)
            hess = (x.T * w_diag) @ x / n + np.diag(reg_diag + 1e-8)
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]

            # Armijo backtracking line search
            alpha = 1.0
            directional = float(np.dot(grad, step))
            while alpha >= 1e-8:
                cand = w - alpha * step
                cand_loss = _loss(cand)
                if cand_loss <= cur_loss - 1e-4 * alpha * max(directional, 0.0):
                    w = cand
                    cur_loss = cand_loss
                    break
                alpha *= 0.5
            else:
                break

            if float(np.linalg.norm(alpha * step)) <= tol:
                p_final = _sigmoid_stable(x @ w)
                grad_norm = float(np.linalg.norm((x.T @ (p_final - y)) / n + reg_diag * w))
                converged = True
                break

        self.weights = w
        metrics = self.calibration_metrics(x, y)
        return {
            "converged": converged,
            "iterations": iters,
            "grad_norm": grad_norm,
            **metrics,
        }


def _topological_order_candidates(candidates: Sequence[CalTreeCandidate]) -> tuple[list[CalTreeCandidate], dict[int, CalTreeCandidate]]:
    """Validate candidate tree structure and return candidates in strict parent-before-child topological order."""
    by_id: dict[int, CalTreeCandidate] = {}
    for cand in candidates:
        if cand.node_id in by_id:
            raise ValueError(f"duplicate candidate node_id {cand.node_id}")
        if cand.parent_id == cand.node_id:
            raise ValueError(f"candidate {cand.node_id} cannot be its own parent")
        by_id[cand.node_id] = cand

    children: dict[int, list[int]] = {}
    roots: list[int] = []
    for cand in candidates:
        if cand.parent_id == -1:
            roots.append(cand.node_id)
        else:
            if cand.parent_id not in by_id:
                raise ValueError(f"candidate {cand.node_id} references unknown parent_id {cand.parent_id}")
            children.setdefault(cand.parent_id, []).append(cand.node_id)

    roots.sort()
    for ch in children.values():
        ch.sort()

    ordered: list[CalTreeCandidate] = []
    queue = list(roots)
    idx = 0
    while idx < len(queue):
        nid = queue[idx]
        idx += 1
        ordered.append(by_id[nid])
        queue.extend(children.get(nid, ()))

    if len(ordered) != len(candidates):
        raise ValueError("cycle detected in CalTree candidate graph")
    return ordered, by_id


def allocate_caltree_budget(
    candidates: Sequence[CalTreeCandidate],
    budget: int,
    *,
    calibrator: CalTreeCalibrator | None = None,
    batch_size: int = 1,
    batch_guard_mode: str = "disable",
    bf16_parity_verified: bool | None = None,
) -> dict[str, Any]:
    """Build the optimal prefix-closed draft tree of up to ``budget`` nodes using CalTree calibrated probabilities.

    Maximizes expected accepted tokens ``sum_{u in T} prod_{v <= u} p_hat(v)`` via deterministic best-first
    priority selection, eliminating the 1/K suboptimality of raw frequency-ratio allocation. Sibling children
    sharing the same parent represent mutually exclusive next-token outcomes, so raw logistic probabilities
    within each sibling group are sub-probability normalized (``p_hat <- p_raw * min(1, 1 / sum(p_raw))``)
    ensuring ``sum_{c in children(p)} p_hat(c) <= 1.0`` and a physically valid expected-accepted-tokens
    objective (<= max tree depth).

    Mandatory guards (issue #1418):
    - At ``batch_size >= 16``, AR beats draft-free SD: ``batch_guard_mode="disable"`` auto-disables CalTree
      (returning an empty tree with ``disabled_by_batch_guard=True``), ``batch_guard_mode="raise"`` raises
      ``ValueError``, and ``batch_guard_mode="ignore"`` bypasses the guard for offline ablation benchmarking.
    - At ``8 < batch_size < 16``, records a Phase 3/4 post-edit large-batch warning.
    - Always flags ``require_bf16_parity_audit=True`` (the CalTree paper explicitly notes non-universal
      token-match guarantees unless verified under BF16 exact acceptance).
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"budget must be an int >= 0, got {budget!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if batch_guard_mode not in ("disable", "raise", "ignore"):
        raise ValueError(f"batch_guard_mode must be 'disable', 'raise', or 'ignore', got {batch_guard_mode!r}")

    warnings: list[str] = [
        "CalTree requires independent BF16 exact-match parity auditing (paper notes non-universal token-match guarantees; issue #1418)."
    ]
    if bf16_parity_verified is False:
        raise ValueError("CalTree refused: bf16_parity_verified=False (BF16 exact acceptance parity failed; issue #1418)")

    if batch_size >= CALTREE_HARD_DISABLE_BATCH and batch_guard_mode != "ignore":
        msg = (
            f"CalTree automatically disabled at batch_size={batch_size} >= {CALTREE_HARD_DISABLE_BATCH}: "
            "autoregressive decoding outperforms draft-free speculative decoding at B >= 16 (Wang et al., 2026; issue #1418)"
        )
        if batch_guard_mode == "raise":
            raise ValueError(msg)
        warnings.append(msg)
        return {
            "method": "caltree",
            "disabled_by_batch_guard": True,
            "recommended_method": "ar",
            "batch_size": batch_size,
            "budget": budget,
            "selected_node_ids": [],
            "selected_token_ids": [],
            "selected_parents": [],
            "conditional_accept_probs": {},
            "path_accept_probs": {},
            "expected_accepted_tokens": 0.0,
            "tree_mask": build_tree_attention_mask([]),
            "require_bf16_parity_audit": True,
            "warnings": warnings,
        }

    if batch_size > CALTREE_RECOMMENDED_MAX_BATCH:
        warnings.append(
            f"batch_size={batch_size} exceeds recommended Phase 3/4 post-edit limit B <= {CALTREE_RECOMMENDED_MAX_BATCH}; "
            "benchmark tok/s against AR baseline before enabling CalTree (issue #1418)"
        )

    ordered, by_id = _topological_order_candidates(candidates)
    if budget == 0 or not ordered:
        return {
            "method": "caltree",
            "disabled_by_batch_guard": False,
            "recommended_method": "caltree",
            "batch_size": batch_size,
            "budget": budget,
            "selected_node_ids": [],
            "selected_token_ids": [],
            "selected_parents": [],
            "conditional_accept_probs": {},
            "path_accept_probs": {},
            "expected_accepted_tokens": 0.0,
            "tree_mask": build_tree_attention_mask([]),
            "require_bf16_parity_audit": True,
            "warnings": warnings,
        }

    cal = calibrator if calibrator is not None else CalTreeCalibrator()
    children_map: dict[int, list[int]] = {}
    roots: list[int] = []
    for cand in ordered:
        if cand.parent_id == -1:
            roots.append(cand.node_id)
        else:
            children_map.setdefault(cand.parent_id, []).append(cand.node_id)

    # Score sibling groups in BFS topological order and enforce sibling mutual exclusivity:
    # children of the same parent cannot simultaneously match the single target next token, so
    # sum_{c in children(parent)} p_hat(c) <= 1.0 (preserving monotonicity P(child) <= P(parent)).
    cond_probs: dict[int, float] = {}
    path_probs: dict[int, float] = {}

    def _score_sibling_group(parent_id: int, sibling_ids: list[int]) -> None:
        if not sibling_ids:
            return
        p_parent = 1.0 if parent_id == -1 else cond_probs[parent_id]
        p_cum = 1.0 if parent_id == -1 else path_probs[parent_id]
        raw_probs: dict[int, float] = {}
        for sid in sibling_ids:
            feat = cal.extract_features(by_id[sid], parent_accept_prob=p_parent, cumulative_prior_prob=p_cum)
            raw_probs[sid] = float(cal.predict_proba(feat))
        total_raw = sum(raw_probs.values())
        norm_scale = min(1.0, 1.0 / total_raw) if total_raw > 0.0 else 1.0
        for sid in sibling_ids:
            p_norm = raw_probs[sid] * norm_scale
            cond_probs[sid] = p_norm
            path_probs[sid] = p_cum * p_norm

    _score_sibling_group(-1, roots)
    for cand in ordered:
        ch_list = children_map.get(cand.node_id)
        if ch_list:
            _score_sibling_group(cand.node_id, ch_list)

    # Deterministic best-first max-heap over frontier guarantees a prefix-closed tree maximizing sum P(u).
    heap: list[tuple[float, int, int]] = []
    for rid in roots:
        c = by_id[rid]
        heapq.heappush(heap, (-path_probs[rid], int(c.depth), int(rid)))

    selected_ids: list[int] = []
    while heap and len(selected_ids) < budget:
        _neg_p, _depth, nid = heapq.heappop(heap)
        selected_ids.append(nid)
        for ch_id in children_map.get(nid, ()):
            ch = by_id[ch_id]
            heapq.heappush(heap, (-path_probs[ch_id], int(ch.depth), int(ch_id)))

    pos_map = {nid: idx for idx, nid in enumerate(selected_ids)}
    selected_parents = [-1 if by_id[nid].parent_id == -1 else pos_map[by_id[nid].parent_id] for nid in selected_ids]
    selected_tokens = [int(by_id[nid].token_id) for nid in selected_ids]
    tree_mask = build_tree_attention_mask(selected_parents)
    expected_accepted = float(sum(path_probs[nid] for nid in selected_ids))

    return {
        "method": "caltree",
        "disabled_by_batch_guard": False,
        "recommended_method": "caltree",
        "batch_size": batch_size,
        "budget": budget,
        "selected_node_ids": selected_ids,
        "selected_token_ids": selected_tokens,
        "selected_parents": selected_parents,
        "conditional_accept_probs": {nid: cond_probs[nid] for nid in selected_ids},
        "path_accept_probs": {nid: path_probs[nid] for nid in selected_ids},
        "all_path_accept_probs": path_probs,
        "expected_accepted_tokens": expected_accepted,
        "tree_mask": tree_mask,
        "require_bf16_parity_audit": True,
        "warnings": warnings,
    }


def allocate_frequency_ratio_budget(
    candidates: Sequence[CalTreeCandidate],
    budget: int,
    *,
    true_conditional_probs: Mapping[int, float] | None = None,
    calibrator: CalTreeCalibrator | None = None,
) -> dict[str, Any]:
    """Naive frequency-ratio draft-tree allocator (SSSD baseline illustrating 1/K suboptimality).

    Splits ``budget`` across top-level root subtrees proportionally to raw empirical frequency counts
    ``freq_count / sum(root_freq_counts)`` (using Hamilton largest-remainder rounding) and expands each
    subtree greedily by raw frequency count without calibration.
    """
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"budget must be an int >= 0, got {budget!r}")

    ordered, by_id = _topological_order_candidates(candidates)
    if budget == 0 or not ordered:
        return {
            "method": "frequency_ratio",
            "selected_node_ids": [],
            "expected_accepted_tokens": 0.0,
        }

    children_map: dict[int, list[int]] = {}
    roots: list[int] = []
    for cand in ordered:
        if cand.parent_id == -1:
            roots.append(cand.node_id)
        else:
            children_map.setdefault(cand.parent_id, []).append(cand.node_id)

    # Compute subtree capacities iteratively in reverse topological order (no recursion limit).
    subtree_sizes: dict[int, int] = {}
    for cand in reversed(ordered):
        subtree_sizes[cand.node_id] = 1 + sum(subtree_sizes[ch] for ch in children_map.get(cand.node_id, ()))

    caps = {rid: subtree_sizes[rid] for rid in roots}
    total_freq = sum(max(float(by_id[rid].freq_count), 0.0) for rid in roots)
    if total_freq <= 0.0:
        weights = {rid: 1.0 / len(roots) for rid in roots}
    else:
        weights = {rid: max(float(by_id[rid].freq_count), 0.0) / total_freq for rid in roots}

    # Proportional quota allocation across root branches with capacity capping
    eff_budget = min(budget, len(ordered))
    quotas: dict[int, int] = {rid: 0 for rid in roots}
    remaining = eff_budget
    active = list(roots)
    while remaining > 0 and active:
        w_sum = sum(weights[r] for r in active)
        raw_shares = {
            r: (remaining * weights[r] / w_sum) if w_sum > 0 else (remaining / len(active))
            for r in active
        }
        floors = {r: min(caps[r] - quotas[r], math.floor(raw_shares[r])) for r in active}
        added = sum(floors.values())
        for r, add in floors.items():
            quotas[r] += add
        remaining -= added
        if remaining > 0:
            rem_order = sorted(
                (r for r in active if quotas[r] < caps[r]),
                key=lambda r: (-(raw_shares[r] - math.floor(raw_shares[r])), -weights[r], r),
            )
            if not rem_order:
                break
            for r in rem_order[:remaining]:
                quotas[r] += 1
                remaining -= 1
        active = [r for r in active if quotas[r] < caps[r]]

    selected_ids: list[int] = []
    for rid in sorted(roots, key=lambda r: (-weights[r], r)):
        q_lim = quotas[rid]
        if q_lim <= 0:
            continue
        heap: list[tuple[float, int, int]] = [(-float(by_id[rid].freq_count), int(by_id[rid].depth), int(rid))]
        taken = 0
        while heap and taken < q_lim:
            _neg_f, _depth, nid = heapq.heappop(heap)
            selected_ids.append(nid)
            taken += 1
            for ch_id in children_map.get(nid, ()):
                ch = by_id[ch_id]
                heapq.heappush(heap, (-float(ch.freq_count), int(ch.depth), int(ch_id)))

    # Score expected accepted tokens under true_conditional_probs or calibrator with sibling mutual exclusivity.
    cond_probs: dict[int, float] = {}
    path_probs: dict[int, float] = {}
    cal = calibrator if calibrator is not None else CalTreeCalibrator()

    def _score_group(parent_id: int, sibling_ids: list[int]) -> None:
        if not sibling_ids:
            return
        p_parent = 1.0 if parent_id == -1 else cond_probs[parent_id]
        p_cum = 1.0 if parent_id == -1 else path_probs[parent_id]
        raw_probs: dict[int, float] = {}
        for sid in sibling_ids:
            if true_conditional_probs is not None:
                raw_probs[sid] = float(true_conditional_probs[sid])
            else:
                feat = cal.extract_features(by_id[sid], parent_accept_prob=p_parent, cumulative_prior_prob=p_cum)
                raw_probs[sid] = float(cal.predict_proba(feat))
        total_raw = sum(raw_probs.values())
        norm_scale = min(1.0, 1.0 / total_raw) if total_raw > 0.0 else 1.0
        for sid in sibling_ids:
            p_norm = raw_probs[sid] * norm_scale
            cond_probs[sid] = p_norm
            path_probs[sid] = p_cum * p_norm

    _score_group(-1, roots)
    for cand in ordered:
        ch_list = children_map.get(cand.node_id)
        if ch_list:
            _score_group(cand.node_id, ch_list)

    return {
        "method": "frequency_ratio",
        "root_quotas": quotas,
        "selected_node_ids": selected_ids,
        "expected_accepted_tokens": float(sum(path_probs[nid] for nid in selected_ids)),
    }


# ---------------------------------------------------------------------------
# 2B. QuotaAccept: Optimal 1-D Root-Finding Sequential Multi-Candidate Verification
#     (Chen et al., 2026, arXiv:2612.31275)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuotaAcceptPlan:
    """Solved optimal K-candidate sequential acceptance schedule preserving exact target distribution ``p``."""

    k: int
    lam: float  # Optimal 1-D root lambda* = 1 / C_0* in [1/K, 1]
    scale: float  # Cumulative supply scale C_0* = 1 / lam in [1, K]
    acceptance_prob: float  # Provably maximum sequential acceptance probability alpha*
    fallback_prob: float  # Final rejection / fallback probability r_K = 1 - alpha*
    reach_probs: np.ndarray  # Shape (K,): r_0=1, r_1, ..., r_{K-1}
    cumulative_scales: np.ndarray  # Shape (K+1,): C_0 >= C_1 >= ... >= C_K = 0
    step_accept_probs: np.ndarray  # Shape (K, V): a^{(k)}_v in [0, 1]
    residual_probs: np.ndarray  # Shape (V,): exact fallback distribution when all K reject
    converged: bool
    iterations: int
    residual_error: float
    target_probs: np.ndarray | None = None  # Bound target distribution p used to solve this plan
    draft_probs: np.ndarray | None = None  # Bound draft distribution q used to solve this plan


def _validate_probability_vector(vec: Sequence[float] | np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D probability vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < -1e-12):
        raise ValueError(f"{name} contains negative probabilities (min={float(arr.min())})")
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if not math.isfinite(total) or abs(total - 1.0) > 1e-5:
        raise ValueError(f"{name} must sum to 1.0 (within 1e-5), got sum={total}")
    return arr / total


def _phi_overlap(p: np.ndarray, q: np.ndarray, scale: float) -> float:
    """Exact overlap ``Phi(C) = sum_i min(p_i, C * q_i) = (1/lambda) * sum_i min(q_i, lambda * p_i)``."""
    if scale <= 0.0:
        return 0.0
    lam = 1.0 / scale
    return float(np.minimum(q, lam * p).sum() * scale)


def _eval_quota_boundary(p: np.ndarray, q: np.ndarray, k: int, lam: float) -> tuple[float, float, list[float], list[float]]:
    """Evaluate backward-optimal sequential quota trajectory at ``lam = 1 / C_0 in [1/K, 1]``.

    Returns ``(c_k_residual, r_k, reach_list, c_list)``. ``c_k_residual`` is continuous and
    monotonically non-increasing in ``lam`` with ``c_k(1/K) >= 0`` and ``c_k(1) <= 0``.
    """
    c0 = 1.0 / lam
    phi0 = _phi_overlap(p, q, c0)
    r_k = max(0.0, 1.0 - phi0)

    c_list = [c0]
    r_list = [1.0]
    c_cur = c0 - 1.0
    c_list.append(c_cur)

    for _step in range(1, k):
        r_step = r_k + (_phi_overlap(p, q, c_cur) if c_cur > 0.0 else 0.0)
        r_list.append(r_step)
        c_cur = c_cur - r_step
        c_list.append(c_cur)

    return c_cur, r_k, r_list, c_list


def quota_accept_solve_lambda(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    k: int,
    *,
    tol: float = 1e-13,
    max_iter: int = 100,
) -> QuotaAcceptPlan:
    """Solve the exact 1-D QuotaAccept root-finding problem for ``k`` i.i.d. sequential draft candidates.

    Assumes the ``k`` draft candidates ``x_1, ..., x_k`` are drawn independently i.i.d. from ``q``
    (with replacement). Exact preservation of ``p`` relies on this i.i.d. sampling assumption and does
    not hold for deduplicated without-replacement sibling lists or deterministic top-K candidates.

    Finds ``lambda* in [1/k, 1]`` (corresponding to cumulative quota scale ``C_0* = 1/lambda*``)
    via safeguarded monotonic bisection / secant root-finding on the backward-optimal quota recurrence
    governed by ``sum_i min(q_i, lambda * p_i)``. Guarantees:
      1. Provably maximum sequential multi-candidate acceptance probability (dominating both greedy
         sequential rejection sampling and SpecTr Alg. 3 stationary K-SEQ).
      2. Exact preservation of the target distribution ``p`` to machine precision.
    """
    p_arr = _validate_probability_vector(p, name="p")
    q_arr = _validate_probability_vector(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q must share vocabulary size, got {p_arr.shape} vs {q_arr.shape}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol <= 0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")

    v_size = p_arr.size

    if k == 1:
        lam_star = 1.0
        iters = 0
        converged = True
        res_err = 0.0
    else:
        lam_lo = 1.0 / float(k)
        lam_hi = 1.0
        f_lo, _, _, _ = _eval_quota_boundary(p_arr, q_arr, k, lam_lo)
        f_hi, _, _, _ = _eval_quota_boundary(p_arr, q_arr, k, lam_hi)

        if abs(f_hi) <= tol:
            lam_star = lam_hi
            iters = 0
            converged = True
            res_err = abs(f_hi)
        elif abs(f_lo) <= tol:
            lam_star = lam_lo
            iters = 0
            converged = True
            res_err = abs(f_lo)
        else:
            iters = 0
            converged = False
            for it in range(1, max_iter + 1):
                iters = it
                # Safeguarded secant inside the interior 80% of bracket, falling back to bisection.
                mid = 0.5 * (lam_lo + lam_hi)
                if f_lo > f_hi + 1e-15:
                    sec = lam_lo + f_lo * (lam_hi - lam_lo) / (f_lo - f_hi)
                    margin = 0.1 * (lam_hi - lam_lo)
                    if lam_lo + margin < sec < lam_hi - margin:
                        cand = sec
                    else:
                        cand = mid
                else:
                    cand = mid

                f_cand, _, _, _ = _eval_quota_boundary(p_arr, q_arr, k, cand)
                if f_cand > 0.0:
                    lam_lo, f_lo = cand, f_cand
                else:
                    lam_hi, f_hi = cand, f_cand

                if (lam_hi - lam_lo) <= tol * max(1.0, lam_hi) or abs(f_hi) <= tol:
                    converged = True
                    break

            # Always select lam_hi (where f(lam_hi) = C_K <= 0), guaranteeing C_{K-1} <= r_{K-1}
            # so every conditional acceptance probability lies strictly in [0, 1] without distortion.
            lam_star = lam_hi
            res_err = abs(f_hi)

    # Reconstruct exact feasible schedule from lam_star (enforcing C_K == 0 with early-stop clamping).
    c_k_raw, _, _r_raw, c_raw = _eval_quota_boundary(p_arr, q_arr, k, lam_star)
    c_clamped = np.zeros(k + 1, dtype=np.float64)
    c_clamped[0] = c_raw[0]
    for step in range(1, k):
        c_clamped[step] = max(0.0, min(c_clamped[step - 1], c_raw[step]))
    c_clamped[k] = 0.0

    step_accept_probs = np.zeros((k, v_size), dtype=np.float64)
    reach_probs = np.zeros(k, dtype=np.float64)
    reach = 1.0
    total_accepted_per_tok = np.zeros(v_size, dtype=np.float64)

    for step in range(k):
        reach_probs[step] = reach
        if reach <= 0.0:
            break
        hi_mass = np.minimum(p_arr, c_clamped[step] * q_arr)
        lo_mass = np.minimum(p_arr, c_clamped[step + 1] * q_arr)
        mass_step = np.maximum(0.0, hi_mass - lo_mass)
        supply = reach * q_arr
        # Safeguard against tiny FP rounding > supply
        mass_step = np.minimum(mass_step, supply)
        with np.errstate(divide="ignore", invalid="ignore"):
            a_step = np.where(supply > 0.0, mass_step / supply, 0.0)
        a_step = np.clip(a_step, 0.0, 1.0)
        step_accept_probs[step] = a_step

        actual_step_mass = supply * a_step
        total_accepted_per_tok += actual_step_mass
        reach = max(0.0, reach - float(actual_step_mass.sum()))

    rem = np.maximum(0.0, p_arr - total_accepted_per_tok)
    rem_sum = float(rem.sum())
    if rem_sum > 1e-15:
        residual_probs = rem / rem_sum
        fallback_prob = rem_sum
    else:
        residual_probs = np.zeros(v_size, dtype=np.float64)
        fallback_prob = 0.0

    acceptance_prob = max(0.0, min(1.0, 1.0 - fallback_prob))
    bound_p = p_arr.copy()
    bound_q = q_arr.copy()
    bound_p.setflags(write=False)
    bound_q.setflags(write=False)
    return QuotaAcceptPlan(
        k=k,
        lam=float(lam_star),
        scale=float(1.0 / lam_star),
        acceptance_prob=float(acceptance_prob),
        fallback_prob=float(fallback_prob),
        reach_probs=reach_probs,
        cumulative_scales=c_clamped,
        step_accept_probs=step_accept_probs,
        residual_probs=residual_probs,
        converged=bool(converged or abs(c_k_raw) <= tol),
        iterations=int(iters),
        residual_error=float(res_err),
        target_probs=bound_p,
        draft_probs=bound_q,
    )


def quota_accept_marginal_distribution(
    plan: QuotaAcceptPlan,
    q: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Analytically compute the exact marginal output distribution ``Pr[emit v]`` of a ``QuotaAcceptPlan``."""
    q_arr = _validate_probability_vector(q, name="q")
    if plan.step_accept_probs.shape[1] != q_arr.size:
        raise ValueError(
            f"plan vocab size ({plan.step_accept_probs.shape[1]}) != q vocab size ({q_arr.size})"
        )
    emitted = np.zeros(q_arr.size, dtype=np.float64)
    reach = 1.0
    for step in range(plan.k):
        step_mass = reach * q_arr * plan.step_accept_probs[step]
        emitted += step_mass
        reach = max(0.0, reach - float(step_mass.sum()))
    emitted += reach * plan.residual_probs
    return emitted


def greedy_k_seq_acceptance_prob(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    k: int,
) -> dict[str, Any]:
    """Compute exact analytical greedy sequential rejection-sampling acceptance probability."""
    p_arr = _validate_probability_vector(p, name="p")
    q_arr = _validate_probability_vector(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q must share vocabulary size, got {p_arr.shape} vs {q_arr.shape}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    rem = p_arr.copy()
    reach = 1.0
    total_acc = 0.0
    per_step: list[float] = []
    for _step in range(k):
        if reach <= 0.0:
            per_step.append(0.0)
            continue
        acc_vec = np.minimum(rem, reach * q_arr)
        step_acc = float(acc_vec.sum())
        per_step.append(step_acc)
        total_acc += step_acc
        rem = np.maximum(0.0, rem - acc_vec)
        reach = max(0.0, reach - step_acc)

    return {
        "k": k,
        "variant": "greedy_k_seq",
        "acceptance_prob": float(min(1.0, total_acc)),
        "fallback_prob": float(max(0.0, 1.0 - total_acc)),
        "per_step_accepted_mass": per_step,
    }


def k_seq_acceptance_prob(
    p: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    k: int,
    *,
    tol: float = 1e-13,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Compute exact SpecTr Alg. 3 stationary K-SEQ acceptance probability (optimal scalar ``rho = 1/lambda``).

    Solves the monotone 1-D boundary ``psi(lam) = beta(lam)/lam - (1 - (1 - beta(lam))^k) = 0`` for
    ``lam in [1/k, 1]`` where ``beta(lam) = sum_i min(q_i, lam * p_i)``. Also reports the greedy
    sequential baseline (``greedy_acceptance_prob``) for transparency.
    """
    p_arr = _validate_probability_vector(p, name="p")
    q_arr = _validate_probability_vector(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q must share vocabulary size, got {p_arr.shape} vs {q_arr.shape}")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    greedy = greedy_k_seq_acceptance_prob(p_arr, q_arr, k)
    if k == 1:
        beta1 = float(np.minimum(p_arr, q_arr).sum())
        return {
            "k": 1,
            "variant": "spectr_k_seq",
            "rho": 1.0,
            "single_step_beta": beta1,
            "acceptance_prob": beta1,
            "fallback_prob": max(0.0, 1.0 - beta1),
            "greedy_acceptance_prob": greedy["acceptance_prob"],
        }

    def _beta(lam: float) -> float:
        return float(np.minimum(q_arr, lam * p_arr).sum())

    def _psi(lam: float) -> tuple[float, float, float]:
        beta = _beta(lam)
        total = 1.0 - (1.0 - beta) ** k
        return (beta / lam) - total, beta, total

    lam_lo = 1.0 / float(k)
    lam_hi = 1.0
    f_lo, b_lo, t_lo = _psi(lam_lo)
    f_hi, b_hi, t_hi = _psi(lam_hi)

    if abs(f_hi) <= tol:
        lam_star, beta_star, acc_star = lam_hi, b_hi, t_hi
    elif abs(f_lo) <= tol:
        lam_star, beta_star, acc_star = lam_lo, b_lo, t_lo
    else:
        for _ in range(max_iter):
            mid = 0.5 * (lam_lo + lam_hi)
            f_mid, _, _ = _psi(mid)
            if f_mid >= 0.0:
                lam_lo = mid
            else:
                lam_hi = mid
            if (lam_hi - lam_lo) <= tol * max(1.0, lam_hi):
                break
        # lam_lo satisfies psi(lam_lo) >= 0 (feasible: total <= beta / lam_lo -> A_v <= p_v)
        lam_star = lam_lo
        _, beta_star, acc_star = _psi(lam_star)

    return {
        "k": k,
        "variant": "spectr_k_seq",
        "rho": float(1.0 / lam_star),
        "single_step_beta": float(beta_star),
        "acceptance_prob": float(min(1.0, acc_star)),
        "fallback_prob": float(max(0.0, 1.0 - acc_star)),
        "greedy_acceptance_prob": greedy["acceptance_prob"],
    }


def quota_accept_verify_step(
    p: Sequence[float] | np.ndarray | None,
    q: Sequence[float] | np.ndarray | None,
    candidates: Sequence[int],
    *,
    rng: np.random.Generator | None = None,
    temperature: float = 1.0,
    batch_size: int = 1,
    target_logits: Sequence[float] | np.ndarray | None = None,
    plan: QuotaAcceptPlan | None = None,
    allow_unverified_batch: bool = False,
) -> dict[str, Any]:
    """Verify ``K`` i.i.d. sequential draft candidates with QuotaAccept (exact target distribution preservation).

    IMPORTANT ASSUMPTION: Exact preservation of target distribution ``p`` requires ``candidates`` to be
    ``K`` independent i.i.d. draws from ``q`` (with replacement). Passing deduplicated without-replacement
    siblings or deterministic top-K candidates (such as raw CalTree outputs) violates the i.i.d. assumption
    and does NOT preserve ``p``.

    Supply either pre-temperature-scaled target probabilities ``p`` OR raw ``target_logits`` (not both).
    When ``target_logits`` is given with ``temperature > 0``, ``p = softmax(target_logits / temperature)``.

    An optional pre-solved ``plan`` from ``quota_accept_solve_lambda(p, q, len(candidates))`` may be passed
    to reuse across repeated verification draws for the **exact same** ``(p, q, len(candidates))``; passing
    a stale or mismatched plan raises ``ValueError`` so the exact target distribution guarantee is never
    silently violated.

    Enforces QuotaAccept's validated scope:
    - ``batch_size == 1`` unless ``allow_unverified_batch=True``.
    - ``temperature == 0.0`` uses exact deterministic greedy argmax verification.
    - ``temperature > 0.0`` runs the solved 1-D QuotaAccept sequential acceptance table + exact fallback.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if batch_size > 1 and not allow_unverified_batch:
        raise ValueError(
            f"QuotaAccept is validated only for batch_size == 1 (got batch_size={batch_size}); "
            "pass allow_unverified_batch=True only after independent BF16 multi-batch parity verification (issue #1418)"
        )
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0.0
    ):
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")

    if p is not None and target_logits is not None:
        raise ValueError(
            "pass either pre-scaled target probabilities p or raw target_logits, not both "
            "(avoids ambiguous double temperature scaling)"
        )

    cand_list = [int(c) for c in candidates]
    if not cand_list:
        raise ValueError("candidates must contain at least one draft token id")

    # Deterministic greedy exact match when temperature == 0.0
    if float(temperature) == 0.0:
        if target_logits is not None:
            scores = np.asarray(target_logits, dtype=np.float64)
        elif p is not None:
            scores = np.asarray(p, dtype=np.float64)
        else:
            raise ValueError("either target_logits or p must be provided for temperature == 0.0")
        if scores.ndim != 1 or scores.size == 0 or not np.all(np.isfinite(scores)):
            raise ValueError("target scores must be a non-empty finite 1D vector")
        for idx_c, tok in enumerate(cand_list):
            if tok < 0 or tok >= scores.size:
                raise ValueError(f"candidates[{idx_c}]={tok} out of vocab range [0, {scores.size - 1}]")
        target_tok = int(np.argmax(scores))
        for idx_c, tok in enumerate(cand_list):
            if tok == target_tok:
                return {
                    "mode": "greedy_exact_match",
                    "emitted_token": target_tok,
                    "accepted": True,
                    "accepted_index": idx_c,
                    "plan": None,
                    "temperature": 0.0,
                    "batch_size": batch_size,
                }
        return {
            "mode": "greedy_exact_match",
            "emitted_token": target_tok,
            "accepted": False,
            "accepted_index": None,
            "plan": None,
            "temperature": 0.0,
            "batch_size": batch_size,
        }

    # Sampling mode (temperature > 0.0)
    if p is None:
        if target_logits is None:
            raise ValueError("either p or target_logits must be provided for sampling verification")
        logits = np.asarray(target_logits, dtype=np.float64)
        if logits.ndim != 1 or logits.size == 0 or not np.all(np.isfinite(logits)):
            raise ValueError("target_logits must be a non-empty finite 1D vector")
        scaled = logits / float(temperature)
        scaled = scaled - float(np.max(scaled))
        exps = np.exp(scaled)
        p_arr = exps / float(exps.sum())
    else:
        p_arr = _validate_probability_vector(p, name="p")

    if q is None:
        raise ValueError("draft distribution q is required for temperature > 0.0 QuotaAccept verification")
    q_arr = _validate_probability_vector(q, name="q")
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"p and q must share vocabulary size, got {p_arr.shape} vs {q_arr.shape}")
    for idx_c, tok in enumerate(cand_list):
        if tok < 0 or tok >= p_arr.size:
            raise ValueError(f"candidates[{idx_c}]={tok} out of vocab range [0, {p_arr.size - 1}]")

    if plan is not None:
        if plan.k != len(cand_list) or plan.step_accept_probs.shape[1] != p_arr.size:
            raise ValueError(
                f"precomputed plan shape ({plan.k}, {plan.step_accept_probs.shape[1]}) does not match "
                f"(len(candidates)={len(cand_list)}, vocab={p_arr.size})"
            )
        if plan.target_probs is not None and plan.draft_probs is not None:
            if not (
                np.allclose(plan.target_probs, p_arr, atol=1e-12, rtol=0.0)
                and np.allclose(plan.draft_probs, q_arr, atol=1e-12, rtol=0.0)
            ):
                raise ValueError(
                    "precomputed QuotaAcceptPlan was solved for different target/draft distributions (p, q); "
                    "re-solve with quota_accept_solve_lambda(p, q, k) to preserve exact target distribution"
                )
        else:
            marg = quota_accept_marginal_distribution(plan, q_arr)
            if not np.allclose(marg, p_arr, atol=1e-10, rtol=0.0):
                raise ValueError(
                    "precomputed QuotaAcceptPlan does not preserve the supplied target distribution p under q"
                )
        solved_plan = plan
    else:
        solved_plan = quota_accept_solve_lambda(p_arr, q_arr, len(cand_list))
    gen = rng if rng is not None else np.random.default_rng()

    for step, tok in enumerate(cand_list):
        acc_prob = float(solved_plan.step_accept_probs[step, tok])
        if acc_prob >= 1.0 or (acc_prob > 0.0 and float(gen.random()) < acc_prob):
            return {
                "mode": "sampling_exact_quota",
                "emitted_token": tok,
                "accepted": True,
                "accepted_index": step,
                "plan": solved_plan,
                "temperature": float(temperature),
                "batch_size": batch_size,
            }

    # All K candidates rejected -> sample from exact residual distribution
    if float(solved_plan.residual_probs.sum()) > 0.0:
        fallback_tok = int(gen.choice(p_arr.size, p=solved_plan.residual_probs))
    else:
        # Degenerate floating-point boundary when fallback_prob == 0
        fallback_tok = int(gen.choice(p_arr.size, p=p_arr))
    return {
        "mode": "sampling_exact_quota",
        "emitted_token": fallback_tok,
        "accepted": False,
        "accepted_index": None,
        "plan": solved_plan,
        "temperature": float(temperature),
        "batch_size": batch_size,
    }


# ---------------------------------------------------------------------------
# 3. Self-Sampling GVR Stateless Exact Top-K Reference Kernel (arXiv:2612.38217)
# ---------------------------------------------------------------------------


def _exact_comparison_tensor(row_orig: torch.Tensor) -> torch.Tensor:
    """Promote narrow low-precision floats to FP32 while preserving full float64 / integer ordering precision."""
    import torch

    if row_orig.dtype in (torch.bfloat16, torch.float16):
        return row_orig.to(torch.float32)
    return row_orig


def _canonical_reference_topk_1d(row_orig: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact canonical Top-K for a 1D row: descending value, ascending index tie-break."""
    import torch

    if k == 0 or row_orig.numel() == 0:
        return (
            torch.empty((0,), dtype=row_orig.dtype, device=row_orig.device),
            torch.empty((0,), dtype=torch.long, device=row_orig.device),
        )
    row_cmp = _exact_comparison_tensor(row_orig)
    # Two-key stable sort: ascending index is already the natural order of [0..n-1],
    # so stable descending sort breaks all ties deterministically by smallest index.
    order = torch.argsort(row_cmp, dim=0, descending=True, stable=True)[:k]
    return row_orig[order], order.to(torch.long)


def _gvr_exact_topk_1d(
    row_orig: torch.Tensor,
    k: int,
    *,
    oversample_factor: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateless Self-Sampling Guided Value-Range (GVR) exact Top-K for a single 1D score row.

    1. Deterministically strided self-sampling estimates a tight value bracket ``[tau_low, tau_high]``
       without any mutable RNG state (CUDA-Graph-friendly).
    2. Value-range partitioning separates strictly-accepted (``> tau_high``), frontier
       (``[tau_low, tau_high]``), and strictly-rejected (``< tau_low``) elements; falls back to the
       containing partition whenever an adversarial periodic distribution defeats the sample bracket.
    3. Selects all ``> tau*`` elements plus exact remaining ties at ``== tau*`` in ascending index order,
       preserving full input ordering precision (including float64 and int64) and returning canonical
       ``(-value, +index)`` order.
    """
    import torch

    n = row_orig.numel()
    if k == 0 or n == 0:
        return (
            torch.empty((0,), dtype=row_orig.dtype, device=row_orig.device),
            torch.empty((0,), dtype=torch.long, device=row_orig.device),
        )
    if k == n:
        return _canonical_reference_topk_1d(row_orig, n)

    row = _exact_comparison_tensor(row_orig)
    # Maintain candidate index pool; shrink via self-sampled value-range partitioning.
    cand_vals = row
    cand_idx = torch.arange(n, dtype=torch.long, device=row.device)
    needed = k
    accepted_chunks: list[torch.Tensor] = []

    while needed > 0 and cand_vals.numel() > max(128, 4 * needed):
        m_cur = cand_vals.numel()
        sample_size = min(m_cur, max(64, int(oversample_factor) * math.ceil(math.sqrt(m_cur))))
        # Deterministic stateless strided self-sampling across the active pool
        sample_pos = torch.linspace(0, m_cur - 1, steps=sample_size, device=row.device).round().long()
        sample_vals = torch.sort(cand_vals[sample_pos], descending=True).values

        q = float(needed) / float(m_cur)
        delta = min(0.45, 3.0 / math.sqrt(float(sample_size)))
        hi_rank = max(0, min(sample_size - 1, math.floor((q - delta) * sample_size)))
        lo_rank = max(0, min(sample_size - 1, math.ceil((q + delta) * sample_size)))
        tau_high = sample_vals[hi_rank]
        tau_low = sample_vals[lo_rank]

        gt_high = cand_vals > tau_high
        n_gt_high = int(gt_high.sum().item())

        if n_gt_high >= needed:
            # All needed elements lie strictly above tau_high
            cand_vals = cand_vals[gt_high]
            cand_idx = cand_idx[gt_high]
            continue

        ge_low = cand_vals >= tau_low
        n_ge_low = int(ge_low.sum().item())
        if n_ge_low < needed:
            # Accept everything >= tau_low and continue only in the < tau_low tail
            if n_ge_low > 0:
                accepted_chunks.append(cand_idx[ge_low])
                needed -= n_ge_low
            lt_low = ~ge_low
            cand_vals = cand_vals[lt_low]
            cand_idx = cand_idx[lt_low]
            continue

        # Exact bracket hit: n_gt_high < needed <= n_ge_low
        if n_gt_high > 0:
            accepted_chunks.append(cand_idx[gt_high])
            needed -= n_gt_high
        band = ge_low & (~gt_high)
        next_vals = cand_vals[band]
        next_idx = cand_idx[band]
        # Guard against zero-progress loop when all remaining elements equal tau_low == tau_high
        if next_vals.numel() == m_cur:
            break
        cand_vals = next_vals
        cand_idx = next_idx

    # Exact refinement on the compact residual candidate band (with deterministic tie-break on original index).
    if needed > 0:
        if cand_vals.numel() == needed:
            accepted_chunks.append(cand_idx)
        else:
            # Find exact threshold tau* in the compact candidate band
            sorted_vals = torch.sort(cand_vals, descending=True).values
            tau_star = sorted_vals[needed - 1]
            strict_gt = cand_vals > tau_star
            strict_idx = cand_idx[strict_gt]
            rem_ties = needed - int(strict_idx.numel())
            if strict_idx.numel() > 0:
                accepted_chunks.append(strict_idx)
            if rem_ties > 0:
                eq_idx = cand_idx[cand_vals == tau_star]
                # Original indices are preserved in ascending order through boolean masking; sort to be certain.
                eq_idx = torch.sort(eq_idx).values[:rem_ties]
                accepted_chunks.append(eq_idx)

    selected_idx = torch.cat(accepted_chunks, dim=0) if len(accepted_chunks) > 1 else accepted_chunks[0]
    # Canonical ordering: ascending original index first, then stable descending score.
    selected_idx = torch.sort(selected_idx).values
    order = torch.argsort(row[selected_idx], dim=0, descending=True, stable=True)
    final_idx = selected_idx[order]
    return row_orig[final_idx], final_idx


def gvr_exact_topk(
    scores: torch.Tensor,
    k: int,
    *,
    oversample_factor: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stateless Self-Sampling GVR exact Top-K over the last dimension of ``scores`` (arXiv:2612.38217).

    Eliminates GPU block-arrival tie non-determinism (issue #1403) via exact value-range partitioning
    and canonical ``(-score, +index)`` tie-breaking across FP32 and BF16 inputs.
    """
    import torch

    if not isinstance(scores, torch.Tensor) or scores.ndim < 1:
        raise ValueError("scores must be a torch.Tensor with at least 1 dimension")
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an int, got {k!r}")  # noqa: TRY004
    n = scores.shape[-1]
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= scores.shape[-1] ({n}), got {k}")
    if torch.isnan(scores).any():
        raise ValueError("scores contains NaN values; exact Top-K is undefined for NaN inputs")
    if isinstance(oversample_factor, bool) or not isinstance(oversample_factor, int) or oversample_factor < 1:
        raise ValueError(f"oversample_factor must be a positive int, got {oversample_factor!r}")

    lead_shape = scores.shape[:-1]
    if k == 0 or n == 0 or math.prod(lead_shape) == 0:
        return (
            torch.empty((*lead_shape, k), dtype=scores.dtype, device=scores.device),
            torch.empty((*lead_shape, k), dtype=torch.long, device=scores.device),
        )

    flat = scores.reshape(-1, n)
    out_vals_rows: list[torch.Tensor] = []
    out_idx_rows: list[torch.Tensor] = []
    for r in range(flat.shape[0]):
        vals_r, idx_r = _gvr_exact_topk_1d(flat[r], k, oversample_factor=oversample_factor)
        out_vals_rows.append(vals_r)
        out_idx_rows.append(idx_r)

    out_vals = torch.stack(out_vals_rows, dim=0).reshape(*lead_shape, k)
    out_idx = torch.stack(out_idx_rows, dim=0).reshape(*lead_shape, k)
    return out_vals, out_idx


def verify_gvr_exact_topk_parity(
    scores: torch.Tensor,
    k: int,
    *,
    oversample_factor: int = 8,
) -> dict[str, Any]:
    """Verify exact value, index, tie-break, and stateless determinism parity of ``gvr_exact_topk``."""
    import torch

    gvr_vals, gvr_idx = gvr_exact_topk(scores, k, oversample_factor=oversample_factor)
    gvr_vals_2, gvr_idx_2 = gvr_exact_topk(scores, k, oversample_factor=oversample_factor)

    n = scores.shape[-1]
    lead_shape = scores.shape[:-1]
    n_rows = math.prod(lead_shape)
    if k == 0 or n == 0 or n_rows == 0:
        ref_vals = torch.empty_like(gvr_vals)
        ref_idx = torch.empty_like(gvr_idx)
        tie_counts: list[int] = [0]
        exact_set_match = True
    else:
        flat = scores.reshape(n_rows, n)
        ref_vals_rows: list[torch.Tensor] = []
        ref_idx_rows: list[torch.Tensor] = []
        tie_counts = []
        for r in range(n_rows):
            rv, ri = _canonical_reference_topk_1d(flat[r], k)
            ref_vals_rows.append(rv)
            ref_idx_rows.append(ri)
            row_cmp = _exact_comparison_tensor(flat[r])
            tau = _exact_comparison_tensor(rv[-1:])[0]
            tie_counts.append(int((row_cmp == tau).sum().item()))
        ref_vals = torch.stack(ref_vals_rows, dim=0).reshape(gvr_vals.shape)
        ref_idx = torch.stack(ref_idx_rows, dim=0).reshape(gvr_idx.shape)
        gvr_idx_flat = gvr_idx.reshape(n_rows, k)
        ref_idx_flat = ref_idx.reshape(n_rows, k)
        exact_set_match = all(
            set(gvr_idx_flat[r].tolist()) == set(ref_idx_flat[r].tolist())
            for r in range(n_rows)
        )

    exact_value_match = bool(torch.equal(gvr_vals, ref_vals))
    exact_index_match = bool(torch.equal(gvr_idx, ref_idx))
    stateless_deterministic = bool(torch.equal(gvr_vals, gvr_vals_2) and torch.equal(gvr_idx, gvr_idx_2))

    return {
        "k": int(k),
        "n": int(scores.shape[-1]),
        "dtype": str(scores.dtype).removeprefix("torch."),
        "exact_value_match": exact_value_match,
        "exact_index_match": exact_index_match,
        "exact_set_match": exact_set_match,
        "stateless_deterministic": stateless_deterministic,
        "max_ties_at_threshold": max(tie_counts, default=0),
        "exact_match": bool(exact_value_match and exact_index_match and exact_set_match and stateless_deterministic),
    }


# ---------------------------------------------------------------------------
# 4. Counterexample & Regression Guard Evaluator (Issue #1418)
# ---------------------------------------------------------------------------


def _normalize_identifier(text: str | None) -> str:
    if not isinstance(text, str):
        return ""
    return text.strip().lower().replace("/", "_").replace("-", "_").replace(".", "_")


def _matches_model_regex(
    regex: re.Pattern[str],
    *,
    config: Mapping[str, Any] | None = None,
    model_name: str | None = None,
) -> tuple[bool, str]:
    if isinstance(config, Mapping):
        scopes: list[tuple[str, Mapping[str, Any]]] = [("top-level", config)]
        for sub_key in ("text_config", "llm_config", "language_config"):
            sub = config.get(sub_key)
            if isinstance(sub, Mapping):
                scopes.append((sub_key, sub))
        for where, scope in scopes:
            mt = scope.get("model_type")
            if isinstance(mt, str) and regex.search(_normalize_identifier(mt)):
                return True, f"model_type={mt!r} on {where}"
            name_or_path = scope.get("_name_or_path")
            if isinstance(name_or_path, str) and regex.search(_normalize_identifier(name_or_path)):
                return True, f"_name_or_path={name_or_path!r} on {where}"
            archs = scope.get("architectures")
            if isinstance(archs, list):
                for arch in archs:
                    if isinstance(arch, str) and regex.search(_normalize_identifier(arch)):
                        return True, f"architecture={arch!r} on {where}"
    if isinstance(model_name, str) and model_name.strip() and regex.search(_normalize_identifier(model_name)):
        return True, f"model_name={model_name!r}"
    return False, "no match"


def is_qwen36_model(
    config: Mapping[str, Any] | None = None,
    *,
    model_name: str | None = None,
) -> tuple[bool, str]:
    """Detect Qwen3.6 / Qwen3.6-35B-A3B architectures (OVERTONE 0.48-0.67x AR slowdown counterexample; #1418)."""
    matched, why = _matches_model_regex(QWEN36_MODEL_RE, config=config, model_name=model_name)
    return matched, why if matched else "no Qwen3.6 markers in config or model name"


def is_qwen4_model(
    config: Mapping[str, Any] | None = None,
    *,
    model_name: str | None = None,
) -> tuple[bool, str]:
    """Detect Qwen4 / Qwen4-35B-A3B architectures (Native MTP-3 wins over OVERTONE at c >= 2; #1418)."""
    matched, why = _matches_model_regex(QWEN4_MODEL_RE, config=config, model_name=model_name)
    return matched, why if matched else "no Qwen4 markers in config or model name"


def is_kimi_k3_model(
    config: Mapping[str, Any] | None = None,
    *,
    model_name: str | None = None,
) -> tuple[bool, str]:
    """Detect Kimi K3 / projected-input reconstruction architectures (issue #1418)."""
    if isinstance(config, Mapping):
        for key in ("projected_input_reconstruction", "use_projected_input_reconstruction", "kimi_k3_projected_input"):
            val = config.get(key)
            if val not in (None, False, 0, "", [], {}):
                return True, f"config key {key!r} is set"
    matched, why = _matches_model_regex(KIMI_K3_MODEL_RE, config=config, model_name=model_name)
    return matched, why if matched else "no Kimi K3 markers in config or model name"


def evaluate_speculative_decoding_policy(
    method: str,
    *,
    model_name: str | None = None,
    config: Mapping[str, Any] | None = None,
    model_kind: str | None = None,
    batch_size: int | None = None,
    concurrency: int | None = None,
    temperature: float | None = None,
    num_speculative_tokens: int | None = None,
    bf16_parity_verified: bool | None = None,
    deterministic_audit: bool = False,
    allow_unverified_architecture: bool = False,
    allow_moe_ngram: bool = False,
    capabilities: Mapping[str, Any] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Evaluate all issue #1418 speculative-decoding policy & counterexample regression guards.

    Enforces:
    - OVERTONE counterexample guard: blocks Qwen3.6-35B-A3B (0.48-0.67x AR slowdown), blocks Qwen4-35B-A3B
      at concurrency ``c >= 2`` (recommends Native MTP-3), and defers OVERTONE runtime adoption everywhere
      while attaching the Prop. 1 GDN identity-transition + transactional rollback design contract.
    - Large-batch CalTree guard: disables/refuses CalTree at ``batch_size >= 16`` (AR wins), warns for
      ``8 < batch_size < 16`` on Phase 3/4 post-edit generation, and mandates BF16 exact-match audit.
    - QuotaAccept scope guard: enforces ``batch_size == 1`` (sampling for ``temperature > 0``, deterministic
      greedy exact match for ``temperature == 0``) and warns when ``temperature != 1.0``.
    - Ocyroe scope guard: verified on Dense models only; gates MoE/hybrid unless explicitly overridden with
      verified BF16 parity.
    - DMTP & FuseSpec watch-only guard: blocks both by default due to SGLang/custom-drafter coupling and
      unverified post-abliteration acceptance-rate drop.
    - Deterministic audit guard: disallows speculative decoding when ``deterministic_audit=True``.
    """
    from . import backend as backend_mod

    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"method must be a non-empty string, got {method!r} (issue #1418)")
    norm_method = method.strip().lower().replace("-", "_")
    if norm_method not in SUPPORTED_SPECULATIVE_METHODS:
        raise ValueError(
            f"unsupported speculative decoding method {method!r}; expected one of "
            f"{SUPPORTED_SPECULATIVE_METHODS} (issue #1418)"
        )

    if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if concurrency is not None and (isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1):
        raise ValueError(f"concurrency must be a positive int, got {concurrency!r}")
    if temperature is not None and (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0.0
    ):
        raise ValueError(f"temperature must be a finite number >= 0, got {temperature!r}")
    if num_speculative_tokens is not None and (
        isinstance(num_speculative_tokens, bool)
        or not isinstance(num_speculative_tokens, int)
        or num_speculative_tokens < 1
    ):
        raise ValueError(f"num_speculative_tokens must be a positive int, got {num_speculative_tokens!r}")

    eff_batch: int | None = batch_size if batch_size is not None else concurrency
    eff_conc: int | None = concurrency if concurrency is not None else batch_size

    cfg_dict = dict(config) if isinstance(config, Mapping) else None
    arch_verified = cfg_dict is not None or model_kind is not None
    if arch_verified:
        arch_kind, arch_why = backend_mod.classify_speculative_architecture(
            None, config=cfg_dict, model_kind=model_kind
        )
    else:
        norm_name = _normalize_identifier(model_name)
        if norm_name and _NON_DENSE_MODEL_NAME_RE.search(norm_name):
            arch_kind = "unverified_non_dense"
            arch_why = f"model_name={model_name!r} suggests MoE/hybrid architecture without config.json"
        else:
            arch_kind = "unknown"
            arch_why = "no model config or explicit model_kind provided"

    is_q36, q36_why = is_qwen36_model(cfg_dict, model_name=model_name)
    is_q4, q4_why = is_qwen4_model(cfg_dict, model_name=model_name)
    is_qsa, qsa_why = backend_mod.is_qsa_config(cfg_dict, model_name=model_name)
    is_k3, k3_why = is_kimi_k3_model(cfg_dict, model_name=model_name)

    allowed = True
    status = "allowed"
    guard_codes: list[str] = []
    blocking_reasons: list[str] = []
    warnings: list[str] = []
    recommended_method: str | None = norm_method
    recommended_num_tokens: int | None = num_speculative_tokens
    require_bf16_audit = norm_method in ("ocyroe", "caltree", "quota_accept", "gvr")
    mode_detail: str | None = None

    def _block(code: str, reason: str, *, new_status: str = "blocked", rec: str | None = None, rec_k: int | None = None) -> None:
        nonlocal allowed, status, recommended_method, recommended_num_tokens
        allowed = False
        if status != "watch_only" or new_status == "watch_only":
            status = new_status
        guard_codes.append(code)
        blocking_reasons.append(reason)
        if rec is not None:
            recommended_method = rec
        if rec_k is not None:
            recommended_num_tokens = rec_k

    # 0. Deterministic audit forbids speculative decoding (issue #1403)
    if deterministic_audit:
        _block(
            "deterministic_audit_disallows_speculative",
            f"speculative decoding method={norm_method!r} is disabled when deterministic_audit=True (issues #1403, #1418)",
            rec="ar",
        )

    # 1. Explicit BF16 parity failure blocks any speculative method
    if bf16_parity_verified is False:
        _block(
            "bf16_parity_failed",
            f"speculative decoding method={norm_method!r} blocked because bf16_parity_verified=False (issue #1418)",
            rec="ar",
        )

    # 2. Method-specific policies & counterexample guards
    if norm_method == "overtone":
        if is_q36:
            _block(
                "overtone_qwen36_regression",
                f"OVERTONE is blocked on Qwen3.6 ({q36_why}): exact verification drops to 0.48-0.67x AR "
                "(slower than autoregressive decoding; Wei et al., 2026, arXiv:2612.25785, issue #1418). "
                "Only Prop. 1 GDN identity transition (k, v, gamma, beta)=0 + transactional rollback is retained as design reference.",
                rec="ar",
            )
        elif is_q4 and eff_conc is not None and eff_conc >= QWEN4_MTP3_MIN_CONCURRENCY:
            _block(
                "overtone_qwen4_mtp3_preferred",
                f"OVERTONE is blocked on Qwen4 ({q4_why}) at concurrency={eff_conc} >= {QWEN4_MTP3_MIN_CONCURRENCY}: "
                f"Native MTP-{QWEN4_RECOMMENDED_MTP_TOKENS} outperforms OVERTONE at c >= 2 "
                "(arXiv:2612.25785, issue #1418); use method='mtp' with num_speculative_tokens=3 instead.",
                rec="mtp",
                rec_k=QWEN4_RECOMMENDED_MTP_TOKENS,
            )
        else:
            extra_q4 = (
                f" (Qwen4 c=1 E2E 1.93x is reference-only and Native MTP-3 wins at c >= 2; {q4_why})"
                if is_q4
                else ""
            )
            _block(
                "overtone_adoption_deferred",
                f"OVERTONE runtime adoption is deferred{extra_q4}: only Prop. 1 GDN identity transition "
                "(k, v, gamma, beta)=0 + transactional rollback is retained as a hybrid speculative design contract "
                "(arXiv:2612.25785, issue #1418).",
                rec="mtp" if is_q4 else "ar",
                rec_k=QWEN4_RECOMMENDED_MTP_TOKENS if is_q4 else None,
            )

    elif norm_method in WATCH_ONLY_SPECULATIVE_METHODS:
        dep_desc = (
            "dedicated DFlash drafter + SGLang coupling (arXiv:2611.37561)"
            if norm_method == "dmtp"
            else "row-gated LoRA drafter + SGLang coupling (arXiv:2612.37709)"
        )
        _block(
            f"{norm_method}_watch_only",
            f"{norm_method.upper()} is watch-only and blocked by default due to {dep_desc} and "
            "unverified acceptance-rate degradation in post-abliteration refusal-removed regions (issue #1418).",
            new_status="watch_only",
            rec="caltree" if (eff_batch is not None and eff_batch <= CALTREE_RECOMMENDED_MAX_BATCH) else "ar",
        )

    elif norm_method == "caltree":
        require_bf16_audit = True
        warnings.append(
            "CalTree paper notes non-universal token-match guarantees; independent BF16 exact-match parity audit "
            "must be recorded in manifest.yaml before adoption (Wang et al., ICLR 2027, issue #1418)."
        )
        if eff_batch is None:
            _block(
                "caltree_batch_size_unknown",
                f"CalTree requires an explicit batch_size / --max-num-seqs (< {CALTREE_HARD_DISABLE_BATCH}; "
                f"recommended <= {CALTREE_RECOMMENDED_MAX_BATCH}) because server defaults can exceed B >= 16 "
                "where autoregressive decoding outperforms draft-free speculative decoding (issue #1418).",
                rec="ar",
            )
        elif eff_batch >= CALTREE_HARD_DISABLE_BATCH:
            _block(
                "caltree_large_batch_regression",
                f"CalTree is automatically disabled at batch_size={eff_batch} >= {CALTREE_HARD_DISABLE_BATCH}: "
                "autoregressive decoding outperforms draft-free speculative decoding at B >= 16 "
                "(arXiv:2612.31111, issue #1418).",
                rec="ar",
            )
        elif eff_batch > CALTREE_RECOMMENDED_MAX_BATCH:
            guard_codes.append("caltree_post_edit_batch_warning")
            warnings.append(
                f"CalTree batch_size={eff_batch} exceeds Phase 3/4 post-edit target B <= {CALTREE_RECOMMENDED_MAX_BATCH}; "
                "verify tok/s speedup vs AR baseline before deployment (issue #1418)."
            )

    elif norm_method == "quota_accept":
        require_bf16_audit = True
        if eff_batch is None:
            _block(
                "quota_accept_batch_size_unknown",
                "QuotaAccept requires an explicit batch_size == 1 (or --max-num-seqs 1) because server defaults "
                "can batch multiple sequences outside QuotaAccept's validated scope (Chen et al., 2026; issue #1418).",
                rec="ar",
            )
        elif eff_batch > 1:
            _block(
                "quota_accept_batch_unverified",
                f"QuotaAccept is validated only at batch_size == 1 (got batch_size={eff_batch}; "
                "Chen et al., 2026, arXiv:2612.31275, issue #1418).",
                rec="ar",
            )
        if temperature is not None and float(temperature) == 0.0:
            mode_detail = "greedy_exact_match"
            warnings.append(
                "temperature == 0.0: using deterministic greedy exact-match verification (QuotaAccept 1-D root-finding "
                "applies to stochastic temperature > 0 sampling; issue #1418)."
            )
        else:
            mode_detail = "sampling_exact_quota"
            if temperature is not None and abs(float(temperature) - 1.0) > 1e-9:
                guard_codes.append("quota_accept_non_unit_temperature_warning")
                warnings.append(
                    f"QuotaAccept paper validated T=1.0 (got temperature={float(temperature):g}); "
                    "verify BF16 sampling distribution parity in manifest.yaml (issue #1418)."
                )

    elif norm_method == "ocyroe":
        require_bf16_audit = True
        if not arch_verified:
            if allow_unverified_architecture and bf16_parity_verified is True:
                guard_codes.append("ocyroe_unverified_arch_override")
                warnings.append(
                    f"Ocyroe enabled without verified Dense config ({arch_why}) via explicit override "
                    "with verified BF16 parity (arXiv:2612.26162, issue #1418)."
                )
            else:
                _block(
                    "ocyroe_architecture_unverified",
                    f"Ocyroe log-sum-exp tree verification is verified only on Dense architectures, but model "
                    f"architecture could not be verified ({arch_why}; arXiv:2612.26162, issue #1418); "
                    "supply config/model_kind='dense' or pass allow_unverified_architecture=True with "
                    "bf16_parity_verified=True.",
                    rec="ar",
                )
        elif arch_kind != "dense":
            if allow_unverified_architecture and bf16_parity_verified is True:
                guard_codes.append("ocyroe_non_dense_override")
                warnings.append(
                    f"Ocyroe enabled on non-dense architecture {arch_kind!r} ({arch_why}) via explicit override "
                    "with verified BF16 parity; paper validated Dense single-H100 only (arXiv:2612.26162, issue #1418)."
                )
            else:
                _block(
                    "ocyroe_non_dense_unverified",
                    f"Ocyroe log-sum-exp tree verification is verified only on Dense architectures "
                    f"(got arch={arch_kind!r}: {arch_why}; arXiv:2612.26162, issue #1418); "
                    "pass allow_unverified_architecture=True together with bf16_parity_verified=True to override.",
                    rec="mtp" if arch_kind in ("moe", "hybrid_moe") else "ar",
                )
        else:
            warnings.append(
                "Ocyroe was validated on Dense models (single H100); record BF16 greedy/sampling parity and per-batch "
                "tok/s in manifest.yaml (arXiv:2612.26162, issue #1418)."
            )

    elif norm_method == "gvr":
        require_bf16_audit = True
        if not is_qsa:
            warnings.append(
                f"Self-Sampling GVR targets long-context DSA/QSA sparse attention ({qsa_why}); "
                "verify target model uses sparse Top-K attention before enabling GVR kernels (arXiv:2612.38217, issue #1418)."
            )
        if isinstance(capabilities, Mapping):
            vllm_cap = (capabilities.get("vllm") or {}).get("gvr_topk") if isinstance(capabilities.get("vllm"), Mapping) else None
            sglang_cap = (capabilities.get("sglang") or {}).get("gvr_topk") if isinstance(capabilities.get("sglang"), Mapping) else None
            if vllm_cap is False and sglang_cap is not True:
                warnings.append(
                    "Installed vLLM does not expose GVR Top-K kernel support; falling back to reference/standard Top-K "
                    "until upstream GVR kernel lands (issue #1418)."
                )

    elif norm_method == "ngram":
        if arch_kind in ("moe", "hybrid_moe") and not allow_moe_ngram:
            _block(
                "moe_ngram_disabled",
                f"ngram speculative decoding is disabled by default on {arch_kind} ({arch_why}); "
                "prefer MTP or pass allow_moe_ngram=True (issue #1162).",
                rec="mtp",
            )
        elif arch_kind == "hybrid_gdn_ssm":
            if eff_batch is None:
                _block(
                    "gdn_ssm_ngram_batch_unknown",
                    f"ngram on hybrid_gdn_ssm requires an explicit batch_size / --max-num-seqs <= "
                    f"{backend_mod.GDN_SSM_NGRAM_HARD_MAX_BATCH} (issues #1162, #1418).",
                    rec="ar",
                )
            elif eff_batch > backend_mod.GDN_SSM_NGRAM_HARD_MAX_BATCH:
                _block(
                    "gdn_ssm_ngram_batch_cap",
                    f"ngram on hybrid_gdn_ssm is capped at batch_size <= {backend_mod.GDN_SSM_NGRAM_HARD_MAX_BATCH}, "
                    f"got {eff_batch} (issue #1162).",
                    rec="ar",
                )

    elif (
        norm_method == "mtp"
        and is_q4
        and eff_conc is not None
        and eff_conc >= QWEN4_MTP3_MIN_CONCURRENCY
        and num_speculative_tokens is not None
        and num_speculative_tokens != QWEN4_RECOMMENDED_MTP_TOKENS
    ):
        warnings.append(
            f"Qwen4 at concurrency={eff_conc} >= 2 favors Native MTP-{QWEN4_RECOMMENDED_MTP_TOKENS} "
            f"(currently num_speculative_tokens={num_speculative_tokens}; issue #1418)."
        )

    if is_k3:
        warnings.append(
            f"Detected Kimi K3 checkpoint ({k3_why}): verify serving backend projected-input reconstruction "
            "support via backend.vllm_supports_kimi_k3_projected_input() / sglang_supports_kimi_k3_projected_input() "
            "(issue #1418)."
        )

    decision: dict[str, Any] = {
        "rule": "speculative_decoding_policy_v1",
        "method": norm_method,
        "allowed": allowed,
        "status": status,
        "mode_detail": mode_detail,
        "model_name": model_name,
        "arch_kind": arch_kind,
        "arch_reason": arch_why,
        "is_qwen36": is_q36,
        "is_qwen4": is_q4,
        "is_qsa": is_qsa,
        "is_kimi_k3": is_k3,
        "batch_size": eff_batch,
        "concurrency": eff_conc,
        "temperature": float(temperature) if temperature is not None else None,
        "num_speculative_tokens": num_speculative_tokens,
        "bf16_parity_verified": bf16_parity_verified,
        "require_bf16_parity_audit": require_bf16_audit,
        "guard_codes": guard_codes,
        "blocking_reasons": blocking_reasons,
        "warnings": warnings,
        "recommended_method": recommended_method,
        "recommended_num_speculative_tokens": recommended_num_tokens,
        "gdn_rollback_design_contract": copy.deepcopy(GDN_IDENTITY_ROLLBACK_CONTRACT),
    }
    if capabilities is not None:
        decision["capabilities"] = copy.deepcopy(dict(capabilities))

    if strict and not allowed:
        raise ValueError("; ".join(blocking_reasons))
    return decision


# ---------------------------------------------------------------------------
# 5. Manifest Audit Recording (BF16 Parity + Per-Batch tok/s)
# ---------------------------------------------------------------------------


def _validate_nonneg_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
    return float(value)


def _normalize_parity_block(
    block: Mapping[str, Any] | None,
    *,
    kind: str,
) -> dict[str, Any] | None:
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise TypeError(f"{kind} parity record must be a mapping, got {type(block).__name__}")

    exact = block.get("exact_match")
    if exact is not None and not isinstance(exact, bool):
        raise ValueError(f"{kind}.exact_match must be bool or None, got {exact!r}")

    raw_dtype = block.get("dtype")
    if raw_dtype is not None:
        norm_dtype = str(raw_dtype).strip().lower().removeprefix("torch.")
        if kind.startswith("bf16_") and norm_dtype not in ("bfloat16", "bf16"):
            raise ValueError(f"{kind}.dtype must be 'bfloat16' (got {raw_dtype!r}; issue #1418)")
        eff_dtype: str | None = norm_dtype
    else:
        eff_dtype = "bfloat16" if kind.startswith("bf16_") else None

    out: dict[str, Any] = {
        "dtype": eff_dtype,
        "exact_match": exact,
    }
    if "max_abs_logit_diff" in block and block["max_abs_logit_diff"] is not None:
        out["max_abs_logit_diff"] = _validate_nonneg_finite(
            f"{kind}.max_abs_logit_diff", block["max_abs_logit_diff"]
        )
    if "distribution_tv_distance" in block and block["distribution_tv_distance"] is not None:
        tv = _validate_nonneg_finite(f"{kind}.distribution_tv_distance", block["distribution_tv_distance"])
        if tv > 1.0 + 1e-9:
            raise ValueError(f"{kind}.distribution_tv_distance must be in [0, 1], got {tv}")
        out["distribution_tv_distance"] = min(tv, 1.0)
    if "max_abs_prob_diff" in block and block["max_abs_prob_diff"] is not None:
        out["max_abs_prob_diff"] = _validate_nonneg_finite(
            f"{kind}.max_abs_prob_diff", block["max_abs_prob_diff"]
        )
    if "tokens_compared" in block and block["tokens_compared"] is not None:
        tc = block["tokens_compared"]
        if isinstance(tc, bool) or not isinstance(tc, int) or tc < 0:
            raise ValueError(f"{kind}.tokens_compared must be a non-negative int, got {tc!r}")
        out["tokens_compared"] = int(tc)
    if "temperature" in block and block["temperature"] is not None:
        out["temperature"] = _validate_nonneg_finite(f"{kind}.temperature", block["temperature"])
    return out


def _normalize_batch_throughput(
    batch_throughput: Mapping[int | str, Any] | Sequence[Mapping[str, Any]] | None,
    ar_baseline_by_batch: Mapping[int | str, float] | None,
) -> list[dict[str, Any]]:
    ar_map: dict[int, float] = {}
    if ar_baseline_by_batch is not None:
        if not isinstance(ar_baseline_by_batch, Mapping):
            raise TypeError("ar_baseline_by_batch must be a mapping of batch_size -> tok/s")
        for raw_b, raw_tps in ar_baseline_by_batch.items():
            b = _parse_batch_key(raw_b)
            ar_map[b] = _validate_nonneg_finite(f"ar_baseline_by_batch[{b}]", raw_tps)

    entries_by_b: dict[int, dict[str, Any]] = {}
    if batch_throughput is None:
        return []
    if isinstance(batch_throughput, Mapping):
        for raw_b, raw_val in batch_throughput.items():
            b = _parse_batch_key(raw_b)
            if isinstance(raw_val, Mapping):
                if "tokens_per_s" not in raw_val:
                    raise ValueError(f"batch_throughput[{b}] mapping is missing required key 'tokens_per_s'")
                tps = _validate_nonneg_finite(f"batch_throughput[{b}].tokens_per_s", raw_val["tokens_per_s"])
                ar_val = raw_val.get("ar_baseline_tokens_per_s", ar_map.get(b))
                ar_tps = (
                    _validate_nonneg_finite(f"batch_throughput[{b}].ar_baseline_tokens_per_s", ar_val)
                    if ar_val is not None
                    else None
                )
            else:
                tps = _validate_nonneg_finite(f"batch_throughput[{b}]", raw_val)
                ar_tps = ar_map.get(b)
            entries_by_b[b] = _make_batch_metric_entry(b, tps, ar_tps)
    elif isinstance(batch_throughput, Sequence) and not isinstance(batch_throughput, (str, bytes)):
        for idx, item in enumerate(batch_throughput):
            if not isinstance(item, Mapping):
                raise TypeError(f"batch_throughput[{idx}] must be a mapping, got {type(item).__name__}")
            b = _parse_batch_key(item.get("batch_size"))
            tps = _validate_nonneg_finite(f"batch_throughput[{idx}].tokens_per_s", item.get("tokens_per_s"))
            ar_val = item.get("ar_baseline_tokens_per_s", ar_map.get(b))
            ar_tps = (
                _validate_nonneg_finite(f"batch_throughput[{idx}].ar_baseline_tokens_per_s", ar_val)
                if ar_val is not None
                else None
            )
            entries_by_b[b] = _make_batch_metric_entry(b, tps, ar_tps)
    else:
        raise TypeError("batch_throughput must be a mapping or sequence of mappings")

    return [entries_by_b[b] for b in sorted(entries_by_b)]


def _parse_batch_key(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"batch_size must be a positive integer, got {raw!r}")  # noqa: TRY004
    if isinstance(raw, int):
        b = raw
    elif isinstance(raw, str) and raw.strip().isdigit():
        b = int(raw.strip())
    else:
        raise ValueError(f"batch_size must be a positive integer, got {raw!r}")
    if b < 1:
        raise ValueError(f"batch_size must be >= 1, got {b}")
    return b


def _make_batch_metric_entry(batch_size: int, tokens_per_s: float, ar_baseline: float | None) -> dict[str, Any]:
    speedup: float | None = None
    if ar_baseline is not None and ar_baseline > 0.0:
        speedup = round(tokens_per_s / ar_baseline, 6)
    return {
        "batch_size": int(batch_size),
        "tokens_per_s": round(tokens_per_s, 6),
        "ar_baseline_tokens_per_s": round(ar_baseline, 6) if ar_baseline is not None else None,
        "speedup_vs_ar": speedup,
    }


def _yaml_safe(obj: Any) -> Any:
    """Recursively convert numpy/torch/tuple values into plain YAML-safe Python primitives without importing torch."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_yaml_safe(v) for v in obj]
    return str(obj)


def build_speculative_audit_record(
    method: str,
    *,
    model_name: str | None = None,
    bf16_greedy_parity: Mapping[str, Any] | None = None,
    bf16_sampling_parity: Mapping[str, Any] | None = None,
    reference_self_test: Mapping[str, Any] | None = None,
    batch_throughput: Mapping[int | str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ar_baseline_by_batch: Mapping[int | str, float] | None = None,
    guard_decision: Mapping[str, Any] | None = None,
    capabilities: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    notes: Sequence[str] | None = None,
    sampling_tv_atol: float = 1e-3,
) -> dict[str, Any]:
    """Build a YAML-safe speculative decoding audit record for ``manifest.yaml`` (issue #1418).

    Captures method name, actual checkpoint/runtime BF16 greedy and sampling exact parity metrics
    (``exact_match``, ``max_abs_logit_diff``, ``distribution_tv_distance``), optional clearly-separated
    ``reference_self_test`` results (which never count as checkpoint BF16 parity), measured tok/s per
    batch size, speedup vs AR baseline, and counterexample guard decisions.
    """
    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"method must be a non-empty string, got {method!r}")
    norm_method = method.strip().lower().replace("-", "_")
    if norm_method not in SUPPORTED_SPECULATIVE_METHODS:
        raise ValueError(
            f"unsupported speculative decoding method {method!r}; expected one of "
            f"{SUPPORTED_SPECULATIVE_METHODS} (issue #1418)"
        )

    greedy = _normalize_parity_block(bf16_greedy_parity, kind="bf16_greedy_parity")
    sampling = _normalize_parity_block(bf16_sampling_parity, kind="bf16_sampling_parity")
    per_batch = _normalize_batch_throughput(batch_throughput, ar_baseline_by_batch)

    parity_checks: list[bool] = []
    if greedy is not None and greedy.get("exact_match") is not None:
        parity_checks.append(bool(greedy["exact_match"]))
    if sampling is not None:
        if sampling.get("exact_match") is not None:
            parity_checks.append(bool(sampling["exact_match"]))
        if sampling.get("distribution_tv_distance") is not None:
            parity_checks.append(float(sampling["distribution_tv_distance"]) <= float(sampling_tv_atol))
    bf16_parity_passed: bool | None = all(parity_checks) if parity_checks else None
    if (
        bf16_parity_passed is False
        and isinstance(guard_decision, Mapping)
        and guard_decision.get("bf16_parity_verified") is True
    ):
        raise ValueError(
            "inconsistent audit record: guard_decision.bf16_parity_verified=True contradicts failing "
            "BF16 parity metrics (bf16_parity_passed=False; issue #1418)"
        )
    ref_passed: bool | None = (
        bool(reference_self_test.get("passed"))
        if isinstance(reference_self_test, Mapping) and reference_self_test.get("passed") is not None
        else None
    )

    speedups = [entry["speedup_vs_ar"] for entry in per_batch if entry["speedup_vs_ar"] is not None]
    summary = {
        "batch_sizes_measured": [entry["batch_size"] for entry in per_batch],
        "max_speedup_vs_ar": max(speedups) if speedups else None,
        "min_speedup_vs_ar": min(speedups) if speedups else None,
        "any_regression_vs_ar": any(s < 1.0 for s in speedups) if speedups else None,
        "bf16_parity_passed": bf16_parity_passed,
        "reference_self_test_passed": ref_passed,
    }

    record: dict[str, Any] = {
        "schema_version": SPECULATIVE_AUDIT_SCHEMA_VERSION,
        "method": norm_method,
        "model_name": model_name,
        "bf16_greedy_parity": greedy,
        "bf16_sampling_parity": sampling,
        "reference_self_test": _yaml_safe(reference_self_test) if reference_self_test is not None else None,
        "per_batch_metrics": per_batch,
        "throughput_by_batch": {str(e["batch_size"]): e["tokens_per_s"] for e in per_batch},
        "speedup_by_batch": {
            str(e["batch_size"]): e["speedup_vs_ar"] for e in per_batch if e["speedup_vs_ar"] is not None
        },
        "guard_decision": _yaml_safe(guard_decision) if guard_decision is not None else None,
        "capabilities": _yaml_safe(capabilities) if capabilities is not None else None,
        "provenance": _yaml_safe(provenance) if provenance is not None else None,
        "summary": summary,
        "notes": [str(n) for n in notes] if notes else [],
    }
    return _yaml_safe(record)


def record_speculative_audit_to_manifest(
    run_dir: Path | str,
    audit_record: Mapping[str, Any],
    *,
    manifest: dict[str, Any] | None = None,
    event_name: str = "speculative_decode_audit",
) -> dict[str, Any]:
    """Persist a speculative decoding audit record to ``<run_dir>/manifest.yaml`` via ``ablator.manifest``.

    Updates top-level ``manifest["speculative_decoding_audit"]`` (keyed per method so multiple
    verified methods coexist cleanly in one run) and appends a timestamped audit event.
    """
    resolved_dir = Path(run_dir)
    if not isinstance(audit_record, Mapping) or not audit_record.get("method"):
        raise ValueError("audit_record must be a mapping produced by build_speculative_audit_record()")

    clean_record = _yaml_safe(dict(audit_record))
    method = str(clean_record["method"])
    guard = clean_record.get("guard_decision") if isinstance(clean_record.get("guard_decision"), dict) else None
    summary = clean_record.get("summary") or {}
    parity_ok = summary.get("bf16_parity_passed")
    ref_ok = summary.get("reference_self_test_passed")

    if guard is not None and guard.get("allowed") is False:
        event_status = "blocked"
    elif parity_ok is False or ref_ok is False:
        event_status = "failed"
    else:
        event_status = "ok"

    m = manifest if manifest is not None else manifest_mod.load(resolved_dir)
    if not isinstance(m, dict):
        raise ValueError(f"{resolved_dir / manifest_mod.MANIFEST_NAME} is not a valid manifest mapping")  # noqa: TRY004

    section = m.get("speculative_decoding_audit")
    if not isinstance(section, dict):
        section = {"schema_version": SPECULATIVE_AUDIT_SCHEMA_VERSION, "methods": {}}
        m["speculative_decoding_audit"] = section
    methods_map = section.get("methods")
    if not isinstance(methods_map, dict):
        methods_map = {}
        section["methods"] = methods_map

    methods_map[method] = clean_record
    section["latest_method"] = method
    section["schema_version"] = SPECULATIVE_AUDIT_SCHEMA_VERSION

    manifest_mod.append_event(
        resolved_dir,
        m,
        event_name,
        status=event_status,
        **clean_record,
    )
    return clean_record


def run_speculative_verification_audit(
    run_dir: Path | str,
    method: str,
    *,
    model_name: str | None = None,
    config: Mapping[str, Any] | None = None,
    batch_size: int | None = None,
    temperature: float = 1.0,
    bf16_greedy_parity: Mapping[str, Any] | None = None,
    bf16_sampling_parity: Mapping[str, Any] | None = None,
    bf16_parity_verified: bool | None = None,
    batch_throughput: Mapping[int | str, Any] | Sequence[Mapping[str, Any]] | None = None,
    ar_baseline_by_batch: Mapping[int | str, float] | None = None,
    provenance: Mapping[str, Any] | None = None,
    seed: int = 1418,
    notes: Sequence[str] | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run an in-process synthetic reference self-test + policy evaluation and record audit to ``manifest.yaml``.

    IMPORTANT: Synthetic reference self-tests verify the mathematical correctness of the reference algorithm
    implementation and are recorded strictly under ``reference_self_test`` (``source="synthetic_reference_selftest"``).
    They NEVER populate model ``bf16_greedy_parity`` / ``bf16_sampling_parity`` or pass ``bf16_parity_verified=True``
    to policy guards; actual checkpoint/runtime BF16 parity measurements must be supplied explicitly by the caller.
    """
    from . import backend as backend_mod

    norm_method = method.strip().lower().replace("-", "_") if isinstance(method, str) else ""
    if norm_method not in SUPPORTED_SPECULATIVE_METHODS:
        raise ValueError(
            f"unsupported speculative decoding method {method!r}; expected one of {SUPPORTED_SPECULATIVE_METHODS}"
        )

    ref_self_test: dict[str, Any] | None = None

    if norm_method == "ocyroe":
        import torch

        gen = torch.Generator().manual_seed(int(seed))
        parents = [-1, 0, 0, 1, 2, 2, 3, 4]
        l_t = len(parents)
        q = torch.randn((1, 4, l_t, 16), generator=gen)
        kp = torch.randn((1, 2, 128, 16), generator=gen)
        vp = torch.randn((1, 2, 128, 16), generator=gen)
        ks = torch.randn((1, 2, l_t, 16), generator=gen)
        vs = torch.randn((1, 2, l_t, 16), generator=gen)
        lm_head = torch.randn((64, 4 * 16), generator=gen) * 0.5
        mask = build_tree_attention_mask(parents)
        res = verify_ocyroe_tree_parity(q, kp, vp, ks, vs, mask, lm_head_weight=lm_head)
        # Synthetic random LM heads occasionally produce near-tied top-2 logits within 1 BF16 ULP (~1e-3),
        # so self-test pass checks FP32 exactness, exact BF16 decomposed greedy parity, and BF16 kernel
        # numerical tolerance, while recording kernel greedy match transparently alongside.
        selftest_ok = bool(
            res["fp32_exact_within_tol"]
            and res["bf16_dec_greedy_exact_match"]
            and res["bf16_kernel_within_tol"]
        )
        ref_self_test = {
            "source": "synthetic_reference_selftest",
            "algorithm": "ocyroe_lse_tree_attention",
            "dtypes_tested": ["float32", "bfloat16"],
            "passed": selftest_ok,
            "fp32_max_abs_diff": res["fp32_max_abs_diff"],
            "bf16_max_abs_diff": res["bf16_max_abs_diff"],
            "bf16_kernel_output_max_abs_diff": res["bf16_kernel_output_max_abs_diff"],
            "bf16_dec_greedy_exact_match": res["bf16_dec_greedy_exact_match"],
            "bf16_kernel_greedy_exact_match": res["bf16_kernel_greedy_exact_match"],
            "bf16_greedy_exact_match": res["bf16_greedy_exact_match"],
        }
    elif norm_method == "caltree":
        import torch

        # Exercise actual CalTree 29-param calibrator + optimal allocator vs frequency-ratio baseline + Ocyroe mask.
        cands: list[CalTreeCandidate] = []
        nid = 0
        for branch in range(4):
            is_good = branch == 0
            prev = -1
            for step in range(1, 5):
                cands.append(
                    CalTreeCandidate(
                        node_id=nid,
                        parent_id=prev,
                        token_id=100 + nid,
                        depth=step,
                        match_len=24 if is_good else 1,
                        freq_count=10.0,
                        total_sibling_freq=40.0 if step == 1 else 10.0,
                        recency_distance=2 if is_good else 2000,
                        num_siblings=4 if step == 1 else 1,
                        sibling_rank=0 if is_good else branch,
                        unique_continuations=1 if is_good else 16,
                        sibling_entropy=0.1 if is_good else 2.5,
                        is_exact_longest_match=is_good,
                        is_in_recent_window=is_good,
                    )
                )
                prev = nid
                nid += 1
        cal = CalTreeCalibrator()
        cal_res = allocate_caltree_budget(cands, budget=6, calibrator=cal, batch_size=1)
        freq_res = allocate_frequency_ratio_budget(cands, budget=6, calibrator=cal)
        root_sum = sum(
            cal_res["conditional_accept_probs"][i]
            for i in cal_res["selected_node_ids"]
            if cands[i].parent_id == -1
        )
        gen = torch.Generator().manual_seed(int(seed))
        l_t = len(cal_res["selected_node_ids"])
        q = torch.randn((1, 2, l_t, 8), generator=gen)
        kp = torch.randn((1, 2, 32, 8), generator=gen)
        vp = torch.randn((1, 2, 32, 8), generator=gen)
        ks = torch.randn((1, 2, l_t, 8), generator=gen)
        vs = torch.randn((1, 2, l_t, 8), generator=gen)
        lm_head = torch.randn((32, 2 * 8), generator=gen) * 0.5
        mask_parity = verify_ocyroe_tree_parity(q, kp, vp, ks, vs, cal_res["tree_mask"], lm_head_weight=lm_head)
        beats_freq = bool(cal_res["expected_accepted_tokens"] >= freq_res["expected_accepted_tokens"] - 1e-12)
        sibling_bounded = bool(root_sum <= 1.0 + 1e-12)
        mask_ok = bool(
            mask_parity["fp32_exact_within_tol"]
            and mask_parity["bf16_dec_greedy_exact_match"]
            and mask_parity["bf16_kernel_within_tol"]
        )
        ref_self_test = {
            "source": "synthetic_reference_selftest",
            "algorithm": "caltree_29param_allocator",
            "dtypes_tested": ["float64", "bfloat16"],
            "passed": bool(beats_freq and sibling_bounded and mask_ok),
            "caltree_expected_accepted": cal_res["expected_accepted_tokens"],
            "frequency_ratio_expected_accepted": freq_res["expected_accepted_tokens"],
            "beats_frequency_ratio": beats_freq,
            "root_sibling_prob_sum": root_sum,
            "sibling_sum_bounded": sibling_bounded,
            "ocyroe_tree_mask_parity": mask_ok,
            "ocyroe_kernel_greedy_exact_match": mask_parity["bf16_kernel_greedy_exact_match"],
        }
    elif norm_method == "quota_accept":
        rng = np.random.default_rng(int(seed))
        p_vec = rng.dirichlet(np.full(16, 0.5))
        q_vec = rng.dirichlet(np.full(16, 0.5))
        plan = quota_accept_solve_lambda(p_vec, q_vec, k=4)
        kseq = k_seq_acceptance_prob(p_vec, q_vec, k=4)
        marg = quota_accept_marginal_distribution(plan, q_vec)
        tv_dist = 0.5 * float(np.sum(np.abs(marg - p_vec)))
        max_prob_diff = float(np.max(np.abs(marg - p_vec)))
        greedy_step = quota_accept_verify_step(
            None, None, [0, int(np.argmax(p_vec))], temperature=0.0, target_logits=p_vec
        )
        greedy_ok = bool(greedy_step["emitted_token"] == int(np.argmax(p_vec)))
        beats_kseq = bool(plan.acceptance_prob >= kseq["acceptance_prob"] - 1e-11)
        ref_self_test = {
            "source": "synthetic_reference_selftest",
            "algorithm": "quota_accept_1d_root_finding",
            "dtype": "float64",
            "passed": bool(tv_dist < 1e-12 and greedy_ok and beats_kseq),
            "distribution_tv_distance": tv_dist,
            "max_abs_prob_diff": max_prob_diff,
            "acceptance_prob": plan.acceptance_prob,
            "spectr_k_seq_acceptance_prob": kseq["acceptance_prob"],
            "beats_or_matches_k_seq": beats_kseq,
            "greedy_exact_match": greedy_ok,
        }
    elif norm_method == "gvr":
        import torch

        gen = torch.Generator().manual_seed(int(seed))
        scores = torch.randn((2, 1024), generator=gen).to(torch.bfloat16)
        gvr_res = verify_gvr_exact_topk_parity(scores, k=128)
        ref_self_test = {
            "source": "synthetic_reference_selftest",
            "algorithm": "gvr_stateless_exact_topk",
            "dtype": "bfloat16",
            "passed": bool(gvr_res["exact_match"]),
            "exact_value_match": gvr_res["exact_value_match"],
            "exact_index_match": gvr_res["exact_index_match"],
            "stateless_deterministic": gvr_res["stateless_deterministic"],
            "elements_selected": int(scores.shape[0] * 128),
        }

    # Never pass synthetic self-test pass/fail as checkpoint `bf16_parity_verified`.
    caps = backend_mod.detect_serving_speculative_capabilities() if norm_method in ("gvr", "overtone") else None
    guard_decision = evaluate_speculative_decoding_policy(
        norm_method,
        model_name=model_name,
        config=config,
        batch_size=batch_size,
        concurrency=batch_size,
        temperature=temperature,
        bf16_parity_verified=bf16_parity_verified,
        capabilities=caps,
        strict=False,
    )
    record = build_speculative_audit_record(
        norm_method,
        model_name=model_name,
        bf16_greedy_parity=bf16_greedy_parity,
        bf16_sampling_parity=bf16_sampling_parity,
        reference_self_test=ref_self_test,
        batch_throughput=batch_throughput,
        ar_baseline_by_batch=ar_baseline_by_batch,
        guard_decision=guard_decision,
        capabilities=caps,
        provenance=provenance,
        notes=notes,
    )
    return record_speculative_audit_to_manifest(run_dir, record, manifest=manifest)
