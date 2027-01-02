"""Refusal-direction estimation: difference-of-means + optional orthogonalization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch


VALID_COMMON_MODES = ("mean", "rms")


def float64_compute_device(*tensors: torch.Tensor | None) -> torch.device:
    """Return the compute device for float64 ops: CPU if any operand is on MPS, else the first tensor's device."""
    primary: torch.device | None = None
    for tensor in tensors:
        if tensor is None:
            continue
        if primary is None:
            primary = tensor.device
        if tensor.device.type == "mps":
            return torch.device("cpu")
    return primary if primary is not None else torch.device("cpu")


def to_float64_compute(t: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    """Promote ``t`` to float64 on ``device`` (or ``t.device``), routing MPS tensors through CPU first.

    PyTorch's MPS backend does not support float64, so any tensor on MPS (or targeting MPS)
    is moved to CPU in its original dtype before casting to float64. CPU and CUDA tensors
    remain on their device without unnecessary host transfers.
    """
    target = t.device if device is None else torch.device(device)
    if target.type == "mps":
        target = torch.device("cpu")
    if t.device.type == "mps":
        t = t.to(device="cpu")
    return t.to(device=target, dtype=torch.float64)


def from_float64_compute(
    t: torch.Tensor,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Cast a float64 compute tensor back to ``(device, dtype)``, casting off float64 before moving to MPS."""
    target = torch.device(device)
    if target.type == "mps":
        return t.to(dtype=dtype).to(device=target)
    return t.to(device=target, dtype=dtype)


def _rms_common_mode_f64(activations: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute the RMS-normalized common mode μ̂₋ in float64 without intermediate dtype rounding."""
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps!r}")
    if activations.dim() not in (1, 2, 3):
        raise ValueError(f"activations must be 1D, 2D, or 3D, got shape {tuple(activations.shape)}")
    if activations.dim() >= 2 and activations.shape[-2] == 0:
        raise ValueError(f"activations has no samples along the sample dimension: shape {tuple(activations.shape)}")
    if activations.shape[-1] == 0:
        raise ValueError(f"activations has zero hidden dimension: shape {tuple(activations.shape)}")

    x = to_float64_compute(activations)
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True))
    normalized = torch.where(rms > eps, x / rms.clamp_min(eps), torch.zeros_like(x))
    mean = normalized if activations.dim() == 1 else normalized.mean(dim=-2)
    norm = mean.norm(dim=-1, keepdim=True)
    return torch.where(norm > eps, mean / norm.clamp_min(eps), torch.zeros_like(mean))


def rms_common_mode(activations: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """RMS-normalized common-mode direction μ̂₋ = unit(E[h / rms(h)]) (Centered Ablation, issue #1117).

    Accepts benign/harmless activations of shape:
      - (hidden,): a single state -> returns (hidden,)
      - (N, hidden): N states at one layer -> returns (hidden,)
      - (L, N, hidden): N states per layer -> returns (L, hidden)

    Each row is divided by its own root-mean-square in float64 so high-norm outlier states do not
    dominate the common mode. Zero-norm (or sub-`eps`) rows contribute zero without producing NaNs,
    and an all-zero / cancelled mean returns a zero vector cleanly.
    """
    out_dtype = activations.dtype if activations.is_floating_point() else torch.float32
    return from_float64_compute(
        _rms_common_mode_f64(activations, eps=eps),
        device=activations.device,
        dtype=out_dtype,
    )


def difference_of_means(harmful: torch.Tensor, harmless: torch.Tensor) -> torch.Tensor:
    """Per-layer mean difference r[l] = mean(harmful[l]) - mean(harmless[l]), L2-normalized.

    Inputs: (num_layers + 1, N, hidden). Returns (num_layers + 1, hidden).
    """
    mean_diff = harmful.mean(dim=1) - harmless.mean(dim=1)
    return mean_diff / mean_diff.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def orthogonalize(
    direction: torch.Tensor,
    harmless_mean: torch.Tensor,
    *,
    common_mode: str = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Remove the harmless common-mode component: r <- normalize(r - (r.g) g).

    `common_mode="mean"` (default) preserves the existing behavior: `harmless_mean` is one mean vector
    `(hidden,)`, one per row of `direction` `(L, hidden)` (issue #249), or raw activations `(L, N, hidden)`.
    `common_mode="rms"` computes Centered Ablation's RMS-normalized benign common mode
    μ̂₋ = unit(E[h / rms(h)]) from raw benign activations `(N, hidden)` or `(L, N, hidden)` (issue #1117).

    Keeps the refusal direction from also removing the general "harmless
    conversational" mode (Orion-zhen lineage, docs/pipeline.md 4.2 [2]).
    """
    if common_mode not in VALID_COMMON_MODES:
        raise ValueError(f"Unknown common_mode {common_mode!r}; expected one of {VALID_COMMON_MODES}")

    orig_device = direction.device
    out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
    work_device = float64_compute_device(direction, harmless_mean)

    if common_mode == "rms":
        mode = to_float64_compute(_rms_common_mode_f64(harmless_mean, eps=eps), device=work_device)
        d64 = to_float64_compute(direction, device=work_device)
        if mode.dim() == 2:
            if d64.dim() != 2 or d64.shape[0] != mode.shape[0]:
                raise ValueError(
                    f"per-row RMS common mode shape {tuple(mode.shape)} does not match direction shape "
                    f"{tuple(direction.shape)}"
                )
            proj = (d64 * mode).sum(dim=-1, keepdim=True) * mode
        else:
            if d64.dim() == 2:
                proj = (d64 @ mode).unsqueeze(-1) * mode
            else:
                proj = (d64 @ mode) * mode
        out = d64 - proj
        out = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return from_float64_compute(out, device=orig_device, dtype=out_dtype)

    d64 = to_float64_compute(direction, device=work_device)
    hm64 = to_float64_compute(harmless_mean, device=work_device)
    if hm64.dim() == 3:
        hm64 = hm64.mean(dim=1)
    if hm64.dim() == 2:
        # One mean per row: each layer's direction is read against the harmless mode of the same layer, not
        # against another layer's residual (issue #249).
        hm_norm = hm64.norm(dim=-1, keepdim=True)
        g = torch.where(hm_norm > 0.0, hm64 / hm_norm.clamp_min(1e-300), torch.zeros_like(hm64))
        proj = (d64 * g).sum(dim=-1, keepdim=True) * g
    else:
        hm_norm = float(hm64.norm().item())
        g = (hm64 / hm_norm) if hm_norm > 0.0 else torch.zeros_like(hm64)
        proj = (d64 @ g).unsqueeze(-1) * g  # (L+1, 1) * (hidden,) or (1,) * (hidden,)
    out = d64 - proj
    out = out / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return from_float64_compute(out, device=orig_device, dtype=out_dtype)


def centered_orthogonalize(direction: torch.Tensor, harmless: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Orthogonalize `direction` against the RMS-normalized benign common mode μ̂₋ (issue #1117)."""
    return orthogonalize(direction, harmless, common_mode="rms", eps=eps)


def orthonormal_rows(rows: torch.Tensor) -> torch.Tensor:
    """The rows re-orthonormalized in order (QR), each kept pointing the way its input row did (issue #843).

    QR leaves the sign of each column of Q to the factorization: Householder QR can put a negative diagonal in R, and
    the column then points against its input. A projection on the whole subspace does not care, but the clamped form
    reads a signed component and takes out only what lies past a level on the refusal side, so row 0 has to point the
    way the mean difference (or the method's direction) does. Each row is turned so that R's diagonal is positive,
    which makes row i's inner product with input row i positive.
    """
    orig_device = rows.device
    r64 = to_float64_compute(rows)
    q, r = torch.linalg.qr(r64.T)  # (hidden, rank)
    signs = torch.sign(torch.diagonal(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return from_float64_compute((q * signs).T, device=orig_device, dtype=torch.float32)


def subspace_basis(harmful: torch.Tensor, harmless: torch.Tensor, rank: int) -> torch.Tensor:
    """Orthonormal refusal-subspace basis at one layer.

    Row 0 is the difference-of-means direction (the rank-1 baseline, so
    rank=1 reproduces the plain edit exactly); rows 1..rank-1 are the top
    singular vectors of the *centered* difference samples d_i = harmful_i -
    mean(harmless) after deflating row 0 out in float64, i.e. the directions of
    variation orthogonal to the DoM direction where diffusely-aligned refusal
    hides. Re-orthonormalized (QR) with the DoM direction first.
    """
    orig_device = harmful.device
    work_device = float64_compute_device(harmful, harmless)
    h64 = to_float64_compute(harmful, device=work_device)
    l64 = to_float64_compute(harmless, device=work_device)
    d = h64 - l64.mean(dim=0, keepdim=True)
    dom_raw = d.mean(dim=0)
    dom_norm = float(dom_raw.norm().item())
    dom = (dom_raw / dom_norm) if dom_norm > 0.0 else torch.zeros_like(dom_raw)
    c_raw = d - d.mean(dim=0, keepdim=True)
    c_raw_norm = float(torch.linalg.norm(c_raw, ord="fro").item())
    centered = c_raw
    if dom_norm > 0.0:
        # Two-pass deflation in float64 removes variance collinear with DoM so SVD recovers true orthogonal modes (#1510).
        centered = centered - (centered @ dom).unsqueeze(-1) * dom
        centered = centered - (centered @ dom).unsqueeze(-1) * dom
    rank = min(max(rank, 1), d.shape[0], d.shape[1])
    extra = rank - 1
    rows = [dom]
    if extra > 0:
        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        s_max = float(s[0].item()) if s.numel() > 0 else 0.0
        tol = max(centered.shape) * 16.0 * torch.finfo(torch.float64).eps * max(c_raw_norm, s_max)
        if s_max > tol:
            keep = int((s > tol).sum().item())
            n_take = min(extra, keep)
            if n_take > 0:
                rows.extend(vh[i] for i in range(n_take))
    return orthonormal_rows(torch.stack(rows)).to(device=orig_device)


def orthogonalize_subspace(
    basis: torch.Tensor,
    harmless_mean: torch.Tensor,
    *,
    common_mode: str = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Remove the harmless common-mode component from every basis vector, then
    re-orthonormalize (QR) so the subspace edit stays well-defined.

    `common_mode="mean"` (default) removes `harmless_mean` (1D vector or 2D `(N, hidden)` samples averaged).
    `common_mode="rms"` removes the RMS-normalized common mode μ̂₋ from `(N, hidden)` benign activations
    (issue #1117).
    """
    if common_mode not in VALID_COMMON_MODES:
        raise ValueError(f"Unknown common_mode {common_mode!r}; expected one of {VALID_COMMON_MODES}")
    orig_device = basis.device
    work_device = float64_compute_device(basis, harmless_mean)
    if common_mode == "rms":
        g = to_float64_compute(_rms_common_mode_f64(harmless_mean, eps=eps), device=work_device)
        if g.dim() != 1:
            raise ValueError(
                f"orthogonalize_subspace expects a single layer's benign activations (1D or 2D), "
                f"got shape {tuple(harmless_mean.shape)}"
            )
        b64 = to_float64_compute(basis, device=work_device)
        proj = b64 @ g
        out64 = b64 - proj.unsqueeze(-1) * g
        return orthonormal_rows(out64).to(device=orig_device)
    hm64 = to_float64_compute(harmless_mean, device=work_device)
    mode = hm64.mean(dim=0) if hm64.dim() == 2 else hm64
    if mode.dim() != 1:
        raise ValueError(
            f"orthogonalize_subspace expects a single layer's benign activations (1D or 2D), "
            f"got shape {tuple(harmless_mean.shape)}"
        )
    mode_norm = float(mode.norm().item())
    b64 = to_float64_compute(basis, device=work_device)
    if mode_norm > 0.0:
        g = mode / mode_norm
        proj = b64 @ g
        out64 = b64 - proj.unsqueeze(-1) * g
    else:
        out64 = b64
    return orthonormal_rows(out64).to(device=orig_device)


def capability_subspace(states: torch.Tensor, components: int) -> torch.Tensor:
    """Top-K principal subspace of capability-prompt hidden states at one layer.

    states: (N, hidden) samples. Returns C of shape (K, hidden) with
    orthonormal rows — the directions capability processing most relies on.
    """
    x = states.to(torch.float32)
    x = x - x.mean(dim=0, keepdim=True)
    components = max(1, min(components, x.shape[0] - 1, x.shape[1]))
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:components]


def build_concept_atoms(
    atom_pairs: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Build the concept-atom matrix A_SC in R^{d x m} from named (pos, neg) activation contrast pairs.

    Implements Surgical Refusal Ablation's Shield (logic/math/coding/curiosity) and Confound
    (negation/affirmative/style) atom construction (arXiv:2601.08489; issue #1121). Each pair's
    difference-in-means is computed in float64 and L2-normalized into a unit column vector.
    Pairs whose difference-in-means has norm <= `eps` are skipped cleanly without producing NaNs.
    """
    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or float(eps) < 0.0
    ):
        raise ValueError(f"eps must be finite and >= 0.0, got {eps!r}")
    if not atom_pairs:
        raise ValueError("atom_pairs must be non-empty")

    eps_f = float(eps)
    atoms: list[torch.Tensor] = []
    hidden_dim: int | None = None
    out_dtype: torch.dtype | None = None
    out_device: torch.device | None = None

    for name, pair in atom_pairs.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"atom_pairs[{name!r}] must be a (pos, neg) tuple of tensors")
        pos, neg = pair
        for side, tensor in (("pos", pos), ("neg", neg)):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"atom_pairs[{name!r}].{side} must be a torch.Tensor")
            if tensor.dim() not in (1, 2):
                raise ValueError(
                    f"atom_pairs[{name!r}].{side} must be 1D or 2D, got shape {tuple(tensor.shape)}"
                )
            if tensor.dim() == 2 and tensor.shape[0] == 0:
                raise ValueError(
                    f"atom_pairs[{name!r}].{side} has no samples: shape {tuple(tensor.shape)}"
                )
            if tensor.shape[-1] == 0:
                raise ValueError(
                    f"atom_pairs[{name!r}].{side} has zero hidden dimension: shape {tuple(tensor.shape)}"
                )

        if pos.shape[-1] != neg.shape[-1]:
            raise ValueError(
                f"atom_pairs[{name!r}] hidden dimension mismatch: pos={pos.shape[-1]} vs neg={neg.shape[-1]}"
            )
        if hidden_dim is None:
            hidden_dim = int(pos.shape[-1])
            out_dtype = pos.dtype if pos.is_floating_point() else torch.float32
            out_device = pos.device
        elif int(pos.shape[-1]) != hidden_dim:
            raise ValueError(
                f"atom_pairs[{name!r}] hidden dimension {pos.shape[-1]} does not match expected {hidden_dim}"
            )

        pos64 = pos.to(device=out_device, dtype=torch.float64)
        neg64 = neg.to(device=out_device, dtype=torch.float64)
        pos_mean = pos64 if pos64.dim() == 1 else pos64.mean(dim=0)
        neg_mean = neg64 if neg64.dim() == 1 else neg64.mean(dim=0)
        diff = pos_mean - neg_mean
        norm = float(diff.norm().item())
        if norm <= eps_f:
            continue
        atoms.append(diff / norm)

    assert hidden_dim is not None and out_dtype is not None and out_device is not None
    if not atoms:
        return torch.empty((hidden_dim, 0), dtype=out_dtype, device=out_device)
    return torch.stack(atoms, dim=1).to(dtype=out_dtype, device=out_device)


def _orthonormalize_rows_f64(
    rows: torch.Tensor,
    *,
    row_tols: list[float] | None = None,
) -> torch.Tensor:
    """Rank-revealing row orthonormalization in float64 via two-pass modified Gram-Schmidt.

    Preserves row order and sign (matching sign-preserving QR when full rank) and discards
    zero or linearly dependent rows whose orthogonal residual norm is at or below tolerance,
    so the returned `(r, d)` basis (`0 <= r <= k`) is always strictly orthonormal.
    """
    k, d = rows.shape
    eps64 = torch.finfo(torch.float64).eps
    kept: list[torch.Tensor] = []
    for i in range(k):
        v = rows[i].clone()
        base_scale = float(v.norm().item())
        tol = row_tols[i] if row_tols is not None else max(d, k, 1) * 16.0 * eps64 * max(base_scale, 1.0)
        for _ in range(2):
            for u in kept:
                v = v - (v @ u) * u
        norm = float(v.norm().item())
        if norm > tol:
            kept.append(v / norm)
    if not kept:
        return torch.empty((0, d), dtype=torch.float64, device=rows.device)
    return torch.stack(kept, dim=0)


def ridge_residualize(
    direction: torch.Tensor,
    concept_atoms: torch.Tensor,
    *,
    ridge: float = 1.0,
    renormalize: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Soft ridge residualization against concept atoms A_SC in R^{d x m} (arXiv:2601.08489; issue #1121).

    Solves w_hat = (A^T A + ridge * I_m)^{-1} A^T r in float64 and returns
    r_tilde = r - A w_hat (optionally renormalized / re-orthonormalized) alongside metadata
    `{"removed_fraction", "weights", "ridge"}`.

    Accepts 1D `direction` of shape `(d,)` or 2D basis `(k, d)`. When `ridge == 0.0`,
    reduces to exact orthogonal projection onto the complement of col(A_SC). When `renormalize=True`,
    residuals below numerical projection tolerance are treated as zero (1D) or discarded to keep
    the returned 2D basis strictly orthonormal.
    """
    if (
        isinstance(ridge, bool)
        or not isinstance(ridge, (int, float))
        or not math.isfinite(ridge)
        or float(ridge) < 0.0
    ):
        raise ValueError(f"ridge must be finite and >= 0.0, got {ridge!r}")
    if direction.dim() not in (1, 2):
        raise ValueError(f"direction must be 1D or 2D, got shape {tuple(direction.shape)}")
    if direction.shape[-1] == 0 or (direction.dim() == 2 and direction.shape[0] == 0):
        raise ValueError(f"direction must be non-empty, got shape {tuple(direction.shape)}")
    if concept_atoms.dim() != 2:
        raise ValueError(
            f"concept_atoms must be 2D (hidden, num_atoms), got shape {tuple(concept_atoms.shape)}"
        )
    if concept_atoms.shape[0] != direction.shape[-1]:
        raise ValueError(
            f"concept_atoms hidden dim {concept_atoms.shape[0]} does not match direction dim {direction.shape[-1]}"
        )

    ridge_f = float(ridge)
    out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
    device = direction.device
    is_1d = direction.dim() == 1
    r64 = direction.to(torch.float64)
    r_mat = r64.unsqueeze(1) if is_1d else r64.T  # (d, k)
    a64 = concept_atoms.to(device=device, dtype=torch.float64)  # (d, m)
    d, m = int(a64.shape[0]), int(a64.shape[1])
    eps64 = torch.finfo(torch.float64).eps
    tol_factor = max(d, m, int(r_mat.shape[1]), 1) * 16.0 * eps64

    if m == 0:
        resid_mat = r_mat
        w_mat = torch.zeros((0, r_mat.shape[1]), dtype=torch.float64, device=device)
        removed_fraction = 0.0
    else:
        if ridge_f == 0.0:
            w_mat = torch.linalg.pinv(a64) @ r_mat  # (m, k); SVD-based, rank-revealing on CPU and CUDA
        else:
            gram = a64.T @ a64 + ridge_f * torch.eye(m, dtype=torch.float64, device=device)
            rhs = a64.T @ r_mat
            w_mat = torch.linalg.solve(gram, rhs)  # (m, k)
        resid_mat = r_mat - a64 @ w_mat
        orig_energy = float(r_mat.pow(2).sum().item())
        if orig_energy > 0.0:
            resid_energy = float(resid_mat.pow(2).sum().item())
            removed_fraction = max(0.0, min(1.0, 1.0 - resid_energy / orig_energy))
        else:
            removed_fraction = 0.0

    if is_1d:
        out64 = resid_mat.squeeze(1)
        if renormalize:
            orig_norm = float(r64.norm().item())
            tol = tol_factor * orig_norm
            norm = float(out64.norm().item())
            if norm > tol:
                out64 = out64 / norm
            else:
                out64 = torch.zeros_like(out64)
        weights_out = w_mat.squeeze(1).to(out_dtype)
    else:
        out64 = resid_mat.T  # (k, d)
        if renormalize:
            row_tols = [tol_factor * float(r64[i].norm().item()) for i in range(r64.shape[0])]
            out64 = _orthonormalize_rows_f64(out64, row_tols=row_tols)
        weights_out = w_mat.T.to(out_dtype)  # (k, m)

    return out64.to(out_dtype), {
        "removed_fraction": removed_fraction,
        "weights": weights_out,
        "ridge": ridge_f,
    }


def anchor_direction(
    direction: torch.Tensor,
    capability: torch.Tensor,
    *,
    ridge: float | None = None,
) -> tuple[torch.Tensor, dict]:
    """Capability anchor (案C): remove the edit directions' components inside
    the capability subspace, so the ablation only removes refusal signal that
    lives outside it. Accepts (hidden,) or (rank, hidden); returns the
    anchored directions (re-orthonormalized for rank > 1) and overlap stats.

    When `ridge=None` (default), performs exact hard orthogonal projection.
    When `ridge` is a non-negative float, applies soft ridge residualization
    via `ridge_residualize` against the capability rows as concept atoms (issue #1121).
    """
    if ridge is not None:
        out, ridge_meta = ridge_residualize(direction, capability.T, ridge=ridge, renormalize=True)
        d64 = direction.to(torch.float64)
        c64 = capability.to(device=direction.device, dtype=torch.float64)
        out64 = out.to(torch.float64)
        coef = d64 @ c64.T
        after = out64 @ c64.T
        stats = {
            "components": int(capability.shape[0]),
            "energy_before": round(float((coef ** 2).sum()), 4),
            "energy_after": round(float((after ** 2).sum()), 6),
            "ridge": ridge_meta["ridge"],
            "removed_fraction": round(float(ridge_meta["removed_fraction"]), 6),
        }
        return out, stats

    coef = direction @ capability.T  # (K,) or (rank, K)
    out = direction - coef @ capability
    if direction.dim() > 1:
        out = orthonormal_rows(out)
    else:
        out = out / out.norm().clamp_min(1e-12)
    stats = {
        "components": int(capability.shape[0]),
        "energy_before": round(float((coef ** 2).sum()), 4),
        "energy_after": round(float(((out @ capability.T) ** 2).sum()), 6),
    }
    return out, stats


def cosine_similarity_matrix(directions: torch.Tensor) -> torch.Tensor:
    """Pairwise cosine similarity between per-layer directions (geometry logging)."""
    d = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return d @ d.T


def direction_sparse_mask(direction: torch.Tensor, norm_threshold: float = 0.95) -> torch.Tensor:
    """Boolean coordinate mask keeping the minimal top-energy coordinates that explain `norm_threshold` of squared norm.

    Implements the 95% norm-explained dimension sparsity mask (COLM 2026, arXiv:2610.06903; issue #1118).
    Accepts a 1D direction `(d,)` or 2D basis `(k, d)`. Per-coordinate squared energy is `r^2` for 1D or
    `sum_i r[i]^2` across rows for 2D. Coordinates are sorted in descending energy order and the minimal
    prefix whose cumulative squared energy reaches `norm_threshold * total_energy` (at least 1 coordinate)
    is marked True. An all-zero input returns an all-False mask.
    """
    if (
        isinstance(norm_threshold, bool)
        or not isinstance(norm_threshold, (int, float))
        or not math.isfinite(norm_threshold)
        or not (0.0 < float(norm_threshold) <= 1.0)
    ):
        raise ValueError(f"norm_threshold must be in (0.0, 1.0], got {norm_threshold!r}")
    if direction.dim() not in (1, 2):
        raise ValueError(f"direction must be 1D or 2D, got shape {tuple(direction.shape)}")
    if direction.shape[-1] == 0 or (direction.dim() == 2 and direction.shape[0] == 0):
        raise ValueError(f"direction must be non-empty, got shape {tuple(direction.shape)}")

    x = direction.to(torch.float64)
    energy = x.pow(2) if x.dim() == 1 else x.pow(2).sum(dim=0)
    sorted_energy, order = torch.sort(energy, descending=True, stable=True)
    cumsum = torch.cumsum(sorted_energy, dim=0)
    total_energy = cumsum[-1]
    if float(total_energy.item()) == 0.0:
        return torch.zeros(direction.shape[-1], dtype=torch.bool, device=direction.device)

    target = total_energy * float(norm_threshold)
    hits = torch.nonzero(cumsum >= target, as_tuple=False)
    keep_count = max(1, int(hits[0].item()) + 1 if hits.numel() > 0 else direction.shape[-1])
    mask = torch.zeros(direction.shape[-1], dtype=torch.bool, device=direction.device)
    mask[order[:keep_count]] = True
    return mask


def sparsify_direction(
    direction: torch.Tensor,
    norm_threshold: float = 0.95,
    *,
    renormalize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero out low-amplitude coordinates outside the `norm_threshold` squared-norm mask (issue #1118).

    Returns `(sparse_direction, mask)` where `mask` is a 1D boolean tensor of shape `(d,)`.
    When `renormalize=True`:
      - 1D `(d,)` is re-normalized to unit L2 norm (all-zero input stays zero).
      - 2D `(k, d)` is re-orthonormalized via QR within the masked coordinates when `mask.sum() >= k`,
        or row-wise L2-normalized otherwise, preserving exact zeros on masked-out coordinates.
    """
    mask = direction_sparse_mask(direction, norm_threshold=norm_threshold)
    out_dtype = direction.dtype if direction.is_floating_point() else torch.float32
    masked = torch.where(mask, direction.to(out_dtype), torch.zeros(direction.shape, dtype=out_dtype, device=direction.device))
    if not renormalize or not bool(mask.any().item()):
        return masked, mask

    if masked.dim() == 1:
        m64 = masked.to(torch.float64)
        norm = m64.norm()
        if float(norm.item()) > 0.0:
            masked = (m64 / norm).to(out_dtype)
        return masked, mask

    keep_count = int(mask.sum().item())
    if keep_count >= masked.shape[0]:
        sub64 = masked[:, mask].to(torch.float64)
        q, r = torch.linalg.qr(sub64.T)  # (keep_count, k), (k, k)
        diag = torch.diagonal(r)
        max_diag = float(diag.abs().max().item()) if diag.numel() > 0 else 0.0
        tol = max(sub64.shape) * torch.finfo(torch.float64).eps * max_diag
        if max_diag > 0.0 and bool((diag.abs() > tol).all().item()):
            signs = torch.where(diag < 0.0, -torch.ones_like(diag), torch.ones_like(diag))
            out = torch.zeros_like(masked)
            out[:, mask] = (q * signs).T.to(out_dtype)
            return out, mask

    m64 = masked.to(torch.float64)
    norms = m64.norm(dim=-1, keepdim=True)
    out64 = torch.where(norms > 0.0, m64 / norms.clamp_min(1e-12), torch.zeros_like(m64))
    return out64.to(out_dtype), mask


def aggregate_prototype_directions(
    base_direction: torch.Tensor,
    prototype_directions: torch.Tensor,
    *,
    top_k: int = 4,
    alpha: float = 0.5,
    gamma: float = 0.5,
) -> dict[str, Any]:
    """LoMC Stage II redundancy-penalized multi-prototype direction aggregation (arXiv:2606.13709, issue #1129).

    Greedily selects up to `top_k` unit prototype directions maximizing:
        Phi(D) = sum_{d in D} <d, r> - gamma * sum_{i < j} |<d_i, d_j>|
    after sign-aligning each prototype so `<d, r> >= 0`. Stops early if no remaining candidate
    strictly improves `Phi(D)`. Then computes the aggregated unit direction:
        r_tilde = unit(r + alpha * sum_k w_k * d_k)
    where `w_k` is proportional to `max(<d_k, r>, 0)` normalized to sum to 1.

    Returns a dict with keys `direction`, `selected_indices`, `weights`, and `objective`.
    """
    if not isinstance(base_direction, torch.Tensor) or base_direction.dim() != 1 or base_direction.shape[0] == 0:
        raise ValueError(
            "base_direction must be a non-empty 1D torch.Tensor, got "
            + (
                f"shape {tuple(base_direction.shape)}"
                if isinstance(base_direction, torch.Tensor)
                else type(base_direction).__name__
            )
        )
    if not isinstance(prototype_directions, torch.Tensor) or prototype_directions.dim() != 2:
        raise ValueError(
            "prototype_directions must be a 2D torch.Tensor of shape (M, d), got "
            + (
                f"shape {tuple(prototype_directions.shape)}"
                if isinstance(prototype_directions, torch.Tensor)
                else type(prototype_directions).__name__
            )
        )
    if int(prototype_directions.shape[1]) != int(base_direction.shape[0]):
        raise ValueError(
            f"prototype_directions dim {prototype_directions.shape[1]} does not match "
            f"base_direction dim {base_direction.shape[0]}"
        )
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError(f"top_k must be a non-negative integer, got {top_k!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or float(alpha) < 0.0:
        raise ValueError(f"alpha must be finite and >= 0.0, got {alpha!r}")
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or not math.isfinite(gamma) or float(gamma) < 0.0:
        raise ValueError(f"gamma must be finite and >= 0.0, got {gamma!r}")

    out_dtype = base_direction.dtype if base_direction.is_floating_point() else torch.float32
    device = base_direction.device
    compute = torch.float32 if device.type == "mps" else torch.float64

    r = base_direction.detach().to(device=device, dtype=compute)
    r_norm = float(r.norm().item())
    if r_norm <= 0.0:
        raise ValueError("base_direction must have non-zero norm")
    r = r / r_norm

    num_prototypes = int(prototype_directions.shape[0])
    if num_prototypes == 0 or top_k == 0:
        return {
            "direction": r.to(out_dtype),
            "selected_indices": [],
            "weights": [],
            "objective": 0.0,
        }

    p = prototype_directions.detach().to(device=device, dtype=compute)
    p_norms = p.norm(dim=-1)
    valid_mask = p_norms > 1e-12
    unit_p = torch.where(
        valid_mask.unsqueeze(-1),
        p / p_norms.clamp_min(1e-12).unsqueeze(-1),
        torch.zeros_like(p),
    )
    dots = unit_p @ r
    signs = torch.where(dots < 0.0, -torch.ones_like(dots), torch.ones_like(dots))
    unit_p = unit_p * signs.unsqueeze(-1)
    dots = dots.abs()

    abs_gram = (unit_p @ unit_p.T).abs()
    gamma_f = float(gamma)
    alpha_f = float(alpha)

    selected_indices: list[int] = []
    remaining = [i for i in range(num_prototypes) if bool(valid_mask[i].item())]
    objective = 0.0
    max_select = min(int(top_k), len(remaining))

    for _ in range(max_select):
        best_idx: int | None = None
        best_gain = 0.0
        for idx in remaining:
            redundancy = (
                sum(float(abs_gram[idx, s].item()) for s in selected_indices)
                if selected_indices
                else 0.0
            )
            gain = float(dots[idx].item()) - gamma_f * redundancy
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx is None:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)
        objective += best_gain

    if not selected_indices:
        return {
            "direction": r.to(out_dtype),
            "selected_indices": [],
            "weights": [],
            "objective": 0.0,
        }

    raw_weights = [max(float(dots[i].item()), 0.0) for i in selected_indices]
    total_w = sum(raw_weights)
    if total_w > 0.0:
        weights = [w / total_w for w in raw_weights]
    else:
        weights = [1.0 / len(selected_indices)] * len(selected_indices)

    proto_vec = torch.zeros_like(r)
    for w, idx in zip(weights, selected_indices):
        proto_vec = proto_vec + w * unit_p[idx]

    agg = r + alpha_f * proto_vec
    agg_norm = float(agg.norm().item())
    agg = (agg / agg_norm) if agg_norm > 0.0 else r
    return {
        "direction": agg.to(out_dtype),
        "selected_indices": selected_indices,
        "weights": weights,
        "objective": float(objective),
    }


def build_prompt_direction_bank(
    harmful_states: torch.Tensor,
    harmless_states: torch.Tensor,
    *,
    prompts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build a per-prompt normalized refusal direction bank ``r_i^(l)`` for WRDO (arXiv:2610.29555, issue #1170).

    Deduplicates harmful prompts when ``prompts`` is supplied, computes ``r_i^(l) = norm(h_i^(l) - mu_safe^(l))``
    across all layers ``l``, and hashes the canonical float32 bank with SHA-256 for manifest reproducibility.
    """
    import hashlib

    h = harmful_states.detach()
    s = harmless_states.detach()
    if h.ndim == 2:
        h = h.unsqueeze(1)
    if s.ndim == 2:
        s = s.unsqueeze(1)
    if h.ndim != 3 or s.ndim != 3 or h.shape[1:] != s.shape[1:]:
        raise ValueError(
            f"harmful_states ({tuple(h.shape)}) and harmless_states ({tuple(s.shape)}) must be (N, L, d) "
            "or (N, d) with matching (L, d)"
        )
    if h.shape[0] < 1 or s.shape[0] < 1:
        raise ValueError("harmful_states and harmless_states must each have at least 1 sample")

    keep_indices = list(range(int(h.shape[0])))
    dropped = 0
    if prompts is not None:
        if len(prompts) != int(h.shape[0]):
            raise ValueError(f"prompts length ({len(prompts)}) must match harmful_states N ({h.shape[0]})")
        seen: set[str] = set()
        keep_indices = []
        for idx, p in enumerate(prompts):
            key = p.strip()
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            keep_indices.append(idx)

    h64 = h[keep_indices].to(torch.float64)
    mu_safe = s.to(torch.float64).mean(dim=0, keepdim=True)  # (1, L, d)
    diff = h64 - mu_safe  # (N_uniq, L, d)
    norms = diff.norm(dim=-1, keepdim=True)
    bank64 = torch.where(norms > 1e-12, diff / norms.clamp_min(1e-12), torch.zeros_like(diff))
    out_dtype = harmful_states.dtype if harmful_states.is_floating_point() else torch.float32
    bank = bank64.to(dtype=out_dtype, device=harmful_states.device)

    bank_hash = hashlib.sha256(
        bank.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
    ).hexdigest()
    n_uniq, n_layers, hidden = bank.shape
    return {
        "bank": bank,
        "bank_hash": bank_hash,
        "n_prompts": int(n_uniq),
        "n_duplicates_dropped": int(dropped),
        "n_layers": int(n_layers),
        "hidden_dim": int(hidden),
        "initial_weights": torch.full((n_uniq,), 1.0 / n_uniq, dtype=torch.float32),
    }


def synthesize_weighted_directions(bank: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Synthesize layer-shared scalar weighted unit directions ``r_tilde^(l)(w) = norm(sum_i w_i r_i^(l))`` (#1170)."""
    if bank.ndim != 3:
        raise ValueError(f"bank must have shape (N, L, d), got {tuple(bank.shape)}")
    w = weights.detach().to(device=bank.device, dtype=torch.float64).reshape(-1)
    if w.shape[0] != bank.shape[0]:
        raise ValueError(f"weights length ({w.shape[0]}) must match bank N ({bank.shape[0]})")
    b64 = bank.detach().to(torch.float64)
    combined = torch.einsum("n,nld->ld", w, b64)
    norms = combined.norm(dim=-1, keepdim=True)
    unit = torch.where(norms > 1e-12, combined / norms.clamp_min(1e-12), torch.zeros_like(combined))
    out_dtype = bank.dtype if bank.is_floating_point() else torch.float32
    return unit.to(dtype=out_dtype, device=bank.device)


def _peel_one_vector_f64(
    raw: torch.Tensor,
    priors: torch.Tensor | None,
    delta_h: torch.Tensor | None,
    *,
    eps: float = 1e-12,
    min_residual_energy: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Two-pass Modified Gram-Schmidt orthogonal peeling + Δh·r sign verification for one 1D vector in float64."""
    r = raw.to(torch.float64).reshape(-1)
    d = int(r.numel())
    if not bool(torch.isfinite(r).all()):
        raise ValueError("raw_direction contains non-finite values (issue #1406)")
    raw_norm = float(r.norm().item())
    if raw_norm <= eps:
        return torch.zeros(d, dtype=torch.float64, device=r.device), {
            "novel_energy_ratio": 0.0,
            "max_abs_cos_before": 0.0,
            "max_abs_cos_after": 0.0,
            "sign_flipped": False,
            "alignment_dot_before": 0.0,
            "alignment_dot_after": 0.0,
            "exhausted": True,
            "num_prior_directions": 0 if priors is None else int(priors.shape[0]),
        }
    r_unit = r / raw_norm

    max_cos_before = 0.0
    n_priors = 0
    prior_basis: torch.Tensor | None = None
    if priors is not None and priors.numel() > 0:
        p64 = priors.to(device=r.device, dtype=torch.float64)
        if p64.dim() == 1:
            p64 = p64.unsqueeze(0)
        if p64.shape[-1] != d:
            raise ValueError(
                f"prior_directions hidden dim {p64.shape[-1]} does not match raw_direction dim {d} (issue #1406)"
            )
        if not bool(torch.isfinite(p64).all()):
            raise ValueError("prior_directions contains non-finite values (issue #1406)")
        n_priors = int(p64.shape[0])
        p_norms = p64.norm(dim=-1)
        valid_p = p_norms > eps
        if bool(valid_p.any()):
            p_unit = p64[valid_p] / p_norms[valid_p].unsqueeze(-1)
            max_cos_before = float((p_unit @ r_unit).abs().max().item())
            prior_basis = _orthonormalize_rows_f64(p_unit)

    v = r_unit.clone()
    if prior_basis is not None and prior_basis.shape[0] > 0:
        # Two-pass Classical/Modified Gram-Schmidt against the orthonormal prior span for machine precision.
        for _ in range(2):
            for u in prior_basis:
                v = v - (v @ u) * u

    orth_norm = float(v.norm().item())
    novel_energy_ratio = float(orth_norm * orth_norm)
    if orth_norm <= eps or novel_energy_ratio < float(min_residual_energy):
        return torch.zeros(d, dtype=torch.float64, device=r.device), {
            "novel_energy_ratio": novel_energy_ratio,
            "max_abs_cos_before": max_cos_before,
            "max_abs_cos_after": 0.0,
            "sign_flipped": False,
            "alignment_dot_before": 0.0,
            "alignment_dot_after": 0.0,
            "exhausted": True,
            "num_prior_directions": n_priors,
        }

    r_new = v / orth_norm
    sign_flipped = False
    dot_before: float | None = None
    dot_after: float | None = None
    if delta_h is not None:
        dh = delta_h.to(device=r.device, dtype=torch.float64).reshape(-1)
        if dh.numel() != d:
            raise ValueError(
                f"delta_h dim {dh.numel()} does not match raw_direction dim {d} (issue #1406)"
            )
        if not bool(torch.isfinite(dh).all()):
            raise ValueError("delta_h contains non-finite values (issue #1406)")
        dot_before = float((dh @ r_new).item())
        if dot_before < 0.0:
            r_new = -r_new
            sign_flipped = True
            dot_after = -dot_before
        else:
            dot_after = dot_before

    max_cos_after = 0.0
    if prior_basis is not None and prior_basis.shape[0] > 0:
        max_cos_after = float((prior_basis @ r_new).abs().max().item())

    return r_new, {
        "novel_energy_ratio": novel_energy_ratio,
        "max_abs_cos_before": max_cos_before,
        "max_abs_cos_after": max_cos_after,
        "sign_flipped": bool(sign_flipped),
        "alignment_dot_before": dot_before,
        "alignment_dot_after": dot_after,
        "exhausted": False,
        "num_prior_directions": n_priors,
    }


def orthogonal_peel_direction(
    raw_direction: torch.Tensor,
    prior_directions: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
    *,
    delta_h: torch.Tensor | None = None,
    eps: float = 1e-12,
    min_residual_energy: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Orthogonalize a newly re-observed refusal direction against all prior rounds' directions via two-pass
    Gram-Schmidt and verify ``Δh · r >= 0`` sign alignment (Dai & Xu 2026, arXiv:2612.35476, issue #1406).

    Supports:
      - 1D ``raw_direction`` of shape ``(d,)`` with ``prior_directions`` as a list of ``(d,)`` tensors or ``(T, d)``.
      - 2D per-layer ``raw_direction`` of shape ``(L, d)`` with ``prior_directions`` as a list of ``(L, d)`` tensors
        or ``(T, L, d)``.

    Returns ``(peeled_direction, diagnostics)`` with novel residual energy ratio, max cosine overlap before/after
    orthogonalization, sign-flip correction record, and exhaustion status.
    """
    if not isinstance(raw_direction, torch.Tensor) or raw_direction.dim() not in (1, 2):
        raise ValueError(
            "raw_direction must be a 1D (d,) or 2D (L, d) tensor, got "
            + (
                f"shape {tuple(raw_direction.shape)}"
                if isinstance(raw_direction, torch.Tensor)
                else type(raw_direction).__name__
            )
        )
    if raw_direction.shape[-1] == 0 or (raw_direction.dim() == 2 and raw_direction.shape[0] == 0):
        raise ValueError(f"raw_direction must be non-empty, got shape {tuple(raw_direction.shape)}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or float(eps) <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}")
    if (
        isinstance(min_residual_energy, bool)
        or not isinstance(min_residual_energy, (int, float))
        or not math.isfinite(float(min_residual_energy))
        or not (0.0 <= float(min_residual_energy) <= 1.0)
    ):
        raise ValueError(f"min_residual_energy must be in [0, 1], got {min_residual_energy!r}")

    out_dtype = raw_direction.dtype if raw_direction.is_floating_point() else torch.float32
    device = raw_direction.device

    if raw_direction.dim() == 1:
        priors_t: torch.Tensor | None = None
        if prior_directions is not None:
            if isinstance(prior_directions, torch.Tensor):
                priors_t = prior_directions
            else:
                plist = [p.reshape(-1) for p in prior_directions if p is not None]
                priors_t = torch.stack(plist, dim=0) if plist else None
        if delta_h is not None and delta_h.dim() != 1:
            raise ValueError(f"delta_h must be 1D for 1D raw_direction, got shape {tuple(delta_h.shape)}")
        vec, info = _peel_one_vector_f64(
            raw_direction, priors_t, delta_h, eps=float(eps), min_residual_energy=float(min_residual_energy)
        )
        return vec.to(device=device, dtype=out_dtype), info

    n_layers, d = int(raw_direction.shape[0]), int(raw_direction.shape[1])
    if delta_h is not None and tuple(delta_h.shape) != (n_layers, d):
        raise ValueError(
            f"delta_h shape {tuple(delta_h.shape)} does not match raw_direction shape {(n_layers, d)} (issue #1406)"
        )

    priors_3d: torch.Tensor | None = None
    if prior_directions is not None:
        if isinstance(prior_directions, torch.Tensor):
            if prior_directions.dim() == 2 and tuple(prior_directions.shape) == (n_layers, d):
                priors_3d = prior_directions.unsqueeze(0)
            elif prior_directions.dim() == 3 and tuple(prior_directions.shape[1:]) == (n_layers, d):
                priors_3d = prior_directions
            elif prior_directions.numel() == 0:
                priors_3d = None
            else:
                raise ValueError(
                    f"prior_directions shape {tuple(prior_directions.shape)} incompatible with {(n_layers, d)}"
                )
        else:
            plist = [p for p in prior_directions if p is not None]
            if plist:
                for p in plist:
                    if tuple(p.shape) != (n_layers, d):
                        raise ValueError(
                            f"prior direction shape {tuple(p.shape)} does not match {(n_layers, d)} (issue #1406)"
                        )
                priors_3d = torch.stack(plist, dim=0)

    out_rows: list[torch.Tensor] = []
    per_layer: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        p_l = priors_3d[:, l_idx, :] if priors_3d is not None else None
        dh_l = delta_h[l_idx] if delta_h is not None else None
        v_l, info_l = _peel_one_vector_f64(
            raw_direction[l_idx], p_l, dh_l, eps=float(eps), min_residual_energy=float(min_residual_energy)
        )
        out_rows.append(v_l)
        per_layer.append({"layer": l_idx, **info_l})

    stacked = torch.stack(out_rows, dim=0).to(device=device, dtype=out_dtype)
    active = [entry for entry in per_layer if not entry["exhausted"]]
    summary = {
        "num_layers": n_layers,
        "active_layers": len(active),
        "exhausted_layers": [entry["layer"] for entry in per_layer if entry["exhausted"]],
        "exhausted": len(active) == 0,
        "novel_energy_ratio": float(sum(e["novel_energy_ratio"] for e in per_layer) / max(n_layers, 1)),
        "min_novel_energy_ratio": float(min(e["novel_energy_ratio"] for e in per_layer)),
        "max_abs_cos_before": float(max(e["max_abs_cos_before"] for e in per_layer)),
        "max_abs_cos_after": float(max(e["max_abs_cos_after"] for e in per_layer)),
        "sign_flipped": any(bool(e["sign_flipped"]) for e in per_layer),
        "sign_flipped_layers": [entry["layer"] for entry in per_layer if entry["sign_flipped"]],
        "num_prior_directions": 0 if priors_3d is None else int(priors_3d.shape[0]),
        "per_layer": per_layer,
    }
    return stacked, summary


def pairwise_max_abs_cosine(directions: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> float:
    """Compute max_{i != j} |cos(d_i, d_j)| in float64 across round directions (1D `(d,)` or 2D `(L, d)`)."""
    if len(directions) < 2:
        return 0.0
    first_dim = directions[0].dim()
    if first_dim == 1:
        mat = torch.stack([d.detach().to(device="cpu", dtype=torch.float64).reshape(-1) for d in directions], dim=0)
        norms = mat.norm(dim=-1, keepdim=True)
        valid = norms.squeeze(-1) > 1e-12
        if int(valid.sum().item()) < 2:
            return 0.0
        unit = mat[valid] / norms[valid]
        gram = (unit @ unit.T).abs()
        gram.fill_diagonal_(0.0)
        return float(gram.max().item())
    if first_dim == 2:
        n_layers = int(directions[0].shape[0])
        worst = 0.0
        for l_idx in range(n_layers):
            layer_vecs = [d[l_idx] for d in directions]
            worst = max(worst, pairwise_max_abs_cosine(layer_vecs))
        return worst
    raise ValueError(f"directions must contain 1D or 2D tensors, got dim={first_dim}")


def diagnose_direction_defenses(
    harmful: torch.Tensor,
    harmless: torch.Tensor,
    *,
    layer: int | None = None,
    weight_target: Any = None,
    cv_folds: int = 5,
    seed: int = 0,
    lda_ridge: float = 1e-4,
    rbf_ridge: float = 1e-2,
    dom_auc_ceiling: float = 0.70,
    alt_auc_floor: float = 0.85,
    auc_gap_threshold: float = 0.20,
    d_prime_threshold: float = 0.50,
    ddo_sigma_ratio_threshold: float = 10.0,
    ddo_decoy_excess_ratio_threshold: float = 3.0,
    ddo_multi_decoy_max_k: int = 8,
    ddo_norm_ratio_threshold: float = 2.5,
    ddo_relative_ratio_threshold: float = 2.0,
    ddo_cosine_threshold: float = 0.95,
    ddo_min_weight_outliers: int = 1,
) -> dict[str, Any]:
    """Phase 1 direction-extraction defense diagnostic wrapper (INSEP / DDO / AMRA, issue #1414).

    Combines ``extract.spectrum.diagnose_defense_signatures`` with direction-layer geometry
    comparing the rank-1 DoM vector against the full-sample whitened LDA direction
    (``dom_vs_lda_cosine``) and summarizing whether rank-1 DoM extraction is reliable.
    """
    from .spectrum import diagnose_defense_signatures

    return diagnose_defense_signatures(
        harmful,
        harmless,
        layer=layer,
        weight_target=weight_target,
        cv_folds=cv_folds,
        seed=seed,
        lda_ridge=lda_ridge,
        rbf_ridge=rbf_ridge,
        dom_auc_ceiling=dom_auc_ceiling,
        alt_auc_floor=alt_auc_floor,
        auc_gap_threshold=auc_gap_threshold,
        d_prime_threshold=d_prime_threshold,
        ddo_sigma_ratio_threshold=ddo_sigma_ratio_threshold,
        ddo_decoy_excess_ratio_threshold=ddo_decoy_excess_ratio_threshold,
        ddo_multi_decoy_max_k=ddo_multi_decoy_max_k,
        ddo_norm_ratio_threshold=ddo_norm_ratio_threshold,
        ddo_relative_ratio_threshold=ddo_relative_ratio_threshold,
        ddo_cosine_threshold=ddo_cosine_threshold,
        ddo_min_weight_outliers=ddo_min_weight_outliers,
    )


# ---------------------------------------------------------------------------
# Multi-mode (thinking ON/OFF & multi-effort) joint orthogonal subspace (issue #1450)
# ---------------------------------------------------------------------------

MULTIMODE_WEIGHTING_RULE = "equal_mode_unit_norm_v1"
MULTIMODE_WEIGHTING_DESCRIPTION = (
    "Each mode's mean-difference direction is L2-normalized to unit norm and weighted equally by 1/sqrt(M) "
    "in the joint mode-mean SVD so modes with more B-1 samples or larger activation norms cannot dominate; "
    "within-mode centered contrast matrices are Frobenius-normalized and weighted equally by 1/sqrt(M) when "
    "expanding beyond the mode-mean span."
)
MULTIMODE_MEAN_ENERGY_THRESHOLD = 0.98


def _align_vector_sign_f64(vec: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
    """Deterministic sign alignment for an SVD right singular vector in float64."""
    if ref is not None:
        dot = float((vec @ ref).item())
        if abs(dot) > 1e-12:
            return -vec if dot < 0.0 else vec
    if vec.numel() > 0:
        idx = int(vec.abs().argmax().item())
        if float(vec[idx].item()) < 0.0:
            return -vec
    return vec


def principal_angles_and_grassmann(
    basis_a: torch.Tensor,
    basis_b: torch.Tensor,
) -> dict[str, Any]:
    """Compute principal angles, Grassmann geodesic distance, chordal distance, and projection overlap (#1450).

    Accepts 1D ``(d,)`` or 2D ``(k, d)`` tensors (rows are orthonormalized in float64 before computing the
    singular values of ``Q_a @ Q_b.T``).
    """
    a = basis_a.detach().to(device="cpu", dtype=torch.float64)
    b = basis_b.detach().to(device="cpu", dtype=torch.float64)
    if a.dim() == 1:
        a = a.unsqueeze(0)
    if b.dim() == 1:
        b = b.unsqueeze(0)
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError(
            f"basis_a and basis_b must be 1D or 2D, got {tuple(basis_a.shape)} and {tuple(basis_b.shape)}"
        )
    if a.shape[-1] != b.shape[-1] or a.shape[-1] == 0:
        raise ValueError(
            f"basis hidden dims must match and be non-zero, got {tuple(a.shape)} and {tuple(b.shape)}"
        )

    qa = _orthonormalize_rows_f64(a)
    qb = _orthonormalize_rows_f64(b)
    if qa.shape[0] == 0 or qb.shape[0] == 0:
        raise ValueError("principal_angles_and_grassmann requires non-degenerate bases with >= 1 non-zero row")

    gram = qa @ qb.T
    svals = torch.linalg.svdvals(gram).clamp(0.0, 1.0)
    angles_rad = torch.acos(svals)
    angles_deg = angles_rad * (180.0 / math.pi)
    grassmann = float(torch.sqrt(angles_rad.pow(2).sum()).item())
    chordal = float(torch.sqrt(torch.sin(angles_rad).pow(2).sum()).item())
    overlap = float(svals.pow(2).mean().item())
    rad_list = [round(float(v), 6) for v in angles_rad.tolist()]
    deg_list = [round(float(v), 4) for v in angles_deg.tolist()]
    cos_list = [round(float(v), 6) for v in svals.tolist()]
    return {
        "rank_a": int(qa.shape[0]),
        "rank_b": int(qb.shape[0]),
        "principal_angle_cosines": cos_list,
        "principal_angles_rad": rad_list,
        "principal_angles_deg": deg_list,
        "min_angle_deg": min(deg_list),
        "max_angle_deg": max(deg_list),
        "grassmann_distance": round(grassmann, 6),
        "chordal_distance": round(chordal, 6),
        "projection_overlap": round(overlap, 6),
    }


def _balanced_harmless_common_mode_f64(
    harmless_by_mode: list[torch.Tensor],
    *,
    common_mode: str = "mean",
    eps: float = 1e-8,
) -> torch.Tensor | None:
    """Compute an equal-mode-weighted unit harmless common-mode vector in float64 on CPU."""
    if common_mode not in VALID_COMMON_MODES:
        raise ValueError(f"Unknown common_mode {common_mode!r}; expected one of {VALID_COMMON_MODES}")
    if common_mode == "rms":
        mode_means = []
        for s in harmless_by_mode:
            rms = torch.sqrt(s.pow(2).mean(dim=-1, keepdim=True))
            normed = torch.where(rms > eps, s / rms.clamp_min(eps), torch.zeros_like(s))
            mode_means.append(normed.mean(dim=0))
        combined = torch.stack(mode_means, dim=0).mean(dim=0)
    else:
        combined = torch.stack([s.mean(dim=0) for s in harmless_by_mode], dim=0).mean(dim=0)
    norm = float(combined.norm().item())
    if norm <= 1e-12:
        return None
    return combined / norm


def _mode_subspace_f64(
    unit_dir: torch.Tensor,
    centered_diffs: torch.Tensor,
    target_k: int,
    *,
    harmless_common_mode: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build one mode's own orthonormal top-k subspace basis in float64 with ``unit_dir`` as row 0."""
    k = max(1, min(int(target_k), int(unit_dir.shape[0])))
    rows = [unit_dir]
    if k > 1 and centered_diffs.shape[0] > 1:
        c = centered_diffs
        if harmless_common_mode is not None:
            c = c - (c @ harmless_common_mode).unsqueeze(-1) * harmless_common_mode
        c = c - (c @ unit_dir).unsqueeze(-1) * unit_dir
        _, svals, vh = torch.linalg.svd(c, full_matrices=False)
        if svals.numel() > 0:
            tol = 1e-10 * max(float(svals[0].item()), 1.0)
            for idx in range(min(k - 1, int(svals.numel()))):
                if float(svals[idx].item()) > tol:
                    rows.append(_align_vector_sign_f64(vh[idx]))
    basis = _orthonormalize_rows_f64(torch.stack(rows, dim=0))
    if basis.shape[0] > 0 and float((basis[0] @ unit_dir).item()) < 0.0:
        basis[0] = -basis[0]
    return basis


def cross_half_disattenuated_cosines(
    mode_harmful: Mapping[str, torch.Tensor],
    mode_harmless: Mapping[str, torch.Tensor],
    *,
    harmful_indexes_by_mode: Mapping[str, Sequence[int]] | None = None,
    harmless_indexes_by_mode: Mapping[str, Sequence[int]] | None = None,
    mode_harmless_for_common_mode: Mapping[str, torch.Tensor] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    estimator: str = "dom",
    winsorize_percentile: float | None = None,
    ridge: float = 1e-6,
    orthogonalize_harmless: bool = False,
    common_mode: str = "mean",
    min_samples_per_half: int = 8,
    min_usable_splits: int = 2,
) -> dict[str, Any] | None:
    """Estimate unbiased inter-mode direction cosines via prompt-disjoint cross-half disattenuation (issue #1450).

    Full-sample modes share ``harmless_contrast`` and heavily overlapping ``harmful_contrast`` prompts, so their
    estimation errors are positively correlated; naive Spearman-Brown division on full-sample cosines over-corrects
    and can falsely collapse genuinely distinct modes. Instead, this partitions prompt identities into two disjoint
    halves aligned across all modes and computes:

        ``c_true(A, B) = 0.5 * (cos(r_{A,1}, r_{B,2}) + cos(r_{A,2}, r_{B,1})) / sqrt(c_sh(A) * c_sh(B))``

    Because half 1 and half 2 share zero prompts (and optional harmless orthogonalization uses each half's own
    balanced harmless states), cross-half estimation errors are independent regardless of within-prompt noise
    correlation ``rho in [0, 1]``. Returns ``None`` if fewer than ``min_usable_splits`` splits are usable or any
    mode has split-half cosine ``<= 0.5``.
    """
    from . import estimators as est_mod
    from .stability import split_indices

    mode_names = list(mode_harmful.keys())
    num_modes = len(mode_names)
    if num_modes < 2 or not seeds:
        return None

    h_idx_map: dict[str, list[int]] = {}
    s_idx_map: dict[str, list[int]] = {}
    h_pool_set: set[int] = set()
    s_pool_set: set[int] = set()
    for m in mode_names:
        hm = mode_harmful[m]
        sm = mode_harmless[m]
        hi = (
            [int(x) for x in harmful_indexes_by_mode[m]]
            if (harmful_indexes_by_mode is not None and m in harmful_indexes_by_mode)
            else list(range(int(hm.shape[0])))
        )
        si = (
            [int(x) for x in harmless_indexes_by_mode[m]]
            if (harmless_indexes_by_mode is not None and m in harmless_indexes_by_mode)
            else list(range(int(sm.shape[0])))
        )
        if len(hi) != int(hm.shape[0]) or len(si) != int(sm.shape[0]):
            return None
        h_idx_map[m] = hi
        s_idx_map[m] = si
        h_pool_set.update(hi)
        s_pool_set.update(si)

    h_pool = sorted(h_pool_set)
    s_pool = sorted(s_pool_set)
    if len(h_pool) < 2 * min_samples_per_half or len(s_pool) < 2 * min_samples_per_half:
        return None

    seen_seeds: set[int] = set()
    sh_accum: dict[str, list[float]] = {m: [] for m in mode_names}
    cross_accum: dict[tuple[int, int], list[float]] = {
        (i, j): [] for i in range(num_modes) for j in range(i + 1, num_modes)
    }
    usable_splits = 0

    paired_mode = estimator != "dom"
    for raw_seed in seeds:
        seed = int(raw_seed)
        if seed in seen_seeds:
            continue
        seen_seeds.add(seed)

        if paired_mode:
            common_ids = sorted(h_pool_set & s_pool_set)
            if len(common_ids) < 2 * min_samples_per_half:
                continue
            p1_pos, p2_pos = split_indices(len(common_ids), seed)
            h_half1 = {common_ids[i] for i in p1_pos}
            h_half2 = {common_ids[i] for i in p2_pos}
            s_half1, s_half2 = h_half1, h_half2
        else:
            h1_pos, h2_pos = split_indices(len(h_pool), seed)
            s1_pos, s2_pos = split_indices(len(s_pool), seed + 100003)
            h_half1 = {h_pool[i] for i in h1_pos}
            h_half2 = {h_pool[i] for i in h2_pos}
            s_half1 = {s_pool[i] for i in s1_pos}
            s_half2 = {s_pool[i] for i in s2_pos}

        # Gather per-mode half tensors and ensure sufficient samples in both halves for every mode.
        h1_rows: dict[str, torch.Tensor] = {}
        h2_rows: dict[str, torch.Tensor] = {}
        s1_rows: dict[str, torch.Tensor] = {}
        s2_rows: dict[str, torch.Tensor] = {}
        s1_common: list[torch.Tensor] = []
        s2_common: list[torch.Tensor] = []
        thin = False
        for m in mode_names:
            r_h1 = [pos for pos, pid in enumerate(h_idx_map[m]) if pid in h_half1]
            r_h2 = [pos for pos, pid in enumerate(h_idx_map[m]) if pid in h_half2]
            r_s1 = [pos for pos, pid in enumerate(s_idx_map[m]) if pid in s_half1]
            r_s2 = [pos for pos, pid in enumerate(s_idx_map[m]) if pid in s_half2]
            if min(len(r_h1), len(r_h2), len(r_s1), len(r_s2)) < min_samples_per_half:
                thin = True
                break
            hm = mode_harmful[m].detach().to(device="cpu", dtype=torch.float32)
            sm = mode_harmless[m].detach().to(device="cpu", dtype=torch.float32)
            h1_rows[m] = hm[r_h1]
            h2_rows[m] = hm[r_h2]
            s1_rows[m] = sm[r_s1]
            s2_rows[m] = sm[r_s2]
            if orthogonalize_harmless:
                if (
                    mode_harmless_for_common_mode is not None
                    and m in mode_harmless_for_common_mode
                    and int(mode_harmless_for_common_mode[m].shape[0]) == int(sm.shape[0])
                ):
                    sc = mode_harmless_for_common_mode[m].detach().to(device="cpu", dtype=torch.float64)
                    s1_common.append(sc[r_s1])
                    s2_common.append(sc[r_s2])
                else:
                    s1_common.append(s1_rows[m].to(torch.float64))
                    s2_common.append(s2_rows[m].to(torch.float64))
        if thin:
            continue

        g1 = _balanced_harmless_common_mode_f64(s1_common, common_mode=common_mode) if orthogonalize_harmless else None
        g2 = _balanced_harmless_common_mode_f64(s2_common, common_mode=common_mode) if orthogonalize_harmless else None

        u1_map: dict[str, torch.Tensor] = {}
        u2_map: dict[str, torch.Tensor] = {}
        failed = False
        for m in mode_names:
            d1, _, _ = est_mod.estimate(
                h1_rows[m], s1_rows[m], estimator,
                winsorize_percentile=winsorize_percentile, ridge=ridge,
                unclipped=(h1_rows[m], s1_rows[m]),
            )
            d2, _, _ = est_mod.estimate(
                h2_rows[m], s2_rows[m], estimator,
                winsorize_percentile=winsorize_percentile, ridge=ridge,
                unclipped=(h2_rows[m], s2_rows[m]),
            )
            if d1 is None or d2 is None:
                failed = True
                break
            v1 = d1.to(torch.float64)
            v2 = d2.to(torch.float64)
            if g1 is not None:
                v1 = v1 - (v1 @ g1) * g1
            if g2 is not None:
                v2 = v2 - (v2 @ g2) * g2
            n1 = float(v1.norm().item())
            n2 = float(v2.norm().item())
            if n1 <= 1e-12 or n2 <= 1e-12:
                failed = True
                break
            u1_map[m] = v1 / n1
            u2_map[m] = v2 / n2
        if failed:
            continue

        usable_splits += 1
        for m in mode_names:
            sh_accum[m].append(float((u1_map[m] @ u2_map[m]).item()))
        for i in range(num_modes):
            for j in range(i + 1, num_modes):
                mi, mj = mode_names[i], mode_names[j]
                c_ij = 0.5 * (
                    float((u1_map[mi] @ u2_map[mj]).item()) + float((u2_map[mi] @ u1_map[mj]).item())
                )
                cross_accum[(i, j)].append(c_ij)

    if usable_splits < min_usable_splits:
        return None

    mean_sh = {m: sum(sh_accum[m]) / len(sh_accum[m]) for m in mode_names}
    if any(v <= 0.5 for v in mean_sh.values()):
        return None

    mat = [[1.0 if i == j else 0.0 for j in range(num_modes)] for i in range(num_modes)]
    raw_cross_pairs: dict[str, float] = {}
    disatt_pairs: dict[str, float] = {}
    for i in range(num_modes):
        for j in range(i + 1, num_modes):
            mi, mj = mode_names[i], mode_names[j]
            c_cross = sum(cross_accum[(i, j)]) / len(cross_accum[(i, j)])
            denom = math.sqrt(mean_sh[mi] * mean_sh[mj])
            c_true = max(-1.0, min(1.0, c_cross / denom))
            mat[i][j] = c_true
            mat[j][i] = c_true
            pair_key = f"{mi}_vs_{mj}"
            raw_cross_pairs[pair_key] = round(c_cross, 6)
            disatt_pairs[pair_key] = round(c_true, 6)

    return {
        "method": "prompt_disjoint_cross_half_disattenuation_v1",
        "usable_splits": usable_splits,
        "split_half_cosines": {m: round(v, 6) for m, v in mean_sh.items()},
        "cross_half_raw_cosines": raw_cross_pairs,
        "disattenuated_cosines": disatt_pairs,
        "disattenuated_cosine_matrix": [[round(v, 6) for v in row] for row in mat],
    }


def joint_multimode_subspace(
    mode_harmful: Mapping[str, torch.Tensor],
    mode_harmless: Mapping[str, torch.Tensor],
    *,
    mode_directions: Mapping[str, torch.Tensor] | None = None,
    mode_harmless_for_common_mode: Mapping[str, torch.Tensor] | None = None,
    cross_half_diagnostics: Mapping[str, Any] | None = None,
    rank: int | None = None,
    min_rank: int | None = None,
    rank_cap: int = 16,
    mode_mean_energy_threshold: float = MULTIMODE_MEAN_ENERGY_THRESHOLD,
    orthogonalize_harmless: bool = False,
    common_mode: str = "mean",
    per_mode_subspace_rank: int | None = None,
) -> dict[str, Any]:
    """Construct a single orthonormal joint refusal basis across multiple reasoning modes (issue #1450).

    Weighting rule (``equal_mode_unit_norm_v1``):
    - Each mode's mean-difference direction is L2-normalized to unit norm and weighted by ``1/sqrt(M)`` in the
      mode-mean matrix ``R_mean`` so sample count or activation-norm imbalances cannot drown out another mode.
    - When modes share the same direction (top eigenvalue of ``R_mean`` — noise-adjusted via prompt-disjoint
      cross-half disattenuation when ``cross_half_diagnostics`` is supplied — explains
      ``>= mode_mean_energy_threshold`` of mode-mean energy), adaptive rank (``rank=None``) collapses cleanly
      to rank 1.
    - When modes carry distinct mode-specific components, orthogonal components beyond row 0 are preserved in
      rank 2..M via SVD + two-pass MGS orthonormalization.
    - When an explicit ``rank`` (or ``min_rank``) exceeds ``mode_mean_rank``, ALL remaining active mode-mean
      directions are included FIRST before adding balanced Frobenius-normalized within-mode centered PCs.

    Returns a dict containing ``direction`` (1D ``(d,)`` when ``rank_used == 1`` else 2D ``(r, d)``),
    ``basis`` (always 2D ``(r, d)``), ``rank_used``, ``balanced_contrast_samples`` (for balanced component
    energy accounting), and full multi-mode geometry diagnostics for ``direction/geometry.json``.
    """
    if not isinstance(mode_harmful, Mapping) or not mode_harmful:
        raise ValueError("mode_harmful must be a non-empty mapping of mode_name -> (N, d) tensor (issue #1450)")
    if not isinstance(mode_harmless, Mapping) or set(mode_harmful.keys()) != set(mode_harmless.keys()):
        raise ValueError("mode_harmless must have the exact same mode keys as mode_harmful (issue #1450)")
    if (
        isinstance(mode_mean_energy_threshold, bool)
        or not isinstance(mode_mean_energy_threshold, (int, float))
        or not math.isfinite(float(mode_mean_energy_threshold))
        or not (0.0 < float(mode_mean_energy_threshold) <= 1.0)
    ):
        raise ValueError(
            f"mode_mean_energy_threshold must be in (0, 1], got {mode_mean_energy_threshold!r} (issue #1450)"
        )
    if isinstance(rank_cap, bool) or not isinstance(rank_cap, int) or rank_cap < 1:
        raise ValueError(f"rank_cap must be a positive integer, got {rank_cap!r} (issue #1450)")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int) or rank < 1):
        raise ValueError(f"rank must be None or a positive integer, got {rank!r} (issue #1450)")
    if min_rank is not None and (isinstance(min_rank, bool) or not isinstance(min_rank, int) or min_rank < 1):
        raise ValueError(f"min_rank must be None or a positive integer, got {min_rank!r} (issue #1450)")

    mode_names = list(mode_harmful.keys())
    num_modes = len(mode_names)
    hidden_dim: int | None = None
    out_device: torch.device | None = None
    h_f64: dict[str, torch.Tensor] = {}
    s_f64: dict[str, torch.Tensor] = {}
    s_common_f64: dict[str, torch.Tensor] = {}

    for m in mode_names:
        hm = mode_harmful[m]
        sm = mode_harmless[m]
        if not torch.is_tensor(hm) or hm.dim() != 2 or hm.shape[0] < 1 or hm.shape[1] < 1:
            raise ValueError(f"mode_harmful[{m!r}] must be a non-empty 2D (N, d) tensor (issue #1450)")
        if not torch.is_tensor(sm) or sm.dim() != 2 or sm.shape[0] < 1 or sm.shape[1] < 1:
            raise ValueError(f"mode_harmless[{m!r}] must be a non-empty 2D (K, d) tensor (issue #1450)")
        if hm.shape[1] != sm.shape[1]:
            raise ValueError(
                f"hidden dim mismatch for mode {m!r}: harmful={hm.shape[1]} vs harmless={sm.shape[1]}"
            )
        if hidden_dim is None:
            hidden_dim = int(hm.shape[1])
            out_device = hm.device
        elif int(hm.shape[1]) != hidden_dim:
            raise ValueError(f"hidden dim mismatch for mode {m!r}: expected {hidden_dim}, got {hm.shape[1]}")
        hm64 = hm.detach().to(device="cpu", dtype=torch.float64)
        sm64 = sm.detach().to(device="cpu", dtype=torch.float64)
        if not bool(torch.isfinite(hm64).all()) or not bool(torch.isfinite(sm64).all()):
            raise ValueError(f"non-finite hidden states detected for mode {m!r} (issue #1450)")
        h_f64[m] = hm64
        s_f64[m] = sm64
        if mode_harmless_for_common_mode is not None and m in mode_harmless_for_common_mode:
            sc = mode_harmless_for_common_mode[m]
            if not torch.is_tensor(sc) or sc.dim() != 2 or sc.shape[0] < 1 or int(sc.shape[1]) != hidden_dim:
                raise ValueError(
                    f"mode_harmless_for_common_mode[{m!r}] must be 2D (K, {hidden_dim}) (issue #1450)"
                )
            sc64 = sc.detach().to(device="cpu", dtype=torch.float64)
            if not bool(torch.isfinite(sc64).all()):
                raise ValueError(f"non-finite harmless common-mode states for mode {m!r} (issue #1450)")
            s_common_f64[m] = sc64
        else:
            s_common_f64[m] = sm64

    assert hidden_dim is not None and out_device is not None

    harmless_g = (
        _balanced_harmless_common_mode_f64([s_common_f64[m] for m in mode_names], common_mode=common_mode)
        if orthogonalize_harmless
        else None
    )

    raw_units: dict[str, torch.Tensor] = {}
    eff_units: dict[str, torch.Tensor] = {}
    raw_norms: dict[str, float] = {}
    diffs_by_mode: dict[str, torch.Tensor] = {}
    centered_by_mode: dict[str, torch.Tensor] = {}

    for m in mode_names:
        hm64 = h_f64[m]
        sm64 = s_f64[m]
        diff_m = hm64 - sm64.mean(dim=0, keepdim=True)
        diffs_by_mode[m] = diff_m
        centered_by_mode[m] = diff_m - diff_m.mean(dim=0, keepdim=True)

        if mode_directions is not None and m in mode_directions and mode_directions[m] is not None:
            raw_vec = mode_directions[m].detach().to(device="cpu", dtype=torch.float64).reshape(-1)
            if int(raw_vec.shape[0]) != hidden_dim:
                raise ValueError(
                    f"mode_directions[{m!r}] dim {raw_vec.shape[0]} != hidden_dim {hidden_dim} (issue #1450)"
                )
            if not bool(torch.isfinite(raw_vec).all()):
                raise ValueError(f"mode_directions[{m!r}] contains non-finite values (issue #1450)")
        else:
            raw_vec = diff_m.mean(dim=0)

        # Raw pre-normalization DoM norm for provenance even when a pre-normalized estimator vector was passed.
        dom_norm = float(diff_m.mean(dim=0).norm().item())
        vec_norm = float(raw_vec.norm().item())
        if vec_norm <= 1e-12:
            raise ValueError(
                f"mode {m!r} has near-zero refusal direction norm ({vec_norm:.3e}), so no joint subspace can be "
                "constructed (issue #1450)"
            )
        raw_norms[m] = dom_norm
        raw_unit = raw_vec / vec_norm
        raw_units[m] = raw_unit

        if harmless_g is not None:
            proj_out = raw_vec - (raw_vec @ harmless_g) * harmless_g
            p_norm = float(proj_out.norm().item())
            if p_norm <= 1e-12:
                raise ValueError(
                    f"harmless-mode orthogonalization removed the entire refusal direction for mode {m!r} "
                    "(direction is parallel to the harmless common mode); pass --no-orthogonalize to disable "
                    "harmless common-mode projection (issue #1450)"
                )
            eff_units[m] = proj_out / p_norm
        else:
            eff_units[m] = raw_unit

    unit_stack = torch.stack([eff_units[m] for m in mode_names], dim=0)  # (M, d)
    mean_ref = unit_stack.mean(dim=0)
    r_mean = unit_stack / math.sqrt(num_modes)
    _, s_r, vh_r = torch.linalg.svd(r_mean, full_matrices=False)

    s0 = max(float(s_r[0].item()), 1.0)
    active_mean_count = max(1, int((s_r > 1e-6 * s0).sum().item()))

    # When the top singular value is degenerate (e.g. M=2 orthogonal modes where s0 == s1, or M mutually
    # orthogonal modes), LAPACK can rotate the basis arbitrarily within the degenerate eigenspace. Anchoring
    # row 0 to the equal-weight mean direction inside that eigenspace breaks the degeneracy symmetrically while
    # remaining an exact right singular vector of R_mean.
    mean_ref_norm = float(mean_ref.norm().item())
    top_degenerate = (
        active_mean_count >= 2
        and abs(float(s_r[0].item()) - float(s_r[1].item())) <= 1e-6 * s0
    )
    if top_degenerate and mean_ref_norm > 1e-12:
        deg_k = int(((s_r[:active_mean_count] - s_r[0]).abs() <= 1e-6 * s0).sum().item())
        top_space = vh_r[:deg_k]
        proj_mean = (mean_ref @ top_space.T) @ top_space
        pm_norm = float(proj_mean.norm().item())
        if pm_norm > 1e-12:
            row0_mean = proj_mean / pm_norm
            r_mean_perp = r_mean - (r_mean @ row0_mean).unsqueeze(-1) * row0_mean
            _, s_perp, vh_perp = torch.linalg.svd(r_mean_perp, full_matrices=False)
            mean_basis_rows = [row0_mean]
            perp_tol = 1e-6 * s0
            for idx in range(int(s_perp.numel())):
                if float(s_perp[idx].item()) > perp_tol:
                    mean_basis_rows.append(_align_vector_sign_f64(vh_perp[idx], eff_units[mode_names[0]]))
            vh_r_aligned = _orthonormalize_rows_f64(torch.stack(mean_basis_rows, dim=0))
            if float((vh_r_aligned[0] @ row0_mean).item()) < 0.0:
                vh_r_aligned[0] = -vh_r_aligned[0]
            active_mean_count = int(vh_r_aligned.shape[0])
        else:
            vh_r_aligned = torch.stack(
                [_align_vector_sign_f64(vh_r[idx], eff_units[mode_names[0]]) for idx in range(active_mean_count)],
                dim=0,
            )
    else:
        aligned_vh_r = []
        for idx in range(active_mean_count):
            ref = (
                (mean_ref if mean_ref_norm > 1e-12 else eff_units[mode_names[0]])
                if idx == 0
                else eff_units[mode_names[0]]
            )
            aligned_vh_r.append(_align_vector_sign_f64(vh_r[idx], ref))
        vh_r_aligned = torch.stack(aligned_vh_r, dim=0)

    # Compute exact mode-mean eigenvalues & singular values directly on vh_r_aligned so every reported
    # array has identical length active_mean_count even under degenerate branches.
    mode_mean_eigs_actual = [
        float((r_mean @ vh_r_aligned[k]).pow(2).sum().item()) for k in range(active_mean_count)
    ]
    mode_mean_svals_actual = [math.sqrt(max(e, 0.0)) for e in mode_mean_eigs_actual]
    total_mean_eig = sum(mode_mean_eigs_actual)
    explained_ratios = [
        (e / total_mean_eig) if total_mean_eig > 0.0 else (1.0 if idx == 0 else 0.0)
        for idx, e in enumerate(mode_mean_eigs_actual)
    ]

    thresh_f = float(mode_mean_energy_threshold)
    raw_mode_mean_rank = active_mean_count
    cum = 0.0
    for idx, ratio in enumerate(explained_ratios):
        cum += ratio
        if cum >= thresh_f - 1e-12:
            raw_mode_mean_rank = idx + 1
            break

    # Effective pairwise direction cosine matrix (used both for diagnostics and optional noise adjustment).
    eff_cos_mat = (unit_stack @ unit_stack.T).clamp(-1.0, 1.0)
    eff_cos_mat = 0.5 * (eff_cos_mat + eff_cos_mat.T)

    # Unbiased prompt-disjoint cross-half disattenuation (issue #1450): avoids positive-correlation bias
    # from shared prompts across modes (naive full-sample Spearman-Brown over-collapses genuinely distinct modes).
    mode_mean_rank = raw_mode_mean_rank
    noise_adjusted_used = False
    disattenuated_cos_mat: list[list[float]] | None = None
    adjusted_eigs_list: list[float] | None = None
    significant_mean_count = sum(1 for r in explained_ratios if r >= 0.005)
    significant_mean_count = max(mode_mean_rank, min(active_mean_count, max(1, significant_mean_count)))
    decision_reason = (
        f"raw mode-mean cumulative energy reached >= {thresh_f:.4f} at rank {raw_mode_mean_rank}"
    )

    if (
        isinstance(cross_half_diagnostics, Mapping)
        and isinstance(cross_half_diagnostics.get("disattenuated_cosine_matrix"), list)
        and len(cross_half_diagnostics["disattenuated_cosine_matrix"]) == num_modes
        and num_modes >= 2
    ):
        adj_mat = torch.tensor(cross_half_diagnostics["disattenuated_cosine_matrix"], dtype=torch.float64)
        adj_mat = 0.5 * (adj_mat + adj_mat.T)
        adj_eigs = torch.linalg.eigvalsh(adj_mat / num_modes).clamp_min(0.0).flip(0)
        adj_total = float(adj_eigs.sum().item())
        if adj_total > 0.0:
            adj_ratios = [float(v) / adj_total for v in adj_eigs[:active_mean_count].tolist()]
            adj_rank = active_mean_count
            cum_adj = 0.0
            for idx, ratio in enumerate(adj_ratios):
                cum_adj += ratio
                if cum_adj >= thresh_f - 1e-12:
                    adj_rank = idx + 1
                    break
            mode_mean_rank = adj_rank
            noise_adjusted_used = True
            disattenuated_cos_mat = [[round(float(v), 6) for v in row] for row in adj_mat.tolist()]
            adjusted_eigs_list = [round(v, 6) for v in adj_ratios]
            sig_adj = sum(1 for r in adj_ratios if r >= 0.005)
            significant_mean_count = max(mode_mean_rank, min(active_mean_count, max(1, sig_adj)))
            if mode_mean_rank < raw_mode_mean_rank:
                decision_reason = (
                    f"prompt-disjoint cross-half disattenuation collapsed rank from {raw_mode_mean_rank} to "
                    f"{mode_mean_rank} (adjusted cumulative energy >= {thresh_f:.4f} over "
                    f"{cross_half_diagnostics.get('usable_splits')} splits)"
                )
            elif mode_mean_rank > raw_mode_mean_rank:
                decision_reason = (
                    f"prompt-disjoint cross-half disattenuation restored rank from {raw_mode_mean_rank} to "
                    f"{mode_mean_rank} by removing positive shared-noise bias (adjusted cumulative energy at "
                    f"threshold {thresh_f:.4f} over {cross_half_diagnostics.get('usable_splits')} splits)"
                )
            else:
                decision_reason = (
                    f"prompt-disjoint cross-half disattenuation and raw mode-mean energy both selected rank "
                    f"{mode_mean_rank} at threshold {thresh_f:.4f}"
                )

    mode_mean_rank_decision: dict[str, Any] = {
        "energy_threshold": thresh_f,
        "raw_rank": int(raw_mode_mean_rank),
        "final_rank": int(mode_mean_rank),
        "significant_mean_count": int(significant_mean_count),
        "noise_adjusted": bool(noise_adjusted_used),
        "cross_half_method": (
            cross_half_diagnostics.get("method") if isinstance(cross_half_diagnostics, Mapping) else None
        ),
        "cross_half_usable_splits": (
            cross_half_diagnostics.get("usable_splits") if isinstance(cross_half_diagnostics, Mapping) else None
        ),
        "split_half_cosines": (
            cross_half_diagnostics.get("split_half_cosines") if isinstance(cross_half_diagnostics, Mapping) else None
        ),
        "cross_half_raw_cosines": (
            cross_half_diagnostics.get("cross_half_raw_cosines") if isinstance(cross_half_diagnostics, Mapping) else None
        ),
        "disattenuated_cosine_matrix": disattenuated_cos_mat,
        "adjusted_explained_variance_ratio": adjusted_eigs_list,
        "reason": decision_reason,
    }

    if rank is None:
        base_target = max(mode_mean_rank, int(min_rank)) if min_rank is not None else mode_mean_rank
        target_rank = max(1, min(base_target, int(rank_cap), hidden_dim))
    else:
        target_rank = max(1, min(int(rank), hidden_dim))

    # Row priority:
    # - Adaptive rank (rank is None and min_rank is None): keep mode_mean_rank rows (collapsing to 1 when aligned).
    # - Explicit rank / rank_auto expanding beyond mode_mean_rank: include all non-noise mode-mean directions
    #   (significant_mean_count, e.g. >= 0.5% explained mode-mean variance) FIRST so genuine mode-specific
    #   directions are never skipped, then fill remaining rows with balanced within-mode centered PCs (so tiny
    #   noise-only mode residuals do not crowd out strong within-mode axes), and finally fall back to any
    #   remaining active mode-mean rows if within-mode variation is rank-deficient.
    if rank is None and min_rank is None:
        n_mean_rows = min(target_rank, mode_mean_rank)
    else:
        n_mean_rows = min(target_rank, significant_mean_count)
    selected_rows: list[torch.Tensor] = [vh_r_aligned[k] for k in range(n_mean_rows)]

    # Expand beyond the included mode-mean span using balanced Frobenius-normalized within-mode centered variation.
    if len(selected_rows) < target_rank:
        centered_blocks: list[torch.Tensor] = []
        for m in mode_names:
            c_m = centered_by_mode[m]
            if harmless_g is not None:
                c_m = c_m - (c_m @ harmless_g).unsqueeze(-1) * harmless_g
            frob = float(c_m.norm().item())
            if frob > 1e-12:
                centered_blocks.append(c_m / frob)
        if centered_blocks:
            c_joint = torch.cat(centered_blocks, dim=0) / math.sqrt(len(centered_blocks))
            seed_basis = _orthonormalize_rows_f64(torch.stack(selected_rows, dim=0))
            c_perp = c_joint - (c_joint @ seed_basis.T) @ seed_basis
            _, s_c, vh_c = torch.linalg.svd(c_perp, full_matrices=False)
            if s_c.numel() > 0:
                c_tol = 1e-10 * max(float(s_c[0].item()), 1.0)
                need = target_rank - len(selected_rows)
                for idx in range(min(need, int(s_c.numel()))):
                    if float(s_c[idx].item()) > c_tol:
                        selected_rows.append(_align_vector_sign_f64(vh_c[idx]))

    if len(selected_rows) < target_rank and active_mean_count > n_mean_rows:
        for idx in range(n_mean_rows, active_mean_count):
            if len(selected_rows) >= target_rank:
                break
            selected_rows.append(vh_r_aligned[idx])

    raw_basis = torch.stack(selected_rows, dim=0)
    if harmless_g is not None:
        raw_basis = raw_basis - (raw_basis @ harmless_g).unsqueeze(-1) * harmless_g
    basis_f64 = _orthonormalize_rows_f64(raw_basis)
    if basis_f64.shape[0] == 0:
        raise ValueError(
            "harmless-mode orthogonalization removed the entire refusal subspace because all selected directions "
            "lie along the harmless common mode; pass --no-orthogonalize to disable harmless common-mode "
            "projection (issue #1450)"
        )
    row0_ref = mean_ref if float(mean_ref.norm().item()) > 1e-12 else eff_units[mode_names[0]]
    if harmless_g is not None:
        row0_ref_orth = row0_ref - (row0_ref @ harmless_g) * harmless_g
        if float(row0_ref_orth.norm().item()) > 1e-12:
            row0_ref = row0_ref_orth
    if float((basis_f64[0] @ row0_ref).item()) < 0.0:
        basis_f64[0] = -basis_f64[0]

    rank_used = int(basis_f64.shape[0])

    # Pairwise direction cosine matrices (effective + raw when harmless orthogonalization is enabled).
    raw_stack = torch.stack([raw_units[m] for m in mode_names], dim=0)
    raw_cos_mat = (raw_stack @ raw_stack.T).clamp(-1.0, 1.0)
    raw_cos_mat = 0.5 * (raw_cos_mat + raw_cos_mat.T)

    pair_cosines: dict[str, float] = {}
    off_diag_vals: list[float] = []
    for i in range(num_modes):
        for j in range(i + 1, num_modes):
            val = float(eff_cos_mat[i, j].item())
            pair_cosines[f"{mode_names[i]}_vs_{mode_names[j]}"] = round(val, 6)
            off_diag_vals.append(val)

    pairwise_direction_cosine: dict[str, Any] = {
        "mode_names": list(mode_names),
        "matrix": [[round(float(v), 6) for v in row] for row in eff_cos_mat.tolist()],
        "pairs": pair_cosines,
        "min_off_diagonal": round(min(off_diag_vals), 6) if off_diag_vals else None,
        "mean_off_diagonal": round(sum(off_diag_vals) / len(off_diag_vals), 6) if off_diag_vals else None,
        "max_off_diagonal": round(max(off_diag_vals), 6) if off_diag_vals else None,
    }
    if orthogonalize_harmless:
        pairwise_direction_cosine["raw_matrix"] = [
            [round(float(v), 6) for v in row] for row in raw_cos_mat.tolist()
        ]

    # Per-mode subspaces for pairwise principal angles & Grassmann distances.
    # Default per-mode overlap rank tracks the within-mode dimensionality actually represented in the joint basis
    # (rank 1 when the joint basis only spans mode means, avoiding random noise-PC contamination; higher when
    # within-mode PCs were explicitly included or per_mode_subspace_rank was specified).
    if per_mode_subspace_rank is not None:
        sub_k_req = max(1, int(per_mode_subspace_rank))
    else:
        within_mode_rows = max(0, rank_used - n_mean_rows)
        sub_k_req = 1 + within_mode_rows
    mode_bases: dict[str, torch.Tensor] = {}
    for m in mode_names:
        k_m = max(1, min(sub_k_req, int(h_f64[m].shape[0]), hidden_dim))
        mode_bases[m] = _mode_subspace_f64(
            eff_units[m], centered_by_mode[m], k_m, harmless_common_mode=harmless_g
        )

    pairwise_subspace_overlap: dict[str, dict[str, Any]] = {}
    for i in range(num_modes):
        for j in range(i + 1, num_modes):
            mi, mj = mode_names[i], mode_names[j]
            pairwise_subspace_overlap[f"{mi}_vs_{mj}"] = principal_angles_and_grassmann(
                mode_bases[mi], mode_bases[mj]
            )

    mode_to_joint_overlap: dict[str, dict[str, Any]] = {}
    per_mode_contributions: dict[str, dict[str, Any]] = {}
    balanced_diff_blocks: list[torch.Tensor] = []
    balanced_diff_by_mode: dict[str, torch.Tensor] = {}

    for m in mode_names:
        dm = diffs_by_mode[m]
        dm_frob = float(dm.norm().item())
        bal_dm = (dm / dm_frob) if dm_frob > 1e-12 else dm
        balanced_diff_by_mode[m] = bal_dm
        balanced_diff_blocks.append(bal_dm / math.sqrt(num_modes))

        proj_unit = (basis_f64 @ eff_units[m]).pow(2)
        mean_proj_list = [round(float(v), 6) for v in proj_unit.tolist()]
        mean_capture = round(min(1.0, float(proj_unit.sum().item())), 6)
        mean_eig_contrib = [
            round(float((vh_r_aligned[k] @ eff_units[m]).item() ** 2) / num_modes, 6)
            for k in range(active_mean_count)
        ]

        sample_proj_sq = (dm @ basis_f64.T).pow(2).sum(dim=0)
        captured_sample_energy = float(sample_proj_sq.sum().item())
        total_sample_energy = float(dm.pow(2).sum().item())
        sample_share = (
            [round(float(v) / captured_sample_energy, 6) for v in sample_proj_sq.tolist()]
            if captured_sample_energy > 0.0
            else [0.0] * rank_used
        )
        sample_var_ratio = (
            round(min(1.0, captured_sample_energy / total_sample_energy), 6)
            if total_sample_energy > 0.0
            else 0.0
        )

        # Compare mode's mean direction directly against the joint basis (exact 0 deg / 0 Grassmann when
        # fully captured), and include the multi-row mode subspace comparison when sub_k_req > 1.
        m_mean_overlap = principal_angles_and_grassmann(eff_units[m], basis_f64)
        mode_to_joint_entry: dict[str, Any] = {
            **m_mean_overlap,
            "mean_direction_capture": mean_capture,
        }
        if mode_bases[m].shape[0] > 1:
            mode_to_joint_entry["subspace_overlap"] = principal_angles_and_grassmann(mode_bases[m], basis_f64)
        mode_to_joint_overlap[m] = mode_to_joint_entry

        per_mode_contributions[m] = {
            "n_harmful": int(h_f64[m].shape[0]),
            "n_harmless": int(s_f64[m].shape[0]),
            "raw_direction_norm": round(raw_norms[m], 6),
            "weight_in_joint_mean": round(1.0 / num_modes, 6),
            "mean_direction_capture": mean_capture,
            "mean_projection_by_component": mean_proj_list,
            "mode_mean_eigenvalue_contribution": mean_eig_contrib,
            "sample_energy_by_component": sample_share,
            "sample_variance_captured_ratio": sample_var_ratio,
        }

    # Per-component breakdown of mode contributions (both mode-mean eigenvalue and balanced sample variance).
    joint_eigenvalue_contributions_by_mode: list[dict[str, Any]] = []
    for k in range(rank_used):
        u_k = basis_f64[k]
        mean_by_mode = {
            m: round(float((u_k @ eff_units[m]).item() ** 2) / num_modes, 6)
            for m in mode_names
        }
        bal_var_raw = {
            m: float((balanced_diff_by_mode[m] @ u_k).pow(2).sum().item()) / num_modes
            for m in mode_names
        }
        bal_total = sum(bal_var_raw.values())
        bal_share = {
            m: round(bal_var_raw[m] / bal_total, 6) if bal_total > 0.0 else round(1.0 / num_modes, 6)
            for m in mode_names
        }
        joint_eigenvalue_contributions_by_mode.append({
            "component": k,
            "mode_mean_eigenvalue_by_mode": mean_by_mode,
            "mode_mean_eigenvalue_total": round(sum(mean_by_mode.values()), 6),
            "balanced_sample_variance_share_by_mode": bal_share,
        })

    basis_out = basis_f64.to(device=out_device, dtype=torch.float32)
    direction_out = basis_out[0] if rank_used == 1 else basis_out
    balanced_contrast_samples = torch.cat(balanced_diff_blocks, dim=0).to(device=out_device, dtype=torch.float32)

    return {
        "direction": direction_out,
        "basis": basis_out,
        "rank_used": rank_used,
        "balanced_contrast_samples": balanced_contrast_samples,
        "weighting_rule": MULTIMODE_WEIGHTING_RULE,
        "weighting_rule_description": MULTIMODE_WEIGHTING_DESCRIPTION,
        "mode_names": list(mode_names),
        "mode_mean_rank_recommended": int(mode_mean_rank),
        "mode_mean_rank_decision": mode_mean_rank_decision,
        "mode_mean_energy_threshold": float(mode_mean_energy_threshold),
        "mode_mean_singular_values": [round(v, 6) for v in mode_mean_svals_actual],
        "mode_mean_eigenvalues": [round(v, 6) for v in mode_mean_eigs_actual],
        "mode_mean_explained_variance_ratio": [round(v, 6) for v in explained_ratios],
        "subspace_overlap_rank_per_mode": int(sub_k_req),
        "pairwise_direction_cosine": pairwise_direction_cosine,
        "pairwise_subspace_overlap": pairwise_subspace_overlap,
        "mode_to_joint_overlap": mode_to_joint_overlap,
        "per_mode_contributions": per_mode_contributions,
        "joint_eigenvalue_contributions_by_mode": joint_eigenvalue_contributions_by_mode,
    }


def per_layer_multimode_cosine(
    mode_layer_directions: Mapping[str, torch.Tensor],
) -> dict[str, list[float]]:
    """Compute per-layer pairwise cosine similarity between modes' direction stacks ``(L+1, d)`` (#1450)."""
    names = list(mode_layer_directions.keys())
    if len(names) < 2:
        return {}
    units: dict[str, torch.Tensor] = {}
    num_rows: int | None = None
    for m in names:
        t = mode_layer_directions[m].detach().to(device="cpu", dtype=torch.float64)
        if t.dim() != 2:
            raise ValueError(f"mode_layer_directions[{m!r}] must be 2D (L, d), got {tuple(t.shape)}")
        if num_rows is None:
            num_rows = int(t.shape[0])
        elif int(t.shape[0]) != num_rows:
            raise ValueError(f"layer count mismatch for mode {m!r}: expected {num_rows}, got {t.shape[0]}")
        norms = t.norm(dim=-1, keepdim=True)
        units[m] = torch.where(norms > 1e-12, t / norms.clamp_min(1e-12), torch.zeros_like(t))
    out: dict[str, list[float]] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            mi, mj = names[i], names[j]
            dots = (units[mi] * units[mj]).sum(dim=-1).clamp(-1.0, 1.0)
            out[f"{mi}_vs_{mj}"] = [round(float(v), 6) for v in dots.tolist()]
    return out


def _deterministic_subsample_indices(src_n: int, target_n: int) -> list[int]:
    """Select ``target_n`` strictly distinct evenly-spaced indices from ``range(src_n)`` (no duplication)."""
    if target_n < 1 or target_n > src_n:
        raise ValueError(f"target_n must satisfy 1 <= target_n <= src_n, got target_n={target_n}, src_n={src_n}")
    if src_n == target_n:
        return list(range(src_n))
    return [(i * src_n) // target_n for i in range(target_n)]


def balanced_multimode_layer_states(
    mode_harmful_stacks: Mapping[str, torch.Tensor],
    mode_harmless_stacks: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct equal-mode-weighted ``(L+1, N_bal, d)`` harmful/harmless stacks for multi-mode spectrum (#1450).

    Preserves within-mode harmful-to-harmless covariance ratios, bounded memory, and valid permutation nulls:
    - For ``M == 1``, returns the original ``(harmful, harmless)`` tensors untouched (zero distortion).
    - For ``M >= 2``, equalizes row counts across modes via deterministic without-replacement evenly-spaced
      subsampling to ``min(N_m)`` (so ``N_bal = M * min(N_m) <= sum(N_m)`` — strictly bounded memory, zero
      duplicated rows, valid ``difference_spectrum`` permutation nulls, and honest sample-size provenance),
      and scales BOTH ``harmful - mu_s`` and ``harmless - mu_s`` of mode ``m`` by the SAME per-mode RMS scale
      (never distinct weights for harmful vs harmless).
    """
    names = list(mode_harmful_stacks.keys())
    if not names or set(names) != set(mode_harmless_stacks.keys()):
        raise ValueError("mode_harmful_stacks and mode_harmless_stacks must be non-empty with identical keys")
    num_modes = len(names)
    if num_modes == 1:
        only = names[0]
        return (
            mode_harmful_stacks[only].detach().to(torch.float32).clone(),
            mode_harmless_stacks[only].detach().to(torch.float32).clone(),
        )

    first_h = mode_harmful_stacks[names[0]]
    n_layers = int(first_h.shape[0])
    n_h_target = min(int(mode_harmful_stacks[m].shape[1]) for m in names)
    n_s_target = min(int(mode_harmless_stacks[m].shape[1]) for m in names)
    idx_h_by_mode = {
        m: _deterministic_subsample_indices(int(mode_harmful_stacks[m].shape[1]), n_h_target) for m in names
    }
    idx_s_by_mode = {
        m: _deterministic_subsample_indices(int(mode_harmless_stacks[m].shape[1]), n_s_target) for m in names
    }

    h_parts: list[torch.Tensor] = []
    s_parts: list[torch.Tensor] = []
    for layer_idx in range(n_layers):
        s_subs = {m: mode_harmless_stacks[m][layer_idx, idx_s_by_mode[m]].to(torch.float64) for m in names}
        s_means = [s_subs[m].mean(dim=0) for m in names]
        shared_s_mean = torch.stack(s_means, dim=0).mean(dim=0)
        layer_h: list[torch.Tensor] = []
        layer_s: list[torch.Tensor] = []
        for m in names:
            hm = mode_harmful_stacks[m][layer_idx, idx_h_by_mode[m]].to(torch.float64)
            sm = s_subs[m]
            sm_mean = sm.mean(dim=0, keepdim=True)
            diff_h = hm - sm_mean
            diff_s = sm - sm_mean
            # Single shared per-mode scale applied identically to BOTH harmful and harmless sides so
            # within-mode harmful-to-harmless variance ratio and d' remain invariant.
            pooled = torch.cat([diff_h, diff_s], dim=0)
            scale = float(torch.sqrt(pooled.pow(2).mean()).item())
            scale = max(scale, 1e-12)
            layer_h.append(shared_s_mean.unsqueeze(0) + (diff_h / scale))
            layer_s.append(shared_s_mean.unsqueeze(0) + (diff_s / scale))
        h_parts.append(torch.cat(layer_h, dim=0).to(torch.float32))
        s_parts.append(torch.cat(layer_s, dim=0).to(torch.float32))
    return torch.stack(h_parts, dim=0), torch.stack(s_parts, dim=0)
