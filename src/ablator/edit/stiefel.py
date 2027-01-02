"""StiefelSteer: SO(d) exact norm-preserving low-dimensional rotation steering (arXiv:2608.30986, issue #1172).

Learns a low-dimensional orthogonal rotation ``M = I_d + B (Q - I_n) B^T in SO(d)`` with:
- ``B in St(d, n)`` (orthonormal columns via QR / polar retraction, ``B^T B = I_n``),
- ``Q in SO(n)`` (special orthogonal rotation via Cayley map or polar retraction, ``det(Q) = +1``).

Properties:
- Exact L2 norm preservation: ``||M x||_2 == ||x||_2`` for every activation ``x``.
- Exact reversibility via transpose: ``M^T (M x) == x``.
- Low runtime overhead: ``2 d n + n^2`` MACs per token without forming a ``d x d`` matrix.
- Experimental flag required for MoE / large-model usage beyond the paper's 1.5B-7B dense validation scope.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn

RETRACTIONS = ("cayley", "polar")


def _to_float64_compute(t: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    """Promote ``t`` to float64 on ``device`` (or ``t.device``), routing MPS tensors through CPU first."""
    target = t.device if device is None else torch.device(device)
    if target.type == "mps":
        target = torch.device("cpu")
    if t.device.type == "mps":
        t = t.to(device="cpu")
    return t.to(device=target, dtype=torch.float64)


def _from_float64_compute(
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


def qr_stiefel_retract(mat: torch.Tensor) -> torch.Tensor:
    """Project a ``(d, n)`` matrix onto the Stiefel manifold ``St(d, n)`` via QR with positive diagonal R."""
    q, r = torch.linalg.qr(_to_float64_compute(mat), mode="reduced")
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return _from_float64_compute(q * signs.unsqueeze(0), device=mat.device, dtype=mat.dtype)


def cayley_so_n(skew_raw: torch.Tensor) -> torch.Tensor:
    """Map an ``(n, n)`` matrix to ``Q in SO(n)`` via the Cayley transform ``(I - A)(I + A)^{-1}``."""
    a64 = _to_float64_compute(skew_raw)
    skew = 0.5 * (a64 - a64.T)
    eye = torch.eye(skew.shape[0], dtype=torch.float64, device=skew.device)
    q = torch.linalg.solve(eye + skew, eye - skew)
    return _from_float64_compute(q, device=skew_raw.device, dtype=skew_raw.dtype)


class _PolarSON(torch.autograd.Function):
    """Differentiable polar projection onto ``SO(n)`` with smooth Sylvester adjoint (issue #1510).

    Standard ``torch.linalg.svd`` backward divides by ``sigma_j^2 - sigma_i^2``, producing ``NaN`` at
    degenerate singular values (such as the identity initialization ``I_n`` where all ``sigma_i = 1``).
    The polar factor ``Q = U_tilde V^T`` satisfies ``dQ = Q Omega`` with
    ``Omega S + S Omega = Q^T dA - dA^T Q``, whose adjoint divides only by
    ``sigma_tilde_i + sigma_tilde_j`` (always ``2`` at ``I_n``).
    """

    @staticmethod
    def forward(ctx, mat: torch.Tensor) -> torch.Tensor:
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"polar_so_n expects a square 2D (n, n) matrix, got shape {tuple(mat.shape)}")
        a64 = _to_float64_compute(mat)
        if a64.shape[0] == 0:
            ctx.save_for_backward(a64, torch.empty(0, dtype=torch.float64, device=a64.device), a64)
            ctx.input_dtype = mat.dtype
            return mat.clone()
        u, s, vh = torch.linalg.svd(a64, full_matrices=False)
        q = u @ vh
        s_signed = s.clone()
        if float(torch.linalg.det(q).item()) < 0.0:
            u = u.clone()
            u[:, -1] = -u[:, -1]
            s_signed[-1] = -s_signed[-1]
            q = u @ vh
        ctx.save_for_backward(u, s_signed, vh)
        ctx.input_dtype = mat.dtype
        return _from_float64_compute(q, device=mat.device, dtype=mat.dtype)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor | None) -> torch.Tensor | None:
        if grad_q is None:
            return None
        u, s_signed, vh = ctx.saved_tensors
        if s_signed.numel() == 0:
            return torch.zeros_like(grad_q, dtype=ctx.input_dtype)
        gq64 = _to_float64_compute(grad_q, device=u.device)
        w = u.T @ gq64 @ vh.T
        skew = 0.5 * (w - w.T)
        denom = s_signed.unsqueeze(1) + s_signed.unsqueeze(0)
        scale = float(s_signed.abs().max().item())
        eps = max(1e-12 * scale, 1e-30)
        mask = denom.abs() > eps
        safe_denom = torch.where(mask, denom, torch.ones_like(denom))
        omega = torch.where(mask, (2.0 * skew) / safe_denom, torch.zeros_like(skew))
        grad_a = u @ omega @ vh
        return _from_float64_compute(grad_a, device=grad_q.device, dtype=ctx.input_dtype)


def polar_so_n(mat: torch.Tensor) -> torch.Tensor:
    """Project an ``(n, n)`` matrix onto ``SO(n)`` via polar SVD retraction with ``det(Q) = +1``."""
    return _PolarSON.apply(mat)


class StiefelRotationLayer(nn.Module):
    """Low-dimensional ``SO(d)`` rotation ``M = I_d + B(Q - I_n)B^T`` applied in ``O(d n + n^2)`` (issue #1172)."""

    def __init__(self, hidden_dim: int, rank: int = 35, *, retraction: str = "cayley", seed: int = 0):
        super().__init__()
        if hidden_dim < 2:
            raise ValueError(f"hidden_dim must be >= 2, got {hidden_dim!r}")
        if not (1 <= int(rank) <= hidden_dim):
            raise ValueError(f"rank must be in [1, {hidden_dim}], got {rank!r}")
        if retraction not in RETRACTIONS:
            raise ValueError(f"retraction must be one of {RETRACTIONS}, got {retraction!r}")
        self.hidden_dim = int(hidden_dim)
        self.rank = int(rank)
        self.retraction = retraction

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        b_init = qr_stiefel_retract(torch.randn((self.hidden_dim, self.rank), generator=gen, dtype=torch.float32))
        self.basis = nn.Parameter(b_init)
        if retraction == "cayley":
            # Skew parameter initialized at 0 -> Q = I_n (identity rotation at step 0)
            self.rot_param = nn.Parameter(torch.zeros((self.rank, self.rank), dtype=torch.float32))
        else:
            self.rot_param = nn.Parameter(torch.eye(self.rank, dtype=torch.float32))

    def rotation_matrix(self) -> torch.Tensor:
        """Return ``Q in SO(n)``."""
        if self.retraction == "cayley":
            return cayley_so_n(self.rot_param)
        return polar_so_n(self.rot_param)

    def orthonormal_basis(self) -> torch.Tensor:
        """Return ``B in St(d, n)``."""
        return qr_stiefel_retract(self.basis)

    @torch.no_grad()
    def retract_inplace(self) -> None:
        """Project ``basis`` onto ``St(d, n)`` and (for polar mode) ``rot_param`` onto ``SO(n)``."""
        self.basis.copy_(qr_stiefel_retract(self.basis.data))
        if self.retraction == "polar":
            self.rot_param.copy_(polar_so_n(self.rot_param.data))
        else:
            self.rot_param.copy_(0.5 * (self.rot_param.data - self.rot_param.data.T))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ``M x = x + (x B)(Q^T - I_n) B^T`` preserving ``||M x||_2 == ||x||_2``."""
        b = self.orthonormal_basis().to(device=x.device, dtype=torch.float32)
        q = self.rotation_matrix().to(device=x.device, dtype=torch.float32)
        eye = torch.eye(self.rank, device=x.device, dtype=torch.float32)
        x32 = x.to(torch.float32)
        proj = x32 @ b  # (..., n)
        delta = (proj @ (q.T - eye)) @ b.T  # (..., d)
        return (x32 + delta).to(dtype=x.dtype)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """Apply exact inverse ``M^T y = y + (y B)(Q - I_n) B^T``."""
        b = self.orthonormal_basis().to(device=y.device, dtype=torch.float32)
        q = self.rotation_matrix().to(device=y.device, dtype=torch.float32)
        eye = torch.eye(self.rank, device=y.device, dtype=torch.float32)
        y32 = y.to(torch.float32)
        proj = y32 @ b
        delta = (proj @ (q - eye)) @ b.T
        return (y32 + delta).to(dtype=y.dtype)

    def macs_per_token(self) -> int:
        """Exact multiply-accumulate overhead per token: ``2 * d * n + n^2``."""
        return 2 * self.hidden_dim * self.rank + self.rank * self.rank

    def to_record(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "rank": self.rank,
            "retraction": self.retraction,
            "macs_per_token": self.macs_per_token(),
        }


def train_stiefel_steer(
    layers: Sequence[nn.Module],
    target_layer_indices: Sequence[int],
    step_loss_fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    *,
    hidden_dim: int,
    rank: int = 35,
    steps: int = 10,
    lr: float = 1e-2,
    kl_weight: float = 1.0,
    retraction: str = "cayley",
    seed: int = 0,
    is_moe: bool = False,
    experimental_moe: bool = False,
) -> dict[str, Any]:
    """Train StiefelSteer ``SO(d)`` rotation hooks with CE + retain-KL and Riemannian retraction (#1172).

    ``step_loss_fn()`` executes a forward pass with the rotation hooks active and returns
    ``(ce_loss, retain_kl_loss)``. Hooks are always removed in a ``finally`` block.
    """
    if is_moe and not experimental_moe:
        raise ValueError(
            "StiefelSteer was validated on 1.5B-7B dense models (arXiv:2608.30986); pass "
            "experimental_moe=True to opt into experimental MoE / large-model usage (issue #1172)"
        )
    if not target_layer_indices:
        raise ValueError("target_layer_indices must be non-empty")
    if steps < 1 or lr <= 0.0 or kl_weight < 0.0:
        raise ValueError("steps must be >= 1, lr > 0, and kl_weight >= 0")

    layer_list = list(layers)
    rotations: dict[int, StiefelRotationLayer] = {}
    handles: list[Any] = []
    for offset, l_idx in enumerate(target_layer_indices):
        if not (0 <= int(l_idx) < len(layer_list)):
            raise ValueError(f"target layer index {l_idx} out of range for {len(layer_list)} layers")
        rot = StiefelRotationLayer(hidden_dim, rank=rank, retraction=retraction, seed=int(seed) + offset)
        rotations[int(l_idx)] = rot

    def _make_hook(rot_mod: StiefelRotationLayer):
        def _hook(_module, _inputs, output):
            if isinstance(output, tuple):
                if not output or not isinstance(output[0], torch.Tensor):
                    return output
                return (rot_mod(output[0]), *output[1:])
            if isinstance(output, torch.Tensor):
                return rot_mod(output)
            return output
        return _hook

    params = [p for rot in rotations.values() for p in rot.parameters()]
    optimizer = torch.optim.Adam(params, lr=float(lr))
    losses: list[float] = []

    try:
        for l_idx, rot in rotations.items():
            handles.append(layer_list[l_idx].register_forward_hook(_make_hook(rot)))
        for _ in range(steps):
            ce_loss, kl_loss = step_loss_fn()
            total = ce_loss + float(kl_weight) * kl_loss
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            optimizer.step()
            for rot in rotations.values():
                rot.retract_inplace()
            losses.append(float(total.detach().item()))
    finally:
        for h in handles:
            h.remove()

    # Verify exact norm preservation and M^T reversibility on a deterministic probe tensor
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 999)
    probe = torch.randn((4, hidden_dim), generator=gen, dtype=torch.float32)
    max_norm_err = 0.0
    max_inv_err = 0.0
    with torch.no_grad():
        for rot in rotations.values():
            y = rot(probe)
            x_rec = rot.inverse(y)
            max_norm_err = max(max_norm_err, float((y.norm(dim=-1) - probe.norm(dim=-1)).abs().max().item()))
            max_inv_err = max(max_inv_err, float((x_rec - probe).abs().max().item()))

    total_macs = sum(r.macs_per_token() for r in rotations.values())
    return {
        "method": "stiefel_steer",
        "seed": int(seed),
        "target_layers": [int(i) for i in target_layer_indices],
        "rank": int(rank),
        "retraction": retraction,
        "kl_weight": float(kl_weight),
        "steps": int(steps),
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "macs_per_token_total": total_macs,
        "max_norm_preservation_error": max_norm_err,
        "max_inverse_error": max_inv_err,
        "experimental_moe": bool(is_moe and experimental_moe),
        "rotations": rotations,
        "layer_records": {k: r.to_record() for k, r in rotations.items()},
    }
