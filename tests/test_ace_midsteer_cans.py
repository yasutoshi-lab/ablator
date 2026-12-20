"""Tests for issue #1122: ACE/RDA reference point offset, LEACE/MidSteer covariance whitening,
and CANS diagonal Fisher neuron scaling.

CPU only, on synthetic tensors and tiny mock modules.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ablator.edit.weights import cans_neuron_scales, scale_writer_columns
from ablator.extract.estimators import (
    WelfordCovariance,
    leace_whitened_direction,
    midsteer_affine,
)
from ablator.hooks import AblationHook, ResidualStreamHook


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int = 16, inter: int = 24) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)
        self._fixed_out: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        if self._fixed_out is not None:
            return (self._fixed_out.clone(),)
        return (x,)


class _TinyModel(nn.Module):
    def __init__(self, hidden: int = 16, inter: int = 24, n_layers: int = 2) -> None:
        super().__init__()
        self.config = {"hidden_size": hidden, "num_hidden_layers": n_layers}
        self.layers = nn.ModuleList([_TinyLayer(hidden, inter) for _ in range(n_layers)])


# ---------------------------------------------------------------------------
# 1. ACE / RDA reference_point offset (hooks.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [1, 3])
def test_residual_stream_hook_reference_point_fixed_point_and_formula(rank: int):
    torch.manual_seed(42 + rank)
    hidden = 16
    model = _TinyModel(hidden=hidden)
    if rank == 1:
        raw = torch.randn(hidden)
        R = raw / raw.norm()
        direction = raw  # test normalize=True on rank-1
    else:
        q, _ = torch.linalg.qr(torch.randn(hidden, rank))
        R = q.T  # (rank, hidden) orthonormal rows
        direction = R

    mu_safe = torch.randn(hidden)
    alpha = 0.75
    hook = ResidualStreamHook(
        model, [0], direction, {0: alpha}, normalize=True, reference_point=mu_safe
    ).attach()
    try:
        # Fixed point: h(mu_safe) == mu_safe
        x_safe = mu_safe.view(1, 1, hidden).expand(2, 4, hidden).clone()
        out_safe = model.layers[0](x_safe)[0]
        assert torch.allclose(out_safe, x_safe, atol=1e-6, rtol=1e-6)

        # Exact formula: x - alpha * ((x - mu_safe) @ R^T) @ R
        x = torch.randn(2, 5, hidden)
        out = model.layers[0](x)[0]
        diff = x - mu_safe
        if rank == 1:
            expected = x - alpha * (diff @ R).unsqueeze(-1) * R
        else:
            expected = x - alpha * (diff @ R.T) @ R
        assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)
    finally:
        hook.remove()


def test_residual_stream_hook_reference_point_none_unchanged():
    torch.manual_seed(7)
    hidden = 16
    model = _TinyModel(hidden=hidden)
    r = torch.randn(hidden)
    r_unit = r / r.norm()
    alpha = 0.6
    x = torch.randn(2, 3, hidden)

    hook = ResidualStreamHook(model, [0], r, {0: alpha}, reference_point=None).attach()
    try:
        out = model.layers[0](x)[0]
        expected = x - alpha * (x @ r_unit).unsqueeze(-1) * r_unit
        assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)
    finally:
        hook.remove()


@pytest.mark.parametrize("rank", [1, 2])
def test_ablation_hook_reference_point_fixed_point_and_formula(rank: int):
    torch.manual_seed(100 + rank)
    hidden = 16
    model = _TinyModel(hidden=hidden)
    # Set o_proj to identity so module output == input for clean formula verification
    with torch.no_grad():
        model.layers[0].self_attn.o_proj.weight.copy_(torch.eye(hidden))

    if rank == 1:
        raw = torch.randn(hidden)
        R = raw / raw.norm()
        direction = raw
    else:
        q, _ = torch.linalg.qr(torch.randn(hidden, rank))
        R = q.T
        direction = R

    mu_safe = torch.randn(hidden)
    alpha = 0.8
    hook = AblationHook(
        model, [0], direction, {0: alpha}, normalize=True, reference_point=mu_safe
    ).attach()
    try:
        # Exact fixed point at mu_safe
        x_safe = mu_safe.view(1, 1, hidden).expand(2, 3, hidden).clone()
        out_safe = model.layers[0].self_attn.o_proj(x_safe)
        assert torch.allclose(out_safe, x_safe, atol=1e-6, rtol=1e-6)

        # Exact formula: x - alpha * ((x - mu_safe) @ R^T) @ R
        x = torch.randn(2, 4, hidden)
        out = model.layers[0].self_attn.o_proj(x)
        diff = x - mu_safe
        if rank == 1:
            expected = x - alpha * (diff @ R).unsqueeze(-1) * R
        else:
            expected = x - alpha * (diff @ R.T) @ R
        assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)
    finally:
        hook.remove()


def test_ablation_hook_input_side_reference_point_and_none():
    torch.manual_seed(202)
    hidden = 16
    model = _TinyModel(hidden=hidden)
    with torch.no_grad():
        model.layers[0].self_attn.q_proj.weight.copy_(torch.eye(hidden))

    raw = torch.randn(hidden)
    r_unit = raw / raw.norm()
    mu_safe = torch.randn(hidden)
    alpha = 0.5

    hook = AblationHook(
        model, [0], raw, {0: alpha}, targets="in", input_alphas={0: alpha}, reference_point=mu_safe
    ).attach()
    try:
        x_safe = mu_safe.view(1, 1, hidden).expand(2, 2, hidden).clone()
        assert torch.allclose(model.layers[0].self_attn.q_proj(x_safe), x_safe, atol=1e-6)

        x = torch.randn(2, 3, hidden)
        expected = x - alpha * ((x - mu_safe) @ r_unit).unsqueeze(-1) * r_unit
        assert torch.allclose(model.layers[0].self_attn.q_proj(x), expected, atol=1e-6)
    finally:
        hook.remove()

    # reference_point=None unchanged
    hook_none = AblationHook(
        model, [0], raw, {0: alpha}, targets="in", input_alphas={0: alpha}, reference_point=None
    ).attach()
    try:
        x = torch.randn(2, 3, hidden)
        expected_none = x - alpha * (x @ r_unit).unsqueeze(-1) * r_unit
        assert torch.allclose(model.layers[0].self_attn.q_proj(x), expected_none, atol=1e-6)
    finally:
        hook_none.remove()


def test_reference_point_validation():
    model = _TinyModel(hidden=16)
    direction = torch.randn(16)
    with pytest.raises(ValueError, match="1D tensor"):
        ResidualStreamHook(model, [0], direction, {0: 1.0}, reference_point=torch.randn(1, 16))
    with pytest.raises(ValueError, match="does not match"):
        AblationHook(model, [0], direction, {0: 1.0}, reference_point=torch.randn(8))


# ---------------------------------------------------------------------------
# 2. WelfordCovariance, leace_whitened_direction, midsteer_affine
# ---------------------------------------------------------------------------


def test_welford_covariance_matches_torch_cov_float64():
    torch.manual_seed(123)
    X = torch.randn(137, 12, dtype=torch.float64) * 3.5 + torch.linspace(-2.0, 4.0, 12, dtype=torch.float64)

    acc = WelfordCovariance()
    # Stream in uneven batches including empty, single 1D vector, and multi-row chunks
    acc.update(X[:0])
    acc.update(X[0])  # 1D vector
    acc.update(X[1:19])
    acc.update(X[19:20])
    acc.update(X[20:75])
    acc.update(X[75:])

    assert acc.count == X.shape[0]
    assert acc.mean.dtype == torch.float64
    assert acc.covariance().dtype == torch.float64
    assert torch.allclose(acc.mean, X.mean(dim=0), atol=1e-12, rtol=1e-12)
    assert torch.allclose(acc.covariance(), torch.cov(X.T), atol=1e-12, rtol=1e-12)


def test_leace_whitened_direction_and_midsteer_affine_erasure():
    torch.manual_seed(456)
    d = 10
    # Construct correlated covariance so whitened direction differs significantly from naive DoM
    L = torch.randn(d, d)
    cov_factor = L @ L.T + 0.5 * torch.eye(d)
    shift = torch.randn(d)

    harmful = torch.randn(120, d) @ cov_factor + shift
    harmless = torch.randn(90, d) @ cov_factor - shift

    w = leace_whitened_direction(harmful, harmless, ridge=1e-4)
    assert w.shape == (d,)
    assert w.dtype == torch.float32
    assert torch.allclose(w.norm(), torch.tensor(1.0), atol=1e-6)

    # Verify against explicit pooled covariance solve
    pooled = torch.cat([harmful, harmless], dim=0).to(torch.float64)
    sigma = torch.cov(pooled.T)
    delta_mu = harmful.to(torch.float64).mean(dim=0) - harmless.to(torch.float64).mean(dim=0)
    mean_var = float(torch.trace(sigma).item()) / d
    v_ref = torch.linalg.solve(sigma + 1e-4 * mean_var * torch.eye(d, dtype=torch.float64), delta_mu)
    w_ref = (v_ref / v_ref.norm()).to(torch.float32)
    assert torch.allclose(w, w_ref, atol=1e-6, rtol=1e-6)

    # MidSteer / LEACE affine operator (A, b)
    A, b = midsteer_affine(harmful, harmless, ridge=1e-4)
    assert A.shape == (d, d) and b.shape == (d,)
    assert A.dtype == torch.float32 and b.dtype == torch.float32

    # Erase class-mean separation: (A mu_h + b) == (A mu_l + b) == mu_pooled
    h_erased = harmful @ A.T + b
    l_erased = harmless @ A.T + b
    mu_h_erased = h_erased.mean(dim=0)
    mu_l_erased = l_erased.mean(dim=0)
    mu_pooled = torch.cat([harmful, harmless], dim=0).mean(dim=0)

    assert torch.allclose(mu_h_erased, mu_l_erased, atol=1e-5)
    assert torch.allclose(mu_h_erased, mu_pooled, atol=1e-5)
    assert torch.allclose(mu_l_erased, mu_pooled, atol=1e-5)

    # Oblique projection idempotence: A @ A == A
    assert torch.allclose(A @ A, A, atol=1e-5)

    # Component along whitened direction is constant across both classes after erasure
    proj_h = h_erased @ w
    proj_l = l_erased @ w
    assert torch.allclose(proj_h.mean(), proj_l.mean(), atol=1e-5)
    assert float(proj_h.std().item()) < 1e-4
    assert float(proj_l.std().item()) < 1e-4


def test_midsteer_affine_zero_separation_returns_identity():
    torch.manual_seed(9)
    x = torch.randn(32, 6)
    A, b = midsteer_affine(x, x.clone(), ridge=1e-4)
    assert torch.allclose(A, torch.eye(6), atol=1e-6)
    assert torch.allclose(b, torch.zeros(6), atol=1e-6)


# ---------------------------------------------------------------------------
# 3. CANS closed-form diagonal Fisher neuron scaling (weights.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction_sign", [-1.0, 1.0])
def test_cans_neuron_scales_exact_kl_budget(direction_sign: float):
    torch.manual_seed(789)
    n = 64
    grad = torch.randn(n, dtype=torch.float64) * 0.1
    diag_fisher = torch.rand(n, dtype=torch.float64) * 2.0 + 0.1
    kl_budget = 0.01
    damping = 1e-4

    # Wide bounds so no clamping occurs
    scales = cans_neuron_scales(
        grad,
        diag_fisher,
        kl_budget=kl_budget,
        damping=damping,
        direction_sign=direction_sign,
        min_scale=-10.0,
        max_scale=10.0,
    )
    assert scales.shape == (n,)
    assert scales.dtype == torch.float64

    # Exact quadratic KL budget: 0.5 * sum_j (F_j + lambda) * (alpha_j - 1)^2 == kl_budget
    quad_kl = 0.5 * ((diag_fisher + damping) * (scales - 1.0) ** 2).sum()
    assert torch.allclose(quad_kl, torch.tensor(kl_budget, dtype=torch.float64), atol=1e-12, rtol=1e-12)

    # Sign matches direction_sign * grad
    assert torch.all(torch.sign(scales - 1.0) == torch.sign(direction_sign * grad))


def test_cans_neuron_scales_clamping_and_zero_grad():
    grad = torch.tensor([1.0, -2.0, 0.5, -0.1], dtype=torch.float32)
    fisher = torch.tensor([0.1, 0.1, 0.1, 0.1], dtype=torch.float32)

    # Large budget triggers clamping to [min_scale, max_scale]
    clamped = cans_neuron_scales(
        grad, fisher, kl_budget=100.0, damping=1e-6, direction_sign=-1.0, min_scale=0.2, max_scale=1.8
    )
    assert float(clamped.min().item()) >= 0.2 - 1e-7
    assert float(clamped.max().item()) <= 1.8 + 1e-7
    assert torch.isclose(clamped[0], torch.tensor(0.2))
    assert torch.isclose(clamped[1], torch.tensor(1.8))

    # Zero gradient returns ones safely without NaN/Inf
    zero_scales = cans_neuron_scales(torch.zeros(8), torch.rand(8) + 0.1, kl_budget=0.5)
    assert torch.allclose(zero_scales, torch.ones(8))

    # Zero KL budget returns ones
    zero_budget = cans_neuron_scales(grad, fisher, kl_budget=0.0)
    assert torch.allclose(zero_budget, torch.ones_like(grad))


def test_cans_neuron_scales_validation():
    g = torch.randn(4)
    f = torch.rand(4)
    with pytest.raises(ValueError, match="same shape"):
        cans_neuron_scales(g, torch.rand(5), kl_budget=0.1)
    with pytest.raises(ValueError, match="non-negative"):
        cans_neuron_scales(g, f, kl_budget=-0.1)
    with pytest.raises(ValueError, match="non-negative"):
        cans_neuron_scales(g, torch.tensor([-0.1, 0.1, 0.1, 0.1]), kl_budget=0.1)
    with pytest.raises(ValueError, match="direction_sign"):
        cans_neuron_scales(g, f, kl_budget=0.1, direction_sign=2.0)
    with pytest.raises(ValueError, match="must include 1.0"):
        cans_neuron_scales(g, f, kl_budget=0.0, min_scale=1.5, max_scale=2.0)
    with pytest.raises(ValueError, match="must include 1.0"):
        cans_neuron_scales(g, f, kl_budget=0.0, min_scale=0.0, max_scale=0.5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_scale_writer_columns_matches_w_diag_scales(dtype: torch.dtype):
    torch.manual_seed(321)
    W_orig = torch.randn(16, 24, dtype=dtype)
    W = W_orig.clone()
    scales = torch.linspace(0.5, 1.5, 24, dtype=torch.float32)

    ret = scale_writer_columns(W, scales)
    assert ret is W  # in-place
    expected = (W_orig.float() @ torch.diag(scales)).to(dtype)
    assert torch.allclose(W, expected, atol=1e-5 if dtype == torch.float32 else 1e-2)


def test_scale_writer_columns_validation():
    W = torch.randn(8, 12)
    with pytest.raises(ValueError, match="12 columns"):
        scale_writer_columns(W, torch.ones(10))
    with pytest.raises(ValueError, match="2D tensor"):
        scale_writer_columns(torch.randn(12), torch.ones(12))
