"""Unit tests for STEEREDIT approximate left null-space weight editing (issue #1120)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ablator.edit.undo import WeightUndo
from ablator.edit.weights import (
    apply_edit,
    find_edit_modules,
    normalize_direction,
    project_out_rows,
    project_out_rows_nullspace,
)
from ablator.extract.nullspace import NullSpaceBasis, compute_nullspace_basis


class _StubLayer(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(inter, hidden, bias=False)


class _StubModel(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 64, layers: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_StubLayer(hidden, inter) for _ in range(layers)])
        self.config = SimpleNamespace(model_type="llama", hidden_size=hidden, num_hidden_layers=layers)


def _orthonormal_basis(hidden: int, rank: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(hidden, rank, generator=g))
    return q.T.contiguous()


@pytest.mark.parametrize("n_samples,d_in", [(12, 32), (64, 32)])
@pytest.mark.parametrize("ridge", [0.0, 1e-6])
def test_compute_nullspace_basis_orthonormal_and_exact_low_rank_nullspace(n_samples, d_in, ridge):
    g = torch.Generator().manual_seed(101)
    # Construct low-rank benign key activations of rank 8 inside R^{d_in}.
    true_rank = 8
    u = torch.randn(n_samples, true_rank, generator=g)
    v = torch.randn(true_rank, d_in, generator=g)
    k0 = u @ v  # (N, d_in), rank <= 8

    # Bottom 50% (m = 16 <= d_in - 8 = 24) lies strictly inside the exact null space of K_0.
    ns = compute_nullspace_basis(k0, nullspace_fraction=0.5, ridge=ridge, module_name="layer0.mlp.down_proj")
    assert isinstance(ns, NullSpaceBasis)
    assert ns.module_name == "layer0.mlp.down_proj"
    assert ns.input_dim == d_in
    assert ns.nullspace_dim == 16
    assert ns.nullspace_fraction == pytest.approx(0.5)
    assert ns.basis.shape == (d_in, 16)
    assert ns.basis.dtype == torch.float32
    assert ns.basis.device.type == "cpu"

    # Orthonormality: Q^T Q == I_m.
    gram = ns.basis.T @ ns.basis
    assert torch.allclose(gram, torch.eye(16), atol=1e-5)

    # Null-space property: ||Q^T K_0^T||_F / ||K_0||_F ≈ 0.
    rel_proj = float((k0 @ ns.basis).norm().item() / k0.norm().item())
    assert rel_proj < 1e-5
    assert ns.retained_energy_ratio < 1e-10


def test_compute_nullspace_basis_fraction_monotonicity_and_zero_activations():
    g = torch.Generator().manual_seed(103)
    k0 = torch.randn(48, 24, generator=g)

    ns_25 = compute_nullspace_basis(k0, nullspace_fraction=0.25)
    ns_50 = compute_nullspace_basis(k0, nullspace_fraction=0.50)
    ns_100 = compute_nullspace_basis(k0, nullspace_fraction=1.0)

    assert ns_25.nullspace_dim == 6
    assert ns_50.nullspace_dim == 12
    assert ns_100.nullspace_dim == 24
    assert 0.0 <= ns_25.retained_energy_ratio <= ns_50.retained_energy_ratio <= ns_100.retained_energy_ratio
    assert ns_100.retained_energy_ratio == pytest.approx(1.0, abs=1e-5)
    assert torch.allclose(ns_100.basis @ ns_100.basis.T, torch.eye(24), atol=1e-5)

    # All-zero activations produce valid orthonormal basis with 0 retained energy.
    ns_zero = compute_nullspace_basis(torch.zeros(10, 16), nullspace_fraction=0.5)
    assert ns_zero.retained_energy_ratio == 0.0
    assert torch.allclose(ns_zero.basis.T @ ns_zero.basis, torch.eye(8), atol=1e-5)


@pytest.mark.parametrize("bad_frac", [0.0, -0.2, 1.01, float("nan"), float("inf"), True])
def test_compute_nullspace_basis_rejects_invalid_fraction(bad_frac):
    k0 = torch.randn(10, 8)
    with pytest.raises(ValueError, match="nullspace_fraction"):
        compute_nullspace_basis(k0, nullspace_fraction=bad_frac)


def test_compute_nullspace_basis_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="2D"):
        compute_nullspace_basis(torch.randn(8))
    with pytest.raises(ValueError, match="non-empty"):
        compute_nullspace_basis(torch.empty(0, 8))
    with pytest.raises(ValueError, match="non-finite"):
        k_nan = torch.randn(6, 8)
        k_nan[0, 0] = float("nan")
        compute_nullspace_basis(k_nan)
    with pytest.raises(ValueError, match="ridge"):
        compute_nullspace_basis(torch.randn(6, 8), ridge=-1e-3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rank", [1, 3])
def test_project_out_rows_nullspace_preserves_benign_and_removes_nullspace_refusal_at_exact_rank_k(dtype, rank):
    torch.manual_seed(107)
    d_out, d_in = 32, 48
    W = torch.randn(d_out, d_in, dtype=dtype)
    basis = _orthonormal_basis(d_out, rank, seed=109)
    if rank == 1:
        basis = basis.squeeze(0)

    # Low-rank benign keys (rank 12 in R^48), nullspace_fraction=0.5 -> m=24 inside exact null space.
    k0 = torch.randn(40, 12) @ torch.randn(12, d_in)
    ns = compute_nullspace_basis(k0, nullspace_fraction=0.5)

    W_new = project_out_rows_nullspace(W, basis, ns, strength=1.0)
    assert W_new.dtype == W.dtype
    assert W_new.shape == W.shape

    # Equivalent to project_out_rows(..., nullspace_basis=...)
    W_rows = project_out_rows(W, normalize_direction(basis), 1.0, nullspace_basis=ns.basis)
    assert torch.equal(W_new, W_rows)

    # Exact formula check in float32.
    R = basis.unsqueeze(0) if basis.dim() == 1 else basis
    delta = W_new.to(torch.float32) - W.to(torch.float32)
    expected_delta = -R.T @ ((R @ W.to(torch.float32)) @ ns.basis) @ ns.basis.T
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(delta, expected_delta, atol=tol, rtol=tol)

    # Benign key preservation: ||Delta W_ns @ K_0^T||_F ≈ 0.
    benign_shift = (delta @ k0.T).norm().item()
    benign_base = (W.to(torch.float32) @ k0.T).norm().item()
    if dtype == torch.float32:
        assert benign_shift / benign_base < 1e-5
    else:
        # bf16 storage quantization introduces ~1e-3 relative rounding noise on W_new.
        assert benign_shift / benign_base < 1e-2

    # Refusal removal on null-space inputs x = Q c: R W' x ≈ 0.
    x_ns = ns.basis @ torch.randn(ns.nullspace_dim, 10)
    refusal_after = (R @ W_new.to(torch.float32) @ x_ns).abs().max().item()
    assert refusal_after < tol

    # Exact rank-<= k verification of Delta W_ns (measured in float32 before storage rounding).
    W_new_f32 = project_out_rows_nullspace(W.to(torch.float32), basis, ns, strength=1.0)
    delta_f32 = W_new_f32 - W.to(torch.float32)
    svals = torch.linalg.svdvals(delta_f32)
    assert float(svals[rank:].max().item()) < 1e-5


def test_project_out_rows_nullspace_full_fraction_matches_standard_and_supports_post_norm_gamma():
    torch.manual_seed(113)
    d_out, d_in = 24, 32
    W = torch.randn(d_out, d_in, dtype=torch.float32)
    R = _orthonormal_basis(d_out, rank=2, seed=127)
    gamma = torch.rand(d_out) + 0.5

    # When p = 1.0 (Q Q^T = I), null-space projection equals standard projection.
    k0 = torch.randn(20, d_in)
    ns_full = compute_nullspace_basis(k0, nullspace_fraction=1.0)
    W_std = project_out_rows(W, R, 0.8, gamma=gamma)
    W_ns_full = project_out_rows_nullspace(W, R, ns_full, strength=0.8, gamma=gamma)
    assert torch.allclose(W_ns_full, W_std, atol=1e-5)

    # With low-rank benign keys and post-norm gamma:
    k_low = torch.randn(20, 8) @ torch.randn(8, d_in)
    ns = compute_nullspace_basis(k_low, nullspace_fraction=0.5)
    W_ns = project_out_rows_nullspace(W, R, ns, strength=1.0, gamma=gamma)
    D = gamma.unsqueeze(-1)
    # Benign outputs after post-norm are preserved: D W' k_low^T == D W k_low^T.
    assert torch.allclose(D * (W_ns @ k_low.T), D * (W @ k_low.T), atol=1e-4)
    # Refusal along null-space inputs after post-norm is removed: R D W' (Q c) == 0.
    x_ns = ns.basis @ torch.randn(ns.nullspace_dim, 6)
    assert float((R @ (D * (W_ns @ x_ns))).abs().max().item()) < 1e-5


def test_project_out_rows_nullspace_validation():
    W = torch.randn(16, 20)
    r = _orthonormal_basis(16, rank=1, seed=1).squeeze(0)
    q_good = _orthonormal_basis(20, rank=8, seed=2).T  # (20, 8)

    # Wrong input_dim.
    with pytest.raises(ValueError, match="shape"):
        project_out_rows_nullspace(W, r, torch.eye(10, 5))

    # Non-orthonormal Q.
    with pytest.raises(ValueError, match="not orthonormal"):
        project_out_rows_nullspace(W, r, q_good * 2.0)

    # Non-finite Q.
    q_nan = q_good.clone()
    q_nan[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        project_out_rows_nullspace(W, r, q_nan)

    # Conflicting column_indices + nullspace_basis.
    with pytest.raises(ValueError, match="both column_indices and nullspace_basis"):
        project_out_rows(W, r, 1.0, column_indices=torch.tensor([0, 1]), nullspace_basis=q_good)


@pytest.mark.parametrize("norm_mode", ["none", "pre"])
@pytest.mark.parametrize("with_gamma", [False, True])
def test_apply_edit_and_weight_undo_round_trip_with_nullspace_bases(norm_mode, with_gamma):
    torch.manual_seed(131)
    model = _StubModel(hidden=32, inter=64, layers=2).to(torch.bfloat16)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)

    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model)
    R = _orthonormal_basis(32, rank=2, seed=137)

    k0_d0 = torch.randn(24, 16) @ torch.randn(16, 64)
    ns_d0 = compute_nullspace_basis(k0_d0, nullspace_fraction=0.5, module_name="model.layers.0.mlp.down_proj")
    ns_o1 = compute_nullspace_basis(torch.randn(16, 8) @ torch.randn(8, 32), nullspace_fraction=0.5)

    nullspace_bases = {
        "model.layers.0.mlp.down_proj": ns_d0,
        "model.layers.1.self_attn.o_proj": ns_o1.basis,  # raw Tensor accepted too
    }
    gammas = (
        {kind: {i: torch.rand(32) + 0.5 for i in range(2)} for kind in ("attn", "mlp")}
        if with_gamma
        else None
    )

    undo = WeightUndo(keep_factors=True)
    stats = apply_edit(
        model,
        R,
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        norm_mode=norm_mode,
        gammas=gammas,
        undo=undo,
        nullspace_bases=nullspace_bases,
    )

    # Stats record nullspace metadata.
    ns_stat_d0 = stats["mlp"]["model.layers.0.mlp.down_proj"]["nullspace"]
    assert ns_stat_d0["input_dim"] == 64
    assert ns_stat_d0["nullspace_dim"] == 32
    assert ns_stat_d0["fraction"] == pytest.approx(0.5)
    assert "retained_energy_ratio" in ns_stat_d0

    ns_stat_o1 = stats["attn"]["model.layers.1.self_attn.o_proj"]["nullspace"]
    assert ns_stat_o1 == {"input_dim": 32, "nullspace_dim": 16, "fraction": 0.5}

    # WeightUndo kept rank-2 factors for every edited module.
    for change in undo.changes():
        assert change["form"] == "low_rank"
        assert change["Q"].shape[1] == 2
        assert change["B"].shape[0] == 2

    # Exact energy accounting check under norm_mode == "none" on float32-equivalent comparison.
    if norm_mode == "none":
        w_after = model.get_parameter("model.layers.0.mlp.down_proj.weight").to(torch.float32)
        w_before = held["model.layers.0.mlp.down_proj.weight"].to(torch.float32)
        actual_energy = float(((w_after - w_before) ** 2).sum().item())
        reported = sum(stats["mlp"]["model.layers.0.mlp.down_proj"]["removed_energy_by_row"]) + stats["mlp"][
            "model.layers.0.mlp.down_proj"
        ]["removed_energy_between_rows"]
        assert reported == pytest.approx(actual_energy, rel=5e-2, abs=1e-4)

    # WeightUndo restores every parameter bit-for-bit.
    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


def test_nullspace_edit_leaves_bias_untouched_and_supports_fused_experts():
    torch.manual_seed(149)
    model = _StubModel(hidden=16, inter=24, layers=1)
    model.model.layers[0].mlp.down_proj = nn.Linear(24, 16, bias=True)
    model.model.layers[0].mlp.experts = nn.Module()
    model.model.layers[0].mlp.experts.down_proj = nn.Parameter(torch.randn(3, 16, 12))
    model.model.layers[0].mlp.experts.down_proj_bias = nn.Parameter(torch.randn(3, 16))
    model.config.num_experts = 3

    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model, moe_experts="all")
    fused_name = modules["fused"][0]["parameter"]
    r = _orthonormal_basis(16, rank=1, seed=151).squeeze(0)

    ns_dense = compute_nullspace_basis(torch.randn(8, 4) @ torch.randn(4, 24), nullspace_fraction=0.5)
    ns_exp0 = compute_nullspace_basis(torch.randn(8, 4) @ torch.randn(4, 12), nullspace_fraction=0.5)

    undo = WeightUndo()
    apply_edit(
        model,
        r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        fused_modules=modules["fused"],
        nullspace_bases={
            "model.layers.0.mlp.down_proj": ns_dense,
            f"{fused_name}#0": ns_exp0,
        },
        undo=undo,
    )

    # Dense down_proj bias untouched.
    assert torch.equal(model.model.layers[0].mlp.down_proj.bias, held["model.layers.0.mlp.down_proj.bias"])
    # Fused expert 0 bias untouched; experts 1 & 2 biases projected.
    bias_after = model.model.layers[0].mlp.experts.down_proj_bias
    bias_before = held["model.layers.0.mlp.experts.down_proj_bias"]
    assert torch.equal(bias_after[0], bias_before[0])
    for i in (1, 2):
        assert not torch.equal(bias_after[i], bias_before[i])
        assert abs(float((r @ bias_after[i]).item())) < 1e-5

    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n


def test_apply_edit_preflight_refuses_conflicts_and_invalid_nullspace_atomically():
    torch.manual_seed(157)
    model = _StubModel(hidden=16, inter=24, layers=1)
    held = {n: p.detach().clone() for n, p in model.named_parameters()}
    modules = find_edit_modules(model, targets="out+qkv", classify_input=False)
    r = _orthonormal_basis(16, rank=1, seed=163).squeeze(0)
    ns_good = compute_nullspace_basis(torch.randn(10, 24), nullspace_fraction=0.5)

    # 1. Input-side module rejected before any mutation.
    with pytest.raises(ValueError, match="nullspace_bases is only supported for output-side"):
        apply_edit(
            model,
            r,
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            input_modules=modules["attn_in"],
            input_alphas={0: 0.5},
            nullspace_bases={"model.layers.0.self_attn.q_proj": _orthonormal_basis(16, 8, seed=1).T},
        )
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n

    # 2. Conflicting column_masks + nullspace_bases on the same module rejected before any mutation.
    with pytest.raises(ValueError, match="cannot specify both column_masks and nullspace_bases"):
        apply_edit(
            model,
            r,
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            column_masks={"model.layers.0.mlp.down_proj": torch.tensor([0, 1, 2])},
            nullspace_bases={"model.layers.0.mlp.down_proj": ns_good},
        )
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n

    # 3. Shape mismatch on nullspace_bases rejected before any mutation.
    with pytest.raises(ValueError, match="shape"):
        apply_edit(
            model,
            r,
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            nullspace_bases={"model.layers.0.mlp.down_proj": torch.eye(10, 5)},
        )
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n

    # 4. norm_mode="full" with nullspace_bases rejected before any mutation.
    with pytest.raises(ValueError, match="norm_mode='full' is incompatible with nullspace_bases"):
        apply_edit(
            model,
            r,
            attn_alphas={0: 1.0},
            mlp_alphas={0: 1.0},
            attn_modules=modules["attn"],
            mlp_modules=modules["mlp"],
            norm_mode="full",
            nullspace_bases={"model.layers.0.mlp.down_proj": ns_good},
        )
    for n, p in model.named_parameters():
        assert torch.equal(p, held[n]), n
