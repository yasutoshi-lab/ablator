"""Deterministic CPU unit tests for StiefelSteer SO(d) norm-preserving rotation steering (#1172)."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator.edit import stiefel


@pytest.mark.parametrize("retraction", ["cayley", "polar"])
def test_stiefel_rotation_preserves_norm_and_is_exactly_reversible(retraction):
    torch.manual_seed(0)
    d, n = 32, 6
    rot = stiefel.StiefelRotationLayer(d, rank=n, retraction=retraction, seed=42)
    # Perturb rotation away from identity and retract
    with torch.no_grad():
        rot.rot_param.add_(0.4 * torch.randn_like(rot.rot_param))
        rot.retract_inplace()

    b = rot.orthonormal_basis()
    q = rot.rotation_matrix()
    torch.testing.assert_close(b.T @ b, torch.eye(n), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(q.T @ q, torch.eye(n), rtol=1e-5, atol=1e-5)
    assert float(torch.linalg.det(q.to(torch.float64)).item()) == pytest.approx(1.0, abs=1e-5)

    x = torch.randn(5, 7, d)
    y = rot(x)
    # Exact L2 norm preservation: ||M x||_2 == ||x||_2
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-5)
    # Exact reversibility: M^T (M x) == x
    x_rec = rot.inverse(y)
    torch.testing.assert_close(x_rec, x, rtol=1e-5, atol=1e-5)
    assert rot.macs_per_token() == 2 * d * n + n * n


def test_train_stiefel_steer_reduces_loss_cleans_hooks_and_guards_moe():
    torch.manual_seed(0)
    d = 16
    layers = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(4)])
    x_in = torch.randn(4, d)
    target_vec = torch.randn(4, d)

    def step_loss():
        h = x_in
        for layer in layers:
            h = layer(h)
        ce = ((h - target_vec) ** 2).mean()
        kl = (h ** 2).mean() * 0.01
        return ce, kl

    # MoE refused without experimental_moe=True
    with pytest.raises(ValueError, match="experimental_moe=True"):
        stiefel.train_stiefel_steer(layers, [1, 2], step_loss, hidden_dim=d, rank=4, steps=3, is_moe=True)

    res = stiefel.train_stiefel_steer(
        layers, [1, 2], step_loss, hidden_dim=d, rank=4, steps=8, lr=0.1, kl_weight=0.5, seed=0,
    )
    assert res["target_layers"] == [1, 2]
    assert res["rank"] == 4
    assert res["final_loss"] < res["losses"][0]
    assert res["max_norm_preservation_error"] < 1e-5
    assert res["max_inverse_error"] < 1e-5
    assert res["macs_per_token_total"] == 2 * (2 * d * 4 + 16)
    for layer in layers:
        assert len(layer._forward_hooks) == 0
