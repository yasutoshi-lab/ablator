"""Deterministic CPU unit tests for NB-LoRA (approximate nullspace LoRA reparameterization, #1174)."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator import nb_lora


def test_compute_null_basis_enforces_orthogonality_and_guards():
    torch.manual_seed(0)
    # 128 anchor tokens lying strictly in a 4D subspace of R^16
    d = 16
    basis4 = torch.linalg.qr(torch.randn(d, 4))[0]
    h_anchor = torch.randn(128, 4) @ basis4.T  # rank-4 anchor activations

    info = nb_lora.compute_null_basis(h_anchor, energy_threshold=0.99, n_examples=64)
    n_s = info["null_basis"]
    assert info["principal_dim"] == 4
    assert info["null_dim"] == 12
    assert n_s.shape == (16, 12)
    assert info["anchor_projection_leakage"] < 1e-6
    # Columns of N_s are orthonormal
    torch.testing.assert_close(n_s.T @ n_s, torch.eye(12), rtol=1e-5, atol=1e-5)

    # Energy threshold < 0.75 refused
    with pytest.raises(ValueError, match="energy_threshold"):
        nb_lora.compute_null_basis(h_anchor, energy_threshold=0.50, n_examples=64)

    # Anchor set <= 32 examples refused as unstable
    with pytest.raises(ValueError, match="unstable"):
        nb_lora.compute_null_basis(h_anchor, energy_threshold=0.99, n_examples=32)


def test_nb_lora_linear_guarantees_zero_anchor_drift_and_merges_cleanly():
    torch.manual_seed(1)
    d_in, d_out = 16, 12
    basis4 = torch.linalg.qr(torch.randn(d_in, 4))[0]
    h_anchor = torch.randn(100, 4) @ basis4.T

    info = nb_lora.compute_null_basis(h_anchor, energy_threshold=0.99, n_examples=64)
    base = nn.Linear(d_in, d_out, bias=False)
    base_out_anchor = base(h_anchor).detach().clone()

    layer = nb_lora.NBLoRALinear(base, info["null_basis"], rank=4, alpha=8.0, seed=0)
    # Simulate arbitrary gradient updates to B and C
    with torch.no_grad():
        layer.lora_B.copy_(torch.randn_like(layer.lora_B))
        layer.lora_C.copy_(torch.randn_like(layer.lora_C))

    # Structural guarantee: H_anchor @ Delta W^T == 0!
    dw = layer.delta_weight()
    anchor_shift = h_anchor @ dw.T
    assert float(anchor_shift.abs().max().item()) < 1e-5
    torch.testing.assert_close(layer(h_anchor), base_out_anchor, rtol=1e-5, atol=1e-5)

    # Non-anchor input in the nullspace DOES get modified
    h_null = torch.randn(10, d_in)
    h_null = h_null - (h_null @ basis4) @ basis4.T
    assert not torch.allclose(layer(h_null), base(h_null), atol=1e-3)

    # Merge matches forward pass exactly
    expected = layer(h_null).detach().clone()
    merged = layer.merge_into_base()
    torch.testing.assert_close(merged(h_null), expected, rtol=1e-5, atol=1e-5)


def test_shared_qkv_up_profile_reuses_basis_and_skips_down_proj():
    torch.manual_seed(2)
    h_attn = torch.randn(80, 12)
    h_mlp = torch.randn(80, 12)
    bases = nb_lora.build_shared_qkv_and_mlp_null_bases(
        h_attn, h_mlp, energy_threshold=0.99, n_examples=64, target_profile="qkv_up",
    )
    assert bases["q_proj"] is bases["k_proj"] is bases["v_proj"]
    assert "up_proj" in bases and "down_proj" not in bases

    linears = {
        "layers.0.self_attn.q_proj": nn.Linear(12, 12, bias=False),
        "layers.0.self_attn.k_proj": nn.Linear(12, 12, bias=False),
        "layers.0.self_attn.v_proj": nn.Linear(12, 12, bias=False),
        "layers.0.mlp.up_proj": nn.Linear(12, 24, bias=False),
        "layers.0.mlp.down_proj": nn.Linear(24, 12, bias=False),
    }
    wrapped = nb_lora.wrap_modules_with_nb_lora(linears, bases, rank=4)
    assert set(wrapped) == {
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.mlp.up_proj",
    }
