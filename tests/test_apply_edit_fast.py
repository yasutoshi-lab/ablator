"""issue #1068: edit_one_tensor skips _col_norms when norm_mode != 'full' and project_out_columns uses batched GEMM.

CPU only, on synthetic tensors.
"""
from __future__ import annotations

from unittest.mock import patch

import torch

import ablator.edit.weights as weights_mod
from ablator.edit.weights import edit_one_tensor, project_out_columns


def test_edit_one_tensor_skips_col_norms_under_norm_mode_none():
    torch.manual_seed(0)
    W = torch.randn(32, 24, dtype=torch.bfloat16)
    r = torch.randn(2, 32, dtype=torch.float32)
    r = r / r.norm(dim=-1, keepdim=True)
    with patch.object(weights_mod, "_col_norms", side_effect=AssertionError("_col_norms must not run for none")):
        W_new, W_base, col_norms, factor = edit_one_tensor(W, r, 0.5, None, "none")
    assert col_norms is None and factor is None
    assert W_new.shape == W.shape and W_base.shape == W.shape


def test_project_out_columns_gemm_matches_outer_sum():
    torch.manual_seed(1)
    W = torch.randn(24, 32, dtype=torch.float32)
    r = torch.randn(3, 32, dtype=torch.float32)
    r = r / r.norm(dim=-1, keepdim=True)
    got = project_out_columns(W, r, 0.7)
    delta = torch.zeros_like(W)
    for row in r:
        delta = delta + torch.outer(W @ row, row)
    expected = W - 0.7 * delta
    assert torch.allclose(got, expected, atol=1e-6, rtol=1e-6)
