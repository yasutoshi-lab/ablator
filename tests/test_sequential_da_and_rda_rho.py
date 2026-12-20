"""Deterministic CPU unit tests for Sequential DA + Momentum extraction and RDA covariance rho_K diagnostics (#1169)."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator.cli import build_parser
from ablator.edit import acquire
from ablator.extract import spectrum


class _ToyBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.5 * torch.tanh(self.proj(x))


def test_sequential_da_differs_causally_from_non_sequential_and_cleans_up_hooks():
    torch.manual_seed(0)
    hidden = 12
    layers = nn.ModuleList([_ToyBlock(hidden) for _ in range(3)])
    x_harm = torch.randn(10, hidden) + 2.0 * torch.eye(hidden)[0]
    x_safe = torch.randn(10, hidden)

    def run_to_layer(k: int) -> tuple[torch.Tensor, torch.Tensor]:
        h, s = x_harm, x_safe
        for i in range(k + 1):
            h = layers[i](h)
            s = layers[i](s)
        return h, s

    # Non-sequential reference (no hooks)
    non_seq_raw = {k: run_to_layer(k)[0].mean(0) - run_to_layer(k)[1].mean(0) for k in range(3)}

    # Sequential DA + Momentum
    res = acquire.sequential_da_extract(layers, run_to_layer, beta=0.95, intervention="da")
    assert res["mode"] == "sequential_da"
    assert res["intervention"] == "da"
    assert res["beta"] == 0.95
    assert res["n_layers"] == 3
    assert set(res["directions"]) == {0, 1, 2}

    # Layer 0 has no prior hooks -> identical raw direction to non-sequential
    torch.testing.assert_close(res["raw_directions"][0], non_seq_raw[0], rtol=1e-5, atol=1e-5)
    # Layer 1 & 2 see DA-intervened activations -> causally different from non-sequential!
    assert not torch.allclose(res["raw_directions"][1], non_seq_raw[1], atol=1e-4)
    # Unit normalized outputs
    for k in range(3):
        assert float(res["directions"][k].norm().item()) == pytest.approx(1.0, abs=1e-5)
    # All forward hooks cleaned up
    for layer in layers:
        assert len(layer._forward_hooks) == 0


def test_sequential_da_refuses_actadd_and_invalid_beta():
    layers = nn.ModuleList([_ToyBlock(8)])
    dummy = lambda k: (torch.randn(4, 8), torch.randn(4, 8))

    with pytest.raises(ValueError, match="Sequential ActAdd"):
        acquire.sequential_da_extract(layers, dummy, beta=0.95, intervention="aa")

    for bad_beta in (-1.0, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="beta"):
            acquire.sequential_da_extract(layers, dummy, beta=bad_beta)


def test_rda_covariance_diagnostics_rho_k_and_orthonormal_basis():
    torch.manual_seed(42)
    d = 16
    # Mean difference along e_0 with ||r|| = 2.0 -> ||r||^2 = 4.0
    # Shared covariance along e_1 with large variance so rho_1 is clearly measurable
    n = 40
    z_h = torch.randn(n, d) * 0.1
    z_s = torch.randn(n, d) * 0.1
    z_h[:, 1] *= 10.0  # variance ~ 1.0 along e_1
    z_s[:, 1] *= 10.0  # variance ~ 1.0 along e_1 -> Sigma_Delta eigenvalue ~ 2.0
    harmful = z_h + 2.0 * torch.eye(d)[0]
    harmless = z_s + 0.5 * torch.eye(d)[2]

    diag = spectrum.rda_covariance_diagnostics(harmful, harmless, max_k=6, eval_ks=(1, 2, 4, 10))
    assert diag["r_norm_sq"] > 3.0
    assert diag["rho_1"] is not None and diag["rho_1"] > 0.2
    assert diag["rho_by_k"][1] <= diag["rho_by_k"][2] <= diag["rho_by_k"][4]
    assert diag["recommended_search_ks"] == [0, 1]
    assert diag["mu_safe"].shape == (d,)

    basis = diag["orthonormal_basis"]
    assert basis.shape[1] == d and basis.shape[0] >= 2
    gram = basis.to(torch.float64) @ basis.to(torch.float64).T
    torch.testing.assert_close(gram, torch.eye(basis.shape[0], dtype=torch.float64), rtol=1e-5, atol=1e-5)


def test_cli_extract_exposes_sequential_da_flags():
    parser = build_parser()
    args = parser.parse_args(["extract", "--model", "m", "--run-dir", "r", "--sequential-da", "--sequential-da-beta", "0.99"])
    assert args.sequential_da is True
    assert args.sequential_da_beta == pytest.approx(0.99)
