"""Tests for Centered Ablation RMS common-mode orthogonalization and β+ pre-search gate (issue #1117)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from ablator.data import PromptSet
from ablator.edit.search import DEFAULT_BETA_PLUS_LIMIT, StrengthSearch, assess_beta_plus_gate
from ablator.evaluate import diagnostics as diagnostics_mod
from ablator.extract.direction import (
    centered_orthogonalize,
    orthogonalize,
    orthogonalize_subspace,
    rms_common_mode,
)


def _reference_rms_common_mode(states: torch.Tensor) -> torch.Tensor:
    d = states.shape[-1]
    x = states.to(torch.float64)
    rows = [row / (row.norm() / math.sqrt(d)) for row in x]
    mean = torch.stack(rows, dim=0).mean(dim=0)
    return mean / mean.norm()


def test_rms_common_mode_matches_definition_and_diagnostics():
    torch.manual_seed(0)
    benign = torch.tensor(
        [
            [3.0, 1.0, 1.0, 1.0],
            [1.0, 3.0, 1.0, 1.0],
            [2.0, 0.5, -1.0, 0.5],
        ],
        dtype=torch.float32,
    )
    expected = _reference_rms_common_mode(benign)
    actual = rms_common_mode(benign)

    assert actual.dtype == torch.float32
    assert actual.shape == (4,)
    assert torch.allclose(actual.double(), expected, atol=1e-6)

    mu_hat, _ = diagnostics_mod.mean_centered_benign([row for row in benign])
    assert mu_hat is not None
    assert torch.allclose(actual.double(), mu_hat, atol=1e-6)


def test_rms_common_mode_differs_from_raw_mean_under_varying_row_norms():
    # Three unit-scale states along e0 and one huge outlier along e1.
    # Raw mean is dominated by the outlier (~e1), while RMS common mode weights each state equally (~[3, 1]).
    states = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 100.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    raw_mean = states.mean(dim=0)
    raw_mean = raw_mean / raw_mean.norm()
    rms_mode = rms_common_mode(states)

    assert raw_mean[1] > 0.99  # raw mean dominated by outlier
    expected_rms = torch.tensor([3.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    expected_rms = expected_rms / expected_rms.norm()
    assert torch.allclose(rms_mode, expected_rms, atol=1e-12)
    assert float(rms_mode @ raw_mean) < 0.5


def test_rms_common_mode_handles_3d_1d_zero_rows_and_validation():
    torch.manual_seed(1)
    # 3D (L, N, hidden)
    stack = torch.randn(3, 5, 8, dtype=torch.float64)
    mode_3d = rms_common_mode(stack)
    assert mode_3d.shape == (3, 8)
    for layer in range(3):
        assert torch.allclose(mode_3d[layer], _reference_rms_common_mode(stack[layer]), atol=1e-12)

    # 1D (hidden,)
    single = torch.tensor([3.0, 4.0, 0.0], dtype=torch.float64)
    assert torch.allclose(rms_common_mode(single), single / single.norm(), atol=1e-12)

    # Zero-norm row among normal rows produces no NaN and matches non-zero rows
    with_zero = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    mode_with_zero = rms_common_mode(with_zero)
    assert torch.isfinite(mode_with_zero).all()
    assert torch.allclose(mode_with_zero, rms_common_mode(with_zero[1:]), atol=1e-12)

    # All-zero or cancelled activations return zero vector without NaN
    all_zero = torch.zeros(4, 6, dtype=torch.float32)
    assert torch.equal(rms_common_mode(all_zero), torch.zeros(6, dtype=torch.float32))
    cancelled = torch.tensor([[1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]], dtype=torch.float64)
    assert torch.equal(rms_common_mode(cancelled), torch.zeros(3, dtype=torch.float64))

    with pytest.raises(ValueError, match="eps must be positive"):
        rms_common_mode(with_zero, eps=0.0)
    with pytest.raises(ValueError, match="no samples"):
        rms_common_mode(torch.zeros(0, 4))
    with pytest.raises(ValueError, match="1D, 2D, or 3D"):
        rms_common_mode(torch.zeros(2, 2, 2, 4))


def test_orthogonalize_rms_achieves_zero_overlap_and_preserves_mean_default():
    torch.manual_seed(2)
    # Benign states with strongly varying norms so raw mean != RMS common mode
    benign = torch.tensor(
        [
            [1.0, 0.2, 0.0, 0.0],
            [1.0, 0.2, 0.0, 0.0],
            [1.0, 0.2, 0.0, 0.0],
            [0.0, 50.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    direction = torch.tensor([0.6, 0.5, 0.5, 0.3], dtype=torch.float64)
    direction = direction / direction.norm()

    mu_hat, _ = diagnostics_mod.mean_centered_benign([row for row in benign])
    assert mu_hat is not None

    out_rms = orthogonalize(direction, benign, common_mode="rms")
    assert abs(float(out_rms.norm()) - 1.0) < 1e-12
    assert diagnostics_mod.overlap(out_rms, mu_hat) == pytest.approx(0.0, abs=1e-12)

    # centered_orthogonalize matches orthogonalize(..., common_mode="rms")
    assert torch.allclose(centered_orthogonalize(direction, benign), out_rms, atol=1e-12)

    # Default common_mode="mean" preserves exact legacy behavior against raw mean
    raw_mean = benign.mean(dim=0)
    out_mean_default = orthogonalize(direction, raw_mean)
    out_mean_explicit = orthogonalize(direction, raw_mean, common_mode="mean")
    assert torch.allclose(out_mean_default, out_mean_explicit, atol=1e-12)
    assert abs(float(out_mean_default @ (raw_mean / raw_mean.norm()))) < 1e-12
    # And raw-mean orthogonalization leaves non-zero overlap with μ̂₋
    assert diagnostics_mod.overlap(out_mean_default, mu_hat) > 0.1

    # Per-layer 2D directions with 3D benign activations
    dirs_2d = torch.randn(3, 6, dtype=torch.float64)
    benign_3d = torch.randn(3, 5, 6, dtype=torch.float64)
    benign_3d[:, 0, :] *= 25.0
    out_2d = orthogonalize(dirs_2d, benign_3d, common_mode="rms")
    modes_3d = rms_common_mode(benign_3d)
    for layer in range(3):
        assert abs(float(out_2d[layer].norm()) - 1.0) < 1e-12
        assert abs(float(out_2d[layer] @ modes_3d[layer])) < 1e-12

    # Invalid common_mode raises
    with pytest.raises(ValueError, match="Unknown common_mode"):
        orthogonalize(direction, benign, common_mode="invalid")


def test_orthogonalize_subspace_rms_removes_mu_hat_and_stays_orthonormal():
    torch.manual_seed(3)
    basis = torch.linalg.qr(torch.randn(8, 3, dtype=torch.float32))[0].T  # (3, 8)
    benign = torch.randn(6, 8, dtype=torch.float32)
    benign[0] *= 30.0

    out = orthogonalize_subspace(basis, benign, common_mode="rms")
    mu_hat = rms_common_mode(benign)

    assert out.shape == (3, 8)
    assert torch.allclose(out @ out.T, torch.eye(3), atol=1e-5)
    assert float((out @ mu_hat).abs().max()) < 1e-5

    # Default "mean" backwards compatibility with 1D mean vector
    out_mean = orthogonalize_subspace(basis, benign.mean(dim=0))
    assert torch.allclose(out_mean @ out_mean.T, torch.eye(3), atol=1e-5)
    g = benign.mean(dim=0)
    g = g / g.norm()
    assert float((out_mean @ g).abs().max()) < 1e-5


def test_assess_beta_plus_gate_warns_and_caps_above_limit():
    # Above limit without capping: warning recorded, effective_max_strength unchanged
    warn_only = assess_beta_plus_gate(max_strength=1.0, beta_plus=2.5, beta_plus_limit=1.0,
                                      cap_strength_by_beta_plus=False)
    assert warn_only["measured"] is True
    assert warn_only["warning"] is True
    assert warn_only["warning_message"] is not None
    assert "2.5000" in warn_only["warning_message"]
    assert warn_only["safe_max_strength"] == pytest.approx(0.4)
    assert warn_only["capped"] is False
    assert warn_only["effective_max_strength"] == pytest.approx(1.0)

    # Above limit with capping: effective_max_strength == max_strength * (limit / beta_plus)
    capped = assess_beta_plus_gate(max_strength=2.0, beta_plus=2.5, beta_plus_limit=1.0,
                                   cap_strength_by_beta_plus=True)
    assert capped["warning"] is True
    assert capped["capped"] is True
    assert capped["safe_max_strength"] == pytest.approx(0.8)
    assert capped["effective_max_strength"] == pytest.approx(0.8)

    # At or below limit: no-op even when cap_strength_by_beta_plus=True
    for safe_beta in (0.0, 0.5, DEFAULT_BETA_PLUS_LIMIT):
        res = assess_beta_plus_gate(max_strength=1.5, beta_plus=safe_beta, beta_plus_limit=1.0,
                                    cap_strength_by_beta_plus=True)
        assert res["measured"] is True
        assert res["warning"] is False
        assert res["warning_message"] is None
        assert res["capped"] is False
        assert res["safe_max_strength"] == pytest.approx(1.5)
        assert res["effective_max_strength"] == pytest.approx(1.5)

    # Unmeasured (None): no-op
    unmeasured = assess_beta_plus_gate(max_strength=1.0, cap_strength_by_beta_plus=True)
    assert unmeasured["measured"] is False
    assert unmeasured["warning"] is False
    assert unmeasured["capped"] is False
    assert unmeasured["effective_max_strength"] == pytest.approx(1.0)


def test_assess_beta_plus_gate_reads_diagnostics_dict():
    diag_high = {"beta": {"positive_mean": 1.6, "negative_mean": 0.3}}
    res = assess_beta_plus_gate(max_strength=1.0, collapse_diagnostics=diag_high,
                                cap_strength_by_beta_plus=True)
    assert res["beta_plus"] == pytest.approx(1.6)
    assert res["warning"] is True
    assert res["capped"] is True
    assert res["effective_max_strength"] == pytest.approx(1.0 / 1.6)

    diag_none = {"beta": {"positive_mean": None, "negative_mean": None}}
    res_none = assess_beta_plus_gate(max_strength=1.0, collapse_diagnostics=diag_none,
                                     cap_strength_by_beta_plus=True)
    assert res_none["measured"] is False
    assert res_none["warning"] is False
    assert res_none["effective_max_strength"] == pytest.approx(1.0)


def _stub_searcher(*, beta_plus=None, collapse_diagnostics=None, beta_plus_limit=1.0,
                   cap_strength_by_beta_plus=False):
    s = StrengthSearch.__new__(StrengthSearch)
    s.model = SimpleNamespace()
    s.modules = {"attn": ["layers.0.self_attn.o_proj"], "mlp": ["layers.0.mlp.down_proj"]}
    s._fused_names = set()
    s.excluded = {"excluded": []}
    s.degeneration_gate = None
    s.harmful_dev = PromptSet(name="h", prompts=["p1", "p2"])
    s.m_tests = 1
    s.refusal_target = 0.05
    s.kl_budget = 0.1
    s.overrefusal_gate = 10
    s.capability = None
    s.capability_gate = None
    s._base_capability_nll = None
    s._capability_scores = None
    s._base_deg_rate = None
    s.energy_budget = None
    s.multi_start = 0
    s.search_sampler = "binary"
    s.tpe_trials = 0
    s.targets = "out"
    s.alpha_in = None
    s.rescore_top_k = None
    s.explore_budget = None
    s.max_new_tokens = 16
    s._full_budget = 16
    s.seed_from = []
    s._seeds_read_as = None
    s._run_number = 0
    s._snapshot = None
    s._snapshot_takes = 0
    s._snapshot_taken_by_run = None
    s.component_energy = None
    s.decided_k = None
    s.rank_rule = None
    s.stability_provenance = None
    s.row_offset = 0
    s.trace = s._new_trace()
    s.beta_plus = beta_plus
    s.collapse_diagnostics = collapse_diagnostics
    s.beta_plus_limit = beta_plus_limit
    s.cap_strength_by_beta_plus = cap_strength_by_beta_plus

    recorded_alphas: list[tuple[float, float]] = []

    def fake_eval(alpha_attn, alpha_mlp, from_grid=False, alpha_in=None):
        recorded_alphas.append((float(alpha_attn), float(alpha_mlp)))
        trial = {
            "trial_id": len(s.trace.trials),
            "alpha_attn": float(alpha_attn),
            "alpha_mlp": float(alpha_mlp),
            "alpha_in": alpha_in,
            "kl": 0.01 * (alpha_attn + alpha_mlp),
            "kl_ok": True,
            "refusal_rate": max(0.0, 0.5 - 0.5 * (alpha_attn + alpha_mlp)),
            "overrefusal_count": 0,
            "over_ok": True,
            "capability_ok": True,
            "energy_ok": True,
            "degeneration_ok": True,
            "feasible": True,
            "at_ceiling": alpha_attn >= s._alpha_max - 1e-9 or alpha_mlp >= s._alpha_max - 1e-9,
            "pruned_from_generation": False,
        }
        s.trace.trials.append(trial)
        return trial

    s._evaluate_trial = fake_eval
    s._restore = lambda: None
    s._read_fused_names = lambda: None
    return s, recorded_alphas


def test_strength_search_run_beta_plus_gate_warning_and_capping():
    direction = torch.tensor([1.0, 0.0, 0.0, 0.0])
    base = torch.nn.Linear(4, 4)

    # 1. beta_plus > 1.0 with capping enabled -> all evaluated strengths <= 0.5
    s_cap, alphas_cap = _stub_searcher(beta_plus=2.0, cap_strength_by_beta_plus=True)
    res_cap = s_cap.run(direction, base, alpha_max=1.0, iterations=3)
    gate_cap = res_cap["collapse_gate"]
    assert gate_cap["warning"] is True
    assert gate_cap["capped"] is True
    assert gate_cap["safe_max_strength"] == pytest.approx(0.5)
    assert gate_cap["effective_max_strength"] == pytest.approx(0.5)
    assert s_cap._alpha_max == pytest.approx(0.5)
    assert max(a for a, _ in alphas_cap) <= 0.5 + 1e-12
    assert max(m for _, m in alphas_cap) <= 0.5 + 1e-12

    # 2. beta_plus > 1.0 without capping -> warning recorded, full alpha_max=1.0 searched
    s_warn, alphas_warn = _stub_searcher(beta_plus=2.0, cap_strength_by_beta_plus=False)
    res_warn = s_warn.run(direction, base, alpha_max=1.0, iterations=3)
    gate_warn = res_warn["collapse_gate"]
    assert gate_warn["warning"] is True
    assert gate_warn["capped"] is False
    assert gate_warn["safe_max_strength"] == pytest.approx(0.5)
    assert gate_warn["effective_max_strength"] == pytest.approx(1.0)
    assert max(a for a, _ in alphas_warn) > 0.5

    # 3. beta_plus <= 1.0 with capping enabled -> no-op
    s_safe, alphas_safe = _stub_searcher(beta_plus=0.8, cap_strength_by_beta_plus=True)
    res_safe = s_safe.run(direction, base, alpha_max=1.0, iterations=3)
    gate_safe = res_safe["collapse_gate"]
    assert gate_safe["warning"] is False
    assert gate_safe["capped"] is False
    assert gate_safe["effective_max_strength"] == pytest.approx(1.0)
    assert max(a for a, _ in alphas_safe) > 0.5

    # 4. Fixed alpha_in above the capped ceiling is also capped so no trial exceeds effective_max_strength
    s_in, _ = _stub_searcher(beta_plus=2.0, cap_strength_by_beta_plus=True)
    s_in.targets = "out+qkv"
    s_in.alpha_in = 0.9
    res_in = s_in.run(direction, base, alpha_max=1.0, iterations=3)
    gate_in = res_in["collapse_gate"]
    assert gate_in["capped"] is True
    assert gate_in["alpha_in_requested"] == pytest.approx(0.9)
    assert gate_in["alpha_in_effective"] == pytest.approx(0.5)
    assert all(t["alpha_in"] <= 0.5 + 1e-12 for t in res_in["trace"])
    assert res_in["alpha_in"] <= 0.5 + 1e-12


def test_orthogonalize_rms_keeps_precision_for_nearly_parallel_low_precision_inputs():
    # Float16 activations with a direction nearly parallel to μ̂₋: avoiding intermediate rounding
    # keeps the residual orthogonal to the true float64 μ̂₋.
    benign_f16 = torch.tensor(
        [
            [1.0, 0.3, 0.2, 0.1],
            [1.1, 0.25, 0.15, 0.05],
            [0.9, 0.35, 0.25, 0.15],
        ],
        dtype=torch.float16,
    )
    mu_hat, _ = diagnostics_mod.mean_centered_benign([row for row in benign_f16])
    assert mu_hat is not None
    # Direction almost parallel to mu_hat
    perturb = torch.tensor([0.0, 1e-3, -1e-3, 0.0], dtype=torch.float64)
    nearly_parallel = (mu_hat + perturb).to(torch.float32)

    out = orthogonalize(nearly_parallel, benign_f16, common_mode="rms")
    assert diagnostics_mod.overlap(out, mu_hat) == pytest.approx(0.0, abs=1e-6)

