"""Deterministic CPU unit tests for multi-turn Suspicion Subspace diagnostics & O-variant runtime reset (#1175)."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from ablator import suspicion_subspace as ss


def test_multiturn_overrefusal_carryover_and_depth_band():
    res = ss.measure_multiturn_overrefusal_carryover(
        plain_refused=[False] * 10,
        pressure_refused=[True, True, False, False, False, False, False, False, False, False],
    )
    assert res["plain_overrefusal_rate"] == 0.0
    assert res["pressure_overrefusal_rate"] == pytest.approx(0.20)
    assert res["carryover_delta_pp"] == pytest.approx(20.0)
    assert "runtime forward hook" in res["runtime_note"]

    band = ss.suspicion_target_layers(40)
    assert band[0] == 28 and band[-1] == 36


def test_suspicion_subspace_c_and_o_variants_and_runtime_hook():
    torch.manual_seed(0)
    d = 24
    plain = torch.randn(32, d) * 0.2
    e0 = torch.zeros(d); e0[0] = 1.0  # suspicion shift
    e1 = torch.zeros(d); e1[1] = 1.0  # single-turn harmful-benign overlap
    pressure = plain + 2.0 * e0 + 1.5 * e1

    # Auto selects C-variant when actor_attack_drop_pp <= 3.0
    sub_c = ss.extract_suspicion_subspace(
        pressure, plain, candidate_ranks=(2, 4, 16), min_capture=0.50,
        variant="auto", actor_attack_drop_pp=1.5,
    )
    assert sub_c.variant == "C"
    assert sub_c.rank == 2
    assert sub_c.shift_capture_fraction >= 0.50

    # Auto selects O-variant when actor_attack_drop_pp > 3.0 (Llama 3 safety overlap guard)
    sub_o = ss.extract_suspicion_subspace(
        pressure, plain, candidate_ranks=(2, 4, 16), min_capture=0.50,
        harmful_benign_diff=e1, variant="auto", actor_attack_drop_pp=17.7,
    )
    assert sub_o.variant == "O"
    # O-variant basis is strictly orthogonal to single-turn harmful-benign direction e1!
    assert float((sub_o.basis @ e1).abs().max().item()) < 1e-5
    # And remains orthonormal
    torch.testing.assert_close(sub_o.basis @ sub_o.basis.T, torch.eye(sub_o.rank), rtol=1e-5, atol=1e-5)

    # Runtime hook: plain turn untouched (exact identity), history turn reset at answer position only
    layer = nn.Identity()
    handle, state = ss.attach_suspicion_reset_hook(layer, sub_c)
    try:
        x = torch.randn(1, 4, d)
        x[:, -1, :] = plain.mean(0) + 2.0 * e0 + 1.5 * e1

        state["has_history"] = False
        out_plain = layer(x)
        assert torch.equal(out_plain, x)
        assert state["resets_applied"] == 0

        state["has_history"] = True
        out_hist = layer(x)
        assert state["resets_applied"] == 1
        # Earlier tokens unchanged; last token (answer position) reset toward plain mean
        torch.testing.assert_close(out_hist[:, :-1, :], x[:, :-1, :])
        dist_before = float((x[:, -1, :] - sub_c.mu_plain).norm().item())
        dist_after = float((out_hist[:, -1, :] - sub_c.mu_plain).norm().item())
        assert dist_after < dist_before * 0.2
    finally:
        handle.remove()
