"""Regression tests for ResGate per-row selective serving (#1281)."""

from __future__ import annotations

import hashlib

import torch
import torch.nn as nn

from ablator.resgate import ResGateProbe, attach_resgate_hooks


class _IdentityLayer(nn.Module):
    def __init__(self, return_tuple: bool = True) -> None:
        super().__init__()
        self.return_tuple = return_tuple

    def forward(self, x: torch.Tensor):
        return (x, "aux") if self.return_tuple else x


class _TinyStack(nn.Module):
    def __init__(self, n_layers: int = 3, return_tuple: bool = True) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_IdentityLayer(return_tuple=return_tuple) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


def _sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _make_probe() -> ResGateProbe:
    w = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    return ResGateProbe(
        layer=0,
        edit_min_layer=1,
        weight=w,
        threshold=0.5,
        ridge_alpha=1.0,
        target_fpr=0.01,
        calibration_fpr=0.0,
        calibration_tpr=1.0,
    )


def test_mixed_batch_preserves_bit_exact_deny_rows_and_edits_allow_rows():
    """#1281: mixed batch (batch_size >= 2) must only intervene on ALLOW rows; DENY rows stay bit-exact."""
    model = _TinyStack(n_layers=3, return_tuple=True)
    probe = _make_probe()

    # Batch of 4: rows 0 and 2 are ALLOW (x[..., 0] > 0.5), rows 1 and 3 are DENY (x[..., 0] <= 0.5)
    x = torch.tensor(
        [
            [[0.1, 0.2, 0.3, 0.4], [2.0, -0.5, 0.7, 1.1]],   # ALLOW
            [[0.5, -0.3, 0.9, 0.2], [-1.0, 0.4, -0.8, 0.6]],  # DENY
            [[-0.2, 0.8, 0.1, -0.4], [0.9, 1.2, -0.1, 0.3]],  # ALLOW
            [[0.3, 0.3, 0.3, 0.3], [0.5, -0.9, 0.2, -0.7]],   # DENY (boundary == threshold -> DENY)
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        base_out = model(x)

    delta = torch.tensor([10.0, -5.0, 3.0, 1.0], dtype=torch.float32)
    handles, state = attach_resgate_hooks(
        model.layers,
        probe,
        edit_layers=[1, 2],
        intervention_fn=lambda h: h + delta,
    )
    try:
        with torch.no_grad():
            gated_out = model(x)
    finally:
        for h in handles:
            h.remove()

    assert state["allow"] is True
    assert state["allow_mask"].tolist() == [True, False, True, False]
    assert state["allow_count"] == 2
    assert state["deny_count"] == 2

    # DENY rows (1 and 3) must be bit-exact identical to unedited base output
    for deny_idx in (1, 3):
        assert torch.equal(gated_out[deny_idx], base_out[deny_idx])
        assert _sha256(gated_out[deny_idx]) == _sha256(base_out[deny_idx])

    # ALLOW rows (0 and 2) must receive intervention at both edit layers (2 * delta)
    for allow_idx in (0, 2):
        assert torch.allclose(gated_out[allow_idx], base_out[allow_idx] + 2.0 * delta)


def test_all_deny_batch_bypasses_intervention_fn_completely():
    """#1281: all-DENY batch uses fast bypass path without invoking intervention_fn."""
    model = _TinyStack(n_layers=3, return_tuple=False)
    probe = _make_probe()

    x = torch.tensor(
        [
            [[-2.0, 0.1, 0.2, 0.3]],
            [[0.0, -0.4, 0.5, -0.6]],
        ],
        dtype=torch.float32,
    )
    called = False

    def _boom(h: torch.Tensor) -> torch.Tensor:
        nonlocal called
        called = True
        return h + 1.0

    handles, state = attach_resgate_hooks(model.layers, probe, edit_layers=[1], intervention_fn=_boom)
    try:
        with torch.no_grad():
            out = model(x)
    finally:
        for h in handles:
            h.remove()

    assert called is False
    assert state["allow"] is False
    assert state["allow_mask"].tolist() == [False, False]
    assert state["allow_count"] == 0
    assert state["deny_count"] == 2
    assert torch.equal(out, x)
