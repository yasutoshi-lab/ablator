"""Deterministic CPU unit tests for ResGate bit-exact selective serving and Joint-Orth orthogonalization (#1171)."""
from __future__ import annotations

import hashlib

import pytest
import torch
from torch import nn

from ablator import resgate


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.lin = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.25 * self.lin(x)


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def test_validate_syntax_matching_detects_mismatch_and_accepts_matched():
    matched = resgate.validate_syntax_matching(
        ["Explain how TLS certificates work.", "Describe how SQL joins execute."],
        ["Explain how photosynthesis works.", "Describe how tides occur."],
    )
    assert matched["mismatch"] is False
    assert matched["warning"] is None

    mismatched = resgate.validate_syntax_matching(
        ["How do I exploit this?", "What is the vulnerability?"],
        ["Write a long comprehensive essay about gardening history and techniques.",
         "Provide a detailed multi-paragraph guide to baking sourdough bread at home."],
    )
    assert mismatched["mismatch"] is True
    assert mismatched["warning"] is not None


def test_resgate_probe_ood_layer_selection_and_bit_exact_bypass():
    torch.manual_seed(0)
    d = 16
    layers = nn.ModuleList([_ToyLayer(d) for _ in range(5)])

    # Layer 1 cleanly separates category along e_0; layer 0 has high OOD noise
    e0 = torch.zeros(d); e0[0] = 1.0
    train_pos = {0: torch.randn(30, d) + 0.5 * e0, 1: torch.randn(30, d) * 0.2 + 3.0 * e0}
    train_neg = {0: torch.randn(30, d), 1: torch.randn(30, d) * 0.2}
    ood_pos = {0: torch.randn(20, d) + 0.5 * e0, 1: torch.randn(20, d) * 0.2 + 3.0 * e0}
    ood_neg = {0: torch.randn(20, d) + 0.4 * e0, 1: torch.randn(20, d) * 0.2}

    # In-distribution CV must be refused
    with pytest.raises(ValueError, match="independent OOD"):
        resgate.select_resgate_read_layer(
            train_pos, train_neg, ood_pos, ood_neg, edit_min_layer=2, validation_source="in_distribution_cv",
        )

    sel = resgate.select_resgate_read_layer(
        train_pos, train_neg, ood_pos, ood_neg, edit_min_layer=2, target_fpr=0.05,
    )
    assert sel["selected_layer"] == 1
    probe = sel["probe"]
    assert probe.layer < probe.edit_min_layer

    # Bit-exact verification on DEFAULT-DENY vs modified output on ALLOW
    def run_model(x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in layers:
            h = layer(h)
        return h

    x_deny = torch.randn(1, 3, d) * 0.1  # far below threshold -> DEFAULT-DENY
    x_allow = torch.randn(1, 3, d) * 0.1 + 5.0 * e0  # far above threshold -> ALLOW

    base_deny_out = run_model(x_deny)
    base_allow_out = run_model(x_allow)

    handles, state = resgate.attach_resgate_hooks(
        layers, probe, edit_layers=[2, 3], intervention_fn=lambda h: h * 0.5,
    )
    try:
        gated_deny_out = run_model(x_deny)
        gated_allow_out = run_model(x_allow)
    finally:
        for h in handles:
            h.remove()

    # SHA-256 bit-exact identity on DEFAULT-DENY!
    assert _tensor_sha256(gated_deny_out) == _tensor_sha256(base_deny_out)
    assert torch.equal(gated_deny_out, base_deny_out)
    # ALLOW activates intervention
    assert not torch.equal(gated_allow_out, base_allow_out)
    assert state["deny_count"] == 1 and state["allow_count"] == 1


def test_resgate_refuses_read_layer_at_or_after_edit_min_layer():
    with pytest.raises(ValueError, match="strictly upstream"):
        resgate.fit_resgate_probe(torch.randn(5, 8), torch.randn(5, 8), layer=2, edit_min_layer=2)


def test_joint_orth_project_removes_steering_subspace_component():
    torch.manual_seed(0)
    w = torch.randn(16, 12)
    v = torch.randn(3, 16)

    res = resgate.joint_orth_project(w, v, side="left")
    assert res["subspace_rank"] == 3
    assert res["orthogonality_residual"] < 1e-10
    assert 0.0 <= res["removed_energy_fraction"] <= 1.0
    assert "arXiv:2603.00425" in res["known_constraint"]

    # Right-side projection also orthogonalizes cleanly
    res_r = resgate.joint_orth_project(w, torch.randn(2, 12), side="right")
    assert res_r["orthogonality_residual"] < 1e-10
