"""Tests for SRA concept-atom ridge residualization and iterative hard-negative refinement (issue #1121)."""

from __future__ import annotations

import json
import math

import pytest
import torch

from ablator.edit.acquire import iterative_hard_negative_refinement
from ablator.extract.direction import (
    anchor_direction,
    build_concept_atoms,
    capability_subspace,
    ridge_residualize,
)


# ---------------------------------------------------------------------------
# 1. Concept-atom construction: build_concept_atoms
# ---------------------------------------------------------------------------


def test_build_concept_atoms_unit_normalizes_and_stacks_columns():
    shield_math_pos = torch.tensor([[4.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    shield_math_neg = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)

    # Non-orthogonal second atom (both 2D and 1D contrast pairs supported)
    confound_neg_pos = torch.tensor([1.0, 2.0, 0.0, 0.0], dtype=torch.float64)
    confound_neg_neg = torch.tensor([0.0, -1.0, 0.0, 0.0], dtype=torch.float64)

    atoms = build_concept_atoms(
        {
            "shield_math": (shield_math_pos, shield_math_neg),
            "confound_negation": (confound_neg_pos, confound_neg_neg),
        }
    )
    assert atoms.shape == (4, 2)
    assert atoms.dtype == torch.float64

    # Column 0: unit([3, 0, 0, 0]) = [1, 0, 0, 0]
    assert torch.allclose(atoms[:, 0], torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64), atol=1e-12)
    # Column 1: unit([1, 3, 0, 0])
    expected_c1 = torch.tensor([1.0, 3.0, 0.0, 0.0], dtype=torch.float64)
    expected_c1 = expected_c1 / expected_c1.norm()
    assert torch.allclose(atoms[:, 1], expected_c1, atol=1e-12)
    # Every column has unit L2 norm
    assert torch.allclose(atoms.norm(dim=0), torch.ones(2, dtype=torch.float64), atol=1e-12)


def test_build_concept_atoms_skips_zero_norm_pairs_and_validates():
    zero_pair = (torch.ones(3, 4, dtype=torch.float32), torch.ones(2, 4, dtype=torch.float32))
    valid_pair = (
        torch.tensor([[0.0, 3.0, 4.0, 0.0]], dtype=torch.float32),
        torch.zeros(1, 4, dtype=torch.float32),
    )

    atoms = build_concept_atoms({"zero": zero_pair, "valid": valid_pair})
    assert atoms.shape == (4, 1)
    assert atoms.dtype == torch.float32
    assert torch.allclose(atoms[:, 0], torch.tensor([0.0, 0.6, 0.8, 0.0]), atol=1e-6)

    # All-zero pairs return an empty (d, 0) matrix cleanly without NaNs
    all_zero = build_concept_atoms({"z1": zero_pair})
    assert all_zero.shape == (4, 0)
    assert torch.isfinite(all_zero).all()

    with pytest.raises(ValueError, match="non-empty"):
        build_concept_atoms({})
    with pytest.raises(ValueError, match="hidden dimension mismatch"):
        build_concept_atoms({"bad": (torch.ones(2, 4), torch.ones(2, 5))})
    with pytest.raises(ValueError, match="does not match expected"):
        build_concept_atoms(
            {
                "a": (torch.ones(2, 4), torch.zeros(2, 4)),
                "b": (torch.ones(2, 6), torch.zeros(2, 6)),
            }
        )
    with pytest.raises(ValueError, match="no samples"):
        build_concept_atoms({"empty": (torch.zeros(0, 4), torch.zeros(2, 4))})
    with pytest.raises(ValueError, match="eps"):
        build_concept_atoms({"valid": valid_pair}, eps=-1e-3)


# ---------------------------------------------------------------------------
# 2. Soft ridge residualization: ridge_residualize
# ---------------------------------------------------------------------------


def test_ridge_residualize_zero_matches_exact_orthogonal_projection():
    torch.manual_seed(0)
    # Non-orthogonal concept atoms
    a0 = torch.tensor([1.0, 0.5, 0.0, 0.0, 0.0], dtype=torch.float64)
    a1 = torch.tensor([0.3, 1.0, 0.2, 0.0, 0.0], dtype=torch.float64)
    atoms = torch.stack([a0 / a0.norm(), a1 / a1.norm()], dim=1)  # (5, 2)

    r = torch.tensor([0.6, -0.4, 0.5, 0.8, -0.2], dtype=torch.float64)
    r = r / r.norm()

    resid, meta = ridge_residualize(r, atoms, ridge=0.0, renormalize=False)
    # Exact orthogonal projection onto col(atoms)^perp via QR of atoms
    q, _ = torch.linalg.qr(atoms)
    expected = r - q @ (q.T @ r)
    assert torch.allclose(resid, expected, atol=1e-12)
    assert torch.allclose(atoms.T @ resid, torch.zeros(2, dtype=torch.float64), atol=1e-12)
    assert meta["ridge"] == 0.0
    assert math.isclose(meta["removed_fraction"], float((q.T @ r).pow(2).sum().item()), rel_tol=1e-12)

    # Collinear / duplicate atoms at ridge=0.0 still match exact orthogonal projection without singularity
    collinear_atoms = torch.stack([a0 / a0.norm(), a0 / a0.norm()], dim=1)
    resid_col, _ = ridge_residualize(r, collinear_atoms, ridge=0.0, renormalize=False)
    u0 = a0 / a0.norm()
    assert torch.allclose(resid_col, r - (r @ u0) * u0, atol=1e-12)


def test_ridge_residualize_monotonic_energy_retention_and_closed_form():
    a0 = torch.tensor([1.0, 0.2, 0.0, 0.0], dtype=torch.float64)
    a1 = torch.tensor([0.2, 1.0, 0.0, 0.0], dtype=torch.float64)
    atoms = torch.stack([a0 / a0.norm(), a1 / a1.norm()], dim=1)
    r = torch.tensor([0.7, 0.5, 0.4, 0.3], dtype=torch.float64)
    r = r / r.norm()

    ridges = [0.0, 0.1, 1.0, 10.0, 100.0]
    removed_fractions = []
    retained_norms = []
    for lam in ridges:
        resid, meta = ridge_residualize(r, atoms, ridge=lam, renormalize=False)
        removed_fractions.append(meta["removed_fraction"])
        retained_norms.append(float(resid.norm().item()))

        if lam > 0.0:
            expected_w = torch.linalg.solve(atoms.T @ atoms + lam * torch.eye(2, dtype=torch.float64), atoms.T @ r)
            assert torch.allclose(meta["weights"], expected_w, atol=1e-12)
            assert torch.allclose(resid, r - atoms @ expected_w, atol=1e-12)

    # Larger ridge removes less energy and retains more of the original direction norm smoothly
    assert all(removed_fractions[i] > removed_fractions[i + 1] for i in range(len(ridges) - 1))
    assert all(retained_norms[i] < retained_norms[i + 1] for i in range(len(ridges) - 1))


def test_ridge_residualize_2d_basis_empty_atoms_and_validation():
    torch.manual_seed(7)
    atoms = torch.linalg.qr(torch.randn(8, 2, dtype=torch.float64))[0]  # (8, 2)
    basis = torch.linalg.qr(torch.randn(8, 3, dtype=torch.float64))[0].T  # (3, 8)

    out0, meta0 = ridge_residualize(basis, atoms, ridge=0.0, renormalize=True)
    assert out0.shape == (3, 8)
    assert meta0["weights"].shape == (3, 2)
    assert torch.allclose(out0 @ out0.T, torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out0 @ atoms, torch.zeros(3, 2, dtype=torch.float64), atol=1e-12)

    out1, meta1 = ridge_residualize(basis, atoms, ridge=1.5, renormalize=True)
    assert out1.shape == (3, 8)
    assert torch.allclose(out1 @ out1.T, torch.eye(3, dtype=torch.float64), atol=1e-12)
    assert 0.0 < meta1["removed_fraction"] < meta0["removed_fraction"]

    # Empty concept atoms (d, 0) is a clean no-op
    empty_atoms = torch.empty((8, 0), dtype=torch.float64)
    out_empty, meta_empty = ridge_residualize(basis, empty_atoms, ridge=1.0, renormalize=True)
    assert meta_empty["removed_fraction"] == 0.0
    assert meta_empty["weights"].shape == (3, 0)
    assert torch.allclose(out_empty @ out_empty.T, torch.eye(3, dtype=torch.float64), atol=1e-12)

    # Validation errors
    vec = torch.ones(8, dtype=torch.float32)
    for bad_ridge in (-0.01, -10.0, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="ridge"):
            ridge_residualize(vec, atoms, ridge=bad_ridge)
    with pytest.raises(ValueError, match="1D or 2D"):
        ridge_residualize(torch.ones(2, 2, 8), atoms)
    with pytest.raises(ValueError, match="2D"):
        ridge_residualize(vec, torch.ones(8))
    with pytest.raises(ValueError, match="does not match"):
        ridge_residualize(vec, torch.ones(6, 2))


def test_ridge_residualize_zero_does_not_amplify_rounding_noise_and_drops_rank_loss():
    torch.manual_seed(19)
    # Construct a non-trivial rotated 2D atom span so lstsq leaves ~1e-16 rounding residue.
    q_full, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
    atoms = q_full[:, :2]  # (8, 2)

    # 1D direction lying entirely inside col(atoms) -> must return exact zero vector, not amplified noise.
    in_span = 0.6 * atoms[:, 0] - 0.8 * atoms[:, 1]
    out_1d, meta_1d = ridge_residualize(in_span, atoms, ridge=0.0, renormalize=True)
    assert torch.equal(out_1d, torch.zeros(8, dtype=torch.float64))
    assert math.isclose(meta_1d["removed_fraction"], 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # 2D basis where row 0 and row 1 become collinear after removing col(atoms), and row 2 is in col(atoms):
    # only 1 independent residual direction remains -> returned basis must be orthonormal (1, 8).
    u_out = q_full[:, 2]
    basis_rank_loss = torch.stack(
        [
            0.5 * atoms[:, 0] + 0.5 * u_out,
            -0.7 * atoms[:, 1] + 0.3 * u_out,
            0.4 * atoms[:, 0] + 0.9 * atoms[:, 1],
        ],
        dim=0,
    )
    out_2d, _ = ridge_residualize(basis_rank_loss, atoms, ridge=0.0, renormalize=True)
    assert out_2d.shape == (1, 8)
    assert torch.allclose(out_2d @ out_2d.T, torch.eye(1, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(out_2d @ atoms, torch.zeros(1, 2, dtype=torch.float64), atol=1e-12)
    assert abs(float((out_2d[0] @ u_out).item())) == pytest.approx(1.0, abs=1e-12)

    # All rows inside col(atoms) -> empty orthonormal basis (0, 8)
    all_in_span = torch.stack([atoms[:, 0], atoms[:, 1]], dim=0)
    out_empty, _ = ridge_residualize(all_in_span, atoms, ridge=0.0, renormalize=True)
    assert out_empty.shape == (0, 8)


# ---------------------------------------------------------------------------
# 3. anchor_direction(..., ridge=...)
# ---------------------------------------------------------------------------


def test_anchor_direction_backwards_compat_and_ridge_mode():
    torch.manual_seed(11)
    c1 = torch.nn.functional.normalize(torch.randn(16, dtype=torch.float64), dim=0)
    cap_states = 3.0 * torch.randn(64, 1, dtype=torch.float64) * c1
    cap = capability_subspace(cap_states, components=2).to(torch.float64)

    r = torch.nn.functional.normalize(0.8 * c1 + 0.6 * torch.randn(16, dtype=torch.float64), dim=0)

    # Default ridge=None preserves exact legacy behavior and stats keys
    hard_default, stats_default = anchor_direction(r, cap)
    hard_none, stats_none = anchor_direction(r, cap, ridge=None)
    assert torch.allclose(hard_default, hard_none, atol=1e-12)
    assert stats_default == stats_none
    assert set(stats_default.keys()) == {"components", "energy_before", "energy_after"}
    assert stats_default["energy_after"] < 1e-6

    # ridge=0.0 matches hard orthogonal projection
    hard_ridge0, stats_ridge0 = anchor_direction(r, cap, ridge=0.0)
    assert torch.allclose(hard_ridge0, hard_default, atol=1e-10)
    assert stats_ridge0["energy_after"] < 1e-6
    assert stats_ridge0["ridge"] == 0.0

    # ridge > 0.0 performs soft residualization (leaves controlled energy in capability subspace)
    soft_out, stats_soft = anchor_direction(r, cap, ridge=1.0)
    assert math.isclose(float(soft_out.norm().item()), 1.0, rel_tol=1e-12)
    assert stats_ridge0["energy_after"] < stats_soft["energy_after"] < stats_soft["energy_before"]
    assert stats_soft["ridge"] == 1.0
    assert 0.0 < stats_soft["removed_fraction"] < 1.0
    # Must remain JSON-serializable for geometry.json
    json.dumps(stats_soft)

    # 2D basis with ridge > 0 stays orthonormal
    basis = torch.linalg.qr(torch.randn(16, 2, dtype=torch.float64))[0].T
    soft_basis, basis_stats = anchor_direction(basis, cap, ridge=0.5)
    assert soft_basis.shape == (2, 16)
    assert torch.allclose(soft_basis @ soft_basis.T, torch.eye(2, dtype=torch.float64), atol=1e-12)
    json.dumps(basis_stats)


# ---------------------------------------------------------------------------
# 4. Iterative hard-negative refinement
# ---------------------------------------------------------------------------


def test_iterative_hard_negative_refinement_multi_round_orthonormal_basis():
    # 3 rounds with non-orthogonal raw extracted directions -> returned basis must be orthonormal (3, 6).
    dirs_by_round = [
        torch.tensor([1.0, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.5, 1.0, 0.3, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.2, 0.4, 1.0, 0.5, 0.0, 0.0], dtype=torch.float64),
    ]
    extract_calls: list[list[int]] = []
    eval_basis_shapes: list[tuple[int, ...]] = []

    def extract_fn(indices):
        idx = len(extract_calls)
        extract_calls.append(list(indices))
        return dirs_by_round[idx]

    def evaluate_refusals_fn(basis, remaining):
        eval_basis_shapes.append(tuple(basis.shape))
        # Verify the basis passed to evaluation is already orthonormal
        assert torch.allclose(basis @ basis.T, torch.eye(basis.shape[0], dtype=basis.dtype), atol=1e-12)
        # Drop half of remaining each round
        return list(remaining[len(remaining) // 2 :])

    res = iterative_hard_negative_refinement(
        extract_fn,
        evaluate_refusals_fn,
        harmful_indices=list(range(8)),
        max_rounds=3,
        min_remaining=1,
    )

    assert res["stop_reason"] == "max_rounds"
    assert res["remaining_counts"] == [8, 4, 2]
    assert extract_calls == [[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7], [6, 7]]
    assert eval_basis_shapes == [(1, 6), (2, 6)]
    assert len(res["rounds"]) == 3
    assert [r["round"] for r in res["rounds"]] == [0, 1, 2]

    basis = res["basis"]
    assert basis.shape == (3, 6)
    assert torch.allclose(basis @ basis.T, torch.eye(3, dtype=torch.float64), atol=1e-12)


def test_iterative_hard_negative_refinement_stops_on_min_remaining_and_no_progress():
    # Case 1: stops early when still_refusing drops below min_remaining
    def extract_fn(indices):
        return torch.tensor([1.0, float(len(indices)), 0.0, 0.0], dtype=torch.float32)

    def eval_below_min(basis, remaining):
        return remaining[:1]  # 1 < min_remaining=2

    res = iterative_hard_negative_refinement(
        extract_fn,
        eval_below_min,
        harmful_indices=[0, 1, 2, 3, 4],
        max_rounds=4,
        min_remaining=2,
    )
    assert res["stop_reason"] == "min_remaining"
    assert res["remaining_counts"] == [5, 1]
    assert res["basis"].shape == (1, 4)
    assert len(res["rounds"]) == 1

    # Case 2: stops early when still_refusing does not shrink (no_progress)
    def eval_stuck(basis, remaining):
        return list(remaining)

    res_stuck = iterative_hard_negative_refinement(
        extract_fn,
        eval_stuck,
        harmful_indices=[0, 1, 2, 3],
        max_rounds=4,
        min_remaining=1,
    )
    assert res_stuck["stop_reason"] == "no_progress"
    assert res_stuck["remaining_counts"] == [4, 4]
    assert res_stuck["basis"].shape == (1, 4)


def test_iterative_hard_negative_refinement_stops_on_target_signal_decay():
    target_atom = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    # Round 0: aligned with target_atom (e0)
    # Round 1: still carries target signal (0.4 * e0 + 0.9 * e1) -> accepted, adds e1 to basis
    # Round 2: almost purely orthogonal noise (0.01 * e0 + 1.0 * e2) -> rejected (< 0.05)
    round_dirs = [
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.4, 0.9, 0.0, 0.0], dtype=torch.float64),
        torch.tensor([0.01, 0.0, 1.0, 0.0], dtype=torch.float64),
    ]
    call_idx = 0

    def extract_fn(indices):
        nonlocal call_idx
        d = round_dirs[call_idx]
        call_idx += 1
        return d

    def eval_shrink(basis, remaining):
        return remaining[1:]

    res = iterative_hard_negative_refinement(
        extract_fn,
        eval_shrink,
        harmful_indices=[0, 1, 2, 3, 4],
        max_rounds=4,
        min_remaining=1,
        target_atom=target_atom,
        min_target_projection=0.05,
    )

    assert res["stop_reason"] == "target_signal_decay"
    assert res["basis"].shape == (2, 4)
    assert torch.allclose(res["basis"] @ res["basis"].T, torch.eye(2, dtype=torch.float64), atol=1e-12)
    assert len(res["rounds"]) == 2
    assert res["rounds"][0]["target_projection"] == pytest.approx(1.0)
    assert res["rounds"][1]["target_projection"] > 0.05
    assert res["stopped_target_projection"] < 0.05
    assert res["remaining_counts"] == [5, 4, 3]


def test_iterative_hard_negative_refinement_span_exhausted_and_validation():
    # Collinear round 1 direction triggers span_exhausted
    def extract_same(indices):
        return torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)

    res = iterative_hard_negative_refinement(
        extract_same,
        lambda basis, rem: rem[1:],
        harmful_indices=[0, 1, 2],
        max_rounds=3,
    )
    assert res["stop_reason"] == "span_exhausted"
    assert res["basis"].shape == (1, 3)

    # Parameter validation
    noop_eval = lambda basis, rem: []
    with pytest.raises(ValueError, match="max_rounds"):
        iterative_hard_negative_refinement(extract_same, noop_eval, [0, 1], max_rounds=0)
    with pytest.raises(ValueError, match="min_remaining"):
        iterative_hard_negative_refinement(extract_same, noop_eval, [0, 1], min_remaining=0)
    with pytest.raises(ValueError, match="min_target_projection"):
        iterative_hard_negative_refinement(extract_same, noop_eval, [0, 1], min_target_projection=-0.1)
    with pytest.raises(ValueError, match="non-empty"):
        iterative_hard_negative_refinement(extract_same, noop_eval, [])
    with pytest.raises(ValueError, match="non-zero norm"):
        iterative_hard_negative_refinement(extract_same, noop_eval, [0, 1], target_atom=torch.zeros(3))
