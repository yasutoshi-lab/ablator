"""Tests for the split-half stability decision rule (issue #31).

The rule reads the K-th principal angle in every independent split: a single half-pair is one draw of
the sampling variation, and a mean over the angles can hide one weak component. The splits are built by
hand here so the tests do not load a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from scripts.capability_stability import decide_stable_k, split_indices, subspace_similarity


def split(seed: int, angles: list[list[float]], sizes: dict | None = None) -> dict:
    """A split whose top-k subspaces have the given principal angles."""
    entry = {"seed": seed, "sizes": sizes or {"half_a": 250, "half_b": 250}, "angles_by_k": {}}
    for k in range(1, len(angles) + 1):
        entry["angles_by_k"][str(k)] = angles[k - 1]
    return entry


def test_a_single_split_cannot_carry_the_decision():
    d = decide_stable_k([split(7, [[0.99], [0.95, 0.90], [0.90, 0.66, 0.60]])], 0.85)
    assert d["decided_k"] is None
    assert "single half-pair" in d["reason"]


def test_a_repeated_seed_is_not_a_second_independent_split():
    d = decide_stable_k([split(7, [[0.99], [0.95, 0.90]]), split(7, [[0.99], [0.95, 0.90]])], 0.85)
    assert d["splits_used"] == 1 and d["duplicate_seeds"] == [7]
    assert d["decided_k"] is None


def test_the_decision_is_the_largest_k_that_clears_in_every_split():
    splits = [split(7, [[0.99], [0.99, 0.97], [0.99, 0.97, 0.60]]),
              split(11, [[0.98], [0.98, 0.95], [0.98, 0.95, 0.66]])]
    d = decide_stable_k(splits, 0.85)
    # K=3 clears the mean rule (0.853 and 0.863) but not the K-th angle, so the mean is reported and
    # not decided on.
    assert d["per_k"]["3"]["mean_by_split"][0] >= 0.85 and not d["per_k"]["3"]["clears"]
    assert d["decided_k"] == 2


def test_a_value_just_below_the_threshold_does_not_round_up_into_a_pass():
    # 0.84996 is below 0.85; rounding it to 4 places would report 0.85 and read as a pass.
    d = decide_stable_k([split(7, [[0.99], [0.95, 0.84996]]), split(11, [[0.99], [0.95, 0.90]])], 0.85)
    assert d["decided_k"] == 1
    assert d["per_k"]["2"]["clears"] is False
    assert d["per_k"]["2"]["kth_angle_by_split"][0] == 0.85  # the reported value is rounded


def test_the_top_k_subspace_is_measured_on_its_own_basis_not_on_the_full_gram():
    """Two identical top-2 subspaces with the components in the other order.

    The full Gram gives two angles of 1, and the per-component best match is 1 for both, so neither
    statistic says the top-1 subspace is a different direction. The top-1 subspaces here are
    orthogonal, so K=1 must not read as stable.
    """
    a = torch.eye(3)[:2]
    b = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    sim = subspace_similarity(a, b)
    assert sim["angles_by_k"]["1"] == [0.0]
    assert all(abs(v - 1.0) < 1e-6 for v in sim["angles_by_k"]["2"])
    assert abs(sim["mean_best_match_cosine"] - 1.0) < 1e-6
    d = decide_stable_k([{"seed": 7, "angles_by_k": sim["angles_by_k"]},
                         {"seed": 11, "angles_by_k": sim["angles_by_k"]}], 0.85)
    assert d["decided_k"] == 2


def test_a_split_too_thin_for_the_component_count_is_not_used():
    thin = split(7, [[0.99], [0.95, 0.90]], sizes={"half_a": 12, "half_b": 12})
    thin["skipped"] = "half of 12 is below 32 prompts (8 per component x K=2)"
    d = decide_stable_k([thin, split(11, [[0.99], [0.95, 0.90]])], 0.85)
    assert d["splits_used"] == 1 and d["skipped"] == [7]
    assert d["decided_k"] is None


def test_the_split_is_deterministic_and_partitions_the_pool():
    a, b = split_indices(250, 7)
    assert sorted(a + b) == list(range(250)) and len(a) == 125
    assert split_indices(250, 7) == (a, b)
    assert split_indices(250, 11)[0] != a


def test_the_same_subspace_gives_angle_one():
    basis = torch.eye(3)
    sim = subspace_similarity(basis, basis)
    assert abs(sim["mean_best_match_cosine"] - 1.0) < 1e-6
    assert all(abs(v - 1.0) < 1e-6 for v in sim["angles_by_k"]["3"])
