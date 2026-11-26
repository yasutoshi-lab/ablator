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


def split(seed: int, angles: list[float], sizes: dict | None = None) -> dict:
    entry = {"seed": seed, "sizes": sizes or {"half_a": 250, "half_b": 250}}
    entry["principal_angle_cosines"] = angles
    return entry


def test_a_single_split_cannot_carry_the_decision():
    d = decide_stable_k([split(7, [0.99, 0.95, 0.90, 0.60])], 0.85)
    assert d["decided_k"] is None
    assert "single half-pair" in d["reason"]


def test_the_decision_is_the_largest_k_that_clears_in_every_split():
    splits = [split(7, [0.99, 0.95, 0.91, 0.60]), split(11, [0.98, 0.94, 0.92, 0.86])]
    d = decide_stable_k(splits, 0.85)
    # K=4 clears the mean rule (0.875 and 0.925) but fails the K-th angle in the first split, so the
    # mean is reported and not decided on.
    assert d["per_k"]["4"]["mean_by_split"][0] >= 0.85 and not d["per_k"]["4"]["clears"]
    assert d["decided_k"] == 3


def test_a_weak_component_is_not_rescued_by_the_mean_of_the_angles():
    # The mean over the four angles is above the threshold in both splits; the 4th angle is not.
    splits = [split(7, [1.0, 0.99, 0.98, 0.63]), split(11, [1.0, 0.99, 0.98, 0.64])]
    d = decide_stable_k(splits, 0.85)
    assert d["decided_k"] == 3
    assert all(m >= 0.9 for m in d["per_k"]["4"]["mean_by_split"])
    assert not d["per_k"]["4"]["clears"]


def test_a_split_too_thin_for_the_component_count_is_not_used():
    thin = split(7, [0.99, 0.95, 0.90, 0.88], sizes={"half_a": 12, "half_b": 12})
    thin["skipped"] = "half of 12 is below 32 prompts (8 per component x K=4)"
    d = decide_stable_k([thin, split(11, [0.99, 0.95, 0.90, 0.88])], 0.85)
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
    assert all(abs(v - 1.0) < 1e-6 for v in sim["principal_angle_cosines"])
