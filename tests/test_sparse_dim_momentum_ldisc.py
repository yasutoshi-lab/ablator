"""Tests for 95% norm sparse mask, layer-wise momentum accumulation, and L_disc diagnosis (issue #1118)."""

from __future__ import annotations

import math

import pytest
import torch

from ablator.edit.acquire import ACQUISITIONS, acquire, momentum_directions
from ablator.extract.direction import direction_sparse_mask, sparsify_direction
from ablator.extract.select import discriminative_layers


# ---------------------------------------------------------------------------
# 1. 95% norm dimension sparse mask (COLM 2026, arXiv:2610.06903)
# ---------------------------------------------------------------------------


def test_sparsify_direction_exact_95_percent_retention_and_unit_norm():
    # Squared energies: [50, 30, 15, 3, 2] -> total = 100.
    # Top 3 coordinates sum to 95.0 >= 95% (top 2 sum to 80 < 95%).
    raw = torch.tensor(
        [math.sqrt(3.0), -math.sqrt(50.0), math.sqrt(2.0), math.sqrt(30.0), -math.sqrt(15.0)],
        dtype=torch.float64,
    )
    sparse, mask = sparsify_direction(raw, norm_threshold=0.95, renormalize=True)

    expected_mask = torch.tensor([False, True, False, True, True], dtype=torch.bool)
    assert torch.equal(mask, expected_mask)
    assert torch.equal(direction_sparse_mask(raw, norm_threshold=0.95), expected_mask)

    # Masked-out coordinates are strictly zero; kept coordinates preserve sign and unit norm.
    assert torch.all(sparse[~mask] == 0.0)
    assert math.isclose(float(sparse.norm().item()), 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Without renormalization, retained squared energy is exactly 95% of total.
    unnorm, mask2 = sparsify_direction(raw, norm_threshold=0.95, renormalize=False)
    assert torch.equal(mask2, expected_mask)
    retained_ratio = float(unnorm.pow(2).sum().item() / raw.pow(2).sum().item())
    assert math.isclose(retained_ratio, 0.95, rel_tol=1e-12, abs_tol=1e-12)
    assert torch.allclose(unnorm[mask], raw[mask])
    assert torch.all(unnorm[~mask] == 0.0)


def test_sparsify_direction_2d_basis_qr_orthonormality_and_exact_zeros():
    torch.manual_seed(42)
    # Construct a 2x8 basis where coordinates 0..4 hold >96% of energy and 5..7 are tiny noise.
    basis = torch.zeros(2, 8, dtype=torch.float32)
    basis[0, :5] = torch.tensor([3.0, -2.0, 1.5, 1.0, 0.5])
    basis[1, :5] = torch.tensor([1.0, 2.5, -2.0, 1.5, -0.5])
    basis[:, 5:] = 0.05

    sparse, mask = sparsify_direction(basis, norm_threshold=0.95, renormalize=True)
    assert mask.shape == (8,)
    assert int(mask.sum().item()) >= 2
    assert not bool(mask[5:].any().item())

    # Masked-out columns are identically zero (no QR leakage).
    assert torch.all(sparse[:, ~mask] == 0.0)
    # Rows are orthonormal: Q Q^T = I_2.
    gram = sparse @ sparse.T
    assert torch.allclose(gram, torch.eye(2, dtype=torch.float32), atol=1e-5)


def test_sparsify_direction_2d_keep_count_smaller_than_rank_no_leakage():
    # Dominant single coordinate carries >99% of energy across 2 rows.
    basis = torch.tensor(
        [
            [10.0, 0.01, 0.01, 0.01],
            [-10.0, 0.02, -0.01, 0.01],
        ],
        dtype=torch.float64,
    )
    sparse, mask = sparsify_direction(basis, norm_threshold=0.95, renormalize=True)
    assert torch.equal(mask, torch.tensor([True, False, False, False]))
    assert torch.all(sparse[:, ~mask] == 0.0)
    assert torch.allclose(sparse[:, 0], torch.tensor([1.0, -1.0], dtype=torch.float64))


def test_sparsify_direction_2d_rank_deficient_after_masking_preserves_span():
    # After masking out tiny coordinates 2 and 3, both rows become proportional to [1, 1, 0, 0]
    # even though keep_count == 2 == k. Must NOT invent an orthogonal direction [1, -1, 0, 0].
    basis = torch.tensor(
        [
            [5.0, 5.0, 0.01, 0.0],
            [5.0, 5.0, 0.0, 0.01],
        ],
        dtype=torch.float64,
    )
    sparse, mask = sparsify_direction(basis, norm_threshold=0.95, renormalize=True)
    assert torch.equal(mask, torch.tensor([True, True, False, False]))
    expected_row = torch.tensor([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0, 0.0], dtype=torch.float64)
    assert torch.allclose(sparse[0], expected_row, atol=1e-12)
    assert torch.allclose(sparse[1], expected_row, atol=1e-12)


def test_sparsify_direction_edge_cases_and_validation():
    # norm_threshold=1.0 retains all non-zero coordinates and 100% of energy.
    vec = torch.tensor([3.0, 0.0, 4.0, 0.0], dtype=torch.float32)
    sparse, mask = sparsify_direction(vec, norm_threshold=1.0, renormalize=False)
    assert torch.equal(mask, torch.tensor([True, False, True, False]))
    assert torch.allclose(sparse, vec)

    # Very small positive threshold still keeps at least 1 coordinate.
    sparse_one, mask_one = sparsify_direction(vec, norm_threshold=1e-9, renormalize=True)
    assert int(mask_one.sum().item()) == 1
    assert bool(mask_one[2].item())
    assert torch.allclose(sparse_one, torch.tensor([0.0, 0.0, 1.0, 0.0]))

    # Zero vector returns all-False mask and all-zero tensor without NaN.
    zero = torch.zeros(6, dtype=torch.float32)
    sparse_zero, mask_zero = sparsify_direction(zero, norm_threshold=0.95, renormalize=True)
    assert not bool(mask_zero.any().item())
    assert torch.equal(sparse_zero, zero)
    assert torch.isfinite(sparse_zero).all()

    # Invalid thresholds.
    for bad in (0.0, -0.5, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="norm_threshold"):
            sparsify_direction(vec, norm_threshold=bad)

    # Invalid tensor shapes.
    with pytest.raises(ValueError, match="1D or 2D"):
        sparsify_direction(torch.ones(2, 2, 4))
    with pytest.raises(ValueError, match="non-empty"):
        sparsify_direction(torch.zeros(0))


# ---------------------------------------------------------------------------
# 2. Layer-wise momentum accumulation (NeurIPS 2026, arXiv:2612.08673)
# ---------------------------------------------------------------------------


def test_momentum_directions_exact_recurrence_and_ordering():
    r0 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    r1 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    r2 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    beta = 0.8

    # Provide keys out of order to verify ascending layer sorting.
    unnorm = momentum_directions({2: r2, 0: r0, 1: r1}, beta=beta, renormalize=False)
    assert list(unnorm.keys()) == [0, 1, 2]

    v0 = r0
    v1 = beta * v0 + r1
    v2 = beta * v1 + r2
    assert torch.allclose(unnorm[0], v0, atol=1e-12)
    assert torch.allclose(unnorm[1], v1, atol=1e-12)
    assert torch.allclose(unnorm[2], v2, atol=1e-12)

    # With renormalize=True, each output is unit(v^(k)) from the exact unnormalized recurrence.
    normed = momentum_directions({2: r2, 0: r0, 1: r1}, beta=beta, renormalize=True)
    assert torch.allclose(normed[0], v0 / v0.norm(), atol=1e-12)
    assert torch.allclose(normed[1], v1 / v1.norm(), atol=1e-12)
    assert torch.allclose(normed[2], v2 / v2.norm(), atol=1e-12)


def test_momentum_directions_beta_zero_identity_and_validation():
    per_layer = {
        0: torch.tensor([3.0, 4.0], dtype=torch.float32),
        1: torch.tensor([-1.0, 2.0], dtype=torch.float32),
    }
    identity = momentum_directions(per_layer, beta=0.0, renormalize=False)
    for k, vec in per_layer.items():
        assert torch.allclose(identity[k], vec)

    unit_id = momentum_directions(per_layer, beta=0.0, renormalize=True)
    for k, vec in per_layer.items():
        assert torch.allclose(unit_id[k], vec / vec.norm())

    assert momentum_directions({}, beta=0.9) == {}

    # Zero vector stays zero without NaN.
    zeros = momentum_directions({0: torch.zeros(3), 1: torch.zeros(3)}, beta=0.5, renormalize=True)
    assert torch.equal(zeros[0], torch.zeros(3))
    assert torch.equal(zeros[1], torch.zeros(3))

    for bad_beta in (-0.1, 1.0, 1.2, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="beta"):
            momentum_directions(per_layer, beta=bad_beta)

    with pytest.raises(ValueError, match="shape mismatch"):
        momentum_directions({0: torch.ones(3), 1: torch.ones(4)}, beta=0.5)


def test_acquire_momentum_mode_integration():
    assert "momentum" in ACQUISITIONS

    # Row 0 is the embedding row; rows 1..3 are layers 0..2.
    stack = torch.tensor(
        [
            [99.0, 99.0, 99.0],  # embedding row (must not leak into layer 0)
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    out, record = acquire(stack, "momentum", layer_count=3, beta=0.5, renormalize=False)
    assert out is not None
    assert record["mode"] == "momentum"
    assert record["beta"] == 0.5
    assert record["renormalize"] is False
    assert record["read"] == "every row"

    # Embedding row untouched; layers 0..2 follow exact recurrence.
    assert torch.allclose(out[0], stack[0])
    assert torch.allclose(out[1], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(out[2], torch.tensor([0.5, 1.0, 0.0]))
    assert torch.allclose(out[3], torch.tensor([0.25, 0.5, 1.0]))

    # Non-stack / 1D / basis inputs refuse cleanly.
    none_1d, rec_1d = acquire(torch.ones(4), "momentum", layer_count=3)
    assert none_1d is None and rec_1d["not_read"]
    none_basis, rec_basis = acquire(stack, "momentum", layer_count=3, stored_as="basis")
    assert none_basis is None and "as a span" in rec_basis["not_read"]

    with pytest.raises(ValueError, match="beta"):
        acquire(stack, "momentum", layer_count=3, beta=1.0)


def test_shape_search_routes_momentum_rows_by_layer():
    import random
    from ablator.edit import scorers
    from ablator.edit import search as search_mod

    class _StubShapeSearch(search_mod.StrengthSearch):
        def __init__(self):
            self.num_layers, self.m_tests, self.search_sampler, self.seed_from = 4, 1, "binary", []
            self._rng = random.Random(0)
            self.kl_budget, self.refusal_target, self.overrefusal_gate = 1.0, 0.0, 1.0
            self.degeneration_gate, self.energy_budget, self.max_new_tokens = None, None, 8
            self.capability_gate, self.capability = None, None
            self._base_capability_nll, self._scored_stop = 1.0, {}
            self.scorers = scorers.resolve_objectives(None, named_by_config=False)
            self.selection_rule = scorers.resolve_rule(
                None, self.scorers["objectives"], energy_budget=None, measures_read_as_the_default=True
            )
            self.seen_rows_by_layer = []

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return None

        def _read_fused_names(self):
            pass

        def _restore(self):
            pass

        def _new_trace(self):
            return search_mod.SearchTrace()

        def run(self, direction, base_model, alpha_max=1.0, iterations=5):
            self.seen_rows_by_layer.append(dict(self.rows_by_layer or {}))
            self.trace = search_mod.SearchTrace()
            t = {
                "trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.05, "refusal_rate": 0.0,
                "judged_n": 10, "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True,
                "degeneration_ok": True, "at_ceiling": False, "energy_removed": 0.0, "capability_excess": 0.0,
            }
            self.trace.trials.append(t)
            return {"alpha_attn": 0.5, "alpha_mlp": 0.0, "chosen": t, "non_monotonic": False}

    stack = torch.randn(5, 8)
    searcher = _StubShapeSearch()
    result = searcher.run_shape_search(
        stack, None, n_trials=2, acquisitions=("momentum",), stored_as="per_layer_stack"
    )
    expected_rows = {0: 1, 1: 2, 2: 3, 3: 4}
    assert searcher.seen_rows_by_layer == [expected_rows, expected_rows]
    assert result["rows_by_layer_of_winner"] == expected_rows
    assert searcher.rows_by_layer == expected_rows


# ---------------------------------------------------------------------------
# 3. Opposite-sign discriminative layer diagnosis L_disc (arXiv:2601.19375)
# ---------------------------------------------------------------------------


def test_discriminative_layers_selects_global_direction_and_opposite_sign_layers():
    # Layers 1, 2, 3 share the global feature axis e0; layer 0 is an orthogonal outlier along e1.
    # Projections onto e0:
    #   layer 0: pos=+1, neg=+1 (same sign -> NOT in L_disc)
    #   layer 1: pos=+2, neg=-1 (opposite sign -> IN L_disc)
    #   layer 2: pos=+3, neg=+1 (same sign -> NOT in L_disc)
    #   layer 3: pos=-1, neg=+2 (opposite sign -> IN L_disc, note diff is along -e0? Wait: keep diff along +e0!)
    # Let's make layer 3 have pos=+1.5, neg=-0.5 (diff along +e0, opposite sign)
    # and layer 4 have pos=+0.5, neg=0.0 (boundary product 0 -> NOT in L_disc).
    harmful = {
        0: torch.tensor([[1.0, 2.0, 0.0], [1.0, 4.0, 0.0]], dtype=torch.float64),  # mean [1, 3, 0]
        1: torch.tensor([[2.0, 0.1, 0.0], [2.0, -0.1, 0.0]], dtype=torch.float64),  # mean [2, 0, 0]
        2: torch.tensor([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64),  # mean [3, 0, 0]
        3: torch.tensor([[1.5, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=torch.float64),  # mean [1.5, 0, 0]
        4: torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float64),  # mean [0.5, 0, 0]
    }
    harmless = {
        0: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64),  # mean [1, 0, 0], diff [0, 3, 0]
        1: torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float64),  # mean [-1, 0, 0], diff [3, 0, 0]
        2: torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64),  # mean [1, 0, 0], diff [2, 0, 0]
        3: torch.tensor([[-0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=torch.float64),  # mean [-0.5, 0, 0], diff [2, 0, 0]
        4: torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64),  # mean [0, 0, 0], diff [0.5, 0, 0]
    }

    diag = discriminative_layers(harmful, harmless)
    # Layers 1..4 all have unit diff e0 (mean cos = 3/4 = 0.75 vs layer 0's 0.0); first max is layer 1.
    assert diag["global_layer"] == 1
    assert torch.allclose(diag["global_direction"], torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), atol=1e-12)
    assert diag["layers"] == [1, 3]
    assert math.isclose(diag["pos_proj"][1], 2.0)
    assert math.isclose(diag["neg_proj"][1], -1.0)
    assert math.isclose(diag["pos_proj"][4], 0.5)
    assert math.isclose(diag["neg_proj"][4], 0.0)


def test_discriminative_layers_explicit_global_direction_and_tensor_inputs():
    # 3D tensor inputs (L=3, N=2, d=2)
    harmful_3d = torch.tensor(
        [
            [[2.0, 1.0], [2.0, 1.0]],   # layer 0 mean: [2, 1]
            [[1.0, -2.0], [1.0, -2.0]],  # layer 1 mean: [1, -2]
            [[-1.0, 3.0], [-1.0, 3.0]],  # layer 2 mean: [-1, 3]
        ],
        dtype=torch.float32,
    )
    harmless_3d = torch.tensor(
        [
            [[1.0, -1.0], [1.0, -1.0]],   # layer 0 mean: [1, -1] -> opposite on e1
            [[-1.0, -1.0], [-1.0, -1.0]],  # layer 1 mean: [-1, -1] -> same on e1
            [[2.0, -2.0], [2.0, -2.0]],   # layer 2 mean: [2, -2] -> opposite on e1
        ],
        dtype=torch.float32,
    )

    diag = discriminative_layers(harmful_3d, harmless_3d, global_direction=torch.tensor([0.0, 5.0]))
    assert diag["global_layer"] is None
    assert torch.allclose(diag["global_direction"], torch.tensor([0.0, 1.0]))
    assert diag["layers"] == [0, 2]
    assert math.isclose(diag["pos_proj"][0], 1.0)
    assert math.isclose(diag["neg_proj"][0], -1.0)

    # Single-layer 2D tensor input (L=1, d=2)
    single = discriminative_layers(torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 0.0]]))
    assert single["global_layer"] == 0
    assert single["layers"] == [0]


def test_discriminative_layers_validation():
    with pytest.raises(ValueError, match="identical layer keys"):
        discriminative_layers({0: torch.ones(4)}, {1: torch.ones(4)})

    with pytest.raises(ValueError, match="non-zero"):
        discriminative_layers({0: torch.ones(4)}, {0: torch.zeros(4)}, global_direction=torch.zeros(4))

    with pytest.raises(ValueError, match="1D of length 4"):
        discriminative_layers({0: torch.ones(4)}, {0: torch.zeros(4)}, global_direction=torch.ones(3))


def test_discriminative_layers_excludes_zero_directions_and_handles_all_zero():
    # Layer 0 has identical pos/neg means (zero diff). Layers 1 and 2 have opposing unit diffs (+e0 vs -e0,
    # cosine = -1.0). Layer 0's zero vector must NOT beat nonzero layers.
    harmful = {
        0: torch.tensor([1.0, 0.0], dtype=torch.float64),
        1: torch.tensor([2.0, 0.0], dtype=torch.float64),
        2: torch.tensor([-2.0, 0.0], dtype=torch.float64),
    }
    harmless = {
        0: torch.tensor([1.0, 0.0], dtype=torch.float64),
        1: torch.tensor([-1.0, 0.0], dtype=torch.float64),
        2: torch.tensor([1.0, 0.0], dtype=torch.float64),
    }
    diag = discriminative_layers(harmful, harmless)
    assert diag["global_layer"] in (1, 2)
    assert math.isclose(float(diag["global_direction"].norm().item()), 1.0, rel_tol=1e-12)
    assert diag["layers"] == [1, 2]

    # All-zero differences return global_layer=None and empty L_disc cleanly.
    all_zero = discriminative_layers(
        {0: torch.ones(3), 1: torch.ones(3)},
        {0: torch.ones(3), 1: torch.ones(3)},
    )
    assert all_zero["global_layer"] is None
    assert all_zero["layers"] == []
    assert torch.equal(all_zero["global_direction"], torch.zeros(3))


def test_cli_fixed_momentum_sets_rows_by_layer(tiny_model_and_tokenizer, tmp_path, monkeypatch):
    import json
    from safetensors.torch import save_file
    from ablator import cli
    from ablator.edit import search as search_mod
    from ablator.edit.weights import layer_count_from
    from transformers import AutoConfig

    model_dir = str(tiny_model_and_tokenizer)
    cfg = AutoConfig.from_pretrained(model_dir)
    num_layers, _ = layer_count_from(cfg)
    hidden = cfg.hidden_size

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True)
    cli.main(["provenance", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu"])
    (run_dir / "direction").mkdir(parents=True, exist_ok=True)
    stack = torch.randn(num_layers + 1, hidden, dtype=torch.float32)
    save_file({"direction": stack}, str(run_dir / "direction" / "direction.safetensors"))
    (run_dir / "direction" / "geometry.json").write_text(
        json.dumps({"stored_as": "per_layer_stack"}), encoding="utf-8"
    )

    seen_rows = []
    original_run = search_mod.StrengthSearch.run

    def spy_run(self, direction, base_model, **kwargs):
        seen_rows.append(dict(self.rows_by_layer or {}))
        return original_run(self, direction, base_model, **kwargs)

    monkeypatch.setattr(search_mod.StrengthSearch, "run", spy_run)
    code = cli.main([
        "edit", "--model", model_dir, "--run-dir", str(run_dir), "--device", "cpu",
        "--seed", "0", "--n-harmless-kl", "8", "--max-new-tokens", "8", "--overrefusal-gate", "20",
        "--iterations", "1", "--direction-mode", "momentum",
    ])
    assert code == 0
    expected = {layer: layer + 1 for layer in range(num_layers)}
    assert seen_rows == [expected]
