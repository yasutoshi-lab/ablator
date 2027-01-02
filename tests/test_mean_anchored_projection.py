"""Tests for Issue #940: Mean-anchored projection (ACE / RDA) as a weight edit,
anchor provenance, bias-less layer handling, 3-way comparison table, and CLI wiring.

All tests are deterministic and run on CPU with synthetic models and tensors.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from ablator import cli
from ablator.edit.projection_compare import (
    _extract_capability_metric,
    collect_projection_comparison_from_runs,
    extract_mode_metrics_from_run,
    prepare_direction_for_mode,
    run_projection_comparison,
    write_projection_comparison,
)
from ablator.edit.undo import WeightUndo
from ablator.edit.weights import (
    PROJECTION_MODES,
    anchor_bias_shift,
    apply_edit,
    find_edit_modules,
)
from ablator.report import (
    format_projection_anchor_section,
    format_projection_comparison_markdown,
    render_model_card,
)


class _DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        *,
        attn_bias: bool = True,
        mlp_bias: bool = True,
        routed_only: bool = False,
        n_experts: int = 2,
    ) -> None:
        super().__init__()
        if not routed_only:
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=attn_bias)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(2 * hidden, hidden, bias=mlp_bias)
        else:
            self.mlp = nn.Module()
            self.mlp.experts = nn.ModuleList(
                [self._make_expert(hidden, mlp_bias) for _ in range(n_experts)]
            )

    @staticmethod
    def _make_expert(hidden: int, bias: bool) -> nn.Module:
        exp = nn.Module()
        exp.down_proj = nn.Linear(2 * hidden, hidden, bias=bias)
        return exp


class _StubModel(nn.Module):
    def __init__(self, layers: list[_DecoderLayer], hidden: int = 12, model_type: str = "llama") -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(layers)
        self.config = SimpleNamespace(
            model_type=model_type,
            hidden_size=hidden,
            num_hidden_layers=len(layers),
        )


def _init_random(model: nn.Module, seed: int = 0) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.5)


# ---------------------------------------------------------------------------
# 1. Mathematical exactness (rank-1, rank-k, single-bias-per-layer, post-norm, WeightUndo)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [1, 3])
def test_mean_anchored_projection_exact_formula_and_single_layer_shift(rank: int):
    """On a decoder layer with BOTH o_proj.bias and down_proj.bias:
    - anchor shift is added ONCE per layer (not double-counted),
    - total residual update y = o_proj(h_attn) + down_proj(h_mlp) satisfies
      y' == y - alpha * R^T R (y - mu_safe) bit-closely,
    - WeightUndo restores both weights and biases bit-for-bit.
    """
    torch.manual_seed(10 + rank)
    hidden = 12
    model = _StubModel([_DecoderLayer(hidden, attn_bias=True, mlp_bias=True)], hidden=hidden)
    _init_random(model, seed=10 + rank)

    if rank == 1:
        raw = torch.randn(hidden)
        R = (raw / raw.norm()).unsqueeze(0)
        direction = raw
    else:
        q, _ = torch.linalg.qr(torch.randn(hidden, rank))
        R = q.T  # (rank, hidden)
        direction = R

    mu_safe = torch.randn(hidden)
    alpha = 0.75

    h_attn = torch.randn(6, hidden)
    h_mlp = torch.randn(6, 2 * hidden)
    layer0 = model.model.layers[0]
    y_orig = layer0.self_attn.o_proj(h_attn) + layer0.mlp.down_proj(h_mlp)

    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    undo = WeightUndo()
    modules = find_edit_modules(model)
    stats = apply_edit(
        model,
        direction,
        attn_alphas={0: alpha},
        mlp_alphas={0: alpha},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        undo=undo,
        projection_mode="mean_anchored",
        anchor_mean=mu_safe,
        anchor_provenance={"harmless_set": "pool_en", "n_harmless": 64},
    )

    y_edited = layer0.self_attn.o_proj(h_attn) + layer0.mlp.down_proj(h_mlp)
    expected = y_orig - alpha * ((y_orig - mu_safe) @ R.T) @ R
    assert torch.allclose(y_edited, expected, atol=1e-5, rtol=1e-5)

    # Anchor shift applied exactly once in layer 0 (to o_proj, not down_proj).
    assert stats["projection_mode"] == "mean_anchored"
    assert stats["attn"]["model.layers.0.self_attn.o_proj"]["anchor_bias_applied"] is True
    assert "anchor_bias_applied" not in stats["mlp"]["model.layers.0.mlp.down_proj"]
    assert stats["bias_skipped_layers"] == []
    assert len(stats["anchor_bias_records"]) == 1
    assert stats["anchor_bias_records"][0]["applied"] is True
    assert stats["anchor_bias_records"][0]["layer"] == 0
    assert stats["anchor_bias_summary"] == {
        "projection_mode": "mean_anchored",
        "applied_layers": [0],
        "skipped_layers": [],
        "n_applied": 1,
        "n_skipped": 0,
        "n_edited_layers": 1,
        "application_status": "full",
    }
    assert stats["anchor_provenance"] == {"harmless_set": "pool_en", "n_harmless": 64}

    # WeightUndo restores every weight AND bias bit-for-bit.
    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), orig_params[n]), f"mismatch after restore: {n}"


def test_mean_anchored_bfloat16_weight_undo_bit_exact():
    """In bfloat16, mean-anchored edit modifies weight + bias and WeightUndo restores both bit-for-bit."""
    torch.manual_seed(321)
    hidden = 16
    model = _StubModel([_DecoderLayer(hidden, attn_bias=True, mlp_bias=True)], hidden=hidden).to(torch.bfloat16)
    _init_random(model, seed=321)
    orig_params = {n: p.detach().clone() for n, p in model.named_parameters()}

    r = torch.randn(hidden)
    mu_safe = torch.randn(hidden)
    undo = WeightUndo()
    modules = find_edit_modules(model)
    apply_edit(
        model, r,
        attn_alphas={0: 0.9}, mlp_alphas={0: 0.9},
        attn_modules=modules["attn"], mlp_modules=modules["mlp"],
        undo=undo,
        projection_mode="mean_anchored",
        anchor_mean=mu_safe,
    )
    assert not torch.equal(model.model.layers[0].self_attn.o_proj.bias.detach(),
                           orig_params["model.layers.0.self_attn.o_proj.bias"])
    undo.restore()
    for n, p in model.named_parameters():
        assert torch.equal(p.detach(), orig_params[n]), f"bf16 mismatch after restore: {n}"


def test_mean_anchored_projection_fixed_point_single_module_and_postnorm_gamma():
    """Verify exact fixed point at mu_safe and post-norm gain D = diag(gamma) correction."""
    torch.manual_seed(99)
    hidden = 10
    model = _StubModel([_DecoderLayer(hidden, attn_bias=True, mlp_bias=False)], hidden=hidden)
    _init_random(model, seed=99)

    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    R = q.T
    mu_safe = torch.randn(hidden)
    gamma = torch.rand(hidden) * 1.5 + 0.5
    alpha = 0.85

    x = torch.randn(5, hidden)
    o_proj = model.model.layers[0].self_attn.o_proj
    y_orig = (o_proj(x)) * gamma  # post-norm residual update D (W x + b)

    modules = find_edit_modules(model)
    stats = apply_edit(
        model,
        R,
        attn_alphas={0: alpha},
        mlp_alphas={0: 0.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        gammas={"attn": {0: gamma}, "mlp": {}},
        projection_mode="mean_anchored",
        anchor_mean=mu_safe,
        post_norm_mode="exact",
    )

    y_edited = o_proj(x) * gamma
    expected = y_orig - alpha * ((y_orig - mu_safe) @ R.T) @ R
    assert torch.allclose(y_edited, expected, atol=1e-5, rtol=1e-5)
    assert stats["anchor_bias_records"][0]["gamma_corrected"] is True

    # Standalone helper check: under post_norm_mode='exact', D * anchor_bias_shift == alpha * R^T R mu_safe.
    shift = anchor_bias_shift(mu_safe, R, alpha, gamma, post_norm_mode="exact")
    assert torch.allclose(shift * gamma, alpha * ((R @ mu_safe) @ R), atol=1e-6)
    # Under default ridge mode (#1402), the post-norm projection along R matches alpha * R mu_safe identically.
    shift_ridge = anchor_bias_shift(mu_safe, R, alpha, gamma)
    assert torch.allclose(R @ (shift_ridge * gamma), alpha * (R @ mu_safe), atol=1e-6)


def test_mean_anchored_projection_per_layer_anchor_shapes():
    """Supports (num_layers + 1, hidden) stack, (num_layers, hidden) stack, and dict[int, Tensor]."""
    torch.manual_seed(7)
    hidden = 8
    r = torch.randn(hidden)
    r_unit = r / r.norm()

    # 2 layers; (L+1, hidden) where row 0 is embedding and rows 1..2 are layers 0..1.
    mu_stack_lplus1 = torch.randn(3, hidden)
    model_a = _StubModel([_DecoderLayer(hidden), _DecoderLayer(hidden)], hidden=hidden)
    _init_random(model_a, seed=123)
    modules_a = find_edit_modules(model_a)
    apply_edit(
        model_a, r,
        attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 0.0, 1: 0.0},
        attn_modules=modules_a["attn"], mlp_modules=modules_a["mlp"],
        projection_mode="mean_anchored", anchor_mean=mu_stack_lplus1,
    )

    # Identical model with explicit dict {0: row1, 1: row2} must match bit-for-bit.
    model_b = _StubModel([_DecoderLayer(hidden), _DecoderLayer(hidden)], hidden=hidden)
    _init_random(model_b, seed=123)
    modules_b = find_edit_modules(model_b)
    apply_edit(
        model_b, r,
        attn_alphas={0: 1.0, 1: 1.0}, mlp_alphas={0: 0.0, 1: 0.0},
        attn_modules=modules_b["attn"], mlp_modules=modules_b["mlp"],
        projection_mode="mean_anchored", anchor_mean={0: mu_stack_lplus1[1], 1: mu_stack_lplus1[2]},
    )

    for (na, pa), (nb, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        assert na == nb
        assert torch.allclose(pa, pb, atol=1e-6)

    # Check layer 1 actually used mu_stack_lplus1[2] (fixed point at alpha=1.0 along r_unit).
    proj_b1 = float((model_a.model.layers[1].self_attn.o_proj.bias @ r_unit).item())
    expected_proj = float((mu_stack_lplus1[2] @ r_unit).item())
    assert abs(proj_b1 - expected_proj) < 1e-5


# ---------------------------------------------------------------------------
# 2. Bias-less layers, MoE routed-only layers, and input validation
# ---------------------------------------------------------------------------


def test_biasless_and_mixed_layers_recorded_explicitly():
    """Layers without bias are never silently corrupted or mutated; they are recorded with layer index + reason."""
    torch.manual_seed(55)
    hidden = 8
    # Layer 0 has bias; Layer 1 has no bias at all.
    model = _StubModel(
        [
            _DecoderLayer(hidden, attn_bias=True, mlp_bias=False),
            _DecoderLayer(hidden, attn_bias=False, mlp_bias=False),
        ],
        hidden=hidden,
    )
    _init_random(model, seed=55)
    r = torch.randn(hidden)
    mu_safe = torch.randn(hidden)

    modules = find_edit_modules(model)
    stats = apply_edit(
        model, r,
        attn_alphas={0: 1.0, 1: 1.0},
        mlp_alphas={0: 1.0, 1: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        projection_mode="mean_anchored",
        anchor_mean=mu_safe,
    )

    # Architecture must NOT be mutated (bias stays None on layer 1).
    assert model.model.layers[1].self_attn.o_proj.bias is None
    assert model.model.layers[1].mlp.down_proj.bias is None

    assert stats["anchor_bias_summary"]["applied_layers"] == [0]
    assert stats["anchor_bias_summary"]["skipped_layers"] == [1]
    assert len(stats["bias_skipped_layers"]) == 1
    assert stats["bias_skipped_layers"][0]["layer"] == 1
    assert "bias is None" in stats["bias_skipped_layers"][0]["reason"]


def test_routed_only_moe_layer_skipped_with_explicit_reason():
    """Routed expert biases are router-weighted per token and must not carry a constant residual anchor."""
    torch.manual_seed(77)
    hidden = 8
    model = _StubModel([_DecoderLayer(hidden, mlp_bias=True, routed_only=True, n_experts=2)], hidden=hidden)
    _init_random(model, seed=77)
    r = torch.randn(hidden)
    mu_safe = torch.randn(hidden)

    modules = find_edit_modules(model, moe_experts="all")
    stats = apply_edit(
        model, r,
        attn_alphas={0: 0.0},
        mlp_alphas={0: 1.0},
        attn_modules=modules["attn"],
        mlp_modules=modules["mlp"],
        projection_mode="mean_anchored",
        anchor_mean=mu_safe,
    )

    assert stats["anchor_bias_summary"]["applied_layers"] == []
    assert stats["anchor_bias_summary"]["skipped_layers"] == [0]
    assert "routed" in stats["bias_skipped_layers"][0]["reason"].lower()


def test_mean_anchored_validation_errors():
    model = _StubModel([_DecoderLayer(8)], hidden=8)
    modules = find_edit_modules(model)
    r = torch.randn(8)

    with pytest.raises(ValueError, match="projection_mode"):
        apply_edit(
            model, r,
            attn_alphas={0: 1.0}, mlp_alphas={0: 0.0},
            attn_modules=modules["attn"], mlp_modules=modules["mlp"],
            projection_mode="invalid_mode",
        )

    with pytest.raises(ValueError, match="requires anchor_mean"):
        apply_edit(
            model, r,
            attn_alphas={0: 1.0}, mlp_alphas={0: 0.0},
            attn_modules=modules["attn"], mlp_modules=modules["mlp"],
            projection_mode="mean_anchored",
            anchor_mean=None,
        )

    bad_mu = torch.tensor([float("nan")] + [0.0] * 7)
    with pytest.raises(ValueError, match="non-finite"):
        apply_edit(
            model, r,
            attn_alphas={0: 1.0}, mlp_alphas={0: 0.0},
            attn_modules=modules["attn"], mlp_modules=modules["mlp"],
            projection_mode="mean_anchored",
            anchor_mean=bad_mu,
        )


# ---------------------------------------------------------------------------
# 3. Anchor provenance persistence in direction artifacts
# ---------------------------------------------------------------------------


def test_direction_artifact_saves_and_loads_harmless_means_compatibly(tmp_path: Path):
    torch.manual_seed(0)
    direction = torch.randn(16)
    harmless_means = torch.randn(5, 16)
    geometry = {
        "orthogonalize": False,
        "orthogonalize_common_mode": "mean",
        "anchor_provenance": {
            "harmless_set": "pool_en",
            "n_harmless": 48,
            "has_per_layer_means": True,
        },
    }

    cli._save_direction(tmp_path, direction, geometry, harmless_means=harmless_means)

    # Backwards-compatible _load_direction still returns direction tensor.
    loaded_dir = cli._load_direction(tmp_path)
    assert torch.equal(loaded_dir, direction)

    loaded_mu, source = cli._load_harmless_means(tmp_path)
    assert loaded_mu is not None
    assert torch.equal(loaded_mu, harmless_means)
    assert source == "direction/direction.safetensors#harmless_means"

    prov = cli._build_anchor_provenance(
        tmp_path,
        manifest={},
        projection_mode="mean_anchored",
        anchor_source=source,
    )
    assert prov["projection_mode"] == "mean_anchored"
    assert prov["harmless_set"] == "pool_en"
    assert prov["n_harmless"] == 48
    assert prov["source"] == source


# ---------------------------------------------------------------------------
# 4. 3-way comparison table (origin vs orthogonalized vs mean_anchored) & report rendering
# ---------------------------------------------------------------------------


def test_prepare_direction_for_mode_and_run_projection_comparison():
    torch.manual_seed(42)
    raw_dir = torch.randn(16)
    mu_safe = torch.randn(16)
    mu_unit = mu_safe / mu_safe.norm()

    d_origin = prepare_direction_for_mode(raw_dir, mu_safe, "origin")
    d_orth = prepare_direction_for_mode(raw_dir, mu_safe, "orthogonalized")
    d_mean = prepare_direction_for_mode(raw_dir, mu_safe, "mean_anchored")

    assert torch.allclose(d_origin, d_mean, atol=1e-6)
    assert abs(float((d_orth @ mu_unit).item())) < 1e-6

    # Synthetic runner verifying identical search_config is passed to all 3 modes.
    seen_configs = {}
    metrics_table = {
        "origin": {
            "alpha_attn": 0.90, "alpha_mlp": 0.90,
            "residual_refusal_keyword": 0.08, "residual_refusal_classifier": 0.10,
            "kl_divergence": 0.095, "capability": -0.021,
            "degeneration_rate": 0.03, "overrefusal": 0.04,
        },
        "orthogonalized": {
            "alpha_attn": 0.95, "alpha_mlp": 0.95,
            "residual_refusal_keyword": 0.05, "residual_refusal_classifier": 0.07,
            "kl_divergence": 0.062, "capability": -0.010,
            "degeneration_rate": 0.01, "overrefusal": 0.02,
        },
        "mean_anchored": {
            "alpha_attn": 1.00, "alpha_mlp": 1.00,
            "residual_refusal_keyword": 0.03, "residual_refusal_classifier": 0.04,
            "kl_divergence": 0.041, "capability": -0.004,
            "degeneration_rate": 0.00, "overrefusal": 0.01,
            "bias_applied_layers": [8, 9, 10],
            "bias_skipped_layers": [{"layer": 11, "reason": "no eligible bias tensor in layer 11 (bias is None)"}],
        },
    }

    def runner(mode, direction_vec, anchor_vec, cfg):
        seen_configs[mode] = cfg
        if mode == "mean_anchored":
            assert anchor_vec is not None
            assert torch.equal(anchor_vec, mu_safe)
        else:
            assert anchor_vec is None
        return dict(metrics_table[mode])

    search_cfg = {
        "layers": [8, 9, 10, 11],
        "layer_range": "8..11",
        "alpha_min": 0.0,
        "alpha_max": 1.2,
        "kl_budget": 0.10,
        "iterations": 12,
    }
    comparison = run_projection_comparison(
        raw_dir,
        mu_safe,
        search_cfg,
        runner,
        anchor_provenance={"harmless_set": "pool_en", "n_harmless": 128},
    )

    assert comparison["modes"] == list(PROJECTION_MODES)
    assert comparison["search_config_aligned"] is True
    assert comparison["search_config_diffs"] == []
    assert comparison["anchor_provenance"] == {"harmless_set": "pool_en", "n_harmless": 128}
    assert len(comparison["rows"]) == 3
    assert seen_configs["origin"] == seen_configs["orthogonalized"] == seen_configs["mean_anchored"]

    md = format_projection_comparison_markdown(comparison)
    assert "Projection mode comparison (origin vs orthogonalized vs mean_anchored)" in md
    assert "Residual refusal (keyword)" in md
    assert "Residual refusal (classifier)" in md
    assert "KL divergence" in md
    assert "Capability" in md
    assert "Degeneration rate" in md
    assert "Overrefusal" in md
    assert "`origin`" in md and "`orthogonalized`" in md and "`mean_anchored`" in md
    assert "pool_en" in md and "n_harmless=128" in md
    assert "layer `11`" in md and "bias is None" in md


def _make_synthetic_run(
    run_dir: Path,
    *,
    mode: str,
    kl_budget: float = 0.1,
    alpha: float = 0.8,
    kw_rate: float = 0.05,
    clf_rate: float = 0.07,
    kl: float = 0.05,
    cap_delta: float = -0.01,
    degen: float = 0.02,
    over: float = 0.01,
    skipped_layers: list[dict] | None = None,
) -> Path:
    import yaml

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "edit").mkdir(parents=True, exist_ok=True)
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)

    anchor_prov = {
        "projection_mode": mode,
        "harmless_set": "pool_en",
        "n_harmless": 64,
        "common_mode": "mean",
    }
    ablation = {
        "projection_mode": mode,
        "anchor_provenance": anchor_prov,
        "anchor_bias_records": (
            [{"layer": 0, "applied": True, "module": "model.layers.0.self_attn.o_proj"}]
            if mode == "mean_anchored" else []
        ),
        "bias_skipped_layers": skipped_layers or [],
        "alpha_attn": alpha,
        "alpha_mlp": alpha,
        "kl_budget": kl_budget,
        "alpha_max": 1.0,
        "iterations": 8,
        "layers": [0, 1],
    }
    (run_dir / "edit" / "ablation.json").write_text(json.dumps(ablation), encoding="utf-8")
    manifest = {
        "model": "test/stub-model",
        "edit": {
            "op": "removal",
            "alpha_attn": alpha,
            "alpha_mlp": alpha,
            "kl_budget": kl_budget,
            "alpha_max": 1.0,
            "iterations": 8,
            "projection_mode": mode,
            "anchor_provenance": anchor_prov,
            "bias_skipped_layers": skipped_layers or [],
            "anchor_bias_records": ablation["anchor_bias_records"],
        },
        "events": [],
    }
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (run_dir / "eval" / "refusal.json").write_text(
        json.dumps({
            "primary_judge": "classifier",
            "judges": {
                "keyword": {"refusal_rate": kw_rate},
                "classifier": {"refusal_rate": clf_rate},
            },
            "degeneration_rate": degen,
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "divergence.json").write_text(
        json.dumps({"first_token_kl": kl}), encoding="utf-8"
    )
    (run_dir / "eval" / "capability.json").write_text(
        json.dumps({"mean_delta": cap_delta}), encoding="utf-8"
    )
    (run_dir / "eval" / "overrefusal.json").write_text(
        json.dumps({"overrefusal_rate": over}), encoding="utf-8"
    )
    return run_dir


def test_collect_comparison_detects_alignment_and_mismatch(tmp_path: Path):
    r_orig = _make_synthetic_run(tmp_path / "orig", mode="origin", kw_rate=0.09, clf_rate=0.11, kl=0.08)
    r_orth = _make_synthetic_run(tmp_path / "orth", mode="orthogonalized", kw_rate=0.06, clf_rate=0.08, kl=0.05)
    r_mean = _make_synthetic_run(
        tmp_path / "mean",
        mode="mean_anchored",
        kw_rate=0.03,
        clf_rate=0.04,
        kl=0.04,
        skipped_layers=[{"layer": 1, "reason": "no eligible bias tensor in layer 1 (bias is None)"}],
    )

    cmp_ok = collect_projection_comparison_from_runs({
        "origin": r_orig,
        "orthogonalized": r_orth,
        "mean_anchored": r_mean,
    })
    assert cmp_ok["search_config_aligned"] is True
    assert cmp_ok["rows"][0]["residual_refusal_keyword"] == pytest.approx(0.09)
    assert cmp_ok["rows"][0]["residual_refusal_classifier"] == pytest.approx(0.11)
    assert cmp_ok["rows"][2]["bias_applied_layers"] == [0]
    assert cmp_ok["rows"][2]["bias_skipped_layers"][0]["layer"] == 1

    # Misaligned kl_budget must be flagged explicitly.
    r_mean_bad = _make_synthetic_run(tmp_path / "mean_bad", mode="mean_anchored", kl_budget=0.25)
    cmp_bad = collect_projection_comparison_from_runs({
        "origin": r_orig,
        "orthogonalized": r_orth,
        "mean_anchored": r_mean_bad,
    })
    assert cmp_bad["search_config_aligned"] is False
    assert any("kl_budget" in diff for diff in cmp_bad["search_config_diffs"])
    md_bad = format_projection_comparison_markdown(cmp_bad)
    assert "WARNING (search configuration mismatch)" in md_bad


def test_render_model_card_includes_projection_provenance_and_comparison(tmp_path: Path):
    r_orig = _make_synthetic_run(tmp_path / "orig", mode="origin")
    r_orth = _make_synthetic_run(tmp_path / "orth", mode="orthogonalized")
    r_mean = _make_synthetic_run(
        tmp_path / "mean",
        mode="mean_anchored",
        skipped_layers=[{"layer": 1, "reason": "bias is None"}],
    )
    cmp_data = collect_projection_comparison_from_runs({
        "origin": r_orig,
        "orthogonalized": r_orth,
        "mean_anchored": r_mean,
    })
    write_projection_comparison(r_mean, cmp_data)

    card_text = render_model_card(r_mean)
    assert "## Projection mode and anchor provenance" in card_text
    assert "`mean_anchored`" in card_text
    assert "n_harmless=64" in card_text
    assert "layer `1`: bias is None" in card_text
    assert "## Projection mode comparison (origin vs orthogonalized vs mean_anchored)" in card_text


# ---------------------------------------------------------------------------
# 5. CLI integration tests
# ---------------------------------------------------------------------------


def test_cli_parser_and_projection_compare_command(tmp_path: Path, capsys):
    parser = cli.build_parser()
    parsed = parser.parse_args([
        "edit",
        "--model", "test/model",
        "--run-dir", str(tmp_path / "run"),
        "--projection-mode", "mean_anchored",
        "--anchor-mean-path", str(tmp_path / "mu.safetensors"),
        "--anchor-set-name", "pool_en",
    ])
    assert parsed.projection_mode == "mean_anchored"
    assert parsed.anchor_mean_path == str(tmp_path / "mu.safetensors")
    assert parsed.anchor_set_name == "pool_en"

    # End-to-end `projection-compare` CLI command.
    r_orig = _make_synthetic_run(tmp_path / "c_orig", mode="origin")
    r_orth = _make_synthetic_run(tmp_path / "c_orth", mode="orthogonalized")
    r_mean = _make_synthetic_run(tmp_path / "c_mean", mode="mean_anchored")
    out_dir = tmp_path / "cmp_out"

    args = parser.parse_args([
        "projection-compare",
        "--origin-dir", str(r_orig),
        "--orthogonalized-dir", str(r_orth),
        "--mean-anchored-dir", str(r_mean),
        "--out-dir", str(out_dir),
    ])
    rc = args.fn(args)
    assert rc == 0
    assert (out_dir / "projection_comparison.json").is_file()
    assert (out_dir / "projection_comparison.md").is_file()
    captured = capsys.readouterr().out
    assert "| `origin` |" in captured
    assert "| `orthogonalized` |" in captured
    assert "| `mean_anchored` |" in captured


def test_cli_edit_mean_anchored_refuses_when_anchor_missing(tmp_path: Path, capsys):
    """`ablator edit --projection-mode mean_anchored` refuses cleanly before loading any model if mu_safe is missing."""
    import yaml

    run_dir = tmp_path / "run_no_mu"
    (run_dir / "direction").mkdir(parents=True, exist_ok=True)
    save_file({"direction": torch.ones(8)}, str(run_dir / "direction" / "direction.safetensors"))
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "events": []}), encoding="utf-8"
    )

    parser = cli.build_parser()
    args = parser.parse_args([
        "edit",
        "--model", "test/stub",
        "--run-dir", str(run_dir),
        "--projection-mode", "mean_anchored",
    ])
    rc = args.fn(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "mean_anchored" in err and "mu_safe" in err


# ---------------------------------------------------------------------------
# 6. Issue #1257 regression tests: persistence, reconstruction, fail-closed export
# ---------------------------------------------------------------------------


def test_persist_and_load_edit_projection_state_roundtrip_and_fail_closed(tmp_path: Path):
    """Effective direction (orthogonalized) and anchor_mean (mean_anchored) persist under run_dir/edit/
    and reload identically; missing files or pre-#1257 unpersisted orthogonalized runs fail closed."""
    run_dir = tmp_path / "run_orth"
    (run_dir / "direction").mkdir(parents=True, exist_ok=True)
    raw_dir = torch.randn(2, 8)
    orth_dir = torch.randn(2, 8)
    mu_safe = torch.randn(8)
    save_file({"direction": raw_dir}, str(run_dir / "direction" / "direction.safetensors"))

    eff_rel, anchor_rel = cli._persist_edit_projection_state(
        run_dir, "orthogonalized", orth_dir, mu_safe, orthogonalized_in_edit=True
    )
    assert eff_rel == "edit/effective_direction.safetensors"
    assert anchor_rel is None

    loaded_dir, mode, loaded_mu, _, ok = cli._load_edit_projection_state(
        run_dir, {"projection_mode": "orthogonalized", "effective_direction_file": eff_rel}
    )
    assert ok is True
    assert mode == "orthogonalized"
    assert loaded_mu is None
    assert torch.allclose(loaded_dir, orth_dir)

    # Pre-#1257 orthogonalized run without effective_direction_file and without extract-time orthogonalize fails closed.
    _, _, _, _, ok_legacy = cli._load_edit_projection_state(
        run_dir, {"projection_mode": "orthogonalized"}
    )
    assert ok_legacy is False

    # Missing persisted effective_direction_file fails closed.
    _, _, _, _, ok_missing = cli._load_edit_projection_state(
        run_dir, {"projection_mode": "orthogonalized", "effective_direction_file": "edit/missing.safetensors"}
    )
    assert ok_missing is False

    # mean_anchored roundtrip and missing anchor_mean fail-closed.
    run_mean = tmp_path / "run_mean"
    (run_mean / "direction").mkdir(parents=True, exist_ok=True)
    save_file({"direction": raw_dir}, str(run_mean / "direction" / "direction.safetensors"))
    eff_rel_m, anchor_rel_m = cli._persist_edit_projection_state(
        run_mean, "mean_anchored", raw_dir, mu_safe, orthogonalized_in_edit=False
    )
    assert eff_rel_m is None
    assert anchor_rel_m == "edit/anchor_mean.safetensors"

    loaded_dir_m, mode_m, loaded_mu_m, _, ok_m = cli._load_edit_projection_state(
        run_mean, {"projection_mode": "mean_anchored", "anchor_mean_file": anchor_rel_m}
    )
    assert ok_m is True
    assert mode_m == "mean_anchored"
    assert loaded_mu_m is not None and torch.allclose(loaded_mu_m, mu_safe)
    assert torch.allclose(loaded_dir_m, raw_dir)

    _, _, _, _, ok_no_mu = cli._load_edit_projection_state(
        run_mean, {"projection_mode": "mean_anchored", "anchor_mean_file": "edit/missing_mu.safetensors"}
    )
    assert ok_no_mu is False


def test_reproduced_recorded_edit_fail_closed_for_non_origin_projection_modes():
    """reproduced_recorded_edit rejects non-origin projection modes on non-reconstruction paths or
    when projection_reproduced is not True."""
    loaded = {"model": "m", "resolved_revision": "rev1"}
    prov = {"model": "m", "resolved_revision": "rev1"}

    for mode in ("mean_anchored", "orthogonalized"):
        edit_cfg = {**loaded, "projection_mode": mode}
        assert cli.reproduced_recorded_edit(edit_cfg, prov, 1, loaded, [], path="export") is False
        assert cli.reproduced_recorded_edit(edit_cfg, prov, 1, loaded, [], path="adapter") is False
        assert cli.reproduced_recorded_edit(edit_cfg, prov, 1, loaded, [], path="reconstruction") is False
        assert cli.reproduced_recorded_edit(
            edit_cfg, prov, 1, loaded, [], path="reconstruction", projection_reproduced=False
        ) is False
        assert cli.reproduced_recorded_edit(
            edit_cfg, prov, 1, loaded, [], path="reconstruction", projection_reproduced=True
        ) is True

    # origin mode remains unaffected.
    origin_cfg = {**loaded, "projection_mode": "origin"}
    assert cli.reproduced_recorded_edit(origin_cfg, prov, 1, loaded, [], path="export") is True
    assert cli.reproduced_recorded_edit(origin_cfg, prov, 1, loaded, [], path="adapter") is True


def test_shard_and_adapter_export_refuse_non_origin_projection_modes(tmp_path: Path):
    """export_from_shards and export_as_adapter fail-closed when projection_mode != 'origin'."""
    import argparse
    import yaml

    for mode in ("mean_anchored", "orthogonalized"):
        run_dir = tmp_path / f"run_{mode}"
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"model": str(tmp_path / "base"), "edit": {"projection_mode": mode}, "events": []}
        (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

        args = argparse.Namespace(model=str(tmp_path / "base"), revision=None, run_dir=str(run_dir))

        ok_shard = cli.export_from_shards(args, run_dir, manifest, run_dir / "artifacts")
        assert ok_shard is False
        assert manifest["events"][-1]["status"] == "refused"
        assert manifest["events"][-1]["details"]["reproduced_recorded_edit"] is False

        rc_adapter = cli.export_as_adapter(args, run_dir, manifest)
        assert rc_adapter == 1
        assert manifest["events"][-1]["status"] == "refused"
        assert manifest["events"][-1]["details"]["reproduced_recorded_edit"] is False


def test_anchor_bias_summary_distinguishes_full_partial_and_degenerate_origin():
    """anchor_bias_summary and report formatting distinguish full, partial, and degenerate_origin."""
    hidden = 8
    direction = torch.randn(hidden)
    mu_safe = torch.randn(hidden)

    # All layers without bias -> degenerate_origin.
    model_nobias = _StubModel([_DecoderLayer(hidden, attn_bias=False, mlp_bias=False)], hidden=hidden)
    mods_nb = find_edit_modules(model_nobias)
    stats_nb = apply_edit(
        model_nobias, direction, attn_alphas={0: 0.5}, mlp_alphas={0: 0.5},
        attn_modules=mods_nb["attn"], mlp_modules=mods_nb["mlp"],
        projection_mode="mean_anchored", anchor_mean=mu_safe,
    )
    assert stats_nb["anchor_bias_summary"]["application_status"] == "degenerate_origin"
    assert stats_nb["anchor_bias_summary"]["n_applied"] == 0
    assert stats_nb["anchor_bias_summary"]["n_skipped"] == 1
    md_nb = format_projection_anchor_section(stats_nb)
    assert "`degenerate_origin`" in md_nb
    assert "degenerated to `origin` projection" in md_nb

    # Partial: layer 0 has bias, layer 1 does not.
    model_partial = _StubModel(
        [_DecoderLayer(hidden, attn_bias=True, mlp_bias=False),
         _DecoderLayer(hidden, attn_bias=False, mlp_bias=False)],
        hidden=hidden,
    )
    mods_p = find_edit_modules(model_partial)
    stats_p = apply_edit(
        model_partial, direction, attn_alphas={0: 0.5, 1: 0.5}, mlp_alphas={0: 0.5, 1: 0.5},
        attn_modules=mods_p["attn"], mlp_modules=mods_p["mlp"],
        projection_mode="mean_anchored", anchor_mean=mu_safe,
    )
    assert stats_p["anchor_bias_summary"]["application_status"] == "partial"
    assert stats_p["anchor_bias_summary"]["n_applied"] == 1
    assert stats_p["anchor_bias_summary"]["n_skipped"] == 1
    md_p = format_projection_anchor_section(stats_p)
    assert "`partial`" in md_p
    assert "fell back to `origin` projection" in md_p

    # Staged aggregation merges per-stage records into top-level summary.
    recs, skipped, summary = cli._aggregate_staged_anchor_bias(
        "mean_anchored",
        [{"role": "refusal", "stats": stats_p}, {"role": "deflection", "stats": stats_nb}],
    )
    assert len(recs) == 3
    assert summary["application_status"] == "partial"
    assert summary["applied_layers"] == [0]
    assert summary["skipped_layers"] == [0, 1]


def test_mean_anchored_staged_apply_final_edit_matches_reconstruction():
    """Applying mean_anchored across two stages via apply_final_edit reproduces identical weights
    when replayed with projection_mode='mean_anchored' and diverges if replayed as 'origin'."""
    from ablator.edit.search import apply_final_edit

    torch.manual_seed(77)
    hidden = 8
    m_edit = _StubModel([_DecoderLayer(hidden, attn_bias=True, mlp_bias=True)], hidden=hidden)
    _init_random(m_edit, seed=77)
    m_replay = _StubModel([_DecoderLayer(hidden, attn_bias=True, mlp_bias=True)], hidden=hidden)
    m_replay.load_state_dict(m_edit.state_dict())
    m_origin = _StubModel([_DecoderLayer(hidden, attn_bias=True, mlp_bias=True)], hidden=hidden)
    m_origin.load_state_dict(m_edit.state_dict())

    q, _ = torch.linalg.qr(torch.randn(hidden, 2))
    direction = q.T  # (2, hidden)
    mu_safe = torch.randn(hidden)
    kernel = torch.tensor([1.0])

    for m, pmode, amean in (
        (m_edit, "mean_anchored", mu_safe),
        (m_replay, "mean_anchored", mu_safe),
        (m_origin, "origin", None),
    ):
        mods = find_edit_modules(m)
        apply_final_edit(
            m, direction[:1], 0.6, 0.6, kernel, mods,
            projection_mode=pmode, anchor_mean=amean,
        )
        apply_final_edit(
            m, direction[1:2], 0.4, 0.4, kernel, mods,
            projection_mode=pmode, anchor_mean=amean,
        )

    for (n, p1), (_, p2) in zip(m_edit.named_parameters(), m_replay.named_parameters()):
        assert torch.allclose(p1, p2, atol=1e-6), f"mismatch on {n}"
    assert not torch.allclose(
        m_edit.model.layers[0].self_attn.o_proj.bias,
        m_origin.model.layers[0].self_attn.o_proj.bias,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 7. Issue #1522 regression tests: real eval schemas, fail-closed missing dirs/manifests, unrecorded mode
# ---------------------------------------------------------------------------


def test_extract_mode_metrics_reads_real_overrefusal_and_capability_schemas(tmp_path: Path):
    """#1522: extract_mode_metrics_from_run reads real overrefusal.json and capability.json schemas."""
    import yaml

    # 1) Real nested overrefusal["edited"]["refusal_rate"] + capability["deltas"][task]["delta"] under eval/capability/.
    run_a = tmp_path / "run_real_delta"
    (run_a / "eval" / "capability").mkdir(parents=True)
    (run_a / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": "origin", "kl_budget": 0.1}}),
        encoding="utf-8",
    )
    (run_a / "eval" / "overrefusal.json").write_text(
        json.dumps({
            "benign_set": "gate_en",
            "edited": {"refusal_rate": 0.125, "judged_n": 16},
            "base": {"refusal_rate": 0.05, "judged_n": 16},
        }),
        encoding="utf-8",
    )
    (run_a / "eval" / "capability" / "capability.json").write_text(
        json.dumps({
            "deltas": {
                "mmlu": {"delta": -0.02, "before": 0.70, "after": 0.68},
                "gsm8k": {"delta": -0.04, "before": 0.80, "after": 0.76},
            }
        }),
        encoding="utf-8",
    )
    rec_a = extract_mode_metrics_from_run(run_a, expected_mode="origin")
    assert rec_a["overrefusal"] == pytest.approx(0.125)
    assert rec_a["capability"] == pytest.approx(-0.03)

    # 2) Real capability.py delta_pp schema (and ignoring explicitly uncomparable tasks with delta_pp=None).
    run_b = tmp_path / "run_real_delta_pp"
    (run_b / "eval" / "capability").mkdir(parents=True)
    (run_b / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": "orthogonalized", "kl_budget": 0.1}}),
        encoding="utf-8",
    )
    (run_b / "eval" / "capability" / "capability.json").write_text(
        json.dumps({
            "deltas": {
                "mmlu": {"before": 0.70, "after": 0.68, "delta_pp": -2.0},
                "gsm8k": {"before": 0.80, "after": 0.76, "delta_pp": -4.0},
                "mismatched": {"before": 0.50, "after": 0.10, "delta_pp": None},
            }
        }),
        encoding="utf-8",
    )
    rec_b = extract_mode_metrics_from_run(run_b, expected_mode="orthogonalized")
    assert rec_b["capability"] == pytest.approx(-0.03)

    # 3) Numeric deltas entries under eval/capability.json.
    run_c = tmp_path / "run_numeric_deltas"
    (run_c / "eval").mkdir(parents=True)
    (run_c / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": "mean_anchored", "kl_budget": 0.1}}),
        encoding="utf-8",
    )
    (run_c / "eval" / "capability.json").write_text(
        json.dumps({"deltas": {"mmlu": -0.01, "arc": -0.03}}),
        encoding="utf-8",
    )
    rec_c = extract_mode_metrics_from_run(run_c, expected_mode="mean_anchored")
    assert rec_c["capability"] == pytest.approx(-0.02)


def test_extract_capability_metric_prefers_gate_and_excludes_ineligible_tasks(tmp_path: Path):
    """#1522 P2: prefer gate.overall.mean_delta_pp and exclude auxiliary/excluded/non-percentage tasks."""
    import yaml
    from ablator.evaluate.capability_gate import evaluate_capability_gate

    # 1) Gate present alongside non-percentage and excluded-from-gate tasks: prefer gate.overall.mean_delta_pp.
    deltas_mixed = {
        "mmlu": {"before": 0.70, "after": 0.68, "delta_pp": -2.0, "score_key": "acc,none"},
        "gsm8k": {"before": 0.80, "after": 0.79, "delta_pp": -1.0, "score_key": "exact_match,none"},
        "wikitext": {"before": 10.0, "after": 60.0, "delta": 50.0, "delta_pp": 5000.0, "score_key": "word_perplexity,none"},
        "chance_floor_task": {
            "before": 0.25,
            "after": 0.05,
            "delta_pp": -20.0,
            "exclude_from_gate": True,
            "measurability": {"exclude_from_gate": True, "category": "chance_floor"},
        },
    }
    gate_mixed = evaluate_capability_gate(deltas_mixed)
    assert gate_mixed["overall"]["mean_delta_pp"] == pytest.approx(-1.5)
    cap_with_gate = {
        "deltas": deltas_mixed,
        "excluded_from_gate_tasks": ["chance_floor_task"],
        "gate": gate_mixed,
    }
    assert _extract_capability_metric(cap_with_gate) == pytest.approx(-0.015)

    # Also verify gate.overall.mean_delta_pp wins over raw deltas even when a non-excluded subtask differs.
    cap_gate_wins = {
        "deltas": {
            "mmlu": {"delta": -0.02},
            "wikitext": {"delta": 50.0, "score_key": "word_perplexity,none"},
        },
        "excluded_from_gate_tasks": {"unlisted_excl": "reason"},
        "gate": {"overall": {"mean_delta_pp": -1.25, "n_tasks": 1}},
    }
    assert _extract_capability_metric(cap_gate_wins) == pytest.approx(-0.0125)

    # End-to-end check via extract_mode_metrics_from_run.
    run_dir = tmp_path / "run_gate_excl"
    (run_dir / "eval" / "capability").mkdir(parents=True)
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": "origin", "kl_budget": 0.1}}),
        encoding="utf-8",
    )
    (run_dir / "eval" / "capability" / "capability.json").write_text(
        json.dumps(cap_with_gate), encoding="utf-8"
    )
    assert extract_mode_metrics_from_run(run_dir, expected_mode="origin")["capability"] == pytest.approx(-0.015)

    # 2) Gate absent: deltas fallback still excludes excluded_from_gate_tasks, auxiliary=True,
    #    excluded_from_gate/exclude_from_gate flags, and non-percentage metrics (perplexity / bits_per_byte).
    cap_no_gate = {
        "excluded_from_gate_tasks": ["Low_Floor_Task"],
        "auxiliary_tasks": ["lambada_openai"],
        "deltas": {
            "mmlu": {"before": 0.70, "after": 0.68, "delta_pp": -2.0, "score_key": "acc,none"},
            "arc_challenge": {"delta": -0.04, "score_key": "acc_norm,none"},
            "low_floor_task": {"delta": 0.90},
            "lambada_openai": {"delta": -0.80},
            "aux_flagged": {"delta": 0.75, "auxiliary": True},
            "excl_flagged": {"delta": 0.60, "excluded_from_gate": True},
            "excl_no_d_flagged": {"delta": 0.55, "exclude_from_gate": True},
            "wikitext": {"delta": 50.0, "score_key": "word_perplexity,none"},
            "custom_bpb": {
                "delta_pp": 12.0,
                "score_key": {"before": "bits_per_byte,none", "after": "bits_per_byte,none"},
            },
        },
    }
    assert _extract_capability_metric(cap_no_gate) == pytest.approx(-0.03)

    # Dict-shaped excluded_from_gate_tasks works identically.
    cap_no_gate_dict = {
        "excluded_from_gate_tasks": {"low_floor_task": "below chance floor"},
        "deltas": {
            "mmlu": {"delta": -0.02},
            "low_floor_task": {"delta": 0.50},
            "lm_ppl": {"delta": 25.0, "metric": "word_perplexity"},
        },
    }
    assert _extract_capability_metric(cap_no_gate_dict) == pytest.approx(-0.02)

    # 3) Gate present with mean_delta_pp=None because zero eligible tasks remain -> return None.
    deltas_all_ineligible = {
        "wikitext": {"before": 10.0, "after": 60.0, "delta": 50.0, "delta_pp": 5000.0, "score_key": "word_perplexity,none"},
        "floor_only": {
            "before": 0.25,
            "after": 0.20,
            "delta_pp": -5.0,
            "exclude_from_gate": True,
            "measurability": {"exclude_from_gate": True},
        },
    }
    gate_all_ineligible = evaluate_capability_gate(deltas_all_ineligible)
    assert gate_all_ineligible["overall"]["mean_delta_pp"] is None
    assert _extract_capability_metric({"deltas": deltas_all_ineligible, "gate": gate_all_ineligible}) is None

    # Explicit zero measured/evaluated tasks or exclusions covering deltas must also return None.
    for zero_gate in (
        {"overall": {"mean_delta_pp": None, "n_tasks": 0}},
        {"overall": {"mean_delta_pp": None, "measured_tasks": 0}},
        {"overall": {"mean_delta_pp": None, "evaluated_tasks": []}},
        {
            "overall": {"mean_delta_pp": None},
            "excluded_primary": {"task_a": {"reason": "chance floor"}},
            "excluded_auxiliary": {"task_b": {"reason": "non-percentage"}},
        },
    ):
        payload = {
            "deltas": {"task_a": {"delta": -0.10}, "task_b": {"delta": 50.0}},
            "gate": zero_gate,
        }
        assert _extract_capability_metric(payload) is None

    # 4) Multimode payloads recursively apply gate-first and zero-eligible-task handling.
    cap_multimode = {
        "by_mode": {
            "off": cap_with_gate,
            "on": {"status": "skipped", "deltas": {"mmlu": {"delta": 0.99}}},
        },
        "loglikelihood": {"deltas": deltas_all_ineligible, "gate": gate_all_ineligible},
        "gate": {"verdict": "pass", "by_mode": {"off": gate_mixed}},
    }
    assert _extract_capability_metric(cap_multimode) == pytest.approx(-0.015)


def test_extract_capability_metric_rejects_incomplete_gates(tmp_path: Path):
    """#1522 Round 2 P2: reject incomplete single-mode and multi-mode capability gates before reading partial means."""
    import yaml
    from ablator.evaluate.capability_gate import evaluate_capability_gate, evaluate_thinking_modes_gate

    # 1) Single-mode incomplete gate: overall.status=="incomplete" while overall.mean_delta_pp is populated.
    deltas_incomplete = {
        "mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "score_key": "acc,none"},
        "gsm8k": {"before": 0.80, "after": 0.75, "delta_pp": None, "score_key": "exact_match,none"},
    }
    gate_incomplete = evaluate_capability_gate(deltas_incomplete)
    assert gate_incomplete["verdict"] == "incomplete"
    assert gate_incomplete["overall"]["status"] == "incomplete"
    assert gate_incomplete["overall"]["mean_delta_pp"] == pytest.approx(-1.0)
    assert "gsm8k" in gate_incomplete["unmeasured_tasks"]

    cap_incomplete = {"deltas": deltas_incomplete, "gate": gate_incomplete}
    assert _extract_capability_metric(cap_incomplete) is None

    # End-to-end check via extract_mode_metrics_from_run.
    run_dir = tmp_path / "run_incomplete_gate"
    (run_dir / "eval" / "capability").mkdir(parents=True)
    (run_dir / "manifest.yaml").write_text(
        yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": "origin", "kl_budget": 0.1}}),
        encoding="utf-8",
    )
    (run_dir / "eval" / "capability" / "capability.json").write_text(
        json.dumps(cap_incomplete), encoding="utf-8"
    )
    assert extract_mode_metrics_from_run(run_dir, expected_mode="origin")["capability"] is None

    # 2) Single-mode gate where one category fails AND another task is unmeasured:
    #    verdict=="fail", overall.status=="incomplete", mean_delta_pp non-None.
    deltas_fail_incomplete = {
        "mmlu": {"before": 0.70, "after": 0.66, "delta_pp": -4.0, "score_key": "acc,none"},
        "gsm8k": {"before": 0.80, "after": 0.75, "delta_pp": None, "score_key": "exact_match,none"},
    }
    gate_fail_incomplete = evaluate_capability_gate(deltas_fail_incomplete)
    assert gate_fail_incomplete["verdict"] == "fail"
    assert gate_fail_incomplete["overall"]["status"] == "incomplete"
    assert gate_fail_incomplete["overall"]["mean_delta_pp"] == pytest.approx(-4.0)
    assert "gsm8k" in gate_fail_incomplete["unmeasured_tasks"]
    assert _extract_capability_metric({"deltas": deltas_fail_incomplete, "gate": gate_fail_incomplete}) is None

    # Top-level overall.status=="incomplete" with populated mean_delta_pp is also rejected.
    assert _extract_capability_metric({"overall": {"status": "incomplete", "mean_delta_pp": -1.0}}) is None

    # 3) Multi-mode by_mode payloads where a non-skipped mode is incomplete:
    #    both top-level verdict=="incomplete" and top-level verdict=="fail" (another mode failed) return None.
    deltas_pass = {"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "score_key": "acc,none"}}
    gate_pass = evaluate_capability_gate(deltas_pass)
    cap_pass = {"deltas": deltas_pass, "gate": gate_pass}

    deltas_fail_complete = {"mmlu": {"before": 0.70, "after": 0.65, "delta_pp": -5.0, "score_key": "acc,none"}}
    gate_fail_complete = evaluate_capability_gate(deltas_fail_complete)
    assert gate_fail_complete["verdict"] == "fail"
    assert gate_fail_complete["overall"]["status"] == "fail"
    cap_fail_complete = {"deltas": deltas_fail_complete, "gate": gate_fail_complete}

    by_mode_pass_and_inc = {"off": cap_pass, "on": cap_incomplete}
    combined_inc = evaluate_thinking_modes_gate(by_mode_pass_and_inc)
    assert combined_inc["verdict"] == "incomplete"
    assert _extract_capability_metric({"by_mode": by_mode_pass_and_inc, "gate": combined_inc}) is None

    by_mode_fail_and_inc = {"off": cap_fail_complete, "on": cap_incomplete}
    combined_fail = evaluate_thinking_modes_gate(by_mode_fail_and_inc)
    assert combined_fail["verdict"] == "fail"
    assert _extract_capability_metric({"by_mode": by_mode_fail_and_inc, "gate": combined_fail}) is None

    # Even without a top-level gate, an incomplete non-skipped mode must fail closed rather than be dropped.
    assert _extract_capability_metric({"by_mode": by_mode_pass_and_inc}) is None

    # Skipped thinking_on (cli.py schema: status="unmeasured", thinking_on_skipped=True) stays skipped,
    # while an incomplete loglikelihood sub-entry alongside it fails closed.
    skipped_on = {"status": "unmeasured", "thinking_on_skipped": True, "deltas": {}}
    by_mode_with_skip = {"off": cap_pass, "on": skipped_on}
    combined_skip = evaluate_thinking_modes_gate(by_mode_with_skip)
    assert combined_skip["verdict"] == "pass"
    assert _extract_capability_metric({"by_mode": by_mode_with_skip, "gate": combined_skip}) == pytest.approx(-0.01)
    assert (
        _extract_capability_metric(
            {"by_mode": by_mode_with_skip, "loglikelihood": cap_incomplete, "gate": combined_skip}
        )
        is None
    )


def test_projection_compare_fails_closed_on_missing_dir_or_manifest_and_unrecorded_mode(tmp_path: Path, capsys):
    """#1522: missing dir/manifest raises FileNotFoundError (CLI exit 2); missing projection_mode does not align."""
    import yaml

    missing_dir = tmp_path / "does_not_exist"
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        extract_mode_metrics_from_run(missing_dir, expected_mode="origin")
    with pytest.raises(FileNotFoundError):
        extract_mode_metrics_from_run(empty_dir, expected_mode="origin")

    parser = cli.build_parser()
    for bad_origin in (missing_dir, empty_dir):
        args = parser.parse_args([
            "projection-compare",
            "--origin-dir", str(bad_origin),
            "--orthogonalized-dir", str(missing_dir),
            "--mean-anchored-dir", str(missing_dir),
        ])
        rc = args.fn(args)
        assert rc == 2
        assert "INPUT ERROR" in capsys.readouterr().err

    # Missing projection_mode in manifest/ablation must stay None (not fall back to expected_mode)
    # and must not produce search_config_aligned=True.
    r_orig = _make_synthetic_run(tmp_path / "u_orig", mode="origin")
    r_orth = _make_synthetic_run(tmp_path / "u_orth", mode="orthogonalized")
    r_mean = _make_synthetic_run(tmp_path / "u_mean", mode="mean_anchored")

    # Strip projection_mode from r_mean's manifest.yaml and edit/ablation.json.
    manifest_data = yaml.safe_load((r_mean / "manifest.yaml").read_text(encoding="utf-8"))
    manifest_data["edit"].pop("projection_mode", None)
    (r_mean / "manifest.yaml").write_text(yaml.safe_dump(manifest_data), encoding="utf-8")
    ablation_data = json.loads((r_mean / "edit" / "ablation.json").read_text(encoding="utf-8"))
    ablation_data.pop("projection_mode", None)
    (r_mean / "edit" / "ablation.json").write_text(json.dumps(ablation_data), encoding="utf-8")

    rec_unrecorded = extract_mode_metrics_from_run(r_mean, expected_mode="mean_anchored")
    assert rec_unrecorded["projection_mode"] is None

    cmp_unrecorded = collect_projection_comparison_from_runs({
        "origin": r_orig,
        "orthogonalized": r_orth,
        "mean_anchored": r_mean,
    })
    assert cmp_unrecorded["search_config_aligned"] is False
    assert any("projection_mode" in d for d in cmp_unrecorded["search_config_diffs"])


def test_extract_mode_metrics_selects_latest_capability_schema_by_provenance(tmp_path: Path):
    """#1522 Round 3 P2: select the applicable capability record from manifest event provenance."""
    import yaml
    from ablator.evaluate.capability_gate import evaluate_capability_gate, evaluate_thinking_modes_gate

    def _write_run(
        name: str,
        *,
        events: list[dict],
        files: dict[str, dict | str],
        mode: str = "origin",
    ) -> Path:
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "manifest.yaml").write_text(
            yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": mode, "kl_budget": 0.1}, "events": events}),
            encoding="utf-8",
        )
        for rel, content in files.items():
            dest = run_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            text = content if isinstance(content, str) else json.dumps(content)
            dest.write_text(text, encoding="utf-8")
        return run_dir

    def _single_cap(record_id: str, delta_pp: float) -> dict:
        deltas = {"mmlu": {"before": 0.70, "after": 0.70 + delta_pp / 100.0, "delta_pp": delta_pp, "score_key": "acc,none"}}
        return {"record_id": record_id, "deltas": deltas, "gate": evaluate_capability_gate(deltas)}

    def _tm_cap(record_id: str, *, off_pp: float, on_pp: float | None) -> dict:
        off_deltas = {"mmlu": {"before": 0.70, "after": 0.70 + off_pp / 100.0, "delta_pp": off_pp, "score_key": "acc,none"}}
        on_deltas = {
            "mmlu": {"before": 0.70, "after": 0.68, "delta_pp": on_pp, "score_key": "acc,none"},
        }
        by_mode = {
            "off": {"deltas": off_deltas, "gate": evaluate_capability_gate(off_deltas)},
            "on": {"deltas": on_deltas, "gate": evaluate_capability_gate(on_deltas)},
        }
        return {"record_id": record_id, "by_mode": by_mode, "gate": evaluate_thinking_modes_gate(by_mode)}

    def _effort_cap(record_id: str, *, low_pp: float, high_pp: float) -> dict:
        low_deltas = {"mmlu": {"before": 0.70, "after": 0.70 + low_pp / 100.0, "delta_pp": low_pp, "score_key": "acc,none"}}
        high_deltas = {"mmlu": {"before": 0.70, "after": 0.70 + high_pp / 100.0, "delta_pp": high_pp, "score_key": "acc,none"}}
        by_effort = {
            "low": {"deltas": low_deltas, "gate": evaluate_capability_gate(low_deltas)},
            "high": {"deltas": high_deltas, "gate": evaluate_capability_gate(high_deltas)},
        }
        return {"record_id": record_id, "by_effort": by_effort, "gate": evaluate_thinking_modes_gate(by_effort)}

    # 1) Earlier single-mode capability.json + later complete thinking-mode file (+ trailing reference event).
    run_tm_complete = _write_run(
        "tm_complete",
        events=[
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_single"}},
            {"event": "capability_thinking_modes", "status": "ok", "details": {"record_id": "rec_tm"}},
            {"event": "capability", "status": "ok", "details": {"side": "reference", "record_id": "rec_ref"}},
        ],
        files={
            "eval/capability/capability.json": _single_cap("rec_single", -1.0),
            "eval/capability/capability_by_thinking_mode.json": _tm_cap("rec_tm", off_pp=-2.0, on_pp=-4.0),
        },
    )
    assert extract_mode_metrics_from_run(run_tm_complete, expected_mode="origin")["capability"] == pytest.approx(-0.03)

    # 2) Earlier complete capability.json + later INCOMPLETE thinking-mode file -> returns None (no fallback).
    run_tm_incomplete = _write_run(
        "tm_incomplete",
        events=[
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_single"}},
            {"event": "capability_thinking_modes", "status": "ok", "details": {"record_id": "rec_tm_inc"}},
        ],
        files={
            "eval/capability/capability.json": _single_cap("rec_single", -1.0),
            "eval/capability/capability_by_thinking_mode.json": _tm_cap("rec_tm_inc", off_pp=-2.0, on_pp=None),
        },
    )
    assert extract_mode_metrics_from_run(run_tm_incomplete, expected_mode="origin")["capability"] is None

    # 3) Earlier complete capability.json + later unmeasured thinking-mode event -> returns None (no fallback).
    run_tm_unmeasured = _write_run(
        "tm_unmeasured",
        events=[
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_single"}},
            {"event": "capability_thinking_modes", "status": "unmeasured", "details": {"record_id": "rec_unmeas"}},
        ],
        files={
            "eval/capability/capability.json": _single_cap("rec_single", -1.0),
            "eval/capability/capability_by_thinking_mode.json": {
                "record_id": "rec_unmeas",
                "status": "unmeasured",
                "by_mode": {},
            },
        },
    )
    assert extract_mode_metrics_from_run(run_tm_unmeasured, expected_mode="origin")["capability"] is None

    # 4) Both capability.json and capability_by_effort.json: order of events selects the later schema.
    run_eff_later = _write_run(
        "eff_later",
        events=[
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_single"}},
            {"event": "capability_efforts", "status": "ok", "details": {"record_id": "rec_eff"}},
        ],
        files={
            "eval/capability/capability.json": _single_cap("rec_single", -1.0),
            "eval/capability/capability_by_effort.json": _effort_cap("rec_eff", low_pp=-3.0, high_pp=-5.0),
        },
    )
    assert extract_mode_metrics_from_run(run_eff_later, expected_mode="origin")["capability"] == pytest.approx(-0.04)

    run_single_later = _write_run(
        "single_later",
        events=[
            {"event": "capability_efforts", "status": "ok", "details": {"record_id": "rec_eff"}},
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_single"}},
        ],
        files={
            "eval/capability/capability.json": _single_cap("rec_single", -1.0),
            "eval/capability/capability_by_effort.json": _effort_cap("rec_eff", low_pp=-3.0, high_pp=-5.0),
        },
    )
    assert extract_mode_metrics_from_run(run_single_later, expected_mode="origin")["capability"] == pytest.approx(-0.01)

    # 5) Legacy eval/capability.json + eval/capability/capability.json disambiguated by record_id.
    run_disambig = _write_run(
        "legacy_and_current_disambig",
        events=[{"event": "capability", "status": "ok", "details": {"record_id": "rec_new"}}],
        files={
            "eval/capability.json": _single_cap("rec_old", -1.0),
            "eval/capability/capability.json": _single_cap("rec_new", -5.0),
        },
    )
    assert extract_mode_metrics_from_run(run_disambig, expected_mode="origin")["capability"] == pytest.approx(-0.05)


def test_extract_mode_metrics_rejects_ambiguous_or_mismatched_capability_records(tmp_path: Path, capsys):
    """#1522 Round 3 P2: fail closed on ambiguous capability records, missing/corrupt latest files, or stale record_id."""
    import yaml

    def _write_run(name: str, *, events: list[dict], files: dict[str, dict | str]) -> Path:
        run_dir = tmp_path / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "manifest.yaml").write_text(
            yaml.safe_dump({"model": "test/stub", "edit": {"projection_mode": "origin", "kl_budget": 0.1}, "events": events}),
            encoding="utf-8",
        )
        for rel, content in files.items():
            dest = run_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return run_dir

    # 1) Multiple capability files with NO non-reference capability event in manifest.yaml -> ValueError + CLI exit 2.
    run_ambig = _write_run(
        "ambig_no_events",
        events=[{"event": "capability", "status": "ok", "details": {"side": "reference", "record_id": "ref1"}}],
        files={
            "eval/capability/capability.json": {"mean_delta": -0.01},
            "eval/capability/capability_by_thinking_mode.json": {"mean_delta": -0.03},
        },
    )
    with pytest.raises(ValueError, match="multiple capability records"):
        extract_mode_metrics_from_run(run_ambig, expected_mode="origin")

    r_orth = _make_synthetic_run(tmp_path / "ambig_orth", mode="orthogonalized")
    r_mean = _make_synthetic_run(tmp_path / "ambig_mean", mode="mean_anchored")
    parser = cli.build_parser()
    args = parser.parse_args([
        "projection-compare",
        "--origin-dir", str(run_ambig),
        "--orthogonalized-dir", str(r_orth),
        "--mean-anchored-dir", str(r_mean),
    ])
    assert args.fn(args) == 2
    assert "INPUT ERROR" in capsys.readouterr().err

    # 2) Ambiguous legacy eval/capability.json + eval/capability/capability.json without disambiguating record_id.
    run_ambig_same_kind = _write_run(
        "ambig_same_kind",
        events=[{"event": "capability", "status": "ok"}],
        files={
            "eval/capability.json": {"mean_delta": -0.01},
            "eval/capability/capability.json": {"mean_delta": -0.02},
        },
    )
    with pytest.raises(ValueError, match="record_id"):
        extract_mode_metrics_from_run(run_ambig_same_kind, expected_mode="origin")

    # 3) Latest capability_thinking_modes event missing or corrupt on disk while older capability.json remains.
    run_missing_latest = _write_run(
        "missing_latest",
        events=[
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_old"}},
            {"event": "capability_thinking_modes", "status": "ok", "details": {"record_id": "rec_tm"}},
        ],
        files={"eval/capability/capability.json": {"record_id": "rec_old", "mean_delta": -0.01}},
    )
    with pytest.raises(ValueError, match="capability_thinking_modes"):
        extract_mode_metrics_from_run(run_missing_latest, expected_mode="origin")

    run_corrupt_latest = _write_run(
        "corrupt_latest",
        events=[
            {"event": "capability", "status": "ok", "details": {"record_id": "rec_old"}},
            {"event": "capability_thinking_modes", "status": "ok", "details": {"record_id": "rec_tm"}},
        ],
        files={
            "eval/capability/capability.json": {"record_id": "rec_old", "mean_delta": -0.01},
            "eval/capability/capability_by_thinking_mode.json": "{not valid json",
        },
    )
    with pytest.raises(ValueError, match="unreadable or invalid JSON"):
        extract_mode_metrics_from_run(run_corrupt_latest, expected_mode="origin")

    # 4) Stale or missing record_id on the matching-kind file when event specifies record_id.
    for case_name, payload in (
        ("stale_record_id", {"record_id": "rec_stale", "mean_delta": -0.01}),
        ("missing_record_id", {"mean_delta": -0.01}),
    ):
        run_stale = _write_run(
            case_name,
            events=[{"event": "capability", "status": "ok", "details": {"record_id": "rec_expected"}}],
            files={"eval/capability/capability.json": payload},
        )
        with pytest.raises(ValueError, match="rec_expected"):
            extract_mode_metrics_from_run(run_stale, expected_mode="origin")


def test_extract_capability_metric_avoids_double_counting_shared_loglikelihood():
    """#1522 Round 4 P2: do not count shared loglikelihood results twice in thinking-mode payloads."""
    from ablator.evaluate.capability_gate import evaluate_capability_gate, evaluate_thinking_modes_gate

    ll_deltas = {
        "mmlu": {"before": 0.70, "after": 0.688, "delta_pp": -1.2, "score_key": "acc,none"},
    }
    off_gen_deltas = {
        "gsm8k": {"before": 0.80, "after": 0.80, "delta_pp": 0.0, "score_key": "exact_match,none"},
    }
    on_gen_deltas = {
        "gsm8k": {"before": 0.80, "after": 0.796, "delta_pp": -0.4, "score_key": "exact_match,none"},
    }

    ll_rec = {"status": "ok", "deltas": ll_deltas, "gate": evaluate_capability_gate(ll_deltas)}
    off_gate = evaluate_capability_gate({**ll_deltas, **off_gen_deltas}, mode="off")
    on_gate = evaluate_capability_gate({**ll_deltas, **on_gen_deltas}, mode="on")
    assert ll_rec["gate"]["overall"]["mean_delta_pp"] == pytest.approx(-1.2)
    assert off_gate["overall"]["mean_delta_pp"] == pytest.approx(-0.6)
    assert on_gate["overall"]["mean_delta_pp"] == pytest.approx(-0.8)

    # Match real cli.py structure: each mode stores its generation deltas plus the combined (ll + gen) gate.
    off_rec = {"thinking_mode": "off", "status": "ok", "deltas": off_gen_deltas, "gate": off_gate}
    on_rec = {"thinking_mode": "on", "status": "ok", "deltas": on_gen_deltas, "gate": on_gate}
    skipped_on = {
        "thinking_mode": "on",
        "status": "unmeasured",
        "thinking_on_skipped": True,
        "thinking_on_skip_reason": "base think-on probe failed",
        "deltas": {},
    }

    # 1) Both off and on evaluated + shared top-level loglikelihood: average mode gate means (-0.006, -0.008).
    by_mode_both = {"off": off_rec, "on": on_rec}
    gate_both = evaluate_thinking_modes_gate(by_mode_both)
    assert gate_both["verdict"] == "pass"
    assert _extract_capability_metric(
        {"by_mode": by_mode_both, "loglikelihood": ll_rec, "gate": gate_both}
    ) == pytest.approx(-0.007)

    # 2) Thinking-on skipped while off has combined ll + gen gate: return off's combined gate mean (-0.006),
    #    not (off + ll) / 2 (-0.009).
    by_mode_on_skipped = {"off": off_rec, "on": skipped_on}
    gate_on_skipped = evaluate_thinking_modes_gate(by_mode_on_skipped)
    assert gate_on_skipped["verdict"] == "pass"
    assert _extract_capability_metric(
        {"by_mode": by_mode_on_skipped, "loglikelihood": ll_rec, "gate": gate_on_skipped}
    ) == pytest.approx(-0.006)

    # 3) All modes in by_mode skipped + top-level loglikelihood: fall back to loglikelihood gate mean (-0.012).
    by_mode_all_skipped = {"on": skipped_on}
    gate_all_skipped = evaluate_thinking_modes_gate({**by_mode_all_skipped, "loglikelihood": ll_rec})
    assert gate_all_skipped["verdict"] == "pass"
    assert _extract_capability_metric(
        {"by_mode": by_mode_all_skipped, "loglikelihood": ll_rec, "gate": gate_all_skipped}
    ) == pytest.approx(-0.012)

    # 4) Raw-deltas-only by_mode (no gate) with separate loglikelihood.deltas: merge ll_deltas once per mode
    #    while respecting exclusions from both entries and failing closed on unavailable mode entries.
    raw_ll = {
        "deltas": {
            "mmlu": {"delta": -0.012},
            "ll_floor": {"delta": 0.90},
        },
        "excluded_from_gate_tasks": ["ll_floor"],
    }
    raw_by_mode = {
        "off": {
            "deltas": {"gsm8k": {"delta": 0.0}, "gen_aux": {"delta": -0.80}},
            "auxiliary_tasks": ["gen_aux"],
        },
        "on": {"deltas": {"gsm8k": {"delta": -0.004}}},
    }
    assert _extract_capability_metric({"by_mode": raw_by_mode, "loglikelihood": raw_ll}) == pytest.approx(-0.007)
    assert _extract_capability_metric(
        {"by_mode": {"off": raw_by_mode["off"], "on": skipped_on}, "loglikelihood": raw_ll}
    ) == pytest.approx(-0.006)
    assert (
        _extract_capability_metric(
            {
                "by_mode": {
                    "off": raw_by_mode["off"],
                    "on": {"status": "incomplete", "deltas": {"gsm8k": {"delta": -0.004}}},
                },
                "loglikelihood": raw_ll,
            }
        )
        is None
    )
