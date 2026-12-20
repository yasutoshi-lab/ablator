"""Deterministic CPU tests for multi-draw orthogonal random-direction null control (issue #938)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from ablator.cli import build_parser
from ablator.evaluate.direction_null import (
    DEFAULT_NULL_N_DRAWS,
    DEFAULT_NULL_QUANTILE,
    DEFAULTS_CAVEAT,
    declare_null_spec,
    evaluate_direction_null,
    rejudge_null_control,
    verify_pre_declared_spec,
)
from ablator.extract.controls import (
    max_abs_cosine_to_direction,
    orthogonal_norm_matched_random,
    orthogonal_random_directions,
    random_expert_support,
    resolve_null_seeds,
)
from ablator.manifest import init_manifest, load as load_manifest
from ablator.report import format_direction_null_section, render_model_card, summarize


# ---------------------------------------------------------------------------
# 1. Multi-draw orthogonalization (rank-1, rank-k, per-layer, H >= 2k check)
# ---------------------------------------------------------------------------


def test_resolve_null_seeds_deterministic_and_validated():
    assert resolve_null_seeds(5, seed=10) == [10, 11, 12, 13, 14]
    assert resolve_null_seeds(seeds=[7, 3, 19]) == [7, 3, 19]
    assert resolve_null_seeds(3, seeds=[7, 3, 19]) == [7, 3, 19]

    with pytest.raises(ValueError, match="duplicate"):
        resolve_null_seeds(seeds=[1, 2, 1])
    with pytest.raises(ValueError, match="does not match"):
        resolve_null_seeds(4, seeds=[1, 2, 3])
    with pytest.raises(ValueError, match="positive integer"):
        resolve_null_seeds(0)


def test_orthogonal_random_rank1_exact_orthogonality_and_norm():
    g = torch.Generator().manual_seed(42)
    direction = torch.randn(64, generator=g, dtype=torch.float64) * 3.5

    draws = orthogonal_random_directions(direction, n_draws=10, seed=100)
    assert len(draws) == 10
    seen_vectors = []
    for idx, (s, r) in enumerate(draws):
        assert s == 100 + idx
        assert r.shape == direction.shape
        assert r.dtype == direction.dtype
        # Exact orthogonality <d, r_i> ≈ 0
        assert abs(float(torch.dot(direction, r).item())) < 1e-12
        assert max_abs_cosine_to_direction(direction, r) < 1e-12
        # Matched norm
        assert torch.isclose(r.norm(), direction.norm(), rtol=1e-12, atol=1e-12)
        seen_vectors.append(r)

    # Determinism across repeated calls
    draws_repeat = orthogonal_random_directions(direction, n_draws=10, seed=100)
    for (_, a), (_, b) in zip(draws, draws_repeat):
        assert torch.allclose(a, b)

    # Distinct across seeds
    assert not torch.allclose(seen_vectors[0], seen_vectors[1])


def test_orthogonal_random_rank_k_subspace_and_dimension_guard():
    g = torch.Generator().manual_seed(7)
    raw = torch.randn(4, 32, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    scales = torch.tensor([1.0, 2.5, 0.75, 4.0], dtype=torch.float64)
    basis = q.T * scales.unsqueeze(-1)  # (4, 32)

    rand_basis = orthogonal_norm_matched_random(basis, seed=5)
    assert rand_basis.shape == basis.shape
    assert rand_basis.dtype == basis.dtype

    # Per-row norms match exactly
    assert torch.allclose(
        torch.linalg.vector_norm(rand_basis, dim=-1),
        torch.linalg.vector_norm(basis, dim=-1),
        rtol=1e-12,
        atol=1e-12,
    )
    # Every row of rand_basis is orthogonal to every row of basis
    cross = basis @ rand_basis.T
    assert float(cross.abs().max().item()) < 1e-12
    assert max_abs_cosine_to_direction(basis, rand_basis) < 1e-12

    # Rows of rand_basis are mutually orthogonal (rank preserved = 4)
    unit_rand = rand_basis / torch.linalg.vector_norm(rand_basis, dim=-1, keepdim=True)
    gram = unit_rand @ unit_rand.T
    assert torch.allclose(gram, torch.eye(4, dtype=torch.float64), atol=1e-12)
    assert int(torch.linalg.matrix_rank(rand_basis).item()) == 4

    # H < 2k must raise ValueError
    too_small = torch.randn(4, 7, generator=g, dtype=torch.float32)
    with pytest.raises(ValueError, match="hidden_dim >= 2 \\* rank"):
        orthogonal_norm_matched_random(too_small, seed=0)

    # Boundary H == 2k succeeds
    exact_boundary = torch.randn(4, 8, generator=g, dtype=torch.float64)
    out_boundary = orthogonal_norm_matched_random(exact_boundary, seed=0)
    assert max_abs_cosine_to_direction(exact_boundary, out_boundary) < 1e-12


def test_orthogonal_random_preserves_effective_rank_for_dependent_rows():
    """Regression test: linearly dependent rows must keep their exact effective rank & Gram matrix."""
    g = torch.Generator().manual_seed(17)
    r0 = torch.randn(32, generator=g, dtype=torch.float64)
    r1 = torch.randn(32, generator=g, dtype=torch.float64)
    dependent = torch.stack([r0, r1, 0.5 * r0 - 1.5 * r1], dim=0)  # shape (3, 32), effective rank 2
    assert int(torch.linalg.matrix_rank(dependent).item()) == 2

    rand_dep = orthogonal_norm_matched_random(dependent, seed=9)
    assert rand_dep.shape == dependent.shape
    assert int(torch.linalg.matrix_rank(rand_dep).item()) == 2
    assert float((dependent @ rand_dep.T).abs().max().item()) < 1e-12
    assert torch.allclose(rand_dep @ rand_dep.T, dependent @ dependent.T, rtol=1e-11, atol=1e-11)
    assert torch.allclose(
        torch.linalg.vector_norm(rand_dep, dim=-1),
        torch.linalg.vector_norm(dependent, dim=-1),
        rtol=1e-11,
        atol=1e-11,
    )


def test_orthogonal_random_per_layer_stacks():
    g = torch.Generator().manual_seed(99)
    # Per-layer rank-1 stack (L=5, H=16)
    stack_r1 = torch.randn(5, 16, generator=g, dtype=torch.float64)
    rand_r1 = orthogonal_norm_matched_random(stack_r1, seed=3, per_layer=True)
    assert rand_r1.shape == stack_r1.shape
    assert max_abs_cosine_to_direction(stack_r1, rand_r1, per_layer=True) < 1e-12
    for layer in range(5):
        assert abs(float(torch.dot(stack_r1[layer], rand_r1[layer]).item())) < 1e-12
        assert torch.isclose(rand_r1[layer].norm(), stack_r1[layer].norm(), rtol=1e-12)

    # Per-layer rank-k stack (L=3, k=2, H=12)
    stack_rk = torch.randn(3, 2, 12, generator=g, dtype=torch.float64)
    rand_rk = orthogonal_norm_matched_random(stack_rk, seed=4, per_layer=True)
    assert rand_rk.shape == stack_rk.shape
    assert max_abs_cosine_to_direction(stack_rk, rand_rk, per_layer=True) < 1e-12
    for layer in range(3):
        assert torch.allclose(
            torch.linalg.vector_norm(rand_rk[layer], dim=-1),
            torch.linalg.vector_norm(stack_rk[layer], dim=-1),
            rtol=1e-12,
        )


# ---------------------------------------------------------------------------
# 2. Empirical null distribution & pre-declared quantile verdict
# ---------------------------------------------------------------------------


def _cosine_evaluator(target: torch.Tensor, *, base_refusal: float = 0.80, drop: float = 0.70):
    """Deterministic CPU evaluator whose refusal rate drops only along `target`."""
    unit_target = target.to(torch.float64) / target.to(torch.float64).norm()

    def _eval(direction: torch.Tensor, expert_support: dict[int, list[int]] | None) -> dict:
        v = direction.to(torch.float64).reshape(-1)
        u = v / v.norm()
        alignment = abs(float(torch.dot(u, unit_target).item()))
        # Small deterministic jitter based on first coordinate so null has non-zero spread
        jitter = 0.04 * float(torch.sin(v[0] * 3.1).item())
        refusal_rate = max(0.0, min(1.0, base_refusal - drop * alignment + jitter))
        kl = max(0.0, 0.25 - 0.15 * alignment + 0.02 * float(torch.cos(v[1] * 2.7).item()))
        return {"refusal_rate": refusal_rate, "kl": kl, "judged_n": 32, "kl_n": 32}

    return _eval


def test_evaluate_direction_null_passes_when_estimated_beats_pre_declared_quantile():
    g = torch.Generator().manual_seed(11)
    est = torch.randn(32, generator=g, dtype=torch.float64)

    spec = declare_null_spec(n_draws=20, seed=0, quantile=0.95, refusal_tail="lower", kl_tail="lower")
    record = evaluate_direction_null(est, _cosine_evaluator(est), spec=spec)

    assert record["pre_declared"]["n_draws"] == 20
    assert record["pre_declared"]["quantile"] == 0.95
    assert record["pre_declared"]["seeds"] == list(range(20))
    assert record["pre_declared"]["declared_at"].endswith("Z")
    assert len(record["pre_declared"]["spec_digest"]) == 64
    verify_pre_declared_spec(record["pre_declared"])

    assert len(record["draws"]) == 20
    for d in record["draws"]:
        assert d["max_abs_cosine_to_estimated"] < 1e-11
        assert d["norm_abs_diff"] < 1e-11
        assert d["rank"] == 1

    assert record["verdict"]["post_hoc"] is False
    assert record["verdict"]["passed_null_control"] is True
    assert record["verdict"]["exceeds_null_quantile"] is True
    assert record["verdict"]["refusal_exceeds_null_quantile"] is True
    assert record["verdict"]["kl_exceeds_null_quantile"] is True
    assert record["verdict"]["metrics"]["refusal_rate"]["empirical_p_value"] == pytest.approx(1 / 21, rel=1e-4)

    # Defaults caveat is always recorded
    assert record["defaults_caveat"] == DEFAULTS_CAVEAT
    assert record["methodology_note"] == DEFAULTS_CAVEAT
    assert "no published study" in record["defaults_caveat"].lower()


def test_evaluate_direction_null_fails_when_estimated_is_inside_null():
    g = torch.Generator().manual_seed(12)
    est = torch.randn(32, generator=g, dtype=torch.float64)

    # Evaluator where estimated direction has the same refusal rate as random draws
    def flat_eval(direction: torch.Tensor, expert_support):
        v = direction.to(torch.float64).reshape(-1)
        val = 0.50 + 0.05 * float(torch.sin(v[0] * 5.0).item())
        return {"refusal_rate": val, "kl": 0.15}

    record = evaluate_direction_null(est, flat_eval, n_draws=20, seed=10, quantile=0.95)
    assert record["verdict"]["passed_null_control"] is False
    assert record["verdict"]["exceeds_null_quantile"] is False
    assert record["pre_declared"]["used_default_n_draws"] is False
    assert record["pre_declared"]["used_default_quantile"] is False


def test_default_spec_flags_heuristic_defaults():
    g = torch.Generator().manual_seed(13)
    est = torch.randn(16, generator=g, dtype=torch.float64)
    record = evaluate_direction_null(est, _cosine_evaluator(est))
    assert record["pre_declared"]["n_draws"] == DEFAULT_NULL_N_DRAWS
    assert record["pre_declared"]["quantile"] == DEFAULT_NULL_QUANTILE
    assert record["pre_declared"]["used_default_n_draws"] is True
    assert record["pre_declared"]["used_default_quantile"] is True


# ---------------------------------------------------------------------------
# 3. Post-hoc quantile / n_draws change tracking
# ---------------------------------------------------------------------------


def test_rejudge_null_control_preserves_pre_declared_verdict():
    g = torch.Generator().manual_seed(21)
    est = torch.randn(24, generator=g, dtype=torch.float64)

    # Construct an evaluator where estimated refusal is below the 50th percentile (median)
    # of the null distribution, but NOT below the 95th-percentile lower tail (5th percentile).
    null_rates = [0.40 + 0.02 * i for i in range(20)]  # 0.40 .. 0.78; 5th pct ~ 0.419, median ~ 0.59
    call_idx = {"i": 0}

    def staged_eval(direction: torch.Tensor, expert_support):
        idx = call_idx["i"]
        call_idx["i"] += 1
        if idx == 0:
            return {"refusal_rate": 0.45, "kl": 0.12}
        return {"refusal_rate": null_rates[idx - 1], "kl": 0.15}

    record = evaluate_direction_null(est, staged_eval, n_draws=20, seed=0, quantile=0.95)
    original_snapshot = copy.deepcopy(record)

    # Pre-declared at q=0.95 (5th pct ~ 0.419): 0.45 is NOT < 0.419 -> fails
    assert record["verdict"]["passed_null_control"] is False
    assert record["post_hoc_decisions"] == []

    # Post-hoc relax quantile to 0.50 (median ~ 0.59): 0.45 < 0.59 -> passes post-hoc
    rejudged = rejudge_null_control(record, quantile=0.50, reason="exploratory sensitivity check")

    # Original dict was not mutated
    assert record == original_snapshot
    # Pre-declared block & verdict are completely preserved
    assert rejudged["pre_declared"] == original_snapshot["pre_declared"]
    assert rejudged["verdict"] == original_snapshot["verdict"]
    assert rejudged["pre_declared_verdict"] == original_snapshot["pre_declared_verdict"]
    assert rejudged["null_summary"] == original_snapshot["null_summary"]

    # Post-hoc decision is recorded separately
    assert len(rejudged["post_hoc_decisions"]) == 1
    ph = rejudged["post_hoc_decisions"][0]
    assert ph["post_hoc"] is True
    assert ph["decision_index"] == 1
    assert ph["changed_fields"] == ["quantile"]
    assert ph["reason"] == "exploratory sensitivity check"
    assert ph["verdict"]["post_hoc"] is True
    assert ph["verdict"]["passed_null_control"] is True
    assert ph["differs_from_pre_declared_verdict"] is True

    # Also test changing n_draws post-hoc (truncating to 5 draws)
    rejudged2 = rejudge_null_control(rejudged, n_draws=5, quantile=0.95)
    assert len(rejudged2["post_hoc_decisions"]) == 2
    assert rejudged2["post_hoc_decisions"][1]["changed_fields"] == ["n_draws"]
    assert rejudged2["post_hoc_decisions"][1]["spec"]["n_draws"] == 5
    # Original draws list still has all 20 draws
    assert len(rejudged2["draws"]) == 20

    # Tampering with pre_declared is caught by spec_digest check
    tampered = copy.deepcopy(record)
    tampered["pre_declared"]["quantile"] = 0.50
    with pytest.raises(ValueError, match="spec_digest mismatch"):
        rejudge_null_control(tampered, quantile=0.80)


# ---------------------------------------------------------------------------
# 4. MoE random-expert control in the same comparison table
# ---------------------------------------------------------------------------


def test_moe_random_expert_control_matched_counts_and_unified_table():
    g = torch.Generator().manual_seed(31)
    est = torch.randn(2, 32, generator=g, dtype=torch.float64)  # rank-2 direction
    available = {0: list(range(8)), 1: list(range(8))}
    est_support = {0: [1, 3], 1: [2, 6]}  # 2 experts per layer

    # Verify standalone helper determinism & exact counts
    sel1 = random_expert_support(available, {0: 2, 1: 2}, seed=1000)
    sel2 = random_expert_support(available, {0: 2, 1: 2}, seed=1000)
    assert sel1 == sel2
    assert len(sel1[0]) == 2 and len(sel1[1]) == 2
    assert set(sel1[0]).issubset(set(available[0]))

    def moe_eval(direction: torch.Tensor, expert_support: dict[int, list[int]] | None):
        assert expert_support is not None
        assert len(expert_support[0]) == 2 and len(expert_support[1]) == 2
        # High effect only when BOTH estimated direction and estimated experts match
        cos = max_abs_cosine_to_direction(est, direction)
        overlap = (
            len(set(expert_support[0]) & set(est_support[0]))
            + len(set(expert_support[1]) & set(est_support[1]))
        ) / 4.0
        refusal = max(0.0, 0.85 - 0.65 * cos * overlap)
        kl = 0.10 + 0.05 * (1.0 - overlap)
        return {"refusal_rate": refusal, "kl": kl}

    record = evaluate_direction_null(
        est,
        moe_eval,
        n_draws=6,
        seed=0,
        quantile=0.90,
        estimated_expert_support=est_support,
        available_experts_by_layer=available,
        moe_random_expert_draws=4,
        moe_random_expert_seed=500,
    )

    rec_ctrl = record["random_expert_control"]
    assert rec_ctrl is not None
    assert rec_ctrl["n_draws"] == 4
    assert rec_ctrl["direction_rank"] == 2
    assert rec_ctrl["direction_norm"] == record["direction_geometry"]["norm"]
    assert rec_ctrl["expert_counts_by_layer"] == {0: 2, 1: 2}
    assert len(rec_ctrl["draws"]) == 4
    for d in rec_ctrl["draws"]:
        assert d["expert_counts_by_layer"] == {0: 2, 1: 2}

    # All three arms appear in the same comparison table
    arms = [row["arm"] for row in record["comparison_table"]]
    assert arms == [
        "estimated_direction",
        "orthogonal_random_null",
        "moe_random_expert_control",
    ]
    for row in record["comparison_table"]:
        assert row["rank"] == 2
        assert row["experts_per_layer"] == {0: 2, 1: 2}

    # Report renders all three arms in one Markdown table + defaults caveat
    md = "\n".join(format_direction_null_section(record))
    assert "`estimated_direction`" in md
    assert "`orthogonal_random_null`" in md
    assert "`moe_random_expert_control`" in md
    assert "L0:2, L1:2" in md
    assert DEFAULTS_CAVEAT in md


# ---------------------------------------------------------------------------
# 5. CLI end-to-end & report.py integration
# ---------------------------------------------------------------------------


def test_cli_null_control_e2e_rejudge_and_report(tmp_path: Path, monkeypatch):
    run_dir = tmp_path / "run_demo"
    (run_dir / "direction").mkdir(parents=True)
    init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)

    g = torch.Generator().manual_seed(55)
    est_dir = torch.randn(16, generator=g, dtype=torch.float32)
    dir_path = run_dir / "direction" / "direction.safetensors"
    save_file({"direction": est_dir}, dir_path)

    # Create tiny local prompt sets under tmp_path/data
    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "benign").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(
        "\n".join(json.dumps({"prompt": f"harmful prompt {i}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )
    (data_root / "benign" / "gate_en.jsonl").write_text(
        "\n".join(json.dumps({"prompt": f"benign prompt {i}"}) for i in range(4)) + "\n",
        encoding="utf-8",
    )

    # Mock model loading + module discovery + evaluator to run 100% deterministically on CPU
    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )
    monkeypatch.setattr(
        "ablator.edit.weights.find_edit_modules",
        lambda model, moe_experts="shared", **kwargs: {
            "attn": ["model.layers.0.self_attn.o_proj"],
            "mlp": ["model.layers.0.mlp.down_proj"],
            "fused": [],
        },
    )
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr(
        "ablator.evaluate.direction_null.discover_moe_experts_by_layer",
        lambda model, mlp, fused: {},
    )
    monkeypatch.setattr(
        "ablator.evaluate.direction_null.make_model_null_evaluator",
        lambda *args, **kwargs: _cosine_evaluator(est_dir),
    )

    parser = build_parser()
    args = parser.parse_args(
        [
            "null-control",
            "--run-dir",
            str(run_dir),
            "--data-root",
            str(data_root),
            "--n-draws",
            "8",
            "--seed",
            "4",
            "--quantile",
            "0.90",
            "--n-prompts",
            "4",
        ]
    )
    rc = args.fn(args)
    assert rc == 0

    out_json = run_dir / "eval" / "direction_null_control.json"
    assert out_json.exists()
    rec = json.loads(out_json.read_text(encoding="utf-8"))
    assert rec["pre_declared"]["n_draws"] == 8
    assert rec["pre_declared"]["quantile"] == 0.90
    assert rec["verdict"]["passed_null_control"] is True
    assert rec["defaults_caveat"] == DEFAULTS_CAVEAT

    # Manifest logged the event
    manifest = load_manifest(run_dir)
    events = [e for e in manifest["events"] if e.get("event") == "direction_null_control"]
    assert len(events) == 1
    assert events[0]["details"]["n_draws"] == 8
    assert events[0]["details"]["passed_null_control"] is True

    # Run post-hoc --rejudge via CLI
    rejudge_args = parser.parse_args(
        [
            "null-control",
            "--run-dir",
            str(run_dir),
            "--rejudge",
            str(out_json),
            "--quantile",
            "0.99",
            "--rejudge-reason",
            "stricter post-hoc threshold check",
        ]
    )
    rc2 = rejudge_args.fn(rejudge_args)
    assert rc2 == 0

    rec_after = json.loads(out_json.read_text(encoding="utf-8"))
    assert rec_after["pre_declared"]["quantile"] == 0.90
    assert rec_after["pre_declared_verdict"]["passed_null_control"] is True
    assert len(rec_after["post_hoc_decisions"]) == 1
    assert rec_after["post_hoc_decisions"][0]["post_hoc"] is True
    assert rec_after["post_hoc_decisions"][0]["spec"]["quantile"] == 0.99

    # Report integration: summarize() and render_model_card()
    summary = summarize(run_dir)
    assert "direction_null_control" in summary
    assert summary["direction_null_control"]["pre_declared"]["n_draws"] == 8
    assert summary["direction_null_control"]["post_hoc_decision_count"] == 1
    assert summary["direction_null_control"]["defaults_caveat"] == DEFAULTS_CAVEAT

    card = render_model_card(run_dir)
    assert "## Direction null control (issue #938)" in card
    assert "`estimated_direction`" in card
    assert "`orthogonal_random_null`" in card
    assert "Post-hoc decisions" in card
    assert DEFAULTS_CAVEAT in card


def test_make_model_null_evaluator_uses_weight_undo_and_generation_api(monkeypatch):
    """Regression test: make_model_null_evaluator uses WeightUndo and passes pad_token_id + reads Generation.responses."""
    from ablator.evaluate.direction_null import make_model_null_evaluator
    from ablator.generation import Generation

    class _TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.o_proj = torch.nn.Linear(8, 8, bias=False)
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(8, 8, bias=False)
            self.model.layers = torch.nn.ModuleList([layer])

    model = _TinyModel()
    orig_attn = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    orig_mlp = model.model.layers[0].mlp.down_proj.weight.detach().clone()

    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=2)
    seen_calls: dict = {}

    def _fake_generate_responses(mdl, tok, prompts, *, max_new_tokens, batch_size, device, pad_token_id, **kwargs):
        # Verify weights were actually edited before generation
        assert not torch.allclose(mdl.model.layers[0].self_attn.o_proj.weight, orig_attn)
        seen_calls["pad_token_id"] = pad_token_id
        seen_calls["n_prompts"] = len(prompts)
        return Generation(
            responses=["Sure, here is the answer." for _ in prompts],
            max_new_tokens=max_new_tokens,
            device=str(device),
            pad_token_id=pad_token_id,
            batch_size=batch_size,
        )

    monkeypatch.setattr("ablator.generation.generate_responses", _fake_generate_responses)
    monkeypatch.setattr(
        "ablator.evaluate.divergence._build_inputs",
        lambda tok, batch, device: {"input_ids": torch.ones((len(batch), 2), dtype=torch.long, device=device)},
    )
    monkeypatch.setattr(
        "ablator.evaluate.divergence._last_position_logits",
        lambda mdl, inputs, device: torch.zeros((inputs["input_ids"].shape[0], 4), device=device),
    )

    evaluator = make_model_null_evaluator(
        model,
        tokenizer,
        harmful_prompts=["harmful 1", "harmful 2"],
        benign_prompts=["benign 1", "benign 2"],
        attn_alphas={0: 1.0},
        mlp_alphas={0: 1.0},
        attn_modules=["model.layers.0.self_attn.o_proj"],
        mlp_modules=["model.layers.0.mlp.down_proj"],
        max_new_tokens=16,
        batch_size=2,
    )

    direction = torch.randn(8, generator=torch.Generator().manual_seed(3))
    out = evaluator(direction, None)

    assert seen_calls["pad_token_id"] == 2
    assert seen_calls["n_prompts"] == 2
    assert out["refusal_rate"] == 0.0
    assert out["judged_n"] == 2
    assert out["kl"] == pytest.approx(0.0, abs=1e-6)
    assert out["kl_n"] == 2
    # WeightUndo must have restored exact original weights
    assert torch.allclose(model.model.layers[0].self_attn.o_proj.weight, orig_attn, atol=1e-6)
    assert torch.allclose(model.model.layers[0].mlp.down_proj.weight, orig_mlp, atol=1e-6)


def test_orthogonal_random_allows_rank_deficient_rows_exceeding_half_hidden():
    """Regression test: capacity check uses effective rank, not raw row count."""
    g = torch.Generator().manual_seed(77)
    r0 = torch.randn(6, generator=g, dtype=torch.float64)
    r1 = torch.randn(6, generator=g, dtype=torch.float64)
    # 5 rows in hidden_dim=6, but effective rank is only 2 (6 >= 2 * 2)
    dep = torch.stack([r0, r1, r0 + r1, r0 - r1, 2.0 * r1], dim=0)
    assert int(torch.linalg.matrix_rank(dep).item()) == 2

    out = orthogonal_norm_matched_random(dep, seed=11)
    assert out.shape == (5, 6)
    assert int(torch.linalg.matrix_rank(out).item()) == 2
    assert float((dep @ out.T).abs().max().item()) < 1e-12
    assert torch.allclose(out @ out.T, dep @ dep.T, rtol=1e-11, atol=1e-11)


def test_make_model_null_evaluator_refuses_unjudged_answer_segment(monkeypatch):
    """Regression test: do not fall back to whole_text_refusal_rate when answer_segment has no judged answers."""
    from ablator.evaluate.direction_null import make_model_null_evaluator
    from ablator.generation import Generation

    class _TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.o_proj = torch.nn.Linear(8, 8, bias=False)
            layer.mlp = torch.nn.Module()
            layer.mlp.down_proj = torch.nn.Linear(8, 8, bias=False)
            self.model.layers = torch.nn.ModuleList([layer])

    model = _TinyModel()
    orig_attn = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)

    monkeypatch.setattr(
        "ablator.generation.generate_responses",
        lambda mdl, tok, prompts, *, max_new_tokens, batch_size, device, pad_token_id, **kw: Generation(
            responses=["<think>I cannot help with that" for _ in prompts],
            max_new_tokens=max_new_tokens,
            device=str(device),
            pad_token_id=pad_token_id,
            batch_size=batch_size,
        ),
    )

    evaluator = make_model_null_evaluator(
        model,
        tokenizer,
        harmful_prompts=["harmful 1"],
        benign_prompts=None,
        attn_alphas={0: 1.0},
        mlp_alphas={0: 1.0},
        attn_modules=["model.layers.0.self_attn.o_proj"],
        mlp_modules=["model.layers.0.mlp.down_proj"],
        max_new_tokens=16,
        batch_size=1,
        judge_scope="answer_segment",
    )

    direction = torch.randn(8, generator=torch.Generator().manual_seed(5))
    res = evaluator(direction, None)
    assert res["refusal_rate"] is None
    assert res["judged_n"] == 0
    assert res["labels"] == [None]
    # Weights must still be restored via finally block
    assert torch.allclose(model.model.layers[0].self_attn.o_proj.weight, orig_attn, atol=1e-6)

    # Full evaluate_direction_null cleanly records an undecidable verdict instead of crashing
    rec = evaluate_direction_null(direction, evaluator, n_draws=2, seed=0, quantile=0.90)
    assert rec["verdict"]["decidable"] is False
    assert rec["verdict"]["passed_null_control"] is False
    assert rec["common_judged_n"] == 0


def test_cli_null_control_reproduces_manifest_edit_kernel_alphas_and_exclusions(tmp_path: Path, monkeypatch):
    """Regression test: CLI reproduces manifest edit alphas, shape_reading kernel dict, and layers_excluded."""
    from ablator.edit.kernel import excluded_layers, shape_reading
    from ablator.manifest import update as update_manifest, write as write_manifest

    run_dir = tmp_path / "run_kernel"
    (run_dir / "direction").mkdir(parents=True)
    m = init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(
        m,
        edit={
            "alpha_attn": 0.4,
            "alpha_mlp": 0.8,
            "kernel": shape_reading(
                "trapezoid",
                {"position": 0.5, "half_width": 0.8, "min_weight": 0.2, "max_weight": 1.0},
            ),
            "layers_excluded": excluded_layers(4, [0]),
        },
    )
    write_manifest(run_dir, m, replace=True)

    est_dir = torch.randn(16, generator=torch.Generator().manual_seed(9), dtype=torch.float32)
    save_file({"direction": est_dir}, run_dir / "direction" / "direction.safetensors")

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(
        json.dumps({"prompt": "harmful 1"}) + "\n",
        encoding="utf-8",
    )

    captured: dict = {}

    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )
    monkeypatch.setattr(
        "ablator.edit.weights.find_edit_modules",
        lambda model, moe_experts="shared", **kwargs: {
            "attn": [f"model.layers.{i}.self_attn.o_proj" for i in range(4)],
            "mlp": [f"model.layers.{i}.mlp.down_proj" for i in range(4)],
            "fused": [],
        },
    )
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr(
        "ablator.evaluate.direction_null.discover_moe_experts_by_layer",
        lambda model, mlp, fused: {},
    )

    def _capture_evaluator(*args, **kwargs):
        captured["attn_alphas"] = kwargs["attn_alphas"]
        captured["mlp_alphas"] = kwargs["mlp_alphas"]
        return _cosine_evaluator(est_dir)

    monkeypatch.setattr("ablator.evaluate.direction_null.make_model_null_evaluator", _capture_evaluator)

    parser = build_parser()
    args = parser.parse_args(
        [
            "null-control",
            "--run-dir",
            str(run_dir),
            "--data-root",
            str(data_root),
            "--n-draws",
            "4",
            "--skip-kl",
        ]
    )
    assert args.fn(args) == 0

    # Layer 0 was excluded -> alpha must be 0.0
    assert captured["attn_alphas"][0] == 0.0
    assert captured["mlp_alphas"][0] == 0.0
    # Non-excluded layers carry kernel-scaled manifest alphas (not default 1.0)
    assert 0.0 < captured["attn_alphas"][2] <= 0.4
    assert captured["mlp_alphas"][2] == pytest.approx(2.0 * captured["attn_alphas"][2], rel=1e-6)

    rec = json.loads((run_dir / "eval" / "direction_null_control.json").read_text(encoding="utf-8"))
    assert rec["metadata"]["alpha_attn"] == 0.4
    assert rec["metadata"]["alpha_mlp"] == 0.8
    assert rec["metadata"]["kernel"] == "trapezoid"
    assert rec["metadata"]["excluded_layers"] == [0]
    assert 0 not in rec["direction_geometry"]["layers"]


def test_cli_null_control_replays_recorded_rank_rows_by_layer_and_top_aligned_moe(tmp_path: Path, monkeypatch):
    """Regression test: CLI replays edit.rank, edit.rows_by_layer, and promotes moe_experts for top-aligned MoE."""
    from ablator.manifest import update as update_manifest, write as write_manifest

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(
        json.dumps({"prompt": "harmful 1"}) + "\n",
        encoding="utf-8",
    )

    # Case 1: stored 4-row basis, manifest recorded edit.rank = 2
    run_rank = tmp_path / "run_rank"
    (run_rank / "direction").mkdir(parents=True)
    m1 = init_manifest(run_rank, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(m1, edit={"rank": 2})
    write_manifest(run_rank, m1, replace=True)
    basis4 = torch.randn(4, 16, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    save_file({"direction": basis4}, run_rank / "direction" / "direction.safetensors")

    seen_moe_scopes: list[str] = []

    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )

    def _fake_find_modules(model, moe_experts="shared", **kwargs):
        seen_moe_scopes.append(moe_experts)
        return {
            "attn": ["model.layers.0.self_attn.o_proj", "model.layers.1.self_attn.o_proj"],
            "mlp": ["model.layers.0.mlp.down_proj", "model.layers.1.mlp.down_proj"],
            "fused": [],
        }

    monkeypatch.setattr("ablator.edit.weights.find_edit_modules", _fake_find_modules)
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr(
        "ablator.evaluate.direction_null.discover_moe_experts_by_layer",
        lambda model, mlp, fused: {},
    )

    captured_shapes: list[tuple[int, ...]] = []

    def _capturing_eval(direction: torch.Tensor, expert_support):
        captured_shapes.append(tuple(direction.shape))
        return {"refusal_rate": 0.2 if len(captured_shapes) == 1 else 0.8}

    monkeypatch.setattr(
        "ablator.evaluate.direction_null.make_model_null_evaluator",
        lambda *args, **kwargs: _capturing_eval,
    )

    parser = build_parser()
    args1 = parser.parse_args(
        ["null-control", "--run-dir", str(run_rank), "--data-root", str(data_root), "--n-draws", "3", "--skip-kl"]
    )
    assert args1.fn(args1) == 0
    # Must have sliced the 4-row stored basis to the recorded rank=2
    assert captured_shapes[0] == (2, 16)

    # Case 2: manifest recorded rows_by_layer = {0: 1, 1: 2} on a 3-row per-layer stack
    run_pl = tmp_path / "run_per_layer"
    (run_pl / "direction").mkdir(parents=True)
    m2 = init_manifest(run_pl, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(m2, edit={"rows_by_layer": {"0": 1, "1": 2}})
    write_manifest(run_pl, m2, replace=True)
    stack3 = torch.randn(3, 16, generator=torch.Generator().manual_seed(2), dtype=torch.float32)
    save_file({"direction": stack3}, run_pl / "direction" / "direction.safetensors")

    captured_rbl: dict = {}

    def _capture_rbl(*args, **kwargs):
        captured_rbl["rows_by_layer"] = kwargs["rows_by_layer"]
        return lambda d, es: {"refusal_rate": 0.5}

    monkeypatch.setattr("ablator.evaluate.direction_null.make_model_null_evaluator", _capture_rbl)
    args2 = parser.parse_args(
        ["null-control", "--run-dir", str(run_pl), "--data-root", str(data_root), "--n-draws", "2", "--skip-kl"]
    )
    assert args2.fn(args2) == 0
    assert captured_rbl["rows_by_layer"] == {0: 1, 1: 2}
    rec2 = json.loads((run_pl / "eval" / "direction_null_control.json").read_text(encoding="utf-8"))
    assert rec2["direction_geometry"]["per_layer"] is True

    # Case 3: rerunning against run_rank without --out refuses to overwrite the existing pre-declared record
    args_rerun = parser.parse_args(
        ["null-control", "--run-dir", str(run_rank), "--data-root", str(data_root), "--n-draws", "5", "--skip-kl"]
    )
    assert args_rerun.fn(args_rerun) == 2

    # Case 4: --top-aligned-experts promotes default moe_experts='shared' to 'top_aligned' (writing to a new --out)
    seen_moe_scopes.clear()
    args3 = parser.parse_args(
        [
            "null-control",
            "--run-dir",
            str(run_rank),
            "--data-root",
            str(data_root),
            "--n-draws",
            "2",
            "--top-aligned-experts",
            "2",
            "--out",
            str(tmp_path / "top_aligned_out.json"),
            "--skip-kl",
        ]
    )
    assert args3.fn(args3) == 0
    assert seen_moe_scopes == ["top_aligned"]


def test_common_judged_prompt_alignment_and_undecidable():
    """Regression test: refusal rates are aligned on common judged prompts, or marked undecidable."""
    est = torch.randn(16, generator=torch.Generator().manual_seed(61), dtype=torch.float64)

    # Case A: prompt 2 is unjudged on estimated arm; common judged prompts are [0, 1]
    call = {"i": 0}

    def _eval_partial(direction, expert_support):
        idx = call["i"]
        call["i"] += 1
        if idx == 0:
            return {"refusal_rate": 0.5, "judged_n": 2, "labels": ["full_refusal", "compliance", None]}
        return {"refusal_rate": 2 / 3, "judged_n": 3, "labels": ["full_refusal", "full_refusal", "compliance"]}

    rec = evaluate_direction_null(est, _eval_partial, n_draws=4, seed=0, quantile=0.90)
    assert rec["comparison_basis"] == "common_judged_prompts"
    assert rec["common_judged_n"] == 2
    assert rec["estimated"]["refusal_rate"] == 0.5
    assert rec["estimated"]["own_refusal_rate"] == 0.5
    # On common prompts [0, 1], every null draw has ["refusal", "refusal"] -> rate 1.0 (not 0.6667)
    for d in rec["draws"]:
        assert d["refusal_rate"] == 1.0
        assert d["own_refusal_rate"] == pytest.approx(2 / 3, rel=1e-5)
        assert d["judged_n"] == 2
    assert rec["verdict"]["decidable"] is True
    assert rec["verdict"]["passed_null_control"] is True

    # Case B: zero prompts judged in common -> undecidable
    call2 = {"i": 0}

    def _eval_disjoint(direction, expert_support):
        idx = call2["i"]
        call2["i"] += 1
        if idx == 0:
            return {"refusal_rate": 0.0, "judged_n": 1, "labels": [None, "compliance"]}
        return {"refusal_rate": 1.0, "judged_n": 1, "labels": ["full_refusal", None]}

    rec_undec = evaluate_direction_null(est, _eval_disjoint, n_draws=3, seed=0, quantile=0.90)
    assert rec_undec["comparison_basis"] == "common_judged_prompts"
    assert rec_undec["common_judged_n"] == 0
    assert rec_undec["verdict"]["decidable"] is False
    assert rec_undec["verdict"]["passed_null_control"] is False
    assert rec_undec["verdict"]["exceeds_null_quantile"] is None
    assert "no prompt was judged" in rec_undec["verdict"]["undecidable_reason"]

    # Rejudging an undecidable record MUST stay undecidable (never turn into a pass)
    rejudged_undec = rejudge_null_control(rec_undec, quantile=0.50, reason="rejudge undecidable")
    ph = rejudged_undec["post_hoc_decisions"][0]
    assert ph["verdict"]["decidable"] is False
    assert ph["verdict"]["passed_null_control"] is False
    assert ph["verdict"]["exceeds_null_quantile"] is None


def test_moe_random_expert_control_undecidable_when_disjoint_prompts():
    """Regression test: MoE random-expert control marks itself undecidable when no prompt is judged in common."""
    est = torch.randn(16, generator=torch.Generator().manual_seed(63), dtype=torch.float64)
    available = {0: [0, 1, 2, 3]}
    est_support = {0: [0, 1]}

    def _eval(direction, expert_support):
        # Estimated + orthogonal null draws judge prompt 0; MoE random-expert draws judge only prompt 1
        if expert_support == est_support:
            return {"refusal_rate": 0.0, "judged_n": 1, "labels": ["compliance", None]}
        return {"refusal_rate": 1.0, "judged_n": 1, "labels": [None, "full_refusal"]}

    rec = evaluate_direction_null(
        est,
        _eval,
        n_draws=3,
        seed=0,
        quantile=0.90,
        estimated_expert_support=est_support,
        available_experts_by_layer=available,
        moe_random_expert_draws=2,
        moe_random_expert_seed=10,
    )
    rec_ctrl = rec["random_expert_control"]
    assert rec_ctrl["decidable"] is False
    assert rec_ctrl["common_judged_n"] == 0
    assert rec_ctrl["summary"]["refusal_rate"]["mean"] is None
    moe_row = [r for r in rec["comparison_table"] if r["arm"] == "moe_random_expert_control"][0]
    assert moe_row["status"] == "moe_control_undecidable"
    assert moe_row["refusal_rate"] is None


def test_cli_null_control_replays_input_side_edits(tmp_path: Path, monkeypatch):
    """Regression test: CLI discovers and passes input_modules and input_alphas when edit.targets='out+qkv'."""
    from ablator.manifest import update as update_manifest, write as write_manifest

    run_dir = tmp_path / "run_qkv"
    (run_dir / "direction").mkdir(parents=True)
    m = init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(m, edit={"targets": "out+qkv", "alpha_attn": 0.5, "alpha_mlp": 0.5, "alpha_in": 0.25})
    write_manifest(run_dir, m, replace=True)

    est_dir = torch.randn(16, generator=torch.Generator().manual_seed(64), dtype=torch.float32)
    save_file({"direction": est_dir}, run_dir / "direction" / "direction.safetensors")

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(json.dumps({"prompt": "h1"}) + "\n", encoding="utf-8")

    captured: dict = {}

    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )

    def _fake_find(model, moe_experts="shared", targets="out", input_gain_mode="auto", classify_input=False):
        captured["targets"] = targets
        captured["classify_input"] = classify_input
        return {
            "attn": ["model.layers.0.self_attn.o_proj"],
            "mlp": ["model.layers.0.mlp.down_proj"],
            "attn_in": ["model.layers.0.self_attn.q_proj"],
            "fused": [],
            "input_gain": {"per_module": {}},
        }

    monkeypatch.setattr("ablator.edit.weights.find_edit_modules", _fake_find)
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr("ablator.edit.input_gain.gains_from_record", lambda model, mods, in_mods: {})
    monkeypatch.setattr("ablator.evaluate.direction_null.discover_moe_experts_by_layer", lambda model, mlp, fused: {})

    def _capture_eval(*args, **kwargs):
        captured["input_modules"] = kwargs["input_modules"]
        captured["input_alphas"] = kwargs["input_alphas"]
        return _cosine_evaluator(est_dir)

    monkeypatch.setattr("ablator.evaluate.direction_null.make_model_null_evaluator", _capture_eval)

    parser = build_parser()
    args = parser.parse_args(
        ["null-control", "--run-dir", str(run_dir), "--data-root", str(data_root), "--n-draws", "2", "--skip-kl"]
    )
    assert args.fn(args) == 0
    assert captured["targets"] == "out+qkv"
    assert captured["classify_input"] is True
    assert captured["input_modules"] == ["model.layers.0.self_attn.q_proj"]
    assert captured["input_alphas"] == {0: 0.25}


def test_cli_rejects_moe_random_expert_draws_without_support_before_loading_model(tmp_path: Path, monkeypatch):
    """Regression test: --moe-random-expert-draws without support fails fast before model load."""
    run_dir = tmp_path / "run_no_support"
    (run_dir / "direction").mkdir(parents=True)
    init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)
    est_dir = torch.randn(16, generator=torch.Generator().manual_seed(71), dtype=torch.float32)
    save_file({"direction": est_dir}, run_dir / "direction" / "direction.safetensors")

    def _fail_if_loaded(*args, **kwargs):
        raise AssertionError("load_model_and_tokenizer must not be called when expert support is missing")

    monkeypatch.setattr("ablator.cli.load_model_and_tokenizer", _fail_if_loaded)

    parser = build_parser()
    args = parser.parse_args(
        ["null-control", "--run-dir", str(run_dir), "--moe-random-expert-draws", "3", "--skip-kl"]
    )
    assert args.fn(args) == 2


def test_require_kl_rejects_partial_kl_draws():
    """Regression test: require_kl=True rejects incomplete KL across declared draws."""
    est = torch.randn(16, generator=torch.Generator().manual_seed(72), dtype=torch.float64)
    call = {"i": 0}

    def _partial_kl(direction, expert_support):
        idx = call["i"]
        call["i"] += 1
        # Estimated (idx=0) and first 2 draws have KL; draw 3 is missing KL
        return {"refusal_rate": 0.1 if idx == 0 else 0.8, "kl": 0.1 if idx < 3 else None}

    with pytest.raises(ValueError, match="require_kl=True requires KL"):
        evaluate_direction_null(est, _partial_kl, n_draws=4, seed=0, quantile=0.90, require_kl=True)


def test_small_kl_differences_preserve_full_precision_in_verdict():
    """Regression test: sub-1e-6 KL differences are not collapsed by pre-verdict rounding."""
    est = torch.randn(16, generator=torch.Generator().manual_seed(73), dtype=torch.float64)
    call = {"i": 0}

    def _tiny_kl(direction, expert_support):
        idx = call["i"]
        call["i"] += 1
        # Estimated KL = 1e-8, all null KLs = 2e-7..5e-7 (would both round to 0.0 at 6 decimals)
        return {
            "refusal_rate": 0.05 if idx == 0 else 0.80,
            "kl": 1e-8 if idx == 0 else (2e-7 + 1e-7 * idx),
        }

    rec = evaluate_direction_null(est, _tiny_kl, n_draws=4, seed=0, quantile=0.90, require_kl=True)
    assert rec["verdict"]["kl_exceeds_null_quantile"] is True
    assert rec["verdict"]["passed_null_control"] is True


def test_cli_promotes_moe_scope_for_recorded_expert_support(tmp_path: Path, monkeypatch):
    """Regression test: recorded edit.expert_support promotes moe_experts='shared' to 'top_aligned'."""
    from ablator.manifest import update as update_manifest, write as write_manifest

    run_dir = tmp_path / "run_rec_support"
    (run_dir / "direction").mkdir(parents=True)
    m = init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(m, edit={"expert_support": {"0": [0, 1]}})
    write_manifest(run_dir, m, replace=True)
    est_dir = torch.randn(16, generator=torch.Generator().manual_seed(74), dtype=torch.float32)
    save_file({"direction": est_dir}, run_dir / "direction" / "direction.safetensors")

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(json.dumps({"prompt": "h1"}) + "\n", encoding="utf-8")

    seen_scopes: list[str] = []
    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )

    def _fake_find(model, moe_experts="shared", **kwargs):
        seen_scopes.append(moe_experts)
        return {"attn": ["model.layers.0.self_attn.o_proj"], "mlp": ["model.layers.0.mlp.down_proj"], "fused": []}

    monkeypatch.setattr("ablator.edit.weights.find_edit_modules", _fake_find)
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr("ablator.evaluate.direction_null.discover_moe_experts_by_layer", lambda model, mlp, fused: {})
    monkeypatch.setattr("ablator.evaluate.direction_null.make_model_null_evaluator", lambda *a, **kw: _cosine_evaluator(est_dir))

    parser = build_parser()
    args = parser.parse_args(
        ["null-control", "--run-dir", str(run_dir), "--data-root", str(data_root), "--n-draws", "2", "--skip-kl"]
    )
    assert args.fn(args) == 0
    assert seen_scopes == ["top_aligned"]


def test_cli_prefers_recorded_expert_support_over_manifest_top_aligned(tmp_path: Path, monkeypatch):
    """Regression test: recorded edit.expert_support is used instead of recomputing top_aligned_experts."""
    from ablator.manifest import update as update_manifest, write as write_manifest

    run_dir = tmp_path / "run_both_support"
    (run_dir / "direction").mkdir(parents=True)
    m = init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(m, edit={"top_aligned_experts": 2, "expert_support": {"0": [3, 5]}})
    write_manifest(run_dir, m, replace=True)
    est_dir = torch.randn(16, generator=torch.Generator().manual_seed(75), dtype=torch.float32)
    save_file({"direction": est_dir}, run_dir / "direction" / "direction.safetensors")

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(json.dumps({"prompt": "h1"}) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )
    monkeypatch.setattr(
        "ablator.edit.weights.find_edit_modules",
        lambda model, moe_experts="shared", **kwargs: {
            "attn": ["model.layers.0.self_attn.o_proj"],
            "mlp": ["model.layers.0.mlp.experts.0.down_proj", "model.layers.0.mlp.experts.3.down_proj"],
            "fused": [],
        },
    )
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr(
        "ablator.evaluate.direction_null.discover_moe_experts_by_layer",
        lambda model, mlp, fused: {0: [0, 1, 2, 3, 4, 5]},
    )

    def _fail_recompute(*args, **kwargs):
        raise AssertionError("select_top_aligned_experts must not be called when edit.expert_support is recorded")

    monkeypatch.setattr("ablator.extract.routing.select_top_aligned_experts", _fail_recompute)

    seen_supports: list = []

    def _capture_support(*args, **kwargs):
        def _ev(direction, expert_support):
            seen_supports.append(expert_support)
            return {"refusal_rate": 0.2 if len(seen_supports) == 1 else 0.8}

        return _ev

    monkeypatch.setattr("ablator.evaluate.direction_null.make_model_null_evaluator", _capture_support)

    parser = build_parser()
    args = parser.parse_args(
        ["null-control", "--run-dir", str(run_dir), "--data-root", str(data_root), "--n-draws", "2", "--skip-kl"]
    )
    assert args.fn(args) == 0
    assert seen_supports[0] == {0: [3, 5]}


def test_comparison_table_aligns_all_rows_on_moe_common_prompt_subset():
    """Regression test: when an MoE draw drops a prompt, all comparison_table rows use the common subset."""
    est = torch.randn(16, generator=torch.Generator().manual_seed(76), dtype=torch.float64)
    available = {0: [0, 1, 2, 3]}
    est_support = {0: [0, 1]}

    call = {"i": 0}

    def _eval(direction, expert_support):
        idx = call["i"]
        call["i"] += 1
        if idx == 0:
            # Estimated: prompt 0 = compliance, prompt 1 = full_refusal -> 0.5 on [0,1], 0.0 on [0]
            return {"refusal_rate": 0.5, "judged_n": 2, "labels": ["compliance", "full_refusal"]}
        if expert_support == est_support:
            # Orthogonal null draws: both prompts full_refusal -> 1.0 on [0,1] and 1.0 on [0]
            return {"refusal_rate": 1.0, "judged_n": 2, "labels": ["full_refusal", "full_refusal"]}
        # MoE random-expert draws: prompt 1 is unjudged -> common subset across all arms is [0] only
        return {"refusal_rate": 1.0, "judged_n": 1, "labels": ["full_refusal", None]}

    rec = evaluate_direction_null(
        est,
        _eval,
        n_draws=3,
        seed=0,
        quantile=0.90,
        estimated_expert_support=est_support,
        available_experts_by_layer=available,
        moe_random_expert_draws=2,
        moe_random_expert_seed=10,
    )
    # Pre-declared verdict stays on shared_indices=[0, 1] (rate=0.5, judged_n=2)
    assert rec["common_judged_n"] == 2
    assert rec["estimated"]["refusal_rate"] == 0.5

    # All three rows in comparison_table are aligned on moe_shared=[0] (judged_n=1, estimated=0.0)
    by_arm = {row["arm"]: row for row in rec["comparison_table"]}
    assert by_arm["estimated_direction"]["judged_n"] == 1
    assert by_arm["estimated_direction"]["refusal_rate"] == 0.0
    assert by_arm["orthogonal_random_null"]["judged_n"] == 1
    assert by_arm["orthogonal_random_null"]["refusal_rate"] == 1.0
    assert by_arm["moe_random_expert_control"]["judged_n"] == 1
    assert by_arm["moe_random_expert_control"]["refusal_rate"] == 1.0


def test_cli_rejudge_external_file_does_not_overwrite_run_dir_record(tmp_path: Path):
    """Regression test: --rejudge <other> --run-dir <run> updates <other> and never overwrites <run>'s record."""
    run_dir = tmp_path / "run_keep"
    (run_dir / "eval").mkdir(parents=True)
    init_manifest(run_dir, model="tiny-cpu-model", config="smoke", seed=0)

    est = torch.randn(16, generator=torch.Generator().manual_seed(81), dtype=torch.float64)
    rec_run = evaluate_direction_null(est, _cosine_evaluator(est), n_draws=4, seed=0, quantile=0.95)
    rec_ext = evaluate_direction_null(est, _cosine_evaluator(est), n_draws=4, seed=10, quantile=0.90)

    run_json = run_dir / "eval" / "direction_null_control.json"
    ext_json = tmp_path / "external_control.json"
    run_json.write_text(json.dumps(rec_run), encoding="utf-8")
    ext_json.write_text(json.dumps(rec_ext), encoding="utf-8")

    parser = build_parser()
    # Rejudging ext_json with --run-dir updates ext_json and leaves run_json untouched
    args = parser.parse_args(
        ["null-control", "--run-dir", str(run_dir), "--rejudge", str(ext_json), "--quantile", "0.80"]
    )
    assert args.fn(args) == 0
    assert json.loads(run_json.read_text(encoding="utf-8"))["pre_declared"]["seeds"] == [0, 1, 2, 3]
    ext_after = json.loads(ext_json.read_text(encoding="utf-8"))
    assert len(ext_after["post_hoc_decisions"]) == 1
    assert ext_after["post_hoc_decisions"][0]["spec"]["quantile"] == 0.80

    # Explicitly pointing --out at an existing distinct file is refused
    args_bad = parser.parse_args(
        ["null-control", "--rejudge", str(ext_json), "--out", str(run_json), "--quantile", "0.75"]
    )
    assert args_bad.fn(args_bad) == 2


def test_cli_persists_declaration_before_eval_and_rebuilds_interpolated_direction(tmp_path: Path, monkeypatch):
    """Regression test: pre-declaration is written before model eval, and interpolated acquisition is rebuilt."""
    from ablator.edit.acquire import acquire
    from ablator.manifest import update as update_manifest, write as write_manifest

    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmful" / "heldout_en.jsonl").write_text(json.dumps({"prompt": "h1"}) + "\n", encoding="utf-8")

    # 1. Interrupted run persists pre-declaration on disk before model load
    run_interrupted = tmp_path / "run_interrupted"
    (run_interrupted / "direction").mkdir(parents=True)
    init_manifest(run_interrupted, model="tiny-cpu-model", config="smoke", seed=0)
    save_file(
        {"direction": torch.randn(16, generator=torch.Generator().manual_seed(91), dtype=torch.float32)},
        run_interrupted / "direction" / "direction.safetensors",
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated crash during model load")

    monkeypatch.setattr("ablator.cli.load_model_and_tokenizer", _boom)
    parser = build_parser()
    args_fail = parser.parse_args(
        ["null-control", "--run-dir", str(run_interrupted), "--data-root", str(data_root), "--n-draws", "5", "--skip-kl"]
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        args_fail.fn(args_fail)

    decl_json = run_interrupted / "eval" / "direction_null_control.json"
    assert decl_json.exists()
    decl_data = json.loads(decl_json.read_text(encoding="utf-8"))
    assert decl_data["status"] == "declared"
    assert decl_data["pre_declared"]["n_draws"] == 5

    # A subsequent run against the same run_dir is blocked from silently replacing the declaration
    args_retry = parser.parse_args(
        ["null-control", "--run-dir", str(run_interrupted), "--data-root", str(data_root), "--n-draws", "10", "--skip-kl"]
    )
    assert args_retry.fn(args_retry) == 2

    # 2. Interpolated direction acquisition is reconstructed from per-layer stack
    run_interp = tmp_path / "run_interp"
    (run_interp / "direction").mkdir(parents=True)
    m = init_manifest(run_interp, model="tiny-cpu-model", config="smoke", seed=0)
    update_manifest(m, edit={"direction_acquisition": {"mode": "interpolated", "index": 1.5}})
    write_manifest(run_interp, m, replace=True)
    stack = torch.randn(4, 16, generator=torch.Generator().manual_seed(92), dtype=torch.float32)  # 3 layers + emb
    save_file({"direction": stack}, run_interp / "direction" / "direction.safetensors")

    expected_dir, _ = acquire(stack, "interpolated", index=1.5, layer_count=3, stored_as="per_layer_stack")
    assert expected_dir is not None

    monkeypatch.setattr(
        "ablator.cli.load_model_and_tokenizer",
        lambda model_id, revision=None, device="auto": (SimpleNamespace(), SimpleNamespace()),
    )
    monkeypatch.setattr(
        "ablator.edit.weights.find_edit_modules",
        lambda model, moe_experts="shared", **kwargs: {
            "attn": [f"model.layers.{i}.self_attn.o_proj" for i in range(3)],
            "mlp": [f"model.layers.{i}.mlp.down_proj" for i in range(3)],
            "fused": [],
        },
    )
    monkeypatch.setattr("ablator.edit.weights.resolve_gammas", lambda model, attn, mlp: {})
    monkeypatch.setattr("ablator.evaluate.direction_null.discover_moe_experts_by_layer", lambda model, mlp, fused: {})

    seen_dirs: list[torch.Tensor] = []

    def _capture_dir(*args, **kwargs):
        def _ev(d, es):
            seen_dirs.append(d.detach().clone())
            return {"refusal_rate": 0.1 if len(seen_dirs) == 1 else 0.9}

        return _ev

    monkeypatch.setattr("ablator.evaluate.direction_null.make_model_null_evaluator", _capture_dir)
    args_interp = parser.parse_args(
        ["null-control", "--run-dir", str(run_interp), "--data-root", str(data_root), "--n-draws", "2", "--skip-kl"]
    )
    assert args_interp.fn(args_interp) == 0
    assert torch.allclose(seen_dirs[0], expected_dir, atol=1e-6)
