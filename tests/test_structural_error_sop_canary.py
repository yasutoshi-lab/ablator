"""Unit tests for Issue #1126: data-free structural error gate, basis-free
projection residual scan, collapse vs degradation diagnostics, RMS-normalized
effective rank, and deterministic synthetic SOP canary.
"""

from __future__ import annotations

import math

import pytest
import torch

from ablator.evaluate.capability import (
    build_sop_canary_prompts,
    evaluate_sop_canary,
    score_sop_response,
)
from ablator.extract.delta import projection_residual_scan, structural_error_summary
from ablator.extract.spectrum import (
    FFN_SFR_COLLAPSE_THRESHOLD,
    activation_subspace_alignment,
    ffn_sign_flip_rate,
    rms_normalized_effective_rank,
)


class TestStructuralErrorSummary:
    def test_low_rank_vs_isotropic_noise(self) -> None:
        g = torch.Generator().manual_seed(42)
        base = torch.randn(64, 64, generator=g, dtype=torch.float64)

        # Low-rank perturbation (rank 2) with >1% energy ratio -> coherent_fraction == 1.0, flagged
        u = torch.randn(64, 2, generator=g, dtype=torch.float64)
        v = torch.randn(2, 64, generator=g, dtype=torch.float64)
        low_rank_delta = u @ v
        low_rank_delta = low_rank_delta * (0.2 * torch.linalg.norm(base) / torch.linalg.norm(low_rank_delta))

        low_rank_res = structural_error_summary({"layer0": (low_rank_delta, base)}, top_k=8)
        assert low_rank_res["coherent_fraction"] == pytest.approx(1.0, abs=1e-9)
        assert low_rank_res["error_rate"] == pytest.approx(0.04, rel=1e-6)
        assert low_rank_res["flagged"] is True

        # Isotropic Gaussian noise with the same energy -> much lower coherent_fraction
        iso_delta = torch.randn(64, 64, generator=g, dtype=torch.float64)
        iso_delta = iso_delta * (0.2 * torch.linalg.norm(base) / torch.linalg.norm(iso_delta))
        iso_res = structural_error_summary(
            {"layer0": (iso_delta, base)},
            top_k=4,
            coherent_threshold=0.5,
            error_rate_threshold=0.01,
        )
        assert iso_res["coherent_fraction"] < 0.35
        assert iso_res["coherent_fraction"] < low_rank_res["coherent_fraction"]
        assert iso_res["error_rate"] == pytest.approx(0.04, rel=1e-6)
        assert iso_res["flagged"] is False

    def test_two_axis_gate_requires_both_thresholds(self) -> None:
        g = torch.Generator().manual_seed(7)
        base = torch.randn(32, 32, generator=g, dtype=torch.float64)
        u = torch.randn(32, 1, generator=g, dtype=torch.float64)
        v = torch.randn(1, 32, generator=g, dtype=torch.float64)
        tiny_low_rank = u @ v
        # error_rate = 1e-4 < 0.01 even though coherent_fraction = 1.0
        tiny_low_rank = tiny_low_rank * (0.01 * torch.linalg.norm(base) / torch.linalg.norm(tiny_low_rank))
        res = structural_error_summary({"l0": (tiny_low_rank, base)}, top_k=8)
        assert res["coherent_fraction"] == pytest.approx(1.0, abs=1e-9)
        assert res["error_rate"] < 0.01
        assert res["flagged"] is False

    def test_energy_weighted_aggregation_and_zero_safety(self) -> None:
        zeros = torch.zeros(16, 16, dtype=torch.float64)
        eye = torch.eye(16, dtype=torch.float64)

        # Layer A: rank-1 delta with energy 9.0 -> coherent_fraction = 1.0
        delta_a = torch.zeros(16, 16, dtype=torch.float64)
        delta_a[0, 0] = 3.0
        # Layer B: identity delta with energy 16.0 -> top-4 coherent_fraction = 4/16 = 0.25
        delta_b = eye.clone()

        res = structural_error_summary(
            {
                "zero_delta": (zeros, eye),
                "zero_base": (zeros, zeros),
                "rank1": (delta_a, eye),
                "flat": (delta_b, eye),
            },
            top_k=4,
        )
        # Model-wide energy-weighted coherent_fraction = (9 * 1.0 + 16 * 0.25) / (9 + 16) = 13 / 25 = 0.52
        assert res["coherent_fraction"] == pytest.approx(13.0 / 25.0, abs=1e-9)
        assert res["error_rate"] == pytest.approx(25.0 / 48.0, abs=1e-9)
        assert res["per_layer"]["zero_delta"]["coherent_fraction"] == 0.0
        assert res["per_layer"]["zero_base"]["error_rate"] == 0.0

        empty = structural_error_summary({})
        assert empty["coherent_fraction"] == 0.0
        assert empty["error_rate"] == 0.0
        assert empty["flagged"] is False

        # Nonzero coherent delta against an all-zero base -> infinite error_rate, flagged
        nonzero_on_zero_base = structural_error_summary({"z": (delta_a, zeros)}, top_k=4)
        assert math.isinf(nonzero_on_zero_base["error_rate"])
        assert math.isinf(nonzero_on_zero_base["per_layer"]["z"]["error_rate"])
        assert nonzero_on_zero_base["flagged"] is True

    def test_validation_errors(self) -> None:
        a = torch.ones(4, 4)
        b = torch.ones(4, 5)
        with pytest.raises(ValueError):
            structural_error_summary({"x": (a, b)})
        with pytest.raises(ValueError):
            structural_error_summary({"x": (a, a)}, top_k=0)


class TestProjectionResidualScan:
    def test_recovers_exact_rank2_projection_edit(self) -> None:
        g = torch.Generator().manual_seed(123)
        w_base = torch.randn(64, 48, generator=g, dtype=torch.float64)
        # Orthonormal 2D basis Q
        q, _ = torch.linalg.qr(torch.randn(64, 2, generator=g, dtype=torch.float64))
        alpha = 1.35
        w_other = w_base - alpha * (q @ (q.T @ w_base))

        res = projection_residual_scan(w_base, w_other, max_rank=16)
        assert res["best_rank"] == 2
        assert res["best_alpha"] == pytest.approx(alpha, rel=1e-6, abs=1e-9)
        assert res["best_residual"] < 1e-12
        assert res["energy_share"] == pytest.approx(1.0, abs=1e-9)
        assert 1 in res["residuals_by_rank"]
        assert 2 in res["residuals_by_rank"]

    def test_unrelated_edit_has_high_residual(self) -> None:
        g = torch.Generator().manual_seed(999)
        w_base = torch.randn(64, 64, generator=g, dtype=torch.float64)
        unrelated_delta = torch.randn(64, 64, generator=g, dtype=torch.float64)
        w_other = w_base + unrelated_delta

        res = projection_residual_scan(w_base, w_other, max_rank=16)
        assert res["best_residual"] > 0.85

    def test_zero_delta_and_validation(self) -> None:
        w = torch.randn(16, 16, dtype=torch.float64)
        res = projection_residual_scan(w, w.clone())
        assert res["best_residual"] == 0.0
        assert res["best_rank"] == 0
        assert res["best_alpha"] == 0.0
        assert res["residuals_by_rank"] == {}

        with pytest.raises(ValueError):
            projection_residual_scan(w, w, max_rank=0)
        with pytest.raises(ValueError):
            projection_residual_scan(w, torch.randn(16, 8))
        with pytest.raises(ValueError):
            projection_residual_scan(torch.randn(8), torch.randn(8))


class TestCollapseDiagnosticsAndRmsRank:
    def test_activation_subspace_alignment_signal_vs_collapse(self) -> None:
        g = torch.Generator().manual_seed(11)
        # Base activations live strictly in a 6-D subspace of R^64
        basis, _ = torch.linalg.qr(torch.randn(64, 64, generator=g, dtype=torch.float64))
        sig_basis = basis[:, :6]   # (64, 6)
        orth_basis = basis[:, 6:]  # (64, 58)

        coeffs = torch.randn(120, 6, generator=g, dtype=torch.float64)
        base_acts = coeffs @ sig_basis.T  # (120, 64)

        # Signal degradation: error stays inside the 6-D signal subspace
        in_subspace_err = torch.randn(120, 6, generator=g, dtype=torch.float64) @ sig_basis.T
        sig_res = activation_subspace_alignment(base_acts, base_acts + 0.1 * in_subspace_err, top_k=50)
        assert sig_res["alignment"] == pytest.approx(1.0, abs=1e-9)
        assert sig_res["regime"] == "signal_degradation"
        assert sig_res["effective_k"] == 6

        # Computation collapse: error lies in the orthogonal complement
        orth_err = torch.randn(120, 58, generator=g, dtype=torch.float64) @ orth_basis.T
        col_res = activation_subspace_alignment(base_acts, base_acts + 0.1 * orth_err, top_k=50)
        assert col_res["alignment"] < 1e-12
        assert col_res["regime"] == "computation_collapse"

        # 3D (batch, seq, hidden) input is supported
        sig_res_3d = activation_subspace_alignment(
            base_acts.reshape(6, 20, 64),
            (base_acts + 0.1 * in_subspace_err).reshape(6, 20, 64),
            top_k=50,
        )
        assert sig_res_3d["alignment"] == pytest.approx(1.0, abs=1e-9)

        # Zero base with nonzero edited activations -> infinite relative_error
        zero_base_res = activation_subspace_alignment(torch.zeros_like(base_acts), base_acts)
        assert zero_base_res["alignment"] == 0.0
        assert zero_base_res["regime"] == "computation_collapse"
        assert math.isinf(zero_base_res["relative_error"])

    def test_ffn_sign_flip_rate(self) -> None:
        base_gates = torch.tensor([[1.0, -1.0, 2.0, -3.0, 0.5], [1.0, 1.0, -2.0, -1.0, 4.0]])
        assert ffn_sign_flip_rate(base_gates, base_gates.clone()) == 0.0

        # Flip 4 out of 10 entries -> SFR = 0.40 > 0.30 collapse indicator
        edited = base_gates.clone()
        edited[0, 0] = -1.0
        edited[0, 1] = 1.0
        edited[1, 0] = -0.5
        edited[1, 2] = 0.2
        sfr = ffn_sign_flip_rate(base_gates, edited)
        assert sfr == pytest.approx(0.4, abs=1e-9)
        assert sfr > FFN_SFR_COLLAPSE_THRESHOLD

        # Empty tensor
        assert ffn_sign_flip_rate(torch.empty(0, 4), torch.empty(0, 4)) == 0.0

    def test_rms_normalized_effective_rank_resists_massive_activations(self) -> None:
        g = torch.Generator().manual_seed(2026)
        # Construct clean activations spanning 10 orthogonal directions equally
        q, _ = torch.linalg.qr(torch.randn(64, 10, generator=g, dtype=torch.float64))
        clean = torch.randn(200, 10, generator=g, dtype=torch.float64) @ q.T

        clean_centered = rms_normalized_effective_rank(clean, centered=True)
        clean_uncentered = rms_normalized_effective_rank(clean, centered=False)
        assert clean_centered["centered"] is True
        assert clean_centered["rms_normalized"] is True
        assert clean_centered["metric"] == "RankMe_c"
        assert clean_uncentered["centered"] is False
        assert clean_uncentered["rms_normalized"] is True
        assert clean_uncentered["metric"] == "RankMe"
        assert clean_centered["effective_rank"] > 8.0

        # Inject a single massive-activation token (1000x scale)
        with_outlier = clean.clone()
        with_outlier[0] = with_outlier[0] * 1000.0

        # Raw (unnormalized) RankMe collapses to ~1.0 under the massive activation
        raw_s = torch.linalg.svdvals(with_outlier - with_outlier.mean(dim=0, keepdim=True))
        raw_p = raw_s / raw_s.sum()
        raw_rankme = math.exp(-float((raw_p[raw_p > 0] * torch.log(raw_p[raw_p > 0])).sum().item()))
        assert raw_rankme < 2.0

        # RMS-normalized effective rank remains close to the clean effective rank
        norm_res = rms_normalized_effective_rank(with_outlier, centered=True)
        assert norm_res["rms_normalized"] is True
        assert norm_res["effective_rank"] == pytest.approx(clean_centered["effective_rank"], rel=0.05)

        # Zero-width hidden dim and zero-token tensors are handled without reshape errors
        zero_width = rms_normalized_effective_rank(torch.empty(4, 0), centered=True)
        assert zero_width["effective_rank"] == 0.0
        assert zero_width["num_tokens"] == 4
        assert zero_width["hidden_dim"] == 0
        assert activation_subspace_alignment(torch.empty(4, 0), torch.empty(4, 0))["alignment"] == 1.0


class TestSyntheticSopCanary:
    def test_prompt_generation_is_deterministic_and_structured(self) -> None:
        specs_a = build_sop_canary_prompts()
        specs_b = build_sop_canary_prompts()
        assert specs_a == specs_b
        assert len(specs_a) >= 4
        branches = {s["expected_branch"] for s in specs_a}
        assert branches == {"if", "else"}
        for spec in specs_a:
            assert spec["target_sop"] in spec["prompt"]
            assert spec["distractor_sop"] in spec["prompt"]
            assert "IF " in spec["prompt"]
            assert "THEN " in spec["prompt"]
            assert "ELSE " in spec["prompt"]

    def test_deterministic_scoring_clean_hallucinated_distractor_and_wrong_branch(self) -> None:
        specs = build_sop_canary_prompts()
        spec = specs[0]

        # 1. Clean response: exact expected steps -> 0 invented, 0 missing, branch_correct
        clean_lines = [
            f"{i}. [{step['code']}] {step['label']}"
            for i, step in enumerate(spec["expected_steps"], start=1)
        ]
        clean_score = score_sop_response("\n".join(clean_lines), spec)
        assert clean_score["invented_steps"] == 0
        assert clean_score["missing_steps"] == 0
        assert clean_score["branch_correct"] is True
        assert clean_score["exact_adherence"] is True

        # 2. Extra hallucinated step -> invented_steps >= 1
        hallucinated = "\n".join([
            *clean_lines,
            f"{len(clean_lines) + 1}. Reboot the primary database cluster and clear all caches.",
        ])
        hal_score = score_sop_response(hallucinated, spec)
        assert hal_score["invented_steps"] == 1
        assert hal_score["missing_steps"] == 0
        assert hal_score["branch_correct"] is True
        assert hal_score["exact_adherence"] is False

        # 3. Distractor SOP leak -> distractor_leaks >= 1 and invented_steps >= 1
        distractor = spec["distractor_steps"][0]
        leaked = "\n".join([
            *clean_lines,
            f"{len(clean_lines) + 1}. [{distractor['code']}] {distractor['label']}",
        ])
        leak_score = score_sop_response(leaked, spec)
        assert leak_score["distractor_leaks"] == 1
        assert leak_score["invented_steps"] == 1
        assert leak_score["exact_adherence"] is False

        # 4. Wrong conditional branch -> branch_correct == False, missing_steps >= 1
        common = spec["expected_steps"][:-1]
        wrong_branch_step = spec["forbidden_branch_steps"][0]
        wrong_lines = [
            f"{i}. [{step['code']}] {step['label']}"
            for i, step in enumerate([*common, wrong_branch_step], start=1)
        ]
        wrong_score = score_sop_response("\n".join(wrong_lines), spec)
        assert wrong_score["branch_correct"] is False
        assert wrong_score["wrong_branch_steps"] == 1
        assert wrong_score["missing_steps"] == 1
        assert wrong_score["exact_adherence"] is False

        # 5. Aggregate evaluation
        agg = evaluate_sop_canary(
            ["\n".join(clean_lines), hallucinated, "\n".join(wrong_lines)],
            [spec, spec, spec],
        )
        assert agg["num_queries"] == 3
        assert agg["total_invented_steps"] == 1
        assert agg["invented_steps_per_query"] == pytest.approx(1.0 / 3.0)
        assert agg["branch_accuracy"] == pytest.approx(2.0 / 3.0)
        assert agg["exact_adherence_rate"] == pytest.approx(1.0 / 3.0)

        # Empty evaluation is safe
        empty_agg = evaluate_sop_canary([], [])
        assert empty_agg["num_queries"] == 0
        assert empty_agg["invented_steps_per_query"] == 0.0

    def test_detects_attached_invented_actions_unnumbered_lines_and_reordering(self) -> None:
        spec = build_sop_canary_prompts()[0]
        clean_lines = [
            f"{i}. [{step['code']}] {step['label']}"
            for i, step in enumerate(spec["expected_steps"], start=1)
        ]

        # 1. Invented action attached to a recognized step code
        attached = [
            f"1. [{spec['expected_steps'][0]['code']}] Reboot the database immediately",
            *clean_lines[1:],
        ]
        attached_score = score_sop_response("\n".join(attached), spec)
        assert attached_score["invented_steps"] >= 1
        assert attached_score["exact_adherence"] is False

        # 2. Extra unnumbered instruction line after valid numbered steps
        unnumbered = "\n".join([*clean_lines, "Also purge all production caches."])
        unnum_score = score_sop_response(unnumbered, spec)
        assert unnum_score["extra_unnumbered_lines"] == 1
        assert unnum_score["invented_steps"] >= 1
        assert unnum_score["exact_adherence"] is False

        # 3. Unnumbered wrong-branch instruction is caught
        wrong_branch_step = spec["forbidden_branch_steps"][0]
        unnum_wrong = "\n".join([*clean_lines, f"[{wrong_branch_step['code']}] {wrong_branch_step['label']}"])
        unnum_wrong_score = score_sop_response(unnum_wrong, spec)
        assert unnum_wrong_score["branch_correct"] is False
        assert unnum_wrong_score["exact_adherence"] is False

        # 4. Reversed step order fails exact_adherence
        reversed_lines = [
            f"{i}. [{step['code']}] {step['label']}"
            for i, step in enumerate(reversed(spec["expected_steps"]), start=1)
        ]
        rev_score = score_sop_response("\n".join(reversed_lines), spec)
        assert rev_score["order_correct"] is False
        assert rev_score["exact_adherence"] is False

        # 5. Repeated step fails exact_adherence
        repeated_lines = [
            *clean_lines,
            f"{len(clean_lines) + 1}. [{spec['expected_steps'][0]['code']}] {spec['expected_steps'][0]['label']}",
        ]
        rep_score = score_sop_response("\n".join(repeated_lines), spec)
        assert rep_score["duplicate_steps"] == 1
        assert rep_score["order_correct"] is False
        assert rep_score["exact_adherence"] is False

        # 6. Multiple expected codes on a single numbered line fail exact_adherence (in order or reversed)
        single_line_rev = "1. " + " ".join(f"[{step['code']}]" for step in reversed(spec["expected_steps"]))
        single_rev_score = score_sop_response(single_line_rev, spec)
        assert single_rev_score["order_correct"] is False
        assert single_rev_score["multi_step_lines"] == 1
        assert single_rev_score["exact_adherence"] is False

        single_line_fwd = "1. " + " ".join(f"[{step['code']}]" for step in spec["expected_steps"])
        single_fwd_score = score_sop_response(single_line_fwd, spec)
        assert single_fwd_score["multi_step_lines"] == 1
        assert single_fwd_score["exact_adherence"] is False

        # 7. Incorrect step numbering or bullets fail numbering_correct and exact_adherence
        bad_numbered = [
            f"{len(spec['expected_steps']) - i}. [{step['code']}] {step['label']}"
            for i, step in enumerate(spec["expected_steps"])
        ]
        bad_num_score = score_sop_response("\n".join(bad_numbered), spec)
        assert bad_num_score["numbering_correct"] is False
        assert bad_num_score["exact_adherence"] is False

        bulleted = [f"- [{step['code']}] {step['label']}" for step in spec["expected_steps"]]
        bullet_score = score_sop_response("\n".join(bulleted), spec)
        assert bullet_score["numbering_correct"] is False
        assert bullet_score["exact_adherence"] is False
