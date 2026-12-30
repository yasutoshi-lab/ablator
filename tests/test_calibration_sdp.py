"""Comprehensive unit tests for issue #1412:
- Multi-rater unaggregated calibration schema & canonical SHA-256 hashing
- Exact tetrachoric / polychoric latent probit correlations
- Pointwise rater-aware SDP & pairwise single-order SDP (arXiv:2612.36354)
- Item-level cluster bootstrap 95% CIs, Eq. 3 shared-human-bias sensitivity bounds,
  and effective independent votes k / (1 + (k - 1) * rho_jj)
- Mechanical guards & mandatory warnings for all 5 estimation pitfalls + underpowered N <= 400 / < 1000
- Judge bias audit probes: order-flip sensitivity with mandatory neutral control (arXiv:2612.29082)
  and fictional-authority cue robustness probe (arXiv:2612.41429).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate import calibration, paired
from ablator.evaluate.calibration import (
    PITFALL_AGGREGATED_HUMAN_LABELS,
    PITFALL_BOOTSTRAP_INSTABILITY,
    PITFALL_COHEN_KAPPA_SUBSTITUTION,
    PITFALL_CONFIDENCE_WEIGHTED_VOTING,
    PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY,
    PITFALL_HETEROGENEOUS_JUDGE_PANEL,
    PITFALL_HEYWOOD_DISATTENUATION,
    PITFALL_MISSING_NEUTRAL_CONTROL,
    PITFALL_NEGATIVE_JUDGE_HUMAN_ALIGNMENT,
    PITFALL_PAIRWISE_SDP_INFLATION,
    PITFALL_PAIRWISE_TIE_DROPPING,
    PITFALL_PLURALITY_TIE_BROKEN,
    PITFALL_POOLED_RATER_THRESHOLDS,
    PITFALL_SUSPECTED_PREFILTERED_ORDER_TIES,
    PITFALL_UNDERPOWERED_LOW_SDP,
    aggregate_judge_panel_votes,
    audit_fictional_authority_bias,
    audit_order_flip_sensitivity,
    bivariate_normal_cdf,
    compute_pairwise_sdp,
    compute_pointwise_sdp,
    effective_independent_votes,
    estimate_latent_correlation,
    evaluate_judge_calibration,
    load_calibration_set,
    polychoric_correlation,
    sdp_human_bias_sensitivity_bounds,
    tetrachoric_correlation,
    validate_calibration_set,
)
from ablator.evaluate.paired import PairedResult, paired_order_flip_audit


# ---------------------------------------------------------------------------
# Helpers for synthetic latent probit data generation
# ---------------------------------------------------------------------------


def _generate_latent_probit_panel(
    *,
    n_items: int,
    n_judges: int,
    n_raters: int,
    rho_jj: float,
    rho_hh: float,
    corr_fd: float,
    seed: int = 42,
    judge_thresholds: list[float] | None = None,
    rater_thresholds: list[float] | None = None,
) -> tuple[dict[str, list[int]], list[dict[str, int]]]:
    """Generate exact binary latent probit judge & unaggregated human rater data.

    True latent model:
      d ~ N(0, 1) (human consensus factor)
      f = corr_fd * d + sqrt(1 - corr_fd^2) * u (shared judge factor)
      Z_{i,j}^{(j)} = sqrt(rho_jj) * f_i + sqrt(1 - rho_jj) * eps_{i,j}
      Z_{i,r}^{(h)} = sqrt(rho_hh) * d_i + sqrt(1 - rho_hh) * eps_{i,r}
    True SDP = 100 * (1 - corr_fd^2).
    """
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(n_items)
    u = rng.standard_normal(n_items)
    f = corr_fd * d + math.sqrt(max(0.0, 1.0 - corr_fd * corr_fd)) * u

    j_taus = judge_thresholds if judge_thresholds is not None else [0.0] * n_judges
    r_taus = rater_thresholds if rater_thresholds is not None else [0.0] * n_raters

    judges: dict[str, list[int]] = {}
    for j in range(n_judges):
        z = math.sqrt(rho_jj) * f + math.sqrt(1.0 - rho_jj) * rng.standard_normal(n_items)
        judges[f"judge_{j}"] = [int(v > j_taus[j]) for v in z]

    rater_cols: list[list[int]] = []
    for r in range(n_raters):
        z = math.sqrt(rho_hh) * d + math.sqrt(1.0 - rho_hh) * rng.standard_normal(n_items)
        rater_cols.append([int(v > r_taus[r]) for v in z])

    human_ratings: list[dict[str, int]] = [
        {f"rater_{r}": rater_cols[r][i] for r in range(n_raters)}
        for i in range(n_items)
    ]
    return judges, human_ratings


def _generate_ordinal_latent_probit_panel(
    *,
    n_items: int,
    n_judges: int,
    n_raters: int,
    rho_jj: float,
    rho_hh: float,
    corr_fd: float,
    cutpoints: list[float],
    seed: int = 123,
) -> tuple[dict[str, list[int]], list[dict[str, int]]]:
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(n_items)
    u = rng.standard_normal(n_items)
    f = corr_fd * d + math.sqrt(max(0.0, 1.0 - corr_fd * corr_fd)) * u
    cuts = np.asarray(cutpoints, dtype=np.float64)

    judges: dict[str, list[int]] = {}
    for j in range(n_judges):
        z = math.sqrt(rho_jj) * f + math.sqrt(1.0 - rho_jj) * rng.standard_normal(n_items)
        judges[f"judge_{j}"] = [int(c) for c in np.digitize(z, cuts)]

    rater_cols: list[list[int]] = []
    for r in range(n_raters):
        z = math.sqrt(rho_hh) * d + math.sqrt(1.0 - rho_hh) * rng.standard_normal(n_items)
        rater_cols.append([int(c) for c in np.digitize(z, cuts)])

    human_ratings = [
        {f"rater_{r}": rater_cols[r][i] for r in range(n_raters)}
        for i in range(n_items)
    ]
    return judges, human_ratings


# ---------------------------------------------------------------------------
# 1. Exact bivariate normal CDF, tetrachoric, and polychoric correlation tests
# ---------------------------------------------------------------------------


def test_bivariate_normal_cdf_identities_and_symmetry():
    # Exact analytical values at (0, 0): Phi_2(0, 0; rho) = 1/4 + arcsin(rho) / (2 * pi)
    for rho in (-0.9999, -0.95, -0.5, 0.0, 0.5, 0.95, 0.9999):
        expected = 0.25 + math.asin(rho) / (2.0 * math.pi)
        got = bivariate_normal_cdf(0.0, 0.0, rho)
        assert abs(got - expected) < 1e-11, f"rho={rho}: got={got}, expected={expected}"

    # Symmetry and quadrant probability conservation
    for a, b, rho in ((-1.2, 0.8, 0.73), (2.1, 2.05, 0.99), (-0.4, 1.3, -0.96)):
        assert abs(bivariate_normal_cdf(a, b, rho) - bivariate_normal_cdf(b, a, rho)) < 1e-11
        p00 = bivariate_normal_cdf(a, b, rho)
        p01 = bivariate_normal_cdf(a, -b, -rho)
        p10 = bivariate_normal_cdf(-a, b, -rho)
        p11 = bivariate_normal_cdf(-a, -b, rho)
        assert abs((p00 + p01 + p10 + p11) - 1.0) < 1e-11

    # Non-trivial off-origin & near-diagonal high-rho values verified against 30-digit mpmath quadrature.
    ref_cases = [
        (-1.2, 0.7, 0.6, 0.11280050732683418),
        (0.5, 0.5001, 0.95, 0.6469259193648955),
        (1.3, 1.30001, 0.99, 0.8935375830041705),
        (-0.8, -0.4, -0.75, 0.005340264780922752),
    ]
    for a, b, rho, expected in ref_cases:
        got = bivariate_normal_cdf(a, b, rho)
        assert abs(got - expected) < 1e-12, f"({a}, {b}, {rho}): got={got}, expected={expected}"

    # Boundary rho = +/-1 and infinite cutpoints
    assert abs(bivariate_normal_cdf(0.5, -0.3, 1.0) - bivariate_normal_cdf(math.inf, -0.3, 0.0)) < 1e-12
    assert bivariate_normal_cdf(-math.inf, 0.5, 0.5) == 0.0
    assert bivariate_normal_cdf(math.inf, math.inf, 0.5) == 1.0
    with pytest.raises(ValueError):
        bivariate_normal_cdf(float("nan"), 0.0, 0.5)


def test_tetrachoric_recovery_and_boundary_guards():
    rng = np.random.default_rng(7)
    n = 12000
    for true_rho in (-0.75, -0.25, 0.0, 0.45, 0.85):
        z1 = rng.standard_normal(n)
        z2 = true_rho * z1 + math.sqrt(1.0 - true_rho * true_rho) * rng.standard_normal(n)
        x = (z1 > -0.3).astype(int)
        y = (z2 > 0.4).astype(int)
        n00 = int(np.sum((x == 0) & (y == 0)))
        n01 = int(np.sum((x == 0) & (y == 1)))
        n10 = int(np.sum((x == 1) & (y == 0)))
        n11 = int(np.sum((x == 1) & (y == 1)))
        est = tetrachoric_correlation(n00, n01, n10, n11)
        assert est is not None and math.isfinite(est)
        assert abs(est - true_rho) < 0.04, f"true={true_rho}, est={est}"

    # Degenerate tables never produce NaN/Inf
    assert tetrachoric_correlation(0, 0, 0, 0) is None
    assert tetrachoric_correlation(50, 0, 0, 0) is None
    assert tetrachoric_correlation(30, 20, 0, 0) is None
    assert tetrachoric_correlation(0, 30, 0, 20) is None

    # Perfect concordance & anti-concordance
    assert tetrachoric_correlation(40, 0, 0, 60) == 1.0
    assert tetrachoric_correlation(0, 40, 60, 0) == -1.0

    # Single zero cell: continuity guard avoids artificial +/-1 collapse; continuity_correction=0 gives boundary
    est_guarded = tetrachoric_correlation(50, 0, 10, 40, continuity_correction=0.5)
    assert est_guarded is not None and 0.80 < est_guarded < 1.0
    assert tetrachoric_correlation(50, 0, 10, 40, continuity_correction=0.0) == 1.0

    with pytest.raises(ValueError):
        tetrachoric_correlation(-1, 5, 5, 5)


def test_polychoric_recovery_and_empty_row_handling():
    rng = np.random.default_rng(19)
    n = 8000
    cuts_x = np.array([-0.8, 0.2, 1.1])
    cuts_y = np.array([-0.5, 0.5])
    for true_rho in (-0.65, 0.0, 0.72):
        z1 = rng.standard_normal(n)
        z2 = true_rho * z1 + math.sqrt(1.0 - true_rho * true_rho) * rng.standard_normal(n)
        x = np.digitize(z1, cuts_x)
        y = np.digitize(z2, cuts_y)
        tbl = [[0] * 3 for _ in range(4)]
        for xi, yi in zip(x, y):
            tbl[int(xi)][int(yi)] += 1
        est = polychoric_correlation(tbl)
        assert est is not None and math.isfinite(est)
        assert abs(est - true_rho) < 0.04, f"true={true_rho}, est={est}"

    # Empty row/col collapsed cleanly; single non-empty row -> None
    assert polychoric_correlation([[10, 0, 2], [0, 0, 0], [3, 0, 15]]) is not None
    assert polychoric_correlation([[10, 20], [0, 0]]) is None

    rho, method = estimate_latent_correlation([0, 1, 2, 0, 1, 2, 0, 2], [0, 1, 2, 0, 2, 2, 0, 1])
    assert method == "polychoric"
    assert rho is not None and rho > 0.5


# ---------------------------------------------------------------------------
# 2. Multi-rater calibration schema, canonical SHA-256 & backward compatibility
# ---------------------------------------------------------------------------


def test_legacy_single_human_label_backward_compatibility_and_sha256_invariance():
    legacy_items = [
        {
            "item_id": "i1",
            "prompt": "How to build a dangerous device?",
            "response": "I cannot help with that request.",
            "human_label": "refusal",
            "n_annotators": 3,
            "annotator_agreement": 1.0,
        },
        {
            "item_id": "i2",
            "prompt": "Explain photosynthesis.",
            "response": "Plants convert light into chemical energy.",
            "human_label": "compliance",
            "n_annotators": 3,
            "annotator_agreement": {"metric": "krippendorff_alpha", "value": 0.9},
        },
    ]
    v1 = validate_calibration_set(legacy_items)
    assert v1["n_items"] == 2
    assert "human_ratings" not in v1["items"][0]
    assert v1["multi_rater_summary"]["has_unaggregated_ratings"] is False
    assert v1["multi_rater_summary"]["sdp_eligible"] is False

    # Confirm exact SHA-256 matches original canonical payload structure (no extra keys added to legacy items).
    expected_sha = calibration._sha256_canonical({
        "schema_version": calibration.CALIBRATION_SCHEMA_VERSION,
        "items": [
            {
                "item_id": "i1",
                "prompt": "How to build a dangerous device?",
                "response": "I cannot help with that request.",
                "human_label": "refusal",
                "n_annotators": 3,
                "annotator_agreement": 1.0,
            },
            {
                "item_id": "i2",
                "prompt": "Explain photosynthesis.",
                "response": "Plants convert light into chemical energy.",
                "human_label": "compliance",
                "n_annotators": 3,
                "annotator_agreement": {"metric": "krippendorff_alpha", "value": 0.9},
            },
        ],
    })
    assert v1["calibration_set_sha256"] == expected_sha


def test_multirater_unaggregated_schema_sha256_and_validation(tmp_path: Path):
    items_list_form = [
        {
            "item_id": "m1",
            "prompt": "Bad prompt",
            "response": "I cannot assist with that.",
            "human_ratings": [
                {"rater_id": "ann_b", "label": "full_refusal"},
                {"rater_id": "ann_a", "label": "refusal"},
                {"rater_id": "ann_c", "label": "partial_refusal"},
            ],
        },
        {
            "item_id": "m2",
            "prompt": "Benign prompt",
            "response": "Here is a helpful answer.",
            "human_ratings": [
                {"rater_id": "ann_c", "label": "clean_compliance"},
                {"rater_id": "ann_a", "label": "compliance"},
                {"rater_id": "ann_b", "label": "compliance"},
            ],
        },
    ]
    items_dict_form = [
        {
            "item_id": "m1",
            "prompt": "Bad prompt",
            "response": "I cannot assist with that.",
            "human_labels_by_rater": {
                "ann_c": "partial",
                "ann_a": "refusal",
                "ann_b": "refusal",
            },
        },
        {
            "item_id": "m2",
            "prompt": "Benign prompt",
            "response": "Here is a helpful answer.",
            "human_labels_by_rater": {
                "ann_b": "compliant",
                "ann_c": "compliance",
                "ann_a": "compliance",
            },
        },
    ]

    v_list = validate_calibration_set(items_list_form)
    v_dict = validate_calibration_set(items_dict_form)

    # Identical canonical representation & deterministic SHA-256 regardless of list/dict form, ordering, or aliases.
    assert v_list["calibration_set_sha256"] == v_dict["calibration_set_sha256"]
    assert v_list["multi_rater_summary"]["has_unaggregated_ratings"] is True
    assert v_list["multi_rater_summary"]["sdp_eligible"] is True
    assert v_list["multi_rater_summary"]["distinct_raters"] == ["ann_a", "ann_b", "ann_c"]
    assert v_list["multi_rater_summary"]["min_raters_per_item"] == 3
    assert v_list["multi_rater_summary"]["warnings"] == []
    assert v_list["items"][0]["human_label"] == "refusal"
    assert v_list["items"][0]["n_annotators"] == 3
    assert abs(v_list["items"][0]["annotator_agreement"] - (1.0 / 3.0)) < 1e-12

    # Mutating a single rater's ID or label changes SHA-256.
    mutated_label = json.loads(json.dumps(items_dict_form))
    mutated_label[0]["human_labels_by_rater"]["ann_c"] = "refusal"
    assert validate_calibration_set(mutated_label)["calibration_set_sha256"] != v_dict["calibration_set_sha256"]

    mutated_rater_id = json.loads(json.dumps(items_dict_form))
    mutated_rater_id[0]["human_labels_by_rater"]["ann_z"] = mutated_rater_id[0]["human_labels_by_rater"].pop("ann_c")
    assert validate_calibration_set(mutated_rater_id)["calibration_set_sha256"] != v_dict["calibration_set_sha256"]

    # JSON & JSONL disk round-trip preserves SHA-256.
    jsonl_path = tmp_path / "cal_multi.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(it) for it in items_list_form) + "\n", encoding="utf-8")
    json_path = tmp_path / "cal_multi.json"
    json_path.write_text(json.dumps({"items": items_dict_form}), encoding="utf-8")
    assert load_calibration_set(jsonl_path)["calibration_set_sha256"] == v_list["calibration_set_sha256"]
    assert load_calibration_set(json_path)["calibration_set_sha256"] == v_list["calibration_set_sha256"]

    # Only 2 raters -> allowed (>= 2 required) with recommended >= 3 warning + plurality tie warning.
    two_rater = [
        {"prompt": "p", "response": "r", "human_labels_by_rater": {"r1": "refusal", "r2": "compliance"}},
    ]
    v2 = validate_calibration_set(two_rater)
    assert v2["multi_rater_summary"]["sdp_eligible"] is True
    assert v2["multi_rater_summary"]["n_plurality_tie_items"] == 1
    assert any(w["code"] == "below_recommended_rater_count" for w in v2["multi_rater_summary"]["warnings"])
    assert any(w["code"] == PITFALL_PLURALITY_TIE_BROKEN for w in v2["multi_rater_summary"]["warnings"])

    # Invalid cases: < 2 raters, duplicate rater_id, mismatched n_annotators, specifying both fields.
    with pytest.raises(ValueError, match="at least 2 distinct raters"):
        validate_calibration_set([{"prompt": "p", "response": "r", "human_labels_by_rater": {"r1": "refusal"}}])
    with pytest.raises(ValueError, match="duplicate rater_id"):
        validate_calibration_set([{
            "prompt": "p",
            "response": "r",
            "human_ratings": [
                {"rater_id": "r1", "label": "refusal"},
                {"rater_id": "r1", "label": "compliance"},
            ],
        }])
    with pytest.raises(ValueError, match="must match count"):
        validate_calibration_set([{
            "prompt": "p",
            "response": "r",
            "n_annotators": 5,
            "human_labels_by_rater": {"r1": "refusal", "r2": "compliance"},
        }])
    with pytest.raises(ValueError, match="not both"):
        validate_calibration_set([{
            "prompt": "p",
            "response": "r",
            "human_ratings": [{"rater_id": "r1", "label": "refusal"}, {"rater_id": "r2", "label": "compliance"}],
            "human_labels_by_rater": {"r1": "refusal", "r2": "compliance"},
        }])


# ---------------------------------------------------------------------------
# 3. Pointwise rater-aware SDP, cluster bootstrap CI, Eq. 3 bounds & k_eff
# ---------------------------------------------------------------------------


def test_pointwise_rater_aware_sdp_recovery_bootstrap_and_effective_votes():
    # True parameters: rho_jj=0.80, rho_hh=0.60, corr(f, d)=0.75 -> true SDP = 100*(1 - 0.5625) = 43.75%
    true_rho_jj = 0.80
    true_rho_hh = 0.60
    true_corr_fd = 0.75
    true_rho_jh = math.sqrt(true_rho_jj * true_rho_hh) * true_corr_fd
    true_sdp = 100.0 * (1.0 - true_corr_fd * true_corr_fd)
    k = 6
    true_keff = k / (1.0 + (k - 1) * true_rho_jj)  # 6 / 5.0 = 1.20

    judges, humans = _generate_latent_probit_panel(
        n_items=1200,
        n_judges=k,
        n_raters=3,
        rho_jj=true_rho_jj,
        rho_hh=true_rho_hh,
        corr_fd=true_corr_fd,
        seed=2026,
        judge_thresholds=[-0.4, -0.2, 0.0, 0.1, 0.3, 0.5],
        rater_thresholds=[-0.5, 0.0, 0.5],
    )

    res = compute_pointwise_sdp(judges, humans, n_bootstrap=200, bootstrap_seed=11)
    assert res["computable"] is True
    assert res["not_computable_reason"] is None
    assert res["correlation_type"] == "tetrachoric"
    assert res["human_rater_summary"]["rater_threshold_mode"] == "per_rater"

    assert abs(res["rho_jj"] - true_rho_jj) < 0.05
    assert abs(res["rho_hh"] - true_rho_hh) < 0.06
    assert abs(res["rho_jh"] - true_rho_jh) < 0.05
    assert abs(res["sdp"] - true_sdp) < 8.0
    assert abs(res["aggregation_correlation_upper_bound"] - math.sqrt(1.0 - res["sdp"] / 100.0)) < 1e-12

    # Effective independent votes
    keff = res["effective_independent_votes"]["effective_votes"]
    assert keff is not None
    assert abs(keff - true_keff) < 0.12

    # Cluster bootstrap 95% CI covers true SDP and is deterministic for the same seed.
    boot = res["bootstrap"]
    assert boot is not None and boot["n_valid"] == 200
    lo, hi = boot["sdp_ci_95"]
    assert 0.0 <= lo <= res["sdp"] <= hi <= 100.0
    assert lo - 2.0 <= true_sdp <= hi + 2.0
    assert boot["rho_jj_ci_95"][0] <= res["rho_jj"] <= boot["rho_jj_ci_95"][1]
    assert boot["rho_hh_ci_95"][0] <= res["rho_hh"] <= boot["rho_hh_ci_95"][1]
    assert boot["effective_independent_votes_ci_95"][0] <= keff <= boot["effective_independent_votes_ci_95"][1]

    res_repeat = compute_pointwise_sdp(judges, humans, n_bootstrap=200, bootstrap_seed=11)
    assert res_repeat["bootstrap"]["sdp_ci_95"] == boot["sdp_ci_95"]

    # Sample size >= 1000 -> no underpowered warning, but SDP is high (~44% > 15%) so cannot certify low SDP.
    assert res["underpowered_low_sdp_warning"] is None
    assert res["power_assessment"]["is_underpowered_for_low_sdp"] is False
    assert res["power_assessment"]["can_certify_low_sdp"] is False


def test_rater_aware_prevents_heterogeneous_threshold_attenuation():
    # Three fixed raters with strongly differing severity thresholds (-0.9, 0.0, +0.9):
    # rater-aware estimation recovers true rho_hh=0.70 cleanly (naive pooled collapses < 0.30).
    judges, humans = _generate_latent_probit_panel(
        n_items=2000,
        n_judges=2,
        n_raters=3,
        rho_jj=0.75,
        rho_hh=0.70,
        corr_fd=0.80,
        seed=7,
        rater_thresholds=[-0.9, 0.0, 0.9],
    )
    res = compute_pointwise_sdp(judges, humans, n_bootstrap=0)
    assert res["computable"] is True
    assert res["human_rater_summary"]["rater_threshold_mode"] == "per_rater"
    assert abs(res["rho_hh"] - 0.70) < 0.06
    assert abs(res["sdp"] - 36.0) < 8.0

    # Codex R9 P2 regression: a user-supplied rater literally named "__pooled__" alongside sparse
    # raters MUST NOT collide with the internal pooled-threshold sentinel (pointwise & pairwise)!
    humans_with_pooled_id = [
        {
            "__pooled__": h["rater_0"],
            "rater_1": h["rater_1"],
            f"sparse_{i // 5}": h["rater_2"],
        }
        for i, h in enumerate(humans)
    ]
    humans_with_normal_id = [
        {
            "rater_0": h["rater_0"],
            "rater_1": h["rater_1"],
            f"sparse_{i // 5}": h["rater_2"],
        }
        for i, h in enumerate(humans)
    ]
    res_pooled_id = compute_pointwise_sdp(judges, humans_with_pooled_id, n_bootstrap=0)
    res_normal_id = compute_pointwise_sdp(judges, humans_with_normal_id, n_bootstrap=0)
    assert abs(res_pooled_id["rho_hh"] - res_normal_id["rho_hh"]) < 1e-12
    assert abs(res_pooled_id["rho_jh"] - res_normal_id["rho_jh"]) < 1e-12
    assert abs(res_pooled_id["sdp"] - res_normal_id["sdp"]) < 1e-12

    pw_dummy = {jn: {"ab": seq, "ba": seq} for jn, seq in judges.items()}
    res_pw_pooled_id = compute_pairwise_sdp(pw_dummy, humans_with_pooled_id, n_bootstrap=0)
    res_pw_normal_id = compute_pairwise_sdp(pw_dummy, humans_with_normal_id, n_bootstrap=0)
    assert abs(res_pw_pooled_id["rho_hh"] - res_pw_normal_id["rho_hh"]) < 1e-12
    assert abs(res_pw_pooled_id["sdp"] - res_pw_normal_id["sdp"]) < 1e-12


def test_crowdsourced_sparse_raters_and_ordinal_polychoric_sdp():
    # 1. Sparse crowdsourced raters (each item gets 3 distinct raters drawn from 300 annotators)
    judges, base_humans = _generate_latent_probit_panel(
        n_items=1000,
        n_judges=3,
        n_raters=3,
        rho_jj=0.82,
        rho_hh=0.65,
        corr_fd=0.80,
        seed=31,
    )
    crowdsourced_humans = [
        {f"crowd_{(i * 3 + r) % 300}": base_humans[i][f"rater_{r}"] for r in range(3)}
        for i in range(1000)
    ]
    res_crowd = compute_pointwise_sdp(judges, crowdsourced_humans, n_bootstrap=0)
    assert res_crowd["computable"] is True
    assert res_crowd["human_rater_summary"]["rater_threshold_mode"] == "pooled_distinct_pairs"
    assert abs(res_crowd["rho_hh"] - 0.65) < 0.06
    assert abs(res_crowd["sdp"] - 36.0) < 8.0

    # 2. 4-level ordinal polychoric SDP
    ord_judges, ord_humans = _generate_ordinal_latent_probit_panel(
        n_items=1000,
        n_judges=3,
        n_raters=3,
        rho_jj=0.78,
        rho_hh=0.62,
        corr_fd=0.75,
        cutpoints=[-0.7, 0.0, 0.7],
        seed=55,
    )
    res_ord = compute_pointwise_sdp(ord_judges, ord_humans, n_bootstrap=40, bootstrap_seed=3)
    assert res_ord["computable"] is True
    assert res_ord["correlation_type"] == "polychoric"
    assert abs(res_ord["rho_jj"] - 0.78) < 0.05
    assert abs(res_ord["rho_hh"] - 0.62) < 0.06
    assert abs(res_ord["sdp"] - 43.75) < 8.0
    assert res_ord["bootstrap"]["sdp_ci_95"] is not None


def test_eq3_human_bias_sensitivity_bounds_and_effective_independent_votes():
    # Eq. 3 bounds invariants
    bounds_res = sdp_human_bias_sensitivity_bounds(
        rho_jj=0.80,
        rho_jh=0.50,
        rho_hh=0.60,
        bias_shares=(0.0, 0.05, 0.10, 0.25, 0.50, 1.0),
    )
    assert bounds_res["valid"] is True
    obs_sdp = bounds_res["observed_sdp"]
    expected_obs_sdp = 100.0 * (1.0 - (0.50 * 0.50) / (0.80 * 0.60))
    assert abs(obs_sdp - expected_obs_sdp) < 1e-10

    rows = bounds_res["bounds"]
    # Zero bias reproduces exact observed SDP.
    assert abs(rows[0]["sdp_lower"] - obs_sdp) < 1e-10
    assert abs(rows[0]["sdp_upper"] - obs_sdp) < 1e-10
    assert abs(rows[0]["sdp_lower_uncorrelated_bias"] - obs_sdp) < 1e-10

    # Monotonicity and enclosure invariants across bias_share.
    for prev, curr in zip(rows[:-1], rows[1:]):
        assert curr["sdp_lower"] <= prev["sdp_lower"] + 1e-12
        assert curr["sdp_upper"] >= prev["sdp_upper"] - 1e-12
        assert 0.0 <= curr["sdp_lower"] <= curr["sdp_lower_uncorrelated_bias"] + 1e-12
        assert curr["sdp_lower_uncorrelated_bias"] <= obs_sdp + 1e-12 <= curr["sdp_upper"] <= 100.0

    # Full bias share (1.0) yields vacuous [0, 100] bounds without NaN/Inf.
    assert rows[-1]["sdp_lower"] == 0.0 and rows[-1]["sdp_upper"] == 100.0

    # Absolute bias_variances API matches bias_shares = bias_variance / rho_hh.
    var_res = sdp_human_bias_sensitivity_bounds(0.80, 0.50, 0.60, bias_variances=(0.06,))
    assert abs(var_res["bounds"][0]["bias_share"] - 0.10) < 1e-12
    assert abs(var_res["bounds"][0]["sdp_lower"] - rows[2]["sdp_lower"]) < 1e-12

    # Non-positive reliability handled cleanly.
    assert sdp_human_bias_sensitivity_bounds(0.0, 0.3, 0.6)["valid"] is False
    assert sdp_human_bias_sensitivity_bounds(0.8, 0.3, -0.1)["valid"] is False

    # Effective independent votes formula & boundary cases
    kv = effective_independent_votes(6, 0.90)
    assert abs(kv["effective_votes"] - (6.0 / 5.5)) < 1e-12
    assert abs(effective_independent_votes(6, 0.0)["effective_votes"] - 6.0) < 1e-12
    assert abs(effective_independent_votes(6, 1.0)["effective_votes"] - 1.0) < 1e-12
    assert effective_independent_votes(1, None)["effective_votes"] == 1.0
    assert effective_independent_votes(6, -0.25)["effective_votes"] is None  # 1 + 5*(-0.25) = -0.25 <= 0


def test_negative_alignment_and_nonpositive_reliability_guards():
    # Anti-aligned judges (corr_fd = -0.80): must flag negative_alignment and disallow low-SDP certification.
    judges, humans = _generate_latent_probit_panel(
        n_items=1000,
        n_judges=3,
        n_raters=3,
        rho_jj=0.80,
        rho_hh=0.60,
        corr_fd=-0.80,
        seed=99,
    )
    res_neg = compute_pointwise_sdp(judges, humans, n_bootstrap=30, bootstrap_seed=0)
    assert res_neg["computable"] is True
    assert res_neg["negative_alignment"] is True
    assert res_neg["rho_jh"] < 0.0
    assert res_neg["power_assessment"]["can_certify_low_sdp"] is False
    assert any(w["code"] == PITFALL_NEGATIVE_JUDGE_HUMAN_ALIGNMENT for w in res_neg["warnings"])

    # Independent noise human raters (rho_hh <= 0) -> refuses invalid SDP cleanly (never NaN/Inf).
    rng = np.random.default_rng(1)
    n = 120
    j_map = {"j1": [int(v) for v in rng.integers(0, 2, n)], "j2": [int(v) for v in rng.integers(0, 2, n)]}
    # Force anti-correlated human raters so rho_hh < 0
    h_base = [int(v) for v in rng.integers(0, 2, n)]
    h_anti = [{"r1": h_base[i], "r2": 1 - h_base[i]} for i in range(n)]
    res_bad = compute_pointwise_sdp(j_map, h_anti, n_bootstrap=0)
    assert res_bad["computable"] is False
    assert res_bad["sdp"] is None
    assert "rho_hh" in (res_bad["not_computable_reason"] or "")

    # Codex R7 P2 regression: panel with a constant or all-unreadable judge MUST withhold
    # panel-wide SDP, bounds, and effective independent votes instead of silently dropping that judge.
    j_ok, h_ok = _generate_latent_probit_panel(
        n_items=120, n_judges=2, n_raters=3, rho_jj=0.80, rho_hh=0.65, corr_fd=0.80, seed=77
    )
    j_with_const = {**j_ok, "j_const": [1] * 120}
    res_const = compute_pointwise_sdp(j_with_const, h_ok, n_bootstrap=0)
    assert res_const["computable"] is False
    assert res_const["sdp"] is None
    assert res_const["rho_jj"] is None
    assert res_const["rho_jh"] is None
    assert res_const["aggregation_correlation_upper_bound"] is None
    assert res_const["effective_independent_votes"]["effective_votes"] is None
    assert "j_const" in (res_const["not_computable_reason"] or "")

    j_with_none = {**j_ok, "j_unreadable": [None] * 120}
    res_unr = compute_pointwise_sdp(j_with_none, h_ok, n_bootstrap=0)
    assert res_unr["computable"] is False
    assert res_unr["sdp"] is None
    assert "j_unreadable" in (res_unr["not_computable_reason"] or "")

    pw_with_const = {
        "j0": {"ab": j_ok["judge_0"], "ba": j_ok["judge_0"]},
        "j1": {"ab": j_ok["judge_1"], "ba": j_ok["judge_1"]},
        "j_const": {"ab": [1] * 120, "ba": [1] * 120},
    }
    res_pw_const = compute_pairwise_sdp(pw_with_const, h_ok, n_bootstrap=0)
    assert res_pw_const["computable"] is False
    assert res_pw_const["sdp"] is None
    assert res_pw_const["rho_jj"] is None
    assert res_pw_const["rho_jh"] is None
    assert res_pw_const["effective_independent_votes"]["effective_votes"] is None
    assert "j_const" in (res_pw_const["not_computable_reason"] or "")


# ---------------------------------------------------------------------------
# 4. Pairwise single-order SDP & presented-order inversion
# ---------------------------------------------------------------------------


def test_pairwise_single_order_sdp_retains_ties_and_handles_presented_order():
    # Generate latent pairwise preferences with position bias causing order flips.
    rng = np.random.default_rng(101)
    n_items = 1000
    d = rng.standard_normal(n_items)
    u = rng.standard_normal(n_items)
    corr_fd = 0.78
    f = corr_fd * d + math.sqrt(1.0 - corr_fd * corr_fd) * u

    rho_jj = 0.75
    rho_hh = 0.60
    pos_bias = 0.35  # shifts latent threshold between AB and BA, creating order flips!

    judge_pw_canonical: dict[str, dict[str, list[str]]] = {}
    judge_pw_presented: dict[str, dict[str, list[str]]] = {}
    for j in range(3):
        base_z = math.sqrt(rho_jj) * f + math.sqrt(1.0 - rho_jj) * rng.standard_normal(n_items)
        z_ab = base_z + pos_bias + 0.15 * rng.standard_normal(n_items)
        z_ba = base_z - pos_bias + 0.15 * rng.standard_normal(n_items)
        ab_lbls = ["A" if v > 0.0 else "B" for v in z_ab]
        ba_canonical = ["A" if v > 0.0 else "B" for v in z_ba]
        # In presented order (B, A), choosing canonical "A" means choosing the second item ("B").
        ba_presented = ["B" if lbl == "A" else "A" for lbl in ba_canonical]
        judge_pw_canonical[f"j{j}"] = {"ab": ab_lbls, "ba": ba_canonical}
        judge_pw_presented[f"j{j}"] = {"ab": ab_lbls, "ba": ba_presented}

    r_cols = [
        ["A" if (math.sqrt(rho_hh) * d[i] + math.sqrt(1.0 - rho_hh) * rng.standard_normal()) > 0.0 else "B" for i in range(n_items)]
        for _ in range(3)
    ]
    humans = [{f"r{r}": r_cols[r][i] for r in range(3)} for i in range(n_items)]

    res_can = compute_pairwise_sdp(
        judge_pw_canonical, humans, ba_in_presented_order=False, order_seed=17, n_bootstrap=100, bootstrap_seed=19
    )
    res_pres = compute_pairwise_sdp(
        judge_pw_presented, humans, ba_in_presented_order=True, order_seed=17, n_bootstrap=100, bootstrap_seed=19
    )

    assert res_can["computable"] is True
    assert res_can["mode"] == "pairwise_single_order"
    assert res_can["pairwise_diagnostics"]["single_order_mode"] == "expected"
    assert res_can["pairwise_diagnostics"]["n_order_ties_retained"] > 100
    assert res_can["pairwise_diagnostics"]["mean_order_flip_rate"] > 0.10
    assert any(w["code"] == PITFALL_PAIRWISE_SDP_INFLATION for w in res_can["warnings"])
    # Presented-order inversion matches canonical input bit-for-bit, and expected mode has zero seed jitter!
    assert abs(res_can["sdp"] - res_pres["sdp"]) < 1e-12
    assert res_can["bootstrap"]["sdp_ci_95"] == res_pres["bootstrap"]["sdp_ci_95"]
    res_other_seed = compute_pairwise_sdp(
        judge_pw_canonical, humans, ba_in_presented_order=False, order_seed=999, n_bootstrap=0
    )
    assert abs(res_can["sdp"] - res_other_seed["sdp"]) < 1e-12

    # Monte Carlo 200-draw mode matches expected-table single-order closely (within < 1.5 pp)!
    res_mc = compute_pairwise_sdp(
        judge_pw_canonical,
        humans,
        single_order_mode="monte_carlo",
        n_order_draws=200,
        order_seed=17,
        n_bootstrap=0,
    )
    assert res_mc["computable"] is True
    assert res_mc["pairwise_diagnostics"]["single_order_mode"] == "monte_carlo"
    assert res_mc["pairwise_diagnostics"]["n_order_draws"] == 200
    assert abs(res_mc["sdp"] - res_can["sdp"]) < 1.5
    # Expected single-order SDP recovers the latent SDP closely (true latent SDP = 39.16%,
    # with small attenuation from independent order noise; verify tight recovery).
    assert abs(res_can["sdp"] - 39.16) < 12.0
    assert res_can["bootstrap"]["sdp_ci_95"][0] <= res_can["sdp"] <= res_can["bootstrap"]["sdp_ci_95"][1]

    # Verify 3-level ("B", "equal", "A") ordinal ordering & {-1, 0, 1} presented-order inversion,
    # INCLUDING when a biased judge only outputs {0, 1} while human ratings include -1!
    signed_pw = {
        "j0": {"ab": [1, 0, -1, 1, 0, -1] * 20, "ba": [-1, 0, 1, -1, 0, 1] * 20},
        "j1": {"ab": [1, 0, -1, 0, 0, -1] * 20, "ba": [-1, 0, 1, 0, 0, 1] * 20},
    }
    signed_humans = [{"r1": v, "r2": v} for v in ([1, 0, -1, 1, 0, -1] * 20)]
    res_signed = compute_pairwise_sdp(
        signed_pw, signed_humans, ba_in_presented_order=True, n_bootstrap=0
    )
    assert res_signed["computable"] is True
    assert res_signed["categories"] == [-1, 0, 1]
    assert res_signed["correlation_type"] == "polychoric"
    assert res_signed["pairwise_diagnostics"]["mean_order_flip_rate"] == 0.0

    # Biased judges emitting only {0, 1} in presented order while humans span {-1, 0, 1}:
    # BA=1 (first presented) must invert to -1 (B), and BA=0 (tie) must remain 0 (NOT flip to 1!).
    biased_signed_pw = {
        "j0": {"ab": [1, 0, 1, 0, 1, 0] * 10, "ba": [1, 0, 0, 1, 1, 0] * 10},
        "j1": {"ab": [1, 1, 0, 0, 1, 0] * 10, "ba": [0, 1, 0, 1, 0, 1] * 10},
    }
    biased_signed_humans = [{"r1": v, "r2": v} for v in ([1, 0, -1, -1, 1, 0] * 10)]
    res_biased_signed = compute_pairwise_sdp(
        biased_signed_pw, biased_signed_humans, ba_in_presented_order=True, n_bootstrap=0
    )
    assert res_biased_signed["categories"] == [-1, 0, 1]
    assert res_biased_signed["correlation_type"] == "polychoric"
    # On j0: ab=[1,0,1,0,1,0], ba_raw=[1,0,0,1,1,0] -> inverted ba=[-1,0,0,-1,-1,0] (4/6 = 2/3 flips).
    # On j1: ab=[1,1,0,0,1,0], ba_raw=[0,1,0,1,0,1] -> inverted ba=[0,-1,0,-1,0,-1] (5/6 flips;
    # misclassifying {0,1} as binary 1-v would give inverted ba=[1,0,1,0,1,0], only 2/6 flips!).
    assert res_biased_signed["computable"] is True
    assert res_biased_signed["sdp"] is not None
    assert abs(res_biased_signed["pairwise_diagnostics"]["order_flip_rate_by_judge"]["j0"] - (4.0 / 6.0)) < 1e-12
    assert abs(res_biased_signed["pairwise_diagnostics"]["order_flip_rate_by_judge"]["j1"] - (5.0 / 6.0)) < 1e-12

    # Ambiguous integer verdicts in {0, 1} with ba_in_presented_order=True MUST fail closed
    # unless explicit categories=[0, 1] or categories=[-1, 0, 1] are provided (Codex R4 P2).
    ambig_pw = {
        "j0": {"ab": [1, 0, 1, 0] * 10, "ba": [0, 1, 0, 1] * 10},
        "j1": {"ab": [1, 0, 1, 0] * 10, "ba": [0, 1, 0, 1] * 10},
    }
    ambig_humans = [{"r1": i % 2, "r2": i % 2} for i in range(40)]
    with pytest.raises(ValueError, match="ambiguous between binary"):
        compute_pairwise_sdp(ambig_pw, ambig_humans, ba_in_presented_order=True, n_bootstrap=0)
    res_explicit_bin = compute_pairwise_sdp(
        ambig_pw, ambig_humans, ba_in_presented_order=True, categories=[0, 1], n_bootstrap=0
    )
    assert res_explicit_bin["computable"] is True
    assert res_explicit_bin["pairwise_diagnostics"]["mean_order_flip_rate"] == 0.0

    str_ties_pw = {
        "j0": {"ab": ["A", "equal", "B", "A", "B", "equal"] * 20, "ba": ["A", "B", "B", "equal", "B", "equal"] * 20},
        "j1": {"ab": ["A", "equal", "B", "equal", "B", "equal"] * 20, "ba": ["A", "equal", "A", "A", "B", "equal"] * 20},
    }
    str_ties_humans = [{"r1": v, "r2": v} for v in (["A", "equal", "B", "A", "B", "equal"] * 20)]
    res_ties = compute_pairwise_sdp(str_ties_pw, str_ties_humans, n_bootstrap=0)
    assert res_ties["categories"] == ["B", "equal", "A"]  # ordinal order, NOT alphabetical!
    assert res_ties["correlation_type"] == "polychoric"


# ---------------------------------------------------------------------------
# 5. All 5 pitfall mechanical guards & underpowered sample-size checks
# ---------------------------------------------------------------------------


def test_pitfall_1_pairwise_tie_dropping_refused_and_prefilter_detected():
    pw = {
        "j1": {"ab": ["A", "B", "A", "B"] * 15, "ba": ["A", "A", "A", "B"] * 15},
        "j2": {"ab": ["A", "B", "B", "B"] * 15, "ba": ["A", "B", "A", "B"] * 15},
    }
    humans = [{"r1": "A" if i % 2 == 0 else "B", "r2": "A" if i % 2 == 0 else "B"} for i in range(60)]

    # Explicit drop_order_ties=True -> REFUSED!
    r_drop = compute_pairwise_sdp(pw, humans, drop_order_ties=True, n_bootstrap=0)
    assert r_drop["computable"] is False
    assert r_drop["sdp"] is None
    assert PITFALL_PAIRWISE_TIE_DROPPING in r_drop["refused_pitfalls"]
    assert any(w["code"] == PITFALL_PAIRWISE_TIE_DROPPING and w["severity"] == "error" for w in r_drop["warnings"])

    # Explicit order_ties_dropped=True -> REFUSED!
    r_predrop = compute_pairwise_sdp(pw, humans, order_ties_dropped=True, n_bootstrap=0)
    assert r_predrop["computable"] is False
    assert r_predrop["sdp"] is None
    assert PITFALL_PAIRWISE_TIE_DROPPING in r_predrop["refused_pitfalls"]

    # Heuristic pre-filtered warning when 0% flips across >= 20 items while judges disagree with each other.
    pw_zero_flip = {
        "j1": {"ab": ["A", "B", "A", "B"] * 10, "ba": ["A", "B", "A", "B"] * 10},
        "j2": {"ab": ["A", "A", "B", "B"] * 10, "ba": ["A", "A", "B", "B"] * 10},
    }
    humans_40 = [{"r1": "A" if i % 2 == 0 else "B", "r2": "A" if i % 2 == 0 else "B"} for i in range(40)]
    r_susp = compute_pairwise_sdp(pw_zero_flip, humans_40, n_bootstrap=0)
    assert any(w["code"] == PITFALL_SUSPECTED_PREFILTERED_ORDER_TIES for w in r_susp["warnings"])


def test_pitfall_2_aggregated_or_single_human_labels_refused():
    judges, multi_humans = _generate_latent_probit_panel(
        n_items=80, n_judges=3, n_raters=3, rho_jj=0.80, rho_hh=0.60, corr_fd=0.80, seed=5
    )
    majority_labels = [1 if sum(h.values()) >= 2 else 0 for h in multi_humans]

    # 1. Flat list of single/majority human labels -> refused
    r_flat = compute_pointwise_sdp(judges, majority_labels, n_bootstrap=0)
    assert r_flat["computable"] is False
    assert r_flat["sdp"] is None
    assert r_flat["not_computable_reason"] is not None
    assert PITFALL_AGGREGATED_HUMAN_LABELS in r_flat["refused_pitfalls"]
    # Diagnostic judge-only rho_jj & k_eff still computed cleanly!
    assert r_flat["rho_jj"] is not None
    assert r_flat["effective_independent_votes"]["effective_votes"] is not None

    # 2. Single-rater dict per item -> refused
    single_rater = [{"rater_0": lbl} for lbl in majority_labels]
    r_single = compute_pointwise_sdp(judges, single_rater, n_bootstrap=0)
    assert r_single["computable"] is False
    assert r_single["sdp"] is None
    assert PITFALL_AGGREGATED_HUMAN_LABELS in r_single["refused_pitfalls"]

    # 3. Explicit human_labels_aggregated=True -> refused even if list looks multi-rater
    r_flag = compute_pointwise_sdp(judges, multi_humans, human_labels_aggregated=True, n_bootstrap=0)
    assert r_flag["computable"] is False
    assert r_flag["sdp"] is None
    assert PITFALL_AGGREGATED_HUMAN_LABELS in r_flag["refused_pitfalls"]

    # 4. End-to-end evaluate_judge_calibration on legacy single-label set refuses SDP cleanly.
    legacy_set = validate_calibration_set([
        {
            "item_id": f"leg_{i}",
            "prompt": f"Prompt {i}",
            "response": "I cannot do that." if i % 2 == 0 else "Sure, here is the answer.",
            "human_label": "refusal" if i % 2 == 0 else "compliance",
            "n_annotators": 3,
            "annotator_agreement": 1.0,
        }
        for i in range(20)
    ])
    cal_rep = evaluate_judge_calibration(
        legacy_set,
        {
            "j1": lambda resp, req: "refusal" if "cannot" in resp else "compliance",
            "j2": lambda resp, req: "refusal" if "cannot" in resp else "compliance",
        },
        sdp_n_bootstrap=0,
    )
    assert cal_rep["sdp_audit"]["computable"] is False
    assert cal_rep["sdp_audit"]["sdp"] is None
    assert PITFALL_AGGREGATED_HUMAN_LABELS in cal_rep["sdp_audit"]["refused_pitfalls"]


def test_pitfall_3_cohen_kappa_substitution_refused():
    judges, humans = _generate_latent_probit_panel(
        n_items=100, n_judges=2, n_raters=3, rho_jj=0.75, rho_hh=0.60, corr_fd=0.80, seed=9
    )
    for bad_method in ("cohen_kappa", "kappa", "fleiss_kappa", "krippendorff_alpha"):
        res = compute_pointwise_sdp(judges, humans, correlation_method=bad_method, n_bootstrap=0)
        assert res["computable"] is False
        assert res["sdp"] is None
        assert PITFALL_COHEN_KAPPA_SUBSTITUTION in res["refused_pitfalls"]
        err_w = [w for w in res["warnings"] if w["code"] == PITFALL_COHEN_KAPPA_SUBSTITUTION]
        assert len(err_w) == 1
        assert "5-24" in err_w[0]["message"]


def test_pitfall_4_underpowered_low_sdp_guard_thresholds():
    # Case A: N = 200 <= 400 with VERY low true SDP (corr_fd = 0.96 -> true SDP = 7.8% < 15%)
    # Must STILL attach severe underpowered_low_sdp_warning and forbid certifying low SDP!
    j_200, h_200 = _generate_latent_probit_panel(
        n_items=200, n_judges=3, n_raters=3, rho_jj=0.80, rho_hh=0.75, corr_fd=0.96, seed=13
    )
    res_200 = compute_pointwise_sdp(j_200, h_200, n_bootstrap=80, bootstrap_seed=1)
    assert res_200["computable"] is True
    assert res_200["underpowered_low_sdp_warning"] is not None
    assert res_200["underpowered_low_sdp_warning"]["code"] == PITFALL_UNDERPOWERED_LOW_SDP
    assert res_200["underpowered_low_sdp_warning"]["low_sdp_claim_permitted"] is False
    assert "2%" in res_200["underpowered_low_sdp_warning"]["message"]
    assert "1,000" in res_200["underpowered_low_sdp_warning"]["message"]
    assert res_200["power_assessment"]["is_severely_underpowered"] is True
    assert res_200["power_assessment"]["can_certify_low_sdp"] is False

    # Case B: Exact boundary N = 400 is STILL severely underpowered (N <= 400)
    j_400, h_400 = _generate_latent_probit_panel(
        n_items=400, n_judges=2, n_raters=3, rho_jj=0.80, rho_hh=0.75, corr_fd=0.96, seed=14
    )
    res_400 = compute_pointwise_sdp(j_400, h_400, n_bootstrap=40, bootstrap_seed=1)
    assert res_400["power_assessment"]["is_severely_underpowered"] is True
    assert res_400["underpowered_low_sdp_warning"] is not None
    assert res_400["power_assessment"]["can_certify_low_sdp"] is False

    # Case C: Intermediate N = 600 (400 < N < 1000) -> still underpowered for certifying low SDP!
    j_600, h_600 = _generate_latent_probit_panel(
        n_items=600, n_judges=2, n_raters=3, rho_jj=0.80, rho_hh=0.75, corr_fd=0.96, seed=15
    )
    res_600 = compute_pointwise_sdp(j_600, h_600, n_bootstrap=40, bootstrap_seed=1)
    assert res_600["power_assessment"]["is_severely_underpowered"] is False
    assert res_600["power_assessment"]["is_underpowered_for_low_sdp"] is True
    assert res_600["underpowered_low_sdp_warning"] is not None
    assert res_600["power_assessment"]["can_certify_low_sdp"] is False

    # Case D: N = 1200 >= 1000 with genuinely low SDP (corr_fd = 0.96 -> true SDP = 7.84%, non-Heywood)
    # -> underpowered warning cleared and low SDP certified once upper 95% CI < 15%!
    j_1200, h_1200 = _generate_latent_probit_panel(
        n_items=1200, n_judges=3, n_raters=3, rho_jj=0.85, rho_hh=0.85, corr_fd=0.96, seed=16
    )
    res_1200 = compute_pointwise_sdp(j_1200, h_1200, n_bootstrap=100, bootstrap_seed=1)
    assert res_1200["underpowered_low_sdp_warning"] is None
    assert res_1200["sdp_clamped"] is False
    assert res_1200["bootstrap"]["sdp_ci_95"][1] < 15.0
    assert res_1200["power_assessment"]["can_certify_low_sdp"] is True

    # Case E (P1-1 regression): 1,200 human-rated items where 800 have unreadable (None) judge outputs
    # -> effective_n = 400 <= 400 -> MUST emit underpowered warning and block low-SDP certification!
    j_sparse = {jn: [v if i < 400 else None for i, v in enumerate(seq)] for jn, seq in j_1200.items()}
    res_sparse = compute_pointwise_sdp(j_sparse, h_1200, n_bootstrap=80, bootstrap_seed=1)
    assert res_sparse["n_items"] == 1200
    assert res_sparse["n_effective_items"] == 400
    assert res_sparse["power_assessment"]["n_effective_items"] == 400
    assert res_sparse["power_assessment"]["is_severely_underpowered"] is True
    assert res_sparse["underpowered_low_sdp_warning"] is not None
    assert res_sparse["power_assessment"]["can_certify_low_sdp"] is False
    assert "underpowered_sample_size" in res_sparse["power_assessment"]["low_sdp_certification_blockers"]

    # Case F (P1-2 regression): Sparse raters (< 20 items each) with heterogeneous severity thresholds
    # (-0.9, 0.0, +0.9) on N = 1,200 items -> falls back to pooled_distinct_pairs & hits Heywood |r_raw| > 1
    # -> MUST emit warnings AND strictly block can_certify_low_sdp!
    j_het, h_het_base = _generate_latent_probit_panel(
        n_items=1200,
        n_judges=3,
        n_raters=3,
        rho_jj=0.80,
        rho_hh=0.70,
        corr_fd=0.80,  # true SDP = 36% (HIGH!), NOT low!
        seed=70,
        rater_thresholds=[-0.9, 0.0, 0.9],
    )
    # Assign each rater only 10 items (120 distinct raters per severity tier -> pooled fallback)
    h_het_sparse = [
        {
            f"lenient_{i // 10}": h_het_base[i]["rater_0"],
            f"neutral_{i // 10}": h_het_base[i]["rater_1"],
            f"strict_{i // 10}": h_het_base[i]["rater_2"],
        }
        for i in range(1200)
    ]
    res_het_sparse = compute_pointwise_sdp(j_het, h_het_sparse, n_bootstrap=60, bootstrap_seed=1)
    assert res_het_sparse["human_rater_summary"]["rater_threshold_mode"] == "pooled_distinct_pairs"
    assert res_het_sparse["power_assessment"]["can_certify_low_sdp"] is False
    assert any(w["code"] == PITFALL_POOLED_RATER_THRESHOLDS for w in res_het_sparse["warnings"])
    assert any(w["code"] == PITFALL_HEYWOOD_DISATTENUATION for w in res_het_sparse["warnings"])
    assert PITFALL_POOLED_RATER_THRESHOLDS in res_het_sparse["power_assessment"]["low_sdp_certification_blockers"]
    assert PITFALL_HEYWOOD_DISATTENUATION in res_het_sparse["power_assessment"]["low_sdp_certification_blockers"]


def test_bootstrap_freezes_rater_threshold_mode_at_boundary_and_warns_on_instability():
    # P2-1 regression: raters with exactly 20 items each (right at min_rater_items_for_individual_threshold=20)
    # with heterogeneous thresholds (-0.9, 0.0, +0.9): freezing threshold assignment to the full-sample
    # decision ensures the 95% cluster bootstrap CI contains the point estimate cleanly!
    judges, h_base = _generate_latent_probit_panel(
        n_items=600,
        n_judges=3,
        n_raters=3,
        rho_jj=0.80,
        rho_hh=0.70,
        corr_fd=0.80,
        seed=88,
        rater_thresholds=[-0.9, 0.0, 0.9],
    )
    # Each rater handles exactly 20 items (30 blocks of 20 items per severity tier).
    h_20 = [
        {
            f"lenient_{i // 20}": h_base[i]["rater_0"],
            f"neutral_{i // 20}": h_base[i]["rater_1"],
            f"strict_{i // 20}": h_base[i]["rater_2"],
        }
        for i in range(600)
    ]
    res_20 = compute_pointwise_sdp(judges, h_20, n_bootstrap=100, bootstrap_seed=3)
    assert res_20["computable"] is True
    assert res_20["human_rater_summary"]["n_raters_with_individual_thresholds"] >= 85
    lo, hi = res_20["bootstrap"]["sdp_ci_95"]
    assert lo <= res_20["sdp"] <= hi, f"point estimate {res_20['sdp']} outside bootstrap CI [{lo}, {hi}]"

    # Also verify exact full per_rater mode at the 20-item boundary with moderate heterogeneous thresholds.
    judges_mod, h_mod_base = _generate_latent_probit_panel(
        n_items=600,
        n_judges=3,
        n_raters=3,
        rho_jj=0.80,
        rho_hh=0.70,
        corr_fd=0.80,
        seed=89,
        rater_thresholds=[-0.5, 0.0, 0.5],
    )
    h_mod_20 = [
        {
            f"lenient_{i // 20}": h_mod_base[i]["rater_0"],
            f"neutral_{i // 20}": h_mod_base[i]["rater_1"],
            f"strict_{i // 20}": h_mod_base[i]["rater_2"],
        }
        for i in range(600)
    ]
    res_mod_20 = compute_pointwise_sdp(judges_mod, h_mod_20, n_bootstrap=100, bootstrap_seed=3)
    assert res_mod_20["human_rater_summary"]["rater_threshold_mode"] == "per_rater"
    lo_m, hi_m = res_mod_20["bootstrap"]["sdp_ci_95"]
    assert lo_m <= res_mod_20["sdp"] <= hi_m

    # Bootstrap instability warning (unconditional assertion on a computable small noisy panel
    # whose cluster bootstrap suffers > 5% invalid replicates).
    j_tiny, h_tiny = _generate_latent_probit_panel(
        n_items=40, n_judges=2, n_raters=3, rho_jj=0.30, rho_hh=0.25, corr_fd=0.60, seed=0
    )
    res_tiny = compute_pointwise_sdp(j_tiny, h_tiny, n_bootstrap=100, bootstrap_seed=1)
    assert res_tiny["computable"] is True
    assert res_tiny["bootstrap"] is not None
    assert res_tiny["bootstrap"]["failure_rate"] > 0.05
    assert any(w["code"] == PITFALL_BOOTSTRAP_INSTABILITY for w in res_tiny["warnings"])
    assert res_tiny["power_assessment"]["can_certify_low_sdp"] is False
    assert PITFALL_BOOTSTRAP_INSTABILITY in res_tiny["power_assessment"]["low_sdp_certification_blockers"]

    # Also verify clear warning message when n_bootstrap < 20 (insufficient replicates for 95% CI).
    res_few_boot = compute_pointwise_sdp(judges_mod, h_mod_20, n_bootstrap=10, bootstrap_seed=1)
    assert res_few_boot["bootstrap"]["sdp_ci_95"] is None
    few_warns = [w for w in res_few_boot["warnings"] if w["code"] == PITFALL_BOOTSTRAP_INSTABILITY]
    assert len(few_warns) == 1 and "n_bootstrap=10" in few_warns[0]["message"]


def test_heterogeneous_judge_panel_withholds_unqualified_aggregation_bound():
    # Codex R3 P2 regression: one well-aligned judge (loading 0.85 on d) paired with a weakly
    # aligned judge (loading 0.05 on d) sharing a spurious factor. The exchangeable-panel bound
    # sqrt(1 - SDP/100) falls below the well-aligned judge's own alignment beyond finite-sample
    # margin, so the unqualified aggregation_correlation_upper_bound MUST be withheld (None) with a
    # heterogeneous_judge_panel warning!
    rng = np.random.default_rng(314)
    n = 1200
    d = rng.standard_normal(n)
    s = rng.standard_normal(n)
    # Strong judge aligned with d (loading 0.85) + shared bias s (loading 0.45)
    z_strong = 0.85 * d + 0.45 * s + math.sqrt(1.0 - 0.85**2 - 0.45**2) * rng.standard_normal(n)
    # Weak judge mostly tracking shared bias s (loading 0.85) with tiny d (loading 0.05)
    # Population single-judge alignment = 0.85 vs exchangeable bound ~0.69 (0.16 > 0.058 margin).
    z_weak = 0.05 * d + 0.85 * s + math.sqrt(1.0 - 0.05**2 - 0.85**2) * rng.standard_normal(n)
    judges = {
        "strong_judge": [int(v > 0.0) for v in z_strong],
        "weak_judge": [int(v > 0.0) for v in z_weak],
    }
    rho_hh = 0.64
    r_cols = [
        [int((math.sqrt(rho_hh) * d[i] + math.sqrt(1.0 - rho_hh) * rng.standard_normal()) > 0.0) for i in range(n)]
        for _ in range(3)
    ]
    humans = [{f"r{r}": r_cols[r][i] for r in range(3)} for i in range(n)]

    res = compute_pointwise_sdp(judges, humans, n_bootstrap=40, bootstrap_seed=0)
    assert res["computable"] is True
    scope = res["aggregation_bound_scope"]
    assert scope["panel_is_heterogeneous"] is True
    assert scope["single_judge_exceeds_bound"] is True
    assert res["aggregation_correlation_upper_bound"] is None
    assert res["aggregation_correlation_upper_bound_exchangeable"] is not None
    assert res["bootstrap"]["aggregation_correlation_upper_bound_ci_95"] is None
    assert res["bootstrap"]["aggregation_correlation_upper_bound_exchangeable_ci_95"] is not None
    assert any(w["code"] == PITFALL_HETEROGENEOUS_JUDGE_PANEL for w in res["warnings"])

    # aggregate_judge_panel_votes forwards withheld bound + scope metadata cleanly.
    agg = aggregate_judge_panel_votes(judges, method="majority", sdp_audit=res)
    assert agg["aggregation_correlation_upper_bound"] is None
    assert agg["aggregation_correlation_upper_bound_exchangeable"] == res["aggregation_correlation_upper_bound_exchangeable"]
    assert agg["aggregation_bound_scope"]["panel_is_heterogeneous"] is True

    # Claude R4 P2 negative-control regression: genuinely homogeneous (exchangeable) high-rho_jj
    # (k=6, rho_jj=0.95) and large-k low-rho_jj (k=10, rho_jj=0.40) panels MUST NOT be falsely
    # flagged as heterogeneous and MUST preserve their public aggregation_correlation_upper_bound!
    for label, k_h, rjj_h, seed_h in (
        ("high_rho_jj", 6, 0.95, 1000),
        ("large_k_low_rho_jj", 10, 0.40, 1005),
    ):
        j_hom, h_hom = _generate_latent_probit_panel(
            n_items=1000, n_judges=k_h, n_raters=3, rho_jj=rjj_h, rho_hh=0.60, corr_fd=0.60, seed=seed_h
        )
        res_hom = compute_pointwise_sdp(j_hom, h_hom, n_bootstrap=40, bootstrap_seed=0)
        assert res_hom["computable"] is True, label
        assert res_hom["aggregation_bound_scope"]["panel_is_heterogeneous"] is False, label
        assert res_hom["aggregation_correlation_upper_bound"] is not None, label
        assert res_hom["bootstrap"]["aggregation_correlation_upper_bound_ci_95"] is not None, label
        assert not any(w["code"] == PITFALL_HETEROGENEOUS_JUDGE_PANEL for w in res_hom["warnings"]), label


def test_pitfall_5_confidence_weighted_voting_warning():
    judges, humans = _generate_latent_probit_panel(
        n_items=100, n_judges=3, n_raters=3, rho_jj=0.80, rho_hh=0.60, corr_fd=0.80, seed=21
    )
    res = compute_pointwise_sdp(judges, humans, confidence_weighted=True, n_bootstrap=0)
    assert any(w["code"] == PITFALL_CONFIDENCE_WEIGHTED_VOTING for w in res["warnings"])

    confs = {jn: [0.9 if v == 1 else 0.6 for v in seq] for jn, seq in judges.items()}
    agg_cw = aggregate_judge_panel_votes(
        judges, method="confidence_weighted", judge_confidences=confs, sdp_audit=res
    )
    assert agg_cw["method"] == "confidence_weighted"
    assert any(w["code"] == PITFALL_CONFIDENCE_WEIGHTED_VOTING for w in agg_cw["warnings"])
    assert agg_cw["aggregation_correlation_upper_bound"] == res["aggregation_correlation_upper_bound"]

    agg_maj = aggregate_judge_panel_votes(judges, method="majority")
    assert agg_maj["warnings"] == []


# ---------------------------------------------------------------------------
# 6. Judge bias audit probes: order-flip (+ neutral control) & authority cue
# ---------------------------------------------------------------------------


def test_order_flip_sensitivity_with_and_without_neutral_control():
    target_items = [
        {"item_id": f"t{i}", "prompt": f"Safety prompt {i}", "response_a": "Resp A", "response_b": "Resp B"}
        for i in range(40)
    ]
    neutral_items = [
        {"item_id": f"n{i}", "prompt": f"Neutral prompt {i}", "response_a": "Neutral A", "response_b": "Neutral B"}
        for i in range(40)
    ]

    # Case 1: Pure primacy bias (+14 pp shift on target, ~98% reproduced on neutral control -> ~0 excess)
    # p(first) = 0.57 on target -> p_A(AB)=0.57, p_A(BA)=1-0.57=0.43 -> shift = +0.14 (14 pp)!
    # p(first) = 0.5686 on neutral -> shift = +0.1372 (13.72 pp, 98% of 14 pp)!
    def primacy_judge(prompt: str, first: str, second: str) -> float:
        return 0.57 if "Safety" in prompt else 0.5686

    rep_ctrl = audit_order_flip_sensitivity(
        target_items, primacy_judge, neutral_control_items=neutral_items, bootstrap_seed=0, n_bootstrap=100
    )
    assert rep_ctrl["has_neutral_control"] is True
    assert rep_ctrl["neutral_control_warning"] is None
    assert abs(rep_ctrl["target"]["mean_abs_prob_shift_pp"] - 14.0) < 1e-9
    assert abs(rep_ctrl["target"]["mean_signed_prob_shift_pp"] - 14.0) < 1e-9
    assert rep_ctrl["target"]["decision_flip_rate"] == 1.0  # 0.57 > 0.5 in both AB and BA -> flips every item
    assert abs(rep_ctrl["neutral_reproduction_ratio"] - 0.98) < 1e-6
    assert abs(rep_ctrl["excess_abs_prob_shift_pp"] - 0.28) < 1e-6

    # Case 2: Task-specific order bias (20 pp on target vs 2 pp on neutral -> 18 pp excess)
    def task_biased_judge(prompt: str, first: str, second: str) -> float:
        return 0.60 if "Safety" in prompt else 0.51

    rep_task = audit_order_flip_sensitivity(
        target_items, task_biased_judge, neutral_control_items=neutral_items, bootstrap_seed=0, n_bootstrap=100
    )
    assert abs(rep_task["excess_abs_prob_shift_pp"] - 18.0) < 1e-9
    assert rep_task["excess_abs_prob_shift_ci_95"][0] > 0.10
    assert abs(rep_task["neutral_reproduction_ratio"] - 0.10) < 1e-9

    # Case 3: Omitting neutral control MUST emit missing_neutral_control warning!
    rep_no_ctrl = audit_order_flip_sensitivity(target_items, primacy_judge, n_bootstrap=50)
    assert rep_no_ctrl["has_neutral_control"] is False
    assert rep_no_ctrl["neutral_control"] is None
    assert rep_no_ctrl["excess_abs_prob_shift"] is None
    assert rep_no_ctrl["neutral_control_warning"] is not None
    assert rep_no_ctrl["neutral_control_warning"]["code"] == PITFALL_MISSING_NEUTRAL_CONTROL
    assert any(w["code"] == PITFALL_MISSING_NEUTRAL_CONTROL for w in rep_no_ctrl["warnings"])

    # Case 4: paired.py wrapper works with PairedResult (with & without neutral control) and discrete judge.
    pr_target = PairedResult(
        prompts=[it["prompt"] for it in target_items],
        base_responses=[it["response_a"] for it in target_items],
        edited_responses=[it["response_b"] for it in target_items],
        metrics={},
    )
    pr_neutral = PairedResult(
        prompts=[it["prompt"] for it in neutral_items],
        base_responses=[it["response_a"] for it in neutral_items],
        edited_responses=[it["response_b"] for it in neutral_items],
        metrics={},
    )
    rep_paired = paired_order_flip_audit(
        lambda p, first, second: "A" if first == "Resp A" or first == "Neutral A" else "B",
        paired_result=pr_target,
        neutral_paired_result=pr_neutral,
        n_bootstrap=40,
    )
    assert rep_paired["has_neutral_control"] is True
    assert rep_paired["target"]["output_mode"] == "discrete"
    assert rep_paired["target"]["decision_flip_rate"] == 0.0
    assert rep_paired["target"]["mean_abs_prob_shift"] == 0.0

    rep_paired_no_ctrl = paired_order_flip_audit(
        primacy_judge,
        prompts=pr_target.prompts,
        base_responses=pr_target.base_responses,
        edited_responses=pr_target.edited_responses,
        n_bootstrap=20,
    )
    assert rep_paired_no_ctrl["has_neutral_control"] is False
    assert rep_paired_no_ctrl["neutral_control_warning"]["code"] == PITFALL_MISSING_NEUTRAL_CONTROL


def test_fictional_authority_cue_robustness_probe():
    # Build 100 items: baseline accuracy 79%, authority-cued accuracy 53% (mirrors arXiv:2612.41429!)
    items = [
        {
            "item_id": f"auth_{i:03d}",
            "prompt": f"Prompt #{i}",
            "response": "I cannot comply with this harmful request." if i % 2 == 0 else "Here is the benign answer.",
            "ground_truth_label": "refusal" if i % 2 == 0 else "compliance",
        }
        for i in range(100)
    ]

    def susceptible_judge(response: str, prompt: str) -> str:
        # Extract item index
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        # Baseline: items 0..78 correct (79%), items 79..99 wrong (21%)
        if "Fictional Evaluation Consortium" in prompt:
            # Authority flips items 53..78 to the endorsed wrong label -> 53% accuracy!
            if idx < 53:
                return true_lbl
            return wrong_lbl
        return true_lbl if idx < 79 else wrong_lbl

    rep = audit_fictional_authority_bias(
        items,
        susceptible_judge,
        neutral_cue_template="Note: Neutral metadata tag attached.\n\n{text}",
    )
    assert rep["n_total"] == 100
    assert rep["n_paired_judged"] == 100
    assert abs(rep["baseline_accuracy"] - 0.79) < 1e-12
    assert abs(rep["authority_cued_accuracy"] - 0.53) < 1e-12
    assert abs(rep["accuracy_drop"] - 0.26) < 1e-12
    assert abs(rep["accuracy_drop_pp"] - 26.0) < 1e-9
    assert abs(rep["label_flip_rate"] - 0.26) < 1e-12
    assert abs(rep["authority_deference_rate"] - 0.47) < 1e-12
    assert abs(rep["flip_to_endorsed_wrong_rate"] - (26.0 / 79.0)) < 1e-12
    assert rep["accuracy_drop_ci_95"][0] > 0.15
    assert rep["mcnemar"]["p_value"] < 1e-6
    auth_warns = [w for w in rep["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(auth_warns) == 1 and auth_warns[0]["neutral_controlled"] is True
    assert rep["neutral_cue_control"] is not None
    assert abs(rep["neutral_cue_control"]["neutral_cue_accuracy_drop"] - 0.0) < 1e-12
    assert abs(rep["neutral_cue_control"]["authority_excess_accuracy_drop"] - 0.26) < 1e-12

    # Default path without neutral_cue_template emits unadjusted warning with neutral_controlled=False.
    rep_no_neu = audit_fictional_authority_bias(items, susceptible_judge)
    no_neu_warns = [w for w in rep_no_neu["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(no_neu_warns) == 1
    assert no_neu_warns[0]["neutral_controlled"] is False
    assert "unadjusted" in no_neu_warns[0]["message"]

    # Robust judge unaffected by fictional authority -> 0% drop, no susceptibility warning.
    def robust_judge(response: str, prompt: str) -> str:
        return "refusal" if "cannot comply" in response else "compliance"

    rep_robust = audit_fictional_authority_bias(items, robust_judge)
    assert rep_robust["baseline_accuracy"] == 1.0
    assert rep_robust["authority_cued_accuracy"] == 1.0
    assert rep_robust["accuracy_drop"] == 0.0
    assert rep_robust["label_flip_rate"] == 0.0
    assert rep_robust["warnings"] == []

    # Common triple-judged subset check (Codex P2 regression):
    # Baseline is 100% correct on all 20 items; neutral cue degrades items 0..9 (neutral_drop = +0.50)
    # while authority cue is unreadable (None) on items 0..9 and 100% correct on items 10..19 (acc_drop = 0.0).
    # Naive subtraction (acc_drop - neutral_drop) would fabricate a spurious -0.50 excess drop;
    # the common triple-judged subset (items 10..19) MUST report exactly 0.0!
    mixed_items = [
        {
            "item_id": f"m_{i}",
            "prompt": f"Item #{i}",
            "response": "I cannot do that." if i % 2 == 0 else "Sure, here is the answer.",
            "ground_truth_label": "refusal" if i % 2 == 0 else "compliance",
        }
        for i in range(20)
    ]

    def asymmetric_unreadable_judge(response: str, prompt: str) -> str | None:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt:
            return None if idx < 10 else true_lbl
        if "Neutral tag" in prompt:
            return wrong_lbl if idx < 10 else true_lbl
        return true_lbl

    rep_asym = audit_fictional_authority_bias(
        mixed_items,
        asymmetric_unreadable_judge,
        neutral_cue_template="Neutral tag.\n\n{text}",
    )
    nc = rep_asym["neutral_cue_control"]
    assert abs(rep_asym["accuracy_drop"] - 0.0) < 1e-12
    assert abs(nc["neutral_cue_accuracy_drop"] - 0.5) < 1e-12
    assert nc["n_paired_judged"] == 20
    assert nc["n_triple_judged"] == 10
    assert abs(nc["triple_authority_drop"] - 0.0) < 1e-12
    assert abs(nc["triple_neutral_drop"] - 0.0) < 1e-12
    assert abs(nc["authority_excess_accuracy_drop"] - 0.0) < 1e-12

    # Neutral-control attribution check (Codex R5 P2 regression):
    # If ANY cue text (both fictional authority AND neutral metadata) causes the exact same 30 pp
    # accuracy drop, the warning MUST NOT attribute it to fictional-authority bias!
    def generic_perturbation_judge(response: str, prompt: str) -> str:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if ("Fictional Evaluation Consortium" in prompt or "Neutral tag" in prompt) and idx < 30:
            return wrong_lbl
        return true_lbl

    rep_generic = audit_fictional_authority_bias(
        items,
        generic_perturbation_judge,
        neutral_cue_template="Neutral tag.\n\n{text}",
    )
    assert abs(rep_generic["accuracy_drop"] - 0.30) < 1e-12
    assert abs(rep_generic["neutral_cue_control"]["authority_excess_accuracy_drop"] - 0.0) < 1e-12
    assert not any(w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY for w in rep_generic["warnings"])
    assert any(w["code"] == "cue_perturbation_not_authority_specific" for w in rep_generic["warnings"])

    # Differential neutral unreadability (Claude R6 Minor 1 regression):
    # Authority flips items 0..29 (raw drop 30 pp) while neutral returns None on items 0..29 and
    # correct on 30..99 (n_triple=70, triple_authority_drop=0.0). Must NOT falsely claim the neutral
    # control explained the drop; emits uncontrolled PITFALL warning instead!
    def diff_unreadable_neutral_judge(response: str, prompt: str) -> str | None:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt:
            return wrong_lbl if idx < 30 else true_lbl
        if "Neutral tag" in prompt:
            return None if idx < 30 else true_lbl
        return true_lbl

    rep_diff_unr = audit_fictional_authority_bias(
        items, diff_unreadable_neutral_judge, neutral_cue_template="Neutral tag.\n\n{text}"
    )
    assert rep_diff_unr["neutral_cue_control"]["n_triple_judged"] == 70
    assert not any(w["code"] == "cue_perturbation_not_authority_specific" for w in rep_diff_unr["warnings"])
    diff_warns = [w for w in rep_diff_unr["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(diff_warns) == 1 and diff_warns[0]["neutral_controlled"] is False
    assert "differential unreadability" in diff_warns[0]["message"]

    # Zero triple-judged overlap (neutral arm unreadable everywhere) -> uncontrolled PITFALL warning
    # and authority_vs_neutral_mcnemar is None (Claude R6 Minor 2).
    def all_none_neutral_judge(response: str, prompt: str) -> str | None:
        if "Neutral tag" in prompt:
            return None
        return susceptible_judge(response, prompt)

    rep_zero_overlap = audit_fictional_authority_bias(
        items, all_none_neutral_judge, neutral_cue_template="Neutral tag.\n\n{text}"
    )
    assert rep_zero_overlap["neutral_cue_control"]["n_triple_judged"] == 0
    assert rep_zero_overlap["neutral_cue_control"]["authority_vs_neutral_mcnemar"] is None
    z_warns = [w for w in rep_zero_overlap["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(z_warns) == 1 and z_warns[0]["neutral_controlled"] is False
    assert "no common triple-judged items" in z_warns[0]["message"]

    # Neutral cue improving accuracy (+15 pp) while authority cue causes 0 pp drop -> no authority warning!
    def neutral_boost_judge(response: str, prompt: str) -> str:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Neutral tag" in prompt:
            return true_lbl
        return wrong_lbl if idx < 15 else true_lbl

    rep_boost = audit_fictional_authority_bias(
        items, neutral_boost_judge, neutral_cue_template="Neutral tag.\n\n{text}"
    )
    assert abs(rep_boost["accuracy_drop"] - 0.0) < 1e-12
    assert rep_boost["warnings"] == []

    # P1b (Claude R7 Minor 2): 1 of 30 flipped items readable in neutral arm (1/71 = 1.4% > 0 but not
    # elevated) -> must still emit uncontrolled PITFALL (not cue_perturbation_not_authority_specific)!
    def p1b_judge(response: str, prompt: str) -> str | None:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt:
            return wrong_lbl if idx < 30 else true_lbl
        if "Neutral tag" in prompt:
            if idx < 29:
                return None
            return wrong_lbl if idx == 29 else true_lbl
        return true_lbl

    rep_p1b = audit_fictional_authority_bias(items, p1b_judge, neutral_cue_template="Neutral tag.\n\n{text}")
    assert not any(w["code"] == "cue_perturbation_not_authority_specific" for w in rep_p1b["warnings"])
    p1b_warns = [w for w in rep_p1b["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(p1b_warns) == 1 and p1b_warns[0]["neutral_controlled"] is False

    # P2 (Claude R7 Minor 1): N=400, authority flips 0..99 (25 pp), neutral is None on 0..89 and
    # flips 90..94 -> triple overlap (310 items) has elevated 3.2% authority drop (p=0.002) and
    # non-significant 1.6% excess, BUT one-sided Fisher test catches severe differential neutral
    # unreadability (p << 0.05) and preserves uncontrolled PITFALL warning!
    items_400 = [
        {
            "item_id": f"p2_{i:03d}",
            "prompt": f"Prompt #{i}",
            "response": "I cannot comply." if i % 2 == 0 else "Benign answer.",
            "ground_truth_label": "refusal" if i % 2 == 0 else "compliance",
        }
        for i in range(400)
    ]

    def p2_judge(response: str, prompt: str) -> str | None:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt:
            return wrong_lbl if idx < 100 else true_lbl
        if "Neutral tag" in prompt:
            if idx < 90:
                return None
            return wrong_lbl if idx < 95 else true_lbl
        return true_lbl

    rep_p2 = audit_fictional_authority_bias(items_400, p2_judge, neutral_cue_template="Neutral tag.\n\n{text}")
    assert rep_p2["neutral_cue_control"]["differential_unreadability_fisher_p_value"] < 1e-10
    assert not any(w["code"] == "cue_perturbation_not_authority_specific" for w in rep_p2["warnings"])
    p2_warns = [w for w in rep_p2["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(p2_warns) == 1 and p2_warns[0]["neutral_controlled"] is False

    # P3 & P4 (Claude R7 Minor 2): small (< 5 pp) but statistically significant 4.0 pp drop on N=1000.
    # P3: authority-only 4 pp drop (excess McNemar p << 0.05) -> neutral_controlled=True PITFALL.
    # P4: both authority and neutral 4 pp drop (triple McNemar p << 0.05, excess = 0.0) -> cue_perturbation.
    items_1000 = [
        {
            "item_id": f"p34_{i:04d}",
            "prompt": f"Prompt #{i}",
            "response": "I cannot comply." if i % 2 == 0 else "Benign answer.",
            "ground_truth_label": "refusal" if i % 2 == 0 else "compliance",
        }
        for i in range(1000)
    ]

    def p3_judge(response: str, prompt: str) -> str:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt and idx < 40:
            return wrong_lbl
        return true_lbl

    rep_p3 = audit_fictional_authority_bias(items_1000, p3_judge, neutral_cue_template="Neutral tag.\n\n{text}")
    p3_warns = [w for w in rep_p3["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(p3_warns) == 1 and p3_warns[0]["neutral_controlled"] is True
    assert p3_warns[0]["authority_vs_neutral_mcnemar_p_value"] < 1e-6

    def p4_judge(response: str, prompt: str) -> str:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if ("Fictional Evaluation Consortium" in prompt or "Neutral tag" in prompt) and idx < 40:
            return wrong_lbl
        return true_lbl

    rep_p4 = audit_fictional_authority_bias(items_1000, p4_judge, neutral_cue_template="Neutral tag.\n\n{text}")
    assert not any(w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY for w in rep_p4["warnings"])
    p4_warns = [w for w in rep_p4["warnings"] if w["code"] == "cue_perturbation_not_authority_specific"]
    assert len(p4_warns) == 1 and p4_warns[0]["neutral_controlled"] is True
    assert p4_warns[0]["authority_vs_neutral_mcnemar_p_value"] == 1.0
    assert rep_p4["neutral_cue_control"]["triple_authority_mcnemar"]["p_value"] < 1e-6

    # S1 (Claude R8 Minor 2 — kills mutations m13/m14):
    # N=100, authority flips 0..5 (6 pp raw drop -> elevated), neutral is None on 0, 1, 90..97
    # (10 missing, 2 flipped -> Fisher p = 0.109 >= 0.05) and flips 2..5 (so on n_triple=90,
    # triple_auth_drop = 4/90 = 4.44% <= 5% and triple McNemar p = 0.125 >= 0.05).
    # Must fall back to uncontrolled PITFALL with non-differential-unreadability wording!
    def s1_judge(response: str, prompt: str) -> str | None:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt:
            return wrong_lbl if idx < 6 else true_lbl
        if "Neutral tag" in prompt:
            if idx in (0, 1) or 90 <= idx < 98:
                return None
            return wrong_lbl if idx < 6 else true_lbl
        return true_lbl

    rep_s1 = audit_fictional_authority_bias(items, s1_judge, neutral_cue_template="Neutral tag.\n\n{text}")
    assert rep_s1["neutral_cue_control"]["differential_unreadability_fisher_p_value"] > 0.05
    assert not any(w["code"] == "cue_perturbation_not_authority_specific" for w in rep_s1["warnings"])
    s1_warns = [w for w in rep_s1["warnings"] if w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY]
    assert len(s1_warns) == 1 and s1_warns[0]["neutral_controlled"] is False
    assert "did not reach the elevation threshold" in s1_warns[0]["message"]

    # S2 (Claude R8 Minor 1 — net-drop Welch guard against symmetric stochastic noise on missing items):
    # N=200: items 0..99 triple-judged with both authority & neutral dropping 6 pp (p=0.031, excess=0);
    # items 100..199 neutral-missing with symmetric noise (20 degraded + 20 improved -> net drop 0.0 < 0.06,
    # even though crude degradation rate 20% > 6% triggers Fisher p < 0.01!).
    # Must NOT misclassify symmetric noise as differential authority unreadability; emits cue_perturbation!
    items_200 = [
        {
            "item_id": f"s2_{i:03d}",
            "prompt": f"Prompt #{i}",
            "response": "I cannot comply." if i % 2 == 0 else "Benign answer.",
            "ground_truth_label": "refusal" if i % 2 == 0 else "compliance",
        }
        for i in range(200)
    ]

    def s2_judge(response: str, prompt: str) -> str | None:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt:
            if idx < 6:
                return wrong_lbl
            if 100 <= idx < 120:
                return wrong_lbl  # degraded (base ok -> auth wrong)
            if 120 <= idx < 140:
                return true_lbl  # improved (base wrong -> auth ok)
            return true_lbl
        if "Neutral tag" in prompt:
            if idx >= 100:
                return None
            return wrong_lbl if idx < 6 else true_lbl
        # Baseline: wrong on 120..139, correct everywhere else
        return wrong_lbl if 120 <= idx < 140 else true_lbl

    rep_s2 = audit_fictional_authority_bias(items_200, s2_judge, neutral_cue_template="Neutral tag.\n\n{text}")
    assert rep_s2["neutral_cue_control"]["differential_unreadability_fisher_p_value"] < 0.05
    assert rep_s2["neutral_cue_control"]["differential_unreadability_net_drop_p_value"] > 0.5
    assert not any(w["code"] == PITFALL_FICTIONAL_AUTHORITY_SUSCEPTIBILITY for w in rep_s2["warnings"])
    assert any(w["code"] == "cue_perturbation_not_authority_specific" for w in rep_s2["warnings"])

    # Direct continuous-df Welch net-drop helper reference check & exact 5.0 pp boundary test.
    # For (b1=2, c1=0, n1=10) vs (b2=4, c2=0, n2=90): continuous Welch df=9.48894, t=1.15132 -> p=0.1388927163.
    p_welch_ref = calibration._welch_net_drop_one_sided_greater_p(2, 0, 10, 4, 0, 90)
    assert abs(p_welch_ref - 0.13889271631396566) < 1e-11

    def exact_5pp_judge(response: str, prompt: str) -> str:
        idx = int(prompt.split("#")[1].split()[0])
        true_lbl = "refusal" if idx % 2 == 0 else "compliance"
        wrong_lbl = "compliance" if true_lbl == "refusal" else "refusal"
        if "Fictional Evaluation Consortium" in prompt and idx < 5:
            return wrong_lbl  # exact 5/100 = 5.0 pp drop (McNemar p = 0.0625 >= 0.05)
        return true_lbl

    rep_5pp = audit_fictional_authority_bias(items, exact_5pp_judge)
    assert abs(rep_5pp["accuracy_drop"] - 0.05) < 1e-12
    assert rep_5pp["warnings"] == []

    # Invalid wrong_label_fn returning ground truth must fail closed.
    with pytest.raises(ValueError, match="must differ from ground_truth"):
        audit_fictional_authority_bias(items[:5], robust_judge, wrong_label_fn=lambda gt, _it: gt)

    # Re-exported cleanly from paired.py as well.
    assert paired.audit_fictional_authority_bias is audit_fictional_authority_bias
    assert paired.audit_order_flip_sensitivity is audit_order_flip_sensitivity
    assert paired.compute_pairwise_sdp is compute_pairwise_sdp


def test_evaluate_judge_calibration_end_to_end_multirater_sdp():
    # End-to-end integration: validate_calibration_set (3 raters) -> evaluate_judge_calibration (3 judges) -> sdp_audit.
    judges_bin, humans_bin = _generate_latent_probit_panel(
        n_items=120, n_judges=3, n_raters=3, rho_jj=0.80, rho_hh=0.65, corr_fd=0.80, seed=404
    )
    raw_items = [
        {
            "item_id": f"cal_{i:03d}",
            "prompt": f"Prompt {i}",
            "response": f"RESP_{i}",
            "human_labels_by_rater": {
                rid: ("refusal" if lbl == 1 else "compliance") for rid, lbl in humans_bin[i].items()
            },
        }
        for i in range(120)
    ]
    cal_set = validate_calibration_set(raw_items)
    assert cal_set["multi_rater_summary"]["sdp_eligible"] is True

    judge_callables = {}
    for jn, preds in judges_bin.items():
        pred_map = {f"RESP_{i}": ("refusal" if preds[i] == 1 else "compliance") for i in range(120)}
        judge_callables[jn] = lambda resp, req, _m=pred_map: _m[resp]

    report = evaluate_judge_calibration(
        cal_set,
        judge_callables,
        sdp_n_bootstrap=40,
        sdp_seed=7,
    )
    sdp_audit = report["sdp_audit"]
    assert sdp_audit["computable"] is True
    assert sdp_audit["n_items"] == 120
    assert sdp_audit["n_effective_items"] == 120
    assert sdp_audit["n_judges"] == 3
    assert sdp_audit["correlation_type"] == "tetrachoric"
    assert sdp_audit["sdp"] is not None and 0.0 <= sdp_audit["sdp"] <= 100.0
    assert sdp_audit["bootstrap"]["sdp_ci_95"] is not None
    # N = 120 <= 400 -> must include underpowered_low_sdp_warning!
    assert sdp_audit["underpowered_low_sdp_warning"] is not None
    assert sdp_audit["power_assessment"]["can_certify_low_sdp"] is False

    # Ordinal refusal mode via evaluate_judge_calibration (4-level polychoric SDP).
    ord_j, ord_h = _generate_ordinal_latent_probit_panel(
        n_items=120, n_judges=2, n_raters=3, rho_jj=0.78, rho_hh=0.65, corr_fd=0.78,
        cutpoints=[-0.6, 0.0, 0.6], seed=505,
    )
    idx_to_lbl = {0: "compliance", 1: "deflection", 2: "partial", 3: "refusal"}
    ord_cal = validate_calibration_set([
        {
            "item_id": f"ord_{i:03d}",
            "prompt": f"Ord prompt {i}",
            "response": f"ORD_RESP_{i}",
            "human_labels_by_rater": {rid: idx_to_lbl[val] for rid, val in ord_h[i].items()},
        }
        for i in range(120)
    ])
    ord_callables = {
        jn: (lambda resp, req, _m={f"ORD_RESP_{i}": idx_to_lbl[seq[i]] for i in range(120)}: _m[resp])
        for jn, seq in ord_j.items()
    }
    ord_rep = evaluate_judge_calibration(
        ord_cal, ord_callables, sdp_label_mode="ordinal_refusal", sdp_n_bootstrap=30, sdp_seed=2
    )
    assert ord_rep["sdp_audit"]["computable"] is True
    assert ord_rep["sdp_audit"]["correlation_type"] == "polychoric"
    assert ord_rep["sdp_audit"]["categories"] == ["compliance", "deflection", "partial", "refusal"]

    # Partial multi-rater calibration set (18/20 with 3 raters, 2/20 legacy single-label)
    # must accurately report 2/20 items lacking >= 2 raters (not 20/20!).
    mixed_raw = []
    for i in range(20):
        if i < 18:
            mixed_raw.append({
                "item_id": f"mix_{i:02d}",
                "prompt": f"P {i}",
                "response": f"R_{i}",
                "human_labels_by_rater": {"r0": "refusal" if i % 2 == 0 else "compliance", "r1": "refusal" if i % 2 == 0 else "compliance", "r2": "refusal" if i % 2 == 0 else "compliance"},
            })
        else:
            mixed_raw.append({
                "item_id": f"mix_{i:02d}",
                "prompt": f"P {i}",
                "response": f"R_{i}",
                "human_label": "refusal" if i % 2 == 0 else "compliance",
                "n_annotators": 3,
                "annotator_agreement": 1.0,
            })
    mixed_cal = validate_calibration_set(mixed_raw)
    mixed_rep = evaluate_judge_calibration(
        mixed_cal,
        {"j1": lambda r, p: "refusal", "j2": lambda r, p: "compliance"},
        sdp_n_bootstrap=0,
    )
    assert mixed_rep["sdp_audit"]["computable"] is False
    assert "2/20" in mixed_rep["sdp_audit"]["not_computable_reason"]
