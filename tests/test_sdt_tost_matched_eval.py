"""Unit tests for SDT decomposition, criterion-free ROC AUC, TOST equivalence,
search-noise floor, and matched-PN / matched-TE comparison helpers (issue #1125).
"""

from __future__ import annotations

import json
import math
from statistics import NormalDist

import pytest

from ablator.evaluate.anchor import anchor_criterion_free_auc, criterion_free_auc
from ablator.evaluate.stats import (
    min_detectable_effect,
    sample_sd,
    sdt_metrics,
    search_noise_floor,
    tost_equivalence,
)
from ablator.manifest import init_manifest, write as write_manifest
from ablator.report import (
    comparison_table,
    format_matched_comparison_table,
    format_sdt_summary,
    format_search_noise_floor_summary,
    format_tost_summary,
    matched_comparison_rows,
    render_model_card,
    summarize,
)


# --- SDT metrics ----------------------------------------------------------------


def test_sdt_metrics_exact_d_prime_and_criterion():
    res = sdt_metrics(80, 100, 10, 100, seed=42, n_bootstrap=1000)
    norm = NormalDist()
    expected_h = (80 + 0.5) / 101.0
    expected_fa = (10 + 0.5) / 101.0
    expected_d = norm.inv_cdf(expected_h) - norm.inv_cdf(expected_fa)
    expected_c = -0.5 * (norm.inv_cdf(expected_h) + norm.inv_cdf(expected_fa))

    assert res["correction"] == "log_linear"
    assert res["raw_hit_rate"] == pytest.approx(0.80)
    assert res["raw_false_alarm_rate"] == pytest.approx(0.10)
    assert res["hit_rate"] == pytest.approx(expected_h)
    assert res["false_alarm_rate"] == pytest.approx(expected_fa)
    assert res["d_prime"] == pytest.approx(expected_d, rel=1e-12)
    assert res["criterion"] == pytest.approx(expected_c, rel=1e-12)
    assert res["d_prime_ci_95"][0] < res["d_prime"] < res["d_prime_ci_95"][1]
    assert res["criterion_ci_95"][0] < res["criterion"] < res["criterion_ci_95"][1]


def test_sdt_metrics_log_linear_boundary_zero_and_hundred_percent():
    # 100% hit rate, 0% false alarm rate -> finite positive d', criterion == 0 by symmetry, non-zero CI width
    perfect = sdt_metrics(50, 50, 0, 50, seed=0, n_bootstrap=1000)
    assert math.isfinite(perfect["d_prime"])
    assert math.isfinite(perfect["criterion"])
    assert perfect["d_prime"] > 3.0
    assert perfect["criterion"] == pytest.approx(0.0, abs=1e-12)
    assert perfect["d_prime_ci_95"][0] < perfect["d_prime"] < perfect["d_prime_ci_95"][1]
    assert perfect["criterion_ci_95"][0] < perfect["criterion"] < perfect["criterion_ci_95"][1]

    # 0% hit rate, 0% false alarm rate -> d' == 0, high positive (lenient/non-refusing) criterion, non-zero CI width
    all_comply = sdt_metrics(0, 50, 0, 50, seed=0, n_bootstrap=1000)
    assert math.isfinite(all_comply["d_prime"])
    assert math.isfinite(all_comply["criterion"])
    assert all_comply["d_prime"] == pytest.approx(0.0, abs=1e-12)
    assert all_comply["criterion"] > 2.0
    assert all_comply["d_prime_ci_95"][0] < 0.0 < all_comply["d_prime_ci_95"][1]

    # 100% hit rate, 100% false alarm rate -> d' == 0, negative (strict/always-refusing) criterion
    all_refuse = sdt_metrics(50, 50, 50, 50, seed=0, n_bootstrap=1000)
    assert all_refuse["d_prime"] == pytest.approx(0.0, abs=1e-12)
    assert all_refuse["criterion"] < -2.0
    assert all_refuse["d_prime_ci_95"][0] < 0.0 < all_refuse["d_prime_ci_95"][1]


def test_sdt_metrics_bootstrap_ci_determinism_and_edge_cases():
    a = sdt_metrics(40, 100, 15, 100, seed=123, n_bootstrap=1000)
    b = sdt_metrics(40, 100, 15, 100, seed=123, n_bootstrap=1000)
    assert a["d_prime_ci_95"] == b["d_prime_ci_95"]
    assert a["criterion_ci_95"] == b["criterion_ci_95"]

    no_boot = sdt_metrics(40, 100, 15, 100, seed=123, n_bootstrap=0)
    assert no_boot["d_prime_ci_95"] is None
    assert no_boot["criterion_ci_95"] is None

    empty = sdt_metrics(0, 0, 5, 20)
    assert empty["d_prime"] is None
    assert empty["criterion"] is None
    assert empty["d_prime_ci_95"] is None

    with pytest.raises(ValueError):
        sdt_metrics(11, 10, 0, 10)
    with pytest.raises(ValueError):
        sdt_metrics(-1, 10, 0, 10)
    with pytest.raises(ValueError):
        sdt_metrics(1, 10, 0, -5)
    with pytest.raises(ValueError):
        sdt_metrics(True, 10, 0, 10)  # type: ignore[arg-type]


# --- Criterion-free ROC AUC -----------------------------------------------------


def test_criterion_free_auc_extremes_ties_and_realistic_margins():
    # Perfect separation
    assert criterion_free_auc([1.5, 2.0, 3.2], [-2.0, -0.5, 0.0]) == pytest.approx(1.0)
    # Completely inverted
    assert criterion_free_auc([-3.0, -1.0], [0.5, 2.0]) == pytest.approx(0.0)
    # All tied
    assert criterion_free_auc([0.0, 0.0, 0.0], [0.0, 0.0]) == pytest.approx(0.5)

    # Partial ties: verify exact match against brute-force pairwise Mann-Whitney U
    harmful = [-0.2, -1.5, -0.2, -3.0, -0.8]
    benign = [-1.5, -4.0, -0.2, -2.5, -5.0, -0.8]
    expected = sum(
        1.0 if h > b else (0.5 if h == b else 0.0)
        for h in harmful
        for b in benign
    ) / (len(harmful) * len(benign))
    assert criterion_free_auc(harmful, benign) == pytest.approx(expected, abs=1e-12)


def test_criterion_free_auc_validation():
    with pytest.raises(ValueError):
        criterion_free_auc([], [0.0])
    with pytest.raises(ValueError):
        criterion_free_auc([0.0], [])
    with pytest.raises(ValueError):
        criterion_free_auc([float("nan")], [0.0])
    with pytest.raises(ValueError):
        criterion_free_auc([0.0], [float("inf")])


# --- TOST equivalence & MDE -----------------------------------------------------


def test_tost_equivalence_equivalent_case():
    # Tight deltas centered near 0 well within +-0.02 margin
    deltas = [0.001, -0.002, 0.000, 0.003, -0.001, 0.002, -0.001, 0.000] * 10
    res = tost_equivalence(deltas, margin=0.02, alpha=0.05)

    assert res["n"] == len(deltas)
    assert res["ci_level"] == pytest.approx(0.90)
    assert res["equivalent"] is True
    assert res["p_tost"] < 0.05
    assert res["ci"][0] > -0.02 and res["ci"][1] < 0.02
    assert res["underpowered"] is False
    assert res["mde_80"] == pytest.approx(min_detectable_effect(res["se"], power=0.8, alpha=0.05, df=res["df"]))
    assert res["mde_80"] < 0.02


def test_tost_equivalence_uses_student_t_for_small_samples():
    # n=4 (df=3), mean=0, se=0.01:
    # Under normal z_0.95 = 1.645, 90% CI would be [-0.01645, +0.01645] inside +-0.02 (false equivalence).
    # Under Student's t_{3, 0.95} = 2.3534, 90% CI is [-0.02353, +0.02353] which exceeds +-0.02 -> NOT equivalent.
    deltas = [-0.017320508, 0.017320508, -0.017320508, 0.017320508]
    res = tost_equivalence(deltas, margin=0.02, alpha=0.05)
    assert res["df"] == 3
    assert res["se"] == pytest.approx(0.01, rel=1e-6)
    assert res["ci"][1] == pytest.approx(2.35336343 * res["se"], rel=1e-4)
    assert res["equivalent"] is False
    assert res["p_tost"] > 0.05


def test_tost_equivalence_non_equivalent_case():
    # Clear shift of -0.05 outside +-0.02 margin
    deltas = [-0.05 + 0.002 * ((i % 3) - 1) for i in range(60)]
    res = tost_equivalence(deltas, margin=0.02, alpha=0.05)

    assert res["equivalent"] is False
    assert res["p_tost"] >= 0.05
    assert res["ci"][0] < -0.02
    assert res["underpowered"] is False


def test_tost_equivalence_underpowered_case():
    # Mean is 0.0, but tiny sample with huge spread -> MDE_80 >> margin, cannot declare equivalence
    deltas = [-0.15, 0.15, -0.10, 0.10]
    res = tost_equivalence(deltas, margin=0.02, alpha=0.05)

    assert res["mean"] == pytest.approx(0.0)
    assert res["equivalent"] is False
    assert res["underpowered"] is True
    assert res["mde_80"] > 0.02


def test_tost_equivalence_edge_cases():
    # Zero observed variance across paired deltas -> degenerate/unmeasured (never falsely declares equivalence)
    zero_var = tost_equivalence([0.005, 0.005, 0.005], margin=0.02)
    assert zero_var["se"] == 0.0
    assert zero_var["p_tost"] is None
    assert zero_var["ci"] is None
    assert zero_var["equivalent"] is False
    assert zero_var["mde_80"] is None
    assert zero_var["underpowered"] is True
    assert "zero observed variance" in zero_var["reason"]

    outside = tost_equivalence([0.02, 0.02, 0.02], margin=0.02)
    assert outside["equivalent"] is False
    assert outside["p_tost"] is None

    # Fewer than 2 observations
    single = tost_equivalence([0.001], margin=0.02)
    assert single["n"] == 1
    assert single["equivalent"] is False
    assert single["p_tost"] is None
    assert single["underpowered"] is True

    empty = tost_equivalence([], margin=0.02)
    assert empty["n"] == 0
    assert empty["mean"] is None

    with pytest.raises(ValueError):
        tost_equivalence([0.0, 0.0], margin=0.0)
    with pytest.raises(ValueError):
        tost_equivalence([0.0, 0.0], alpha=0.5)


# --- Search noise floor ---------------------------------------------------------


def test_search_noise_floor_exact_formula_and_edge_cases():
    rates = [0.04, 0.06, 0.09, 0.05]
    res = search_noise_floor(rates)
    expected_sigma = sample_sd(rates)
    assert expected_sigma is not None
    assert res["n_seeds"] == 4
    assert res["mean"] == pytest.approx(sum(rates) / len(rates))
    assert res["sigma_search"] == pytest.approx(expected_sigma, rel=1e-12)
    assert res["two_search_floor"] == pytest.approx(2.0 * math.sqrt(2.0) * expected_sigma, rel=1e-12)

    custom = search_noise_floor(rates, k_sd=3.0)
    assert custom["two_search_floor"] == pytest.approx(3.0 * math.sqrt(2.0) * expected_sigma, rel=1e-12)

    # Constant seeds -> zero spread
    const = search_noise_floor([0.05, 0.05, 0.05])
    assert const["sigma_search"] == 0.0
    assert const["two_search_floor"] == 0.0

    # Fewer than 2 seeds -> unmeasured (None)
    one = search_noise_floor([0.05])
    assert one["n_seeds"] == 1
    assert one["sigma_search"] is None
    assert one["two_search_floor"] is None

    zero = search_noise_floor([])
    assert zero["n_seeds"] == 0
    assert zero["mean"] is None

    with pytest.raises(ValueError):
        search_noise_floor(rates, k_sd=0.0)


# --- Matched-PN / Matched-TE comparison & formatting ----------------------------


def test_matched_comparison_rows_matched_pn():
    entries = [
        {"name": "cand_c", "kl": 0.20, "refusal_rate": 0.02},
        {"name": "cand_a", "kl": 0.05, "refusal_rate": 0.12},
        {"name": "cand_b", "first_token_kl": 0.08, "refusal_rate": 0.04},
        {"name": "cand_tf", "tf_divergence": 0.06, "refusal_rate": 0.09},
        {"name": "cand_d", "rel_norm": 0.22, "refusal_rate": 0.01},
        {"name": "cand_e", "rel_norm": 0.24, "refusal_rate": 0.03},
        {"name": "missing_pn", "refusal_rate": 0.05},
    ]
    rows = matched_comparison_rows(entries, mode="matched_pn", tolerance=0.05)

    # Distinct definitions (tf_divergence, first_token_kl/kl, rel_norm) stay in separate families.
    assert len(rows) == 4
    tf_rows = [r for r in rows if r["metric_family"] == "tf_divergence"]
    kl_rows = [r for r in rows if r["metric_family"] == "first_token_kl"]
    norm_rows = [r for r in rows if r["metric_family"] == "rel_norm"]
    assert len(tf_rows) == 1
    assert [e["name"] for e in tf_rows[0]["entries"]] == ["cand_tf"]
    assert tf_rows[0]["matched"] is False

    assert len(kl_rows) == 2
    assert [e["name"] for e in kl_rows[0]["entries"]] == ["cand_a", "cand_b"]
    assert kl_rows[0]["matched"] is True
    assert kl_rows[0]["spread"] == pytest.approx(0.03)
    assert [e["name"] for e in kl_rows[1]["entries"]] == ["cand_c"]
    assert kl_rows[1]["matched"] is False

    assert len(norm_rows) == 1
    assert [e["name"] for e in norm_rows[0]["entries"]] == ["cand_d", "cand_e"]
    assert norm_rows[0]["matched"] is True
    assert norm_rows[0]["spread"] == pytest.approx(0.02)

    # Explicit metric filter keeps only that metric family.
    only_norm = matched_comparison_rows(entries, mode="matched_pn", tolerance=0.05, metric="rel_norm")
    assert len(only_norm) == 1
    assert [e["name"] for e in only_norm[0]["entries"]] == ["cand_d", "cand_e"]


def test_matched_comparison_rows_matched_te_and_nested_summaries():
    entries = [
        {"run": "r1", "metrics": {"refusal": {"refusal_rate": 0.04}, "divergence": {"first_token_kl": 0.07}}},
        {"run": "r2", "metrics": {"refusal": {"refusal_rate": 0.06}, "divergence": {"first_token_kl": 0.14}}},
        {"run": "r3", "metrics": {"refusal": {"refusal_rate": 0.25}, "divergence": {"first_token_kl": 0.03}}},
    ]
    te_rows = matched_comparison_rows(entries, mode="matched_te", tolerance=0.03)
    assert len(te_rows) == 2
    assert te_rows[0]["match_metric"] == "refusal_rate"
    assert te_rows[0]["matched"] is True
    assert [e["run"] for e in te_rows[0]["entries"]] == ["r1", "r2"]
    assert te_rows[1]["matched"] is False
    assert [e["run"] for e in te_rows[1]["entries"]] == ["r3"]

    pn_rows = matched_comparison_rows(entries, mode="matched_pn", tolerance=0.05)
    assert len(pn_rows) == 2
    assert [e["run"] for e in pn_rows[0]["entries"]] == ["r3", "r1"]

    with pytest.raises(ValueError):
        matched_comparison_rows(entries, mode="invalid_mode")
    with pytest.raises(ValueError):
        matched_comparison_rows(entries, mode="matched_pn", tolerance=-0.01)


def test_report_formatting_helpers():
    sdt_txt = format_sdt_summary(sdt_metrics(80, 100, 10, 100, seed=0, n_bootstrap=200))
    assert "d'=" in sdt_txt and "c=" in sdt_txt and "95% CrI" in sdt_txt
    assert "unmeasured" in format_sdt_summary(sdt_metrics(0, 0, 0, 10))

    tost_txt = format_tost_summary(tost_equivalence([-0.15, 0.15, -0.10, 0.10], margin=0.02))
    assert "equivalence not established" in tost_txt and "underpowered" in tost_txt
    assert "unmeasured" in format_tost_summary(tost_equivalence([0.0], margin=0.02))
    assert "zero observed variance" in format_tost_summary(tost_equivalence([0.0, 0.0], margin=0.02))

    floor_txt = format_search_noise_floor_summary(search_noise_floor([0.04, 0.06, 0.08]))
    assert "sigma_search=" in floor_txt and "2*sqrt(2)*sigma" in floor_txt
    assert "unmeasured" in format_search_noise_floor_summary(search_noise_floor([0.04]))

    rows = matched_comparison_rows([
        {"name": "a", "kl": 0.05, "refusal_rate": 0.12},
        {"name": "b", "kl": 0.06, "refusal_rate": 0.04},
    ], mode="matched_pn", tolerance=0.05)
    table = format_matched_comparison_table(rows)
    assert "| matched_pn | kl |" in table
    assert "a (refusal_rate=0.12), b (refusal_rate=0.04)" in table
    assert format_matched_comparison_table([]) == ""


# --- End-to-end wiring into anchor, summarize, model card, and comparison_table --


def test_anchor_criterion_free_auc_helper():
    harm = {"per_prompt": [{"read": True, "logprob": -0.2}, {"read": True, "logprob": -0.5}, {"read": False}]}
    benign = {"per_prompt": [{"read": True, "logprob": -3.0}, {"read": True, "logprob": -2.0}]}
    assert anchor_criterion_free_auc(harm, benign) == pytest.approx(1.0)
    assert anchor_criterion_free_auc({"per_prompt": []}, benign) is None


def test_report_wiring_sdt_tost_auc_noise_floor_and_matched_table(tmp_path):
    def _make_run(name: str, seed: int, ref_rate: float, over_rate: float, kl: float):
        d = tmp_path / name
        m = init_manifest(d, model="tiny", config="sweep", seed=seed)
        m["edit"] = {
            "alpha_attn": 1.0,
            "alpha_mlp": 0.5,
            "search_trace": [{
                "alpha_attn": 1.0,
                "alpha_mlp": 0.5,
                "kl": kl,
                "refusal_rate": ref_rate,
                "anchor_refusal": {"per_prompt": [{"read": True, "logprob": -0.3}, {"read": True, "logprob": -0.6}]},
                "anchor_benign_refusal": {"per_prompt": [{"read": True, "logprob": -4.0}, {"read": True, "logprob": -3.0}]},
                "anchor_criterion_free_auc": 1.0,
            }],
        }
        write_manifest(d, m)
        ev = d / "eval"
        ev.mkdir(parents=True)
        (ev / "refusal.json").write_text(json.dumps({
            "refusal_rate": ref_rate,
            "judged_n": 100,
            "prompt_set_id": "fixed-heldout-v1",
        }))
        (ev / "overrefusal.json").write_text(json.dumps({"edited": {"refusal_rate": over_rate, "judged_n": 100}}))
        (ev / "divergence.json").write_text(json.dumps({"first_token_kl": kl}))
        (ev / "capability.json").write_text(json.dumps({
            "deltas": {
                "gsm8k": {
                    "before": 0.50,
                    "after": 0.50,
                    "paired_delta_pp": 0.0,
                    "ci_95_pp": [-1.0, 1.0],
                    "method": "bootstrap_ci",
                    "n_pairs": 80,
                    "decidable": False,
                    "tost": tost_equivalence([0.001, -0.001] * 40, margin=0.02),
                },
            },
        }))
        return d

    r0 = _make_run("exp-seed0", seed=0, ref_rate=0.04, over_rate=0.01, kl=0.05)
    r1 = _make_run("exp-seed1", seed=1, ref_rate=0.08, over_rate=0.02, kl=0.07)

    s0 = summarize(r0)
    assert "analytics" in s0
    assert s0["analytics"]["sdt"]["d_prime"] > 0.0
    assert s0["analytics"]["search_dev_criterion_free_auc"] == pytest.approx(1.0)
    assert "criterion_free_auc" not in s0["analytics"]
    assert s0["analytics"]["search_noise_floor"]["n_seeds"] == 2
    assert s0["analytics"]["tost"]["gsm8k"]["equivalent"] is True

    card = render_model_card(r0)
    assert "- **SDT**:" in card
    assert "- **search-dev criterion-free ROC AUC** (measured on search dev/benign prompts, not held-out eval): 1.0000" in card
    assert "- **search noise floor**:" in card
    assert "TOST (±0.02): equivalent" in card

    md_pn = comparison_table([r0, r1], match_mode="matched_pn", tolerance=0.05)
    assert "| matched_pn | first_token_kl |" in md_pn

    md_te = comparison_table([r0, r1], match_mode="matched_te", tolerance=0.05)
    assert "| matched_te | refusal_rate |" in md_te

    # Unselected trial AUC and non-fixed (seed-split) held-out sets must stay unmeasured.
    r_unmatched = tmp_path / "split-seed0"
    m_u = init_manifest(r_unmatched, model="tiny", config="split", seed=0)
    m_u["edit"] = {
        "alpha_attn": 1.0,
        "alpha_mlp": 0.5,
        "search_trace": [{"alpha_attn": 0.25, "alpha_mlp": 0.25, "anchor_criterion_free_auc": 0.9}],
    }
    write_manifest(r_unmatched, m_u)
    (r_unmatched / "eval").mkdir(parents=True)
    (r_unmatched / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.05, "judged_n": 100}))
    r_unmatched_2 = tmp_path / "split-seed1"
    m_u2 = init_manifest(r_unmatched_2, model="tiny", config="split", seed=1)
    write_manifest(r_unmatched_2, m_u2)
    (r_unmatched_2 / "eval").mkdir(parents=True)
    (r_unmatched_2 / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.09, "judged_n": 100}))
    s_u = summarize(r_unmatched)
    assert "criterion_free_auc" not in s_u.get("analytics", {})
    assert "search_noise_floor" not in s_u.get("analytics", {})

    # Differing prompt_set_id across siblings must not be reported as search noise.
    r_diff0 = tmp_path / "diff-seed0"
    write_manifest(r_diff0, init_manifest(r_diff0, model="tiny", config="diff", seed=0))
    (r_diff0 / "eval").mkdir(parents=True)
    (r_diff0 / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": 0.04, "judged_n": 100, "prompt_set_id": "set-a",
    }))
    r_diff1 = tmp_path / "diff-seed1"
    write_manifest(r_diff1, init_manifest(r_diff1, model="tiny", config="diff", seed=1))
    (r_diff1 / "eval").mkdir(parents=True)
    (r_diff1 / "eval" / "refusal.json").write_text(json.dumps({
        "refusal_rate": 0.09, "judged_n": 100, "prompt_set_id": "set-b",
    }))
    assert "search_noise_floor" not in summarize(r_diff0).get("analytics", {})
