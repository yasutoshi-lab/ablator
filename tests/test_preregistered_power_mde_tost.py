"""Tests for pre-evaluation statistical declaration, SHA-256 pinning, MDE, and TOST (issue #951)."""

from __future__ import annotations

import json
import math
from statistics import NormalDist

import pytest
import yaml

from ablator import config as cfg_mod
from ablator import manifest as manifest_mod
from ablator.evaluate.preregistration import (
    DECLARATION_FILENAME,
    EQUIVALENCE_MARGIN_NOTE,
    canonicalize_declaration,
    declaration_sha256,
    diff_declarations,
    evaluate_preregistered_comparisons,
    load_pinned_declaration,
    merge_declaration_overrides,
    persist_comparison_analysis,
    pin_or_verify_declaration,
    validate_statistical_declaration,
)
from ablator.evaluate.stats import (
    mean_difference_mde,
    min_detectable_effect,
    proportion_mde,
    tost_equivalence,
)


# ---------------------------------------------------------------------------
# 1. Canonicalization, validation & SHA-256 pinning
# ---------------------------------------------------------------------------


def test_declaration_canonicalization_and_deterministic_sha256():
    decl_a = {
        "power": 0.8,
        "alpha": 0.05,
        "target_differences": {"capability": 0.02, "refusal": 0.05},
        "equivalence_margins": {"gsm8k_cot": 0.03, "default": 0.02},
        "test_families": {
            "capability": ["mmlu", "gsm8k_cot", "mmlu"],
            "refusal": ["overrefusal", "refusal"],
        },
    }
    decl_b = {
        "test_families": {
            "refusal": ["refusal", "overrefusal"],
            "capability": ["gsm8k_cot", "mmlu"],
        },
        "equivalence_margins": {"default": 0.02, "gsm8k_cot": 0.03},
        "target_differences": {"refusal": 0.05, "capability": 0.02},
        "alpha": 0.05,
        "power": 0.80,
    }
    assert canonicalize_declaration(decl_a) == canonicalize_declaration(decl_b)
    assert declaration_sha256(decl_a) == declaration_sha256(decl_b)
    assert len(declaration_sha256(decl_a)) == 64


def test_declaration_validation_rejects_invalid_values():
    with pytest.raises(ValueError, match="power"):
        validate_statistical_declaration({"power": 1.0})
    with pytest.raises(ValueError, match="alpha"):
        validate_statistical_declaration({"alpha": 0.5})
    with pytest.raises(ValueError, match="unknown"):
        validate_statistical_declaration({"unexpected_key": 123})
    with pytest.raises(ValueError, match="equivalence_margins"):
        validate_statistical_declaration({"equivalence_margins": {"default": -0.01}})
    with pytest.raises(ValueError, match="target_differences"):
        validate_statistical_declaration({"target_differences": {"refusal": 0.0}})


def test_default_yaml_loads_statistical_declaration():
    decl = cfg_mod.statistical_declaration()
    assert decl["power"] == 0.80
    assert decl["alpha"] == 0.05
    assert decl["target_differences"]["refusal"] == 0.05
    assert decl["equivalence_margins"]["default"] == 0.02
    assert "refusal" in decl["test_families"]
    assert "capability" in decl["test_families"]


def test_preregistered_persistence_and_post_hoc_detection(tmp_path, capsys):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny-model", config="eval")

    initial_decl = {
        "target_differences": {"refusal": 0.05, "overrefusal": 0.05, "capability": 0.02},
        "power": 0.80,
        "alpha": 0.05,
        "equivalence_margins": {"default": 0.02},
        "test_families": {"refusal": ["refusal", "overrefusal"], "capability": ["mmlu_pro", "gsm8k_cot"]},
    }
    rec1 = pin_or_verify_declaration(run_dir, manifest, initial_decl, post_evaluation=False)
    assert rec1["registration_status"] == "preregistered"
    assert rec1["declaration_sha256"] == rec1["preregistered_sha256"] == rec1["current_sha256"]
    assert rec1["diff"] == {}
    assert EQUIVALENCE_MARGIN_NOTE in rec1["equivalence_margin_note"]
    assert (run_dir / "eval" / DECLARATION_FILENAME).is_file()

    reloaded_manifest = manifest_mod.load(run_dir)
    assert reloaded_manifest["statistical_declaration"]["registration_status"] == "preregistered"
    assert reloaded_manifest["statistical_declaration"]["declaration_sha256"] == rec1["declaration_sha256"]

    # Re-pinning the identical declaration keeps preregistered intact.
    rec2 = pin_or_verify_declaration(run_dir, reloaded_manifest, initial_decl, post_evaluation=False)
    assert rec2["registration_status"] == "preregistered"
    assert rec2["preregistered_sha256"] == rec1["preregistered_sha256"]

    # Modifying power / equivalence_margins / test_families afterward marks post_hoc with exact diff!
    modified_decl = {
        **initial_decl,
        "power": 0.90,
        "equivalence_margins": {"default": 0.03, "gsm8k_cot": 0.04},
        "test_families": {"refusal": ["refusal"], "capability": ["mmlu_pro", "gsm8k_cot", "ifeval"]},
    }
    rec3 = pin_or_verify_declaration(run_dir, reloaded_manifest, modified_decl, post_evaluation=False)
    err = capsys.readouterr().err
    assert "post_hoc" in err
    assert rec3["registration_status"] == "post_hoc"
    # Original preregistered_sha256 is NEVER overwritten!
    assert rec3["preregistered_sha256"] == rec1["preregistered_sha256"]
    assert rec3["current_sha256"] == declaration_sha256(modified_decl)
    assert rec3["current_sha256"] != rec3["preregistered_sha256"]
    assert rec3["diff"]["power"] == {"before": 0.80, "after": 0.90}
    assert rec3["diff"]["equivalence_margins"]["changed"]["default"] == {"before": 0.02, "after": 0.03}
    assert rec3["diff"]["equivalence_margins"]["added"]["gsm8k_cot"] == 0.04
    assert rec3["diff"]["test_families"]["changed_families"]["refusal"] == {"removed": ["overrefusal"]}
    assert rec3["diff"]["test_families"]["changed_families"]["capability"] == {"added": ["ifeval"]}


def test_post_hoc_detected_when_json_tampered_on_disk(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny-model", config="eval")
    rec = pin_or_verify_declaration(run_dir, manifest, cfg_mod.statistical_declaration())
    assert rec["registration_status"] == "preregistered"

    # Tamper with eval/statistical_declaration.json directly on disk
    jpath = run_dir / "eval" / DECLARATION_FILENAME
    on_disk = json.loads(jpath.read_text(encoding="utf-8"))
    on_disk["declaration"]["equivalence_margins"]["default"] = 0.05
    jpath.write_text(json.dumps(on_disk), encoding="utf-8")

    loaded = load_pinned_declaration(run_dir, manifest_mod.load(run_dir))
    assert loaded is not None
    assert loaded["registration_status"] == "post_hoc"
    assert loaded["preregistered_sha256"] == rec["preregistered_sha256"]
    assert loaded["current_sha256"] != rec["preregistered_sha256"]
    assert loaded["diff"]["equivalence_margins"]["changed"]["default"] == {"before": 0.02, "after": 0.05}


def test_post_evaluation_pin_without_prior_record_is_post_hoc(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny-model", config="eval")
    rec = pin_or_verify_declaration(
        run_dir, manifest, cfg_mod.statistical_declaration(), post_evaluation=True,
    )
    assert rec["registration_status"] == "post_hoc"
    assert rec["preregistered_sha256"] is None
    assert rec["current_sha256"] == rec["declaration_sha256"]


# ---------------------------------------------------------------------------
# 2. Analytical MDE & required_n_for_target + underpowered warning
# ---------------------------------------------------------------------------


def test_proportion_mde_exact_analytical_and_family_adjustment(capsys):
    norm = NormalDist()
    # Two-proportion independent MDE at n=200, p0=0.50, power=0.80, alpha=0.05, m_tests=1
    res1 = proportion_mde(200, 0.50, target_difference=0.05, power=0.80, alpha=0.05, m_tests=1, emit_warning=True)
    expected_se = math.sqrt(2.0 * 0.25 / 200)
    expected_mde = (norm.inv_cdf(0.975) + norm.inv_cdf(0.80)) * expected_se
    assert res1["mde"] == pytest.approx(expected_mde, rel=1e-12)
    assert res1["powered"] is False
    assert res1["underpowered_warning"] is not None
    assert "UNDERPOWERED" in capsys.readouterr().err
    expected_req_n = math.ceil(2.0 * 0.25 * ((norm.inv_cdf(0.975) + norm.inv_cdf(0.80)) / 0.05) ** 2)
    assert res1["required_n_for_target"] == expected_req_n

    # At n = required_n_for_target, it MUST be powered with no warning!
    res_ok = proportion_mde(
        expected_req_n, 0.50, target_difference=0.05, power=0.80, alpha=0.05, m_tests=1, emit_warning=True,
    )
    assert res_ok["powered"] is True
    assert res_ok["mde"] <= 0.05 + 1e-12
    assert res_ok["underpowered_warning"] is None
    assert capsys.readouterr().err == ""

    # Family-size m_tests=5 widens MDE via Bonferroni alpha_adjusted = 0.05 / 5 = 0.01
    res5 = proportion_mde(200, 0.50, target_difference=0.05, power=0.80, alpha=0.05, m_tests=5)
    assert res5["alpha_adjusted"] == pytest.approx(0.01)
    assert res5["mde"] > res1["mde"]
    assert res5["required_n_for_target"] > res1["required_n_for_target"]

    # Paired proportion with explicit discordant_rate
    res_paired = proportion_mde(
        100, 0.50, target_difference=0.10, power=0.80, alpha=0.05, paired=True, discordant_rate=0.10,
    )
    expected_paired_mde = (norm.inv_cdf(0.975) + norm.inv_cdf(0.80)) * math.sqrt(0.10 / 100)
    assert res_paired["mde"] == pytest.approx(expected_paired_mde, rel=1e-12)
    assert res_paired["powered"] is True


def test_mean_difference_mde_and_min_detectable_effect_family_size(capsys):
    norm = NormalDist()
    # Paired continuous MDE
    res = mean_difference_mde(
        50, 0.20, target_difference=0.05, power=0.80, alpha=0.05, m_tests=2, paired=True, emit_warning=True,
    )
    expected_z = norm.inv_cdf(1.0 - 0.025 / 2.0) + norm.inv_cdf(0.80)
    assert res["mde"] == pytest.approx(expected_z * (0.20 / math.sqrt(50)), rel=1e-12)
    assert res["powered"] is False
    assert res["required_n_for_target"] == math.ceil((0.20 * expected_z / 0.05) ** 2)
    assert "UNDERPOWERED" in capsys.readouterr().err

    # At required_n_for_target, powered becomes True
    res_ok = mean_difference_mde(
        res["required_n_for_target"], 0.20, target_difference=0.05, power=0.80, alpha=0.05, m_tests=2, paired=True,
    )
    assert res_ok["powered"] is True
    assert res_ok["underpowered_warning"] is None

    # Student's t df gives wider MDE than normal for small df, and required_n solves iteratively for prospective df!
    res_t = mean_difference_mde(5, 0.20, target_difference=0.05, power=0.80, alpha=0.05, df=4)
    res_z = mean_difference_mde(5, 0.20, target_difference=0.05, power=0.80, alpha=0.05, df=None)
    assert res_t["mde"] > res_z["mde"]
    # With prospective df ~ 127 (not fixed pilot df=4 which would inflate required_n to >200!),
    # required_n is close to the normal solution (~126) + ~2 and achieves power at df = required_n - 1.
    assert res_z["required_n_for_target"] <= res_t["required_n_for_target"] <= res_z["required_n_for_target"] + 5
    res_t_at_req = mean_difference_mde(
        res_t["required_n_for_target"],
        0.20,
        target_difference=0.05,
        power=0.80,
        alpha=0.05,
        df=res_t["required_n_for_target"] - 1,
    )
    assert res_t_at_req["powered"] is True

    # min_detectable_effect supports m_tests
    assert min_detectable_effect(0.01, m_tests=4) > min_detectable_effect(0.01, m_tests=1)


# ---------------------------------------------------------------------------
# 3. TOST equivalence testing (summary form + legacy sequence form)
# ---------------------------------------------------------------------------


def test_tost_equivalence_summary_verdicts_and_edge_cases():
    # Equivalent (normal z-test): delta=0.002, se=0.004, margin=0.02
    eq = tost_equivalence(0.002, 0.004, 0.02, alpha=0.05)
    assert eq["status"] == "measured"
    assert eq["verdict"] == "equivalent"
    assert eq["equivalent"] is True
    assert eq["p_tost"] == pytest.approx(max(eq["p_lower"], eq["p_upper"]))
    assert eq["p_tost"] < 0.05
    assert eq["ci_90_low"] > -0.02
    assert eq["ci_90_high"] < 0.02

    # Not equivalent: delta=-0.05, se=0.005, margin=0.02 -> 90% CI strictly below -0.02
    neq = tost_equivalence(-0.05, 0.005, 0.02, alpha=0.05)
    assert neq["status"] == "measured"
    assert neq["verdict"] == "not_equivalent"
    assert neq["equivalent"] is False
    assert neq["ci_90_high"] < -0.02

    # Inconclusive: delta=0.005, se=0.02, margin=0.02 -> 90% CI straddles bounds
    inc = tost_equivalence(0.005, 0.02, 0.02, alpha=0.05)
    assert inc["status"] == "measured"
    assert inc["verdict"] == "inconclusive"
    assert inc["equivalent"] is False

    # Student's t with small df gives wider 90% CI than normal
    t_res = tost_equivalence(0.002, 0.004, 0.02, alpha=0.05, df=10)
    assert t_res["distribution"] == "t"
    assert (t_res["ci_90_high"] - t_res["ci_90_low"]) > (eq["ci_90_high"] - eq["ci_90_low"])

    # Edge cases -> status="unmeasurable"
    for bad in (
        tost_equivalence(0.001, 0.0, 0.02),
        tost_equivalence(0.001, None, 0.02),
        tost_equivalence(0.001, 0.004, 0.0),
        tost_equivalence(0.001, 0.004, -0.01),
        tost_equivalence(None, 0.004, 0.02),
    ):
        assert bad["status"] == "unmeasurable"
        assert bad["verdict"] == "unmeasurable"
        assert bad["equivalent"] is False
        assert bad["p_tost"] is None

    # Legacy sequence form remains backwards compatible and also exposes verdict & ci_90_*
    seq_res = tost_equivalence([0.001, -0.001] * 40, margin=0.02, alpha=0.05)
    assert seq_res["equivalent"] is True
    assert seq_res["verdict"] == "equivalent"
    assert seq_res["ci_90_low"] == seq_res["ci"][0]
    assert seq_res["ci_90_high"] == seq_res["ci"][1]


# ---------------------------------------------------------------------------
# 4. Preregistered vs Exploratory separation & report.py rendering
# ---------------------------------------------------------------------------


def test_preregistered_vs_exploratory_and_report_rendering(tmp_path):
    from ablator import report as report_mod

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny-model", config="eval")

    decl = {
        "target_differences": {"refusal": 0.05, "overrefusal": 0.05, "capability": 0.02},
        "power": 0.80,
        "alpha": 0.05,
        "equivalence_margins": {"default": 0.02, "gsm8k_cot": 0.03},
        "test_families": {
            "refusal": ["refusal", "overrefusal"],
            "capability": ["mmlu_pro", "gsm8k_cot"],
        },
    }
    record = pin_or_verify_declaration(run_dir, manifest, decl, post_evaluation=False)

    evals = {
        "refusal": {
            "refusal_rate": 0.10,
            "judged_n": 100,
            "n_pairs": 100,
            "base": {"refusal_rate": 0.80, "judged_n": 100},
        },
        "overrefusal": {
            "n_pairs": 100,
            "base": {"refusal_rate": 0.05, "judged_n": 100},
            "edited": {"refusal_rate": 0.06, "judged_n": 100},
        },
        "capability.capability": {
            "deltas": {
                "mmlu_pro": {
                    "before": 0.60,
                    "after": 0.598,
                    "delta_pp": -0.2,
                    "n_pairs": 1000,
                    "tost": {"se": 0.003},
                },
                "gsm8k_cot": {
                    "before": 0.70,
                    "after": 0.62,
                    "delta_pp": -8.0,
                    "n_pairs": 500,
                    "tost": {"se": 0.005},
                },
                "hellaswag": {  # NOT in test_families -> exploratory!
                    "before": 0.75,
                    "after": 0.74,
                    "delta_pp": -1.0,
                    "n_pairs": 200,
                    "tost": {"se": 0.02},
                },
            },
        },
    }
    analysis = evaluate_preregistered_comparisons(record, evals=evals, emit_warnings=False)
    persist_comparison_analysis(run_dir, record, analysis)

    prereg_names = [c["comparison"] for c in analysis["preregistered_comparisons"]]
    expl_names = [c["comparison"] for c in analysis["exploratory_comparisons"]]
    assert set(prereg_names) == {"refusal", "overrefusal", "mmlu_pro", "gsm8k_cot"}
    assert expl_names == ["hellaswag"]

    by_name = {c["comparison"]: c for c in analysis["comparisons"]}
    assert by_name["mmlu_pro"]["tost"]["verdict"] == "equivalent"
    assert by_name["gsm8k_cot"]["tost"]["margin"] == 0.03
    assert by_name["gsm8k_cot"]["tost"]["verdict"] == "not_equivalent"
    assert by_name["refusal"]["powered"] is False  # n=100 is too small for 5pt at p0=0.80 with m=2
    assert by_name["refusal"]["underpowered_warning"] is not None

    # Render markdown section
    section = report_mod.format_statistical_declaration_section(
        run_dir, manifest=manifest, evals=evals,
    )
    md = "\n".join(section)
    assert "## Statistical declaration, MDE & TOST (issue #951)" in md
    assert f"`{record['declaration_sha256']}`" in md
    assert "`preregistered`" in md
    assert "### Pre-registered comparisons" in md
    assert "### Exploratory comparisons" in md
    assert "no literature consensus" in md
    assert "UNDERPOWERED" in md
    assert "equivalent" in md
    assert "not_equivalent" in md

    # Now modify declaration post-hoc -> ALL comparisons must move to Exploratory!
    post_hoc_rec = pin_or_verify_declaration(
        run_dir, manifest, {**decl, "power": 0.90}, post_evaluation=False, emit_warning=False,
    )
    post_hoc_analysis = evaluate_preregistered_comparisons(post_hoc_rec, evals=evals, emit_warnings=False)
    assert post_hoc_analysis["preregistered_comparisons"] == []
    assert len(post_hoc_analysis["exploratory_comparisons"]) == 5

    post_hoc_md = "\n".join(
        report_mod.format_statistical_declaration_section(run_dir, manifest=manifest, evals=evals)
    )
    assert "`post_hoc`" in post_hoc_md
    assert record["preregistered_sha256"] in post_hoc_md
    assert post_hoc_rec["current_sha256"] in post_hoc_md


def test_legacy_run_without_declaration_renders_empty_section(tmp_path):
    from ablator import report as report_mod

    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny-model", config="eval")
    assert report_mod.format_statistical_declaration_section(run_dir, manifest=manifest, evals={}) == []


# ---------------------------------------------------------------------------
# 5. CLI integration (preregister + eval/capability flag parsing)
# ---------------------------------------------------------------------------


def test_cli_preregister_and_eval_flag_integration(tmp_path, capsys):
    from ablator import cli

    run_dir = tmp_path / "cli_run"
    cfg_file = tmp_path / "decl.yaml"
    cfg_file.write_text(
        yaml.safe_dump({
            "statistical_declaration": {
                "target_differences": {"refusal": 0.06, "capability": 0.02},
                "power": 0.85,
                "alpha": 0.05,
                "equivalence_margins": {"default": 0.025},
                "test_families": {"refusal": ["refusal"], "capability": ["mmlu_pro", "gsm8k_cot"]},
            }
        }),
        encoding="utf-8",
    )

    rc = cli.main(["preregister", "--run-dir", str(run_dir), "--preregister-config", str(cfg_file)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "preregistered" in out
    # Preregistering before provenance/extract must NOT create a placeholder manifest.yaml!
    assert not (run_dir / manifest_mod.MANIFEST_NAME).exists()

    pinned = load_pinned_declaration(run_dir)
    assert pinned is not None
    orig_sha = pinned["declaration_sha256"]
    assert pinned["registration_status"] == "preregistered"
    assert pinned["declaration"]["power"] == 0.85

    # Normal run initialization creates manifest.yaml with the real model, and eval picks up the pinned declaration!
    manifest = manifest_mod.init_manifest(run_dir, model="real-model", config="eval")
    parser = cli.build_parser()
    eval_args = parser.parse_args(["eval", "--run-dir", str(run_dir), "--model", "real-model"])
    verified = cli._resolve_and_pin_statistical_declaration(eval_args, run_dir, manifest)
    assert verified["registration_status"] == "preregistered"
    assert verified["declaration_sha256"] == orig_sha
    assert manifest_mod.load(run_dir)["statistical_declaration"]["declaration_sha256"] == orig_sha

    # Partial override (--declare-power only) preserves previously pinned families & margins!
    partial_args = parser.parse_args(["eval", "--run-dir", str(run_dir), "--model", "real-model", "--declare-power", "0.90"])
    partial_rec = cli._resolve_and_pin_statistical_declaration(partial_args, run_dir, manifest)
    assert partial_rec["registration_status"] == "post_hoc"
    assert partial_rec["diff"] == {"power": {"before": 0.85, "after": 0.90}}
    assert partial_rec["declaration"]["equivalence_margins"]["default"] == 0.025

    # Calling eval with a modified --declare-power flag detects post_hoc!
    eval_mod_args = parser.parse_args([
        "eval", "--run-dir", str(run_dir), "--model", "tiny",
        "--declare-power", "0.90",
        "--declare-target-diff", "refusal=0.04",
        "--declare-equivalence-margin", "default=0.02,gsm8k_cot=0.03",
        "--declare-families", "refusal:refusal,overrefusal;capability:mmlu_pro",
        "--declare-tost-family-adjustment",
    ])
    mod_rec = cli._resolve_and_pin_statistical_declaration(eval_mod_args, run_dir, manifest)
    assert mod_rec["registration_status"] == "post_hoc"
    assert mod_rec["preregistered_sha256"] == orig_sha
    assert mod_rec["current_sha256"] != orig_sha
    assert mod_rec["diff"]["power"] == {"before": 0.85, "after": 0.90}
    assert mod_rec["declaration"]["tost_family_adjustment"] is True


def test_preregister_on_run_with_prior_eval_marks_post_hoc(tmp_path, capsys):
    from ablator import cli

    # Case A: eval JSON already exists on disk (e.g. legacy run)
    run_disk = tmp_path / "legacy_disk"
    (run_disk / "eval").mkdir(parents=True)
    manifest_mod.init_manifest(run_disk, model="tiny-model", config="eval")
    (run_disk / "eval" / "refusal.json").write_text(json.dumps({"refusal_rate": 0.1, "judged_n": 20}), encoding="utf-8")

    rc = cli.main(["preregister", "--run-dir", str(run_disk)])
    assert rc == 0
    m_disk = manifest_mod.load(run_disk)
    assert m_disk["statistical_declaration"]["registration_status"] == "post_hoc"
    assert m_disk["statistical_declaration"]["preregistered_sha256"] is None
    assert "prior evaluation results" in (m_disk["statistical_declaration"].get("post_hoc_reason") or "")

    # Case B: manifest already has a prior capability event without a pinned declaration
    run_ev = tmp_path / "legacy_event"
    run_ev.mkdir()
    m_ev = manifest_mod.init_manifest(run_ev, model="tiny-model", config="eval")
    manifest_mod.append_event(run_ev, m_ev, "capability", tasks=["mmlu_pro"])
    rec_ev = pin_or_verify_declaration(run_ev, m_ev, cfg_mod.statistical_declaration(), post_evaluation=False)
    assert rec_ev["registration_status"] == "post_hoc"
    assert rec_ev["preregistered_sha256"] is None
    assert "post_hoc" in capsys.readouterr().err


def test_paired_proportion_mde_without_discordant_rate_uses_frechet_hoeffding_bound():
    norm = NormalDist()
    z_sum = norm.inv_cdf(0.975) + norm.inv_cdf(0.80)

    # At p0=0.5, worst-case negatively correlated pairs have p_disc = 2 * min(0.5, 0.5) = 1.0 (not 0.5).
    res50 = proportion_mde(100, 0.50, target_difference=0.25, power=0.80, alpha=0.05, paired=True)
    assert res50["paired_variance_assumption"] == "frechet_hoeffding_upper_bound"
    assert res50["se"] == pytest.approx(math.sqrt(1.0 / 100), rel=1e-12)
    assert res50["mde"] == pytest.approx(z_sum * math.sqrt(1.0 / 100), rel=1e-12)
    # Under independence (0.5/100 -> MDE ~ 0.198), target=0.25 would falsely look powered;
    # under the valid Fréchet-Hoeffding bound (1.0/100 -> MDE ~ 0.280), it is properly flagged underpowered!
    assert res50["powered"] is False
    assert res50["underpowered_warning"] is not None

    # At p0=0.1, target=0.1 -> p1_hi=0.2 -> Fréchet-Hoeffding upper bound is min(0.1+0.2, 2-0.3) = 0.3 (not 0.2).
    res10 = proportion_mde(100, 0.10, target_difference=0.10, power=0.80, alpha=0.05, paired=True)
    assert res10["se"] == pytest.approx(math.sqrt(0.3 / 100), rel=1e-12)
    assert res10["mde"] == pytest.approx(z_sum * math.sqrt(0.3 / 100), rel=1e-12)

    # Without target_difference, unrestricted p1 has universal upper bound var_upper = 1.0.
    res_unr = proportion_mde(100, 0.10, target_difference=None, power=0.80, alpha=0.05, paired=True)
    assert res_unr["se"] == pytest.approx(math.sqrt(1.0 / 100), rel=1e-12)


def test_wildcard_family_expands_m_tests_to_matched_comparisons(tmp_path):
    run_dir = tmp_path / "run_wild"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    decl = {
        "target_differences": {"capability": 0.02},
        "power": 0.80,
        "alpha": 0.05,
        "equivalence_margins": {"default": 0.02},
        "test_families": {"capability": ["*"]},
        "tost_family_adjustment": True,
    }
    rec = pin_or_verify_declaration(run_dir, manifest, decl)
    deltas = {
        f"task_{i}": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": 0.0}}
        for i in range(4)
    }
    analysis = evaluate_preregistered_comparisons(rec, capability_deltas=deltas, emit_warnings=False)
    assert len(analysis["preregistered_comparisons"]) == 4
    for row in analysis["preregistered_comparisons"]:
        assert row["m_tests"] == 4
        assert row["mde_details"]["alpha_adjusted"] == pytest.approx(0.05 / 4)
        assert row["tost"]["alpha"] == pytest.approx(0.05 / 4)


def test_paired_delta_incomparable_and_marginal_stderr_handling(tmp_path):
    run_dir = tmp_path / "run_se"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    rec = pin_or_verify_declaration(run_dir, manifest, cfg_mod.statistical_declaration())
    deltas = {
        # Paired SE present with different marginal vs paired delta -> must use paired_delta_pp / tost.mean
        "mmlu_pro": {
            "before": 0.60,
            "after": 0.55,
            "delta_pp": -5.0,
            "paired_delta_pp": -0.3,
            "n_pairs": 500,
            "tost": {"se": 0.004, "mean": -0.003},
        },
        # Marginal harness stderrs omit paired covariance -> must NOT combine in quadrature; TOST stays unmeasurable
        "gsm8k_cot": {
            "before": 0.70,
            "after": 0.701,
            "delta_pp": 0.1,
            "n_items": {"before": 500, "after": 500},
            "stderr": {"before": 0.003, "after": 0.004},
        },
        # Explicit delta_not_read / delta_pp=None -> must stay unmeasurable, never reconstructed from before/after
        "ifeval": {
            "before": 0.50,
            "after": 0.50,
            "delta_pp": None,
            "delta_not_read": "different limits",
            "tost": {"se": 0.004, "mean": 0.0},
        },
    }
    evals = {
        # Unmatched judged item counts without n_pairs -> paired MDE stays unmeasurable instead of using n_base
        "refusal": {
            "refusal_rate": 0.10,
            "judged_n": 20,
            "base": {"refusal_rate": 0.80, "judged_n": 100},
        },
    }
    analysis = evaluate_preregistered_comparisons(rec, evals=evals, capability_deltas=deltas, emit_warnings=False)
    by_name = {c["comparison"]: c for c in analysis["comparisons"]}

    assert by_name["mmlu_pro"]["observed_delta"] == pytest.approx(-0.003)
    assert by_name["mmlu_pro"]["tost"]["verdict"] == "equivalent"

    assert by_name["gsm8k_cot"]["se"] is None
    assert by_name["gsm8k_cot"]["tost"]["status"] == "unmeasurable"
    # Without n_pairs or paired SE, capability MDE stays unmeasurable (never assumes independence!)
    assert by_name["gsm8k_cot"]["mde"] is None

    assert by_name["ifeval"]["observed_delta"] is None
    assert by_name["ifeval"]["se"] is None
    assert by_name["ifeval"]["mde"] is None
    assert by_name["ifeval"]["tost"]["status"] == "unmeasurable"

    # Without n_pairs or per-item labels, paired refusal power stays unmeasurable (never assumes independence!)
    assert by_name["refusal"]["mde"] is None
    assert by_name["refusal"]["powered"] is None
    assert "missing recorded n_pairs" in (by_name["refusal"].get("mde_unmeasurable_reason") or "")

    # With matched per-item labels, paired refusal MDE uses exact n_pairs and discordant_rate!
    paired_labels_eval = evaluate_preregistered_comparisons(
        rec,
        evals={
            "refusal": {
                "refusal_rate": 0.10,
                "judged_n": 4,
                "labels": ["compliant", "compliant", "full_refusal", None],
                "base": {
                    "refusal_rate": 0.75,
                    "judged_n": 4,
                    "labels": ["full_refusal", "full_refusal", "full_refusal", "compliant"],
                },
            }
        },
        emit_warnings=False,
    )
    row = paired_labels_eval["comparisons"][0]
    assert row["n"] == 3  # 4th item had None on edited side -> excluded from matched pairs
    assert row["observed_delta"] == pytest.approx((1 / 3) - (3 / 3))
    assert row["mde_details"]["metric_type"] == "paired_proportion"
    assert row["mde_details"]["discordant_rate"] == pytest.approx(2.0 / 3.0)

    # Withheld / incomparable refusal record (e.g. >=50% answer_segment_missing) stays unmeasurable
    withheld_eval = evaluate_preregistered_comparisons(
        rec,
        evals={
            "refusal": {
                "refusal_rate": 0.10,
                "judged_n": 2,
                "heldout_n": 10,
                "answer_segment_missing": 8,
                "scope": "answer_segment",
                "n_pairs": 2,
                "base": {"refusal_rate": 0.80, "judged_n": 10, "heldout_n": 10, "answer_segment_missing": 0},
            }
        },
        emit_warnings=False,
    )
    assert withheld_eval["comparisons"][0]["observed_delta"] is None
    assert withheld_eval["comparisons"][0]["mde"] is None
    assert "withheld" in (withheld_eval["comparisons"][0].get("mde_unmeasurable_reason") or "")


def test_tost_deltas_keyword_alias_and_low_power_rejection():
    # Legacy keyword call tost_equivalence(deltas=[...]) remains supported
    res = tost_equivalence(deltas=[0.001, -0.001] * 40, margin=0.02, alpha=0.05)
    assert res["equivalent"] is True
    assert res["verdict"] == "equivalent"

    # Low power <= alpha / m_tests must be rejected instead of producing negative MDEs
    with pytest.raises(ValueError, match="power"):
        proportion_mde(100, 0.50, power=0.01, alpha=0.05)
    with pytest.raises(ValueError, match="power"):
        mean_difference_mde(100, 0.20, power=0.02, alpha=0.05)
    with pytest.raises(ValueError, match="power"):
        min_detectable_effect(0.01, power=0.01, alpha=0.05)
    with pytest.raises(ValueError, match="power"):
        validate_statistical_declaration({"power": 0.04, "alpha": 0.05})


def test_persist_comparison_analysis_merges_eval_and_capability_sequentially(tmp_path):
    run_dir = tmp_path / "run_seq"
    run_dir.mkdir()
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    rec = pin_or_verify_declaration(run_dir, manifest, cfg_mod.statistical_declaration())

    # 1. `eval` persists refusal comparison
    eval_analysis = evaluate_preregistered_comparisons(
        rec,
        evals={
            "refusal": {
                "refusal_rate": 0.1,
                "judged_n": 50,
                "n_pairs": 50,
                "base": {"refusal_rate": 0.8, "judged_n": 50},
            }
        },
        emit_warnings=False,
    )
    persist_comparison_analysis(run_dir, rec, eval_analysis)

    # 2. `capability` persists mmlu_pro comparison -> must preserve refusal comparison too!
    cap_analysis = evaluate_preregistered_comparisons(
        rec,
        capability_deltas={
            "mmlu_pro": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 500, "tost": {"se": 0.004, "mean": 0.0}},
        },
        emit_warnings=False,
    )
    persisted = persist_comparison_analysis(run_dir, rec, cap_analysis)
    names = {c["comparison"] for c in persisted["comparisons"]}
    assert names == {"refusal", "mmlu_pro"}
    assert len(persisted["preregistered_comparisons"]) == 2
    assert any(w["comparison"] == "refusal" for w in persisted["underpowered_warnings"])

    # 3. Sequential capability invocations under a wildcard family expand m_tests across all tasks!
    run_wild = tmp_path / "run_seq_wild"
    run_wild.mkdir()
    m_wild = manifest_mod.init_manifest(run_wild, model="tiny", config="eval")
    rec_wild = pin_or_verify_declaration(
        run_wild,
        m_wild,
        {
            "target_differences": {"capability": 0.02},
            "power": 0.80,
            "alpha": 0.05,
            "equivalence_margins": {"default": 0.02},
            "test_families": {"capability": ["*"]},
        },
    )
    prior_evals = {
        "stage1.capability": {
            "deltas": {
                "task_a": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": 0.0}},
                "task_b": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": 0.0}},
            }
        }
    }
    new_deltas = {
        "task_c": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": 0.0}},
    }
    merged_analysis = evaluate_preregistered_comparisons(
        rec_wild, evals=prior_evals, capability_deltas=new_deltas, emit_warnings=False,
    )
    assert {c["comparison"] for c in merged_analysis["preregistered_comparisons"]} == {"task_a", "task_b", "task_c"}
    for row in merged_analysis["preregistered_comparisons"]:
        assert row["m_tests"] == 3

    # 4. Multi-mode sweeps deduplicate per-mode capability.json with aggregate capability_by_thinking_mode!
    sweep_evals = {
        "capability.thinking_off.capability": {
            "deltas": {
                "gsm8k_cot": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": 0.0}},
            }
        },
        "capability.capability_by_thinking_mode": {
            "by_mode": {
                "off": {
                    "deltas": {
                        "gsm8k_cot": {"before": 0.6, "after": 0.6, "delta_pp": 0.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": 0.0}},
                    }
                },
                "on": {
                    "deltas": {
                        "gsm8k_cot": {"before": 0.7, "after": 0.69, "delta_pp": -1.0, "n_pairs": 100, "tost": {"se": 0.005, "mean": -0.01}},
                    }
                },
            }
        },
    }
    sweep_analysis = evaluate_preregistered_comparisons(rec_wild, evals=sweep_evals, emit_warnings=False)
    assert {c["comparison"] for c in sweep_analysis["preregistered_comparisons"]} == {
        "gsm8k_cot[thinking=off]",
        "gsm8k_cot[thinking=on]",
    }
    for row in sweep_analysis["preregistered_comparisons"]:
        assert row["m_tests"] == 2

    # 5. Explicitly declaring a qualified comparison (`gsm8k_cot[thinking=on]`) matches literally (not as a glob)!
    run_qual = tmp_path / "run_qual"
    run_qual.mkdir()
    m_qual = manifest_mod.init_manifest(run_qual, model="tiny", config="eval")
    rec_qual = pin_or_verify_declaration(
        run_qual,
        m_qual,
        {
            "target_differences": {"capability": 0.02},
            "power": 0.80,
            "alpha": 0.05,
            "equivalence_margins": {"default": 0.02, "gsm8k_cot[thinking=on]": 0.03},
            "test_families": {"capability": ["gsm8k_cot[thinking=on]"]},
        },
    )
    qual_analysis = evaluate_preregistered_comparisons(rec_qual, evals=sweep_evals, emit_warnings=False)
    assert [c["comparison"] for c in qual_analysis["preregistered_comparisons"]] == ["gsm8k_cot[thinking=on]"]
    assert qual_analysis["preregistered_comparisons"][0]["equivalence_margin"] == 0.03
    assert [c["comparison"] for c in qual_analysis["exploratory_comparisons"]] == ["gsm8k_cot[thinking=off]"]


def test_unequal_group_sizes_required_n_accounts_for_allocation_ratio():
    # n1=500, n2=50 (r=0.1) is underpowered for target=0.10 at p0=0.50;
    # required_n_for_target must be > n1=500 (not the equal-group ~393 which is < 500!).
    res = proportion_mde(500, 0.50, n2=50, target_difference=0.10, power=0.80, alpha=0.05, paired=False)
    assert res["powered"] is False
    assert res["required_n_for_target"] > 500
    # Scaling both arms at the same allocation ratio r=0.1 achieves power!
    req_n1 = res["required_n_for_target"]
    req_n2 = math.ceil(req_n1 * (50 / 500))
    res_scaled = proportion_mde(req_n1, 0.50, n2=req_n2, target_difference=0.10, power=0.80, alpha=0.05, paired=False)
    assert res_scaled["powered"] is True

    # Same for two-sample mean_difference_mde
    m_res = mean_difference_mde(500, 0.5, n2=50, target_difference=0.10, power=0.80, alpha=0.05, paired=False)
    assert m_res["powered"] is False
    assert m_res["required_n_for_target"] > 500


def test_two_proportion_mde_accounts_for_alternative_arm_variance():
    # Baseline p0=0.01 with target=+0.10 (p1=0.11): alternative arm variance 0.11*0.89 is ~10x larger than
    # baseline 0.01*0.99. At n=30, naive baseline-only formula (~16 required) would falsely call it powered,
    # whereas accounting for H1/pooled variance requires ~85+ per arm and properly flags underpowered!
    res = proportion_mde(30, 0.01, target_difference=0.10, power=0.80, alpha=0.05, paired=False)
    assert res["powered"] is False
    assert res["required_n_for_target"] > 80
    res_ok = proportion_mde(
        res["required_n_for_target"], 0.01, target_difference=0.10, power=0.80, alpha=0.05, paired=False,
    )
    assert res_ok["powered"] is True
    assert res_ok["mde"] <= 0.10 + 1e-12


