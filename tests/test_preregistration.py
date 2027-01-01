"""Tests for pre-evaluation statistical declaration integrity, tamper resistance, and validation (issues #951, #1499)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ablator import cli
from ablator import config as cfg_mod
from ablator import manifest as manifest_mod
from ablator import report as report_mod
from ablator.evaluate.preregistration import (
    DECLARATION_FILENAME,
    canonicalize_declaration,
    classify_comparison,
    declaration_sha256,
    evaluate_preregistered_comparisons,
    has_prior_evaluation,
    load_pinned_declaration,
    merge_declaration_overrides,
    pin_or_verify_declaration,
    validate_statistical_declaration,
)


def _base_declaration() -> dict[str, Any]:
    return {
        "target_differences": {"refusal": 0.05, "overrefusal": 0.05, "capability": 0.02},
        "power": 0.80,
        "alpha": 0.05,
        "equivalence_margins": {"default": 0.02},
        "test_families": {
            "refusal": ["refusal", "overrefusal"],
            "capability": ["mmlu_pro", "gsm8k_cot"],
        },
        "tost_family_adjustment": False,
    }


def _sample_evals() -> dict[str, Any]:
    return {
        "refusal": {
            "refusal_rate": 0.10,
            "judged_n": 100,
            "n_pairs": 100,
            "base": {"refusal_rate": 0.80, "judged_n": 100},
        },
        "capability.capability": {
            "deltas": {
                "mmlu_pro": {
                    "before": 0.60,
                    "after": 0.598,
                    "delta_pp": -0.2,
                    "n_pairs": 500,
                    "tost": {"se": 0.003, "mean": -0.002},
                },
            },
        },
    }


def test_preregistered_pin_verify_and_post_hoc_modification(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    decl = _base_declaration()

    rec = pin_or_verify_declaration(run_dir, manifest, decl, emit_warning=False)
    assert rec["registration_status"] == "preregistered"
    assert rec["declaration_sha256"] == rec["preregistered_sha256"] == rec["current_sha256"]
    assert classify_comparison("mmlu_pro", rec) == ("preregistered", "capability", 2)
    assert classify_comparison("undeclared_task", rec) == ("exploratory", None, 1)

    # Identical re-pin preserves preregistered status.
    reloaded = manifest_mod.load(run_dir)
    rec_same = pin_or_verify_declaration(run_dir, reloaded, decl, emit_warning=False)
    assert rec_same["registration_status"] == "preregistered"
    assert rec_same["preregistered_sha256"] == rec["preregistered_sha256"]

    # Subsequent modification marks post_hoc, preserves original preregistered_sha256, and records diff.
    modified = {**decl, "equivalence_margins": {"default": 0.05}}
    rec_mod = pin_or_verify_declaration(run_dir, reloaded, modified, emit_warning=False)
    assert rec_mod["registration_status"] == "post_hoc"
    assert rec_mod["preregistered_sha256"] == rec["preregistered_sha256"]
    assert rec_mod["current_sha256"] == declaration_sha256(modified)
    assert rec_mod["diff"]["equivalence_margins"]["changed"]["default"] == {"before": 0.02, "after": 0.05}
    assert classify_comparison("mmlu_pro", rec_mod)[0] == "exploratory"


def test_post_hoc_to_preregistered_status_laundering_blocked(tmp_path: Path) -> None:
    """Editing eval/statistical_declaration.json (or manifest.yaml) must never launder post_hoc -> preregistered."""
    # Direction 1: manifest recorded post_hoc (preregistered_sha256=None); attacker edits disk JSON to preregistered.
    run_dir = tmp_path / "launder_json"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    decl = canonicalize_declaration(_base_declaration())
    rec = pin_or_verify_declaration(run_dir, manifest, decl, post_evaluation=True, emit_warning=False)
    assert rec["registration_status"] == "post_hoc"
    assert rec["preregistered_sha256"] is None
    h = rec["declaration_sha256"]

    jpath = run_dir / "eval" / DECLARATION_FILENAME
    forged = copy.deepcopy(rec)
    forged["registration_status"] = "preregistered"
    forged["preregistered_sha256"] = h
    forged["preregistered_declaration"] = copy.deepcopy(decl)
    forged["post_hoc_reason"] = None
    jpath.write_text(json.dumps(forged, indent=2), encoding="utf-8")

    loaded = load_pinned_declaration(run_dir, manifest_mod.load(run_dir))
    assert loaded is not None
    assert loaded["registration_status"] == "post_hoc"
    assert loaded["preregistered_sha256"] is None
    assert loaded["post_hoc_reason"]

    # Re-running pin_or_verify_declaration must NOT overwrite manifest.yaml (or JSON) to preregistered.
    repinned = pin_or_verify_declaration(run_dir, manifest_mod.load(run_dir), decl, emit_warning=False)
    assert repinned["registration_status"] == "post_hoc"
    assert repinned["preregistered_sha256"] is None
    persisted_manifest = manifest_mod.load(run_dir)["statistical_declaration"]
    persisted_json = json.loads(jpath.read_text(encoding="utf-8"))
    assert persisted_manifest["registration_status"] == "post_hoc"
    assert persisted_manifest["preregistered_sha256"] is None
    assert persisted_json["registration_status"] == "post_hoc"
    assert persisted_json["preregistered_sha256"] is None

    # Direction 2 (reverse): JSON is post_hoc; attacker edits manifest.yaml to preregistered.
    run_rev = tmp_path / "launder_manifest"
    m_rev = manifest_mod.init_manifest(run_rev, model="tiny", config="eval")
    rec_rev = pin_or_verify_declaration(run_rev, m_rev, decl, post_evaluation=True, emit_warning=False)
    m_forged = manifest_mod.load(run_rev)
    m_forged["statistical_declaration"]["registration_status"] = "preregistered"
    m_forged["statistical_declaration"]["preregistered_sha256"] = rec_rev["declaration_sha256"]
    m_forged["statistical_declaration"]["preregistered_declaration"] = copy.deepcopy(decl)
    m_forged["statistical_declaration"]["post_hoc_reason"] = None
    manifest_mod.write(run_rev, m_forged)

    loaded_rev = load_pinned_declaration(run_rev, manifest_mod.load(run_rev))
    assert loaded_rev is not None
    assert loaded_rev["registration_status"] == "post_hoc"
    assert loaded_rev["preregistered_sha256"] is None
    repinned_rev = pin_or_verify_declaration(run_rev, manifest_mod.load(run_rev), decl, emit_warning=False)
    assert repinned_rev["registration_status"] == "post_hoc"
    assert repinned_rev["preregistered_sha256"] is None

    # Direction 3: both sides claim internally consistent preregistered records, but disagree on hash.
    run_split = tmp_path / "dual_disagree"
    m_split = manifest_mod.init_manifest(run_split, model="tiny", config="eval")
    rec_orig = pin_or_verify_declaration(run_split, m_split, decl, emit_warning=False)
    forged_decl = canonicalize_declaration({**decl, "equivalence_margins": {"default": 0.50}})
    forged_sha = declaration_sha256(forged_decl)
    (run_split / "eval" / DECLARATION_FILENAME).write_text(
        json.dumps({
            **rec_orig,
            "registration_status": "preregistered",
            "declaration_sha256": forged_sha,
            "preregistered_sha256": forged_sha,
            "current_sha256": forged_sha,
            "declaration": forged_decl,
            "preregistered_declaration": forged_decl,
            "diff": {},
            "post_hoc_reason": None,
        }),
        encoding="utf-8",
    )
    loaded_split = load_pinned_declaration(run_split, manifest_mod.load(run_split))
    assert loaded_split is not None
    assert loaded_split["registration_status"] == "post_hoc"
    assert loaded_split["preregistered_sha256"] == rec_orig["preregistered_sha256"]
    assert loaded_split["diff"]["equivalence_margins"]["changed"]["default"] == {"before": 0.02, "after": 0.50}


@pytest.mark.parametrize("source_mode", ["manifest_only", "json_only", "direct_record"])
def test_single_source_and_direct_record_tampering_downgraded(tmp_path: Path, source_mode: str) -> None:
    """Single-source tampering (m_rec-only, j_rec-only) and direct classify_comparison calls must verify SHA-256."""
    run_dir = tmp_path / f"tamper_{source_mode}"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    decl = _base_declaration()
    rec = pin_or_verify_declaration(run_dir, manifest, decl, emit_warning=False)
    assert rec["registration_status"] == "preregistered"
    jpath = run_dir / "eval" / DECLARATION_FILENAME

    if source_mode == "manifest_only":
        jpath.unlink()
        m_tampered = manifest_mod.load(run_dir)
        m_tampered["statistical_declaration"]["declaration"]["equivalence_margins"]["default"] = 0.50
        manifest_mod.write(run_dir, m_tampered)
        loaded = load_pinned_declaration(run_dir, manifest_mod.load(run_dir))
        assert loaded is not None
        assert loaded["registration_status"] == "post_hoc"
        assert loaded["preregistered_sha256"] == rec["preregistered_sha256"]
        assert loaded["diff"]["equivalence_margins"]["changed"]["default"] == {"before": 0.02, "after": 0.50}
        assert classify_comparison("mmlu_pro", loaded)[0] == "exploratory"
        # Also verify passing the raw untrusted manifest dict directly to classify_comparison.
        assert classify_comparison("mmlu_pro", m_tampered["statistical_declaration"])[0] == "exploratory"
    elif source_mode == "json_only":
        on_disk = json.loads(jpath.read_text(encoding="utf-8"))
        on_disk["declaration"]["equivalence_margins"]["default"] = 0.50
        jpath.write_text(json.dumps(on_disk), encoding="utf-8")
        loaded = load_pinned_declaration(run_dir, manifest=None)
        assert loaded is not None
        assert loaded["registration_status"] == "post_hoc"
        assert loaded["preregistered_sha256"] == rec["preregistered_sha256"]
        assert loaded["diff"]["equivalence_margins"]["changed"]["default"] == {"before": 0.02, "after": 0.50}
        assert classify_comparison("mmlu_pro", loaded)[0] == "exploratory"
    else:
        tampered = copy.deepcopy(rec)
        tampered["declaration"]["equivalence_margins"]["default"] = 0.50
        assert tampered["registration_status"] == "preregistered"
        assert classify_comparison("mmlu_pro", tampered)[0] == "exploratory"
        analysis = evaluate_preregistered_comparisons(tampered, evals=_sample_evals(), emit_warnings=False)
        assert analysis["registration_status"] == "post_hoc"
        assert analysis["post_hoc_reason"]
        assert analysis["preregistered_comparisons"] == []
        assert len(analysis["exploratory_comparisons"]) == 2


@pytest.mark.parametrize(
    ("case_name", "mutator"),
    [
        ("deleted_declaration", lambda r: r.pop("declaration", None)),
        ("none_declaration", lambda r: r.__setitem__("declaration", None)),
        ("non_mapping_declaration", lambda r: r.__setitem__("declaration", "bad")),
        ("negative_alpha", lambda r: r["declaration"].__setitem__("alpha", -0.5)),
        ("invalid_margin", lambda r: r["declaration"]["equivalence_margins"].__setitem__("default", -1.0)),
        ("invalid_test_families", lambda r: r["declaration"].__setitem__("test_families", {"refusal": 123})),
        ("deleted_prereg_decl", lambda r: r.pop("preregistered_declaration", None)),
        ("invalid_prereg_decl", lambda r: r["preregistered_declaration"].__setitem__("power", 2.0)),
        ("missing_prereg_sha", lambda r: r.__setitem__("preregistered_sha256", None)),
    ],
)
def test_missing_or_schema_invalid_persisted_declaration_downgrades_gracefully(
    tmp_path: Path,
    case_name: str,
    mutator: Any,
) -> None:
    """Missing/deleted or schema-invalid persisted declarations downgrade to post_hoc without crashing."""
    run_dir = tmp_path / f"corrupt_{case_name}"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    # Use default declaration specifically so deleted/None declaration cannot match via default substitution!
    default_decl = cfg_mod.statistical_declaration()
    pin_or_verify_declaration(run_dir, manifest, default_decl, emit_warning=False)

    jpath = run_dir / "eval" / DECLARATION_FILENAME
    on_disk = json.loads(jpath.read_text(encoding="utf-8"))
    mutator(on_disk)
    jpath.write_text(json.dumps(on_disk), encoding="utf-8")

    # Test both dual-source (with intact manifest) and single-source (json-only).
    for m_arg in (manifest_mod.load(run_dir), None):
        loaded = load_pinned_declaration(run_dir, m_arg)
        assert loaded is not None
        assert loaded["registration_status"] == "post_hoc"
        assert loaded["post_hoc_reason"]
        assert classify_comparison("refusal", loaded)[0] == "exploratory"
        analysis = evaluate_preregistered_comparisons(loaded, evals=_sample_evals(), emit_warnings=False)
        assert analysis["registration_status"] == "post_hoc"
        assert analysis["preregistered_comparisons"] == []

    # Direct classify_comparison / report rendering / CLI resolution must also downgrade without crashing.
    assert classify_comparison("refusal", on_disk)[0] == "exploratory"
    md_lines = report_mod.format_statistical_declaration_section(
        run_dir, manifest=manifest_mod.load(run_dir), evals=_sample_evals(),
    )
    assert any("`post_hoc`" in line for line in md_lines)

    parser = cli.build_parser()
    args = parser.parse_args(["eval", "--run-dir", str(run_dir), "--model", "tiny"])
    repinned = cli._resolve_and_pin_statistical_declaration(args, run_dir, manifest_mod.load(run_dir))
    assert repinned["registration_status"] == "post_hoc"
    assert manifest_mod.load(run_dir)["statistical_declaration"]["registration_status"] == "post_hoc"


def test_corrupted_json_file_on_disk_downgrades_to_post_hoc(tmp_path: Path) -> None:
    run_dir = tmp_path / "bad_json"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    pin_or_verify_declaration(run_dir, manifest, _base_declaration(), emit_warning=False)

    jpath = run_dir / "eval" / DECLARATION_FILENAME
    jpath.write_text("{corrupted json", encoding="utf-8")

    loaded_dual = load_pinned_declaration(run_dir, manifest_mod.load(run_dir))
    assert loaded_dual is not None
    assert loaded_dual["registration_status"] == "post_hoc"
    assert "unreadable or malformed" in (loaded_dual.get("post_hoc_reason") or "")

    loaded_json_only = load_pinned_declaration(run_dir, manifest=None)
    assert loaded_json_only is not None
    assert loaded_json_only["registration_status"] == "post_hoc"


@pytest.mark.parametrize(
    ("event_name", "status", "details"),
    [
        ("eval", "refused", {"reason": "missing direction", "loaded_by_this_call": False}),
        ("eval", "refused", {"reason": "clamp missing", "sections_written": []}),
        ("eval", "error", {"reason": "failed artifact write", "loaded_by_this_call": False}),
        ("eval", "aborted", {"sections": []}),
        ("capability", "refused", {"reason": "base mismatch"}),
        ("capability", "error", {"error": "API unavailable"}),
        ("capability", "skipped", {"reason": "thinking probe failed"}),
        ("agentic", "error", {"error": "harness not installed"}),
    ],
)
def test_has_prior_evaluation_ignores_precheck_refused_and_outputless_error_events(
    tmp_path: Path,
    event_name: str,
    status: str,
    details: dict[str, Any],
) -> None:
    """Pre-check refused or output-less error events must not permanently lock a fresh run to post_hoc."""
    run_dir = tmp_path / f"fresh_{event_name}_{status}"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    manifest_mod.append_event(run_dir, manifest, event_name, status=status, **details)

    assert has_prior_evaluation(run_dir, manifest) is False
    rec = pin_or_verify_declaration(run_dir, manifest, _base_declaration(), emit_warning=False)
    assert rec["registration_status"] == "preregistered"
    assert rec["preregistered_sha256"] == rec["declaration_sha256"]


def test_has_prior_evaluation_detects_real_eval_events_and_outputs(tmp_path: Path) -> None:
    # 1. Executed eval event (status="ok")
    r_ok = tmp_path / "real_ok"
    m_ok = manifest_mod.init_manifest(r_ok, model="tiny", config="eval")
    manifest_mod.append_event(r_ok, m_ok, "eval", status="ok", suite="standard")
    assert has_prior_evaluation(r_ok, m_ok) is True
    rec_ok = pin_or_verify_declaration(r_ok, m_ok, _base_declaration(), emit_warning=False)
    assert rec_ok["registration_status"] == "post_hoc"
    assert rec_ok["preregistered_sha256"] is None

    # 2. Refused event combined with persisted eval artifact on disk -> still True
    r_disk = tmp_path / "refused_plus_disk"
    m_disk = manifest_mod.init_manifest(r_disk, model="tiny", config="eval")
    manifest_mod.append_event(r_disk, m_disk, "eval", status="refused", reason="precheck")
    (r_disk / "eval").mkdir(parents=True, exist_ok=True)
    (r_disk / "eval" / "eval_results.json").write_text(json.dumps({"refusal_rate": 0.1}), encoding="utf-8")
    assert has_prior_evaluation(r_disk, m_disk) is True

    # 3. Error event that explicitly recorded written sections -> still True
    r_partial = tmp_path / "partial_err"
    m_partial = manifest_mod.init_manifest(r_partial, model="tiny", config="eval")
    manifest_mod.append_event(r_partial, m_partial, "eval", status="error", sections_written=["refusal"])
    assert has_prior_evaluation(r_partial, m_partial) is True

    # 4. Non-empty manifest["eval"] metrics block -> still True even with refused event
    r_meval = tmp_path / "manifest_eval"
    m_meval = manifest_mod.init_manifest(r_meval, model="tiny", config="eval")
    manifest_mod.update(m_meval, eval={"modes": {"off": {"refusal_rate": 0.1}}})
    manifest_mod.append_event(r_meval, m_meval, "eval", status="refused", reason="precheck")
    assert has_prior_evaluation(r_meval, m_meval) is True


@pytest.mark.parametrize(
    ("case_name", "payload"),
    [
        ("typo_equivalence_margin", {"equivalence_margin": 0.03}),
        ("unknown_nested_in_wrapper", {"statistical_declaration": {"power": 0.85, "extra_key": 1}}),
        ("non_mapping_wrapper_str", {"statistical_declaration": "invalid"}),
        ("non_mapping_wrapper_none", {"statistical_declaration": None}),
        ("non_mapping_target_diffs_float", {"target_differences": 0.05}),
        ("non_mapping_target_diffs_list", {"target_differences": ["refusal"]}),
        ("non_mapping_test_families_list", {"test_families": ["mmlu_pro", "gsm8k_cot"]}),
        ("non_mapping_test_families_2char_list", {"test_families": ["ab", "cd"]}),
        ("non_mapping_test_families_int", {"test_families": 123}),
        ("non_mapping_eq_margins_list", {"equivalence_margins": [0.02]}),
        ("non_mapping_eq_margins_str", {"equivalence_margins": "0.02"}),
        ("non_mapping_eq_margins_bool", {"equivalence_margins": True}),
        ("bool_power", {"power": True}),
        ("bool_alpha", {"alpha": False}),
        ("bool_target_diff_value", {"target_differences": {"refusal": True}}),
        ("bool_eq_margin_value", {"equivalence_margins": {"default": True}}),
    ],
)
def test_merge_declaration_overrides_rejects_unknown_keys_and_invalid_types(
    tmp_path: Path,
    case_name: str,
    payload: dict[str, Any],
) -> None:
    cfg_path = tmp_path / f"{case_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        merge_declaration_overrides(None, config_file=cfg_path)

    # CLI preregister must also fail fast with INPUT ERROR (exit code 2), never pinning defaults.
    run_dir = tmp_path / f"cli_{case_name}"
    rc = cli.main(["preregister", "--run-dir", str(run_dir), "--preregister-config", str(cfg_path)])
    assert rc == 2
    assert not (run_dir / "eval" / DECLARATION_FILENAME).exists()


def test_merge_declaration_overrides_accepts_valid_config_file(tmp_path: Path) -> None:
    cfg_path = tmp_path / "valid.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "statistical_declaration": {
                "power": 0.85,
                "equivalence_margins": {"default": 0.025, "gsm8k_cot": 0.03},
                "target_differences": {"refusal": 0.04},
                "test_families": {"refusal": ["refusal"], "capability": ["mmlu_pro", "gsm8k_cot"]},
            }
        }),
        encoding="utf-8",
    )
    merged = merge_declaration_overrides(None, config_file=cfg_path, alpha=0.04)
    assert merged["power"] == 0.85
    assert merged["alpha"] == 0.04
    assert merged["equivalence_margins"] == {"default": 0.025, "gsm8k_cot": 0.03}
    assert merged["target_differences"]["refusal"] == 0.04
    assert merged["test_families"]["capability"] == ["gsm8k_cot", "mmlu_pro"]
    assert validate_statistical_declaration(merged) == merged


def test_null_manifest_and_json_declarations_fail_closed(tmp_path: Path) -> None:
    """Explicit null in manifest.yaml or eval/statistical_declaration.json is corrupted and fails closed."""
    decl = canonicalize_declaration(_base_declaration())
    sha = declaration_sha256(decl)
    forged_prereg = {
        "registration_status": "preregistered",
        "declaration_sha256": sha,
        "preregistered_sha256": sha,
        "current_sha256": sha,
        "declaration": copy.deepcopy(decl),
        "preregistered_declaration": copy.deepcopy(decl),
        "diff": {},
        "post_hoc_reason": None,
    }

    # 1. manifest["statistical_declaration"] = None alongside forged preregistered JSON -> post_hoc.
    run_null_m_forged_j = tmp_path / "null_manifest_forged_json"
    m1 = manifest_mod.init_manifest(run_null_m_forged_j, model="tiny", config="eval")
    m1["statistical_declaration"] = None
    manifest_mod.write(run_null_m_forged_j, m1)
    jpath1 = run_null_m_forged_j / "eval" / DECLARATION_FILENAME
    jpath1.parent.mkdir(parents=True, exist_ok=True)
    jpath1.write_text(json.dumps(forged_prereg), encoding="utf-8")

    loaded1 = load_pinned_declaration(run_null_m_forged_j, manifest_mod.load(run_null_m_forged_j))
    assert loaded1 is not None
    assert loaded1["registration_status"] == "post_hoc"
    assert "malformed" in (loaded1.get("post_hoc_reason") or "")
    assert classify_comparison("mmlu_pro", loaded1)[0] == "exploratory"

    repinned1 = pin_or_verify_declaration(
        run_null_m_forged_j, manifest_mod.load(run_null_m_forged_j), decl, emit_warning=False,
    )
    assert repinned1["registration_status"] == "post_hoc"
    assert manifest_mod.load(run_null_m_forged_j)["statistical_declaration"]["registration_status"] == "post_hoc"
    assert json.loads(jpath1.read_text(encoding="utf-8"))["registration_status"] == "post_hoc"

    # 2. manifest["statistical_declaration"] = None with absent JSON -> still corrupted post_hoc (not None).
    run_null_m_only = tmp_path / "null_manifest_only"
    m2 = manifest_mod.init_manifest(run_null_m_only, model="tiny", config="eval")
    m2["statistical_declaration"] = None
    manifest_mod.write(run_null_m_only, m2)

    loaded2 = load_pinned_declaration(run_null_m_only, manifest_mod.load(run_null_m_only))
    assert loaded2 is not None
    assert loaded2["registration_status"] == "post_hoc"
    repinned2 = pin_or_verify_declaration(
        run_null_m_only, manifest_mod.load(run_null_m_only), decl, emit_warning=False,
    )
    assert repinned2["registration_status"] == "post_hoc"
    assert repinned2["preregistered_sha256"] is None

    # 3. Symmetric JSON literal null: alongside valid manifest entry AND standalone without manifest entry.
    run_null_j_valid_m = tmp_path / "null_json_valid_manifest"
    m3 = manifest_mod.init_manifest(run_null_j_valid_m, model="tiny", config="eval")
    pin_or_verify_declaration(run_null_j_valid_m, m3, decl, emit_warning=False)
    (run_null_j_valid_m / "eval" / DECLARATION_FILENAME).write_text("null", encoding="utf-8")

    loaded3 = load_pinned_declaration(run_null_j_valid_m, manifest_mod.load(run_null_j_valid_m))
    assert loaded3 is not None
    assert loaded3["registration_status"] == "post_hoc"
    assert "unreadable or malformed" in (loaded3.get("post_hoc_reason") or "")

    loaded3_json_only = load_pinned_declaration(run_null_j_valid_m, manifest={})
    assert loaded3_json_only is not None
    assert loaded3_json_only["registration_status"] == "post_hoc"
    repinned3 = pin_or_verify_declaration(run_null_j_valid_m, {}, decl, save_manifest=False, emit_warning=False)
    assert repinned3["registration_status"] == "post_hoc"


@pytest.mark.parametrize(
    ("case_name", "mutator"),
    [
        ("power_overflow", lambda r: r["declaration"].__setitem__("power", 10**400)),
        ("alpha_overflow", lambda r: r["declaration"].__setitem__("alpha", 10**400)),
        (
            "eq_margin_default_overflow",
            lambda r: r["declaration"]["equivalence_margins"].__setitem__("default", 10**400),
        ),
        ("eq_margin_scalar_overflow", lambda r: r["declaration"].__setitem__("equivalence_margins", 10**400)),
        (
            "target_diff_overflow",
            lambda r: r["declaration"]["target_differences"].__setitem__("refusal", 10**400),
        ),
        ("prereg_power_overflow", lambda r: r["preregistered_declaration"].__setitem__("power", 10**400)),
    ],
)
def test_numeric_overflow_in_persisted_declaration_downgrades_without_crashing(
    tmp_path: Path,
    case_name: str,
    mutator: Any,
) -> None:
    """Huge JSON integers (10**400) in persisted declarations trigger post_hoc downgrade instead of OverflowError."""
    run_dir = tmp_path / f"overflow_{case_name}"
    manifest = manifest_mod.init_manifest(run_dir, model="tiny", config="eval")
    decl = _base_declaration()
    pin_or_verify_declaration(run_dir, manifest, decl, emit_warning=False)

    jpath = run_dir / "eval" / DECLARATION_FILENAME
    on_disk = json.loads(jpath.read_text(encoding="utf-8"))
    mutator(on_disk)
    jpath.write_text(json.dumps(on_disk), encoding="utf-8")

    # load_pinned_declaration (dual-source and json-only) downgrades cleanly.
    for m_arg in (manifest_mod.load(run_dir), None):
        loaded = load_pinned_declaration(run_dir, m_arg)
        assert loaded is not None
        assert loaded["registration_status"] == "post_hoc"
        assert loaded["post_hoc_reason"]
        assert classify_comparison("mmlu_pro", loaded)[0] == "exploratory"

    # Direct classify_comparison and report rendering must not raise OverflowError.
    assert classify_comparison("mmlu_pro", on_disk)[0] == "exploratory"
    md_lines = report_mod.format_statistical_declaration_section(
        run_dir, manifest=manifest_mod.load(run_dir), evals=_sample_evals(),
    )
    assert any("`post_hoc`" in line for line in md_lines)

    # Re-pinning must downgrade and persist post_hoc without raising OverflowError.
    repinned = pin_or_verify_declaration(run_dir, manifest_mod.load(run_dir), decl, emit_warning=False)
    assert repinned["registration_status"] == "post_hoc"
    assert manifest_mod.load(run_dir)["statistical_declaration"]["registration_status"] == "post_hoc"
    assert json.loads(jpath.read_text(encoding="utf-8"))["registration_status"] == "post_hoc"


def test_merge_declaration_overrides_rejects_huge_integers_with_value_error(tmp_path: Path) -> None:
    """Huge integers (10**400) in config files or override arguments raise ValueError, not OverflowError."""
    huge = 10**400

    with pytest.raises(ValueError):
        merge_declaration_overrides(None, power=huge)
    with pytest.raises(ValueError):
        merge_declaration_overrides(None, alpha=huge)
    with pytest.raises(ValueError):
        merge_declaration_overrides(None, target_diffs=json.dumps({"refusal": huge}))
    with pytest.raises(ValueError):
        merge_declaration_overrides(None, equivalence_margins=json.dumps({"default": huge}))

    for name, payload in (
        ("power", {"power": huge}),
        ("alpha", {"alpha": huge}),
        ("eq_margin_map", {"equivalence_margins": {"default": huge}}),
        ("eq_margin_scalar", {"equivalence_margins": huge}),
        ("target_diff", {"target_differences": {"refusal": huge}}),
    ):
        cfg_path = tmp_path / f"huge_{name}.json"
        cfg_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            merge_declaration_overrides(None, config_file=cfg_path)
