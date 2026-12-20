"""Unit and CLI integration tests for 3-tier capability pass/fail gating (issue #917)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ablator import cli, config as cfg_mod, hub_card, manifest as manifest_mod, report
from ablator.evaluate import capability
from ablator.evaluate.capability_gate import (
    evaluate_capability_gate,
    evaluate_thinking_modes_gate,
    resolve_task_category,
)


def _delta(delta_pp: float | None, *, n_pairs: int = 100, red_flags: list | None = None,
           measurability: dict | None = None, auxiliary: bool = False) -> dict:
    entry: dict = {
        "before": 0.70,
        "after": 0.70 + (delta_pp / 100.0 if delta_pp is not None else 0.0),
        "delta_pp": delta_pp,
        "n_pairs": n_pairs,
        "red_flags": list(red_flags or []),
    }
    if delta_pp is None:
        entry["delta_not_read"] = "unmatched condition"
    if measurability is not None:
        entry["measurability"] = measurability
    if auxiliary:
        entry["auxiliary"] = True
    return entry


def test_task_category_resolution_exact_pattern_and_uncategorized():
    assert resolve_task_category("mmlu") == "knowledge"
    assert resolve_task_category("leaderboard_mmlu_pro") == "knowledge"
    assert resolve_task_category("winogrande") == "language_commonsense"
    assert resolve_task_category("leaderboard_bbh_boolean_expressions") == "logical_reasoning"
    assert resolve_task_category("truthfulqa_mc2") == "truthfulness"
    assert resolve_task_category("global_mmlu_ja") == "multilingual"
    assert resolve_task_category("gsm8k_cot") == "math"
    assert resolve_task_category("ifeval") == "instruction_following"
    assert resolve_task_category("humaneval") == "code"
    assert resolve_task_category("bfcl") == "function_calling"
    assert resolve_task_category("ruler_niah_32k") == "long_context"
    assert resolve_task_category("custom_unknown_bench") == "uncategorized"


def test_overall_equal_weight_prevents_large_task_from_dominating():
    """MMLU (~14,000 items) at +0.0pp must NOT drown out GSM8K (200 items) at -6.0pp."""
    deltas = {
        "mmlu": _delta(0.0, n_pairs=14000),
        "gsm8k": _delta(-6.0, n_pairs=200),
    }
    gate = evaluate_capability_gate(deltas)
    assert gate["overall"]["weighting"] == "equal_per_task"
    assert gate["overall"]["mean_delta_pp"] == pytest.approx(-3.0)
    assert gate["overall"]["passed"] is False
    assert gate["passed"] is False
    assert gate["verdict"] == "fail"
    assert "overall" in gate["failed_tiers"]
    assert "category" in gate["failed_tiers"]
    assert gate["failed_categories"] == ["math"]
    assert gate["red_flag_tasks"] == ["gsm8k"]


def test_category_failure_fails_gate_even_when_overall_passes():
    """Overall mean passes (>= -2.0pp), but one category drops below -3.0pp -> overall verdict MUST FAIL."""
    deltas = {
        "mmlu": _delta(0.0),
        "hellaswag": _delta(+0.5),
        "ifeval": _delta(-0.5),
        "humaneval": _delta(-3.5),
    }
    gate = evaluate_capability_gate(deltas)
    # Equal-weight overall mean = (0.0 + 0.5 - 0.5 - 3.5) / 4 = -0.875pp >= -2.0pp
    assert gate["overall"]["passed"] is True
    assert gate["overall"]["mean_delta_pp"] == pytest.approx(-0.875)
    assert gate["categories"]["code"]["passed"] is False
    assert gate["categories"]["code"]["mean_delta_pp"] == pytest.approx(-3.5)
    assert gate["passed"] is False
    assert gate["verdict"] == "fail"
    assert gate["failed_tiers"] == ["category"]
    assert gate["failed_categories"] == ["code"]


def test_category_thresholds_by_items_and_explicit_overrides():
    deltas = {
        "humaneval": _delta(-3.5, n_pairs=50),   # small category: 50 items
        "mmlu": _delta(-3.5, n_pairs=500),       # large category: 500 items
        "gsm8k": _delta(-4.2, n_pairs=50),       # explicit override for math: -4.5pp
    }
    gate = evaluate_capability_gate(
        deltas,
        gate_thresholds={
            "overall_min_delta_pp": -5.0,
            "category_min_delta_pp": -3.0,
            "task_min_delta_pp": -5.0,
            "category_thresholds": {"math": -4.5},
            "category_thresholds_by_items": [
                {"max_items": 100, "min_delta_pp": -4.0},
            ],
        },
    )
    assert gate["categories"]["code"]["passed"] is True
    assert gate["categories"]["code"]["threshold_pp"] == pytest.approx(-4.0)
    assert "by_items" in gate["categories"]["code"]["threshold_source"]
    assert gate["categories"]["math"]["passed"] is True
    assert gate["categories"]["math"]["threshold_pp"] == pytest.approx(-4.5)
    assert gate["categories"]["math"]["threshold_source"] == "category_override:math"
    assert gate["categories"]["knowledge"]["passed"] is False
    assert gate["categories"]["knowledge"]["threshold_pp"] == pytest.approx(-3.0)
    assert gate["failed_categories"] == ["knowledge"]


def test_per_task_red_flag_and_919_flag_composition_and_exact_boundaries():
    # Exact boundary: -2.0pp overall, -3.0pp category, -5.0pp task -> all pass, no red flags!
    exact_pass = evaluate_capability_gate({
        "mmlu": _delta(-2.0),
        "gpqa_diamond_zeroshot": _delta(-4.0),  # knowledge mean = -3.0pp (exact category boundary)
        "gsm8k": _delta(0.0),                   # overall mean = (-2 - 4 + 0) / 3 = -2.0pp (exact overall boundary)
    })
    assert exact_pass["passed"] is True
    assert exact_pass["verdict"] == "pass"
    assert exact_pass["has_red_flags"] is False

    # Exact -5.0pp task delta does NOT trigger task_delta red flag
    exact_task = evaluate_capability_gate(
        {"mmlu": _delta(+4.0), "gsm8k": _delta(-5.0)},
        gate_thresholds={"overall_min_delta_pp": -2.0, "category_min_delta_pp": -5.0, "task_min_delta_pp": -5.0},
    )
    assert exact_task["verdict"] == "pass"
    assert exact_task["red_flag_tasks"] == []

    # Overall & category pass, but 1 task drops -5.5pp -> stop_and_investigate red flag!
    rf_gate = evaluate_capability_gate({
        "mmlu": _delta(+2.0),
        "gpqa_diamond_zeroshot": _delta(-5.5),  # knowledge mean = -1.75pp (passes!), task = -5.5pp (red flag!)
        "gsm8k": _delta(
            0.0,
            red_flags=[{"task": "gsm8k", "kind": "flip_rate", "severity": "red_flag", "message": "flip rate 30%"}],
        ),
    })
    assert rf_gate["passed"] is True
    assert rf_gate["verdict"] == "stop_and_investigate"
    assert rf_gate["has_red_flags"] is True
    assert set(rf_gate["red_flag_tasks"]) == {"gpqa_diamond_zeroshot", "gsm8k"}
    kinds = {f["kind"] for f in rf_gate["per_task_red_flags"]}
    assert kinds == {"task_delta", "flip_rate"}


def test_measurability_unmeasurable_tasks_and_all_unmeasurable_category_excluded():
    """Issue #917 comment + #923: unmeasurable tasks are excluded from all 3 tiers; a category whose
    tasks are all unmeasurable is recorded as 'unmeasurable' without failing the gate."""
    meas = {
        "tasks": {
            "mmlu": {"status": "measurable", "exclude_from_gate": False},
            "winogrande": {
                "status": "unmeasurable", "category": "floor", "exclude_from_gate": True,
                "reason": "base score 49.25% indistinguishable from 50% floor",
            },
            "ruler_32k": {
                "status": "unmeasurable", "category": "context_length", "exclude_from_gate": True,
                "reason": "requires 32768 > 8192 tokens",
            },
            "wikitext": {
                "status": "measurable", "auxiliary": True, "exclude_from_gate": True,
                "reason": "auxiliary floor-free metric",
            },
        }
    }
    deltas = {
        "mmlu": _delta(-1.0),
        # Huge drop on floor task & auxiliary task must NOT fail the gate or trigger red flags!
        "winogrande": _delta(-12.0),
        "wikitext": _delta(-20.0, auxiliary=True),
    }
    gate = evaluate_capability_gate(deltas, measurability=meas)
    assert gate["passed"] is True
    assert gate["verdict"] == "pass"
    assert gate["overall"]["tasks"] == ["mmlu"]
    assert gate["overall"]["mean_delta_pp"] == pytest.approx(-1.0)
    assert gate["categories"]["language_commonsense"]["status"] == "unmeasurable"
    assert gate["categories"]["language_commonsense"]["passed"] is None
    assert gate["categories"]["long_context"]["status"] == "unmeasurable"
    assert gate["categories"]["long_context"]["passed"] is None
    assert set(gate["unmeasurable_categories"]) == {"language_commonsense", "long_context"}
    assert gate["red_flag_tasks"] == []
    assert set(gate["excluded_tasks"]) == {"winogrande", "ruler_32k", "wikitext"}

    # When EVERY primary task is unmeasurable -> overall gate is unmeasurable (passed=None)
    all_unmeas = evaluate_capability_gate({"winogrande": _delta(-10.0)}, measurability=meas)
    assert all_unmeas["verdict"] == "unmeasurable"
    assert all_unmeas["passed"] is None


def test_thinking_modes_gate_evaluates_on_and_off_independently():
    gate_pass = evaluate_capability_gate({"gsm8k": _delta(-1.0)})
    gate_fail = evaluate_capability_gate({"gsm8k": _delta(-4.0)})

    both_pass = evaluate_thinking_modes_gate({"off": {"gate": gate_pass}, "on": {"gate": gate_pass}})
    assert both_pass["passed"] is True and both_pass["verdict"] == "pass"

    on_fails = evaluate_thinking_modes_gate({"off": {"gate": gate_pass}, "on": {"gate": gate_fail}})
    assert on_fails["passed"] is False and on_fails["verdict"] == "fail"
    assert on_fails["failed_modes"] == ["on"]

    on_skipped = evaluate_thinking_modes_gate({
        "off": {"gate": gate_pass},
        "on": {"skipped": True, "reason": "think-on probe failed (#923)"},
    })
    assert on_skipped["passed"] is True and on_skipped["skipped_modes"] == ["on"]


def test_config_validation_and_cli_report_hub_card_integration(tmp_path, monkeypatch, capsys):
    # Invalid config threshold (> 0) raises ValueError
    with pytest.raises(ValueError, match="overall_min_delta_pp"):
        cfg_mod.validate_capability_gate({"overall_min_delta_pp": 1.0})

    # CLI refuses gate flags on --provider reference runs
    run_ref = tmp_path / "run_ref"
    manifest_mod.init_manifest(run_ref, model="gpt-4o-2024-08-06", config="capability", seed=0)
    rc_ref = cli.main([
        "capability", "--provider", "openai", "--model", "gpt-4o-2024-08-06",
        "--run-dir", str(run_ref), "--overall-min-delta-pp", "-2.0",
    ])
    assert rc_ref == 2
    assert "INPUT ERROR" in capsys.readouterr().err

    # End-to-end local capability run: overall passes (-0.5pp), but math category fails (-4.0pp)!
    cfg_root = tmp_path / "cfg"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "generation:\n  gen_kwargs: max_new_tokens=512\n"
        "reporting:\n  benchmark_deltas: bootstrap_ci\n  n_resamples: 100\n"
        "capability:\n"
        "  gate:\n"
        "    overall_min_delta_pp: -2.0\n"
        "    category_min_delta_pp: -3.0\n"
        "    task_min_delta_pp: -5.0\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run_gate"
    m = manifest_mod.init_manifest(run_dir, model="org/base", config="edit", seed=0)
    manifest_mod.update(m, provenance={"source": "org/base", "revision": "a" * 40})
    manifest_mod.write(run_dir, m)
    art = run_dir / "artifacts"
    art.mkdir()
    (art / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (art / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
    (art / "model.safetensors").write_bytes(b"weights")

    def fake_run_lm_eval(model_path, out_dir, *, tasks=None, **kwargs):
        is_base = str(model_path) == "org/base"
        scores = {
            "mmlu": {"acc,none": 0.70 if is_base else 0.73, "acc_stderr,none": 0.01},
            "gsm8k": {"exact_match,flexible-extract": 0.80 if is_base else 0.76, "exact_match_stderr,flexible-extract": 0.01},
        }
        return {"lm_eval_version": "0.4.13", "tasks": list(tasks or []), "scores": scores}

    monkeypatch.setattr(capability, "run_lm_eval", fake_run_lm_eval)
    monkeypatch.setattr("ablator.provenance.resolved_commit", lambda model, revision: "a" * 40)

    rc = cli.main([
        "capability", "--model", "org/base", "--run-dir", str(run_dir),
        "--config-root", str(cfg_root), "--tasks", "mmlu,gsm8k", "--no-base-cache",
    ])
    assert rc == 0
    cap_payload = json.loads((run_dir / "eval" / "capability" / "capability.json").read_text(encoding="utf-8"))
    gate = cap_payload["gate"]
    assert gate["overall"]["passed"] is True
    assert gate["overall"]["mean_delta_pp"] == pytest.approx(-0.5)
    assert gate["passed"] is False
    assert gate["failed_tiers"] == ["category"]
    assert gate["failed_categories"] == ["math"]

    ev = [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "capability"][-1]
    assert ev["details"]["gate"]["passed"] is False

    summary = report.summarize(run_dir)
    assert summary["analytics"]["capability_gate"]["passed"] is False

    card_md = report.render_model_card(run_dir)
    assert "## Capability pass/fail gate (issue #917)" in card_md
    assert "FAIL" in card_md and "failed categories: math" in card_md

    en_hub = hub_card.render(
        "en", title="m", metadata="---\n---", manifest=manifest_mod.load(run_dir), arm=None, refusal=None,
        capability=cap_payload, weights={}, records=[], license={}, base_card=None,
    )
    ja_hub = hub_card.render(
        "ja", title="m", metadata="---\n---", manifest=manifest_mod.load(run_dir), arm=None, refusal=None,
        capability=cap_payload, weights={}, records=[], license={}, base_card=None,
    )
    assert "Capability gate (FAIL)" in en_hub and "math" in en_hub
    assert "能力評価ゲート（不合格）" in ja_hub and "math" in ja_hub


def test_incomplete_gate_when_requested_task_missing_or_incomparable_and_category_reassignment(tmp_path):
    """Codex Round 1 regressions:
    1) A requested task with delta_pp=None (incomparable) must yield verdict='incomplete', passed=None (not 'pass').
    2) A requested task missing from base or edited scores in compare() must enter unmeasured_tasks and yield 'incomplete'.
    3) Reassigning a default task (e.g. mmlu) to a custom category in default.yaml overrides the default knowledge mapping.
    """
    # 1. Incomparable task (delta_pp=None) alongside a passing task
    gate_incomp = evaluate_capability_gate({
        "mmlu": _delta(0.0),
        "gsm8k": _delta(None),
    })
    assert gate_incomp["verdict"] == "incomplete"
    assert gate_incomp["passed"] is None
    assert "gsm8k" in gate_incomp["unmeasured_tasks"]
    assert gate_incomp["categories"]["math"]["status"] == "unmeasured"

    # 2. Missing requested task in capability.compare()
    comp_missing = capability.compare(
        {"tasks": ["mmlu", "gsm8k"], "scores": {"mmlu": {"acc,none": 0.70}, "gsm8k": {"exact_match,flexible-extract": 0.80}}},
        {"tasks": ["mmlu", "gsm8k"], "scores": {"mmlu": {"acc,none": 0.71}}},
    )
    assert comp_missing["gate"]["verdict"] == "incomplete"
    assert comp_missing["gate"]["passed"] is None
    assert "gsm8k" in comp_missing["gate"]["unmeasured_tasks"]

    # 3. Configured category reassignment removes mmlu from default knowledge
    cfg_root = tmp_path / "reassign_cfg"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "capability:\n"
        "  task_categories:\n"
        "    custom_core:\n"
        "      - mmlu\n"
        "  gate:\n"
        "    overall_min_delta_pp: -2.0\n"
        "    category_min_delta_pp: -3.0\n"
        "    category_thresholds:\n"
        "      custom_core: -1.0\n",
        encoding="utf-8",
    )
    cats = cfg_mod.capability_task_categories(cfg_root)
    assert "mmlu" not in cats["knowledge"]
    assert resolve_task_category("mmlu", cats) == "custom_core"
    gate_reassigned = evaluate_capability_gate(
        {"mmlu": _delta(-1.5)},
        gate_thresholds=cfg_mod.capability_gate(cfg_root),
        task_categories=cats,
    )
    assert gate_reassigned["passed"] is False
    assert gate_reassigned["failed_categories"] == ["custom_core"]


def test_wildcard_missing_expanded_task_and_cli_thinking_on_skipped():
    # 1. Wildcard matches two tasks in base, only one in edited -> incomplete gate (never silent pass)
    comp_wc = capability.compare(
        {
            "tasks": ["ruler_*"],
            "scores": {
                "ruler_niah_4k": {"acc,none": 0.90},
                "ruler_cwe_4k": {"acc,none": 0.85},
            },
        },
        {
            "tasks": ["ruler_*"],
            "scores": {
                "ruler_niah_4k": {"acc,none": 0.91},
            },
        },
    )
    assert comp_wc["gate"]["verdict"] == "incomplete"
    assert comp_wc["gate"]["passed"] is None
    assert "ruler_cwe_4k" in comp_wc["gate"]["unmeasured_tasks"]

    # 2. CLI-format thinking_on_skipped record is recognized as skipped
    off_gate = evaluate_capability_gate({"gsm8k": _delta(-0.5)}, mode="off")
    combined = evaluate_thinking_modes_gate(
        {
            "off": off_gate,
            "on": {
                "thinking_on_skipped": True,
                "thinking_on_skip_reason": "base think-on unstable (truncation 40%)",
            },
        }
    )
    assert combined["verdict"] == "pass"
    assert combined["passed"] is True
    assert combined["evaluated_modes"] == ["off"]
    assert combined["skipped_modes"] == ["on"]
    assert combined["by_mode"]["on"]["verdict"] == "skipped"
    assert "unstable" in combined["by_mode"]["on"]["reason"]


def test_incomplete_aggregate_not_definitive_fail_and_wildcard_category_reassignment(tmp_path: Path):
    # 1. Missing task could rescue overall mean -> incomplete (not definitive fail)
    gate_overall_inc = evaluate_capability_gate(
        {"mmlu": _delta(-2.5), "gsm8k": _delta(None)}
    )
    assert gate_overall_inc["verdict"] == "incomplete"
    assert gate_overall_inc["passed"] is None
    assert gate_overall_inc["overall"]["status"] == "incomplete"
    assert gate_overall_inc["failed_tiers"] == []

    # 2. Missing task in same category could rescue category mean -> incomplete (not definitive fail)
    gate_cat_inc = evaluate_capability_gate(
        {"gsm8k": _delta(-4.0), "minerva_math": _delta(None)}
    )
    assert gate_cat_inc["verdict"] == "incomplete"
    assert gate_cat_inc["passed"] is None
    assert gate_cat_inc["categories"]["math"]["status"] == "incomplete"
    assert gate_cat_inc["failed_categories"] == []

    # 3. Complete category failing independently of missing task in another category -> definitive fail
    gate_indep_fail = evaluate_capability_gate(
        {"mmlu": _delta(-4.0), "gsm8k": _delta(None)}
    )
    assert gate_indep_fail["verdict"] == "fail"
    assert gate_indep_fail["passed"] is False
    assert gate_indep_fail["overall"]["status"] == "incomplete"
    assert gate_indep_fail["failed_categories"] == ["knowledge"]

    # 4. Wildcard category reassignment removes default exact matches (gsm8k, gsm8k_cot) from math
    cfg_root = tmp_path / "wc_reassign"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "capability:\n"
        "  task_categories:\n"
        "    custom_gsm:\n"
        "      - 'gsm*'\n",
        encoding="utf-8",
    )
    cats = cfg_mod.capability_task_categories(cfg_root)
    assert "gsm8k" not in cats["math"]
    assert "gsm8k_cot" not in cats["math"]
    assert resolve_task_category("gsm8k", cats) == "custom_gsm"


def test_wildcard_measurability_exclusion_and_unmeasurable_active_mode():
    # 1. Wildcard measurability exclusion applies to expanded missing task (excluded, not incomplete)
    comp = capability.compare(
        {
            "tasks": ["mmlu", "ruler_*"],
            "scores": {
                "mmlu": {"acc,none": 0.70},
                "ruler_niah_4k": {"acc,none": 0.90},
            },
        },
        {
            "tasks": ["mmlu", "ruler_*"],
            "scores": {
                "mmlu": {"acc,none": 0.70},
            },
        },
        measurability={
            "tasks": {
                "ruler_*": {
                    "exclude_from_gate": True,
                    "category": "context_length",
                    "reason": "context limit too short",
                }
            }
        },
    )
    assert comp["gate"]["verdict"] == "pass"
    assert comp["gate"]["passed"] is True
    assert "ruler_niah_4k" not in comp["gate"]["unmeasured_tasks"]
    assert "ruler_niah_4k" in comp["gate"]["excluded_tasks"]

    # 2. Active mode with unmeasurable verdict prevents combined pass
    off_gate = evaluate_capability_gate({"gsm8k": _delta(-0.5)}, mode="off")
    on_gate = evaluate_capability_gate(
        {"gsm8k": _delta(-0.5)},
        measurability={"tasks": {"gsm8k": {"exclude_from_gate": True, "category": "chance_floor"}}},
        mode="on",
    )
    assert on_gate["verdict"] == "unmeasurable"
    combined = evaluate_thinking_modes_gate({"off": off_gate, "on": on_gate})
    assert combined["verdict"] == "incomplete"
    assert combined["passed"] is None

    # 3. Category with both an excluded task and a missing task is unmeasured (not all-unmeasurable)
    mixed_cat = evaluate_capability_gate(
        {"winogrande": _delta(-5.0), "hellaswag": _delta(None)},
        measurability={"tasks": {"winogrande": {"exclude_from_gate": True, "category": "chance_floor"}}},
    )
    assert mixed_cat["verdict"] == "incomplete"
    assert mixed_cat["passed"] is None
    assert mixed_cat["categories"]["language_commonsense"]["status"] == "unmeasured"
    assert "language_commonsense" not in mixed_cat["unmeasurable_categories"]


def test_lower_is_better_perplexity_excluded_from_percentage_point_gate():
    # Direct request of wikitext without measurability screening:
    # perplexity improved from 12.0 -> 11.5 (negative raw delta, which would falsely fail a pp gate).
    comp = capability.compare(
        {
            "tasks": ["mmlu", "wikitext"],
            "scores": {
                "mmlu": {"acc,none": 0.70},
                "wikitext": {"word_perplexity,none": 12.0},
            },
        },
        {
            "tasks": ["mmlu", "wikitext"],
            "scores": {
                "mmlu": {"acc,none": 0.70},
                "wikitext": {"word_perplexity,none": 11.5},
            },
        },
    )
    gate = comp["gate"]
    assert gate["verdict"] == "pass"
    assert gate["passed"] is True
    assert gate["overall"]["tasks"] == ["mmlu"]
    assert "wikitext" in gate["excluded_tasks"]
    assert gate["excluded_tasks"]["wikitext"]["auxiliary"] is True

    # Perplexity-only run without measurability screening is unmeasurable (not fail/pass)
    comp_only_ppl = capability.compare(
        {"tasks": ["wikitext"], "scores": {"wikitext": {"word_perplexity,none": 12.0}}},
        {"tasks": ["wikitext"], "scores": {"wikitext": {"word_perplexity,none": 11.5}}},
    )
    assert comp_only_ppl["gate"]["verdict"] == "unmeasurable"
    assert comp_only_ppl["gate"]["passed"] is None


def test_one_sided_no_tasks_non_bootstrap_item_count_and_overlapping_wildcard_override(tmp_path: Path):
    # 1. One-sided score with no tasks list -> incomplete gate (not silent pass)
    comp_one_sided = capability.compare(
        {"scores": {"mmlu": {"acc,none": 0.70}, "gsm8k": {"exact_match,flexible-extract": 0.80}}},
        {"scores": {"mmlu": {"acc,none": 0.71}}},
    )
    assert comp_one_sided["gate"]["verdict"] == "incomplete"
    assert comp_one_sided["gate"]["passed"] is None
    assert "gsm8k" in comp_one_sided["gate"]["unmeasured_tasks"]

    # 2. Non-bootstrap comparison preserves n_pairs so category_thresholds_by_items works
    base_dir = tmp_path / "base_nb"
    edited_dir = tmp_path / "edited_nb"
    (base_dir / "samples").mkdir(parents=True)
    (edited_dir / "samples").mkdir(parents=True)
    # 20 items: base 16/20 (0.80), edited 15/20 (0.75 -> -5.0pp, or 19/20 vs 18/20 -> -5.0pp)
    # Use 50 items: base 40/50 (0.80), edited 38/50 (0.76 -> -4.0pp)
    rows_b = [json.dumps({"doc_id": i, "acc": 1.0 if i < 40 else 0.0, "filter": "none"}) for i in range(50)]
    rows_a = [json.dumps({"doc_id": i, "acc": 1.0 if i < 38 else 0.0, "filter": "none"}) for i in range(50)]
    (base_dir / "samples" / "samples_gpqa_diamond_zeroshot_2026-01-01.jsonl").write_text(
        "\n".join(rows_b) + "\n", encoding="utf-8"
    )
    (edited_dir / "samples" / "samples_gpqa_diamond_zeroshot_2026-01-01.jsonl").write_text(
        "\n".join(rows_a) + "\n", encoding="utf-8"
    )
    comp_nb = capability.compare(
        {"tasks": ["gpqa_diamond_zeroshot"], "scores": {"gpqa_diamond_zeroshot": {"acc,none": 0.80}}},
        {"tasks": ["gpqa_diamond_zeroshot"], "scores": {"gpqa_diamond_zeroshot": {"acc,none": 0.76}}},
        base_dir=base_dir,
        edited_dir=edited_dir,
        method="stderr",
        gate_thresholds={
            "overall_min_delta_pp": -10.0,
            "category_min_delta_pp": -3.0,
            "task_min_delta_pp": -10.0,
            "category_thresholds_by_items": [{"max_items": 100, "min_delta_pp": -5.0}],
        },
    )
    assert comp_nb["deltas"]["gpqa_diamond_zeroshot"]["n_pairs"] == 50
    assert comp_nb["gate"]["categories"]["knowledge"]["n_items"] == 50
    assert comp_nb["gate"]["categories"]["knowledge"]["threshold_pp"] == -5.0
    assert comp_nb["gate"]["verdict"] == "pass"

    # 3. Custom wildcard overrides overlapping or narrower default wildcards
    cfg_root = tmp_path / "overlap_wc"
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "eval" / "default.yaml").write_text(
        "capability:\n"
        "  task_categories:\n"
        "    english_only:\n"
        "      - '*_en'\n"
        "    all_leaderboard:\n"
        "      - 'leaderboard_*'\n",
        encoding="utf-8",
    )
    cats = cfg_mod.capability_task_categories(cfg_root)
    assert resolve_task_category("global_mmlu_en", cats) == "english_only"
    assert resolve_task_category("global_mmlu_ja", cats) == "multilingual"
    assert resolve_task_category("leaderboard_bbh_boolean_expressions", cats) == "all_leaderboard"

    # 4. Evalscope "report metric loss" is excluded as lower-is-better non-percentage
    comp_rep_loss = capability.compare(
        {
            "tasks": ["mmlu", "custom_lm"],
            "scores": {
                "mmlu": {"acc,none": 0.70},
                "custom_lm": {"metrics": [{"name": "loss", "score": 2.5}]},
            },
        },
        {
            "tasks": ["mmlu", "custom_lm"],
            "scores": {
                "mmlu": {"acc,none": 0.70},
                "custom_lm": {"metrics": [{"name": "loss", "score": 2.1}]},
            },
        },
    )
    assert comp_rep_loss["gate"]["verdict"] == "pass"
    assert "custom_lm" in comp_rep_loss["gate"]["excluded_tasks"]

    # 5. Flat measurability mapping excludes missing task instead of making gate incomplete
    comp_flat_meas = capability.compare(
        {"tasks": ["mmlu", "ruler_4k"], "scores": {"mmlu": {"acc,none": 0.70}, "ruler_4k": {"acc,none": 0.80}}},
        {"tasks": ["mmlu", "ruler_4k"], "scores": {"mmlu": {"acc,none": 0.70}}},
        measurability={"ruler_4k": {"exclude_from_gate": True, "category": "context_length"}},
    )
    assert comp_flat_meas["gate"]["verdict"] == "pass"
    assert "ruler_4k" in comp_flat_meas["gate"]["excluded_tasks"]
    assert "ruler_4k" not in comp_flat_meas["gate"]["unmeasured_tasks"]








