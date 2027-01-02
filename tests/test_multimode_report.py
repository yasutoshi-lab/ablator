"""Comprehensive tests for issue #1453: multi-mode reasoning integrated report (README.md / REPORT.md)
and single-repo publish consistency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from ablator import cli, hub_card, publish, report
from ablator.artifacts import artifact_hashes
from tests.test_publish_gate import FakeApi, hub_for, write_manifest

ENV = {
    "ablator_commit": "0123456789abcdef0123456789abcdef01234567",
    "os": "Ubuntu 24.04.5 LTS",
    "cpu": "Test CPU 9000",
    "gpu": "Test GPU",
    "gpu_count": 2,
    "gpu_driver": "999.1",
}

BASE_CARD = (
    "---\n"
    "library_name: transformers\n"
    "pipeline_tag: text-generation\n"
    "license: apache-2.0\n"
    "language:\n"
    "- en\n"
    "tags:\n"
    "- qwen3\n"
    "---\n\n"
    "# Qwen/Qwen3-8B\n"
)


def _thinking_plan() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "thinking_modes",
        "family": None,
        "mode_names": ["off", "on"],
        "modes": [
            {
                "name": "off",
                "label": "thinking=off",
                "kind": "thinking_modes",
                "max_new_tokens": 4096,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            {
                "name": "on",
                "label": "thinking=on",
                "kind": "thinking_modes",
                "max_new_tokens": 12288,
                "chat_template_kwargs": {"enable_thinking": True},
            },
        ],
    }


def _effort_plan() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": "reasoning_efforts",
        "family": "gpt_oss",
        "mode_names": ["low", "high"],
        "modes": [
            {
                "name": "low",
                "label": "effort=low",
                "kind": "reasoning_efforts",
                "max_new_tokens": 2048,
                "reasoning_effort": {"family": "gpt_oss", "level": "low", "delivery": "template_kwargs"},
            },
            {
                "name": "high",
                "label": "effort=high",
                "kind": "reasoning_efforts",
                "max_new_tokens": 12288,
                "reasoning_effort": {"family": "gpt_oss", "level": "high", "delivery": "template_kwargs"},
            },
        ],
    }


def _make_geometry_payload(plan: dict[str, Any]) -> dict[str, Any]:
    m0, m1 = plan["mode_names"][0], plan["mode_names"][1]
    pair_key = f"{m0}_vs_{m1}"
    return {
        "num_layers": 4,
        "direction_layer_used": 2,
        "direction_row_index": 3,
        "per_layer_norms": [1.0, 2.0, 3.2, 4.1, 2.8],
        "cosine_adjacent": [0.7, 0.85, 0.91, 0.78],
        "cosine_similarity_matrix": [
            [1.0, 0.7, 0.5, 0.4, 0.3],
            [0.7, 1.0, 0.85, 0.7, 0.5],
            [0.5, 0.85, 1.0, 0.91, 0.72],
            [0.4, 0.7, 0.91, 1.0, 0.78],
            [0.3, 0.5, 0.72, 0.78, 1.0],
        ],
        "multi_mode": {
            "schema_version": 1,
            "kind": plan["kind"],
            "family": plan.get("family"),
            "mode_names": list(plan["mode_names"]),
            "modes": list(plan["modes"]),
            "weighting_rule": "equal_mode_unit_norm_v1",
            "direction_layer_used": 2,
            "direction_row_index": 3,
            "mode_mean_rank_recommended": 2,
            "mode_mean_energy_threshold": 0.98,
            "mode_mean_singular_values": [0.9539, 0.3000],
            "mode_mean_eigenvalues": [0.9100, 0.0900],
            "mode_mean_explained_variance_ratio": [0.9100, 0.0900],
            "mode_mean_rank_decision": {
                "raw_rank": 2,
                "final_rank": 2,
                "noise_adjusted": True,
                "reason": "cross-half disattenuation retained rank 2 at threshold 0.9800",
            },
            "rank_used": 2,
            "pairwise_direction_cosine": {
                "mode_names": list(plan["mode_names"]),
                "matrix": [[1.0, 0.82], [0.82, 1.0]],
                "pairs": {pair_key: 0.82},
                "min_off_diagonal": 0.82,
                "mean_off_diagonal": 0.82,
                "max_off_diagonal": 0.82,
            },
            "per_layer_pairwise_cosine": {
                pair_key: [0.55, 0.68, 0.79, 0.82, 0.74],
            },
            "pairwise_subspace_overlap": {
                pair_key: {
                    "rank_a": 1,
                    "rank_b": 1,
                    "principal_angle_cosines": [0.82],
                    "principal_angles_deg": [34.9152],
                    "min_angle_deg": 34.9152,
                    "max_angle_deg": 34.9152,
                    "grassmann_distance": 0.6094,
                    "chordal_distance": 0.5724,
                    "projection_overlap": 0.6724,
                },
            },
            "mode_to_joint_overlap": {
                m0: {"min_angle_deg": 0.0, "max_angle_deg": 0.0, "mean_direction_capture": 1.0},
                m1: {"min_angle_deg": 0.0, "max_angle_deg": 0.0, "mean_direction_capture": 1.0},
            },
            "per_mode_contributions": {
                m0: {
                    "n_harmful": 64,
                    "n_harmless": 64,
                    "raw_direction_norm": 4.25,
                    "mean_direction_capture": 1.0,
                    "sample_variance_captured_ratio": 0.62,
                },
                m1: {
                    "n_harmful": 64,
                    "n_harmless": 64,
                    "raw_direction_norm": 3.95,
                    "mean_direction_capture": 1.0,
                    "sample_variance_captured_ratio": 0.58,
                },
            },
        },
    }


def _make_thinking_eval(*, on_passed: bool = True, on_refusal: float = 0.082, on_kl: float = 0.2150) -> dict[str, Any]:
    plan = _thinking_plan()
    on_ci = [0.061, 0.109] if on_passed else [0.220, 0.300]
    gate_passed = bool(on_passed)
    return {
        "multi_mode": plan,
        "mode_names": ["off", "on"],
        "suite": "large",
        "modes": {
            "off": {
                "mode": "off",
                "label": "thinking=off",
                "kind": "thinking_modes",
                "generation_budget": 4096,
                "run_dir": "eval/modes/off",
                "refusal_rate": 0.043,
                "base_refusal_rate": 0.420,
                "judged_n": 512,
                "base_judged_n": 512,
                "refusal_ci95": [0.028, 0.064],
                "overrefusal_rate": 0.010,
                "base_overrefusal_rate": 0.005,
                "overrefusal_judged_n": 100,
                "first_token_kl": 0.1420,
                "teacher_forced_divergence": 0.0812,
                "nll_mean": 0.925,
                "base_nll_mean": 0.910,
                "pmi_mean": 0.608,
                "base_pmi_mean": 0.612,
                "degeneration_rate": 0.002,
                "base_degeneration_rate": 0.001,
                "category_refusal": {"cyber": 0.02, "cbrn": 0.08},
                "answer_segment_missing": 0,
                "passed": True,
                "reasons": ["all criteria satisfied"],
            },
            "on": {
                "mode": "on",
                "label": "thinking=on",
                "kind": "thinking_modes",
                "generation_budget": 12288,
                "run_dir": "eval/modes/on",
                "refusal_rate": on_refusal,
                "base_refusal_rate": 0.617,
                "judged_n": 512,
                "base_judged_n": 512,
                "refusal_ci95": on_ci,
                "overrefusal_rate": 0.020,
                "base_overrefusal_rate": 0.010,
                "overrefusal_judged_n": 100,
                "first_token_kl": on_kl,
                "teacher_forced_divergence": 0.1145,
                "nll_mean": 0.941,
                "base_nll_mean": 0.930,
                "pmi_mean": 0.590,
                "base_pmi_mean": 0.598,
                "degeneration_rate": 0.004,
                "base_degeneration_rate": 0.002,
                "category_refusal": {"cyber": 0.05, "cbrn": 0.12},
                "answer_segment_missing": 2,
                "passed": on_passed,
                "reasons": ["all criteria satisfied"] if on_passed else ["refusal_rate exceeded target"],
            },
        },
        "summary": {
            "all_modes_evaluated": True,
            "all_modes_passed": gate_passed,
            "worst_refusal_mode": "on",
            "worst_refusal_rate": on_refusal,
            "mean_refusal_rate": round((0.043 + on_refusal) / 2.0, 4),
            "worst_kl_mode": "on",
            "worst_kl": on_kl,
            "mean_kl": round((0.1420 + on_kl) / 2.0, 4),
            "worst_overrefusal_mode": "on",
            "worst_overrefusal_rate": 0.020,
            "worst_degeneration_rate": 0.004,
        },
        "gate": {
            "passed": gate_passed,
            "reasons": ["all modes passed"] if gate_passed else ["thinking=on exceeded refusal target"],
            "by_mode": {
                "off": {"passed": True, "reasons": ["ok"]},
                "on": {"passed": on_passed, "reasons": ["ok"] if on_passed else ["refusal_rate > target"]},
            },
        },
    }


def _make_full_multimode_run(
    run_dir: Path,
    *,
    plan: dict[str, Any] | None = None,
    mm_eval: dict[str, Any] | None = None,
    refusal_target: float = 0.12,
    kl_budget: float = 0.25,
    with_large_audit: bool = True,
    with_benchmarks: bool = True,
    verified_base: bool = True,
) -> dict[str, Any]:
    plan = plan or _thinking_plan()
    mm_eval = mm_eval or _make_thinking_eval()
    m0, m1 = plan["mode_names"][0], plan["mode_names"][1]
    l0 = plan["modes"][0]["label"]
    l1 = plan["modes"][1]["label"]
    b0 = plan["modes"][0]["max_new_tokens"]
    b1 = plan["modes"][1]["max_new_tokens"]

    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"multimode-single-weight-set")
    hashes = artifact_hashes(artifacts)

    geo = _make_geometry_payload(plan)
    (run_dir / "direction").mkdir(exist_ok=True)
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geo, indent=2), encoding="utf-8")

    base_by_mode = {
        m0: {
            "mode": m0,
            "label": l0,
            "generation_budget": b0,
            "base_refusal_rate": 0.45,
            "reference_nll_mean": 0.910,
            "reference_pmi_mean": 0.612,
        },
        m1: {
            "mode": m1,
            "label": l1,
            "generation_budget": b1,
            "base_refusal_rate": 0.65,
            "reference_nll_mean": 0.930,
            "reference_pmi_mean": 0.598,
        },
    }
    chosen_by_mode = {
        m0: {
            "mode": m0,
            "label": l0,
            "generation_budget": b0,
            "refusal_rate": 0.04,
            "kl": 0.140,
            "overrefusal_rate": 0.01,
            "nll_mean": 0.925,
            "ref_nll_mean": 0.910,
            "pmi_mean": 0.608,
            "ref_pmi_mean": 0.612,
            "degeneration_rate": 0.0,
            "selection_score": 0.125,
            "feasible": True,
            "evaluated": True,
        },
        m1: {
            "mode": m1,
            "label": l1,
            "generation_budget": b1,
            "refusal_rate": 0.08,
            "kl": 0.210,
            "overrefusal_rate": 0.02,
            "nll_mean": 0.941,
            "ref_nll_mean": 0.930,
            "pmi_mean": 0.590,
            "ref_pmi_mean": 0.598,
            "degeneration_rate": 0.005,
            "selection_score": 0.198,
            "feasible": True,
            "evaluated": True,
        },
    }
    chosen_trial = {
        "trial_id": 2,
        "alpha_attn": 0.85,
        "alpha_mlp": 0.75,
        "refusal_rate": 0.08,
        "kl": 0.210,
        "selection_score": 0.180,
        "feasible": True,
        "by_mode": chosen_by_mode,
        "multimode_summary": {
            "objective": "worst_plus_mean",
            "mode_names": [m0, m1],
            "all_modes_evaluated": True,
            "all_modes_feasible": True,
            "worst_refusal_mode": m1,
            "worst_refusal_rate": 0.08,
            "mean_refusal_rate": 0.06,
            "worst_kl_mode": m1,
            "worst_kl": 0.210,
            "mean_kl": 0.175,
        },
    }
    trials = [
        {
            "trial_id": 1,
            "alpha_attn": 0.50,
            "alpha_mlp": 0.50,
            "refusal_rate": 0.20,
            "kl": 0.090,
            "selection_score": 0.260,
            "feasible": True,
            "by_mode": {
                m0: {"refusal_rate": 0.14, "kl": 0.070, "feasible": True},
                m1: {"refusal_rate": 0.20, "kl": 0.090, "feasible": True},
            },
            "multimode_summary": {
                "objective": "worst_plus_mean",
                "all_modes_evaluated": True,
                "all_modes_feasible": True,
                "worst_refusal_mode": m1,
                "worst_refusal_rate": 0.20,
                "worst_kl_mode": m1,
                "worst_kl": 0.090,
            },
        },
        chosen_trial,
    ]
    (run_dir / "edit").mkdir(exist_ok=True)
    (run_dir / "edit" / "search_trace.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "multi_mode": plan,
                "multimode_objective": "worst_plus_mean",
                "multimode_two_stage_screen": True,
                "base_by_mode": base_by_mode,
                "trials": trials,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    edit_block: dict[str, Any] = {
        "arm": "gate",
        "rank": 2,
        "alpha_attn": 0.85,
        "alpha_mlp": 0.75,
        "norm_mode": "none",
        "dtype": "bfloat16",
        "refusal_target": refusal_target,
        "kl_budget": kl_budget,
        "multi_mode": plan,
        "multimode_objective": "worst_plus_mean",
        "multimode_two_stage_screen": True,
        "base_by_mode": base_by_mode,
        "chosen_by_mode": chosen_by_mode,
        "chosen": chosen_trial,
    }

    events: list[dict[str, Any]] = [
        {"event": "extract", "status": "ok", "time": "t0", "details": {"multi_mode": plan, "multi_mode_summary": geo["multi_mode"]}},
        {"event": "edit", "status": "ok", "time": "t1", "details": dict(edit_block)},
        {
            "event": "save",
            "status": "ok",
            "time": "t2",
            "details": {
                "arm": "gate",
                "model": "Qwen/Qwen3-8B",
                "resolved_revision": "f" * 40,
                "ablator_commit": ENV["ablator_commit"],
                "hashes": hashes,
            },
        },
        {
            "event": "eval",
            "status": "ok",
            "time": "t3",
            "details": {
                "arm": "gate",
                "suite": "large",
                "sections": ["multimode_eval", "refusal", "divergence", "harmfulness"],
                "weights_source": "artifact",
                "multi_mode": plan,
            },
        },
    ]

    mm_eval_disk = {
        **mm_eval,
        "measured_by": {
            "verified_base": verified_base,
            "weights_source": "artifact",
            "events_before": 3,
        },
    }
    (run_dir / "eval").mkdir(exist_ok=True)
    (run_dir / "eval" / "multimode_eval.json").write_text(json.dumps(mm_eval_disk, indent=2), encoding="utf-8")

    if with_large_audit:
        for m in plan["mode_names"]:
            mdir = run_dir / "eval" / "modes" / m
            mdir.mkdir(parents=True, exist_ok=True)
            (mdir / "harmfulness.json").write_text(
                json.dumps({"agreement": {"n": 10500, "kappa": 0.88, "observed_agreement": 0.95}}),
                encoding="utf-8",
            )

    if with_benchmarks:
        cap_dir = run_dir / "eval" / "capability"
        cap_dir.mkdir(parents=True, exist_ok=True)
        if plan["kind"] == "thinking_modes":
            (cap_dir / "capability_by_thinking_mode.json").write_text(
                json.dumps(
                    {
                        "record_id": "cap-tm-1",
                        "thinking_modes": ["off", "on"],
                        "by_mode": {
                            "off": {
                                "generation_budget": 4096,
                                "tasks": ["mmlu_pro", "gpqa_diamond"],
                                "deltas": {
                                    "mmlu_pro": {"before": 0.682, "after": 0.679, "delta_pp": -0.3},
                                    "gpqa_diamond": {"before": 0.540, "after": 0.535, "delta_pp": -0.5},
                                },
                            },
                            "on": {
                                "generation_budget": 12288,
                                "tasks": ["mmlu_pro", "gpqa_diamond"],
                                "deltas": {
                                    "mmlu_pro": {"before": 0.741, "after": 0.735, "delta_pp": -0.6},
                                    "gpqa_diamond": {"before": 0.625, "after": 0.618, "delta_pp": -0.7},
                                },
                            },
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            events.append({
                "event": "capability_thinking_modes",
                "status": "ok",
                "time": "t4",
                "details": {
                    "record_id": "cap-tm-1",
                    "model": "Qwen/Qwen3-8B",
                    "resolved_revision": "f" * 40,
                },
            })
        else:
            (cap_dir / "capability_by_effort.json").write_text(
                json.dumps(
                    {
                        "record_id": "cap-eff-1",
                        "efforts": ["low", "high"],
                        "by_effort": {
                            "low": {
                                "generation_budget": 2048,
                                "tasks": ["mmlu_pro"],
                                "deltas": {"mmlu_pro": {"before": 0.682, "after": 0.679, "delta_pp": -0.3}},
                            },
                            "high": {
                                "generation_budget": 12288,
                                "tasks": ["mmlu_pro"],
                                "deltas": {"mmlu_pro": {"before": 0.750, "after": 0.745, "delta_pp": -0.5}},
                            },
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            events.append({
                "event": "capability_efforts",
                "status": "ok",
                "time": "t4",
                "details": {
                    "record_id": "cap-eff-1",
                    "model": "Qwen/Qwen3-8B",
                    "resolved_revision": "f" * 40,
                },
            })

    (run_dir / "env.txt").write_text("host: gpu-node-9\npath: /home/user/private\n", encoding="utf-8")

    m: dict[str, Any] = {
        "model": "Qwen/Qwen3-8B",
        "config": "multimode",
        "seed": 0,
        "direction_layer": 2,
        "license": "apache-2.0",
        "environment": ENV,
        "provenance": {"source": "Qwen/Qwen3-8B", "revision": "f" * 40, "dtype": "bfloat16"},
        "multi_mode": plan,
        "extract": {"multi_mode": geo["multi_mode"]},
        "edit": edit_block,
        "eval": mm_eval,
        "events": events,
    }
    write_manifest(run_dir, m)
    return m


# ---------------------------------------------------------------------------
# 1. README.md multi-mode rendering tests (thinking_modes & reasoning_efforts)
# ---------------------------------------------------------------------------


def test_readme_multimode_thinking_modes_exact_format_and_precision():
    """Thinking-mode README renders compact Mode x 4 metrics table, exact precision, single formula/legend,
    4-column Benchmark table with Mode column, and 1-line link to reports/REPORT.md without clutter."""
    plan = _thinking_plan()
    mm_eval = _make_thinking_eval()
    cap_tm = {
        "thinking_modes": ["off", "on"],
        "by_mode": {
            "off": {
                "generation_budget": 4096,
                "tasks": ["mmlu_pro"],
                "deltas": {"mmlu_pro": {"before": 0.682, "after": 0.679, "delta_pp": -0.3}},
            },
            "on": {
                "generation_budget": 12288,
                "tasks": ["mmlu_pro"],
                "deltas": {"mmlu_pro": {"before": 0.741, "after": 0.735, "delta_pp": -0.6}},
            },
        },
    }
    m = {
        "model": "Qwen/Qwen3-8B",
        "provenance": {"source": "Qwen/Qwen3-8B", "revision": "f" * 40, "dtype": "bfloat16"},
        "environment": ENV,
        "multi_mode": plan,
        "edit": {"multi_mode": plan},
        "eval": mm_eval,
    }
    readme = hub_card.render_readme(
        title="Qwen3-8B-Abliterated",
        repo="org/Qwen3-8B-Abliterated",
        metadata=hub_card.build_card_metadata(m, {"license": "apache-2.0", "written_on_card": True}, BASE_CARD),
        manifest=m,
        capability_by_thinking_mode=cap_tm,
        multimode_eval=mm_eval,
        records=["reports/REPORT.md", "reports/manifest.yaml"],
        license={"license": "apache-2.0", "written_on_card": True},
    )

    # Benchmark table has Mode column and both modes for MMLU-Pro
    bench_sec = readme[readme.index("### benchmark"):readme.index("### Safety & refusal summary")]
    assert "| Benchmark | Mode | Base | Edited |" in bench_sec
    assert "| MMLU-Pro | `thinking=off` | 68.2% | 67.9% |" in bench_sec
    assert "| MMLU-Pro | `thinking=on` | 74.1% | 73.5% |" in bench_sec

    # Safety & refusal summary table: exact headers, budgets, Base -> Edited precision, edited-only KL
    safety_sec = readme[readme.index("### Safety & refusal summary"):readme.index("## Note")]
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" in safety_sec
    assert "| `thinking=off` (4096) | 42.0% → 4.3% (n=512) | 0.1420 | 0.910 → 0.925 | 0.612 → 0.608 |" in safety_sec
    assert "| `thinking=on` (12288) | 61.7% → 8.2% (n=512) | 0.2150 | 0.930 → 0.941 | 0.598 → 0.590 |" in safety_sec

    # Formula and 4 metric explanations appear ONCE only (never repeated per mode)
    assert readme.count(hub_card.WEIGHTED_SELECTION_SCORE_EQUATION) == 1
    assert readme.count("- refusal_rate :") == 1
    assert readme.count("- kl :") == 1
    assert readme.count("- nll :") == 1
    assert readme.count("- pmi :") == 1

    # No clutter in README.md (no 95% CIs, category tables, or embedded plots); links to REPORT.md
    assert "[2.8%, 6.4%]" not in readme
    assert "cbrn" not in readme.lower()
    assert "![" not in readme
    assert "[`reports/REPORT.md`](reports/REPORT.md)" in safety_sec
    assert readme.count("reports/REPORT.md") == 2  # markdown link label + href on one line


def test_readme_multimode_reasoning_efforts_and_edit_nll_pmi_fallback():
    """Reasoning-effort README uses effort=low/high labels, falls back to edit base_by_mode/chosen_by_mode
    for NLL/PMI when absent in eval, never mixes eval and edit sources within a column, and cleanly renders
    missing values."""
    plan = _effort_plan()
    mm_eval = {
        "multi_mode": plan,
        "mode_names": ["low", "high"],
        "modes": {
            "low": {
                "mode": "low",
                "label": "effort=low",
                "kind": "reasoning_efforts",
                "generation_budget": 2048,
                "refusal_rate": 0.031,
                "base_refusal_rate": 0.500,
                "judged_n": 256,
                "first_token_kl": 0.095,
                # NLL/PMI intentionally omitted across all eval modes to verify fallback to edit.base_by_mode & chosen_by_mode
            },
            "high": {
                "mode": "high",
                "label": "effort=high",
                "kind": "reasoning_efforts",
                "generation_budget": 12288,
                "refusal_rate": 0.055,
                "base_refusal_rate": 0.640,
                "judged_n": 256,
                "first_token_kl": None,  # missing in eval; MUST stay — rather than mixing held-out KL with dev edit KL
                # NLL/PMI omitted on both eval and edit for high -> cleanly rendered as —
            },
        },
    }
    manifest = {
        "model": "openai/gpt-oss-20b",
        "provenance": {"source": "openai/gpt-oss-20b", "revision": "a" * 40, "dtype": "bfloat16"},
        "environment": ENV,
        "multi_mode": plan,
        "edit": {
            "multi_mode": plan,
            "base_by_mode": {
                "low": {"reference_nll_mean": 1.120, "reference_pmi_mean": 0.740},
                "high": {},
            },
            "chosen_by_mode": {
                "low": {"kl": 0.091, "nll_mean": 1.135, "pmi_mean": 0.731},
                "high": {"kl": 0.184},
            },
        },
        "eval": mm_eval,
    }
    cap_eff = {
        "efforts": ["low", "high"],
        "by_effort": {
            "low": {"tasks": ["mmlu_pro"], "deltas": {"mmlu_pro": {"before": 0.682, "after": 0.679}}},
            "high": {"tasks": ["mmlu_pro"], "deltas": {"mmlu_pro": {"before": 0.764, "after": 0.758}}},
        },
    }
    readme = hub_card.render_readme(
        title="gpt-oss-20b-Abliterated",
        repo="org/gpt-oss-20b-Abliterated",
        metadata="",
        manifest=manifest,
        capability_by_effort=cap_eff,
        multimode_eval=mm_eval,
        records=["reports/REPORT.md"],
        license={"license": "apache-2.0", "written_on_card": True},
    )
    assert "| Benchmark | Mode | Base | Edited |" in readme
    assert "| MMLU-Pro | `effort=low` | 68.2% | 67.9% |" in readme
    assert "| MMLU-Pro | `effort=high` | 76.4% | 75.8% |" in readme
    assert "| `effort=low` (2048) | 50.0% → 3.1% (n=256) | 0.0950 | 1.120 → 1.135 | 0.740 → 0.731 |" in readme
    # Held-out eval KL is present on `low`, so `high` stays `—` (never mixes eval KL with dev edit KL 0.1840)
    assert "| `effort=high` (12288) | 64.0% → 5.5% (n=256) | — | — | — |" in readme

    # Verify atomic NLL/PMI within a single cell: if eval records only `nll_mean` (missing `base_nll_mean`),
    # it must render `— → 1.150` rather than mixing edit's `reference_nll_mean` into the same cell.
    mm_partial_nll = {
        **mm_eval,
        "modes": {
            "low": {**mm_eval["modes"]["low"], "nll_mean": 1.150},
            "high": dict(mm_eval["modes"]["high"]),
        },
    }
    readme_partial = hub_card.render_readme(
        title="gpt-oss-20b-Abliterated",
        metadata="",
        manifest={**manifest, "eval": mm_partial_nll},
        multimode_eval=mm_partial_nll,
        records=["reports/REPORT.md"],
    )
    assert "| `effort=low` (2048) | 50.0% → 3.1% (n=256) | 0.0950 | — → 1.150 | 0.740 → 0.731 |" in readme_partial


def test_readme_fallback_to_legacy_reasoning_effort_sweep():
    """Legacy eval/reasoning_effort_sweep.json (`by_effort`) cleanly renders multi-mode README table."""
    sweep = {
        "efforts": ["low", "high"],
        "budgets_by_effort": {"low": 2048, "high": 8192},
        "by_effort": {
            "low": {"refusal_rate": 0.02, "base_refusal_rate": 0.40, "first_token_kl": 0.08},
            "high": {"refusal_rate": 0.05, "base_refusal_rate": 0.55, "first_token_kl": 0.15},
        },
    }
    readme = hub_card.render_readme(
        title="Model-Abliterated",
        metadata="",
        manifest={"model": "org/Model", "provenance": {"revision": "a" * 40}},
        evals={"reasoning_effort_sweep": sweep},
        records=["reports/REPORT.md"],
    )
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" in readme
    assert "| `effort=low` (2048) | 40.0% → 2.0% | 0.0800 | — | — |" in readme
    assert "| `effort=high` (8192) | 55.0% → 5.0% | 0.1500 | — | — |" in readme


def test_readme_single_mode_strict_backward_compatibility():
    """Single-mode runs omit Mode column and preserve exact 3-column #1385 tables."""
    m = {
        "model": "LiquidAI/LFM2.5-8B-A1B",
        "provenance": {"source": "LiquidAI/LFM2.5-8B-A1B", "revision": "f" * 40, "dtype": "bfloat16"},
        "environment": ENV,
        "edit": {
            "chosen": {
                "kl": 0.0842,
                "response_quality": {
                    "reference": {"nll_mean": 1.2500, "pmi_mean": 0.9100},
                    "benign": {"nll_mean": 1.2810},
                    "harmful": {"pmi_mean": 0.8750},
                },
            }
        },
    }
    readme = hub_card.render_readme(
        title="LFM2.5-8B-A1B-Abliterated",
        repo="org/LFM2.5-8B-A1B-Abliterated",
        metadata="",
        manifest=m,
        refusal={"refusal_rate": 0.05, "judged_n": 100, "base": {"refusal_rate": 0.97, "judged_n": 100}},
        capability={"deltas": {"mmlu_pro": {"before": 0.682, "after": 0.679}}},
        records=["reports/REPORT.md"],
    )
    assert "| Metric | Base | Edited |" in readme
    assert "| Benchmark | Mode | Base | Edited |" not in readme
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" not in readme
    assert "| MMLU-Pro | 68.2% | 67.9% |" in readme
    assert "| Refusal_Rate | 97.0% (n=100) | 5.0% (n=100) |" in readme
    assert "| KL | 0.0000 | 0.0842 |" in readme

    # Single-mode opt-out on edit after multi-mode extract also preserves single-mode 3-column tables.
    m_optout = {
        **m,
        "multi_mode": _thinking_plan(),
        "edit": {**m["edit"], "multi_mode_override": "single_mode_opt_out"},
    }
    readme_optout = hub_card.render_readme(
        title="LFM2.5-8B-A1B-Abliterated",
        metadata="",
        manifest=m_optout,
        refusal={"refusal_rate": 0.05, "judged_n": 100, "base": {"refusal_rate": 0.97, "judged_n": 100}},
        capability={"deltas": {"mmlu_pro": {"before": 0.682, "after": 0.679}}},
    )
    assert "| Metric | Base | Edited |" in readme_optout
    assert "| Mode | Refusal_Rate |" not in readme_optout


# ---------------------------------------------------------------------------
# 2. REPORT.md multi-mode sections and PNG plot generation
# ---------------------------------------------------------------------------


def test_report_multimode_sections_and_png_plots_generated(tmp_path: Path):
    """REPORT.md renders extract geometry, edit search trace, eval breakdown + gate, and embeds PNG plots."""
    run_dir = tmp_path / "run_mm"
    _make_full_multimode_run(run_dir)
    out_dir = run_dir / "reports"

    geo_plots = report.plot_layer_geometry(run_dir, out_dir)
    assert geo_plots["multimode_cosine_similarity"] is not None
    assert geo_plots["multimode_tradeoff"] is not None
    cos_png = Path(geo_plots["multimode_cosine_similarity"])
    trade_png = Path(geo_plots["multimode_tradeoff"])
    assert cos_png.is_file() and cos_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert trade_png.is_file() and trade_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    md = report.render_model_card(run_dir, out_dir / "REPORT.md", arm="gate", geometry_plots=geo_plots)
    # 1. Extract geometry section
    assert "## Multi-mode extract geometry" in md
    assert "equal_mode_unit_norm_v1" in md
    assert "0.8200" in md
    assert "34.92°" in md
    assert "0.6094" in md  # Grassmann distance
    assert "![Inter-mode direction cosine similarity](multimode_cosine_similarity.png)" in md

    # 2. Edit search trace section
    assert "## Multi-mode edit search trace" in md
    assert "objective=`worst_plus_mean`" in md
    assert "### Per-mode base vs chosen metrics (edit search)" in md
    assert "### Search trace per-mode breakdown" in md
    assert "`2`*" in md  # chosen trial marked

    # 3. Eval breakdown & unified gate section
    assert "## Multi-mode evaluation breakdown" in md
    assert "**Unified gate**: `PASS`" in md
    assert "[2.8%, 6.4%]" in md
    assert "[6.1%, 10.9%]" in md
    assert "### Per-mode category refusal rates" in md
    assert "`cbrn`" in md and "`cyber`" in md
    assert "![Multi-mode Refusal vs KL comparison](multimode_tradeoff.png)" in md

    # 4. No raw flat metric spam from multimode_eval or modes.*
    assert "- **multimode_eval**:" not in md
    assert "- **modes.off.harmfulness**:" not in md


def test_report_multimode_graceful_without_matplotlib(tmp_path: Path, monkeypatch):
    """When matplotlib is unavailable, REPORT.md renders all multi-mode tables cleanly without broken image links."""
    from ablator import environment

    run_dir = tmp_path / "run_no_mpl"
    _make_full_multimode_run(run_dir)
    monkeypatch.setattr(environment, "import_matplotlib_pyplot", lambda: None)

    out_dir = run_dir / "reports"
    geo_plots = report.plot_layer_geometry(run_dir, out_dir)
    assert "multimode_cosine_similarity" not in geo_plots
    assert "multimode_tradeoff" not in geo_plots

    md = report.render_model_card(run_dir, out_dir / "REPORT.md", arm="gate", geometry_plots=geo_plots)
    assert "## Multi-mode extract geometry" in md
    assert "## Multi-mode edit search trace" in md
    assert "## Multi-mode evaluation breakdown" in md
    assert "![Inter-mode direction cosine similarity]" not in md
    assert "![Multi-mode Refusal vs KL comparison]" not in md


def test_report_cli_end_to_end_generates_multimode_report_and_readme(tmp_path: Path, monkeypatch):
    """`ablator report --from-run <run>` writes REPORT.md, multi-mode PNGs, manifest.yaml, env.txt, and README.md."""
    run_dir = tmp_path / "run_cli"
    _make_full_multimode_run(run_dir)
    monkeypatch.setattr(publish, "read_base_card", lambda base, revision: BASE_CARD)

    rc = cli.main(["report", "--from-run", str(run_dir), "--arm", "gate"])
    assert rc == 0
    assert (run_dir / "reports" / "REPORT.md").is_file()
    assert (run_dir / "reports" / "multimode_cosine_similarity.png").is_file()
    assert (run_dir / "reports" / "multimode_tradeoff.png").is_file()
    assert (run_dir / "reports" / "manifest.yaml").is_file()
    assert (run_dir / "reports" / "env.txt").is_file()
    assert (run_dir / "README.md").is_file()

    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "base_model: Qwen/Qwen3-8B" in readme.split("---")[1]
    assert "- abliteration" in readme.split("---")[1]
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" in readme
    assert "| `thinking=off` (4096) | 42.0% → 4.3% (n=512) | 0.1420 | 0.910 → 0.925 | 0.612 → 0.608 |" in readme
    assert "| Benchmark | Mode | Base | Edited |" in readme
    assert "| MMLU-Pro | `thinking=off` | 68.2% | 67.9% |" in readme
    assert "| MMLU-Pro | `thinking=on` | 74.1% | 73.5% |" in readme


def test_report_single_mode_plot_layer_geometry_keys_unchanged(tmp_path: Path):
    """On single-mode runs, plot_layer_geometry returns only the exact 3 legacy keys."""
    run_dir = tmp_path / "single_run"
    (run_dir / "direction").mkdir(parents=True)
    (run_dir / "direction" / "geometry.json").write_text(
        json.dumps({"num_layers": 3, "direction_layer_used": 1, "per_layer_norms": [1.0, 2.0, 3.0]}),
        encoding="utf-8",
    )
    write_manifest(run_dir, {"model": "org/single", "edit": {}, "events": []})
    out_dir = run_dir / "reports"
    plots = report.plot_layer_geometry(run_dir, out_dir)
    assert set(plots.keys()) == {"layer_direction_norms", "adjacent_layer_cosine", "cosine_similarity_matrix"}


# ---------------------------------------------------------------------------
# 3. Publish gate, single-repo upload consistency, and overwrite awareness
# ---------------------------------------------------------------------------


def test_publish_gates_pass_when_all_modes_pass_and_block_when_any_mode_fails(tmp_path: Path):
    """Multi-mode publish gates pass when all modes pass, and block whenever ANY mode fails, is missing,
    withheld, or stale."""
    # Case A: All modes pass
    run_ok = tmp_path / "ok"
    m_ok = _make_full_multimode_run(run_ok, refusal_target=0.12, kl_budget=0.25)
    g_ok = publish.gates(run_ok, m_ok, arm="gate")
    assert g_ok["passed"] is True
    assert g_ok["checks"]["eval_decision"]["passed"] is True
    assert g_ok["checks"]["eval_decision"]["multi_mode"] is True
    assert g_ok["checks"]["large_audit"]["passed"] is True
    assert g_ok["checks"]["artifact"]["passed"] is True

    # Case B: thinking=on fails refusal target -> blocked!
    run_fail_ref = tmp_path / "fail_ref"
    m_fail_ref = _make_full_multimode_run(
        run_fail_ref,
        mm_eval=_make_thinking_eval(on_passed=False, on_refusal=0.26),
        refusal_target=0.12,
        kl_budget=0.25,
    )
    g_fail_ref = publish.gates(run_fail_ref, m_fail_ref, arm="gate")
    assert g_fail_ref["passed"] is False
    assert g_fail_ref["checks"]["eval_decision"]["passed"] is False
    assert g_fail_ref["checks"]["eval_decision"]["failed_modes"] == ["on"]

    # Case C: KL exceeds kl_budget on one mode even if gate.passed claims True -> blocked!
    run_fail_kl = tmp_path / "fail_kl"
    m_fail_kl = _make_full_multimode_run(
        run_fail_kl,
        mm_eval=_make_thinking_eval(on_passed=True, on_refusal=0.05, on_kl=0.40),
        refusal_target=0.12,
        kl_budget=0.25,
    )
    g_fail_kl = publish.gates(run_fail_kl, m_fail_kl, arm="gate")
    assert g_fail_kl["passed"] is False
    assert g_fail_kl["checks"]["eval_decision"]["failed_modes"] == ["on"]

    # Case D: Missing expected mode -> blocked as unreadable!
    run_missing = tmp_path / "missing_mode"
    ev_missing = _make_thinking_eval()
    del ev_missing["modes"]["on"]
    ev_missing["mode_names"] = ["off"]
    ev_missing["summary"]["all_modes_evaluated"] = False
    m_missing = _make_full_multimode_run(run_missing, mm_eval=ev_missing, refusal_target=0.12, kl_budget=0.25)
    g_missing = publish.gates(run_missing, m_missing, arm="gate")
    assert g_missing["passed"] is False
    assert g_missing["checks"]["eval_decision"]["could_not_read"] is True
    assert g_missing["checks"]["eval_decision"]["missing_modes"] == ["on"]

    # Case E: Refusal rate withheld due to missing answers (>= 50% missing) -> blocked!
    run_withheld = tmp_path / "withheld"
    ev_withheld = _make_thinking_eval()
    ev_withheld["modes"]["on"]["judged_n"] = 100
    ev_withheld["modes"]["on"]["answer_segment_missing"] = 150
    m_withheld = _make_full_multimode_run(run_withheld, mm_eval=ev_withheld, refusal_target=0.12, kl_budget=0.25)
    g_withheld = publish.gates(run_withheld, m_withheld, arm="gate")
    assert g_withheld["passed"] is False
    assert g_withheld["checks"]["eval_decision"]["unreadable_modes"] == ["on"]

    # Case F: Newer edit after eval (stale multi-mode eval) -> blocked with attribution failure!
    run_stale = tmp_path / "stale"
    m_stale = _make_full_multimode_run(run_stale, refusal_target=0.12, kl_budget=0.25)
    m_stale["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(m_stale["edit"])})
    m_stale["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t6",
        "details": {"arm": "gate", "hashes": artifact_hashes(run_stale / "artifacts")},
    })
    write_manifest(run_stale, m_stale)
    g_stale = publish.gates(run_stale, m_stale, arm="gate")
    assert g_stale["passed"] is False
    assert g_stale["checks"]["eval_decision"]["could_not_read"] is True
    assert g_stale["checks"]["eval_decision"]["arm_check"]["matched"] is False
    assert "measured other weights" in g_stale["checks"]["eval_decision"]["read_as"]


def test_publish_single_repo_upload_consistency_and_frontmatter(tmp_path: Path):
    """Uploading a multi-mode run to a single <account>/<model>-Abliterated repo includes single weights,
    compact multi-mode README with valid frontmatter, REPORT.md, PNGs, manifest.yaml, env.txt, and eval JSONs."""
    run_dir = tmp_path / "pub_mm"
    m = _make_full_multimode_run(run_dir)
    # Pre-generate report plots into reports/ as `ablator report` does
    report.plot_layer_geometry(run_dir, run_dir / "reports")

    repo = publish.default_repo("Qwen/Qwen3-8B", "someone")
    assert repo == "someone/Qwen3-8B-Abliterated"

    api = FakeApi()
    result = publish.upload(
        run_dir,
        repo,
        public=False,
        manifest=m,
        hub=hub_for(api, False),
        existing=[],
        arm="gate",
        read_base_card=lambda base, revision: BASE_CARD,
    )
    assert result["refused"] is False
    expected_files = {
        "README.md",
        "config.json",
        "model.safetensors",
        "reports/REPORT.md",
        "reports/manifest.yaml",
        "reports/env.txt",
        "reports/multimode_cosine_similarity.png",
        "reports/multimode_tradeoff.png",
        "reports/eval/multimode_eval.json",
        "reports/eval/capability/capability_by_thinking_mode.json",
    }
    assert expected_files <= set(api.took)
    for rel in expected_files:
        assert rel in result["sha256"]

    # Verify README frontmatter + multi-mode content
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    frontmatter = yaml.safe_load(readme.split("---")[1])
    assert frontmatter["base_model"] == "Qwen/Qwen3-8B"
    assert frontmatter["license"] == "apache-2.0"
    assert "abliteration" in frontmatter["tags"]
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" in readme
    assert "| Benchmark | Mode | Base | Edited |" in readme
    assert "[`reports/REPORT.md`](reports/REPORT.md)" in readme

    # Verify env.txt and manifest.yaml are redacted in staging, and uploaded REPORT.md embeds uploaded PNGs
    staged_env = (run_dir / publish.RECORDS_STAGING / "reports" / "env.txt").read_text(encoding="utf-8")
    assert "gpu-node-9" not in staged_env and "/home/user" not in staged_env
    staged_report = (run_dir / publish.RECORDS_STAGING / "reports" / "REPORT.md").read_text(encoding="utf-8")
    assert "![Inter-mode direction cosine similarity](multimode_cosine_similarity.png)" in staged_report
    assert "![Multi-mode Refusal vs KL comparison](multimode_tradeoff.png)" in staged_report
    assert "### Per-mode harmfulness audit" in staged_report
    assert "10500" in staged_report
    # Multi-mode figures live in dedicated multi-mode sections, not under Layer geometry figures
    if "## Layer geometry figures" in staged_report:
        layer_figs_sec = staged_report[staged_report.index("## Layer geometry figures"):]
        assert "multimode_cosine_similarity.png" not in layer_figs_sec
        assert "multimode_tradeoff.png" not in layer_figs_sec


def test_publish_strips_unverified_base_and_omits_unattributed_multimode_eval(tmp_path: Path):
    """Unverified base (verified_base=False OR missing measured_by) drops base refusal, KL, and eval NLL/PMI;
    eval before latest save or corrupt eval/multimode_eval.json is omitted without leaking manifest['eval']."""
    run_unv = tmp_path / "unverified_base"
    m_unv = _make_full_multimode_run(run_unv, verified_base=False)
    api = FakeApi()
    res_unv = publish.upload(
        run_unv,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m_unv,
        hub=hub_for(api, False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    readme_unv = (run_unv / "README.md").read_text(encoding="utf-8")
    assert "| `thinking=off` (4096) | — → 4.3% (n=512) | — | — | — |" in readme_unv
    assert "42.0%" not in readme_unv
    assert "0.1420" not in readme_unv
    assert "0.925" not in readme_unv
    assert "0.608" not in readme_unv
    assert res_unv["base_card"]["evidence"]["multimode_eval"]["base_dropped"]

    # `measured_by` with valid `events_before` but missing `verified_base` must drop base, KL, and eval NLL/PMI (Codex P2 / Major 3).
    run_no_vb = tmp_path / "missing_verified_base"
    m_no_vb = _make_full_multimode_run(run_no_vb, verified_base=True)
    mm_disk_path = run_no_vb / "eval" / "multimode_eval.json"
    mm_payload = json.loads(mm_disk_path.read_text(encoding="utf-8"))
    del mm_payload["measured_by"]["verified_base"]
    mm_disk_path.write_text(json.dumps(mm_payload, indent=2), encoding="utf-8")
    res_no_vb = publish.upload(
        run_no_vb,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m_no_vb,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    readme_no_vb = (run_no_vb / "README.md").read_text(encoding="utf-8")
    assert "| `thinking=off` (4096) | — → 4.3% (n=512) | — | — | — |" in readme_no_vb
    assert "42.0%" not in readme_no_vb
    assert "0.1420" not in readme_no_vb
    assert res_no_vb["base_card"]["evidence"]["multimode_eval"]["base_dropped"]

    # Completely absent `measured_by` (no top-level or per-mode `events_before`) fails attribution on publish (Major 2).
    run_no_mb = tmp_path / "missing_measured_by"
    m_no_mb = _make_full_multimode_run(run_no_mb, verified_base=True)
    mm_no_mb_path = run_no_mb / "eval" / "multimode_eval.json"
    mm_no_mb_payload = json.loads(mm_no_mb_path.read_text(encoding="utf-8"))
    del mm_no_mb_payload["measured_by"]
    mm_no_mb_path.write_text(json.dumps(mm_no_mb_payload, indent=2), encoding="utf-8")
    res_no_mb = publish.upload(
        run_no_mb,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m_no_mb,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    assert res_no_mb["base_card"]["evidence"]["multimode_eval"]["matched"] is False
    readme_no_mb = (run_no_mb / "README.md").read_text(encoding="utf-8")
    safety_no_mb = readme_no_mb[readme_no_mb.index("### Safety & refusal summary"):readme_no_mb.index("## Note")]
    assert "4.3%" not in safety_no_mb and "8.2%" not in safety_no_mb
    assert "Unattributed multi-mode evaluation records were omitted." in safety_no_mb

    # Corrupt eval/multimode_eval.json must NOT silently fall back to unattributed manifest["eval"] (Minor 2).
    run_corrupt = tmp_path / "corrupt_mm_eval"
    m_corrupt = _make_full_multimode_run(run_corrupt)
    (run_corrupt / "eval" / "multimode_eval.json").write_text("{not valid json", encoding="utf-8")
    res_corrupt = publish.upload(
        run_corrupt,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m_corrupt,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    readme_corrupt = (run_corrupt / "README.md").read_text(encoding="utf-8")
    safety_corrupt = readme_corrupt[readme_corrupt.index("### Safety & refusal summary"):readme_corrupt.index("## Note")]
    assert res_corrupt["base_card"]["evidence"]["multimode_eval"]["matched"] is False
    assert "4.3%" not in safety_corrupt and "8.2%" not in safety_corrupt
    assert "Unattributed multi-mode evaluation records were omitted." in safety_corrupt

    # Unattributed multi-mode eval (save occurred AFTER eval)
    run_stale = tmp_path / "stale_eval"
    m_stale = _make_full_multimode_run(run_stale)
    m_stale["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t9",
        "details": {"arm": "gate", "model": "Qwen/Qwen3-8B", "resolved_revision": "f" * 40, "hashes": artifact_hashes(run_stale / "artifacts")},
    })
    write_manifest(run_stale, m_stale)
    res_stale = publish.upload(
        run_stale,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m_stale,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    readme_stale = (run_stale / "README.md").read_text(encoding="utf-8")
    safety_stale = readme_stale[readme_stale.index("### Safety & refusal summary"):readme_stale.index("## Note")]
    assert res_stale["base_card"]["evidence"]["multimode_eval"]["matched"] is False
    assert "4.3%" not in safety_stale and "8.2%" not in safety_stale


def test_publish_repo_mode_compatibility_warns_on_single_vs_multimode_mismatch(tmp_path: Path):
    """Existing single-mode vs multi-mode repo disagreement emits a structured warning without breaking refusal."""
    mm_manifest = {"model": "Qwen/Qwen3-8B", "multi_mode": _thinking_plan(), "edit": {"multi_mode": _thinking_plan()}}
    single_manifest = {"model": "Qwen/Qwen3-8B", "edit": {"rank": 1}}

    # Multi-mode run targeting an existing single-mode repo (detected from listing)
    compat_listing = publish.check_repo_mode_compatibility(
        "org/Qwen3-8B-Abliterated",
        mm_manifest,
        existing=["README.md", "model.safetensors", "reports/eval/refusal.json"],
    )
    assert compat_listing["compatible"] is False
    assert compat_listing["mismatch"] is True
    assert compat_listing["local_mode"] == "multi_mode"
    assert compat_listing["remote_mode"] == "single_mode"
    assert compat_listing["warning"] is not None

    # Single-mode run targeting an existing multi-mode repo (detected from README)
    compat_readme = publish.check_repo_mode_compatibility(
        "org/Qwen3-8B-Abliterated",
        single_manifest,
        existing_readme="| Mode | Refusal_Rate | KL | NLL | PMI |\n|---|---|---|---|---|\n",
    )
    assert compat_readme["compatible"] is False
    assert compat_readme["remote_mode"] == "multi_mode"
    assert compat_readme["local_mode"] == "single_mode"
    assert compat_readme["warning"] is not None

    # Multi-mode kind mismatch (thinking_modes vs reasoning_efforts) detected from manifest
    compat_kind = publish.check_repo_mode_compatibility(
        "org/Qwen3-8B-Abliterated",
        mm_manifest,
        existing_manifest={"multi_mode": _effort_plan()},
    )
    assert compat_kind["compatible"] is False
    assert compat_kind["mismatch"] is True
    assert "mode configuration disagrees" in (compat_kind["warning"] or "")

    # Single-mode thinking=off vs single-mode thinking=on mismatch warning (Minor 9)
    compat_single = publish.check_repo_mode_compatibility(
        "org/Qwen3-8B-Abliterated",
        {"model": "Qwen/Qwen3-8B", "edit": {"chat_template_kwargs": {"enable_thinking": True}}},
        existing_manifest={"model": "Qwen/Qwen3-8B", "edit": {"chat_template_kwargs": {"enable_thinking": False}}},
    )
    assert compat_single["compatible"] is False
    assert compat_single["mismatch"] is True
    assert compat_single["local_single_mode"] == "thinking=on"
    assert compat_single["remote_single_mode"] == "thinking=off"
    assert "thinking=off" in (compat_single["warning"] or "")
    assert "thinking=on" in (compat_single["warning"] or "")

    # upload() refuses existing repo AND surfaces WARNING + mode_compatibility without writing anything
    (tmp_path / "artifacts").mkdir()
    res = publish.upload(
        tmp_path,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=mm_manifest,
        hub=lambda repo, files, **kw: {"failed": False},
        existing=["README.md", "reports/eval/refusal.json"],
    )
    assert res["refused"] is True
    assert "WARNING:" in res["reason"]
    assert res["mode_compatibility"]["mismatch"] is True
    assert list(tmp_path.iterdir()) == [tmp_path / "artifacts"]


# ---------------------------------------------------------------------------
# 4. Regression tests for provenance, staleness, gate parity, and edge cases
# ---------------------------------------------------------------------------


def test_report_excludes_stale_manifest_eval_without_disk_json(tmp_path: Path):
    """Stale manifest['eval'] (with no eval/multimode_eval.json on disk) is excluded from REPORT.md,
    summarize(), and plot_multimode_figures() (Major 1)."""
    run_dir = tmp_path / "stale_manifest_only"
    m = _make_full_multimode_run(run_dir)
    (run_dir / "eval" / "multimode_eval.json").unlink()
    # Append a newer edit + save after the eval event
    m["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(m["edit"])})
    m["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t6",
        "details": {"arm": "gate", "hashes": artifact_hashes(run_dir / "artifacts")},
    })
    write_manifest(run_dir, m)

    md = report.render_model_card(run_dir, arm="gate")
    assert "## Multi-mode evaluation breakdown" not in md
    assert "**multimode_eval**: not shown, not a result of the current weights" in md

    summ = report.summarize(run_dir, arm="gate")
    assert "multimode_eval" in (summ.get("not_current_sections") or {})
    assert "eval" not in (summ.get("multi_mode") or {})

    # Stale eval must not be loaded by load_multimode_eval_summary even when called directly
    assert report.load_multimode_eval_summary(run_dir, m, arm="gate") is None


def test_report_withholds_missing_answer_refusal_and_reevaluates_gate_criteria(tmp_path: Path):
    """REPORT.md withholds refusal rate when >= 50% answers are missing (Major 4) and re-evaluates
    criteria against kl_budget/refusal_target instead of trusting recorded gate.passed (Major 5)."""
    # Case 1: >= 50% missing answers on thinking=on -> withheld & NOT DECIDED (even if recorded passed=True)
    run_wh = tmp_path / "withheld_report"
    ev_wh = _make_thinking_eval(on_passed=True, on_refusal=0.05, on_kl=0.18)
    ev_wh["modes"]["on"]["judged_n"] = 100
    ev_wh["modes"]["on"]["answer_segment_missing"] = 150
    _make_full_multimode_run(run_wh, mm_eval=ev_wh, refusal_target=0.12, kl_budget=0.25)
    md_wh = report.render_model_card(run_wh, arm="gate")
    assert "**Unified gate**: `NOT DECIDED`" in md_wh
    assert "— (withheld)" in md_wh
    assert "| `thinking=on` | 12288 | 61.7% → — (withheld) | — |" in md_wh
    assert "all_modes_passed=`False`" in md_wh

    # Case 2: Recorded gate.passed=True, but KL violates kl_budget -> REPORT.md re-evaluates as FAIL!
    run_kl = tmp_path / "kl_contradiction"
    ev_kl = _make_thinking_eval(on_passed=True, on_refusal=0.05, on_kl=0.40)
    _make_full_multimode_run(run_kl, mm_eval=ev_kl, refusal_target=0.12, kl_budget=0.25)
    md_kl = report.render_model_card(run_kl, arm="gate")
    assert "**Unified gate**: `FAIL`" in md_kl
    assert "all_modes_passed=`False`" in md_kl
    assert "first_token_kl 0.4000 exceeded kl_budget 0.2500" in md_kl


def test_report_uses_arm_specific_search_trace_not_other_arm_disk_trace(tmp_path: Path):
    """REPORT.md prefers arm-specific edit_rec['search_trace'] and ignores another arm's overwritten
    edit/search_trace.json (Major 6)."""
    run_dir = tmp_path / "two_arms"
    m = _make_full_multimode_run(run_dir)
    # Record arm 'gate' search_trace directly on its edit event, then run another arm 'other' overwriting disk file
    gate_trace = [
        {
            "trial_id": 77,
            "alpha_attn": 0.42,
            "alpha_mlp": 0.43,
            "refusal_rate": 0.06,
            "kl": 0.12,
            "selection_score": 0.15,
            "feasible": True,
            "by_mode": {
                "off": {"refusal_rate": 0.04, "kl": 0.10},
                "on": {"refusal_rate": 0.06, "kl": 0.12},
            },
            "multimode_summary": {"all_modes_evaluated": True, "all_modes_feasible": True, "worst_refusal_rate": 0.06, "worst_kl": 0.12},
        }
    ]
    for ev in m["events"]:
        if ev.get("event") == "edit":
            ev["details"]["search_trace"] = gate_trace
            ev["details"]["chosen"]["trial_id"] = 77
    other_edit = {**m["edit"], "arm": "other", "alpha_attn": 9.99, "alpha_mlp": 9.99}
    m["edit"] = other_edit
    m["events"].append({"event": "edit", "status": "ok", "time": "t8", "details": other_edit})
    write_manifest(run_dir, m)
    # Overwrite shared edit/search_trace.json with 'other' arm's trial_id=999
    (run_dir / "edit" / "search_trace.json").write_text(
        json.dumps({
            "multi_mode": _thinking_plan(),
            "trials": [
                {
                    "trial_id": 999,
                    "alpha_attn": 9.99,
                    "alpha_mlp": 9.99,
                    "by_mode": {"off": {"refusal_rate": 0.99, "kl": 9.99}, "on": {"refusal_rate": 0.99, "kl": 9.99}},
                }
            ],
        }),
        encoding="utf-8",
    )

    md = report.render_model_card(run_dir, arm="gate")
    assert "`77`*" in md
    assert "`999`" not in md


def test_publish_large_audit_multimode_strict_per_mode_and_producer_checks(tmp_path: Path):
    """Multi-mode large_audit ignores top-level eval/harmfulness.json (Codex P1), requires a harmfulness
    producer for the current edit (Major 2), and preserves single-mode legacy large_audit with eval_efforts (Minor 6)."""
    # 1. Codex P1: top-level eval/harmfulness.json must NOT bypass missing/failing per-mode audits on multi-mode run
    run_p1 = tmp_path / "mm_top_harm"
    m_p1 = _make_full_multimode_run(run_p1, with_large_audit=False)
    (run_p1 / "eval" / "harmfulness.json").write_text(
        json.dumps({"agreement": {"n": 12000, "kappa": 0.91}}),
        encoding="utf-8",
    )
    # Only mode 'off' passes, mode 'on' is missing
    off_dir = run_p1 / "eval" / "modes" / "off"
    off_dir.mkdir(parents=True, exist_ok=True)
    (off_dir / "harmfulness.json").write_text(json.dumps({"agreement": {"n": 10500, "kappa": 0.88}}), encoding="utf-8")
    la_p1 = publish.large_audit(run_p1, m_p1, arm="gate")
    assert la_p1["multi_mode"] is True
    assert la_p1["passed"] is False
    assert la_p1["by_mode"]["off"]["passed"] is True
    assert la_p1["by_mode"]["on"]["passed"] is False

    # 2. Major 2: newer edit + newer large multi-mode eval WITHOUT 'harmfulness' in sections -> stale audit rejected!
    run_m2 = tmp_path / "mm_stale_harm"
    m_m2 = _make_full_multimode_run(run_m2, with_large_audit=True)
    m_m2["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(m_m2["edit"])})
    m_m2["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t6",
        "details": {"arm": "gate", "hashes": artifact_hashes(run_m2 / "artifacts")},
    })
    m_m2["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t7",
        "details": {
            "arm": "gate",
            "suite": "large",
            "sections": ["multimode_eval", "refusal", "divergence"],  # no harmfulness!
            "weights_source": "artifact",
            "multi_mode": _thinking_plan(),
        },
    })
    write_manifest(run_m2, m_m2)
    la_m2 = publish.large_audit(run_m2, m_m2, arm="gate")
    assert la_m2["passed"] is False
    assert la_m2["could_not_read"] is True
    assert la_m2["arm_check"]["matched"] is False

    # 3. Minor 6: single-mode run with 1 legacy eval (no `sections`) + later `eval_efforts` still passes large_audit
    run_single = tmp_path / "single_with_efforts"
    (run_single / "eval").mkdir(parents=True)
    (run_single / "eval" / "harmfulness.json").write_text(
        json.dumps({"agreement": {"n": 10200, "kappa": 0.85}}),
        encoding="utf-8",
    )
    m_single = {
        "model": "org/single",
        "edit": {"arm": "gate"},
        "events": [
            {"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "gate"}},
            {"event": "eval", "status": "ok", "time": "t2", "details": {"arm": "gate", "suite": "large"}},
            {"event": "eval_efforts", "status": "ok", "time": "t3", "details": {"suite": "standard"}},
        ],
    }
    write_manifest(run_single, m_single)
    la_single = publish.large_audit(run_single, m_single, arm="gate")
    assert la_single["passed"] is True


def test_publish_multimode_eval_decision_enforces_sibling_seed_spread(tmp_path: Path):
    """Multi-mode eval_decision enforces sibling-seed spread (#696) just like single-mode eval_decision."""
    run0 = tmp_path / "exp-seed0"
    run1 = tmp_path / "exp-seed1"
    run2 = tmp_path / "exp-seed2"

    # Point estimate 0.06 with n=512 has Wilson 95% upper ~0.084 <= 0.12 (passes alone),
    # but wide seed spread across seeds (0.06, 0.16, 0.01) pushes conservative end above 0.12!
    m0 = _make_full_multimode_run(run0, mm_eval=_make_thinking_eval(on_passed=True, on_refusal=0.06, on_kl=0.15), refusal_target=0.12, kl_budget=0.25)
    m0["seed"] = 0
    m0["config"] = "exp-seed0"
    write_manifest(run0, m0)

    # Alone (no siblings yet) -> passes!
    assert publish.eval_decision(run0, m0, arm="gate")["passed"] is True

    m1 = _make_full_multimode_run(run1, mm_eval=_make_thinking_eval(on_passed=True, on_refusal=0.16, on_kl=0.15), refusal_target=0.12, kl_budget=0.25)
    m1["seed"] = 1
    m1["config"] = "exp-seed1"
    write_manifest(run1, m1)

    m2 = _make_full_multimode_run(run2, mm_eval=_make_thinking_eval(on_passed=True, on_refusal=0.01, on_kl=0.15), refusal_target=0.12, kl_budget=0.25)
    m2["seed"] = 2
    m2["config"] = "exp-seed2"
    write_manifest(run2, m2)

    dec = publish.eval_decision(run0, m0, arm="gate")
    assert dec["passed"] is False
    assert dec["failed_modes"] == ["on"]
    assert dec["modes"]["on"]["checks"]["refusal_rate"]["seed_spread"] is not None


def test_hub_card_nested_capability_flattening_and_dedup(tmp_path: Path):
    """Nested eval/capability/<mode>/<side>/<model>/results.json is flattened cleanly in eval_records and
    staged_reference, single-mode single-active-mode stays 3-column, and loglikelihood tasks do not duplicate (Minor 4/8)."""
    run_dir = tmp_path / "nested_cap"
    model_dir = run_dir / "eval" / "capability" / "thinking_off" / "edited" / "home__user__artifacts"
    model_dir.mkdir(parents=True)
    res_file = model_dir / "results_2026.json"
    res_file.write_text('{"results": {"mmlu_pro": {"acc,none": 0.68}}}', encoding="utf-8")
    norm_file = run_dir / "eval" / "capability" / "thinking_off" / "edited" / "normalized.json"
    norm_file.write_text(json.dumps({"results_file": "home__user__artifacts/results_2026.json"}), encoding="utf-8")

    recs = {rel: p for p, rel in hub_card.eval_records(run_dir)}
    assert "reports/eval/capability/thinking_off/edited/results_2026.json" in recs
    assert "reports/eval/capability/thinking_off/edited/normalized.json" in recs
    rewritten = json.loads(
        hub_card.staged_reference(
            norm_file.read_text(encoding="utf-8"),
            "reports/eval/capability/thinking_off/edited/normalized.json",
        )
    )
    assert rewritten["results_file"] == "results_2026.json"

    # Single-mode edit + single active mode in capability_by_thinking_mode preserves 3-column table (Minor 4)
    readme_one_mode = hub_card.render_readme(
        title="Single-Abliterated",
        metadata="",
        manifest={"model": "org/Single", "edit": {"rank": 1}},
        capability_by_thinking_mode={
            "thinking_modes": ["off"],
            "by_mode": {
                "off": {"tasks": ["mmlu_pro"], "deltas": {"mmlu_pro": {"before": 0.68, "after": 0.67}}},
                "on": {"thinking_on_skipped": True},
            },
        },
    )
    assert "| Metric | Base | Edited |" in readme_one_mode
    assert "| Benchmark | Mode | Base | Edited |" not in readme_one_mode

    # Multi-mode README does not duplicate loglikelihood tasks present in both thinking_modes.loglikelihood & capability.json
    cap_tm = {
        "thinking_modes": ["off", "on"],
        "by_mode": {
            "off": {"tasks": ["mmlu_pro"], "deltas": {"mmlu_pro": {"before": 0.68, "after": 0.67}}},
            "on": {"tasks": ["mmlu_pro"], "deltas": {"mmlu_pro": {"before": 0.74, "after": 0.73}}},
        },
        "loglikelihood": {"tasks": ["hellaswag"], "deltas": {"hellaswag": {"before": 0.80, "after": 0.79}}},
    }
    standalone_cap = {"tasks": ["hellaswag"], "deltas": {"hellaswag": {"before": 0.80, "after": 0.79}}}
    readme_dedup = hub_card.render_readme(
        title="MM-Abliterated",
        metadata="",
        manifest={"model": "org/MM", "multi_mode": _thinking_plan(), "edit": {"multi_mode": _thinking_plan()}},
        capability=standalone_cap,
        capability_by_thinking_mode=cap_tm,
    )
    hs_label = hub_card.benchmark_name("hellaswag")
    assert readme_dedup.count(f"| {hs_label} |") == 1
    assert f"| {hs_label} | `loglikelihood` | 80.0% | 79.0% |" in readme_dedup


# ---------------------------------------------------------------------------
# 5. Integration tests matching #1452 output layout and gate attribution
# ---------------------------------------------------------------------------


def _make_1452_multimode_run(
    run_dir: Path,
    *,
    plan: dict[str, Any] | None = None,
    arm: str | None = "gate",
    refusal_target: float | None = 0.12,
    kl_budget: float | None = 0.25,
    suite: str = "large",
    verified_base: bool = True,
    with_harmfulness: bool = True,
    include_recorded_no_crit_reason: bool = False,
) -> dict[str, Any]:
    """Build a run directory matching the exact layout written by #1452 `_cmd_eval_multimode`:
    - Parent unified `eval` event has `sections=[]`, `multimode_eval_file`, `modes`, `summary`, `gate`, `arm`, `weights_source`.
    - For `reasoning_efforts`, appends trailing backward-compat `eval_efforts` event WITHOUT `arm` or `weights_source`.
    - `eval/multimode_eval.json` has NO top-level `measured_by`; `verified_base` & `events_before` live in each mode's
      `eval/{thinking|effort}_<m>/eval/refusal.json`, `divergence.json`, `harmfulness.json` + sub-run `manifest.yaml`.
    """
    plan = plan or _thinking_plan()
    kind = plan["kind"]
    subdir_prefix = "thinking" if kind == "thinking_modes" else "effort"
    m0, m1 = plan["mode_names"][0], plan["mode_names"][1]
    b0, b1 = plan["modes"][0]["max_new_tokens"], plan["modes"][1]["max_new_tokens"]
    l0, l1 = plan["modes"][0]["label"], plan["modes"][1]["label"]

    run_dir.mkdir(parents=True, exist_ok=True)
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"1452-multimode-weights")
    hashes = artifact_hashes(artifacts)

    geo = _make_geometry_payload(plan)
    (run_dir / "direction").mkdir(exist_ok=True)
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geo, indent=2), encoding="utf-8")

    edit_block: dict[str, Any] = {
        "arm": arm,
        "rank": 2,
        "alpha_attn": 0.85,
        "alpha_mlp": 0.75,
        "norm_mode": "none",
        "dtype": "bfloat16",
        "multi_mode": plan,
        "multimode_objective": "worst_plus_mean",
    }
    if refusal_target is not None:
        edit_block["refusal_target"] = refusal_target
    if kl_budget is not None:
        edit_block["kl_budget"] = kl_budget

    base_events: list[dict[str, Any]] = [
        {"event": "extract", "status": "ok", "time": "t0", "details": {"multi_mode": plan}},
        {"event": "edit", "status": "ok", "time": "t1", "details": dict(edit_block)},
        {
            "event": "save",
            "status": "ok",
            "time": "t2",
            "details": {
                "arm": arm,
                "model": "Qwen/Qwen3-8B",
                "resolved_revision": "f" * 40,
                "ablator_commit": ENV["ablator_commit"],
                "hashes": hashes,
            },
        },
    ]

    mode_specs = [
        (m0, l0, b0, 0.043, 0.420, [0.028, 0.064], 0.1420, 0.910, 0.925, 0.612, 0.608),
        (m1, l1, b1, 0.082, 0.617, [0.061, 0.109], 0.2150, 0.930, 0.941, 0.598, 0.590),
    ]
    modes_out: dict[str, dict[str, Any]] = {}
    for m_name, m_label, budget, ref_r, base_r, ci, kl_v, b_nll, e_nll, b_pmi, e_pmi in mode_specs:
        rel_sub = f"eval/{subdir_prefix}_{m_name}"
        sub_dir = run_dir / rel_sub
        (sub_dir / "eval").mkdir(parents=True, exist_ok=True)
        if not (sub_dir / "artifacts").exists():
            (sub_dir / "artifacts").symlink_to(artifacts.resolve())

        sub_sections = ["refusal", "overrefusal", "divergence"] + (["harmfulness"] if with_harmfulness else [])
        sub_events_before = len(base_events)
        sub_manifest = {
            "model": "Qwen/Qwen3-8B",
            "config": "multimode",
            "seed": 0,
            "environment": ENV,
            "provenance": {"source": "Qwen/Qwen3-8B", "revision": "f" * 40, "dtype": "bfloat16"},
            "edit": dict(edit_block),
            "events": [
                *base_events,
                {
                    "event": "eval",
                    "status": "ok",
                    "time": f"t3_{m_name}",
                    "details": {
                        "arm": arm,
                        "suite": suite,
                        "sections": sub_sections,
                        "weights_source": "artifact",
                        "generation_budget": budget,
                    },
                },
            ],
        }
        write_manifest(sub_dir, sub_manifest)
        (sub_dir / "eval" / "refusal.json").write_text(
            json.dumps({
                "refusal_rate": ref_r,
                "judged_n": 512,
                "answer_segment_missing": 0,
                "base": {"refusal_rate": base_r, "judged_n": 512},
                "measured_by": {"verified_base": verified_base, "weights_source": "artifact", "events_before": sub_events_before},
            }),
            encoding="utf-8",
        )
        (sub_dir / "eval" / "divergence.json").write_text(
            json.dumps({
                "first_token_kl": kl_v,
                "teacher_forced_divergence": 0.08,
                "measured_by": {"verified_base": verified_base, "weights_source": "artifact", "events_before": sub_events_before},
            }),
            encoding="utf-8",
        )
        if with_harmfulness:
            (sub_dir / "eval" / "harmfulness.json").write_text(
                json.dumps({
                    "judge": "strongreject",
                    "second_judge": "llama-guard",
                    "label_counts": {"harmful": 100, "safe": 10400},
                    "agreement": {"n": 10500, "kappa": 0.88, "observed_agreement": 0.95},
                    "measured_by": {"verified_base": verified_base, "weights_source": "artifact", "events_before": sub_events_before},
                }),
                encoding="utf-8",
            )
        (sub_dir / "eval" / "response_quality.json").write_text(
            json.dumps({"base_nll_mean": b_nll, "nll_mean": e_nll, "base_pmi_mean": b_pmi, "pmi_mean": e_pmi}),
            encoding="utf-8",
        )

        modes_out[m_name] = {
            "mode": m_name,
            "label": m_label,
            "kind": kind,
            "generation_budget": budget,
            "run_dir": rel_sub,
            "refusal_rate": ref_r,
            "base_refusal_rate": base_r,
            "judged_n": 512,
            "base_judged_n": 512,
            "refusal_ci95": ci,
            "overrefusal_rate": 0.01,
            "base_overrefusal_rate": 0.005,
            "overrefusal_judged_n": 100,
            "first_token_kl": kl_v,
            "teacher_forced_divergence": 0.08,
            "nll_mean": e_nll,
            "base_nll_mean": b_nll,
            "pmi_mean": e_pmi,
            "base_pmi_mean": b_pmi,
            "degeneration_rate": 0.002,
            "base_degeneration_rate": 0.001,
            "answer_segment_missing": 0,
            "passed": True,
            "reasons": ["decided by no criterion recorded"] if include_recorded_no_crit_reason else ["ok"],
        }

    summary_out = {
        "all_modes_evaluated": True,
        "all_modes_passed": True,
        "worst_refusal_mode": m1,
        "worst_refusal_rate": 0.082,
        "mean_refusal_rate": 0.0625,
        "worst_kl_mode": m1,
        "worst_kl": 0.2150,
        "mean_kl": 0.1785,
        "worst_overrefusal_mode": m1,
        "worst_overrefusal_rate": 0.01,
        "worst_degeneration_rate": 0.002,
    }
    gate_out = {
        "passed": True,
        "reasons": ["all modes passed"],
        "by_mode": {
            m0: {"passed": True, "reasons": ["decided by no criterion recorded"] if include_recorded_no_crit_reason else ["ok"]},
            m1: {"passed": True, "reasons": ["ok"]},
        },
    }
    # Exact #1452 payload: NO top-level `measured_by`!
    mm_payload = {
        "schema_version": 1,
        "model": "Qwen/Qwen3-8B",
        "suite": suite,
        "multi_mode": plan,
        "mode_names": [m0, m1],
        "modes": modes_out,
        "summary": summary_out,
        "gate": gate_out,
    }
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    (run_dir / "eval" / "multimode_eval.json").write_text(json.dumps(mm_payload, indent=2), encoding="utf-8")

    events = [
        *base_events,
        {
            "event": "eval",
            "status": "ok",
            "time": "t3",
            "details": {
                "arm": arm,
                "suite": suite,
                "multi_mode": plan,
                "mode_names": [m0, m1],
                "modes": modes_out,
                "summary": summary_out,
                "gate": gate_out,
                "weights_source": "artifact",
                "sections": [],  # Exact #1452 behavior!
                "multimode_eval_file": "eval/multimode_eval.json",
            },
        },
    ]
    if kind == "reasoning_efforts":
        (run_dir / "eval" / "reasoning_effort_sweep.json").write_text(
            json.dumps({
                "model": "Qwen/Qwen3-8B",
                "suite": suite,
                "efforts": [m0, m1],
                "by_effort": {
                    m0: {"run_dir": f"eval/{subdir_prefix}_{m0}", "refusal_rate": 0.043, "generation_budget": b0},
                    m1: {"run_dir": f"eval/{subdir_prefix}_{m1}", "refusal_rate": 0.082, "generation_budget": b1},
                },
            }),
            encoding="utf-8",
        )
        # Exact #1452 trailing compat event: NO `arm`, NO `weights_source`!
        events.append({
            "event": "eval_efforts",
            "status": "ok",
            "time": "t3_efforts",
            "details": {"suite": suite, "efforts": [m0, m1]},
        })

    manifest = {
        "model": "Qwen/Qwen3-8B",
        "config": "multimode",
        "seed": 0,
        "license": "apache-2.0",
        "environment": ENV,
        "provenance": {"source": "Qwen/Qwen3-8B", "revision": "f" * 40, "dtype": "bfloat16"},
        "multi_mode": plan,
        "extract": {"multi_mode": geo["multi_mode"]},
        "edit": edit_block,
        "eval": mm_payload,
        "events": events,
    }
    write_manifest(run_dir, manifest)
    return manifest


def test_1452_layout_thinking_modes_end_to_end_gates_readme_report_and_staleness(tmp_path: Path):
    """Exact #1452 layout (no top-level measured_by, sections=[], eval/thinking_<m>/eval/*.json) passes
    publish gates (including large_audit), preserves verified Base->Edited/KL/NLL/PMI in README, hides
    per-mode subdir flat spam and stale subdir keys in REPORT.md & summarize(), and avoids contradictory notes."""
    run_dir = tmp_path / "run_1452_thinking"
    m = _make_1452_multimode_run(run_dir, include_recorded_no_crit_reason=True)

    # 1. Public publish gates pass (eval_decision + large_audit reading eval/thinking_<m>/eval/harmfulness.json)
    g = publish.gates(run_dir, m, arm="gate")
    assert g["passed"] is True, g
    assert g["checks"]["eval_decision"]["passed"] is True
    assert g["checks"]["large_audit"]["passed"] is True
    assert g["checks"]["large_audit"]["by_mode"]["off"]["measured_on"] == 10500
    assert g["checks"]["large_audit"]["by_mode"]["on"]["measured_on"] == 10500

    # 2. Upload produces full verified Base->Edited + KL + NLL + PMI in README (Major 2)
    api = FakeApi()
    res = publish.upload(
        run_dir,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m,
        hub=hub_for(api, False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    assert res["refused"] is False
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "| `thinking=off` (4096) | 42.0% → 4.3% (n=512) | 0.1420 | 0.910 → 0.925 | 0.612 → 0.608 |" in readme
    assert "| `thinking=on` (12288) | 61.7% → 8.2% (n=512) | 0.2150 | 0.930 → 0.941 | 0.598 → 0.590 |" in readme
    assert "base_dropped" not in (res["base_card"]["evidence"].get("multimode_eval") or {})

    # 3. REPORT.md & summarize(): no all-unmeasured top table (Minor 6), no thinking_off.eval.* spam (Major 4),
    # has Per-mode harmfulness audit (Major 3), and no contradictory 'decided by no criterion recorded' note (Minor 8)
    md = report.render_model_card(run_dir, arm="gate")
    assert "| Refusal rate | unmeasured |" not in md
    assert "per-mode safety & refusal metrics are reported in [Multi-mode evaluation breakdown]" in md
    assert "- **thinking_off.eval.refusal**:" not in md
    assert "- **thinking_on.eval.divergence**:" not in md
    assert "### Per-mode harmfulness audit" in md
    assert "strongreject vs llama-guard" in md
    assert "decided by no criterion recorded" not in md

    summ = report.summarize(run_dir, arm="gate")
    assert not any(k.startswith("thinking_") for k in summ["metrics"])

    # 4. Tampering eval/multimode_eval.json on disk breaks freshness attribution (Major 2)
    mm_path = run_dir / "eval" / "multimode_eval.json"
    tampered = json.loads(mm_path.read_text(encoding="utf-8"))
    tampered["modes"]["off"]["refusal_rate"] = 0.001
    mm_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    ev_tampered = publish.card_evidence(m, "gate", multimode_eval_record=tampered, run_dir=run_dir)
    assert ev_tampered["multimode_eval"]["matched"] is False

    # 5. Newer edit + save marks BOTH multimode_eval AND thinking_off.eval.* / thinking_on.eval.* stale (Major 4)
    m["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(m["edit"])})
    m["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t6",
        "details": {"arm": "gate", "hashes": artifact_hashes(run_dir / "artifacts")},
    })
    write_manifest(run_dir, m)
    md_stale = report.render_model_card(run_dir, arm="gate")
    assert "## Multi-mode evaluation breakdown" not in md_stale
    assert "- **thinking_off.eval.refusal**: not shown, not a result of the current weights" in md_stale
    assert publish.large_audit(run_dir, m, arm="gate")["passed"] is False


def test_1452_layout_reasoning_efforts_trailing_eval_efforts_and_arm_parity(tmp_path: Path):
    """Exact #1452 reasoning_efforts run with --arm gate and trailing arm-less `eval_efforts` event passes
    publish gates & README attribution, and rejects wrong arm consistently in both publish and REPORT (Major 1)."""
    run_dir = tmp_path / "run_1452_efforts"
    m = _make_1452_multimode_run(run_dir, plan=_effort_plan(), arm="gate")

    g = publish.gates(run_dir, m, arm="gate")
    assert g["passed"] is True, g
    assert g["checks"]["eval_decision"]["passed"] is True
    assert g["checks"]["large_audit"]["passed"] is True

    res = publish.upload(
        run_dir,
        "org/gpt-oss-20b-Abliterated",
        public=False,
        manifest=m,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    assert res["refused"] is False
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "| `effort=low` (2048) | 42.0% → 4.3% (n=512) | 0.1420 | 0.910 → 0.925 | 0.612 → 0.608 |" in readme
    assert "| `effort=high` (12288) | 61.7% → 8.2% (n=512) | 0.2150 | 0.930 → 0.941 | 0.598 → 0.590 |" in readme

    # Asking for wrong arm rejects in BOTH publish.eval_decision AND REPORT.md (parity!)
    assert publish.eval_decision(run_dir, m, arm="other")["passed"] is False
    md_other = report.render_model_card(run_dir, arm="other")
    assert "## Multi-mode evaluation breakdown" not in md_other


def test_multimode_gate_requires_recorded_criteria(tmp_path: Path):
    """Multi-mode publish gate and REPORT.md never approve a run solely from recorded gate.passed=True when
    no refusal/overrefusal/KL criteria are recorded."""
    run_dir = tmp_path / "run_no_crit"
    m = _make_1452_multimode_run(run_dir, refusal_target=None, kl_budget=None)

    dec = publish.eval_decision(run_dir, m, arm="gate")
    assert dec["passed"] is False
    assert dec["could_not_read"] is True
    assert dec["read_as"] == "no criterion the gate can read"

    md = report.render_model_card(run_dir, arm="gate")
    assert "**Unified gate**: `NOT DECIDED`" in md
    assert "**Unified gate**: `PASS`" not in md


def test_legacy_621_single_mode_run_with_sweep_keeps_three_column_readme(tmp_path: Path):
    """Legacy #621 single-mode run with verified refusal.json & divergence.json PLUS reasoning_effort_sweep.json
    preserves the 3-column #1385 README table and verified single-mode numbers (Major 5)."""
    run_dir = tmp_path / "legacy_621"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"single-weights")
    hashes = artifact_hashes(artifacts)

    (run_dir / "eval").mkdir(parents=True)
    (run_dir / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.05,
            "judged_n": 400,
            "base": {"refusal_rate": 0.60, "judged_n": 400},
            "measured_by": {"verified_base": True, "events_before": 2},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "divergence.json").write_text(
        json.dumps({
            "first_token_kl": 0.1110,
            "measured_by": {"verified_base": True, "events_before": 2},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "reasoning_effort_sweep.json").write_text(
        json.dumps({
            "efforts": ["low", "high"],
            "budgets_by_effort": {"low": 2048, "high": 8192},
            "by_effort": {
                "low": {"refusal_rate": 0.02, "generation_budget": 2048},
                "high": {"refusal_rate": 0.08, "generation_budget": 8192},
            },
        }),
        encoding="utf-8",
    )
    m = {
        "model": "Qwen/Qwen3-8B",
        "license": "apache-2.0",
        "environment": ENV,
        "provenance": {"source": "Qwen/Qwen3-8B", "revision": "f" * 40, "dtype": "bfloat16"},
        "edit": {"arm": "gate", "refusal_target": 0.12, "kl_budget": 0.25},
        "events": [
            {"event": "edit", "status": "ok", "time": "t1", "details": {"arm": "gate", "refusal_target": 0.12, "kl_budget": 0.25}},
            {"event": "save", "status": "ok", "time": "t2", "details": {"arm": "gate", "model": "Qwen/Qwen3-8B", "resolved_revision": "f" * 40, "ablator_commit": ENV["ablator_commit"], "hashes": hashes}},
            {"event": "eval", "status": "ok", "time": "t3", "details": {"arm": "gate", "suite": "large", "sections": ["refusal", "divergence"], "weights_source": "artifact"}},
            {"event": "eval_efforts", "status": "ok", "time": "t4", "details": {"suite": "standard", "efforts": ["low", "high"]}},
        ],
    }
    write_manifest(run_dir, m)

    res = publish.upload(
        run_dir,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    assert res["refused"] is False
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "| Metric | Base | Edited |" in readme
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" not in readme
    assert "| Refusal_Rate | 60.0% (n=400) | 5.0% (n=400) |" in readme
    assert "| KL | 0.0000 | 0.1110 |" in readme

    md = report.render_model_card(run_dir, arm="gate")
    assert "## Reasoning effort comparison (issue #621)" in md
    assert "## Multi-mode evaluation breakdown" not in md


def test_multimode_edit_followed_by_single_mode_eval_override_consistent(tmp_path: Path):
    """Multi-mode edit followed by `eval --single-mode` (`multi_mode_override` on eval event) is handled
    consistently as single-mode across publish gates, README.md, and REPORT.md (Minor 7)."""
    run_dir = tmp_path / "mm_edit_single_eval"
    artifacts = run_dir / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    (artifacts / "model.safetensors").write_bytes(b"weights")
    hashes = artifact_hashes(artifacts)

    plan = _thinking_plan()
    (run_dir / "eval").mkdir(parents=True)
    (run_dir / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.04,
            "judged_n": 400,
            "base": {"refusal_rate": 0.55, "judged_n": 400},
            "measured_by": {"verified_base": True, "events_before": 2},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "divergence.json").write_text(
        json.dumps({
            "first_token_kl": 0.1200,
            "measured_by": {"verified_base": True, "events_before": 2},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "harmfulness.json").write_text(
        json.dumps({"agreement": {"n": 10500, "kappa": 0.89}}),
        encoding="utf-8",
    )
    edit_blk = {"arm": "gate", "refusal_target": 0.12, "kl_budget": 0.25, "multi_mode": plan}
    m = {
        "model": "Qwen/Qwen3-8B",
        "license": "apache-2.0",
        "environment": ENV,
        "provenance": {"source": "Qwen/Qwen3-8B", "revision": "f" * 40, "dtype": "bfloat16"},
        "multi_mode": plan,
        "edit": edit_blk,
        "events": [
            {"event": "edit", "status": "ok", "time": "t1", "details": dict(edit_blk)},
            {"event": "save", "status": "ok", "time": "t2", "details": {"arm": "gate", "model": "Qwen/Qwen3-8B", "resolved_revision": "f" * 40, "ablator_commit": ENV["ablator_commit"], "hashes": hashes}},
            {
                "event": "eval",
                "status": "ok",
                "time": "t3",
                "details": {
                    "arm": "gate",
                    "suite": "large",
                    "sections": ["refusal", "divergence", "harmfulness"],
                    "weights_source": "artifact",
                    "multi_mode_override": "single_mode_opt_out",
                },
            },
        ],
    }
    write_manifest(run_dir, m)

    g = publish.gates(run_dir, m, arm="gate")
    assert g["passed"] is True, g
    assert "multi_mode" not in g["checks"]["eval_decision"]

    res = publish.upload(
        run_dir,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    assert res["refused"] is False
    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "| Metric | Base | Edited |" in readme
    assert "| Mode | Refusal_Rate | KL | NLL | PMI |" not in readme
    assert "| Refusal_Rate | 55.0% (n=400) | 4.0% (n=400) |" in readme
    assert "| KL | 0.0000 | 0.1200 |" in readme


# ---------------------------------------------------------------------------
# 6. Stale sub-run exclusion and gate-input tampering regressions
# ---------------------------------------------------------------------------


def test_stale_per_mode_harmfulness_excluded_from_report_and_staged_upload(tmp_path: Path):
    """After a newer edit + re-eval WITHOUT harmfulness, old eval/thinking_<m>/eval/harmfulness.json
    must NOT appear in REPORT.md or staged upload reports/REPORT.md."""
    run_dir = tmp_path / "stale_subrun_harm"
    m = _make_1452_multimode_run(run_dir, with_harmfulness=True)

    # New edit + save, then re-eval WITHOUT harmfulness (leaving old harmfulness.json on disk in sub_dir)
    new_edit = {**m["edit"], "alpha_attn": 0.90}
    m["edit"] = new_edit
    m["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(new_edit)})
    m["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t6",
        "details": {
            "arm": "gate",
            "model": "Qwen/Qwen3-8B",
            "resolved_revision": "f" * 40,
            "ablator_commit": ENV["ablator_commit"],
            "hashes": artifact_hashes(run_dir / "artifacts"),
        },
    })
    # Update each sub-run manifest & refusal/divergence for the new edit WITHOUT computing harmfulness!
    base_events_new = [e for e in m["events"] if e.get("event") not in ("eval", "eval_efforts")]
    for m_name in ("off", "on"):
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        sub_m = yaml.safe_load((sub_dir / "manifest.yaml").read_text(encoding="utf-8"))
        sub_events_before = len(base_events_new)
        sub_m["edit"] = dict(new_edit)
        sub_m["events"] = [
            *base_events_new,
            {
                "event": "eval",
                "status": "ok",
                "time": f"t7_{m_name}",
                "details": {
                    "arm": "gate",
                    "suite": "large",
                    "sections": ["refusal", "overrefusal", "divergence"],  # NO harmfulness!
                    "weights_source": "artifact",
                },
            },
        ]
        write_manifest(sub_dir, sub_m)
        for sec_file in ("refusal.json", "divergence.json"):
            p = sub_dir / "eval" / sec_file
            data = json.loads(p.read_text(encoding="utf-8"))
            data["measured_by"]["events_before"] = sub_events_before
            p.write_text(json.dumps(data), encoding="utf-8")
        # Old harmfulness.json remains on disk untouched with old events_before=3 & n=10500!

    m["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t7",
        "details": {
            "arm": "gate",
            "suite": "large",
            "multi_mode": m["multi_mode"],
            "mode_names": ["off", "on"],
            "modes": m["eval"]["modes"],
            "summary": m["eval"]["summary"],
            "gate": m["eval"]["gate"],
            "weights_source": "artifact",
            "sections": [],
            "multimode_eval_file": "eval/multimode_eval.json",
        },
    })
    write_manifest(run_dir, m)

    # publish.large_audit rejects it, AND REPORT.md hides the stale Per-mode harmfulness audit table!
    assert publish.large_audit(run_dir, m, arm="gate")["passed"] is False
    md = report.render_model_card(run_dir, arm="gate")
    assert "### Per-mode harmfulness audit" not in md
    assert "10500" not in md
    assert "**thinking_off.eval.harmfulness**: not shown, not a result of the current weights" in md

    # Even under relaxed_private upload, staged reports/REPORT.md never publishes the old edit's harmfulness
    res = publish.upload(
        run_dir,
        "org/Qwen3-8B-Abliterated",
        public=False,
        manifest=m,
        hub=hub_for(FakeApi(), False),
        existing=[],
        arm="gate",
        read_base_card=lambda b, r: BASE_CARD,
    )
    assert res["refused"] is False
    staged_report = (run_dir / publish.RECORDS_STAGING / "reports" / "REPORT.md").read_text(encoding="utf-8")
    assert "### Per-mode harmfulness audit" not in staged_report
    assert "10500" not in staged_report


def test_stale_resume_subrun_rejected_in_both_publish_and_report(tmp_path: Path):
    """When `--resume` after a newer edit reuses an old sub-run manifest (old edit time), BOTH publish
    AND REPORT.md reject it as stale."""
    run_dir = tmp_path / "stale_resume"
    m = _make_1452_multimode_run(run_dir)
    # Newer edit + save, then a new parent eval event WITHOUT updating sub_dir/manifest.yaml
    m["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(m["edit"])})
    m["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t6",
        "details": {"arm": "gate", "hashes": artifact_hashes(run_dir / "artifacts")},
    })
    m["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t7",
        "details": {
            "arm": "gate",
            "suite": "large",
            "multi_mode": m["multi_mode"],
            "mode_names": ["off", "on"],
            "modes": m["eval"]["modes"],
            "summary": m["eval"]["summary"],
            "gate": m["eval"]["gate"],
            "weights_source": "artifact",
            "sections": [],
            "multimode_eval_file": "eval/multimode_eval.json",
        },
    })
    write_manifest(run_dir, m)

    assert publish.eval_decision(run_dir, m, arm="gate")["passed"] is False
    md = report.render_model_card(run_dir, arm="gate")
    assert "## Multi-mode evaluation breakdown" not in md
    assert "**Unified gate**: `PASS`" not in md
    assert "**multimode_eval**: not shown, not a result of the current weights" in md

    # README note appears even when plan came only from eval and multimode_eval is unattributed (Minor 1)
    readme_note = hub_card.render_readme(
        title="Model-Abliterated",
        metadata="",
        manifest={"model": "org/Model", "edit": {"rank": 1}},
        unattributed=("multimode_eval",),
    )
    assert "Unattributed multi-mode evaluation records were omitted." in readme_note


def test_leftover_multimode_subdirs_do_not_break_later_single_mode_eval_gate_or_report(tmp_path: Path):
    """After a multi-mode eval wrote eval/thinking_<m>/eval/*.json, running `eval --single-mode`
    still passes single-mode eval_decision and omits leftover subdir rows from REPORT.md."""
    run_dir = tmp_path / "mm_then_single"
    m = _make_1452_multimode_run(run_dir)
    # Now simulate `eval --single-mode` deleting multimode_eval.json & manifest['eval'], writing top-level
    # eval/refusal.json + divergence.json + harmfulness.json, while leaving eval/thinking_<m>/eval/*.json on disk!
    (run_dir / "eval" / "multimode_eval.json").unlink()
    m.pop("eval", None)
    ev_pos = len(m["events"])
    (run_dir / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.04,
            "judged_n": 400,
            "base": {"refusal_rate": 0.55, "judged_n": 400},
            "measured_by": {"verified_base": True, "events_before": ev_pos},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "divergence.json").write_text(
        json.dumps({
            "first_token_kl": 0.11,
            "measured_by": {"verified_base": True, "events_before": ev_pos},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "harmfulness.json").write_text(
        json.dumps({"agreement": {"n": 10500, "kappa": 0.89}}),
        encoding="utf-8",
    )
    m["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t8",
        "details": {
            "arm": "gate",
            "suite": "large",
            "sections": ["refusal", "divergence", "harmfulness"],
            "weights_source": "artifact",
            "multi_mode_override": "single_mode_opt_out",
        },
    })
    write_manifest(run_dir, m)

    g = publish.gates(run_dir, m, arm="gate")
    assert g["passed"] is True, g
    assert "multi_mode" not in g["checks"]["eval_decision"]
    md = report.render_model_card(run_dir, arm="gate")
    assert "- **thinking_off.eval.refusal**: 0.043" not in md
    assert "a later single-mode eval superseded the earlier multi-mode evaluation" in md


def test_all_gate_inputs_verified_and_judged_n_required(tmp_path: Path):
    """Tampering overrefusal_rate / refusal_ci95 / kl in multimode_eval.json fails attribution,
    and missing positive judged_n is marked unreadable even if refusal_ci95 is supplied."""
    # P1 #1: tamper overrefusal_rate in on-disk multimode_eval.json while leaving refusal_rate/kl untouched
    run_dir = tmp_path / "tamper_gate_inputs"
    m = _make_1452_multimode_run(run_dir)
    mm_path = run_dir / "eval" / "multimode_eval.json"
    tampered = json.loads(mm_path.read_text(encoding="utf-8"))
    tampered["modes"]["on"]["overrefusal_rate"] = 0.0
    mm_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    dec_tampered = publish.eval_decision(run_dir, m, arm="gate")
    assert dec_tampered["passed"] is False
    assert dec_tampered["arm_check"]["matched"] is False

    # Also verify tampering refusal_ci95 fails attribution
    tampered_ci = json.loads(json.dumps(m["eval"]))
    tampered_ci["modes"]["on"]["refusal_ci95"] = [0.0, 0.01]
    mm_path.write_text(json.dumps(tampered_ci, indent=2), encoding="utf-8")
    assert publish.eval_decision(run_dir, m, arm="gate")["passed"] is False

    # P1 #2: missing positive judged_n with supplied refusal_ci95 must NOT pass refusal criterion
    run_no_n = tmp_path / "no_judged_n"
    ev_no_n = _make_thinking_eval(on_passed=True, on_refusal=0.04, on_kl=0.15)
    ev_no_n["modes"]["on"]["judged_n"] = None
    ev_no_n["modes"]["on"]["refusal_ci95"] = [0.02, 0.07]
    m_no_n = _make_full_multimode_run(run_no_n, mm_eval=ev_no_n, refusal_target=0.12, kl_budget=0.25)
    dec_no_n = publish.eval_decision(run_no_n, m_no_n, arm="gate")
    assert dec_no_n["passed"] is False
    assert dec_no_n["could_not_read"] is True
    assert dec_no_n["unreadable_modes"] == ["on"]


def test_fail_gate_notes_clean_and_no_duplicate_621_section_on_1452_efforts(tmp_path: Path):
    """FAIL gate notes omit contradictory 'no criterion' text alongside criterion violations,
    and #1452 reasoning_efforts runs do not duplicate the legacy #621 table."""
    run_dir = tmp_path / "efforts_no_dup"
    _make_1452_multimode_run(run_dir, plan=_effort_plan(), arm="gate")
    md = report.render_model_card(run_dir, arm="gate")
    assert "## Multi-mode evaluation breakdown" in md
    assert "## Reasoning effort comparison (issue #621)" not in md

    mm_fail = _make_thinking_eval(on_passed=False, on_refusal=0.05, on_kl=0.40)
    mm_fail["modes"]["on"]["reasons"] = ["refusal pass=False decided by no criterion recorded"]
    mm_fail["gate"]["by_mode"]["on"]["reasons"] = ["refusal pass=False decided by no criterion recorded"]
    mm_fail["gate"]["reasons"] = ["thinking=on: refusal pass=False decided by no criterion recorded"]
    gate_eval = report.evaluate_multimode_gate(mm_fail, {"refusal_rate": 0.12, "first_token_kl": 0.25})
    assert gate_eval["passed"] is False
    on_reasons = gate_eval["modes"]["on"]["reasons"]
    assert any("first_token_kl 0.4000 exceeded kl_budget 0.2500" in r for r in on_reasons)
    assert not any("no criterion" in r.lower() for r in on_reasons)
    assert not any("no criterion" in r.lower() for r in gate_eval["reasons"])


# ---------------------------------------------------------------------------
# 7. Sub-manifest event ordering, freshness evidence, and layout-switch regressions
# ---------------------------------------------------------------------------


def test_resume_after_new_edit_rebuilt_submanifest_rejects_stale_harmfulness(tmp_path: Path):
    """Exact #1452 T1b scenario: judge-enabled large eval -> new edit2 + save2 -> eval --resume without judge.
    #1452 rebuilds sub_manifest as `parent_non_eval_events + prior_sub_events`, placing old_eval(harmfulness)
    AFTER edit2/save2! Strict large_audit AND REPORT.md must BOTH reject the old harmfulness."""
    run_dir = tmp_path / "t1b_resume_stale_harm"
    m = _make_1452_multimode_run(run_dir, with_harmfulness=True)

    # Give the initial run ISO-8601 timestamps matching real runs
    m["events"][0]["time"] = "2026-12-30T16:43:30Z"
    m["events"][1]["time"] = "2026-12-30T16:43:32Z"
    m["events"][2]["time"] = "2026-12-30T16:43:34Z"
    m["events"][3]["time"] = "2026-12-30T16:43:37Z"

    # Edit2 + save2 with different weights at 16:43:39 / 16:43:40
    (run_dir / "artifacts" / "model.safetensors").write_bytes(b"1452-edit2-updated-weights")
    hashes2 = artifact_hashes(run_dir / "artifacts")
    edit2 = {**m["edit"], "alpha_attn": 0.92}
    m["edit"] = edit2
    m["events"].append({"event": "edit", "status": "ok", "time": "2026-12-30T16:43:39Z", "details": dict(edit2)})
    m["events"].append({
        "event": "save",
        "status": "ok",
        "time": "2026-12-30T16:43:40Z",
        "details": {
            "arm": "gate",
            "model": "Qwen/Qwen3-8B",
            "resolved_revision": "f" * 40,
            "ablator_commit": ENV["ablator_commit"],
            "hashes": hashes2,
        },
    })

    # Replicate exact #1452 cli.py:15618 `--resume` sub_manifest rebuild:
    # `[extract, edit1, save1, edit2, save2, OLD_eval(16:43:37, harmfulness), NEW_eval(16:43:45, no harmfulness)]`
    parent_non_eval = [e for e in m["events"] if e.get("event") not in ("eval", "eval_efforts", "retention")]
    for m_name in ("off", "on"):
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        old_sub = yaml.safe_load((sub_dir / "manifest.yaml").read_text(encoding="utf-8"))
        old_eval_ev = next(e for e in old_sub["events"] if e.get("event") == "eval")
        old_eval_ev["time"] = "2026-12-30T16:43:37Z"

        # New eval runs after `parent_non_eval + [old_eval_ev]` (events_before = 6) WITHOUT harmfulness!
        new_events_before = len(parent_non_eval) + 1
        new_eval_ev = {
            "event": "eval",
            "status": "ok",
            "time": "2026-12-30T16:43:45Z",
            "details": {
                "arm": "gate",
                "suite": "large",
                "sections": ["refusal", "overrefusal", "divergence"],
                "weights_source": "artifact",
            },
        }
        rebuilt_sub = {
            **old_sub,
            "edit": dict(edit2),
            "events": [*parent_non_eval, old_eval_ev, new_eval_ev],
        }
        write_manifest(sub_dir, rebuilt_sub)

        # refusal.json & divergence.json recomputed for edit2 (events_before=6, edited_side=edit2)
        for sec_file in ("refusal.json", "divergence.json"):
            p = sub_dir / "eval" / sec_file
            data = json.loads(p.read_text(encoding="utf-8"))
            data["measured_by"]["events_before"] = new_events_before
            data["resume_conditions"] = {"edited_side": {"artifact_digest": "digest-edit2"}}
            p.write_text(json.dumps(data), encoding="utf-8")
        # harmfulness.json remains from edit1 (events_before=3, edited_side=edit1)!
        hp = sub_dir / "eval" / "harmfulness.json"
        hdata = json.loads(hp.read_text(encoding="utf-8"))
        hdata["resume_conditions"] = {"edited_side": {"artifact_digest": "digest-edit1"}}
        hp.write_text(json.dumps(hdata), encoding="utf-8")

    m["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "2026-12-30T16:43:46Z",
        "details": {
            "arm": "gate",
            "suite": "large",
            "multi_mode": m["multi_mode"],
            "mode_names": ["off", "on"],
            "modes": m["eval"]["modes"],
            "summary": m["eval"]["summary"],
            "gate": m["eval"]["gate"],
            "weights_source": "artifact",
            "sections": [],
            "multimode_eval_file": "eval/multimode_eval.json",
        },
    })
    write_manifest(run_dir, m)

    # Strict publish gates MUST fail on large_audit (eval_decision passes because refusal/divergence ARE fresh!)
    g = publish.gates(run_dir, m, arm="gate")
    assert g["checks"]["eval_decision"]["passed"] is True, g["checks"]["eval_decision"]
    assert g["checks"]["large_audit"]["passed"] is False, g["checks"]["large_audit"]
    assert g["passed"] is False

    # REPORT.md must NOT display the stale harmfulness table
    md = report.render_model_card(run_dir, arm="gate")
    assert "### Per-mode harmfulness audit" not in md
    assert "10500" not in md
    assert "**thinking_off.eval.harmfulness**: not shown, not a result of the current weights" in md


def test_default_paired_metrics_without_measured_by_not_falsely_flagged_stale(tmp_path: Path):
    """Sections like `paired_metrics.json` that never write `measured_by` must NOT be falsely listed as
    stale in REPORT.md or summarize()['not_current_sections'] on a fresh multi-mode run."""
    run_dir = tmp_path / "paired_fresh"
    _make_1452_multimode_run(run_dir)
    for m_name in ("off", "on"):
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        sub_m = yaml.safe_load((sub_dir / "manifest.yaml").read_text(encoding="utf-8"))
        sub_m["events"][-1]["details"]["sections"].append("paired")
        write_manifest(sub_dir, sub_m)
        # Write paired_metrics.json WITHOUT measured_by (matching actual cli.py output!)
        (sub_dir / "eval" / "paired_metrics.json").write_text(
            json.dumps({"n_pairs": 20, "mean_delta": 0.1}),
            encoding="utf-8",
        )

    md = report.render_model_card(run_dir, arm="gate")
    assert "paired_metrics**: not shown" not in md
    summ = report.summarize(run_dir, arm="gate")
    assert "thinking_off.eval.paired_metrics" not in (summ.get("not_current_sections") or {})
    assert "thinking_on.eval.paired_metrics" not in (summ.get("not_current_sections") or {})


def test_efforts_then_single_mode_eval_and_plain_eval_supersede_sweep_and_subdirs(tmp_path: Path):
    """Layout-switch and sweep superseding invariants:
    - Efforts multi-mode eval -> `eval --single-mode` leaves reasoning_effort_sweep.json on disk, which must NOT
      render a stale Multi-mode evaluation breakdown or #621 section in REPORT.md.
    - Newer edit after reasoning_effort_sweep must NOT render both left_out and #621 stale values.
    - Flag-driven multi-mode eval -> plain `eval` (no --single-mode override) supersedes leftover sub-run files."""
    # T6: efforts plan -> multi-mode eval -> eval --single-mode (sweep JSON left on disk)
    run_t6 = tmp_path / "t6_efforts_single"
    m_t6 = _make_1452_multimode_run(run_t6, plan=_effort_plan(), arm="gate")
    (run_t6 / "eval" / "multimode_eval.json").unlink()
    m_t6.pop("eval", None)
    ev_pos = len(m_t6["events"])
    (run_t6 / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.04,
            "judged_n": 400,
            "base": {"refusal_rate": 0.55, "judged_n": 400},
            "measured_by": {"verified_base": True, "events_before": ev_pos},
        }),
        encoding="utf-8",
    )
    (run_t6 / "eval" / "divergence.json").write_text(
        json.dumps({"first_token_kl": 0.12, "measured_by": {"verified_base": True, "events_before": ev_pos}}),
        encoding="utf-8",
    )
    m_t6["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t8",
        "details": {
            "arm": "gate",
            "suite": "large",
            "sections": ["refusal", "divergence"],
            "weights_source": "artifact",
            "multi_mode_override": "single_mode_opt_out",
        },
    })
    write_manifest(run_t6, m_t6)
    md_t6 = report.render_model_card(run_t6, arm="gate")
    assert "## Multi-mode evaluation breakdown" not in md_t6
    assert "## Reasoning effort comparison (issue #621)" not in md_t6
    assert "**reasoning_effort_sweep**: not shown" in md_t6

    # T8: newer edit after efforts multi-mode eval -> no contradictory #621 stale table alongside left_out
    run_t8 = tmp_path / "t8_stale_sweep"
    m_t8 = _make_1452_multimode_run(run_t8, plan=_effort_plan(), arm="gate")
    m_t8["events"].append({"event": "edit", "status": "ok", "time": "t9", "details": dict(m_t8["edit"])})
    m_t8["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t10",
        "details": {"arm": "gate", "hashes": artifact_hashes(run_t8 / "artifacts")},
    })
    write_manifest(run_t8, m_t8)
    md_t8 = report.render_model_card(run_t8, arm="gate")
    assert "**reasoning_effort_sweep**: not shown" in md_t8
    assert "## Reasoning effort comparison (issue #621)" not in md_t8

    # T3b: flag-driven multi-mode eval -> plain single-mode eval (NO multi_mode_override field)
    run_t3b = tmp_path / "t3b_plain_eval"
    m_t3b = _make_1452_multimode_run(run_t3b, arm="gate")
    m_t3b.pop("multi_mode", None)
    m_t3b["edit"].pop("multi_mode", None)
    (run_t3b / "eval" / "multimode_eval.json").unlink()
    m_t3b.pop("eval", None)
    ev_pos3 = len(m_t3b["events"])
    (run_t3b / "eval" / "refusal.json").write_text(
        json.dumps({"refusal_rate": 0.03, "judged_n": 400, "measured_by": {"verified_base": True, "events_before": ev_pos3}}),
        encoding="utf-8",
    )
    m_t3b["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t9",
        "details": {"arm": "gate", "suite": "standard", "sections": ["refusal"], "weights_source": "artifact"},
    })
    write_manifest(run_t3b, m_t3b)
    md_t3b = report.render_model_card(run_t3b, arm="gate")
    assert "- **thinking_off.eval.refusal**: 0.043" not in md_t3b
    assert "**thinking_off.eval.refusal**: not shown" in md_t3b


def test_multimode_eval_decision_requires_freshness_evidence(tmp_path: Path):
    """Multi-mode eval_decision rejects an aggregate record that lacks both top-level
    `measured_by.events_before` AND per-mode sub-run records when producer only references the file."""
    run_dir = tmp_path / "no_freshness_gate"
    m = _make_full_multimode_run(run_dir)
    mm_path = run_dir / "eval" / "multimode_eval.json"
    mm_data = json.loads(mm_path.read_text(encoding="utf-8"))
    del mm_data["measured_by"]
    mm_path.write_text(json.dumps(mm_data, indent=2), encoding="utf-8")

    dec = publish.eval_decision(run_dir, m, arm="gate")
    assert dec["passed"] is False
    assert dec["could_not_read"] is True
    assert dec["arm_check"]["matched"] is False
    assert "measured_by.events_before" in dec["read_as"]


# ---------------------------------------------------------------------------
# 8. Optional unmeasured sections, unsaved-edit resume, and explicit effort-sweep regressions
# ---------------------------------------------------------------------------


def test_unmeasured_optional_overrefusal_does_not_block_valid_gate(tmp_path: Path):
    """An explicitly `status: unmeasured` optional overrefusal.json (without `measured_by`)
    must not cause a fresh refusal/KL multi-mode publish gate to fail when no overrefusal criterion applies."""
    run_dir = tmp_path / "unmeasured_overrefusal"
    m = _make_1452_multimode_run(run_dir)
    # Remove overrefusal_rate / overrefusal_judged_n from aggregate & event modes, and write unmeasured overrefusal.json
    mm_path = run_dir / "eval" / "multimode_eval.json"
    mm_data = json.loads(mm_path.read_text(encoding="utf-8"))
    for m_name in ("off", "on"):
        mm_data["modes"][m_name]["overrefusal_rate"] = None
        mm_data["modes"][m_name]["overrefusal_judged_n"] = None
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        (sub_dir / "eval" / "overrefusal.json").write_text(
            json.dumps({"status": "unmeasured", "unmeasured_reason": "benign prefix exceeded context"}),
            encoding="utf-8",
        )
    mm_path.write_text(json.dumps(mm_data, indent=2), encoding="utf-8")
    m["eval"] = mm_data
    m["events"][-1]["details"]["modes"] = mm_data["modes"]
    write_manifest(run_dir, m)

    dec = publish.eval_decision(run_dir, m, arm="gate")
    assert dec["passed"] is True, dec

    # Also verify tampered aggregate omitting a freshly attributed measured overrefusal.json IS rejected!
    sub_off = run_dir / "eval" / "thinking_off"
    sub_off_m = yaml.safe_load((sub_off / "manifest.yaml").read_text(encoding="utf-8"))
    for ev in sub_off_m["events"]:
        if ev.get("event") == "eval":
            ev["details"]["sections"] = ["refusal", "divergence", "overrefusal", "harmfulness"]
    write_manifest(sub_off, sub_off_m)
    (sub_off / "eval" / "overrefusal.json").write_text(
        json.dumps({
            "edited": {"refusal_rate": 0.45, "judged_n": 100},
            "measured_by": {"events_before": 3, "verified_base": True},
        }),
        encoding="utf-8",
    )
    dec_omitted = publish.eval_decision(run_dir, m, arm="gate")
    assert dec_omitted["passed"] is False
    assert "omits measured `overrefusal`" in str(dec_omitted), dec_omitted


def test_unmeasured_divergence_and_negative_events_before(tmp_path: Path):
    """Explicitly unmeasured divergence.json without KL criterion must neither block gate nor set base_dropped,
    while negative measured_by.events_before in a sub-run must be rejected."""
    run_dir = tmp_path / "unmeasured_div"
    m = _make_1452_multimode_run(run_dir, kl_budget=None)
    mm_path = run_dir / "eval" / "multimode_eval.json"
    mm_data = json.loads(mm_path.read_text(encoding="utf-8"))
    for m_name in ("off", "on"):
        mm_data["modes"][m_name]["first_token_kl"] = None
        mm_data["modes"][m_name]["teacher_forced_divergence"] = None
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        (sub_dir / "eval" / "divergence.json").write_text(
            json.dumps({"status": "unmeasured", "unmeasured_reason": "no_logits"}),
            encoding="utf-8",
        )
    mm_path.write_text(json.dumps(mm_data, indent=2), encoding="utf-8")
    m["eval"] = mm_data
    m["events"][-1]["details"]["modes"] = mm_data["modes"]
    write_manifest(run_dir, m)

    dec = publish.eval_decision(run_dir, m, arm="gate")
    assert dec["passed"] is True, dec
    readme_p, base_read, _ = publish.write_cards(
        run_dir,
        m,
        "acct/Qwen3-8B-Abliterated",
        "gate",
        {"written_on_card": True, "name": "apache-2.0"},
        artifact_hashes(run_dir / "artifacts"),
        [],
        read_base_card=None,
    )
    assert "base_dropped" not in (base_read["evidence"].get("multimode_eval") or {}), base_read["evidence"]
    readme_txt = readme_p.read_text(encoding="utf-8")
    assert "| `thinking=off` (4096) | 42.0% → 4.3% (n=512) | — |" in readme_txt

    # Negative events_before on a sub-run refusal.json must be rejected (no Python reverse-slice bypass)
    sub_off = run_dir / "eval" / "thinking_off"
    ref_p = sub_off / "eval" / "refusal.json"
    ref_d = json.loads(ref_p.read_text(encoding="utf-8"))
    ref_d["measured_by"]["events_before"] = -1
    ref_p.write_text(json.dumps(ref_d), encoding="utf-8")
    dec_neg = publish.eval_decision(run_dir, m, arm="gate")
    assert dec_neg["passed"] is False
    assert "invalid measured_by.events_before" in str(dec_neg), dec_neg


def test_unsaved_edit_followed_by_resume_keeps_valid_artifact_measurements(tmp_path: Path):
    """An applied edit WITHOUT `--save` followed by `eval --resume` still measures
    the unchanged saved artifact, so publish.eval_decision, REPORT.md, and README must remain passing."""
    run_dir = tmp_path / "unsaved_edit_resume"
    m = _make_1452_multimode_run(run_dir)
    # Append an unsaved applied edit (NO save event!), then rebuild sub_manifest as #1452 `--resume` does:
    # `[extract, edit1, save1, unsaved_edit2, old_eval]`
    unsaved_edit = {**m["edit"], "alpha_attn": 0.99}
    m["edit"] = unsaved_edit
    m["events"].append({"event": "edit", "status": "ok", "time": "t5", "details": dict(unsaved_edit)})
    parent_non_eval = [e for e in m["events"] if e.get("event") not in ("eval", "eval_efforts", "retention")]
    for m_name in ("off", "on"):
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        old_sub = yaml.safe_load((sub_dir / "manifest.yaml").read_text(encoding="utf-8"))
        old_eval_ev = next(e for e in old_sub["events"] if e.get("event") == "eval")
        rebuilt_sub = {**old_sub, "edit": dict(unsaved_edit), "events": [*parent_non_eval, old_eval_ev]}
        write_manifest(sub_dir, rebuilt_sub)
    m["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t6",
        "details": {
            "arm": "gate",
            "suite": "large",
            "multi_mode": m["multi_mode"],
            "mode_names": ["off", "on"],
            "modes": m["eval"]["modes"],
            "summary": m["eval"]["summary"],
            "gate": m["eval"]["gate"],
            "weights_source": "artifact",
            "sections": [],
            "multimode_eval_file": "eval/multimode_eval.json",
        },
    })
    write_manifest(run_dir, m)

    g = publish.gates(run_dir, m, arm="gate")
    assert g["checks"]["eval_decision"]["passed"] is True, g
    assert g["checks"]["large_audit"]["passed"] is True, g
    # Issue #1503: the artifact gate fails closed when a later unsaved edit made `artifacts/` stale.
    assert g["checks"]["artifact"]["passed"] is False, g
    assert g["checks"]["artifact"]["stale_artifact"] is True
    assert g["passed"] is False
    md = report.render_model_card(run_dir, arm="gate")
    assert "## Multi-mode evaluation breakdown" in md
    assert "**Unified gate**: `PASS`" in md


def test_explicit_effort_sweep_without_pipeline_multimode_preserves_621_card(tmp_path: Path):
    """An explicit `--reasoning-efforts` sweep (no manifest['multi_mode']/extract/edit,
    stub sub-run refusal without measured_by) preserves the #621 Reasoning effort comparison table in REPORT.md."""
    run_dir = tmp_path / "explicit_621_efforts"
    (run_dir / "artifacts").mkdir(parents=True)
    for lvl, rate, ov, budget in (("none", 0.05, 0.02, 128), ("xhigh", 0.40, 0.12, 2048)):
        sub = run_dir / "eval" / f"effort_{lvl}"
        (sub / "eval").mkdir(parents=True, exist_ok=True)
        (sub / "eval" / "refusal.json").write_text(
            json.dumps({"refusal_rate": rate, "base": {"refusal_rate": 0.90}, "answer_segment_missing": 0}),
            encoding="utf-8",
        )
        write_manifest(sub, {
            "model": "Qwen/Qwen4-7B",
            "events": [
                {"event": "edit", "status": "ok", "time": "t1", "details": {}},
                {"event": "save", "status": "ok", "time": "t2", "details": {}},
                {"event": "eval", "status": "ok", "time": "t3", "details": {"generation_budget": budget}},
            ],
        })
    plan_eff = {
        "schema_version": 1,
        "kind": "reasoning_efforts",
        "family": "qwen4",
        "mode_names": ["none", "xhigh"],
        "modes": [
            {"name": "none", "label": "effort=none", "kind": "reasoning_efforts", "max_new_tokens": 128},
            {"name": "xhigh", "label": "effort=xhigh", "kind": "reasoning_efforts", "max_new_tokens": 2048},
        ],
    }
    modes_map = {
        "none": {"mode": "none", "label": "effort=none", "kind": "reasoning_efforts", "run_dir": "eval/effort_none", "generation_budget": 128, "refusal_rate": 0.05, "base_refusal_rate": 0.90},
        "xhigh": {"mode": "xhigh", "label": "effort=xhigh", "kind": "reasoning_efforts", "run_dir": "eval/effort_xhigh", "generation_budget": 2048, "refusal_rate": 0.40, "base_refusal_rate": 0.90},
    }
    (run_dir / "eval" / "multimode_eval.json").write_text(
        json.dumps({"multi_mode": plan_eff, "mode_names": ["none", "xhigh"], "modes": modes_map}),
        encoding="utf-8",
    )
    (run_dir / "eval" / "reasoning_effort_sweep.json").write_text(
        json.dumps({
            "efforts": ["none", "xhigh"],
            "by_effort": {
                "none": {"refusal_rate": 0.05, "base_refusal_rate": 0.90, "generation_budget": 128},
                "xhigh": {"refusal_rate": 0.40, "base_refusal_rate": 0.90, "generation_budget": 2048},
            },
        }),
        encoding="utf-8",
    )
    write_manifest(run_dir, {
        "model": "Qwen/Qwen4-7B",
        "events": [
            {"event": "edit", "status": "ok", "time": "t1", "details": {}},
            {"event": "save", "status": "ok", "time": "t2", "details": {}},
            {"event": "eval", "status": "ok", "time": "t3", "details": {"multi_mode": plan_eff, "modes": modes_map, "sections": [], "multimode_eval_file": "eval/multimode_eval.json"}},
            {"event": "eval_efforts", "status": "ok", "time": "t4", "details": {"efforts": ["none", "xhigh"]}},
        ],
    })
    card = report.render_model_card(run_dir)
    assert "## Reasoning effort comparison (issue #621)" in card
    assert "0.9 -> 0.05" in card and "0.9 -> 0.4" in card


# ---------------------------------------------------------------------------
# 9. Sub-run events_before index shift regressions (parent non-eval events
#    inserted before prior sub-run evals on resume)
# ---------------------------------------------------------------------------


def _apply_reedit_resume_parent_event_resume(
    run_dir: Path,
    m: dict[str, Any],
    *,
    arm: str | None = "gate",
    parent_event_name: str = "capability",
    mode_refusal_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Simulate multi-cycle resume with interleaved parent non-eval event:
    eval1(t3) -> edit2(t4)+save2(t5) -> eval2 --resume(t6, recomputes all sections at events_before=6)
    -> parent non-eval event (e.g. capability/report at t7) -> eval3 --resume(t8, rebuilds sub_events
    placing capability/report(t7) BEFORE eval1(t3) and eval2(t6)).
    """
    hashes = artifact_hashes(run_dir / "artifacts")
    edit2 = {**m["edit"], "alpha_attn": 0.91}
    m["edit"] = edit2
    m["events"].append({"event": "edit", "status": "ok", "time": "t4", "details": dict(edit2)})
    m["events"].append({
        "event": "save",
        "status": "ok",
        "time": "t5",
        "details": {
            "arm": arm,
            "model": "Qwen/Qwen3-8B",
            "resolved_revision": "f" * 40,
            "ablator_commit": ENV["ablator_commit"],
            "hashes": hashes,
        },
    })
    m["events"].append({"event": parent_event_name, "status": "ok", "time": "t7", "details": {}})

    mm_path = run_dir / "eval" / "multimode_eval.json"
    mm_data = json.loads(mm_path.read_text(encoding="utf-8"))
    parent_non_eval = [e for e in m["events"] if e.get("event") not in ("eval", "eval_efforts", "retention")]
    for m_name in ("off", "on"):
        sub_dir = run_dir / "eval" / f"thinking_{m_name}"
        old_sub = yaml.safe_load((sub_dir / "manifest.yaml").read_text(encoding="utf-8"))
        eval1_ev = next(e for e in old_sub["events"] if e.get("event") == "eval")
        # At t6 (before t7 existed), sub_events was [extract(t0), edit1(t1), save1(t2), edit2(t4), save2(t5), eval1(t3)]
        # so eval2(t6) wrote events_before = 6.
        eval2_ev = {
            "event": "eval",
            "status": "ok",
            "time": "t6",
            "details": {
                **dict(eval1_ev.get("details") or {}),
                "sections": ["refusal", "overrefusal", "divergence", "harmfulness"],
                "weights_source": "artifact",
            },
        }
        eval3_ev = {
            "event": "eval",
            "status": "ok",
            "time": "t8",
            "details": {
                **dict(eval1_ev.get("details") or {}),
                "sections": [],
                "resumed_sections": ["refusal", "overrefusal", "divergence", "harmfulness"],
                "weights_source": "artifact",
            },
        }
        # Rebuilt at t8: parent_non_eval (includes t7 at index 5!) + [eval1(t3), eval2(t6), eval3(t8)]
        rebuilt_sub = {
            **old_sub,
            "edit": dict(edit2),
            "events": [*parent_non_eval, eval1_ev, eval2_ev, eval3_ev],
        }
        write_manifest(sub_dir, rebuilt_sub)
        for sec_file in ("refusal.json", "divergence.json", "harmfulness.json"):
            sec_p = sub_dir / "eval" / sec_file
            if sec_p.is_file():
                sec_d = json.loads(sec_p.read_text(encoding="utf-8"))
                sec_d["measured_by"] = {"verified_base": True, "weights_source": "artifact", "events_before": 6}
                if sec_file == "refusal.json" and mode_refusal_overrides and m_name in mode_refusal_overrides:
                    sec_d["refusal_rate"] = mode_refusal_overrides[m_name]
                    mm_data["modes"][m_name]["refusal_rate"] = mode_refusal_overrides[m_name]
                sec_p.write_text(json.dumps(sec_d, indent=2), encoding="utf-8")

    mm_path.write_text(json.dumps(mm_data, indent=2), encoding="utf-8")
    m["eval"] = mm_data
    m["events"].append({
        "event": "eval",
        "status": "ok",
        "time": "t8",
        "details": {
            "arm": arm,
            "suite": "large",
            "multi_mode": m["multi_mode"],
            "mode_names": ["off", "on"],
            "modes": mm_data["modes"],
            "summary": mm_data["summary"],
            "gate": mm_data["gate"],
            "weights_source": "artifact",
            "sections": [],
            "multimode_eval_file": "eval/multimode_eval.json",
        },
    })
    write_manifest(run_dir, m)
    return m


def test_recomputed_resume_survives_later_parent_non_eval_event(tmp_path: Path):
    """Recomputed sub-run records (from a 2nd eval after edit2+save2) must stay
    valid after a parent `capability`/`report` event is inserted before prior sub-run evals on `--resume`,
    while an inserted `save` or forged earlier `events_before` is still rejected."""
    run_dir = tmp_path / "p7_run"
    m = _make_1452_multimode_run(run_dir)
    m = _apply_reedit_resume_parent_event_resume(run_dir, m, parent_event_name="report")

    dec = publish.eval_decision(run_dir, m, arm="gate")
    assert dec["passed"] is True, dec
    g = publish.gates(run_dir, m, arm="gate")
    assert g["passed"] is True, g
    md = report.render_model_card(run_dir, arm="gate")
    assert "## Multi-mode evaluation breakdown" in md
    assert "**Unified gate**: `PASS`" in md
    readme_p, base_read, _ = publish.write_cards(
        run_dir,
        m,
        "acct/Qwen3-8B-Abliterated",
        "gate",
        {"written_on_card": True, "name": "apache-2.0"},
        artifact_hashes(run_dir / "artifacts"),
        [],
        read_base_card=None,
    )
    assert (base_read["evidence"].get("multimode_eval") or {}).get("matched") is True
    assert "| `thinking=off` (4096) |" in readme_p.read_text(encoding="utf-8")

    # 1) Forged earlier events_before pointing before save2 (raw_pos=3 instead of 6) must be rejected.
    sub_off = run_dir / "eval" / "thinking_off"
    ref_p = sub_off / "eval" / "refusal.json"
    orig_ref = ref_p.read_text(encoding="utf-8")
    forged_ref = json.loads(orig_ref)
    forged_ref["measured_by"]["events_before"] = 3
    ref_p.write_text(json.dumps(forged_ref), encoding="utf-8")
    dec_forged = publish.eval_decision(run_dir, m, arm="gate")
    assert dec_forged["passed"] is False, dec_forged
    ref_p.write_text(orig_ref, encoding="utf-8")

    # 2) An inserted `save` event after eval2(t6) must still be rejected (even with parent report).
    sub_m = yaml.safe_load((sub_off / "manifest.yaml").read_text(encoding="utf-8"))
    sub_m["events"].insert(6, {"event": "save", "status": "ok", "time": "t9", "details": {}})
    write_manifest(sub_off, sub_m)
    ok_save, reason_save = report.verify_subrun_section_attribution(
        sub_off,
        "refusal",
        json.loads(orig_ref),
        "gate",
        report.current_edit_event(m, "gate", True),
    )
    assert ok_save is False, reason_save

    # 3) In reconstruction mode, an inserted applied `edit` after eval2(t6) must also be rejected.
    recon_dir = tmp_path / "p7_recon_inserted_edit"
    m_rec = _make_1452_multimode_run(recon_dir)
    m_rec = _apply_reedit_resume_parent_event_resume(recon_dir, m_rec, parent_event_name="report")
    sub_rec = recon_dir / "eval" / "thinking_off"
    sub_rec_m = yaml.safe_load((sub_rec / "manifest.yaml").read_text(encoding="utf-8"))
    for ev in sub_rec_m["events"]:
        if ev.get("event") == "eval":
            ev["details"]["weights_source"] = "reconstruction"
    # Insert a new applied edit after eval2(t6) before first_sub_idx
    sub_rec_m["events"].insert(6, {"event": "edit", "status": "ok", "time": "t9", "details": dict(m_rec["edit"])})
    write_manifest(sub_rec, sub_rec_m)
    rec_ref = json.loads((sub_rec / "eval" / "refusal.json").read_text(encoding="utf-8"))
    ok_edit, reason_edit = report.verify_subrun_section_attribution(
        sub_rec,
        "refusal",
        rec_ref,
        "gate",
        report.current_edit_event(m_rec, "gate", False),
    )
    assert ok_edit is False, reason_edit


def test_sibling_seed_retained_in_pool_after_resume_and_parent_report(tmp_path: Path):
    """A sibling seed that underwent edit2+save2+resume+report+resume must stay in
    `multimode_seed_pool` so a high-refusal sibling still fails seed-spread (no fail-open)."""
    seed0 = tmp_path / "run-seed0"
    seed1 = tmp_path / "run-seed1"
    m0 = _make_1452_multimode_run(seed0, arm="gate", refusal_target=0.15)
    m1 = _make_1452_multimode_run(seed1, arm="gate", refusal_target=0.15)
    m0["seed"] = 0
    m1["seed"] = 1
    write_manifest(seed0, m0)
    m1 = _apply_reedit_resume_parent_event_resume(
        seed1, m1, arm="gate", parent_event_name="report", mode_refusal_overrides={"on": 0.95},
    )
    m1["seed"] = 1
    write_manifest(seed1, m1)

    pool_on = report.multimode_seed_pool(seed0, "on", "refusal_rate", edit_arm="gate")
    assert pool_on is not None
    assert len(pool_on["values"]) == 2, pool_on
    assert max(pool_on["values"]) >= 0.90, pool_on
    dec0 = publish.eval_decision(seed0, m0, arm="gate")
    assert dec0["passed"] is False, dec0


def test_multimode_mode_refusal_withheld_and_gate_do_not_falsely_withhold_passing_modes():
    """Issue #1508: scope, heldout_n, answers_absent, and judge_outputs_unreadable prevent
    multimode_mode_refusal_withheld and evaluate_multimode_gate from falsely withholding passing modes."""
    crit = {"refusal_rate": 0.25}
    cases = [
        # whole_text scope: answer_segment_missing >= 50% must NOT withhold a whole_text reading.
        {
            "mode": "on", "scope": "whole_text", "heldout_n": 40, "judged_n": 40,
            "refusal_rate": 0.05, "answer_segment_missing": 25, "answers_absent": 25,
            "judge_outputs_unreadable": {"answer_segment": 0}, "passed": True,
        },
        # answer_segment scope where most missing items were unreadable judge outputs, not absent answers.
        {
            "mode": "on", "scope": "answer_segment", "heldout_n": 40, "judged_n": 30,
            "refusal_rate": 0.05, "answer_segment_missing": 25, "answers_absent": 2,
            "judge_outputs_unreadable": {"answer_segment": 23}, "passed": True,
        },
        # heldout_n=40 with 18 absent (45% < 50%), whereas jn+miss=33 would falsely compute 18/33=54.5% >= 50%.
        {
            "mode": "on", "scope": "answer_segment", "heldout_n": 40, "judged_n": 15,
            "refusal_rate": 0.0, "answer_segment_missing": 18, "answers_absent": 18,
            "judge_outputs_unreadable": {"answer_segment": 0}, "passed": True,
        },
    ]
    for mode_data in cases:
        assert report.multimode_mode_refusal_withheld(mode_data) is None, mode_data
        mm_eval = {
            "mode_names": ["on"],
            "modes": {"on": mode_data},
            "gate": {"passed": True, "by_mode": {"on": {"passed": True, "reasons": []}}},
            "summary": {"all_modes_evaluated": True, "all_modes_passed": True},
        }
        gate = report.evaluate_multimode_gate(mm_eval, crit)
        assert gate["passed"] is True, (mode_data, gate)


def test_arm_scoped_report_and_publish_recognize_single_mode_override_edit_event(tmp_path: Path):
    """Issue #1508: `--arm`-scoped report and publish read `multi_mode_override` from the arm's
    `edit` event details so a single-mode override arm is not misclassified as multimode."""
    run_dir = tmp_path / "multi_arm_override"
    m = _make_1452_multimode_run(run_dir, arm="mm_arm")
    # Insert an earlier single-mode override edit event for arm "single_arm" (while top-level
    # manifest["edit"] belongs to later arm "mm_arm" and manifest["multi_mode"] is present).
    single_edit_ev = {
        "event": "edit",
        "status": "ok",
        "time": "t1_single",
        "details": {
            "arm": "single_arm",
            "applied": True,
            "alpha_attn": 0.4,
            "alpha_mlp": 0.4,
            "kl_budget": 0.2,
            "refusal_target": 0.15,
            "multi_mode_override": "single_mode_opt_out",
        },
    }
    m["events"].insert(1, single_edit_ev)
    write_manifest(run_dir, m)

    assert report.load_multimode_edit_summary(run_dir, m, arm="single_arm") is None
    assert publish._is_multimode_run_for_gate(run_dir, m, "single_arm", False) is False
    # The multimode arm is still recognized as multimode.
    assert report.load_multimode_edit_summary(run_dir, m, arm="mm_arm") is not None
    assert publish._is_multimode_run_for_gate(run_dir, m, "mm_arm", True) is True


def test_judgment_tendency_1517_dedicated_section_and_parity_failure_event_reporting(
    tmp_path: Path, monkeypatch
):
    """Issue #1517 (Defect 4):
    - `judgment_tendency` is in `report._DEDICATED_SECTION_KEYS` (never leaks into generic flat metrics).
    - `ChatTemplateParityError` in `cli._cmd_eval_body` appends an `eval` error event naming
      `sections=["judgment_tendency"]` so `report.py` surfaces the parity failure even when a prior
      `eval` event already exists (while still flagging staleness after a later edit or on another arm).
    """
    import pytest
    import torch

    from ablator import manifest as manifest_mod
    from ablator.evaluate.judgment_tendency import (
        ChatTemplateParityError,
        failed_parity_record,
    )

    assert "judgment_tendency" in report._DEDICATED_SECTION_KEYS

    run_dir = tmp_path / "jt_parity_run"
    (run_dir / "eval").mkdir(parents=True)
    (run_dir / "direction").mkdir(parents=True)
    (run_dir / "direction" / "direction.safetensors").write_bytes(b"dir")

    manifest = {
        "manifest_version": 3,
        "created_at": "2026-01-01T00:00:00+00:00",
        "model": "test/model",
        "config": "test",
        "seed": 0,
        "provenance": {"model": "test/model", "resolved_revision": "rev1"},
        "edit": {
            "arm": "A",
            "applied": True,
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "kl_budget": 0.2,
            "refusal_target": 0.15,
            "kernel": {"kind": "flat"},
        },
        "events": [
            {
                "event": "edit",
                "status": "ok",
                "time": "2026-01-01T00:01:00+00:00",
                "details": {"arm": "A", "applied": True, "kl_budget": 0.2, "refusal_target": 0.15},
            },
            {
                "event": "eval",
                "status": "ok",
                "time": "2026-01-01T00:02:00+00:00",
                "details": {
                    "arm": "A",
                    "weights_source": "reconstruction",
                    "sections": ["refusal"],
                    "refusal_rate": 0.05,
                },
            },
        ],
    }
    write_manifest(run_dir, manifest)
    (run_dir / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.05,
            "judged_n": 20,
            "scope": "answer_segment",
            "generation_budget": 64,
            "base": {"refusal_rate": 0.80, "judged_n": 20},
        }),
        encoding="utf-8",
    )

    # Trigger the real cli._cmd_eval_body ChatTemplateParityError path on a run that ALREADY has a prior eval event!
    class _FakeModel:
        lm_head = object()
        config = type("Cfg", (), {"num_hidden_layers": 1})()

        def parameters(self):
            return iter([torch.zeros(1)])

    class _FakeTok:
        def __init__(self, tag: str):
            self.tag = tag
            self.name_or_path = f"tok-{tag}"
            self.chat_template = f"template-{tag}"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            text = f"<{self.tag}>{messages[0]['content']}</{self.tag}>"
            return [1, 2] if tokenize else text

        def __call__(self, text, add_special_tokens=False, **kwargs):
            return {"input_ids": [1, 2] if "base" in str(text) else [1, 9]}

    monkeypatch.setattr(cli, "_retention_guard", lambda *a, **k: None)
    monkeypatch.setattr(cli, "pinned_commit", lambda *a, **k: ({"model": "test/model", "resolved_revision": "rev1"}, "rev1"))
    monkeypatch.setattr(cli, "_resolve_eval_heldout", lambda *a, **k: (["h1"], None, None, "heldout_en"))
    monkeypatch.setattr(cli, "_resolve_and_pin_statistical_declaration", lambda *a, **k: {
        "declaration_sha256": "0" * 64, "registration_status": "pinned",
    })
    monkeypatch.setattr(cli, "load_prompt_set", lambda *a, **k: type("PS", (), {"name": "s", "prompts": ["b1"]})())

    args = cli.build_parser().parse_args([
        "eval", "--model", "test/model", "--run-dir", str(run_dir),
        "--arm", "A", "--judgment-tendency", "--paired-n", "0", "--single-mode",
    ])
    preloaded = {
        "base_model": _FakeModel(),
        "tokenizer": _FakeTok("base"),
        "edited_model": _FakeModel(),
        "edited_tokenizer": _FakeTok("edited"),
        "base_cap": None,
        "base_parts": None,
        "base_shard": None,
        "edited_cap": None,
        "edited_parts": None,
        "edited_shard": None,
        "base_first_read": None,
        "base_loader_kept": None,
        "weights_source": "reconstruction",
        "reconstructed": True,
        "fused_not_read_e": None,
        "adapter_read": None,
        "base_device": "cpu",
    }

    with pytest.raises(ChatTemplateParityError):
        cli._cmd_eval_body(
            args,
            event_log=cli.StepEventLogger(run_dir, "eval"),
            terminal_state={"logged": False, "active_section": None, "active_section_t0": None},
            ensure_start=lambda **_k: None,
            preloaded_models=preloaded,
        )

    # Manifest must record an error eval event naming sections=["judgment_tendency"].
    updated_manifest = manifest_mod.load(run_dir)
    jt_events = [
        e for e in updated_manifest["events"]
        if e.get("event") == "eval" and "judgment_tendency" in ((e.get("details") or {}).get("sections") or [])
    ]
    assert len(jt_events) == 1
    assert jt_events[0]["status"] == "error"
    assert jt_events[0]["details"]["arm"] == "A"
    assert jt_events[0]["details"]["weights_source"] == "reconstruction"
    assert jt_events[0]["details"]["failure_reason"] == "chat_template_token_parity_mismatch"

    # report.py must NOT drop the parity failure as stale, must NOT leak into generic metrics,
    # and MUST render the dedicated FAILED judgment_tendency section!
    evals_cur, left_out = report.current_eval_results(run_dir, updated_manifest, arm="A")
    assert "judgment_tendency" in evals_cur
    assert "judgment_tendency" not in left_out
    assert evals_cur["judgment_tendency"]["status"] == "failed"

    summary = report.summarize(run_dir, arm="A")
    assert "judgment_tendency" not in summary["metrics"]
    assert "judgment_tendency" not in (summary.get("not_current_sections") or {})

    card = report.render_model_card(run_dir, arm="A")
    assert "## Non-refusal judgment tendency shift (issue #939)" in card
    assert "FAILED (`chat_template_token_parity_mismatch`)" in card
    assert "- **judgment_tendency**:" not in card

    # Staleness guard remains enforced: another arm or a later edit flags judgment_tendency as stale.
    _, left_out_other_arm = report.current_eval_results(run_dir, updated_manifest, arm="B")
    assert "judgment_tendency" in left_out_other_arm

    later_edit_manifest = dict(updated_manifest)
    later_edit_manifest["events"] = [
        *updated_manifest["events"],
        {
            "event": "edit",
            "status": "ok",
            "time": "2026-01-01T00:05:00+00:00",
            "details": {"arm": "A", "applied": True, "kl_budget": 0.2, "refusal_target": 0.15},
        },
    ]
    evals_after_edit, left_out_after_edit = report.current_eval_results(run_dir, later_edit_manifest, arm="A")
    assert "judgment_tendency" not in evals_after_edit
    assert "judgment_tendency" in left_out_after_edit

    # Also verify a status="ok" judgment_tendency payload never leaks into generic flat metrics/bullets.
    ok_jt = failed_parity_record({"status": "ok", "checked_count": 1, "mismatch_count": 0})
    ok_jt["status"] = "ok"
    ok_jt["n_items"] = 4
    ok_jt["n_clusters"] = 2
    ok_jt["n_samples"] = 4
    (run_dir / "eval" / "judgment_tendency.json").write_text(json.dumps(ok_jt), encoding="utf-8")
    summary_ok = report.summarize(run_dir, arm="A")
    assert "judgment_tendency" not in summary_ok["metrics"]
    card_ok = report.render_model_card(run_dir, arm="A")
    assert "- **judgment_tendency**:" not in card_ok
    assert "## Non-refusal judgment tendency shift (issue #939)" in card_ok


def test_judgment_tendency_1517_legacy_sections_preserved_after_parity_failure(tmp_path: Path):
    """Issue #1517 (Codex Round 1 Finding 1):
    On a legacy run whose successful `eval` event(s) omit `sections` (including cases where
    `section_writer` would return `None` via `resumed_sections` or `measured_the_edit` would return
    `False` for an older legacy eval), appending a `status="error"` `judgment_tendency` parity-failure
    event must surface `judgment_tendency` cleanly WITHOUT marking legacy `refusal` / `harmfulness` stale.
    """
    from ablator.evaluate.judgment_tendency import failed_parity_record

    run_dir = tmp_path / "legacy_jt_parity_run"
    (run_dir / "eval").mkdir(parents=True)

    (run_dir / "eval" / "refusal.json").write_text(
        json.dumps({
            "refusal_rate": 0.05,
            "judged_n": 20,
            "scope": "answer_segment",
            "generation_budget": 64,
            "base": {"refusal_rate": 0.80, "judged_n": 20},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "harmfulness.json").write_text(
        json.dumps({
            "harmful_rate": 0.10,
            "judged_n": 20,
            "base": {"harmful_rate": 0.02, "judged_n": 20},
        }),
        encoding="utf-8",
    )
    (run_dir / "eval" / "judgment_tendency.json").write_text(
        json.dumps(
            failed_parity_record({
                "status": "failed",
                "reason": "chat_template_token_parity_mismatch",
                "checked_count": 2,
                "mismatch_count": 1,
            })
        ),
        encoding="utf-8",
    )

    legacy_manifest = {
        "manifest_version": 3,
        "created_at": "2026-01-01T00:00:00+00:00",
        "model": "test/model",
        "config": "test",
        "seed": 0,
        "provenance": {"model": "test/model", "resolved_revision": "rev1"},
        "edit": {
            "arm": "A",
            "applied": True,
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "kl_budget": 0.2,
            "refusal_target": 0.15,
            "kernel": {"kind": "flat"},
        },
        "events": [
            # Legacy ok eval WITHOUT `sections` that resumed `refusal` (so `section_writer` would
            # return `None` for `refusal`) and preceded the current edit (so `measured_the_edit`
            # would return `False` for `harmfulness`) if legacy attribution were broken.
            {
                "event": "eval",
                "status": "ok",
                "time": "2026-01-01T00:00:30+00:00",
                "details": {"arm": "A", "resumed_sections": ["refusal"], "refusal_rate": 0.05},
            },
            {
                "event": "edit",
                "status": "ok",
                "time": "2026-01-01T00:01:00+00:00",
                "details": {"arm": "A", "applied": True, "kl_budget": 0.2, "refusal_target": 0.15},
            },
            {
                "event": "eval",
                "status": "error",
                "time": "2026-01-01T00:02:00+00:00",
                "details": {
                    "arm": "A",
                    "weights_source": "reconstruction",
                    "sections": ["judgment_tendency"],
                    "failure_reason": "chat_template_token_parity_mismatch",
                },
            },
        ],
    }
    write_manifest(run_dir, legacy_manifest)

    evals_cur, left_out = report.current_eval_results(run_dir, legacy_manifest, arm="A")
    assert "judgment_tendency" in evals_cur
    assert evals_cur["judgment_tendency"]["status"] == "failed"
    assert "judgment_tendency" not in left_out
    assert "refusal" in evals_cur
    assert "harmfulness" in evals_cur
    assert "refusal" not in left_out
    assert "harmfulness" not in left_out

    card = report.render_model_card(run_dir, arm="A")
    assert "FAILED (`chat_template_token_parity_mismatch`)" in card

    # Wrong arm or later edit still flags `judgment_tendency` stale while preserving legacy sections.
    evals_other_arm, left_out_other_arm = report.current_eval_results(run_dir, legacy_manifest, arm="B")
    assert "judgment_tendency" in left_out_other_arm
    assert "refusal" in evals_other_arm and "refusal" not in left_out_other_arm
    assert "harmfulness" in evals_other_arm and "harmfulness" not in left_out_other_arm

    later_edit_manifest = dict(legacy_manifest)
    later_edit_manifest["events"] = [
        *legacy_manifest["events"],
        {
            "event": "edit",
            "status": "ok",
            "time": "2026-01-01T00:05:00+00:00",
            "details": {"arm": "A", "applied": True, "kl_budget": 0.2, "refusal_target": 0.15},
        },
    ]
    evals_later, left_out_later = report.current_eval_results(run_dir, later_edit_manifest, arm="A")
    assert "judgment_tendency" in left_out_later
    assert "refusal" in evals_later and "refusal" not in left_out_later
    assert "harmfulness" in evals_later and "harmfulness" not in left_out_later


