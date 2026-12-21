"""Tests for per-step timing, per-trial timing, comparison compute columns, and budget curves (issue #947)."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
import yaml

from ablator import manifest as manifest_mod
from ablator.cli import main as cli_main
from ablator.compare import cross_compare
from ablator.edit.projection_compare import (
    build_projection_comparison,
    extract_mode_metrics_from_run,
)
from ablator.evaluate.budget_curve import (
    all_trials_from_search,
    budget_curve_from_run,
    combine_stage_searches,
    compute_budget_curve,
    compute_candidate_budget_curve,
    format_budget_curve_markdown,
    plot_budget_curve,
    selectable_ids_from_search,
)
from ablator.report import (
    comparison_table,
    format_budget_curve_section,
    format_projection_comparison_markdown,
    format_step_timings_section,
    render_model_card,
    summarize,
)
from ablator.timing import (
    StepTimer,
    compute_gpu_hours,
    detect_gpu_provenance,
    detect_offload_enabled,
    extract_search_compute_from_manifest,
    record_step_timing,
)


# ---------------------------------------------------------------------------
# 1. GPU provenance, offload detection, GPU-hours, and StepTimer
# ---------------------------------------------------------------------------


def test_detect_gpu_provenance_cpu_explicit():
    prov = detect_gpu_provenance("cpu")
    assert prov == {"gpu_model": None, "gpu_count": 0}


def test_detect_gpu_provenance_monkeypatched_available_zero_devices(monkeypatch):
    """CPU tests that monkeypatch cuda.is_available()=True with device_count()==0 must never crash."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)

    def _boom(_idx=0):
        raise AssertionError("get_device_name must not be called when device_count == 0")

    monkeypatch.setattr(torch.cuda, "get_device_name", _boom)

    prov = detect_gpu_provenance("cuda")
    assert prov == {"gpu_model": None, "gpu_count": 0}


def test_detect_gpu_provenance_handles_runtime_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    def _raise(_idx=0):
        raise RuntimeError("CUDA driver error")

    monkeypatch.setattr(torch.cuda, "get_device_name", _raise)

    prov = detect_gpu_provenance("cuda")
    assert prov == {"gpu_model": None, "gpu_count": 1}


def test_detect_gpu_provenance_multi_gpu_and_explicit_cuda_index(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: f"NVIDIA H100 #{idx}")

    # Single-device "cuda" must count 1 GPU (current device), not all 4 visible GPUs.
    single_cuda = detect_gpu_provenance("cuda")
    assert single_cuda == {"gpu_model": "NVIDIA H100 #1", "gpu_count": 1}

    # Explicit cuda:2 counts 1 GPU on index 2.
    one_gpu = detect_gpu_provenance("cuda:2")
    assert one_gpu == {"gpu_model": "NVIDIA H100 #2", "gpu_count": 1}

    # Model placed across 2 GPUs via hf_device_map counts exactly those 2 GPUs.
    sharded_model = types.SimpleNamespace(hf_device_map={"embed": 0, "layer0": 0, "layer1": 2, "lm_head": "cpu"})
    sharded_prov = detect_gpu_provenance("auto", model=sharded_model)
    assert sharded_prov == {"gpu_model": "NVIDIA H100 #0", "gpu_count": 2}

    # Unsharded "auto" without a model falls back to all visible GPUs.
    all_gpus = detect_gpu_provenance("auto")
    assert all_gpus == {"gpu_model": "NVIDIA H100 #0", "gpu_count": 4}

    # Offloaded model whose first param is on CPU (so device hint is "cpu") but hf_device_map uses CUDA GPUs
    offloaded_model = types.SimpleNamespace(hf_device_map={"embed": "cpu", "layer0": 0, "layer1": 1})
    offloaded_prov = detect_gpu_provenance("cpu", model=offloaded_model)
    assert offloaded_prov == {"gpu_model": "NVIDIA H100 #0", "gpu_count": 2}

    # Two models placed on separate GPUs (--device cuda:0 and --edited-device cuda:2) count 2 GPUs.
    dual_prov = detect_gpu_provenance(devices=["cuda:0", "cuda:2"])
    assert dual_prov == {"gpu_model": "NVIDIA H100 #0", "gpu_count": 2}

    # Combining an inspectable model on cuda:0 with an explicit device hint cuda:1 counts both GPUs.
    edited_only_model = types.SimpleNamespace(hf_device_map={"layer0": 0})
    combined_prov = detect_gpu_provenance(model=edited_only_model, devices=["cuda:1", "cuda:0"])
    assert combined_prov == {"gpu_model": "NVIDIA H100 #0", "gpu_count": 2}

    # Inspectable CPU-resident model with device="auto" on a CUDA host must report 0 GPUs, not all visible GPUs.
    cpu_resident_model = types.SimpleNamespace(device=torch.device("cpu"))
    cpu_prov = detect_gpu_provenance("auto", model=cpu_resident_model)
    assert cpu_prov == {"gpu_model": None, "gpu_count": 0}


def test_compute_gpu_hours_formula_and_edge_cases():
    assert compute_gpu_hours(3600.0, 1) == pytest.approx(1.0)
    assert compute_gpu_hours(1800.0, 2) == pytest.approx(1.0)
    assert compute_gpu_hours(900.0, 0) == 0.0
    assert compute_gpu_hours(-5.0, 4) == 0.0
    assert compute_gpu_hours(None, 2) == 0.0
    assert compute_gpu_hours(float("nan"), 2) == 0.0


def test_detect_offload_enabled_sources(monkeypatch):
    monkeypatch.delenv("ABULATOR_MAX_MEMORY", raising=False)
    assert detect_offload_enabled(device="cpu") is False

    # Model with mixed GPU + CPU hf_device_map
    mixed_model = types.SimpleNamespace(hf_device_map={"layer0": 0, "layer1": "cpu"})
    assert detect_offload_enabled(model=mixed_model, device="auto") is True

    # Model with disk offload
    disk_model = types.SimpleNamespace(hf_device_map={"layer0": "disk"})
    assert detect_offload_enabled(model=disk_model, device="cpu") is True

    # Model with offload pin record
    pinned_model = types.SimpleNamespace(_ablator_offload_pin={"pinned": True, "maps_read": 1})
    assert detect_offload_enabled(model=pinned_model, device="cuda") is True

    # Explicit max_memory dict containing cpu
    assert detect_offload_enabled(max_memory={0: "20GiB", "cpu": "64GiB"}, device="auto") is True

    # CLI args with expert_offload
    args = types.SimpleNamespace(expert_offload=True)
    assert detect_offload_enabled(args=args, device="cuda") is True


def test_step_timer_and_record_step_timing_aggregates():
    timer = StepTimer("extract", device="cpu")
    rec = timer.finish(gpu_model="NVIDIA A100", gpu_count=2, offload_enabled=True)
    assert rec["started_at"].endswith("+00:00")
    assert rec["finished_at"].endswith("+00:00")
    assert rec["elapsed_seconds"] >= 0.0
    assert rec["gpu_model"] == "NVIDIA A100"
    assert rec["gpu_count"] == 2
    assert rec["gpu_hours"] == pytest.approx(rec["elapsed_seconds"] * 2 / 3600.0, abs=1e-7)
    assert rec["offload_enabled"] is True

    manifest: dict = {}
    record_step_timing(manifest, "extract", {**rec, "elapsed_seconds": 180.0, "gpu_hours": 0.1})
    record_step_timing(
        manifest,
        "edit",
        {
            "started_at": rec["started_at"],
            "finished_at": rec["finished_at"],
            "elapsed_seconds": 360.0,
            "gpu_model": "NVIDIA A100",
            "gpu_count": 2,
            "gpu_hours": 0.2,
            "offload_enabled": False,
        },
    )
    assert set(manifest["timings"]) == {"extract", "edit"}
    assert manifest["compute"]["total_elapsed_seconds"] == pytest.approx(540.0)
    assert manifest["compute"]["total_gpu_hours"] == pytest.approx(0.3)
    assert manifest["compute"]["gpu_model"] == "NVIDIA A100"
    assert manifest["compute"]["gpu_count"] == 2
    assert manifest["compute"]["offload_enabled"] is True


# ---------------------------------------------------------------------------
# 2. Budget curve: monotonicity, infeasible prefix, cumulative compute, plot
# ---------------------------------------------------------------------------


def test_budget_curve_infeasible_prefix_and_monotonic_best_so_far():
    trials = [
        # Trial 1: infeasible (KL violated)
        {"trial_id": 1, "refusal_rate": 0.01, "kl": 0.50, "kl_ok": False, "over_ok": True, "elapsed_seconds": 10.0},
        # Trial 2: pruned from generation -> infeasible
        {"trial_id": 2, "refusal_rate": 0.0, "kl": 0.01, "kl_ok": True, "over_ok": True, "pruned_from_generation": True, "elapsed_seconds": 2.0},
        # Trial 3: first feasible (refusal=0.30, kl=0.05)
        {"trial_id": 3, "refusal_rate": 0.30, "kl": 0.05, "kl_ok": True, "over_ok": True, "elapsed_seconds": 12.0},
        # Trial 4: worse feasible (refusal=0.45) -> best-so-far must stay at trial 3
        {"trial_id": 4, "refusal_rate": 0.45, "kl": 0.02, "kl_ok": True, "over_ok": True, "elapsed_seconds": 8.0},
        # Trial 5: better feasible (refusal=0.10, kl=0.06) -> new best
        {"trial_id": 5, "refusal_rate": 0.10, "kl": 0.06, "kl_ok": True, "over_ok": True, "elapsed_seconds": 14.0},
        # Trial 6: tied refusal=0.10, lower kl=0.03 -> tie-break prefers trial 6
        {"trial_id": 6, "refusal_rate": 0.10, "kl": 0.03, "kl_ok": True, "over_ok": True, "elapsed_seconds": 14.0},
    ]

    curve = compute_budget_curve(trials, gpu_count=2, gpu_model="NVIDIA H100", refusal_target=0.05, kl_budget=0.10)
    assert curve["n_trials"] == 6
    assert curve["n_feasible"] == 4
    assert curve["first_feasible_trial"] == 3
    assert curve["total_elapsed_seconds"] == pytest.approx(60.0)
    assert curve["total_gpu_hours"] == pytest.approx(60.0 * 2 / 3600.0, rel=1e-5)

    pts = curve["points"]
    assert len(pts) == 6

    # Infeasible prefix: trials 1 and 2 have no feasible candidate yet
    assert pts[0]["has_feasible"] is False
    assert pts[0]["best_trial_id"] is None
    assert pts[0]["best_refusal_rate"] is None
    assert pts[1]["has_feasible"] is False
    assert pts[1]["cumulative_elapsed_seconds"] == pytest.approx(12.0)

    # First feasible at trial 3
    assert pts[2]["has_feasible"] is True
    assert pts[2]["best_trial_id"] == 3
    assert pts[2]["best_refusal_rate"] == pytest.approx(0.30)

    # Trial 4 is worse -> best-so-far stays monotonic
    assert pts[3]["best_trial_id"] == 3
    assert pts[3]["best_refusal_rate"] == pytest.approx(0.30)

    # Trial 5 improves refusal to 0.10
    assert pts[4]["best_trial_id"] == 5
    assert pts[4]["best_refusal_rate"] == pytest.approx(0.10)

    # Trial 6 ties refusal at 0.10 with lower KL
    assert pts[5]["best_trial_id"] == 6
    assert pts[5]["best_kl"] == pytest.approx(0.03)

    # Monotonicity check over all feasible points
    feas_refusals = [p["best_refusal_rate"] for p in pts if p["has_feasible"]]
    assert feas_refusals == sorted(feas_refusals, reverse=True)

    # Cumulative time and GPU-hours are monotonically non-decreasing
    cum_times = [p["cumulative_elapsed_seconds"] for p in pts]
    assert cum_times == sorted(cum_times)

    md = format_budget_curve_markdown(curve)
    assert "| Trial | Cum. time (s) | Cum. GPU-h |" in md
    assert "| 6 |" in md


def test_budget_curve_max_direction_monotonicity():
    trials = [
        {"trial_id": 1, "energy_removed": 0.2, "kl": 0.04, "kl_ok": True, "elapsed_seconds": 5.0},
        {"trial_id": 2, "energy_removed": 0.1, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 5.0},
        {"trial_id": 3, "energy_removed": 0.5, "kl": 0.08, "kl_ok": True, "elapsed_seconds": 5.0},
    ]
    rule = {"name": "energy_removed", "direction": "max", "reads": "energy_removed", "then": []}
    curve = compute_budget_curve(trials, selection_rule=rule, gpu_count=1)
    scores = [p["best_score"] for p in curve["points"]]
    assert scores == [0.2, 0.2, 0.5]
    assert scores == sorted(scores)


def test_budget_curve_plot_renders_and_cleans_up_when_empty(tmp_path):
    trials = [
        {"trial_id": 1, "refusal_rate": 0.4, "kl": 0.04, "kl_ok": True, "elapsed_seconds": 3.0},
        {"trial_id": 2, "refusal_rate": 0.1, "kl": 0.05, "kl_ok": True, "elapsed_seconds": 4.0},
    ]
    curve = compute_budget_curve(trials, gpu_count=1, refusal_target=0.05)
    png = tmp_path / "budget_curve.png"
    written = plot_budget_curve(curve, png, title="test curve")
    assert written == png
    assert png.is_file()
    assert png.stat().st_size > 0

    # All infeasible -> returns None and removes stale PNG
    empty_curve = compute_budget_curve(
        [{"trial_id": 1, "refusal_rate": 0.2, "kl": 0.9, "kl_ok": False, "elapsed_seconds": 1.0}]
    )
    assert plot_budget_curve(empty_curve, png) is None
    assert not png.exists()


# ---------------------------------------------------------------------------
# 3. Comparison tables & legacy run backwards compatibility
# ---------------------------------------------------------------------------


def test_comparison_table_and_projection_comparison_include_compute_columns_and_legacy_fallback(tmp_path):
    # Modern run with timing + n_trials
    modern_dir = tmp_path / "run-modern"
    modern_dir.mkdir()
    modern_manifest = {
        "manifest_version": 3,
        "model": "tiny-model",
        "config": "test",
        "seed": 0,
        "timings": {
            "edit": {
                "started_at": "2026-01-01T00:00:00+00:00",
                "finished_at": "2026-01-01T00:06:00+00:00",
                "elapsed_seconds": 360.0,
                "gpu_model": "NVIDIA A100",
                "gpu_count": 2,
                "gpu_hours": 0.2,
                "offload_enabled": False,
            }
        },
        "compute": {
            "total_elapsed_seconds": 360.0,
            "total_gpu_hours": 0.2,
            "gpu_model": "NVIDIA A100",
            "gpu_count": 2,
            "offload_enabled": False,
        },
        "edit": {
            "projection_mode": "origin",
            "alpha_attn": 0.5,
            "alpha_mlp": 0.5,
            "n_trials": 12,
            "total_trials": 12,
            "search_elapsed_seconds": 360.0,
            "search_gpu_hours": 0.2,
            "gpu_model": "NVIDIA A100",
            "gpu_count": 2,
            "search_trace": [
                {"trial_id": 1, "refusal_rate": 0.2, "kl": 0.04, "kl_ok": True, "elapsed_seconds": 30.0},
            ],
        },
        "events": [],
    }
    (modern_dir / "manifest.yaml").write_text(yaml.safe_dump(modern_manifest), encoding="utf-8")

    # Legacy run without any timing or trial fields
    legacy_dir = tmp_path / "run-legacy"
    legacy_dir.mkdir()
    legacy_manifest = {
        "manifest_version": 3,
        "model": "tiny-model",
        "config": "legacy",
        "seed": 1,
        "edit": {"projection_mode": "orthogonalized", "alpha_attn": 0.4, "alpha_mlp": 0.4},
        "events": [],
    }
    (legacy_dir / "manifest.yaml").write_text(yaml.safe_dump(legacy_manifest), encoding="utf-8")

    # report.summarize & report.comparison_table
    mod_sum = summarize(modern_dir)
    leg_sum = summarize(legacy_dir)
    assert mod_sum["search_gpu_hours"] == pytest.approx(0.2)
    assert mod_sum["n_trials"] == 12
    assert leg_sum["search_gpu_hours"] is None
    assert leg_sum["n_trials"] is None

    table = comparison_table([modern_dir, legacy_dir])
    assert "Search GPU-hours" in table
    assert "Trial count" in table
    assert "0.2000" in table
    assert "| 12 |" in table
    # Legacy row renders "-" cleanly
    legacy_line = [ln for ln in table.splitlines() if "run-legacy" in ln][0]
    assert "| - | - |" in legacy_line

    # Legacy model card omits compute & budget curve sections cleanly
    assert format_step_timings_section(legacy_manifest) == ""
    assert format_budget_curve_section(legacy_manifest) == ""
    legacy_card = render_model_card(legacy_dir)
    assert "## Compute & step timings" not in legacy_card
    assert "## Search budget curve" not in legacy_card

    modern_card = render_model_card(modern_dir)
    assert "## Compute & step timings" in modern_card
    assert "## Search budget curve" in modern_card
    assert "NVIDIA A100" in modern_card

    # projection_compare table includes Search GPU-hours & Trial count with fallback
    rec_origin = extract_mode_metrics_from_run(modern_dir, expected_mode="origin")
    rec_orth = extract_mode_metrics_from_run(legacy_dir, expected_mode="orthogonalized")
    assert rec_origin["search_gpu_hours"] == pytest.approx(0.2)
    assert rec_origin["n_trials"] == 12
    assert rec_orth["search_gpu_hours"] is None
    assert rec_orth["n_trials"] is None

    cmp = build_projection_comparison(
        {"origin": rec_origin, "orthogonalized": rec_orth},
        require_all_modes=False,
    )
    proj_md = format_projection_comparison_markdown(cmp)
    assert "Search GPU-hours" in proj_md
    assert "Trial count" in proj_md
    assert "| 0.2000 | 12 |" in proj_md
    assert "| — | — |" in proj_md


# ---------------------------------------------------------------------------
# 4. End-to-end CLI integration: extract -> edit -> eval -> report & cross_compare
# ---------------------------------------------------------------------------


def test_cli_extract_edit_eval_report_records_timings_trials_and_budget_curve(
    tiny_model_and_tokenizer, mini_data, tmp_path
):
    run_dir = tmp_path / "run-e2e"
    reports_dir = tmp_path / "reports"
    common = [
        "--model", str(tiny_model_and_tokenizer),
        "--run-dir", str(run_dir),
        "--reports-dir", str(reports_dir),
        "--device", "cpu",
    ]

    assert cli_main(["provenance", *common]) == 0
    assert cli_main([
        "extract", *common,
        "--seed", "0",
        "--n-contrast", "4",
        "--data-root", str(mini_data),
        "--b1-empty", "unfiltered",
        "--max-new-tokens", "6",
    ]) == 0
    assert cli_main([
        "edit", *common,
        "--seed", "0",
        "--data-root", str(mini_data),
        "--max-new-tokens", "6",
        "--n-harmless-kl", "4",
        "--iterations", "2",
        "--save",
        "--target-miss", "save",
    ]) == 0
    assert cli_main([
        "eval", *common,
        "--data-root", str(mini_data),
        "--suite", "smoke",
        "--max-new-tokens", "6",
        "--paired-n", "0",
    ]) == 0

    manifest = manifest_mod.load(run_dir)
    # Per-step timing recorded for extract, edit, and eval
    timings = manifest.get("timings")
    assert isinstance(timings, dict)
    for step in ("extract", "edit", "eval"):
        assert step in timings
        rec = timings[step]
        assert isinstance(rec["started_at"], str)
        assert isinstance(rec["finished_at"], str)
        assert isinstance(rec["elapsed_seconds"], float) and rec["elapsed_seconds"] >= 0.0
        assert rec["gpu_model"] is None
        assert rec["gpu_count"] == 0
        assert rec["gpu_hours"] == 0.0
        assert rec["offload_enabled"] is False

    # Compute summary aggregates all steps
    compute = manifest.get("compute")
    assert isinstance(compute, dict)
    assert compute["total_elapsed_seconds"] >= 0.0
    assert compute["total_gpu_hours"] == 0.0
    assert compute["gpu_count"] == 0

    # Edit section records per-trial elapsed_seconds, n_trials, and search compute
    edit_blk = manifest["edit"]
    assert isinstance(edit_blk["n_trials"], int) and edit_blk["n_trials"] >= 1
    assert edit_blk["total_trials"] == edit_blk["n_trials"]
    assert edit_blk["search_elapsed_seconds"] >= 0.0
    assert edit_blk["search_gpu_hours"] == 0.0
    trace = edit_blk["search_trace"]
    assert isinstance(trace, list) and len(trace) == edit_blk["n_trials"]
    for trial in trace:
        assert isinstance(trial["elapsed_seconds"], float)
        assert trial["elapsed_seconds"] >= 0.0

    # search_trace.json written alongside ablation.json
    trace_json_path = run_dir / "edit" / "search_trace.json"
    assert trace_json_path.is_file()
    trace_payload = json.loads(trace_json_path.read_text(encoding="utf-8"))
    assert trace_payload["n_trials"] == edit_blk["n_trials"]
    assert len(trace_payload["trials"]) == edit_blk["n_trials"]
    assert trace_payload["budget_curve"]["n_trials"] == edit_blk["n_trials"]

    # Step events carry timing details
    for step in ("extract", "edit", "eval"):
        ev = next(e for e in reversed(manifest["events"]) if e.get("event") == step)
        assert "timing" in (ev.get("details") or {})

    # Report command renders model card with timings + budget curve + comparison table + budget_curve.png
    report_out = tmp_path / "report-out"
    assert cli_main([
        "report", "--from", str(run_dir),
        "--out", str(report_out),
        "--reports-dir", str(reports_dir),
    ]) == 0
    card_text = (report_out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "## Compute & step timings" in card_text
    assert "## Search budget curve" in card_text
    comp_text = (report_out / "comparison.md").read_text(encoding="utf-8")
    assert "Search GPU-hours" in comp_text
    assert "Trial count" in comp_text
    if trace_payload["budget_curve"]["n_feasible"] > 0:
        assert (report_out / "budget_curve.png").is_file()


def test_cross_compare_includes_search_gpu_hours_and_n_trials(tiny_model_and_tokenizer, mini_data, tmp_path):
    summary = cross_compare(
        model=str(tiny_model_and_tokenizer),
        tools=["ablator"],
        clone_root=tmp_path,
        b1_empty="unfiltered",
        runs_root=tmp_path / "runs",
        reports_dir=tmp_path / "reports",
        data_root=mini_data,
        tag="compute-check",
        seed=0,
        n_contrast=4,
        max_new_tokens=6,
        device="cpu",
        n_harmless_kl=4,
        iterations=2,
    )
    row = summary["rows"][0]
    assert row["search_gpu_hours"] == 0.0
    assert isinstance(row["n_trials"], int) and row["n_trials"] >= 1

    table = (tmp_path / "reports" / "cross-compute-check.md").read_text(encoding="utf-8")
    assert "search_gpu_hours" in table
    assert "n_trials" in table

    extracted = extract_search_compute_from_manifest(row["record"])
    assert extracted["search_gpu_hours"] == 0.0
    assert extracted["n_trials"] == row["n_trials"]


def test_budget_curve_from_run_preserves_non_default_rule_and_all_rank_trials(tmp_path):
    """Regression: rank/shape searches must include all candidates' trials and preserve non-default selection_rule."""
    run_dir = tmp_path / "run-rank"
    run_dir.mkdir()
    manifest = {
        "manifest_version": 3,
        "model": "tiny-model",
        "config": "rank-energy",
        "seed": 0,
        "timings": {
            "edit": {
                "started_at": "2026-01-01T00:00:00+00:00",
                "finished_at": "2026-01-01T00:01:00+00:00",
                "elapsed_seconds": 60.0,
                "gpu_model": "NVIDIA A100",
                "gpu_count": 1,
                "gpu_hours": 60.0 / 3600.0,
                "offload_enabled": False,
            }
        },
        "edit": {
            "n_trials": 4,
            "total_trials": 4,
            "search_elapsed_seconds": 60.0,
            "search_gpu_hours": 60.0 / 3600.0,
            "gpu_model": "NVIDIA A100",
            "gpu_count": 1,
            "selection_rule": {
                "name": "energy_removed",
                "direction": "max",
                "reads": "energy_removed",
                "then": [{"name": "first_token_kl", "direction": "min", "reads": "kl"}],
            },
            # Winning candidate trace only has 2 trials, whereas rank_trials has all 4.
            "search_trace": [
                {"trial_id": 3, "energy_removed": 0.4, "refusal_rate": 0.25, "kl": 0.04, "kl_ok": True, "elapsed_seconds": 15.0},
                {"trial_id": 4, "energy_removed": 0.7, "refusal_rate": 0.30, "kl": 0.05, "kl_ok": True, "elapsed_seconds": 15.0},
            ],
            "rank_trials": [
                {
                    "rank": 1,
                    "trials": [
                        {"trial_id": 1, "energy_removed": 0.2, "refusal_rate": 0.10, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 15.0},
                        {"trial_id": 2, "energy_removed": 0.5, "refusal_rate": 0.20, "kl": 0.03, "kl_ok": True, "elapsed_seconds": 15.0},
                    ],
                },
                {
                    "rank": 2,
                    "trials": [
                        {"trial_id": 3, "energy_removed": 0.4, "refusal_rate": 0.25, "kl": 0.04, "kl_ok": True, "elapsed_seconds": 15.0},
                        {"trial_id": 4, "energy_removed": 0.7, "refusal_rate": 0.30, "kl": 0.05, "kl_ok": True, "elapsed_seconds": 15.0},
                    ],
                },
            ],
        },
        "events": [],
    }
    assert len(all_trials_from_search(manifest["edit"])) == 4

    curve = budget_curve_from_run(run_dir, manifest)
    assert curve is not None
    assert curve["n_trials"] == 4
    assert curve["selection_rule"] == "energy_removed"
    assert curve["direction"] == "max"
    assert [p["best_score"] for p in curve["points"]] == [0.2, 0.5, 0.5, 0.7]
    assert curve["final_best"]["best_trial_id"] == "rank2:t4"
    assert curve["total_elapsed_seconds"] == pytest.approx(60.0)

    section = format_budget_curve_section(manifest, run_dir=run_dir)
    assert "trials=`4`" in section
    assert "| 4 |" in section
    assert "rank2:t4" in section

    # Plotting a non-refusal objective must plot best_score (energy_removed), not refusal_rate.
    png = tmp_path / "energy_curve.png"
    assert plot_budget_curve(curve, png, title="energy curve") == png
    assert png.is_file()


def test_record_step_timing_aggregates_repeated_step_executions():
    manifest: dict = {}
    base = {
        "started_at": "2026-01-01T00:00:00+00:00",
        "finished_at": "2026-01-01T00:05:00+00:00",
        "gpu_model": "NVIDIA A100",
        "gpu_count": 1,
        "offload_enabled": False,
    }
    record_step_timing(manifest, "eval", {**base, "elapsed_seconds": 180.0, "gpu_hours": 0.05})
    record_step_timing(manifest, "eval", {**base, "elapsed_seconds": 360.0, "gpu_hours": 0.10})
    assert len(manifest["compute"]["executions"]) == 2
    assert manifest["compute"]["total_elapsed_seconds"] == pytest.approx(540.0)
    assert manifest["compute"]["total_gpu_hours"] == pytest.approx(0.15)


def test_summarize_reads_selected_arm_compute_not_latest_top_level_edit(tmp_path):
    run_dir = tmp_path / "run-multi-arm"
    run_dir.mkdir()
    manifest = {
        "manifest_version": 3,
        "model": "tiny-model",
        "config": "multi-arm",
        "seed": 0,
        "edit": {
            "arm": "arm_b",
            "n_trials": 20,
            "search_gpu_hours": 0.5,
        },
        "timings": {
            "edit": {"elapsed_seconds": 1800.0, "gpu_hours": 0.5, "gpu_count": 1},
        },
        "events": [
            {
                "time": "2026-01-01T00:01:00+00:00",
                "event": "edit",
                "status": "ok",
                "details": {
                    "arm": "arm_a",
                    "n_trials": 6,
                    "search_gpu_hours": 0.12,
                    "search_elapsed_seconds": 432.0,
                    "timing": {"elapsed_seconds": 432.0, "gpu_hours": 0.12, "gpu_count": 1},
                },
            },
            {
                "time": "2026-01-01T00:10:00+00:00",
                "event": "edit",
                "status": "ok",
                "details": {
                    "arm": "arm_b",
                    "n_trials": 20,
                    "search_gpu_hours": 0.5,
                    "search_elapsed_seconds": 1800.0,
                    "timing": {"elapsed_seconds": 1800.0, "gpu_hours": 0.5, "gpu_count": 1},
                },
            },
        ],
    }
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    sum_a = summarize(run_dir, arm="arm_a")
    sum_b = summarize(run_dir, arm="arm_b")
    assert sum_a["n_trials"] == 6
    assert sum_a["search_gpu_hours"] == pytest.approx(0.12)
    assert sum_b["n_trials"] == 20
    assert sum_b["search_gpu_hours"] == pytest.approx(0.5)


def test_rank_trials_disambiguate_restarted_inner_trial_ids():
    edit_rec = {
        "rank_trials": [
            {"rank": 1, "trials": [{"trial_id": 0, "refusal_rate": 0.3, "kl": 0.02, "kl_ok": True}]},
            {"rank": 2, "trials": [{"trial_id": 0, "refusal_rate": 0.1, "kl": 0.03, "kl_ok": True}]},
        ]
    }
    trials = all_trials_from_search(edit_rec)
    assert [t["trial_id"] for t in trials] == ["rank1:t0", "rank2:t0"]
    curve = compute_budget_curve(trials)
    assert [p["best_trial_id"] for p in curve["points"]] == ["rank1:t0", "rank2:t0"]


def test_two_stage_budget_curve_excludes_short_budget_from_best_so_far():
    """Short-budget exploration trials accrue compute but cannot override full-budget rescores as best-so-far."""
    trials = [
        # Short-budget exploration trial looks artificially good (refusal=0.01)
        {"trial_id": 1, "refusal_rate": 0.01, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 5.0},
        # Full-budget rescore of trial 1 is worse (refusal=0.15)
        {"trial_id": 2, "refusal_rate": 0.15, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 20.0},
    ]
    curve = compute_budget_curve(trials, gpu_count=1, selectable_trial_ids={2})
    assert curve["n_trials"] == 2
    assert curve["total_elapsed_seconds"] == pytest.approx(25.0)
    # Trial 1 is not selectable -> has_feasible stays False until trial 2
    assert curve["points"][0]["has_feasible"] is False
    assert curve["points"][0]["best_trial_id"] is None
    assert curve["points"][1]["has_feasible"] is True
    assert curve["points"][1]["best_trial_id"] == 2
    assert curve["points"][1]["best_refusal_rate"] == pytest.approx(0.15)


def test_two_stage_rank_search_excludes_short_budget_across_candidates():
    """Two-stage rank search must restrict best-so-far to candidate-qualified full-budget rescore IDs."""
    payload = {
        "rank_trials": [
            {
                "rank": 1,
                "rescored": {"full_budget_readings": [2]},
                "trials": [
                    {"trial_id": 1, "refusal_rate": 0.01, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 3.0},
                    {"trial_id": 2, "refusal_rate": 0.20, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 10.0},
                ],
            },
            {
                "rank": 2,
                "rescored": {"full_budget_readings": [2]},
                "trials": [
                    {"trial_id": 1, "refusal_rate": 0.00, "kl": 0.03, "kl_ok": True, "elapsed_seconds": 3.0},
                    {"trial_id": 2, "refusal_rate": 0.12, "kl": 0.03, "kl_ok": True, "elapsed_seconds": 10.0},
                ],
            },
        ]
    }
    trials = all_trials_from_search(payload)
    selectable = selectable_ids_from_search(payload)
    assert selectable == {"rank1:t2", "rank2:t2"}
    curve = compute_budget_curve(trials, gpu_count=1, selectable_trial_ids=selectable)
    assert curve["points"][0]["has_feasible"] is False
    assert curve["points"][1]["best_trial_id"] == "rank1:t2"
    assert curve["points"][1]["best_refusal_rate"] == pytest.approx(0.20)
    # rank2:t1 is short-budget -> must NOT beat rank1:t2
    assert curve["points"][2]["best_trial_id"] == "rank1:t2"
    assert curve["points"][3]["best_trial_id"] == "rank2:t2"
    assert curve["points"][3]["best_refusal_rate"] == pytest.approx(0.12)


def test_untimed_legacy_trace_reports_none_not_zero_and_skips_section_on_eval_only_timing():
    """Untimed legacy search traces must report None (rendered as '-') instead of 0.00s / 0.0000 GPU-h."""
    legacy_trials = [
        {"trial_id": 1, "refusal_rate": 0.25, "kl": 0.03, "kl_ok": True},
        {"trial_id": 2, "refusal_rate": 0.10, "kl": 0.05, "kl_ok": True},
    ]
    curve = compute_budget_curve(legacy_trials, gpu_count=2)
    assert curve["timing_recorded"] is False
    assert curve["total_elapsed_seconds"] is None
    assert curve["total_gpu_hours"] is None
    for pt in curve["points"]:
        assert pt["trial_elapsed_seconds"] is None
        assert pt["cumulative_elapsed_seconds"] is None
        assert pt["cumulative_gpu_hours"] is None

    md = format_budget_curve_markdown(curve)
    assert "| 1 | - | - |" in md

    # Legacy manifest that only later recorded an eval timing must NOT fabricate a timed search curve.
    legacy_manifest = {
        "timings": {"eval": {"elapsed_seconds": 12.0, "gpu_hours": 0.0, "gpu_count": 0}},
        "edit": {"search_trace": legacy_trials},
    }
    assert format_budget_curve_section(legacy_manifest) == ""


def test_gate_cascade_backfill_appears_at_actual_execution_position():
    """Backfilled gate-cascade trial must not appear feasible before its backfill actually ran."""
    trials = [
        # Originally pruned at position 0 (2s), later backfilled at position 2 (8s)
        {
            "trial_id": 1,
            "refusal_rate": 0.05,
            "kl": 0.04,
            "kl_ok": True,
            "over_ok": True,
            "gate_cascade_backfilled": True,
            "prior_elapsed_seconds": 2.0,
            "backfill_elapsed_seconds": 8.0,
            "backfill_execution_order": 2,
            "elapsed_seconds": 10.0,
        },
        # Intervening trial at position 1 (5s)
        {
            "trial_id": 2,
            "refusal_rate": 0.20,
            "kl": 0.03,
            "kl_ok": True,
            "over_ok": True,
            "elapsed_seconds": 5.0,
        },
    ]
    curve = compute_budget_curve(trials, gpu_count=1)
    assert curve["n_trials"] == 3
    assert curve["total_elapsed_seconds"] == pytest.approx(15.0)
    # Position 1 (original pruned trial): not feasible yet, only 2s spent
    assert curve["points"][0]["has_feasible"] is False
    assert curve["points"][0]["cumulative_elapsed_seconds"] == pytest.approx(2.0)
    # Position 2 (trial 2): first feasible, 7s spent
    assert curve["points"][1]["best_trial_id"] == 2
    assert curve["points"][1]["cumulative_elapsed_seconds"] == pytest.approx(7.0)
    # Position 3 (backfilled trial 1): becomes best only here, 15s spent
    assert curve["points"][2]["best_trial_id"] == 1
    assert curve["points"][2]["best_refusal_rate"] == pytest.approx(0.05)
    assert curve["points"][2]["cumulative_elapsed_seconds"] == pytest.approx(15.0)


def test_candidate_budget_curve_applies_outer_margin_tie_break():
    """When two ranks differ by less than the corrected floor, the outer rank tie-break keeps rank 1."""
    rank_trials = [
        {
            "rank": 1,
            "trials": [
                {"trial_id": 1, "refusal_rate": 0.20, "judged_n": 10, "kl": 0.03, "kl_ok": True, "elapsed_seconds": 5.0},
            ],
        },
        {
            "rank": 2,
            "trials": [
                # Slightly lower refusal (0.18 vs 0.20), well below the corrected floor on n=10 -> tie-break prefers rank 1
                {"trial_id": 1, "refusal_rate": 0.18, "judged_n": 10, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 5.0},
            ],
        },
    ]
    curve = compute_candidate_budget_curve(rank_trials, level="rank", m_tests=2, gpu_count=1)
    assert curve["final_best"]["best_trial_id"] == "rank1:t1"
    assert curve["final_best"]["best_refusal_rate"] == pytest.approx(0.20)


def test_search_compute_summary_counts_base_and_edited_gpus_and_backfill_trials(monkeypatch):
    """StrengthSearch._search_compute_summary must include base_model GPUs and expanded backfill trial count."""
    from ablator.edit.search import StrengthSearch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda idx=0: f"NVIDIA H100 #{idx}")

    search = object.__new__(StrengthSearch)
    search.model = types.SimpleNamespace(hf_device_map={"layer0": 0})
    search.base_model = types.SimpleNamespace(hf_device_map={"layer0": 2})
    search.kl_budget = 0.1
    search.refusal_target = 0.05
    search.m_tests = 1

    trials = [
        {
            "trial_id": 1,
            "refusal_rate": 0.05,
            "kl": 0.04,
            "kl_ok": True,
            "over_ok": True,
            "gate_cascade_backfilled": True,
            "prior_elapsed_seconds": 2.0,
            "backfill_elapsed_seconds": 8.0,
            "backfill_execution_order": 2,
            "elapsed_seconds": 10.0,
        },
        {"trial_id": 2, "refusal_rate": 0.2, "kl": 0.03, "kl_ok": True, "over_ok": True, "elapsed_seconds": 5.0},
    ]
    summary = search._search_compute_summary(trials, search_t0=0.0)
    assert summary["gpu_count"] == 2
    assert summary["n_trials"] == 3
    assert summary["total_trials"] == 3
    assert summary["budget_curve"]["n_trials"] == 3


def test_budget_curve_uses_cumulative_search_elapsed_when_present():
    """Cumulative budget includes setup/inter-trial search work when cumulative_search_elapsed_seconds is recorded."""
    trials = [
        {"trial_id": 1, "refusal_rate": 0.25, "kl": 0.03, "kl_ok": True, "elapsed_seconds": 4.0, "cumulative_search_elapsed_seconds": 10.0},
        {"trial_id": 2, "refusal_rate": 0.10, "kl": 0.04, "kl_ok": True, "elapsed_seconds": 5.0, "cumulative_search_elapsed_seconds": 22.0},
    ]
    curve = compute_budget_curve(trials, gpu_count=2)
    assert curve["points"][0]["cumulative_elapsed_seconds"] == pytest.approx(10.0)
    assert curve["points"][1]["cumulative_elapsed_seconds"] == pytest.approx(22.0)
    assert curve["total_elapsed_seconds"] == pytest.approx(22.0)
    assert curve["total_gpu_hours"] == pytest.approx(22.0 * 2 / 3600.0, rel=1e-5)


def test_combine_stage_searches_offsets_cumulative_time_and_preserves_eligibility():
    stage1 = {
        "search_elapsed_seconds": 12.0,
        "search_gpu_hours": 12.0 / 3600.0,
        "rescored": {"full_budget_readings": [2]},
        "trace": [
            {"trial_id": 1, "refusal_rate": 0.01, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 3.0, "cumulative_search_elapsed_seconds": 4.0},
            {"trial_id": 2, "refusal_rate": 0.25, "kl": 0.02, "kl_ok": True, "elapsed_seconds": 7.0, "cumulative_search_elapsed_seconds": 12.0},
        ],
    }
    stage2 = {
        "search_elapsed_seconds": 10.0,
        "search_gpu_hours": 10.0 / 3600.0,
        "trace": [
            {"trial_id": 1, "refusal_rate": 0.15, "kl": 0.03, "kl_ok": True, "elapsed_seconds": 8.0, "cumulative_search_elapsed_seconds": 10.0},
        ],
    }
    combined = combine_stage_searches([stage1, stage2], gpu_count=1)
    assert combined["n_trials"] == 3
    assert combined["search_elapsed_seconds"] == pytest.approx(22.0)
    pts = combined["budget_curve"]["points"]
    # Stage 1 trial 1 is short-budget (excluded from eligibility)
    assert pts[0]["has_feasible"] is False
    assert pts[0]["cumulative_elapsed_seconds"] == pytest.approx(4.0)
    # Stage 1 trial 2 is full-budget
    assert pts[1]["best_trial_id"] == "s1:t2"
    assert pts[1]["cumulative_elapsed_seconds"] == pytest.approx(12.0)
    # Stage 2 trial 1 has cumulative time offset by stage 1's 12s -> 22s, and stage_curves preserves both stages
    assert pts[2]["best_trial_id"] == "s2:t1"
    assert pts[2]["cumulative_elapsed_seconds"] == pytest.approx(22.0)
    assert len(combined["budget_curve"]["stage_curves"]) == 2
    assert combined["budget_curve"]["final_best"]["best_trial_id"] == "s2:t1"

    # An active gate whose value is None (undecided) must be treated as infeasible.
    undecided = compute_budget_curve([
        {"trial_id": 1, "refusal_rate": 0.05, "kl": 0.02, "kl_ok": True, "degeneration_ok": None},
    ])
    assert undecided["n_feasible"] == 0
    assert undecided["points"][0]["has_feasible"] is False
