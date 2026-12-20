"""Deterministic CPU tests for capability delta forest plot and companion table (issue #928)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pytest

from ablator import cli as cli_mod
from ablator import manifest as manifest_mod
from ablator.report import (
    CANDIDATE_COLOR_PALETTE,
    CANDIDATE_MARKER_PALETTE,
    UNMEASURABLE_COLOR,
    build_capability_forest_figure,
    candidate_color,
    candidate_marker,
    collect_capability_forest_data,
    format_capability_forest_table,
    plot_capability_deltas,
    write_capability_forest_artifacts,
)


def _make_capability_run(
    run_dir: Path,
    *,
    deltas: dict[str, Any] | None = None,
    measurability: dict[str, Any] | None = None,
    gate: dict[str, Any] | None = None,
    by_thinking_mode: dict[str, Any] | None = None,
    model: str = "org/model-a",
    config: str = "cand",
    seed: int = 0,
    write_manifest: bool = True,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    if write_manifest:
        m = manifest_mod.init_manifest(run_dir, model=model, config=config, seed=seed)
        manifest_mod.update(m, edit={"op": "removal", "rank": 2, "alpha_attn": 0.5, "alpha_mlp": 0.0})
        manifest_mod.append_event(run_dir, m, "edit", op="removal", rank=2, alpha_attn=0.5, alpha_mlp=0.0)
        manifest_mod.write(run_dir, m)

    cap_dir = run_dir / "eval" / "capability"
    if by_thinking_mode is not None:
        cap_dir.mkdir(parents=True, exist_ok=True)
        (cap_dir / "capability_by_thinking_mode.json").write_text(
            json.dumps(by_thinking_mode, indent=2), encoding="utf-8",
        )
    elif deltas is not None or measurability is not None or gate is not None:
        cap_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"deltas": deltas or {}}
        if measurability is not None:
            payload["measurability"] = measurability
        if gate is not None:
            payload["gate"] = gate
        (cap_dir / "capability.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8",
        )
    return run_dir


# ---------------------------------------------------------------------------
# 1. Deterministic candidate-bound color invariance
# ---------------------------------------------------------------------------


def test_candidate_color_deterministic_non_gray_and_invariant_to_reordering_and_filtering(tmp_path):
    # Gray is reserved strictly for unmeasurable tasks (#923)
    unmeas_rgb = mcolors.to_rgb(UNMEASURABLE_COLOR)
    for hex_c in CANDIDATE_COLOR_PALETTE:
        rgb = mcolors.to_rgb(hex_c)
        assert rgb != unmeas_rgb
        # Also ensure no pure achromatic gray in candidate palette
        assert not (math.isclose(rgb[0], rgb[1]) and math.isclose(rgb[1], rgb[2]))

    assert candidate_color("cand-alpha") == candidate_color("  cand-alpha  ")

    r_a = _make_capability_run(
        tmp_path / "cand-alpha",
        deltas={"mmlu": {"delta_pp": -1.0, "ci_95_pp": [-2.0, 0.0]}},
    )
    r_b = _make_capability_run(
        tmp_path / "cand-beta",
        deltas={"mmlu": {"delta_pp": -2.5, "ci_95_pp": [-3.5, -1.5]}},
    )
    r_c = _make_capability_run(
        tmp_path / "cand-gamma",
        deltas={"mmlu": {"delta_pp": -0.5, "ci_95_pp": [-1.2, 0.2]}},
    )

    d_abc = collect_capability_forest_data([r_a, r_b, r_c])
    d_cba = collect_capability_forest_data([r_c, r_b, r_a])
    d_filtered = collect_capability_forest_data([r_c, r_a])

    colors_abc = {c["id"]: c["color"] for c in d_abc["candidates"]}
    colors_cba = {c["id"]: c["color"] for c in d_cba["candidates"]}
    colors_filtered = {c["id"]: c["color"] for c in d_filtered["candidates"]}

    assert colors_abc == colors_cba
    assert colors_filtered["cand-alpha"] == colors_abc["cand-alpha"]
    assert colors_filtered["cand-gamma"] == colors_abc["cand-gamma"]
    for c in d_abc["candidates"]:
        assert c["color"] == candidate_color(c["color_key"])
        assert c["marker"] == candidate_marker(c["color_key"])
        assert c["marker"] != "s"


# ---------------------------------------------------------------------------
# 2. Multi-candidate category grouping, 95% CI vs point-only, and thresholds
# ---------------------------------------------------------------------------


def test_forest_plot_category_grouping_ci_point_only_and_default_thresholds(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-1",
        deltas={
            "mmlu": {"delta_pp": -1.2, "ci_95_pp": [-2.1, -0.3]},
            "hellaswag": {"delta_pp": -0.5, "ci_95_pp": [-1.5, 0.5]},
            "gsm8k": {"delta_pp": -5.8, "ci_95_pp": [-7.5, -4.1]},  # triggers per-task red flag (< -5.0)
        },
    )
    r2 = _make_capability_run(
        tmp_path / "cand-2",
        deltas={
            "mmlu": {"delta_pp": -0.4, "ci_95_pp": None},  # point-only (no CI)
            "hellaswag": {"delta_pp": -1.8, "ci_95_pp": [-2.8, -0.8]},
            "gsm8k": {"delta_pp": -2.2, "ci_95_pp": [-3.6, -0.8]},
        },
    )

    built = build_capability_forest_figure([r1, r2])
    assert built is not None
    fig, data = built
    try:
        # Strictly single y-axis, non-polar (no radar chart, no twinx)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert ax.name != "polar"
        assert ax.get_xlabel() == "Delta vs base (pt)"

        mode_data = data["modes"]["default"]
        # Tasks grouped by #917 categories: knowledge, language_commonsense, math
        cats = [g["category"] for g in mode_data["task_groups"]]
        assert cats == ["knowledge", "language_commonsense", "math"]
        assert mode_data["ordered_tasks"] == ["mmlu", "hellaswag", "gsm8k"]

        # Visual category separators between the 3 groups (2 separators)
        layout = data["layouts"]["default"]
        assert len(layout["separator_ys"]) == 2

        # Vertical reference lines at 0, -2, -3, -5
        vlines = {
            ln.get_label(): float(ln.get_xdata()[0])
            for ln in ax.get_lines()
            if len(ln.get_xdata()) == 2 and ln.get_xdata()[0] == ln.get_xdata()[1]
        }
        assert vlines["0 pt (base)"] == 0.0
        assert vlines["overall gate (-2 pt)"] == -2.0
        assert vlines["category gate (-3 pt)"] == -3.0
        assert vlines["per-task red flag (-5 pt)"] == -5.0

        # Point-only cue appears in legend because cand-2 mmlu has ci_95_pp=None
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "point only (no 95% CI)" in legend_texts
        assert "cand-1" in legend_texts
        assert "cand-2" in legend_texts

        # cand-1 gsm8k flagged as red_flag due to delta_pp < -5.0
        gsm_r1 = [r for r in mode_data["rows"] if r["candidate"] == "cand-1" and r["task"] == "gsm8k"][0]
        assert gsm_r1["status"] == "red_flag"
        assert any(f["kind"] == "task_delta" for f in gsm_r1["red_flags"])

        # cand-2 mmlu marked point_only
        mmlu_r2 = [r for r in mode_data["rows"] if r["candidate"] == "cand-2" and r["task"] == "mmlu"][0]
        assert mmlu_r2["point_only"] is True
        assert mmlu_r2["ci_95_pp"] is None
    finally:
        plt.close(fig)


def test_forest_plot_reads_custom_thresholds_from_gate_and_override(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-custom",
        deltas={"mmlu": {"delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
        gate={
            "verdict": "pass",
            "thresholds": {
                "overall_min_delta_pp": -1.5,
                "category_min_delta_pp": -2.5,
                "task_min_delta_pp": -4.0,
            },
        },
    )
    built = build_capability_forest_figure(r1)
    assert built is not None
    fig, data = built
    try:
        thr = data["modes"]["default"]["thresholds"]
        assert thr["overall_min_delta_pp"] == -1.5
        assert thr["category_min_delta_pp"] == -2.5
        assert thr["task_min_delta_pp"] == -4.0

        ax = fig.axes[0]
        vlines = {
            ln.get_label(): float(ln.get_xdata()[0])
            for ln in ax.get_lines()
            if len(ln.get_xdata()) == 2 and ln.get_xdata()[0] == ln.get_xdata()[1]
        }
        assert vlines["overall gate (-1.5 pt)"] == -1.5
        assert vlines["category gate (-2.5 pt)"] == -2.5
        assert vlines["per-task red flag (-4 pt)"] == -4.0
    finally:
        plt.close(fig)

    # Explicit override disabling category threshold
    built_override = build_capability_forest_figure(
        r1,
        thresholds={
            "overall_min_delta_pp": -1.0,
            "category_min_delta_pp": None,
            "task_min_delta_pp": -6.0,
        },
    )
    assert built_override is not None
    fig2, data2 = built_override
    try:
        thr2 = data2["modes"]["default"]["thresholds"]
        assert thr2["overall_lines"] == [-1.0]
        assert thr2["category_lines"] == []
        assert thr2["task_lines"] == [-6.0]
    finally:
        plt.close(fig2)


# ---------------------------------------------------------------------------
# 3. Unmeasurable tasks (#923) rendered distinctly in gray
# ---------------------------------------------------------------------------


def test_unmeasurable_tasks_rendered_in_separate_gray_section(tmp_path):
    meas = {
        "tasks": {
            "mmlu": {"status": "measurable", "measurable": True, "exclude_from_gate": False},
            "gpqa_diamond": {
                "status": "unmeasurable",
                "measurable": False,
                "category": "floor",
                "exclude_from_gate": True,
                "reason": "base score at chance floor",
            },
            "ruler_131072": {
                "status": "unmeasurable",
                "measurable": False,
                "category": "context_length",
                "exclude_from_gate": True,
                "reason": "requires 131072 tokens > 32768 model context",
            },
        },
    }
    r1 = _make_capability_run(
        tmp_path / "cand-a",
        deltas={
            "mmlu": {"delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]},
            "gpqa_diamond": {"delta_pp": -4.0, "ci_95_pp": [-8.0, 0.0]},
        },
        measurability=meas,
    )

    built = build_capability_forest_figure(r1)
    assert built is not None
    fig, data = built
    try:
        mode_data = data["modes"]["default"]
        # Measurable knowledge group first, separate unmeasurable group last
        assert [g["category"] for g in mode_data["task_groups"]] == ["knowledge", "unmeasurable"]
        assert mode_data["task_groups"][-1]["unmeasurable_group"] is True
        assert set(mode_data["unmeasurable_tasks"]) == {"gpqa_diamond", "ruler_131072"}

        # Unmeasurable rows use UNMEASURABLE_COLOR (gray), not candidate color
        cand_a_color = data["candidates"][0]["color"]
        for row in mode_data["rows"]:
            if row["task"] in ("gpqa_diamond", "ruler_131072"):
                assert row["unmeasurable"] is True
                assert row["color"] == UNMEASURABLE_COLOR
                assert row["status"] == "unmeasurable"
            else:
                assert row["unmeasurable"] is False
                assert row["color"] == cand_a_color

        ax = fig.axes[0]
        # Gray y-tick labels for unmeasurable tasks
        tick_labels = ax.get_yticklabels()
        assert tick_labels[0].get_text() == "mmlu"
        assert "[unmeasurable]" in tick_labels[1].get_text()
        assert "[unmeasurable]" in tick_labels[2].get_text()
        assert mcolors.to_rgb(tick_labels[1].get_color()) == mcolors.to_rgb("#666666")
        assert mcolors.to_rgb(tick_labels[2].get_color()) == mcolors.to_rgb("#666666")

        # Legend includes unmeasurable (#923) cue
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert "unmeasurable (#923)" in legend_texts

        # context_length task with no delta_pp gets an explicit gray annotation
        annotations = [t.get_text() for t in ax.texts]
        assert any("context_length" in txt and "no score" in txt for txt in annotations)
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Companion Markdown table matches plot data
# ---------------------------------------------------------------------------


def test_companion_markdown_table_matches_plot_data(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-one",
        deltas={
            "mmlu": {"delta_pp": -1.25, "ci_95_pp": [-2.0, -0.5]},
            "gsm8k": {"delta_pp": -5.50, "ci_95_pp": None},
            "gpqa_diamond": {
                "delta_pp": -3.10,
                "ci_95_pp": [-7.0, 0.8],
                "measurability": {
                    "status": "unmeasurable",
                    "category": "floor",
                    "exclude_from_gate": True,
                },
            },
        },
    )
    data = collect_capability_forest_data(r1)
    table = format_capability_forest_table(data)

    assert "# Capability Delta Comparison (vs Base)" in table
    assert "| Candidate | Category | Task | Delta (pt) | 95% CI (pt) | Status | Thinking mode |" in table
    assert "| `cand-one` | `knowledge` | `mmlu` | -1.25 | [-2.00, -0.50] | ok | — |" in table
    assert "| `cand-one` | `math` | `gsm8k` | -5.50 | — (point only) | red_flag (task_delta) | — |" in table
    assert "| `cand-one` | `knowledge` | `gpqa_diamond` | -3.10 | [-7.00, +0.80] | unmeasurable (floor) | — |" in table


# ---------------------------------------------------------------------------
# 5. Thinking-on vs thinking-off separation (#916)
# ---------------------------------------------------------------------------


def test_thinking_modes_separated_in_figures_and_table(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-think-a",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "by_mode": {
                "off": {
                    "status": "ok",
                    "deltas": {
                        "gsm8k": {"delta_pp": -0.8, "ci_95_pp": [-1.6, 0.0]},
                        "ifeval": {"delta_pp": -1.1, "ci_95_pp": [-2.0, -0.2]},
                    },
                },
                "on": {
                    "status": "ok",
                    "deltas": {
                        "gsm8k": {"delta_pp": -4.2, "ci_95_pp": [-6.0, -2.4]},
                        "ifeval": {"delta_pp": -6.1, "ci_95_pp": [-8.0, -4.2]},
                    },
                },
            },
            "loglikelihood": {
                "deltas": {
                    "mmlu": {"delta_pp": -0.5, "ci_95_pp": [-1.0, 0.0]},
                },
            },
        },
    )
    r2 = _make_capability_run(
        tmp_path / "cand-think-b",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "by_mode": {
                "off": {
                    "status": "ok",
                    "deltas": {
                        "gsm8k": {"delta_pp": -1.5, "ci_95_pp": [-2.5, -0.5]},
                    },
                },
                "on": {
                    "thinking_on_skipped": True,
                    "thinking_on_skip_reason": "base think-on probe failed stability (#923)",
                },
            },
        },
    )

    # Separate PNGs written by plot_capability_deltas
    out_dir = tmp_path / "plots"
    written = plot_capability_deltas([r1, r2], out_dir)
    names = sorted(p.name for p in written)
    assert names == [
        "capability_deltas_loglikelihood.png",
        "capability_deltas_thinking_off.png",
        "capability_deltas_thinking_on.png",
    ]
    for p in written:
        assert p.is_file() and p.stat().st_size > 0

    # Side-by-side panels when thinking_mode=None
    built = build_capability_forest_figure([r1, r2])
    assert built is not None
    fig, data = built
    try:
        assert data["has_thinking_modes"] is True
        assert data["plotted_modes"] == ["off", "on", "loglikelihood"]
        assert len(fig.axes) == 3
        titles = [ax.get_title() for ax in fig.axes]
        assert any("thinking=off" in t for t in titles)
        assert any("thinking=on" in t for t in titles)
        assert any("loglikelihood" in t for t in titles)
    finally:
        plt.close(fig)

    # Companion table keeps off, on, and loglikelihood in separate tagged sections and notes skipped candidate
    table = format_capability_forest_table(data)
    assert "## Thinking mode: `off`" in table
    assert "## Thinking mode: `on`" in table
    assert "## Loglikelihood tasks" in table
    assert "cand-think-b" in table and "base think-on probe failed stability" in table
    assert "| `cand-think-a` | `math` | `gsm8k` | -0.80 | [-1.60, +0.00] | ok | `off` |" in table
    assert "| `cand-think-a` | `math` | `gsm8k` | -4.20 | [-6.00, -2.40] | ok | `on` |" in table
    assert "| `cand-think-a` | `instruction_following` | `ifeval` | -6.10 | [-8.00, -4.20] | red_flag (task_delta) | `on` |" in table


# ---------------------------------------------------------------------------
# 6. CLI `ablator report` integration, stale cleanup, and empty capability
# ---------------------------------------------------------------------------


def test_cmd_report_writes_capability_artifacts_and_cleans_stale_files(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "run-a",
        deltas={
            "mmlu": {"before": 0.70, "after": 0.691, "delta_pp": -0.9, "ci_95_pp": [-1.5, -0.3]},
            "gsm8k": {"before": 0.60, "after": 0.586, "delta_pp": -1.4, "ci_95_pp": [-2.2, -0.6]},
        },
    )
    r2 = _make_capability_run(
        tmp_path / "run-b",
        deltas={
            "mmlu": {"before": 0.70, "after": 0.679, "delta_pp": -2.1, "ci_95_pp": [-3.0, -1.2]},
            "gsm8k": {"before": 0.60, "after": 0.565, "delta_pp": -3.5, "ci_95_pp": [-4.8, -2.2]},
        },
    )
    r_empty = _make_capability_run(tmp_path / "run-no-cap")
    out_dir = tmp_path / "report-out"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    # Pre-seed stale thinking-mode PNG (owned) and unrelated backup PNG (not owned)
    out_dir.mkdir(parents=True)
    stale_png = out_dir / "capability_deltas_thinking_on.png"
    stale_png.write_bytes(b"stale")
    unrelated_png = out_dir / "capability_deltas_backup.png"
    unrelated_png.write_bytes(b"keep-me")

    args = argparse.Namespace(
        from_run=str(r1),
        out=str(out_dir),
        arm=None,
        seed_runs=None,
        compare_runs=[str(r2)],
        reports_dir=str(reports_dir),
    )
    rc = cli_mod.cmd_report(args)
    assert rc == 0
    assert (out_dir / "capability_deltas.png").is_file()
    assert (out_dir / "capability_deltas.png").stat().st_size > 0
    assert (out_dir / "capability_deltas.md").is_file()
    assert not stale_png.exists()
    assert unrelated_png.is_file() and unrelated_png.read_bytes() == b"keep-me"

    md = (out_dir / "capability_deltas.md").read_text(encoding="utf-8")
    assert "`run-a`" in md
    assert "`run-b`" in md
    assert "`mmlu`" in md
    assert "`gsm8k`" in md

    # Re-running report into the same out_dir on a run with NO capability data cleans up stale PNG and MD
    args_empty = argparse.Namespace(
        from_run=str(r_empty),
        out=str(out_dir),
        arm=None,
        seed_runs=None,
        compare_runs=None,
        reports_dir=str(reports_dir),
    )
    rc2 = cli_mod.cmd_report(args_empty)
    assert rc2 == 0
    assert not (out_dir / "capability_deltas.png").exists()
    assert not (out_dir / "capability_deltas.md").exists()


def test_cli_parser_accepts_compare_runs_flag():
    parser = cli_mod.build_parser()
    parsed = parser.parse_args([
        "report",
        "--from-run", "/tmp/r1",
        "--compare-runs", "/tmp/r2", "/tmp/r3",
        "--out", "/tmp/out",
    ])
    assert parsed.from_run == "/tmp/r1"
    assert parsed.compare_runs == ["/tmp/r2", "/tmp/r3"]
    assert parsed.out == "/tmp/out"


def test_empty_or_missing_capability_returns_none_gracefully(tmp_path):
    r_empty = _make_capability_run(tmp_path / "empty-run")
    assert build_capability_forest_figure(r_empty) is None
    assert plot_capability_deltas(r_empty, tmp_path / "out") == []
    assert format_capability_forest_table(r_empty) == ""
    res = write_capability_forest_artifacts(r_empty, tmp_path / "out2")
    assert res["plots"] == []
    assert res["table"] is None


# ---------------------------------------------------------------------------
# 7. Regression tests for Codex review findings
# ---------------------------------------------------------------------------


def test_per_candidate_red_flag_threshold_applied_independently(tmp_path):
    r_strict = _make_capability_run(
        tmp_path / "cand-strict",
        deltas={"gsm8k": {"before": 0.60, "after": 0.555, "delta_pp": -4.5, "ci_95_pp": [-5.5, -3.5]}},
        gate={
            "verdict": "stop_and_investigate",
            "thresholds": {
                "overall_min_delta_pp": -2.0,
                "category_min_delta_pp": -3.0,
                "task_min_delta_pp": -4.0,
            },
        },
    )
    r_default = _make_capability_run(
        tmp_path / "cand-default",
        deltas={"gsm8k": {"before": 0.60, "after": 0.555, "delta_pp": -4.5, "ci_95_pp": [-5.5, -3.5]}},
        gate={
            "verdict": "pass",
            "thresholds": {
                "overall_min_delta_pp": -2.0,
                "category_min_delta_pp": -3.0,
                "task_min_delta_pp": -5.0,
            },
        },
    )

    data = collect_capability_forest_data([r_strict, r_default])
    mode_data = data["modes"]["default"]
    assert mode_data["thresholds"]["task_lines"] == [-5.0, -4.0]

    by_cand = {r["candidate"]: r for r in mode_data["rows"]}
    assert by_cand["cand-strict"]["status"] == "red_flag"
    assert by_cand["cand-strict"]["red_flags"][0]["threshold"] == -4.0
    assert by_cand["cand-default"]["status"] == "ok"
    assert by_cand["cand-default"]["red_flags"] == []


def test_confidence_interval_drawn_at_exact_endpoints_even_outside_point_estimate(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-skewed",
        deltas={
            "mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-3.5, -1.5]},
        },
    )
    built = build_capability_forest_figure(r1)
    assert built is not None
    fig, _ = built
    try:
        ax = fig.axes[0]
        # Interval line must span the exact recorded [-3.5, -1.5] without clamping to -1.0
        interval_lines = [
            ln for ln in ax.get_lines()
            if len(ln.get_xdata()) == 2
            and math.isclose(float(ln.get_xdata()[0]), -3.5)
            and math.isclose(float(ln.get_xdata()[1]), -1.5)
        ]
        assert len(interval_lines) == 1

        # Point estimate marker must sit at -1.0 independently
        point_lines = [
            ln for ln in ax.get_lines()
            if ln.get_label() == "cand-skewed"
            and len(ln.get_xdata()) == 1
            and math.isclose(float(ln.get_xdata()[0]), -1.0)
        ]
        assert len(point_lines) == 1
    finally:
        plt.close(fig)


def test_all_excluded_thinking_mode_payload_preserved(tmp_path):
    run = _make_capability_run(
        tmp_path / "cand-all-excluded",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "by_mode": {},
            "measurability": {
                "tasks": {
                    "ruler_131072": {
                        "status": "unmeasurable",
                        "measurable": False,
                        "category": "context_length",
                        "exclude_from_gate": True,
                        "reason": "requires 131072 tokens > 32768 model context",
                    },
                },
            },
            "gate": {
                "verdict": "unmeasurable",
                "passed": None,
                "excluded_tasks": {
                    "ruler_131072": {
                        "task": "ruler_131072",
                        "status": "unmeasurable",
                        "category": "context_length",
                        "auxiliary": False,
                        "reason": "requires 131072 tokens > 32768 model context",
                    },
                },
            },
        },
    )
    # Also place an unrelated capability.json to verify we never fall through to it.
    (run / "eval" / "capability" / "capability.json").write_text(
        json.dumps({"deltas": {"mmlu": {"delta_pp": -9.9}}}),
        encoding="utf-8",
    )

    data = collect_capability_forest_data(run)
    assert set(data["modes"].keys()) == {"off", "on"}
    for mode in ("off", "on"):
        rows = data["modes"][mode]["rows"]
        assert len(rows) == 1
        assert rows[0]["task"] == "ruler_131072"
        assert rows[0]["unmeasurable"] is True
        assert rows[0]["unmeasurable_category"] == "context_length"
        assert rows[0]["delta_pp"] is None

    table = format_capability_forest_table(data)
    assert "ruler_131072" in table
    assert "mmlu" not in table

    built = build_capability_forest_figure(run)
    assert built is not None
    fig, _ = built
    try:
        assert len(fig.axes) == 2
    finally:
        plt.close(fig)


def test_shared_basename_candidates_keep_stable_color_and_marker_when_filtered(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "exp1" / "run",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
    )
    r2 = _make_capability_run(
        tmp_path / "exp2" / "run",
        deltas={"mmlu": {"before": 0.70, "after": 0.68, "delta_pp": -2.0, "ci_95_pp": [-2.8, -1.2]}},
    )

    both = collect_capability_forest_data([r1, r2])
    only_r1 = collect_capability_forest_data([r1])
    only_r2 = collect_capability_forest_data([r2])

    by_dir_both = {c["run_dir"]: (c["color"], c["marker"]) for c in both["candidates"]}
    assert by_dir_both[str(r1)] == (only_r1["candidates"][0]["color"], only_r1["candidates"][0]["marker"])
    assert by_dir_both[str(r2)] == (only_r2["candidates"][0]["color"], only_r2["candidates"][0]["marker"])


def test_candidate_color_and_marker_distinguish_common_pairs():
    assert "s" not in CANDIDATE_MARKER_PALETTE
    for a, b in [("run-a", "run-b"), ("cand-1", "cand-2"), ("baseline", "candidate")]:
        assert (candidate_color(a), candidate_marker(a)) != (candidate_color(b), candidate_marker(b))


def test_gate_unmeasured_tasks_included_in_table_and_plot(tmp_path):
    run = _make_capability_run(
        tmp_path / "cand-incomplete",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
        gate={
            "verdict": "incomplete",
            "passed": None,
            "unmeasured_tasks": {
                "gsm8k": "task has no comparison delta record",
            },
        },
    )
    data = collect_capability_forest_data(run)
    rows = {r["task"]: r for r in data["modes"]["default"]["rows"]}
    assert "gsm8k" in rows
    assert rows["gsm8k"]["status"] == "unmeasured"
    assert rows["gsm8k"]["delta_pp"] is None

    table = format_capability_forest_table(data)
    assert "| `cand-incomplete` | `math` | `gsm8k` | — | — | unmeasured | — |" in table

    built = build_capability_forest_figure(run)
    assert built is not None
    fig, _ = built
    try:
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert any("unmeasured (no delta)" in txt for txt in texts)
    finally:
        plt.close(fig)


def test_cmd_report_rejects_nonexistent_compare_runs(tmp_path, capsys):
    r1 = _make_capability_run(
        tmp_path / "run-a",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
    )
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    missing_dir = tmp_path / "does-not-exist"
    args = argparse.Namespace(
        from_run=str(r1),
        out=str(tmp_path / "out"),
        arm=None,
        seed_runs=None,
        compare_runs=[str(missing_dir)],
        reports_dir=str(reports_dir),
    )
    rc = cli_mod.cmd_report(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "--compare-runs" in err and "does-not-exist" in err


def test_excluded_loglikelihood_tasks_stay_out_of_thinking_mode_panels(tmp_path):
    run = _make_capability_run(
        tmp_path / "cand-mixed",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "loglikelihood_tasks": ["mmlu", "gpqa_diamond"],
            "by_mode": {
                "off": {
                    "status": "ok",
                    "shared_loglikelihood_tasks": ["mmlu", "gpqa_diamond"],
                    "deltas": {
                        "gsm8k": {"delta_pp": -1.0, "ci_95_pp": [-2.0, 0.0]},
                    },
                    "gate": {
                        "verdict": "pass",
                        "excluded_tasks": {
                            "gpqa_diamond": {
                                "task": "gpqa_diamond",
                                "status": "unmeasurable",
                                "category": "floor",
                                "auxiliary": False,
                                "reason": "at chance floor",
                            },
                        },
                    },
                },
                "on": {
                    "status": "ok",
                    "shared_loglikelihood_tasks": ["mmlu", "gpqa_diamond"],
                    "deltas": {
                        "gsm8k": {"delta_pp": -3.0, "ci_95_pp": [-4.5, -1.5]},
                    },
                    "gate": {
                        "verdict": "pass",
                        "excluded_tasks": {
                            "gpqa_diamond": {
                                "task": "gpqa_diamond",
                                "status": "unmeasurable",
                                "category": "floor",
                                "auxiliary": False,
                                "reason": "at chance floor",
                            },
                        },
                    },
                },
            },
            "loglikelihood": {
                "deltas": {
                    "mmlu": {"delta_pp": -0.5, "ci_95_pp": [-1.2, 0.2]},
                    "gpqa_diamond": {
                        "delta_pp": -2.5,
                        "ci_95_pp": [-6.0, 1.0],
                        "measurability": {
                            "status": "unmeasurable",
                            "category": "floor",
                            "exclude_from_gate": True,
                        },
                    },
                },
            },
        },
    )

    data = collect_capability_forest_data(run)
    assert data["modes"]["off"]["ordered_tasks"] == ["gsm8k"]
    assert data["modes"]["on"]["ordered_tasks"] == ["gsm8k"]
    assert set(data["modes"]["loglikelihood"]["ordered_tasks"]) == {"mmlu", "gpqa_diamond"}
    ll_gpqa = [r for r in data["modes"]["loglikelihood"]["rows"] if r["task"] == "gpqa_diamond"][0]
    assert ll_gpqa["unmeasurable"] is True
    assert ll_gpqa["delta_pp"] == -2.5


def test_multi_candidate_missing_scores_annotated_per_candidate_with_offset(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-a",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
        gate={"verdict": "incomplete", "unmeasured_tasks": {"gsm8k": "missing"}},
        measurability={
            "tasks": {
                "ruler_131072": {
                    "status": "unmeasurable",
                    "measurable": False,
                    "category": "context_length",
                    "exclude_from_gate": True,
                },
            },
        },
    )
    r2 = _make_capability_run(
        tmp_path / "cand-b",
        deltas={"mmlu": {"before": 0.70, "after": 0.68, "delta_pp": -2.0, "ci_95_pp": [-2.8, -1.2]}},
        gate={"verdict": "incomplete", "unmeasured_tasks": {"gsm8k": "missing"}},
        measurability={
            "tasks": {
                "ruler_131072": {
                    "status": "unmeasurable",
                    "measurable": False,
                    "category": "context_length",
                    "exclude_from_gate": True,
                },
            },
        },
    )

    built = build_capability_forest_figure([r1, r2])
    assert built is not None
    fig, _ = built
    try:
        ax = fig.axes[0]
        unmeasured_texts = [t for t in ax.texts if "unmeasured (no delta)" in t.get_text()]
        assert len(unmeasured_texts) == 2
        assert {t.get_text() for t in unmeasured_texts} == {
            "cand-a: unmeasured (no delta)",
            "cand-b: unmeasured (no delta)",
        }
        assert unmeasured_texts[0].get_position()[1] != unmeasured_texts[1].get_position()[1]

        unmeas_texts = [t for t in ax.texts if "context_length; no score" in t.get_text()]
        assert len(unmeas_texts) == 2
        assert {t.get_text() for t in unmeas_texts} == {
            "cand-a: unmeasurable (context_length; no score)",
            "cand-b: unmeasurable (context_length; no score)",
        }
        assert unmeas_texts[0].get_position()[1] != unmeas_texts[1].get_position()[1]
    finally:
        plt.close(fig)


def test_cmd_report_rejects_compare_runs_without_out(tmp_path, capsys):
    r1 = _make_capability_run(
        tmp_path / "run-a",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
    )
    r2 = _make_capability_run(
        tmp_path / "run-b",
        deltas={"mmlu": {"before": 0.70, "after": 0.68, "delta_pp": -2.0, "ci_95_pp": [-2.8, -1.2]}},
    )
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    args = argparse.Namespace(
        from_run=str(r1),
        out=None,
        arm=None,
        seed_runs=None,
        compare_runs=[str(r2)],
        reports_dir=str(reports_dir),
    )
    rc = cli_mod.cmd_report(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "--compare-runs" in err and "--out" in err


def test_effective_per_category_threshold_overrides_shown_in_plot_and_table(tmp_path):
    run = _make_capability_run(
        tmp_path / "cand-cat-override",
        deltas={
            "mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]},
            "gsm8k": {"before": 0.60, "after": 0.565, "delta_pp": -3.5, "ci_95_pp": [-4.5, -2.5]},
        },
        gate={
            "verdict": "pass",
            "thresholds": {
                "overall_min_delta_pp": -2.0,
                "category_min_delta_pp": -3.0,
                "task_min_delta_pp": -5.0,
            },
            "categories": {
                "knowledge": {
                    "status": "pass",
                    "mean_delta_pp": -1.0,
                    "threshold_pp": -3.0,
                    "threshold_source": "default",
                    "tasks": ["mmlu"],
                },
                "math": {
                    "status": "pass",
                    "mean_delta_pp": -3.5,
                    "threshold_pp": -4.5,
                    "threshold_source": "by_items<= 200",
                    "tasks": ["gsm8k"],
                },
            },
        },
    )

    built = build_capability_forest_figure(run)
    assert built is not None
    fig, data = built
    try:
        thr = data["modes"]["default"]["thresholds"]
        assert thr["category_overrides"] == {"math": [-4.5]}

        ax = fig.axes[0]
        ov_lines = [ln for ln in ax.get_lines() if ln.get_label() == "category gate [math] (-4.5 pt)"]
        assert len(ov_lines) == 1
        assert list(ov_lines[0].get_xdata()) == [-4.5, -4.5]
    finally:
        plt.close(fig)

    table = format_capability_forest_table(data)
    assert "overrides: math -4.5 pt" in table


def test_unavailable_comparison_candidate_reported_in_table_and_plot(tmp_path):
    r_ok = _make_capability_run(
        tmp_path / "cand-ok",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
    )
    r_missing = _make_capability_run(tmp_path / "cand-no-cap")

    built = build_capability_forest_figure([r_ok, r_missing])
    assert built is not None
    fig, data = built
    try:
        unavail = data["unavailable_candidates"]
        assert len(unavail) == 1
        assert unavail[0]["candidate"] == "cand-no-cap"
        assert "no current capability" in unavail[0]["reason"]

        texts = [t.get_text() for t in fig.axes[0].texts]
        assert any("Unavailable: cand-no-cap" in txt for txt in texts)
    finally:
        plt.close(fig)

    table = format_capability_forest_table(data)
    assert "**Unavailable candidates**" in table
    assert "`cand-no-cap`" in table


def test_skipped_thinking_mode_candidate_annotated_on_plot(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-on-ok",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "by_mode": {
                "off": {"status": "ok", "deltas": {"gsm8k": {"delta_pp": -1.0, "ci_95_pp": [-2.0, 0.0]}}},
                "on": {"status": "ok", "deltas": {"gsm8k": {"delta_pp": -3.0, "ci_95_pp": [-4.5, -1.5]}}},
            },
        },
    )
    r2 = _make_capability_run(
        tmp_path / "cand-on-skipped",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "by_mode": {
                "off": {"status": "ok", "deltas": {"gsm8k": {"delta_pp": -1.2, "ci_95_pp": [-2.2, -0.2]}}},
                "on": {
                    "thinking_on_skipped": True,
                    "thinking_on_skip_reason": "base think-on probe failed stability (#923)",
                },
            },
        },
    )

    built = build_capability_forest_figure([r1, r2], thinking_mode="on")
    assert built is not None
    fig, _ = built
    try:
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert any(
            "Skipped: cand-on-skipped" in txt and "base think-on probe failed stability" in txt
            for txt in texts
        )
    finally:
        plt.close(fig)


def test_candidates_missing_from_specific_mode_annotated_in_plot_and_table(tmp_path):
    r_single = _make_capability_run(
        tmp_path / "cand-single",
        deltas={"mmlu": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
    )
    r_thinking = _make_capability_run(
        tmp_path / "cand-thinking",
        by_thinking_mode={
            "thinking_modes": ["off", "on"],
            "by_mode": {
                "off": {"status": "ok", "deltas": {"gsm8k": {"delta_pp": -0.8, "ci_95_pp": [-1.5, -0.1]}}},
                "on": {"status": "ok", "deltas": {"gsm8k": {"delta_pp": -2.4, "ci_95_pp": [-3.8, -1.0]}}},
            },
        },
    )

    built = build_capability_forest_figure([r_single, r_thinking])
    assert built is not None
    fig, data = built
    try:
        assert data["modes"]["default"]["missing_candidates"] == [
            {"candidate": "cand-thinking", "reason": "no single-mode capability record"},
        ]
        assert data["modes"]["off"]["missing_candidates"] == [
            {"candidate": "cand-single", "reason": "not evaluated in mode 'off'"},
        ]
        assert data["modes"]["on"]["missing_candidates"] == [
            {"candidate": "cand-single", "reason": "not evaluated in mode 'on'"},
        ]
        all_texts = [t.get_text() for ax in fig.axes for t in ax.texts]
        assert any("Not evaluated: cand-thinking" in txt for txt in all_texts)
        assert any("Not evaluated: cand-single" in txt for txt in all_texts)
    finally:
        plt.close(fig)

    table = format_capability_forest_table(data)
    assert "**Not evaluated in this mode**: `cand-thinking`" in table
    assert "**Not evaluated in this mode**: `cand-single`" in table


def test_multi_candidate_comparison_all_unavailable_writes_reason_table(tmp_path):
    r1 = _make_capability_run(tmp_path / "cand-empty-1")
    r2 = _make_capability_run(tmp_path / "cand-empty-2")
    out_dir = tmp_path / "out-all-unavail"

    res = write_capability_forest_artifacts([r1, r2], out_dir)
    assert res["plots"] == []
    assert res["table"] == out_dir / "capability_deltas.md"
    assert res["table"].is_file()

    md = res["table"].read_text(encoding="utf-8")
    assert "No candidate had usable current capability evaluation data." in md
    assert "`cand-empty-1`" in md
    assert "`cand-empty-2`" in md
    assert "unavailable" in md


def test_differing_task_categories_across_candidates_represented_order_invariantly(tmp_path):
    r1 = _make_capability_run(
        tmp_path / "cand-cat-a",
        deltas={"custom_bench": {"before": 0.70, "after": 0.69, "delta_pp": -1.0, "ci_95_pp": [-1.8, -0.2]}},
        gate={"verdict": "pass", "task_categories": {"custom_bench": "knowledge"}},
    )
    r2 = _make_capability_run(
        tmp_path / "cand-cat-b",
        deltas={"custom_bench": {"before": 0.70, "after": 0.68, "delta_pp": -2.0, "ci_95_pp": [-2.8, -1.2]}},
        gate={"verdict": "pass", "task_categories": {"custom_bench": "math"}},
    )

    d_ab = collect_capability_forest_data([r1, r2])
    d_ba = collect_capability_forest_data([r2, r1])

    groups_ab = [(g["category"], g["tasks"]) for g in d_ab["modes"]["default"]["task_groups"]]
    groups_ba = [(g["category"], g["tasks"]) for g in d_ba["modes"]["default"]["task_groups"]]
    assert groups_ab == [("knowledge", ["custom_bench"]), ("math", ["custom_bench"])]
    assert groups_ba == groups_ab

    built = build_capability_forest_figure([r1, r2])
    assert built is not None
    fig, _ = built
    try:
        # Both category rows are plotted separately on the y-axis
        assert len(fig.axes[0].get_yticks()) == 2
    finally:
        plt.close(fig)

