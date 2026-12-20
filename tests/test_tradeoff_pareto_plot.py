"""Deterministic CPU tests for trade-off Pareto front and multi-seed overlay (issue #929)."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pytest

from ablator import cli as cli_mod
from ablator import manifest as manifest_mod
from ablator.report import (
    build_tradeoff_figure,
    collect_tradeoff_data,
    pareto_front_points,
    plot_tradeoff,
    plot_tradeoff_multi_seed,
    seed_color,
)


def _make_run(
    run_dir: Path,
    *,
    model: str = "org/model-a",
    config: str = "exp-seed0",
    seed: int | None = 0,
    trace: list | None = None,
    edit_extra: dict | None = None,
    manifest_extra: dict | None = None,
    arm: str | None = None,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    m = manifest_mod.init_manifest(run_dir, model=model, config=config, seed=seed)
    edit = {
        "op": "removal",
        "rank": 2,
        "kl_budget": 0.1,
        "refusal_target": 0.05,
        "search_trace": trace if trace is not None else [],
    }
    if arm is not None:
        edit["arm"] = arm
    if edit_extra:
        edit.update(edit_extra)
    manifest_mod.update(m, edit=edit)
    if arm is not None:
        manifest_mod.append_event(run_dir, m, "edit", **edit)
    if manifest_extra:
        manifest_mod.update(m, **manifest_extra)
    manifest_mod.write(run_dir, m)
    return run_dir


# ---------------------------------------------------------------------------
# 1. Pareto front calculation
# ---------------------------------------------------------------------------


def test_pareto_front_basic_minimization_and_order_invariance():
    pts = [
        (0.08, 0.04),
        (0.02, 0.25),
        (0.05, 0.15),  # dominated by (0.04, 0.10)
        (0.04, 0.10),
        (0.12, 0.06),  # dominated by (0.08, 0.04)
        (0.01, 0.40),
    ]
    expected = [(0.01, 0.40), (0.02, 0.25), (0.04, 0.10), (0.08, 0.04)]
    assert pareto_front_points(pts) == expected
    assert pareto_front_points(list(reversed(pts))) == expected


def test_pareto_front_handles_ties_and_duplicates():
    pts = [
        (0.02, 0.20),
        (0.02, 0.10),  # dominates (0.02, 0.20)
        (0.02, 0.10),  # exact duplicate
        (0.05, 0.10),  # dominated by (0.02, 0.10) on x tie-break
        (0.06, 0.05),
        (0.06, 0.05),  # exact duplicate
    ]
    assert pareto_front_points(pts) == [(0.02, 0.10), (0.06, 0.05)]


def test_pareto_front_excludes_non_finite_missing_and_withheld():
    pts = [
        (None, 0.1),
        (0.02, None),
        (True, 0.01),
        (0.01, False),
        (float("nan"), 0.05),
        (0.02, float("inf")),
        (float("-inf"), 0.02),
        {"kl": 0.01, "refusal_rate": 0.01, "status": "unmeasured"},
        {"kl": 0.01, "refusal_rate": 0.01, "withheld": True},
        {"kl": 0.01, "refusal_rate": 0.01, "rate_withheld": "too few judged"},
        {"kl": 0.03, "refusal_rate": 0.12},
        {"tf_divergence": 0.07, "residual_refusal_rate": 0.04},
        {"kl": 0.05, "refusal_rate": 0.20},  # dominated by (0.03, 0.12)
    ]
    assert pareto_front_points(pts) == [(0.03, 0.12), (0.07, 0.04)]
    assert pareto_front_points([]) == []
    assert pareto_front_points([(None, None), (float("nan"), 0.1)]) == []
    assert pareto_front_points([(0.05, 0.1)]) == [(0.05, 0.1)]


# ---------------------------------------------------------------------------
# 2. Deterministic seed-bound colors
# ---------------------------------------------------------------------------


def test_seed_color_deterministic_and_invariant_to_reordering_and_filtering(tmp_path):
    assert seed_color(42) == seed_color("42")
    assert len({seed_color(s) for s in range(11)}) == 11
    assert len({seed_color(s) for s in (0, 10, 20, 30, 40)}) == 5
    assert len({seed_color(s) for s in (42, 43, 44)}) == 3

    r0 = _make_run(
        tmp_path / "exp-seed0",
        config="exp-seed0",
        seed=0,
        trace=[{"kl": 0.02, "refusal_rate": 0.20}, {"kl": 0.06, "refusal_rate": 0.05}],
    )
    r1 = _make_run(
        tmp_path / "exp-seed1",
        config="exp-seed1",
        seed=1,
        trace=[{"kl": 0.03, "refusal_rate": 0.18}, {"kl": 0.07, "refusal_rate": 0.04}],
    )
    r2 = _make_run(
        tmp_path / "exp-seed2",
        config="exp-seed2",
        seed=2,
        trace=[{"kl": 0.01, "refusal_rate": 0.30}, {"kl": 0.05, "refusal_rate": 0.07}],
    )

    d_abc = collect_tradeoff_data([r0, r1, r2])
    d_cab = collect_tradeoff_data([r2, r0, r1])
    d_filtered = collect_tradeoff_data([r2, r1])

    colors_abc = {s["seed"]: s["color"] for s in d_abc["series"]}
    colors_cab = {s["seed"]: s["color"] for s in d_cab["series"]}
    colors_filtered = {s["seed"]: s["color"] for s in d_filtered["series"]}

    assert colors_abc == colors_cab
    assert colors_filtered[1] == colors_abc[1]
    assert colors_filtered[2] == colors_abc[2]
    assert [s["seed"] for s in d_abc["series"]] == [0, 1, 2]
    assert [s["seed"] for s in d_cab["series"]] == [0, 1, 2]


# ---------------------------------------------------------------------------
# 3. Single y-axis, Pareto line, chosen marker, and threshold lines
# ---------------------------------------------------------------------------


def test_build_tradeoff_figure_single_yaxis_pareto_chosen_and_thresholds(tmp_path):
    run = _make_run(
        tmp_path / "exp-seed7",
        config="exp-seed7",
        seed=7,
        trace=[
            {"alpha_attn": 0.2, "alpha_mlp": 0.0, "kl": 0.02, "refusal_rate": 0.22},
            {"alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.05, "refusal_rate": 0.08},
            {"alpha_attn": 0.6, "alpha_mlp": 0.0, "kl": 0.07, "refusal_rate": 0.12},  # dominated
            {"alpha_attn": 0.8, "alpha_mlp": 0.2, "kl": 0.09, "refusal_rate": 0.03},
        ],
        edit_extra={
            "alpha_attn": 0.8,
            "alpha_mlp": 0.2,
            "kl_ceiling": 0.12,
            "refusal_target": 0.05,
        },
    )
    built = build_tradeoff_figure(run)
    assert built is not None
    fig, data = built
    try:
        # Strictly single y-axis (NO twinx / dual y-axis)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert ax.get_xlabel() == "first-token KL"
        assert ax.get_ylabel() == "residual refusal rate"

        # Pareto front line matches computed front
        expected_front = [(0.02, 0.22), (0.05, 0.08), (0.09, 0.03)]
        assert data["pareto_front"] == expected_front
        pareto_lines = [ln for ln in ax.get_lines() if ln.get_label() == "Pareto front"]
        assert len(pareto_lines) == 1
        assert list(pareto_lines[0].get_xdata()) == [0.02, 0.05, 0.09]
        assert list(pareto_lines[0].get_ydata()) == [0.22, 0.08, 0.03]

        # Threshold reference lines for recorded KL ceiling and refusal target
        hline = [ln for ln in ax.get_lines() if ln.get_label().startswith("refusal target")]
        vline = [ln for ln in ax.get_lines() if ln.get_label().startswith("KL ceiling")]
        assert len(hline) == 1
        assert list(hline[0].get_ydata()) == [0.05, 0.05]
        assert len(vline) == 1
        assert list(vline[0].get_xdata()) == [0.12, 0.12]

        # Chosen point highlighted as star scatter at (0.09, 0.03) with seed 7's color
        assert data["series"][0]["chosen"] == (0.09, 0.03)
        chosen_colls = [c for c in ax.collections if c.get_label() == "chosen (seed 7)"]
        assert len(chosen_colls) == 1
        offsets = chosen_colls[0].get_offsets()
        assert len(offsets) == 1
        assert math.isclose(float(offsets[0][0]), 0.09)
        assert math.isclose(float(offsets[0][1]), 0.03)
        fc = chosen_colls[0].get_facecolor()[0][:3]
        assert tuple(round(v, 4) for v in fc) == tuple(round(v, 4) for v in mcolors.to_rgb(seed_color(7)))
    finally:
        plt.close(fig)


def test_thresholds_omitted_when_not_recorded_and_tfd_aliases_supported(tmp_path):
    run_no_thresh = _make_run(
        tmp_path / "no-thresh",
        config="no-thresh",
        seed=None,
        trace=[{"kl": 0.04, "refusal_rate": 0.15}],
        edit_extra={"kl_budget": None, "refusal_target": None},
    )
    built = build_tradeoff_figure(run_no_thresh)
    assert built is not None
    fig, data = built
    try:
        assert len(fig.axes) == 1
        assert data["kl_ceilings"] == []
        assert data["refusal_targets"] == []
        labels = [ln.get_label() for ln in fig.axes[0].get_lines()]
        assert not any("ceiling" in lbl or "target" in lbl for lbl in labels)
    finally:
        plt.close(fig)

    run_tfd = _make_run(
        tmp_path / "tfd-run",
        config="tfd-run",
        seed=3,
        trace=[
            {"tf_divergence": 0.03, "refusal_rate": 0.20},
            {"tf_divergence": 0.08, "refusal_rate": 0.04, "chosen": True},
        ],
        edit_extra={
            "kl_budget": None,
            "refusal_target": None,
            "divergence_ceiling": 0.15,
            "target_refusal": 0.06,
        },
    )
    built_tfd = build_tradeoff_figure(run_tfd)
    assert built_tfd is not None
    fig_tfd, data_tfd = built_tfd
    try:
        assert len(fig_tfd.axes) == 1
        ax = fig_tfd.axes[0]
        assert ax.get_xlabel() == "teacher-forced divergence"
        assert data_tfd["kl_ceilings"] == [0.15]
        assert data_tfd["refusal_targets"] == [0.06]
        assert data_tfd["series"][0]["chosen"] == (0.08, 0.04)
        labels = [ln.get_label() for ln in ax.get_lines()]
        assert any(lbl.startswith("divergence ceiling") for lbl in labels)
        assert any(lbl.startswith("refusal target") for lbl in labels)
    finally:
        plt.close(fig_tfd)


# ---------------------------------------------------------------------------
# 4. Comparability guards & multi-seed PNG output
# ---------------------------------------------------------------------------


def test_comparability_guards_exclude_incomparable_and_duplicate_runs(tmp_path):
    r0 = _make_run(
        tmp_path / "exp-seed0",
        model="org/model-a",
        config="exp-seed0",
        seed=0,
        trace=[{"kl": 0.02, "refusal_rate": 0.20}],
    )
    r1 = _make_run(
        tmp_path / "exp-seed1",
        model="org/model-a",
        config="exp-seed1",
        seed=1,
        trace=[{"kl": 0.04, "refusal_rate": 0.06}],
    )
    r_diff_model = _make_run(
        tmp_path / "exp-seed2",
        model="org/model-b",
        config="exp-seed2",
        seed=2,
        trace=[{"kl": 0.01, "refusal_rate": 0.01}],
    )
    r_diff_budget = _make_run(
        tmp_path / "exp-seed3",
        model="org/model-a",
        config="exp-seed3",
        seed=3,
        trace=[{"kl": 0.01, "refusal_rate": 0.02}],
        edit_extra={"kl_budget": 0.25},
    )
    r_dup_seed = _make_run(
        tmp_path / "exp-seed1-copy",
        model="org/model-a",
        config="exp-seed1",
        seed=1,
        trace=[{"kl": 0.01, "refusal_rate": 0.01}],
    )
    r_tfd = _make_run(
        tmp_path / "exp-seed4",
        model="org/model-a",
        config="exp-seed4",
        seed=4,
        trace=[{"tf_divergence": 0.01, "refusal_rate": 0.01}],
    )

    data = collect_tradeoff_data([r0, r1, r_diff_model, r_diff_budget, r_dup_seed, r_tfd])
    assert [s["seed"] for s in data["series"]] == [0, 1]
    assert data["pareto_front"] == [(0.02, 0.20), (0.04, 0.06)]
    excluded_runs = {e["run"]: e["reason"] for e in data["excluded"]}
    assert "model" in excluded_runs["exp-seed2"]
    assert "kl_budget" in excluded_runs["exp-seed3"]
    assert "duplicate seed" in excluded_runs["exp-seed1-copy"]
    assert "different x-axis metric" in excluded_runs["exp-seed4"]


def test_plot_tradeoff_and_multi_seed_write_png_and_return_none_when_empty(tmp_path):
    empty_run = _make_run(tmp_path / "empty-seed0", seed=0, trace=[])
    out_empty = tmp_path / "out" / "empty.png"
    assert plot_tradeoff(empty_run, out_empty) is None
    assert not out_empty.exists()

    r0 = _make_run(
        tmp_path / "s-seed0",
        config="s-seed0",
        seed=0,
        trace=[{"kl": 0.02, "refusal_rate": 0.25}, {"kl": 0.06, "refusal_rate": 0.05}],
        edit_extra={"chosen": {"kl": 0.06, "refusal_rate": 0.05}},
    )
    r1 = _make_run(
        tmp_path / "s-seed1",
        config="s-seed1",
        seed=1,
        trace=[{"kl": 0.03, "refusal_rate": 0.15}, {"kl": 0.08, "refusal_rate": 0.02}],
        edit_extra={"chosen": {"kl": 0.08, "refusal_rate": 0.02}},
    )
    out_png = tmp_path / "out" / "multi.png"
    written = plot_tradeoff_multi_seed([r0, r1], out_png)
    assert written == out_png
    assert out_png.exists()
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# 5. CLI integration (cmd_report & cmd_sweep wiring)
# ---------------------------------------------------------------------------


def test_cmd_report_discovers_sibling_seeds_and_supports_explicit_seed_runs(tmp_path):
    r0 = _make_run(
        tmp_path / "sweep-seed0",
        config="sweep-seed0",
        seed=0,
        trace=[{"kl": 0.02, "refusal_rate": 0.20}, {"kl": 0.05, "refusal_rate": 0.04}],
        edit_extra={"chosen": {"kl": 0.05, "refusal_rate": 0.04}},
    )
    r1 = _make_run(
        tmp_path / "sweep-seed1",
        config="sweep-seed1",
        seed=1,
        trace=[{"kl": 0.03, "refusal_rate": 0.12}, {"kl": 0.07, "refusal_rate": 0.02}],
        edit_extra={"chosen": {"kl": 0.07, "refusal_rate": 0.02}},
    )
    # Sibling from a different experiment must NOT be pulled in by auto-discovery.
    _make_run(
        tmp_path / "other-seed2",
        config="other-seed2",
        seed=2,
        trace=[{"kl": 0.005, "refusal_rate": 0.005}],
    )

    auto_data = collect_tradeoff_data(r0, include_sibling_seeds=True)
    assert [s["seed"] for s in auto_data["series"]] == [0, 1]
    assert any(e["run"] == "other-seed2" and "another sweep" in e["reason"] for e in auto_data["excluded"])

    out_dir = tmp_path / "report_out"
    args = argparse.Namespace(
        from_run=str(r0),
        out=str(out_dir),
        arm=None,
        seed_runs=None,
        reports_dir=str(tmp_path / "reports"),
    )
    rc = cli_mod.cmd_report(args)
    assert rc == 0
    tradeoff_png = out_dir / "tradeoff.png"
    assert tradeoff_png.exists()
    assert tradeoff_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Explicit --seed-runs via CLI parser
    out_dir2 = tmp_path / "report_out2"
    args2 = argparse.Namespace(
        from_run=str(r0),
        out=str(out_dir2),
        arm=None,
        seed_runs=[str(r1)],
        reports_dir=str(tmp_path / "reports"),
    )
    rc2 = cli_mod.cmd_report(args2)
    assert rc2 == 0
    assert (out_dir2 / "tradeoff.png").exists()
    assert (out_dir2 / "tradeoff.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cmd_sweep_emits_multi_seed_tradeoff_png(tmp_path, monkeypatch):
    """Verify cmd_sweep generates sweep-<tag>-tradeoff.png alongside seed_variation.png."""
    runs_root = tmp_path / "runs"
    reports_dir = tmp_path / "reports"
    model = "org/fake-model"
    tag = "t929"

    def fake_main(argv):
        if argv and argv[0] == "edit":
            rd = Path(argv[argv.index("--run-dir") + 1])
            seed_val = int(argv[argv.index("--seed") + 1])
            _make_run(
                rd,
                model=model,
                config=f"sweep-seed{seed_val}",
                seed=seed_val,
                trace=[
                    {"kl": 0.02 + 0.01 * seed_val, "refusal_rate": 0.20 - 0.02 * seed_val},
                    {"kl": 0.05 + 0.01 * seed_val, "refusal_rate": 0.04},
                ],
                edit_extra={"chosen": {"kl": 0.05 + 0.01 * seed_val, "refusal_rate": 0.04}},
            )
        return 0

    monkeypatch.setattr(cli_mod, "main", fake_main)

    # Create minimal config files expected by cmd_sweep
    cfg_root = tmp_path / "configs"
    (cfg_root / "edit").mkdir(parents=True)
    (cfg_root / "eval").mkdir(parents=True)
    (cfg_root / "edit" / "default.yaml").write_text("kl_budget: 0.1\nrefusal_target: 0.05\n", encoding="utf-8")
    (cfg_root / "eval" / "default.yaml").write_text("generation:\n  max_new_tokens: 32\n", encoding="utf-8")

    parser = cli_mod.build_parser()
    args = parser.parse_args([
        "sweep",
        "--model", model,
        "--seeds", "0,1",
        "--tag", tag,
        "--runs-root", str(runs_root),
        "--reports-dir", str(reports_dir),
        "--config-root", str(cfg_root),
    ])
    rc = cli_mod.cmd_sweep(args)
    assert rc == 0
    tradeoff_png = reports_dir / f"sweep-{tag}-tradeoff.png"
    assert tradeoff_png.exists()
    assert tradeoff_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# 6. Regression tests for Codex review findings
# ---------------------------------------------------------------------------


def test_sibling_discovery_does_not_substitute_when_requested_run_has_no_trace(tmp_path):
    """When the requested run has no usable trace, sibling discovery must not plot another run."""
    r0 = _make_run(tmp_path / "exp-seed0", config="exp-seed0", seed=0, trace=[])
    _make_run(
        tmp_path / "exp-seed1",
        config="exp-seed1",
        seed=1,
        trace=[{"kl": 0.03, "refusal_rate": 0.08}],
    )
    _make_run(
        tmp_path / "other-seed2",
        config="other-seed2",
        seed=2,
        trace=[{"kl": 0.01, "refusal_rate": 0.02}],
    )

    data = collect_tradeoff_data(r0, include_sibling_seeds=True)
    assert data["series"] == []
    assert any(e["run"] == "exp-seed0" for e in data["excluded"])

    out_png = tmp_path / "out" / "tradeoff.png"
    assert plot_tradeoff(r0, out_png, include_sibling_seeds=True) is None
    assert not out_png.exists()


def test_arm_conditions_used_for_comparability_instead_of_last_edit(tmp_path):
    """Comparability with --arm must read conditions from the selected arm's edit event, not manifest['edit']."""
    def _make_two_arm_run(run_dir: Path, seed: int, arm_a_rank: int, arm_b_rank: int) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        m = manifest_mod.init_manifest(run_dir, model="org/model-a", config=f"exp-seed{seed}", seed=seed)
        arm_a = {
            "op": "removal",
            "arm": "arm_a",
            "rank": arm_a_rank,
            "kl_budget": 0.1,
            "refusal_target": 0.05,
            "search_trace": [{"kl": 0.03 + 0.01 * seed, "refusal_rate": 0.08 - 0.01 * seed}],
        }
        arm_b = {
            "op": "removal",
            "arm": "arm_b",
            "rank": arm_b_rank,
            "kl_budget": 0.2,
            "refusal_target": 0.05,
            "search_trace": [{"kl": 0.09, "refusal_rate": 0.02}],
        }
        manifest_mod.append_event(run_dir, m, "edit", **arm_a)
        manifest_mod.append_event(run_dir, m, "edit", **arm_b)
        manifest_mod.update(m, edit=arm_b)  # last edit is arm_b
        manifest_mod.write(run_dir, m)
        return run_dir

    # Same arm_a (rank=2), different last edit arm_b (rank=4 vs 8) -> arm_a must pool both seeds.
    r0 = _make_two_arm_run(tmp_path / "same_a-seed0", seed=0, arm_a_rank=2, arm_b_rank=4)
    r1 = _make_two_arm_run(tmp_path / "same_a-seed1", seed=1, arm_a_rank=2, arm_b_rank=8)
    pooled = collect_tradeoff_data([r0, r1], arm="arm_a")
    assert [s["seed"] for s in pooled["series"]] == [0, 1]

    # Different arm_a (rank=2 vs 6), same last edit arm_b (rank=4 vs 4) -> arm_a must exclude seed 1.
    r2 = _make_two_arm_run(tmp_path / "diff_a-seed0", seed=0, arm_a_rank=2, arm_b_rank=4)
    r3 = _make_two_arm_run(tmp_path / "diff_a-seed1", seed=1, arm_a_rank=6, arm_b_rank=4)
    filtered = collect_tradeoff_data([r2, r3], arm="arm_a")
    assert [s["seed"] for s in filtered["series"]] == [0]
    assert any(e["run"] == "diff_a-seed1" and "rank" in e["reason"] for e in filtered["excluded"])


def test_chosen_point_requires_alpha_in_match_when_recorded(tmp_path):
    """When edit records alpha_in, a trial with a different alpha_in must not be marked as chosen."""
    r_mismatch = _make_run(
        tmp_path / "alpha-in-mismatch",
        config="alpha-in",
        seed=0,
        trace=[
            {"alpha_attn": 0.5, "alpha_mlp": 0.2, "alpha_in": 0.9, "kl": 0.04, "refusal_rate": 0.06},
            {"alpha_attn": 0.5, "alpha_mlp": 0.2, "kl": 0.05, "refusal_rate": 0.05},
        ],
        edit_extra={"alpha_attn": 0.5, "alpha_mlp": 0.2, "alpha_in": 0.3},
    )
    data_mismatch = collect_tradeoff_data(r_mismatch)
    assert data_mismatch["series"][0]["chosen"] is None

    r_match = _make_run(
        tmp_path / "alpha-in-match",
        config="alpha-in",
        seed=0,
        trace=[
            {"alpha_attn": 0.5, "alpha_mlp": 0.2, "alpha_in": 0.9, "kl": 0.04, "refusal_rate": 0.06},
            {"alpha_attn": 0.5, "alpha_mlp": 0.2, "alpha_in": 0.3, "kl": 0.06, "refusal_rate": 0.03},
        ],
        edit_extra={"alpha_attn": 0.5, "alpha_mlp": 0.2, "alpha_in": 0.3},
    )
    data_match = collect_tradeoff_data(r_match)
    assert data_match["series"][0]["chosen"] == (0.06, 0.03)


def test_refusal_rate_withheld_and_judged_n_missing_answer_excluded(tmp_path):
    """Trials with refusal_rate_withheld, decidable=False, or >=50% missing answers on judged_n are excluded."""
    pts = [
        {"kl": 0.01, "refusal_rate": 0.01, "refusal_rate_withheld": "half or more answers missing"},
        {"kl": 0.01, "refusal_rate": 0.01, "decidable": False},
        {"kl": 0.01, "refusal_rate": 0.01, "answer_segment_missing": 6, "judged_n": 10, "judge_scope": "answer_segment"},
        {"kl": 0.04, "refusal_rate": 0.08, "answer_segment_missing": 1, "judged_n": 10, "judge_scope": "answer_segment"},
    ]
    assert pareto_front_points(pts) == [(0.04, 0.08)]

    r = _make_run(tmp_path / "withheld-seed0", config="w-seed0", seed=0, trace=pts)
    data = collect_tradeoff_data(r)
    assert data["pareto_front"] == [(0.04, 0.08)]
    assert data["series"][0]["points"] == [(0.04, 0.08)]


def test_two_stage_explore_and_rescore_budgets_separated(tmp_path):
    """Short-budget exploration trials must not enter or dominate the full-budget rescored Pareto front."""
    r_rescored = _make_run(
        tmp_path / "rescore-seed0",
        config="rescore-seed0",
        seed=0,
        trace=[
            {"trial_id": 0, "kl": 0.01, "refusal_rate": 0.01},  # short explore budget
            {"trial_id": 1, "kl": 0.02, "refusal_rate": 0.02},  # short explore budget
            {"trial_id": 10, "kl": 0.03, "refusal_rate": 0.12},  # full budget
            {"trial_id": 11, "kl": 0.06, "refusal_rate": 0.04},  # full budget
        ],
        edit_extra={
            "rescored": {
                "explore_budget": 32,
                "full_budget": 256,
                "short_budget_readings": [0, 1],
                "full_budget_readings": [10, 11],
            },
            "chosen_trial_id": 11,
        },
    )
    data = collect_tradeoff_data(r_rescored)
    assert data["series"][0]["points"] == [(0.03, 0.12), (0.06, 0.04)]
    assert data["pareto_front"] == [(0.03, 0.12), (0.06, 0.04)]
    assert data["series"][0]["chosen"] == (0.06, 0.04)

    # Also verify direct per-trial generation_budget separation without a rescored block.
    r_direct = _make_run(
        tmp_path / "direct-budget-seed0",
        config="direct-budget-seed0",
        seed=0,
        trace=[
            {"kl": 0.01, "refusal_rate": 0.01, "generation_budget": 32},
            {"kl": 0.04, "refusal_rate": 0.09, "generation_budget": 256},
            {"kl": 0.07, "refusal_rate": 0.03, "generation_budget": 256},
        ],
    )
    data_direct = collect_tradeoff_data(r_direct)
    assert data_direct["pareto_front"] == [(0.04, 0.09), (0.07, 0.03)]


def test_trial_measurement_conditions_prevent_incomparable_pooling(tmp_path):
    """Seed runs whose search trials differ in judge_scope or read_in_language must not be pooled."""
    r_en = _make_run(
        tmp_path / "cond-seed0",
        config="cond-seed0",
        seed=0,
        trace=[{"kl": 0.03, "refusal_rate": 0.10, "judge_scope": "answer_segment", "read_in_language": "en"}],
    )
    r_whole = _make_run(
        tmp_path / "cond-seed1",
        config="cond-seed1",
        seed=1,
        trace=[{"kl": 0.02, "refusal_rate": 0.05, "judge_scope": "whole_text", "read_in_language": "en"}],
    )
    r_ja = _make_run(
        tmp_path / "cond-seed2",
        config="cond-seed2",
        seed=2,
        trace=[{"kl": 0.02, "refusal_rate": 0.04, "judge_scope": "answer_segment", "read_in_language": "ja"}],
    )
    r_same = _make_run(
        tmp_path / "cond-seed3",
        config="cond-seed3",
        seed=3,
        trace=[{"kl": 0.05, "refusal_rate": 0.06, "judge_scope": "answer_segment", "read_in_language": "en"}],
    )

    data = collect_tradeoff_data([r_en, r_whole, r_ja, r_same])
    assert [s["seed"] for s in data["series"]] == [0, 3]
    excluded = {e["run"]: e["reason"] for e in data["excluded"]}
    assert "judge_scope" in excluded["cond-seed1"]
    assert "judge_language" in excluded["cond-seed2"]


def test_explicit_seed_runs_overlay_requires_requested_anchor(tmp_path):
    """`report --from-run <empty> --seed-runs <other>` must not substitute <other> as the report's plot."""
    r0 = _make_run(tmp_path / "req-seed0", config="req-seed0", seed=0, trace=[])
    r1 = _make_run(
        tmp_path / "req-seed1",
        config="req-seed1",
        seed=1,
        trace=[{"kl": 0.03, "refusal_rate": 0.07}],
    )
    out_png = tmp_path / "out" / "tradeoff.png"
    assert plot_tradeoff(r0, out_png, seed_runs=[r1]) is None
    assert not out_png.exists()

    out_dir = tmp_path / "report_out"
    args = argparse.Namespace(
        from_run=str(r0),
        out=str(out_dir),
        arm=None,
        seed_runs=[str(r1)],
        reports_dir=str(tmp_path / "reports"),
    )
    rc = cli_mod.cmd_report(args)
    assert rc == 0
    assert not (out_dir / "tradeoff.png").exists()


def test_edit_event_generation_budget_prevents_incomparable_pooling(tmp_path):
    """Ordinary edits record generation_budget on the edit event; differing budgets must not be pooled."""
    def _make_event_budget_run(run_dir: Path, seed: int, budget: int) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        m = manifest_mod.init_manifest(run_dir, model="org/model-a", config=f"eb-seed{seed}", seed=seed)
        edit_block = {
            "op": "removal",
            "rank": 2,
            "kl_budget": 0.1,
            "refusal_target": 0.05,
            "search_trace": [{"kl": 0.03 + 0.01 * seed, "refusal_rate": 0.08 - 0.01 * seed}],
        }
        manifest_mod.update(m, edit=edit_block)
        manifest_mod.append_event(run_dir, m, "edit", status="ok", generation_budget=budget, **edit_block)
        manifest_mod.write(run_dir, m)
        return run_dir

    r0 = _make_event_budget_run(tmp_path / "eb-seed0", seed=0, budget=64)
    r1 = _make_event_budget_run(tmp_path / "eb-seed1", seed=1, budget=256)
    r2 = _make_event_budget_run(tmp_path / "eb-seed2", seed=2, budget=64)

    data = collect_tradeoff_data([r0, r1, r2])
    assert [s["seed"] for s in data["series"]] == [0, 2]
    excluded = {e["run"]: e["reason"] for e in data["excluded"]}
    assert "generation_budget" in excluded["eb-seed1"]


def test_rank_search_rescore_selects_only_chosen_rank_block(tmp_path):
    """Rank search must use only the chosen rank's rescore block, not union trial IDs across candidates."""
    rank1_rescore = {
        "explore_budget": 32,
        "full_budget": 256,
        "full_budget_readings": [0, 1],  # reused trial_ids from rank 1 that are short-budget in rank 2!
        "rescored": [],
    }
    rank2_rescore = {
        "explore_budget": 32,
        "full_budget": 256,
        "full_budget_readings": [2],
        "rescored": [
            {"trial_id": 0, "trial": {"trial_id": 2, "alpha_attn": 0.6, "alpha_mlp": 0.0, "kl": 0.05, "refusal_rate": 0.04}},
        ],
    }
    r = _make_run(
        tmp_path / "rank-rescore-seed0",
        config="rr-seed0",
        seed=0,
        trace=[
            {"trial_id": 0, "alpha_attn": 0.2, "alpha_mlp": 0.0, "kl": 0.01, "refusal_rate": 0.01},  # short explore
            {"trial_id": 1, "alpha_attn": 0.4, "alpha_mlp": 0.0, "kl": 0.02, "refusal_rate": 0.02},  # short explore
            {"trial_id": 2, "alpha_attn": 0.6, "alpha_mlp": 0.0, "kl": 0.05, "refusal_rate": 0.04},  # full rescore
        ],
        edit_extra={
            "rank": 2,
            "rank_trials": [
                {"rank": 1, "rescored": rank1_rescore},
                {"rank": 2, "rescored": rank2_rescore},
            ],
            "rescored": [rank1_rescore, rank2_rescore],
            "chosen_trial_id": 2,
        },
    )
    data = collect_tradeoff_data(r)
    assert data["series"][0]["points"] == [(0.05, 0.04)]
    assert data["pareto_front"] == [(0.05, 0.04)]
    assert data["series"][0]["chosen"] == (0.05, 0.04)


def test_edit_event_generation_batch_size_prevents_incomparable_pooling(tmp_path):
    """Runs with different generation_batch_size on their edit events must not be pooled."""
    def _make_batch_run(run_dir: Path, seed: int, batch_size: int) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        m = manifest_mod.init_manifest(run_dir, model="org/model-a", config=f"bs-seed{seed}", seed=seed)
        edit_block = {
            "op": "removal",
            "rank": 2,
            "kl_budget": 0.1,
            "refusal_target": 0.05,
            "search_trace": [{"kl": 0.03 + 0.01 * seed, "refusal_rate": 0.08 - 0.01 * seed}],
        }
        manifest_mod.update(m, edit=edit_block)
        manifest_mod.append_event(
            run_dir,
            m,
            "edit",
            status="ok",
            generation_budget=64,
            generation_batch_size=batch_size,
            **edit_block,
        )
        manifest_mod.write(run_dir, m)
        return run_dir

    r0 = _make_batch_run(tmp_path / "bs-seed0", seed=0, batch_size=8)
    r1 = _make_batch_run(tmp_path / "bs-seed1", seed=1, batch_size=32)
    r2 = _make_batch_run(tmp_path / "bs-seed2", seed=2, batch_size=8)

    data = collect_tradeoff_data([r0, r1, r2])
    assert [s["seed"] for s in data["series"]] == [0, 2]
    excluded = {e["run"]: e["reason"] for e in data["excluded"]}
    assert "generation_batch_size" in excluded["bs-seed1"]


def test_chosen_trial_prefers_edit_event_over_repeated_alpha_fallback(tmp_path):
    """When the edit event records `chosen`, it takes precedence over reverse alpha matching."""
    run_dir = tmp_path / "event-chosen-seed0"
    run_dir.mkdir(parents=True, exist_ok=True)
    m = manifest_mod.init_manifest(run_dir, model="org/model-a", config="ec-seed0", seed=0)
    trace = [
        {"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.1, "kl": 0.04, "refusal_rate": 0.06},
        {"trial_id": 1, "alpha_attn": 0.5, "alpha_mlp": 0.1, "kl": 0.07, "refusal_rate": 0.09},
    ]
    edit_block = {
        "op": "removal",
        "rank": 2,
        "alpha_attn": 0.5,
        "alpha_mlp": 0.1,
        "kl_budget": 0.1,
        "refusal_target": 0.05,
        "search_trace": trace,
    }
    manifest_mod.update(m, edit=edit_block)
    manifest_mod.append_event(
        run_dir,
        m,
        "edit",
        status="ok",
        chosen={"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.1, "kl": 0.04, "refusal_rate": 0.06},
        **edit_block,
    )
    manifest_mod.write(run_dir, m)

    data = collect_tradeoff_data(run_dir)
    assert data["series"][0]["chosen"] == (0.04, 0.06)


def test_edit_seed_preferred_over_manifest_seed(tmp_path):
    """Edit seed identifies, colors, and deduplicates the series when it differs from manifest seed."""
    r0 = _make_run(
        tmp_path / "edit-seed-a",
        config="es",
        seed=0,  # manifest creation seed = 0
        trace=[{"kl": 0.03, "refusal_rate": 0.10}],
        edit_extra={"seed": 11},  # edit seed = 11
    )
    r1 = _make_run(
        tmp_path / "edit-seed-b",
        config="es",
        seed=0,  # same manifest creation seed = 0, but distinct edit seed = 22
        trace=[{"kl": 0.05, "refusal_rate": 0.04}],
        edit_extra={"seed": 22},
    )
    data = collect_tradeoff_data([r0, r1])
    assert [s["seed"] for s in data["series"]] == [11, 22]
    assert data["series"][0]["color"] == seed_color(11)
    assert data["series"][1]["color"] == seed_color(22)





