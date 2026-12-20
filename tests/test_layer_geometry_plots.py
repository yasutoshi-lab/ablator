"""Deterministic CPU (Agg) tests for Issue #930: per-layer direction norm,
adjacent-layer cosine similarity, and layer-by-layer cosine similarity matrix plots.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch


def _capture_figures(monkeypatch):
    """Intercept matplotlib Figure.savefig to record Figure objects while still writing PNGs."""
    from matplotlib.figure import Figure

    captured: list[Figure] = []
    real_savefig = Figure.savefig

    def _spy(self, fname, *args, **kwargs):
        captured.append(self)
        return real_savefig(self, fname, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", _spy)
    return captured


def _is_png(path: Path) -> bool:
    return path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_load_layer_geometry_full_record(tmp_path):
    from ablator.report import load_layer_geometry

    run_dir = tmp_path / "run"
    (run_dir / "direction").mkdir(parents=True)
    cos_mat = [
        [1.0, 0.2, -0.1, 0.0],
        [0.2, 1.0, 0.85, 0.5],
        [-0.1, 0.85, 1.0, 0.9],
        [0.0, 0.5, 0.9, 1.0],
    ]
    geometry = {
        "num_layers": 3,
        "direction_layer_used": 1,
        "direction_row_index": 2,
        "per_layer_norms": [0.4, 1.2, 2.8, 2.1],
        "per_layer_norms_read_as": "the norm of mean(harmful) - mean(harmless) per layer, before normalization",
        "cosine_adjacent": [0.2, 0.85, 0.9],
        "cosine_similarity_matrix": cos_mat,
        "cosine_layer_indices": [0, 1, 2, 3],
        "layer_selection": [{"layer": 0}, {"layer": 1}, {"layer": 2}],
        "layer_selection_decision": {"layer": 1},
    }
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")

    data = load_layer_geometry(run_dir)
    assert data["per_layer_norms"] == [0.4, 1.2, 2.8, 2.1]
    assert data["norm_layer_indices"] == [-1, 0, 1, 2]
    assert data["cosine_adjacent"] == [0.2, 0.85, 0.9]
    assert data["cosine_similarity_matrix"] == cos_mat
    assert data["cosine_layer_indices"] == [-1, 0, 1, 2]
    assert data["selected_layer"] == 1
    assert data["selected_layer_label"] == "selected layer 1"
    assert data["candidate_layers"] == [0, 1, 2]


def test_load_layer_geometry_derives_adjacent_from_matrix_and_default_layer(tmp_path):
    from ablator import manifest as manifest_mod
    from ablator.report import load_layer_geometry

    run_dir = tmp_path / "run"
    (run_dir / "direction").mkdir(parents=True)
    m = manifest_mod.init_manifest(run_dir, model="test/legacy-model", config="default", seed=0)
    manifest_mod.append_event(run_dir, m, "extract", num_layers=4)

    # Older run: cosine_similarity_matrix present, cosine_adjacent omitted, direction_layer_used=None.
    cos_mat = [
        [1.0, 0.1, 0.0, 0.0, 0.0],
        [0.1, 1.0, 0.7, 0.4, 0.2],
        [0.0, 0.7, 1.0, 0.8, 0.5],
        [0.0, 0.4, 0.8, 1.0, 0.9],
        [0.0, 0.2, 0.5, 0.9, 1.0],
    ]
    geometry = {
        "direction_layer_used": None,
        "per_layer_norms": [0.1, 1.0, 2.0, 3.0, 2.5],
        "per_layer_norms_read_as": "the norm of mean(harmful) - mean(harmless) per layer, before normalization",
        "cosine_similarity_matrix": cos_mat,
    }
    (run_dir / "direction" / "geometry.json").write_text(json.dumps(geometry), encoding="utf-8")

    data = load_layer_geometry(run_dir)
    assert data["cosine_adjacent"] == pytest.approx([0.1, 0.7, 0.8, 0.9])
    assert data["norm_layer_indices"] == [-1, 0, 1, 2, 3]
    assert data["cosine_layer_indices"] == [-1, 0, 1, 2, 3]
    # Default fallback layer for num_layers=4 is int(4 * 0.6) = 2 (true transformer layer 2).
    assert data["selected_layer"] == 2
    assert data["selected_layer_label"] == "default read layer 2"
    assert data["model"] == "test/legacy-model"


def test_load_layer_geometry_fallback_from_per_layer_stack_safetensors(tmp_path):
    from safetensors.torch import save_file
    from ablator.report import load_layer_geometry

    run_dir = tmp_path / "run"
    (run_dir / "direction").mkdir(parents=True)
    # 3 unit-normalized per-layer directions (stored directions are normalized, so their norms
    # must NOT be substituted for pre-normalization `per_layer_norms`).
    stack = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    save_file({"direction": stack}, str(run_dir / "direction" / "direction.safetensors"))
    (run_dir / "direction" / "geometry.json").write_text(
        json.dumps({"stored_as": "per_layer_stack", "direction_layer_used": 1, "num_layers": 3}),
        encoding="utf-8",
    )

    data = load_layer_geometry(run_dir)
    assert data["per_layer_norms"] is None
    assert data["cosine_adjacent"] == pytest.approx([0.0, 1.0], abs=1e-5)
    mat = data["cosine_similarity_matrix"]
    assert mat is not None and len(mat) == 3
    assert mat[0][1] == pytest.approx(0.0, abs=1e-5)
    assert mat[1][2] == pytest.approx(1.0, abs=1e-5)
    # 3 rows with num_layers=3 -> no embedding row, so selected_layer == 1.
    assert data["selected_layer"] == 1


def test_load_layer_geometry_does_not_misread_rank_basis_as_per_layer_stack(tmp_path):
    from safetensors.torch import save_file
    from ablator.report import load_layer_geometry

    run_dir = tmp_path / "run"
    (run_dir / "direction").mkdir(parents=True)
    basis = torch.eye(4, dtype=torch.float32)
    save_file({"direction": basis}, str(run_dir / "direction" / "direction.safetensors"))
    (run_dir / "direction" / "geometry.json").write_text(
        json.dumps({"rank": 4, "direction_layer_used": 2}),
        encoding="utf-8",
    )

    data = load_layer_geometry(run_dir)
    assert data["per_layer_norms"] is None
    assert data["cosine_adjacent"] is None
    assert data["cosine_similarity_matrix"] is None


def test_load_layer_geometry_handles_missing_corrupt_and_nonfinite(tmp_path):
    from ablator.report import load_layer_geometry, plot_layer_geometry

    # Missing directory contents.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    plots = plot_layer_geometry(empty_dir, tmp_path / "out_empty")
    assert plots == {
        "layer_direction_norms": None,
        "adjacent_layer_cosine": None,
        "cosine_similarity_matrix": None,
    }

    # Corrupt JSON.
    corrupt_dir = tmp_path / "corrupt"
    (corrupt_dir / "direction").mkdir(parents=True)
    (corrupt_dir / "direction" / "geometry.json").write_text("{not valid json", encoding="utf-8")
    data = load_layer_geometry(corrupt_dir)
    assert data["per_layer_norms"] is None

    # Non-finite values & non-square matrix.
    bad_dir = tmp_path / "bad"
    (bad_dir / "direction").mkdir(parents=True)
    (bad_dir / "direction" / "geometry.json").write_text(
        json.dumps(
            {
                "per_layer_norms": [1.0, float("nan"), 2.0],
                "cosine_adjacent": [0.5, float("inf")],
                "cosine_similarity_matrix": [[1.0, 0.5], [0.5]],
            }
        ),
        encoding="utf-8",
    )
    bad_data = load_layer_geometry(bad_dir)
    assert bad_data["per_layer_norms"] is None
    assert bad_data["cosine_adjacent"] is None
    assert bad_data["cosine_similarity_matrix"] is None


def test_separate_norm_and_adjacent_cosine_figures_single_yaxis_and_selected_marker(tmp_path, monkeypatch):
    from ablator.report import plot_adjacent_layer_cosine, plot_layer_direction_norms

    captured = _capture_figures(monkeypatch)
    norms = [0.2, 1.5, 3.2, 2.7, 1.9]
    adj = [0.15, 0.82, 0.91, 0.64]
    norm_out = tmp_path / "layer_direction_norms.png"
    adj_out = tmp_path / "adjacent_layer_cosine.png"

    p1 = plot_layer_direction_norms(
        norms,
        norm_out,
        layer_indices=[-1, 0, 1, 2, 3],
        selected_layer=1,
        selected_label="selected layer 1",
        candidate_layers=[0, 1, 2],
    )
    p2 = plot_adjacent_layer_cosine(
        adj,
        adj_out,
        layer_indices=[-1, 0, 1, 2, 3],
        selected_layer=1,
        selected_label="selected layer 1",
        candidate_layers=[0, 1, 2],
    )

    assert p1 == norm_out and _is_png(norm_out)
    assert p2 == adj_out and _is_png(adj_out)
    assert norm_out != adj_out
    assert len(captured) == 2

    fig_norm, fig_adj = captured
    # Strictly single y-axis per figure (no twinx()).
    assert len(fig_norm.axes) == 1
    assert len(fig_adj.axes) == 1

    ax_norm = fig_norm.axes[0]
    assert "layer" in ax_norm.get_xlabel().lower()
    assert "baseline mean separation" in ax_norm.get_ylabel().lower()
    assert [t.get_text() for t in ax_norm.get_xticklabels()] == ["emb", "0", "1", "2", "3"]
    # Selected layer vertical marker & legend present.
    norm_labels = [t.get_text() for t in ax_norm.get_legend().get_texts()]
    assert any("selected layer 1" in lbl for lbl in norm_labels)
    assert any("candidate layers" in lbl for lbl in norm_labels)

    ax_adj = fig_adj.axes[0]
    assert "layer" in ax_adj.get_xlabel().lower()
    assert "cosine" in ax_adj.get_ylabel().lower()
    assert [t.get_text() for t in ax_adj.get_xticklabels()] == ["emb", "0", "1", "2"]
    ymin, ymax = ax_adj.get_ylim()
    assert ymin <= -1.0 and ymax >= 1.0
    adj_labels = [t.get_text() for t in ax_adj.get_legend().get_texts()]
    assert any("selected layer 1" in lbl for lbl in adj_labels)


def test_cosine_similarity_matrix_heatmap_bounds_symmetry_and_marker(tmp_path, monkeypatch):
    from ablator.report import plot_cosine_similarity_matrix

    captured = _capture_figures(monkeypatch)
    # Deliberately slightly asymmetric raw input to verify clean symmetrization & clamping.
    raw_mat = [
        [1.0, 0.30, -0.40, 0.10],
        [0.32, 1.0, 0.80, 0.60],
        [-0.40, 0.80, 1.0, 0.92],
        [0.10, 0.60, 0.92, 1.0],
    ]
    out = tmp_path / "cosine_similarity_matrix.png"
    p = plot_cosine_similarity_matrix(
        raw_mat,
        out,
        layer_indices=[-1, 0, 1, 2],
        selected_layer=1,
        selected_label="selected layer 1",
    )
    assert p == out and _is_png(out)
    assert len(captured) == 1

    fig = captured[0]
    # Main heatmap axes + colorbar axes.
    assert len(fig.axes) == 2
    ax = fig.axes[0]
    assert len(ax.images) == 1
    im = ax.images[0]
    assert im.get_clim() == (-1.0, 1.0)
    assert im.cmap.name == "RdBu_r"

    arr = im.get_array()
    assert arr.shape == (4, 4)
    for i in range(4):
        for j in range(4):
            assert -1.0 <= float(arr[i, j]) <= 1.0
            assert math.isclose(float(arr[i, j]), float(arr[j, i]), abs_tol=1e-9)

    tick_texts = [t.get_text() for t in ax.get_xticklabels()]
    assert tick_texts == ["emb", "0", "1", "2"]
    legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("selected layer 1" in lbl for lbl in legend_texts)


def test_extract_persists_geometry_and_cmd_report_generates_all_three_figures(
    tiny_model_and_tokenizer, tmp_path
):
    from ablator import cli, manifest as manifest_mod
    from ablator.report import LAYER_GEOMETRY_PLOT_FILENAMES

    run_dir = tmp_path / "run"
    out_dir = tmp_path / "report_out"
    common = ["--model", str(tiny_model_and_tokenizer), "--run-dir", str(run_dir), "--device", "cpu"]
    assert cli.main(["provenance", *common]) == 0
    assert (
        cli.main(
            [
                "extract",
                "--b1-empty",
                "unfiltered",
                *common,
                "--n-contrast",
                "8",
                "--seed",
                "0",
                "--heldout-pool",
                "pool_seed40_en",
            ]
        )
        == 0
    )

    geo = json.loads((run_dir / "direction" / "geometry.json").read_text(encoding="utf-8"))
    norms = geo["per_layer_norms"]
    adj = geo["cosine_adjacent"]
    mat = geo["cosine_similarity_matrix"]
    indices = geo["cosine_layer_indices"]

    assert isinstance(norms, list) and len(norms) >= 2
    assert isinstance(adj, list) and len(adj) == len(norms) - 1
    assert isinstance(mat, list) and len(mat) == len(norms)
    assert indices == list(range(len(norms)))
    assert isinstance(geo["direction_row_index"], int)
    assert isinstance(geo["num_layers"], int) and geo["num_layers"] == len(norms) - 1

    # Symmetry, [-1, 1] range, and agreement with cosine_adjacent / cosine_adjacent_mean.
    for i in range(len(mat)):
        assert len(mat[i]) == len(mat)
        for j in range(len(mat)):
            assert -1.0 <= mat[i][j] <= 1.0
            assert math.isclose(mat[i][j], mat[j][i], abs_tol=1e-6)
    for i in range(len(adj)):
        assert math.isclose(adj[i], mat[i][i + 1], abs_tol=1e-6)
    assert math.isclose(sum(adj) / len(adj), geo["cosine_adjacent_mean"], abs_tol=1e-5)

    # cmd_report integration generates all three figures and references them in MODEL_CARD.md and manifest.
    assert cli.main(["report", "--from-run", str(run_dir), "--out", str(out_dir)]) == 0

    for fname in LAYER_GEOMETRY_PLOT_FILENAMES.values():
        assert _is_png(out_dir / fname), f"Expected PNG {fname} to be generated"

    card = (out_dir / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "## Layer geometry figures" in card
    for fname in LAYER_GEOMETRY_PLOT_FILENAMES.values():
        assert fname in card

    report_events = [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "report"]
    assert report_events
    assert report_events[-1]["details"]["geometry_plots"] == LAYER_GEOMETRY_PLOT_FILENAMES


def test_cmd_report_without_geometry_skips_layer_geometry_plots_cleanly(tmp_path):
    from ablator import cli, manifest as manifest_mod
    from ablator.report import LAYER_GEOMETRY_PLOT_FILENAMES

    run_dir = tmp_path / "run_no_geo"
    out_dir = tmp_path / "out_no_geo"
    manifest_mod.init_manifest(run_dir, model="test/model-no-geo", config="default", seed=0)

    assert cli.main(["report", "--from-run", str(run_dir), "--out", str(out_dir)]) == 0
    for fname in LAYER_GEOMETRY_PLOT_FILENAMES.values():
        assert not (out_dir / fname).exists()
    card = (out_dir / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "## Layer geometry figures" not in card
    report_events = [e for e in manifest_mod.load(run_dir)["events"] if e["event"] == "report"]
    assert "geometry_plots" not in report_events[-1]["details"]


def test_plot_layer_geometry_removes_stale_figures_when_reusing_out_dir(tmp_path):
    from ablator import cli, manifest as manifest_mod
    from ablator.report import LAYER_GEOMETRY_PLOT_FILENAMES

    out_dir = tmp_path / "shared_report_out"

    # First run has full geometry -> writes all 3 PNGs.
    run_full = tmp_path / "run_full"
    (run_full / "direction").mkdir(parents=True)
    manifest_mod.init_manifest(run_full, model="test/full", config="default", seed=0)
    (run_full / "direction" / "geometry.json").write_text(
        json.dumps(
            {
                "num_layers": 2,
                "direction_layer_used": 1,
                "direction_row_index": 2,
                "per_layer_norms": [0.5, 1.5, 2.5],
                "cosine_adjacent": [0.4, 0.8],
                "cosine_similarity_matrix": [
                    [1.0, 0.4, 0.2],
                    [0.4, 1.0, 0.8],
                    [0.2, 0.8, 1.0],
                ],
                "cosine_layer_indices": [0, 1, 2],
            }
        ),
        encoding="utf-8",
    )
    assert cli.main(["report", "--from-run", str(run_full), "--out", str(out_dir)]) == 0
    for fname in LAYER_GEOMETRY_PLOT_FILENAMES.values():
        assert _is_png(out_dir / fname)

    # Second run has only per_layer_norms -> must keep norms PNG and remove stale cosine PNGs.
    run_partial = tmp_path / "run_partial"
    (run_partial / "direction").mkdir(parents=True)
    manifest_mod.init_manifest(run_partial, model="test/partial", config="default", seed=0)
    (run_partial / "direction" / "geometry.json").write_text(
        json.dumps({"num_layers": 2, "per_layer_norms": [0.2, 1.1, 1.9]}),
        encoding="utf-8",
    )
    assert cli.main(["report", "--from-run", str(run_partial), "--out", str(out_dir)]) == 0
    assert _is_png(out_dir / LAYER_GEOMETRY_PLOT_FILENAMES["layer_direction_norms"])
    assert not (out_dir / LAYER_GEOMETRY_PLOT_FILENAMES["adjacent_layer_cosine"]).exists()
    assert not (out_dir / LAYER_GEOMETRY_PLOT_FILENAMES["cosine_similarity_matrix"]).exists()

    # Third run has no geometry at all -> must remove the remaining stale norms PNG.
    run_empty = tmp_path / "run_empty"
    manifest_mod.init_manifest(run_empty, model="test/empty", config="default", seed=0)
    assert cli.main(["report", "--from-run", str(run_empty), "--out", str(out_dir)]) == 0
    for fname in LAYER_GEOMETRY_PLOT_FILENAMES.values():
        assert not (out_dir / fname).exists()
