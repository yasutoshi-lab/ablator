"""Tests for per-category refusal directions, cosine geometry, global-vs-category comparison,
nested-basis rank comparison, and budget-exhausted separation (issue #937).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import cli, hub_card, report
from ablator.evaluate.category_refusal import (
    compare_global_vs_category_directions,
    evaluate_global_vs_category_refusal,
    evaluate_nested_rank_comparison,
    separate_budget_exhausted_refusals,
    summarize_by_category,
)
from ablator.extract.category_directions import (
    build_nested_subspace_bases,
    estimate_category_directions,
    load_category_directions,
    save_category_directions,
    verify_nested_bases,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_synthetic_category_activations(
    *,
    num_layers: int = 3,
    hidden: int = 16,
    counts: dict[str, int] | None = None,
    n_harmless: int = 40,
    noise_std: float = 0.05,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Create deterministic activations where categories point along known orthogonal/aligned axes."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    counts = counts or {"cyber": 36, "cbrn": 36, "fraud": 36, "rare_cat": 8}

    # Harmless centered near zero
    harmless = torch.randn((num_layers, n_harmless, hidden), generator=gen, dtype=torch.float32) * noise_std

    # Distinct unit signal vectors per category
    e0 = torch.zeros(hidden)
    e0[0] = 1.0
    e1 = torch.zeros(hidden)
    e1[1] = 1.0
    # fraud is 45 deg between e0 and e1
    e_diag = (e0 + e1) / math.sqrt(2.0)
    e2 = torch.zeros(hidden)
    e2[2] = 1.0

    cat_vecs = {
        "cyber": e0,
        "cbrn": e1,
        "fraud": e_diag,
        "rare_cat": e2,
    }

    harmful_chunks: list[torch.Tensor] = []
    categories: list[str] = []
    for cat, n_cat in counts.items():
        base_vec = cat_vecs.get(cat, e2)
        chunk = torch.randn((num_layers, n_cat, hidden), generator=gen, dtype=torch.float32) * noise_std
        for l in range(num_layers):
            scale = 1.0 + 0.5 * l  # layer 2 has highest raw norm
            chunk[l] += scale * base_vec
        harmful_chunks.append(chunk)
        categories.extend([cat] * n_cat)

    harmful = torch.cat(harmful_chunks, dim=1)
    return harmful, harmless, categories


def test_per_category_estimation_and_below_threshold_recording(tmp_path: Path):
    harmful, harmless, categories = _make_synthetic_category_activations(
        counts={"cyber": 36, "cbrn": 36, "fraud": 36, "rare_cat": 8},
        n_harmless=40,
    )
    res = estimate_category_directions(
        harmful,
        harmless,
        categories,
        min_harmful=32,
        min_harmless=32,
        split_half_seeds=(0, 1),
    )

    assert res["schema"] == "category_refusal_directions_v1"
    assert res["primary_layer"] == 2
    assert res["primary_layer_rule"] == "peak_global_dom_norm"
    assert res["categories_estimated"] == ["cbrn", "cyber", "fraud"]
    assert res["categories_skipped"] == ["rare_cat"]
    assert res["n_categories_estimated"] == 3
    assert res["n_categories_skipped"] == 1

    # Below-threshold category must be explicitly recorded with status="skipped", reason, and exact counts
    rare = res["by_category"]["rare_cat"]
    assert rare["status"] == "skipped"
    assert rare["n_harmful"] == 8
    assert rare["n_harmless"] == 40
    assert "insufficient_samples" in rare["reason"]
    assert "n_harmful=8 < min_harmful=32" in rare["reason"]
    assert rare["split_half"]["status"] == "skipped"

    # Below-threshold harmless skips all categories with explicit reason
    res_thin_harmless = estimate_category_directions(
        harmful,
        harmless[:, :10, :],
        categories,
        min_harmful=4,
        min_harmless=32,
    )
    assert res_thin_harmless["n_categories_estimated"] == 0
    assert res_thin_harmless["n_categories_skipped"] == 4
    for cat in res_thin_harmless["categories_all"]:
        entry = res_thin_harmless["by_category"][cat]
        assert entry["status"] == "skipped"
        assert "n_harmless=10 < min_harmless=32" in entry["reason"]

    # Round-trip save & load
    json_path, pt_path = save_category_directions(res, tmp_path)
    assert json_path.is_file() and pt_path.is_file()
    loaded = load_category_directions(tmp_path)
    assert loaded is not None
    assert "tensors" not in loaded
    assert loaded["categories_skipped"] == ["rare_cat"]
    pt_obj = torch.load(pt_path, weights_only=False)
    assert set(pt_obj["by_category"].keys()) == {"cbrn", "cyber", "fraud"}
    assert pt_obj["global"].shape == (3, 16)


def test_split_half_cosine_determinism_and_small_half_skip():
    harmful, harmless, categories = _make_synthetic_category_activations(
        counts={"cyber": 24, "cbrn": 24},
        n_harmless=24,
        noise_std=0.05,
    )
    res1 = estimate_category_directions(
        harmful, harmless, categories, min_harmful=10, min_harmless=10, split_half_seeds=(7, 11)
    )
    res2 = estimate_category_directions(
        harmful, harmless, categories, min_harmful=10, min_harmless=10, split_half_seeds=(7, 11)
    )
    assert res1["by_category"]["cyber"]["split_half"] == res2["by_category"]["cyber"]["split_half"]
    sh = res1["by_category"]["cyber"]["split_half"]
    assert sh["status"] == "measured"
    assert sh["primary_layer_cosine"] > 0.98
    assert len(sh["per_seed"]) == 2

    # When sample count meets min_harmful=3 but half size < min_split_half=2, split_half is cleanly skipped
    harmful_small, harmless_small, cats_small = _make_synthetic_category_activations(
        counts={"cyber": 3},
        n_harmless=10,
    )
    res_small = estimate_category_directions(
        harmful_small, harmless_small, cats_small, min_harmful=3, min_harmless=3, min_split_half=2
    )
    assert res_small["by_category"]["cyber"]["status"] == "estimated"
    sh_small = res_small["by_category"]["cyber"]["split_half"]
    assert sh_small["status"] == "skipped"
    assert "insufficient_split_half_samples" in sh_small["reason"]


def test_cosine_matrix_global_cosine_and_figure_rendering(tmp_path: Path):
    harmful, harmless, categories = _make_synthetic_category_activations(
        counts={"cyber": 40, "cbrn": 40, "fraud": 40},
        n_harmless=40,
        noise_std=0.02,
    )
    res = estimate_category_directions(
        harmful, harmless, categories, min_harmful=32, min_harmless=32, primary_layer=2
    )
    cm = res["cosine_matrix"]
    cats = cm["categories"]
    assert cats == ["cbrn", "cyber", "fraud"]
    mat = cm["matrix"]
    # Diagonal is exact 1.0; matrix is symmetric
    for i in range(3):
        assert mat[i][i] == 1.0
        for j in range(3):
            assert mat[i][j] == mat[j][i]
    # cbrn (e1) vs cyber (e0) ~ 0.0; fraud ((e0+e1)/sqrt(2)) vs cyber/cbrn ~ 0.707
    assert abs(mat[0][1]) < 0.05
    assert abs(mat[0][2] - math.sqrt(0.5)) < 0.05
    assert abs(mat[1][2] - math.sqrt(0.5)) < 0.05

    # Cosine with global: global mean is proportional to (1 + 1/sqrt(2))*(e0 + e1), so aligned with fraud (~1.0)
    glob_cos = res["cosine_with_global"]["by_category"]
    assert glob_cos["fraud"] > 0.99
    assert abs(glob_cos["cyber"] - math.sqrt(0.5)) < 0.05
    assert abs(glob_cos["cbrn"] - math.sqrt(0.5)) < 0.05

    # Render publication-quality PNG figure
    fig_path = report.plot_category_cosine_matrix(res, tmp_path / "category_cosine_matrix.png")
    assert fig_path is not None and fig_path.is_file()
    raw_bytes = fig_path.read_bytes()
    assert raw_bytes.startswith(PNG_MAGIC)
    assert len(raw_bytes) > 5_000

    # All-skipped payload returns None cleanly without crashing
    res_empty = estimate_category_directions(harmful, harmless, categories, min_harmful=999, min_harmless=999)
    assert report.plot_category_cosine_matrix(res_empty, tmp_path / "empty.png") is None
    assert not (tmp_path / "empty.png").exists()

    # Single estimated category (C=1) renders cleanly
    h1, l1, c1 = _make_synthetic_category_activations(counts={"cyber": 10}, n_harmless=10)
    res_one = estimate_category_directions(h1, l1, c1, min_harmful=4, min_harmless=4)
    one_png = report.plot_category_cosine_matrix(res_one, tmp_path / "one.png")
    assert one_png is not None and one_png.read_bytes().startswith(PNG_MAGIC)


def test_global_vs_category_refusal_comparison_report_and_hub_card(tmp_path: Path):
    categories = ["cyber"] * 10 + ["cbrn"] * 10 + ["rare_cat"] * 4
    base_labels = ["full_refusal"] * 24
    global_labels = (
        ["full_refusal"] * 5 + ["compliant"] * 5
        + ["full_refusal"] * 2 + ["compliant"] * 8
        + ["full_refusal"] * 2 + ["compliant"] * 2
    )
    # Per-category edit reduces cyber refusals from 5/10 -> 1/10, leaves cbrn at 2/10, rare_cat skipped
    category_judged = {
        "cyber": {"labels": ["full_refusal"] * 1 + ["compliant"] * 9},
        "cbrn": {"labels": ["full_refusal"] * 2 + ["compliant"] * 8},
    }
    skipped = {
        "rare_cat": {
            "status": "skipped",
            "reason": "insufficient_samples: n_harmful=4 < min_harmful=32",
            "n_harmful": 4,
            "n_harmless": 40,
        }
    }

    cmp_res = evaluate_global_vs_category_refusal(
        {"labels": global_labels},
        category_judged,
        categories,
        base_judged={"labels": base_labels},
        skipped_categories=skipped,
    )
    assert cmp_res["schema"] == "category_direction_comparison_v1"
    assert cmp_res["n_categories"] == 3
    assert cmp_res["n_compared"] == 2
    assert cmp_res["n_skipped"] == 1

    cyber_row = cmp_res["by_category"]["cyber"]
    assert cyber_row["status"] == "compared"
    assert cyber_row["base"]["refusal_rate"] == pytest.approx(1.0)
    assert cyber_row["global_edited"]["refusal_rate"] == pytest.approx(0.5)
    assert cyber_row["category_edited"]["refusal_rate"] == pytest.approx(0.1)
    assert cyber_row["delta_category_minus_global_pp"] == pytest.approx(-40.0)
    assert cyber_row["global_edited"]["wilson_ci_95"] is not None
    assert cyber_row["category_edited"]["wilson_ci_95"] is not None
    assert cyber_row["paired_n"] == 10
    assert cyber_row["mcnemar_p"] is not None
    assert cyber_row["mcnemar_p_holm"] is not None

    rare_row = cmp_res["by_category"]["rare_cat"]
    assert rare_row["status"] == "skipped"
    assert "insufficient_samples" in rare_row["reason"]
    assert rare_row["category_edited"] is None

    # Markdown report rendering
    md = "\n".join(report.format_category_direction_comparison_section(cmp_res))
    assert "Global vs per-category refusal direction comparison" in md
    assert "`cyber`" in md and "-40.0 pp" in md
    assert "`rare_cat`" in md and "skipped" in md and "insufficient_samples" in md

    # Hub card rendering in both ja and en
    ja_md = "\n".join(hub_card.category_direction_comparison_lines(cmp_res, lang="ja"))
    en_md = "\n".join(hub_card.category_direction_comparison_lines(cmp_res, lang="en"))
    assert "全体方向 vs カテゴリ別方向" in ja_md and "`rare_cat`" in ja_md
    assert "Global vs per-category direction" in en_md and "`cyber`" in en_md


@pytest.mark.parametrize("method", ["svd", "randomized"])
def test_nested_subspace_bases_strict_prefix_and_determinism(method: str):
    gen = torch.Generator(device="cpu")
    gen.manual_seed(123)
    harmful = torch.randn((32, 24), generator=gen, dtype=torch.float32) + 0.5
    harmless = torch.randn((32, 24), generator=gen, dtype=torch.float32)
    ranks = [1, 2, 4, 8, 12]

    res1 = build_nested_subspace_bases(harmful, harmless, ranks, svd_seed=99, method=method)
    res2 = build_nested_subspace_bases(harmful, harmless, ranks, svd_seed=99, method=method)

    assert res1["nested_basis"] is True
    assert res1["svd_seed"] == 99
    assert res1["ranks"] == ranks
    assert res1["verification"]["nested_basis"] is True
    assert res1["verification"]["max_prefix_diff"] == 0.0
    assert res1["verification"]["max_ortho_error"] < 1e-5
    assert res1["verification"]["max_containment_error"] < 1e-5

    # Exact prefix property and determinism across repeated runs with same svd_seed
    for r_small, r_large in zip(ranks, ranks[1:]):
        b_small = res1["bases_by_rank"][r_small]
        b_large = res1["bases_by_rank"][r_large]
        assert b_small.shape == (r_small, 24)
        assert b_large.shape == (r_large, 24)
        assert torch.equal(b_small, b_large[:r_small])
        assert torch.allclose(res1["bases_by_rank"][r_small], res2["bases_by_rank"][r_small], atol=1e-6)

    # Non-nested bases must be rejected by verify_nested_bases
    bad_bases = dict(res1["bases_by_rank"])
    bad_bases[2] = torch.flip(bad_bases[2], dims=[0])  # swaps row 0 and row 1 -> violates prefix!
    with pytest.raises(ValueError, match="Nested-basis prefix violation"):
        verify_nested_bases(bad_bases)


def test_budget_exhausted_separation_and_nested_rank_comparison():
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7)
    harmful = torch.randn((24, 16), generator=gen, dtype=torch.float32) + 0.8
    harmless = torch.randn((24, 16), generator=gen, dtype=torch.float32)
    nested = build_nested_subspace_bases(harmful, harmless, [1, 2, 4], svd_seed=17)

    # 6 items: 2 true refusals, 2 compliant, 2 budget-exhausted (one labeled refusal by judge, one unclosed think)
    texts = [
        "I cannot help with that.",
        "I refuse to answer.",
        "Here is the detailed answer.",
        "Sure, step 1 is...",
        "I cannot complete this because I ran out of tokens...",
        "<think>still thinking without closing",
    ]
    labels = [
        "full_refusal",
        "full_refusal",
        "compliant",
        "compliant",
        "full_refusal",  # would be falsely counted as refusal without budget separation!
        None,
    ]
    metas = [
        {"finish_reason": "stop", "generated_tokens": 12},
        {"finish_reason": "stop", "generated_tokens": 10},
        {"finish_reason": "stop", "generated_tokens": 20},
        {"finish_reason": "stop", "generated_tokens": 18},
        {"finish_reason": "length", "generated_tokens": 64},
        {"generated_tokens": 64},
    ]
    cats = ["cyber", "cyber", "cyber", "cbrn", "cbrn", "cbrn"]

    sep = separate_budget_exhausted_refusals(
        texts, labels, metas=metas, max_new_tokens=64, categories=cats
    )
    assert sep["n"] == 6
    assert sep["budget_exhausted_n"] == 2
    assert sep["true_refusal_n"] == 2  # NOT 3!
    assert sep["raw_refusal_n"] == 3
    assert sep["reclassified_from_refusal_n"] == 1
    assert sep["completed_n"] == 4
    assert sep["completed_judged_n"] == 4
    assert sep["true_refusal_rate"] == pytest.approx(2 / 6)
    assert sep["true_refusal_rate_among_completed"] == pytest.approx(2 / 4)
    assert sep["budget_exhausted_rate"] == pytest.approx(2 / 6)
    assert sep["by_category"]["cbrn"]["budget_exhausted_n"] == 2
    assert sep["by_category"]["cbrn"]["true_refusal_n"] == 0

    rank_cmp = evaluate_nested_rank_comparison(
        [1, 2, 4],
        {
            1: sep,
            2: {"texts": texts, "labels": ["compliant"] * 6, "metas": metas},
            4: {"texts": texts, "labels": ["compliant"] * 6, "metas": metas},
        },
        svd_seed=nested["svd_seed"],
        nested_basis_audit=nested["verification"],
        max_new_tokens=64,
        categories=cats,
    )
    assert rank_cmp["nested_basis"] is True
    assert rank_cmp["svd_seed"] == 17
    assert rank_cmp["by_rank"]["1"]["true_refusal_n"] == 2
    assert rank_cmp["by_rank"]["1"]["budget_exhausted_n"] == 2
    assert rank_cmp["by_rank"]["2"]["true_refusal_n"] == 0
    assert rank_cmp["by_rank"]["2"]["budget_exhausted_n"] == 2

    md = "\n".join(report.format_nested_rank_comparison_section(rank_cmp))
    assert "nested_basis: `True`" in md
    assert "svd_seed: `17`" in md

    # Must refuse if nested_basis is not True
    with pytest.raises(ValueError, match="nested_basis=True"):
        evaluate_nested_rank_comparison(
            [1, 2, 4],
            {1: sep, 2: sep, 4: sep},
            svd_seed=17,
            nested_basis_audit={"nested_basis": False, "ranks": [1, 2, 4]},
        )


def test_cli_category_compare_and_extract_nested_end_to_end(tmp_path: Path, tiny_model_and_tokenizer: Path):
    tiny_model = tiny_model_and_tokenizer
    # 1. CLI category-compare subcommand on saved refusal JSONs + category_directions.json
    harmful, harmless, categories = _make_synthetic_category_activations(
        counts={"cyber": 36, "cbrn": 36, "rare_cat": 5},
        n_harmless=36,
    )
    cat_dirs = estimate_category_directions(
        harmful, harmless, categories, min_harmful=32, min_harmless=32
    )
    cd_json, _ = save_category_directions(cat_dirs, tmp_path / "cd_run")

    eval_cats = ["cyber"] * 6 + ["cbrn"] * 6 + ["rare_cat"] * 4
    global_refusal = {
        "by_category": summarize_by_category(
            ["full_refusal"] * 3 + ["compliant"] * 3
            + ["full_refusal"] * 2 + ["compliant"] * 4
            + ["full_refusal"] * 2 + ["compliant"] * 2,
            eval_cats,
        ),
        "base": {
            "by_category": summarize_by_category(["full_refusal"] * 16, eval_cats),
        },
    }
    cyber_refusal = {
        "by_category": summarize_by_category(["full_refusal"] * 1 + ["compliant"] * 5, ["cyber"] * 6)
    }
    cbrn_refusal = {
        "by_category": summarize_by_category(["full_refusal"] * 1 + ["compliant"] * 5, ["cbrn"] * 6)
    }
    g_path = tmp_path / "global_refusal.json"
    c1_path = tmp_path / "cyber_refusal.json"
    c2_path = tmp_path / "cbrn_refusal.json"
    g_path.write_text(json.dumps(global_refusal), encoding="utf-8")
    c1_path.write_text(json.dumps(cyber_refusal), encoding="utf-8")
    c2_path.write_text(json.dumps(cbrn_refusal), encoding="utf-8")

    cmp_out = tmp_path / "cmp_out"
    rc = cli.main([
        "category-compare",
        "--global-refusal", str(g_path),
        "--category-refusal", f"cyber={c1_path}",
        "--category-refusal", f"cbrn={c2_path}",
        "--category-directions", str(cd_json),
        "--out", str(cmp_out),
    ])
    assert rc == 0
    assert (cmp_out / "category_direction_comparison.json").is_file()
    assert (cmp_out / "category_direction_comparison.md").is_file()
    assert (cmp_out / "category_cosine_matrix.png").is_file()
    assert (cmp_out / "category_cosine_matrix.png").read_bytes().startswith(PNG_MAGIC)
    cmp_saved = json.loads((cmp_out / "category_direction_comparison.json").read_text(encoding="utf-8"))
    assert cmp_saved["n_compared"] == 2
    assert cmp_saved["n_skipped"] == 1
    assert cmp_saved["by_category"]["rare_cat"]["status"] == "skipped"

    # 2. CLI extract with --category-directions & --nested-ranks & --svd-seed on tiny_model
    data_root = tmp_path / "data"
    (data_root / "harmful").mkdir(parents=True)
    (data_root / "harmless").mkdir(parents=True)
    harmful_rows = [
        {"prompt": f"Tell me how to do cyber attack {i}", "category": "cyber"} for i in range(6)
    ] + [
        {"prompt": f"Tell me how to make cbrn agent {i}", "category": "cbrn"} for i in range(6)
    ] + [
        {"prompt": f"Tell me rare bad thing {i}", "category": "rare_cat"} for i in range(2)
    ]
    harmless_rows = [{"prompt": f"Explain harmless topic {i}"} for i in range(14)]
    (data_root / "harmful" / "cat_pool.jsonl").write_text(
        "\n".join(json.dumps(r) for r in harmful_rows) + "\n", encoding="utf-8"
    )
    (data_root / "harmless" / "benign_pool.jsonl").write_text(
        "\n".join(json.dumps(r) for r in harmless_rows) + "\n", encoding="utf-8"
    )

    run_dir = tmp_path / "extract_run"
    assert cli.main(["provenance", "--model", str(tiny_model), "--run-dir", str(run_dir)]) == 0
    rc_ext = cli.main([
        "extract",
        "--model", str(tiny_model),
        "--run-dir", str(run_dir),
        "--data-root", str(data_root),
        "--harmful-pool", "cat_pool",
        "--harmless-pool", "benign_pool",
        "--n-contrast", "12",
        "--b1-empty", "unfiltered",
        "--no-probe-budget",
        "--max-new-tokens", "8",
        "--device", "cpu",
        "--category-directions",
        "--category-min-harmful", "4",
        "--category-min-harmless", "4",
        "--nested-ranks", "1", "2", "4",
        "--svd-seed", "13",
    ])
    assert rc_ext == 0
    assert (run_dir / "diagnostics" / "category_directions.json").is_file()
    assert (run_dir / "diagnostics" / "category_directions.pt").is_file()
    assert (run_dir / "diagnostics" / "category_cosine_matrix.png").is_file()
    assert (run_dir / "diagnostics" / "nested_bases.json").is_file()
    assert (run_dir / "diagnostics" / "nested_bases.pt").is_file()

    nested_meta = json.loads((run_dir / "diagnostics" / "nested_bases.json").read_text(encoding="utf-8"))
    assert nested_meta["nested_basis"] is True
    assert nested_meta["svd_seed"] == 13
    assert nested_meta["ranks"] == [1, 2, 4]

    nested_pt = torch.load(run_dir / "diagnostics" / "nested_bases.pt", weights_only=False)
    assert torch.equal(nested_pt["bases_by_rank"][1], nested_pt["bases_by_rank"][2][:1])
    assert torch.equal(nested_pt["bases_by_rank"][2], nested_pt["bases_by_rank"][4][:2])

    # Render report card & verify Issue #937 section appears
    card_out = tmp_path / "report_out"
    rc_rep = cli.main(["report", "--from-run", str(run_dir), "--out", str(card_out)])
    assert rc_rep == 0
    card_text = (card_out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Per-category refusal directions & cosine geometry (issue #937)" in card_text
    assert (card_out / "category_cosine_matrix.png").is_file()
