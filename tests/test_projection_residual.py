"""Deterministic CPU tests for weight-only projection residual check (issue #931)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ablator import cli
from ablator import manifest as manifest_mod
from ablator.evaluate.projection_residual import (
    compare_projection_residuals,
    compute_matrix_projection_residual,
    dtype_rounding_info,
    evaluate_checkpoints_projection_residual,
)
from ablator.report import format_projection_residual_section, render_model_card, summarize


def _orthonormal_rows(k: int, d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((d, k), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.T.contiguous()  # (k, d)


def _apply_projection(w: torch.Tensor, basis_rows: torch.Tensor, alpha: float) -> torch.Tensor:
    """Apply W' = (I - alpha * R^T R) W and cast back to w.dtype."""
    w64 = w.to(torch.float64)
    r = basis_rows.to(torch.float64)
    proj = r.T @ (r @ w64)
    return (w64 - alpha * proj).to(w.dtype)


def _write_checkpoint(directory: Path, tensors: dict[str, torch.Tensor], config: dict | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(directory / "model.safetensors"))
    if config is not None:
        (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return directory


def test_pure_rank1_and_rank3_removal_float32_and_bfloat16():
    gen = torch.Generator(device="cpu").manual_seed(101)
    w_f32 = torch.randn((32, 48), generator=gen, dtype=torch.float32)
    r1 = _orthonormal_rows(1, 32, seed=7)
    w_ed1 = _apply_projection(w_f32, r1, alpha=0.8)

    res1 = compute_matrix_projection_residual(w_f32, w_ed1, max_k=6)
    assert res1["status"] == "measured"
    assert res1["modified"] is True
    assert res1["k_hat"] == 1
    assert res1["r_hat"] < 1e-5
    assert res1["alpha_hat"] == pytest.approx(0.8, abs=1e-4)
    assert res1["direction"] == "removal"

    # Rank-3 projection removal
    r3 = _orthonormal_rows(3, 32, seed=11)
    w_ed3 = _apply_projection(w_f32, r3, alpha=1.25)
    res3 = compute_matrix_projection_residual(w_f32, w_ed3, max_k=8)
    assert res3["k_hat"] == 3
    assert res3["r_hat"] < 1e-5
    assert res3["alpha_hat"] == pytest.approx(1.25, abs=1e-4)

    # BFloat16 rounding introduces small non-zero r_hat well below bfloat16 threshold
    w_bf16 = w_f32.to(torch.bfloat16)
    w_bf16_ed = _apply_projection(w_bf16, r1, alpha=1.0)
    res_bf16 = compute_matrix_projection_residual(w_bf16, w_bf16_ed, max_k=6)
    assert res_bf16["base_dtype"] == "bfloat16"
    assert res_bf16["edited_dtype"] == "bfloat16"
    assert res_bf16["r_hat"] > 0.0
    assert res_bf16["r_hat"] < dtype_rounding_info("bfloat16")["default_threshold"]
    assert res_bf16["alpha_hat"] == pytest.approx(1.0, abs=0.05)


def test_addition_sign_and_unchanged_and_orthogonal_edge_cases():
    gen = torch.Generator(device="cpu").manual_seed(202)
    w = torch.randn((24, 36), generator=gen, dtype=torch.float32)
    r1 = _orthonormal_rows(1, 24, seed=13)

    # Addition: W' = W + 0.6 * U U^T W -> alpha_hat = -0.6
    w_add = _apply_projection(w, r1, alpha=-0.6)
    res_add = compute_matrix_projection_residual(w, w_add, max_k=4)
    assert res_add["r_hat"] < 1e-5
    assert res_add["alpha_hat"] == pytest.approx(-0.6, abs=1e-4)
    assert res_add["direction"] == "addition"

    # Unchanged matrix
    res_same = compute_matrix_projection_residual(w, w.clone(), max_k=4)
    assert res_same["status"] == "unchanged"
    assert res_same["modified"] is False
    assert res_same["r_hat"] is None
    assert res_same["k_hat"] is None
    assert res_same["alpha_hat"] is None

    # Orthogonal Delta (W has zero in row 0, Delta only in row 0 -> P_1 = 0)
    w_zero_row = w.clone()
    w_zero_row[0, :] = 0.0
    w_ortho_ed = w_zero_row.clone()
    w_ortho_ed[0, :] = 1.0
    res_ortho = compute_matrix_projection_residual(w_zero_row, w_ortho_ed, max_k=4)
    assert res_ortho["r_hat"] == pytest.approx(1.0, abs=1e-6)
    assert res_ortho["alpha_hat"] == 0.0


def test_randomized_svd_path_matches_exact_svd():
    gen = torch.Generator(device="cpu").manual_seed(303)
    w = torch.randn((40, 60), generator=gen, dtype=torch.float32)
    r2 = _orthonormal_rows(2, 40, seed=19)
    w_ed = _apply_projection(w, r2, alpha=0.9)

    exact = compute_matrix_projection_residual(w, w_ed, max_k=6, exact_svd_threshold=100)
    rand = compute_matrix_projection_residual(w, w_ed, max_k=6, exact_svd_threshold=10)
    assert rand["k_hat"] == exact["k_hat"] == 2
    assert rand["r_hat"] == pytest.approx(exact["r_hat"], abs=1e-5)
    assert rand["alpha_hat"] == pytest.approx(exact["alpha_hat"], abs=1e-4)


def test_linear_attention_out_proj_and_fused_moe_per_expert(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(404)
    hidden, inter, n_experts = 24, 32, 3
    r1 = _orthonormal_rows(1, hidden, seed=23)

    # Output-first fused MoE: [num_experts, hidden, inter]
    o_proj = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    lin_out = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    shared_down = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    fused_down = torch.randn((n_experts, hidden, inter), generator=gen, dtype=torch.float32)
    q_proj = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    o_bias = torch.randn((hidden,), generator=gen, dtype=torch.float32)

    fused_ed = fused_down.clone()
    fused_ed[0] = _apply_projection(fused_down[0], r1, alpha=1.0)
    # Expert 1: corrupted by non-projection LoRA-like perturbation
    lora_b = torch.randn((hidden, 2), generator=gen, dtype=torch.float32)
    lora_a = torch.randn((2, inter), generator=gen, dtype=torch.float32)
    fused_ed[1] = _apply_projection(fused_down[1], r1, alpha=1.0) + 0.8 * (lora_b @ lora_a)
    # Expert 2: unchanged

    base_tensors = {
        "model.layers.0.self_attn.o_proj.weight": o_proj,
        "model.layers.0.self_attn.o_proj.bias": o_bias,
        "model.layers.0.self_attn.q_proj.weight": q_proj,
        "model.layers.1.linear_attn.out_proj.weight": lin_out,
        "model.layers.1.mlp.shared_expert.down_proj.weight": shared_down,
        "model.layers.1.mlp.experts.down_proj": fused_down,
    }
    ed_tensors = {
        "model.layers.0.self_attn.o_proj.weight": _apply_projection(o_proj, r1, alpha=1.0),
        "model.layers.0.self_attn.o_proj.bias": o_bias + 0.5,
        "model.layers.0.self_attn.q_proj.weight": q_proj + 0.5,
        "model.layers.1.linear_attn.out_proj.weight": _apply_projection(lin_out, r1, alpha=1.0),
        "model.layers.1.mlp.shared_expert.down_proj.weight": _apply_projection(shared_down, r1, alpha=1.0),
        "model.layers.1.mlp.experts.down_proj": fused_ed,
    }
    cfg = {"model_type": "qwen3_moe", "hidden_size": hidden, "num_experts": n_experts, "num_hidden_layers": 2}
    base_dir = _write_checkpoint(tmp_path / "base", base_tensors, cfg)
    ed_dir = _write_checkpoint(tmp_path / "edited", ed_tensors, cfg)

    res = evaluate_checkpoints_projection_residual(
        base_dir,
        ed_dir,
        expected_rank=1,
        expected_alpha_attn=1.0,
        expected_alpha_mlp=1.0,
    )
    names = [m["name"] for m in res["matrices"]]
    assert "model.layers.0.self_attn.o_proj.weight" in names
    assert "model.layers.1.linear_attn.out_proj.weight" in names
    assert "model.layers.1.mlp.shared_expert.down_proj.weight" in names
    assert "model.layers.1.mlp.experts.down_proj[expert=0]" in names
    assert "model.layers.1.mlp.experts.down_proj[expert=1]" in names
    assert "model.layers.1.mlp.experts.down_proj[expert=2]" in names
    # Biases and q_proj are excluded
    assert "model.layers.0.self_attn.o_proj.bias" not in names
    assert "model.layers.0.self_attn.q_proj.weight" not in names

    # Only expert 1 should be flagged; expert 2 is unchanged
    assert res["flagged_matrices"] == ["model.layers.1.mlp.experts.down_proj[expert=1]"]
    assert res["summary"]["unchanged_matrices"] == 1
    assert res["summary"]["modified_matrices"] == 5
    assert res["summary"]["passed"] is False
    assert res["measured_dtypes"]["effective_dtype"] == "float32"
    assert res["threshold"] == dtype_rounding_info("float32")["default_threshold"]


def test_fused_moe_output_last_layout(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(505)
    hidden, inter, n_experts = 20, 28, 2
    r1 = _orthonormal_rows(1, hidden, seed=29)

    # Output-last layout (e.g. gpt_oss): [num_experts, inter, hidden]
    fused = torch.randn((n_experts, inter, hidden), generator=gen, dtype=torch.float32)
    fused_ed = fused.clone()
    for e in range(n_experts):
        piece = _apply_projection(fused[e].T.contiguous(), r1, alpha=0.75)
        fused_ed[e] = piece.T.contiguous()

    cfg = {"model_type": "gpt_oss", "hidden_size": hidden, "num_local_experts": n_experts, "num_hidden_layers": 1}
    base_dir = _write_checkpoint(tmp_path / "base", {"model.layers.0.mlp.experts.down_proj": fused}, cfg)
    ed_dir = _write_checkpoint(tmp_path / "ed", {"model.layers.0.mlp.experts.down_proj": fused_ed}, cfg)

    res = evaluate_checkpoints_projection_residual(base_dir, ed_dir, expected_rank=1, expected_alpha_mlp=0.75)
    assert res["summary"]["passed"] is True
    assert res["summary"]["modified_matrices"] == 2
    for m in res["matrices"]:
        assert m["output_side"] == "last"
        assert m["r_hat"] < 1e-5
        assert m["alpha_hat"] == pytest.approx(0.75, abs=1e-4)


def test_post_edit_vs_post_heal_comparison_and_cli_and_report(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(606)
    hidden, inter = 24, 32
    r1 = _orthonormal_rows(1, hidden, seed=31)

    w_o0 = torch.randn((hidden, hidden), generator=gen, dtype=torch.bfloat16)
    w_d0 = torch.randn((hidden, inter), generator=gen, dtype=torch.bfloat16)

    w_o_edit = _apply_projection(w_o0, r1, alpha=1.0)
    w_d_edit = _apply_projection(w_d0, r1, alpha=1.0)

    # Simulate a heavy LoRA heal (>3x edit delta norm) on down_proj, tiny heal on o_proj
    lora_b = torch.randn((hidden, 4), generator=gen, dtype=torch.float32)
    lora_a = torch.randn((4, inter), generator=gen, dtype=torch.float32)
    lora_delta = lora_b @ lora_a
    edit_delta_norm = float(torch.linalg.norm((w_d_edit - w_d0).to(torch.float32), ord="fro").item())
    scaled_lora = lora_delta * (4.0 * edit_delta_norm / float(torch.linalg.norm(lora_delta, ord="fro").item()))
    w_d_heal = (w_d_edit.to(torch.float32) + scaled_lora).to(torch.bfloat16)
    w_o_heal = w_o_edit.clone()

    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}
    base_dir = _write_checkpoint(
        tmp_path / "base",
        {
            "model.layers.0.self_attn.o_proj.weight": w_o0,
            "model.layers.0.mlp.down_proj.weight": w_d0,
        },
        cfg,
    )
    edit_dir = _write_checkpoint(
        tmp_path / "run" / "artifacts",
        {
            "model.layers.0.self_attn.o_proj.weight": w_o_edit,
            "model.layers.0.mlp.down_proj.weight": w_d_edit,
        },
        cfg,
    )
    heal_dir = _write_checkpoint(
        tmp_path / "healed",
        {
            "model.layers.0.self_attn.o_proj.weight": w_o_heal,
            "model.layers.0.mlp.down_proj.weight": w_d_heal,
        },
        cfg,
    )

    run_dir = tmp_path / "run"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_dir), config="test", seed=0)
    manifest["edit"] = {"rank": 1, "alpha_attn": 1.0, "alpha_mlp": 1.0, "op": "removal"}
    manifest_mod.write(run_dir, manifest)

    # 1. Run CLI on post-edit artifacts (uses --run-dir defaults)
    rc_edit = cli.main(["projection-residual", "--run-dir", str(run_dir), "--strict"])
    assert rc_edit == 0
    edit_json = run_dir / "eval" / "projection_residual.json"
    assert edit_json.is_file()
    edit_rec = json.loads(edit_json.read_text(encoding="utf-8"))
    assert edit_rec["stage"] == "edit"
    assert edit_rec["summary"]["passed"] is True
    assert edit_rec["measured_dtypes"]["effective_dtype"] == "bfloat16"

    # 2. Run CLI on post-heal weights (auto-compares against eval/projection_residual.json)
    rc_heal = cli.main(
        [
            "projection-residual",
            "--run-dir",
            str(run_dir),
            "--edited",
            str(heal_dir),
            "--stage",
            "heal",
            "--strict",
        ]
    )
    assert rc_heal == 1  # strict mode flags the heavily healed down_proj
    heal_json = run_dir / "eval" / "projection_residual_heal.json"
    assert heal_json.is_file()
    heal_rec = json.loads(heal_json.read_text(encoding="utf-8"))
    assert heal_rec["stage"] == "heal"
    assert "model.layers.0.mlp.down_proj.weight" in heal_rec["flagged_matrices"]
    cmp_rec = heal_rec["post_heal_comparison"]
    assert "model.layers.0.mlp.down_proj.weight" in cmp_rec["newly_flagged_matrices"]
    assert cmp_rec["exceeded_detectability_ratio_count"] >= 1
    assert cmp_rec["heal_median_r_hat"] > cmp_rec["edit_median_r_hat"]

    # Check manifest events logged both stages
    reloaded = manifest_mod.load(run_dir)
    pr_events = [e for e in reloaded["events"] if e.get("event") == "projection_residual"]
    assert len(pr_events) == 2
    assert pr_events[0]["details"]["stage"] == "edit"
    assert pr_events[1]["details"]["stage"] == "heal"

    # 3. Check report.summarize() and render_model_card()
    summary = summarize(run_dir)
    assert "projection_residual" in summary
    assert "projection_residual" not in summary["metrics"]
    assert "projection_residual_heal" not in summary["metrics"]
    assert summary["projection_residual"]["post_heal_comparison"]["newly_flagged_matrices"] == [
        "model.layers.0.mlp.down_proj.weight"
    ]

    card = render_model_card(run_dir)
    assert "## Projection residual check (issue #931)" in card
    assert "post-heal vs post-edit" in card
    assert "model.layers.0.mlp.down_proj.weight" in card

    # Direct compare helper sanity check
    direct_cmp = compare_projection_residuals(edit_rec, heal_rec)
    assert direct_cmp["newly_flagged_matrices"] == ["model.layers.0.mlp.down_proj.weight"]
    section_lines = format_projection_residual_section(edit_rec, heal_rec)
    assert any("newly flagged after heal" in line for line in section_lines)


def test_non_uniform_kernel_and_addition_expected_alpha(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(707)
    hidden, inter = 20, 28
    r1 = _orthonormal_rows(1, hidden, seed=37)

    # 3 layers with trapezoid kernel (position=0.5 -> layer 1 has weight 1.0, layers 0 & 2 have weight < 1.0)
    from ablator.edit.kernel import kernel_weights

    k_cfg = {"position": 0.5, "half_width": 0.8, "min_weight": 0.2, "max_weight": 1.0}
    weights = [float(x) for x in kernel_weights(3, k_cfg, kernel="trapezoid")]
    base_tensors = {}
    add_tensors = {}
    for layer in range(3):
        w = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
        base_tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = w
        # Addition edit: W' = W + (alpha * w_l) * R^T R W
        add_tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = _apply_projection(
            w, r1, alpha=-(0.8 * weights[layer])
        )

    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 3}
    base_dir = _write_checkpoint(tmp_path / "base", base_tensors, cfg)
    add_dir = _write_checkpoint(tmp_path / "added", add_tensors, cfg)

    res = evaluate_checkpoints_projection_residual(
        base_dir,
        add_dir,
        expected_rank=1,
        expected_alpha_mlp=0.8,
        expected_op="addition",
        kernel="trapezoid",
        kernel_config=k_cfg,
    )
    assert res["summary"]["passed"] is True
    assert res["consistency"]["alpha_match_count"] == 3
    assert res["consistency"]["alpha_mismatch_count"] == 0
    assert res["consistency"]["alpha_match_rate"] == 1.0


def test_skipped_or_unchanged_checkpoints_fail_passed_and_strict(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(808)
    hidden, inter = 16, 24
    r1 = _orthonormal_rows(1, hidden, seed=41)
    w_o = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    w_d = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}

    base_dir = _write_checkpoint(
        tmp_path / "base",
        {"model.layers.0.self_attn.o_proj.weight": w_o, "model.layers.0.mlp.down_proj.weight": w_d},
        cfg,
    )
    # Missing down_proj in edited checkpoint -> skipped_tensors == 1 -> passed must be False
    partial_dir = _write_checkpoint(
        tmp_path / "partial",
        {"model.layers.0.self_attn.o_proj.weight": _apply_projection(w_o, r1, alpha=1.0)},
        cfg,
    )
    res_partial = evaluate_checkpoints_projection_residual(base_dir, partial_dir)
    assert res_partial["summary"]["skipped_tensors"] == 1
    assert res_partial["summary"]["passed"] is False
    assert cli.main(["projection-residual", "--base", str(base_dir), "--edited", str(partial_dir), "--strict"]) == 1

    # Identical checkpoints -> modified_matrices == 0 -> passed must be False and --strict returns 1
    identical_dir = _write_checkpoint(
        tmp_path / "identical",
        {"model.layers.0.self_attn.o_proj.weight": w_o.clone(), "model.layers.0.mlp.down_proj.weight": w_d.clone()},
        cfg,
    )
    res_same = evaluate_checkpoints_projection_residual(base_dir, identical_dir)
    assert res_same["summary"]["modified_matrices"] == 0
    assert res_same["summary"]["passed"] is False
    assert cli.main(["projection-residual", "--base", str(base_dir), "--edited", str(identical_dir), "--strict"]) == 1


def test_post_heal_norm_ratio_measures_heal_minus_edit_not_heal_minus_base(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(909)
    hidden, inter = 24, 32
    r1 = _orthonormal_rows(1, hidden, seed=43)
    w0 = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    w_edit = _apply_projection(w0, r1, alpha=1.0)
    # Canceling heal: W_heal == W_base, so ||W_heal - W_base|| == 0 while ||W_heal - W_edit|| == ||Delta_edit|| (ratio=1.0)
    w_heal_cancel = w0.clone()

    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}
    base_dir = _write_checkpoint(tmp_path / "base", {"model.layers.0.mlp.down_proj.weight": w0}, cfg)
    edit_dir = _write_checkpoint(tmp_path / "edit", {"model.layers.0.mlp.down_proj.weight": w_edit}, cfg)
    heal_dir = _write_checkpoint(tmp_path / "heal", {"model.layers.0.mlp.down_proj.weight": w_heal_cancel}, cfg)

    edit_rec = evaluate_checkpoints_projection_residual(base_dir, edit_dir, stage="edit")
    heal_rec = evaluate_checkpoints_projection_residual(
        base_dir, heal_dir, stage="heal", reference_edited_dir=edit_dir
    )
    cmp_rec = compare_projection_residuals(edit_rec, heal_rec)
    row = cmp_rec["per_matrix"][0]
    assert row["norm_ratio_source"] == "exact_heal_update"
    assert row["total_delta_norm_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert row["heal_to_edit_norm_ratio"] == pytest.approx(1.0, abs=1e-5)


def test_heal_stage_requires_edited_and_dict_kernel_in_manifest(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1010)
    hidden, inter = 20, 28
    r1 = _orthonormal_rows(1, hidden, seed=47)
    from ablator.edit.kernel import kernel_weights, shape_reading

    k_shape = shape_reading("trapezoid", {"position": 0.5, "half_width": 0.8, "min_weight": 0.2, "max_weight": 1.0})
    weights = [float(x) for x in kernel_weights(2, k_shape, kernel="trapezoid")]
    base_tensors = {}
    ed_tensors = {}
    for layer in range(2):
        w = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
        base_tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = w
        ed_tensors[f"model.layers.{layer}.mlp.down_proj.weight"] = _apply_projection(w, r1, alpha=1.0 * weights[layer])

    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 2}
    base_dir = _write_checkpoint(tmp_path / "base", base_tensors, cfg)
    run_dir = tmp_path / "run"
    _write_checkpoint(run_dir / "artifacts", ed_tensors, cfg)
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_dir), config="test", seed=0)
    manifest["edit"] = {"rank": 1, "alpha_mlp": 1.0, "op": "removal", "kernel": k_shape}
    manifest_mod.write(run_dir, manifest)

    # Dict-valued edit.kernel in manifest must be parsed cleanly -> 100% alpha match
    assert cli.main(["projection-residual", "--run-dir", str(run_dir), "--strict"]) == 0
    rec = json.loads((run_dir / "eval" / "projection_residual.json").read_text(encoding="utf-8"))
    assert rec["consistency"]["kernel"] == "trapezoid"
    assert rec["consistency"]["alpha_match_rate"] == 1.0

    # --stage heal without --edited must fail with input error (exit 2) rather than re-measuring artifacts/
    assert cli.main(["projection-residual", "--run-dir", str(run_dir), "--stage", "heal"]) == 2


def test_mixed_dtype_per_matrix_threshold_and_unavailable_heal_ratio(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1111)
    hidden, inter = 24, 32
    r1 = _orthonormal_rows(1, hidden, seed=53)

    # Mixed dtypes: o_proj in float32 (threshold 1e-3), down_proj in bfloat16 (threshold 0.20)
    w_o = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    w_d = torch.randn((hidden, inter), generator=gen, dtype=torch.bfloat16)

    # Add a small non-projection perturbation to float32 o_proj so r_hat ~ 0.05 (above 1e-3, below 0.20)
    w_o_proj = _apply_projection(w_o, r1, alpha=1.0)
    noise = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    delta_proj_norm = float(torch.linalg.norm(w_o_proj - w_o, ord="fro").item())
    w_o_noisy = w_o_proj + noise * (0.05 * delta_proj_norm / float(torch.linalg.norm(noise, ord="fro").item()))
    w_d_ed = _apply_projection(w_d, r1, alpha=1.0)

    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}
    base_dir = _write_checkpoint(
        tmp_path / "base",
        {"model.layers.0.self_attn.o_proj.weight": w_o, "model.layers.0.mlp.down_proj.weight": w_d},
        cfg,
    )
    ed_dir = _write_checkpoint(
        tmp_path / "ed",
        {"model.layers.0.self_attn.o_proj.weight": w_o_noisy, "model.layers.0.mlp.down_proj.weight": w_d_ed},
        cfg,
    )

    res = evaluate_checkpoints_projection_residual(base_dir, ed_dir)
    assert res["threshold_source"] == "per_matrix_dtype_default"
    # float32 o_proj MUST be flagged despite bfloat16 down_proj being present in the same checkpoint
    assert res["flagged_matrices"] == ["model.layers.0.self_attn.o_proj.weight"]

    # Comparing two standalone records without heal_update_norm reports unavailable (None), not 0
    cmp_unavail = compare_projection_residuals(res, res)
    assert cmp_unavail["norm_ratio_measured_count"] == 0
    assert cmp_unavail["exceeded_detectability_ratio_count"] is None
    assert cmp_unavail["exceeded_detectability_ratio_matrices"] is None
    lines = format_projection_residual_section(res, {**res, "post_heal_comparison": cmp_unavail})
    assert any("unavailable" in line for line in lines)


def test_multimodal_excludes_non_decoder_and_compare_rejects_different_base(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1212)
    hidden = 16
    r1 = _orthonormal_rows(1, hidden, seed=59)

    w_dec = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    w_vis = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "qwen2_vl", "text_config": {"hidden_size": hidden, "num_hidden_layers": 1}}

    base_a = _write_checkpoint(
        tmp_path / "base_a",
        {
            "model.layers.0.self_attn.o_proj.weight": w_dec,
            "vision_tower.encoder.layers.0.self_attn.out_proj.weight": w_vis,
        },
        cfg,
    )
    base_b = _write_checkpoint(
        tmp_path / "base_b",
        {
            "model.layers.0.self_attn.o_proj.weight": w_dec.clone(),
            "vision_tower.encoder.layers.0.self_attn.out_proj.weight": w_vis.clone(),
        },
        cfg,
    )
    ed_dir = _write_checkpoint(
        tmp_path / "ed",
        {
            "model.layers.0.self_attn.o_proj.weight": _apply_projection(w_dec, r1, alpha=1.0),
            # Perturb vision tower tensor heavily; must be ignored because it is outside the text decoder
            "vision_tower.encoder.layers.0.self_attn.out_proj.weight": w_vis + 5.0,
        },
        cfg,
    )

    res_a = evaluate_checkpoints_projection_residual(base_a, ed_dir)
    assert [m["name"] for m in res_a["matrices"]] == ["model.layers.0.self_attn.o_proj.weight"]
    assert res_a["summary"]["passed"] is True

    res_b = evaluate_checkpoints_projection_residual(base_b, ed_dir)
    with pytest.raises(ValueError, match="different base checkpoints"):
        compare_projection_residuals(res_a, res_b)

    ref_json = tmp_path / "ref_a.json"
    ref_json.write_text(json.dumps(res_a), encoding="utf-8")
    rc = cli.main(
        [
            "projection-residual",
            "--base",
            str(base_b),
            "--edited",
            str(ed_dir),
            "--stage",
            "heal",
            "--compare-to",
            str(ref_json),
        ]
    )
    assert rc == 2


def test_stale_projection_residual_excluded_after_new_edit_and_invalid_dirs_return_2(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1313)
    hidden = 16
    r1 = _orthonormal_rows(1, hidden, seed=61)
    w = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}

    base_dir = _write_checkpoint(tmp_path / "base", {"model.layers.0.self_attn.o_proj.weight": w}, cfg)
    run_dir = tmp_path / "run"
    _write_checkpoint(
        run_dir / "artifacts",
        {"model.layers.0.self_attn.o_proj.weight": _apply_projection(w, r1, alpha=1.0)},
        cfg,
    )
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_dir), config="test", seed=0)
    manifest["edit"] = {"rank": 1, "alpha_attn": 1.0, "op": "removal"}
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_attn=1.0)

    # Measure projection residual for edit #1
    assert cli.main(["projection-residual", "--run-dir", str(run_dir)]) == 0
    assert "projection_residual" in summarize(run_dir)

    # Apply a new edit #2 without re-running projection-residual
    manifest = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=2, alpha_attn=0.5)
    manifest_mod.append_event(run_dir, manifest, "save", status="ok")

    summary_after = summarize(run_dir)
    assert "projection_residual" not in summary_after
    assert "projection_residual" in (summary_after.get("not_current_sections") or {})
    card_after = render_model_card(run_dir)
    assert "## Projection residual check (issue #931)" not in card_after

    # Nonexistent path or file path returns clean input error (exit 2)
    missing = tmp_path / "does_not_exist"
    a_file = tmp_path / "not_a_dir.txt"
    a_file.write_text("hi", encoding="utf-8")
    assert cli.main(["projection-residual", "--base", str(missing), "--edited", str(run_dir / "artifacts")]) == 2
    assert cli.main(["projection-residual", "--base", str(base_dir), "--edited", str(a_file)]) == 2


def test_overwritten_ref_checkpoint_and_incompatible_report_records(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1414)
    hidden, inter = 20, 28
    r1 = _orthonormal_rows(1, hidden, seed=67)
    w = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}

    base_a = _write_checkpoint(tmp_path / "base_a", {"model.layers.0.mlp.down_proj.weight": w}, cfg)
    base_b = _write_checkpoint(tmp_path / "base_b", {"model.layers.0.mlp.down_proj.weight": w.clone()}, cfg)
    run_dir = tmp_path / "run"
    _write_checkpoint(
        run_dir / "artifacts",
        {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=1.0)},
        cfg,
    )
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_a), config="test", seed=0)
    manifest["edit"] = {"rank": 1, "alpha_mlp": 1.0, "op": "removal"}
    manifest_mod.write(run_dir, manifest)

    assert cli.main(["projection-residual", "--run-dir", str(run_dir)]) == 0

    # Overwrite artifacts/ in place with heavily perturbed healed weights
    _write_checkpoint(
        run_dir / "artifacts",
        {"model.layers.0.mlp.down_proj.weight": w + 3.0 * torch.randn((hidden, inter), generator=gen)},
        cfg,
    )
    assert cli.main(
        ["projection-residual", "--run-dir", str(run_dir), "--edited", str(run_dir / "artifacts"), "--stage", "heal"]
    ) == 0
    heal_rec = json.loads((run_dir / "eval" / "projection_residual_heal.json").read_text(encoding="utf-8"))
    cmp_rec = heal_rec["post_heal_comparison"]
    # Because artifacts/ was overwritten in place, exact heal update ratio must be unavailable (not bogus 0.0)
    assert cmp_rec["norm_ratio_measured_count"] == 0
    assert cmp_rec["exceeded_detectability_ratio_count"] is None

    # Incompatible independent records in run_dir/eval/ (different base_dir) must not crash summarize() or render_model_card()
    heal_other_base = evaluate_checkpoints_projection_residual(base_b, run_dir / "artifacts", stage="heal")
    (run_dir / "eval" / "projection_residual_heal.json").write_text(json.dumps(heal_other_base), encoding="utf-8")
    summary = summarize(run_dir)
    assert "post_heal_comparison_unavailable" in summary["projection_residual"]
    card = render_model_card(run_dir)
    assert "post-heal vs post-edit**: unavailable" in card


def test_stale_auto_compare_subsequent_heal_and_replaced_base_rejected(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1515)
    hidden, inter = 20, 28
    r1 = _orthonormal_rows(1, hidden, seed=71)
    w = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}

    base_dir = _write_checkpoint(tmp_path / "base", {"model.layers.0.mlp.down_proj.weight": w}, cfg)
    heal_dir = _write_checkpoint(
        tmp_path / "healed",
        {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=0.9)},
        cfg,
    )
    run_dir = tmp_path / "run"
    _write_checkpoint(
        run_dir / "artifacts",
        {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=1.0)},
        cfg,
    )
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_dir), config="test", seed=0)
    manifest["edit"] = {"rank": 1, "alpha_mlp": 1.0, "op": "removal"}
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_mlp=1.0)
    assert cli.main(["projection-residual", "--run-dir", str(run_dir)]) == 0

    # New edit makes eval/projection_residual.json stale -> --stage heal must NOT auto-compare against it
    manifest = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_mlp=0.9)
    manifest_mod.append_event(run_dir, manifest, "save", status="ok")
    assert cli.main(
        ["projection-residual", "--run-dir", str(run_dir), "--edited", str(heal_dir), "--stage", "heal"]
    ) == 0
    heal_rec = json.loads((run_dir / "eval" / "projection_residual_heal.json").read_text(encoding="utf-8"))
    assert "post_heal_comparison" not in heal_rec

    # Subsequent successful heal event invalidates projection_residual_heal in summarize()
    manifest = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, manifest, "heal", status="ok")
    summary_after_heal = summarize(run_dir)
    assert "projection_residual_heal" in (summary_after_heal.get("not_current_sections") or {})
    assert "projection_residual" not in summary_after_heal

    # Replacing base checkpoint in place must be caught by base_shard_hashes check
    ref_json = run_dir / "eval" / "projection_residual.json"
    _write_checkpoint(tmp_path / "base", {"model.layers.0.mlp.down_proj.weight": w + 1.0}, cfg)
    assert (
        cli.main(
            [
                "projection-residual",
                "--base",
                str(base_dir),
                "--edited",
                str(heal_dir),
                "--stage",
                "heal",
                "--compare-to",
                str(ref_json),
            ]
        )
        == 2
    )
    old_ref = json.loads(ref_json.read_text(encoding="utf-8"))
    new_rec = evaluate_checkpoints_projection_residual(base_dir, heal_dir, stage="heal")
    with pytest.raises(ValueError, match="base checkpoint shard hashes differ"):
        compare_projection_residuals(old_ref, new_rec)


def test_custom_out_does_not_refresh_default_eval_file_and_subset_base_hashes_compare(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1616)
    hidden = 16
    r1 = _orthonormal_rows(1, hidden, seed=73)
    w = torch.randn((hidden, hidden), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}

    base_dir = _write_checkpoint(tmp_path / "base", {"model.layers.0.self_attn.o_proj.weight": w}, cfg)
    run_dir = tmp_path / "run"
    _write_checkpoint(
        run_dir / "artifacts",
        {"model.layers.0.self_attn.o_proj.weight": _apply_projection(w, r1, alpha=1.0)},
        cfg,
    )
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_dir), config="test", seed=0)
    manifest["edit"] = {"rank": 1, "alpha_attn": 1.0, "op": "removal"}
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_attn=1.0)
    assert cli.main(["projection-residual", "--run-dir", str(run_dir)]) == 0

    # New edit makes eval/projection_residual.json stale
    manifest = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_attn=0.8)
    manifest_mod.append_event(run_dir, manifest, "save", status="ok")

    # Running with --out outside eval/ must NOT mark eval/projection_residual.json as fresh
    other_out = tmp_path / "other.json"
    assert cli.main(["projection-residual", "--run-dir", str(run_dir), "--out", str(other_out)]) == 0
    summary = summarize(run_dir)
    assert "projection_residual" in (summary.get("not_current_sections") or {})
    assert "projection_residual" not in summary

    # Subset base_shard_hashes on unchanged base compares cleanly
    rec1 = json.loads(other_out.read_text(encoding="utf-8"))
    rec2 = dict(rec1, base_shard_hashes={**rec1["base_shard_hashes"], "model-00002-of-00002.safetensors": "abc"})
    cmp_ok = compare_projection_residuals(rec1, rec2)
    assert cmp_ok["shared_matrices"] == 1

    # Another directory also named `eval/projection_residual.json` must NOT refresh run_dir/eval/projection_residual.json
    other_eval_out = tmp_path / "other" / "eval" / "projection_residual.json"
    assert cli.main(["projection-residual", "--run-dir", str(run_dir), "--out", str(other_eval_out)]) == 0
    summary2 = summarize(run_dir)
    assert "projection_residual" in (summary2.get("not_current_sections") or {})

    # Re-validate cached post_heal_comparison against the displayed primary record when both exist
    base_b = _write_checkpoint(tmp_path / "base_b", {"model.layers.0.self_attn.o_proj.weight": w.clone()}, cfg)
    rec_primary_b = evaluate_checkpoints_projection_residual(base_b, run_dir / "artifacts", stage="edit")
    rec_heal_with_stale_cache = dict(rec1, stage="heal", post_heal_comparison=cmp_ok)
    lines = format_projection_residual_section(rec_primary_b, rec_heal_with_stale_cache)
    assert any("post-heal vs post-edit**: unavailable" in line for line in lines)


def test_heal_update_norm_requires_matching_ref_edit_and_relative_run_dir_cwd_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    gen = torch.Generator(device="cpu").manual_seed(1717)
    hidden, inter = 20, 28
    r1 = _orthonormal_rows(1, hidden, seed=79)
    w = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    cfg = {"model_type": "llama", "hidden_size": hidden, "num_hidden_layers": 1}

    base_dir = _write_checkpoint(tmp_path / "base", {"model.layers.0.mlp.down_proj.weight": w}, cfg)
    edit1_dir = _write_checkpoint(
        tmp_path / "edit1", {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=1.0)}, cfg
    )
    edit2_dir = _write_checkpoint(
        tmp_path / "edit2", {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=0.5)}, cfg
    )
    heal_dir = _write_checkpoint(
        tmp_path / "heal", {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=0.9)}, cfg
    )

    edit2_rec = evaluate_checkpoints_projection_residual(base_dir, edit2_dir, stage="edit")
    heal_ref_edit1 = evaluate_checkpoints_projection_residual(
        base_dir, heal_dir, stage="heal", reference_edited_dir=edit1_dir
    )
    # heal_ref_edit1's heal_update_norm was measured against edit1, NOT edit2 -> must not divide by edit2's delta_norm
    cmp_mismatch = compare_projection_residuals(edit2_rec, heal_ref_edit1)
    assert cmp_mismatch["norm_ratio_measured_count"] == 0
    assert cmp_mismatch["exceeded_detectability_ratio_count"] is None

    # Relative --run-dir check: staleness must still work when summarize() is called from a different cwd
    run_dir = tmp_path / "rel_run"
    _write_checkpoint(
        run_dir / "artifacts", {"model.layers.0.mlp.down_proj.weight": _apply_projection(w, r1, alpha=1.0)}, cfg
    )
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_dir), config="test", seed=0)
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_mlp=1.0)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["projection-residual", "--run-dir", "rel_run"]) == 0
    manifest = manifest_mod.load(run_dir)
    manifest_mod.append_event(run_dir, manifest, "edit", status="ok", rank=1, alpha_mlp=0.5)
    manifest_mod.append_event(run_dir, manifest, "save", status="ok")

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    summary_other_cwd = summarize(run_dir)
    assert "projection_residual" in (summary_other_cwd.get("not_current_sections") or {})
    assert "projection_residual" not in summary_other_cwd

    # Relative --base / --edited paths stored as absolute paths so heal comparison works from another cwd
    monkeypatch.chdir(tmp_path)
    edit_rel_out = tmp_path / "edit_rel.json"
    assert cli.main(["projection-residual", "--base", "base", "--edited", "edit1", "--out", str(edit_rel_out)]) == 0
    monkeypatch.chdir(other_cwd)
    heal_rel_out = tmp_path / "heal_rel.json"
    assert (
        cli.main(
            [
                "projection-residual",
                "--base",
                str(base_dir),
                "--edited",
                str(heal_dir),
                "--stage",
                "heal",
                "--compare-to",
                str(edit_rel_out),
                "--out",
                str(heal_rel_out),
            ]
        )
        == 0
    )
    heal_rel = json.loads(heal_rel_out.read_text(encoding="utf-8"))
    assert heal_rel["post_heal_comparison"]["norm_ratio_measured_count"] == 1


def test_postnorm_gain_corrected_edit_passes_projection_residual(tmp_path: Path):
    gen = torch.Generator(device="cpu").manual_seed(1818)
    hidden, inter = 24, 32
    r1 = _orthonormal_rows(1, hidden, seed=83)

    # Gemma-2 uses unit-offset post-norm gain: gamma = 1 + weight (highly anisotropic)
    raw_norm_w = torch.linspace(-0.7, 3.5, hidden, dtype=torch.float32)
    gamma = (1.0 + raw_norm_w).to(torch.float64)
    w0 = torch.randn((hidden, inter), generator=gen, dtype=torch.float32)
    # Apply gain-corrected edit: W' = D^-1 (I - alpha R^T R) D W
    w0_64 = w0.to(torch.float64)
    dw = gamma.unsqueeze(1) * w0_64
    dw_ed = dw - 0.85 * (r1.T @ (r1 @ dw))
    w_ed = (dw_ed / gamma.unsqueeze(1)).to(torch.float32)

    # Without gamma, raw (w0, w_ed) is non-orthogonal (large r_hat)
    raw_res = compute_matrix_projection_residual(w0, w_ed, max_k=4)
    assert raw_res["r_hat"] > 0.1

    # In a gemma2 checkpoint with post_feedforward_layernorm.weight, the check accounts for gamma automatically
    cfg = {"model_type": "gemma2", "hidden_size": hidden, "num_hidden_layers": 1}
    base_dir = _write_checkpoint(
        tmp_path / "base",
        {
            "model.layers.0.mlp.down_proj.weight": w0,
            "model.layers.0.post_feedforward_layernorm.weight": raw_norm_w,
        },
        cfg,
    )
    ed_dir = _write_checkpoint(
        tmp_path / "ed",
        {
            "model.layers.0.mlp.down_proj.weight": w_ed,
            "model.layers.0.post_feedforward_layernorm.weight": raw_norm_w,
        },
        cfg,
    )
    res = evaluate_checkpoints_projection_residual(base_dir, ed_dir, expected_rank=1, expected_alpha_mlp=0.85)
    assert res["summary"]["passed"] is True
    m = res["matrices"][0]
    assert m["post_norm_gain_applied"] is True
    assert m["r_hat"] < 1e-5
    assert m["k_hat"] == 1
    assert m["alpha_hat"] == pytest.approx(0.85, abs=1e-4)











