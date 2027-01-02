"""Regression tests for non-target weight change detection in projection_residual (#1282)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file

from ablator.evaluate.projection_residual import (
    compare_projection_residuals,
    evaluate_checkpoints_projection_residual,
)


def _write_checkpoint(directory: Path, tensors: dict[str, torch.Tensor]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps({"model_type": "llama", "hidden_size": 8, "num_hidden_layers": 1}),
        encoding="utf-8",
    )
    save_file(tensors, str(directory / "model.safetensors"))


def test_q_proj_and_v_proj_heal_updates_reported_in_non_target_fields(tmp_path: Path):
    """#1282: default train_lora edits q_proj/v_proj only; compare_projection_residuals must report them."""
    torch.manual_seed(0)
    base_tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(8, 8, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.float32),
        "model.layers.0.mlp.down_proj.weight": torch.randn(8, 8, dtype=torch.float32),
    }

    # Post-edit: rank-1 removal on o_proj only
    u = torch.randn(8, 1, dtype=torch.float32)
    u = u / torch.linalg.norm(u)
    o_base = base_tensors["model.layers.0.self_attn.o_proj.weight"]
    edited_tensors = dict(base_tensors)
    edited_tensors["model.layers.0.self_attn.o_proj.weight"] = o_base - (u @ (u.T @ o_base))

    # Post-heal: LoRA updates on q_proj and v_proj only (o_proj & down_proj untouched by heal)
    dq = torch.full((8, 8), 0.1, dtype=torch.float32)
    dv = torch.full((8, 8), -0.2, dtype=torch.float32)
    healed_tensors = dict(edited_tensors)
    healed_tensors["model.layers.0.self_attn.q_proj.weight"] = base_tensors["model.layers.0.self_attn.q_proj.weight"] + dq
    healed_tensors["model.layers.0.self_attn.v_proj.weight"] = base_tensors["model.layers.0.self_attn.v_proj.weight"] + dv

    base_dir = tmp_path / "base"
    edit_dir = tmp_path / "edit"
    heal_dir = tmp_path / "heal"
    _write_checkpoint(base_dir, base_tensors)
    _write_checkpoint(edit_dir, edited_tensors)
    _write_checkpoint(heal_dir, healed_tensors)

    post_edit = evaluate_checkpoints_projection_residual(base_dir, edit_dir, stage="edit")
    post_heal = evaluate_checkpoints_projection_residual(
        base_dir, heal_dir, stage="heal", reference_edited_dir=edit_dir
    )

    assert post_edit["edit_targets"] == "out"
    assert post_edit["non_target_modified_tensors"] == []
    assert post_edit["non_target_update_norm"] == 0.0

    nt_names = {entry["name"] for entry in post_heal["non_target_modified_tensors"]}
    assert nt_names == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
    }
    expected_norm = math.sqrt(float((dq * dq).sum() + (dv * dv).sum()))
    assert math.isclose(post_heal["non_target_update_norm"], expected_norm, rel_tol=1e-5)
    assert math.isclose(post_heal["non_target_heal_update_norm"], expected_norm, rel_tol=1e-5)
    assert post_heal["summary"]["non_target_modified_count"] == 2

    comp = compare_projection_residuals(post_edit, post_heal)
    assert comp["edit_targets"] == "out"
    assert comp["non_target_modified_count"] == 2
    assert {m["name"] for m in comp["non_target_modified_tensors"]} == nt_names
    assert math.isclose(comp["non_target_update_norm"], expected_norm, rel_tol=1e-5)


def test_edit_targets_out_qkv_includes_input_projections(tmp_path: Path):
    """#1282: edit_targets='out+qkv' scans input projections directly as target matrices."""
    torch.manual_seed(1)
    base_tensors = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.float32),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.float32),
    }
    edited_tensors = dict(base_tensors)
    edited_tensors["model.layers.0.self_attn.q_proj.weight"] = base_tensors["model.layers.0.self_attn.q_proj.weight"] + 0.25

    base_dir = tmp_path / "base"
    edit_dir = tmp_path / "edit"
    _write_checkpoint(base_dir, base_tensors)
    _write_checkpoint(edit_dir, edited_tensors)

    rec = evaluate_checkpoints_projection_residual(base_dir, edit_dir, edit_targets="out+qkv")
    assert rec["edit_targets"] == "out+qkv"
    scanned = {m["name"] for m in rec["matrices"]}
    assert "model.layers.0.self_attn.q_proj.weight" in scanned
    assert rec["summary"]["modified_matrices"] == 1


def test_cmd_projection_residual_compare_to_rejects_traversal_and_symlinks(tmp_path: Path, capsys):
    """Issue #1504: --compare-to rejects traversal, absolute paths, backslashes, and symlinks in shard hash keys."""
    from ablator import cli as cli_mod
    from ablator.shard_export import _hash_file_sha256

    torch.manual_seed(2)
    base_tensors = {
        "model.layers.0.self_attn.o_proj.weight": torch.randn(8, 8, dtype=torch.float32),
        "model.layers.0.mlp.down_proj.weight": torch.randn(8, 8, dtype=torch.float32),
    }
    u = torch.randn(8, 1, dtype=torch.float32)
    u = u / torch.linalg.norm(u)
    edited_tensors = dict(base_tensors)
    edited_tensors["model.layers.0.self_attn.o_proj.weight"] = (
        base_tensors["model.layers.0.self_attn.o_proj.weight"]
        - (u @ (u.T @ base_tensors["model.layers.0.self_attn.o_proj.weight"]))
    )
    healed_tensors = dict(edited_tensors)
    healed_tensors["model.layers.0.mlp.down_proj.weight"] = base_tensors["model.layers.0.mlp.down_proj.weight"] + 0.05

    base_dir = tmp_path / "base"
    edit_dir = tmp_path / "edit"
    heal_dir = tmp_path / "heal"
    _write_checkpoint(base_dir, base_tensors)
    _write_checkpoint(edit_dir, edited_tensors)
    _write_checkpoint(heal_dir, healed_tensors)

    post_edit = evaluate_checkpoints_projection_residual(base_dir, edit_dir, stage="edit")
    valid_cmp = tmp_path / "post_edit_valid.json"
    valid_cmp.write_text(json.dumps(post_edit), encoding="utf-8")

    parser = cli_mod.build_parser()
    # Baseline valid --compare-to succeeds.
    ok_args = parser.parse_args([
        "projection-residual",
        "--base", str(base_dir),
        "--edited", str(heal_dir),
        "--stage", "heal",
        "--compare-to", str(valid_cmp),
        "--out", str(tmp_path / "heal_ok.json"),
    ])
    assert cli_mod.cmd_projection_residual(ok_args) == 0

    # External file whose hash matches the forged entries (would bypass check without containment validation).
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"forged-shard-payload")
    outside_digest = _hash_file_sha256(outside)

    # Escaping symlinks placed inside base_dir and edit_dir.
    (base_dir / "link.safetensors").symlink_to(outside)
    (edit_dir / "link.safetensors").symlink_to(outside)

    for hash_field in ("base_shard_hashes", "edited_shard_hashes"):
        for bad_key in (
            "../outside.safetensors",
            str(outside.resolve()),
            "sub\\outside.safetensors",
            "link.safetensors",
        ):
            tampered = dict(post_edit)
            tampered[hash_field] = {bad_key: outside_digest}
            tampered_cmp = tmp_path / f"tampered_{hash_field}_{abs(hash(bad_key))}.json"
            tampered_cmp.write_text(json.dumps(tampered), encoding="utf-8")
            bad_args = parser.parse_args([
                "projection-residual",
                "--base", str(base_dir),
                "--edited", str(heal_dir),
                "--stage", "heal",
                "--compare-to", str(tampered_cmp),
                "--out", str(tmp_path / "heal_should_not_write.json"),
            ])
            capsys.readouterr()
            rc = cli_mod.cmd_projection_residual(bad_args)
            err = capsys.readouterr().err
            assert rc == 2, f"expected rc=2 for {hash_field}[{bad_key!r}], got {rc}"
            assert "unsafe shard path" in err
            assert not (tmp_path / "heal_should_not_write.json").exists()

    # Symlinked edited_dir in --compare-to is also rejected fail-closed.
    link_edit_dir = tmp_path / "edit_symlink"
    link_edit_dir.symlink_to(edit_dir, target_is_directory=True)
    tampered_dir = dict(post_edit)
    tampered_dir["edited_dir"] = str(link_edit_dir)
    tampered_dir_cmp = tmp_path / "tampered_edited_dir.json"
    tampered_dir_cmp.write_text(json.dumps(tampered_dir), encoding="utf-8")
    dir_args = parser.parse_args([
        "projection-residual",
        "--base", str(base_dir),
        "--edited", str(heal_dir),
        "--stage", "heal",
        "--compare-to", str(tampered_dir_cmp),
    ])
    capsys.readouterr()
    assert cli_mod.cmd_projection_residual(dir_args) == 2
    assert "must not be a symlink" in capsys.readouterr().err


def test_projection_residual_out_v_ridge_postnorm_and_top_level_layers(tmp_path: Path):
    """Issue #1516 (Defect 1):
    - shard_export.gain_name returns None for kind='attn_in' (no KeyError on post-norm models) and handles
      top-level 'layers.0....' names.
    - out+v / out+qkv attn_in weights are evaluated as column projections (transposed + input_layernorm gain)
      with ~0 r_hat and accurate alpha_hat on both pre-norm and post-norm models.
    - Default post_norm_mode='ridge' uses T = diag(sqrt(gamma^2 + delta^2)) so legitimate ridge edits
      (including high-condition/near-zero gamma) pass with r_hat ~ 0 and accurate alpha_hat.
    """
    import pytest

    from ablator.edit.weights import edit_one_tensor, norm_gain
    from ablator.evaluate.projection_residual import compute_matrix_projection_residual
    from ablator.shard_export import gain_name

    torch.manual_seed(1516)
    d = 12
    r = torch.randn(d, dtype=torch.float32)
    r = r / r.norm()

    # 1. gain_name must not raise KeyError on post-norm attn_in and must support top-level layers.0.*
    top_names = {
        "layers.0.post_attention_layernorm.weight",
        "layers.0.post_feedforward_layernorm.weight",
        "layers.0.input_layernorm.weight",
    }
    assert gain_name("layers.0.self_attn.v_proj.weight", top_names, "attn_in", "gemma2") is None
    assert gain_name("layers.0.self_attn.o_proj.weight", top_names, "attn", "gemma2") == (
        "layers.0.post_attention_layernorm.weight"
    )

    # 2. Direct ridge vs exact metric comparison with near-zero / small gamma entries (high condition number)
    w_o = torch.randn(d, d, dtype=torch.float32)
    gamma_ill = torch.tensor([1e-4, 0.02, 0.05, 0.1, 0.15, 3.0, 2.5, 0.08, 0.03, 2.8, 0.12, 2.2], dtype=torch.float32)
    w_o_ridge, _, _, _ = edit_one_tensor(w_o, r, 0.75, gamma_ill, "none", post_norm_mode="ridge")
    res_ridge = compute_matrix_projection_residual(w_o, w_o_ridge, gamma=gamma_ill, post_norm_mode="ridge")
    assert res_ridge["post_norm_gain_applied"] is True
    assert res_ridge["post_norm_mode"] == "ridge"
    assert res_ridge["r_hat"] < 1e-5
    assert res_ridge["alpha_hat"] == pytest.approx(0.75, abs=1e-4)

    # Legacy exact metric mis-evaluates a ridge edit (exceeds float32 threshold 1e-3).
    res_wrong_exact = compute_matrix_projection_residual(w_o, w_o_ridge, gamma=gamma_ill, post_norm_mode="exact")
    assert res_wrong_exact["r_hat"] > 0.01
    assert res_wrong_exact["r_hat"] > 100.0 * res_ridge["r_hat"]

    # Exact edit evaluated under post_norm_mode='exact' has ~0 r_hat and exact alpha_hat.
    w_o_exact, _, _, _ = edit_one_tensor(w_o, r, 0.75, gamma_ill, "none", post_norm_mode="exact")
    res_exact = compute_matrix_projection_residual(w_o, w_o_exact, gamma=gamma_ill, post_norm_mode="exact")
    assert res_exact["r_hat"] < 1e-5
    assert res_exact["alpha_hat"] == pytest.approx(0.75, abs=1e-4)

    # post_norm_mode='none' evaluates identity metric (unscaled).
    w_o_plain, _, _, _ = edit_one_tensor(w_o, r, 0.65, None, "none")
    res_none = compute_matrix_projection_residual(w_o, w_o_plain, gamma=gamma_ill, post_norm_mode="none")
    assert res_none["post_norm_gain_applied"] is False
    assert res_none["r_hat"] < 1e-5
    assert res_none["alpha_hat"] == pytest.approx(0.65, abs=1e-4)

    # 3. End-to-end post-norm checkpoint (gemma2) with top-level 'layers.0.*' prefix + out+v edit
    raw_in_ln = torch.linspace(-0.3, 0.8, d, dtype=torch.float32)
    raw_post_attn = torch.tensor([-0.999, -0.8, -0.2, 0.1, 0.5, 1.5, 0.2, -0.4, 0.8, 1.1, -0.1, 0.3], dtype=torch.float32)
    raw_post_mlp = torch.linspace(-0.95, 1.2, d, dtype=torch.float32)
    g_in = norm_gain(raw_in_ln, "gemma2")
    g_attn = norm_gain(raw_post_attn, "gemma2")
    g_mlp = norm_gain(raw_post_mlp, "gemma2")

    w_v = torch.randn(6, d, dtype=torch.float32)
    w_mlp = torch.randn(d, 10, dtype=torch.float32)
    base_post = {
        "layers.0.input_layernorm.weight": raw_in_ln,
        "layers.0.post_attention_layernorm.weight": raw_post_attn,
        "layers.0.post_feedforward_layernorm.weight": raw_post_mlp,
        "layers.0.self_attn.v_proj.weight": w_v,
        "layers.0.self_attn.o_proj.weight": w_o,
        "layers.0.mlp.down_proj.weight": w_mlp,
    }
    w_v_ed, _, _, _ = edit_one_tensor(w_v, r, 0.80, None, "none", side="in", input_gain=g_in)
    w_o_ed, _, _, _ = edit_one_tensor(w_o, r, 0.70, g_attn, "none", post_norm_mode="ridge")
    w_mlp_ed, _, _, _ = edit_one_tensor(w_mlp, r, 0.50, g_mlp, "none", post_norm_mode="ridge")
    edited_post = {
        **base_post,
        "layers.0.self_attn.v_proj.weight": w_v_ed,
        "layers.0.self_attn.o_proj.weight": w_o_ed,
        "layers.0.mlp.down_proj.weight": w_mlp_ed,
    }

    base_p = tmp_path / "post_base"
    edit_p = tmp_path / "post_edit"
    for dpath, tensors in ((base_p, base_post), (edit_p, edited_post)):
        dpath.mkdir(parents=True, exist_ok=True)
        (dpath / "config.json").write_text(
            json.dumps({"model_type": "gemma2", "hidden_size": d, "num_hidden_layers": 1}),
            encoding="utf-8",
        )
        save_file(tensors, str(dpath / "model.safetensors"))

    rec_post = evaluate_checkpoints_projection_residual(
        base_p,
        edit_p,
        edit_targets="out+v",
        expected_rank=1,
        expected_alpha_attn=0.70,
        expected_alpha_mlp=0.50,
        expected_alpha_in=0.80,
    )
    assert rec_post["summary"]["passed"] is True
    assert rec_post["summary"]["flagged_count"] == 0
    assert rec_post["consistency"]["rank_match_rate"] == pytest.approx(1.0)
    assert rec_post["consistency"]["alpha_match_rate"] == pytest.approx(1.0)
    by_name = {m["name"]: m for m in rec_post["matrices"]}
    assert by_name["layers.0.self_attn.v_proj.weight"]["side"] == "in"
    assert by_name["layers.0.self_attn.v_proj.weight"]["input_gain_applied"] is True
    assert by_name["layers.0.self_attn.v_proj.weight"]["r_hat"] < 1e-5
    assert by_name["layers.0.self_attn.v_proj.weight"]["alpha_hat"] == pytest.approx(0.80, abs=1e-4)
    assert by_name["layers.0.self_attn.o_proj.weight"]["post_norm_gain_applied"] is True
    assert by_name["layers.0.self_attn.o_proj.weight"]["r_hat"] < 1e-5
    assert by_name["layers.0.mlp.down_proj.weight"]["post_norm_gain_applied"] is True
    assert by_name["layers.0.mlp.down_proj.weight"]["r_hat"] < 1e-5

    # 4. Pre-norm (llama) out+qkv with input_gain_mode='auto' and 'ignore'
    in_ln_llama = torch.linspace(0.5, 2.0, d, dtype=torch.float32)
    base_pre = {
        "model.layers.0.input_layernorm.weight": in_ln_llama,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(d, d, dtype=torch.float32),
        "model.layers.0.self_attn.v_proj.weight": w_v,
        "model.layers.0.self_attn.o_proj.weight": w_o,
    }
    wq_ed, _, _, _ = edit_one_tensor(
        base_pre["model.layers.0.self_attn.q_proj.weight"], r, 0.9, None, "none", side="in", input_gain=in_ln_llama
    )
    wv_ed, _, _, _ = edit_one_tensor(w_v, r, 0.9, None, "none", side="in", input_gain=in_ln_llama)
    wo_ed, _, _, _ = edit_one_tensor(w_o, r, 0.6, None, "none")
    edit_pre = {
        **base_pre,
        "model.layers.0.self_attn.q_proj.weight": wq_ed,
        "model.layers.0.self_attn.v_proj.weight": wv_ed,
        "model.layers.0.self_attn.o_proj.weight": wo_ed,
    }
    base_l = tmp_path / "llama_base"
    edit_l = tmp_path / "llama_edit"
    _write_checkpoint(base_l, base_pre)
    _write_checkpoint(edit_l, edit_pre)
    rec_pre = evaluate_checkpoints_projection_residual(
        base_l, edit_l, edit_targets="out+qkv", expected_alpha_attn=0.6, expected_alpha_in=0.9
    )
    assert rec_pre["summary"]["passed"] is True
    assert rec_pre["consistency"]["alpha_match_rate"] == pytest.approx(1.0)
    pre_by_name = {m["name"]: m for m in rec_pre["matrices"]}
    assert pre_by_name["model.layers.0.self_attn.v_proj.weight"]["r_hat"] < 1e-5
    assert pre_by_name["model.layers.0.self_attn.q_proj.weight"]["r_hat"] < 1e-5

    # 5. CLI cmd_projection_residual reads targets, alpha_in, input_gain, and post_norm_gain_mode from manifest
    from ablator import cli as cli_mod
    from ablator import manifest as manifest_mod
    from ablator.edit.input_gain import INPUT_GAIN_RULE

    run_dir = tmp_path / "run_post_v"
    manifest = manifest_mod.init_manifest(run_dir, model=str(base_p), config="edit")
    manifest["edit"] = {
        "targets": "out+v",
        "rank": 1,
        "alpha_attn": 0.70,
        "alpha_mlp": 0.50,
        "alpha_in": 0.80,
        "op": "removal",
        "post_norm_correction": True,
        "post_norm_gain_mode": "ridge",
        "post_norm_ridge_factor": 0.1,
        "post_norm_max_condition": 100.0,
        "input_gain": {"mode": "auto"},
        "input_gain_rule": INPUT_GAIN_RULE,
    }
    manifest_mod.write(run_dir, manifest)

    parser = cli_mod.build_parser()
    out_json = tmp_path / "cli_post_v.json"
    cli_args = parser.parse_args([
        "projection-residual",
        "--base", str(base_p),
        "--edited", str(edit_p),
        "--run-dir", str(run_dir),
        "--out", str(out_json),
        "--strict",
    ])
    assert cli_mod.cmd_projection_residual(cli_args) == 0
    cli_rec = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_rec["edit_targets"] == "out+v"
    assert cli_rec["post_norm_mode"] == "ridge"
    assert cli_rec["consistency"]["expected_alpha_in"] == pytest.approx(0.80)
    assert cli_rec["consistency"]["alpha_match_rate"] == pytest.approx(1.0)
    assert cli_rec["summary"]["passed"] is True


def test_projection_residual_clip_mode_uses_original_base_and_clipped_delta_metrics(tmp_path: Path):
    """Issue #1516 (Codex R1 P2): post_norm_mode='clip' applies W' = W - alpha * D_clip^{-1} R^T (R D W).
    Evaluating W_base under D = diag(gamma) and Delta = W' - W under D_clip = diag(g_clipped) recovers
    exact orthogonal projection (r_hat ~ 0, alpha_hat == alpha, k_hat == rank) for rank >= 1, and
    aligns heal_update_norm with delta_norm_edit in D_clip space."""
    import pytest

    from ablator.edit.weights import GAIN_FLOOR, norm_gain, project_out_rows
    from ablator.evaluate.projection_residual import compute_matrix_projection_residual

    torch.manual_seed(15161)
    d, n_in = 12, 10
    w_base = torch.randn(d, n_in, dtype=torch.float64)
    # Mix of large and tiny (+/-) entries so cond_cap=10.0 genuinely clips 6 of the 12 entries.
    gamma = torch.tensor(
        [2.0, -1.5, 1.0, 0.8, 1e-4, -1e-4, 0.01, -0.02, 1.2, -0.9, 5e-5, -5e-5],
        dtype=torch.float64,
    )
    cond_cap = 10.0
    g_floor = max(GAIN_FLOOR, float(gamma.abs().max().item()) / cond_cap)
    g_clipped = torch.where(
        gamma.abs() < g_floor,
        torch.where(gamma < 0, -torch.ones_like(gamma), torch.ones_like(gamma)) * g_floor,
        gamma,
    )
    assert not torch.equal(g_clipped, gamma)

    # Orthonormal rank-1 and rank-2 directions with support across both clipped and unclipped coordinates.
    q_basis, _ = torch.linalg.qr(torch.randn(d, 2, dtype=torch.float64), mode="reduced")
    r_rank1 = q_basis[:, 0]
    r_rank2 = q_basis.T.contiguous()  # (2, d)

    for rank, r_dir, alpha in ((1, r_rank1, 0.75), (2, r_rank2, 0.65)):
        w_clip = project_out_rows(
            w_base,
            r_dir,
            alpha,
            gamma=gamma,
            post_norm_mode="clip",
            post_norm_max_condition=cond_cap,
        )
        res = compute_matrix_projection_residual(
            w_base,
            w_clip,
            gamma=gamma,
            post_norm_mode="clip",
            post_norm_max_condition=cond_cap,
        )
        assert res["post_norm_gain_applied"] is True
        assert res["post_norm_mode"] == "clip"
        assert res["r_hat"] < 1e-7
        assert abs(res["c_hat"] + 1.0) < 1e-14
        assert res["alpha_hat"] == pytest.approx(alpha, abs=1e-12)
        assert res["k_hat"] == rank

        # Contrast 1: evaluating a clip edit under post_norm_mode='exact' breaks both residual and alpha_hat.
        res_exact = compute_matrix_projection_residual(
            w_base, w_clip, gamma=gamma, post_norm_mode="exact"
        )
        assert res_exact["r_hat"] > 1e-3
        assert abs(res_exact["alpha_hat"] - alpha) > 0.1

        # Contrast 2: scaling BOTH W_base and W_edited by D_clip (old buggy behavior) produces high r_hat.
        res_both_clipped = compute_matrix_projection_residual(
            w_base, w_clip, gamma=g_clipped, post_norm_mode="exact"
        )
        assert res_both_clipped["r_hat"] > 0.05

    # End-to-end checkpoint check: evaluate_checkpoints_projection_residual uses D_clip for heal_update_norm.
    raw_post_attn = (gamma - 1.0).to(dtype=torch.float32)  # gemma2 norm_gain(raw) returns float32 (1 + raw)
    gamma_ckpt = norm_gain(raw_post_attn, "gemma2").to(dtype=torch.float64)
    g_floor_ckpt = max(GAIN_FLOOR, float(gamma_ckpt.abs().max().item()) / cond_cap)
    g_clipped_ckpt = torch.where(
        gamma_ckpt.abs() < g_floor_ckpt,
        torch.where(gamma_ckpt < 0, -torch.ones_like(gamma_ckpt), torch.ones_like(gamma_ckpt)) * g_floor_ckpt,
        gamma_ckpt,
    )
    w_edit = project_out_rows(
        w_base, r_rank2, 0.70, gamma=gamma_ckpt, post_norm_mode="clip", post_norm_max_condition=cond_cap
    )
    heal_step = torch.randn_like(w_base) * 0.02
    w_heal = w_edit + heal_step

    base_p = tmp_path / "clip_base"
    edit_p = tmp_path / "clip_edit"
    heal_p = tmp_path / "clip_heal"
    for dpath, w_mat in ((base_p, w_base), (edit_p, w_edit), (heal_p, w_heal)):
        dpath.mkdir(parents=True, exist_ok=True)
        (dpath / "config.json").write_text(
            json.dumps({"model_type": "gemma2", "hidden_size": d, "num_hidden_layers": 1}),
            encoding="utf-8",
        )
        save_file(
            {
                "model.layers.0.post_attention_layernorm.weight": raw_post_attn,
                "model.layers.0.self_attn.o_proj.weight": w_mat,
            },
            str(dpath / "model.safetensors"),
        )

    rec_edit = evaluate_checkpoints_projection_residual(
        base_p,
        edit_p,
        post_norm_mode="clip",
        post_norm_max_condition=cond_cap,
        expected_rank=2,
        expected_alpha_attn=0.70,
    )
    assert rec_edit["summary"]["passed"] is True
    assert rec_edit["matrices"][0]["r_hat"] < 1e-7
    assert abs(rec_edit["matrices"][0]["c_hat"] + 1.0) < 1e-14
    assert rec_edit["matrices"][0]["k_hat"] == 2
    assert rec_edit["matrices"][0]["alpha_hat"] == pytest.approx(0.70, abs=1e-12)

    rec_heal = evaluate_checkpoints_projection_residual(
        base_p,
        heal_p,
        stage="heal",
        post_norm_mode="clip",
        post_norm_max_condition=cond_cap,
        reference_edited_dir=edit_p,
    )
    expected_heal_norm = float(torch.linalg.norm(heal_step * g_clipped_ckpt.unsqueeze(1), ord="fro").item())
    assert rec_heal["matrices"][0]["heal_update_norm"] == pytest.approx(expected_heal_norm, rel=1e-12)
