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
