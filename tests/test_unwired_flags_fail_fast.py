"""Regression tests ensuring unwired flags fail fast instead of silently recording no-ops (issue #1272)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import cli
from ablator.generation import deterministic_audit_mode, is_deterministic_audit


def test_edit_wrdo_fails_fast_without_touching_manifest(tmp_path: Path, capsys):
    run_dir = tmp_path / "run_wrdo"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.yaml"
    original = yaml.safe_dump({"model": "org/m", "events": []})
    manifest_path.write_text(original, encoding="utf-8")

    ns = cli.build_parser().parse_args([
        "edit", "--model", "org/m", "--run-dir", str(run_dir), "--wrdo",
    ])
    rc = cli._cmd_edit(ns)
    assert rc == 2
    assert "--wrdo" in capsys.readouterr().err
    assert manifest_path.read_text(encoding="utf-8") == original


def test_extract_sequential_da_fails_fast_without_touching_manifest(tmp_path: Path, capsys):
    run_dir = tmp_path / "run_seq_da"
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.yaml"
    original = yaml.safe_dump({"model": "org/m", "events": []})
    manifest_path.write_text(original, encoding="utf-8")

    ns = cli.build_parser().parse_args([
        "extract", "--model", "org/m", "--run-dir", str(run_dir), "--sequential-da",
    ])
    rc = cli.cmd_extract(ns)
    assert rc == 2
    assert "--sequential-da" in capsys.readouterr().err
    assert manifest_path.read_text(encoding="utf-8") == original


def test_deterministic_audit_mode_rejects_unwired_moe_gemm_pad():
    with pytest.raises(NotImplementedError, match="moe_gemm_pad"):
        with deterministic_audit_mode(True, moe_gemm_pad=128):
            pass

    # Standard deterministic_audit_mode(True) without moe_gemm_pad continues to work.
    with deterministic_audit_mode(True):
        assert is_deterministic_audit() is True
    assert is_deterministic_audit() is False


def test_extract_rejects_negative_spectrum_permutations(tmp_path: Path):
    run_dir = tmp_path / "run_neg_perm"
    run_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="spectrum-permutations"):
        cli.main([
            "extract", "--model", "org/m", "--run-dir", str(run_dir),
            "--device", "cpu", "--spectrum-permutations", "-1",
        ])
