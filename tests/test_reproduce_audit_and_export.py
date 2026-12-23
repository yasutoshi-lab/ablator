"""Regression tests for reproduce deterministic_audit activation and export call_flags restoration (issue #1271)."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import cli
from ablator import reproduce as reproduce_mod
from ablator.generation import is_deterministic_audit


def test_reproduce_resolves_export_streaming_gguf_and_export_gguf_events():
    """Issue #1271: reproduce.resolve restores export call_flags (--streaming, --gguf, --quant-levels, etc.)
    and recognizes `export-gguf` events."""
    ns_export = cli.build_parser().parse_args([
        "export",
        "--model", "org/model",
        "--run-dir", "/tmp/unused",
        "--streaming",
        "--gguf",
        "--quant-levels", "Q4_K_M",
        "--quant-levels", "Q8_0",
        "--gguf-n-prompts", "12",
        "--gguf-n-tokens", "64",
        "--quant-gpu-layers", "20",
        "--judge-scope", "thought_segment",
        "--judge-language", "ja",
    ])
    recorded_flags = reproduce_mod.call_flags(ns_export)
    manifest = {
        "model": "org/model",
        "events": [
            {
                "event": "export-gguf",
                "status": "ok",
                "details": {"call_flags": recorded_flags},
            }
        ],
    }

    assert reproduce_mod.ran_in_the_record(manifest, "export") is True
    export_defaults = {
        f: v for f, v in vars(cli.build_parser().parse_args(["export", "--model", "org/model", "--run-dir", "/tmp/x"])).items()
        if f not in ("fn", "config", "command", "run_dir")
    }
    plan = reproduce_mod.resolve(manifest, "export", {"model": "org/model"}, export_defaults)
    assert plan["values"]["streaming"]["value"] is True
    assert plan["values"]["gguf"]["value"] is True
    assert plan["values"]["quant_levels"]["value"] == ["Q4_K_M", "Q8_0"]
    assert plan["values"]["gguf_n_prompts"]["value"] == 12
    assert plan["values"]["gguf_n_tokens"]["value"] == 64
    assert plan["values"]["quant_gpu_layers"]["value"] == 20
    assert plan["values"]["judge_scope"]["value"] == "thought_segment"
    assert plan["values"]["judge_language"]["value"] == "ja"


def test_cmd_reproduce_activates_deterministic_audit_mode_per_step(tmp_path: Path, monkeypatch):
    """Issue #1271: cmd_reproduce enters deterministic_audit_mode(True) for steps recorded with
    deterministic_audit=True."""
    orig_dir = tmp_path / "orig_run"
    orig_dir.mkdir(parents=True, exist_ok=True)
    repro_dir = tmp_path / "repro_run"

    manifest = {
        "model": "org/model",
        "config": "test",
        "seed": 0,
        "environment": {},
        "events": [
            {
                "event": "extract",
                "status": "ok",
                "details": {"call_flags": {"model": "org/model", "deterministic_audit": True}},
            }
        ],
    }
    (orig_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

    observed_audit_states: list[bool] = []

    def fake_provenance(ns):
        return 0

    def fake_extract(ns):
        observed_audit_states.append(is_deterministic_audit())
        return 0

    real_build_parser = cli.build_parser

    def patched_build_parser():
        p = real_build_parser()
        for action in p._actions:
            if hasattr(action, "choices") and isinstance(action.choices, dict) and "extract" in action.choices:
                action.choices["provenance"].set_defaults(fn=fake_provenance)
                action.choices["extract"].set_defaults(fn=fake_extract)
        return p

    monkeypatch.setattr(cli, "build_parser", patched_build_parser)

    ns = real_build_parser().parse_args([
        "reproduce", "--run-dir", str(orig_dir), "--into", str(repro_dir),
    ])
    rc = cli.cmd_reproduce(ns)
    assert rc == 0
    assert observed_audit_states == [True]
    # Audit mode must be cleanly restored after the step exits.
    assert is_deterministic_audit() is False
