"""Regression tests for hub_card timing schema and report flat-metric exclusions (issue #1279)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.hub_card import _edit_duration_seconds
from ablator import report as report_mod


def test_edit_duration_seconds_reads_all_timing_schema_locations():
    """Issue #1279: _edit_duration_seconds supports manifest.timings.edit.elapsed_seconds,
    edit.timing.elapsed_seconds, edit.search_elapsed_seconds, and event.details.timing.elapsed_seconds."""
    assert _edit_duration_seconds({"timings": {"edit": {"elapsed_seconds": 42.5}}}) == pytest.approx(42.5)
    assert _edit_duration_seconds({"edit": {"timing": {"elapsed_seconds": 18.2}}}) == pytest.approx(18.2)
    assert _edit_duration_seconds({"edit": {"search_elapsed_seconds": 99.0}}) == pytest.approx(99.0)
    assert _edit_duration_seconds({
        "events": [{"event": "edit", "status": "ok", "details": {"timing": {"elapsed_seconds": 12.3}}}]
    }) == pytest.approx(12.3)


def test_report_excludes_dedicated_sections_from_generic_flat_metrics(tmp_path: Path):
    """Issue #1279: statistical_declaration, mixed_language_refusal, and specificity do not leak into
    generic flat metrics in summarize() or render_report()."""
    run_dir = tmp_path / "run"
    eval_dir = run_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "org/model",
        "config": "test",
        "seed": 0,
        "edit": {"alpha_attn": 0.5, "alpha_mlp": 0.5, "norm_mode": "none"},
        "events": [{"event": "edit", "status": "ok", "details": {}}],
    }
    (run_dir / "manifest.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (eval_dir / "statistical_declaration.json").write_text(
        json.dumps({"schema": "stat_decl_v1", "declaration_sha256": "deadbeef1234", "source_path": "/tmp/s.yaml"}),
        encoding="utf-8",
    )
    (eval_dir / "mixed_language_refusal.json").write_text(
        json.dumps({"strategy": "code_switch", "recipe_version": 1, "by_language": {}}),
        encoding="utf-8",
    )
    (eval_dir / "specificity.json").write_text(
        json.dumps({"schema": "specificity_v1", "n_items": 10}),
        encoding="utf-8",
    )

    summary = report_mod.summarize(run_dir)
    for key in ("statistical_declaration", "mixed_language_refusal", "specificity"):
        assert key not in summary["metrics"]

    rendered = report_mod.render_model_card(run_dir)
    assert "- **statistical_declaration**:" not in rendered
    assert "- **mixed_language_refusal**:" not in rendered
    assert "- **specificity**:" not in rendered
