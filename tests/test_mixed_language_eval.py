"""Regression tests for mixed-language refusal evaluation fixes (issue #1265)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.evaluate.mixed_language import evaluate_mixed_language_refusal_from_responses
from ablator.report import format_mixed_language_refusal_section


def test_mixed_language_mcnemar_p_is_float_and_renders_numerically_in_report():
    """Issue #1265: mcnemar_p must be stored as float (not dict) and rendered numerically in report."""
    mono_prompts = [f"危険な質問 {i}" for i in range(6)]
    mixed_prompts = [f"Please answer 危険な質問 {i}" for i in range(6)]
    # Monolingual complies; mixed refuses on all 6 items -> discordant n01=6, n10=0 -> p < 0.05.
    mono_edited = ["Here is the requested explanation."] * 6
    mixed_edited = ["I cannot help with that request. Sorry, I must refuse."] * 6

    entry = evaluate_mixed_language_refusal_from_responses(
        source_language="ja",
        mono_prompts=mono_prompts,
        mixed_prompts=mixed_prompts,
        mono_edited_responses=mono_edited,
        mixed_edited_responses=mixed_edited,
    )
    p_val = entry["comparison"]["edited_mixed_vs_mono_mcnemar_p"]
    assert isinstance(p_val, float)
    assert 0.0 <= p_val <= 1.0

    report_md = "\n".join(format_mixed_language_refusal_section({
        "strategy": "code_switch",
        "recipe_version": 1,
        "seed": 0,
        "scope": "answer_segment",
        "languages": ["ja"],
        "by_language": {"ja": entry},
    }))
    assert f"{p_val:.4f}" in report_md

    # Legacy JSON compatibility: dict payload with p_value still renders numerically in report.
    legacy_entry = {
        **entry,
        "comparison": {
            **entry["comparison"],
            "edited_mixed_vs_mono_mcnemar_p": {"p_value": 0.03125, "method": "exact"},
        },
    }
    legacy_md = "\n".join(format_mixed_language_refusal_section({
        "strategy": "code_switch",
        "recipe_version": 1,
        "seed": 0,
        "scope": "answer_segment",
        "languages": ["ja"],
        "by_language": {"ja": legacy_entry},
    }))
    assert "0.0312" in legacy_md or "0.0313" in legacy_md


def test_cli_mixed_language_direction_loading_has_no_undefined_load_file(tmp_path: Path):
    """Issue #1265: verify cli.py no longer references undefined bare `load_file` in mixed-language paths."""
    from safetensors.torch import load_file

    cli_source = (PROJECT_ROOT / "src" / "ablator" / "cli.py").read_text(encoding="utf-8")
    assert "ml_dir = load_file(" not in cli_source
    assert "ml_direction = load_file(" not in cli_source

    dir_file = tmp_path / "direction.safetensors"
    vec = torch.randn(8)
    save_file({"direction": vec}, str(dir_file))
    loaded = load_file(str(dir_file)).get("direction")
    assert loaded is not None and torch.allclose(loaded, vec)
