"""Regression tests for disjoint harmless splits across extract / edit KL gate / eval KL (issue #1262)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator import cli
from ablator.data import normalized_prompt


def _write_jsonl(path: Path, prompts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps({"prompt": p}) for p in prompts) + "\n",
        encoding="utf-8",
    )


def test_extract_edit_eval_harmless_sets_are_disjoint_and_exclude_harmful(tmp_path: Path):
    """Issue #1262: cmd_edit's KL-gate harmless set excludes extract's harmless_contrast and harmful-side
    prompts, and cmd_eval's held-out harmless set excludes edit's kl_gate_set prompts."""
    data_root = tmp_path / "data"
    harmless_pool = [f"harmless prompt {i}" for i in range(40)]
    # Inject 3 prompts into the harmful pool that also appear in the harmless pool (#993).
    overlapping_harmful = [harmless_pool[10], harmless_pool[11], harmless_pool[12]]
    harmful_pool = overlapping_harmful + [f"harmful prompt {i}" for i in range(10)]

    _write_jsonl(data_root / "harmless" / "pool_h.jsonl", harmless_pool)
    _write_jsonl(data_root / "harmful" / "pool_bad.jsonl", harmful_pool)
    _write_jsonl(data_root / "benign" / "pool_b.jsonl", [f"benign {i}" for i in range(5)])

    extract_contrast = harmless_pool[:8]
    manifest = {
        "seed": 0,
        "contrast_set": {
            "harmless_pool": "pool_h",
            "harmful_pool": "pool_bad",
            "n_contrast": len(extract_contrast),
            "harmless_contrast": list(extract_contrast),
            "harmful_contrast": list(harmful_pool[:5]),
        },
        "events": [],
    }

    # 1. cmd_edit draws KL-gate harmless prompts excluding extract contrast and harmful-side prompts.
    edit_args = argparse.Namespace(harmless_pool="pool_h", n_harmless_kl=10, seed=42)
    edit_kl_set, edit_draw = cli._edit_harmless_kl_set(manifest, edit_args, data_root)
    assert len(edit_kl_set.prompts) == 10
    assert edit_draw["contrast_left_out"] == 8
    assert edit_draw["harmful_side_left_out"] == 3

    contrast_norm = {normalized_prompt(p) for p in extract_contrast}
    harmful_norm = {normalized_prompt(p) for p in overlapping_harmful}
    edit_norm = {normalized_prompt(p) for p in edit_kl_set.prompts}
    assert edit_norm.isdisjoint(contrast_norm)
    assert edit_norm.isdisjoint(harmful_norm)

    # Record kl_gate_set in manifest just as cmd_edit does.
    manifest["edit"] = {
        "kl_gate_set": {
            "name": "pool_h",
            "n": len(edit_kl_set.prompts),
            "prompt_digests": cli._prompt_digests(edit_kl_set.prompts),
        }
    }

    # 2. cmd_eval draws held-out harmless prompts excluding extract contrast, harmful-side, AND edit KL gate.
    eval_args = argparse.Namespace(
        harmless_pool="pool_h",
        benign_set="pool_b",
        n_harmless=12,
        paired_n=0,
    )
    eval_dir = tmp_path / "run" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_harmless, _, eval_draw = cli._divergence_harmless(
        eval_args, manifest, data_root, eval_dir, skip=set(), can_read_both=False
    )
    assert eval_draw["kl_gate_left_out"] == 10
    assert eval_draw["contrast_left_out"] == 8
    assert eval_draw["harmful_side_left_out"] == 3

    eval_norm = {normalized_prompt(p) for p in eval_harmless.prompts}
    assert len(eval_norm) == 12
    assert eval_norm.isdisjoint(contrast_norm)
    assert eval_norm.isdisjoint(harmful_norm)
    assert eval_norm.isdisjoint(edit_norm)
