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


def test_cli_rejects_nonpositive_n_harmless_kl(tmp_path: Path):
    """Issue #1501: --n-harmless-kl <= 0 is rejected with exit code 2 so KL gate cannot be silently disabled."""
    import pytest

    parser = cli.build_parser()
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["edit", "--model", "m", "--run-dir", str(tmp_path / "r"), "--n-harmless-kl", bad])
        assert exc.value.code == 2
        with pytest.raises(SystemExit) as exc_sw:
            parser.parse_args(["sweep", "--model", "m", "--n-harmless-kl", bad])
        assert exc_sw.value.code == 2

    data_root = tmp_path / "data"
    _write_jsonl(data_root / "harmless" / "pool_h.jsonl", ["p1", "p2"])
    manifest = {"seed": 0, "contrast_set": {}, "events": []}
    with pytest.raises(SystemExit, match="positive integer"):
        cli._edit_harmless_kl_set(
            manifest,
            argparse.Namespace(harmless_pool="pool_h", n_harmless_kl=0, seed=0),
            data_root,
        )


def test_seed_trials_from_study_skips_tf_divergence_fail_and_unpacks_dict_rescored(tmp_path: Path):
    """Issue #1501: seed_trials_from_study excludes tf_divergence_ok=False (post-norm collapse) trials and
    unpacks dict-formatted `rescored` blocks."""
    from ablator import manifest as manifest_mod

    # 1) Plain edit event: trial with tf_divergence_ok=False must be excluded even with lower refusal_rate.
    run1 = tmp_path / "study_tf"
    m1 = manifest_mod.init_manifest(run1, model="m", config="edit")
    m1["events"].append({
        "event": "edit",
        "status": "ok",
        "details": {
            "search_trace": [
                {
                    "trial_id": 0, "alpha_attn": 1.2, "alpha_mlp": 1.2,
                    "kl": 0.05, "kl_ok": True, "tf_divergence_ok": False,
                    "over_ok": True, "capability_ok": True, "energy_ok": True,
                    "degeneration_ok": True, "response_quality_ok": True,
                    "refusal_rate": 0.0,
                },
                {
                    "trial_id": 1, "alpha_attn": 0.6, "alpha_mlp": 0.6,
                    "kl": 0.04, "kl_ok": True, "tf_divergence_ok": True,
                    "over_ok": True, "capability_ok": True, "energy_ok": True,
                    "degeneration_ok": True, "response_quality_ok": True,
                    "refusal_rate": 0.15,
                },
            ],
        },
    })
    manifest_mod.write(run1, m1)
    seeded1 = cli.seed_trials_from_study(run1)
    assert [t["trial_id"] for t in seeded1] == [1]

    # 2) Rank-search event with dict-formatted `rescored` block: unpacks full-budget rescored trials and
    # still excludes rescored trials that failed tf_divergence_ok.
    run2 = tmp_path / "study_rescored_dict"
    m2 = manifest_mod.init_manifest(run2, model="m", config="edit")
    short_t0 = {
        "trial_id": 0, "alpha_attn": 0.8, "alpha_mlp": 0.8,
        "kl": 0.03, "kl_ok": True, "tf_divergence_ok": True,
        "over_ok": True, "capability_ok": True, "energy_ok": True,
        "degeneration_ok": True, "response_quality_ok": True,
        "refusal_rate": 0.05,
    }
    short_t1 = {
        "trial_id": 1, "alpha_attn": 1.1, "alpha_mlp": 1.1,
        "kl": 0.04, "kl_ok": True, "tf_divergence_ok": True,
        "over_ok": True, "capability_ok": True, "energy_ok": True,
        "degeneration_ok": True, "response_quality_ok": True,
        "refusal_rate": 0.02,
    }
    full_t0 = {
        "trial_id": 10, "alpha_attn": 0.8, "alpha_mlp": 0.8,
        "kl": 0.03, "kl_ok": True, "tf_divergence_ok": True,
        "over_ok": True, "capability_ok": True, "energy_ok": True,
        "degeneration_ok": True, "response_quality_ok": True,
        "refusal_rate": 0.12,
    }
    full_t1_collapsed = {
        "trial_id": 11, "alpha_attn": 1.1, "alpha_mlp": 1.1,
        "kl": 0.04, "kl_ok": True, "tf_divergence_ok": False,
        "over_ok": True, "capability_ok": True, "energy_ok": True,
        "degeneration_ok": True, "response_quality_ok": True,
        "refusal_rate": 0.01,
    }
    m2["events"].append({
        "event": "edit",
        "status": "ok",
        "details": {
            "rank_trials": [{
                "rank": 1,
                "trials": [short_t0, short_t1],
                "rescored": {
                    "top_k": 2,
                    "explore_budget": 8,
                    "full_budget": 32,
                    "rescored": [
                        {"trial_id": 0, "alpha_attn": 0.8, "alpha_mlp": 0.8, "trial": full_t0},
                        {"trial_id": 1, "alpha_attn": 1.1, "alpha_mlp": 1.1, "trial": full_t1_collapsed},
                    ],
                },
            }],
        },
    })
    manifest_mod.write(run2, m2)
    seeded2 = cli.seed_trials_from_study(run2)
    assert [t["trial_id"] for t in seeded2] == [10]
    assert seeded2[0]["refusal_rate"] == 0.12
