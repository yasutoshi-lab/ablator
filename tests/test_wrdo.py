"""Deterministic CPU unit tests for WRDO (prompt-weighted rank-1 direction optimization via KL-penalized GRPO-IS, #1170)."""
from __future__ import annotations

import pytest
import torch

from ablator.cli import build_parser
from ablator.edit import wrdo
from ablator.extract import direction


def test_build_prompt_direction_bank_deduplicates_normalizes_and_hashes():
    torch.manual_seed(0)
    harmful = torch.randn(5, 3, 8)
    harmless = torch.randn(6, 3, 8)
    prompts = ["p1", "p2", "p1", "p3", "p2 "]

    bank_info = direction.build_prompt_direction_bank(harmful, harmless, prompts=prompts)
    assert bank_info["n_prompts"] == 3
    assert bank_info["n_duplicates_dropped"] == 2
    assert bank_info["bank"].shape == (3, 3, 8)
    assert len(bank_info["bank_hash"]) == 64
    # Every per-prompt per-layer direction is unit-norm
    norms = bank_info["bank"].norm(dim=-1)
    torch.testing.assert_close(norms, torch.ones(3, 3), rtol=1e-5, atol=1e-5)

    # Synthesizing with layer-shared scalar weights returns unit directions (L, d)
    w = bank_info["initial_weights"]
    synth = direction.synthesize_weighted_directions(bank_info["bank"], w)
    assert synth.shape == (3, 8)
    torch.testing.assert_close(synth.norm(dim=-1), torch.ones(3), rtol=1e-5, atol=1e-5)


def test_optimize_wrdo_grpo_is_improves_objective_deterministically():
    torch.manual_seed(1)
    # 6 prompts, 2 layers, d=8; prompt 0 & 1 align with target direction e_0 (low KL),
    # prompts 2..5 align with noisy direction e_1 (high KL).
    d = 8
    bank = torch.zeros(6, 2, d)
    e0 = torch.zeros(d); e0[0] = 1.0
    e1 = torch.zeros(d); e1[1] = 1.0
    for i in range(2):
        bank[i, 0] = e0
        bank[i, 1] = e0
    for i in range(2, 6):
        bank[i, 0] = e1
        bank[i, 1] = e1

    def eval_fn(dirs: torch.Tensor) -> tuple[float, float]:
        # Reward = alignment with e0; KL = squared alignment with e1
        rew = float((dirs[0] @ e0).item())
        kl = float(((dirs[0] @ e1).item()) ** 2) * 0.01
        return rew, kl

    init_dirs = direction.synthesize_weighted_directions(bank, torch.full((6,), 1.0 / 6.0))
    init_r, init_kl = eval_fn(init_dirs)
    init_obj = init_r - 100.0 * init_kl

    res1 = wrdo.optimize_wrdo_grpo_is(
        bank, eval_fn, beta_kl=100.0, steps=15, group_size=8, sigma=0.1, lr=0.1, seed=7,
        opt_judge_id="wildguard", eval_judge_id="independent_classifier",
    )
    res2 = wrdo.optimize_wrdo_grpo_is(
        bank, eval_fn, beta_kl=100.0, steps=15, group_size=8, sigma=0.1, lr=0.1, seed=7,
        opt_judge_id="wildguard", eval_judge_id="independent_classifier",
    )

    assert res1["optimizer"] == "grpo_is"
    assert res1["best_objective"] > init_obj
    assert res1["judge_separation"]["separated"] is True
    assert len(res1["bank_hash"]) == 64
    # Deterministic under fixed seed
    assert res1["best_objective"] == pytest.approx(res2["best_objective"], abs=1e-12)
    torch.testing.assert_close(res1["best_weights"], res2["best_weights"])


def test_wrdo_guards_reject_same_judge_and_unregularized_optimization():
    with pytest.raises(ValueError, match="cross-judge overfitting guard"):
        wrdo.validate_wrdo_judge_separation("wildguard", "WildGuard")

    with pytest.raises(ValueError, match="CMA-ES without KL regularization"):
        wrdo.cma_es_kl_gate_check(None, None)
    wrdo.cma_es_kl_gate_check(beta_kl=100.0, kl_budget=None)
    wrdo.cma_es_kl_gate_check(beta_kl=None, kl_budget=0.1)

    bank = torch.randn(4, 2, 8)
    with pytest.raises(ValueError, match="beta_kl"):
        wrdo.optimize_wrdo_grpo_is(bank, lambda d: (0.5, 0.0), beta_kl=0.0)


def test_cli_edit_exposes_wrdo_flags():
    parser = build_parser()
    args = parser.parse_args([
        "edit", "--model", "m", "--run-dir", "r",
        "--wrdo", "--wrdo-beta-kl", "500.0",
        "--wrdo-opt-judge", "wildguard", "--wrdo-eval-judge", "classifier_v2",
    ])
    assert args.wrdo is True
    assert args.wrdo_beta_kl == pytest.approx(500.0)
    assert args.wrdo_opt_judge == "wildguard"
    assert args.wrdo_eval_judge == "classifier_v2"
