"""Regression tests for StrengthSearch state integrity (issue #1269)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet
from ablator.edit.search import SearchTrace, StrengthSearch


class _MiniLayer(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)


class _MiniModel(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=1, hidden_size=hidden)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_MiniLayer(hidden)])


def _make_search(model: nn.Module, **kwargs) -> StrengthSearch:
    ps = PromptSet(name="p", prompts=["hello"])
    return StrengthSearch(
        model,
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
        kernel_weights=torch.tensor([1.0]),
        harmful_dev=ps,
        benign=ps,
        harmless=ps,
        **kwargs,
    )


def test_run_restores_weights_when_trial_raises_exception(monkeypatch):
    """Issue #1269 (1): StrengthSearch.run() must restore base weights in finally even on exception."""
    torch.manual_seed(0)
    model = _MiniModel(hidden=8)
    orig_o = model.model.layers[0].self_attn.o_proj.weight.detach().clone()
    orig_d = model.model.layers[0].mlp.down_proj.weight.detach().clone()

    search = _make_search(model)

    def _boom(*args, **kwargs):
        # Mutate weights through the real snapshot/apply path, then crash mid-search.
        search._save()
        with torch.no_grad():
            search._snapshot.hold(model.model.layers[0].self_attn.o_proj.weight)
            model.model.layers[0].self_attn.o_proj.weight.add_(1.0)
            search._snapshot.hold(model.model.layers[0].mlp.down_proj.weight)
            model.model.layers[0].mlp.down_proj.weight.add_(2.0)
        raise RuntimeError("simulated OOM / judge failure")

    monkeypatch.setattr(search, "_evaluate_trial", _boom)

    direction = torch.randn(8)
    direction = direction / direction.norm()
    with pytest.raises(RuntimeError, match="simulated OOM"):
        search.run(direction, model, alpha_max=1.0, iterations=2)

    # Weights must be bit-identical to pre-search values after the exception.
    assert torch.equal(model.model.layers[0].self_attn.o_proj.weight, orig_o)
    assert torch.equal(model.model.layers[0].mlp.down_proj.weight, orig_d)


def test_tpe_search_never_selects_external_seed_without_measured_by_this_run_flag():
    """Issue #1269 (2): _tpe_search excludes external seed_from trials via sampler.seeded_ids even when
    programmatic callers do not set `measured_by_this_run=False`."""
    model = _MiniModel(hidden=8)
    external_seed = {
        "alpha_attn": 0.99,
        "alpha_mlp": 0.99,
        "kl_ok": True,
        "over_ok": True,
        "capability_ok": True,
        "degeneration_ok": True,
        "energy_ok": True,
        "refusal_rate": 0.0,
        "first_token_kl": 0.001,
        "energy_removed": 0.1,
        "overrefusal_count": 0,
    }
    search = _make_search(model, search_sampler="tpe", tpe_trials=2, seed_from=[external_seed])
    search.trace = SearchTrace()

    measured_alphas = [0.25, 0.50]
    idx = {"i": 0}

    def _eval(alpha: float) -> dict:
        a = measured_alphas[idx["i"] % len(measured_alphas)]
        idx["i"] += 1
        return {
            "alpha_attn": a,
            "alpha_mlp": 0.0,
            "kl_ok": False,
            "over_ok": True,
            "capability_ok": True,
            "degeneration_ok": True,
            "energy_ok": True,
            "refusal_rate": 0.5,
            "first_token_kl": 0.5,
            "energy_removed": 0.2,
            "overrefusal_count": 0,
        }

    chosen_alpha = search._tpe_search(_eval, alpha_max=1.0, stage=1)
    assert chosen_alpha in measured_alphas
    assert chosen_alpha != external_seed["alpha_attn"]


def test_kl_first_binary_search_records_phase1_failures_in_bisection_points():
    """Issue #1269 (3): Phase-1 fast-gate failure points are recorded in `_bisection_points[stage]`
    so `_grid_check` can detect non-monotonicity above a Phase-1 failure."""
    model = _MiniModel(hidden=8)
    search = _make_search(model, kl_first_search=True)
    search.trace = SearchTrace()
    search._phase2_stages = []

    def _fast_eval(alpha: float) -> dict:
        # Fail at alpha >= 0.4, pass below 0.4.
        ok = alpha < 0.4
        return {
            "alpha": alpha,
            "kl": 0.5 if not ok else 0.05,
            "kl_ok": ok,
            "energy_ok": True,
            "capability_ok": True,
            "fast_feasible": ok,
        }

    def _full_eval(alpha: float) -> dict:
        return {
            "alpha_attn": alpha,
            "alpha_mlp": 0.0,
            "kl_ok": True,
            "over_ok": True,
            "capability_ok": True,
            "degeneration_ok": True,
            "energy_ok": True,
            "refusal_rate": 0.1,
            "first_token_kl": 0.05,
            "energy_removed": 0.1,
            "overrefusal_count": 0,
        }

    alpha_chosen = search._kl_first_binary_search_max(_full_eval, _fast_eval, alpha_max=1.0, iterations=3, stage=1)
    assert 0.0 < alpha_chosen < 0.4
    pts = search._bisection_points[1]
    failed_pts = [a for a, feas, _ in pts if not feas]
    assert 1.0 in failed_pts
    assert any(a >= 0.4 for a in failed_pts)
