"""issue #492: the count the shape search decides on is at least the trials it measures.

The strength search (`run`) is the real one; only the trial measurement is a stand-in, so nothing is loaded and no
card is weighed (CPU only, a 16-wide direction over 8 layers).
"""
import random

import pytest
import torch

from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit import search as S


class Run(S.StrengthSearch):
    def __init__(self, sampler="binary", targets="out", alpha_in=None, multi_start=0):
        self.num_layers, self.m_tests, self.search_sampler, self.tpe_trials = 8, 1, sampler, 10
        self.multi_start, self.seed_from, self._rng = multi_start, [], random.Random(0)
        self.targets, self.alpha_in = targets, alpha_in
        self.kl_budget, self.refusal_target, self.overrefusal_gate = 1.0, 0.0, 1.0
        self.degeneration_gate, self.capability_gate, self.capability = None, None, None
        self.energy_budget, self.max_new_tokens, self._run_number = None, 8, 0
        self.harmful_dev, self.modules = PromptSet("h", ["a"] * 10), {}
        self.trace = S.SearchTrace()
        self.scorers = scorers.resolve_objectives(None, named_by_config=False)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None

    def _read_fused_names(self): pass
    def _restore(self): pass
    def _new_trace(self): return S.SearchTrace()

    def _evaluate_trial(self, a, m, from_grid=False, alpha_in=None):
        s = a + m + float(alpha_in or 0.0)
        t = {"trial_id": len(self.trace.trials), "alpha_attn": a, "alpha_mlp": m,
             "alpha_in": float(alpha_in or 0.0) if self.targets == "out+qkv" else None,
             "kl": 0.4 * s, "refusal_rate": max(0.0, 0.9 - 0.3 * s), "judged_n": 10, "kl_ok": 0.4 * s <= 1.0,
             "over_ok": True, "capability_ok": True, "energy_ok": True, "degeneration_ok": True,
             "at_ceiling": False, "energy_removed": 0.0, "pruned_from_generation": None}
        self.trace.trials.append(t)
        return t


@pytest.mark.parametrize("sampler,targets,multi_start", [("binary", "out", 0), ("tpe", "out", 0),
                                                         ("binary", "out+qkv", 0), ("tpe", "out+qkv", 3),
                                                         ("binary", "out", 4)])
def test_the_plan_is_not_below_what_the_run_measured(sampler, targets, multi_start):
    r = Run(sampler, targets, multi_start=multi_start).run_shape_search(
        torch.randn(16), torch.nn.Linear(2, 2), n_trials=4, alpha_max=2.0, iterations=6)
    m = r["m_tests_read_on"]
    assert m["m_tests_decided_on"] >= m["m_tests_read_on"], m
    breakdown = m["decided_on_breakdown"]
    assert breakdown["sampler"] == sampler and breakdown["shape_trials"] == 4
    assert m["m_tests_decided_on"] == 1 + 4 * breakdown["trials_per_shape_at_most"]
    # Every shape's own strength search stays within the per-shape bound.
    assert all(len(t["trials"]) <= breakdown["trials_per_shape_at_most"] for t in r["shape_trials"])


def test_the_bound_counts_each_part():
    assert Run("binary").trials_per_shape_bound(6)[0] == 2 * (1 + 6 + 0 + 1)
    assert Run("tpe").trials_per_shape_bound(6)[0] == 2 * (10 + 0 + 1)
    assert Run("binary", "out+qkv").trials_per_shape_bound(6)[0] == 3 * (1 + 6 + 1)
    assert Run("binary", "out+qkv", alpha_in=0.5).trials_per_shape_bound(6)[0] == 2 * (1 + 6 + 1) + 1
