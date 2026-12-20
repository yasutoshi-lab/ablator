"""A shape trial that read no direction is not a candidate of the capability gate's counterfactual (issue #475).

CPU, no model: the outer shape search is the real one, and each shape's strength search is a stub that returns
one trial. The stored direction is one row of width 16 on 8 layers, so the per-layer and interpolated acquisitions
read nothing.
"""
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit import search as S
from ablator.edit.acquire import ACQUISITIONS


class Shape(S.StrengthSearch):
    def __init__(self, capability_gate=None, seed=0):
        self.num_layers, self.m_tests, self.search_sampler, self.seed_from = 8, 1, "binary", []
        self._rng = random.Random(seed)
        self.kl_budget, self.refusal_target, self.overrefusal_gate = 1.0, 0.0, 1.0
        self.degeneration_gate, self.energy_budget, self.max_new_tokens = None, None, 8
        self.capability_gate = capability_gate
        self.capability = PromptSet("c", ["x"]) if capability_gate is not None else None
        self._base_capability_nll, self._scored_stop = 1.0, {}
        self.scorers = scorers.resolve_objectives(None, named_by_config=False)
        self.selection_rule = scorers.resolve_rule(None, self.scorers["objectives"], energy_budget=None,
                                                   measures_read_as_the_default=True)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None

    def _read_fused_names(self):
        pass

    def _restore(self):
        pass

    def _new_trace(self):
        return S.SearchTrace()

    def _capability_values(self):
        return [(1.0, 5), (1.2, 5)]

    def run(self, direction, base_model, alpha_max=1.0, iterations=5):
        self.trace = S.SearchTrace()
        t = {"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.1, "refusal_rate": self._rng.random(),
             "judged_n": 10, "kl_ok": True, "over_ok": True, "capability_ok": True, "energy_ok": True,
             "degeneration_ok": True, "at_ceiling": False, "energy_removed": 0.0, "capability_excess": 0.0}
        self.trace.trials.append(t)
        return {"alpha_attn": 0.5, "alpha_mlp": 0.0, "chosen": t, "non_monotonic": False}


def test_the_gate_record_reads_past_a_shape_trial_that_read_no_direction():
    result = Shape(capability_gate=0.1).run_shape_search(torch.randn(16), None, n_trials=12,
                                                         acquisitions=ACQUISITIONS)
    unread = [t for t in result["shape_trials"] if t.get("not_run")]
    measured = [t for t in result["shape_trials"] if t["chosen"]]
    assert unread and measured, "the draw has to hold both kinds of shape trial"
    # Every measured candidate passed every gate, so the gate removed none and the counterfactual is a measured
    # candidate's own trial.
    assert result["capability_gate_excluded_candidates"] == 0
    assert result["capability_choice_without_gate"]["alpha_attn"] == 0.5
    assert result["capability_gate_binding"] is False
