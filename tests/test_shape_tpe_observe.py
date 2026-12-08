"""The shape search hands each measured shape back to its TPE sampler (issue #474).

Every test runs on the CPU with no model: the outer shape search is the real one, and each shape's strength
search is a stub that returns one trial, so the sampler's sample is the only thing read. 8 layers, 8 shape trials.
"""
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet
from ablator.edit import sampler as sampler_mod
from ablator.edit import scorers
from ablator.edit import search as S


class Shape(S.StrengthSearch):
    """Only the outer shape search is real; `run` returns one trial per shape."""

    def __init__(self, sampler="binary", seed=0, feasible=True):
        self.num_layers, self.m_tests, self.search_sampler, self.seed_from = 8, 1, sampler, []
        self._rng = random.Random(seed)
        self.kl_budget, self.refusal_target, self.overrefusal_gate = 1.0, 0.0, 1.0
        self.degeneration_gate, self.energy_budget, self.max_new_tokens = None, None, 8
        self.capability_gate, self.capability = None, PromptSet("c", ["x"])
        self._base_capability_nll, self._scored_stop = 1.0, {}
        self.scorers = scorers.resolve_objectives(None, named_by_config=False)
        self.selection_rule = scorers.resolve_rule(None, self.scorers["objectives"], energy_budget=None,
                                                   measures_read_as_the_default=True)
        self.feasible = feasible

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
        t = {"trial_id": 0, "alpha_attn": 0.5, "alpha_mlp": 0.0, "kl": 0.1 if self.feasible else 9.0,
             "refusal_rate": self._rng.random(), "judged_n": 10, "kl_ok": self.feasible, "over_ok": True,
             "capability_ok": True, "energy_ok": True, "degeneration_ok": True, "at_ceiling": False,
             "energy_removed": 0.0, "capability_excess": 0.0}
        self.trace.trials.append(t)
        return {"alpha_attn": 0.5, "alpha_mlp": 0.0, "chosen": t, "non_monotonic": False}


def spy_on_proposals(monkeypatch):
    seen = []
    original = sampler_mod.ShapeTPE.propose

    def spy(self, rng, n_candidates=16):
        seen.append(len([p for p in self.observed if id(p) not in self.seeded_ids]))
        return original(self, rng, n_candidates)

    monkeypatch.setattr(sampler_mod.ShapeTPE, "propose", spy)
    return seen


def test_each_measured_shape_is_observed_before_the_next_proposal(monkeypatch):
    seen = spy_on_proposals(monkeypatch)
    result = Shape(sampler="tpe").run_shape_search(torch.randn(16), None, n_trials=8)
    assert seen == list(range(8))
    space = result["shape_space"]
    # Once the sample holds enough feasible points, the density proposes, and the record names those trials.
    assert space["density_proposed_trials"], space
    assert space["density_proposed_trials"][0] == sampler_mod.MIN_SAMPLE
    later = result["shape_trials"][space["density_proposed_trials"][-1]]
    assert later["point_named_by"]["position"].startswith("the good density proposed it")
    assert "density_proposed_trials" in space["chose_by"]
    # The shape sampler's good part is kept on the trial under its own name (PR #520 review round 1).
    assert later["shape_good_part"]["part"] is not None
    assert later["shape_good_part"]["n_good"] >= 1


def test_a_run_whose_sample_held_no_feasible_point_is_not_named_as_density_chosen(monkeypatch):
    seen = spy_on_proposals(monkeypatch)
    result = Shape(sampler="tpe", feasible=False).run_shape_search(torch.randn(16), None, n_trials=8)
    assert seen == list(range(8))
    space = result["shape_space"]
    assert space["density_proposed_trials"] == []
    assert space["chose_by"].startswith("the sampler named TPE, but no proposal had a feasible point")


def test_the_seeded_order_names_no_density():
    result = Shape(sampler="binary").run_shape_search(torch.randn(16), None, n_trials=4)
    assert result["shape_space"]["density_proposed_trials"] == []
    assert result["shape_space"]["chose_by"].startswith("the seeded order drew the point")


def test_a_shape_trial_that_read_no_direction_keeps_the_good_part_it_was_proposed_from(monkeypatch):
    """A one-row direction gives the per-layer and interpolated acquisitions nothing to read, so those trials are
    `not_run`; their proposal is still named (PR #520 review round 2)."""
    from ablator.edit.acquire import ACQUISITIONS

    result = Shape(sampler="tpe").run_shape_search(torch.randn(16), None, n_trials=8, acquisitions=ACQUISITIONS)
    unread = [t for t in result["shape_trials"] if t.get("not_run")]
    assert unread, "the draw has to hold a trial that read no direction"
    assert all("shape_good_part" in t for t in result["shape_trials"])

