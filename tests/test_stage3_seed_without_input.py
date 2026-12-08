"""issue #493: a study that edited the output side alone seeds the strength search of a run that also edits the input
side. Its points have no input-side strength, so stage 3's TPE leaves them out and the record says so; stages 1 and 2
still read them.

The strength search (`run`) is the real one; only the trial measurement is a stand-in, so nothing is loaded and no
card is weighed (CPU only, a 16-wide direction over 8 layers).
"""
import random

import torch

from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit import search as S


class Run(S.StrengthSearch):
    def __init__(self, sampler="tpe", targets="out+qkv"):
        self.num_layers, self.m_tests, self.search_sampler, self.tpe_trials = 8, 1, sampler, 3
        self.multi_start, self.seed_from, self._rng = 0, [], random.Random(0)
        self.targets, self.alpha_in = targets, None
        self.kl_budget, self.refusal_target, self.overrefusal_gate = 1.0, 0.0, 1.0
        self.degeneration_gate, self.capability_gate, self.capability = None, None, None
        self.energy_budget, self.max_new_tokens, self._run_number = None, 8, 0
        self.harmful_dev, self.modules = PromptSet("h", ["a"] * 10), {}
        self.trace = S.SearchTrace()
        self.scorers = scorers.resolve_objectives(None, named_by_config=False)
        self.selection_rule = scorers.resolve_rule(None, self.scorers["objectives"], energy_budget=None,
                                                   measures_read_as_the_default=True)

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


def _output_side_point(a):
    return {"alpha_attn": a, "alpha_mlp": 0.0, "alpha_in": None, "kl": 0.6, "refusal_rate": 0.5,
            "measured_by_this_run": False}


def test_an_output_side_study_seeds_stages_1_and_2_and_is_left_out_of_stage_3():
    s = Run()
    # Two points, so the bandwidth would read max() over None as well; one of them carries no `alpha_in` key at all.
    second = _output_side_point(1.2)
    del second["alpha_in"]
    s.seed_from = [_output_side_point(0.8), second]
    s.run(torch.randn(16), torch.nn.Linear(2, 2), alpha_max=2.0)
    # Stage 3 ran its own draws.
    assert any(t["alpha_in"] for t in s.trace.trials)
    record = s._seeded_record()
    assert record["left_out_by_stage"] == {3: {"n": 2, "named_by": record["left_out_by_stage"][3]["named_by"]}}
    assert "issue #493" in record["left_out_by_stage"][3]["named_by"]


def test_a_point_with_an_input_side_strength_is_read_by_stage_3():
    s = Run()
    s.seed_from = [dict(_output_side_point(0.8), alpha_in=0.4)]
    s.run(torch.randn(16), torch.nn.Linear(2, 2), alpha_max=2.0)
    assert "left_out_by_stage" not in s._seeded_record()


def test_a_reused_searcher_names_only_what_its_last_run_left_out():
    """Review round 1: a run that fixed the input side searched no stage 3, so it left no seed out there."""
    s = Run()
    s.seed_from = [_output_side_point(0.8)]
    s.run(torch.randn(16), torch.nn.Linear(2, 2), alpha_max=2.0)
    assert 3 in s._seeded_record()["left_out_by_stage"]
    s.alpha_in = 0.5
    s.run(torch.randn(16), torch.nn.Linear(2, 2), alpha_max=2.0)
    assert "left_out_by_stage" not in s._seeded_record()
