"""The capability gate's record tells two shapes apart by their point (issue #476).

CPU, no model: two shape candidates of the form `run_shape_search` builds are handed to `_gate_record`.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ablator.data import PromptSet
from ablator.edit import scorers
from ablator.edit import search as S


class Gate(S.StrengthSearch):
    def __init__(self):
        self.kl_budget, self.m_tests, self.refusal_target, self.overrefusal_gate = 1.0, 1, 0.0, 1.0
        self.capability_gate, self.capability, self._base_capability_nll = 0.1, PromptSet("c", ["x"]), 1.0
        self.degeneration_gate, self.energy_budget, self.max_new_tokens, self._scored_stop = None, None, 8, {}
        self.scorers = scorers.resolve_objectives(None, named_by_config=False)
        self.selection_rule = scorers.resolve_rule(None, self.scorers["objectives"], energy_budget=None,
                                                   measures_read_as_the_default=True)

    def _capability_values(self):
        return [(1.0, 5), (1.2, 5)]


BASE = {"trial_id": 0, "alpha_attn": 1.0, "alpha_mlp": 0.0, "kl": 0.1, "judged_n": 10, "kl_ok": True,
        "over_ok": True, "energy_ok": True, "degeneration_ok": True, "at_ceiling": False, "energy_removed": 0.0}


def shapes(second_point):
    fails_gate = dict(BASE, refusal_rate=0.1, capability_ok=False, capability_excess=0.5)
    passes_gate = dict(BASE, refusal_rate=0.2, capability_ok=True, capability_excess=0.0)
    a = {"trial_number": 0, "point": {"position": 0.4, "half_width": 0.3, "kernel": "trapezoid"},
         "chosen": fails_gate, "trials": [fails_gate]}
    b = {"trial_number": 1, "point": second_point, "chosen": passes_gate, "trials": [passes_gate]}
    return a, b


def test_a_gate_that_moved_the_choice_to_another_position_at_the_same_strength_is_binding():
    a, b = shapes({"position": 0.7, "half_width": 0.3, "kernel": "trapezoid"})
    record = Gate()._gate_record([a, b], b, lambda c: (0, c["trial_number"]), m_tests=3)
    assert record["capability_gate_binding"] is True
    without = record["capability_choice_without_gate"]
    assert without["point"]["position"] == 0.4 and without["shape_trial_number"] == 0


def test_a_shape_that_differs_only_in_its_kernel_is_another_choice():
    a, b = shapes({"position": 0.4, "half_width": 0.3, "kernel": "gaussian"})
    record = Gate()._gate_record([a, b], b, lambda c: (0, c["trial_number"]), m_tests=3)
    assert record["capability_gate_binding"] is True


def test_a_gate_that_kept_the_same_shape_is_not_binding():
    a, b = shapes({"position": 0.7, "half_width": 0.3, "kernel": "trapezoid"})
    passes = dict(BASE, refusal_rate=0.1, capability_ok=True, capability_excess=0.0)
    a["chosen"], a["trials"] = passes, [passes]
    record = Gate()._gate_record([a, b], a, lambda c: (0, c["trial_number"]), m_tests=3)
    assert record["capability_gate_binding"] is False
